"""Job fit scoring: LLM-powered evaluation of candidate-job match quality.

Scores jobs on a 1-10 scale by comparing the user's resume against each
job description. All personal data is loaded at runtime from the user's
profile and resume file.
"""

import json
import logging
import re
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from applypilot.config import RESUME_PATH, load_profile, load_search_config
from applypilot.database import get_connection, get_jobs_by_stage
from applypilot.llm import default_llm_workers, get_client, is_fatal_llm_error
from applypilot.tracing import traceable

log = logging.getLogger(__name__)


# ── Scoring Prompt ────────────────────────────────────────────────────────

SCORE_PROMPT = """You are a job fit evaluator. Given a candidate's resume and a job description, score how well the candidate fits the role.

SCORING CRITERIA:
- 9-10: Perfect match. Candidate has direct experience in nearly all required skills and qualifications.
- 7-8: Strong match. Candidate has most required skills, minor gaps easily bridged.
- 5-6: Moderate match. Candidate has some relevant skills but missing key requirements.
- 3-4: Weak match. Significant skill gaps, would need substantial ramp-up.
- 1-2: Poor match. Completely different field or experience level.

IMPORTANT FACTORS:
- Weight technical skills heavily (programming languages, frameworks, tools)
- Consider transferable experience (automation, scripting, API work)
- Factor in the candidate's project experience
- Be realistic about experience level vs. job requirements (years of experience, seniority)

RESPOND IN EXACTLY THIS FORMAT (no other text):
SCORE: [1-10]
KEYWORDS: [comma-separated ATS keywords from the job description that match or could match the candidate]
REASONING: [2-3 sentences explaining the score]"""


def _parse_score_response(response: str) -> dict:
    """Parse the LLM's score response into structured data.

    Args:
        response: Raw LLM response text.

    Returns:
        {"score": int, "keywords": str, "reasoning": str}
    """
    score = 0
    keywords = ""
    reasoning = response

    for line in response.split("\n"):
        line = line.strip()
        if line.startswith("SCORE:"):
            try:
                score = int(re.search(r"\d+", line).group())
                score = max(1, min(10, score))
            except (AttributeError, ValueError):
                score = 0
        elif line.startswith("KEYWORDS:"):
            keywords = line.replace("KEYWORDS:", "").strip()
        elif line.startswith("REASONING:"):
            reasoning = line.replace("REASONING:", "").strip()

    return {"score": score, "keywords": keywords, "reasoning": reasoning}


@traceable(name="score_job")
def score_job(resume_text: str, job: dict) -> dict:
    """Score a single job against the resume.

    Args:
        resume_text: The candidate's full resume text.
        job: Job dict with keys: title, site, location, full_description.

    Returns:
        {"score": int, "keywords": str, "reasoning": str}
    """
    job_text = (
        f"TITLE: {job['title']}\n"
        f"COMPANY: {job['site']}\n"
        f"LOCATION: {job.get('location', 'N/A')}\n\n"
        f"DESCRIPTION:\n{(job.get('full_description') or '')[:6000]}"
    )

    messages = [
        {"role": "system", "content": SCORE_PROMPT},
        {"role": "user", "content": f"RESUME:\n{resume_text}\n\n---\n\nJOB POSTING:\n{job_text}"},
    ]

    # Errors propagate: a failed request must never be saved as a score.
    client = get_client()
    for attempt in range(2):
        response = client.chat(messages, max_tokens=512, temperature=0.2)
        result = _parse_score_response(response)
        if result["score"] > 0:
            return result
        log.warning("Unparseable score response for '%s' (attempt %d/2)", job.get("title", "?"), attempt + 1)
    raise ValueError(f"LLM did not return a SCORE line: {response[:120]!r}")


def _excluded_title(title: str | None, exclude_titles: list[str]) -> str | None:
    """Return the exclude_titles pattern this title matches, if any."""
    if not title:
        return None
    t = title.lower()
    for pattern in exclude_titles:
        if pattern.lower() in t:
            return pattern
    return None


# Stop the stage after this many failures in a row.
_MAX_CONSECUTIVE_ERRORS = 8


def run_scoring(limit: int = 0, rescore: bool = False) -> dict:
    """Score unscored jobs that have full descriptions.

    Args:
        limit: Maximum number of jobs to score in this run.
        rescore: If True, re-score all jobs (not just unscored ones).

    Returns:
        {"scored": int, "errors": int, "elapsed": float, "distribution": list}
    """
    resume_text = RESUME_PATH.read_text(encoding="utf-8")
    conn = get_connection()

    if rescore:
        query = "SELECT * FROM jobs WHERE full_description IS NOT NULL"
        if limit > 0:
            query += f" LIMIT {limit}"
        jobs = conn.execute(query).fetchall()
    else:
        jobs = get_jobs_by_stage(conn=conn, stage="pending_score", limit=limit)

    if not jobs:
        log.info("No unscored jobs with descriptions found.")
        return {"scored": 0, "errors": 0, "elapsed": 0.0, "distribution": []}

    # Convert sqlite3.Row to dicts if needed
    if jobs and not isinstance(jobs[0], dict):
        columns = jobs[0].keys()
        jobs = [dict(zip(columns, row)) for row in jobs]

    now = datetime.now(timezone.utc).isoformat()

    # Titles excluded in searches.yaml get score 0 without an LLM call.
    exclude_titles = load_search_config().get("exclude_titles") or []
    skipped_titles = 0
    to_score: list[dict] = []
    for job in jobs:
        pattern = _excluded_title(job.get("title"), exclude_titles)
        if pattern:
            conn.execute(
                "UPDATE jobs SET fit_score = 0, score_reasoning = ?, scored_at = ? WHERE url = ?",
                (f"\nSkipped without scoring: title matches exclude_titles pattern '{pattern}'", now, job["url"]),
            )
            skipped_titles += 1
        else:
            to_score.append(job)
    conn.commit()
    if skipped_titles:
        log.info("Skipped %d jobs whose title matches exclude_titles (no LLM call)", skipped_titles)

    workers = max(1, min(default_llm_workers(), len(to_score) or 1))
    log.info("Scoring %d jobs (%d at a time)...", len(to_score), workers)
    t0 = time.time()
    completed = 0
    errors = 0
    consecutive_errors = 0
    abort_reason: str | None = None
    results: list[dict] = []

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="score")
    futures = {pool.submit(score_job, resume_text, job): job for job in to_score}
    try:
        for fut in as_completed(futures):
            job = futures[fut]
            completed += 1
            try:
                result = fut.result()
            except CancelledError:
                continue
            except Exception as e:
                errors += 1
                consecutive_errors += 1
                log.error("[%d/%d] not scored (will retry next run): %s -- %s",
                          completed, len(to_score), job.get("title", "?")[:50], e)
                if not abort_reason:
                    if is_fatal_llm_error(e):
                        abort_reason = str(e)
                    elif consecutive_errors >= _MAX_CONSECUTIVE_ERRORS:
                        abort_reason = f"{consecutive_errors} LLM errors in a row (last: {e})"
                    if abort_reason:
                        # Keep looping so finished results are still saved.
                        for f in futures:
                            f.cancel()
                continue

            consecutive_errors = 0
            conn.execute(
                "UPDATE jobs SET fit_score = ?, score_reasoning = ?, scored_at = ? WHERE url = ?",
                (result["score"], f"{result['keywords']}\n{result['reasoning']}", now, job["url"]),
            )
            conn.commit()
            results.append(result)
            log.info("[%d/%d] score=%d  %s", completed, len(to_score), result["score"], job.get("title", "?")[:60])
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if abort_reason:
        log.error("Scoring stopped early: %s. %d scored and saved; the rest stay queued for the next run.",
                  abort_reason, len(results))

    elapsed = time.time() - t0
    log.info("Done: %d scored in %.1fs (%.1f jobs/sec)", len(results), elapsed, len(results) / elapsed if elapsed > 0 else 0)

    if abort_reason:
        raise RuntimeError(f"scoring stopped early: {abort_reason}")

    # Score distribution
    dist = conn.execute("""
        SELECT fit_score, COUNT(*) FROM jobs
        WHERE fit_score IS NOT NULL
        GROUP BY fit_score ORDER BY fit_score DESC
    """).fetchall()
    distribution = [(row[0], row[1]) for row in dist]

    return {
        "scored": len(results),
        "errors": errors,
        "elapsed": elapsed,
        "distribution": distribution,
    }
