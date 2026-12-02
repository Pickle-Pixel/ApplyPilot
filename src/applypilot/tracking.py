"""Application tracking: a permanent record of every application submitted.

When a job is applied to, the exact resume, cover letter and job description
used are copied into their own folder under ~/.applypilot/applications/ and a
row is written to the `applications` table. Postings disappear and tailored
resumes get regenerated, so the copy is what you prepare for an interview from.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from applypilot import config
from applypilot.database import get_connection

log = logging.getLogger(__name__)

# Follow-up states you can set with `applypilot applications --set-status`.
STATUSES = ("applied", "replied", "screen", "interview", "offer", "rejected", "withdrawn", "no_response")

# For these sources the `site` column is a job board, not the employer.
_BOARD_STRATEGIES = {"jobspy", "css_selectors", "json_ld", "api_response"}


def _slug(text: str | None, limit: int = 40) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", text or "").strip("_")
    return s[:limit].rstrip("_") or "unknown"


def _url_tag(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Company name
# ---------------------------------------------------------------------------

def _linkedin_company(url: str) -> str | None:
    """Read the employer name from LinkedIn's public job page."""
    m = re.search(r"/jobs/view/(?:[^/?]*-)?(\d+)", url)
    if not m:
        return None
    try:
        import httpx
        from bs4 import BeautifulSoup

        r = httpx.get(
            f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{m.group(1)}",
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                                   "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"},
            timeout=20, follow_redirects=True,
        )
        if r.status_code != 200:
            return None
        soup = BeautifulSoup(r.text, "html.parser")
        el = soup.select_one("a.topcard__org-name-link") or soup.select_one(".topcard__flavor")
        name = el.get_text(strip=True) if el else None
        return name or None
    except Exception as e:  # network, parser: fall through to the LLM
        log.debug("LinkedIn company lookup failed for %s: %s", url, e)
        return None


def _llm_company(job: dict) -> str | None:
    """Ask the LLM which employer a posting is for (only when nothing else knows)."""
    desc = (job.get("full_description") or job.get("description") or "")[:4000]
    if len(desc) < 80:
        return None
    try:
        from applypilot.llm import get_client

        answer = get_client().chat([
            {"role": "system", "content":
                "You read a job posting and name the hiring company. Reply with the company name only. "
                "If the posting is from a staffing agency hiring for an unnamed client, reply with the agency name. "
                "If no company can be identified, reply UNKNOWN."},
            {"role": "user", "content": f"TITLE: {job.get('title')}\nURL: {job.get('url')}\n\n{desc}"},
        ], max_tokens=64).strip().strip('"').splitlines()[0].strip()
    except Exception as e:
        log.debug("LLM company lookup failed: %s", e)
        return None
    if not answer or answer.upper().startswith("UNKNOWN") or len(answer) > 80:
        return None
    return answer


def resolve_company(job: dict, use_llm: bool = True) -> str | None:
    """Return the employer for a job, looking it up and saving it if needed.

    Order: stored `company` -> employer career sites (site is the company) ->
    LinkedIn's public job page -> the LLM reading the description.
    """
    if job.get("company"):
        return job["company"]

    url = job.get("url") or ""
    strategy = job.get("strategy")
    site = job.get("site")
    if strategy is None and url:
        row = get_connection().execute("SELECT strategy, company FROM jobs WHERE url = ?", (url,)).fetchone()
        if row:
            strategy = row["strategy"]
            if row["company"]:
                job["company"] = row["company"]
                return row["company"]

    company: str | None = None
    if strategy == "workday_api" or (strategy and strategy not in _BOARD_STRATEGIES):
        company = site
    elif "linkedin.com" in url:
        company = _linkedin_company(url)
    if not company and use_llm:
        company = _llm_company(job)

    if company and url:
        conn = get_connection()
        conn.execute("UPDATE jobs SET company = ? WHERE url = ? AND company IS NULL", (company, url))
        conn.commit()
    if company:
        job["company"] = company
    return company


# ---------------------------------------------------------------------------
# Recording an application
# ---------------------------------------------------------------------------

def _copy(src: Path | None, dest: Path) -> str | None:
    if src and src.exists():
        shutil.copy2(str(src), str(dest))
        return str(dest)
    return None


def archive_dir_for(job: dict, when: datetime | None = None) -> Path:
    """Folder that holds everything about one application."""
    conn = get_connection()
    row = conn.execute("SELECT archive_dir FROM applications WHERE job_url = ?", (job["url"],)).fetchone()
    if row and row["archive_dir"]:
        d = Path(row["archive_dir"])
    else:
        row = conn.execute("SELECT plan_path FROM outreach WHERE job_url = ?", (job["url"],)).fetchone()
        if row and row["plan_path"]:
            d = Path(row["plan_path"]).parent
        else:
            when = when or datetime.now()
            company = job.get("company") or job.get("site")
            d = config.APPLICATIONS_DIR / (
                f"{when.strftime('%Y-%m-%d')}_{_slug(company, 30)}_{_slug(job.get('title'))}_{_url_tag(job['url'])}"
            )
    d.mkdir(parents=True, exist_ok=True)
    return d


def record_application(job_url: str, method: str = "auto", agent_model: str | None = None,
                       duration_ms: int | None = None, notes: str | None = None) -> dict | None:
    """Freeze what was sent for this job and write it to the applications table.

    Safe to call twice: a second call refreshes the files and keeps the
    original applied_at and follow-up status.
    """
    conn = get_connection()
    row = conn.execute("SELECT * FROM jobs WHERE url = ?", (job_url,)).fetchone()
    if not row:
        log.warning("Cannot record application, job not in database: %s", job_url)
        return None
    job = dict(row)
    company = resolve_company(job)
    applied_at = job.get("applied_at") or datetime.now(timezone.utc).isoformat()
    d = archive_dir_for(job)

    # Resume: the tailored one for this job, else the base resume.
    tailored = Path(job["tailored_resume_path"]) if job.get("tailored_resume_path") else None
    if tailored:
        pdf_src, txt_src, source = tailored.with_suffix(".pdf"), tailored.with_suffix(".txt"), str(tailored)
    else:
        pdf_src, txt_src, source = config.RESUME_PDF_PATH, config.RESUME_PATH, str(config.RESUME_PATH)
    resume_pdf = _copy(pdf_src, d / "resume.pdf")
    resume_txt = _copy(txt_src, d / "resume.txt")

    cover = None
    if job.get("cover_letter_path"):
        cl = Path(job["cover_letter_path"])
        cover = _copy(cl.with_suffix(".pdf"), d / "cover_letter.pdf")
        cover = _copy(cl.with_suffix(".txt"), d / "cover_letter.txt") or cover

    jd_path = d / "job_description.md"
    jd_path.write_text(
        f"# {job.get('title') or 'Untitled'}\n\n"
        f"- Company: {company or 'unknown'}\n"
        f"- Location: {job.get('location') or 'n/a'}\n"
        f"- Salary: {job.get('salary') or 'n/a'}\n"
        f"- Found on: {job.get('site') or 'n/a'}\n"
        f"- Posting: {job['url']}\n"
        f"- Applied at: {job.get('application_url') or job['url']}\n"
        f"- Fit score: {job.get('fit_score')}\n"
        f"- Applied: {applied_at}\n\n"
        f"## Why it matched\n\n{(job.get('score_reasoning') or '').strip() or 'n/a'}\n\n"
        f"## Description\n\n{job.get('full_description') or job.get('description') or '(no description saved)'}\n",
        encoding="utf-8",
    )

    record = {
        "job_url": job_url,
        "application_url": job.get("application_url") or job_url,
        "title": job.get("title"),
        "company": company,
        "site": job.get("site"),
        "location": job.get("location"),
        "salary": job.get("salary"),
        "fit_score": job.get("fit_score"),
        "applied_at": applied_at,
        "method": method,
        "agent_model": agent_model,
        "duration_ms": duration_ms,
        "archive_dir": str(d),
        "resume_pdf": resume_pdf,
        "resume_txt": resume_txt,
        "resume_source": source,
        "cover_letter": cover,
        "job_description": str(jd_path),
        "notes": notes,
    }
    (d / "application.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    cols = list(record)
    updates = ", ".join(f"{c} = excluded.{c}" for c in cols if c not in ("job_url", "applied_at", "notes"))
    conn.execute(
        f"INSERT INTO applications ({', '.join(cols)}, status, status_updated_at) "
        f"VALUES ({', '.join('?' * len(cols))}, 'applied', ?) "
        f"ON CONFLICT(job_url) DO UPDATE SET {updates}",
        [record[c] for c in cols] + [applied_at],
    )
    conn.commit()
    log.info("Recorded application: %s @ %s -> %s", job.get("title"), company or job.get("site"), d)
    return record


def backfill_applications() -> int:
    """Record any job marked applied that has no application row yet."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT url FROM jobs WHERE applied_at IS NOT NULL "
        "AND url NOT IN (SELECT job_url FROM applications)"
    ).fetchall()
    return sum(1 for r in rows if record_application(r["url"], method="backfill"))


# ---------------------------------------------------------------------------
# Reading / updating
# ---------------------------------------------------------------------------

def list_applications(status: str | None = None, limit: int = 0) -> list[dict]:
    conn = get_connection()
    q = ("SELECT a.*, (SELECT COUNT(*) FROM contacts c WHERE c.job_url = a.job_url) AS contacts, "
         "(SELECT COUNT(*) FROM contacts c WHERE c.job_url = a.job_url AND c.status = 'sent') AS contacted, "
         "(SELECT plan_path FROM outreach o WHERE o.job_url = a.job_url) AS outreach_path "
         "FROM applications a")
    params: list = []
    if status:
        q += " WHERE a.status = ?"
        params.append(status)
    q += " ORDER BY a.applied_at DESC"
    if limit > 0:
        q += f" LIMIT {int(limit)}"
    return [dict(r) for r in conn.execute(q, params).fetchall()]


def find_application(ref: str) -> dict | None:
    """Look up one application by its number (id) or by a URL / part of one."""
    conn = get_connection()
    if ref.isdigit():
        row = conn.execute("SELECT * FROM applications WHERE id = ?", (int(ref),)).fetchone()
    else:
        row = conn.execute(
            "SELECT * FROM applications WHERE job_url = ? OR application_url = ? "
            "OR job_url LIKE ? OR company LIKE ? ORDER BY applied_at DESC LIMIT 1",
            (ref, ref, f"%{ref}%", f"%{ref}%"),
        ).fetchone()
    return dict(row) if row else None


def set_status(ref: str, status: str, notes: str | None = None) -> dict | None:
    if status not in STATUSES:
        raise ValueError(f"status must be one of: {', '.join(STATUSES)}")
    app = find_application(ref)
    if not app:
        return None
    conn = get_connection()
    now = datetime.now(timezone.utc).isoformat()
    if notes:
        merged = f"{app['notes']}\n{notes}" if app.get("notes") else notes
        conn.execute("UPDATE applications SET status = ?, status_updated_at = ?, notes = ? WHERE id = ?",
                     (status, now, merged, app["id"]))
    else:
        conn.execute("UPDATE applications SET status = ?, status_updated_at = ? WHERE id = ?",
                     (status, now, app["id"]))
    conn.commit()
    return find_application(str(app["id"]))


EXPORT_COLUMNS = ("id", "applied_at", "status", "company", "title", "location", "salary", "fit_score",
                  "site", "job_url", "application_url", "resume_pdf", "cover_letter", "job_description",
                  "archive_dir", "method", "agent_model", "contacts", "contacted", "outreach_path", "notes")


def export_csv(path: str | Path) -> int:
    apps = list_applications()
    path = Path(path).expanduser()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXPORT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(apps)
    return len(apps)
