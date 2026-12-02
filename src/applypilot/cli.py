"""ApplyPilot CLI — the main entry point."""

from __future__ import annotations

import logging
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from applypilot import __version__

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)

app = typer.Typer(
    name="applypilot",
    help="AI-powered end-to-end job application pipeline.",
    no_args_is_help=True,
)
console = Console()
log = logging.getLogger(__name__)

# Valid pipeline stages (in execution order)
VALID_STAGES = ("discover", "enrich", "score", "tailor", "cover", "pdf")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bootstrap() -> None:
    """Common setup: load env, create dirs, init DB."""
    from applypilot.config import load_env, ensure_dirs
    from applypilot.database import init_db

    load_env()
    ensure_dirs()
    init_db()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"[bold]applypilot[/bold] {__version__}")
        raise typer.Exit()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", "-V",
        help="Show version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """ApplyPilot — AI-powered end-to-end job application pipeline."""


@app.command()
def init() -> None:
    """Run the first-time setup wizard (profile, resume, search config)."""
    from applypilot.wizard.init import run_wizard

    run_wizard()


@app.command()
def run(
    stages: Optional[list[str]] = typer.Argument(
        None,
        help=(
            "Pipeline stages to run. "
            f"Valid: {', '.join(VALID_STAGES)}, all. "
            "Defaults to 'all' if omitted."
        ),
    ),
    min_score: int = typer.Option(7, "--min-score", help="Minimum fit score for tailor/cover stages."),
    workers: int = typer.Option(1, "--workers", "-w", help="Parallel threads for discovery/enrichment stages."),
    stream: bool = typer.Option(False, "--stream", help="Run stages concurrently (streaming mode)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview stages without executing."),
    validation: str = typer.Option(
        "normal",
        "--validation",
        help=(
            "Validation strictness for tailor/cover stages. "
            "strict: banned words = errors, judge must pass. "
            "normal: banned words = warnings only (default, recommended for Gemini free tier). "
            "lenient: banned words ignored, LLM judge skipped (fastest, fewest API calls)."
        ),
    ),
) -> None:
    """Run pipeline stages: discover, enrich, score, tailor, cover, pdf."""
    _bootstrap()

    from applypilot.pipeline import run_pipeline

    stage_list = stages if stages else ["all"]

    # Validate stage names
    for s in stage_list:
        if s != "all" and s not in VALID_STAGES:
            console.print(
                f"[red]Unknown stage:[/red] '{s}'. "
                f"Valid stages: {', '.join(VALID_STAGES)}, all"
            )
            raise typer.Exit(code=1)

    # Gate AI stages behind Tier 2
    llm_stages = {"score", "tailor", "cover"}
    if any(s in stage_list for s in llm_stages) or "all" in stage_list:
        from applypilot.config import check_tier
        check_tier(2, "AI scoring/tailoring")

    # Validate the --validation flag value
    valid_modes = ("strict", "normal", "lenient")
    if validation not in valid_modes:
        console.print(
            f"[red]Invalid --validation value:[/red] '{validation}'. "
            f"Choose from: {', '.join(valid_modes)}"
        )
        raise typer.Exit(code=1)

    result = run_pipeline(
        stages=stage_list,
        min_score=min_score,
        dry_run=dry_run,
        stream=stream,
        workers=workers,
        validation_mode=validation,
    )

    if result.get("errors"):
        raise typer.Exit(code=1)


@app.command()
def apply(
    limit: Optional[int] = typer.Option(None, "--limit", "-l", help="Max applications to submit."),
    workers: int = typer.Option(1, "--workers", "-w", help="Number of parallel browser workers."),
    min_score: int = typer.Option(7, "--min-score", help="Minimum fit score for job selection."),
    model: str = typer.Option("haiku", "--model", "-m", help="Claude model name."),
    continuous: bool = typer.Option(False, "--continuous", "-c", help="Run forever, polling for new jobs."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview actions without submitting."),
    headless: bool = typer.Option(False, "--headless", help="Run browsers in headless mode."),
    url: Optional[str] = typer.Option(None, "--url", help="Apply to a specific job URL."),
    gen: bool = typer.Option(False, "--gen", help="Generate prompt file for manual debugging instead of running."),
    mark_applied: Optional[str] = typer.Option(None, "--mark-applied", help="Manually mark a job URL as applied."),
    mark_failed: Optional[str] = typer.Option(None, "--mark-failed", help="Manually mark a job URL as failed (provide URL)."),
    fail_reason: Optional[str] = typer.Option(None, "--fail-reason", help="Reason for --mark-failed."),
    reset_failed: bool = typer.Option(False, "--reset-failed", help="Reset all failed jobs for retry."),
) -> None:
    """Launch auto-apply to submit job applications."""
    _bootstrap()

    from applypilot.config import check_tier, PROFILE_PATH as _profile_path
    from applypilot.database import get_connection

    # --- Utility modes (no Chrome/Claude needed) ---

    if mark_applied:
        from applypilot.apply.launcher import mark_job
        mark_job(mark_applied, "applied")
        console.print(f"[green]Marked as applied:[/green] {mark_applied}")
        return

    if mark_failed:
        from applypilot.apply.launcher import mark_job
        mark_job(mark_failed, "failed", reason=fail_reason)
        console.print(f"[yellow]Marked as failed:[/yellow] {mark_failed} ({fail_reason or 'manual'})")
        return

    if reset_failed:
        from applypilot.apply.launcher import reset_failed as do_reset
        count = do_reset()
        console.print(f"[green]Reset {count} failed job(s) for retry.[/green]")
        return

    # --- Full apply mode ---

    # Check 1: Tier 3 required (Claude Code CLI + Chrome)
    check_tier(3, "auto-apply")

    # Check 2: Profile exists
    if not _profile_path.exists():
        console.print(
            "[red]Profile not found.[/red]\n"
            "Run [bold]applypilot init[/bold] to create your profile first."
        )
        raise typer.Exit(code=1)

    # Check 3: Tailored resumes exist (skip for --gen with --url)
    if not (gen and url):
        conn = get_connection()
        ready = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE tailored_resume_path IS NOT NULL AND applied_at IS NULL"
        ).fetchone()[0]
        if ready == 0:
            console.print(
                "[red]No tailored resumes ready.[/red]\n"
                "Run [bold]applypilot run score tailor[/bold] first to prepare applications."
            )
            raise typer.Exit(code=1)

    if gen:
        from applypilot.apply.launcher import gen_prompt, BASE_CDP_PORT
        target = url or ""
        if not target:
            console.print("[red]--gen requires --url to specify which job.[/red]")
            raise typer.Exit(code=1)
        prompt_file = gen_prompt(target, min_score=min_score, model=model)
        if not prompt_file:
            console.print("[red]No matching job found for that URL.[/red]")
            raise typer.Exit(code=1)
        mcp_path = _profile_path.parent / ".mcp-apply-0.json"
        console.print(f"[green]Wrote prompt to:[/green] {prompt_file}")
        console.print(f"\n[bold]Run manually:[/bold]")
        console.print(
            f"  claude --model {model} -p "
            f"--mcp-config {mcp_path} "
            f"--permission-mode bypassPermissions < {prompt_file}"
        )
        return

    from applypilot.apply.launcher import main as apply_main

    effective_limit = limit if limit is not None else (0 if continuous else 1)

    console.print("\n[bold blue]Launching Auto-Apply[/bold blue]")
    console.print(f"  Limit:    {'unlimited' if continuous else effective_limit}")
    console.print(f"  Workers:  {workers}")
    console.print(f"  Model:    {model}")
    console.print(f"  Headless: {headless}")
    console.print(f"  Dry run:  {dry_run}")
    if url:
        console.print(f"  Target:   {url}")
    console.print()

    apply_main(
        limit=effective_limit,
        target_url=url,
        min_score=min_score,
        headless=headless,
        model=model,
        dry_run=dry_run,
        continuous=continuous,
        workers=workers,
    )


@app.command()
def applications(
    show: Optional[str] = typer.Option(None, "--show", help="Show one application in full (number, company, or URL)."),
    status: Optional[str] = typer.Option(None, "--status", help="Only list applications with this follow-up status."),
    set_status: Optional[str] = typer.Option(None, "--set-status", help="Application to update (number, company, or URL). Use with --to."),
    to: Optional[str] = typer.Option(None, "--to", help="New status: applied, replied, screen, interview, offer, rejected, withdrawn, no_response."),
    note: Optional[str] = typer.Option(None, "--note", help="Note to add with --set-status."),
    export: Optional[str] = typer.Option(None, "--export", help="Write all applications to this CSV file."),
    limit: int = typer.Option(50, "--limit", "-l", help="Rows to list (0 = all)."),
) -> None:
    """List the jobs you applied to, with the resume and job description used."""
    _bootstrap()
    from applypilot import tracking

    added = tracking.backfill_applications()
    if added:
        console.print(f"[dim]Recorded {added} earlier application(s) that had no archive yet.[/dim]")

    if set_status:
        if not to:
            console.print("[red]--set-status needs --to <status>.[/red]")
            raise typer.Exit(code=1)
        try:
            updated = tracking.set_status(set_status, to, note)
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1)
        if not updated:
            console.print(f"[red]No application matches:[/red] {set_status}")
            raise typer.Exit(code=1)
        console.print(f"[green]#{updated['id']} {updated['title']} @ {updated['company']} -> {updated['status']}[/green]")
        return

    if export:
        n = tracking.export_csv(export)
        console.print(f"[green]Wrote {n} application(s) to {export}[/green]")
        return

    if show:
        a = tracking.find_application(show)
        if not a:
            console.print(f"[red]No application matches:[/red] {show}")
            raise typer.Exit(code=1)
        console.print(f"\n[bold]#{a['id']} {a['title']}[/bold] at [bold]{a['company'] or a['site']}[/bold]")
        for label, key in (("Status", "status"), ("Applied", "applied_at"), ("Location", "location"),
                           ("Salary", "salary"), ("Fit score", "fit_score"), ("Posting", "job_url"),
                           ("Applied at", "application_url"), ("Resume used", "resume_pdf"),
                           ("Resume text", "resume_txt"), ("Cover letter", "cover_letter"),
                           ("Job description", "job_description"), ("Folder", "archive_dir"),
                           ("Notes", "notes")):
            if a.get(key) not in (None, ""):
                console.print(f"  {label + ':':<17}{a[key]}", markup=False, highlight=False)
        from applypilot.database import get_connection
        conn = get_connection()
        plan = conn.execute("SELECT plan_path FROM outreach WHERE job_url = ?", (a["job_url"],)).fetchone()
        if plan:
            console.print(f"  {'Outreach plan:':<17}{plan['plan_path']}", markup=False, highlight=False)
        people = conn.execute("SELECT name, headline, status, profile_url FROM contacts WHERE job_url = ?",
                              (a["job_url"],)).fetchall()
        for c in people:
            console.print(f"  - {c['name']} ({c['status']}): {c['headline']}  {c['profile_url']}",
                          markup=False, highlight=False)
        console.print()
        return

    apps = tracking.list_applications(status=status, limit=limit)
    if not apps:
        console.print("No applications recorded yet. They appear here as [bold]applypilot apply[/bold] submits them.")
        return
    table = Table(title=f"Applications ({len(apps)})", show_header=True, header_style="bold cyan")
    for col in ("#", "Applied", "Status", "Company", "Title", "Score", "Resume", "People"):
        table.add_column(col)
    for a in apps:
        people = f"{a['contacted']}/{a['contacts']}" if a["contacts"] else ("plan" if a["outreach_path"] else "-")
        table.add_row(str(a["id"]), (a["applied_at"] or "")[:10], a["status"] or "",
                      (a["company"] or a["site"] or "")[:28], (a["title"] or "")[:44],
                      str(a["fit_score"] or ""), "yes" if a["resume_pdf"] else "missing", people)
    console.print(table)
    console.print("[dim]People = requests sent / people found. "
                  "Details: applypilot applications --show <#>[/dim]")


@app.command()
def outreach(
    url: Optional[str] = typer.Option(None, "--url", help="Only this job (URL or part of it). Works before applying too."),
    min_score: Optional[int] = typer.Option(None, "--min-score", help="Also plan for unapplied jobs scoring at least this."),
    limit: int = typer.Option(10, "--limit", "-l", help="Max jobs to work on in this run."),
    find_people: bool = typer.Option(False, "--find-people", help="Search LinkedIn (browser) for people at each company."),
    send: bool = typer.Option(False, "--send", help="Send the drafted connection requests with their notes."),
    max_send: int = typer.Option(5, "--max-send", help="Max connection requests to send in this run."),
    people: int = typer.Option(6, "--people", help="People to look for per company."),
    model: str = typer.Option("sonnet", "--model", "-m", help="Claude Code model for the browser steps."),
    refresh: bool = typer.Option(False, "--refresh", help="Rewrite plans that already exist."),
    login: bool = typer.Option(False, "--login", help="Open the outreach browser so you can sign in to LinkedIn once."),
    headless: bool = typer.Option(False, "--headless", help="Run the browser without a window."),
) -> None:
    """Plan LinkedIn outreach for applied jobs: who to contact, what to say, what to ask."""
    _bootstrap()
    from applypilot.config import check_tier
    from applypilot import outreach as oc
    from applypilot.database import get_connection

    if login:
        check_tier(3, "LinkedIn outreach browser")
        oc.linkedin_login()
        console.print("[green]Saved. The outreach browser keeps this LinkedIn session.[/green]")
        return

    check_tier(2, "outreach planning")
    conn = get_connection()

    if url:
        row = conn.execute("SELECT url FROM jobs WHERE url = ? OR application_url = ? OR url LIKE ? LIMIT 1",
                           (url, url, f"%{url}%")).fetchone()
        if not row:
            console.print(f"[red]No job matches:[/red] {url}")
            raise typer.Exit(code=1)
        targets = [row["url"]]
        to_plan = targets if (refresh or not oc.get_plan(row["url"])) else []
    elif refresh:
        to_plan = [r["job_url"] for r in conn.execute("SELECT job_url FROM outreach LIMIT ?", (limit or -1,))]
        targets = None
    else:
        to_plan = oc.jobs_needing_plans(min_score=min_score, limit=limit)
        targets = None

    planned = 0
    for job_url in to_plan:
        try:
            job, plan, path = oc.plan_for_job(job_url, refresh=refresh)
        except Exception as e:
            console.print(f"[yellow]Skipped[/yellow] {job_url[:70]}: {e}", highlight=False)
            from applypilot.llm import is_fatal_llm_error
            if is_fatal_llm_error(e):
                raise typer.Exit(code=1)
            continue
        planned += 1
        console.print(f"[green]Plan:[/green] {job['title']} @ {job['company']}", highlight=False)
        console.print(f"      {path}", markup=False, highlight=False)
    if planned == 0 and not (find_people or send):
        if url:
            console.print(f"Plan already exists: {conn.execute('SELECT plan_path FROM outreach WHERE job_url = ?', (targets[0],)).fetchone()[0]}",
                          markup=False, highlight=False)
        else:
            console.print("Nothing to plan: every applied job already has an outreach plan. "
                          "Use --min-score N to plan for strong matches before applying, or --url for one job.")

    if not (find_people or send):
        if planned:
            console.print("\n[dim]Next: applypilot outreach --find-people   (needs applypilot outreach --login once)[/dim]")
        return

    check_tier(3, "LinkedIn outreach browser")
    try:
        with oc._browser(headless=headless) as port:
            if find_people:
                jobs = targets if targets else oc.jobs_needing_people(limit=limit)
                for job_url in jobs:
                    found = oc.find_people(job_url, port, model=model, max_people=people)
                    console.print(f"[green]{len(found)} people[/green] for {job_url[:80]}", highlight=False)
                    for p in found:
                        console.print(f"   {p['name']} ({p['role_type']}): {p['headline'][:70]}",
                                      markup=False, highlight=False)
                        console.print(f"      note: {p['note']}", markup=False, highlight=False)
            if send:
                def _report(contact, status):
                    console.print(f"   {status}: {contact['name']} @ {contact['company']}",
                                  markup=False, highlight=False)
                counts = oc.send_requests(port, job_url=targets[0] if targets else None,
                                          max_send=max_send, model=model, on_result=_report)
                console.print(f"[bold]Sent {counts['sent']} connection request(s)[/bold] "
                              f"({counts['failed']} failed, {counts['pending'] + counts['connected']} already pending/connected; "
                              f"{oc.sent_today()}/{oc.DAILY_SEND_CAP} today)")
    except oc.OutreachHalt as e:
        console.print(f"\n[bold red]Stopped:[/bold red] {e}")
        raise typer.Exit(code=1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped.[/yellow]")
    if find_people and not send:
        console.print("\n[dim]Review the notes (applypilot applications --show <#>), "
                      "then send with: applypilot outreach --send[/dim]")


@app.command()
def autopilot(
    min_score: int = typer.Option(7, "--min-score", help="Minimum fit score to tailor and apply."),
    apply_limit: int = typer.Option(25, "--apply-limit", help="Max applications per cycle."),
    workers: int = typer.Option(1, "--workers", "-w", help="Parallel apply browsers."),
    model: str = typer.Option("haiku", "--model", "-m", help="Claude Code model for the apply agent."),
    every: float = typer.Option(0, "--every", help="Repeat every N hours (0 = run one cycle and exit)."),
    skip_discover: bool = typer.Option(False, "--skip-discover", help="Use the jobs already in the database."),
    no_outreach: bool = typer.Option(False, "--no-outreach", help="Do not write outreach plans after applying."),
    headless: bool = typer.Option(False, "--headless", help="Run apply browsers without a window."),
) -> None:
    """Hands-off loop: find jobs, score, tailor, apply, record, and plan outreach."""
    import time as _time

    _bootstrap()
    from applypilot.config import check_tier
    from applypilot.database import get_connection

    check_tier(3, "autopilot")
    stages = ["enrich", "score", "tailor", "cover", "pdf"] if skip_discover else ["all"]
    cycle = 0
    while True:
        cycle += 1
        console.print(f"\n[bold blue]Autopilot cycle {cycle}[/bold blue]")

        from applypilot.pipeline import run_pipeline
        result = run_pipeline(stages=stages, min_score=min_score, workers=workers)
        if result.get("errors"):
            console.print("[yellow]Some pipeline stages reported errors; applying to what is ready.[/yellow]")

        conn = get_connection()
        ready = conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE tailored_resume_path IS NOT NULL "
            "AND (apply_status IS NULL OR apply_status = 'failed') AND fit_score >= ?", (min_score,)
        ).fetchone()[0]
        console.print(f"Ready to apply: {ready}")
        if ready:
            from applypilot.apply import launcher
            launcher.main(limit=min(apply_limit, ready), min_score=min_score, headless=headless,
                          model=model, workers=workers)
            if launcher._halt_reason:
                raise typer.Exit(code=1)

        from applypilot import tracking
        tracking.backfill_applications()
        if not no_outreach:
            from applypilot import outreach as oc
            for job_url in oc.jobs_needing_plans(limit=apply_limit):
                try:
                    job, _, path = oc.plan_for_job(job_url)
                    console.print(f"[green]Outreach plan:[/green] {job['title']} @ {job['company']}", highlight=False)
                except Exception as e:
                    console.print(f"[yellow]No outreach plan[/yellow] for {job_url[:70]}: {e}", highlight=False)

        total = conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
        console.print(f"[bold]Applications so far: {total}[/bold]  (applypilot applications)")
        if every <= 0:
            break
        console.print(f"[dim]Next cycle in {every:g} hour(s). Ctrl+C to stop.[/dim]")
        try:
            _time.sleep(every * 3600)
        except KeyboardInterrupt:
            break


@app.command()
def status() -> None:
    """Show pipeline statistics from the database."""
    _bootstrap()

    from applypilot.database import get_stats

    stats = get_stats()

    console.print("\n[bold]ApplyPilot Pipeline Status[/bold]\n")

    # Summary table
    summary = Table(title="Pipeline Overview", show_header=True, header_style="bold cyan")
    summary.add_column("Metric", style="bold")
    summary.add_column("Count", justify="right")

    summary.add_row("Total jobs discovered", str(stats["total"]))
    summary.add_row("With full description", str(stats["with_description"]))
    summary.add_row("Pending enrichment", str(stats["pending_detail"]))
    summary.add_row("Enrichment errors", str(stats["detail_errors"]))
    summary.add_row("Scored by LLM", str(stats["scored"]))
    summary.add_row("Pending scoring", str(stats["unscored"]))
    summary.add_row("Tailored resumes", str(stats["tailored"]))
    summary.add_row("Pending tailoring (7+)", str(stats["untailored_eligible"]))
    summary.add_row("Cover letters", str(stats["with_cover_letter"]))
    summary.add_row("Ready to apply", str(stats["ready_to_apply"]))
    summary.add_row("Applied", str(stats["applied"]))
    summary.add_row("Apply errors", str(stats["apply_errors"]))

    console.print(summary)

    # Score distribution
    if stats["score_distribution"]:
        dist_table = Table(title="\nScore Distribution", show_header=True, header_style="bold yellow")
        dist_table.add_column("Score", justify="center")
        dist_table.add_column("Count", justify="right")
        dist_table.add_column("Bar")

        max_count = max(count for _, count in stats["score_distribution"]) or 1
        for score, count in stats["score_distribution"]:
            bar_len = int(count / max_count * 30)
            if score >= 7:
                color = "green"
            elif score >= 5:
                color = "yellow"
            else:
                color = "red"
            bar = f"[{color}]{'=' * bar_len}[/{color}]"
            dist_table.add_row(str(score), str(count), bar)

        console.print(dist_table)

    # By site
    if stats["by_site"]:
        site_table = Table(title="\nJobs by Source", show_header=True, header_style="bold magenta")
        site_table.add_column("Site")
        site_table.add_column("Count", justify="right")

        for site, count in stats["by_site"]:
            site_table.add_row(site or "Unknown", str(count))

        console.print(site_table)

    console.print()


@app.command()
def dashboard() -> None:
    """Generate and open the HTML dashboard in your browser."""
    _bootstrap()

    from applypilot.view import open_dashboard

    open_dashboard()


@app.command()
def doctor() -> None:
    """Check your setup and diagnose missing requirements."""
    import shutil
    from applypilot.config import (
        load_env, PROFILE_PATH, RESUME_PATH, RESUME_PDF_PATH,
        SEARCH_CONFIG_PATH, ENV_PATH, get_chrome_path,
    )

    load_env()

    ok_mark = "[green]OK[/green]"
    fail_mark = "[red]MISSING[/red]"
    warn_mark = "[yellow]WARN[/yellow]"

    results: list[tuple[str, str, str]] = []  # (check, status, note)

    # --- Tier 1 checks ---
    # Profile
    if PROFILE_PATH.exists():
        results.append(("profile.json", ok_mark, str(PROFILE_PATH)))
    else:
        results.append(("profile.json", fail_mark, "Run 'applypilot init' to create"))

    # Resume
    if RESUME_PATH.exists():
        results.append(("resume.txt", ok_mark, str(RESUME_PATH)))
    elif RESUME_PDF_PATH.exists():
        results.append(("resume.txt", warn_mark, "Only PDF found — plain-text needed for AI stages"))
    else:
        results.append(("resume.txt", fail_mark, "Run 'applypilot init' to add your resume"))

    # Search config
    if SEARCH_CONFIG_PATH.exists():
        results.append(("searches.yaml", ok_mark, str(SEARCH_CONFIG_PATH)))
    else:
        results.append(("searches.yaml", warn_mark, "Will use example config — run 'applypilot init'"))

    # jobspy (discovery dep installed separately)
    try:
        import jobspy  # noqa: F401
        results.append(("python-jobspy", ok_mark, "Job board scraping available"))
    except ImportError:
        results.append(("python-jobspy", warn_mark,
                        "pip install --no-deps python-jobspy && pip install pydantic tls-client requests markdownify regex"))

    # --- Tier 2 checks ---
    import os
    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))
    has_gemini = bool(os.environ.get("GEMINI_API_KEY"))
    has_openai = bool(os.environ.get("OPENAI_API_KEY"))
    has_local = bool(os.environ.get("LLM_URL"))
    if has_anthropic and not has_local:
        from applypilot.llm import _detect_provider
        results.append(("LLM API key", ok_mark, f"Anthropic Claude ({_detect_provider()[1]})"))
    elif has_gemini:
        model = os.environ.get("LLM_MODEL", "gemini-2.0-flash")
        results.append(("LLM API key", ok_mark, f"Gemini ({model})"))
    elif has_openai:
        model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
        results.append(("LLM API key", ok_mark, f"OpenAI ({model})"))
    elif has_local:
        results.append(("LLM API key", ok_mark, f"Local: {os.environ.get('LLM_URL')}"))
    else:
        results.append(("LLM API key", fail_mark,
                        "Set GEMINI_API_KEY in ~/.applypilot/.env (run 'applypilot init')"))

    # --- Tier 3 checks ---
    # Claude Code CLI
    claude_bin = shutil.which("claude")
    if claude_bin:
        results.append(("Claude Code CLI", ok_mark, claude_bin))
    else:
        results.append(("Claude Code CLI", fail_mark,
                        "Install from https://claude.ai/code (needed for auto-apply)"))

    # Chrome
    try:
        chrome_path = get_chrome_path()
        results.append(("Chrome/Chromium", ok_mark, chrome_path))
    except FileNotFoundError:
        results.append(("Chrome/Chromium", fail_mark,
                        "Install Chrome or set CHROME_PATH env var (needed for auto-apply)"))

    # Node.js / npx (for Playwright MCP)
    npx_bin = shutil.which("npx")
    if npx_bin:
        results.append(("Node.js (npx)", ok_mark, npx_bin))
    else:
        results.append(("Node.js (npx)", fail_mark,
                        "Install Node.js 18+ from nodejs.org (needed for auto-apply)"))

    # CapSolver (optional)
    capsolver = os.environ.get("CAPSOLVER_API_KEY")
    if capsolver:
        results.append(("CapSolver API key", ok_mark, "CAPTCHA solving enabled"))
    else:
        results.append(("CapSolver API key", "[dim]optional[/dim]",
                        "Set CAPSOLVER_API_KEY in .env for CAPTCHA solving"))

    # --- Render results ---
    console.print()
    console.print("[bold]ApplyPilot Doctor[/bold]\n")

    col_w = max(len(r[0]) for r in results) + 2
    for check, status, note in results:
        pad = " " * (col_w - len(check))
        console.print(f"  {check}{pad}{status}  [dim]{note}[/dim]")

    console.print()

    # Tier summary
    from applypilot.config import get_tier, TIER_LABELS
    tier = get_tier()
    console.print(f"[bold]Current tier: Tier {tier} — {TIER_LABELS[tier]}[/bold]")

    if tier == 1:
        console.print("[dim]  → Tier 2 unlocks: scoring, tailoring, cover letters (needs LLM API key)[/dim]")
        console.print("[dim]  → Tier 3 unlocks: auto-apply (needs Claude Code CLI + Chrome + Node.js)[/dim]")
    elif tier == 2:
        console.print("[dim]  → Tier 3 unlocks: auto-apply (needs Claude Code CLI + Chrome + Node.js)[/dim]")

    console.print()


if __name__ == "__main__":
    app()
