"""JobSpy-based job discovery: searches Indeed, LinkedIn, Glassdoor, ZipRecruiter.

Uses python-jobspy to scrape multiple job boards, deduplicates results,
parses salary ranges, and stores everything in the ApplyPilot database.

Search queries, locations, and filtering rules are loaded from the user's
search configuration YAML (searches.yaml) rather than being hardcoded.
"""

import logging
import os
import random
import re
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timezone

from jobspy import scrape_jobs

from applypilot import config
from applypilot.database import get_connection, init_db, store_jobs

log = logging.getLogger(__name__)


# -- Proxy parsing -----------------------------------------------------------

def parse_proxy(proxy_str: str) -> dict:
    """Parse host:port:user:pass into components."""
    parts = proxy_str.split(":")
    if len(parts) == 4:
        host, port, user, passwd = parts
        return {
            "host": host,
            "port": port,
            "user": user,
            "pass": passwd,
            "jobspy": f"{user}:{passwd}@{host}:{port}",
            "playwright": {
                "server": f"http://{host}:{port}",
                "username": user,
                "password": passwd,
            },
        }
    elif len(parts) == 2:
        host, port = parts
        return {
            "host": host,
            "port": port,
            "user": None,
            "pass": None,
            "jobspy": f"{host}:{port}",
            "playwright": {"server": f"http://{host}:{port}"},
        }
    else:
        raise ValueError(
            f"Proxy format not recognized: {proxy_str}. "
            f"Expected: host:port:user:pass or host:port"
        )


# -- Per-board rate-limit handling -------------------------------------------
#
# JobSpy doesn't raise when a board blocks us; the error ends up in
# df.attrs["errors"]. Each board runs on its own thread with its own pacing.
# A single 429 gets a short retry, repeated 429s pause the board, and three
# 403s in a row drop it for the run.

_THROTTLE_COOLDOWN_BASE = 60      # first 429 pause, doubles each time in a row
_THROTTLE_COOLDOWN_MAX = 900
_THROTTLE_RETRIES_PER_SEARCH = 3  # long pauses per search before skipping it on that board
_SOFT_RETRIES = 3                 # quick retries of a request before treating 429 as real
_THROTTLE_GIVE_UP = 6             # 429s in a row before dropping the board
_BLOCKS_BEFORE_DISABLE = 3
_MAX_DELAY = 90

# board -> (seconds between requests, results per request; None = all at once)
_SITE_PACING: dict[str, tuple[float, int | None]] = {
    "linkedin": (3.0, 30),
    "indeed": (2.0, None),
    "glassdoor": (3.0, None),
    "zip_recruiter": (3.0, None),
    "google": (3.0, None),
}

# Board errors are reported from df.attrs instead.
logging.getLogger("jobspy").setLevel(logging.CRITICAL + 1)


class _SiteState:
    """Pacing, backoff and counters for one job board during a crawl."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.base_delay, self.chunk = _SITE_PACING.get(name, (3.0, None))
        self.delay = self.base_delay
        self.throttle_streak = 0
        self.block_streak = 0
        self.disabled_reason: str | None = None
        self.searches_done = 0
        self.n_searches = 0
        self.new = 0
        self.existing = 0
        self.filtered = 0
        self.total = 0
        self.throttles = 0
        self.failed_searches = 0
        self.details_ok = 0
        self.details_off = False
        self.recent: deque[bool] = deque(maxlen=10)  # True = ok, False = 429
        self.refused = 0

    def record(self, ok: bool) -> None:
        self.recent.append(ok)
        if not ok:
            self.refused += 1

    def hard_throttled(self) -> bool:
        """True when 429s dominate recent requests (not just the odd refusal)."""
        r = list(self.recent)
        return (len(r) >= 4 and not any(r[-4:])) or r.count(False) >= 7

    def on_success(self) -> None:
        self.record(True)
        self.throttle_streak = 0
        self.block_streak = 0
        self.delay = max(self.base_delay, self.delay * 0.85)

    def on_throttle(self) -> float:
        """Register a 429. Returns how long to pause this board."""
        self.throttles += 1
        cooldown = min(_THROTTLE_COOLDOWN_BASE * (2 ** self.throttle_streak), _THROTTLE_COOLDOWN_MAX)
        self.throttle_streak += 1
        self.recent.clear()
        self.delay = min(max(self.delay * 2, self.base_delay * 2), _MAX_DELAY)
        return cooldown * random.uniform(1.0, 1.25)

    def pause(self, stop: threading.Event, seconds: float | None = None) -> None:
        wait = self.delay * random.uniform(0.8, 1.4) if seconds is None else seconds
        stop.wait(wait)


# Extra query parameters for the LinkedIn search in progress.
_li_extra_params: dict[str, str] = {}


def _patch_linkedin_search() -> None:
    """Let LinkedIn searches carry extra filters JobSpy has no option for.

    JobSpy's LinkedIn scraper ignores is_remote, so a search for location
    "Remote" returns jobs from all over the world. With this patch a remote
    search asks LinkedIn for remote jobs in the target country (f_WT=2).
    """
    try:
        from jobspy.linkedin import LinkedIn
    except Exception:
        return
    if getattr(LinkedIn, "_applypilot_patched", False) or not hasattr(LinkedIn, "_search_params"):
        return
    original = LinkedIn._search_params

    def _search_params(self):
        params = original(self)
        params.update(_li_extra_params)
        return params

    LinkedIn._search_params = _search_params
    LinkedIn._applypilot_patched = True


_COUNTRY_NAMES = {"usa": "United States", "us": "United States", "uk": "United Kingdom"}


def _linkedin_searches(searches: list[dict], results_per_site: int) -> list[dict]:
    """Merge queries of the same tier and location into OR-searches (4 per search).

    Separate searches mostly return the same jobs, and fewer requests means
    fewer 429s.
    """
    groups: dict[tuple, list[dict]] = {}
    for s in searches:
        groups.setdefault((s.get("tier", 0), s["location"], s.get("remote", False)), []).append(s)

    merged: list[dict] = []
    for (tier, location, remote), items in groups.items():
        terms = list(dict.fromkeys(i["query"] for i in items))
        for i in range(0, len(terms), 4):
            part = terms[i:i + 4]
            query = part[0] if len(part) == 1 else " OR ".join(f'"{t}"' for t in part)
            merged.append({
                "query": query, "location": location, "remote": remote, "tier": tier,
                "wanted": min(results_per_site * len(part), 300),
            })
    merged.sort(key=lambda m: m["tier"])
    return merged


def _classify_site_error(err: str) -> str:
    """Map a JobSpy error string to: throttled | blocked | transient | error."""
    e = err.lower()
    if "429" in e or "too many requests" in e or "rate limit" in e:
        return "throttled"
    if "403" in e or "blocked" in e or "no job data" in e or "captcha" in e or "cloudflare" in e:
        return "blocked"
    if any(k in e for k in ("timeout", "timed out", "connection", "reset", "refused", "proxy", "ssl")):
        return "transient"
    if re.search(r"status code 5\d\d", e):
        return "transient"
    return "error"


def _scrape_site(site: str, kwargs: dict) -> tuple[object | None, str | None, int]:
    """Scrape one board. Returns (dataframe or None, error string or None, 429 warnings).

    The third value counts per-job requests that were rate limited (LinkedIn
    job pages) even though the search itself succeeded.
    """
    try:
        df = scrape_jobs(**{**kwargs, "site_name": [site], "verbose": None})
    except Exception as e:
        return None, str(e), 0
    attrs = getattr(df, "attrs", {}) or {}
    err = (attrs.get("errors") or {}).get(site)
    warns = (attrs.get("warnings") or {}).get(site) or []
    soft_429 = sum(1 for w in warns if "429" in str(w))
    return df, err, soft_429


# -- Location filtering ------------------------------------------------------

def _load_location_config(search_cfg: dict) -> tuple[list[str], list[str]]:
    """Extract accept/reject location lists from search config.

    Falls back to sensible defaults if not defined in the YAML.
    """
    return config.get_location_filters(search_cfg)


def _location_ok(location: str | None, accept: list[str], reject: list[str]) -> bool:
    """Check if a job location passes the user's location filter.

    Remote jobs are always accepted. Non-remote jobs must match an accept
    pattern and not match a reject pattern.
    """
    if not location:
        return True  # unknown location -- keep it, let scorer decide

    loc = location.lower()

    # Remote jobs always OK
    if any(r in loc for r in ("remote", "anywhere", "work from home", "wfh", "distributed")):
        return True

    # Reject non-remote matches
    for r in reject:
        if r.lower() in loc:
            return False

    # Accept matches
    for a in accept:
        if a.lower() in loc:
            return True

    # No match -- reject unknown
    return False


# -- DB storage (JobSpy DataFrame -> SQLite) ---------------------------------

def store_jobspy_results(conn: sqlite3.Connection, df, source_label: str) -> tuple[int, int]:
    """Store JobSpy DataFrame results into the DB. Returns (new, existing)."""
    now = datetime.now(timezone.utc).isoformat()
    new = 0
    existing = 0

    for _, row in df.iterrows():
        url = str(row.get("job_url", ""))
        if not url or url == "nan":
            continue

        title = str(row.get("title", "")) if str(row.get("title", "")) != "nan" else None
        company = str(row.get("company", "")) if str(row.get("company", "")) != "nan" else None
        location_str = str(row.get("location", "")) if str(row.get("location", "")) != "nan" else None

        # Build salary string from min/max
        salary = None
        min_amt = row.get("min_amount")
        max_amt = row.get("max_amount")
        interval = str(row.get("interval", "")) if str(row.get("interval", "")) != "nan" else ""
        currency = str(row.get("currency", "")) if str(row.get("currency", "")) != "nan" else ""
        if min_amt and str(min_amt) != "nan":
            if max_amt and str(max_amt) != "nan":
                salary = f"{currency}{int(float(min_amt)):,}-{currency}{int(float(max_amt)):,}"
            else:
                salary = f"{currency}{int(float(min_amt)):,}"
            if interval:
                salary += f"/{interval}"

        description = str(row.get("description", "")) if str(row.get("description", "")) != "nan" else None
        site_name = str(row.get("site", source_label))
        is_remote = row.get("is_remote", False)

        site_label = f"{site_name}"
        if is_remote:
            location_str = f"{location_str} (Remote)" if location_str else "Remote"

        strategy = "jobspy"

        # If JobSpy gave us a full description, promote it directly
        full_description = None
        detail_scraped_at = None
        if description and len(description) > 200:
            full_description = description
            detail_scraped_at = now

        # Extract apply URL if JobSpy provided it
        apply_url = str(row.get("job_url_direct", "")) if str(row.get("job_url_direct", "")) != "nan" else None

        try:
            conn.execute(
                "INSERT INTO jobs (url, title, salary, description, location, site, strategy, discovered_at, "
                "full_description, application_url, detail_scraped_at, company) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (url, title, salary, description, location_str, site_label, strategy, now,
                 full_description, apply_url, detail_scraped_at, company),
            )
            new += 1
        except sqlite3.IntegrityError:
            existing += 1

    conn.commit()
    return new, existing


# -- Single search execution -------------------------------------------------

def _title_excluded(title: str | None, exclude_titles: list[str]) -> bool:
    if not title or not exclude_titles:
        return False
    t = title.lower()
    return any(x.lower() in t for x in exclude_titles)


def _store_filtered(df, query: str, state: _SiteState, ctx: dict,
                    remote_in_country: bool = False) -> tuple[int, int, int]:
    """Apply location + title filters, store the rest. Returns (new, dupes, filtered).

    remote_in_country: the board itself restricted results to remote jobs in
    the target country, so the city shown (e.g. "Miami, FL") is just the
    employer's office and must not be matched against the accept list.
    """
    before = len(df)
    if before == 0:
        return 0, 0, 0
    if remote_in_country:
        df = df.assign(is_remote=True)

    def _keep(row) -> bool:
        loc = str(row.get("location", ""))
        loc = None if loc == "nan" else loc
        if remote_in_country:
            if loc and any(r.lower() in loc.lower() for r in ctx["reject_locs"]):
                return False
        elif not _location_ok(loc, ctx["accept_locs"], ctx["reject_locs"]):
            return False
        return not _title_excluded(str(row.get("title", "")), ctx["exclude_titles"])

    df = df[df.apply(_keep, axis=1)]
    filtered = before - len(df)
    new, existing = store_jobspy_results(get_connection(), df, query)
    state.new += new
    state.existing += existing
    state.filtered += filtered
    state.total += before
    return new, existing, filtered


def _run_site_search(state: _SiteState, s: dict, ctx: dict, stop: threading.Event) -> None:
    """Run one search on one board, handling rate limits and blocks."""
    site = state.name
    shown = s["query"] if '"' in s["query"] else f"\"{s['query']}\""
    label = f"{shown} in {s['location']}{' (remote)' if s.get('remote') else ''}"

    location = s["location"]
    if site == "glassdoor":
        location = ctx["glassdoor_map"].get(location, location.split(",")[0])

    kwargs = {
        "search_term": s["query"],
        "location": location,
        "hours_old": ctx["hours_old"],
        "description_format": "markdown",
        "country_indeed": ctx["defaults"].get("country_indeed", "usa"),
    }
    if s.get("remote") and site != "linkedin":
        kwargs["is_remote"] = True
    if ctx["proxy_config"]:
        kwargs["proxies"] = [ctx["proxy_config"]["jobspy"]]

    remote_in_country = False
    li_extra: dict[str, str] = {}
    if site == "linkedin" and s.get("remote") and ctx["li_patched"]:
        kwargs["location"] = ctx["country_name"]
        li_extra = {"f_WT": "2"}  # remote only
        remote_in_country = True

    wanted = s.get("wanted") or ctx["results_per_site"]
    chunk = state.chunk or wanted
    offset = 0
    new = existing = filtered = total = 0
    throttle_retries = 0
    soft_retries = 0
    transient_retries = 0
    note = ""

    while offset < wanted and not stop.is_set():
        size = min(chunk, wanted - offset)
        if site == "linkedin":
            _li_extra_params.clear()
            _li_extra_params.update(li_extra)
        df, err, soft_429 = _scrape_site(site, {**kwargs, "results_wanted": size, "offset": offset})
        got = len(df) if df is not None else 0

        n = 0
        if got:
            n, e, f = _store_filtered(df, s["query"], state, ctx, remote_in_country)
            new, existing, filtered, total = new + n, existing + e, filtered + f, total + got

        kind = _classify_site_error(err) if err else None

        if kind == "throttled":
            state.record(False)
            if state.chunk:
                offset += got
                if offset >= wanted:
                    break
            soft_retries += 1
            if soft_retries <= _SOFT_RETRIES and not state.hard_throttled():
                state.pause(stop, random.uniform(4, 8) * soft_retries)
                continue
            soft_retries = 0
            cooldown = state.on_throttle()
            throttle_retries += 1
            if state.throttle_streak >= _THROTTLE_GIVE_UP:
                state.disabled_reason = "still rate limited after repeated pauses"
                note = " (rate limited)"
                break
            if throttle_retries > _THROTTLE_RETRIES_PER_SEARCH:
                note = " (skipped: rate limited)"
                state.failed_searches += 1
                break
            log.warning("%s: rate limited (repeated 429s) -- pausing this board %.0fs, then continuing",
                        site, cooldown)
            state.pause(stop, cooldown)
            continue

        if kind is None and soft_429 >= 3:
            # Search worked but job pages were refused; descriptions come later.
            cooldown = state.on_throttle()
            log.warning("%s: rate limited (429 on %d job pages) -- pausing this board %.0fs, then continuing",
                        site, soft_429, cooldown)
            state.pause(stop, cooldown)
            offset += size
            if got < size:
                break
            continue

        if kind == "blocked":
            state.block_streak += 1
            state.failed_searches += 1
            if state.block_streak >= _BLOCKS_BEFORE_DISABLE:
                state.disabled_reason = f"blocked {state.block_streak} times in a row ({err})"
            else:
                state.pause(stop, 20 * state.block_streak)
            note = " (blocked)"
            break

        if kind == "transient":
            transient_retries += 1
            if transient_retries <= ctx["max_retries"]:
                state.pause(stop, 5 * transient_retries)
                continue
            log.warning("%s [%s]: %s", site, label, err)
            state.failed_searches += 1
            note = " (network error)"
            break

        if kind == "error":
            log.warning("%s [%s]: %s", site, label, err)
            state.failed_searches += 1
            note = " (error)"
            break

        state.on_success()
        offset += size
        if got < size:
            break
        if state.chunk and n == 0:
            break  # nothing new in this chunk, deeper pages won't help
        if offset < wanted:
            state.pause(stop)

    state.searches_done += 1
    msg = (f"{site} {state.searches_done}/{state.n_searches} [{label}] "
           f"{total} results -> {new} new, {existing} dupes")
    if filtered:
        msg += f", {filtered} filtered"
    log.info(msg + note)


_LI_JOB_ID_RE = re.compile(r"(\d{6,})/?$")


def _linkedin_fill_descriptions(state: _SiteState, ctx: dict, stop: threading.Event, budget: int) -> None:
    """Fetch descriptions for stored LinkedIn jobs that don't have one yet.

    LinkedIn refuses some of these requests at random, so a job that gets a
    429 goes to the back of the queue. The board only pauses when 429s
    dominate, and gives up for the run if they keep coming.
    """
    if state.details_off:
        return
    conn = get_connection()
    rows = conn.execute(
        "SELECT url FROM jobs WHERE site = 'linkedin' AND full_description IS NULL "
        "AND detail_scraped_at IS NULL ORDER BY discovered_at DESC LIMIT ?", (budget,),
    ).fetchall()
    if not rows:
        return

    session = ctx.get("li_session")
    if session is None:
        import requests
        from jobspy.linkedin.constant import headers as li_headers
        session = requests.Session()
        session.headers.update(li_headers)
        if ctx["proxy_config"]:
            proxy_url = f"http://{ctx['proxy_config']['jobspy']}"
            session.proxies.update({"http": proxy_url, "https": proxy_url})
        ctx["li_session"] = session

    from bs4 import BeautifulSoup
    from markdownify import markdownify

    queue = deque(url for (url,) in rows)
    tries: dict[str, int] = {}
    fetched = refused = 0

    while queue and not stop.is_set():
        url = queue.popleft()
        m = _LI_JOB_ID_RE.search(url.split("?")[0])
        if not m:
            continue
        now = datetime.now(timezone.utc).isoformat()
        try:
            resp = session.get(f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{m.group(1)}", timeout=20)
            status, text = resp.status_code, resp.text
        except Exception:
            status, text = None, ""

        if status == 429:
            state.record(False)
            refused += 1
            tries[url] = tries.get(url, 0) + 1
            if tries[url] < 3:
                queue.append(url)
            if state.hard_throttled():
                cooldown = state.on_throttle()
                if state.throttle_streak >= _THROTTLE_GIVE_UP:
                    state.details_off = True
                    state.throttle_streak = 0
                    left = conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE site = 'linkedin' AND full_description IS NULL "
                        "AND detail_scraped_at IS NULL").fetchone()[0]
                    log.warning("linkedin: job pages still rate limited after repeated pauses -- "
                                "%d descriptions left for the next run. Searches continue.", left)
                    break
                log.warning("linkedin: rate limited (repeated 429s on job pages) -- pausing this board %.0fs, "
                            "then continuing", cooldown)
                state.pause(stop, cooldown)
            else:
                state.pause(stop)
            continue

        if status == 200:
            div = BeautifulSoup(text, "html.parser").find("div", class_="show-more-less-html__markup")
            desc = markdownify(str(div)).strip() if div else ""
            if len(desc) > 200:
                conn.execute(
                    "UPDATE jobs SET full_description = ?, description = ?, detail_scraped_at = ?, "
                    "detail_error = NULL WHERE url = ?", (desc, desc[:500], now, url))
                fetched += 1
                state.details_ok += 1
            else:
                # No description on the page: give up after three runs.
                prev = conn.execute("SELECT detail_error FROM jobs WHERE url = ?", (url,)).fetchone()[0] or ""
                n = prev.count("|") + 1 if prev.startswith("no description") else 0
                conn.execute("UPDATE jobs SET detail_error = ?, detail_scraped_at = ? WHERE url = ?",
                             ("no description" + "|" * n, now if n >= 2 else None, url))
            conn.commit()
            state.on_success()
        elif status in (404, 410):
            conn.execute("UPDATE jobs SET detail_error = ?, detail_scraped_at = ? WHERE url = ?",
                         (f"HTTP {status} (job closed)", now, url))
            conn.commit()
            state.on_success()
        state.pause(stop)

    if fetched or refused:
        log.info("linkedin: fetched %d job descriptions%s", fetched,
                 f" ({refused} requests refused and retried)" if refused else "")


def _site_worker(state: _SiteState, searches: list[dict], ctx: dict, stop: threading.Event) -> None:
    """Run every search on one board, at that board's own pace."""
    state.n_searches = len(searches)
    for s in searches:
        if stop.is_set() or state.disabled_reason:
            break
        try:
            _run_site_search(state, s, ctx, stop)
            if state.name == "linkedin":
                _linkedin_fill_descriptions(state, ctx, stop, budget=40)
        except Exception as e:
            log.warning("%s: unexpected error on \"%s\": %s", state.name, s["query"], e)
            state.failed_searches += 1
        state.pause(stop)

    if state.name == "linkedin" and not stop.is_set():
        try:
            _linkedin_fill_descriptions(state, ctx, stop, budget=500)
        except Exception as e:
            log.warning("linkedin: description fetch failed: %s", e)

    if state.disabled_reason:
        skipped = len(searches) - state.searches_done
        log.warning("%s: stopped for this run -- %s. %d searches skipped on this board.",
                    state.name, state.disabled_reason, skipped)


# -- Single query search -----------------------------------------------------

def search_jobs(
    query: str,
    location: str,
    sites: list[str] | None = None,
    remote_only: bool = False,
    results_per_site: int = 50,
    hours_old: int = 72,
    proxy: str | None = None,
    country_indeed: str = "usa",
) -> dict:
    """Run a single job search via JobSpy and store results in DB."""
    if sites is None:
        sites = ["indeed", "linkedin", "zip_recruiter"]

    proxy_config = parse_proxy(proxy) if proxy else None

    log.info("Search: \"%s\" in %s | sites=%s | remote=%s", query, location, sites, remote_only)

    kwargs = {
        "site_name": sites,
        "search_term": query,
        "location": location,
        "results_wanted": results_per_site,
        "hours_old": hours_old,
        "description_format": "markdown",
        "country_indeed": country_indeed,
        "verbose": 2,
    }

    if remote_only:
        kwargs["is_remote"] = True

    if proxy_config:
        kwargs["proxies"] = [proxy_config["jobspy"]]

    if "linkedin" in sites:
        kwargs["fetch_description"] = True

    try:
        df = scrape_jobs(**kwargs)
    except Exception as e:
        log.error("JobSpy search failed: %s", e)
        return {"error": str(e), "total": 0, "new": 0, "existing": 0}

    total = len(df)
    log.info("JobSpy returned %d results", total)

    if total == 0:
        return {"total": 0, "new": 0, "existing": 0}

    if "site" in df.columns:
        site_counts = df["site"].value_counts()
        for site, count in site_counts.items():
            log.info("  %s: %d", site, count)

    conn = init_db()
    new, existing = store_jobspy_results(conn, df, query)
    log.info("Stored: %d new, %d already in DB", new, existing)

    db_total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    pending = conn.execute("SELECT COUNT(*) FROM jobs WHERE detail_scraped_at IS NULL").fetchone()[0]
    log.info("DB total: %d jobs, %d pending detail scrape", db_total, pending)

    return {"total": total, "new": new, "existing": existing}


# -- Full crawl (all queries x all locations) --------------------------------

def _full_crawl(
    search_cfg: dict,
    tiers: list[int] | None = None,
    locations: list[str] | None = None,
    sites: list[str] | None = None,
    results_per_site: int = 100,
    hours_old: int = 72,
    proxy: str | None = None,
    max_retries: int = 2,
) -> dict:
    """Run all search queries from search config across all locations."""
    if sites is None:
        sites = ["indeed", "linkedin", "zip_recruiter"]

    # Build search combinations from config
    queries = search_cfg.get("queries", [])
    locs = search_cfg.get("locations", [])
    defaults = search_cfg.get("defaults", {})
    glassdoor_map = search_cfg.get("glassdoor_location_map", {})
    accept_locs, reject_locs = _load_location_config(search_cfg)

    if tiers:
        queries = [q for q in queries if q.get("tier") in tiers]
    if locations:
        locs = [loc for loc in locs if loc.get("label") in locations]

    searches = []
    for q in queries:
        for loc in locs:
            searches.append({
                "query": q["query"],
                "location": loc["location"],
                "remote": loc.get("remote", False),
                "tier": q.get("tier", 0),
            })

    proxy_config = parse_proxy(proxy) if proxy else None

    # Jobs from boards blocked in sites.yaml could never be submitted.
    blocked_sites, _ = config.load_blocked_sites()
    skipped = [si for si in sites if si in blocked_sites]
    if skipped:
        log.info("Skipping %s: blocked for auto-apply in sites.yaml, so their jobs could not be submitted",
                 ", ".join(skipped))
        sites = [si for si in sites if si not in blocked_sites]
    sites = list(dict.fromkeys(sites))

    log.info("Full crawl: %d search combinations x %d boards", len(searches), len(sites))
    log.info("Sites: %s | Results/site: %d | Hours old: %d",
             ", ".join(sites), results_per_site, hours_old)

    # Ensure DB schema is ready
    init_db()

    ctx = {
        "results_per_site": results_per_site,
        "hours_old": hours_old,
        "proxy_config": proxy_config,
        "defaults": defaults,
        "max_retries": max_retries,
        "accept_locs": accept_locs,
        "reject_locs": reject_locs,
        "exclude_titles": search_cfg.get("exclude_titles") or [],
        "glassdoor_map": glassdoor_map,
        "li_patched": False,
        "country_name": _COUNTRY_NAMES.get(str(search_cfg.get("country", "usa")).lower(),
                                           str(search_cfg.get("country", "United States"))),
    }

    site_searches: dict[str, list[dict]] = {si: searches for si in sites}
    if "linkedin" in sites:
        _patch_linkedin_search()
        from jobspy.linkedin import LinkedIn
        ctx["li_patched"] = bool(getattr(LinkedIn, "_applypilot_patched", False))
        site_searches["linkedin"] = _linkedin_searches(searches, results_per_site)
        log.info("LinkedIn: %d searches merged into %d", len(searches), len(site_searches["linkedin"]))

    states = [_SiteState(si) for si in sites]
    stop = threading.Event()
    threads = [
        threading.Thread(target=_site_worker, args=(st, site_searches[st.name], ctx, stop),
                         name=f"jobspy-{st.name}", daemon=True)
        for st in states
    ]
    # A rate-limited board shouldn't hold up the rest of the pipeline.
    budget_min = defaults.get("max_crawl_minutes", 60)
    deadline = time.time() + budget_min * 60 if budget_min else None

    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.5)
            if deadline and time.time() > deadline and not stop.is_set():
                slow = [st.name for st, t in zip(states, threads) if t.is_alive()]
                log.warning("Job board crawl hit its %d-minute budget -- moving on. Still running: %s "
                            "(set defaults.max_crawl_minutes in searches.yaml to change; 0 = no limit)",
                            budget_min, ", ".join(slow))
                stop.set()
    except KeyboardInterrupt:
        stop.set()
        log.warning("Interrupted -- stopping job board crawl (jobs found so far are saved)")
        raise

    total_new = sum(st.new for st in states)
    total_existing = sum(st.existing for st in states)
    total_errors = sum(st.failed_searches for st in states)

    for st in states:
        log.info("  %-14s %d/%d searches | %d results -> %d new, %d dupes, %d filtered | "
                 "%d rate-limit pauses, %d failed searches%s",
                 st.name, st.searches_done, st.n_searches, st.total, st.new, st.existing, st.filtered,
                 st.throttles, st.failed_searches,
                 (f" | {st.details_ok} descriptions fetched" if st.name == "linkedin" else "")
                 + (" | STOPPED EARLY" if st.disabled_reason else ""))

    # Final stats
    conn = get_connection()
    db_total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]

    log.info("Full crawl complete: %d new | %d dupes | %d failed searches | %d total in DB",
             total_new, total_existing, total_errors, db_total)

    return {
        "new": total_new,
        "existing": total_existing,
        "errors": total_errors,
        "db_total": db_total,
        "queries": len(searches),
    }


# -- Public entry point ------------------------------------------------------

def run_discovery(cfg: dict | None = None) -> dict:
    """Main entry point for JobSpy-based job discovery.

    Loads search queries and locations from the user's search config YAML,
    then runs a full crawl across all configured job boards.

    Args:
        cfg: Override the search configuration dict. If None, loads from
             the user's searches.yaml file.

    Returns:
        Dict with stats: new, existing, errors, db_total, queries.
    """
    if cfg is None:
        cfg = config.load_search_config()

    if not cfg:
        log.warning("No search configuration found. Run `applypilot init` to create one.")
        return {"new": 0, "existing": 0, "errors": 0, "db_total": 0, "queries": 0}

    proxy = cfg.get("proxy") or os.environ.get("PROXY") or None
    sites = cfg.get("sites") or cfg.get("boards")
    results_per_site = cfg.get("defaults", {}).get("results_per_site", 100)
    hours_old = cfg.get("defaults", {}).get("hours_old", 72)
    tiers = cfg.get("tiers")
    locations = cfg.get("location_labels")

    return _full_crawl(
        search_cfg=cfg,
        tiers=tiers,
        locations=locations,
        sites=sites,
        results_per_site=results_per_site,
        hours_old=hours_old,
        proxy=proxy,
    )
