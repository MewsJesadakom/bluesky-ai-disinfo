"""Collect public Bluesky posts that match political keywords.

Paper step 1 (data collection):
    The JCSSE 2026 study queried the official Bluesky API with political keywords
    taken from the EZ-STANCE dataset (e.g. "government", "republican", "democracy")
    plus candidate names ("trump", "biden", "kamala harris"), covering
    January 2024 - December 2025.

Why this module exists:
    Later monthly rates are only meaningful if every month in the study window
    has posts. A single search over the whole date range would over-represent
    recent months, because Bluesky returns the latest matches first. This script
    therefore searches each (keyword, month) pair separately and round-robins
    across those streams until the requested post limit is reached.

What this script does:
    * Calls app.bsky.feed.searchPosts and follows the "cursor" for pagination.
    * Splits the requested date range into calendar months and queries each
      (keyword, month) pair separately, so every month is represented.
    * Tries public hosts without login first. As of 2026-12-20 a request from the
      test machine to public.api.bsky.app returned HTTP 403 while api.bsky.app
      answered without authentication. If every public host refuses the request
      and BSKY_HANDLE / BSKY_APP_PASSWORD are set, the script logs in with an
      app password and retries through the PDS.
    * Backs off politely on HTTP 429 / 5xx responses.

Inputs:
    CLI flags for keywords, date window, post limit, output path, and delay.
    Optional BSKY_HANDLE and BSKY_APP_PASSWORD from the environment or .env.

Outputs:
    data/raw/posts.jsonl by default. Each line is one public post record with
    URI, timestamps, text, language tags, and the matching keyword. Author
    handles and profile data are not stored. The file is git-ignored.

Usage:
    python -m bluesky_disinfo.collect --limit 200
    python -m bluesky_disinfo.collect --keywords trump,biden --since 2025-01-01 --until 2025-06-30
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

logger = logging.getLogger("collect")

# Defaults match the paper's keyword list and January 2024 - December 2025 window.
DEFAULT_KEYWORDS = ["government", "republican", "democracy", "trump", "biden", "kamala harris"]
DEFAULT_SINCE = "2024-01-01"
DEFAULT_UNTIL = "2025-12-31"  # inclusive end date, same window as the paper
DEFAULT_OUTPUT = Path("data/raw/posts.jsonl")

# XRPC paths: searchPosts finds public posts; createSession is used only if login is needed.
SEARCH_PATH = "/xrpc/app.bsky.feed.searchPosts"
SESSION_PATH = "/xrpc/com.atproto.server.createSession"
# api.bsky.app answered unauthenticated search on the test machine.
# public.api.bsky.app is kept as the fallback host.
PUBLIC_HOSTS = ["https://api.bsky.app", "https://public.api.bsky.app"]
PDS_HOST = "https://bsky.social"
MAX_PAGE_SIZE = 100  # searchPosts accepts at most 100 results per page
USER_AGENT = "bluesky-ai-disinfo/0.1 (research portfolio re-implementation)"


class AuthRequiredError(RuntimeError):
    """Raised when Bluesky refuses search and the script cannot authenticate.

    Why this exists:
        Collection should fail loudly when every host rejects the request and no
        app password is configured, instead of writing an empty file that looks
        like a successful run.
    """


@dataclass
class SearchClient:
    """HTTP client for Bluesky post search, with host fallback and retry/backoff.

    Why this exists:
        Public Bluesky hosts are not equally reachable, and search can fail with
        temporary 403, 429, or 5xx responses. This class keeps one session, tries
        hosts in order, waits between calls, and logs in only after unauthenticated
        search has failed.

    Fields:
        session: reused requests session.
        hosts: candidate base URLs, reordered so a working host is tried first.
        token: access JWT after a successful login; None before that.
        handle / app_password: optional Bluesky app-password credentials.
        request_delay_s: pause after each successful search.
        max_retries: attempts per host for network errors and retryable statuses.
        forbidden_retries: extra 403 retries before giving up on a host.
        timeout_s: per-request timeout.
    """

    session: requests.Session
    hosts: list[str]
    token: str | None = None
    handle: str | None = None
    app_password: str | None = None
    request_delay_s: float = 0.5
    max_retries: int = 5
    forbidden_retries: int = 2  # extra backoff retries on HTTP 403 before switching host
    timeout_s: float = 30.0

    def login(self) -> bool:
        """Create a Bluesky session with an app password.

        Why this exists:
            Some networks cannot use the public search hosts. Login is a last
            resort so collection can continue through the user's PDS.

        Inputs:
            Uses self.handle and self.app_password. Both must be set.

        Returns:
            True if createSession succeeded and self.token was stored.
            False if credentials are missing or the server rejected login.

        Side effects:
            On success, self.hosts is rewritten so later searches go to the PDS first.
        """
        if not (self.handle and self.app_password):
            return False
        # App passwords are scoped tokens. The account's main password is never used.
        resp = self.session.post(
            PDS_HOST + SESSION_PATH,
            json={"identifier": self.handle, "password": self.app_password},
            timeout=self.timeout_s,
        )
        if resp.status_code != 200:
            logger.error("Bluesky login failed with HTTP %s", resp.status_code)
            return False
        self.token = resp.json()["accessJwt"]
        self.hosts = [PDS_HOST] + [h for h in self.hosts if h != PDS_HOST]
        logger.info("Logged in to Bluesky as %s", self.handle)
        return True

    def search(self, params: dict) -> dict:
        """Run one searchPosts request and return the decoded JSON body.

        Why this exists:
            collect_posts needs a single call that hides host fallback, retries,
            and optional login. Callers pass query parameters and receive posts
            plus an optional pagination cursor.

        Inputs:
            params: searchPosts query fields such as q, limit, since, until, cursor.

        Returns:
            The JSON object from a successful search, typically containing
            "posts" and optionally "cursor".

        Raises:
            AuthRequiredError: every host refused the request and login failed
            or was not configured.
            requests.HTTPError: a non-retryable unexpected HTTP status.
        """
        last_status: int | None = None
        # Iterate a snapshot: a 200 response moves the winning host to the front.
        for host in list(self.hosts):
            for attempt in range(self.max_retries):
                headers = {"User-Agent": USER_AGENT}
                if self.token and host == PDS_HOST:
                    headers["Authorization"] = f"Bearer {self.token}"
                try:
                    resp = self.session.get(
                        host + SEARCH_PATH, params=params, headers=headers, timeout=self.timeout_s
                    )
                except requests.RequestException as exc:
                    wait = 2**attempt
                    logger.warning("Network error on %s (%s); retrying in %ss", host, exc, wait)
                    time.sleep(wait)
                    continue

                if resp.status_code == 200:
                    # Pause even after success so a long collect stays polite to the public API.
                    time.sleep(self.request_delay_s)
                    self.hosts.remove(host)
                    self.hosts.insert(0, host)
                    return resp.json()

                last_status = resp.status_code
                # 429 means "slow down"; 5xx means the server failed temporarily.
                if resp.status_code == 429 or resp.status_code >= 500:
                    retry_after = resp.headers.get("Retry-After")
                    has_retry = bool(retry_after) and retry_after.isdigit()
                    wait = float(retry_after) if has_retry else 2**attempt
                    logger.warning(
                        "HTTP %s from %s; backing off %.0fs", resp.status_code, host, wait
                    )
                    time.sleep(wait)
                    continue
                if resp.status_code == 403 and attempt < self.forbidden_retries:
                    # A 403 is sometimes temporary load limiting, so retry before switching host.
                    wait = 2 ** (attempt + 1)
                    logger.warning("HTTP 403 from %s; backing off %ss before retry", host, wait)
                    time.sleep(wait)
                    continue
                if resp.status_code in (401, 403):
                    logger.info("HTTP %s from %s; trying next host", resp.status_code, host)
                    break
                resp.raise_for_status()

        # Unauthenticated search failed on every host. Try one login, then search again.
        if self.token is None and self.login():
            return self.search(params)
        raise AuthRequiredError(
            f"Bluesky search refused the request (last HTTP status: {last_status}). "
            "Set BSKY_HANDLE and BSKY_APP_PASSWORD in .env (use an app password) and retry."
        )


def month_windows(since: date, until: date) -> Iterator[tuple[str, datetime, datetime]]:
    """Split an inclusive date range into per-month search windows.

    Why this exists:
        Monthly stratified sampling later needs posts from each calendar month.
        Searching one month at a time prevents the latest month from filling the
        whole limit.

    Inputs:
        since: first calendar day to include.
        until: last calendar day to include.

    Yields:
        Tuples of (YYYY-MM, start, end). start is inclusive and end is exclusive,
        matching the searchPosts "since" / "until" parameters. The first window
        may start after the 1st if --since is mid-month; the last window is
        clipped so it does not run past --until.
    """
    cursor = since.replace(day=1)
    # searchPosts treats "until" as exclusive, so the exclusive end is the day after `until`.
    final_end = datetime.combine(until + timedelta(days=1), datetime.min.time(), tzinfo=UTC)
    while cursor <= until:
        # Adding 4 days from the 28th always lands in the next month, regardless of month length.
        next_month = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        start = datetime.combine(max(cursor, since), datetime.min.time(), tzinfo=UTC)
        end = min(datetime.combine(next_month, datetime.min.time(), tzinfo=UTC), final_end)
        yield cursor.strftime("%Y-%m"), start, end
        cursor = next_month


def post_to_record(post: dict, keyword: str) -> dict | None:
    """Convert one Bluesky search hit into the small public record this pipeline stores.

    Why this exists:
        The raw API object includes author profile fields that this project does
        not need. Keeping a short record reduces privacy risk and makes later
        CSV steps simpler.

    Inputs:
        post: one item from searchPosts["posts"].
        keyword: the query that retrieved this post, stored for later inspection.

    Returns:
        A dict with uri, created_at, indexed_at, text, langs, and keyword.
        None if the post has no usable text, because empty posts cannot be labelled.
    """
    record = post.get("record") or {}
    text = (record.get("text") or "").strip()
    if not text:
        return None
    return {
        "uri": post.get("uri"),
        "created_at": record.get("createdAt"),
        "indexed_at": post.get("indexedAt"),
        "text": text,
        "langs": record.get("langs") or [],
        "keyword": keyword,
    }


def collect_posts(
    client: SearchClient,
    keywords: list[str],
    limit: int,
    since: date,
    until: date,
) -> list[dict]:
    """Collect up to `limit` posts, spread across keywords and months.

    Why this exists:
        A demo with a few hundred posts still needs every month represented.
        Round-robin over (month, keyword) streams, with a small page size, keeps
        one popular keyword or one recent month from consuming the whole limit.

    Inputs:
        client: SearchClient used for every searchPosts call.
        keywords: query strings, searched separately.
        limit: maximum number of unique posts to keep.
        since / until: inclusive date bounds.

    Returns:
        A list of post records from post_to_record. The same URI is kept only
        once, even if several keywords match it. If search is refused after some
        posts were already collected, the partial list is returned.
    """
    windows = list(month_windows(since, until))
    # Month-major order: finish one pass over January keywords before moving on, and so on.
    tasks = [(month, start, end, kw) for month, start, end in windows for kw in keywords]
    cursors: dict[tuple[str, str], str | None] = {}
    exhausted: set[tuple[str, str]] = set()
    seen: set[str] = set()
    results: list[dict] = []
    # Ask each stream for a fair share of the limit, but never more than one API page.
    # -(-limit // n) is ceiling division, so 200 posts over 144 tasks still requests 2.
    per_request = max(1, min(MAX_PAGE_SIZE, -(-limit // max(1, len(tasks)))))

    while len(results) < limit and len(exhausted) < len(tasks):
        for month, start, end, kw in tasks:
            key = (month, kw)
            if key in exhausted or len(results) >= limit:
                continue
            params = {
                "q": kw,
                "limit": per_request,
                "sort": "latest",
                # Bluesky expects a trailing Z rather than +00:00 in these timestamps.
                "since": start.isoformat().replace("+00:00", "Z"),
                "until": end.isoformat().replace("+00:00", "Z"),
            }
            if cursors.get(key):
                params["cursor"] = cursors[key]
            try:
                data = client.search(params)
            except AuthRequiredError:
                if results:
                    logger.warning(
                        "Search refused midway; keeping the %d posts collected so far", len(results)
                    )
                    return results
                raise
            posts = data.get("posts", [])
            cursor = data.get("cursor")
            if cursor and posts:
                cursors[key] = cursor
            else:
                # No cursor, or an empty page, means this month/keyword stream is finished.
                exhausted.add(key)
            for post in posts:
                rec = post_to_record(post, kw)
                if rec is None or rec["uri"] in seen:
                    continue
                seen.add(rec["uri"])
                results.append(rec)
                if len(results) >= limit:
                    break
    return results


def write_jsonl(records: list[dict], path: Path) -> None:
    """Write collected records as JSON Lines.

    Why this exists:
        JSONL is easy to append conceptually, inspect line by line, and reload
        with pandas.read_json(..., lines=True) in preprocess.py.

    Inputs:
        records: list of post dicts from collect_posts.
        path: destination file. Parent directories are created if needed.

    Outputs:
        Overwrites `path` with one JSON object per line. Non-ASCII post text is
        kept as UTF-8 rather than escaped.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse collection CLI flags.

    Inputs:
        argv: optional argument list. None means read sys.argv, which is the
        normal CLI path. Tests can pass a list instead.

    Returns:
        Namespace with keywords, limit, since, until, output, and delay.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--keywords",
        default=",".join(DEFAULT_KEYWORDS),
        help="Comma-separated search keywords (default: EZ-STANCE politics + candidate names).",
    )
    parser.add_argument("--limit", type=int, default=200, help="Maximum posts to collect.")
    parser.add_argument("--since", default=DEFAULT_SINCE, help="Start date YYYY-MM-DD (inclusive).")
    parser.add_argument("--until", default=DEFAULT_UNTIL, help="End date YYYY-MM-DD (inclusive).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--delay", type=float, default=0.5, help="Seconds to wait between successful requests."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Collect posts and write the raw JSONL file.

    Why this exists:
        This is the first pipeline step. Everything later depends on a local
        file of public posts covering the requested months.

    Inputs:
        argv: optional CLI arguments. Also reads .env for optional Bluesky login.

    Returns:
        0 on success, 1 if search requires authentication that is not configured,
        2 if --since is after --until.

    Outputs:
        Writes the JSONL file named by --output and logs how many posts and
        which months were collected.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv()
    args = parse_args(argv)
    keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]
    since = date.fromisoformat(args.since)
    until = date.fromisoformat(args.until)
    if since > until:
        logger.error("--since must be on or before --until")
        return 2

    client = SearchClient(
        session=requests.Session(),
        hosts=list(PUBLIC_HOSTS),
        handle=os.getenv("BSKY_HANDLE") or None,
        app_password=os.getenv("BSKY_APP_PASSWORD") or None,
        request_delay_s=args.delay,
    )
    try:
        records = collect_posts(client, keywords, args.limit, since, until)
    except AuthRequiredError as exc:
        logger.error("%s", exc)
        return 1

    write_jsonl(records, args.output)
    months = sorted({(r["created_at"] or "")[:7] for r in records})
    logger.info("Wrote %d posts to %s (months: %s)", len(records), args.output, ", ".join(months))
    return 0


if __name__ == "__main__":
    sys.exit(main())
