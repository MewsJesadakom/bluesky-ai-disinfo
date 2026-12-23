"""Collect public Bluesky posts that match political keywords.

Paper step 1 (data collection):
    The JCSSE 2026 study queried the official Bluesky API with political keywords
    taken from the EZ-STANCE dataset (e.g. "government", "republican", "democracy")
    plus candidate names ("trump", "biden", "kamala harris"), covering
    January 2024 - December 2025.

What this script does:
    * Calls app.bsky.feed.searchPosts and follows the "cursor" for pagination.
    * Splits the requested date range into calendar months and queries each
      (keyword, month) pair separately, so every month is represented. This makes
      the later monthly stratified sampling meaningful even for a small demo.
    * Tries public hosts without login first. As of 2026-12-20 a request from our
      test machine to public.api.bsky.app returned HTTP 403 while api.bsky.app
      answered without authentication. If every public host refuses the request
      and BSKY_HANDLE / BSKY_APP_PASSWORD are set, the script logs in with an
      app password and retries through the PDS.
    * Backs off politely on HTTP 429 / 5xx responses.

Only public post fields are stored (URI, timestamps, text, language tags).
The raw output data/raw/posts.jsonl is git-ignored.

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

DEFAULT_KEYWORDS = ["government", "republican", "democracy", "trump", "biden", "kamala harris"]
DEFAULT_SINCE = "2024-01-01"
DEFAULT_UNTIL = "2025-12-31"  # inclusive end date, same window as the paper
DEFAULT_OUTPUT = Path("data/raw/posts.jsonl")

SEARCH_PATH = "/xrpc/app.bsky.feed.searchPosts"
SESSION_PATH = "/xrpc/com.atproto.server.createSession"
PUBLIC_HOSTS = ["https://api.bsky.app", "https://public.api.bsky.app"]
PDS_HOST = "https://bsky.social"
MAX_PAGE_SIZE = 100  # searchPosts accepts at most 100 results per page
USER_AGENT = "bluesky-ai-disinfo/0.1 (research portfolio re-implementation)"


class AuthRequiredError(RuntimeError):
    """Raised when the API refuses unauthenticated search and no login is configured."""


@dataclass
class SearchClient:
    """Minimal HTTP client for Bluesky post search with host fallback and backoff."""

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
        """Create a session with an app password. Returns True on success."""
        if not (self.handle and self.app_password):
            return False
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
        """Run one search request, trying hosts in order and retrying transient errors."""
        last_status: int | None = None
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
                    time.sleep(self.request_delay_s)
                    # Remember the host that worked so later calls go straight to it.
                    self.hosts.remove(host)
                    self.hosts.insert(0, host)
                    return resp.json()

                last_status = resp.status_code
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
                    # Bluesky sometimes answers 403 as temporary load limiting.
                    wait = 2 ** (attempt + 1)
                    logger.warning("HTTP 403 from %s; backing off %ss before retry", host, wait)
                    time.sleep(wait)
                    continue
                if resp.status_code in (401, 403):
                    logger.info("HTTP %s from %s; trying next host", resp.status_code, host)
                    break
                resp.raise_for_status()

        # No host accepted the unauthenticated request: try logging in once.
        if self.token is None and self.login():
            return self.search(params)
        raise AuthRequiredError(
            f"Bluesky search refused the request (last HTTP status: {last_status}). "
            "Set BSKY_HANDLE and BSKY_APP_PASSWORD in .env (use an app password) and retry."
        )


def month_windows(since: date, until: date) -> Iterator[tuple[str, datetime, datetime]]:
    """Yield (YYYY-MM, start, end) windows covering [since, until] (until inclusive).

    "end" is exclusive, matching the "until" parameter of searchPosts.
    """
    cursor = since.replace(day=1)
    final_end = datetime.combine(until + timedelta(days=1), datetime.min.time(), tzinfo=UTC)
    while cursor <= until:
        next_month = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        start = datetime.combine(max(cursor, since), datetime.min.time(), tzinfo=UTC)
        end = min(datetime.combine(next_month, datetime.min.time(), tzinfo=UTC), final_end)
        yield cursor.strftime("%Y-%m"), start, end
        cursor = next_month


def post_to_record(post: dict, keyword: str) -> dict | None:
    """Keep only the public fields the pipeline needs. Returns None for empty posts."""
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
    """Collect up to "limit" posts, spread over keywords and months (round-robin)."""
    windows = list(month_windows(since, until))
    # One unit of work per (month, keyword); iterate month-major so months fill evenly.
    tasks = [(month, start, end, kw) for month, start, end in windows for kw in keywords]
    cursors: dict[tuple[str, str], str | None] = {}
    exhausted: set[tuple[str, str]] = set()
    seen: set[str] = set()
    results: list[dict] = []
    # Per request, ask for a fair share but never more than one page.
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
