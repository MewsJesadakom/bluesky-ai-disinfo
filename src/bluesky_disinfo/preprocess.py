"""Clean raw Bluesky posts and draw a monthly stratified sample.

Paper steps 2-3 (preprocessing and sampling):
    * remove duplicates and noise such as URLs,
    * drop posts that are less than 90% English and posts shorter than 150 characters,
    * draw a stratified random sample per month (the paper used 5,000 posts per
      month over 24 months = 120,000 posts).

This demo defaults to 50 posts per month so it runs quickly on a laptop.
Use --sample-per-month 5000 to mirror the paper if you collected enough posts.

English check: the paper does not publish its exact language-detection code, so
this re-implementation uses a transparent character-based rule: among all
alphabetic characters (Unicode category "L*"), the share of Latin-script letters
must be at least 90%. Posts tagged by Bluesky with a language other than English
are also dropped.

Usage:
    python -m bluesky_disinfo.preprocess
    python -m bluesky_disinfo.preprocess --sample-per-month 100 --seed 42
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

logger = logging.getLogger("preprocess")

DEFAULT_INPUT = Path("data/raw/posts.jsonl")
DEFAULT_OUTPUT = Path("data/processed/sampled_posts.csv")

URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")


def strip_urls(text: str) -> str:
    """Remove URLs and collapse repeated whitespace."""
    without_urls = URL_RE.sub(" ", text or "")
    return WHITESPACE_RE.sub(" ", without_urls).strip()


def latin_letter_ratio(text: str) -> float:
    """Share of alphabetic characters that belong to the Latin script (0.0-1.0)."""
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not letters:
        return 0.0
    latin = sum(1 for ch in letters if "LATIN" in unicodedata.name(ch, ""))
    return latin / len(letters)


def is_english(text: str, langs: list[str] | None = None, min_ratio: float = 0.90) -> bool:
    """Return True if the text passes the >= 90% English rule."""
    if langs and not any(str(lang).lower().startswith("en") for lang in langs):
        return False
    return latin_letter_ratio(text) >= min_ratio


def normalize_for_dedup(text: str) -> str:
    """Lower-case, URL-free, whitespace-collapsed text used to detect duplicates."""
    return strip_urls(text).lower()


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated URIs and repeated normalized texts (keep the first occurrence)."""
    df = df.drop_duplicates(subset="uri", keep="first").copy()
    df["_norm"] = df["text"].map(normalize_for_dedup)
    df = df[df["_norm"] != ""].drop_duplicates(subset="_norm", keep="first")
    return df.drop(columns="_norm").reset_index(drop=True)


def clean_posts(
    df: pd.DataFrame,
    min_length: int = 150,
    min_english_ratio: float = 0.90,
) -> pd.DataFrame:
    """Apply deduplication, URL stripping, and the English / length filters."""
    df = df.dropna(subset=["text", "created_at"]).copy()
    df = deduplicate(df)
    df["clean_text"] = df["text"].map(strip_urls)

    langs = df["langs"] if "langs" in df.columns else pd.Series([None] * len(df), index=df.index)
    english_mask = [
        is_english(text, lang if isinstance(lang, list) else None, min_english_ratio)
        for text, lang in zip(df["clean_text"], langs, strict=True)
    ]
    df = df[pd.Series(english_mask, index=df.index, dtype=bool)]
    df = df[df["clean_text"].str.len() >= min_length].copy()

    created = pd.to_datetime(df["created_at"], utc=True, errors="coerce", format="ISO8601")
    df = df[created.notna()].copy()
    df["month"] = created[created.notna()].dt.strftime("%Y-%m")
    return df.reset_index(drop=True)


def stratified_sample_by_month(
    df: pd.DataFrame, sample_per_month: int = 50, seed: int = 42
) -> pd.DataFrame:
    """Randomly sample up to "sample_per_month" posts from each month (reproducible)."""
    if df.empty:
        return df.copy()
    parts = [
        group.sample(n=min(sample_per_month, len(group)), random_state=seed)
        for _, group in df.groupby("month", sort=True)
    ]
    return pd.concat(parts).sort_values(["month", "created_at"]).reset_index(drop=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-length", type=int, default=150)
    parser.add_argument("--min-english-ratio", type=float, default=0.90)
    parser.add_argument(
        "--sample-per-month",
        type=int,
        default=50,
        help="Posts sampled per month (paper: 5,000; demo default: 50).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if not args.input.exists():
        logger.error("Input not found: %s (run collect first)", args.input)
        return 1

    raw = pd.read_json(args.input, lines=True)
    cleaned = clean_posts(raw, args.min_length, args.min_english_ratio)
    sampled = stratified_sample_by_month(cleaned, args.sample_per_month, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(args.output, index=False)
    logger.info(
        "Raw %d -> cleaned %d -> sampled %d posts across %d months -> %s",
        len(raw),
        len(cleaned),
        len(sampled),
        sampled["month"].nunique() if not sampled.empty else 0,
        args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
