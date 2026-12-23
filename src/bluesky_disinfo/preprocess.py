"""Clean raw Bluesky posts and draw a monthly stratified sample.

Paper steps 2-3 (preprocessing and sampling):
    * remove duplicates and noise such as URLs,
    * drop posts that are less than 90% English and posts shorter than 150 characters,
    * draw a stratified random sample per month (the paper used 5,000 posts per
      month over 24 months = 120,000 posts).

Why this module exists:
    Raw search hits include duplicates, links, short posts, and non-English text.
    OSM-Det and the PCoT labeler should see comparable English posts. Sampling
    the same number of posts from each month also keeps later monthly rates from
    being dominated by whichever month happened to return more search hits.

This demo defaults to 50 posts per month so it runs quickly on a laptop.
Use --sample-per-month 5000 to mirror the paper if you collected enough posts.
The published README charts used a smaller labelled sample: 3 posts per month.

English check: the paper does not publish its exact language-detection code, so
this re-implementation uses a transparent character-based rule: among all
alphabetic characters (Unicode category "L*"), the share of Latin-script letters
must be at least 90%. Posts tagged by Bluesky with a language other than English
are also dropped.

Inputs:
    data/raw/posts.jsonl from collect.py, unless --input is set.

Outputs:
    data/processed/sampled_posts.csv with cleaned text and a YYYY-MM month column.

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

# URLs are treated as noise: they add length without adding the political text being studied.
URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")


def strip_urls(text: str) -> str:
    """Remove URLs and collapse leftover whitespace.

    Why this exists:
        The paper drops URL noise before measuring length and language. Leaving
        links in place would let a short post pass the 150-character filter just
        because it contains a long URL.

    Inputs:
        text: original post text. None-like empty values are treated as "".

    Returns:
        The same text with http(s) and www. links replaced by spaces, repeated
        whitespace collapsed, and ends stripped.
    """
    without_urls = URL_RE.sub(" ", text or "")
    return WHITESPACE_RE.sub(" ", without_urls).strip()


def latin_letter_ratio(text: str) -> float:
    """Measure what share of letters in `text` belong to the Latin script.

    Why this exists:
        The paper requires posts that are at least 90% English, but it does not
        publish the detector. Counting Latin letters is a transparent stand-in:
        English uses Latin letters, while Thai, for example, does not.

    Inputs:
        text: usually the URL-stripped post.

    Returns:
        A float from 0.0 to 1.0. Posts with no letters return 0.0, because they
        cannot satisfy a 90% letter-share rule.
    """
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    if not letters:
        return 0.0
    # Unicode names Latin letters with "LATIN ..."; Thai names do not contain that word.
    latin = sum(1 for ch in letters if "LATIN" in unicodedata.name(ch, ""))
    return latin / len(letters)


def is_english(text: str, langs: list[str] | None = None, min_ratio: float = 0.90) -> bool:
    """Decide whether a post passes the English filter.

    Why this exists:
        Mixing languages would make OSM-Det and the English PCoT prompt less
        comparable to the paper, which studied English posts.

    Inputs:
        text: cleaned post text.
        langs: optional Bluesky language tags, such as ["en"] or ["ja"].
        min_ratio: minimum Latin-letter share; paper rule is 0.90.

    Returns:
        False if Bluesky tagged the post and none of the tags start with "en".
        Otherwise True only when latin_letter_ratio(text) is at least min_ratio.
    """
    if langs and not any(str(lang).lower().startswith("en") for lang in langs):
        return False
    return latin_letter_ratio(text) >= min_ratio


def normalize_for_dedup(text: str) -> str:
    """Build a comparison key so near-duplicate posts can be dropped.

    Why this exists:
        The same message is often copied with different capitalization or a
        tracking URL. Comparing raw text would keep those copies as separate posts.

    Inputs:
        text: original post text.

    Returns:
        Lower-cased, URL-stripped, whitespace-collapsed text.
    """
    return strip_urls(text).lower()


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated posts, keeping the first occurrence.

    Why this exists:
        Collection can see the same URI twice, and different URIs can carry the
        same text. Duplicates would inflate monthly counts and bias the sample.

    Inputs:
        df: table with at least "uri" and "text" columns.

    Returns:
        A new DataFrame without repeated URIs, without empty normalized text,
        and without repeated normalized texts. Row order of first occurrences
        is preserved, and the index is reset.
    """
    df = df.drop_duplicates(subset="uri", keep="first").copy()
    df["_norm"] = df["text"].map(normalize_for_dedup)
    df = df[df["_norm"] != ""].drop_duplicates(subset="_norm", keep="first")
    return df.drop(columns="_norm").reset_index(drop=True)


def clean_posts(
    df: pd.DataFrame,
    min_length: int = 150,
    min_english_ratio: float = 0.90,
) -> pd.DataFrame:
    """Apply the paper's cleaning filters and attach a month label.

    Why this exists:
        Detection and labelling should run on unique, English, sufficiently long
        posts. The month column is required later for stratified sampling and
        for monthly AR / DR / PR.

    Inputs:
        df: raw collected posts. Expected columns include text and created_at;
        langs is used when present.
        min_length: minimum cleaned-text length; paper default 150.
        min_english_ratio: minimum Latin-letter share; paper default 0.90.

    Returns:
        A cleaned DataFrame with original columns plus clean_text and month
        (YYYY-MM). Rows missing text, timestamps, English, or length are gone.
    """
    df = df.dropna(subset=["text", "created_at"]).copy()
    df = deduplicate(df)
    # Keep the original text for audit, and store the URL-stripped version for the models.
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
    """Draw a reproducible random sample of up to N posts from each month.

    Why this exists:
        The paper sampled 5,000 posts per month so each month contributes equally
        to the rates. This function does the same stratification with a smaller
        default so a laptop demo can finish quickly.

    Inputs:
        df: cleaned posts with a "month" column.
        sample_per_month: cap per month. If a month has fewer posts, all are kept.
        seed: random seed so the same input produces the same sample.

    Returns:
        Sampled rows sorted by month and created_at. An empty input returns an
        empty copy.
    """
    if df.empty:
        return df.copy()
    parts = [
        group.sample(n=min(sample_per_month, len(group)), random_state=seed)
        for _, group in df.groupby("month", sort=True)
    ]
    return pd.concat(parts).sort_values(["month", "created_at"]).reset_index(drop=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse cleaning and sampling CLI flags.

    Returns:
        Namespace with input/output paths, length and English thresholds,
        sample_per_month, and seed.
    """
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
    """Clean raw posts and write the monthly sample CSV.

    Why this exists:
        detect_ai.py expects a sampled table, not the raw JSONL dump.

    Inputs:
        argv: optional CLI arguments. Reads --input JSONL produced by collect.py.

    Returns:
        0 on success, 1 if the input file is missing.

    Outputs:
        Writes --output CSV and logs how many posts survived cleaning and sampling.
    """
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
