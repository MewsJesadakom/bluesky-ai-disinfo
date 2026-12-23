"""Compute monthly rates and correlations, and draw the summary charts.

Paper step 6 (metrics and analysis):
    For each month the study computed
      * AR = AI rate            = share of posts labelled AI-generated,
      * HR = human rate         = 1 - AR,
      * DR = disinformation rate = share of posts labelled as disinformation,
      * PR = persuasion rate    = share of posts with at least one persuasion strategy,
    then growth rates between the first and last month, and Pearson correlation r
    between monthly rates (24 monthly points in the paper). Spearman rho is added
    here as a rank-based check that is less sensitive to outliers.

Important: a correlation between monthly time series is not causation, and two
series that share a trend can look correlated even without a direct link.

Rows whose PCoT labels are missing (failed API calls) are excluded.
Only posts from the paper window (2024-01 to 2025-12 by default) are analysed;
posts outside it (for example a stray 2026-01 post) are logged and skipped.
Use --start-month / --end-month to change the window.

Usage:
    python -m bluesky_disinfo.analyze
"""

# Keep modern type-hint syntax available on the project's supported Python versions.
from __future__ import annotations

# CLI, JSON summary, logging, and filesystem paths.
import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI needed; safe on servers and CI
# These imports must follow matplotlib.use("Agg"), hence the E402 noqa markers.
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats  # noqa: E402

from bluesky_disinfo.pcot_labeler import STRATEGIES  # noqa: E402

logger = logging.getLogger("analyze")

DEFAULT_INPUT = Path("data/processed/labeled_posts.csv")
DEFAULT_MONTHLY = Path("outputs/monthly_metrics.csv")
DEFAULT_SUMMARY = Path("outputs/summary.json")
DEFAULT_CHARTS = Path("outputs/charts")

# CSV round-trips can turn booleans into strings; these tokens count as True.
TRUE_STRINGS = {"true", "1", "yes", "t"}

# Paper study window: January 2024 to December 2025 (24 months).
DEFAULT_START_MONTH = "2024-01"
DEFAULT_END_MONTH = "2025-12"


def to_bool(series: pd.Series) -> pd.Series:
    """Convert CSV booleans (True/False, 'True'/'False', 1/0) to pandas BooleanDtype."""
    if series.dtype == bool:
        return series.astype("boolean")
    return series.map(
        lambda v: pd.NA if pd.isna(v) else str(v).strip().lower() in TRUE_STRINGS
    ).astype("boolean")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise label columns and drop rows without PCoT labels."""
    df = df.copy()
    for col in ["is_ai", "has_disinformation", *STRATEGIES]:
        df[col] = to_bool(df[col])
    before = len(df)
    # Failed API calls leave None labels; those posts cannot enter monthly rates.
    df = df.dropna(subset=["is_ai", "has_disinformation", *STRATEGIES])
    if len(df) < before:
        logger.warning("Dropped %d rows with missing labels", before - len(df))
    df["is_ai"] = df["is_ai"].astype(bool)
    df["has_disinformation"] = df["has_disinformation"].astype(bool)
    for s in STRATEGIES:
        df[s] = df[s].astype(bool)
    # PR counts a post as persuasive if any one of the six strategies is present.
    df["has_persuasion"] = df[STRATEGIES].any(axis=1)
    if "month" not in df.columns:
        created = pd.to_datetime(df["created_at"], utc=True, format="ISO8601")
        df["month"] = created.dt.strftime("%Y-%m")
    return df.reset_index(drop=True)


def filter_month_window(
    df: pd.DataFrame,
    start_month: str = DEFAULT_START_MONTH,
    end_month: str = DEFAULT_END_MONTH,
) -> pd.DataFrame:
    """Keep only rows whose 'month' (YYYY-MM) lies within [start_month, end_month].

    YYYY-MM strings sort chronologically, so plain string comparison is enough.
    """
    for value in (start_month, end_month):
        is_month = (
            len(value) == 7 and value[4] == "-" and value[:4].isdigit() and value[5:].isdigit()
        )
        if not is_month:
            raise ValueError(f"Month must be YYYY-MM, got {value!r}")
    if start_month > end_month:
        raise ValueError(f"start_month {start_month} is after end_month {end_month}")
    months = df["month"].astype(str)
    keep = (months >= start_month) & (months <= end_month)
    if (~keep).any():
        dropped = months[~keep].value_counts().sort_index().to_dict()
        logger.info("Excluded %d posts outside %s..%s: %s",
                    int((~keep).sum()), start_month, end_month, dropped)
    return df[keep].reset_index(drop=True)


def monthly_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """One row per month with counts and AR, HR, DR, PR and per-strategy rates."""
    rows = []
    for month, g in df.groupby("month", sort=True):
        ai = g["is_ai"]
        row = {
            "month": month,
            "n_posts": len(g),
            "n_ai": int(ai.sum()),
            "AR": float(ai.mean()),  # share of posts labelled AI-generated
            "DR": float(g["has_disinformation"].mean()),
            "PR": float(g["has_persuasion"].mean()),
            # Cross-counts used later for growth of AI+disinfo and human+disinfo, etc.
            "ai_disinfo_count": int((ai & g["has_disinformation"]).sum()),
            "human_disinfo_count": int((~ai & g["has_disinformation"]).sum()),
            "ai_persuasion_count": int((ai & g["has_persuasion"]).sum()),
            "human_persuasion_count": int((~ai & g["has_persuasion"]).sum()),
        }
        row["HR"] = 1.0 - row["AR"]  # human rate is the complement of the AI rate
        for s in STRATEGIES:
            row[f"{s}_rate"] = float(g[s].mean())
        rows.append(row)
    cols = ["month", "n_posts", "n_ai", "AR", "HR", "DR", "PR"]
    out = pd.DataFrame(rows)
    # Keep the headline metrics first, then the extra count/strategy columns.
    return out[cols + [c for c in out.columns if c not in cols]] if rows else out


def growth_rate(series: pd.Series) -> float | None:
    """Relative change from the first to the last value: (last - first) / first."""
    series = series.dropna()
    # Division by a zero first value is undefined, so growth is reported as missing.
    if len(series) < 2 or series.iloc[0] == 0:
        return None
    return float((series.iloc[-1] - series.iloc[0]) / series.iloc[0])


def correlation(x: pd.Series, y: pd.Series) -> dict:
    """Pearson r and Spearman rho with two-sided p-values (None if undefined)."""
    # Need at least 3 months and some variation; otherwise r / rho are undefined.
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return {"n": int(len(x)), "pearson_r": None, "pearson_p": None,
                "spearman_rho": None, "spearman_p": None}
    pr = stats.pearsonr(x, y)
    sr = stats.spearmanr(x, y)

    def clean(v: float) -> float | None:
        # NaN is not valid JSON, so store undefined statistics as null.
        return None if pd.isna(v) else round(float(v), 6)

    return {
        "n": int(len(x)),
        "pearson_r": clean(pr.statistic),
        "pearson_p": clean(pr.pvalue),
        "spearman_rho": clean(sr.statistic),
        "spearman_p": clean(sr.pvalue),
    }


def summarize(monthly: pd.DataFrame) -> dict:
    """Correlations of monthly AR with DR, PR and each strategy rate, plus growth rates."""
    summary: dict = {"n_months": int(len(monthly)), "correlations_with_AR": {}, "growth": {}}
    targets = ["DR", "PR"] + [f"{s}_rate" for s in STRATEGIES]
    for t in targets:
        summary["correlations_with_AR"][t] = correlation(monthly["AR"], monthly[t])
    for col in ["AR", "DR", "PR", "n_ai", "ai_disinfo_count", "human_disinfo_count",
                "ai_persuasion_count", "human_persuasion_count"]:
        g = growth_rate(monthly[col])
        summary["growth"][col] = None if g is None else round(g, 4)
    return summary


def plot_monthly_rates(monthly: pd.DataFrame, path: Path) -> None:
    """Line chart of monthly AR, DR, and PR, saved as a PNG."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))
    for col, label in [("AR", "AI rate (AR)"), ("DR", "Disinformation rate (DR)"),
                       ("PR", "Persuasion rate (PR)")]:
        ax.plot(monthly["month"], monthly[col], marker="o", label=label)
    ax.set_xlabel("Month")
    ax.set_ylabel("Share of sampled posts")
    ax.set_ylim(0, 1)  # rates are shares, so the axis is always 0 to 1
    ax.set_title("Monthly AI, disinformation and persuasion rates")
    ax.tick_params(axis="x", rotation=60)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)  # free the figure so a long run does not keep every chart in memory


def plot_strategy_heatmap(monthly: pd.DataFrame, path: Path) -> None:
    """Pearson correlation heatmap among monthly AR, DR, PR, and strategy rates."""
    cols = ["AR", "DR", "PR"] + [f"{s}_rate" for s in STRATEGIES]
    corr = monthly[cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7))
    # annot=True prints the r value in each cell; vlag is a diverging -1..1 palette.
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Pearson correlation of monthly rates")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse analysis output paths and the optional month window."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--monthly-output", type=Path, default=DEFAULT_MONTHLY)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--charts-dir", type=Path, default=DEFAULT_CHARTS)
    parser.add_argument("--start-month", default=DEFAULT_START_MONTH,
                        help="First month (YYYY-MM) to analyse (default: %(default)s)")
    parser.add_argument("--end-month", default=DEFAULT_END_MONTH,
                        help="Last month (YYYY-MM) to analyse (default: %(default)s)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: write monthly metrics, summary JSON, and charts."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if not args.input.exists():
        logger.error("Input not found: %s (run pcot_labeler first)", args.input)
        return 1

    raw = pd.read_csv(args.input)
    df = prepare(raw)
    if df.empty:
        logger.error("No labelled posts to analyse.")
        return 1
    try:
        df = filter_month_window(df, args.start_month, args.end_month)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1
    if df.empty:
        logger.error("No labelled posts inside %s..%s.", args.start_month, args.end_month)
        return 1
    monthly = monthly_metrics(df)
    summary = summarize(monthly)
    summary["n_posts"] = int(len(df))
    summary["month_window"] = {"start": args.start_month, "end": args.end_month}
    # Detect mock inputs so a smoke-test run cannot be mistaken for real findings.
    summary["mock_detection"] = bool((raw.get("detector_model") == "mock").any())
    summary["mock_labels"] = bool(
        raw.get("pcot_reasoning", pd.Series(dtype=str)).astype(str).str.startswith("MOCK").any()
    )

    args.monthly_output.parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(args.monthly_output, index=False)
    args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.charts_dir.mkdir(parents=True, exist_ok=True)
    plot_monthly_rates(monthly, args.charts_dir / "monthly_rates.png")
    plot_strategy_heatmap(monthly, args.charts_dir / "strategy_correlation_heatmap.png")

    if summary["mock_detection"] or summary["mock_labels"]:
        print("WARNING: input contains MOCK detection scores or MOCK labels; "
              "results below are a pipeline smoke test, not findings.")
    print(monthly[["month", "n_posts", "AR", "HR", "DR", "PR"]].round(3).to_string(index=False))
    print("\nCorrelations with monthly AR:")
    print(pd.DataFrame(summary["correlations_with_AR"]).T.to_string())
    logger.info("Wrote %s, %s and charts in %s", args.monthly_output, args.summary_output,
                args.charts_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
