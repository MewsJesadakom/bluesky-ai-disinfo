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

Why this module exists:
    The research question is whether monthly AI rate moves together with
    persuasion and disinformation. This script turns labelled posts into those
    monthly series, correlations, growth rates, and charts.

Important: a correlation between monthly time series is not causation, and two
series that share a trend can look correlated even without a direct link.

Rows whose PCoT labels are missing (failed API calls) are excluded.
Only posts from the paper window (2024-01 to 2025-12 by default) are analysed;
posts outside it (for example a stray 2026-01 post) are logged and skipped.
Use --start-month / --end-month to change the window.

Inputs:
    data/processed/labeled_posts.csv from pcot_labeler.py.

Outputs:
    outputs/monthly_metrics.csv, outputs/summary.json, and PNG charts under
    outputs/charts/. The README demo charts are copies of a small-sample run.

Usage:
    python -m bluesky_disinfo.analyze
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files without opening a GUI window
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

# After a CSV round-trip, booleans may arrive as strings such as "True" or "1".
TRUE_STRINGS = {"true", "1", "yes", "t"}

DEFAULT_START_MONTH = "2024-01"
DEFAULT_END_MONTH = "2025-12"


def to_bool(series: pd.Series) -> pd.Series:
    """Convert a CSV label column into pandas BooleanDtype.

    Why this exists:
        labeled_posts.csv can store True/False, "True"/"False", or 1/0. Monthly
        rates need a consistent boolean type, and missing labels must stay missing
        so they can be dropped rather than counted as False.

    Inputs:
        series: one label column.

    Returns:
        Boolean series that may contain pandas NA for missing values.
    """
    if series.dtype == bool:
        return series.astype("boolean")
    return series.map(
        lambda v: pd.NA if pd.isna(v) else str(v).strip().lower() in TRUE_STRINGS
    ).astype("boolean")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise labels, drop incomplete rows, and add has_persuasion / month.

    Why this exists:
        Failed PCoT calls leave empty labels. Those posts cannot enter AR, DR, or
        PR. PR itself is not stored by the labeler: a post is persuasive if any
        of the six strategies is present.

    Inputs:
        df: labelled posts, including is_ai, has_disinformation, and strategy columns.
        month is used if present; otherwise it is derived from created_at.

    Returns:
        A cleaned DataFrame of fully labelled posts.
    """
    df = df.copy()
    for col in ["is_ai", "has_disinformation", *STRATEGIES]:
        df[col] = to_bool(df[col])
    before = len(df)
    df = df.dropna(subset=["is_ai", "has_disinformation", *STRATEGIES])
    if len(df) < before:
        logger.warning("Dropped %d rows with missing labels", before - len(df))
    df["is_ai"] = df["is_ai"].astype(bool)
    df["has_disinformation"] = df["has_disinformation"].astype(bool)
    for s in STRATEGIES:
        df[s] = df[s].astype(bool)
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
    """Keep posts whose month lies inside the analysis window.

    Why this exists:
        The paper studies January 2024 through December 2025. A stray later post,
        such as 2026-01, would add a 25th month and change the correlations.

    Inputs:
        df: prepared posts with a YYYY-MM "month" column.
        start_month / end_month: inclusive bounds, also YYYY-MM.

    Returns:
        Rows inside the window, with a reset index.

    Raises:
        ValueError: if a bound is not YYYY-MM, or start is after end.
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
    # YYYY-MM strings sort in calendar order, so ordinary string comparison works.
    keep = (months >= start_month) & (months <= end_month)
    if (~keep).any():
        dropped = months[~keep].value_counts().sort_index().to_dict()
        logger.info("Excluded %d posts outside %s..%s: %s",
                    int((~keep).sum()), start_month, end_month, dropped)
    return df[keep].reset_index(drop=True)


def monthly_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate labelled posts into one row of rates per month.

    Why this exists:
        The paper's correlations use monthly series, not individual posts. Each
        month needs AR, HR, DR, PR, per-strategy rates, and a few cross-counts.

    Inputs:
        df: prepared posts inside the analysis window.

    Returns:
        DataFrame with one row per month. Headline columns come first:
        month, n_posts, n_ai, AR, HR, DR, PR.
    """
    rows = []
    for month, g in df.groupby("month", sort=True):
        ai = g["is_ai"]
        row = {
            "month": month,
            "n_posts": len(g),
            "n_ai": int(ai.sum()),
            "AR": float(ai.mean()),
            "DR": float(g["has_disinformation"].mean()),
            "PR": float(g["has_persuasion"].mean()),
            "ai_disinfo_count": int((ai & g["has_disinformation"]).sum()),
            "human_disinfo_count": int((~ai & g["has_disinformation"]).sum()),
            "ai_persuasion_count": int((ai & g["has_persuasion"]).sum()),
            "human_persuasion_count": int((~ai & g["has_persuasion"]).sum()),
        }
        row["HR"] = 1.0 - row["AR"]
        for s in STRATEGIES:
            row[f"{s}_rate"] = float(g[s].mean())
        rows.append(row)
    cols = ["month", "n_posts", "n_ai", "AR", "HR", "DR", "PR"]
    out = pd.DataFrame(rows)
    return out[cols + [c for c in out.columns if c not in cols]] if rows else out


def growth_rate(series: pd.Series) -> float | None:
    """Compute relative change from the first month to the last month.

    Why this exists:
        The paper reports growth as well as correlations. Relative change is
        (last - first) / first.

    Inputs:
        series: a monthly metric in chronological order.

    Returns:
        Growth as a float, or None if there are fewer than two values or the
        first value is 0, because that division is undefined.
    """
    series = series.dropna()
    if len(series) < 2 or series.iloc[0] == 0:
        return None
    return float((series.iloc[-1] - series.iloc[0]) / series.iloc[0])


def correlation(x: pd.Series, y: pd.Series) -> dict:
    """Compute Pearson r and Spearman rho between two monthly series.

    Why this exists:
        Pearson r is the paper's correlation. Spearman rho is added as a
        rank-based check that is less sensitive to one unusual month.

    Inputs:
        x, y: aligned monthly series, typically AR and DR or PR.

    Returns:
        Dict with n, pearson_r, pearson_p, spearman_rho, and spearman_p.
        Statistics are None when there are fewer than 3 months or a series is
        constant, which is what happens for distraction_rate in the demo sample.
    """
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return {"n": int(len(x)), "pearson_r": None, "pearson_p": None,
                "spearman_rho": None, "spearman_p": None}
    pr = stats.pearsonr(x, y)
    sr = stats.spearmanr(x, y)

    def clean(v: float) -> float | None:
        # JSON cannot store NaN, so undefined statistics become null in summary.json.
        return None if pd.isna(v) else round(float(v), 6)

    return {
        "n": int(len(x)),
        "pearson_r": clean(pr.statistic),
        "pearson_p": clean(pr.pvalue),
        "spearman_rho": clean(sr.statistic),
        "spearman_p": clean(sr.pvalue),
    }


def summarize(monthly: pd.DataFrame) -> dict:
    """Build the JSON summary of correlations with AR and growth rates.

    Inputs:
        monthly: output of monthly_metrics.

    Returns:
        Dict with n_months, correlations_with_AR for DR, PR, and each strategy
        rate, plus growth for the headline rates and cross-counts.
    """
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
    """Save a line chart of monthly AR, DR, and PR.

    Why this exists:
        A table of 24 months is hard to scan. The chart shows whether the three
        headline rates move together over time.

    Inputs:
        monthly: monthly metrics table.
        path: PNG destination.
    """
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))
    for col, label in [("AR", "AI rate (AR)"), ("DR", "Disinformation rate (DR)"),
                       ("PR", "Persuasion rate (PR)")]:
        ax.plot(monthly["month"], monthly[col], marker="o", label=label)
    ax.set_xlabel("Month")
    ax.set_ylabel("Share of sampled posts")
    ax.set_ylim(0, 1)
    ax.set_title("Monthly AI, disinformation and persuasion rates")
    ax.tick_params(axis="x", rotation=60)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_strategy_heatmap(monthly: pd.DataFrame, path: Path) -> None:
    """Save a Pearson correlation heatmap of monthly rates.

    Why this exists:
        The paper reports correlations among monthly rates. A heatmap shows AR,
        DR, PR, and each strategy rate against each other. A constant series,
        such as distraction_rate in the demo, appears as a blank row and column.

    Inputs:
        monthly: monthly metrics table.
        path: PNG destination.
    """
    cols = ["AR", "DR", "PR"] + [f"{s}_rate" for s in STRATEGIES]
    corr = monthly[cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7))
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
    """Compute monthly metrics, correlations, and charts from labelled posts.

    Why this exists:
        This is the last pipeline step. It produces the files and figures a
        reader uses to inspect the demo run.

    Inputs:
        argv: optional CLI arguments. Reads labeled_posts.csv by default.

    Returns:
        0 on success; 1 if the input is missing, no labelled posts remain, the
        month window is invalid, or no posts fall inside the window.

    Outputs:
        monthly_metrics.csv, summary.json, and two PNG charts. If the input
        contains mock detector scores or MOCK labels, a warning is printed so
        those numbers are not treated as findings.
    """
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
