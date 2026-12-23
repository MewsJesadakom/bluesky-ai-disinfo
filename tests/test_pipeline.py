"""Unit tests for the bluesky-ai-disinfo pipeline.

Why these tests exist:
    CI must prove the cleaning rules, schema checks, metric formulas, and CLI
    defaults without calling Bluesky, downloading OSM-Det, or spending LLM API
    credit. Each test uses a tiny in-memory table or a temporary directory.

These tests do not measure detector accuracy or reproduce the paper's numbers.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from pydantic import ValidationError

from bluesky_disinfo import analyze, detect_ai, pcot_labeler, preprocess
from bluesky_disinfo.collect import month_windows, post_to_record
from bluesky_disinfo.pcot_labeler import PCoTLabel, PersuasionStrategies

# Shared English fixture: long enough to pass the 150-character cleaning rule.
LONG_EN = (
    "The government announced a new policy today and many citizens are debating whether "
    "democracy is being respected by the republican leadership in this long discussion."
)


# ---------------------------------------------------------------- preprocessing
def test_strip_urls_removes_links_and_collapses_whitespace():
    """URL stripping should leave readable words and drop both http and www links."""
    text = "Read   this https://example.com/a?b=1 and www.example.org/x  now"
    assert preprocess.strip_urls(text) == "Read this and now"


def test_english_filter_accepts_english_and_rejects_other_scripts():
    """Keep Latin-script English; drop Thai posts and posts tagged as non-English."""
    assert preprocess.is_english(LONG_EN)
    thai = "รัฐบาลประกาศนโยบายใหม่ในวันนี้และประชาชนจำนวนมากกำลังถกเถียงกันเรื่องประชาธิปไตย"
    assert not preprocess.is_english(thai)
    mixed = "democracy ประชาธิปไตย รัฐบาล นโยบาย ประชาชน ประเทศ"
    assert not preprocess.is_english(mixed)
    # A Bluesky language tag other than English overrides the character-based check.
    assert not preprocess.is_english(LONG_EN, langs=["ja"])


def _raw_frame() -> pd.DataFrame:
    """Build a tiny raw table that exercises every cleaning filter.

    Rows:
        a: valid January English post
        duplicate of a by URI
        b: same text as a after case/URL normalisation
        c: too short
        d: long Thai post
        e: valid February English post
    """
    short = "Too short to keep."
    rows = [
        {"uri": "a", "created_at": "2024-01-05T10:00:00Z", "text": LONG_EN, "langs": ["en"]},
        {"uri": "a", "created_at": "2024-01-05T10:00:00Z", "text": LONG_EN, "langs": ["en"]},
        {"uri": "b", "created_at": "2024-01-06T10:00:00Z",
         "text": LONG_EN.upper() + " https://t.co/abc", "langs": ["en"]},
        {"uri": "c", "created_at": "2024-01-07T10:00:00Z", "text": short, "langs": ["en"]},
        {"uri": "d", "created_at": "2024-02-01T10:00:00Z",
         "text": "รัฐบาลประกาศนโยบายใหม่ในวันนี้ " * 8, "langs": []},
        {"uri": "e", "created_at": "2024-02-03T10:00:00Z",
         "text": "Another long post about the election campaign and the voters who will decide "
                 "the future of the country in November according to several national polls "
                 "published this week.",
         "langs": ["en"]},
    ]
    return pd.DataFrame(rows)


def test_deduplicate_by_uri_and_normalized_text():
    """Dedup should drop the repeated URI and the case/URL copy, and keep first occurrences."""
    deduped = preprocess.deduplicate(_raw_frame())
    assert list(deduped["uri"]) == ["a", "c", "d", "e"]


def test_length_filter_drops_posts_shorter_than_150_chars():
    """The paper's length rule should remove short posts after URL stripping."""
    cleaned = preprocess.clean_posts(_raw_frame(), min_length=150)
    assert "c" not in set(cleaned["uri"])
    assert (cleaned["clean_text"].str.len() >= 150).all()


def test_clean_posts_applies_all_filters_and_assigns_month():
    """After all filters, only the two valid English posts should remain, with YYYY-MM months."""
    cleaned = preprocess.clean_posts(_raw_frame())
    assert set(cleaned["uri"]) == {"a", "e"}
    months = dict(zip(cleaned["uri"], cleaned["month"], strict=True))
    assert months == {"a": "2024-01", "e": "2024-02"}


def test_stratified_sampling_caps_each_month_and_is_reproducible():
    """Monthly sampling should cap each month and return the same rows for the same seed."""
    df = pd.DataFrame(
        {
            "uri": [f"p{i}" for i in range(30)],
            "month": ["2024-01"] * 20 + ["2024-02"] * 10,
            "created_at": [f"2024-01-01T00:00:{i:02d}Z" for i in range(30)],
        }
    )
    s1 = preprocess.stratified_sample_by_month(df, sample_per_month=5, seed=42)
    s2 = preprocess.stratified_sample_by_month(df, sample_per_month=5, seed=42)
    assert s1.groupby("month").size().to_dict() == {"2024-01": 5, "2024-02": 5}
    pd.testing.assert_frame_equal(s1, s2)


# ---------------------------------------------------------------- collection helpers
def test_month_windows_cover_range_inclusive():
    """A mid-month start through March should yield three windows and an exclusive April end."""
    from datetime import date

    windows = list(month_windows(date(2024, 1, 15), date(2024, 3, 31)))
    assert [w[0] for w in windows] == ["2024-01", "2024-02", "2024-03"]
    assert windows[0][1].date() == date(2024, 1, 15)
    assert windows[-1][2].date() == date(2024, 4, 1)


def test_post_to_record_keeps_public_fields_only():
    """Collection records should keep public post fields and drop author handles."""
    post = {
        "uri": "at://did/app.bsky.feed.post/1",
        "indexedAt": "2024-05-01T00:00:00Z",
        "author": {"handle": "someone.bsky.social"},
        "record": {"text": " hello ", "createdAt": "2024-05-01T00:00:00Z", "langs": ["en"]},
    }
    rec = post_to_record(post, "democracy")
    assert rec["text"] == "hello"
    assert rec["keyword"] == "democracy"
    assert "author" not in rec
    assert post_to_record({"record": {"text": ""}}, "x") is None


# ---------------------------------------------------------------- detection
def test_mock_detector_is_deterministic_and_threshold_sweep_counts():
    """Mock scores must be stable, and the sweep table must count posts above each cut-off."""
    probs = pd.Series([detect_ai.mock_ai_prob(t) for t in ["a", "b", "a"]])
    assert probs[0] == probs[2]
    assert ((probs >= 0) & (probs < 1)).all()
    table = detect_ai.threshold_sweep(pd.Series([0.1, 0.4, 0.6, 0.9]), [0.3, 0.5, 0.7])
    assert table["n_ai"].tolist() == [3, 2, 1]


# ---------------------------------------------------------------- PCoT schema and cost
def _valid_label() -> dict:
    """Return a schema-valid PCoT answer used by the labeler tests."""
    return {
        "reasoning": "The post attacks a politician and urges readers to vote.",
        "strategies": {
            "attack_on_reputation": True,
            "justification": False,
            "simplification": False,
            "distraction": False,
            "call": True,
            "manipulative_wording": False,
        },
        "has_disinformation": False,
        "confidence": 0.8,
    }


def test_pcot_schema_accepts_valid_and_rejects_invalid():
    """Pydantic should accept a complete label and reject bad confidence or a missing strategy."""
    label = PCoTLabel.model_validate(_valid_label())
    assert label.strategies.call is True

    bad_conf = _valid_label() | {"confidence": 1.5}
    with pytest.raises(ValidationError):
        PCoTLabel.model_validate(bad_conf)

    missing = _valid_label()
    del missing["strategies"]["call"]
    with pytest.raises(ValidationError):
        PersuasionStrategies.model_validate(missing["strategies"])


def test_mock_labels_are_deterministic_and_valid():
    """The same text should produce the same mock label, with confidence inside 0..1."""
    a = pcot_labeler.mock_label(LONG_EN)
    b = pcot_labeler.mock_label(LONG_EN)
    assert a == b
    assert 0.0 <= a.confidence <= 1.0


def test_dry_run_cost_estimation_matches_price_formula():
    """Cost estimation should follow the gpt-4o-mini prices and return None for unknown models."""
    cost = pcot_labeler.estimate_cost_usd(1_000_000, 1_000_000, "gpt-4o-mini")
    assert cost == pytest.approx(0.75)
    assert pcot_labeler.estimate_cost_usd(1000, 1000, "some-unknown-model") is None
    tokens = pcot_labeler.estimate_prompt_tokens([LONG_EN, LONG_EN], "gpt-4o-mini")
    assert tokens > 0


def test_dry_run_cli_writes_mock_labels_and_log(tmp_path, monkeypatch):
    """--dry-run should write mock labels and a run log even when no API key is set."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    inp = tmp_path / "detected.csv"
    pd.DataFrame({"uri": ["a", "b"], "clean_text": [LONG_EN, LONG_EN + " More."],
                  "is_ai": [True, False]}).to_csv(inp, index=False)
    out, log = tmp_path / "labeled.csv", tmp_path / "log.json"
    rc = pcot_labeler.main(["--input", str(inp), "--output", str(out), "--log", str(log),
                            "--dry-run"])
    assert rc == 0
    labeled = pd.read_csv(out)
    assert set(pcot_labeler.STRATEGIES + ["has_disinformation"]).issubset(labeled.columns)
    run_log = json.loads(log.read_text())
    assert run_log["dry_run"] is True and run_log["mock_labels"] is True
    assert run_log["prompt_version"] == "pcot-v1"
    assert run_log["prompt_tokens"] > 0


def _rate_limit_error():
    """Build a real OpenAI RateLimitError without making a network call."""
    import httpx2
    from openai import RateLimitError

    request = httpx2.Request("POST", "https://api.example.com/v1/chat/completions")
    response = httpx2.Response(429, request=request)
    return RateLimitError("rate limited", response=response, body=None)


class _FakeMessage:
    """Stand-in for an SDK message that may contain parsed output or raw JSON."""

    def __init__(self, parsed=None, content=None):
        self.parsed = parsed
        self.content = content


class _FakeChoice:
    def __init__(self, message):
        self.message = message


class _FakeUsage:
    prompt_tokens = 10
    completion_tokens = 20


class _FakeCompletion:
    def __init__(self, message):
        self.choices = [_FakeChoice(message)]
        self.usage = _FakeUsage()


def _stub_client(parse, create):
    """Build a PCoTClient whose chat API is replaced by local callables.

    Why this exists:
        Rate-limit and fallback tests need to control parse() and create()
        without constructing a real OpenAI client or sending HTTP requests.
    """
    from openai import RateLimitError

    client = pcot_labeler.PCoTClient.__new__(pcot_labeler.PCoTClient)
    client.model = "gpt-4o-mini"
    client._rate_limit_error = RateLimitError

    class Completions:
        def parse(self, **kwargs):
            return parse()

        def create(self, **kwargs):
            return create()

    class Chat:
        completions = Completions()

    class Fake:
        chat = Chat()

    client.client = Fake()
    return client


def test_delay_flag_parses():
    """--delay should default to 0 and accept a float such as 3.0."""
    assert pcot_labeler.parse_args([]).delay == 0.0
    assert pcot_labeler.parse_args(["--delay", "3.0"]).delay == 3.0


def test_rate_limit_retries_without_json_fallback(monkeypatch):
    """Two rate-limit failures should retry structured parsing and never call JSON mode."""
    sleeps: list[float] = []
    monkeypatch.setattr(pcot_labeler.time, "sleep", lambda s: sleeps.append(s))
    attempts = {"parse": 0, "create": 0}
    label = PCoTLabel.model_validate(_valid_label())

    def parse():
        attempts["parse"] += 1
        if attempts["parse"] < 3:
            raise _rate_limit_error()
        return _FakeCompletion(_FakeMessage(parsed=label))

    def create():
        attempts["create"] += 1
        raise AssertionError("JSON mode must not run after a rate limit")

    got, stats = _stub_client(parse, create).label(LONG_EN)
    assert got == label
    assert attempts == {"parse": 3, "create": 0}
    assert sleeps == [5.0, 10.0]
    assert stats["prompt_tokens"] == 10


def test_rate_limit_exhausted_does_not_fall_back(monkeypatch):
    """After retries are exhausted, re-raise the rate-limit error and skip JSON mode."""
    monkeypatch.setattr(pcot_labeler.time, "sleep", lambda s: None)
    from openai import RateLimitError

    def parse():
        raise _rate_limit_error()

    def create():
        raise AssertionError("JSON mode must not run after a rate limit")

    with pytest.raises(RateLimitError):
        _stub_client(parse, create).label(LONG_EN)


def test_schema_failure_still_falls_back_to_json_mode():
    """If structured parsing is unsupported, JSON mode should still return a validated label."""
    label = PCoTLabel.model_validate(_valid_label())

    def parse():
        raise ValueError("structured outputs unsupported")

    def create():
        return _FakeCompletion(_FakeMessage(content=label.model_dump_json()))

    got, _stats = _stub_client(parse, create).label(LONG_EN)
    assert got.has_disinformation is False
    assert got.strategies.call is True


# ---------------------------------------------------------------- analysis metrics
def _labeled_frame() -> pd.DataFrame:
    """Build three months of labelled posts with known AR, DR, and PR.

    Construction:
        Each month has 4 posts. AI counts are 1, 2, then 3.
        Disinformation is set equal to is_ai, so AR and DR correlate perfectly.
        Justification is the opposite of is_ai, so that correlation is -1.
    """
    rows = []
    plan = {"2024-01": 1, "2024-02": 2, "2024-03": 3}
    for month, n_ai in plan.items():
        for i in range(4):
            is_ai = i < n_ai
            rows.append(
                {
                    "month": month,
                    "is_ai": is_ai,
                    "has_disinformation": is_ai,
                    "attack_on_reputation": is_ai,
                    "justification": not is_ai,
                    "simplification": False,
                    "distraction": False,
                    "call": i == 3,
                    "manipulative_wording": False,
                }
            )
    return pd.DataFrame(rows)


def test_monthly_rates_ar_hr_dr_pr():
    """Monthly AR, HR, DR, and PR should match the hand-built fixture counts."""
    df = analyze.prepare(_labeled_frame())
    m = analyze.monthly_metrics(df).set_index("month")
    assert m.loc["2024-01", "AR"] == pytest.approx(0.25)
    assert m.loc["2024-01", "HR"] == pytest.approx(0.75)
    assert m.loc["2024-02", "DR"] == pytest.approx(0.5)
    # In 2024-03 every post has at least one strategy, so PR is 1.0.
    assert m.loc["2024-03", "PR"] == pytest.approx(1.0)
    assert (m["HR"] + m["AR"]).round(6).eq(1.0).all()


def test_correlations_and_growth():
    """Fixture correlations should be +1 or -1, and growth from 1 AI post to 3 should be +200%."""
    df = analyze.prepare(_labeled_frame())
    m = analyze.monthly_metrics(df)
    c = analyze.correlation(m["AR"], m["DR"])
    assert c["pearson_r"] == pytest.approx(1.0)
    assert c["spearman_rho"] == pytest.approx(1.0)
    neg = analyze.correlation(m["AR"], m["justification_rate"])
    assert neg["pearson_r"] == pytest.approx(-1.0)
    assert analyze.growth_rate(m["n_ai"]) == pytest.approx(2.0)
    assert analyze.growth_rate(pd.Series([0, 5])) is None


def test_prepare_drops_rows_with_missing_labels():
    """A failed PCoT label should remove that post before monthly rates are computed."""
    df = _labeled_frame()
    df["has_disinformation"] = df["has_disinformation"].astype(object)
    df.loc[0, "has_disinformation"] = None
    assert len(analyze.prepare(df)) == len(df) - 1


def test_month_window_excludes_months_outside_paper_range():
    """The default window should drop 2023-12 and 2026-01; a custom window may keep 2026-01."""
    df = analyze.prepare(_labeled_frame())
    stray = df.iloc[[0]].copy()
    stray["month"] = "2026-01"
    early = df.iloc[[0]].copy()
    early["month"] = "2023-12"
    df = pd.concat([df, stray, early], ignore_index=True)
    kept = analyze.filter_month_window(df)
    assert set(kept["month"]) == {"2024-01", "2024-02", "2024-03"}
    assert len(kept) == len(df) - 2
    custom = analyze.filter_month_window(df, "2024-02", "2026-01")
    assert set(custom["month"]) == {"2024-02", "2024-03", "2026-01"}


def test_month_window_rejects_bad_arguments():
    """Month bounds must be YYYY-MM, and the start must not be after the end."""
    df = analyze.prepare(_labeled_frame())
    with pytest.raises(ValueError):
        analyze.filter_month_window(df, "2024/01", "2025-12")
    with pytest.raises(ValueError):
        analyze.filter_month_window(df, "2025-12", "2024-01")


def test_analyze_cli_defaults_to_paper_window(tmp_path):
    """analyze.main should drop a stray 2026-01 post when using the default paper window."""
    df = _labeled_frame()
    stray = df.iloc[[0]].copy()
    stray["month"] = "2026-01"
    df["detector_model"] = "tarryzhang/OSM-Det"
    stray["detector_model"] = "tarryzhang/OSM-Det"
    src = tmp_path / "labeled.csv"
    pd.concat([df, stray], ignore_index=True).to_csv(src, index=False)
    rc = analyze.main([
        "--input", str(src),
        "--monthly-output", str(tmp_path / "monthly.csv"),
        "--summary-output", str(tmp_path / "summary.json"),
        "--charts-dir", str(tmp_path / "charts"),
    ])
    assert rc == 0
    monthly = pd.read_csv(tmp_path / "monthly.csv")
    assert "2026-01" not in set(monthly["month"])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["n_months"] == 3
    assert summary["n_posts"] == len(df)
    assert summary["month_window"] == {"start": "2024-01", "end": "2025-12"}
