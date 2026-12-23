"""Detect AI-generated posts locally with OSM-Det (Sun et al., ACL 2025).

Paper step 4 (AI-text detection):
    The study ran OSM-Det locally and labelled a post as AI-generated when the
    model's AI probability was at least 0.5. The paper notes that no threshold
    sensitivity analysis was done, so this script adds an optional --sweep.

Model (verified on Hugging Face, 2026-12-20):
    https://huggingface.co/tarryzhang/OSM-Det
    * Architecture: LongformerForSequenceClassification (Longformer-base-4096).
    * Labels: 0 = human-written, 1 = AI-generated.
    * License: Apache 2.0. Weights: model.safetensors (~595 MB), downloaded on first run.
    * Paper: "Are We in the AI-Generated Text World Already? Quantifying and
      Monitoring AIGT on Social Media", https://arxiv.org/abs/2412.18148

torch and transformers are imported lazily, so --mock works without them.
--mock produces deterministic pseudo-probabilities from a hash of the text.
It is ONLY for smoke-testing the pipeline; mock outputs are not detection results.

Usage:
    python -m bluesky_disinfo.detect_ai --mock
    python -m bluesky_disinfo.detect_ai --threshold 0.5 --sweep 0.3,0.5,0.7 --device auto
"""

# Keep modern type-hint syntax available on the project's supported Python versions.
from __future__ import annotations

# CLI parsing, hashing for mock scores, logging, and filesystem paths.
import argparse
import hashlib
import logging
import sys
from pathlib import Path

# pandas reads the sampled CSV and writes ai_prob / is_ai columns.
import pandas as pd

logger = logging.getLogger("detect_ai")

# Hugging Face model id used by the paper and by this re-implementation.
OSM_DET_MODEL_ID = "tarryzhang/OSM-Det"
OSM_DET_URL = "https://huggingface.co/tarryzhang/OSM-Det"
AI_LABEL_INDEX = 1  # per the OSM-Det model card: 0 = human-written, 1 = AI-generated
# Longformer-base-4096 can read up to 4096 tokens; posts are far shorter than that.
MAX_TOKENS = 4096

DEFAULT_INPUT = Path("data/processed/sampled_posts.csv")
DEFAULT_OUTPUT = Path("data/processed/detected_posts.csv")


def resolve_device(requested: str) -> str:
    """Pick mps (Apple Silicon) > cuda > cpu when requested == "auto"."""
    # Imported here so --mock can run on machines without torch installed.
    import torch

    if requested != "auto":
        # Honour an explicit --device cpu / mps / cuda choice.
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class OSMDetDetector:
    """Thin wrapper around the OSM-Det sequence classifier."""

    def __init__(
        self, model_id: str = OSM_DET_MODEL_ID, device: str = "auto", max_tokens: int = 512
    ):
        # Lazy imports: tests and --mock never need these heavy packages.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = resolve_device(device)
        # Never ask the tokenizer for more tokens than the model architecture allows.
        self.max_tokens = min(max_tokens, MAX_TOKENS)
        logger.info("Loading %s on %s", model_id, self.device)
        # First run downloads tokenizer + weights (~595 MB) into the Hugging Face cache.
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.to(self.device)
        # eval() turns off dropout so repeated scores for the same post stay stable.
        self.model.eval()

    def predict_ai_prob(self, texts: list[str], batch_size: int = 8) -> list[float]:
        """Return P(AI-generated) for each text."""
        probs: list[float] = []
        torch = self.torch
        # Batching keeps GPU/CPU memory bounded when the sample is large.
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,  # pad shorter posts so the batch is a rectangular tensor
                truncation=True,  # cut posts longer than max_tokens
                max_length=self.max_tokens,
            ).to(self.device)
            with torch.no_grad():
                # no_grad skips autograd: we only need scores, not training gradients.
                logits = self.model(**inputs).logits
            # softmax turns two class logits into probabilities that sum to 1.
            batch_probs = torch.softmax(logits, dim=-1)[:, AI_LABEL_INDEX]
            probs.extend(float(p) for p in batch_probs.cpu())
        return probs


def mock_ai_prob(text: str) -> float:
    """Deterministic pseudo-probability in [0, 1) derived from the text hash (testing only)."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    # First 8 hex digits become an integer, then scale into [0, 1). Same text -> same score.
    return int(digest[:8], 16) / 0xFFFFFFFF


def label_with_threshold(probs: pd.Series, threshold: float) -> pd.Series:
    """A post is AI-generated when ai_prob >= threshold."""
    # Paper default threshold is 0.5; --sweep can try other cut-offs.
    return probs >= threshold


def threshold_sweep(probs: pd.Series, thresholds: list[float]) -> pd.DataFrame:
    """For each threshold, report how many posts would be labelled AI and the AI rate."""
    rows = []
    for t in thresholds:
        flags = label_with_threshold(probs, t)
        rows.append(
            {
                "threshold": t,
                "n_posts": int(len(probs)),
                "n_ai": int(flags.sum()),
                # Mean of a boolean series is the share labelled AI.
                "ai_rate": round(float(flags.mean()), 4) if len(probs) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def parse_thresholds(value: str) -> list[float]:
    """Parse a comma-separated --sweep list and reject values outside [0, 1]."""
    thresholds = [float(v) for v in value.split(",") if v.strip()]
    for t in thresholds:
        if not 0.0 <= t <= 1.0:
            raise argparse.ArgumentTypeError(f"threshold {t} is outside [0, 1]")
    return thresholds


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse detector flags, including the offline --mock switch."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--text-column", default="clean_text")
    parser.add_argument("--model", default=OSM_DET_MODEL_ID, help=f"HF model id ({OSM_DET_URL}).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Paper default: 0.5.")
    parser.add_argument(
        "--sweep",
        type=parse_thresholds,
        default=None,
        help="Comma-separated thresholds for a sensitivity table, e.g. 0.3,0.5,0.7.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Truncate posts to this many tokens (posts are short; 512 is plenty).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Skip the model and use deterministic fake scores (pipeline smoke test only).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: score sampled posts and write detected_posts.csv."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if not args.input.exists():
        logger.error("Input not found: %s (run preprocess first)", args.input)
        return 1

    df = pd.read_csv(args.input)
    # Prefer cleaned text; fall back to raw text if an older CSV lacks clean_text.
    text_col = args.text_column if args.text_column in df.columns else "text"
    texts = df[text_col].fillna("").astype(str).tolist()

    if args.mock:
        logger.warning("MOCK MODE: scores are fake hash-based values, not model predictions.")
        df["ai_prob"] = [mock_ai_prob(t) for t in texts]
        df["detector_model"] = "mock"
    else:
        detector = OSMDetDetector(args.model, args.device, args.max_tokens)
        df["ai_prob"] = detector.predict_ai_prob(texts, args.batch_size)
        df["detector_model"] = args.model

    # Round for a stable CSV; six decimals is enough to compare against a 0.5 threshold.
    df["ai_prob"] = df["ai_prob"].round(6)
    df["is_ai"] = label_with_threshold(df["ai_prob"], args.threshold)
    df["detector_threshold"] = args.threshold

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    logger.info(
        "%d posts, %d labelled AI at threshold %.2f -> %s",
        len(df),
        int(df["is_ai"].sum()),
        args.threshold,
        args.output,
    )

    # If --sweep is omitted, still print a one-row table for the chosen threshold.
    sweep = args.sweep if args.sweep is not None else [args.threshold]
    print("\nThreshold sensitivity:")
    print(threshold_sweep(df["ai_prob"], sweep).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
