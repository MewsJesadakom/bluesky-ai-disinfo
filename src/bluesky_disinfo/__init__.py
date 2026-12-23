"""Clean-room re-implementation of the JCSSE 2026 Bluesky AIGC / persuasion study.

The package is a pipeline of five command-line modules:
collect -> preprocess -> detect_ai -> pcot_labeler -> analyze.
Each module reads the previous step's file and writes the next one, so a
failed step can be rerun without repeating the whole pipeline.
"""

# Package version used by packaging metadata and the collect User-Agent string.
__version__ = "0.1.0"
