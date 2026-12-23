"""Clean-room re-implementation of the JCSSE 2026 Bluesky AIGC / persuasion study.

Why this package exists:
    The original study code is no longer available. This package rebuilds the
    published pipeline so a reader can collect posts, clean them, detect
    AI-generated text, label persuasion and disinformation, and compute monthly
    rates without depending on the lost original scripts.

Pipeline order:
    collect -> preprocess -> detect_ai -> pcot_labeler -> analyze

Each module reads the previous step's file and writes the next one. That split
lets a failed or expensive step be rerun without repeating collection or
detection. Demo charts in the README come from a small sample and are not the
paper's 120,000-post results.
"""

# Version string used by packaging metadata. collect.py also identifies this
# client in its HTTP User-Agent so Bluesky sees a research script, not a blank bot.
__version__ = "0.1.0"
