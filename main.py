"""
Entry point for the dubbing pipeline.
Run: python main.py input.mp4 -r reference_voice.wav -o output/dubbed.mp4
"""

import sys
from pathlib import Path

# Ensure src is on path when run from project root
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))

from pipeline import main

if __name__ == "__main__":
    main()
