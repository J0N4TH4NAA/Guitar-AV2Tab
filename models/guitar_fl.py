"""Model "guitar_fl": the same network as guitar_gaps.py with the other guitar weights,
guitar-fl.pth (trained on the Francois Leduc guitar dataset), from the same Hugging Face repo.

    .venv-models/bin/python models/guitar_fl.py --audio <wav> --out <dir>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guitar_gaps import main  # noqa: E402

if __name__ == "__main__":
    main(name="guitar_fl", weights="guitar-fl.pth")
