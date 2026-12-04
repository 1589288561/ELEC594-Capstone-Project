"""Export N test images and their golden outputs into run_1000/data (nothing outside this folder
is written: the ROM files in ../mem are left as they are and only read by the testbench).

    python3 make_data.py --samples 1000
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))

import export_rtl_data as e  # noqa: E402

e.DATA_DIR = HERE / "data"
e.export_mem = lambda *args, **kwargs: None      # keep ../mem untouched

if __name__ == "__main__":
    e.main()
