import os
from dotenv import load_dotenv

load_dotenv()

import sys
from pathlib import Path
_app_dir = Path(__file__).resolve().parent
_lt_path = _app_dir.parent / "localtrace-0.1.0"
if _lt_path.exists() and str(_lt_path) not in sys.path:
    sys.path.insert(0, str(_lt_path))

import localtrace
localtrace.init(
    project="billing-doc-assistant",
    log_dir="./localtrace_logs"
)

from ui import run_ui


if __name__ == "__main__":
    run_ui()