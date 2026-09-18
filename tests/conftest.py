from __future__ import annotations

import sys
from pathlib import Path

# The repository's package script invokes the pytest console entry point rather
# than ``python -m pytest``. Make the checkout importable before editable install.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
