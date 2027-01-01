"""Make the daily drive-log CSV for the operator console from real drives.

    uv run python scripts/collect_smart.py collect
    uv run python scripts/collect_smart.py --help

See docs/smart_collector.md.
"""

from __future__ import annotations

from src.collector.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
