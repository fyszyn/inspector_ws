#!/usr/bin/env python3
"""Wrapper script matching PDR path src/inspector_mission/scripts/manifest_scorer.py."""

from pathlib import Path
import sys

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from inspector_mission.manifest_scorer import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
