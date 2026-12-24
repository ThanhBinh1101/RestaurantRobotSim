"""
demo_odometry_mapping.py — Compatibility launcher delegating to unified `main.py`.

The full Robot 1 Initial Odometry + LiDAR Map Scan workflow (WAIT_FOR_SCAN ->
SCANNING -> SCAN_COMPLETE -> SERVICE) is now directly integrated into `main.py`!
"""

import sys
from main import run_simulation


if __name__ == "__main__":
    run_simulation()
    sys.exit(0)
