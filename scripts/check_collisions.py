#!/usr/bin/env python3
"""Checks a trajectory file for collisions (see comrob2021_welding/collisions.py).

    python3 scripts/check_collisions.py urdf/welding_cell_industrial_twin.urdf \
        config/industrial/trajectory_twin.csv
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from comrob2021_welding.collisions import main  # noqa: E402

if __name__ == '__main__':
    main()
