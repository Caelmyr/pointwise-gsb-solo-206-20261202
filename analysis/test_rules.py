"""Unit-level checks for the stereo work-order numerical rules."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cloudframe.stereo import (  # noqa: E402
    BASELINE_LIMITS, FAR_HEIGHTS, FAR_WIDTH_LIMIT, NEAR_HEIGHTS, PX_PER_METRE,
    SEGMENT_COLUMNS, clip_interval, compatible_height, disparity, NEAR_ENDS,
    read_ruler_baseline,
)
from analysis.geometry import far_board_scan, near_board_feasible  # noqa: E402


def test_disparity_half_up():
    assert disparity(0.0) == 0
    assert disparity(0.49) == 0
    assert disparity(0.5) == 1          # exact half goes larger
    assert disparity(1.5) == 2
    assert disparity(2.5) == 3
    assert disparity(3.4999) == 3


def test_compatible_interval():
    # d=1 means p in (0.5,1.5] -> H in [k/1.5, k/0.5)
    lo, hi = compatible_height(1, 80.0)
    assert abs(lo - 80 / 1.5) < 1e-9 and abs(hi - 80 / 0.5) < 1e-9
    lo, hi = clip_interval(compatible_height(2, 44.0), FAR_HEIGHTS)
    assert FAR_HEIGHTS[0] <= lo <= hi <= FAR_HEIGHTS[1]


def test_ruler_half_cell():
    assert read_ruler_baseline(0) == 0.0
    assert read_ruler_baseline(20) == 0.5        # 0.25 m midpoint tie -> larger 0.5
    assert read_ruler_baseline(40) == 0.5
    assert read_ruler_baseline(60) == 1.0        # 0.75 m tie -> larger 1.0
    assert read_ruler_baseline(44) == 0.5
    assert read_ruler_baseline(45) == 0.5
    assert read_ruler_baseline(240) == 3.0
    assert read_ruler_baseline(288) == 3.5


def test_near_board_boundary():
    # b = 0.60 m is the last baseline keeping columns inside 8-170 for all H.
    env = near_board_feasible(0.60)
    assert all(lo >= SEGMENT_COLUMNS[0] and hi <= SEGMENT_COLUMNS[1] for lo, hi in env.values())
    env_over = near_board_feasible(0.601)
    assert not all(lo >= SEGMENT_COLUMNS[0] and hi <= SEGMENT_COLUMNS[1] for lo, hi in env_over.values())


def test_far_infeasible_inside_near_window():
    # Every near-feasible baseline fails the 1.8 m far-board width rule.
    for b in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6):
        scan = far_board_scan(b)
        assert scan["worst_width"] > FAR_WIDTH_LIMIT
        assert scan["visibility_ok"] is True


def test_far_feasible_window():
    # The high-baseline window that does satisfy the width rule.
    for b in (3.0, 3.3, 3.6):
        scan = far_board_scan(b)
        assert scan["worst_width"] <= FAR_WIDTH_LIMIT


def test_joint_delivery_impossible():
    near_feasible_b = [b / 100 for b in range(35, 61)]
    for b in near_feasible_b:
        scan = far_board_scan(b)
        assert scan["worst_width"] > FAR_WIDTH_LIMIT
    assert BASELINE_LIMITS == (0.35, 3.6)
    assert NEAR_ENDS == ((20, 56), (32, 56)) and NEAR_HEIGHTS == (4.0, 5.0)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all unit checks passed")
