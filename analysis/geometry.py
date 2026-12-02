"""Stereo work-order geometry analysis (isolated, read-only reasoning).

Card: 320x128, zero-based. Shift of a marker in the secondary frame:
    p = 80 b / H        (original pixels, leftward; continuous)
Recorded disparity is integer, half-cell rounds to the larger value:
    d = floor(p + 0.5)
An integer reading d is compatible with continuous p in (d-0.5, d+0.5].
"""
import json
import math

CARD_W, CARD_H = 320, 128
PX_PER_M = 80.0
B_MIN, B_MAX = 0.35, 3.6
NEAR_H = (4.0, 5.0)
FAR_H = (18.0, 22.0)
NEAR_X = (20, 32)
NEAR_ROW = 56
SEG_COL_LIMITS = (8, 170)
FAR_MARKS = {"red": (92, 68), "blue": (132, 74)}
FAR_WIDTH_LIMIT = 1.8


def disparity(p):
    """Whole-pixel disparity; exactly half a cell goes to the larger value."""
    return math.floor(p + 0.5)


def compatible_h(d, k):
    """Closed-form continuous H interval compatible with integer disparity d."""
    if d < 1:
        # p in [0, 0.5]  -> H in [2k, inf)
        return (2.0 * k, math.inf)
    # p in (d-0.5, d+0.5]  -> H in [k/(d+0.5), k/(d-0.5))
    return (k / (d + 0.5), k / (d - 0.5))


def interval_for_true_h(h, k):
    p = k / h
    d = disparity(p)
    lo, hi = compatible_h(d, k)
    lo = max(lo, FAR_H[0])
    hi = min(hi, FAR_H[1])
    return d, (lo, hi)


def near_board_feasible(b):
    """Worst (minimum) projected columns over H in [4,5] for both ends."""
    worst = {}
    for x in NEAR_X:
        cols = [x - PX_PER_M * b / h for h in NEAR_H]
        worst[x] = (min(cols), max(cols))
    return worst


def far_board_scan(b, h_steps=4001):
    k = PX_PER_M * b
    worst_width = 0.0
    worst_detail = None
    visibility_ok = True
    for i in range(h_steps):
        h = FAR_H[0] + (FAR_H[1] - FAR_H[0]) * i / (h_steps - 1)
        per_mark = {}
        lo_all, hi_all = FAR_H[0], FAR_H[1]
        for name, (x, y) in FAR_MARKS.items():
            d, (lo, hi) = interval_for_true_h(h, k)
            per_mark[name] = {"d": d, "interval": [round(lo, 4), round(hi, 4)]}
            lo_all = max(lo_all, lo)
            hi_all = min(hi_all, hi)
            proj_col = x - k / h
            if proj_col < 0 or proj_col > CARD_W - 1:
                visibility_ok = False
        width = hi_all - lo_all
        if width > worst_width:
            worst_width = width
            worst_detail = {"h": h, "marks": per_mark,
                            "shared_interval": [round(lo_all, 4), round(hi_all, 4)],
                            "width": round(width, 4)}
    return {"b": b, "k": k, "worst_width": round(worst_width, 4),
            "worst_detail": worst_detail, "visibility_ok": visibility_ok}



def main():
    print("=== Near board: projected column envelope over H in [4,5] ===")
    for b in (0.35, 0.5, 0.55, 0.6, 0.61):
        env = near_board_feasible(b)
        ok = all(lo >= SEG_COL_LIMITS[0] and hi <= SEG_COL_LIMITS[1] for lo, hi in env.values())
        print(f"b={b:5.2f}  envelope={ {x: tuple(round(v,3) for v in pair) for x,pair in env.items()} }  full-segment OK: {ok}")

    print()
    print("=== Far board: worst shared compatible-H width over H in [18,22] ===")
    rows = []
    for i in range(int((B_MAX - B_MIN) / 0.05) + 1):
        b = round(B_MIN + 0.05 * i, 2)
        rows.append(far_board_scan(b))
    for r in rows:
        flag = "PASS" if r["worst_width"] <= FAR_WIDTH_LIMIT and r["visibility_ok"] else "fail"
        print(f"b={r['b']:4.2f} k={r['k']:6.1f} worst_width={r['worst_width']:6.3f} "
              f"visible={r['visibility_ok']}  at H={r['worst_detail']['h']:.3f} "
              f"shared={r['worst_detail']['shared_interval']} [{flag}]")

    print()
    print("=== Far board fine scan near the feasibility boundary ===")
    fine = []
    for i in range(int((3.6 - 2.8) / 0.01) + 1):
        b = round(2.8 + 0.01 * i, 2)
        r = far_board_scan(b, h_steps=801)
        fine.append((b, r["worst_width"], r["visibility_ok"]))
    for b, w, vis in fine:
        if 3.0 <= b <= 3.55:
            flag = "PASS" if w <= FAR_WIDTH_LIMIT and vis else "fail"
            print(f"b={b:4.2f} worst_width={w:6.3f} visible={vis} [{flag}]")

    print()
    print("=== Far board behaviour inside the near-feasible range b<=0.6 ===")
    for b in (0.35, 0.45, 0.55, 0.6):
        r = far_board_scan(b)
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
