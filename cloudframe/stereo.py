"""Two-camera translation baseline work order for the upward-looking teaching card.

The primary camera is fixed. The secondary camera makes one eastward translation
along a calibrated straight rail. Translation changes only marker columns: a real
marker at height H shifts left by continuous

    p = 80 b / H        original pixels

Recorded disparity is whole pixels and exactly half a cell is rounded to the
larger disparity, so integer reading d is compatible with p in (d-0.5, d+0.5].

The module has two roles:

* plan mode on the primary capture alone produces a loadable baseline order,
  keeping every height allowed by the work card instead of a nominal height;
* verify mode with the independently imported secondary return frame reads the
  actual baseline from the rail ruler image (80 original pixels per metre, half
  cell allowed) and re-checks every commitment against original-colour evidence
  through each frame's own independent support mask.
"""

from math import floor

import numpy as np

from .values import InputError, rounded, value_range


# Work-card geometry (320x128 card, zero-based pixel centres).
CARD_WIDTH, CARD_HEIGHT = 320, 128
RAIL_ZERO = (8, 10)
NEAR_ROW = 56
NEAR_ENDS = ((20, 56), (32, 56))
NEAR_HEIGHTS = (4.0, 5.0)
SEGMENT_COLUMNS = (8, 170)
FAR_MARKS = (("red", (92, 68)), ("blue", (132, 74)))
FAR_HEIGHTS = (18.0, 22.0)
FAR_WIDTH_LIMIT = 1.8
PX_PER_METRE = 80.0
BASELINE_LIMITS = (0.35, 3.6)
SEARCH_RADIUS = 2

# Reference colours in 8-bit sRGB and the acceptance box around each channel.
COLOUR_BOX = 60
CYAN = (0, 200, 200)
RED = (220, 40, 40)
BLUE = (50, 90, 230)
MAGENTA = (220, 0, 220)


def _int(value, label, low, high):
    number = value_range(value, label, low, high)
    if number != int(number):
        raise InputError(f"{label} must be a whole pixel coordinate.")
    return int(number)


def _colour_match(rgb, target):
    return all(abs(int(rgb[channel]) - target[channel]) <= COLOUR_BOX for channel in range(3))


def _neighbours(y, x, rows, cols):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            j, i = y + dy, x + dx
            if 0 <= j < rows and 0 <= i < cols and (j != y or i != x):
                yield j, i


def locate_marker(frame, expected, target, radius=SEARCH_RADIUS):
    """Locate the supported original-colour marker nearest an expected centre.

    A pixel is evidence only when its own support mask marks it valid; an
    unsupported origin colour is never treated as real dark/colour evidence.
    Returns the connected-component centroid, component size, observed centre
    RGB and every searched pixel, or None when no supported pixel matches.
    """
    rows, cols = frame.shape
    x0 = _int(round(float(expected[0])), "Expected marker column", 0, cols - 1)
    y0 = _int(round(float(expected[1])), "Expected marker row", 0, rows - 1)
    radius = _int(radius, "Marker search radius", 0, 12)
    searched, seen, component = [], set(), []
    col_lo = max(0, x0 - radius)
    col_hi = min(cols, x0 + radius + 1)
    row_lo = max(0, y0 - radius)
    row_hi = min(rows, y0 + radius + 1)
    if not (col_lo < col_hi and row_lo < row_hi):
        return None
    for y in range(row_lo, row_hi):
        for x in range(col_lo, col_hi):
            if (y - y0) ** 2 + (x - x0) ** 2 > radius ** 2:
                continue
            searched.append((y, x))
            if not frame.valid[y, x] or not _colour_match(frame.rgb[y, x], target):
                continue
            stack = [(y, x)]
            while stack:
                point = stack.pop()
                if point in seen:
                    continue
                py, px = point
                if not frame.valid[py, px] or not _colour_match(frame.rgb[py, px], target):
                    continue
                seen.add(point)
                component.append(point)
                stack.extend(_neighbours(py, px, rows, cols))
    if not component:
        return None
    cy = sum(point[0] for point in component) / len(component)
    cx = sum(point[1] for point in component) / len(component)
    centre_y = min(range(max(0, y0 - radius), min(rows, y0 + radius + 1)),
                   key=lambda y: abs(y - cy))
    centre_x = min(range(max(0, x0 - radius), min(cols, x0 + radius + 1)),
                   key=lambda x: abs(x - cx))
    observed = frame.rgb[centre_y, centre_x].tolist() if frame.valid[centre_y, centre_x] else None
    return {
        "expected": [x0, y0], "centroid": [rounded(cx, 3), rounded(cy, 3)],
        "pixels": len(component), "observed_rgb": observed,
        "supported_search_pixels": int(sum(frame.valid[y, x] for y, x in searched)),
    }


def read_pointer(frame, zero=RAIL_ZERO, subpixel_offset=0.0):
    """Read the magenta pointer on the ruler row and return the raw image distance."""
    rows, cols = frame.shape
    zx, zy = zero
    zx = _int(zx, "Ruler zero column", 0, cols - 1)
    zy = _int(zy, "Ruler row", 0, rows - 1)
    if not frame.valid[zy, zx]:
        return None
    hits = [x for x in range(zx, cols) if frame.valid[zy, x] and _colour_match(frame.rgb[zy, x], MAGENTA)]
    if not hits:
        return None
    # The pointer is a small filled marker; take the supported run's centre so
    # a multi-pixel marker width does not bias the column reading.
    runs, run = [], [hits[0]]
    for x in hits[1:]:
        if x == run[-1] + 1:
            run.append(x)
        else:
            runs.append(run)
            run = [x]
    runs.append(run)
    # The first run contains the fixed ruler zero and must never be mistaken
    # for the secondary's position pointer.
    pointer_runs = [candidate for candidate in runs if not (candidate[0] <= zx <= candidate[-1])]
    if not pointer_runs:
        return None
    pointer_run = max(pointer_runs, key=len)
    pointer_x = (pointer_run[0] + pointer_run[-1]) / 2.0
    raw = pointer_x - zx
    offset = value_range(subpixel_offset, "Sub-pixel ruler offset", -2.0, 2.0)
    raw = raw + offset
    return {"zero": [zx, zy], "pointer_column": rounded(pointer_x, 3),
            "raw_pixels": rounded(raw, 4), "subpixel_offset": rounded(offset, 4),
            "raw_baseline_m": rounded(raw / PX_PER_METRE, 6)}


def read_ruler_baseline(raw_pixels):
    """Snap a raw ruler image distance to the half-metre grid (80 px/m).

    Values inside a cell take the nearest half-metre grid value; an exact
    midpoint (half-cell tie) resolves to the LARGER reading.
    """
    raw_baseline = raw_pixels / PX_PER_METRE
    doubled = raw_baseline * 2.0            # grid values are integers
    fraction = doubled - floor(doubled)
    whole = floor(doubled) + 1 if abs(fraction - 0.5) < 1e-9 else floor(doubled + 0.5)
    return whole / 2.0


def disparity(continuous_shift):
    return floor(continuous_shift + 0.5)


def compatible_height(reading, k):
    """H interval consistent with an integer disparity reading (half up)."""
    if reading < 1:
        return [2.0 * k, None]
    return [k / (reading + 0.5), k / (reading - 0.5)]


def clip_interval(interval, domain):
    low = max(interval[0], domain[0])
    high = min(interval[1] if interval[1] is not None else domain[1], domain[1])
    return [low, high]


def _frame_checks_primary(frame):
    if frame.shape != (CARD_HEIGHT, CARD_WIDTH):
        raise InputError(f"The teaching card must be {CARD_WIDTH}x{CARD_HEIGHT} original pixels.")
    checks = []
    checks.append(("ruler zero magenta", locate_marker(frame, RAIL_ZERO, MAGENTA)))
    for index, point in enumerate(NEAR_ENDS):
        checks.append((f"near end {index + 1} cyan", locate_marker(frame, point, CYAN)))
    for name, point in FAR_MARKS:
        checks.append((f"far {name} marker", locate_marker(frame, point, {"red": RED, "blue": BLUE}[name])))
    return checks


def _plan_report(primary, params):
    plan_b = value_range(params.get("plan_baseline_m", 0.55), "Planned baseline", *BASELINE_LIMITS)
    if primary.shape != (CARD_HEIGHT, CARD_WIDTH):
        raise InputError(f"The teaching card must be {CARD_WIDTH}x{CARD_HEIGHT} original pixels.")
    primary_checks = _frame_checks_primary(primary)
    primary_missing = [name for name, found in primary_checks if found is None]
    if primary_missing:
        raise InputError(
            "The primary original does not show every work-card marker through its own support mask: "
            + ", ".join(primary_missing)
        )
    if plan_b > SEGMENT_COLUMNS[1] - NEAR_ENDS[1][0]:
        raise InputError("The planned baseline cannot keep the near segment on the card.")
    k = PX_PER_METRE * plan_b
    near_envelope = []
    for x, y in NEAR_ENDS:
        projected = [rounded(x - k / h, 4) for h in NEAR_HEIGHTS]
        near_envelope.append({
            "primary_xy": [x, y], "projected_column_at_h_4": projected[0],
            "projected_column_at_h_5": projected[1],
            "within_8_170_for_all_allowed_heights": min(projected) >= SEGMENT_COLUMNS[0]
            and max(projected) <= SEGMENT_COLUMNS[1],
        })
    near_ok = all(item["within_8_170_for_all_allowed_heights"] for item in near_envelope)
    # Far board: evaluate the worst shared compatible-H width across the whole
    # allowed height domain for this baseline.
    samples = np.linspace(*FAR_HEIGHTS, 4001)
    worst = {"width": 0.0}
    for h in samples:
        per_mark, lows, highs = [], [], []
        for name, _point in FAR_MARKS:
            d = disparity(k / h)
            interval = clip_interval(compatible_height(d, k), FAR_HEIGHTS)
            per_mark.append({"mark": name, "true_h": rounded(h, 4), "disparity_px": d,
                             "compatible_h": [rounded(interval[0], 4), rounded(interval[1], 4)]})
            lows.append(interval[0])
            highs.append(interval[1])
        shared = [max(lows), min(highs)]
        width = shared[1] - shared[0]
        if width > worst["width"]:
            worst = {"width": rounded(width, 4), "at_true_h": rounded(h, 4), "shared_h": shared}
    far_signable = bool(worst["width"] <= FAR_WIDTH_LIMIT)
    projected_pointer = RAIL_ZERO[0] + k
    return {
        "title": "Stereo translation baseline order",
        "mode": "plan",
        "statistics": {
            "planned_baseline_m": rounded(plan_b, 4),
            "near_full_shape_committable": near_ok,
            "far_height_signable": far_signable,
            "joint_delivery_possible": near_ok and far_signable,
            "far_worst_compatible_width_m": worst["width"],
        },
        "card": {"width": CARD_WIDTH, "height": CARD_HEIGHT, "origin": "zero-based pixel centres"},
        "shift_rule": "p = 80 b / H original pixels leftward; integer disparity, half cell rounds up",
        "planned_baseline_m": rounded(plan_b, 4),
        "installable_baseline_m": list(BASELINE_LIMITS),
        "planned_pointer_column": rounded(projected_pointer, 4),
        "ruler": {"zero_xy": list(RAIL_ZERO), "pixels_per_metre": PX_PER_METRE,
                  "readback": "magenta pointer on row 10; image distance from zero, half-cell reading allowed"},
        "primary_marker_checks": [{"item": name, "evidence": found} for name, found in primary_checks],
        "near_board": {
            "allowed_heights_m": list(NEAR_HEIGHTS), "primary_ends_xy": [list(point) for point in NEAR_ENDS],
            "secondary_column_limits": list(SEGMENT_COLUMNS), "projection_envelope": near_envelope,
            "full_shape_committable": near_ok,
            "commitment": "Near board full shape delivered only when both real cyan ends are supported in both "
                          "independent originals and the whole projected segment stays within columns 8-170.",
        },
        "far_board": {
            "allowed_heights_m": list(FAR_HEIGHTS), "primary_marks_xy": {name: list(point) for name, point in FAR_MARKS},
            "shared_height_width_limit_m": FAR_WIDTH_LIMIT,
            "worst_case_compatible_width_m": worst["width"], "worst_case_detail": worst,
            "height_signable_at_this_baseline": far_signable,
            "commitment": "Far board height is signed only when both real colour markers are supported in the "
                          "secondary frame and their shared compatible-height interval is at most 1.8 m wide.",
        },
        "joint_delivery_possible": near_ok and far_signable,
        "given_up": [] if (near_ok and far_signable) else [
            "Far board height measurement: at every baseline that keeps the near segment inside columns 8-170 "
            "(b <= 0.60 m) the two far markers leave a shared compatible-height band wider than 1.8 m, so no "
            "height figure is signed; the two markers are still recorded when visible."
        ],
        "decision": {
            "usable": near_ok,
            "reason": "Baseline order ready: near board full shape is committed across its full allowed height "
                      "range; far board height is explicitly held back because the 1.8 m band is unachievable "
                      "without pushing the near segment out of columns 8-170."
            if near_ok and not far_signable else "Baseline order ready for both boards.",
        },
        "legend": "Plan computed from the primary original only. No nominal height replaces the work-card "
                  "height ranges; the secondary return frame is checked independently after import.",
    }


def _verify_report(primary, secondary, params):
    if primary.shape != secondary.shape:
        raise InputError("The secondary return frame must share the primary detector grid.")
    primary_checks = _frame_checks_primary(primary)
    primary_missing = [name for name, found in primary_checks if found is None]
    pointer = read_pointer(secondary, subpixel_offset=params.get("ruler_subpixel_offset", 0.0))
    checks = [{"item": name, "primary": found} for name, found in primary_checks]
    if pointer is None:
        return _blocked_report(primary, secondary, checks, None, primary_missing,
                               "No supported magenta pointer is visible on the secondary ruler row; the actual "
                               "baseline cannot be read back, so no nominal baseline is accepted.")
    raw_baseline = pointer["raw_pixels"] / PX_PER_METRE
    read_b = read_ruler_baseline(pointer["raw_pixels"])
    pointer["raw_baseline_m"] = rounded(raw_baseline, 6)
    pointer["read_baseline_m"] = rounded(read_b, 4)
    pointer["read_pixels"] = rounded(read_b * PX_PER_METRE, 3)
    k = PX_PER_METRE * read_b
    baseline_in_range = BASELINE_LIMITS[0] <= read_b <= BASELINE_LIMITS[1]

    # Near board: real cyan ends in BOTH originals, then the whole segment.
    near = {"allowed_heights_m": list(NEAR_HEIGHTS), "ends": [], "checks": []}
    near_ends_found = True
    for index, (x, y) in enumerate(NEAR_ENDS):
        primary_mark = locate_marker(primary, (x, y), CYAN)
        expected_secondary = (x - k / NEAR_HEIGHTS[1], y)
        ex = expected_secondary[0]
        if ex < -SEARCH_RADIUS or ex > CARD_WIDTH - 1 + SEARCH_RADIUS:
            secondary_mark = None
            out_of_card = True
        else:
            secondary_mark = locate_marker(secondary, expected_secondary, CYAN, radius=3)
            out_of_card = False
        near["ends"].append({
            "primary_xy": [x, y], "primary": primary_mark,
            "secondary_search_centre_xy": [rounded(expected_secondary[0], 3), y],
            "secondary": secondary_mark, "projected_outside_card": out_of_card,
        })
        if primary_mark is None or secondary_mark is None:
            near_ends_found = False
    # Explicit middle support on the segment between the real ends. The middle
    # check uses the independent original support mask, not an unseen shape.
    mid_x = int(round((NEAR_ENDS[0][0] + NEAR_ENDS[1][0]) / 2))
    middle_primary_ok = bool(primary.valid[NEAR_ROW, mid_x])
    middle_secondary_x = int(round(mid_x - k / NEAR_HEIGHTS[1]))
    middle_secondary_ok = 0 <= middle_secondary_x < CARD_WIDTH and bool(secondary.valid[NEAR_ROW, middle_secondary_x])
    near["middle_support"] = {
        "primary_xy": [mid_x, NEAR_ROW], "primary_supported": middle_primary_ok,
        "secondary_xy": [middle_secondary_x, NEAR_ROW], "secondary_supported": middle_secondary_ok,
        "projected_outside_card": not (0 <= middle_secondary_x < CARD_WIDTH),
    }
    columns = [x for x, _y in NEAR_ENDS]
    extreme_left = min(columns) - k / NEAR_HEIGHTS[0]
    extreme_right = max(columns) - k / NEAR_HEIGHTS[1]
    segment_inside = extreme_left >= SEGMENT_COLUMNS[0] and extreme_right <= SEGMENT_COLUMNS[1]
    span_start = min(CARD_WIDTH - 1, max(0, int(round(extreme_left))))
    span_end = min(CARD_WIDTH, max(span_start + 1, int(round(extreme_right)) + 1))
    segment_supported = all(
        bool(secondary.valid[NEAR_ROW, col]) and bool(primary.valid[NEAR_ROW, col])
        for col in range(span_start, span_end)
    ) and all(bool(primary.valid[NEAR_ROW, col]) for col in range(min(columns), max(columns) + 1))
    near["projected_span"] = {"left_column_worst_case": rounded(extreme_left, 4),
                              "right_column_worst_case": rounded(extreme_right, 4),
                              "limits": list(SEGMENT_COLUMNS), "inside_limits": segment_inside,
                              "supported_along_real_ends": segment_supported}
    near_delivered = near_ends_found and segment_inside and segment_supported \
        and middle_primary_ok and middle_secondary_ok and baseline_in_range
    near["full_shape_delivered"] = near_delivered
    near["checks"].append("both cyan ends supported in each independent original" if near_ends_found
                          else "a real cyan end is missing or unsupported in one original")
    near["checks"].append("projected segment within columns 8-170 for H in 4-5 m" if segment_inside
                          else "projected segment leaves columns 8-170; unseen object shape is not accepted")

    # Far board: each marker keeps its own real colour centre.
    far = {"allowed_heights_m": list(FAR_HEIGHTS), "markers": [], "compatible_intervals": []}
    far_visible = True
    shared = [FAR_HEIGHTS[0], FAR_HEIGHTS[1]]
    for name, point in FAR_MARKS:
        target = {"red": RED, "blue": BLUE}[name]
        primary_mark = locate_marker(primary, point, target)
        x, y = point
        # The secondary marker must lie inside the card; search around the
        # in-card midpoint of the projection window for the allowed H range.
        proj_lo = max(0, x - k / FAR_HEIGHTS[0])
        proj_hi = min(CARD_WIDTH - 1, x - k / FAR_HEIGHTS[1])
        search_centre = ((proj_lo + proj_hi) / 2, y)
        secondary_mark = locate_marker(secondary, search_centre, target, radius=8)
        if primary_mark is None or secondary_mark is None:
            far_visible = False
            far["markers"].append({"name": name, "primary": primary_mark, "secondary": secondary_mark,
                                   "status": "missing or unsupported real colour centre"})
            continue
        observed_shift = x - secondary_mark["centroid"][0]
        d = disparity(observed_shift)
        interval = clip_interval(compatible_height(d, k), FAR_HEIGHTS)
        shared = [max(shared[0], interval[0]), min(shared[1], interval[1])]
        far["markers"].append({"name": name, "primary": primary_mark, "secondary": secondary_mark,
                               "observed_continuous_shift_px": rounded(observed_shift, 4),
                               "recorded_disparity_px": d})
        far["compatible_intervals"].append({"mark": name, "disparity_px": d,
                                            "compatible_h_m": [rounded(interval[0], 4), rounded(interval[1], 4)]})
    same_board_consistent = shared[0] <= shared[1]
    shared_width = rounded(shared[1] - shared[0], 4) if same_board_consistent else None
    far["shared_compatible_h_m"] = [rounded(shared[0], 4), rounded(shared[1], 4)] if same_board_consistent else None
    far["shared_width_m"] = shared_width
    far_signed = far_visible and same_board_consistent and shared_width is not None and shared_width <= FAR_WIDTH_LIMIT
    far["height_signed"] = far_signed
    if not far_visible:
        far["reason"] = "Both real colour centres must be supported in the secondary original; a missing marker " \
                        "cannot be replaced by a nominal height."
    elif not same_board_consistent:
        far["reason"] = "Each marker is separately explainable but no single real height fits both markers on " \
                        "the same board; the return frame is rejected for the far board."
    elif not far_signed:
        far["reason"] = f"Both markers are visible but the shared compatible-height band is {shared_width} m " \
                        f"wide, exceeding the 1.8 m limit; height is withheld."

    delivered = {"near_full_shape": near_delivered, "far_height": far_signed}
    blockers = []
    if not baseline_in_range:
        blockers.append(f"Read baseline {read_b:g} m is outside the installable rail range 0.35-3.6 m.")
    if primary_missing:
        blockers.append("Primary original is missing supported work-card markers: " + ", ".join(primary_missing))
    if far_visible and not same_board_consistent:
        # Both markers share one real height on the same board; readings that
        # only work separately are a hard rejection, not a withheld signature.
        blockers.append("Far board return rejected: the two markers are individually explainable but no single "
                        "real height is compatible with both disparity readings on the same board.")
    usable = not blockers and (near_delivered or far_signed)
    reason = "; ".join(blockers) if blockers else (
        "Near board full shape verified and far board height signed." if near_delivered and far_signed else
        "Near board full shape verified; far board height withheld as planned." if near_delivered else
        "Far board height signed; near board full shape could not be delivered at the read baseline." if far_signed else
        "Neither board commitment is met by the actual return frame; evidence retained, no signature issued."
    )
    return {
        "title": "Stereo translation baseline verification",
        "mode": "verify",
        "statistics": {
            "actual_baseline_m": rounded(read_b, 4),
            "raw_ruler_pixels": pointer["raw_pixels"],
            "near_full_shape_delivered": near_delivered,
            "far_height_signed": far_signed,
            "far_shared_width_m": shared_width,
            "baseline_in_range": baseline_in_range,
        },
        "card": {"width": CARD_WIDTH, "height": CARD_HEIGHT, "origin": "zero-based pixel centres"},
        "shift_rule": "p = 80 b / H original pixels leftward; integer disparity, half cell rounds up",
        "ruler_reading": pointer,
        "actual_baseline_m": rounded(read_b, 4),
        "baseline_within_installable_range": baseline_in_range,
        "primary_marker_checks": checks,
        "near_board": near,
        "far_board": far,
        "delivered": delivered,
        "given_up": [] if far_signed else [
            "Far board height measurement at this baseline (shared compatible-height band exceeds 1.8 m "
            "or a real marker is unsupported)."
        ],
        "decision": {"usable": usable, "reason": reason},
        "legend": "Actual baseline comes only from the secondary rail ruler image; the primary original is "
                  "never used as the return frame and a nominal b is never substituted.",
    }


def _blocked_report(primary, secondary, checks, pointer, primary_missing, reason):
    return {
        "title": "Stereo translation baseline verification",
        "mode": "verify",
        "statistics": {
            "actual_baseline_m": None, "near_full_shape_delivered": False,
            "far_height_signed": False, "baseline_in_range": False,
        },
        "card": {"width": CARD_WIDTH, "height": CARD_HEIGHT, "origin": "zero-based pixel centres"},
        "ruler_reading": pointer,
        "primary_marker_checks": checks,
        "near_board": {"full_shape_delivered": False},
        "far_board": {"height_signed": False},
        "delivered": {"near_full_shape": False, "far_height": False},
        "given_up": ["Far board height measurement.", "Near board full shape until the ruler is readable."],
        "decision": {"usable": False, "reason": reason},
        "legend": "Verification blocked pending a readable secondary ruler and complete primary markers.",
    }


def stereo_baseline(primary, secondary=None, params=None):
    # The framework always passes the parameter mapping as the last positional
    # argument; with two frames it is the third argument.
    if isinstance(secondary, dict):
        params, secondary = secondary, None
    params = params or {}
    if secondary is None:
        report = _plan_report(primary, params)
    else:
        report = _verify_report(primary, secondary, params)
    rows, cols = primary.shape
    support = np.ones((rows, cols), dtype=bool)
    main = np.where(primary.valid, 1.0, np.nan)
    arrays = {"main": main, "support": support}
    if secondary is not None:
        near_plane = np.zeros((rows, cols), dtype=bool)
        far_plane = np.zeros((rows, cols), dtype=bool)
        pointer_plane = np.zeros((rows, cols), dtype=bool)
        for x, y in NEAR_ENDS:
            near_plane[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = True
        for _name, (x, y) in FAR_MARKS:
            far_plane[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = True
        reading = read_pointer(secondary)
        if reading is not None:
            px = int(round(reading["pointer_column"]))
            pointer_plane[RAIL_ZERO[1], RAIL_ZERO[0]:px + 1] = True
        arrays.update({"path": near_plane, "obstruction": far_plane, "second_only": pointer_plane})
    return report, arrays
