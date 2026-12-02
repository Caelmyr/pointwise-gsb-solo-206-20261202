"""Generate the primary teaching-card original and independent secondary returns.

All images are 320x128 8-bit PNGs with their own monochrome support mask.
Outputs land in separate scenario directories; run with python -I.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 320, 128
BACKGROUND = (24, 28, 34)

CYAN = (0, 200, 200)
RED = (220, 40, 40)
BLUE = (50, 90, 230)
MAGENTA = (220, 0, 220)
GRAY = (90, 96, 104)

NEAR_ENDS = [(20, 56), (32, 56)]
FAR_MARKS = [("red", 92, 68, RED), ("blue", 132, 74, BLUE)]
ZERO = (8, 10)
PX_PER_M = 80.0


def blank():
    rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    rgb[:] = BACKGROUND
    mask = np.ones((HEIGHT, WIDTH), dtype=np.uint8) * 255
    return rgb, mask


def square(rgb, mask, x, y, colour, half=1, supported=True):
    for j in range(y - half, y + half + 1):
        for i in range(x - half, x + half + 1):
            if 0 <= j < HEIGHT and 0 <= i < WIDTH:
                rgb[j, i] = colour
                mask[j, i] = 255 if supported else 0


def primary(out_dir):
    rgb, mask = blank()
    # Independent support mask: a few unsupported detector corners, never on a marker.
    for j, i in ((2, 300), (3, 300), (126, 301), (127, 301), (64, 302)):
        mask[j, i] = 0
        rgb[j, i] = (6, 8, 10)
    square(rgb, mask, *ZERO, MAGENTA)
    for x, y in NEAR_ENDS:
        square(rgb, mask, x, y, CYAN)
    for _name, x, y, colour in FAR_MARKS:
        square(rgb, mask, x, y, colour)
    # A few neutral board ticks so the card is not empty; none imitate marker colours.
    for x in range(60, 300, 24):
        square(rgb, mask, x, 110, GRAY, half=0)
    Image.fromarray(rgb).save(out_dir / "primary.png")
    Image.fromarray(mask).save(out_dir / "primary-mask.png")


def secondary(out_dir, scenario, b, near_h, far_h, *, pointer_supported=True,
              drop_marker=None, near_out_of_bounds=False, same_colour=True, tamper_blue=0):
    rgb, mask = blank()
    k = PX_PER_M * b
    # Independent mask with its own unsupported pixels, in different places.
    for j, i in ((1, 295), (126, 20), (100, 305), (70, 306)):
        mask[j, i] = 0
        rgb[j, i] = (6, 8, 10)
    # Ruler zero stays fixed; the magenta pointer encodes the ACTUAL baseline.
    square(rgb, mask, *ZERO, MAGENTA)
    # Every scenario baseline is an integer number of rail pixels (b = n/80 m).
    pointer_x = ZERO[0] + int(round(k))
    if pointer_supported:
        square(rgb, mask, pointer_x, ZERO[1], MAGENTA)
    else:
        # Origin colour present on the detector but not supported: it must not
        # be treated as real evidence through the secondary's own mask.
        square(rgb, mask, pointer_x, ZERO[1], MAGENTA, supported=False)
    # Near board cyan ends shifted left by p=80b/H.
    for x, y in NEAR_ENDS:
        sx = int(math.floor(x - k / near_h + 0.5))
        square(rgb, mask, sx, y, CYAN)
    # Far board markers keep their own real colour centres.
    for name, x, y, colour in FAR_MARKS:
        sx = int(math.floor(x - k / far_h + 0.5))
        if name == "blue" and tamper_blue:
            sx += tamper_blue
        used = colour if same_colour or name != drop_marker else GRAY
        if name == drop_marker:
            mask[y, sx] = 0
        square(rgb, mask, sx, y, used)
    for x in range(60, 300, 24):
        square(rgb, mask, x, 110, GRAY, half=0)
    name = f"secondary-{scenario}.png"
    Image.fromarray(rgb).save(out_dir / name)
    Image.fromarray(mask).save(out_dir / (name.replace(".png", "-mask.png")))
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    primary(out)
    manifest = {}
    # Planned position 0.55 m; return close to plan but not identical, true
    # heights unknown to the tool. Pointer sits at 47 raw columns (0.5875 m),
    # inside the half cell that reads back as 0.55 m.
    manifest["near_ok"] = secondary(out, "near-ok-47px", 47.0 / 80.0, 4.37, 19.6)
    # A far-board-only scenario inside a large-baseline signable window.
    manifest["far_ok"] = secondary(out, "far-ok-3p0", 3.0, 4.7, 20.4)
    # Over-travelled rig: b=1.05 m reads back as 1.0 m on the half-metre grid,
    # pushing the near segment's worst-case left column to 20-80/4=0, well
    # outside column 8; the near full shape cannot be released.
    manifest["over"] = secondary(out, "overtravel-1p05", 1.05, 4.2, 19.0)
    # Pointer origin colour unsupported: baseline cannot be read back.
    manifest["nopointer"] = secondary(out, "no-pointer-0p55", 0.55, 4.5, 20.0, pointer_supported=False)
    # A real far marker is unsupported in the secondary mask.
    manifest["dropblue"] = secondary(out, "drop-blue-0p55", 0.55, 4.5, 20.0, drop_marker="blue")
    # Half-cell readback: pointer at 60 integer columns = 0.75 m raw. On the
    # half-metre grid this is an exact midpoint (tie) between 0.5 m and 1.0 m;
    # the half-cell rule resolves the tie up to the larger reading 1.0 m.
    manifest["halfcell"] = secondary(out, "half-cell-60px", 0.75, 4.8, 21.2)
    # Same-board contradiction: the blue marker is shifted an extra 4 px so its
    # disparity implies a different real height than the red marker; each is
    # locally explainable but no single height fits the shared board.
    manifest["conflict"] = secondary(out, "conflict-0p55", 0.55, 4.5, 20.0, tamper_blue=4)
    (out / "scenarios.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
