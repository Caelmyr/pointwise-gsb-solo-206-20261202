"""Separate procedural daytime photographs of a fixed wide-angle site."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .colour import linear_to_srgb
from .frame import Frame, Scene


TRAINING_SOURCE = "cloudframe-cf05-day-sky-v1"
TRAINING_LABEL = "CF-05 · East roof sky station"
WIDTH, HEIGHT = 552, 480
CENTRE = (275.5, 239.5)
RADIUS = 222


@dataclass(frozen=True)
class Exposure:
    title: str
    minute: int
    seed: int
    drift_x: float
    drift_y: float
    sun_x: float
    sun_y: float


EXPOSURES = (
    Exposure("01 · 09:00 reference", 0, 4801, -46, 5, 402, 145),
    Exposure("02 · 09:08 cloud edge", 8, 4883, -26, 0, 391, 138),
    Exposure("03 · 09:17 break", 17, 4917, -6, -9, 378, 127),
    Exposure("04 · 09:29 bank", 29, 5019, 18, -11, 364, 117),
    Exposure("05 · 09:43 clearing", 43, 5117, 47, -17, 348, 105),
)


def png(data):
    stream = BytesIO()
    Image.fromarray(data).save(stream, "PNG")
    return stream.getvalue()


def ground_outline(x, y):
    # Around the horizon there is a low ridge, a rooftop with one aerial and a mast.
    ridge = y > 400 + 8 * np.sin(x / 21) + 7 * np.cos(x / 39)
    house = (x > 112) & (x < 245) & (y > 365 + .35 * abs(x - 182))
    high = (x > 414) & (x < 469) & (y > 325)
    aerial = (abs(x - 432) < 2) & (y > 290)
    mast_arm = (abs(x - 435) < 23) & (y > 306) & (y < 311)
    return ridge | house | high | aerial | mast_arm


def original(exposure):
    y, x = np.indices((HEIGHT, WIDTH), dtype=float)
    radius = np.hypot(x - CENTRE[0], y - CENTRE[1])
    inside = radius <= RADIUS
    rng = np.random.default_rng(exposure.seed)
    haze = np.clip((radius / RADIUS)**2, 0, 1)
    sky = np.empty((HEIGHT, WIDTH, 3), dtype=float)
    sky[:] = (.085, .252, .483)
    sky += haze[..., None] * np.array([.225, .219, .145])
    sun_distance = np.hypot(x - exposure.sun_x, y - exposure.sun_y)
    diffuse_light = .14 * np.exp(-sun_distance**2 / (2 * 66**2))
    sky += diffuse_light[..., None] * np.array([1.1, 1., .7])
    moved_x = x - exposure.drift_x
    moved_y = y - exposure.drift_y
    clouds = np.zeros(x.shape)
    for cx, cy, sx, sy, weight in (
        (154, 186, 73, 35, .70), (221, 152, 56, 33, .62), (290, 201, 52, 36, .60),
        (171, 266, 69, 24, .66), (366, 241, 58, 31, .56), (320, 118, 43, 16, .55),
        (415, 310, 71, 29, .72), (131, 102, 44, 19, .67),
    ):
        clouds += weight * np.exp(-((moved_x - cx) / sx)**2 - ((moved_y - cy) / sy)**2)
    coarse = gaussian_filter(rng.normal(0, 1, x.shape), 5.5) * 2.2
    fibrous = .08 * np.sin((moved_x - 2 * moved_y) / 14) + .04 * np.cos(moved_x / 4.7)
    cloud_alpha = np.clip((clouds + coarse + fibrous - .38) * 1.75, 0, .89)
    cloud_light = (.60 + .28 * np.exp(-sun_distance / 150) + coarse * .16)[..., None]
    cloud_tint = cloud_light * np.array([1., 1.01, 1.06])
    sky = sky * (1 - cloud_alpha[..., None]) + cloud_tint * cloud_alpha[..., None]
    glare = .92 * np.exp(-sun_distance**2 / (2 * (11 + exposure.minute / 16)**2))
    disc = sun_distance <= 6
    sky += glare[..., None]
    sky[disc] = (1., 1., 1.)
    roof = ground_outline(x, y)
    roof_noise = .015 * np.sin(x / 17) + .004 * np.cos((y + x) / 17)
    sky[roof] = np.array([.092, .084, .072]) + roof_noise[roof, None]
    sky += rng.normal(0, .0024, sky.shape)
    sky[~inside] = (.016, .019, .027)
    west_reflection = (x > 32) & (x < 58) & (y > 102) & (y < 212) & ~inside
    sky[west_reflection] = (.035, .041, .047)
    return linear_to_srgb(np.clip(sky, 0, 1))


def support(exposure):
    y, x = np.indices((HEIGHT, WIDTH))
    valid = np.ones(x.shape, dtype=bool)
    if exposure.minute == 8:
        valid[184:219, 102:127] = False
    elif exposure.minute == 17:
        valid &= ~(((x - 367) / 17)**2 + ((y - 194) / 23)**2 <= 1)
    elif exposure.minute == 29:
        valid[330:350, 273:313] = False
    elif exposure.minute == 43:
        valid[109:140, 224:243] = False
    return valid


def survey_frames():
    date = datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc)
    frames = []
    for exposure in EXPOSURES:
        photo = original(exposure)
        known = support(exposure)
        metadata = Scene.read({
            "name": exposure.title,
            "captured_at": (date + timedelta(minutes=exposure.minute)).isoformat(),
            "instrument": "Procedural fixed sky camera",
            "orientation": "upright",
            "light_mode": "daylight",
            "specimen_kind": "wide-angle-sky",
            "specimen_part": "sky-field",
            "stage": "observation",
            "mm_per_pixel": .00345,
            "sky_centre_x": CENTRE[0],
            "sky_centre_y": CENTRE[1],
            "horizon_radius_px": RADIUS,
            "north_offset_deg": 0,
            "notes": "Procedural daylight view. Ground geometry is fixed while cloud, solar position and support differ by frame.",
        }, synthetic=True)
        frames.append(Frame(photo, known, metadata, png(photo), png(known.astype(np.uint8) * 255)))
    return frames
