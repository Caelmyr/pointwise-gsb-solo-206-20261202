"""Detector-plane and angular measurements for a fixed equidistant sky camera."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_propagation, distance_transform_edt

from .colour import luminance_from_frame
from .cover import share
from .registration import fit_registration
from .spatial import along_line, image_points, read_polygon, sample, warp
from .values import InputError, integer, rounded, sequence, value_range


@dataclass(frozen=True)
class Camera:
    centre_x: float
    centre_y: float
    radius: float
    north: float

    def coordinates(self, x, y):
        dx = x - self.centre_x
        dy = y - self.centre_y
        radial = np.hypot(dx, dy)
        bearing = (np.degrees(np.arctan2(dx, -dy)) - self.north) % 360
        elevation = 90 * (1 - radial / self.radius)
        return bearing, elevation, radial

    def pixel_area(self, radial):
        pitch = np.pi / (2 * self.radius)
        return pitch**2 * np.sinc(radial * pitch / np.pi)


def camera_for(frame):
    metadata = frame.metadata
    if metadata.horizon_radius_px is None:
        raise InputError("Record the zenith and horizon radius for this camera first.")
    return Camera(metadata.sky_centre_x, metadata.sky_centre_y, metadata.horizon_radius_px, metadata.north_offset_deg)


def angular_position(frame, x, y):
    if frame.metadata.horizon_radius_px is None:
        return None
    camera = camera_for(frame)
    azimuth, elevation, radius = camera.coordinates(x, y)
    if elevation < 0:
        return None
    return {
        "azimuth_degrees": rounded(azimuth, 4) if radius > 1e-7 else None,
        "elevation_degrees": rounded(elevation, 4),
    }


def sectors(azimuth, elevation, options):
    start = value_range(options.get("azimuth_start_deg", 0), "Azimuth start", -360, 360)
    end = value_range(options.get("azimuth_end_deg", 360), "Azimuth end", -360, 360)
    lower = value_range(options.get("minimum_elevation_deg", 0), "Minimum elevation", 0, 90)
    upper = value_range(options.get("maximum_elevation_deg", 90), "Maximum elevation", 0, 90)
    if upper < lower or start == end:
        raise InputError("Choose an elevation range and a directed azimuth span.")
    if abs(end - start) >= 360:
        azimuth_allowed = np.ones_like(azimuth, dtype=bool)
    else:
        azimuth_allowed = (azimuth - start) % 360 <= (end - start) % 360
    return azimuth_allowed & (elevation >= lower) & (elevation <= upper)


@dataclass(frozen=True)
class SkyField:
    domain: np.ndarray
    silhouette: np.ndarray
    seen: np.ndarray
    clipped: np.ndarray
    light: np.ndarray
    angles: tuple
    area: np.ndarray

    @property
    def available(self):
        return self.seen & ~self.silhouette & ~self.clipped

    @property
    def gaps(self):
        return self.domain & ~self.seen

    def layers(self, usable=None):
        selected = self.available if usable is None else usable
        return {
            "main": np.where(self.seen, self.light, np.nan),
            "support": self.seen,
            "selection": selected,
            "obstruction": self.seen & self.silhouette,
            "clipping": self.clipped,
            "gaps": self.gaps,
        }

    def solid(self, mask):
        return rounded(self.area[mask].sum(), 6)


def sky_field(frame, options, *, apply_sector=True):
    camera = camera_for(frame)
    outline, polygon = read_polygon(options.get("points"), frame.shape)
    y, x = np.indices(frame.shape, dtype=float)
    azimuth, elevation, radial = camera.coordinates(x, y)
    domain = polygon & (radial <= camera.radius)
    if apply_sector:
        domain &= sectors(azimuth, elevation, options)
    if not domain.any():
        raise InputError("The marked region and angular sector have no sky-camera pixels in common.")
    ground = np.zeros(frame.shape, dtype=bool)
    obstacles = sequence(options.get("obstructions", []), "Known obstruction polygons", 0, 12)
    for points in obstacles:
        _, cover = read_polygon(points, frame.shape)
        ground |= cover
    light, valid = luminance_from_frame(frame)
    measured = valid & domain
    clip_code = integer(options.get("clip_code", 253), "High clipping code", 220, 255)
    clipped = measured & ~ground & np.any(frame.rgb >= clip_code, axis=-1)
    return outline, SkyField(domain, ground, measured, clipped, light, (azimuth, elevation), camera.pixel_area(radial))


def coverage_values(field, subset=None):
    section = field.domain if subset is None else field.domain & subset
    available = section & field.available
    part = int(section.sum())
    return {
        "requested_pixels": part,
        "observed_sky_pixels": int(available.sum()),
        "observed_obstruction_pixels": int((section & field.seen & field.silhouette).sum()),
        "clipped_sky_pixels": int((section & field.clipped).sum()),
        "unmeasured_pixels": int((section & field.gaps).sum()),
        "projected_steradians": field.solid(section),
        "observed_sky_steradians": field.solid(available),
        "observed_sky_fraction": share(available.sum(), part),
    }


def sector_coverage(frame, options):
    outline, field = sky_field(frame, options)
    azimuth, elevation = field.angles
    rows = []
    for bearing in range(0, 360, 45):
        for height in (0, 30, 60):
            sector = (azimuth - bearing) % 360 < 45
            band = (elevation >= height) & (elevation < height + 30 if height < 60 else elevation <= 90)
            measured = coverage_values(field, sector & band)
            if measured["requested_pixels"]:
                rows.append({"bearing_start_deg": bearing, "elevation_start_deg": height, **measured})
    return {
        "title": "Angular sky coverage",
        "annotation": outline.tolist(),
        "statistics": coverage_values(field),
        "angular_sectors": rows,
        "legend": "Detector gaps, positively marked obstructions and clipped original sky pixels remain separate. Solid angle uses the recorded equidistant projection.",
    }, field.layers()


def horizon_silhouette(frame, options):
    outline, field = sky_field(frame, options, apply_sector=False)
    azimuth, elevation = field.angles
    limit = value_range(options.get("dark_limit", .17), "Maximum foreground-cue luminance", .005, .65)
    horizon_band = value_range(options.get("horizon_band_deg", 23), "Search height above horizon", 3, 60)
    candidate = field.seen & (field.light <= limit) & (elevation <= horizon_band)
    seeds = candidate & ((elevation <= 2.5) | field.silhouette)
    shape = binary_propagation(seeds, mask=candidate)
    widths = integer(options.get("azimuth_bin_deg", 10), "Azimuth report step", 5, 45)
    rows = []
    for bearing in range(0, 360, widths):
        selection = ((azimuth - bearing) % 360 < min(widths, 360 - bearing)) & field.domain
        detected = shape & selection
        gap = selection & (elevation <= horizon_band) & ~field.seen
        if selection.any():
            rows.append({
                "bearing_from_deg": bearing,
                "bearing_to_deg": min(bearing + widths, 360),
                "detected_pixels": int(detected.sum()),
                "highest_observed_cue_deg": rounded(elevation[detected].max(), 4) if detected.any() else None,
                "missing_near_horizon": int(gap.sum()),
            })
    return {
        "title": "Horizon obstruction cues",
        "annotation": outline.tolist(),
        "statistics": {
            "observed_foreground_cue_pixels": int(shape.sum()),
            "foreground_cue_steradians": field.solid(shape),
            "searched_pixels": int((field.domain & (elevation <= horizon_band)).sum()),
            "missing_near_horizon": int((field.gaps & (elevation <= horizon_band)).sum()),
        },
        "horizon_bearings": rows,
        "legend": "Dark samples must connect to the photographed horizon or a marked obstruction. Cues are visual observations, with unmeasured sectors kept open.",
    }, field.layers(shape) | {"obstruction": shape}


def glare_footprint(frame, options):
    outline, field = sky_field(frame, options, apply_sector=False)
    halo_radius = integer(options.get("halo_radius_px", 22), "Glare search radius in detector pixels", 2, 100)
    limit = value_range(options.get("minimum_light", .50), "Minimum halo luminance", 0.05, 1)
    if field.clipped.any():
        near = distance_transform_edt(~field.clipped) <= halo_radius
        halo = near & field.available & (field.light >= limit)
        unknown = near & field.gaps
    else:
        halo = np.zeros(frame.shape, dtype=bool)
        unknown = halo.copy()
    at = None
    if field.clipped.any():
        y, x = np.nonzero(field.clipped)
        at = angular_position(frame, x.mean(), y.mean())
    return {
        "title": "Glare and clipping footprint",
        "annotation": outline.tolist(),
        "statistics": {
            "original_clipped_pixels": int(field.clipped.sum()),
            "illuminated_halo_pixels": int(halo.sum()),
            "unmeasured_near_glare": int(unknown.sum()),
            "clipped_steradians": field.solid(field.clipped),
            "halo_steradians": field.solid(halo),
            "clipped_centroid_azimuth_deg": at["azimuth_degrees"] if at else None,
            "clipped_centroid_elevation_deg": at["elevation_degrees"] if at else None,
        },
        "legend": "The halo is measured near actual clipped codes. A saturated detector region is never filled in from its brighter neighbours.",
    }, field.layers(halo) | {"glint": halo, "uncertain": unknown}


def cloud_edge_profile(frame, options):
    camera = camera_for(frame)
    points = image_points(options.get("points"), frame.shape, "Cloud edge coordinates", 2, 24)
    stride = value_range(options.get("step_px", 3), "Profile step in pixels", .5, 35)
    offset = value_range(options.get("band_offset_px", 5), "Sideband offset in pixels", 1, 30)
    width = integer(options.get("band_width_px", 3), "Sideband width in pixels", 1, 12)
    _, field = sky_field(frame, {**options, "points": None}, apply_sector=False)
    profile = along_line(points, stride, 1)
    transverse = np.column_stack([-profile.tangents[:, 1], profile.tangents[:, 0]])
    distances = offset + np.arange(width, dtype=float)
    backs = profile.pixels[:, None, :] - transverse[:, None, :] * distances[None, :, None]
    fronts = profile.pixels[:, None, :] + transverse[:, None, :] * distances[None, :, None]
    left, _ = sample(field.light, field.available, backs)
    right, _ = sample(field.light, field.available, fronts)
    valid_left = np.isfinite(left).all(axis=1)
    valid_right = np.isfinite(right).all(axis=1)
    jointly = valid_left & valid_right
    signed = np.where(jointly, np.nan_to_num(right).mean(axis=1) - np.nan_to_num(left).mean(axis=1), np.nan)
    yx = np.rint(profile.pixels[:, ::-1]).astype(int)
    locations = np.zeros(frame.shape, bool)
    holes = np.zeros(frame.shape, bool)
    yx[:, 0] = yx[:, 0].clip(0, frame.shape[0] - 1)
    yx[:, 1] = yx[:, 1].clip(0, frame.shape[1] - 1)
    locations[yx[jointly, 0], yx[jointly, 1]] = True
    holes[yx[~jointly, 0], yx[~jointly, 1]] = True
    rows = []
    for i, pos in enumerate(profile.pixels):
        coordinate = angular_position(frame, *pos) or {}
        rows.append({
            "x": rounded(pos[0], 4), "y": rounded(pos[1], 4),
            "azimuth_degrees": coordinate.get("azimuth_degrees"), "elevation_degrees": coordinate.get("elevation_degrees"),
            "left_linear": rounded(left[i].mean(), 6) if valid_left[i] else None,
            "right_linear": rounded(right[i].mean(), 6) if valid_right[i] else None,
            "right_minus_left": rounded(signed[i], 6) if jointly[i] else None,
        })
    return {
        "title": "Cloud edge sidebands",
        "annotation": points.tolist(),
        "statistics": {
            "stations": len(rows),
            "paired_stations": int(jointly.sum()),
            "left_only": int((valid_left & ~valid_right).sum()),
            "right_only": int((valid_right & ~valid_left).sum()),
            "median_signed_contrast": rounded(np.median(signed[jointly]), 6) if jointly.any() else None,
        },
        "stations": rows,
        "legend": "The sides are taken from the marked trace direction. Shared sensor support, clipping and obstructions govern each side independently.",
    }, field.layers(locations) | {"path": locations, "uncertain": holes}


def capture_pair(first, second, options):
    outline, field = sky_field(first, options)
    next_options = {**options, "points": None, "obstructions": []}
    _, later = sky_field(second, next_options, apply_sector=False)
    transform, fit = fit_registration(first, second, options)
    displaced, _ = warp(later.light, later.available, transform, first.shape)
    available = field.domain & ~field.silhouette & np.isfinite(displaced)
    both = field.available & available
    earlier_only = field.available & ~available
    later_only = available & ~field.available
    missing = field.domain & ~(field.available | available | field.silhouette)
    changes = np.where(both, displaced - field.light, np.nan)
    cutoff = value_range(options.get("delta_light", .08), "Minimum linear brightness change", .001, 1)
    return {
        "title": "Registered sky comparison",
        "annotation": outline.tolist(),
        "statistics": {
            "common_usable_pixels": int(both.sum()),
            "first_only_pixels": int(earlier_only.sum()),
            "second_only_pixels": int(later_only.sum()),
            "neither_usable_pixels": int(missing.sum()),
            "brightened_pixels": int(np.count_nonzero(changes >= cutoff)),
            "darkened_pixels": int(np.count_nonzero(changes <= -cutoff)),
            "median_signed_change": rounded(np.median(changes[both]), 6) if both.any() else None,
        },
        "transform": transform.tolist(),
        "registration": fit,
        "legend": "The second original is located in the reference scan. Change is read only where the two sources are usable.",
    }, {"main": changes, "support": both, "first_only": earlier_only, "second_only": later_only,
        "gaps": missing, "obstruction": field.seen & field.silhouette}


def same_sector_series(captures, options):
    anchor = captures[0]
    outline, base = sky_field(anchor, options)
    anchor_camera = camera_for(anchor)
    light = anchor.metadata.light_mode
    if light not in {"daylight", "twilight"} or any(frame.metadata.light_mode != light for frame in captures):
        raise InputError("Pick captures taken under the same recorded light type.")
    if any(frame.shape != anchor.shape or camera_for(frame) != anchor_camera for frame in captures):
        raise InputError("Pick captures on a single fixed detector grid with the same recorded orientation.")
    ordered = sorted(captures, key=lambda frame: frame.metadata.captured_at)
    dates = [frame.metadata.captured_at for frame in ordered]
    if len(dates) != len(set(dates)):
        raise InputError("Use distinct recorded capture times for a chronological comparison.")
    fields = [sky_field(frame, options)[1] for frame in ordered]
    joint = np.logical_and.reduce([field.available for field in fields])
    cutoff = value_range(options.get("change_limit", .06), "Change in median whole-field luminance", .002, 1)
    rows = []
    initial = None
    previous = None
    for frame, field in zip(ordered, fields, strict=True):
        own = np.median(field.light[field.available]) if field.available.any() else None
        common = np.median(field.light[joint]) if joint.any() else None
        if not rows:
            initial = common
        since_first = common - initial if common is not None and initial is not None else None
        interval = common - previous if common is not None and previous is not None else None
        rows.append({
            "capture": frame.metadata.name,
            "time": frame.metadata.captured_at,
            "usable_pixels": int(field.available.sum()),
            "clipped_pixels": int(field.clipped.sum()),
            "missing_pixels": int(field.gaps.sum()),
            "individually_measured_median": rounded(own, 6) if own is not None else None,
            "shared_pixels_only_median": rounded(common, 6) if common is not None else None,
            "difference_from_first": rounded(since_first, 6) if since_first is not None else None,
            "difference_from_previous": rounded(interval, 6) if interval is not None else None,
            "interval_above_change_limit": bool(abs(interval) >= cutoff) if interval is not None else None,
        })
        previous = common
    values = np.stack([field.light for field in fields])
    spread = np.nanmax(np.where(joint, values, 0), axis=0) - np.nanmin(np.where(joint, values, 0), axis=0)
    return {
        "title": "Time series on one sky sector",
        "annotation": outline.tolist(),
        "statistics": {
            "captures": len(rows), "shared_usable_pixels": int(joint.sum()),
            "shared_usable_steradians": base.solid(joint),
            "variability_pixels": int((joint & (spread >= cutoff)).sum()),
        },
        "ordered_captures": rows,
        "legend": "Each original remains independent. The common-support series uses precisely the same detector sites at every recorded time.",
    }, {
        "main": np.where(joint, spread, np.nan), "support": joint, "selection": joint,
        "gaps": base.domain & ~joint & ~base.silhouette,
        "obstruction": base.seen & base.silhouette,
    }
