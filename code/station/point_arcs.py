"""Seven visible sleeve flanks in the point-controller camera image."""

import cv2
import numpy as np


SAMPLE_COUNT = 96
ANGLES = np.arange(SAMPLE_COUNT, dtype=np.float32) * np.float32(2*np.pi/SAMPLE_COUNT)
RAYS = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=-1)
# The user's inner-to-outer labels are image boundaries rather than CAD
# stations. These approximate seeds are used only to locate neutral flanks.
RADII_PX = np.float32([76, 106, 168, 232, 317, 408, 518])
CENTER_OFFSETS_PX = np.float32([[6, 8], [8, 13], [12, 19], [15, 20], [18, 21], [21, 22], [24, 23]])
REFERENCE_SEARCH_PX = np.float32([12, 14, 20, 23, 29, 31, 34])
POLARITY = np.float32([-1, -1, 1, 1, 1, 1, 1])
# Point displacement is a seed for correspondence only, never a contour.
SHIFT_SEED_WEIGHT = np.float32([1., .85, .68, .48, .30, .16, .06])
NEUTRAL_EDGE_OFFSETS = np.arange(-19, 20, dtype=np.float32)
CURRENT_EDGE_OFFSETS = np.arange(-4, 5, dtype=np.float32)
LK = dict(winSize=(15, 15), maxLevel=2,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, .04),
          flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=.00004)
INNER_RADII = np.arange(63., 149., 1.5, dtype=np.float32)
TIP_SECTORS = 24
TIP_CENTER_RATIO = .64
DOT_KERNEL = np.ones((5, 5), dtype=np.uint8)
ANNULUS_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
FIT_ANGLES = np.linspace(0., 2.*np.pi, 97)
FIT_RADIAL = np.column_stack((np.cos(FIT_ANGLES), np.sin(FIT_ANGLES)))


def unavailable(ring_id, reference=None):
    return dict(id=ring_id, paths=[], points=[], curve=[], status="not_visible",
                coverage_pct=0., ovality_pct=None,
                major_px=None, minor_px=None, reference_ovality_pct=reference)


def shrink(gray):
    if gray.shape != (720, 1280) or gray.dtype != np.uint8:
        raise ValueError("环线需要 1280×720 的灰度相机原图")
    return cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)


def edge_candidates(gray, anchors, normals, offsets, radius_limits=None):
    offsets_extended = np.arange(offsets[0]-2, offsets[-1]+3, dtype=np.float32)
    locations = anchors[:, :, None, :] + normals[:, :, None, :] * offsets_extended[None, None, :, None]
    flat = locations.reshape(-1, len(offsets_extended), 2)
    levels = cv2.remap(gray, flat[..., 0], flat[..., 1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    levels = levels.reshape(*anchors.shape[:2], -1)
    steps = (levels[..., 4:] - levels[..., :-4]) * POLARITY[:, None, None]
    scores = steps - .48*np.abs(offsets)[None, None, :]
    if radius_limits is not None:
        scores = np.where(np.abs(offsets)[None, None, :] <= radius_limits[:, None, None], scores, -np.inf)
    best = scores.argmax(axis=-1)
    peak = np.take_along_axis(steps, best[..., None], axis=-1)[..., 0]
    # Sub-sample the measured gradient peak. Each location retains its own
    # evidence, including when a neighboring edge is missing.
    lo = np.take_along_axis(steps, np.maximum(best-1, 0)[..., None], axis=-1)[..., 0]
    hi = np.take_along_axis(steps, np.minimum(best+1, len(offsets)-1)[..., None], axis=-1)[..., 0]
    denom = 2.*(lo + hi - 2.*peak)
    sub = np.divide(lo - hi, denom, out=np.zeros_like(lo), where=denom < -1e-3)
    adjustment = offsets[best] + np.clip(sub, -.5, .5)
    points = anchors + adjustment[..., None] * normals
    h, w = gray.shape
    inside = (points[..., 0] >= 4) & (points[..., 0] < w-4)
    inside &= (points[..., 1] >= 4) & (points[..., 1] < h-4)
    return points, peak, inside


def sections(points, valid):
    if not valid.any():
        return []
    if valid.all():
        return [np.round(2.*np.vstack((points, points[:1])).astype(float), 1).tolist()]
    # Rotate at a true gap, so wrapping around the angular origin does not
    # introduce an artificial split or bridge an occluded section.
    start = int(np.flatnonzero(~valid)[0])
    ordered = (np.arange(len(points)) + start) % len(points)
    marked = ordered[valid[ordered]]
    cuts = np.flatnonzero((np.diff(marked) + len(points)) % len(points) != 1)+1
    return [np.round(2.*points[group].astype(float), 1).tolist()
            for group in np.split(marked, cuts) if len(group) >= 3]


def supported_runs(valid):
    # Retain points only when they belong to a run of at least three.
    triple = valid & np.roll(valid, 1) & np.roll(valid, -1)
    return triple | np.roll(triple, 1) | np.roll(triple, -1)


def ellipse_distance(coords, ellipse):
    (x, y), (a, b), angle = ellipse
    u, v = (coords - (x, y)).T
    angle = np.deg2rad(angle)
    xr, yr = u*np.cos(angle) + v*np.sin(angle), -u*np.sin(angle) + v*np.cos(angle)
    ar, br = max(a/2., 1.), max(b/2., 1.)
    value = (xr/ar)**2 + (yr/br)**2 - 1.
    derivative = 2.*np.hypot(xr/ar**2, yr/br**2)
    return np.abs(value) / np.maximum(derivative, 1e-5)


def ellipse_curve(ellipse, scale):
    center, diameters, angle = ellipse
    cos, sin = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    position = (FIT_RADIAL*(np.asarray(diameters)*.5)) @ np.array([[cos, sin], [-sin, cos]])
    return np.round((position + center)*scale, 1).tolist()


def ellipse_fit(points, mask):
    def supported(mask, minimum=.46):
        count = int(mask.sum())
        if count < minimum*SAMPLE_COUNT:
            return False
        ids = np.flatnonzero(mask)
        biggest_gap = np.diff(np.r_[ids, ids[0]+SAMPLE_COUNT]).max()
        return biggest_gap <= SAMPLE_COUNT*.38 and all(mask[i:i+SAMPLE_COUNT//4].sum() >= 4
                                                       for i in range(0, SAMPLE_COUNT, SAMPLE_COUNT//4))

    if not supported(mask):
        return None
    candidates = points[mask]
    fit = cv2.fitEllipseDirect(np.ascontiguousarray(candidates, dtype=np.float32))
    errors = ellipse_distance(points, fit)
    inliers = mask & (errors <= max(2.4, 2.5*float(np.median(errors[mask]))))
    if not supported(inliers, .44):
        return None
    fit = cv2.fitEllipseDirect(np.ascontiguousarray(points[inliers], dtype=np.float32))
    errors = ellipse_distance(points, fit)[inliers]
    minor, major = sorted(fit[1])
    if (not np.isfinite([minor, major]).all()
            or minor < 12. or minor < .36*major or major > 760.
            or np.percentile(errors, 90) > max(3.2, .025*minor)):
        return None
    result = dict(minor_px=round(2.*minor, 1), major_px=round(2.*major, 1),
                  ovality_pct=round(100.*(1.-minor/major), 1),
                  fit_error_p90_px=round(2.*float(np.percentile(errors, 90)), 1),
                  fit_coverage_pct=round(100.*float(inliers.mean()), 1))
    if inliers.mean() < .52:
        # Cropped rings can have two substantial opposing arcs. Refit after
        # removing two samples bordering each substantial gap. A one-ray
        # tracking hole still breaks the displayed path, without adding new
        # extrapolation boundaries to this sensitivity check.
        ids = np.flatnonzero(inliers)
        following = np.roll(ids, -1)
        gaps = (following-ids) % SAMPLE_COUNT >= 5
        ends = ids[gaps]
        starts = following[gaps]
        trim = inliers.copy()
        trim[np.r_[ends, ends-1, starts, starts+1] % SAMPLE_COUNT] = False
        if trim.sum() < .36*SAMPLE_COUNT:
            return None
        alt = cv2.fitEllipseDirect(np.ascontiguousarray(points[trim], dtype=np.float32))
        small, large = sorted(alt[1])
        ratio_change = 100.*abs(small/max(1., large) - minor/major)
        if (not np.isfinite([small, large, ratio_change]).all()
                or ratio_change > 2.5 or abs(large-major) > .03*major
                or np.linalg.norm(np.subtract(fit[0], alt[0])) > .02*major):
            return None
        result["holdout_ovality_change_pct"] = round(ratio_change, 1)
    return dict(result, curve=ellipse_curve(fit, 2.), status="fit")


def azimuth_bins(points, center):
    xy = points - center
    phase = np.arctan2(xy[:, 1], xy[:, 0]) % (2.*np.pi)
    return (phase * (TIP_SECTORS/(2.*np.pi))).astype(int) % TIP_SECTORS


def ellipse_from_cloud(points, ring_id, reference):
    result = unavailable(ring_id, reference)
    if not len(points):
        return result, None
    result.update(points=np.round(points.astype(float), 1).tolist(), status="partial")
    sector = azimuth_bins(points, np.median(points, axis=0))
    occupied = np.unique(sector)
    result["coverage_pct"] = round(100.*len(occupied)/TIP_SECTORS, 1)

    def widely_spread(coords, ellipse):
        ids = np.unique(azimuth_bins(coords, ellipse[0]))
        counts = np.bincount(ids//(TIP_SECTORS//4), minlength=4)
        return (len(coords) >= 10 and len(ids) >= 9 and counts.min() >= 2
                and np.diff(np.r_[ids, ids[0]+TIP_SECTORS]).max() <= 8)

    if len(points) < 10:
        return result, None
    fit = cv2.fitEllipseDirect(np.ascontiguousarray(points, dtype=np.float32))
    if not widely_spread(points, fit):
        return result, None
    for _ in range(2):
        errors = ellipse_distance(points, fit)
        inliers = errors <= max(4.5, min(10., 2.35*float(np.median(errors))))
        usable = points[inliers]
        if not widely_spread(usable, fit):
            return dict(result, status="ambiguous"), None
        fit = cv2.fitEllipseDirect(np.ascontiguousarray(usable, dtype=np.float32))
    minor, major = sorted(fit[1])
    error = float(np.percentile(ellipse_distance(usable, fit), 90))
    valid_size = ((60., 215.), (120., 290.), (155., 515.))[ring_id]
    if (not np.isfinite([minor, major, error]).all() or minor < 40.
            or minor/major < .26 or not valid_size[0] <= major <= valid_size[1]
            or error > (7.5 if ring_id == 0 else 8.5)):
        return dict(result, status="ambiguous"), None
    occupied = np.unique(azimuth_bins(usable, fit[0]))
    result.update(status="fit", curve=ellipse_curve(fit, 1.), points=np.round(usable.astype(float), 1).tolist(),
                  coverage_pct=round(100.*len(occupied)/TIP_SECTORS, 1),
                  minor_px=round(minor, 1), major_px=round(major, 1),
                  ovality_pct=round(100.*(1.-minor/major), 1), fit_error_p90_px=round(error, 1))
    return result, fit


class InnerBands:
    """Read visible spoke endpoints and the surrounding crown rim."""

    def __init__(self):
        self.rim_offset = np.float32([12., 18.])
        self.tip_ratio = np.full(TIP_SECTORS, TIP_CENTER_RATIO, dtype=np.float32)

    def outline(self, gray, origin):
        locations = origin + RAYS[:, None, :]*INNER_RADII[None, :, None]
        profile = cv2.remap(gray, locations[..., 0], locations[..., 1],
                            cv2.INTER_LINEAR).astype(np.float32)
        # The signed optical flank is measured on either side of each
        # candidate. Direction of the contrast keeps adjacent rings distinct.
        r = INNER_RADII[2:-2]
        darken = profile[:, :-4] - profile[:, 4:]
        scores = np.where((r >= 76.) & (r <= 137.), darken-.115*np.abs(r-105.), -np.inf)
        indices = np.argmax(scores, axis=1)
        rows = np.arange(SAMPLE_COUNT)
        rim_radius = r[indices]
        support = darken[rows, indices] >= 4.
        return (origin + rim_radius[:, None]*RAYS)[support]

    def tips(self, gray, rim):
        center, axes, angle = rim
        u, v = np.rint(center).astype(int)
        if u < 125 or v < 125 or u >= gray.shape[1]-125 or v >= gray.shape[0]-125:
            return np.empty((0,2), np.float32), np.empty(0, np.int32), np.empty(0, np.float32)
        patch = gray[v-125:v+126, u-125:u+126].astype(np.float32)
        detail = cv2.GaussianBlur(patch, (0, 0), 1.15)-cv2.GaussianBlur(patch, (0, 0), 3.5)
        y, x = np.where((detail >= cv2.dilate(detail, DOT_KERNEL) - 1e-5) & (detail >= 1.6))
        offset = np.float32([u-125, v-125])
        local = np.column_stack((x, y)).astype(np.float32)
        xy = local + offset
        delta = xy - center
        angle = np.deg2rad(angle)
        cos, sin = np.cos(angle), np.sin(angle)
        coords = (delta @ np.array([[cos, -sin], [sin, cos]])) / (np.asarray(axes)*.5)
        ratio = np.linalg.norm(coords, axis=1)
        sector = azimuth_bins(xy, center)
        allowed = (ratio >= .47) & (ratio <= .81)
        strength = detail[y, x][allowed]
        xy, local, delta, ratio, sector = (q[allowed] for q in (xy, local, delta, ratio, sector))
        if not len(xy):
            return xy, sector, ratio
        # Confirm the dot is the end of a radial spoke rather than a random
        # speck in the annulus. Each end votes independently of its neighbors.
        unit = delta / np.maximum(1., np.linalg.norm(delta, axis=1, keepdims=True))
        normal = np.column_stack((-unit[:, 1], unit[:, 0]))
        core = local[:, None, :] - unit[:, None, :]*np.float32([6., 12., 18., 24.])[None, :, None]
        sample = core[:, :, None, :] + normal[:, None, None, :]*np.float32([-3.2, 0., 3.2])[None, None, :, None]
        flat = sample.astype(np.float32).reshape(-1, 3, 2)
        values = cv2.remap(patch, flat[..., 0], flat[..., 1], cv2.INTER_LINEAR).reshape(-1, 4, 3)
        ridge = values[..., 1] - .5*(values[..., 0]+values[..., 2])
        usable = (np.count_nonzero(ridge >= 1.15, axis=1) >= 2) & (np.mean(ridge, axis=1) >= 1.05)
        score = strength + .6*np.mean(ridge, axis=1) - 17.*np.abs(ratio-self.tip_ratio[sector])
        choose = []
        for j in np.unique(sector[usable]):
            indices = np.flatnonzero(usable & (sector == j))
            choose.append(indices[np.argmax(score[indices])])
        return xy[choose], sector[choose], ratio[choose]

    def observe(self, gray, uv, references, calibrating=False):
        origin = uv + self.rim_offset
        # The crown remains on screen even in the large recorded motions.
        # Crop for both the Gaussian and polar probes; native coordinates
        # are restored before any result is published.
        x, y = np.rint(origin).astype(int)
        cuts = max(0, x-161), max(0, y-161), min(gray.shape[1], x+162), min(gray.shape[0], y+162)
        xlo, ylo, xhi, yhi = cuts
        if xhi-xlo < 220 or yhi-ylo < 220:
            return [unavailable(j, references[j]) for j in range(2)]
        crop = gray[ylo:yhi, xlo:xhi]
        offset = np.float32([xlo, ylo])
        smooth = cv2.GaussianBlur(crop, (0, 0), 1.35)
        rim = self.outline(smooth, origin-offset)
        result_1, fit = ellipse_from_cloud(rim+offset, 1, references[1])
        result_0 = unavailable(0, references[0])
        if fit is not None:
            center, axes, angle = fit
            tips, sectors, ratios = self.tips(crop, (np.asarray(center)-offset, axes, angle))
            result_0, _ = ellipse_from_cloud(tips+offset, 0, references[0])
            if calibrating:
                self.rim_offset = (np.asarray(center)-uv).astype(np.float32)
                self.tip_ratio[sectors] = ratios
        return [result_0, result_1]


def reacquire_dark_annulus(gray, uv, reference):
    """Verify the visibly dark region at several cut levels, then remeasure its edge."""
    image = cv2.GaussianBlur(cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA), (5, 5), 1.)
    central = image[12:168, 63:257]
    threshold, _ = cv2.threshold(central, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark = float(np.percentile(central[::3, ::3], 2))
    if threshold-dark < 15.:
        return None
    seed = tuple(uv.astype(float)*.25)
    cut = .5*(threshold+dark)
    boundaries = []
    for offset in (-4., 0., 4.):
        mask = cv2.morphologyEx(np.uint8(image < cut+offset)*255, cv2.MORPH_CLOSE, ANNULUS_CLOSE)
        valid = [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
                 if len(c) >= 30 and cv2.pointPolygonTest(c, seed, False) > 0]
        if not valid:
            return None
        contour = max(valid, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contour)
        if min(x, y, 320-x-w, 180-y-h) < 2 or not 900. <= cv2.contourArea(contour) <= 15000.:
            return None
        dims = sorted(cv2.fitEllipseDirect(contour)[1])
        boundaries.append((contour, cv2.contourArea(contour), dims[0]/max(1., dims[1])))
    areas, ratios = np.asarray([row[1:] for row in boundaries]).T
    if np.ptp(areas) > .26*areas[1] or np.ptp(ratios) > .105:
        return None
    contour = boundaries[1][0].reshape(-1, 2).astype(np.float32)
    contour = contour[np.linspace(0, len(contour), SAMPLE_COUNT, endpoint=False).astype(int)]*4.
    center = np.asarray(cv2.fitEllipseDirect(contour)[0], dtype=np.float32)
    normal = contour - center
    normal /= np.maximum(1., np.linalg.norm(normal, axis=1, keepdims=True))
    offsets = np.arange(-12., 13., 2., dtype=np.float32)
    xy = contour[:, None, :] + normal[:, None, :]*offsets[None, :, None]
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.35)
    profiles = cv2.remap(smooth, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR).astype(np.float32)
    steps = profiles[:, 4:] - profiles[:, :-4]
    nearest = (steps-.35*np.abs(offsets[2:-2])[None, :]).argmax(axis=1)
    row = np.arange(SAMPLE_COUNT)
    good = steps[row, nearest] >= 5.
    # The threshold contour determines which of several neighboring edges
    # to examine. Only locally verified dark-to-light samples enter the fit.
    points = xy[row, nearest+2][good]
    result, _ = ellipse_from_cloud(points, 2, reference)
    if result["status"] == "fit":
        return dict(result, source="dark_annulus_reacquired")
    return None


class ArcTracker:
    def __init__(self):
        self.reference = None
        self.reference_ovality = [None] * len(RADII_PX)
        self.inner = InnerBands()

    def set_reference(self, gray, neutral_uv):
        self.reference = None
        self.reference_ovality = [None] * len(RADII_PX)
        image = shrink(gray)
        center = np.asarray(neutral_uv, dtype=np.float32)
        if center.shape != (2,) or not np.isfinite(center).all():
            return False
        self.neutral = center
        self.inner = InnerBands()
        inner = self.inner.observe(gray, center, self.reference_ovality, calibrating=True)
        self.reference_ovality[:2] = [row["ovality_pct"] for row in inner]
        centers = (center + CENTER_OFFSETS_PX) * .5
        anchors = centers[:, None, :] + RADII_PX[:, None, None] * RAYS[None, :, :] * .5
        normals = np.broadcast_to(RAYS, anchors.shape)
        smooth = cv2.GaussianBlur(image, (5, 5), 1.05)
        points, peak, inside = edge_candidates(smooth, anchors, normals, NEUTRAL_EDGE_OFFSETS,
                                               REFERENCE_SEARCH_PX * .5)
        valid = inside & (peak >= np.float32([3., 4., 5., 5., 5., 5., 5.])[:, None])
        # The dark cap may have competing spoke edges. A valid flank changes
        # smoothly from one ray to the next at neutral.
        radial = np.einsum("raj,aj->ra", points-centers[:, None, :], RAYS)
        neighbors = np.stack([np.roll(radial, k, axis=1) for k in (-2, -1, 0, 1, 2)])
        valid &= np.abs(radial-np.median(neighbors, axis=0)) <= 4.
        valid = np.asarray([supported_runs(row) for row in valid])
        valid[:2] = False
        self.reference = image
        self.points = points
        self.indices = np.where(valid)
        self.ref_points = np.ascontiguousarray(points[self.indices][:, None, :], dtype=np.float32)
        self.ref_valid = valid
        for j in range(2, len(RADII_PX)):
            fit = ellipse_fit(points[j], valid[j])
            if fit is not None:
                self.reference_ovality[j] = fit["ovality_pct"]
        return True

    def observe(self, gray, current_uv=None):
        if self.reference is None:
            return [unavailable(j) for j in range(len(RADII_PX))]
        image = shrink(gray)
        uv = np.asarray(current_uv, dtype=np.float32) if current_uv is not None else self.neutral
        if uv.shape != (2,) or not np.isfinite(uv).all():
            uv = self.neutral
        inner = self.inner.observe(gray, uv, self.reference_ovality)
        if not len(self.ref_points):
            return inner + [unavailable(j, self.reference_ovality[j]) for j in range(2, len(RADII_PX))]
        shift = .5*(uv - self.neutral)
        padding = min(1., 48./max(1., float(np.linalg.norm(shift))))
        seed = self.ref_points + np.float32(padding) * SHIFT_SEED_WEIGHT[self.indices[0], None, None] * shift
        forward, ok, err = cv2.calcOpticalFlowPyrLK(self.reference, image, self.ref_points, seed.copy(), **LK)
        if forward is None:
            return inner + [unavailable(j, self.reference_ovality[j]) for j in range(2, len(RADII_PX))]
        reverse, back_ok, _ = cv2.calcOpticalFlowPyrLK(image, self.reference, forward, self.ref_points.copy(), **LK)
        if reverse is None:
            return inner + [unavailable(j, self.reference_ovality[j]) for j in range(2, len(RADII_PX))]
        fb = np.linalg.norm(reverse[:, 0] - self.ref_points[:, 0], axis=1)
        tracked = (ok[:, 0] > 0) & (back_ok[:, 0] > 0) & (fb <= 1.8) & (err[:, 0] < 21.)
        anchors = self.points + SHIFT_SEED_WEIGHT[:, None, None] * shift
        anchors[self.indices] = forward[:, 0]
        flow_ok = self.ref_valid.copy()
        flow_ok[self.indices] = tracked
        tangent = np.roll(anchors, -1, axis=1) - np.roll(anchors, 1, axis=1)
        normals = np.stack((tangent[..., 1], -tangent[..., 0]), axis=-1)
        normals /= np.maximum(.01, np.linalg.norm(normals, axis=-1, keepdims=True))
        enough_neighbors = np.roll(flow_ok, 1, axis=1) & np.roll(flow_ok, -1, axis=1)
        normals = np.where(enough_neighbors[..., None], normals, RAYS[None, :, :])
        smooth = cv2.GaussianBlur(image, (5, 5), 1.05)
        points, peak, inside = edge_candidates(smooth, anchors, normals, CURRENT_EDGE_OFFSETS)
        chosen = flow_ok & inside & (peak >= 3.)
        rings = inner
        for j in range(2, len(RADII_PX)):
            mask = supported_runs(chosen[j])
            result = unavailable(j, self.reference_ovality[j])
            paths = sections(points[j], mask)
            result.update(paths=paths, points=np.round(2.*points[j, mask].astype(float), 1).tolist(),
                          status="partial" if paths else "not_visible",
                          coverage_pct=round(100.*float(mask.mean()), 1))
            fit = ellipse_fit(points[j], mask)
            if fit is not None:
                result.update(fit)
            elif j == 2:
                rescue = reacquire_dark_annulus(gray, uv, self.reference_ovality[j])
                if rescue is not None:
                    result = rescue
            rings.append(result)
        return rings
