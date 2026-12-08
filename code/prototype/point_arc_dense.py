"""Transport reference ring samples before checking their current optical edges."""

import cv2
import numpy as np


HALF_SIZE = (640, 360)
FLOW_SIZE = (320, 180)
FLOW_FINEST_SCALE = {'reference': 0, 'realtime': 1}
PATCH_OFFSETS = np.float32([(x, y) for y in (-2, 0, 2) for x in (-2, 0, 2)])
EDGE_OFFSETS = np.arange(-6, 7, dtype=np.float32)


def sample(image, points, border=cv2.BORDER_REPLICATE):
    shape = points.shape[:-1]
    coordinates = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if not len(coordinates):
        return np.empty(shape + image.shape[2:], dtype=image.dtype)
    values = cv2.remap(image, coordinates[:, 0:1], coordinates[:, 1:2],
                       cv2.INTER_LINEAR, borderMode=border)
    return values.reshape(*shape, *image.shape[2:])


def inside(points, size, margin):
    return np.all((points >= margin) & (points <= np.asarray(size)-1-margin), axis=-1)


def correlation(first, second):
    first = first - first.mean(axis=-1, keepdims=True)
    second = second - second.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    return np.sum(first*second, axis=-1) / np.maximum(1., norms)


def normals(curve):
    tangent = np.roll(curve, -1, axis=1) - np.roll(curve, 1, axis=1)
    normal = np.stack((tangent[..., 1], -tangent[..., 0]), axis=-1)
    return normal / np.maximum(.1, np.linalg.norm(normal, axis=-1, keepdims=True))


def edge_steps(gray, curve, normal, offsets):
    distances = np.arange(offsets[0]-2, offsets[-1]+3, dtype=np.float32)
    positions = curve[..., None, :] + normal[..., None, :] * distances[:, None]
    levels = sample(gray, positions)
    return levels[..., 4:] - levels[..., :-4]


def angular_filter(values, support):
    weights = np.float32([.0625, .25, .375, .25, .0625])
    denominator = sum(weight*np.roll(support, k, axis=1)
                      for k, weight in zip(range(-2, 3), weights))
    numerator = sum(weight*np.roll(values*support[..., None], k, axis=1)
                    for k, weight in zip(range(-2, 3), weights))
    return numerator / np.maximum(.01, denominator[..., None]), denominator


class DenseRingWarp:
    """Reference-to-current DIS seeds and independently supported ring samples.

    All coordinates and residuals returned here are in the 640x360 image.
    A predicted point is a search seed. Only the support mask says whether
    the current image supplied both correspondence and signed-edge evidence.
    The realtime profile skips the finest DIS optimization level. It retains
    bidirectional checks and refines supported contours in the 640x360 image.
    """

    def __init__(self, reference_half, points_half, valid, polarity=None, *, profile='reference'):
        if not isinstance(profile, str) or profile not in FLOW_FINEST_SCALE:
            raise ValueError('环线光流配置应为 reference 或 realtime。')
        self.points = np.asarray(points_half, dtype=np.float32).copy()
        self.valid = np.asarray(valid, dtype=bool).copy()
        if self.points.ndim != 3 or self.points.shape[-1] != 2 or self.valid.shape != self.points.shape[:2]:
            raise ValueError('环线参考坐标或支持掩码形状不匹配。')
        if not np.isfinite(self.points).all():
            raise ValueError('环线参考坐标需要有限值。')
        reference = self._small(reference_half)
        self.low, high = np.percentile(reference, (1, 99))
        self.gain = 230./max(32., high-self.low)
        self.reference = self._contrast(reference)
        yy, xx = np.mgrid[:FLOW_SIZE[1], :FLOW_SIZE[0]].astype(np.float32)
        self.grid = np.stack((xx, yy), axis=-1)
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.dis.setFinestScale(FLOW_FINEST_SCALE[profile])
        self.dis.setGradientDescentIterations(16)
        self.dis.setVariationalRefinementIterations(2)
        reference_smooth = cv2.GaussianBlur(reference_half.astype(np.float32), (5, 5), 1.05)
        reference_steps = edge_steps(reference_smooth, self.points, normals(self.points), np.float32([0]))[..., 0]
        if polarity is None:
            polarity = [np.sign(np.median(row[ok])) if ok.any() else 0
                        for row, ok in zip(reference_steps, self.valid)]
        self.polarity = np.asarray(polarity, dtype=np.float32)
        if self.polarity.shape != self.points.shape[:1]:
            raise ValueError('环线亮暗方向数量需与圈数一致。')
        self.minimum_step = np.maximum(3., .30*reference_steps*self.polarity[:, None])
        self.forward = None

    @staticmethod
    def _small(gray):
        if gray.shape != HALF_SIZE[::-1] or gray.dtype != np.uint8:
            raise ValueError('稠密环线对应需要 640×360 的八位灰度图。')
        return cv2.resize(gray, FLOW_SIZE, interpolation=cv2.INTER_AREA)

    def _contrast(self, gray):
        return np.uint8(np.clip((gray.astype(np.float32)-self.low)*self.gain+12., 0., 255.))

    def map_points(self, points_half):
        """Sample the most recent warp, also usable for stripe junction seeds."""
        if self.forward is None:
            raise ValueError('须先输入当前帧以估计对应。')
        points = np.asarray(points_half, dtype=np.float32)
        coarse = (points+.5)*.5-.5
        motion = sample(self.forward, coarse)
        target = coarse + motion
        cycle_half = 2.*np.linalg.norm(motion + sample(self.backward, target), axis=-1)
        patch = coarse[..., None, :] + PATCH_OFFSETS
        before = sample(self.reference, patch).astype(np.float32)
        after = sample(self.warped, patch).astype(np.float32)
        texture = correlation(before, after)
        trusted = inside(coarse, FLOW_SIZE, 3.) & inside(target, FLOW_SIZE, 3.)
        trusted &= (cycle_half <= 4.) & (texture >= .57) & (before.std(axis=-1) >= 4.)
        return points + motion*2., trusted, dict(cycle_error_half_px=cycle_half, local_ncc=texture)

    def predict(self, current_half):
        current = self._contrast(self._small(current_half))
        self.forward = self.dis.calc(self.reference, current, None)
        self.backward = self.dis.calc(current, self.reference, None)
        field = self.grid + self.forward
        self.warped = cv2.remap(current, field[..., 0], field[..., 1], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT101)
        predicted, seed_ok, diagnostics = self.map_points(self.points)
        seed_ok &= self.valid
        drift, weight = angular_filter(predicted-self.points, seed_ok)
        anchors = np.where(weight[..., None] >= .55, self.points+drift, predicted)
        normal = normals(anchors)
        gray = cv2.GaussianBlur(current_half.astype(np.float32), (5, 5), 1.05)
        strength = edge_steps(gray, anchors, normal, EDGE_OFFSETS) * self.polarity[:, None, None]
        scores = strength - .65*np.abs(EDGE_OFFSETS)
        best = np.argmax(scores, axis=-1)
        response = np.take_along_axis(strength, best[..., None], axis=-1)[..., 0]
        offset = EDGE_OFFSETS[best]
        refined = anchors + normal*offset[..., None]
        supported = seed_ok & inside(refined, HALF_SIZE, 5.) & (response >= self.minimum_step)
        supported &= (np.abs(offset) < EDGE_OFFSETS[-1]) & (self.polarity[:, None] != 0)
        # One detached response can be a glare or the edge of a longitudinal rib.
        paired = supported & np.roll(supported, 1, axis=1)
        supported &= paired | np.roll(paired, -1, axis=1)
        diagnostics.update(seed_supported=seed_ok, edge_step_dn=response,
                           edge_offset_half_px=offset, transport_points_half=anchors)
        return np.where(supported[..., None], refined, anchors), supported, diagnostics
