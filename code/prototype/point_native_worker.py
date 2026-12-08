from base64 import b64encode
from collections import deque
import math
import cv2
import numpy as np

from point_arcs import ArcTracker
from point_crown_texture import CrownTexture
from point_optics import CoreReader, PointProbe, half, highpass

FRAME_SHAPE = (720, 1280, 3)
REFERENCE_FRAMES = 8
REFERENCE_RADIUS_PX = 3.
MAX_REFERENCE_GAP_S = .65
POINT_FIELDS = ("uv", "delta_uv_px", "equiv_radius_px", "area_px", "contrast_dn",
                "competitor_ratio", "cross_scale_spread_px")


def load_point_optics():
    cv2.setNumThreads(1)
    return cv2, np, CoreReader, PointProbe, CrownTexture(half, highpass), ArcTracker()


class NativePoint:
    def __init__(self, arc_recovery=True):
        self.cv, self.np, self.reader, self.probe_type, self.crown, self.arcs = load_point_optics()
        from point_arc_recovery import RingRecovery, idle_recovery

        self.recovery_type = RingRecovery if arc_recovery else None
        self.idle_recovery = idle_recovery
        self.ring_recovery = None
        self.analysis = None
        self.ring_reference = None
        self.hotspot_reference = None
        self.hotspot = None
        self.probe = self.probe_type(self.reader(1280, 720))
        self.points = deque(maxlen=REFERENCE_FRAMES)
        self.reference_images = deque(maxlen=REFERENCE_FRAMES)
        self.reference_uv = None
        self.reference_spread_px = None
        self.last_stamp = None
        self.frame = 0

    def collect_reference(self, image, gray, point, gap):
        if gap or point is None:
            self.points.clear()
            self.reference_images.clear()
        if point is None:
            return
        self.points.append(point["uv"])
        self.reference_images.append(self.crown.half_image(image))
        while self.points:
            values = self.np.asarray(self.points, dtype=float)
            center = self.np.median(values, axis=0)
            spread = float(self.np.linalg.norm(values - center, axis=1).max())
            if spread <= REFERENCE_RADIUS_PX:
                break
            self.points.popleft()
            self.reference_images.popleft()
        if len(self.points) == REFERENCE_FRAMES:
            self.reference_uv = center.tolist()
            self.reference_spread_px = spread
            self.probe = self.probe_type(self.reader(1280, 720), center)
            self.crown.set_reference(self.reference_images, center)
            self.ring_reference = gray.copy()
            self.hotspot_reference = self.np.median(self.reference_images, axis=0).astype(self.np.uint8)
            self.reference_images.clear()

    def secondary(self, gray, point, stamp, analysis, strongest_pct, second_min_pct):
        if analysis != self.analysis:
            self.close_hotspot()
            self.analysis = analysis
        if analysis == "hotspot":
            if self.hotspot is None:
                from point_hotspot import HotspotVision

                self.hotspot = HotspotVision(self.hotspot_reference, self.reference_uv, parallel=True)
            result = self.hotspot.observe(gray, stamp, strongest_pct=strongest_pct,
                                          second_min_pct=second_min_pct)
            static = result.pop("static_jpeg", None)
            dynamic = result.pop("dynamic_jpeg", None)
            return dict(hotspot=result, arcs=[], arc_recovery=None,
                        heat_jpeg=b64encode(static).decode("ascii") if static else None,
                        shape_jpeg=b64encode(dynamic).decode("ascii") if dynamic else None)
        if self.arcs.reference is None:
            if self.arcs.set_reference(self.ring_reference, self.reference_uv) and self.recovery_type is not None:
                self.ring_recovery = self.recovery_type(self.arcs)
        arcs = self.arcs.observe(gray, (point or {}).get("uv"))
        if self.ring_recovery is not None:
            arcs, recovery = self.ring_recovery.observe(gray, arcs)
        else:
            recovery = self.idle_recovery()
        return dict(hotspot=None, arcs=arcs, arc_recovery=recovery)

    def close_hotspot(self):
        if self.hotspot is not None:
            self.hotspot.close()
            self.hotspot = None

    def step(self, payload, stamp, analysis="rings", strongest_pct=None, second_min_pct=None,
             crown_threshold=None):
        if analysis not in ("rings", "hotspot"):
            raise ValueError("未知光点分析方式")
        stamp = float(stamp)
        if not math.isfinite(stamp) or (self.last_stamp is not None and stamp <= self.last_stamp):
            raise ValueError("相机采集时钟需为严格递增的有限秒数")
        gap = self.last_stamp is not None and stamp - self.last_stamp > MAX_REFERENCE_GAP_S
        self.last_stamp = stamp
        self.frame += 1
        image = self.np.frombuffer(payload, self.np.uint8).reshape(FRAME_SHAPE)
        gray = self.cv.cvtColor(image, self.cv.COLOR_BGR2GRAY)
        point = self.probe.observe(gray)
        if self.reference_uv is None:
            self.collect_reference(image, gray, point, gap)
            if self.reference_uv is not None:
                point = self.probe.observe(gray)
        ready = self.reference_uv is not None
        secondary = self.secondary(gray, point, stamp, analysis, strongest_pct, second_min_pct) if ready else dict(
            hotspot=None, arcs=[], arc_recovery=None if analysis == "hotspot" else self.idle_recovery())
        return dict(
            reference_ready=ready, calibrating=not ready, progress=len(self.points),
            progress_total=REFERENCE_FRAMES, neutral_uv=self.reference_uv,
            neutral_spread_px=self.reference_spread_px, point_valid=point is not None,
            frame=self.frame, stamp=stamp, error=None,
            analysis=analysis, **secondary,
            **{key: (point or {}).get(key) for key in POINT_FIELDS},
            **self.crown.observe(image, stamp, ready, crown_threshold),
        )
