"""Camera-relative nominal contact mapping and optical remote gestures."""

from collections import deque
from math import atan2, degrees, hypot, isfinite, sqrt
from statistics import median


DEFAULT_REMOTE_SETTINGS = dict(area_px=9000, depth_px=6.5, slide_percent=50)
THRESHOLD_ORIGIN = "07:26:30 左右手各三段录屏"
# The archived R5/R6/R7 ring calibration supplied an effective focal scale.
# Use the live neutral center plus the current 32 mm / 3 mm CAD capsule.
FOCAL_PX = 7776.795226582108 / 14.2
CAMERA_Z_MM = 4.487346269064775
CAP_JOIN_Z_MM = 60.
OUTER_RADIUS_MM = 16.
INNER_RADIUS_MM = 13.
PRESS_SPLIT_RADIUS_PX, PRESS_RADIUS_GUARD_PX = 222., 3.
APEX_ENTRY_RADIUS_PX, APEX_EXIT_RADIUS_PX = 76., 86.
SLIDE_ENTRY_DEG, SLIDE_LIMIT_DEG = 26., 30.
SIDE_ENTRY_DEG, REAR_ENTRY_LIMIT_DEG, REAR_EXIT_LIMIT_DEG = 34., 176., 179.
SLIDE_FULL_TRAVEL_PX = 90.
SLIDE_WINDOW_S = .92
MAX_SAMPLE_GAP_S = .26


def project_nominal(uv, center):
    """Intersect the reference image ray with a nominal inner CAD capsule."""
    dx, dy = (uv[0]-center[0])/FOCAL_PX, (center[1]-uv[1])/FOCAL_PX
    radial = hypot(dx, dy)
    axial_distance = INNER_RADIUS_MM/max(1e-9, radial)
    if CAMERA_Z_MM+axial_distance <= CAP_JOIN_Z_MM:
        ratio = OUTER_RADIUS_MM/INNER_RADIUS_MM
        return [dx*axial_distance*ratio, dy*axial_distance*ratio, CAMERA_Z_MM+axial_distance]
    shift = CAMERA_Z_MM-CAP_JOIN_Z_MM
    a = 1.+radial*radial
    distance = (-shift+sqrt(max(0., shift*shift-a*(shift*shift-INNER_RADIUS_MM**2))))/a
    ratio = OUTER_RADIUS_MM/INNER_RADIUS_MM
    return [dx*distance*ratio, dy*distance*ratio,
            CAP_JOIN_Z_MM+ratio*(shift+distance)]


def angle_zone(angle, previous):
    absolute = abs(angle)
    if absolute <= SLIDE_LIMIT_DEG:
        return "slide" if previous == "slide" or absolute <= SLIDE_ENTRY_DEG else "gap"
    side = "right" if angle > 0 else "left"
    if previous == side and absolute < REAR_EXIT_LIMIT_DEG:
        return side
    return side if SIDE_ENTRY_DEG <= absolute <= REAR_ENTRY_LIMIT_DEG else "gap"


def optical_depth(region):
    value = region.get("optical_displacement_px")
    return value if value is not None and isfinite(value) else None


class HotspotRemote:
    def __init__(self):
        self.path = deque(maxlen=24)
        self.identity = None
        self.gesture = "idle"
        self.last_time = None
        self.config = None
        self.slide_candidate = None
        self.slide_frames = 0
        self.slide_last = None
        self.motion_time = None
        self.press_time = None
        self.press_zone = None
        self.press_since = None
        self.press_angle_zone = None
        self.press_axial_zone = None
        self.angle_zone = None
        self.apex = False
        self.slide_origin = None
        self.slide_contact_time = None

    def clear_path(self):
        self.path.clear()
        self.slide_candidate = self.slide_last = self.motion_time = None
        self.slide_frames = 0
        self.slide_origin = None

    def clear_press(self):
        self.press_time = self.press_zone = self.press_since = self.press_angle_zone = None
        self.press_axial_zone = None

    def footprint(self, region, center):
        du, dv = region["uv"][0]-center[0], center[1]-region["uv"][1]
        radial = hypot(du, dv)
        same = self.identity == region["id"]
        angle = round(degrees(atan2(du, dv)), 6) if radial > 1. else None
        apex = radial <= (APEX_EXIT_RADIUS_PX if same and self.apex else APEX_ENTRY_RADIUS_PX)
        sector = angle_zone(angle, self.angle_zone if same else None) if angle is not None else None
        if apex and not (same and sector == "slide" and self.slide_origin is not None):
            sector = None
        return du, dv, radial, angle, apex, sector

    def slide_direction(self):
        now = self.path[-1][0]
        if len(self.path) < 5 or now-self.path[0][0] < .38:
            return None
        start_t = self.path[0][0]
        head = [sample for sample in self.path if sample[0]-start_t <= .21]
        tail = [sample for sample in self.path if now-sample[0] <= .22]
        if (len(head) < 2 or len(tail) < 2 or not tail[-1][5]
                or sum(sample[5] for sample in tail) < max(2, .65*len(tail))):
            return None
        u0, v0, r0, d0 = (median(sample[key] for sample in head) for key in range(1, 5))
        u, v, radius, depth = (median(sample[key] for sample in tail) for key in range(1, 5))
        delta = radius-r0
        if (min(radius, r0) < 40 or abs(delta) < max(19., .08*r0)
                or u*u0+v*v0 < .86*hypot(u, v)*hypot(u0, v)
                or min(depth, d0) < .70*max(depth, d0)):
            return None
        return "slide_up" if delta < 0 else "slide_down"

    def confirmed_slide(self, stamp, has_motion):
        if has_motion:
            self.motion_time = stamp
        elif self.motion_time is not None and stamp-self.motion_time > .28:
            self.slide_last = None
        candidate = self.slide_direction()
        if candidate != self.slide_candidate or candidate is None:
            self.slide_candidate = candidate
            self.slide_frames = 0
        if candidate is None:
            return None
        self.slide_frames += 1
        minimum = 3 if self.slide_last is not None and candidate != self.slide_last else 2
        if self.slide_frames < minimum:
            return None
        self.slide_last = candidate
        return candidate

    def observe(self, hotspot, center, stamp, settings):
        thresholds = settings.copy()
        share = thresholds["slide_percent"]/100.
        thresholds.update(slide_area_px=thresholds["area_px"]*share,
                          slide_depth_px=thresholds["depth_px"]*share)
        config = tuple(settings.values()) + (hotspot.get("strongest_pct"), hotspot.get("second_min_pct"))
        if (self.config != config or self.last_time is None
                or not 0 < stamp-self.last_time <= MAX_SAMPLE_GAP_S):
            self.clear_path()
            self.identity = None
            self.gesture = "idle"
            self.clear_press()
            self.angle_zone, self.apex = None, False
            self.slide_contact_time = None
        self.config = config
        self.last_time = stamp
        regions = hotspot.get("area_regions", [])

        def slide_signal(region):
            depth = optical_depth(region)
            return (depth is not None and region["area_px"] >= thresholds["slide_area_px"]
                    and depth >= thresholds["slide_depth_px"])

        candidates = [(region, self.footprint(region, center)) for region in regions] if center is not None else []
        eligible = [(region, footprint) for region, footprint in candidates
                    if footprint[-1] in ("slide", "left", "right") and slide_signal(region)]
        selected = next((candidate for candidate in eligible if candidate[0]["id"] == self.identity), None)
        region, footprint = selected or (eligible or candidates or [(None, None)])[0]
        depth = optical_depth(region) if region is not None else None
        area = region["area_px"] if region is not None else 0
        if self.slide_contact_time is not None:
            still_loaded = (depth is not None and area >= .65*thresholds["slide_area_px"]
                            and depth >= .65*thresholds["slide_depth_px"])
            if still_loaded:
                self.slide_contact_time = stamp
            elif stamp-self.slide_contact_time > .24:
                self.slide_contact_time = None
        identity = region["id"] if region else None
        gesture, reason = "idle", "等待有效热区"
        xyz = zone = None
        angle = angular = slide_value = slide_relative_px = None
        passes_press = passes_slide = False
        if region and center is not None:
            # Screen motion labels use the visible hotspot centroid. The CAD
            # reconstruction uses its correspondence on the neutral texture.
            same_track = self.identity == identity
            du, dv, radial, angle, self.apex, angular = footprint
            self.angle_zone = angular
            reference = region.get("optical_reference_uv")
            if reference is not None:
                xyz = [round(value, 2) for value in project_nominal(reference, center)]
            if angular == "slide":
                self.clear_press()
                passes_slide = radial >= 40. and slide_signal(region)
                if not passes_slide or not same_track:
                    self.clear_path()
                reason = "滑动区，等待面积与光学位移达标"
                if passes_slide:
                    if self.slide_origin is None:
                        self.slide_origin = radial
                    self.path.append((stamp, du, dv, radial, depth, region["has_motion"]))
                    if len(self.path) >= 2:
                        self.slide_contact_time = stamp
                    while self.path and stamp-self.path[0][0] > SLIDE_WINDOW_S:
                        self.path.popleft()
                    recent_radius = median(sample[3] for sample in self.path if stamp-sample[0] <= .12)
                    slide_relative_px = round(self.slide_origin-recent_radius, 2)
                    slide_value = round(max(-1., min(1., slide_relative_px/SLIDE_FULL_TRAVEL_PX)), 3)
                    slide = self.confirmed_slide(stamp, region["has_motion"])
                    if slide is not None:
                        gesture, reason = slide, "同一热区沿轴向移动"
                    else:
                        reason = "滑动区，等待上下移动"
            else:
                self.clear_path()
                if self.apex or angular not in ("left", "right"):
                    self.clear_press()
                    reason = "正顶按压独立输出" if self.apex else "角区过渡带"
                elif self.slide_contact_time is not None:
                    self.clear_press()
                    reason = "本次滑动接触已离开滑动区，松开后恢复按压"
                else:
                    if angular != self.press_angle_zone:
                        self.clear_press()
                    elif not same_track:
                        self.press_since = None
                    self.press_angle_zone = angular
                    boundary = PRESS_SPLIT_RADIUS_PX
                    if self.press_axial_zone == "upper":
                        boundary += PRESS_RADIUS_GUARD_PX
                    elif self.press_axial_zone == "lower":
                        boundary -= PRESS_RADIUS_GUARD_PX
                    zone = "upper" if radial < boundary else "lower"
                    self.press_axial_zone = zone
                    passes_press = depth is not None and area >= thresholds["area_px"] and depth >= thresholds["depth_px"]
                    if passes_press:
                        if self.press_since is None:
                            self.press_since = stamp
                        if stamp-self.press_since >= .11:
                            gesture, reason = "press", "面积与光学位移达标"
                        else:
                            reason = "正在确认按压"
                    else:
                        self.press_since = None
                        reason = "面积或光学位移未达标" if depth is not None else "热区的有效纹理不足"
        else:
            self.clear_path()
            self.angle_zone, self.apex = None, False
            self.press_since = None
        if gesture == "press":
            self.press_time = stamp
            if self.press_zone is None or self.gesture != "press":
                self.press_zone = zone
            zone = self.press_zone
        elif gesture == "idle" and self.gesture == "press" and self.press_time is not None:
            still_loaded = (depth is not None and area >= .65*thresholds["area_px"]
                            and depth >= .65*thresholds["depth_px"])
            if still_loaded:
                self.press_time = stamp
            if stamp-self.press_time <= .24:
                gesture, zone = "press", self.press_zone
                reason = "维持按压" if still_loaded else "等待确认松开"
            else:
                self.clear_press()
        event = None
        if gesture != self.gesture:
            event = "release" if gesture == "idle" else gesture
        self.identity, self.gesture = identity, gesture
        joystick_blocked_by = ("press" if gesture == "press"
                               else "slide" if passes_slide and self.slide_last is not None else None)
        return dict(gesture=gesture, event=event, zone=zone, xyz_mm=xyz, axial_mm=xyz[2] if xyz else None,
                    area_px=area, depth_px=depth, mode="nominal_cad", reason=reason,
                    thresholds=thresholds, press_gate=passes_press, slide_gate=passes_slide,
                    track_id=identity, threshold_origin=THRESHOLD_ORIGIN,
                    mapping_status="archived_scale_live_center",
                    angle_deg=round(angle, 2) if angular is not None else None,
                    angle_zone=angular,
                    slide_ready=passes_slide, slide_value=slide_value, slide_relative_px=slide_relative_px,
                    joystick_blocked_by=joystick_blocked_by)
