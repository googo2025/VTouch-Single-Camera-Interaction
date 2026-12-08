"""Causal local optical deformation evidence from one internal camera."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import math

import cv2
import numpy as np


W, H, SCALE = 320, 180, 4.
SUPPORTED_SHAPES = ((720, 1280), (360, 640), (H, W))
YY, XX = np.mgrid[:H, :W].astype(np.float32)
GRID = np.stack((XX, YY), axis=-1)
X, Y = (XX-W*.5)/(W*.5), (YY-H*.5)/(H*.5)
R2 = X*X + (.63*Y)**2
BASIS = np.stack((np.ones_like(X), X, Y, R2, X*R2, Y*R2), axis=-1)
SAMPLES = (XX % 7 == 0) & (YY % 7 == 0)
DESIGN = BASIS[SAMPLES].astype(np.float64)
MORPH = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
MAX_GAP_S = .40
DYNAMIC_PREVIEW_S = .20
DEFAULT_STRONGEST_PCT = 25.
DEFAULT_SECOND_MIN_PCT = 40.
MAX_AREA_REGIONS = 2
AREA_PATH_POINTS = 18
AREA_PATH_S = 1.2


def small_gray(gray):
    image = np.asarray(gray)
    if image.shape not in SUPPORTED_SHAPES or image.dtype != np.uint8:
        raise ValueError("热区需要 1280×720 或等比例缩小的八位灰度图")
    if image.shape != (H, W):
        image = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(image, (5, 5), .65)


def remap(gray, flow):
    x, y = (GRID+flow).transpose(2, 0, 1)
    return cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def source_support(flow, global_motion):
    left = XX+np.minimum(flow[..., 0], global_motion[..., 0])
    right = W-1-XX-np.maximum(flow[..., 0], global_motion[..., 0])
    top = YY+np.minimum(flow[..., 1], global_motion[..., 1])
    bottom = H-1-YY-np.maximum(flow[..., 1], global_motion[..., 1])
    margin = np.minimum(np.minimum(left, right), np.minimum(top, bottom))
    return norm(margin, .5, 5.)


def norm(value, floor, span):
    return np.clip((value-floor)/span, 0., 1.)


def intensity_model(before, current, edge):
    old = before[SAMPLES].astype(np.float64)
    now = current[SAMPLES].astype(np.float64)
    model = np.column_stack((old, np.ones_like(old)))
    weight = 1./(1.+.12*edge[SAMPLES])
    for _ in range(3):
        ab = np.linalg.solve(model.T @ (weight[:, None]*model)+np.eye(2)*.001,
                             model.T @ (weight*now))
        residual = np.abs(now-model@ab)
        weight = np.minimum(1., max(3., 2.5*np.median(residual))/np.maximum(.01, residual))
    return float(np.clip(ab[0], .55, 1.75)), float(np.clip(ab[1], -85., 85.))


def derivative(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)*.125
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)*.125
    return gx, gy


def global_field(flow, strength):
    target = flow[SAMPLES].astype(np.float64)
    texture = strength[SAMPLES]
    initial = np.clip(texture/max(.5, np.percentile(texture, 67)), .12, 1.)
    weight = initial
    for _ in range(4):
        normal = DESIGN.T @ (weight[:, None]*DESIGN)
        coeff = np.linalg.solve(normal+np.eye(DESIGN.shape[1])*.02,
                                DESIGN.T @ (weight[:, None]*target))
        error = np.linalg.norm(target-DESIGN@coeff, axis=1)
        edge = max(.20, 2.15*np.median(error))
        weight = initial * np.minimum(1., edge/np.maximum(1e-4, error))
    return np.einsum("hwk,kd->hwd", BASIS, coeff, dtype=np.float32, casting="unsafe")


def rms(field):
    return float(np.sqrt(np.mean(np.sum(field**2, axis=2))))*SCALE


def strongest_percentage(value):
    percentage = float(value)
    if not math.isfinite(percentage) or not 1. <= percentage <= 100.:
        raise ValueError("最强热区比例需在 1% 至 100% 之间")
    return percentage


def second_area_percentage(value):
    percentage = float(value)
    if not math.isfinite(percentage) or not 0. <= percentage <= 100.:
        raise ValueError("第二块最小面积比例需在 0% 至 100% 之间")
    return percentage


def weighted_quantiles(values, weights, quantiles):
    order = np.argsort(values, kind="stable")
    mass = np.cumsum(weights[order])
    return values[order[np.searchsorted(mass, np.asarray(quantiles)*mass[-1])]]


def strongest_pixels(score, eligible, percentage):
    values = score[eligible]
    count = len(values)
    if not count:
        return eligible, None
    keep_count = math.ceil(count*percentage/100.)
    cutoff = np.partition(values, count-keep_count)[count-keep_count]
    keep = eligible & (score > cutoff)
    remaining = keep_count-int(np.count_nonzero(keep))
    ties = np.flatnonzero(eligible & (score == cutoff))
    if remaining < len(ties):
        # Equal strengths are common on a saturated plateau. Retain its
        # best-supported interior before arbitrary image-order ties.
        neighborhood = cv2.distanceTransform(np.uint8(eligible & (score >= cutoff)), cv2.DIST_L2, 3)
        depth = neighborhood.ravel()[ties]
        edge = np.partition(depth, len(ties)-remaining)[len(ties)-remaining]
        inside = ties[depth > edge]
        edge_ties = ties[depth == edge][:remaining-len(inside)]
        ties = np.concatenate((inside, edge_ties))
    keep.flat[ties] = True
    return keep, float(cutoff)


class HotspotVision:
    def __init__(self, reference_gray, neutral_uv=None, render_heat=True, parallel=False,
                 strongest_pct=DEFAULT_STRONGEST_PCT, second_min_pct=DEFAULT_SECOND_MIN_PCT):
        self.reference = small_gray(reference_gray)
        self.reference_readable = self.is_readable(self.reference)
        self.neutral_center = None
        if neutral_uv is not None:
            center = np.asarray(neutral_uv, dtype=float)
            if center.shape == (2,) and np.isfinite(center).all() and (0 <= center).all() and (center < [W*SCALE, H*SCALE]).all():
                self.neutral_center = center/SCALE
        self.previous = None
        self.last_time = None
        self.last_motion_heat = None
        self.last_motion_time = None
        self.render_heat = bool(render_heat)
        self.strongest_pct = strongest_percentage(strongest_pct)
        self.second_min_pct = second_area_percentage(second_min_pct)
        self.tracks = []
        self.motion_tracks = []
        self.area_tracks = []
        self.next_id = 1
        self.next_motion_id = 1
        self.next_area_id = 1
        self.dis = self.create_flow()
        self.dynamic_dis = self.create_flow() if parallel else self.dis
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vtouch-hotspot") if parallel else None
        low, high = np.percentile(self.reference, [1., 99.])
        self.low = float(low)
        self.span = float(max(32., high-low))

    @staticmethod
    def create_flow():
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        flow.setFinestScale(1)
        flow.setGradientDescentIterations(13)
        flow.setVariationalRefinementIterations(0)
        return flow

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None

    @staticmethod
    def is_readable(gray):
        values = gray[::2, ::2]
        return float(np.percentile(values, 95)-np.percentile(values, 5)) >= 12.

    def texture(self, gray):
        return np.uint8(np.clip((gray.astype(np.float32)-self.low)*(230./self.span)+12., 0., 255.))

    def field(self, before, now, structure, dynamic=False):
        # Current-to-source flow places the local evidence on the displayed
        # frame. The static source is frozen after accepted neutral capture.
        gain, bias = intensity_model(before, now, structure)
        nowf = np.clip((now.astype(np.float32)-bias)/gain, 0., 255.)
        detector = self.dynamic_dis if dynamic else self.dis
        flow = detector.calc(self.texture(nowf), self.texture(before), None)
        global_motion = global_field(flow, structure)
        residue = cv2.GaussianBlur(flow-global_motion, (0, 0), 1.05)
        local = np.linalg.norm(residue, axis=-1)
        ux, uy = derivative(residue[..., 0])
        vx, vy = derivative(residue[..., 1])
        strain = np.sqrt(ux**2+vy**2+.5*(uy+vx)**2)
        aligned = remap(before.astype(np.float32), global_motion)
        gain, _ = intensity_model(aligned, nowf, structure)
        first = nowf-cv2.GaussianBlur(nowf, (0, 0), 5.)
        second = aligned-cv2.GaussianBlur(aligned, (0, 0), 5.)
        difference = np.abs(first-gain*second)
        if dynamic:
            # Consecutive frames can contain real, subpixel displacement
            # even when normalized correlation stays close to one.
            disagreement = cv2.GaussianBlur(difference, (0, 0), 1.25)
            motion = norm(local, .10, .85)
            shape = norm(strain, .009, .12)
            paired = norm(disagreement, .23, 1.55)
            optical = norm(structure, .62, 1.65)
            evidence = (.75*motion+.25*shape)*paired*optical
        else:
            # A soft shadow can reduce contrast without changing spatial
            # texture. Local normalized correlation removes most of that vote.
            covariance = cv2.blur(first*second, (11, 11))
            energy = cv2.blur(first**2, (11, 11))*cv2.blur(second**2, (11, 11))
            agreement = covariance / np.sqrt(np.maximum(.15, energy))
            structural = .15 + .85*norm(1.-agreement, .06, .24)
            photo = cv2.GaussianBlur(difference*structural, (0, 0), 1.7)
            motion = norm(local, .28, 3.8)
            shape = norm(strain, .023, .28)
            appearance = norm(photo, .52, 4.6)
            evidence = (.48*motion+.22*shape+.30*appearance) * norm(photo, .38, 1.5)
            # A dark but stationary contact can retain local texture loss.
            # Flow-free broad intensity changes still need high-pass evidence.
            evidence *= np.clip(.34+.66*np.maximum(norm(local, .15, 1.2),
                                                   norm(photo, 1.65, 3.5)), 0., 1.)
        score = cv2.GaussianBlur(evidence.astype(np.float32), (0, 0), 1.4)
        # Remap uses reflected padding for interpolation. Only source pixels
        # with a real local comparison window can support a deformation.
        score *= source_support(flow, global_motion)
        return score, flow, global_motion

    @staticmethod
    def component_labels(score, dynamic):
        threshold = .23 if dynamic else .25
        mask = np.uint8(score >= threshold)*255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, MORPH)
        _, labels, statistics, _ = cv2.connectedComponentsWithStats(mask)
        maximum_area = score.size*.22
        oversized = np.flatnonzero(statistics[1:, cv2.CC_STAT_AREA] > maximum_area)+1
        if len(oversized):
            for i in oversized:
                region = labels == i
                strong = score[region]
                target = max(.48 if dynamic else .53, .73*float(np.percentile(strong, 90)))
                for increment in (0., .07, .14, .21):
                    keep = strong >= (target+increment)
                    if keep.sum() <= maximum_area:
                        break
                mask[region] = np.uint8(keep)*255
            _, labels, statistics, _ = cv2.connectedComponentsWithStats(mask)
        return labels, statistics, threshold, maximum_area

    @staticmethod
    def eligible_pixels(score, labels, statistics, minimum_area, maximum_area, threshold):
        eligible = np.zeros_like(score, dtype=bool)
        for i, (x, y, width, height, area) in enumerate(statistics[1:], 1):
            if not minimum_area <= area <= maximum_area:
                continue
            patch = np.s_[y:y+height, x:x+width]
            region = labels[patch] == i
            values = score[patch]
            if np.percentile(values[region].astype(np.float64), 80) >= threshold+.025:
                eligible[patch] |= region & (values >= threshold)
        return eligible

    @classmethod
    def select_heat(cls, score, dynamic, percentage):
        labels, statistics, threshold, maximum_area = cls.component_labels(score, dynamic)
        minimum_area = 19 if dynamic else 32
        eligible = cls.eligible_pixels(score, labels, statistics, minimum_area, maximum_area, threshold)
        count = int(np.count_nonzero(eligible))
        if not count:
            return np.zeros_like(score), dict(eligible_px=0, retained_px=0, effective_pct=None, cutoff=None)
        keep, cutoff = ((eligible, threshold) if percentage == 100.
                        else strongest_pixels(score, eligible, percentage))
        retained = int(np.count_nonzero(keep))
        heat = np.where(keep, score, 0.)
        selection = dict(eligible_px=count, retained_px=retained, effective_pct=round(100.*retained/count, 3),
                         cutoff=round(cutoff, 4))
        return heat, selection

    @staticmethod
    def largest_blocks(static, dynamic, second_min_pct=DEFAULT_SECOND_MIN_PCT):
        union = (static > 0.) | (dynamic > 0.)
        if not np.any(union):
            return static, dynamic, []
        count, labels, statistics, _ = cv2.connectedComponentsWithStats(np.uint8(union), connectivity=8)
        areas = statistics[:, cv2.CC_STAT_AREA]
        ranking = np.argsort(-areas[1:], kind="stable")[:MAX_AREA_REGIONS]+1
        if len(ranking) == 2 and areas[ranking[1]]*100 < areas[ranking[0]]*second_min_pct:
            ranking = ranking[:1]
        accepted = np.zeros(count, dtype=bool)
        accepted[ranking] = True
        keep = accepted[labels]
        blocks = []
        for rank, label in enumerate(ranking, 1):
            x, y, width, height, area = statistics[label]
            patch = np.s_[y:y+height, x:x+width]
            blocks.append(dict(rank=rank, x=x, y=y, patch=patch, mask=labels[patch] == label, area=area))
        return np.where(keep, static, 0.), np.where(keep, dynamic, 0.), blocks

    @staticmethod
    def polygon(mask, x, y):
        lines, _ = cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        line = max(lines, key=cv2.contourArea)
        return cv2.approxPolyDP(line, .9, True).reshape(-1, 2)+[x, y]

    @staticmethod
    def centroid(x, y, weights):
        return np.asarray([np.average(x, weights=weights), np.average(y, weights=weights)])

    @classmethod
    def channel_regions(cls, score, blocks):
        regions = []
        for block in blocks:
            tile = score[block["patch"]]
            mask = block["mask"] & (tile > 0.)
            gy, gx = np.where(mask)
            if not len(gx):
                continue
            weight = tile[gy, gx].astype(np.float64)
            gx = gx+block["x"]
            gy = gy+block["y"]
            if len(gx) == block["area"]:
                if "polygon" not in block:
                    block["polygon"] = cls.polygon(mask, block["x"], block["y"])
                outline = block["polygon"]
            else:
                outline = cls.polygon(mask, block["x"], block["y"])
            regions.append(dict(center=cls.centroid(gx, gy, weight), pixels=(gy, gx), mask_area=len(gx),
                                score=float(np.percentile(weight, 80)), area_rank=block["rank"],
                                polygon=outline,
                                weight=float(weight.sum()), pixel_weight=weight))
        return sorted(regions, key=lambda row: row["weight"], reverse=True)

    @classmethod
    def area_regions(cls, blocks, static, motion, recent, static_regions, motion_regions):
        areas = []
        static_centers = {row["area_rank"]: row["center"] for row in static_regions}
        motion_centers = {row["area_rank"]: row["center"] for row in motion_regions}
        for block in blocks:
            p = block["patch"]
            rank = block["rank"]
            static_center = static_centers.get(rank)
            motion_center = motion_centers.get(rank)
            has_recent = recent is not None and np.any(recent[p][block["mask"]] > 0.)
            if static_center is None:
                center = motion_center
            elif motion_center is None:
                center = static_center
            else:
                score = np.maximum(static[p], motion[p])
                gy, gx = np.where(block["mask"])
                center = cls.centroid(gx+block["x"], gy+block["y"], score[gy, gx])
            outline = block.get("polygon")
            if outline is None:
                outline = cls.polygon(block["mask"], block["x"], block["y"])
            block["center"] = center
            areas.append(dict(rank=rank, area_px=int(block["area"]*SCALE**2), uv=cls.uv(center),
                              polygon=cls.uv(outline),
                              static_uv=cls.uv(static_center) if static_center is not None else None,
                              motion_uv=cls.uv(motion_center) if motion_center is not None else None,
                              has_static=static_center is not None, has_motion=motion_center is not None,
                              recently_moving=bool(has_recent)))
        return areas

    def observe_area_displacement(self, blocks, areas, flow, global_motion, structure, static, motion):
        if not blocks:
            return
        # DIS maps current pixels into the neutral image. Negate that
        # displacement after subtracting the smooth shared image motion.
        forward = cv2.GaussianBlur(global_motion-flow, (0, 0), 1.05)
        source_margin = source_support(flow, global_motion)
        for block, area in zip(blocks, areas):
            gy, gx = np.where(block["mask"])
            gy, gx = gy+block["y"], gx+block["x"]
            texture = structure[gy, gx]
            support = (texture >= .85) & (source_margin[gy, gx] >= .5)
            count = int(np.count_nonzero(support))
            support_fraction = count/len(gx)
            area.update(optical_displacement_px=None, optical_displacement_p50_px=None,
                        optical_displacement_uv_px=None, optical_radial_inward_px=None,
                        optical_reference_uv=None, optical_support_px=int(count*SCALE**2),
                        optical_support_fraction=round(support_fraction, 3))
            if count < 12 or support_fraction < .35:
                continue
            gy, gx = gy[support], gx[support]
            strength = np.maximum(static[gy, gx], motion[gy, gx])
            weight = strength * np.clip(texture[support]/2., .25, 2.)
            vectors = forward[gy, gx]
            lengths = np.linalg.norm(vectors, axis=1)
            p50, p80, p90 = weighted_quantiles(lengths, weight, (.50, .80, .90))
            # Limit isolated extreme vectors only for the mean direction.
            stable_weight = weight*np.minimum(1., max(float(p90), .01)/np.maximum(lengths, .01))
            mean = np.average(vectors, axis=0, weights=stable_weight)
            source = np.column_stack((gx, gy))+flow[gy, gx]
            reference = np.average(source, axis=0, weights=stable_weight)
            area.update(optical_displacement_px=round(float(p80)*SCALE, 3),
                        optical_displacement_p50_px=round(float(p50)*SCALE, 3),
                        optical_displacement_uv_px=self.uv(mean), optical_reference_uv=self.uv(reference))
            if self.neutral_center is not None:
                radial = source-self.neutral_center
                radius = np.linalg.norm(radial, axis=1)
                valid = radius >= 4.
                if np.count_nonzero(valid) >= 12:
                    inward = -np.sum(vectors[valid]*radial[valid], axis=1)/radius[valid]
                    signed = weighted_quantiles(inward, stable_weight[valid], (.50,))[0]
                    area["optical_radial_inward_px"] = round(float(signed)*SCALE, 3)

    @staticmethod
    def block_overlap(current, previous):
        a, b = current["mask"], previous["mask"]
        ax, ay, bx, by = current["x"], current["y"], previous["x"], previous["y"]
        x0 = max(ax, bx)
        y0 = max(ay, by)
        x1 = min(ax+a.shape[1], bx+b.shape[1])
        y1 = min(ay+a.shape[0], by+b.shape[0])
        if x0 >= x1 or y0 >= y1:
            return 0.
        inside = a[y0-ay:y1-ay, x0-ax:x1-ax] & b[y0-by:y1-by, x0-bx:x1-bx]
        return np.count_nonzero(inside)/min(current["area"], previous["area"])

    @classmethod
    def area_match(cls, current, previous):
        # The two visible regions are matched jointly so area ranks can swap
        # and one region cannot claim both previous identities.
        assignment = (-1,)*len(current)
        if not current or not previous:
            return assignment
        cost = {}
        for i, block in enumerate(current):
            for j, prior in enumerate(previous):
                distance = math.dist(block["center"], prior["center"])
                limit = min(32., 8.+.55*math.sqrt(min(block["area"], prior["area"])))
                if distance <= limit:
                    overlap = cls.block_overlap(block, prior)
                    cost[i, j] = distance/limit+.45*(1.-overlap)
        best = (0, 0.)
        for choices in product(range(-1, len(previous)), repeat=len(current)):
            pairs = [(i, j) for i, j in enumerate(choices) if j >= 0]
            if len({j for _, j in pairs}) != len(pairs) or any(pair not in cost for pair in pairs):
                continue
            rank = (-len(pairs), sum(cost[pair] for pair in pairs))
            if rank < best:
                best, assignment = rank, choices
        return assignment

    def track_areas(self, blocks, areas, stamp, continuous):
        previous = self.area_tracks if continuous else []
        for block, area, match in zip(blocks, areas, self.area_match(blocks, previous)):
            if match >= 0:
                identity = previous[match]["id"]
                history = deque((point, t) for point, t in previous[match]["path"] if stamp-t <= AREA_PATH_S)
            else:
                identity = self.next_area_id
                self.next_area_id += 1
                history = deque()
            history.append((tuple(area["uv"]), stamp))
            if len(history) > AREA_PATH_POINTS:
                history.popleft()
            block.update(id=identity, path=history)
            area.update(id=identity, trajectory=[list(point) for point, _ in history], trajectory_t=[t for _, t in history])
        self.area_tracks = blocks

    def track(self, regions, previous, stamp, is_motion=False):
        tracked = []
        unclaimed = set(range(len(previous)))
        for region in regions:
            size = math.sqrt(region["mask_area"])
            nearest = min(unclaimed, key=lambda k: np.linalg.norm(region["center"]-previous[k]["center"]),
                          default=None)
            past = previous[nearest] if nearest is not None else None
            if past is not None and np.linalg.norm(region["center"]-past["center"]) < min(29., 8.+size*.60):
                unclaimed.remove(nearest)
                path = deque(past["trajectory"], maxlen=18)
                identity = past["id"]
                delta = region["score"]-past["score"]
                phase = "relaxing" if delta < -.055 else "changing" if delta > .055 else "holding"
            else:
                identity = self.next_motion_id if is_motion else self.next_id
                if is_motion:
                    self.next_motion_id += 1
                else:
                    self.next_id += 1
                path = deque(maxlen=18)
                phase = "motion_only" if is_motion else "appearing"
            if not path or np.linalg.norm(np.asarray(path[-1][0])-region["center"]) >= .6:
                path.append((region["center"].tolist(), stamp))
            tracked.append(dict(region, id=identity, phase=phase, trajectory=list(path)))
        return tracked

    @staticmethod
    def overlap(static, motion, minimum=.12):
        sx, sy = static["center"]
        dx, dy = motion["center"]
        if math.hypot(sx-dx, sy-dy) > max(10., math.sqrt(static["mask_area"])*.9+math.sqrt(motion["mask_area"])*.65):
            return False
        sp = static["pixels"][0]*W + static["pixels"][1]
        mp = motion["pixels"][0]*W + motion["pixels"][1]
        return len(np.intersect1d(sp, mp, assume_unique=True)) >= minimum*min(len(sp), len(mp))

    @staticmethod
    def uv(value):
        return np.round(np.asarray(value, dtype=float)*SCALE, 1).tolist()

    def publish(self, row, counterpart=None, dynamic=False):
        own = round(float(row["score"]), 3)
        center = row["center"]
        blend = 1. if dynamic else 0.
        if not dynamic and counterpart is not None and row["phase"] in ("appearing", "changing"):
            sy, sx = row["pixels"]
            my, mx = counterpart["pixels"]
            _, _, mutual = np.intersect1d(sy*W+sx, my*W+mx, assume_unique=True, return_indices=True)
            if len(mutual) >= 8:
                weight = counterpart["pixel_weight"][mutual]
                center_joint = np.array([np.average(mx[mutual], weights=weight), np.average(my[mutual], weights=weight)])
                ratio = counterpart["score"]/max(.01, row["score"]+counterpart["score"])
                blend = min(.22, .40*ratio)
                center = (1.-blend)*center+blend*center_joint
        return dict(id=row["id"], uv=self.uv(center), strength=own, score=own, area_rank=row["area_rank"],
                    area_px=round(int(row["mask_area"])*SCALE**2),
                    polygon=self.uv(row["polygon"]), phase=row["phase"], reference_uv=None,
                    static_uv=None if dynamic else self.uv(row["center"]),
                    static_weight=round(1.-blend, 3), dynamic_weight=round(blend, 3),
                    motion=bool(dynamic or counterpart is not None),
                    motion_uv=self.uv(row["center"] if dynamic else counterpart["center"])
                    if dynamic or counterpart is not None else None,
                    trajectory=[self.uv(p) for p, _ in row["trajectory"]],
                    trajectory_t=[round(time, 6) for _, time in row["trajectory"]])

    def jpeg(self, gray, score, dynamic=False):
        if not self.render_heat:
            return None
        color_score = np.sqrt(norm(score, .10, .72)) if dynamic else score
        warm = cv2.applyColorMap(np.uint8(np.clip(color_score*255, 0., 255.)), cv2.COLORMAP_INFERNO)
        opacity = np.clip(color_score*1.65, 0., .88)[..., None]
        base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)*.62
        image = np.uint8(np.clip(base*(1.-opacity)+warm*opacity, 0., 255.))
        okay, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return data.tobytes() if okay else None

    def dynamic_preview(self, score, stamp, ready, moving):
        if moving:
            self.last_motion_heat = score
            self.last_motion_time = stamp
            return score, "live"
        if ready and self.last_motion_heat is not None:
            age = stamp - self.last_motion_time
            if 0. < age < DYNAMIC_PREVIEW_S:
                return self.last_motion_heat*(1.-age/DYNAMIC_PREVIEW_S), "recent"
        self.last_motion_heat = None
        self.last_motion_time = None
        return np.zeros_like(score), "quiet" if ready else "waiting"

    def observe(self, gray, stamp, strongest_pct=None, second_min_pct=None):
        stamp = float(stamp)
        if not math.isfinite(stamp):
            raise ValueError("热区采集时钟需为有限值")
        percentage = self.strongest_pct if strongest_pct is None else strongest_percentage(strongest_pct)
        minimum = self.second_min_pct if second_min_pct is None else second_area_percentage(second_min_pct)
        if percentage != self.strongest_pct or minimum != self.second_min_pct:
            self.strongest_pct = percentage
            self.second_min_pct = minimum
            self.tracks = []
            self.motion_tracks = []
            self.area_tracks = []
            self.last_motion_heat = None
            self.last_motion_time = None
        now = small_gray(gray)
        dt = stamp-self.last_time if self.last_time is not None else 0.
        continuous = 0. < dt <= MAX_GAP_S
        readable = self.reference_readable and self.is_readable(now)
        warm = readable and self.previous is not None and continuous
        static, dynamic = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        static_global = dynamic_global = 0.
        old_static = self.tracks
        if readable:
            gx, gy = derivative(now)
            texture_energy = np.sqrt(cv2.GaussianBlur(gx*gx+gy*gy, (0, 0), 1.6))
            if warm and self.executor is not None:
                pending = self.executor.submit(self.field, self.reference, now, texture_energy)
                try:
                    dynamic, _, dynamic_supply = self.field(self.previous, now, texture_energy, dynamic=True)
                finally:
                    static, static_flow, static_supply = pending.result()
            else:
                static, static_flow, static_supply = self.field(self.reference, now, texture_energy)
                if warm:
                    dynamic, _, dynamic_supply = self.field(self.previous, now, texture_energy, dynamic=True)
            static_global = rms(static_supply)
            if warm:
                dynamic_global = rms(dynamic_supply)
        self.previous = now if readable else None
        self.last_time = stamp
        static_heat, static_selection = self.select_heat(static, False, percentage)
        dynamic_heat, dynamic_selection = self.select_heat(dynamic, True, percentage)
        static_heat, dynamic_heat, blocks = self.largest_blocks(static_heat, dynamic_heat, minimum)
        for heat, selection in ((static_heat, static_selection), (dynamic_heat, dynamic_selection)):
            retained = int(np.count_nonzero(heat))
            count = selection["eligible_px"]
            selection.update(area_retained_px=retained, area_effective_pct=round(100.*retained/count, 3) if count else None)
        static_regions = self.channel_regions(static_heat, blocks)
        new_motion = self.channel_regions(dynamic_heat, blocks)
        self.tracks = self.track(static_regions, old_static if continuous else [], stamp)
        self.motion_tracks = self.track(new_motion,
                                        self.motion_tracks if warm else [], stamp, is_motion=True)
        regions = []
        for row in self.tracks:
            candidates = [part for part in self.motion_tracks
                          if part["area_rank"] == row["area_rank"] and self.overlap(row, part)]
            regions.append(self.publish(row, max(candidates, key=lambda r: r["weight"], default=None)))
        motion_regions = []
        for row in self.motion_tracks:
            nearby = [part for part in self.tracks
                      if part["area_rank"] == row["area_rank"] and self.overlap(part, row)]
            active = max(nearby, key=lambda r: r["weight"], default=None)
            motion = self.publish(row, active, dynamic=True)
            if active is not None:
                motion["phase"] = "relaxing" if active["phase"] == "relaxing" else "motion"
            elif any(self.overlap(part, row) for part in old_static):
                motion["phase"] = "relaxing"
            else:
                motion["phase"] = "motion_only"
            motion_regions.append(motion)
        leading = regions[0] if regions else {}
        moving = motion_regions[0] if motion_regions else {}
        if not readable:
            status = "unreadable"
        elif not regions and any(r["phase"] == "relaxing" for r in motion_regions):
            status = "relaxing"
        else:
            status = "active" if regions else "motion_only" if motion_regions else "quiet"
        preview, dynamic_display = self.dynamic_preview(dynamic_heat, stamp, warm, bool(moving))
        if dynamic_display == "recent":
            if blocks:
                preview = np.where(static_heat > 0., preview, 0.)
            else:
                _, preview, _ = self.largest_blocks(static_heat, preview, minimum)
            if not np.any(preview):
                dynamic_display = "quiet"
        areas = self.area_regions(blocks, static_heat, dynamic_heat,
                                  preview if dynamic_display == "recent" else None, static_regions, new_motion)
        if areas:
            self.observe_area_displacement(blocks, areas, static_flow, static_supply, texture_energy,
                                           static_heat, dynamic_heat)
        self.track_areas(blocks, areas, stamp, continuous)
        return dict(status=status, regions=regions, motion_regions=motion_regions,
                    hotspot_uv=leading.get("uv"), strength=leading.get("strength", 0.),
                    static_weight=leading.get("static_weight", 0.),
                    dynamic_weight=leading.get("dynamic_weight", float(bool(moving))),
                    reference_uv=None, motion_uv=moving.get("uv"), motion_strength=moving.get("strength", 0.),
                    static_global_px=round(static_global, 3), motion_global_px=round(dynamic_global, 3),
                    dynamic_ready=warm, dynamic_display=dynamic_display,
                    strongest_pct=percentage, second_min_pct=minimum,
                    static_selection=static_selection, dynamic_selection=dynamic_selection,
                    area_regions=areas, area_count=len(areas), area_limit=MAX_AREA_REGIONS,
                    static_jpeg=self.jpeg(now, static_heat), dynamic_jpeg=self.jpeg(now, preview, dynamic=True))
