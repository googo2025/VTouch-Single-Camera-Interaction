"""Offline ring seeds from identified longitudinal/transverse texture junctions."""

import cv2
import numpy as np


FRAME = (360, 640)
RING_SHAPE = (7, 96, 2)
ANGLES = RING_SHAPE[1]
RIB_DEPTH = np.float32([-11, -8, -5, -3, 3, 5, 8, 11])
RIB_ACROSS = np.float32([-4., -2., 0., 2., 4.])
PATCH_NORMAL = np.float32([-10, -7, -4, -1.5, 1.5, 4, 7, 10])
PATCH_TANGENT = np.float32([-7, -4, -2, 0, 2, 4, 7])
SEARCH_NORMAL = np.float32([-8., -5., -2.5, 0., 2.5, 5., 8.])
SEARCH_TANGENT = np.float32([-6., -3., 0., 3., 6.])
OFFSETS = np.stack(np.meshgrid(SEARCH_TANGENT, SEARCH_NORMAL), axis=-1).reshape(-1, 2)
LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 17, .035),
          flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=.00012)


def unit(vectors):
    return vectors / np.maximum(.001, np.linalg.norm(vectors, axis=-1, keepdims=True))


def ring_basis(points):
    tangent = unit(np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1))
    return tangent, np.stack((tangent[..., 1], -tangent[..., 0]), axis=-1)


def remap(gray, positions):
    shape = positions.shape[:-1]
    xy = np.asarray(positions, dtype=np.float32).reshape(-1, shape[-1], 2)
    values = np.empty(xy.shape[:2], dtype=gray.dtype)
    for start in range(0, len(xy), 12000):
        stop = min(len(xy), start+12000)
        grid = xy[start:stop]
        values[start:stop] = cv2.remap(gray, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
    return values.reshape(shape).astype(np.float32)


def inside(points, margin):
    return (((points[..., 0] >= margin) & (points[..., 0] < FRAME[1]-margin))
            & ((points[..., 1] >= margin) & (points[..., 1] < FRAME[0]-margin)))


def template_coordinates(tangent, normal):
    return (tangent[:, None, None, :]*PATCH_TANGENT[None, None, :, None]
            + normal[:, None, None, :]*PATCH_NORMAL[None, :, None, None])


def unit_strips(patches):
    shape = patches.shape[:-2]
    values = patches.reshape(*shape, 2, len(PATCH_NORMAL)//2*len(PATCH_TANGENT))
    centered = values - values.mean(axis=-1, keepdims=True)
    length = np.linalg.norm(centered, axis=-1, keepdims=True)
    return centered / np.maximum(1e-4, length), length[..., 0]


class RingJunctions:
    """Suggest current ring seeds using actual neutral rib/flank intersections.

    Outputs are hypotheses for later image-edge verification. The boolean
    mask covers measured junctions and short intervals bracketed by them.
    """

    def __init__(self, reference_half, points_half, valid):
        ref = np.asarray(reference_half)
        points = np.asarray(points_half, dtype=np.float32)
        valid = np.asarray(valid, dtype=bool)
        if ref.shape != FRAME or ref.dtype != np.uint8 or points.shape != RING_SHAPE or valid.shape != RING_SHAPE[:-1]:
            raise ValueError("junctions need uint8 640x360 and [7,96] ring coordinates/mask")
        self.ref = ref.copy()
        self.points = points.copy()
        self.neutral_tangent, self.neutral_normal = ring_basis(points)
        self.anchors = self.find_anchors(valid)
        bands, slots, knots, offsets, sides, strengths = self.anchors
        coords = template_coordinates(self.neutral_tangent[bands, slots], self.neutral_normal[bands, slots])
        if len(knots):
            self.templates, lengths = unit_strips(remap(self.ref, knots[:, None, None]+coords))
            self.readable = lengths >= 7.
        else:
            self.templates = np.empty((0, 2, PATCH_NORMAL.size*PATCH_TANGENT.size//2), np.float32)
            self.readable = np.zeros((0, 2), bool)

    def find_anchors(self, valid):
        tangent, normal, points = self.neutral_tangent, self.neutral_normal, self.points
        sample = (points[..., None, None, :]
                  + normal[..., None, None, :]*RIB_DEPTH[None, None, :, None, None]
                  + tangent[..., None, None, :]*RIB_ACROSS[None, None, None, :, None])
        values = remap(cv2.GaussianBlur(self.ref, (3, 3), .65), sample)
        # In at least one strip, the longitudinal edge crosses successive
        # radial samples with a consistent angular gradient.
        steps = values[..., 2:] - values[..., :-2]
        strips = steps.reshape(7, ANGLES, 2, 4, 3)
        typical = np.median(strips, axis=3)
        agree = (np.sign(strips) == np.sign(typical[..., None, :])).sum(axis=3)
        local = np.where(agree >= 3, np.abs(typical), 0.)
        # Offsets -2, 0, and +2 px move the junction off the ring's ray to
        # where the rib actually crosses the neighboring transverse flank.
        arg = local.reshape(7, ANGLES, 6).argmax(axis=-1)
        margin = ((arg % 3)-1).astype(np.float32)*2.
        tangential = local.reshape(7, ANGLES, 6).max(axis=-1)
        flank = values[..., 4:6, 2].mean(axis=-1) - values[..., 2:4, 2].mean(axis=-1)
        score = tangential*np.minimum(1., np.maximum(0., flank)/12.)
        score[~valid | ~inside(points, 15)] = 0.
        score[:2] = 0.
        bands, slots = [], []
        for j, row in enumerate(score):
            allowed = np.ones(ANGLES, dtype=bool)
            for index in np.argsort(-row):
                if row[index] < 2.4:
                    break
                if allowed[index]:
                    bands.append(j)
                    slots.append(int(index))
                    allowed[(index+np.arange(-3, 4)) % ANGLES] = False
        bands, slots = np.asarray(bands, dtype=np.intp), np.asarray(slots, dtype=np.intp)
        distance = margin[bands, slots]
        knots = points[bands, slots] + distance[:, None]*tangent[bands, slots]
        return bands, slots, knots, distance, arg[bands, slots]//3, score[bands, slots]

    def _current_candidates(self, image, guess, tangent, normal):
        bands, slots, neutral, _, sides, _ = self.anchors
        xy = np.array(neutral[:, None, :], dtype=np.float32, order="C", copy=True)
        seed = np.array(guess[:, None, :], dtype=np.float32, order="C", copy=True)
        predicted, tracked, _ = cv2.calcOpticalFlowPyrLK(
            self.ref, image, xy, seed, **LK
        )
        found_lk = np.zeros(len(neutral), bool)
        if predicted is not None:
            found_lk = (tracked[:, 0] > 0) & inside(predicted[:, 0], 18)
            found_lk &= np.linalg.norm(predicted[:, 0] - guess, axis=1) < 47.
            guess = np.where(found_lk[:, None], predicted[:, 0], guess)
        candidates = (guess[:, None, :] + OFFSETS[None, :, :1]*tangent[:, None, :]
                      + OFFSETS[None, :, 1:]*normal[:, None, :])
        basis = template_coordinates(tangent, normal)
        patches = remap(image, candidates[:, :, None, None, :]+basis[:, None, :, :, :])
        mapped, lengths = unit_strips(patches)
        corr = np.einsum("acji,aji->acj", mapped, self.templates)
        row = np.arange(len(neutral))
        matching = corr[row, :, sides]
        opposite = corr[row, :, 1-sides]
        both = self.readable[row, 1-sides]
        raw_flank = patches[:, :, 4:6, 2:5].mean(axis=(2, 3)) - patches[:, :, 2:4, 2:5].mean(axis=(2, 3))
        good = inside(candidates, 14) & (raw_flank >= 3.)
        good &= lengths[row, :, sides] >= 7.
        weighted = np.where(both[:, None], .77*matching + .23*opposite, matching)
        rank = np.where(good, weighted-.004*np.linalg.norm(OFFSETS, axis=1), -2.)
        best = rank.argmax(axis=1)
        different = (np.abs(OFFSETS[None, :, 0]-OFFSETS[best, None, 0]) >= 5.)
        runner_up = np.where(different, rank, -2.).max(axis=1)
        margin = rank[row, best] - runner_up
        current = np.ascontiguousarray(candidates[row, best], dtype=np.float32)
        ncc = matching[row, best]
        passed = good[row, best] & (ncc >= .69) & (weighted[row, best] >= .64) & (margin >= .029)
        # Both the selected longitudinal side and the transverse edge must
        # survive the round trip. A high match score alone misses periodic aliases.
        fb = np.full(len(neutral), np.inf, dtype=np.float32)
        if passed.any():
            index = np.flatnonzero(passed)
            backed, flags, _ = cv2.calcOpticalFlowPyrLK(
                image, self.ref, np.array(current[index, None], dtype=np.float32, order="C", copy=True),
                xy[index].copy(), **LK
            )
            if backed is not None:
                fb[index] = np.where(flags[:, 0] > 0, np.linalg.norm(backed[:, 0]-neutral[index], axis=1), np.inf)
        passed &= fb <= 2.
        return current, passed, ncc, margin, fb, found_lk

    def predict(self, current_half, coarse=None):
        image = np.asarray(current_half)
        if image.shape != FRAME or image.dtype != np.uint8:
            raise ValueError("junction tracking requires uint8 640x360")
        if coarse is not None and np.shape(coarse) != RING_SHAPE:
            raise ValueError("coarse ring geometry requires [7,96,2]")
        points = self.points.copy() if coarse is None else np.asarray(coarse, dtype=np.float32).copy()
        points = np.where(np.isfinite(points), points, self.points)
        support = np.zeros(RING_SHAPE[:-1], dtype=bool)
        bands, slots, knots, offsets, sides, neutral_strength = self.anchors
        diagnostics = dict(tried=len(knots), lk=0, patch=0, matched=0, anchors=[],
                           reference_counts=np.bincount(bands, minlength=7).tolist(),
                           matched_counts=[0]*7)
        if not len(knots):
            return points, support, diagnostics
        tangent, normal = ring_basis(points)
        t, n = tangent[bands, slots], normal[bands, slots]
        guess = points[bands, slots]+offsets[:, None]*t
        current, passed, ncc, margin, fb, lk = self._current_candidates(image, guess, t, n)
        diagnostics["lk"] = int(lk.sum())
        diagnostics["patch"] = int(passed.sum())
        displacement = current-guess
        for band in np.unique(bands):
            # Reference choices are separated by at least four source rays.
            # Restrict residual angular motion and verify cyclic ordering.
            selected = np.flatnonzero((bands == band) & passed)
            if not selected.size:
                continue
            selected = selected[np.argsort(slots[selected])]
            center = np.median(points[band], axis=0)
            base = guess[selected] - center
            moved = current[selected] - center
            twist = np.arctan2(base[:, 0]*moved[:, 1]-base[:, 1]*moved[:, 0],
                               np.sum(base*moved, axis=1))
            if coarse is not None:
                keep = np.abs(twist) < np.deg2rad(8.5)
            else:
                common = float(np.median(twist))
                keep = np.abs(twist-common) < np.deg2rad(14.)
            selected = selected[keep]
            phase = slots[selected]*2.*np.pi/ANGLES+twist[keep]
            if len(selected) > 1:
                gap = np.diff(np.r_[phase, phase[0]+2.*np.pi])
                keep = np.ones(len(selected), bool)
                for pos in np.flatnonzero(gap <= np.deg2rad(3.)):
                    pair = np.array([pos, (pos+1) % len(selected)])
                    keep[pair[np.argmin(ncc[selected[pair]])]] = False
                selected = selected[keep]
            ids = slots[selected]
            corrected = points[band].copy()
            for index in selected:
                slot = slots[index]
                support[band, slot] = True
                corrected[slot] += displacement[index]
                diagnostics["anchors"].append(dict(ring=int(band), sector=int(slot),
                                                    reference=knots[index].tolist(), current=current[index].tolist(),
                                                    ref_side=int(sides[index]), rib_strength=float(neutral_strength[index]),
                                                    ncc=float(ncc[index]), margin=float(margin[index]), fb_px=float(fb[index])))
            for a, b in zip(selected, np.roll(selected, -1)):
                first, second = slots[a], slots[b]
                span = int((second-first) % ANGLES)
                if not 1 < span <= 9 or np.linalg.norm(displacement[a]-displacement[b]) >= 13.:
                    continue
                steps = np.arange(1, span)
                slots_between = (first+steps) % ANGLES
                fraction = steps[:, None]/span
                corrected[slots_between] += (1.-fraction)*displacement[a]+fraction*displacement[b]
                support[band, slots_between] = True
            points[band] = corrected
            diagnostics["matched_counts"][band] = len(ids)
        diagnostics["matched"] = len(diagnostics["anchors"])
        return points, support, diagnostics
