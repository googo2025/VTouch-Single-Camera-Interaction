"""Recover missing side arcs from the same frame's dense warp and rib joints."""

import time

import cv2
import numpy as np

from point_arcs import (CURRENT_EDGE_OFFSETS, RAYS, edge_candidates, ellipse_fit, sections,
                        shrink, supported_runs, unavailable)
from point_arc_dense import DenseRingWarp
from point_arc_junctions import RingJunctions


RINGS = (3, 4, 5, 6)
METHOD = "dis_junction"


def verify_edges(half_smooth, seeds, trusted):
    tangent = np.roll(seeds, -1, axis=1) - np.roll(seeds, 1, axis=1)
    normals = np.stack((tangent[..., 1], -tangent[..., 0]), axis=-1)
    normals /= np.maximum(.01, np.linalg.norm(normals, axis=-1, keepdims=True))
    paired = np.roll(trusted, -1, axis=1) & np.roll(trusted, 1, axis=1)
    normals = np.where(paired[..., None], normals, RAYS[None, :, :])
    measured, contrast, inside = edge_candidates(half_smooth, seeds, normals, CURRENT_EDGE_OFFSETS)
    accepted = trusted & inside & (contrast >= 4.)
    accepted &= np.linalg.norm(measured-seeds, axis=-1) <= 4.05
    # Where folds bring two labels to the same flank, withhold both samples.
    close = ((np.linalg.norm(measured[1:]-measured[:-1], axis=-1) < 5.)
             & accepted[:-1] & accepted[1:])
    accepted[:-1] &= ~close
    accepted[1:] &= ~close
    return measured, accepted


def separation(points, other):
    other = np.asarray(other, dtype=np.float32)
    return np.sqrt(np.min(np.sum((points[:, None, :]-other[None, :, :])**2, axis=2), axis=0))


def fit_visibility(curve, paths):
    points = np.asarray(curve[:-1], dtype=np.float32)
    lines = [np.asarray(path, dtype=np.float32) for path in paths]
    origin = np.vstack([line[:-1] for line in lines])
    step = np.vstack([np.diff(line, axis=0) for line in lines])
    delta = points[:, None, :] - origin
    norm_sq = np.maximum(1e-4, np.einsum("ij,ij->i", step, step))
    t = np.clip(np.einsum("nij,ij->ni", delta, step)/norm_sq, 0., 1.)
    error = delta-t[..., None]*step
    supported = np.min(np.einsum("nij,nij->ni", error, error), axis=1) <= 8.**2
    inside = ((points[:, 0] >= 8.) & (points[:, 0] < 1272.)
              & (points[:, 1] >= 8.) & (points[:, 1] < 712.))
    coverage = float(np.count_nonzero(inside & supported) / max(1, np.count_nonzero(inside)))
    missing = inside & ~supported
    breaks = np.flatnonzero(~missing)
    gap = int(np.diff(np.r_[breaks, breaks[0]+len(missing)]).max()-1) if len(breaks) else len(missing)
    return coverage, gap


def candidate_result(base, ring_id, points, valid, strict=False):
    if base["curve"]:
        return base
    mask = supported_runs(valid)
    measured = points[mask] * 2.
    if len(measured) < 8:
        return base
    paths = sections(points, mask)
    fit = ellipse_fit(points, mask)
    if strict and fit is not None:
        fraction, gap = fit_visibility(fit["curve"], paths)
        if (ring_id < 6 and (fraction < .70 or gap > len(mask)//4 or fit["fit_error_p90_px"] > 5.)
                or ring_id == 6 and (fraction < .80 or gap > len(mask)//16)):
            fit = None
    if len(measured) < len(base["points"]) + 4 and fit is None:
        return base
    if len(base["points"]) >= 8:
        distances = separation(measured, base["points"])
        existing_near = float(np.mean(distances <= 10.))
        if existing_near < .45 and np.min(distances) > 6.:
            return base
        if strict and existing_near < .45:
            # A nearby isolated point does not validate closure. Keep the
            # baseline evidence unless the new samples explain its spread.
            fit = None
            if existing_near < .25:
                return base
    row = unavailable(ring_id, base["reference_ovality_pct"])
    row.update(paths=paths, points=np.round(measured.astype(float), 1).tolist(),
               status="partial", coverage_pct=round(100.*float(mask.mean()), 1))
    if fit is not None:
        row.update(fit)
    return row


def combine_seeds(dense_pos, dense_ok, guided_pos, guided_ok):
    both = guided_ok & dense_ok
    explainable = np.linalg.norm(guided_pos-dense_pos, axis=-1) <= 10.
    accepted = (guided_ok | dense_ok) & (~both | explainable)
    return np.where(guided_ok[..., None], guided_pos, dense_pos), accepted


def idle_recovery():
    return dict(attempted=False, recovered_rings=[], recovered_paths=[], elapsed_ms=None)


class RingRecovery:
    def __init__(self, tracker):
        self.dense = DenseRingWarp(tracker.reference, tracker.points, tracker.ref_valid, profile="realtime")
        self.junctions = RingJunctions(tracker.reference, tracker.points, tracker.ref_valid)

    def observe(self, gray, base):
        missing = [ring for ring in RINGS if not base[ring]["curve"]]
        central_gap = any(ring in missing and base[ring]["coverage_pct"] < 33. for ring in (3, 4))
        if len(missing) < 2 and not central_gap:
            return base, idle_recovery()
        start = time.perf_counter()
        half = shrink(gray)
        dense_pos, dense_ok, _ = self.dense.predict(half)
        guided_pos, guided_ok, _ = self.junctions.predict(half, coarse=dense_pos)
        seeds, trusted = combine_seeds(dense_pos, dense_ok, guided_pos, guided_ok)
        smooth = cv2.GaussianBlur(half, (5, 5), 1.05)
        measured, sampled = verify_edges(smooth, seeds, trusted)
        arcs = base.copy()
        closed, visible = [], []
        for ring in missing:
            candidate = candidate_result(base[ring], ring, measured[ring], sampled[ring], strict=True)
            if candidate is base[ring]:
                continue
            arcs[ring] = dict(candidate, recovery=METHOD)
            (closed if candidate["curve"] else visible).append(ring)
        return arcs, dict(attempted=True, method=METHOD, recovered_rings=closed,
                          recovered_paths=visible, elapsed_ms=round(1000.*(time.perf_counter()-start), 2))
