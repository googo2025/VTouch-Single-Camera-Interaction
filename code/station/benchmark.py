"""Camera feature extraction and whole-plan station benchmark."""

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from point_arcs import ArcTracker
from point_hotspot import HotspotVision

MODELS = {
    "prior": (),
    "appearance": ("appearance",),
    "DIS": ("dis",),
    "hotspot": ("hot",),
    "rings": ("rings",),
    "hotspot_rings": ("hot", "rings"),
    "spatial_fusion": ("hot", "rings", "linked"),
}


def center_estimate(gray):
    # Estimate near the optical axis only. ArcTracker uses this as a search seed.
    patch = cv2.GaussianBlur(gray[150:480, 450:830], (0, 0), 12.)
    cutoff = np.percentile(patch, 19)
    weights = np.maximum(0, cutoff - patch.astype(np.float32))
    ry, rx = np.indices(patch.shape)
    mass = weights.sum()
    if mass == 0:
        return np.array([640., 315.])
    return np.array([450 + (weights*rx).sum()/mass, 150 + (weights*ry).sum()/mass])


class CapturedHotspot(HotspotVision):
    def field(self, before, now, structure, dynamic=False):
        score, flow, shared = super().field(before, now, structure, dynamic)
        if not dynamic:
            self.reference_flow = flow, shared
        return score, flow, shared


def optical_features(flow, shared):
    if flow is None:
        return [0.] * 103
    residual = flow - shared
    yy, xx = np.indices(flow.shape[:2])
    dx, dy = (xx-159.5)/160., (yy-82.)/93.
    radius = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx) % (2*np.pi)
    values = [
        np.mean(flow[..., 0]), np.mean(flow[..., 1]),
        np.mean(np.hypot(shared[..., 0], shared[..., 1])),
    ]
    for a, b in zip((0, .20, .41, .64, .85), (.20, .41, .64, .85, 1.1)):
        for sector in range(4):
            mask = (radius >= a) & (radius < b) & (theta >= sector*np.pi/2) & (theta < (sector+1)*np.pi/2)
            u, v = residual[mask].T
            strength = np.hypot(u, v)
            values.extend([np.median(u), np.median(v), *np.percentile(strength, [50, 80, 95])])
    return np.asarray(values).tolist()


def xy(row, key):
    value = row.get(key)
    return (0., 0.) if value is None else value


def hotspot_features(detected, center):
    output = []
    for name in ("area_regions", "regions", "motion_regions"):
        group = sorted(detected.get(name, []), key=lambda r: r.get("area_rank", 0))
        for index in range(2):
            row = group[index] if index < len(group) else {}
            u, v = xy(row, "uv")
            u0, v0 = xy(row, "optical_reference_uv")
            du, dv = xy(row, "optical_displacement_uv_px")
            output.extend([bool(row), u, v, np.hypot(u-center[0], v-center[1]) if row else 0.,
                           u0, v0, du, dv,
                           row.get("score") or row.get("strength") or 0.,
                           row.get("optical_displacement_px") or 0.,
                           row.get("area_px") or 0.,
                           row.get("optical_support_px") or 0.])
    return [float(v) for v in output]


def ring_features(current, rest, center, initial, hotspot):
    values, linked = [], []
    if hotspot is None:
        angle = None
    else:
        direction = np.asarray(hotspot) - center
        angle = np.arctan2(direction[1], direction[0])
    for row, old in zip(current, rest):
        major, minor = row.get("major_px"), row.get("minor_px")
        ovality = row.get("ovality_pct")
        oldov = old.get("ovality_pct")
        points = np.asarray(row.get("points") or [], dtype=float).reshape(-1, 2)
        pre = np.asarray(old.get("points") or [], dtype=float).reshape(-1, 2)
        if len(points):
            median = np.median(points, axis=0) - center
            radii = np.linalg.norm(points-center, axis=1)
            spread, med = np.ptp(np.percentile(radii, [10, 90])), np.median(radii)
        else:
            median, spread, med = [0., 0.], 0., 0.
        values.extend([bool(len(points)), len(points), row.get("coverage_pct", 0.), major or 0., minor or 0.,
                       ovality or 0., ovality-oldov if ovality is not None and oldov is not None else 0.,
                       *median, med, spread])
        if angle is None or len(points) < 6 or len(pre) < 6:
            linked.extend([0.] * 5)
            continue
        zero = pre-initial
        vectors = points-center
        zero_angle = np.arctan2(zero[:, 1], zero[:, 0])
        order = np.argsort(zero_angle)
        q = np.arctan2(vectors[:, 1], vectors[:, 0])
        delta = np.linalg.norm(vectors, axis=1) - np.interp(
            q, zero_angle[order], np.linalg.norm(zero[order], axis=1), period=2*np.pi)
        nearest = np.max(np.cos(q[:, None]-zero_angle[None, :]), axis=1) >= np.cos(np.radians(15.))
        sector = np.cos(q-angle)
        local, other = delta[(sector >= .5) & nearest], delta[(sector <= -.5) & nearest]
        linked.extend([len(local), len(other), np.median(local) if len(local) else 0.,
                       np.median(other) if len(other) else 0.,
                       np.mean(abs(local)) if len(local) else 0.])
    return [float(v) for v in values], [float(v) for v in linked]


def score_predictions(rows, detected, axial, travel, heading, azimuth_mask=None):
    y = np.asarray([[r["axial_mm"], r["travel_mm"], r["angle"]] for r in rows], float)
    positive = y[:, 1] > 0
    err_ax = abs(axial[positive] - y[positive, 0])
    err_ang = abs((heading[positive] - y[positive, 2] + 180) % 360 - 180)
    active = detected >= .5
    zone = (axial[positive] >= 30) == (y[positive, 0] >= 30)
    return dict(n=len(rows), n_positive=int(positive.sum()), axial_mae=float(err_ax.mean()),
                axial_p90=float(np.percentile(err_ax, 90)), zone=float(zone.mean()),
                travel_mae=float(np.mean(abs(travel-y[:, 1]))),
                travel_p90=float(np.percentile(abs(travel-y[:, 1]),90)),
                loading_auroc=float(roc_auc_score(positive, detected)), loading_tpr=float(active[positive].mean()),
                loading_fpr=float(active[~positive].mean()),
                angle_mae=float(np.mean(err_ang)) if azimuth_mask is None else None,
                angle_p90=float(np.percentile(err_ang,90)) if azimuth_mask is None else None)


def tree(seed):
    return ExtraTreesRegressor(n_estimators=160, min_samples_leaf=2, max_features=1., random_state=seed, n_jobs=4)


def predict(tr, ev, channels):
    yz = np.asarray([[r["axial_mm"],r["travel_mm"], r["angle"]] for r in tr])
    pos = yz[:,1] > 0
    if channels:
        X = np.asarray([sum((r["feature"][key] for key in channels), []) for r in tr])
        test = np.asarray([sum((r["feature"][key] for key in channels), []) for r in ev])
        # Target with nominal zero is included only in load/travel fitting.
        load = tree(7).fit(X, np.column_stack((pos, yz[:,1]))).predict(test)
        phi = np.radians(yz[pos,2])
        station = tree(11).fit(X[pos], np.column_stack((yz[pos,0], np.cos(phi),np.sin(phi)))).predict(test)
        return load[:,0], station[:,0], load[:,1], np.degrees(np.arctan2(station[:,2], station[:,1])) % 360
    size = len(ev)
    return (np.full(size, pos.mean()), np.full(size,np.median(yz[pos,0])),
            np.full(size,np.median(yz[:,1])), np.zeros(size))


def resample_plans(rows, candidate, baseline, target):
    errors = {}
    for entry, va, vb in zip(rows, candidate, baseline):
        if target == "axial_mm" and entry["travel_mm"] == 0:
            continue
        errors.setdefault(entry["plan"], []).append(abs(va-entry[target])-abs(vb-entry[target]))
    data = np.asarray([np.mean(m) for m in errors.values()])
    samples = np.random.default_rng(271).choice(data, size=(20000, len(data)), replace=True).mean(axis=1)
    return dict(delta_plan_macro=float(data.mean()), lower=float(np.percentile(samples, 2.5)),
                upper=float(np.percentile(samples, 97.5)), clusters=len(data))


def evaluate(rows):
    main = [r for r in rows if r["fold"] >= 0]
    stress = [r for r in rows if r["fold"] < 0]
    metrics, saved, per_fold = {}, {}, {}
    for method, keys in MODELS.items():
        packed = np.empty((len(main), 4))
        per_fold[method] = []
        for fold in range(4):
            held = [i for i, r in enumerate(main) if r["fold"]==fold]
            tr = [r for r in main if r["fold"]!=fold]
            ev = [main[i] for i in held]
            assert not {r["plan"] for r in tr} & {r["plan"] for r in ev}
            packed[held] = np.asarray(predict(tr, ev, keys)).T
            per_fold[method].append(score_predictions(ev, *packed[held].T))
        saved[method] = packed
        metrics[method] = {"main": score_predictions(main, *packed.T)}
        if stress:
            train_stress = [r for r in main if r["angle"] == 0]
            # A=0 matched training condition, separate recording/installation.
            assert not {r["plan"] for r in train_stress} & {r["plan"] for r in stress}
            stress_predictions = predict(train_stress, stress, keys)
            metrics[method]["support_stress"] = score_predictions(stress, *stress_predictions, azimuth_mask=True)
            for i, entry in enumerate(stress):
                entry.setdefault("predictions", {})[method] = [round(float(x[i]),7) for x in stress_predictions]
        for entry, values in zip(main, packed):
            entry.setdefault("predictions", {})[method] = np.round(values, 7).tolist()
    comparisons = {}
    for method in ("hotspot_rings", "spatial_fusion"):
        comparisons[method] = {}
        for baseline in ("hotspot", "rings", "DIS"):
            comparisons[method][baseline] = {
                "axial_mm": resample_plans(main, saved[method][:,1], saved[baseline][:,1], "axial_mm"),
                "travel_mm": resample_plans(main, saved[method][:,2], saved[baseline][:,2], "travel_mm"),
            }
    return metrics, per_fold, comparisons
