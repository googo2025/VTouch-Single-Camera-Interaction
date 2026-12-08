"""Frozen VTouch optical features and original grouped estimators."""
from collections import deque

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


D1, D2, D3, D4 = "D1_NORMAL_CYCLES", "D2_AXIAL_SLIDE", "D3_LONG_HOLD", "D4_TRANSVERSE_SLIDE"
METHODS = ("frame_delta", "global_dis", "local_hotspot", "annular_and_hotspot")
W, H = 160, 90
YY, XX = np.mgrid[:H, :W].astype(np.float32)
XY = np.stack((XX, YY), axis=-1)
COLS = 51
LAG = .28
MAX_GAP = .23
COLUMNS = [list(range(10))+[50], list(range(10, 20))+[50],
           list(range(10, 30))+[50], list(range(10, 50))+[50]]


def stats(values):
    return [np.mean(values), *np.percentile(values, [75, 90, 98])]


class FeatureExtractor:
    def __init__(self, reference):
        self.reference = reference.astype(np.float32)
        central = (abs(XX-W/2) <= W*.13) & (abs(YY-H/2) <= H*.16)
        cutoff = np.percentile(self.reference[central], 35)
        mass = np.where(central, np.maximum(cutoff-self.reference, 0), 0)
        center = np.sum(mass[..., None]*XY, axis=(0, 1))/max(float(mass.sum()), 1e-9)
        if not mass.any():
            center = (W/2, H/2)
        self.axis = XY-center
        self.radius = np.linalg.norm(self.axis, axis=2)
        self.direction = self.axis / np.maximum(.2, self.radius[..., None])
        self.roi = ((self.axis[..., 0]/(W*.47))**2+(self.axis[..., 1]/(H*.49))**2) <= 1.
        self.samples = self.roi & (XX % 7 == 0) & (YY % 7 == 0)
        self.basis = np.stack((np.ones_like(XX), self.axis[..., 0]/W, self.axis[..., 1]/H), axis=-1)
        self.design = self.basis[self.samples]
        self.inverse = np.linalg.pinv(self.design)
        self.rings = [(self.radius >= lo) & (self.radius < hi) & self.roi
                      for lo, hi in zip((0, 12, 24, 37, 51), (12, 24, 37, 51, 70))]
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.dis.setFinestScale(1)
        self.dis.setGradientDescentIterations(10)
        self.dis.setVariationalRefinementIterations(0)

    def calc(self, prior, image):
        # Both inputs are captured before or at the current output timestamp.
        delta = image.astype(np.float32)-prior
        bias = np.median(delta[self.samples])
        delta -= bias
        diff = np.abs(delta)
        compensated = np.uint8(np.clip(image.astype(np.float32)-bias, 0, 255))
        flow = self.dis.calc(prior, compensated, None)
        coefficients = self.inverse @ flow[self.samples]
        model = self.basis @ coefficients
        error = flow-model
        magnitude = np.linalg.norm(error, axis=2)
        cutoff = np.percentile(magnitude[self.roi], 75)
        weights = np.where(self.roi, np.maximum(magnitude-cutoff, 0)*np.minimum(diff/6+.15, 1), 0)
        denom = max(float(weights.sum()), .001)
        radial = np.sum(flow*self.direction, axis=2)
        delta_weight = np.where(self.roi, diff, 0)
        delta_center = np.sum(delta_weight[..., None]*self.axis, axis=(0, 1))/max(float(delta_weight.sum()), .01)
        hotspot_center = np.sum(weights[..., None]*self.axis, axis=(0, 1))/denom
        hot_vector = np.sum(weights[..., None]*error, axis=(0, 1))/denom
        static_change = np.abs(compensated.astype(np.float32)-self.reference)
        delta_feats = [*stats(diff[self.roi]), *delta_center, *stats(static_change[self.roi])]
        global_feats = [*coefficients.ravel(), *stats(np.linalg.norm(flow[self.roi], axis=1))]
        hotspot_feats = [*stats(magnitude[self.roi]), *hotspot_center, *hot_vector,
                         np.sum(weights*radial)/denom, np.mean(weights[self.roi])]
        ring_feats = [q for ring in self.rings for q in
                      (np.mean(radial[ring]), np.mean(np.abs(radial[ring])),
                       np.mean(static_change[ring]), np.mean(diff[ring]))]
        return delta_feats + global_feats + hotspot_feats + ring_feats


def frame_pairs(clocks):
    indices = np.full(len(clocks), -1, dtype=int)
    previous = deque()
    for frame, ns in enumerate(clocks):
        if previous and ns-clocks[previous[-1]] > int(MAX_GAP*1e9):
            previous.clear()
        while previous and ns-clocks[previous[0]] > 420000000:
            previous.popleft()
        allowed = [i for i in previous if ns-clocks[i] >= 180000000]
        if frame >= 2 and allowed:
            indices[frame] = min(allowed, key=lambda i: abs((ns-clocks[i])*1e-9-LAG))
        previous.append(frame)
    return indices


def estimator(cases, columns, direction=False):
    xs, ys, ws = [], [], []
    for case in cases:
        x, labels = case["x"], case["y"]
        keep = labels != 0 if direction else np.ones(len(labels), dtype=bool)
        if not keep.any():
            continue
        ys.append((labels[keep] > 0) if direction else (labels[keep] != 0))
        xs.append(x[keep][:, columns])
        ws.append(np.full(keep.sum(), 1/keep.sum()))
    y = np.concatenate(ys)
    weights = np.concatenate(ws)
    for cls in (False, True):
        mask = y == cls
        weights[mask] *= .5/weights[mask].sum()
    weights *= len(y)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=.5, max_iter=400, random_state=12))
    return pipe.fit(np.concatenate(xs), y, logisticregression__sample_weight=weights)


def totals(rows):
    y = np.concatenate([r[0] for r in rows])
    p = np.concatenate([r[1] for r in rows])
    direction = np.concatenate([r[2] for r in rows])
    target = y != 0
    move = p >= .5
    good = direction == (y > 0)
    result = dict(windows=len(y), slide_positive=int(target.sum()), stationary_negative=int((~target).sum()),
                  slide_detected=int((move & target).sum()), false_slide=int((move & ~target).sum()),
                  sign_correct_conditioned=int((good & target).sum()),
                  detected_and_sign_correct=int((move & good & target).sum()))
    if np.any(target) and not np.all(target):
        result.update(auroc=float(roc_auc_score(target, p)), balanced_accuracy=float(balanced_accuracy_score(target, move)))
    return result


def trial_ci(rows, seed):
    rng = np.random.default_rng(seed)
    by_trial = [totals([r]) for r in rows]
    per = np.asarray([[r["slide_detected"], r["slide_positive"], r["false_slide"],
                       r["stationary_negative"], r["sign_correct_conditioned"]] for r in by_trial])
    indices = rng.integers(0, len(per), (1000, len(per)))
    sums = per[indices].sum(axis=1)
    out = {}
    for name, i, j in [("sensitivity", 0, 1), ("false_positive_rate", 2, 3), ("sign_accuracy", 4, 1)]:
        valid = sums[:, j] > 0
        if np.any(valid):
            out[name] = np.percentile(sums[valid, i]/sums[valid, j], [2.5, 97.5]).tolist()
    return out


def run_ablation(cases):
    # Common elapsed time is available to every candidate.
    masks = [list(range(10))+[50], list(range(10, 20))+[50], list(range(10, 30))+[50],
             list(range(10, 50))+[50]]
    reports = {}
    for name, columns in zip(METHODS, masks):
        per_plan = {}
        challenge = {}
        all_d2 = {}
        train_d2 = [c for c in cases if c["family"] == D2 and len(c["y"])]
        for plan in sorted({c["plan"] for c in cases}):
            held = [c for c in cases if c["plan"] == plan and len(c["y"])]
            prior = [c for c in train_d2 if c["plan"] != plan]
            model = estimator(prior, columns)
            sign = estimator(prior, columns, direction=True)
            rows = []
            for case in held:
                x, y = case["x"][:, columns], case["y"]
                record = (y, model.predict_proba(x)[:, 1], sign.predict(x))
                if case["family"] == D2:
                    rows.append(record)
                    all_d2.setdefault(plan, []).append(record)
                else:
                    challenge.setdefault(case["family"], []).append(record)
            if rows:
                per_plan[plan] = dict(**totals(rows), trials=len(rows), trial_bootstrap_95=trial_ci(rows, 1187),
                                      training_trials=len(prior), training_plans=sorted({c["plan"] for c in prior}))
        pooled = [row for rows in all_d2.values() for row in rows]
        macro = {k: float(np.mean([r[k] for r in per_plan.values() if k in r]))
                 for k in ("auroc", "balanced_accuracy")}
        reports[name] = dict(pooled=totals(pooled), plan_macro=macro, by_held_plan=per_plan,
                             negative_challenge={key: dict(**totals(rows), trials=len(rows)) for key, rows in challenge.items()})
    return reports


def run_exploratory(cases):
    plans = sorted({c["plan"] for c in cases})
    report = {}
    for method, columns in zip(METHODS, COLUMNS):
        scores, all_pos, challenge = {}, [], {}
        for plan in plans:
            training = [c for c in cases if c["plan"] != plan and c["family"] in (D1, D2, D3)]
            prior_d2 = [c for c in training if c["family"] == D2]
            model = estimator(training, columns)
            sign = estimator(prior_d2, columns, direction=True)
            held_d2 = []
            for item in cases:
                if item["plan"] != plan:
                    continue
                x, y = item["x"][:, columns], item["y"]
                record = (y, model.predict_proba(x)[:, 1], sign.predict(x))
                if item["family"] == D2:
                    held_d2.append(record)
                else:
                    challenge.setdefault(item["family"], []).append(record)
            if held_d2:
                all_pos.extend(held_d2)
                scores[plan] = dict(**totals(held_d2), trials=len(held_d2), trial_bootstrap_95=trial_ci(held_d2, 1187),
                                    training_plans=sorted({c["plan"] for c in training}),
                                    training_trials={family: sum(c["family"] == family for c in training)
                                                     for family in (D1, D2, D3, D4)})
        report[method] = dict(pooled=totals(all_pos), by_held_plan=scores,
                              negative_challenge={name: dict(**totals(rows), trials=len(rows), trial_bootstrap_95=trial_ci(rows, 79))
                                                  for name, rows in challenge.items()})
    return report
