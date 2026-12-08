"""Reproduce the VTouch dynamic study from the public arrays or image archive."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import zipfile

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from dynamic_core import COLS, D1, D2, D3, D4, H, W, FeatureExtractor, frame_pairs, run_ablation, run_exploratory


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data"
COUNTS = {D1: 81, D2: 108, D3: 18, D4: 54}


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def hash_file(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def eligible_pairs(clocks, phase, d1_path, axis, axis_valid, positive_load, family, dy):
    """Reapply the published nominal-command label protocol."""
    earlier = frame_pairs(clocks)
    indices = []
    labels = []
    for current in np.flatnonzero(earlier >= 0):
        previous = earlier[current]
        phases = phase[previous:current+1]
        loaded = positive_load[previous:current+1].all()
        label = 0
        if family == D2:
            valid_axis = axis_valid[current] and axis_valid[previous] and np.isfinite(axis[[current, previous]]).all()
            if not (valid_axis and loaded):
                continue
            change = axis[current] - axis[previous]
            if (phases == 4).all() and abs(change) >= .6:
                label = int(np.sign(change))
                if label != np.sign(-dy):
                    continue
            elif not ((phases == 3).all() and abs(change) <= .25):
                continue
        elif family == D4:
            if not (loaded and (phases == 4).all()):
                continue
        elif family == D1:
            path = d1_path[current]
            if not path or not np.all(d1_path[previous:current+1] == path):
                continue
        elif not (loaded and np.isin(phases, [1, 2, 3]).all()):
            continue
        indices.append((current, previous))
        labels.append(label)
    return np.asarray(indices, dtype=np.int16).reshape((-1, 2)), np.asarray(labels, dtype=np.int8)


def verified_cases(folder):
    manifest = read_json(folder / "dynamic_release_manifest.json")
    numeric = folder / "dynamic_study.npz"
    if hash_file(numeric) != manifest["numeric_file_sha256"]:
        raise ValueError("Numeric data checksum mismatch")
    trials = read_json(folder / "dynamic_trials.json")
    if (len(trials) != 261 or len({r["trial"] for r in trials}) != 261
            or Counter(r["family"] for r in trials) != COUNTS):
        raise ValueError("Unexpected trial ledger")
    cases = []
    with np.load(numeric, allow_pickle=False) as arrays:
        values, labels, endpoints, clocks = [arrays[k] for k in ("features","label","endpoints","time_ns")]
        window_offsets, frame_offsets = arrays["window_offset"], arrays["frame_offset"]
        phase, d1_path, axis = [arrays[k] for k in ("phase","d1_path","nominal_axial_mm")]
        axis_valid, loaded = arrays["axis_valid"], arrays["positive_travel_lower_bound"]
        if (len(values) != 27744 or values.shape[1:] != (COLS,) or not np.isfinite(values).all()
                or len(clocks) != 68103 or len(window_offsets) != 262 or len(frame_offsets) != 262
                or len(labels) != len(values) or len(endpoints) != len(values)):
            raise ValueError("Unexpected numeric array shape")
        for i,row in enumerate(trials):
            ws = slice(window_offsets[i], window_offsets[i+1])
            fs = slice(frame_offsets[i], frame_offsets[i+1])
            trial_clock = clocks[fs]
            if trial_clock[0] != 0 or not np.all(np.diff(trial_clock) > 0):
                raise ValueError(f'Invalid elapsed clocks for {row["trial"]}')
            pairs, true = eligible_pairs(trial_clock, phase[fs], d1_path[fs], axis[fs], axis_valid[fs], loaded[fs],
                                         row["family"], row["nominal_dy_mm"])
            if not (np.array_equal(true, labels[ws]) and np.array_equal(pairs, endpoints[ws])
                    and len(true) == row["pairs"] and len(trial_clock) == row["raw_frame_count"]):
                raise ValueError(f'Pair or class mismatch for {row["trial"]}')
            cases.append(dict(plan=row["plan"],family=row["family"],x=values[ws],y=true,
                              row=row, pairs=pairs, clock=trial_clock))
    return cases, manifest


def frame_features(case, bundle):
    row = case["row"]
    payload = bundle.read(row["frame_asset"])
    if sha256(payload).hexdigest() != row["frame_asset_sha256"]:
        raise ValueError(f'Frame checksum mismatch for {row["trial"]}')
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        ids, gray = data["frame_id"], data["gray"]
    pair_ids = case["pairs"]
    expected = np.unique(np.concatenate([np.ravel(pair_ids), np.arange(3)]))
    if (not np.array_equal(ids, expected) or gray.dtype != np.uint8 or
            gray.shape != (row["frame_count_exported"], H, W)):
        raise ValueError(f'Unexpected frame data for {row["trial"]}')
    extractor = FeatureExtractor(np.median(gray[:3], axis=0).astype(np.uint8))
    use_frames = np.searchsorted(ids, pair_ids)
    current, previous = pair_ids.T
    durations = (case["clock"][current] - case["clock"][previous])*1e-9
    raw = np.empty_like(case["x"])
    for k, ((a, b), dt) in enumerate(zip(use_frames, durations)):
        raw[k] = extractor.calc(gray[b], gray[a]) + [dt]
    if not np.isfinite(raw).all():
        raise ValueError(f'Nonfinite image-derived values for {row["trial"]}')
    delta = float(np.max(np.abs(raw-case["x"])))
    return dict(case, x=raw), delta


def compare(actual, expected, location=""):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Metric keys differ at {location}")
        for key, value in expected.items():
            compare(actual[key], value, location + "/" + key)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Metric list differs at {location}")
        for i, value in enumerate(expected):
            compare(actual[i], value, location+f"/{i}")
    elif isinstance(expected, float):
        if not np.isclose(actual, expected, rtol=1e-10, atol=1e-12):
            raise ValueError(f"Metric differs at {location}: {actual!r} != {expected!r}")
    elif actual != expected:
        raise ValueError(f"Metric differs at {location}: {actual!r} != {expected!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--frames", type=Path, help="Optional lossless public camera archive")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Optional JSON result path")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cv2.setNumThreads(1)
    cases, manifest = verified_cases(args.data)
    max_feature_difference = 0.
    with threadpool_limits(1):
        if args.frames:
            if hash_file(args.frames) != manifest["archive_sha256"]:
                raise ValueError("Image archive checksum mismatch")
            with zipfile.ZipFile(args.frames) as bundle, ThreadPoolExecutor(args.workers) as workers:
                cases, deltas = zip(*workers.map(lambda sample: frame_features(sample,bundle), cases))
                max_feature_difference = max(deltas)
        primary = run_ablation(cases)
        exploratory = run_exploratory(cases)
    compare(primary, read_json(args.data / "dynamic_frozen_primary.json"), "primary")
    compare(exploratory, read_json(args.data / "dynamic_frozen_exploratory.json"), "exploratory")
    result = dict(status="matches frozen dynamic study", trials=len(cases),
                  windows=sum(len(x["y"]) for x in cases), replay_from_images=bool(args.frames),
                  max_absolute_feature_difference=max_feature_difference, primary=primary, exploratory=exploratory)
    if args.output is not None:
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n", encoding="utf8")
    print(f"Verified {len(cases)} trials and {result['windows']:,} windows in both study protocols.")
    if args.frames:
        print(f"Largest absolute difference against frozen image features: {max_feature_difference:.6g}")


if __name__ == "__main__":
    main()
