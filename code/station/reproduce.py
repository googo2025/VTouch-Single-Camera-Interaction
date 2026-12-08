"""Refit the VTouch held-angle station benchmark, optionally from lossless frames."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
import zipfile

import cv2
import numpy as np

from benchmark import (
    ArcTracker,
    CapturedHotspot,
    center_estimate,
    evaluate,
    hotspot_features,
    optical_features,
    ring_features,
)


ROOT = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def check_close(result, expected, path='metrics'):
    if isinstance(expected, dict):
        if result.keys() != expected.keys():
            raise ValueError(f'{path}: incompatible keys')
        for key, value in expected.items():
            check_close(result[key], value, f'{path}.{key}')
    elif isinstance(expected, list):
        if len(result) != len(expected):
            raise ValueError(f'{path}: incompatible length')
        for i, (r, e) in enumerate(zip(result, expected)):
            check_close(r, e, f'{path}[{i}]')
    elif isinstance(expected, float):
        if not math.isclose(result, expected, abs_tol=1e-9, rel_tol=1e-9):
            raise ValueError(f'{path}: reproduced {result} but expected {expected}')
    elif result != expected:
        raise ValueError(f'{path}: reproduced {result} but expected {expected}')


def file_digest(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def extract_features(row, image_metadata, archive):
    frames = image_metadata['frames']
    if [f['frame_id'] for f in frames] != row['reference_ids'] + row['frame_ids']:
        raise ValueError(f'{row["id"]}: inconsistent window')
    images = []
    for frame in frames:
        png = archive.read(frame['png'])
        if sha256(png).hexdigest() != frame['sha256']:
            raise ValueError(f'{frame["png"]}: image checksum mismatch')
        gray = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray.shape != (720, 1280) or sha256(gray.tobytes()).hexdigest() != frame['pixels_sha256']:
            raise ValueError(f'{frame["png"]}: unexpected pixels')
        images.append(gray)

    reference = np.median(images[:5], axis=0).astype(np.uint8)
    center0 = center_estimate(reference)
    current = images[-1]
    center = center_estimate(current)
    appearance = cv2.resize(current, (12, 8), interpolation=cv2.INTER_AREA).astype(float)
    ref_sample = cv2.resize(reference, (12, 8), interpolation=cv2.INTER_AREA).astype(float)
    appearance = np.concatenate(((appearance-ref_sample).ravel(), appearance.ravel())).tolist()
    detector = CapturedHotspot(reference, neutral_uv=center0, render_heat=False)
    detector.reference_flow = (None, None)
    for gray, meta in zip(images[5:], frames[5:]):
        detected = detector.observe(gray, meta['clock_ns'] * 1e-9)
    dense = optical_features(*detector.reference_flow)
    hot = hotspot_features(detected, center0)
    tracker = ArcTracker()
    tracker.set_reference(reference, center0)
    old = tracker.observe(reference, center0)
    arcs = tracker.observe(current, center)
    ring, linked = ring_features(arcs, old, center, center0, detected['hotspot_uv'])
    return {'appearance': appearance, 'dis': dense, 'hot': hot, 'rings': ring, 'linked': linked}


def replay_pixels(rows, data, asset_dir, workers):
    cv2.setNumThreads(1)
    manifest = read_json(data / 'frames_manifest.json')
    index = {trial['id']: trial for trial in manifest['trials']}
    if set(index) != {row['id'] for row in rows}:
        raise ValueError('Frame manifest trial set differs from the feature table')
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=workers) as pool:
        files = {}
        for spec in manifest['shards']:
            path = asset_dir / spec['name']
            if path.stat().st_size != spec['bytes'] or file_digest(path) != spec['sha256']:
                raise ValueError(f'{path}: archive checksum mismatch')
            files[spec['name']] = stack.enter_context(zipfile.ZipFile(path))

        def work(row):
            entry = index[row['id']]
            feature = extract_features(row, entry, files[entry['archive']])
            check_close(feature, row['feature'], f'features.{row["id"]}')
            return feature

        for row, features in zip(rows, pool.map(work, rows)):
            row['feature'] = features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data' / 'station')
    parser.add_argument('--frames-dir', type=Path, help='Optional path containing the four original grayscale ZIP shards')
    parser.add_argument('--output', type=Path, default=Path('reproduced') / 'station')
    parser.add_argument('--workers', type=int, default=6, help='Frame replay workers')
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.data/'features.jsonl').read_text(encoding='utf-8').splitlines()]
    if args.frames_dir:
        replay_pixels(rows, args.data, args.frames_dir, args.workers)
    metrics, folds, paired = evaluate(rows)
    recorded = read_json(args.data / 'report.json')
    for name, fresh in (('metrics', metrics), ('folds', folds), ('paired', paired)):
        check_close(fresh, recorded[name], name)
    recorded_rows = {row['id']: row for row in read_json(args.data / 'predictions.json')}
    for row in rows:
        check_close(row['predictions'], recorded_rows[row['id']]['predictions'], row['id'])

    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(metrics=metrics, folds=folds, paired=paired, n_trials=len(rows), verified=True,
                  input='lossless grayscale frames' if args.frames_dir else 'frozen optical descriptors',
                  opencv=cv2.__version__)
    write_json(args.output / 'verified_report.json', report)
    write_json(args.output / 'predictions.json', [{'id': row['id'], 'predictions': row['predictions']} for row in rows])
    print(f'Reproduced and verified all seven methods on {len(rows)} trials ({report["input"]}).')


if __name__ == '__main__':
    main()
