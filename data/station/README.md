# Station localization benchmark

This split contains 467 printer-calibrated press trials. The main evaluation has 431 unsupported trials, of which 324 have positive commanded travel. Four whole-angle folds cover 12 acquisition plans. A separate A=0° supported plan contains 36 trials, 27 with positive travel. It provides a fixture-change stress test without separating the effects of support and acquisition session.

## Files

| File | Contents |
| --- | --- |
| `features.jsonl` | One row per trial with the five frozen optical descriptors, machine labels, pose and split. |
| `predictions.json` | All seven methods’ cross-validated predictions in `[loading_score, axial_station_mm, commanded_travel_mm, angle_deg]` order. |
| `report.json` | Main and support-stress metrics, four held-angle folds, paired acquisition-plan bootstrap and source fingerprints. |
| `protocol.json` | Trial inventory and prescribed grouping, labels and bootstrap. |
| `frames_manifest.json` | ZIP shards, all 3,736 exact frame IDs, capture offsets and per-image checksums. |

Axial station, commanded travel, and fixture angle come from machine calibration. They represent machine-supervised targets. Physical contact location, material indentation, and three-dimensional material deformation are outside this measurement. Nominal zero travel is the commanded-contact-plane condition. Positive-travel trials alone contribute to axial and angle metrics. Travel regression and nonzero-travel prediction use every trial. The `support_stress` cohort is scored independently of the angle-held cohort.

## Reproduce

With Python 3.10, NumPy 1.26.4, OpenCV 4.11.0, and scikit-learn 1.7.2, run these commands from the repository root. No GPU is needed.

```sh
python code/station/reproduce.py
```

The script refits the models from all frozen optical descriptors and verifies the published metrics, fold scores, bootstrap results and 3,269 trial-method outputs. It writes fresh results under `reproduced/station`.

For the complete image-to-result replay, download the four `vtouch-station-frames-*.zip` assets from the release. Keep the archives intact together in `downloads`.

```sh
python code/station/reproduce.py --frames-dir downloads
```

The same script checks archive signatures, every PNG signature and each grayscale pixel digest before re-extracting the features. All images are 1280×720, unsigned eight-bit grayscale. Each trial provides the five actual fore-contact reference frames and three evaluation frames used by the algorithm. Frame IDs are zero-based indices in the recorded source video. Timestamps are relative to the first source-video exposure. The published ZIPs cover the model’s complete image input. They omit full-camera video, unused frames and side-camera footage. Side frame IDs and timing offsets retained in the metadata provide context for the inspected external views.

Public trial and plan aliases preserve the original grouping. Size and source SHA-256 fingerprints refer to the archived source videos and machine logs. Private paths, acquisition time origins and host identifiers are stripped.
