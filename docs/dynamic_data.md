# Dynamic VTouch benchmark

The archive covers all 261 machine recordings across seven acquisition plans in the paper's dynamic study. Every recording used a nominal fixture orientation of A=0°, B=90°. The primary scoring pool uses 27,744 causal windows, including 2,321 moving D2 windows, 1,470 D2 loaded holds and three other-action challenges. The clock ledger includes all 68,103 native exposures. Each trial keeps its capture order and acquisition-plan membership. Public trial and plan IDs are opaque. Timestamps are exact elapsed integer nanoseconds within each trial, with the original monotonic clock origin removed.

| Family | Trials | Scored windows | Purpose |
| --- | ---: | ---: | --- |
| D1 normal cycles | 81 | 20,905 | Axial false detections during nominal normal motion |
| D2 axial slides | 108 | 3,791 | Signed axially moving windows and loaded holds |
| D3 long holds | 18 | 2,524 | Axial false detections during other loaded phases |
| D4 transverse slides | 54 | 524 | Held entirely outside model fitting, to measure confusion with transverse motion |

## Files

- [Dynamic trial manifest](../data/dynamic_trials.json) enumerates each trial's acquisition plan, action, support condition, nominal displacement, frame count, input-member path, and source and released-image SHA-256 hashes.
- [Released-array checksums and counts](../data/dynamic_release_manifest.json) identify the numeric NPZ and optional GitHub Release image archive.
- `data/dynamic_study.npz` contains the exact 51-feature float32 rows, nominal signed labels, causal frame ID pairs, clocks, command fields required for label verification, and offsets into each trial.
- `VTouch_dynamic_camera_160x90.zip` is a release asset with 261 lossless NPZ image members and 31,024 images in total. Each member contains `frame_id` (zero-based ordered indices) and `gray` (uint8, N×90×160). This archive includes every frame used by the benchmark and its three-frame reference, deduplicated within each trial. The images are the exact grayscale-and-area-resized inputs to the algorithm. Original camera containers and higher-resolution or unscored frames are outside this release asset.
- [Original primary outputs](../data/dynamic_frozen_primary.json) and [exploratory outputs](../data/dynamic_frozen_exploratory.json) contain the complete metric sets and bootstrap intervals with anonymized plan identities.
- [Offline inspection gallery](../review/dynamic.html) shows a machine-labeled causal pair per trial together with its intensity-change heat map. Download and open this file locally to use the 20-row pages and family filter.

## Reproduction

From the repository root after installing the shared pinned Python dependencies:

```bash
python code/reproduce_dynamic.py
python code/reproduce_dynamic.py --frames /path/to/VTouch_dynamic_camera_160x90.zip --workers 4
python code/preview_dynamic.py /path/to/VTouch_dynamic_camera_160x90.zip review/dynamic.html
```

The first command verifies the labels from machine-command arrays, refits every plan-held model from public features, and compares all metrics to the frozen records. The second also rebuilds every optical feature from the lossless input frames. Add `--output path.json` to save the recalculated reports. The publication environment used Python 3.10.19, NumPy 1.26.4, OpenCV 4.11.0, scikit-learn 1.7.2 and single-threaded OpenCV in the parallel workers. The feature-only route avoids platform variation in image math.

## NPZ schema

| Array | Shape / dtype | Description |
| --- | --- | --- |
| `features` | 27744×51, float32 | Current and past difference features (0–9), global DIS summaries (10–19), local-residual hotspot summaries (20–29), five annular summaries (30–49), and elapsed seconds (50) |
| `label` | 27744, int8 | A negative or positive signed D2 axial command is −1/+1. All other eligible windows use 0. Positive means increasing specimen axial coordinate. |
| `endpoints` | 27744×2, int16 | Current and earlier frame numbers, in that order within a trial |
| `window_offset` | 262, int32 | Prefix sums of per-trial eligible windows |
| `time_ns` | 68103, int64 | Original elapsed time for each exposure, starting at 0 for each trial |
| `frame_offset` | 262, int32 | Prefix sums of per-trial native frame counts |
| `phase` | 68103, int8 | Motion phase tags. 1 normal loading, 2 retracting, 3 held or settling loaded, 4 slide, 0 otherwise. |
| `d1_path` | 68103, int8 | Six original constant-XY active command paths for D1, coded 1–6 with 0 elsewhere. Raw logs were checked for constant commanded XY within 0.01 mm. |
| `nominal_axial_mm` | 68103 | Synchronized nominal longitudinal specimen coordinate, used when it has an exact validity flag |
| `axis_valid` | 68103, boolean | Validity of a synchronized exact nominal longitudinal coordinate |
| `positive_travel_lower_bound` | 68103, boolean | Positive lower bound of scheduled actuator travel plus a valid interval flag |

The predictor reads only internal optical features and visible elapsed time. The external machine data establish evaluation targets and supervised training labels. Dynamic windows from the same acquisition plan are held out together. The primary protocol fits only D2, and the supplemental detector uses D1 and D3 negatives from other plans. D4 appearances are kept out of every fit. Other-action false positives and repeated windows from each trial remain in the reports. The benchmark labels quantify nominal printer commands and phases. Local physical indentation, human intent, absolute force, and dense 3D shape require separate measurement.
