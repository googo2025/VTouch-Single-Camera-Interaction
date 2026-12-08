# Reproduce the machine benchmark

[English paper](../papers/VTouch_en.pdf) · [中文全文](../papers/VTouch_zh.pdf) · [Release assets](https://github.com/googo2025/VTouch-Single-Camera-Interaction/releases/tag/v1.0.0)

The station and motion studies accept only image-derived features as predictors. Machine phase, position and travel define the targets and evaluation windows. Test groups remain intact. The paper also cites [historical context](../historical/README.md) from several separately evaluated systems.

## Numerical reproduction

Use Python 3.10 or 3.11 with NumPy 1.26.4, OpenCV 4.11.0 and scikit-learn 1.7.2. From the repository folder, install the pinned requirements and run the two commands below. The small numerical inputs are included with the source and in the compact release package.

```bash
python -m pip install -r requirements.txt
python -B code/station/reproduce.py --output replication_outputs/station
python -B code/reproduce_dynamic.py --output replication_outputs/dynamic.json
```

The station runner refits the seven fixed-feature comparisons and checks all held-out estimates, summary errors and bootstrap intervals. The dynamic runner verifies the causal window ledger and refits both training protocols. It checks the archived counts and scores. Motion windows repeat within a trial. Confidence intervals use the sampling units stated in the paper.

## Recompute features from images

Download the four station ZIP shards and the dynamic camera ZIP from the [Release](https://github.com/googo2025/VTouch-Single-Camera-Interaction/releases/tag/v1.0.0). Keep the ZIPs intact. In these examples, all five files are under raw_images.

```bash
python -B code/station/reproduce.py --frames-dir raw_images --output replication_outputs/station_pixel
python -B code/reproduce_dynamic.py --frames raw_images/VTouch_dynamic_camera_160x90.zip --output replication_outputs/dynamic_pixel.json
```

| Published data | Content |
| --- | --- |
| Station metadata | 467 recordings, stationary command-window targets and angular plan assignment. The main cohort has 431 trials and the supported stress cohort has 36. |
| Station image inputs | 3,736 lossless 1280 × 720 grayscale frames. Every trial has five reference frames and three causal evaluation frames. Native frame IDs are retained. |
| Dynamic metadata | 261 recordings and 27,744 scored pairs. Each pair retains the current and prior frame indices, relative acquisition times and the nominal motion sign. |
| Dynamic image inputs | 31,024 lossless 160 × 90 grayscale arrays at the exact preprocessing stage used in the paper, deduplicating endpoint and reference frames within a recording. |
| Prepared features and results | The numeric inputs and output receipts for the principal ablations. Primary dynamic fits learn from D2 only. Exploratory fits add D1 and D3 negatives from other plans while holding out all D4. |

The release keeps source digests and replaces recording and plan names with neutral IDs. Capture clocks are relative to the corresponding recording in the public metadata. The side camera illustrates the fixture and machine context. The station and dynamic inference pipelines use the internal camera.

For visual inspection, extract the optional station review archive and open its index in a browser. The code-and-paper bundle includes the offline dynamic review at [review/dynamic.html](../review/dynamic.html).

## Run the optical controller

This portable application reuses the archived bright-point detector, crown texture, hotspot, ring recovery and release/arbitration code. It writes a causal JSON Lines trace of the point, crown state, contact settings, and joystick feedback. A visible preview can be enabled on desktop systems.

```bash
python -B code/prototype/run.py --video internal-camera-1280x720.mp4 --output interaction.jsonl --show
python -B code/prototype/run.py --camera 0 --output live.jsonl --show
```

Hold the sleeve neutral for the first eight stable observations. The timestamps option reads an original monotonic per-frame clock for offline video if available. For video without a clock file the CLI uses the declared video rate. The analysis option can switch from hotspots to observed ring arcs. The camera mode is optional. The benchmark commands run offline.

## Check downloads

The Release provides a SHA-256 manifest. Verify each archive before relying on it. On Windows, Get-FileHash prints the checksum. On Linux or macOS use sha256sum or shasum -a 256.

Motion labels encode commanded movement. Scientific limitations and the interpretation of the nominal CAD contact marker are covered in Sections 4–7 of the paper.
