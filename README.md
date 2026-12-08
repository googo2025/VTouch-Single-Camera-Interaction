# VTouch · Single-camera visuotactile interaction

[中文首页](README.zh.md) · [English paper](papers/VTouch_en.pdf) · [中文论文](papers/VTouch_zh.pdf) · [Release and downloads](https://github.com/googo2025/VTouch-Single-Camera-Interaction/releases/tag/v1.0.0)

A camera inside an air-filled silicone sleeve observes its molded texture. VTouch turns changes in that texture into contact location, relative loading, sliding direction and joystick feedback.

![Hand moves the VTouch sleeve while the dashboard shows the internal camera, local heat, contact feedback and joystick output.](assets/prototype-demo.gif)

*Hand-operated prototype. Supplementary video S1 illustrates the interaction. The benchmark below uses machine-controlled recordings.*

## From contact to visible feedback

![Synchronized hardware, internal camera and optical cue overlay for three calibrated presses.](figures/figure2_machine.png)

The internal camera feeds dense optical flow, local hotspots, and geometric ring observations. Hotspot and ring cues are compared on the same held-out fixture angles. For the live controller, separate crown and sidewall cues let the interface arbitrate joystick, side pressing and axial sliding.

## What the machine benchmark measured

| Test | Result |
| --- | --- |
| 431 held-angle station trials across 12 acquisition plans | Hotspot + ring reduced nominal axial MAE from **2.48 mm** to **2.12 mm**. P90 was **4.03 mm**. |
| Commanded travel and fixture angle | Dense DIS produced the lowest errors in the station cohort, **0.38 mm MAE** and **10.72° MAE**. |
| Held-out axial slides | DIS + hotspot + annular flow detected the action with the correct sign in **2,241 / 2,321** moving windows. |
| Unseen transverse motions | The axial-only model fired in **524 / 524** transverse windows. Adding normal-motion and hold negatives reduced this to **307 / 524**, while decreasing signed axial detections to **2,178 / 2,321**. |

![Held-angle station/travel error and plan-cluster uncertainty for fusion.](figures/figure3_station.png)

The targets are fixture-defined stations, tool travel and commanded movement. Local indentation depth, complete material shape and cross-user performance remain open measurements.

## Paper, data and code

- [English paper](papers/VTouch_en.pdf) and [editable manuscript](papers/VTouch_en.md)
- [中文论文](papers/VTouch_zh.pdf) and [editable Chinese manuscript](papers/VTouch_zh.md)
- [Replication guide and data dictionary](docs/reproduction.md)
- [Texture-design simulation evidence](docs/simulation.md) and [the companion simulation benchmark](https://github.com/googo2025/vtouch-simulation-benchmark)
- [Archived comparison evidence](historical/README.md)
- [Download the dataset, code bundle, both papers and video S1](https://github.com/googo2025/VTouch-Single-Camera-Interaction/releases/tag/v1.0.0)

The released evaluation inputs include the actual grayscale benchmark images, exact causal sample pairs, nominal machine labels, fold assignment and prepared feature tables. Start with the compact feature package to reproduce the numerical results. Use the lossless image release to regenerate the optical features.

![Simulation design study comparing example textures and shallow-contact detection.](figures/figure1_simulation.png)

Code uses the [MIT license](LICENSE). The project-authored papers, figures, data and supplementary video are under [CC BY 4.0](RIGHTS.md).
