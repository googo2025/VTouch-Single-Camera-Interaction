# Simulation-led internal texture design

VTouch's measured controller was informed by the related [VTouch simulation benchmark](https://github.com/googo2025/vtouch-simulation-benchmark), which hosts the earlier simulation data and code. The new paper derives optical features from the built sensor and runs a separate machine benchmark.

![Six simulated texture geometries alongside worst-case contact recall at 0.1 mm commanded approach for 15 geometries.](../figures/figure1_simulation.png)

Panel A reproduces a subset of the comparable geometries in the project draft *A Verified Simulation Framework and Region-Wise Surface Morphology Design for Hollow Curved Vision-Based Tactile Sensors*, Figure 2. Panel B is derived from its Figure 7. It gives the minimum simulated detection recall across four optical blur and full-well settings. In this particular protocol, the smooth surface had a worst-case recall of 0–9% across four regions, while crossed lines reached 100%. The texture-specific results motivated molded features that the monoscopic internal camera could observe.

The follow-up project draft *Shared-encoder learning for curved optical tactile sensing* evaluated two complete shell variants after a regional texture search. On repeated noise observations from the same positions, nominal XYZ mean error was 0.513 mm on the old shell and 0.299 mm on the revised combination. On the revised shell at unseen off-axis sites, two frozen inference variants had mean errors of 14.23 and 15.54 mm. The current paper reports these design-stage observations alongside a separate evaluation on the air-filled physical sleeve.

Both project drafts are cited as archival design evidence. See Section 2 of the [English paper](../papers/VTouch_en.pdf) or the [Chinese paper](../papers/VTouch_zh.pdf).
