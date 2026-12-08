# Single-camera visuotactile localization and control with an internally textured silicone sleeve

Research article manuscript

## Abstract

A compliant input surface can convey where a user touches, how far the sensor changes optically, and whether the contact is moving. A single camera inside a finger-shaped sensor sees these effects as coupled texture motion and appearance changes. We present VTouch, an internally textured silicone sleeve and a causal vision pipeline that separates a distal landmark, local contact evidence and transverse ring deformation. We assess location and actuator travel on independently held-out fixture angles and evaluate commanded slides on held-out acquisition plans. External machine data provide training and evaluation targets. The online input consists of an internal video and a capture clock.

On 431 station trials from 12 held-out angle plans (324 positive-travel trials), hotspot and ring feature fusion reduced axial MAE from 2.48 to 2.12 mm and achieved a 4.03 mm P90. Dense DIS performed best for nominal travel and angle (0.38 mm and 10.72° mean errors). Among 2,321 eligible moving axial-slide windows, Hotspots + annular flow detected motion with the correct sign in 2,241. The detector fired in every commanded transverse window after training on axial slides alone. In exploratory tests, normal-motion and long-hold negatives reduced transverse false triggers to 58.6%, leaving substantial mixed-action confusion.

The prototype maps crown motion, upper or lower side pressing, and near-meridian sliding to interactive feedback. The hand-operated recording illustrates the controls. Quantitative conclusions are confined to machine-labelled experiments with known fixture and actuation settings.

**Keywords:** Optical tactile sensing, compliant human–machine interface, touch localization, slip and sliding, dense optical flow, ablation study.

## 1. Introduction

A soft interface can encode a directional gesture by bending and a selection gesture by local compression. A camera inside one compliant shell can observe both, which reduces the number of electronic sensing channels. However, bending, camera exposure changes and local contact all alter the same image. Large deformation also breaks frame-to-frame correspondence. A useful interface requires stable feedback at both motion and rest, plus an explicit way to prevent an unintended joystick command while the user is pressing or sliding.

GelSight recovers contact geometry from controlled illumination and uses marker motion for force and slip cues [1,2]. DIGIT emphasizes compact camera-based tactile sensing for manipulation [3]. TacTip uses mechanically mediated displacement of distributed optical markers [4]. GelTip extends sensing around a rounded finger and motivates a camera-to-curved-shell mapping [5]. Soft-bubble grippers use compliant membranes and dense internal depth sensing [6]. These devices establish the value of observing deformation. Their sensor geometries, actuation protocols and evaluation targets differ from those of a hand-held VTouch sleeve.

The closest work addresses tactile sensing as an input device. OneTip estimates six-dimensional relative fingertip pose through virtual stereo views and tracked marker motion [7]. NeuroTouch tracks markers underneath a silicone dome using a hybrid frame and event camera and demonstrates real-time gesture input to a game [8]. Camera-based optical touch has also been used to track a user's head with an internally viewed compliant surface [14]. VTouch addresses command-relevant location along a half-gripped sleeve, with explicit competition among one crown and multiple side-window signals. Its quantitative comparison uses known probe motions and a common camera stream.

We formulate the VTouch task as estimation of a command-relevant state from internal visual evidence. Three hypotheses guide the experiments. First, a spatially organized flow field or visible circular texture should encode axial station and actuator travel. Second, a local hotspot linked to ring motion may improve those estimates. Third, changes in local features over a causal time interval may encode axial sliding more robustly than photometric change alone. The ablations compare these hypotheses on common holdouts. They also identify the signals that are useful for a continuous human–machine interface and the cases that still require additional measurement.

## 2. Sensor and simulation-led texture design

### 2.1 Mechanical and optical configuration

The assembly contains a 3 mm silicone body with molded internal texture and an independent black silicone light shield of nominal thickness 1.8 mm. The inner body extends approximately 5 mm into the printed yellow camera holder and is bonded there with silicone adhesive. The shield stretches over the outside of the holder. The forward approximately three quarters of the black shield closely follow the inner body according to the assembly record. The rear quarter is attached to the holder and is excluded as evidence of deforming inner material. The hollow cavity contains air. The nominal CAD coordinate model uses a 32 mm diameter cylinder with a 60 mm straight portion and a hemispherical tip at axial coordinate 76 mm.

The camera looks axially into the sleeve. Crown spokes give a conspicuous central texture, and the curved inner surface carries circumferential boundaries and longitudinal ribs. Their image radii are ordered around the optical axis. Local deformation changes the texture appearance and disrupts these boundaries. The rim and dark central disk can move together during gross bending. The camera captures up to 1280 × 720 pixels in the present device configuration. All texture and motion features used below derive from this stream.

### 2.2 Earlier VTouch simulation

The underlying shape design came from the project’s archived simulation study of hollow curved visuotactile sensors [11]. It compared 15 wall morphologies at four same-meridian regions and three commanded indenter approach levels, using full-frame detection and optical perturbations. At 0.1 mm of commanded simulated approach under the specified light-color, eight-light, normalized-energy condition, the worst-case recall across four blur and sensor-capacity settings was 0–9% across the four regions for the smooth shell and 100% for crossed lines. At the crown-neighborhood condition alone, recall across these settings ranged from 0 to 12.5% for the smooth wall and 87.5 to 100% for round ends. Paired tips reached 100%. Detection rankings varied with the optics and detector.

![Figure 1. Representative simulated wall morphologies and full-frame detection at 0.1 mm of commanded approach across four regions. Each cell gives the minimum recall across four blur and full-well capacity settings. Reproduced from the project's internal Paper A.](../figures/figure1_simulation.png)

A follow-up regional study used near-to-far crossed lines, raised rings, chevrons and distal crossed lines as the revised mixed layout, with the regional ranking used as a design guide [12]. Of 50,625 lookup combinations, two whole shells were actually simulated. Same-site noise repeats gave nominal XYZ mean errors of 0.513 and 0.299 mm for the old and revised layouts. On the revised shell, two frozen routing variants gave mean errors of 14.23 and 15.54 mm at previously unseen off-axis sites. The quasi-static slide experiment gave approximately 18.8 mm mean error, also on the revised shell. These results motivate the use of several texture cues and independent spatial holdouts. The original simulation optics included an inner optical element in some configurations. The current air-filled prototype and its independent light shield require their own empirical calibration. The similarity of the texture families supplies a design rationale, while the realized geometry and imaging are assessed on the machine experiment.

## 3. Imaging and contact inference

### 3.1 Reference, global motion and local deformation

Let Iₜ be the grayscale camera frame at monotonic capture time t. The live system acquires eight matched observations of the crown point within a three-native-pixel spread and freezes a per-session median image I₀. It searches for that landmark with three difference-of-Gaussian scales, refines the brightest compact structure after local plane subtraction, and rejects elongated and ambiguous peaks. The point remains an optical landmark even when the top is released.

For the hotspot channel, P is either the frozen reference or the preceding valid frame. At 320 × 180 pixels the current image is lightly blurred. A robust gain and bias fit Iₜ ≈ aP+b compensates for illumination changes. Dense Inverse Search (DIS) [9] estimates flow F from the current image to P. A six-term robust polynomial field G fits shared motion in normalized image coordinates with basis [1, x, y, r², xr², yr²]. The residual L = Gaussian(F−G) retains local movement. Its magnitude, symmetric spatial derivatives and high-pass appearance residual supply complementary evidence. Static evidence S uses the frozen reference and downweights changes explained by local normalized correlation. Dynamic evidence D uses the immediately preceding frame, emphasizes texture-supported local motion and requires a valid time gap. Out-of-frame correspondence decreases their support weights.

### 3.2 Hotspots and regional measurements

The static and dynamic maps are thresholded separately. Each channel retains a configurable strongest percentage of eligible pixels. Default q is 25%. Eligible pixels belong to components satisfying a minimum support area, a strength margin and a full-image area cap. The binary union is decomposed into eight-connected regions. The two largest regions remain, provided the second region covers at least 40% of the largest by default. Native-resolution area equals 16 times the retained area at 320 × 180. The per-region centroid is the first moment of w = max(S,D), divided by the summed w. Temporal matching assigns identities using overlap and centroid distance. A dynamic centroid and a static centroid are also available as individual observations. Display-only persistence of dynamic heat is not fed into the event detector.

The weighted 80th percentile of the local residual displacement within the region is multiplied by four to express it in equivalent original pixels. The implementation requires at least 12 valid low-resolution samples and 35% regional support. The resulting quantity is the optical displacement proxy Dopt. Both support area and Dopt are useful in separating deliberate loading from tiny fluctuations. Dopt is dimensionally separate from millimetric actuator travel. To obtain a nominal coordinate, consistent pixels are mapped back to I₀ via p+F(p), then their weighted location defines a camera ray. The ray intersects an inner cylindrical or hemispherical surface. Radial mapping with the nominal 16/13 radius ratio supplies the coordinate shown on a CAD shell. The live implementation currently uses a historical focal scale of 547.66 native px along with the session optical center.

### 3.3 Ring geometry and spatial fusion

The ring branch uses a neutral frame to locate boundaries in 96 angular sectors. The two innermost image structures use the dark crown outline and radial spoke tips. On the outer bands, forward/backward pyramidal Lucas–Kanade tracks [10] propagate the radial edge samples. The current edge is refined along its local normal and checked for the expected contrast polarity. Samples with forward/backward error above 1.8 pixels at 640 × 360, weak contrast or incompatible geometry are rejected. Ellipse fits are accepted only on adequate arc coverage and checked for fit stability. The compact shape statistic is ovality O = 100(1−b/a), where a and b are the image-space major and minor axes. Incomplete observations contribute as visible arcs with a support count. Under large deformation, optional legacy branches have assessed DIS recovery and rib/ring intersections to propose extra candidates. A closed ellipse and a recovered intersection are approximations of the visible projection.

We evaluate two fusion variants. Feature fusion concatenates hotspot and ring descriptors. Spatial fusion additionally relates the detected hotspot azimuth to observed arcs. For each ring, a periodic interpolation of the reference radial profile gives the expected radius at a matched angular bin. We subtract the reference radius from each valid current radius after centering each image around its crown-region seed. Current points farther than 15° from a directly observed reference direction are excluded. For the sectors within 60° of the hotspot and within 60° of the opposite azimuth, we summarize sample counts and signed deviations. The sector near the hotspot also contributes mean absolute radial change. This construction tests whether localization benefits from distinguishing nearby ring compression from deformation on the opposing side. If a cue is absent, its support counts and descriptors are zero. Thus missing cues remain in the evaluation.

### 3.4 Prediction heads and previous algorithms

The station ablation tests seven methods with identical reference and evaluation frames. A no-image prior returns each training-fold target median. An intensity baseline uses a 12 × 8 current grid and its paired reference difference. DIS alone summarizes residual flow by five radial bands and four angular sectors, using median horizontal and vertical motion and the 50th, 80th and 95th magnitude percentiles, plus three global summaries. The hotspot head uses area, strength, centroid, reference coordinates, optical displacement and support from the two available regions in each channel. The ring head uses per-ring visible support, median offset, radii and dispersion, plus ellipse axes and baseline-relative ovality. The two fusion variants add the features described above.

All image-feature heads use the same fixed ensemble of 160 extremely randomized trees [13], maximum feature fraction 1 and minimum leaf size 2. One multi-output head estimates the indicator of nonzero travel and the travel in millimetres. A second predicts axial station and two components (cos θ, sin θ) for the fixture angle. The second head is fit on positive travel trials. The tree node objective is the average squared residual across that head’s outputs. From each angle head, atan2 reconstructs azimuth. Reported angle errors use the smaller circular distance. Runtime hotspot and ring modes remain selectable. The offline feature fusion evaluates both cues on the same inputs.

Earlier VTouch variants provide comparators with different scopes. Adjacent-frame subtraction gives a cheap dynamic saliency baseline. The original Rx pipeline uses visible ring arcs, longitudinal texture, a relative section estimate and temporal heat. Its motion can stabilize the centerline, but ring coverage and geometric inversion vary with deformation. The archived traditional forward/backward sparse-flow branch supports regularized or tree-based machine-label regression using spatial and temporal features. Earlier small CNN and convolutional direction models learned camera-to-nominal-task labels or archived shell parameters with distinct targets. The dynamic external shape-teacher lineage was quarantined following visual misalignment and is excluded from the present analysis.

## 4. Experimental design

### 4.1 Machine supervision and registration

A 3D-printer positioning stage supplies approach, normal loading, hold, axial sliding and transverse sliding. Three fixture markers establish the installation map. Machine Y = 65, 85 and 95 mm correspond to specimen axial stations 50, 30 and 20 mm. The resulting nominal relation is Zstation = 115−Ymachine. These marks set installation coordinates. The operator changes fixture angle between static batches. The internal and side cameras have independent captured frame timestamps. Side images are rotated by 180° offline and paired using the nearest timestamp, with a 60 ms maximum for the illustrated review gallery. The external pathway provides command labels and inspection imagery. Neither camera-to-CAD scale nor ΔY gives direct local indentation, force or deformation across the whole shell.

The source inventory contains 1,200 closed runs and 1,190 eligible runs. The latter include 701 station presses, 224 hemisphere trials, four crown-anchor repeats and 261 machine-motion trials. The controlled dynamic archive consists of 81 normal cyclic trials, 108 axial slides, 54 transverse slides and 18 long holds. All 261 dynamic trials were acquired at A = 0° and B = 90°. The three-point map and fixture supervision define nominal label values even when a transition frame precedes mechanical settling. For the dynamic study, we use conservative in-phase windows. The simulated shell and its teacher parameters are absent from the feature or outcome columns.

![Figure 2. Three selected held-angle machine trials. Each row shows the internal frame, its feature overlay and the side camera observation paired by clock. Station and travel refer to machine-supervised targets. Yellow marks denote local optical evidence. Colored points are observed ring segments.](../figures/figure2_machine.png)

### 4.2 Held-angle station and load experiment

Station trials are selected at B = 90° with the E02 probe, at machine Y = 65–105 mm in 5 mm steps and commanded depths 0, 5, 10 and 15 mm. The source archive includes 20 and 25 mm settings, outside this benchmark. Here axial station and angular setting denote fixture-controlled locations. Five approach-wait frames at an indicated clearance of at least 0.9 mm form a reference. Three consecutive late indent-wait frames are analyzed. A single target output per trial is scored. Index, decoded frame number and sensor clock must agree. For a zero-command trial the evaluation frame is still captured at the nominal contact plane, so its score serves as discrimination of nonzero travel.

The main cohort has 12 unsupported fixture angles spaced every 30°. Entire acquisition plans are assigned to four folds by angle index modulo four. The fit comprises three folds and the test is the remaining fold. The additional supported A = 0° plan is a separate transfer stress test, trained on unsupported A = 0° alone. The limited plan coverage prevents separating support effects from acquisition-batch differences. Two-zone accuracy divides axial stations at 30 mm. Depth/travel MAE includes zero-command trials, while position and angle metrics use positive command depths. We report MAE and the 90th-percentile absolute error, discrimination AUROC, and false-positive rate at the fixed 0.5 loading-score threshold. Fusion comparisons use 20,000 paired plan-cluster bootstrap samples. The intervals reflect between-plan variability on these data.

### 4.3 Causal axial motion experiment

A separate lightweight time-series experiment isolates the cues needed to discriminate commanded axial movement from loaded pauses. Each 160 × 90 current image is paired with a causally preceding image approximately 0.28 s earlier from a 0.18–0.42 s causal window. Gaps above 0.23 s reset the temporal history. The first three exposures form the reference median. The synchronized machine phase and axial labels determine eligibility for scoring. Both endpoints must lie in the same qualifying interval. D2 positives require loaded, consistent-direction movement of at least 0.6 nominal mm, while D2 held negatives allow up to 0.25 mm. D4 transverse slide windows challenge cross-axis rejection. D1 normal-cycle and D3 hold windows provide additional no-axial-motion challenges. D1 eligibility uses commanded phases and a command proxy where a physically positive travel lower bound is unavailable.

The frame-difference baseline uses brightness-compensated appearance changes. A global DIS head uses an affine flow fit and whole-window flow magnitude. The flow runs from the past image to the current image. The local head adds the centroid, average vector and magnitude of the residual flow above its 75th percentile, weighted by appearance change. The final variant adds signed radial flow and appearance statistics from five fixed annular bands. These annular descriptors do not fit or extrapolate specific rings. All candidates share elapsed time and a weighted, standardized logistic head, with regularization C = 0.5 and decision threshold 0.5. Training weights limit the contribution of long trials and balance the two classes. A second binary head estimates axial direction on moving pairs. Each acquisition plan is held out in its entirety. Training uses other D2 plans only. The 4 eligible held-out D2 plans supply the primary estimate. AUROC is averaged across held-out plans with both classes. Precision of trial-level estimates is shown in the evidence ledger with 1,000 resamples by complete trial within plan.

### 4.4 Archived supervised motion and controller tests

Two prior evaluations add historical context. The full-recording machine-label study used 1,190 trials and 195,162 indexed internal frames including four installation references, with remaining frames grouped by acquisition plan. That pipeline compared optical-flow representations and regression heads. Its plan-level splits, metrics and conditional observability differ from the new held-angle station ablation. A fixed unsupported controller fold contained 78 held-out recordings and 23,245 frames. It evaluated press/release events against machine times within a ±0.5 s window, axial-zone estimation, and direction in eligible D2 sliding windows. Source and label hashes are provided in the supplementary evidence ledger. These retrospective results describe earlier algorithms and should be compared only within their respective protocols.

## 5. Results

### 5.1 Performance at held fixture angles

All 467 selected trials were decoded and indexed successfully. The primary analysis used 431 unsupported trials, including 324 nonzero-travel and 107 zero-command trials. One scheduled zero-depth cell was absent in the source inventory. Across both cohorts, a hotspot was available on 358 trials and at least one closed-ring fit on 449 trials. Both were present in 340. A valid synchronized side image was available in 288 trials. All trials contributed to common-denominator predictions. The largest improvement over image intensities came from spatial summaries of flow and deformation. Among the single-cue branches, dense DIS gave the lowest mean axial error (2.30 mm), the lowest travel error (0.38 mm), and the lowest circular angle error (10.72°). Hotspots alone gave 94.4% two-zone accuracy and lower axial P90 than dense DIS.

For hotspot-plus-ring minus hotspot alone, the axial MAE difference was -0.36 mm (95% interval -0.57 to -0.12) and the travel MAE difference was -0.24 mm (95% interval -0.33 to -0.15). The spatial fusion axial difference relative to dense DIS was -0.22 mm (95% interval -0.56 to +0.16). Its 2.08 mm axial mean was the lowest observed, while simple feature fusion gave the lowest axial tail error (4.03 mm P90) and tied hotspot-only two-zone accuracy at 94.4%. Spatial linking increased travel and angular error relative to dense DIS. These results support the added value of observed rings for a hotspot-based location head. The incremental benefit of azimuth linking and its advantage over dense flow remain uncertain.

The 36-trial supported stress case, including 27 positive-travel trials, produced 5.75 mm axial MAE and 92.6% two-zone accuracy for feature fusion. Hotspot-only travel reached 1.05 mm MAE. Ring-only travel rose to 4.02 mm and returned seven false nonzero predictions in nine nominal zero trials. The transfer split also varies by session, so the effect cannot be assigned to physical support alone.

**Table 1.** Grouped station ablation on the same held-out records.

| Feature model | Axial MAE / P90 (mm) | Two zones | Travel MAE / P90 (mm) | Circular angle MAE (°) | Load AUROC |
| --- | --- | --- | --- | --- | --- |
| No-image prior | 11.11 / 20.00 | 55.6% | 4.99 / 10.00 | 90.00 | 0.496 |
| Intensity grid | 6.08 / 11.98 | 82.7% | 1.19 / 3.45 | 22.85 | 1.000 |
| Dense DIS | 2.30 / 5.51 | 91.4% | 0.38 / 1.17 | 10.72 | 1.000 |
| Local hotspots | 2.48 / 5.08 | 94.4% | 0.85 / 2.46 | 17.52 | 1.000 |
| Ring geometry | 3.62 / 7.63 | 87.0% | 1.19 / 2.84 | 32.68 | 0.999 |
| Hotspot + ring | 2.12 / 4.03 | 94.4% | 0.61 / 1.75 | 18.51 | 1.000 |
| Spatial fusion | 2.08 / 4.23 | 92.6% | 0.74 / 2.02 | 19.53 | 1.000 |

**Table 2.** Separate supported A = 0° plan after calibration on unsupported A = 0° only.

| Feature model | Axial MAE (mm) | Two zones | Travel MAE (mm) | Load FPR |
| --- | --- | --- | --- | --- |
| No-image prior | 11.11 | 55.6% | 5.00 | 100.0% |
| Intensity grid | 7.39 | 81.5% | 3.03 | 0.0% |
| Dense DIS | 8.91 | 55.6% | 1.65 | 0.0% |
| Local hotspots | 6.17 | 88.9% | 1.05 | 0.0% |
| Ring geometry | 9.14 | 59.3% | 4.02 | 77.8% |
| Hotspot + ring | 5.75 | 92.6% | 2.28 | 0.0% |
| Spatial fusion | 6.43 | 85.2% | 2.59 | 0.0% |

![Figure 3. Comparison on the same held-angle predictions. Left, axial station MAE. Middle, commanded travel MAE. Right, axial and travel MAE differences for optical fusion relative to the corresponding single-cue heads. Negative differences favor fusion.](../figures/figure3_station.png)

### 5.2 Dynamics on held-out acquisitions

The synchronized dynamic analysis decoded 68,103 internal frames from 261 machine recordings and evaluated 27,744 eligible paired windows. Among the D2 windows, 2,321 were nominally moving and 1,470 were held. Detection with photometric differences alone reached 94.3% sensitivity. Global DIS reached 92.5%, the local branch reached 94.2%, and the local-plus-annular branch reached 97.5%. The best observed detected-and-correct-sign count was 2241/2321 for Hotspots + annular flow. The highest mean within-plan AUROC was 0.9998 for Hotspots + annular flow.

The local-plus-annular model emitted 524 axial detections in 524 commanded transverse windows and 19003 in 20905 nominal normal-motion or hold windows. All four narrow D2-trained variants responded to every transverse window. The fused representation improved signed motion discrimination within the D2 protocol but did not resolve the type of movement during mixed actions. For D2, the detection and sign reflect motion of the commanded axis. These held-out frame windows quantify separability at fixed thresholds. Deployable gesture performance also depends on cross-axis rejection, uninterrupted tracking and action-level timing.

**Table 3.** D2 common-denominator dynamic detection and signed output. FPR denotes a false axial-slide rate.

| Feature model | D2 slide / positive | D2 hold FPR | D2 correct signed / positive | Plan-macro AUROC | D4 axial FPR |
| --- | --- | --- | --- | --- | --- |
| Frame difference | 2189/2321 | 0.5% | 1719/2321 | 0.9993 | 100.0% |
| Global DIS | 2148/2321 | 0.4% | 2144/2321 | 0.9968 | 100.0% |
| Local flow hotspots | 2186/2321 | 0.8% | 2180/2321 | 0.9969 | 100.0% |
| Hotspots + annular flow | 2264/2321 | 1.1% | 2241/2321 | 0.9998 | 100.0% |

**Table 4.** Axial-slide detections within non-axial command windows.

| Feature model | D1 false axial / windows | D3 false axial / windows | D4 false axial / windows |
| --- | --- | --- | --- |
| Frame difference | 19542/20905 | 0/2524 | 524/524 |
| Global DIS | 18137/20905 | 0/2524 | 524/524 |
| Local flow hotspots | 18278/20905 | 0/2524 | 524/524 |
| Hotspots + annular flow | 19003/20905 | 0/2524 | 524/524 |

![Figure 4. Primary D2 plan-holdout performance and false axial output on the held transverse plan, before and after adding normal and long-hold negatives. Tables 3–5 provide the two protocols.](../figures/figure4_dynamic.png)

### 5.3 Exploratory motion rejection with additional negative trials

After observing the cross-action failures, we repeated the same whole-plan training and test procedure with nominal no-axial-motion D1 and D3 windows from other plans added to training. The signed direction head continued to train only on D2. D4 was entirely excluded from training for every fold. The feature families, fixed decision threshold and exact window ledger remained the same. For the fused motion features, D1 false positives fell from 90.9% to 13.3%. Unseen D4 transverse false positives fell from 100.0% to 58.6%, while D3 false positives rose from 0.0% to 2.5%. Correct signed D2 outputs fell from 2,241 to 2,178 of 2,321 positive windows. Negative-action supervision reduced cross-axis confusion within this retrospective experiment. The residual error in more than half the transverse windows identifies a substantial limit. The single D4 acquisition plan and post hoc design warrant a new independent replication.

**Table 5.** Exploratory whole-plan results after adding normal-motion and long-hold negatives.

| Feature model | D2 signed / positive | D1 axial FPR | D3 axial FPR | D4 axial FPR |
| --- | --- | --- | --- | --- |
| Frame difference | 1116/2321 | 57.8% | 0.5% | 45.2% |
| Global DIS | 1659/2321 | 17.2% | 12.1% | 59.4% |
| Local flow hotspots | 2068/2321 | 13.9% | 2.0% | 60.1% |
| Hotspots + annular flow | 2178/2321 | 13.3% | 2.5% | 58.6% |

### 5.4 Earlier full-recording results and negative controls

In the archived plan-held full-training optical study, the selected 32-tree ExtraTrees configuration achieved conditional plan-macro axial MAEs of 3.20, 4.02 and 2.76 mm across three folds. Commanded travel MAEs were 0.72, 0.77 and 0.82 mm. Circular angle MAEs were 7.40°, 11.63° and 10.13°. With a fixed penalty for missing estimates, axial MAEs were 4.98, 5.40 and 4.21 mm. On the archived frame-weighted first-round comparison using the same optical feature vectors, ExtraTrees obtained axial MAEs of 3.29, 5.46 and 3.25 mm, while Ridge obtained 5.65, 6.34 and 5.43 mm. First-round ExtraTrees nominal tool-XYZ Euclidean MAEs were 5.67, 9.50 and 6.50 mm. These values specify the label and aggregation for each result.

On the fixed historical unsupported controller holdout, a 56-tree internal-image controller improved correct press matches from 107/130 to 122/130 and release matches from 115/130 to 129/130 relative to the archived ridge candidate. It improved all-eligible three-zone accuracy from 10,756/12,295 to 11,669/12,295, axial direction from 456/559 to 550/559 and reduced D1 false slide frames from 481/6,507 to 55/6,507. This particular dataset provides a comparison of calibrated controller heads from one acquisition condition. The current locally fused heat-and-ring model has a different representation.

An archived D4 model on 54 transverse trials scored 377 correct, 18 incorrect and 281 unknown among 676 eligible direction frames. Two-frame confirmation gave 314 correct, four incorrect and 358 unknown, illustrating a specificity–coverage trade-off. Archived image-only Rx runtime tests provide a complementary negative result. Of 124 commanded sliding frames, 32 showed dynamic heat while none crossed the original fast direction or ring-path gates. An earlier hotspot direction configuration emitted a slide at only 1/22 and 3/24 frames in two opposing axial trials. A visible hotspot can mark changing tissue, but a useful motion command also requires directional consistency over time.

An earlier D1 side-projection test contributed 132 eligible lower-edge windows from 81 normal-cycle recordings. An internal-image optical Ridge head reported 122 estimates within the observed interval expanded by 0.5 side-view pixel and matched the direction in 38/43 windows with clear change. The zero-change comparator fell within the same tolerance in 89/132 windows. Only 14 same-column paired upper and lower edge windows were available. This earlier result supports prediction of limited visible shape change under a specified tolerance using eligible projections.

## 6. Interactive prototype

The interface displays the raw camera, the crown landmark and its reference, static/dynamic heat maps, the two leading connected regions, their motion histories and a nominal 3D contact marker. Crown texture strength is obtained by normalized multi-scale template matching of the sunflower-like distal texture after high-pass filtering. A patch gain g relative to the reference yields a response max(0,1−g), smoothed by a three-frame median filter. The initial entry threshold is 0.35 and is operator-adjustable. Three successive qualifying frames confirm actuation. Two frames below threshold minus 0.04 confirm release.

The crown landmark yields a two-axis displacement after a dead zone and causal first-order smoothing. Joystick output is enabled after crown press confirmation. It centers during a side press or confirmed slide and is cleared on the fifth consecutive missing point. Upper and lower side contacts use area and optical displacement gates and radial hysteresis. An image sector centered on the vertical meridian is reserved for sliding. The branch tracks the same contact blob, requires sufficient local loading, checks coherent radial displacement over a causal window, and displays signed relative travel. Side press versus slide determines feedback routing. They are command channels rather than forces.

Video S1 shows hand use with the selected real-time thresholds and live feedback. The controller or prior hand recordings informed prototype parameter development. No hand-operated footage contributes to the train/test statistics in Sections 4–5. The prototype renders and records its commands. Latency from a known user movement to an external actuator and cross-user usability remain future evaluation items.

## 7. Discussion

The experiments favor different representations for different feedback channels. Local hotspots carry an interpretable candidate position and a compact displacement proxy. Ring geometry contributes enough independent information to improve a hotspot-trained axial predictor and reduce its tail errors. Dense DIS preserves motion discarded when summarizing only one or two hotspots, which plausibly explains its better travel and azimuth prediction in this cohort. The held-angle benchmark keeps training and test acquisition plans separate, but the learned mapping has encountered the same nominal axial stations during training. Results for an unseen station, new specimen or different hand posture require a dedicated protocol.

Motion evidence also needs a task-dependent rejection rule. Frame-window outcomes can show whether the feature encodes loading or direction. They cannot guarantee the timing or consistency of a controller event. A rational architecture uses calibrated station and travel estimators for richer feedback, with independent tracking and arbitration for the hand-held prototype. Rings can be enabled where they add predictive value and omitted from the low-latency tracking route when their support is insufficient.

**What is observable.** The known probe, camera and molded profile make calibrated station supervision practical. Measurements remain dependent on camera pose, material coupling, visibility, probe shape and contact history. With one internal monocular image, different 3D deformation fields can project to similar patterns. A registered side silhouette constrains the visible outer profile, and a rigid tool constrains potential contact. Hidden areas and layer slip remain unobserved. The virtual contact marker represents a nominal shell location. The present experiments provide no independent 3D mesh ground truth or force measurements.

**What can be transferred.** The evidence supports a camera-based sensing route for soft human–machine inputs under controlled conditions. These holdouts come from an existing acquisition archive previously examined during development. The extent of transfer to another assembly depends on texture placement, the support boundary and optical registration. A prospective evaluation requires new fixtures, sessions and users. A dedicated bench test of top joystick movements and cross-action false triggers requires an independently measured direction and timing reference. A cross-user study can measure how much performance depends on grip, calibration and familiarity with the controls.

## 8. Conclusions

VTouch combines the molded texture of a curved silicone body, an internal camera and multiple vision cues to derive usable contact-related channels. The controlled station ablation shows a quantitative benefit from combining hotspots and ring geometry, with dense DIS remaining a strong baseline for nominal angle and travel. The commanded slide experiments measure directional feedback and expose the rate of cross-axis confusion. The live system demonstrates how these signals can be routed to a soft interface. The results motivate further evaluation across fixtures and users with instrumented action and physical contact references.

## Data, code and declarations

This manuscript is based on locally archived machine videos, sensor clocks, fixture maps and command logs. The companion evidence contains fold assignment, per-trial predictions, source fingerprints, row-level image review and executable ablation scripts. Run-time code remains in its versioned local workspace. The old external dynamic shape teachers and their descendants are held outside the study. The project’s earlier texture simulation is cited by its internal title and figure provenance. The operator video remains an illustrative supplement.

Author affiliations, contributions, funding, conflicts of interest and any institutional requirements for publishing the identifiable hand-operation recording are to be confirmed by the project team before submission. Controlled quantitative tests reported here used a machine probe.

## References

[1] Yuan W, Dong S, Adelson EH. GelSight. High-resolution robot tactile sensors for estimating geometry and force. Sensors. 2017, 17, 2762. https://doi.org/10.3390/s17122762

[2] Dong S, Yuan W, Adelson EH. Improved GelSight tactile sensor for measuring geometry and slip. Proc IEEE/RSJ IROS. 2017. https://doi.org/10.1109/IROS.2017.8202149

[3] Lambeta M, Chou PW, Tian S, et al. DIGIT. A novel design for a low-cost compact high-resolution tactile sensor with application to in-hand manipulation. IEEE Robotics and Automation Letters. 2020, 5, 3838–3845. https://doi.org/10.1109/LRA.2020.2977257

[4] Ward-Cherrier B, Pestell N, Cramphorn L, et al. The TacTip family. Soft optical tactile sensors with 3D-printed biomimetic morphologies. Soft Robotics. 2018, 5, 216–227. https://doi.org/10.1089/soro.2017.0052

[5] Gomes DF, Lin Z, Luo S. GelTip. A finger-shaped optical tactile sensor for robotic manipulation. Proc IEEE/RSJ IROS. 2020. https://doi.org/10.1109/IROS45743.2020.9340881

[6] Kuppuswamy N, Alspach A, Uttamchandani A, et al. Soft-bubble grippers for robust and perceptive manipulation. Proc IEEE/RSJ IROS. 2020. https://doi.org/10.1109/IROS45743.2020.9341534

[7] Li M, Zhou YH, Zhang L, Li T, Jiang Y. OneTip. A soft tactile interface for 6-D fingertip pose acquisition in human-computer interaction. Sensors and Actuators A: Physical. 2024, 379, 115896. https://doi.org/10.1016/j.sna.2024.115896

[8] Hoffmann V, Cavinato V, Scheper K. Live demonstration. NeuroTouch, a neuromorphic vision-based tactile sensor for real-time gesture recognition. IEEE/CVF CVPR Workshops. 2025, 5023–5024. https://doi.org/10.1109/CVPRW67362.2025.00496

[9] Kroeger T, Timofte R, Dai D, Van Gool L. Fast optical flow using dense inverse search. Computer Vision – ECCV. 2016, pp. 471–488. https://arxiv.org/abs/1603.03590

[10] Lucas BD, Kanade T. An iterative image registration technique with an application to stereo vision. Proc IJCAI. 1981, pp. 674–678. https://ijcai.org/proceedings/1981/127

[11] VTouch project. A verified simulation framework and region-wise surface morphology design for hollow curved vision-based tactile sensors. Internal manuscript, revision of 31 October 2026. Figure 7 and morphology comparison.

[12] VTouch project. Shared-encoder learning for curved optical tactile sensing. Detection, localization, and deformation estimation under grouped simulation protocols. Internal illustrated manuscript, November 2026. Regional texture comparison and grouped simulation tests.

[13] Geurts P, Ernst D, Wehenkel L. Extremely randomized trees. Machine Learning. 2006, 63, 3–42. https://doi.org/10.1007/s10994-006-6226-1

[14] Gandhi B, Mihaylova L, Dogramadzi S. Head tracking using an optical soft tactile sensing surface. Frontiers in Robotics and AI. 2024, 11, 1410858. https://doi.org/10.3389/frobt.2024.1410858
