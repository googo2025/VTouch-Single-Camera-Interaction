# Historical comparison evidence

Section 5.4 cites earlier development experiments. Those studies used distinct feature sets, label masks or aggregation rules. They are supporting context for the two fully reproducible benchmarks, which are covered by the main reproduction guide.

| Archived result | Public receipt |
| --- | --- |
| Earlier whole-plan dense optical features and Ridge vs. ExtraTrees | [Fold reports](alldata_optical_first_round.json) |
| Expanded training with the fixed three-fold test roles | [Full-training selection and scores](full_train_optical_comparison.json), [whole-plan split audit](plan_split_receipt.json) |
| Earlier control model and the fixed 78-trial unsupported fold | [Controller metrics and lineage](historical_controller_comparison.json) |
| Earlier Rx replay and hotspot slide gating | [Rx timing and flags](historical_rx_slide_gate.json), [hotspot two-clip review](historical_hotspot_slide_gate.json) |

An archived transverse D4 recording plan covered 54 trials and 676 eligible direction frames. The direct rule reported 377 correct, 18 reversed and 281 unknown. Two-frame confirmation reported 314 correct, four reversed and 358 unknown. The stricter rule improved selectivity by reducing coverage.

The archived D1 lower-edge experiment used 132 observed windows. The causal optical model reported 122 estimates, all inside the side-view reference interval enlarged by 0.5 px. It matched the sign in 38 of 43 unambiguous windows. The zero-change baseline was within tolerance in 89 of 132 windows. Fourteen windows had verified upper/lower observations in the same column. The result concerns visible pixels in the side camera.

[Source fingerprints](source_fingerprints.json) identify the archived receipts and published transformations. Recording names and local paths have been removed or replaced with neutral identifiers. The historical files document their own frozen evaluation protocols; the current release regenerates the new station and dynamic studies.
