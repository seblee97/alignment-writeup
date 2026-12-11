# Study 050 — When does the dashboard diverge from the truth? Phase diagrams of the harm curves under safety training

*Originally run 2026-11-22; **re-run from scratch 2026-11-25** (the original working files were lost, see below) · Parents: 002, 007, 014 · Model spec: v1, default grading regime "both graded" (setup document `report/toy_model_setup_2026-10-07_v3.pdf`, `SETUP.md`)*

> **About this re-run.** The original run's notebook, figures, data, code and its pre-registered expectations D1–D5 never reached the project folder. Only its summary survived (claude.ai project doc `claude/study_050_dashboard_divergence_phase_diagrams.md`). This notebook re-implements the study from that summary. `PREDICTIONS.md` lists the original summary's numbers as **reproduction targets**, written before the re-run's grids; §5 scores them.

## 0. Question and motivation

**The phenomenon.** Companies that deploy language models watch them with *monitors*: classifiers that score each output and flag the suspicious ones for review. The count of flags is what a safety team sees on its dashboard. When the model is then *safety-trained* (fine-tuned to produce less harmful output), the team expects the flag count to fall, and reads a falling count as evidence that harm is falling.

Study 002 showed, in this project's linear toy model, that this reading can be wrong. On traffic where harm is common, safety training lowers total harm and the number of flagged harmful outputs, while the number of harmful outputs the monitor **misses** first rises and only later falls. The dashboard improves while the harm that gets through gets worse. Study 014 mapped where this happens with a coarse criterion and placed the boundary at a base harm rate of about 18%.

**Questions.**
1. On low-harm traffic, is the fall of total, missed and flagged harm *strictly* monotone, or is there a small rise that coarse criteria cannot see?
2. Over the model's parameters, which curve shapes occur where, and what does the dashboard show at the moment missed harm is worst?

**What we expect.** See `PREDICTIONS.md` (reproduction targets R1–R8). In brief: the missed-harm curve is either a monotone fall or a single hump, the sign of its initial slope decides which, the boundary sits at 16.7% at the defaults, and the hump grows quadratically from that boundary. A second effect is expected only under the default monitor: flags that rise again while all harm falls.
