# Challenge 1.2 (EPFL): two-minute video script

Format: 5 timed segments (about 2:00 total, within the 2:15 cap). Missing-pixel PSNR is the headline metric throughout, paired with whole-image PSNR and modeled scan-time budgets.

## Segment 1 (0:00 to 0:22): the live-cell SICM bottleneck
**Visual:** Figure 2 (real unmodified live-cell SICM scan, median-gain sample, rank 8 of 15), showing panel (a) ground-truth cell topography and panel (b) uniform 50% row input for the Ayar et al. (2025) Partial-CNN.
**Voiceover:**
Living cells move while a scanning ion conductance microscope maps them, so full scans blur steep edges. In forty-five frames, sixty-three point zero percent of pixels sit on flat glass. I built an adaptive scanner and routed filler that skips glass and focuses lines on the cell.

## Segment 2 (0:22 to 0:46): what is new in the pipeline
**Visual:** Figure 1 (visual pipeline diagram with real live-cell SICM thumbnails at every stage, audit-line UQ branch for the PVS bridge filler, and the bottom contrast band showing where Ayar et al., 2025 differs).
**Voiceover:**
Ayar and colleagues, twenty twenty-five, fill fixed masks with one network and no error map. This planner picks rows from the prior frame in zero point zero seven four milliseconds per line on one CPU core. A router sends narrow gaps to a flip-averaged network ensemble, and wide bands to biharmonic fill. Measured pixels stay untouched.

## Segment 3 (0:46 to 1:16): real scan comparison and headline gains by budget
**Visual:** Figure 2 panels e through h (adaptive Predict-Verify-Skip 50% input, output at 43.93 / 46.73 dB vs uniform Ayar et al., 2025 at 42.12 / 44.83 dB, error maps, and row scan density), then Figure 3 (equal-time PSNR grouped by scan-time budget and aligned 95% four-sequence intervals).
**Voiceover:**
On the median-gain scan at half the modeled time, adaptive rows gain one point eight one decibels. Across three hundred ninety-one development frames, this method hits forty-four point six four three decibels on missing pixels. It beats equal-time uniform network scanning by two point zero five three decibels across four sequences. At twenty-five percent time, it leads uniform biharmonic fill by one point one three nine decibels.

## Segment 4 (1:16 to 1:40): calibrated uncertainty and static validation
**Visual:** Figure 3 and the repository benchmark summary figure (calibrated coverage on the PVS bridge filler, synthetic perturbation tests, and 10-recipe static restoration).
**Voiceover:**
On narrow row gaps, the flip-trained network beats biharmonic fill at thirty-nine point one three nine decibels. On the fifty percent spatial filler, online conformal calibration hits zero point nine zero two overall coverage. It holds zero point eight nine two on steep edges. Adaptive scanning flags eighty-two point three percent of injected bumps.

## Segment 5 (1:40 to 2:00): what this enables and offline verification
**Visual:** 20-second excerpt from the 75-second live demo capture clip, ending on the offline verification terminal run that checks all pinned logs and hashes (https://github.com/iamkucuk/mic3-adaptive-sicm-scan).
**Voiceover:**
In retrospective simulation on live-cell scans, adaptive planning cuts modeled scan time roughly in half. It raises accuracy and adds calibrated bounds on the spatial filler. Ten standard-library Python scripts verify every number and raw log offline in under thirty seconds.
