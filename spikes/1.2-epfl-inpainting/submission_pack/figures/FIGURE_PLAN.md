# Track 1.2 Figure Plan (EPFL Live-Cell SICM)

## Visual Design System (shared across all 3 figures)
- **Font family:** `DejaVu Sans` across every panel label, stage title, axis label, tick label, and legend.
- **No text banners inside figures:** Zero draft banners and zero long titles/subtitles inside image files; each image holds only lowercase bold panel labels (`a`, `b`, `c`, ...), short 2-to-5-word titles, axis labels with units, colorbars, and compact legends. Full captions (`Figure 1.`, `Figure 2.`, `Figure 3.`, `Table 1.`) live in the manuscript text.
- **Printed legibility on A4 (17 cm printable width):** Designed near 1:1 print width (8.6 in, exported at 300 DPI) with 8–11 pt fonts so printed text stays readable at or above 8 pt on the 2-page PDF.
- **Colour-blind-safe palette (Okabe-Ito):**
  - Our method (Routed Predict-Verify-Skip + Partial-CNN): `#0072B2` (deep blue)
  - Adaptive PVS / wide-gap biharmonic branch: `#56B4E9` (sky blue)
  - Host baseline (Ayar et al., 2025): `#D55E00` (vermilion)
  - Organizer 2x fixed mask: `#E69F00` (amber)
  - Conformal uncertainty stage: `#009E73` (bluish green)
  - Classical / neutral elements: `#7F8C8D`, `#64748B`, `#1F2933`
- **Wording rule:** Plain microscopy terms only; zero underscored identifiers, zero AI/agent/build-process hints, zero bullet lists or text blobs inside diagram boxes.

---

## Figure 1: Paper-style visual system diagram (`fig1_system_diagram.png`)
- **Source script:** `submission_pack/figures/make_system_diagram.py`
- **Message:** Visually shows our closed-loop pipeline with real live-cell SICM thumbnails at every stage (panel a) aligned directly above the host-group baseline (panel b, Ayar et al., 2025).
- **Layout (8.6 × 3.33 in, 300 DPI):**
  - Panel `a` (`Our pipeline`): 5 visual cards holding short 2-to-3-word titles and real SICM thumbnails from committed `seq_2020_06_04` (`t=11` prior frame, `t=12` adaptive 50% scan, `t=12` 25% gap-width routing map showing deep-blue Partial-CNN rows and sky-blue biharmonic rows, `t=12` reconstructed full topography with dashed feedback arrow back to prior frame, and `t=12` real online 3-group conformal 90% error map).
  - Panel `b` (`Host baseline (Ayar et al., 2025)`): aligned vermilion band showing real uniform 50% predefined mask thumbnail -> `Single Partial-CNN` pill -> real `Point output` thumbnail -> dashed `No error map` box.
- **Placement:** Summary Page 1 (Section 1); Video Segment 2.

## Figure 2: Real unmodified live-cell SICM side-by-side (`fig2_real_sample_comparison.png`)
- **Source script:** `submission_pack/figures/make_judge_figures.py`
- **Data & selection rule:** Real unmodified 200 × 300 16-bit live-cell SICM scan (`artifacts/replay_adaptive_pack.npz`, `seq_2020_06_04`, `t=12`), chosen deterministically as the **exact median-gain sample** (rank 8 of 15 causal frames `t=1..15` at 50% equal scan time) from raw logs (`routed_a1_primary_per_frame.csv.gz` vs `primary_per_frame.csv.gz`). Live CPU reconstructions verified within `< 5e-4 dB` of raw logs.
- **Layout (8.6 × 4.05 in, 300 DPI):** Banner-free 2 × 4 panel grid (`a` ground truth, `b` host input, `c` host output, `d` host error, `e` our input, `f` our output, `g` our error, `h` row-mean error across cell rows 30 to 185) with shared horizontal colorbars (`Height (% of 16-bit range)` and `Absolute error (% of 16-bit range)`).
- **Placement:** Summary Page 1 (Section 1/2 transition); Video Segments 1 and 3.

## Figure 3: Headline metric comparison plot (`fig3_headline_comparison.png`)
- **Source script:** `submission_pack/figures/make_judge_figures.py`
- **Source logs:** `routed_a1_primary_per_frame.csv.gz`, `primary_per_frame.csv.gz`, `org_default_per_frame.csv.gz` (391 frames, 4 sequences, development).
- **Layout (8.6 × 3.25 in, 300 DPI):** Banner-free 2-panel plot (`a` scan-time budget comparison with horizontal bars grouped under 50% and 25% time caps showing logged row shares and organizer 2x +5.9% scan time; `b` paired missing-pixel PSNR gains with 95% four-sequence bootstrap intervals and 4/4 win counts).
- **Placement:** Summary Page 2 (Section 2); Video Segment 3.
