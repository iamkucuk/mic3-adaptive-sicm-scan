#!/usr/bin/env python3
"""Deterministic ~75 s working-demo capture for the Challenge 1.2 judge package (V2 + Round-2).

Writes `submission_pack/demo_capture_75s.mp4` (1280x720, H.264, yuv420p, 30 fps, no audio) from:
  submission_pack/figures/hero_102_summary.png                 full view + top/bottom row crops
  predict_to_omit/figures/predict_to_omit_masks_unmodified.png  full view with rank 2/45 disclosure
  auto-read numbers from committed pvs_hw/results/*.json, fairness_k3_pconv, k3_drunet_uq
  a live run of pvs_hw/replay_pvs_hw.py under `env -i PATH=/usr/bin:/bin`, whose real stdout
  is drawn on a terminal screen (aborts if replay exits non-zero or leaks private paths/hosts).

Slides are drawn with PIL using DejaVu fonts bundled with matplotlib, then encoded by ffmpeg
with libx264 in single-thread bit-exact mode. Usage (from the repo root):
  python3 spikes/1.2-epfl-inpainting/submission_pack/make_demo_capture.py
"""
from __future__ import annotations

import csv
import getpass
import gzip
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

try:
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:  # fail loud: no fallback renderer
    sys.exit(f"make_demo_capture.py needs Pillow and matplotlib: {exc}")

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
W, H, FPS = 1280, 720, 30
MAX_BYTES = 4 * 1024 * 1024

PACK = Path(__file__).resolve().parent
SPIKE = PACK.parent
REPO = SPIKE.parent.parent
OUT = PACK / "demo_capture_75s.mp4"
HERO = SPIKE / "submission_pack/figures/hero_102_summary.png"
MASKS = SPIKE / "predict_to_omit/figures/predict_to_omit_masks_unmodified.png"
REPLAY_REL = "spikes/1.2-epfl-inpainting/pvs_hw/replay_pvs_hw.py"

FONT_DIR = Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf"
SANS, BOLD, MONO = (str(FONT_DIR / n) for n in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"))

INK, MUTED, ACCENT, HEAD_BG = (25, 25, 25), (90, 90, 90), (44, 127, 184), (24, 38, 56)
BLUE, RED, ORANGE, GREEN = (44, 127, 184), (210, 70, 85), (222, 160, 80), (46, 160, 115)


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def fit_font(d: ImageDraw.ImageDraw, text: str, path: str, size: int, max_width: float, min_size: int) -> ImageFont.FreeTypeFont:
    """Largest font <= size whose rendered `text` is at most `max_width` px wide; raises below `min_size`."""
    for s in range(size, min_size - 1, -1):
        f = font(path, s)
        if d.textlength(text, font=f) <= max_width:
            return f
    raise ValueError(f"text does not fit in {max_width:.0f} px even at {min_size} pt: {text!r}")


def base(title: str, source: str | None = None) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """White slide with a dark title bar and an optional repo-relative source footer."""
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 64], fill=HEAD_BG)
    label = "Challenge 1.2 · EPFL SICM"
    label_font = font(SANS, 18)
    label_left = W - 28 - d.textlength(label, font=label_font)
    d.text((28, 32), title, font=fit_font(d, title, BOLD, 26, label_left - 24 - 28, 18), fill="white", anchor="lm")
    d.text((W - 28, 32), label, font=label_font, fill=(170, 190, 210), anchor="rm")
    if source:
        d.text((28, H - 22), f"source: {source}", font=font(MONO, 15), fill=MUTED, anchor="lm")
    return im, d


def paste_fit(im: Image.Image, fig: Image.Image, box: tuple[int, int, int, int]) -> None:
    """Lanczos-resize `fig` to fit inside box (x0, y0, x1, y1), centred, on white."""
    x0, y0, x1, y1 = box
    s = min((x1 - x0) / fig.width, (y1 - y0) / fig.height)
    small = fig.resize((round(fig.width * s), round(fig.height * s)), Image.LANCZOS)
    im.paste(small, (x0 + (x1 - x0 - small.width) // 2, y0 + (y1 - y0 - small.height) // 2))


def load_rgb(path: Path) -> Image.Image:
    fig = Image.open(path)
    flat = Image.new("RGB", fig.size, "white")
    if fig.mode == "RGBA":
        flat.paste(fig, mask=fig.split()[3])
    else:
        flat.paste(fig.convert("RGB"))
    return flat


def figure_slide(title: str, fig: Image.Image, caption: str, source: str) -> Image.Image:
    im, d = base(title, source)
    paste_fit(im, fig, (20, 74, W - 20, H - 96))
    d.text((W // 2, H - 64), caption, font=font(SANS, 19), fill=INK, anchor="mm")
    return im


def title_slide() -> Image.Image:
    im = Image.new("RGB", (W, H), HEAD_BG)
    d = ImageDraw.Draw(im)
    d.text((W // 2, 195), "Challenge 1.2 (EPFL SICM): Fill the Gaps", font=font(BOLD, 44), fill="white", anchor="mm")
    d.text((W // 2, 272), "Routed Predict-Verify-Skip (PVS) + Author-Network Ensemble", font=font(SANS, 29), fill=(210, 225, 240), anchor="mm")
    d.text((W // 2, 316), "& Equal-Footing K=3 Static Inpainting (All 8 Rows)", font=font(SANS, 28), fill=(210, 225, 240), anchor="mm")
    d.text((W // 2, 405), "development · 590 real live-cell SICM scans (Zenodo 24306933, 0 real STEM)",
           font=font(BOLD, 20), fill=(250, 204, 21), anchor="mm")
    d.text((W // 2, 458), "All primary PSNR numbers are missing-pixel PSNR via unmodified starter_kit/evaluate.py --manifest.",
           font=font(SANS, 20), fill=(170, 190, 210), anchor="mm")
    d.text((W // 2, 498), "Disclosure: L <= 3 missing rows are filled by a 4-flip-averaged weighted ensemble (2/3 flip-trained A1 + 1/3 no-flip A0)",
           font=font(SANS, 18), fill=(195, 212, 228), anchor="mm")
    d.text((W // 2, 526), "of my re-implementation of the Ayar et al. (2025) Partial-CNN with damped observed-row bias correction;",
           font=font(SANS, 18), fill=(195, 212, 228), anchor="mm")
    d.text((W // 2, 554), "flip-trained weights, 4-flip averaging and the ensemble were chosen on these same 4 development sequences",
           font=font(SANS, 18), fill=(195, 212, 228), anchor="mm")
    d.text((W // 2, 582), "under pre-registered keep bars. Retrospective masks, development, earlier looks.",
           font=font(SANS, 18), fill=(195, 212, 228), anchor="mm")
    return im


def bullets(d: ImageDraw.ImageDraw, y: int, items: list[tuple[str, tuple]], size: int = 20, step: int = 40) -> int:
    for text, colour in items:
        d.ellipse([44, y - 6, 56, y + 6], fill=colour)
        d.text((72, y), text, font=font(SANS, size), fill=INK, anchor="lm")
        y += step
    return y


def _read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def _m4_col(rows: list[dict], btag: str, arm: str, col: str) -> float:
    seqs = ("seq_2020_06_04", "seq_2020_06_05", "seq_2020_06_09_11", "seq_2020_06_16_17")
    sub = [r for r in rows if r["budget_tag"] == btag and r["arm"] == arm]
    return sum(sum(float(r[col]) for r in sub if r["sequence"] == s) / sum(1 for r in sub if r["sequence"] == s) for s in seqs) / 4.0


def _headline_nums() -> tuple:
    """Submitted arm (routed_next6) and comparison arms, mean of 4 dev seqs, missing-pixel PSNR."""
    ra1 = _read_gz(SPIKE / "side_102_pvs_vs_ayar" / "results_routed_a1" / "routed_a1_primary_per_frame.csv.gz")
    n6 = _read_gz(SPIKE / "side_102_pvs_vs_ayar" / "routed_next6" / "results" / "routed_next6_primary_per_frame.csv.gz")
    fac = _read_gz(SPIKE / "side_102_pvs_vs_ayar" / "results" / "primary_per_frame.csv.gz")
    head = "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih"
    return (
        _m4_col(n6, "B50", head, "PSNR"),
        _m4_col(ra1, "B50", "pvs_rows__ayar_paper_routed_bih", "PSNR"),
        _m4_col(n6, "B25", head, "PSNR"),
        _m4_col(ra1, "B25", "pvs_rows__ayar_paper_routed_bih", "PSNR"),
        _m4_col(fac, "B50", "pvs_shipped", "PSNR"),
        _m4_col(fac, "B25", "pvs_shipped", "PSNR"),
        _m4_col(fac, "B50", "uniform__ayar_paper", "PSNR"),
    )


def planner_card() -> Image.Image:
    loso = json.loads((SPIKE / "pvs_hw" / "results" / "pvs_loso_summary.json").read_text())["loso"]
    rt_a1_50, rt_a0_50, rt_a1_25, rt_a0_25, pvs_50, pvs_25, uay_50 = _headline_nums()
    sys.path.insert(0, str(SPIKE / "pvs_hw"))
    from generate_results_md import _seq_bootstrap_pair, SCORED_SEQS
    _n6 = _read_gz(SPIKE / "side_102_pvs_vs_ayar" / "routed_next6" / "results" / "routed_next6_primary_per_frame.csv.gz")
    _fac = _read_gz(SPIKE / "side_102_pvs_vs_ayar" / "results" / "primary_per_frame.csv.gz")
    b25p = _seq_bootstrap_pair(
        [r for r in _n6 if r["budget_tag"] == "B25" and r["arm"] == "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih"],
        [r for r in _fac if r["budget_tag"] == "B25" and r["arm"] == "pvs_shipped"],
        SCORED_SEQS, "PSNR",
    )
    h50_p = loso["hopping_B50"]["pvs"]["mean_of_seq_means"]
    h50_s = loso["hopping_B50"]["slads_erd"]["mean_of_seq_means"]
    h50_ds = loso["hopping_B50"]["pvs_vs_slads_erd"]["mean_dPSNR_all"]
    h25_p = loso["hopping_B25"]["pvs"]["mean_of_seq_means"]
    h25_s = loso["hopping_B25"]["slads_erd"]["mean_of_seq_means"]
    im, d = base("Result 1 · Routed PVS+Ayar Ensemble Headline & Hopping Limit (391 f)", "spikes/1.2-epfl-inpainting/pvs_hw/RESULTS.md")
    sub = "Missing-pixel evaluate.py PSNR (mean of 4 dev seqs, earlier looks; 4-seq bootstrap N=4/256 draws) · 4-flip 2/3 A1 + 1/3 A0 ensemble headline, no-flip A0 beside"
    d.text((44, 102), sub, font=fit_font(d, sub, SANS, 16, W - 44 - 28, 12), fill=MUTED, anchor="lm")
    rows = [
        ("Line-skip 50%: Routed ensemble (headline)", f"{rt_a1_50:.3f}", f"+{rt_a1_50 - rt_a0_50:.3f} vs no-flip A0 ({rt_a0_50:.3f}) | +{rt_a1_50 - pvs_50:.3f} vs PVS | +{rt_a1_50 - uay_50:.3f} vs Unif+Ayar", GREEN),
        ("Line-skip 25%: Routed ensemble (headline)", f"{rt_a1_25:.3f}", f"+{rt_a1_25 - rt_a0_25:.3f} vs A0 ({rt_a0_25:.3f}) | +{rt_a1_25 - pvs_25:.3f} vs PVS (3/4; pooled CI spans 0)", BLUE),
        ("Hopping 50%: PVS vs SLADS-style (loss)", f"{h50_p['PSNR']:.2f}", f"SLADS-style {h50_s['PSNR']:.2f} dB (PVS {h50_ds:+.2f} dB, 0/4 seqs)", RED),
        ("Hopping 25%: PVS vs SLADS-style (loss)", f"{h25_p['PSNR']:.2f}", f"SLADS-style {h25_s['PSNR']:.2f} dB (0/4 seqs; PVS cov90 {h25_p['coverage_90']:.3f} < 0.89)", ORANGE),
    ]
    d.text((44, 140), "Profile & Arm", font=font(BOLD, 18), fill=MUTED, anchor="lm")
    d.text((620, 140), "PSNR (dB)", font=font(BOLD, 18), fill=MUTED, anchor="rm")
    d.text((645, 140), "Equal-hardware-time paired deltas (missing pixels)", font=font(BOLD, 18), fill=MUTED, anchor="lm")
    y = 182
    for name, val, gain, col in rows:
        d.rectangle([44, y - 16, 52, y + 16], fill=col)
        d.text((64, y), name, font=font(SANS, 19), fill=INK, anchor="lm")
        d.text((620, y), val, font=font(BOLD, 24), fill=col, anchor="rm")
        d.text((645, y), gain, font=font(SANS, 17), fill=INK, anchor="lm")
        y += 50
    d.line([44, 386, W - 44, 386], fill=(210, 210, 210), width=2)
    d.text((44, 412), "Selection disclosure, UQ & honest limits (auto-read from committed raw logs):", font=font(BOLD, 19), fill=INK, anchor="lm")
    bullets(d, 450, [
        ("Headline disclosure: 4-flip-averaged weighted ensemble (2/3 flip-trained A1 + 1/3 no-flip A0) with damped observed-row bias correction;", GREEN),
        ("  flip-trained weights, 4-flip averaging and the ensemble were chosen on these same 4 development sequences", GREEN),
        ("  under pre-registered keep bars.", GREEN),
        (f"B25 frame-pooled CI vs pvs_shipped spans 0 ({b25p['pt_pool']:+.3f} [{b25p['lo_pool']:+.3f}, {b25p['hi_pool']:+.3f}]); Hop-25 PVS cov90 0.886 misses >=0.89 bar.", RED),
        ("0 budget overshoots, 0 fixed-hop crashes, 0.0 measured-pixel change. Adaptive-retract incurs 2.3–28.7 crashes/frame.", MUTED),
    ], size=17, step=38)
    return im


def k3_card() -> Image.Image:
    pc = json.loads((SPIKE / "fairness_k3_pconv" / "k3_pconv_results.json").read_text())["aggregates"]
    druq = json.loads((SPIKE / "k3_drunet_uq" / "k3_drunet_uq_results.json").read_text())["aggregates"]["pooled"]
    k3_10 = json.loads((SPIKE / "pvs_hw" / "results" / "k3_10recipes_summary.json").read_text())["regimes"]["ungated"]
    pp = pc["point"]["pooled"]
    gap = pc["point"]["pairs"]["pconv_k3_vs_drunet_ft"]["psnr_missing"]
    bih10 = k3_10["biharmonic"]["pooled"]["PSNR"]
    dru10 = k3_10["drunet_ft"]["pooled"]["PSNR"]
    pc10 = k3_10["pconv_k3"]["pooled"]["PSNR"]
    kal10 = k3_10["kalman_rts"]["pooled"]["PSNR"]
    im, d = base("Result 2 · Equal-Footing K=3 Fillers (10-Recipe & 5-Row)", "spikes/1.2-epfl-inpainting/README.md §2")
    d.text((44, 104), "590 images × 10 official scar.py recipes (5,900 cases, unclipped clip_to_obs=False, tta=False) + 5 row-skipping masks (2,950 cases)",
           font=font(SANS, 17), fill=MUTED, anchor="lm")
    cols = [(560, "5-Row Missing PSNR"), (820, "10-Recipe Ungated"), (1090, "5-Row CRPS (% range)")]
    for x, label in cols:
        d.text((x, 152), label, font=font(BOLD, 19), fill=MUTED, anchor="mm")
    for x, note in ((560, "2,950 cases (row-skip)"), (820, "5,900 official CLI cases"), (1090, "lower is better")):
        d.text((x, 178), note, font=font(SANS, 15), fill=MUTED, anchor="mm")
    rows = [
        ("Biharmonic (starter)", "zero-training 2D PDE", BLUE,
         ("36.706 dB", False), (f"{bih10:.3f} dB", True), ("0.387", False)),
        ("DRUNet fine-tuned", "pretrained + 900s/fold", ORANGE,
         (f"{pp['drunet_ft']['psnr_missing_mean']:.3f} dB", False), (f"{dru10:.3f} dB", False),
         (f"{100*druq['dru_mix']['crps_mean']:.3f}", True)),
        ("PConv K=3 (custom variant)", "Kalman-prior, scratch", GREEN,
         (f"{pp['pconv_k3']['psnr_missing_mean']:.3f} dB", True), (f"{pc10:.3f} dB", False),
         (f"{100*pc['uq']['pooled']['pc_sig']['crps_mean']:.3f}", False)),
    ]
    y = 228
    for name, sub, col, *vals in rows:
        d.rectangle([44, y - 24, 54, y + 24], fill=col)
        d.text((72, y - 10), name, font=font(BOLD, 22), fill=INK, anchor="lm")
        d.text((72, y + 16), sub, font=font(SANS, 16), fill=MUTED, anchor="lm")
        for (x, _), (v, win) in zip(cols, vals):
            d.text((x, y), v, font=font(BOLD if win else SANS, 24 if win else 21), fill=col if win else INK, anchor="mm")
        y += 76
    d.line([44, 434, W - 44, 434], fill=(210, 210, 210), width=2)
    a1_10 = _read_gz(SPIKE / "side_102_aug" / "aug_flips" / "aug_flips_per_case_10recipe.csv.gz")
    a1_pl = [r for r in _read_gz(SPIKE / "side_102_aug" / "aug_flips" / "aug_flips_paperlike_per_case.csv.gz") if r["filler"] == "ayar2025_pcnn_paper_flips"]
    a1_10_psnr = sum(float(r["PSNR"]) for r in a1_10) / len(a1_10)
    a1_pl_full = sum(float(r["full_PSNR"]) for r in a1_pl) / len(a1_pl)
    bullets(d, 466, [
        (f"10-recipe ungated (8 rows): Biharmonic {bih10:.3f} > Ayar(b) 34.830 > DRUNet {dru10:.3f} > Kalman {kal10:.3f} > PConv {pc10:.3f} > A1 {a1_10_psnr:.3f} > A0 24.456.", BLUE),
        (f"Paper-like rows (590 imgs): Ayar(a1 flips) {a1_pl_full:.3f} dB ties A0 43.919 dB (+0.103 [-0.030, +0.217]); both beat Biharmonic 42.624 dB.", GREEN),
        (f"5 row-skipping masks: PConv K=3 {gap['mean_diff']:+.3f} dB over DRUNet (95% CI {gap['ci95_sequence_cluster'][0]:+.3f} to {gap['ci95_sequence_cluster'][1]:+.3f}); CRPS ties.", MUTED),
        ("10-recipe K=3 runs clip_to_obs=False, tta=False for PConv K=3 (bounded only to sensor dtype [0, 65535]/[0, 255]).", MUTED),
    ], size=15, step=38)
    return im


def private_markers() -> list[str]:
    marks = ["/" + "Users/", "/" + "private/", "/var/" + "folders", "/" + "home/", "@", str(Path.home()), getpass.getuser()]
    host = socket.gethostname()
    marks += [host, host.split(".")[0]]
    return [m for m in marks if m]


def run_replay() -> tuple[str, int]:
    proc = subprocess.run(["env", "-i", "PATH=/usr/bin:/bin", "/usr/bin/python3", REPLAY_REL],
                          cwd=REPO, capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).rstrip("\n")
    if proc.returncode != 0:
        sys.exit(f"replay exited {proc.returncode}:\n{out}")
    hits = [m for m in private_markers() if m in out]
    if hits:
        sys.exit(f"replay output contains private markers {hits}; refusing to draw it")
    return out, proc.returncode


def replay_slide(out: str, code: int) -> Image.Image:
    im = Image.new("RGB", (W, H), (18, 20, 24))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 44], fill=(44, 48, 56))
    for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        d.ellipse([20 + 26 * i, 14, 36 + 26 * i, 30], fill=c)
    d.text((W // 2, 22), "Live stripped-environment replay · Python standard library only · repo root",
           font=font(SANS, 18), fill=(200, 205, 215), anchor="mm")
    mono = font(MONO, 17)
    wrap = 112
    lines = [("$ env -i PATH=/usr/bin:/bin /usr/bin/python3 \\", (120, 200, 255)),
             (f"    {REPLAY_REL}", (120, 200, 255))]
    for raw in out.splitlines():
        for i, part in enumerate(textwrap.wrap(raw, wrap) or [""]):
            colour = (110, 220, 130) if raw.startswith("REPLAY OK") else (225, 228, 232)
            lines.append(((part if i == 0 else "    " + part), colour))
    lines += [("$ echo $?", (120, 200, 255)), (str(code), (110, 220, 130))]
    y = 76
    for text, colour in lines[:17]:
        d.text((32, y), text, font=mono, fill=colour)
        y += 28
    d.text((32, H - 92), "Verifies SHA-256 hashes, C1–C6 & K10 compliance, raw .csv.gz LOSO/Tier-B/K=3 traces,",
           font=font(SANS, 19), fill=(170, 175, 185))
    d.text((32, H - 62), "and asserts every judge-facing README/SUMMARY/SCRIPT number against raw logs (exit 1 on mismatch).",
           font=font(SANS, 19), fill=(170, 175, 185))
    return im


def closing_slide() -> Image.Image:
    im = Image.new("RGB", (W, H), HEAD_BG)
    d = ImageDraw.Draw(im)
    d.text((W // 2, 200), "Hardware-Faithful SICM Scanning & Honest Benchmarking", font=font(BOLD, 34), fill="white", anchor="mm")
    hn = _headline_nums()
    d.text((W // 2, 275), f"Line-skipping headline: Routed PVS+Ayar ensemble reaches {hn[0]:.3f} / {hn[2]:.3f} dB ({hn[0] - hn[1]:+.3f} / {hn[2] - hn[3]:+.3f} vs no-flip A0).",
           font=font(SANS, 20), fill=(210, 225, 240), anchor="mm")
    d.text((W // 2, 315), "Hopping limit: SLADS-style heuristic ERD leads PSNR (+4.37 / +1.32 dB over PVS); Hop-25 PVS cov90 0.886 < 0.89.",
           font=font(SANS, 20), fill=(210, 225, 240), anchor="mm")
    d.text((W // 2, 355), "10-recipe static K=3 (8 rows): starter Biharmonic wins overall (35.384 dB); Ayar(a1) flips ties A0 on paper-like rows.",
           font=font(SANS, 20), fill=(210, 225, 240), anchor="mm")
    d.text((W // 2, 445), "Reproduce: ten pure-stdlib replays (<30 s total) + live CPU spot-checks (README.md).",
           font=font(SANS, 21), fill=(170, 190, 210), anchor="mm")
    d.text((W // 2, 492), "spikes/1.2-epfl-inpainting/  ·  development", font=font(MONO, 20), fill=(250, 204, 21), anchor="mm")
    return im


def build_slides() -> list[tuple[Image.Image, float]]:
    hero = load_rgb(HERO)
    masks = load_rgb(MASKS)
    hw, hh = hero.size
    hero_src = "spikes/1.2-epfl-inpainting/submission_pack/figures/hero_102_summary.png"
    mask_src = "spikes/1.2-epfl-inpainting/predict_to_omit/figures/predict_to_omit_masks_unmodified.png"
    out, code = run_replay()
    # Proportional crops of V2 2x3 hero figure (top row a-c, bottom row d-f)
    top_row = hero.crop((0, int(hh * 0.10), hw, int(hh * 0.54)))
    bot_row = hero.crop((0, int(hh * 0.52), hw, hh))
    hn = _headline_nums()
    return [
        (title_slide(), 6),
        (figure_slide("Summary Figure (Missing-Pixel PSNR · Routed Ensemble Headline & A0 Beside)", hero,
                      "Top: Routed PVS+Ayar ensemble headline & no-flip A0 beside, paired CIs, hopping loss. Bottom: UQ, stress & 8-row K=3.", hero_src), 7),
        (figure_slide("Panels (a)–(c): Routed Ensemble Headline, Paired CIs & Hopping Limit", top_row,
                      f"B50: {hn[0]:.3f} dB ({hn[0] - hn[1]:+.3f} vs A0, {hn[0] - hn[4]:+.3f} vs PVS). B25: {hn[2]:.3f} dB (pooled CI spans 0). Hopping: SLADS-style leads.", hero_src), 10),
        (figure_slide("Panels (d)–(f): 3-Group UQ, Tier B Stress & 8-Row K=3 (10 Recipes)", bot_row,
                      "Hop-25 PVS cov90 0.886 misses 0.89 bar; starter Biharmonic wins all-10-recipe K=3 across all 8 rows (incl. Ayar A1 flips).", hero_src), 10),
        (figure_slide("Appendix Mask (Disclosed: Rank 2/45 Frame, 25% Budget)", masks,
                      "Illustrative top-performing frame (rank 2/45, fixed-pixel whole-image appendix — NOT primary missing-pixel benchmark).", mask_src), 7),
        (planner_card(), 10),
        (k3_card(), 10),
        (replay_slide(out, code), 10),
        (closing_slide(), 5),
    ]


def encode(slides: list[tuple[Image.Image, float]], tmp: Path) -> None:
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y"]
    for i, (im, dur) in enumerate(slides):
        p = tmp / f"s{i:02d}.png"
        im.save(p, optimize=False)
        cmd += ["-loop", "1", "-framerate", str(FPS), "-t", str(dur), "-i", str(p)]
    graph = "".join(f"[{i}:v]" for i in range(len(slides))) + f"concat=n={len(slides)}:v=1:a=0,format=yuv420p[v]"
    cmd += ["-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-tune", "stillimage", "-profile:v", "high", "-pix_fmt", "yuv420p", "-r", str(FPS), "-threads", "1",
            "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact", "-movflags", "+faststart",
            str(OUT)]
    subprocess.run(cmd, check=True)


def main() -> None:
    slides = build_slides()
    total = sum(d for _, d in slides)
    if not 60 <= total <= 90:
        sys.exit(f"planned duration {total} s is outside 60-90 s")
    tmp = Path(tempfile.mkdtemp(prefix="demo_capture_"))
    try:
        encode(slides, tmp)
    finally:
        shutil.rmtree(tmp)
    size = OUT.stat().st_size
    if size > MAX_BYTES:
        sys.exit(f"{OUT.name} is {size} bytes, over the {MAX_BYTES} byte limit")
    print(f"wrote {OUT.relative_to(REPO)}: {len(slides)} slides, {total} s planned, {size} bytes")


if __name__ == "__main__":
    main()
