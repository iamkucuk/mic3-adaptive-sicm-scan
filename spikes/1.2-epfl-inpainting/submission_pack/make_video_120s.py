#!/usr/bin/env python3
"""Render the 120 s silent 1920x1080 judge video for Challenge 1.2, timed to the recorded voice track.

Shows real outputs, not only text: the recorded live-cell SICM sequence (seq_2020_06_04 in
artifacts/replay_adaptive_pack.npz), the measured and skipped rows of evenly spaced scanning
(Ayar et al., 2025) and of this method's planner, the gap-width routing of a 25% scan, the filled
images and error maps of the median-gain frame (the same frame, planner and checkpoints as Figure 2;
reconstructions are checked against the raw per-frame logs, tol 5e-4 dB), and the per-frame rows the
planner chose. All on-screen text is read from VIDEO_ONSCREEN_120S.txt; replay_pvs_hw.py asserts
every number in it. Segment 5 shows the result of the 10 replay commands, which the caller runs on
the exported repository and passes in --replay-log.

Each visual appears when the voice starts the sentence it illustrates (CUES below). Every stretch of
the video changes visibly at least every 3 s (frame playback, row sweeps, reveals).

Usage (needs numpy, matplotlib, pillow, torch and ffmpeg):
  python3 spikes/1.2-epfl-inpainting/submission_pack/make_video_120s.py --replay-log <log> --out <out.mp4>
  add --preview 3,30,60 to write PNG frames at those seconds instead of the MP4.
  add --durations 24,31,34,30,22 to fit recorded voice clips: each segment's timeline (cues, playback,
  reveals) is stretched or shrunk to its duration; the total must be at most MAX_TOTAL s.
The replay log holds one block per command: a line "### <command>", the command's stdout, then "rc=<code>".
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

PACK = Path(__file__).resolve().parent
sys.path.insert(0, str(PACK / "figures"))
import make_judge_figures as mjf  # noqa: E402  (adds the method directories to sys.path)

import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

W, H, FPS = 1920, 1080, 30
SEGMENTS = [("s1", 0, 22), ("s2", 22, 46), ("s3", 46, 76), ("s4", 76, 100), ("s5", 100, 120)]  # default windows
MAX_TOTAL = 135.0  # longest allowed video (s) when --durations fits the recorded voice clips
# Sentence start times (s) of the voice track: each segment window split by spoken-word share
# (record script, 17 Dec 2026; windows 22/24/30/24/20 s).
CUES = {
    "s1": (0.0, 7.6, 14.4),
    "s2": (22.0, 28.6, 37.3, 44.3),
    "s3": (46.0, 53.5, 61.8, 68.9),
    "s4": (76.0, 84.0, 91.2, 95.4),
    "s5": (100.0, 107.4, 112.6),
}
END_CARD = 118.0
INK, MUTED, BLUE, ORANGE, GREEN = (31, 41, 51), (75, 85, 99), (0, 114, 178), (213, 94, 0), (0, 158, 115)
LIGHT = (220, 226, 232)
SKIP_GRAY = np.array([0.86, 0.89, 0.92])
NARROW_RGB, WIDE_RGB = np.array([0.0, 114 / 255, 178 / 255]), np.array([86 / 255, 180 / 255, 233 / 255])
SANS = fm.findfont("DejaVu Sans")
SANS_B = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))
MONO = fm.findfont("DejaVu Sans Mono")
MIN_FONT = 26
PLAY_FPS = 16 / 7.0  # recorded frames shown per second in every playback panel
ERR_SCALE_KEY = "s3_scale_hi"  # error-map colours run from 0 to this on-screen value (% of height range)
SCRIPT_KEYS = ("replay_pvs_hw", "replay_routed_next6", "replay_routed_next", "replay_routed_a1", "replay_pvs_vs_ayar",
               "replay_ayar_faithful", "replay_k3", "replay_k3_drunet_uq", "replay_fairness_k3_pconv", "replay_fairness_drift")


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if size < MIN_FONT:
        raise ValueError(f"font size {size} < {MIN_FONT} px (unreadable at 1080p)")
    return ImageFont.truetype(MONO if mono else (SANS_B if bold else SANS), size)


def load_text() -> dict[str, str]:
    out = {}
    for ln in (PACK / "VIDEO_ONSCREEN_120S.txt").read_text(encoding="utf-8").splitlines():
        if ln and not ln.startswith("#"):
            k, v = ln.split("|", 1)
            out[k] = v
    return out


def text(d: ImageDraw.ImageDraw, xy, s: str, f, fill=INK, max_w: int = W - 120, anchor: str = "la") -> None:
    w = d.textlength(s, font=f)
    if w > max_w:
        raise ValueError(f"text {s!r} is {w:.0f} px wide, limit {max_w} px")
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def to_rgb(img01: np.ndarray, cmap: str) -> np.ndarray:
    return plt.get_cmap(cmap)(np.clip(img01, 0.0, 1.0))[:, :, :3]


def pil(rgb: np.ndarray, scale: float) -> Image.Image:
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    return im.resize((int(im.width * scale), int(im.height * scale)), Image.NEAREST)


def ramp(t: float, t0: float, dur: float) -> float:
    return float(np.clip((t - t0) / dur, 0.0, 1.0))


def compute_real_outputs() -> dict:
    """Median-gain frame of seq_2020_06_04 at 50% time: same selection and checks as Figure 2."""
    import json
    import torch

    seq = "seq_2020_06_04"
    arm = "pvs_rows__ayar_paper_a1a0w_flip4_obsres_routed_bih"
    n6 = mjf.read_gz(mjf.SPIKE / "side_102_pvs_vs_ayar" / "routed_next6" / "results" / "routed_next6_primary_per_frame.csv.gz")
    pri = mjf.read_gz(mjf.SPIKE / "side_102_pvs_vs_ayar" / "results" / "primary_per_frame.csv.gz")
    h50 = {int(r["frame_index"]): r for r in n6 if r["budget_tag"] == "B50" and r["arm"] == arm and r["sequence"] == seq}
    u50 = {int(r["frame_index"]): r for r in pri if r["budget_tag"] == "B50" and r["arm"] == "uniform__ayar_paper" and r["sequence"] == seq}
    ranked = sorted((float(h50[t]["PSNR"]) - float(u50[t]["PSNR"]), t) for t in range(1, 16))
    gain, t9 = ranked[len(ranked) // 2]
    if t9 != 9:
        raise ValueError(f"median-gain frame is t={t9}, expected 9")
    raw = np.load(mjf.SPIKE / "artifacts" / "replay_adaptive_pack.npz")[seq]
    if raw.dtype != np.uint16 or raw.shape != (16, 200, 300):
        raise ValueError(f"unexpected pack array {raw.dtype} {raw.shape}")
    dmax = 65535.0
    frames = [raw[i].astype(np.float64) for i in range(16)]
    hh, ww = frames[0].shape
    loso = json.loads((mjf.SPIKE / "pvs_hw" / "results" / "pvs_loso_summary.json").read_text())["loso_selection"]
    sel = loso["raster_B50"]["per_heldout_seq"][seq]
    prof = mjf.rpl.make_profile("raster", 0.50)
    T = 0.50 * mjf.hg.dense_time(prof, (hh, ww))
    cfg = mjf.pvs.PVSConfig(kappa=float(sel["kappa"]), tau=float(sel["tau"]))
    pvs_res = list(mjf.pvs.run_sequence(frames, "raster", "pvs", prof, T, cfg=cfg, seed=2026, lam_offline=sel["lam_prior"]))
    uni_res = list(mjf.pvs.run_sequence(frames, "raster", "uniform", prof, T, cfg=cfg, seed=2026, lam_offline=sel["lam_prior"]))
    # 25% scan of the same frame, only to show the gap-width split (wide bands occur at 25%, not at 50%).
    sel25 = loso["raster_B25"]["per_heldout_seq"][seq]
    prof25 = mjf.rpl.make_profile("raster", 0.25)
    T25 = 0.25 * mjf.hg.dense_time(prof25, (hh, ww))
    cfg25 = mjf.pvs.PVSConfig(kappa=float(sel25["kappa"]), tau=float(sel25["tau"]))
    pvs25 = list(mjf.pvs.run_sequence(frames, "raster", "pvs", prof25, T25, cfg=cfg25, seed=2026, lam_offline=sel25["lam_prior"]))
    mw25, mn25, _, _ = mjf.routed.split_row_runs(pvs25[t9].record.mask, mjf.routed.MAX_RUN)
    if not mw25.any() or not mn25.any():
        raise ValueError(f"25% mask of frame {t9} lacks narrow ({int(mn25.sum())}) or wide ({int(mw25.sum())}) gaps")
    dev = torch.device("cpu")
    a0 = mjf.load_model("paper", 0, mjf.SPIKE / "side_102_pvs_vs_ayar" / "a0", dev)
    a1 = mjf.load_model("paper", 0, mjf.SPIKE / "side_102_pvs_vs_ayar" / "a1", dev)
    gt = frames[t9]
    m_o, m_h = pvs_res[t9].record.mask, uni_res[t9].record.mask
    rec_o = mjf.routed_reconstruct_a1a0w_flip4_obsres(a1, a0, gt, m_o, dmax, dev)["recon"]
    ph, _ = mjf.ayar_reconstruct(a0, np.where(m_h, 0.0, gt), m_h, dmax, dev)
    ph, _ = mjf.clip_physical(ph, m_h, dmax)
    rec_h = np.where(m_h, ph, gt)
    for rec, m, log in ((rec_o, m_o, h50[t9]), (rec_h, m_h, u50[t9])):
        met = mjf.compute_metrics(gt, rec, m)
        for col in ("PSNR", "full_PSNR"):
            if abs(met[col] - float(log[col])) >= 5e-4:
                raise ValueError(f"{col} {met[col]} differs from raw log {log[col]}")
        if float(np.max(np.abs(rec[~m] - gt[~m]))) != 0.0:
            raise ValueError("measured pixels changed")
    router = np.full((hh, ww, 3), 0.96)
    router[mn25] = NARROW_RGB
    router[mw25] = WIDE_RGB
    return {
        "frames": [f / dmax for f in frames], "gt": gt / dmax, "m_o": m_o, "m_h": m_h,
        "rec_o": rec_o / dmax, "rec_h": rec_h / dmax,
        "err_o": np.abs(rec_o - gt) / dmax, "err_h": np.abs(rec_h - gt) / dmax,
        "masks_o": [r.record.mask for r in pvs_res[1:]], "mask_u": uni_res[1].record.mask, "router": router,
        "log": {"ours_m": float(h50[t9]["PSNR"]), "ours_f": float(h50[t9]["full_PSNR"]),
                "host_m": float(u50[t9]["PSNR"]), "host_f": float(u50[t9]["full_PSNR"]), "gain": gain},
    }


def parse_replay_log(path: Path) -> list[tuple[str, int, str]]:
    blocks, cur = [], None
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("### "):
            cur = [ln[4:], None, []]
            blocks.append(cur)
        elif cur is not None and re.fullmatch(r"rc=-?\d+", ln):
            cur[1] = int(ln[3:])
        elif cur is not None and ln.strip():
            cur[2].append(ln.strip())
    out = []
    for cmd, rc, lines in blocks:
        if rc is None or not lines:
            raise ValueError(f"replay log block for {cmd!r} has no rc or no stdout")
        if rc != 0:
            raise ValueError(f"replay {cmd!r} exited {rc}")
        if not re.search(r"\b(OK|PASS)\b", lines[-1].replace("_", " ")):
            raise ValueError(f"replay {cmd!r} last line has no OK/PASS: {lines[-1]!r}")
        out.append((cmd, rc, lines[-1]))
    if len(out) != 10:
        raise ValueError(f"expected 10 replay blocks, got {len(out)}")
    return out


def script_key(cmd: str) -> str:
    script = [p for p in cmd.split() if p.endswith(".py")]
    if len(script) != 1:
        raise ValueError(f"replay command {cmd!r} names {len(script)} .py scripts")
    key = script[0].rsplit("/", 1)[-1][:-3]
    if key not in SCRIPT_KEYS:
        raise ValueError(f"no plain description for replay script {key!r}")
    return key


class Renderer:
    def __init__(self, tx: dict, real: dict, replays: list):
        self.tx, self.r, self.replays = tx, real, replays
        lg = real["log"]
        # Fail loud if the on-screen frame scores differ from the raw-log values they claim to show.
        for key, s in (("s3_uni_score", f"{lg['host_m']:.2f} dB missing-pixel / {lg['host_f']:.2f} dB"),
                       ("s3_ada_score", f"{lg['ours_m']:.2f} dB missing-pixel / {lg['ours_f']:.2f} dB"),
                       ("s3_gain", f"+{lg['gain']:.2f} dB")):
            if not tx[key].startswith(s):
                raise ValueError(f"{key} text {tx[key]!r} does not start with raw-log value {s!r}")
        self.err_max = float(tx[ERR_SCALE_KEY]) / 100.0
        if float(tx["s3_scale_lo"]) != 0.0 or not 0.0 < self.err_max < 1.0:
            raise ValueError("error-map scale must run from 0 to a value below 100%")
        self.descs = [tx["s5_d_" + script_key(cmd)] for cmd, _rc, _last in replays]
        if len(set(self.descs)) != 10:
            raise ValueError("replay descriptions are not 10 distinct scripts")
        self.f_title, self.f_body, self.f_small = font(52, True), font(36), font(30)
        self.f_big, self.f_card = font(44, True), font(30, True)

    # ---- drawing helpers ----
    def canvas(self, title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        text(d, (60, 40), title, self.f_title)
        d.line([(60, 112), (W - 60, 112)], fill=LIGHT, width=3)
        return im, d

    def play_idx(self, t: float, first: int = 0) -> int:
        """Recorded frame index for playback at PLAY_FPS, looping over frames first..15."""
        n = 16 - first
        return first + int(t * PLAY_FPS) % n

    def masked(self, img: np.ndarray, mask: np.ndarray, rows_shown: int = 200) -> np.ndarray:
        rgb = to_rgb(img, "inferno")
        hidden = mask.copy()
        hidden[rows_shown:, :] = True
        rgb[hidden] = SKIP_GRAY
        return rgb

    def blue_rows(self, idx: int) -> np.ndarray:
        """Frame idx (1..15) with the rows the planner scanned tinted blue."""
        frame = self.r["frames"][idx]
        rgb = to_rgb(frame, "inferno") * 0.35 + 0.65
        scanned = ~self.r["masks_o"][idx - 1]
        rgb[scanned] = 0.45 * to_rgb(frame, "inferno")[scanned] + 0.55 * NARROW_RGB
        return rgb

    def bar(self, d, x, y, w_full, frac, color, h=34, target=None):
        d.rectangle([x, y, x + w_full, y + h], fill=(240, 243, 246))
        if frac > 0:
            d.rectangle([x, y, x + int(w_full * frac), y + h], fill=color)
        if target is not None:
            xt = x + int(w_full * target)
            d.line([(xt, y - 10), (xt, y + h + 10)], fill=INK, width=4)

    def card(self, d, box, title, active, color, f=None):
        x0, y0, x1, y1 = box
        d.rounded_rectangle(box, radius=14, outline=GREEN if active else color, width=8 if active else 4,
                            fill=(236, 248, 243) if active else "white")
        text(d, ((x0 + x1) // 2, y0 + 14), title, f or self.f_card, color, max_w=x1 - x0 - 24, anchor="ma")

    def arrow(self, d, x0, x1, y, color=INK):
        d.line([(x0, y), (x1 - 16, y)], fill=color, width=5)
        d.polygon([(x1, y), (x1 - 18, y - 11), (x1 - 18, y + 11)], fill=color)

    # ---- segments ----
    def s1(self, t: float) -> Image.Image:
        c = CUES["s1"]
        im, d = self.canvas(self.tx["s1_title"])
        text(d, (60, 135), self.tx["s1_sub"], self.f_small, MUTED)
        sc = 2.6
        idx = self.play_idx(t)
        text(d, (90, 200), self.tx["s1_gt"], self.f_small)
        im.paste(pil(to_rgb(self.r["frames"][idx], "inferno"), sc), (90, 250))
        if t >= c[1]:
            if t < c[2]:
                rows = int(ramp(t, c[1], 5.0) * 200)
                im.paste(pil(self.masked(self.r["frames"][idx], self.r["mask_u"], rows), sc), (1050, 250))
                text(d, (1050, 200), self.tx["s1_uni"], self.f_small, ORANGE, max_w=W - 1110)
                text(d, (W // 2, 930), self.tx["s1_glass"], self.f_body, INK, anchor="ma")
            else:
                j = self.play_idx(t, first=1)
                im.paste(pil(self.masked(self.r["frames"][j], self.r["masks_o"][j - 1]), sc), (1050, 250))
                text(d, (1050, 200), self.tx["s1_ada"], self.f_small, BLUE, max_w=W - 1110)
                text(d, (W // 2, 930), self.tx["s1_adapt"], self.f_body, BLUE, anchor="ma")
            text(d, (1050, 790), self.tx["s1_legend"], self.f_small, MUTED, max_w=W - 1110)
            text(d, (1050, 835), self.tx["s1_budget"], self.f_small, MUTED, max_w=W - 1110)
        return im

    def s2(self, t: float) -> Image.Image:
        c = [x - 22.0 for x in CUES["s2"]]
        im, d = self.canvas(self.tx["s2_title"])
        k = sum(t >= x for x in c) - 1  # index of the sentence being spoken
        idx = self.play_idx(t, first=1)
        # Lane 1: Ayar et al. (2025): fixed mask -> one network -> no error map.
        text(d, (60, 128), self.tx["s2_lane_ayar"], self.f_card, ORANGE)
        y0, y1 = 170, 400
        b1, b2, b3 = (60, y0, 460, y1), (560, y0 + 40, 1080, y1 - 40), (1180, y0 + 40, 1580, y1 - 40)
        self.card(d, b1, self.tx["s2_a_mask"], k == 0, ORANGE)
        sweep_u = int(ramp(t % 3.0, 0.0, 2.4) * 200) if k == 0 else 200  # fixed rows measured top to bottom, every 3 s
        im.paste(pil(self.masked(self.r["frames"][idx], self.r["mask_u"], sweep_u), 0.8), (140, y0 + 56))
        self.card(d, b2, "", k == 0, ORANGE)
        text(d, (820, (y0 + y1) // 2), self.tx["s2_a_net"], self.f_card, ORANGE, max_w=496, anchor="mm")
        d.rounded_rectangle(b3, radius=14, outline=ORANGE, width=3)
        text(d, (1380, (y0 + y1) // 2), self.tx["s2_a_noerr"], self.f_small, MUTED, max_w=376, anchor="mm")
        self.arrow(d, 470, 550, (y0 + y1) // 2, ORANGE)
        self.arrow(d, 1090, 1170, (y0 + y1) // 2, ORANGE)
        # Lane 2: this method, built up sentence by sentence.
        if k >= 1:
            text(d, (60, 425), self.tx["s2_lane_this"], self.f_card, BLUE)
            ty0, ty1, sc = 465, 795, 1.2
            boxes = [(60 + i * 460, ty0, 460 + i * 460, ty1) for i in range(4)]
            titles = ("s2_t_prior", "s2_t_rows", "s2_t_router", "s2_t_out")
            shown = 2 if k == 1 else (3 if k == 2 else 4)
            for i in range(shown):
                active = (k == 1 and i in (0, 1)) or (k == 2 and i == 2) or (k == 3 and i == 3)
                self.card(d, boxes[i], self.tx[titles[i]], active, BLUE)
                if i < shown - 1:
                    self.arrow(d, boxes[i][2] + 6, boxes[i + 1][0] - 6, (ty0 + ty1) // 2 + 20, BLUE)
            px, py = 80, ty0 + 66
            im.paste(pil(to_rgb(self.r["frames"][idx - 1], "inferno"), sc), (px, py))
            rows = int(ramp(t % 3.0, 0.0, 2.4) * 200)  # rows are picked top to bottom, repeated every 3 s
            im.paste(pil(self.masked(self.r["frames"][idx], self.r["masks_o"][idx - 1], rows), sc), (px + 460, py))
            if shown >= 3:
                sweep = self.r["router"].copy()
                sweep[int(ramp((t - c[2]) % 3.0, 0.0, 2.4) * 200):, :] = 0.96
                im.paste(pil(sweep, sc), (px + 920, py))
                text(d, (60, 815), self.tx["s2_leg_narrow"], self.f_small, BLUE)
                text(d, (60, 855), self.tx["s2_leg_wide"], self.f_small, (40, 140, 200))
            if shown >= 4:
                a = ramp(t, c[3], 1.0)
                rgb = a * to_rgb(self.r["rec_o"], "inferno") + (1 - a) * self.masked(self.r["gt"], self.r["m_o"])
                im.paste(pil(rgb, sc), (px + 1380, py))
        text(d, (60, 930), self.tx[f"s2_cap{max(k, 0)}"], self.f_body)
        return im

    def s3(self, t: float) -> Image.Image:
        c = [x - 46.0 for x in CUES["s3"]]
        if t >= c[1]:
            return self.s3b(t, c)
        im, d = self.canvas(self.tx["s3_title"])
        sc, xs = 1.5, (60, 540, 1020)
        for x, key in zip(xs, ("s3_col_in", "s3_col_out", "s3_col_err")):
            text(d, (x + 225, 128), self.tx[key], self.f_body, anchor="ma")
        rows_o = int(ramp(t, 0.0, 3.0) * 200)
        a_out, a_err = ramp(t, 2.5, 2.0), ramp(t, 4.0, 2.0)
        blank = np.ones((200, 300, 3))
        for i, (lab, col, m, rec, err, score) in enumerate((
                (self.tx["s3_uni"], ORANGE, self.r["m_h"], self.r["rec_h"], self.r["err_h"], self.tx["s3_uni_score"]),
                (self.tx["s3_ada"], BLUE, self.r["m_o"], self.r["rec_o"], self.r["err_o"], self.tx["s3_ada_score"]))):
            y = 225 + i * 400
            text(d, (60, y - 50), lab, self.f_small if i == 0 else self.f_card, col, max_w=1400)
            im.paste(pil(self.masked(self.r["gt"], m, 200 if i == 0 else rows_o), sc), (xs[0], y))
            im.paste(pil(a_out * to_rgb(rec, "inferno") + (1 - a_out) * blank, sc), (xs[1], y))
            im.paste(pil(a_err * to_rgb(err / self.err_max, "magma") + (1 - a_err) * blank, sc), (xs[2], y))
            if t >= 5.5:
                text(d, (xs[0], y + 310), score, self.f_small, col, max_w=1400)
        if a_err > 0:  # colour scale of the error maps, with units
            bx, by0, by1 = 1510, 225, 925
            bar = np.linspace(1.0, 0.0, by1 - by0)[:, None] * np.ones((1, 40))
            im.paste(Image.fromarray((to_rgb(bar, "magma") * 255).astype(np.uint8)), (bx, by0))
            text(d, (bx + 52, by0), self.tx["s3_scale_hi"], self.f_small, max_w=200)
            text(d, (bx + 52, by1), self.tx["s3_scale_lo"], self.f_small, max_w=200, anchor="ld")
            for j, key in enumerate(("s3_scale_t1", "s3_scale_t2", "s3_scale_t3")):
                text(d, (bx + 52, 500 + j * 40), self.tx[key], font(26), MUTED, max_w=W - bx - 60)
        if t >= 1.0:
            text(d, (W // 2, 1010), self.tx["s3_gain"], self.f_big, BLUE, anchor="ma")
        return im

    def s3b(self, t: float, c: list) -> Image.Image:
        im, d = self.canvas(self.tx["s3b_title"])
        idx = self.play_idx(t, first=1)
        text(d, (60, 140), self.tx["s3b_rows"], self.f_small, MUTED, max_w=640)
        im.paste(pil(self.blue_rows(idx), 2.0), (60, 200))
        text(d, (60, 615), self.tx["s_blue"], self.f_small, BLUE, max_w=640)
        x, bw, dbw = 720, 1080, 300  # bar: 300 px per dB of gain
        if t >= c[1]:
            text(d, (x, 160), self.tx["s3b_b50"], self.f_big)
            text(d, (x, 230), self.tx["s3b_b50_val"], self.f_body, BLUE, max_w=bw)
            text(d, (x, 280), self.tx["s3b_b50_val2"], self.f_small, MUTED, max_w=bw)
        if t >= c[2]:
            g = float(self.tx["s3b_b50_gain"].split()[0])
            text(d, (x, 350), self.tx["s3b_b50_gain"], self.f_small, max_w=bw)
            text(d, (x, 392), self.tx["s3b_b50_gain2"], self.f_small, MUTED, max_w=bw)
            self.bar(d, x, 445, bw, ramp(t, c[2], 1.5) * g * dbw / bw, BLUE)
        if t >= c[3]:
            g = float(self.tx["s3b_b25_gain"].split()[0])
            text(d, (x, 560), self.tx["s3b_b25"], self.f_big)
            text(d, (x, 630), self.tx["s3b_b25_val"], self.f_body, BLUE, max_w=bw)
            text(d, (x, 680), self.tx["s3b_b25_val2"], self.f_small, MUTED, max_w=bw)
            text(d, (x, 750), self.tx["s3b_b25_gain"], self.f_small, max_w=bw)
            self.bar(d, x, 805, bw, ramp(t, c[3], 1.5) * g * dbw / bw, BLUE)
            text(d, (x, 860), self.tx["s3b_b25_gain2"], self.f_small, MUTED, max_w=bw)
        return im

    def s4(self, t: float) -> Image.Image:
        c = [x - 76.0 for x in CUES["s4"]]
        im, d = self.canvas(self.tx["s4_title"])
        idx = self.play_idx(t, first=1)
        text(d, (60, 140), self.tx["s4_rows"], self.f_small, MUTED, max_w=700)
        im.paste(pil(self.blue_rows(idx), 2.2), (60, 200))
        text(d, (60, 655), self.tx["s_blue"], self.f_small, BLUE, max_w=700)
        x, bw = 780, 1000
        text(d, (x, 150), self.tx["s4_v2"], self.f_card)
        text(d, (x, 195), self.tx["s4_v2b"], font(26), BLUE, max_w=W - x - 40)
        if t >= c[1]:
            text(d, (x, 290), self.tx["s4_v3"], self.f_card)
            text(d, (x, 345), self.tx["s4_cov_all"], self.f_small, max_w=bw)
            self.bar(d, x, 390, bw, ramp(t, c[1], 1.5) * float(self.tx["s4_cov_all"].split()[-1]), GREEN, target=0.90)
            text(d, (x + int(bw * 0.90), 440), self.tx["s4_cov_target"], font(26), INK, max_w=300, anchor="ma")
        if t >= c[2]:
            text(d, (x, 500), self.tx["s4_cov_edge"], self.f_small, max_w=bw)
            self.bar(d, x, 545, bw, ramp(t, c[2], 1.5) * float(self.tx["s4_cov_edge"].split()[-1]), GREEN, target=0.90)
        if t >= c[3]:
            text(d, (x, 650), self.tx["s4_v4"], self.f_card, max_w=bw)
            pct = float(re.search(r"(\d+\.\d+)%", self.tx["s4_v4"]).group(1)) / 100.0
            self.bar(d, x, 705, bw, ramp(t, c[3], 1.5) * pct, ORANGE)
        return im

    def s5(self, t: float) -> Image.Image:
        c = [x - 100.0 for x in CUES["s5"]]
        if t >= END_CARD - 100.0:
            im = Image.new("RGB", (W, H), "white")
            d = ImageDraw.Draw(im)
            text(d, (W // 2, 230), self.tx["s5_end_title"], font(64, True), anchor="ma")
            text(d, (W // 2, 360), self.tx["code_s5_cmd"], font(28, mono=True), anchor="ma")
            text(d, (W // 2, 520), self.tx["s5_end_repo_label"], self.f_body, MUTED, anchor="ma")
            text(d, (W // 2, 590), self.tx["code_s5_repo"], font(72, True), BLUE, anchor="ma")
            text(d, (W // 2, 860), self.tx["s5_end_note"], self.f_small, MUTED, anchor="ma")
            return im
        if t < c[2]:
            im, d = self.canvas(self.tx["s5_rtitle"])
            idx = self.play_idx(t, first=1)
            im.paste(pil(self.blue_rows(idx), 2.2), (60, 200))
            keys = ("s5_r1", "s5_r2") + (("s5_r3", "s5_r4") if t >= c[1] else ())
            for i, key in enumerate(keys):
                text(d, (780, 240 + i * 120), self.tx[key], self.f_body, BLUE if i else INK, max_w=W - 840)
            return im
        im, d = self.canvas(self.tx["s5_title"])
        text(d, (60, 135), self.tx["s5_sub"], self.f_small, MUTED)
        n = min(10, int((t - c[2]) / 0.4) + 1)
        for i in range(n):
            y = 205 + i * 80
            text(d, (80, y), self.descs[i], self.f_small, INK, max_w=1300)
            text(d, (1500, y), f"exit {self.replays[i][1]}", self.f_small, MUTED, max_w=180)
            text(d, (1700, y), self.tx["s5_pass"], self.f_card, GREEN, max_w=160)
        return im

    def frame(self, t: float, durations: list[float]) -> Image.Image:
        """Frame at video time t; segment i lasts durations[i] s and maps onto its default window."""
        start = 0.0
        for (key, a, b), dur in zip(SEGMENTS, durations):
            if start <= t < start + dur:
                return getattr(self, key)((t - start) * (b - a) / dur)
            start += dur
        raise ValueError(f"time {t} outside 0..{start} s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-log", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--preview", default="", help="comma-separated seconds: write PNG frames <out>_<s>.png instead")
    ap.add_argument("--durations", default=",".join(str(b - a) for _k, a, b in SEGMENTS),
                    help="five comma-separated segment durations in seconds (default: the script windows)")
    args = ap.parse_args()
    durations = [float(x) for x in args.durations.split(",")]
    if len(durations) != len(SEGMENTS) or min(durations) <= 0 or sum(durations) > MAX_TOTAL:
        raise ValueError(f"--durations {durations}: need {len(SEGMENTS)} positive values summing to <= {MAX_TOTAL} s")
    tx = load_text()
    replays = parse_replay_log(args.replay_log)
    real = compute_real_outputs()
    rd = Renderer(tx, real, replays)
    clip = [float(np.mean(e > rd.err_max)) * 100 for e in (real["err_h"], real["err_o"])]
    print(f"error maps: {clip[0]:.2f}% / {clip[1]:.2f}% of pixels above the {tx[ERR_SCALE_KEY]}% colour-scale top (uniform / adaptive)")
    if args.preview:
        for s in args.preview.split(","):
            p = args.out.with_name(f"{args.out.stem}_{float(s):06.1f}.png")
            rd.frame(float(s), durations).save(p)
            print(f"wrote {p}")
        return 0
    n = int(round(sum(durations) * FPS))
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-threads", "2", "-map_metadata", "-1", "-movflags", "+faststart", str(args.out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(rd.frame(i / FPS, durations).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    print(f"wrote {args.out}: {n} frames, {n / FPS:.1f} s, {W}x{H}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
