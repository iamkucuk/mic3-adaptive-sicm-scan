#!/usr/bin/env python3
"""
hw_generator.py - organizer-compliant, hardware-faithful scan generator for Challenge 1.2.

Superset of the organizer's starter kit (scar.py / evaluate.py, used unmodified and SHA-pinned):

  Tier A (headline numbers)
    organizer_cli_benchmark()  the official scar.py command line, called in-process (scar.main)
    simulate_raster()          raster AFM scan: whole lines, monotone slow axis, bounded stride,
                               age_max refresh, row 0 and last row traversed
    simulate_hopping()         hopping SICM scan: fixed retract height, XY travel cost,
                               Bresenham crash check
    to_organizer_case()        mask -> from_file round trip -> apply_scar -> write_image,
                               manifest row with the organizer's 12 columns + telemetry
    derive_norow0_manifest()   same cases, mask with row 0 set to "kept" (derived manifest)
    run_evaluate()             unmodified evaluate.py --manifest, fails loud on any skipped row

  Tier B (stress tests; measured values perturbed, outside the organizer file contract)
    make_measure()             creep, per-line offsets, edge-triggered scars / line drops,
                               non-rigid motion during the frame
    warp_field(), warp()       smooth random non-rigid displacement fields
    inject_events()            Gaussian bumps where the previous frame was flat
    bresenham(), path_max()    adaptive-hop crash check

The simulator owns the ground truth. A policy only ever receives values it has measured.

Mask convention (organizer): True = missing / damaged.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

SCAR_SHA256 = "039e7e5ac118aa8a37987539084a7bed9f4aef6ba1fa830d7fec3ea0c0e9cf59"
EVAL_SHA256 = "817eb4631c6b6164a1544a43c4affbf852c2cb39a4c2c53296a83178093c6f09"
OFFICIAL_RECIPES = ["afm_scan", "undersampled_2x", "undersampled_4x", "aborted_scan", "detector_dust",
                    "torn", "stem_mixed", "everything", "structured_lines", "pixel_dropouts"]
MANIFEST_COLS = ["source", "output", "mask", "label", "variant", "seed", "coverage", "shape", "dtype",
                 "fill", "kept_rows", "specs"]


class ScanViolation(RuntimeError):
    """A policy asked the instrument to do something it cannot do (C5)."""


# ----------------------------------------------------------------------------- organizer files

def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_organizer(sk_dir):
    """Import the unmodified scar.py and evaluate.py after checking their SHA-256."""
    sk = Path(sk_dir)
    mods = []
    for name, pin in (("scar", SCAR_SHA256), ("evaluate", EVAL_SHA256)):
        p = sk / f"{name}.py"
        got = sha256_file(p)
        if got != pin:
            raise RuntimeError(f"{p} SHA-256 {got} != pinned {pin}")
        spec = importlib.util.spec_from_file_location(f"organizer_{name}", str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mods.append(mod)
    return mods[0], mods[1]


def organizer_cli_benchmark(scar_mod, clean, out_dir, recipes, seed, variants=1, extra=()):
    """The organizer's command line, verbatim argv, run in-process. Returns out_dir/manifest.csv."""
    argv = [str(clean), str(out_dir), "--mode", "each"]
    for r in recipes:
        argv += ["--recipe", r]
    argv += ["--seed", str(seed), "--variants", str(variants), "--save-mask-npy", *extra]
    rc = scar_mod.main(argv)
    if rc != 0:
        raise RuntimeError(f"scar.main returned {rc}")
    return Path(out_dir) / "manifest.csv"


def cli_argv(scar_py, clean, out_dir, recipes, seed, variants=1, extra=()):
    argv = [sys.executable, str(scar_py), str(clean), str(out_dir), "--mode", "each"]
    for r in recipes:
        argv += ["--recipe", r]
    return argv + ["--seed", str(seed), "--variants", str(variants), "--save-mask-npy", *extra]


def write_manifest(path, rows, extra_cols=()):
    cols = MANIFEST_COLS + [c for c in extra_cols if c not in MANIFEST_COLS]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
    return Path(path)


def to_organizer_case(scar_mod, mask, clean, clean_src, out_dir, name, label, seed, telemetry=None,
                      clean_path=None):
    """Round-trip a hardware mask into the organizer's files (Tier A).

    mask: bool (H, W), True = missing. clean: clean image array as read by scar.read_image.
    clean_src: the `source` string written into the manifest (relative path, as scar.py does).
    clean_path: optional filesystem path to read TIFF metadata from if clean_src is relative.
    Returns one manifest row (12 organizer columns + telemetry). Asserts C2 and C3.
    """
    out = Path(out_dir)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    mask = np.asarray(mask, bool)
    npy = out / "masks" / f"{name}_mask.npy"
    np.save(npy, mask)
    shape = scar_mod.spatial_shape(clean)
    back = scar_mod.make_mask(shape, [("from_file", {"path": str(npy)})], seed=0)
    if not np.array_equal(back, mask):                                   # C2
        raise AssertionError(f"C2 failed: from_file round trip changed {name}")
    scarred = scar_mod.apply_scar(clean, back, fill="black")
    ext = Path(clean_src).suffix.lower()
    meta_p = clean_path if clean_path is not None else clean_src
    tmeta = scar_mod.read_tiff_meta(meta_p) if (ext in (".tif", ".tiff") and Path(meta_p).exists()) else {}
    saved = scar_mod.write_image(out / f"{name}{ext}", scarred, tiff_meta=tmeta)
    scar_mod.write_image(out / "masks" / f"{name}_mask.png", back.astype(np.uint8) * 255)
    rb = scar_mod.read_image(saved)                                       # C3
    keep = ~back if rb.ndim == 2 else np.broadcast_to(~back[..., None], rb.shape)
    if not np.array_equal(rb[keep], np.asarray(clean)[keep]):
        raise AssertionError(f"C3 failed: {name} differs from clean outside the mask")
    row = {"source": str(clean_src), "output": saved.name, "mask": f"masks/{name}_mask.png",
           "label": label, "variant": 0, "seed": int(seed), "coverage": round(float(back.mean()), 5),
           "shape": "x".join(map(str, shape)), "dtype": str(scarred.dtype), "fill": "black",
           "kept_rows": "", "specs": json.dumps([["from_file", {"path": f"masks/{name}_mask.npy"}]])}
    row.update(telemetry or {})
    return row


def derive_norow0_manifest(manifest, out_name="manifest_norow0.csv"):
    """Derived manifest: identical rows, `mask` -> copy with row 0 kept. For 'without row 0' scores."""
    manifest = Path(manifest)
    base = manifest.parent
    from PIL import Image
    rows = list(csv.DictReader(open(manifest, newline="")))
    for r in rows:
        m = np.asarray(Image.open(base / r["mask"]))
        m = m.copy()
        m[0] = 0
        newp = r["mask"][:-len("_mask.png")] + "_mask_norow0.png"
        Image.fromarray(m).save(base / newp)
        r["mask"] = newp
    cols = list(rows[0].keys())
    with open(base / out_name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return base / out_name


_EVAL_RE = re.compile(r"Evaluated (\d+) image\(s\)")


def run_evaluate(eval_py, manifest, recon_dir, unc_dir, out_csv, cwd):
    """Unmodified evaluate.py --manifest. Fails loud on any skipped row (C4)."""
    argv = [sys.executable, str(eval_py), "--manifest", str(manifest), "--recon", str(recon_dir),
            "--out", str(out_csv)]
    if unc_dir is not None:
        argv += ["--uncertainty", str(unc_dir)]
    p = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True)
    n_rows = sum(1 for _ in csv.DictReader(open(Path(cwd) / manifest, newline="")))
    m = _EVAL_RE.search(p.stdout)
    if p.returncode != 0 or not m or int(m.group(1)) != n_rows or ", skipped" in p.stdout \
            or "[skip]" in p.stderr:
        raise AssertionError(f"C4 failed for {manifest}: rc={p.returncode}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return p.stdout


# ----------------------------------------------------------------------------- instrument profiles

@dataclass(frozen=True)
class TimeModel:
    k_y: float = 0.01      # raster: extra slow-axis travel per skipped line (line times)
    k_s: float = 0.05      # raster: settling after a larger step, x log2(g) (line times)
    phi_xy: float = 0.02   # hopping: lateral travel per pixel beyond 1 (hop times)


@dataclass(frozen=True)
class InstrumentProfile:
    kind: str              # "raster" | "hopping"
    dy_max: int
    dx_max: int
    age_max: int
    time: TimeModel = field(default_factory=TimeModel)
    hop_margin: float = 0.02   # hopping: tip margin, fraction of the frame height range


def raster_stride_cost(g, tm: TimeModel):
    return tm.k_y * (g - 1) + tm.k_s * np.log2(g) if g > 1 else 0.0


def raster_time(lines, tm: TimeModel):
    """Time of a raster scan that traverses the sorted line indices `lines`."""
    lines = np.asarray(sorted(lines))
    gs = np.diff(lines)
    return float(len(lines) + sum(raster_stride_cost(int(g), tm) for g in gs))


def dense_time(profile: InstrumentProfile, shape):
    H, W = shape
    if profile.kind == "raster":
        return float(H)
    return hopping_time_of_grid(np.ones(shape, bool), profile.time)


def hopping_time_of_grid(measured, tm: TimeModel):
    """Time of a fixed-hop scan that visits `measured` pixels row by row, left to right."""
    ys, xs = np.nonzero(measured)
    if ys.size == 0:
        return 0.0
    d = np.hypot(np.diff(ys), np.diff(xs))
    return float(ys.size + tm.phi_xy * np.maximum(0.0, d - 1.0).sum())


# ----------------------------------------------------------------------------- scan record

@dataclass
class ScanRecord:
    mask: np.ndarray            # bool (H, W): True = not measured OR scarred (organizer convention)
    mask_skip: np.ndarray       # bool: planned omissions
    mask_scar: np.ndarray       # bool: hardware scars / drops on traversed lines
    audit: np.ndarray           # bool: measured but withheld from the fill (calibration)
    values: np.ndarray          # float64: what the instrument recorded; NaN where mask is True
    order: np.ndarray           # int32 (N, 2): (y, x) acquisition order
    t: np.ndarray               # float64 (N,): time of each measurement, dense-scan units
    lines_traversed: int
    n_hops: int
    time_total: float
    time_budget: float
    crashes: int
    ages_after: np.ndarray      # int: per-line frames since last measured, after this frame
    decision_s: list = field(default_factory=list)   # wall time of each online decision

    def digest(self) -> str:
        h = hashlib.sha256()
        for a in (self.mask, self.audit, self.order, self.t):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


def _check_ages(ages_before, measured_rows, age_max):
    ages = np.where(measured_rows, 0, ages_before + 1)
    bad = np.flatnonzero(ages >= age_max)
    if bad.size:
        raise ScanViolation(f"age_max {age_max} violated: line {int(bad[0])} unmeasured for {int(ages[bad[0]])} frames")
    return ages


def default_measure(truth):
    def measure(y, ctx):
        return truth[y].astype(np.float64).copy(), np.ones(truth.shape[1], bool)
    return measure


def simulate_raster(truth, policy, profile: InstrumentProfile, ages_before, time_budget,
                    measure: Optional[Callable] = None, history=None):
    """Raster AFM scan. `policy.next_line(y, values, valid)` returns (y_next, role) or None at the end.

    role in {"fill", "audit"}. The policy never sees `truth`; it only receives measured lines.
    """
    import time as _time
    if profile.kind != "raster":
        raise ScanViolation("simulate_raster needs a raster profile")
    if profile.dx_max != 1:
        raise ScanViolation(f"raster profile must have dx_max = 1, got {profile.dx_max}")
    H, W = truth.shape
    measure = measure or default_measure(truth)
    values = np.full((H, W), np.nan)
    scar = np.zeros((H, W), bool)
    audit_rows = np.zeros(H, bool)
    measured = np.zeros(H, bool)
    tm = profile.time
    policy.begin_frame((H, W), profile, ages_before, time_budget, history)
    y, role, tcur = 0, "fill", 0.0
    g_last, since = 1, 0
    order_y, tline, dec = [], [], []
    while True:
        v, ok = measure(y, {"g_last": g_last, "since": since, "t_frac": tcur / max(time_budget, 1e-9)})
        v = np.where(ok, v, np.nan)
        values[y] = v
        scar[y] = ~ok
        measured[y] = True
        audit_rows[y] = role == "audit"
        order_y.append(y)
        tline.append(tcur)
        tcur += 1.0
        t0 = _time.perf_counter()
        nxt = policy.next_line(y, v.copy(), ok.copy(), role)
        dec.append(_time.perf_counter() - t0)
        if nxt is None:
            break
        y2, role = nxt
        g = int(y2) - y
        if g < 1:
            raise ScanViolation(f"slow-axis reversal: {y} -> {y2}")
        if g > profile.dy_max:
            raise ScanViolation(f"stride {g} > dy_max {profile.dy_max} at line {y}")
        if role not in ("fill", "audit"):
            raise ScanViolation(f"unknown role {role!r}")
        tcur += raster_stride_cost(g, tm)
        g_last, since = (g, 0) if g > 1 else (g_last, since + 1)
        y = int(y2)
        if y >= H:
            raise ScanViolation(f"line {y} outside the frame")
    if not measured[0] or not measured[H - 1]:
        raise ScanViolation("row 0 and the last row must be traversed")
    if tcur > time_budget + 1e-9:
        raise ScanViolation(f"raster time {tcur:.4f} exceeded budget {time_budget:.4f}")
    ages = _check_ages(ages_before, measured, profile.age_max)
    mask_skip = np.repeat(~measured[:, None], W, axis=1)
    mask = mask_skip | scar
    values[mask] = np.nan
    audit = np.repeat(audit_rows[:, None], W, axis=1) & ~mask
    oy = np.repeat(np.array(order_y), W)
    ox = np.tile(np.arange(W), len(order_y))
    tt = np.repeat(np.array(tline), W) + np.tile(np.arange(W) / W, len(order_y))
    return ScanRecord(mask=mask, mask_skip=mask_skip, mask_scar=scar, audit=audit, values=values,
                      order=np.stack([oy, ox], 1).astype(np.int32), t=tt, lines_traversed=int(measured.sum()),
                      n_hops=0, time_total=float(tcur), time_budget=float(time_budget), crashes=0,
                      ages_after=ages, decision_s=dec)


def bresenham(p, q):
    """Integer pixels on the straight path p -> q (inclusive), p, q = (y, x)."""
    from skimage.draw import line
    rr, cc = line(int(p[0]), int(p[1]), int(q[0]), int(q[1]))
    return rr, cc


def path_max(truth, p, q):
    rr, cc = bresenham(p, q)
    return float(truth[rr, cc].max())


def simulate_hopping(truth, policy, profile: InstrumentProfile, ages_before, time_budget,
                     measure_px: Optional[Callable] = None, history=None, z_range=None,
                     allow_revisits: bool = False, phi_z: float = 0.0,
                     enforce_budget: bool = True):
    """Hopping SICM scan, row by row, left to right within a row (or arbitrary order if allow_revisits=True,
    used strictly for the labelled Mode 2 hopping-only upper bound).

    `policy.next_point(y, x, z)` returns (y2, x2, role, h) or None at the end. h = retract height as a
    fraction of the frame height range (None = fixed hop). Rules (single-pass): same row: 1 <= x2 - x <= dx_max;
    new row: 1 <= y2 - y <= dy_max, the row just left must end at x >= W - dx_max and the new row
    must start at x2 <= dx_max - 1. Crash if the true surface on the Bresenham path exceeds the
    clearance z_p + h - margin.
    If phi_z > 0 (adaptive-hop Tier B stress mode), per-move time is:
      (1 - phi_z) + phi_z * max(0.0, h_norm) + phi_xy * max(0, d - 1)
    where h_norm = (2*h - dz) / 2, normalized so h = 1.0, dz = 0 costs 1.0 per hop.
    """
    import time as _time
    if profile.kind != "hopping":
        raise ScanViolation("simulate_hopping needs a hopping profile")
    H, W = truth.shape
    tmin = float(truth.min())
    tmax = float(truth.max())
    zr = float(z_range if z_range is not None else (tmax - tmin) or 1.0)
    tmax_norm = (tmax - tmin) / zr
    tm = profile.time
    values = np.full((H, W), np.nan)
    measured = np.zeros((H, W), bool)
    audit = np.zeros((H, W), bool)
    rows = np.zeros(H, bool)
    policy.begin_frame((H, W), profile, ages_before, time_budget, history)
    y, x, role, tcur = 0, 0, "fill", 0.0
    crashes, order, tl, dec = 0, [], [], []
    fixed_h = 1.0 + 2 * profile.hop_margin
    while True:
        z = float(truth[y, x]) if measure_px is None else float(measure_px(y, x, tcur))
        values[y, x] = z
        measured[y, x] = True
        audit[y, x] = role == "audit"
        rows[y] = True
        order.append((y, x))
        tl.append(tcur)
        if phi_z == 0.0:
            tcur += 1.0
        t0 = _time.perf_counter()
        nxt = policy.next_point(y, x, z)
        dec.append(_time.perf_counter() - t0)
        if nxt is None:
            if not allow_revisits and x < W - profile.dx_max:
                raise ScanViolation(f"row {y} ended at x={x} < W - dx_max")
            if phi_z > 0.0:
                tcur += 1.0
            break
        y2, x2, role, h = nxt
        y2, x2 = int(y2), int(x2)
        if role not in ("fill", "audit"):
            raise ScanViolation(f"unknown role {role!r}")
        if not (0 <= y2 < H and 0 <= x2 < W):
            raise ScanViolation(f"point ({y2},{x2}) outside the frame")
        if not allow_revisits:
            if y2 == y:
                if not (1 <= x2 - x <= profile.dx_max):
                    raise ScanViolation(f"x-stride {x2 - x} outside 1..dx_max={profile.dx_max} at ({y},{x})")
            else:
                if not (1 <= y2 - y <= profile.dy_max):
                    raise ScanViolation(f"y-stride {y2 - y} outside 1..dy_max={profile.dy_max} at row {y}")
                if x < W - profile.dx_max or x2 > profile.dx_max - 1:
                    raise ScanViolation(f"row change at x={x} -> x2={x2} leaves an edge gap > dx_max")
        hh = fixed_h if h is None else float(h)
        clear = (z - tmin) / zr + hh - profile.hop_margin
        if tmax_norm > clear:
            if y2 == y:
                lo_x, hi_x = (x, x2) if x <= x2 else (x2, x)
                pmax = float(truth[y, lo_x:hi_x + 1].max())
            else:
                pmax = path_max(truth, (y, x), (y2, x2))
            if (pmax - tmin) / zr > clear:
                crashes += 1
        d = float(np.hypot(y2 - y, x2 - x))
        if phi_z > 0.0:
            z2 = float(truth[y2, x2]) if measure_px is None else float(measure_px(y2, x2, tcur))
            dz = (z2 - z) / zr
            h_eff = max(0.05, 0.5 * (2.0 * hh - dz))
            tcur += (1.0 - phi_z) + phi_z * h_eff + tm.phi_xy * max(0.0, d - 1.0)
        else:
            tcur += tm.phi_xy * max(0.0, d - 1.0)
        y, x = y2, x2
    if not rows[0] or not rows[H - 1]:
        raise ScanViolation("row 0 and the last row must be visited")
    if enforce_budget and tcur > time_budget + 1e-9:
        raise ScanViolation(f"hopping time {tcur:.4f} exceeded budget {time_budget:.4f}")
    ages = _check_ages(ages_before, rows, profile.age_max)
    mask = ~measured
    vals = np.where(mask, np.nan, values)
    oa = np.array(order, dtype=np.int32)
    return ScanRecord(mask=mask, mask_skip=mask.copy(), mask_scar=np.zeros((H, W), bool), audit=audit & ~mask,
                      values=vals, order=oa, t=np.array(tl), lines_traversed=int(rows.sum()),
                      n_hops=int(measured.sum()), time_total=float(tcur), time_budget=float(time_budget),
                      crashes=crashes, ages_after=ages, decision_s=dec)


# ----------------------------------------------------------------------------- Tier B

def fast_axis_noise(img):
    """Robust fast-axis noise floor: 1.4826 * MAD of x-differences / sqrt(2)."""
    d = np.diff(np.asarray(img, float), axis=1)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def warp_field(shape, amp_rms, corr_len, rng):
    """Smooth random displacement field (dy, dx) with RMS magnitude amp_rms px."""
    if amp_rms <= 0:
        return np.zeros((2,) + tuple(shape))
    f = np.stack([gaussian_filter(rng.standard_normal(shape), corr_len / 2.0, mode="wrap") for _ in range(2)])
    rms = float(np.sqrt((f ** 2).sum(0).mean())) or 1.0
    return f * (amp_rms / rms)


def warp(img, field_, scale=1.0):
    H, W = img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    return map_coordinates(img, [yy + scale * field_[0], xx + scale * field_[1]], order=1, mode="nearest")


@dataclass
class TierB:
    creep_frac: float = 0.0
    line_offset_sigma: float = 0.0     # in units of the fast-axis noise floor
    scars: bool = False
    k_par: float = 6.0
    p_par: float = 0.3
    len_par: float = 6.0
    len_drop: int = 40
    p_drop: float = 0.01
    motion_field: Optional[np.ndarray] = None   # within-frame motion, scaled by (t_frac - 0.5)


def make_measure(truth, tb: TierB, rng):
    """Raster line measurement with Tier B perturbations. Returns measure(y, ctx) -> (values, valid)."""
    H, W = truth.shape
    sx = fast_axis_noise(truth)
    xs = np.arange(W, dtype=float)
    state = {"drop_next": False}

    def measure(y, ctx):
        y_eff = float(y)
        if tb.creep_frac > 0 and ctx["g_last"] > 1:
            y_eff += tb.creep_frac * (ctx["g_last"] - 1) * max(0.0, 1.0 - ctx["since"] / 10.0)
        if tb.motion_field is not None:
            s = ctx["t_frac"] - 0.5
            yi = int(min(max(round(y), 0), H - 1))
            cy = y_eff + s * tb.motion_field[0, yi]
            cx = xs + s * tb.motion_field[1, yi]
        else:
            cy, cx = np.full(W, y_eff), xs
        v = map_coordinates(truth.astype(float), [np.clip(cy, 0, H - 1) * np.ones(W), np.clip(cx, 0, W - 1)],
                            order=1, mode="nearest")
        if tb.line_offset_sigma > 0:
            v = v + rng.normal(0.0, tb.line_offset_sigma * sx)
        ok = np.ones(W, bool)
        if tb.scars:
            if state["drop_next"] or rng.random() < tb.p_drop:
                state["drop_next"] = (not state["drop_next"]) and rng.random() < 0.3
                return v, np.zeros(W, bool)
            state["drop_next"] = False
            d = np.diff(v)
            step = 1.4826 * float(np.median(np.abs(d - np.median(d)))) or 1e-9
            x = 1
            while x < W:
                if -d[x - 1] > tb.k_par * step and rng.random() < tb.p_par:
                    L = int(rng.geometric(1.0 / tb.len_par))
                    if L > tb.len_drop:
                        ok[x:] = False
                        break
                    ok[x:x + L] = False
                    x += L
                x += 1
        return v, ok

    return measure


def inject_events(prev, frame, n, height_frac, fwhm, rng, persist=None):
    """Add n Gaussian bumps to `frame` where `prev` is flat (smoothed slope below its 25th percentile).

    Returns (frame_with_events, list of (cy, cx, fwhm, height), bump_mask: pixels within 1 FWHM).
    persist: reuse a given list of events (cy, cx, fwhm, height) instead of drawing new ones.
    """
    H, W = frame.shape
    rngv = float(frame.max() - frame.min()) or 1.0
    if persist is None:
        g = np.hypot(*np.gradient(gaussian_filter(prev.astype(float), 2.0)))
        flat = g <= np.percentile(g, 25)
        m = int(np.ceil(fwhm))
        flat[:m] = flat[-m:] = False
        flat[:, :m] = flat[:, -m:] = False
        cand = np.flatnonzero(flat)
        if cand.size == 0:
            raise RuntimeError("no flat area to inject events")
        pick = rng.choice(cand, size=min(n, cand.size), replace=False)
        events = [(int(p // W), int(p % W), float(fwhm), float(height_frac * rngv)) for p in pick]
    else:
        events = persist
    yy, xx = np.mgrid[0:H, 0:W]
    out = frame.astype(float).copy()
    bm = np.zeros((H, W), bool)
    for cy, cx, fw, h in events:
        s = fw / 2.3548
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        out += h * np.exp(-r2 / (2 * s * s))
        bm |= r2 <= (fw / 2.0) ** 2 + 0.25
    return out, events, bm


def profile_dict(p: InstrumentProfile):
    d = asdict(p)
    return d
