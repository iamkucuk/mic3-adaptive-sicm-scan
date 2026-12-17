#!/usr/bin/env python3
"""
compliance_tests.py - Generator compliance tests C1-C6, metrics parity (K0), and causality
future-scramble verification (K10) for Challenge 1.2 hardware-faithful pipeline.

Run:
  python compliance_tests.py --starter-kit <dir> --out <json_path> [--log <txt_path>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw_generator as hg
import pvs


def dir_hashes(root: Path) -> dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hg.sha256_file(p)
    return out


def make_synth_images(clean_dir: Path) -> list[Path]:
    """Two synthetic uint16 images: 200x300 PNG and 256x256 TIFF."""
    from PIL import Image
    import tifffile
    clean_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)
    paths = []
    for name, shape in (("synth_200x300.png", (200, 300)), ("synth_256x256.tiff", (256, 256))):
        H, W = shape
        yy, xx = np.mgrid[0:H, 0:W].astype(float)
        z = (0.2 + 0.6 * np.exp(-((yy - H * 0.45) ** 2 + (xx - W * 0.52) ** 2) / (2 * 28.0 ** 2))
             + 0.15 * np.sin(xx / 14.0) * np.cos(yy / 18.0) + 0.005 * rng.standard_normal(shape))
        z = (z - z.min()) / (z.max() - z.min())
        arr = np.round(z * 65535.0).astype(np.uint16)
        p = clean_dir / name
        if p.suffix == ".png":
            Image.fromarray(arr).save(p)
        else:
            tifffile.imwrite(p, arr)
        paths.append(p)
    return paths


def test_c1(scar_mod, scar_py: Path, tmp: Path) -> dict:
    """C1: 10 official recipes x 2 image sizes x 20 seeds -> file-for-file SHA-256 parity with python scar.py."""
    clean_dir = tmp / "c1_clean"
    make_synth_images(clean_dir)
    n_files_checked = 0
    n_seeds = 20
    for seed in range(n_seeds):
        d_api = tmp / f"c1_api_{seed}"
        d_cli = tmp / f"c1_cli_{seed}"
        hg.organizer_cli_benchmark(scar_mod, clean_dir, d_api, hg.OFFICIAL_RECIPES, seed=seed, variants=1)
        argv = hg.cli_argv(scar_py, clean_dir, d_cli, hg.OFFICIAL_RECIPES, seed=seed, variants=1)
        p = subprocess.run(argv, capture_output=True, text=True)
        if p.returncode != 0:
            raise AssertionError(f"C1 subprocess scar.py failed on seed={seed}: {p.stderr}")
        h_api = dir_hashes(d_api)
        h_cli = dir_hashes(d_cli)
        if h_api != h_cli:
            diff = set(h_api.items()) ^ set(h_cli.items())
            raise AssertionError(f"C1 mismatch on seed={seed}: {list(diff)[:5]}")
        n_files_checked += len(h_api)
    return {"passed": True, "recipes": len(hg.OFFICIAL_RECIPES), "sizes": 2, "seeds": n_seeds,
            "files_sha256_matched": n_files_checked}


def test_c2_c3_c4(scar_mod, eval_py: Path, eval_mod, tmp: Path) -> dict:
    """C2 (from_file round-trip), C3 (zero outside-mask edits), C4 (unmodified evaluate.py 0 skipped rows),
    both all-missing and derived norow0 manifests, for both raster and hopping PVS."""
    clean_dir = tmp / "c234_clean"
    paths = make_synth_images(clean_dir)
    img_path = paths[0]
    arr = scar_mod.read_image(img_path).astype(np.float64)
    rng = np.random.default_rng(7)
    frames = [np.clip(arr + 120 * rng.standard_normal(arr.shape), 0, 65535) for _ in range(4)]

    eval_logs = {}
    total_cases = 0
    for kind, dy, dx, age in (("raster", 4, 1, 4), ("hopping", 4, 4, 4)):
        prof = hg.InstrumentProfile(kind, dy, dx, age, hg.TimeModel(0.01, 0.05, 0.02))
        T = 0.50 * hg.dense_time(prof, arr.shape)
        cfg = pvs.PVSConfig(kappa=4.0, tau=2.0)
        outs = list(pvs.run_sequence(frames, kind, "pvs", prof, T, cfg=cfg, seed=11, lam_offline=1.5))

        out_dir = tmp / f"c234_{kind}"
        rec_dir = out_dir / "recon"
        unc_dir = out_dir / "unc"
        rec_dir.mkdir(parents=True, exist_ok=True)
        unc_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for t, o in enumerate(outs):
            f_u16 = np.round(np.clip(frames[t], 0, 65535)).astype(np.uint16)
            src_p = clean_dir / f"frame_{kind}_{t:02d}.png"
            scar_mod.write_image(src_p, f_u16)
            name = f"frame_{kind}_{t:02d}__pvs"
            # to_organizer_case asserts C2 and C3 internally
            row = hg.to_organizer_case(
                scar_mod, o.record.mask, f_u16, str(src_p), out_dir, name,
                label=f"pvs_{kind}", seed=11 + t,
                telemetry={"profile": kind, "time_total": round(o.record.time_total, 4),
                           "time_budget": round(T, 4), "crashes": o.record.crashes}
            )
            rows.append(row)
            np.save(rec_dir / f"{name}.npy", o.recon)
            np.save(unc_dir / f"{name}.npy", o.unc)
            total_cases += 1
        man = hg.write_manifest(out_dir / "manifest.csv", rows,
                                extra_cols=["profile", "time_total", "time_budget", "crashes"])
        stdout_all = hg.run_evaluate(eval_py, man, rec_dir, unc_dir, out_dir / "eval_all.csv", cwd=tmp)
        man_nr0 = hg.derive_norow0_manifest(man)
        stdout_nr0 = hg.run_evaluate(eval_py, man_nr0, rec_dir, unc_dir, out_dir / "eval_norow0.csv", cwd=tmp)
        eval_logs[f"{kind}_all"] = stdout_all
        eval_logs[f"{kind}_norow0"] = stdout_nr0

    # Also check metrics_utils parity with evaluate.compute_metrics if present
    mu_path = HERE.parent / "metrics_utils.py"
    max_metric_diff = 0.0
    if mu_path.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("metrics_utils_chk", str(mu_path))
        mu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mu)
        mask = scar_mod.make_mask(arr.shape, [("regular_rows", {"interval": 2})], seed=0)
        rec = np.where(mask, arr.mean(), arr)
        unc = np.where(mask, 500.0, 0.0)
        m1 = eval_mod.compute_metrics(arr, rec, mask, unc)
        m2 = mu.compute_metrics(arr, rec, mask, unc)
        for k in m1:
            if k in m2 and np.isfinite(m1[k]) and np.isfinite(m2[k]):
                max_metric_diff = max(max_metric_diff, abs(float(m1[k]) - float(m2[k])))
        if max_metric_diff > 1e-9:
            raise AssertionError(f"metrics_utils parity diff {max_metric_diff} > 1e-9")

    return {"passed": True, "c2_from_file_cases": total_cases, "c3_outside_mask_cases": total_cases,
            "c4_evaluate_manifests": len(eval_logs), "c4_skipped_rows": 0,
            "metrics_utils_max_diff": max_metric_diff, "eval_stdout": eval_logs}


def test_c5() -> dict:
    """C5: simulator raises ScanViolation on reversal, stride > dy_max, dx_max > 1 in raster,
    age_max violation, and x-stride > dx_max in hopping."""
    truth = np.zeros((20, 30), dtype=np.float64)
    ages0 = np.zeros(20, int)
    prof_r = hg.InstrumentProfile("raster", 4, 1, 4)
    prof_h = hg.InstrumentProfile("hopping", 4, 4, 4)

    class _Base:
        def begin_frame(self, *a): pass

    class _Reversal(_Base):
        def next_line(self, y, v, ok, r): return (0, "fill") if y == 1 else (1, "fill")

    class _BigDy(_Base):
        def next_line(self, y, v, ok, r): return (y + 5, "fill") if y < 15 else None

    class _SkipAge(_Base):
        def next_line(self, y, v, ok, r):
            if y == 0: return (4, "fill")
            return (min(y + 4, 19), "fill") if y < 19 else None

    class _BigDx(_Base):
        def next_point(self, y, x, z): return (y, x + 5, "fill", None)

    checks = []
    # 1. reversal
    try:
        hg.simulate_raster(truth, _Reversal(), prof_r, ages0, 20.0)
        raise AssertionError("C5 failed: reversal not raised")
    except hg.ScanViolation as e:
        checks.append(("reversal", str(e)))
    # 2. stride > dy_max
    try:
        hg.simulate_raster(truth, _BigDy(), prof_r, ages0, 20.0)
        raise AssertionError("C5 failed: dy_max not raised")
    except hg.ScanViolation as e:
        checks.append(("dy_max", str(e)))
    # 3. dx_max > 1 in raster
    try:
        hg.simulate_raster(truth, _SkipAge(), hg.InstrumentProfile("raster", 4, 2, 4), ages0, 20.0)
        raise AssertionError("C5 failed: raster dx_max>1 not raised")
    except hg.ScanViolation as e:
        checks.append(("raster_dx_max", str(e)))
    # 4. age_max violation (line 1 already age 3 -> becomes 4 >= 4)
    try:
        hg.simulate_raster(truth, _SkipAge(), prof_r, np.full(20, 3, int), 20.0)
        raise AssertionError("C5 failed: age_max not raised")
    except hg.ScanViolation as e:
        checks.append(("age_max", str(e)))
    # 5. hopping x-stride > dx_max
    try:
        hg.simulate_hopping(truth, _BigDx(), prof_h, ages0, 600.0)
        raise AssertionError("C5 failed: hopping dx_max not raised")
    except hg.ScanViolation as e:
        checks.append(("hopping_dx_max", str(e)))
    # 6. raster budget overflow (Audit F-9 fail-loud)
    class _AllLines(_Base):
        def next_line(self, y, v, ok, r): return (y + 1, "fill") if y < 19 else None
    try:
        hg.simulate_raster(truth, _AllLines(), prof_r, ages0, 10.0)
        raise AssertionError("C5 failed: raster budget overflow not raised")
    except hg.ScanViolation as e:
        checks.append(("raster_budget_overflow", str(e)))
    # 7. hopping budget overflow (Round-2 Audit B10 fail-loud)
    class _AllHops(_Base):
        def next_point(self, y, x, z):
            if x < 29: return (y, x + 1, "fill", None)
            if y < 19: return (y + 1, 0, "fill", None)
            return None
    try:
        hg.simulate_hopping(truth, _AllHops(), prof_h, ages0, 10.0)
        raise AssertionError("C5 failed: hopping budget overflow not raised")
    except hg.ScanViolation as e:
        checks.append(("hopping_budget_overflow", str(e)))
    return {"passed": True, "violations_caught": len(checks), "details": checks}


def test_c6_and_k10() -> dict:
    """C6: identical seed -> identical ScanRecord digest. K10: future-scramble causality check."""
    rng = np.random.default_rng(99)
    yy, xx = np.mgrid[0:60, 0:80].astype(float)
    f0 = 10000 + 20000 * np.exp(-((yy - 30) ** 2 + (xx - 40) ** 2) / (2 * 10 ** 2))
    f1 = f0 + 400 * rng.standard_normal((60, 80))

    digests = {}
    for kind, dy, dx in (("raster", 4, 1), ("hopping", 4, 4)):
        prof = hg.InstrumentProfile(kind, dy, dx, 4, hg.TimeModel(0.01, 0.05, 0.02))
        T = 0.50 * hg.dense_time(prof, f0.shape)
        cfg = pvs.PVSConfig(kappa=4.0, tau=2.0)
        o1 = list(pvs.run_sequence([f0, f1], kind, "pvs", prof, T, cfg=cfg, seed=77, lam_offline=1.5))
        o2 = list(pvs.run_sequence([f0, f1], kind, "pvs", prof, T, cfg=cfg, seed=77, lam_offline=1.5))
        for t in range(2):
            if o1[t].record.digest() != o2[t].record.digest():
                raise AssertionError(f"C6 failed for {kind} frame {t}")
        digests[kind] = [o.record.digest() for o in o1]

    # K10 causality future-scramble: scramble all rows y > cut in f1; every decision at y <= cut must be identical!
    violations = 0
    n_scrambles = 0
    for kind, dy, dx in (("raster", 4, 1), ("hopping", 4, 4)):
        prof = hg.InstrumentProfile(kind, dy, dx, 4, hg.TimeModel(0.01, 0.05, 0.02))
        T = 0.50 * hg.dense_time(prof, f0.shape)
        cfg = pvs.PVSConfig(kappa=4.0, tau=2.0)
        base = list(pvs.run_sequence([f0, f1], kind, "pvs", prof, T, cfg=cfg, seed=55, lam_offline=1.5))[1].record
        for cut in (10, 20, 30, 40, 50):
            f1_scr = f1.copy()
            f1_scr[cut + 1:] = rng.uniform(0, 65535, size=f1_scr[cut + 1:].shape)
            alt = list(pvs.run_sequence([f0, f1_scr], kind, "pvs", prof, T, cfg=cfg, seed=55, lam_offline=1.5))[1].record
            n_scrambles += 1
            # Compare every acquisition coordinate up to the first point strictly past row `cut`
            b_pre = base.order[base.order[:, 0] <= cut]
            a_pre = alt.order[alt.order[:, 0] <= cut]
            if not np.array_equal(b_pre, a_pre):
                violations += 1
    if violations > 0:
        raise AssertionError(f"K10 causality failed: {violations}/{n_scrambles} violations")
    return {"c6_passed": True, "digests": digests,
            "k10_passed": True, "k10_scrambles": n_scrambles, "k10_violations": violations}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    sk = Path(args.starter_kit)
    scar_mod, eval_mod = hg.load_organizer(sk)
    with tempfile.TemporaryDirectory(prefix="pvs_hw_compliance_") as td:
        tmp = Path(td)
        res = {
            "scar_sha256": hg.SCAR_SHA256,
            "evaluate_sha256": hg.EVAL_SHA256,
            "C1": test_c1(scar_mod, sk / "scar.py", tmp),
            "C2_C3_C4": test_c2_c3_c4(scar_mod, sk / "evaluate.py", eval_mod, tmp),
            "C5": test_c5(),
            "C6_K10": test_c6_and_k10(),
        }
    res["all_passed"] = all([
        res["C1"]["passed"], res["C2_C3_C4"]["passed"], res["C5"]["passed"],
        res["C6_K10"]["c6_passed"], res["C6_K10"]["k10_passed"],
    ])
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    lines = [
        f"C1: PASS ({res['C1']['files_sha256_matched']} files SHA-256 matched across 10 recipes x 2 sizes x 20 seeds)",
        f"C2/C3/C4: PASS ({res['C2_C3_C4']['c2_from_file_cases']} Tier A cases, 0 skipped rows, metrics_utils max diff={res['C2_C3_C4']['metrics_utils_max_diff']:.2e})",
        f"C5: PASS ({res['C5']['violations_caught']} hardware violations caught)",
        f"C6/K10: PASS (deterministic digests verified; {res['C6_K10']['k10_violations']}/{res['C6_K10']['k10_scrambles']} future-scramble violations)",
    ]
    for k, v in res["C2_C3_C4"]["eval_stdout"].items():
        lines.append(f"\n--- verbatim evaluate.py stdout ({k}) ---\n{v.strip()}")
    text = "\n".join(lines) + "\n"
    if args.log:
        Path(args.log).write_text(text)
    print(text)
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
