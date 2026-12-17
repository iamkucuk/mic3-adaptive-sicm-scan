#!/usr/bin/env python3
"""K=3 equal-footing control: retrain PConv-UNet-Unc once per fold, evaluate out of fold (fairness audit fix #6).

Protocol: PREREGISTRATION.md in this folder (frozen before the real run). Summary:
  train --fold k   fresh random init (seed 102, same in every fold), V2 recipe from ../logs/train_log_v2.json,
                   12 epochs + 3 frozen-backbone uncertainty-head epochs, LAST state only, no validation set,
                   no early stopping, no test-based selection. Trains on every image whose sequence is not in
                   fold k (../drunet_fwsp_k3/k3_split_manifest.json). Saves fp16 weights OUTSIDE the repo.
  eval             fills each of the 2,950 cases (590 images x 5 official scar.py masks, seed 42+gidx*100+r)
                   with the model of the fold that holds out its sequence; Stage-1 parity vs the committed
                   k3_per_case_metrics.csv; 30-case NaN-poisoning test; out-of-fold calibration of two
                   uncertainty rows (own sigma head, local std); writes CSVs + results JSON next to this script.

Usage (one process, Apple-Silicon MPS):
  PYTHONDONTWRITEBYTECODE=1 python run_k3_pconv.py train --fold 0 --pack k3_pack.npz --weights-dir <tmp>
  PYTHONDONTWRITEBYTECODE=1 python run_k3_pconv.py eval --pack k3_pack.npz --scar scar.py \
      --weights-dir <tmp> --scratch "$(mktemp -d)"
  --out-dir <dir> --smoke   plumbing test only (few images, few steps); never written into this folder.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
K3 = SPIKE / "drunet_fwsp_k3"
DUQ = SPIKE / "k3_drunet_uq"
for _p in (str(SPIKE), str(K3), str(DUQ), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PACK_SHA256 = "a63842e747f64ae7d19ed068fc75aca80be3d251ea76ba81f32ffc75103f1724"
SCAR_SHA256 = "039e7e5ac118aa8a37987539084a7bed9f4aef6ba1fa830d7fec3ea0c0e9cf59"
# Fixed recipe (PREREGISTRATION.md section 3)
CFG = {
    "arch": "PConvUNetUnc", "base_ch": 32, "dropout": 0.10, "seed": 102, "epochs": 12, "stage2_unc_epochs": 3,
    "lr": 2.5e-4, "eta_min": 1.5e-5, "weight_decay": 1e-4, "batch_size": 16, "crop": [160, 192],
    "warmup_steps_max": 150, "ema_decay_early": 0.92, "ema_decay": 0.985, "grad_clip": 0.5,
    "stage2_lr": 5e-4, "stage2_corr_weight": 0.35, "balanced_subgroups": True,
    "loss_weights": {"w_rad_psd": 0.022, "w_fft": 0.05, "w_grad": 0.55, "w_lap": 0.08, "w_unc": 0.12, "w_corr": 0.03},
    "init": "fresh random init (no warm start)", "selection": "none (last checkpoint)",
    "amendment_A1": "radial-PSD log floor clamped to the smallest normal float32 (PREREGISTRATION.md)",
    "precompute_workers": 4,
}
N_NAN = 10
PC_VARIANTS = ["pc_sig", "pc_het"]
NUM = ["psnr_missing", "psnr_full", "ssim_missing", "ssim_full", "spectrum_error", "mae_missing", "mse_missing",
       "mse_full", "data_range"]
UQ_COLS = ["fold", "gidx", "sequence", "recipe", "variant", "psnr_missing", "ssim_missing", "spectrum_error",
           "mse_missing", "data_range", "n_missing", "n_u_floored", "cal_scale", "cov90_raw", "cov90", "calerr",
           "crps", "width90", "u_r"]
LOG_F = None


def emit(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG_F is not None:
        LOG_F.write(line + "\n")
        LOG_F.flush()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_hash(sd: dict) -> str:
    h = hashlib.sha256()
    for k, v in sorted(sd.items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def load_folds():
    man = json.loads((K3 / "k3_split_manifest.json").read_text())
    items = man["items"]
    folds = {}
    for f in man["folds"]:
        k = f["fold"]
        te_seq, tr_seq = set(f["test_sequences"]), set(f["train_sequences"])
        assert not te_seq & tr_seq, f"fold {k}: sequence overlap"
        te = sorted(x["gidx"] for x in items if x["sequence"] in te_seq)
        tr = sorted(x["gidx"] for x in items if x["sequence"] in tr_seq)
        assert not set(te) & set(tr) and len(te) + len(tr) == len(items) == 590
        assert all(items[g]["fold"] == k for g in te) and all(items[g]["fold"] != k for g in tr)
        folds[k] = {"test": te, "train": tr, "test_sequences": sorted(te_seq), "train_sequences": sorted(tr_seq)}
    seqs = [s for v in folds.values() for s in v["test_sequences"]]
    assert len(seqs) == len(set(seqs)) == 18, "each of the 18 sequences must be in exactly one test fold"
    return man, items, folds


def device():
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ------------------------------------------------------------------ training
def radial_psd_loss_mps_safe(comp, gt):
    """train_pconv_colab.radial_psd_loss with one change (PREREGISTRATION.md amendment A1): the log floor
    eps = 1e-12 * max(PSD_gt) is clamped to the smallest normal float32 (1.18e-38). For a crop whose ground truth
    is not constant, max(PSD_gt) >> 1e-26, so the value is bit-identical to the original. For a perfectly flat
    crop the original floor is 1e-42, a float32 subnormal that Apple MPS flushes to 0, so log10(0) = -inf and the
    loss becomes infinite (fold 0, epoch 1, batch 47 of the first launch)."""
    import torch
    import torch.nn.functional as F
    import train_pconv_colab as T
    B, _, H, W = comp.shape
    c0 = comp - comp.mean(dim=(-2, -1), keepdim=True)
    g0 = gt - gt.mean(dim=(-2, -1), keepdim=True)
    fc = torch.fft.fft2(c0.float())
    fg = torch.fft.fft2(g0.float())
    pc = (fc.real ** 2 + fc.imag ** 2).reshape(B, -1)
    pg = (fg.real ** 2 + fg.imag ** 2).reshape(B, -1)
    w_rad = T._get_radial_matrix(H, W, comp.device)
    psd_c = pc @ w_rad
    psd_g = pg @ w_rad
    eps = (1e-12 * psd_g.amax(dim=1, keepdim=True).clamp(min=1e-30)).clamp(min=torch.finfo(torch.float32).tiny).detach()
    return F.l1_loss(torch.log10(psd_c + eps), torch.log10(psd_g + eps))


def train(a) -> int:
    import torch
    import train_pconv_colab as T
    from pconv_model import PConvUNetUnc
    T.radial_psd_loss = radial_psd_loss_mps_safe  # compute_loss looks this name up at call time (amendment A1)

    _, items, folds = load_folds()
    k = a.fold
    fk = folds[k]
    wdir = Path(a.weights_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    w_path = wdir / f"pconv_k3_fold_{k}_fp16.pt"
    log_path = Path(a.out_dir) / "logs" / f"train_fold_{k}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if w_path.exists() and log_path.exists():
        emit(f"fold {k}: weights and log already present, skipping (resume at fold boundary)")
        return 0
    assert sha256(Path(a.pack)) == PACK_SHA256, "image pack differs from the K=3 run's pack"
    t_start = time.perf_counter()
    seed = CFG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = device()
    pack = np.load(a.pack)
    train_g = fk["train"][:: max(1, len(fk["train"]) // 6)][:6] if a.smoke else fk["train"]
    seq_of = {x["gidx"]: x["sequence"] for x in items}
    assert not {seq_of[g] for g in train_g} & set(fk["test_sequences"])

    jobs = []
    for i, g in enumerate(train_g):
        seq = seq_of[g]
        n_masks = 18 if seq.startswith("seq_2022") else (9 if seq == "seq_gwy_0xx_1" else 5)
        if a.smoke:
            n_masks = 2
        arr = pack[f"img_{g:03d}"]
        for kk in range(n_masks):
            recipe = T.TRAIN_RECIPES[kk % 5] if (kk % 3 != 2) else T.TRAIN_RECIPES[kk % len(T.TRAIN_RECIPES)]
            jobs.append((i, arr, recipe, seed * 1000 + i * 53 + kk))
    t_pre = time.perf_counter()
    with ProcessPoolExecutor(max_workers=CFG["precompute_workers"]) as ex:
        samples = list(ex.map(T._precompute_one_sample, jobs, chunksize=16))
    emit(f"fold {k}: {len(train_g)} training images ({len(fk['train_sequences'])} sequences), "
         f"{len(samples)} precomputed (image, mask) pairs in {time.perf_counter() - t_pre:.1f}s; device {dev}")

    ds = T.PrecomputedInpaintDataset(samples, crop_size=tuple(CFG["crop"]), augment=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=min(CFG["batch_size"], len(ds)), shuffle=True,
                                         num_workers=0, drop_last=True)
    model = PConvUNetUnc(base_ch=CFG["base_ch"], dropout=CFG["dropout"]).to(dev)
    init_hash = state_hash(model.state_dict())
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    epochs = 1 if a.smoke else CFG["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=CFG["eta_min"])
    warmup = min(CFG["warmup_steps_max"], max(10, len(loader)))
    lw = CFG["loss_weights"]
    history, step = [], 0
    emit(f"fold {k}: init state hash {init_hash[:16]}, {n_params:,} params, {len(loader)} batches/epoch, warm-up {warmup}")
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        tot, rad, nb, n_flat = 0.0, 0.0, 0, 0
        for x_m, obs_f, prior, gt_n, miss_m in loader:
            step += 1
            if step <= warmup:
                for pg in opt.param_groups:
                    pg["lr"] = CFG["lr"] * (0.15 + 0.85 * (step / float(warmup)))
            x_m, obs_f, prior, gt_n, miss_m = (t.to(dev) for t in (x_m, obs_f, prior, gt_n, miss_m))
            opt.zero_grad(set_to_none=True)
            mu_p, sc_p = model(x_m, obs_f, prior)
            loss, ld = T.compute_loss(mu_p.float(), sc_p.float(), gt_n, miss_m, obs_f, **lw)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep}, batch {nb + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            opt.step()
            T.update_ema(ema, model, decay=CFG["ema_decay"] if ep > 2 else CFG["ema_decay_early"])
            tot += float(loss.item())
            rad += ld["rad_psd"]
            n_flat += int((gt_n.flatten(1).amax(1) == gt_n.flatten(1).amin(1)).sum().item())
            nb += 1
            if a.smoke and nb >= 3:
                break
        sched.step()
        history.append({"epoch": ep, "train_loss": tot / max(nb, 1), "train_rad_psd": rad / max(nb, 1),
                        "lr_after": float(opt.param_groups[0]["lr"]), "batches": nb, "flat_gt_crops": n_flat,
                        "ep_sec": time.perf_counter() - t0})
        emit(f"fold {k} epoch {ep}/{epochs} loss={tot / max(nb, 1):.4f} rad={rad / max(nb, 1):.4f} "
             f"lr={opt.param_groups[0]['lr']:.3e} flat_gt_crops={n_flat} ({time.perf_counter() - t0:.0f}s)")

    # Stage 2 (same as train_pconv_colab.main, from the LAST EMA state, keeping the LAST state)
    last = {kk: v.detach().cpu().half() for kk, v in ema.state_dict().items()}
    model.load_state_dict({kk: v.float() for kk, v in last.items()})
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("head_scale.")
    opt_u = torch.optim.AdamW(model.head_scale.parameters(), lr=CFG["stage2_lr"], weight_decay=CFG["weight_decay"])
    s2_epochs = 1 if a.smoke else CFG["stage2_unc_epochs"]
    for uep in range(1, s2_epochs + 1):
        model.eval()
        model.head_scale.train()
        t0 = time.perf_counter()
        tot, nb = 0.0, 0
        for x_m, obs_f, prior, gt_n, miss_m in loader:
            x_m, obs_f, prior, gt_n, miss_m = (t.to(dev) for t in (x_m, obs_f, prior, gt_n, miss_m))
            opt_u.zero_grad(set_to_none=True)
            mu_p, sc_p = model(x_m, obs_f, prior)
            err = torch.abs(mu_p.detach() - gt_n).clamp(min=1e-4, max=2.0)
            b = sc_p.clamp(min=1e-3, max=2.0)
            n_miss = miss_m.sum(dim=(1, 2, 3)).clamp(min=1.0)
            l_nll = ((((err / b) + torch.log(b)) * miss_m).sum(dim=(1, 2, 3)) / n_miss).mean()
            l_u = l_nll + CFG["stage2_corr_weight"] * T.masked_pearson_loss(b, err, miss_m)
            if not torch.isfinite(l_u):
                raise RuntimeError(f"non-finite stage-2 loss at epoch {uep}")
            l_u.backward()
            torch.nn.utils.clip_grad_norm_(model.head_scale.parameters(), CFG["grad_clip"])
            opt_u.step()
            tot += float(l_u.item())
            nb += 1
            if a.smoke and nb >= 3:
                break
        history.append({"stage2_epoch": uep, "train_unc_loss": tot / max(nb, 1), "batches": nb,
                        "ep_sec": time.perf_counter() - t0})
        emit(f"fold {k} stage-2 epoch {uep}/{s2_epochs} unc_loss={tot / max(nb, 1):.4f} ({time.perf_counter() - t0:.0f}s)")

    final = {kk: v.detach().cpu().half() for kk, v in model.state_dict().items()}
    assert all(torch.isfinite(v.float()).all() for v in final.values()), "non-finite weight"
    cfg = dict(CFG, fold=k, n_params=n_params, train_images=len(train_g), n_train_pairs=len(samples))
    torch.save({"config": cfg, "state_dict": final}, w_path)
    w_sha = sha256(w_path)
    wall = time.perf_counter() - t_start
    log = {"fold": k, "config": cfg, "selection": CFG["selection"], "device": str(dev),
           "torch": torch.__version__, "pack_sha256": PACK_SHA256, "init_state_hash": init_hash,
           "final_fp16_state_hash": state_hash(final), "weights_file": w_path.name, "weights_sha256": w_sha,
           "weights_mb": w_path.stat().st_size / 1e6, "train_sequences": fk["train_sequences"],
           "test_sequences": fk["test_sequences"], "train_gidx": train_g, "n_train_pairs": len(samples),
           "batches_per_epoch": len(loader), "warmup_steps": warmup, "train_wall_seconds": wall,
           "smoke": bool(a.smoke), "history": history}
    log_path.write_text(json.dumps(log, indent=1) + "\n")
    emit(f"fold {k}: saved {w_path.name} sha256 {w_sha[:16]} ({log['weights_mb']:.2f} MB) in {wall:.0f}s")
    return 0


# ------------------------------------------------------------------ evaluation
class Runner:
    def __init__(self, pack_path: str, scar_path: str):
        import torch
        import colab_drunet_fwsp_k3 as C
        self.torch, self.C = torch, C
        self.pack = np.load(pack_path)
        self.scar = C.load_module(scar_path, "official_scar")
        self.dev = device()
        self.model = None

    def load(self, path: Path):
        from pconv_model import PConvUNetUnc
        torch = self.torch
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = payload["config"]
        m = PConvUNetUnc(base_ch=int(cfg["base_ch"]), dropout=float(cfg["dropout"]))
        m.load_state_dict({kk: v.float() for kk, v in payload["state_dict"].items()}, strict=True)
        self.model = m.to(self.dev).eval()

    def mask(self, g: int, j: int, shape) -> np.ndarray:
        return self.C.make_mask(self.scar, shape, j, self.C.EVAL_SEED + g * 100 + j)

    def case(self, y: np.ndarray, mask: np.ndarray) -> dict:
        """Everything a deployed system computes from (observed pixels, mask); y at masked pixels is ignored."""
        from kalman_rts import kalman_rts_reconstruct_2d
        from method import _biharmonic_raw_unc
        from pconv_model import pconv_reconstruct_2d
        y_in = np.where(mask, 0.0, y)
        rec_k, std_k = kalman_rts_reconstruct_2d(y_in, mask)
        fill, sig = pconv_reconstruct_2d(self.model, y_in, mask, device=self.dev, sigma_cal_factor=1.0, tta=False,
                                         rts_out=(rec_k, std_k))
        return {"stage1": rec_k.astype(np.float32).astype(np.float64), "fill": fill,
                "maps": {"pc_sig": sig, "pc_het": _biharmonic_raw_unc(y_in, mask, fill)}}


def evaluate(a) -> int:
    global LOG_F
    from metrics_utils import compute_metrics
    from k3_uq_eval import LEVELS, TARGET, Z90, gaussian_crps, pearson, weighted_quantile
    import replay_fairness_k3_pconv as R

    out = Path(a.out_dir)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    LOG_F = open(out / "logs" / "eval.log", "a")
    t0 = time.time()
    assert sha256(Path(a.pack)) == PACK_SHA256, "image pack differs from the K=3 run's pack"
    assert sha256(Path(a.scar)) == SCAR_SHA256, "scar.py differs from the K=3 run's scar.py"
    man, items, folds = load_folds()
    fold_of = {x["gidx"]: x["fold"] for x in items}
    seq_of = {x["gidx"]: x["sequence"] for x in items}
    committed = {}
    with open(K3 / "k3_per_case_metrics.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == "stage1":
                committed[(int(r["gidx"]), r["recipe"])] = float(r["psnr_missing"])
    wdir = Path(a.weights_dir)
    w_sha, train_logs = {}, {}
    for k in range(3):
        tl = json.loads((out / "logs" / f"train_fold_{k}.json").read_text())
        p = wdir / tl["weights_file"]
        w_sha[str(k)] = sha256(p)
        assert w_sha[str(k)] == tl["weights_sha256"], f"fold {k}: weights file differs from its training log"
        assert not set(tl["train_sequences"]) & set(folds[k]["test_sequences"])
        train_logs[k] = tl
    assert len({tl["init_state_hash"] for tl in train_logs.values()}) == 1, "fresh init differs between folds"

    run = Runner(a.pack, a.scar)
    recipes = run.C.RECIPE_NAMES
    scratch = Path(a.scratch)
    cases, point_rows, parity, nan_tests = {}, [], [], []
    for k in range(3):
        run.load(wdir / train_logs[k]["weights_file"])
        emit(f"fold {k}: loaded {train_logs[k]['weights_file']} (sha256 {w_sha[str(k)][:16]}), "
             f"test sequences never seen in its training")
        test = [(g, j) for g in folds[k]["test"] for j in range(len(recipes))]
        if a.smoke:  # 2 images x 5 recipes per fold, so every (fold, recipe) has calibration cases
            test = [(g, j) for g in folds[k]["test"][:2] for j in range(len(recipes))]
        tk = time.time()
        for i, (g, j) in enumerate(test):
            y = run.pack[f"img_{g:03d}"].astype(np.float64)
            mask = run.mask(g, j, y.shape)
            res = run.case(y, mask)
            m_s1 = compute_metrics(y, res["stage1"], mask)
            m = compute_metrics(y, res["fill"], mask)
            parity.append(m_s1["PSNR"] - committed[(g, recipes[j])])
            dr = float(np.nanmax(y) - np.nanmin(y)) or 1.0
            point_rows.append({"fold": k, "gidx": g, "sequence": seq_of[g], "recipe": recipes[j], "method": R.PC_METHOD,
                               "psnr_missing": repr(m["PSNR"]), "psnr_full": repr(m["full_PSNR"]),
                               "ssim_missing": repr(m["SSIM"]), "ssim_full": repr(m["full_SSIM"]),
                               "spectrum_error": repr(m["spectrum_error"]), "mae_missing": repr(m["MAE"]),
                               "mse_missing": repr(m["MSE"]), "mse_full": repr(m["full_MSE"]), "data_range": repr(dr)})
            o = np.where(mask, 0.0, y)[~mask]
            u_floor = 1e-6 * (float(o.max() - o.min()) or 1.0)
            arrays, n_floor = {"e": (y - res["fill"])[mask]}, {}
            for v, u in res["maps"].items():
                um = u[mask]
                assert np.isfinite(um).all(), f"non-finite {v} map at case {(g, j)}"
                n_floor[v] = int((um < u_floor).sum())
                arrays[f"u_{v}"] = np.maximum(um, u_floor)
            np.savez(scratch / f"c_{g:03d}_{j}.npz", **arrays)
            cases[(g, j)] = {"dr": dr, "n_floor": n_floor, "point": {"psnr_missing": m["PSNR"], "ssim_missing": m["SSIM"],
                             "spectrum_error": m["spectrum_error"], "mse_missing": m["MSE"]}}
            if (i + 1) % 100 == 0:
                emit(f"fold {k}: {i + 1}/{len(test)} cases ({time.time() - tk:.0f}s)")
        for g, j in test[:: max(1, len(test) // N_NAN)][:N_NAN]:
            y = run.pack[f"img_{g:03d}"].astype(np.float64)
            mask = run.mask(g, j, y.shape)
            yp = y.copy()
            yp[mask] = np.nan
            A, B = run.case(y, mask), run.case(yp, mask)
            diffs = {"fill": float(np.max(np.abs(A["fill"] - B["fill"])))}
            diffs.update({v: float(np.max(np.abs(A["maps"][v] - B["maps"][v]))) for v in PC_VARIANTS})
            finite = bool(np.isfinite(B["fill"]).all() and all(np.isfinite(B["maps"][v]).all() for v in PC_VARIANTS))
            nan_tests.append({"fold": k, "gidx": g, "recipe": recipes[j], "n_nan_input_pixels": int(mask.sum()),
                              "max_abs_diff": diffs, "outputs_finite": finite})
            assert max(diffs.values()) == 0.0 and finite, f"masked-pixel leakage at {(g, j)}: {diffs}"
        worst = max(abs(p) for p in parity)
        emit(f"fold {k}: {len(test)} cases in {time.time() - tk:.0f}s; Stage-1 parity max |dPSNR| so far {worst:.2e} dB; "
             f"NaN test {N_NAN}/{N_NAN} identical")
        assert worst <= R.STAGE1_PARITY_TOL_DB, f"Stage-1 PSNR differs from committed CSV by {worst} dB"
    if not a.smoke:
        assert len(cases) == 2950, len(cases)
    t1 = time.time()

    # ---- pass 2: out-of-fold calibration (identical rule to k3_uq_eval.py / k3_drunet_uq_eval.py)
    uq_rows, scales = [], {}
    for j, recipe in enumerate(recipes):
        gids = sorted(g for g, jj in cases if jj == j)
        data = {g: dict(np.load(scratch / f"c_{g:03d}_{j}.npz")) for g in gids}
        for v in PC_VARIANTS:
            for k in range(3):
                cal = [np.abs(data[g]["e"]) / data[g][f"u_{v}"] for g in gids if fold_of[g] != k]
                c_scale = weighted_quantile(cal, TARGET) / Z90
                scales[f"{v}|{recipe}|fold{k}"] = c_scale
                for g in (g for g in gids if fold_of[g] == k):
                    e = data[g]["e"].astype(np.float64)
                    u = data[g][f"u_{v}"].astype(np.float64)
                    ae, sd, dr = np.abs(e), c_scale * u, cases[(g, j)]["dr"]
                    covs = [float(np.mean(ae <= z * sd)) for _, z in LEVELS]
                    p = cases[(g, j)]["point"]
                    uq_rows.append({
                        "fold": k, "gidx": g, "sequence": seq_of[g], "recipe": recipe, "variant": v,
                        "psnr_missing": repr(p["psnr_missing"]), "ssim_missing": repr(p["ssim_missing"]),
                        "spectrum_error": repr(p["spectrum_error"]), "mse_missing": repr(p["mse_missing"]),
                        "data_range": repr(dr), "n_missing": int(e.size), "n_u_floored": cases[(g, j)]["n_floor"][v],
                        "cal_scale": repr(c_scale), "cov90_raw": repr(float(np.mean(ae <= Z90 * u))),
                        "cov90": repr(covs[2]),
                        "calerr": repr(float(np.mean([abs(cv - nom) for cv, (nom, _) in zip(covs, LEVELS)]))),
                        "crps": repr(float(np.mean(gaussian_crps(e, sd))) / dr),
                        "width90": repr(float(np.mean(2.0 * Z90 * sd)) / dr),
                        "u_r": repr(pearson(u, ae)),
                    })
        del data
        emit(f"pass 2: recipe {recipe} calibrated ({time.time() - t0:.0f}s)")

    point_rows.sort(key=lambda r: (r["gidx"], recipes.index(r["recipe"])))
    uq_rows.sort(key=lambda r: (r["gidx"], recipes.index(r["recipe"]), PC_VARIANTS.index(r["variant"])))
    with open(out / R.POINT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["fold", "gidx", "sequence", "recipe", "method"] + NUM, lineterminator="\n")
        w.writeheader()
        w.writerows(point_rows)
    import k3_drunet_uq_eval as DE
    assert DE.COLS == UQ_COLS, "uncertainty CSV columns must equal the committed DRUNet uncertainty CSV"
    DE.write_csv_gz(out / R.UQ_CSV, uq_rows)

    import scipy
    import skimage
    import torch
    committed_rows = R.load_point(K3 / "k3_per_case_metrics.csv")
    dru_uq = R.load_uq_gz(DUQ / "k3_drunet_uq_per_case.csv.gz")
    base_uq = R.RK.load_uq_rows(K3 / "k3_uq_per_case.csv")
    anc = R.anchors(committed_rows, dru_uq)
    assert max(anc.values()) <= R.ANCHOR_TOL, anc
    header = {
        "protocol": "PREREGISTRATION.md (frozen before the run); fairness audit fix #6",
        "cases": len(cases), "point_method": R.PC_METHOD, "uq_variants": PC_VARIANTS,
        "pack_sha256": PACK_SHA256, "scar_sha256": SCAR_SHA256,
        "fold_weights_sha256": w_sha,
        "fold_weights_format": "FP16 state dict of the LAST training state; cast to float32 for inference; "
                               "files deleted after this run, never committed",
        "fresh_init_state_hash": train_logs[0]["init_state_hash"],
        "train_wall_seconds": {str(k): tl["train_wall_seconds"] for k, tl in train_logs.items()},
        "inference": "y_in = where(mask, 0, y); Kalman-RTS defaults prior; pconv_reconstruct_2d(tta=False, "
                     "sigma_cal_factor=1); one identity forward, float32",
        "stage1_parity_max_abs_dpsnr_db": max(abs(p) for p in parity),
        "stage1_parity_mean_abs_dpsnr_db": float(np.mean([abs(p) for p in parity])),
        "definition_anchors_max_abs_diff": anc,
        "nan_poisoning": {"cases": len(nan_tests),
                          "max_abs_diff": max(max(t["max_abs_diff"].values()) for t in nan_tests),
                          "all_outputs_finite": all(t["outputs_finite"] for t in nan_tests), "detail": nan_tests},
        "calibration": "per (test fold, recipe): image-weighted 0.90 quantile of |error|/u on the other two folds' "
                       "cases, divided by 1.645 (same rule as k3_uq_eval.py and k3_drunet_uq_eval.py)",
        "bootstrap": {"n_boot": R.RK.N_BOOT, "seed": R.RK.SEED, "clusters": "sequence (18, primary) and image (590)"},
        "device": str(run.dev), "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit_image": skimage.__version__, "python": sys.version.split()[0], "smoke": bool(a.smoke),
        "pass1_seconds": round(t1 - t0, 1),
    }
    if a.smoke:
        (out / R.RES_JSON).write_text(json.dumps({"header": header, "cal_scales": scales}, indent=1) + "\n")
        emit("smoke: wrote CSVs and header only (aggregates need all 2,950 cases)")
        return 0
    agg = R.aggregate(R.load_point(out / R.POINT_CSV), committed_rows, R.load_uq_gz(out / R.UQ_CSV), dru_uq, base_uq)
    header["total_seconds"] = round(time.time() - t0, 1)
    (out / R.RES_JSON).write_text(json.dumps({"header": header, "cal_scales": scales, "aggregates": agg}, indent=1) + "\n")
    P = agg["point"]["pooled"]
    for mth in R.POINT_ALL:
        s = P[mth]
        emit(f"{mth:10s} PSNR mean {s['psnr_missing_mean']:.3f} median {s['psnr_missing_median']:.3f} "
             f"pooled {s['psnr_of_mean_mse_missing']:.3f} SSIM {s['ssim_missing_mean']:.4f} spec {s['spectrum_error_mean']:.4f}")
    for v in R.UQ_ALL:
        s = agg["uq"]["pooled"][v]
        emit(f"{v:8s} cov90 {s['cov90_mean']:.3f} calerr {s['calerr_mean']:.4f} crps {100 * s['crps_mean']:.4f}% "
             f"width {100 * s['width90_mean']:.3f}% u_r {s['u_r_mean']:.3f}")
    emit(f"done in {time.time() - t0:.0f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--fold", type=int, choices=[0, 1, 2])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--scar")
    ap.add_argument("--weights-dir", required=True, help="folder OUTSIDE the repository for the fp16 fold weights")
    ap.add_argument("--scratch", help="empty temp folder for per-case pixel arrays (eval)")
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        assert Path(a.out_dir).resolve() != HERE, "smoke outputs must not be written into this folder"
    repo = HERE.parents[2]
    wd = Path(a.weights_dir).resolve()
    assert wd != repo and repo not in wd.parents, "weights must be written outside the repository"
    if a.cmd == "train":
        assert a.fold is not None
        return train(a)
    assert a.scar and a.scratch
    return evaluate(a)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.exit(main())
