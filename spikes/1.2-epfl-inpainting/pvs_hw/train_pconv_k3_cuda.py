#!/usr/bin/env python3
"""
train_pconv_k3_cuda.py - Retrain Ayar et al. (2025) Partial-Conv U-Net (`PConvUNetUnc`,
6.8M params) on exact sequence-grouped K=3 folds (143/303/144, 0 sequence overlap) using
CUDA (or MPS/CPU) matching `fairness_k3_pconv/run_k3_pconv.py` CFG verbatim.

Saves fp16 fold checkpoints strictly OUTSIDE the git repository (`--weights-dir`) so the
repository stays compact (< 65 MB) and clean.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_pconv_colab as T  # noqa: E402
from pconv_model import PConvUNetUnc  # noqa: E402

CFG = {
    "arch": "PConvUNetUnc", "base_ch": 32, "dropout": 0.10, "seed": 102, "epochs": 12, "stage2_unc_epochs": 3,
    "lr": 2.5e-4, "eta_min": 1.5e-5, "weight_decay": 1e-4, "batch_size": 16, "crop": [160, 192],
    "warmup_steps_max": 150, "ema_decay_early": 0.92, "ema_decay": 0.985, "grad_clip": 0.5,
    "stage2_lr": 5e-4, "stage2_corr_weight": 0.35, "balanced_subgroups": True,
    "loss_weights": {"w_rad_psd": 0.022, "w_fft": 0.05, "w_grad": 0.55, "w_lap": 0.08, "w_unc": 0.12, "w_corr": 0.03},
    "init": "fresh random init (no warm start)", "selection": "none (last checkpoint)",
}


def state_hash(sd: dict) -> str:
    h = hashlib.sha256()
    for k, v in sorted(sd.items()):
        h.update(k.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def radial_psd_loss_safe(comp, gt):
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


def load_gray_f32(path: Path) -> np.ndarray:
    raw = tifffile.imread(path) if path.suffix.lower() in (".tif", ".tiff") else np.asarray(Image.open(path))
    if raw.ndim == 3:
        raw = raw[..., 0]
    return raw.astype(np.float32)


def train_fold(k: int, items: list[dict], fold_obj: dict, data_dir: Path, weights_dir: Path, workers: int) -> dict:
    T.radial_psd_loss = radial_psd_loss_safe
    w_path = weights_dir / f"pconv_k3_fold_{k}_fp16.pt"
    te_seq = set(fold_obj["test_sequences"])
    tr_seq = set(fold_obj["train_sequences"])
    assert not (te_seq & tr_seq), f"Fold {k} sequence overlap!"
    train_items = [x for x in items if x["sequence"] in tr_seq]
    test_items = [x for x in items if x["sequence"] in te_seq]
    assert len(train_items) + len(test_items) == 590

    seed = CFG["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    t_start = time.perf_counter()
    jobs = []
    for i, it in enumerate(sorted(train_items, key=lambda x: x["gidx"])):
        seq = it["sequence"]
        n_masks = 18 if seq.startswith("seq_2022") else (9 if seq == "seq_gwy_0xx_1" else 5)
        arr = load_gray_f32(data_dir / it["filename"])
        for kk in range(n_masks):
            recipe = T.TRAIN_RECIPES[kk % 5] if (kk % 3 != 2) else T.TRAIN_RECIPES[kk % len(T.TRAIN_RECIPES)]
            jobs.append((i, arr, recipe, seed * 1000 + i * 53 + kk))

    t_pre = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        samples = list(ex.map(T._precompute_one_sample, jobs, chunksize=16))
    print(f"[fold {k}] {len(train_items)} train imgs ({len(tr_seq)} seqs), {len(samples)} precomputed pairs in {time.perf_counter()-t_pre:.1f}s | dev={dev}", flush=True)

    ds = T.PrecomputedInpaintDataset(samples, crop_size=tuple(CFG["crop"]), augment=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=0, drop_last=True)

    model = PConvUNetUnc(base_ch=CFG["base_ch"], dropout=CFG["dropout"]).to(dev)
    init_hash = state_hash(model.state_dict())
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    epochs = CFG["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=CFG["eta_min"])
    warmup = min(CFG["warmup_steps_max"], max(10, len(loader)))
    lw = CFG["loss_weights"]

    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        tot, nb = 0.0, 0
        for x_m, obs_f, prior, gt_n, miss_m in loader:
            step += 1
            if step <= warmup:
                for pg in opt.param_groups:
                    pg["lr"] = CFG["lr"] * (0.15 + 0.85 * (step / float(warmup)))
            x_m, obs_f, prior, gt_n, miss_m = (t.to(dev, non_blocking=True) for t in (x_m, obs_f, prior, gt_n, miss_m))
            opt.zero_grad(set_to_none=True)
            mu_p, sc_p = model(x_m, obs_f, prior)
            loss, _ = T.compute_loss(mu_p.float(), sc_p.float(), gt_n, miss_m, obs_f, **lw)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss fold {k} ep {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            opt.step()
            T.update_ema(ema, model, decay=CFG["ema_decay"] if ep > 2 else CFG["ema_decay_early"])
            tot += float(loss.item())
            nb += 1
        sched.step()
        print(f"  [fold {k}] ep {ep:2d}/{epochs} loss={tot/max(nb,1):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Stage 2: freeze backbone, train uncertainty head for 3 epochs
    last = {kk: v.detach().cpu().half() for kk, v in ema.state_dict().items()}
    model.load_state_dict({kk: v.float() for kk, v in last.items()})
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("head_scale.")
    opt_u = torch.optim.AdamW(model.head_scale.parameters(), lr=CFG["stage2_lr"], weight_decay=CFG["weight_decay"])
    for uep in range(1, CFG["stage2_unc_epochs"] + 1):
        model.eval()
        model.head_scale.train()
        t0 = time.perf_counter()
        tot, nb = 0.0, 0
        for x_m, obs_f, prior, gt_n, miss_m in loader:
            x_m, obs_f, prior, gt_n, miss_m = (t.to(dev, non_blocking=True) for t in (x_m, obs_f, prior, gt_n, miss_m))
            opt_u.zero_grad(set_to_none=True)
            mu_p, sc_p = model(x_m, obs_f, prior)
            err = torch.abs(mu_p.detach() - gt_n).clamp(min=1e-4, max=2.0)
            b = sc_p.clamp(min=1e-3, max=2.0)
            n_miss = miss_m.sum(dim=(1, 2, 3)).clamp(min=1.0)
            l_nll = ((((err / b) + torch.log(b)) * miss_m).sum(dim=(1, 2, 3)) / n_miss).mean()
            l_u = l_nll + CFG["stage2_corr_weight"] * T.masked_pearson_loss(b, err, miss_m)
            if not torch.isfinite(l_u):
                raise RuntimeError(f"Non-finite stage2 loss fold {k} uep {uep}")
            l_u.backward()
            torch.nn.utils.clip_grad_norm_(model.head_scale.parameters(), CFG["grad_clip"])
            opt_u.step()
            tot += float(l_u.item())
            nb += 1
        print(f"  [fold {k}] stage2 ep {uep}/{CFG['stage2_unc_epochs']} unc_loss={tot/max(nb,1):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    sd_fp16 = {kk: v.detach().cpu().half() for kk, v in model.state_dict().items()}
    weights_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": sd_fp16,
        "config": {**CFG, "fold": k, "n_train": len(train_items), "n_test": len(test_items),
                   "train_sequences": sorted(tr_seq), "test_sequences": sorted(te_seq),
                   "init_state_hash": init_hash, "test_images_seen": 0},
    }, w_path)
    elapsed = time.perf_counter() - t_start
    print(f"[fold {k}] Saved {w_path} ({w_path.stat().st_size/1e6:.2f} MB) in {elapsed:.1f}s", flush=True)
    return {
        "fold": k, "n_train": len(train_items), "n_test": len(test_items),
        "train_sequences": sorted(tr_seq), "test_sequences": sorted(te_seq),
        "init_state_hash": init_hash, "elapsed_s": round(elapsed, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    man = json.loads(Path(args.split_manifest).read_text())
    items = man["items"]
    results = []
    for fobj in sorted(man["folds"], key=lambda x: x["fold"]):
        results.append(train_fold(fobj["fold"], items, fobj, Path(args.data_dir), Path(args.weights_dir), args.workers))
    init_hashes = {r["init_state_hash"] for r in results}
    assert len(init_hashes) == 1, f"Fresh init state hashes differed across folds: {init_hashes}"
    out_meta = Path(args.weights_dir) / "pconv_k3_train_summary.json"
    out_meta.write_text(json.dumps({"cfg": CFG, "folds": results}, indent=2))
    print(f"ALL 3 FOLDS TRAINED CLEANLY (identical init hash {next(iter(init_hashes))[:16]}) -> {out_meta}", flush=True)


if __name__ == "__main__":
    main()
