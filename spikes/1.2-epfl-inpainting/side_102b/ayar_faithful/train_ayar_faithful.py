#!/usr/bin/env python3
"""
train_ayar_faithful.py - Ayar et al. (2025) Partial-CNN (Fig. S2b), K=3 sequence-grouped training.

Modes:
  overfit   : blueprint 5.3 step 1. One fixed batch of 16 (fold-0 train images, fixed paper row masks),
              200 steps; PASS iff the loss falls by >= 10x. Raises on failure.
  paper     : row (a) "Ayar 2025 Partial-CNN (paper recipe, paper row masks)". Fresh random paper row
              mask per sample per step (30-35% of rows, <= 3 consecutive). Inner validation = whole
              train-fold sequences holding about 20% of the train-fold images (test fold never used).
              Hard wall-clock cap per fold (--budget-s, validation time included); validation every
              --val-every steps; last-step checkpoint.
  10recipe  : row (b) "Ayar architecture and loss, our 10-recipe masks". The 10 fixed official-recipe
              training masks per image (scar.make_mask, seed 10_000_000 + gidx*100 + r, as
              train_102b.py), the full train fold, and the train_102b.py budget mechanism: time the
              first 30 steps, then fit the remaining steps into --budget-s (300 s), capped at
              30 epochs. No warmup ramp, no schedule (the paper states none).

Every mode: Adam lr 5e-4 constant [paper lr, assumed optimizer], batch 16 [paper], loss
0.96*(1-SSIM)+0.04*MSE whole image [paper Eq. 1-3], inputs = masked image / dtype max and mask,
no augmentation, bf16 autocast forward, fp32 loss. Prints relative paths only.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SIDE = HERE.parent
PARENT = SIDE.parent
for _p in (str(HERE), str(SIDE), str(PARENT / "pvs_hw"), str(PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hw_generator as hg  # noqa: E402
from eval_102b import load_gt_and_dtype_max  # noqa: E402
from model_ayar_faithful import EXPECTED_N_PARAMS, AyarPartialCNN, ayar_loss, pad_to_8  # noqa: E402
from models_102b import clip_physical, linear_2d, state_dict_sha256  # noqa: E402

EXPECTED_SPLIT_SHA256 = "84d127c3614a97dc750887bfd98a08d37b79acc0af7464a8c7eb20464e980fb3"
TRAIN_SEED_BASE = 10_000_000  # identical to train_102b.py (10-recipe training masks)
VAL_MASK_SEED_BASE = 40_000_000  # frozen inner-validation row masks (paper mode)
LR = 5.0e-4
BATCH = 16
CROP_200x300 = (192, 288)  # [assumed] random crop for 200x300 frames (divisible by 8)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- paper row masks

def paper_row_mask(H: int, W: int, rng: np.random.Generator, frac_lo: float = 0.30, frac_hi: float = 0.35,
                   max_run: int = 3) -> np.ndarray:
    """[paper] SI Table S2 "Random" mask: random whole rows, no more than `max_run` consecutive masked rows.
    Fraction drawn uniformly in [frac_lo, frac_hi] (paper: "30 and 35% of lines"). True = missing."""
    f = frac_lo if frac_lo == frac_hi else float(rng.uniform(frac_lo, frac_hi))
    n = int(round(f * H))
    rows = np.zeros(H, dtype=bool)
    k = 0
    for r in rng.permutation(H):
        if k == n:
            break
        a = int(r)
        while a - 1 >= 0 and rows[a - 1]:
            a -= 1
        b = int(r)
        while b + 1 < H and rows[b + 1]:
            b += 1
        if b - a + 1 <= max_run:
            rows[r] = True
            k += 1
    if k != n:
        raise RuntimeError(f"paper_row_mask could not place {n} rows in H={H} with max_run={max_run}")
    return np.repeat(rows[:, None], W, axis=1)


def max_consecutive(rows: np.ndarray) -> int:
    best = cur = 0
    for v in rows:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


# --------------------------------------------------------------------------- data

def load_images(items: list[dict], data_dir: Path) -> dict[int, tuple[np.ndarray, float]]:
    out = {}
    for it in items:
        gt, dmax = load_gt_and_dtype_max(data_dir / it["filename"])
        x = gt / dmax
        if not (np.isfinite(x).all() and x.min() >= 0.0 and x.max() <= 1.0):
            raise ValueError(f"gidx {it['gidx']}: normalised image outside [0,1]")
        out[int(it["gidx"])] = (x.astype(np.float32), dmax)
    return out


_SCAR = {}


def _scar_init(sk: str):
    _SCAR["m"], _ = hg.load_organizer(sk)


def _make_10recipe_masks(args):
    gidx, H, W = args
    scar = _SCAR["m"]
    ms = []
    for r_idx, rname in enumerate(hg.OFFICIAL_RECIPES):
        m = scar.make_mask((H, W), scar.RECIPES[rname], seed=TRAIN_SEED_BASE + gidx * 100 + r_idx).astype(bool)
        if not (~m).any():
            raise RuntimeError(f"10-recipe training mask hid 100% of pixels: gidx={gidx} recipe={rname}")
        ms.append(m)
    return gidx, np.stack(ms)


def build_10recipe_masks(gidxs: list[int], shapes: dict[int, tuple], sk: str, workers: int) -> dict[int, np.ndarray]:
    jobs = [(g, *shapes[g]) for g in sorted(gidxs)]
    out = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_scar_init, initargs=(sk,)) as ex:
        for g, arr in ex.map(_make_10recipe_masks, jobs, chunksize=8):
            out[g] = arr
    return out


def choose_val_sequences(train_seqs: list[str], counts: dict[str, int], frac: float = 0.20) -> list[str]:
    """[assumed] deterministic rule: among subsets of train sequences that leave >= 1 sequence for
    training, pick the one whose image count is closest to frac * train images; ties -> fewer
    sequences, then lexicographically smallest sorted name tuple."""
    seqs = sorted(train_seqs)
    total = sum(counts[s] for s in seqs)
    target = frac * total
    best = None
    for k in range(1, len(seqs)):
        for sub in itertools.combinations(seqs, k):
            n = sum(counts[s] for s in sub)
            key = (abs(n - target), k, sub)
            if best is None or key < best:
                best = key
    return list(best[2])


# --------------------------------------------------------------------------- batches

def sample_batch_paper(groups, rng: np.random.Generator, dev, aug: str = "none"):
    """Paper mode: pick a shape group (p ~ size), 16 images with replacement, random crop for 200x300,
    fresh paper row mask per sample. Returns gt (B,1,h,w) and obs (B,1,h,w) on dev.
    When aug == 'flips', flip cropped image and mask together left-right (p=0.5) and top-bottom (p=0.5)
    independently per sample."""
    if aug not in ("none", "flips"):
        raise ValueError(f"unsupported aug: {aug!r}")
    keys = sorted(groups.keys())
    sizes = np.array([groups[k].shape[0] for k in keys], dtype=np.float64)
    k = keys[int(rng.choice(len(keys), p=sizes / sizes.sum()))]
    T = groups[k]
    idx = rng.integers(0, T.shape[0], size=BATCH)
    H, W = T.shape[-2:]
    h, w = (H, W) if (H % 8 == 0 and W % 8 == 0) else CROP_200x300
    gts, obs = [], []
    for i in idx:
        t = int(rng.integers(0, H - h + 1))
        l = int(rng.integers(0, W - w + 1))
        g_crop = T[int(i), t:t + h, l:l + w]
        o_crop = torch.from_numpy(~paper_row_mask(h, w, rng))
        if aug == "flips":
            if rng.random() < 0.5:
                g_crop = torch.flip(g_crop, dims=[1])
                o_crop = torch.flip(o_crop, dims=[1])
            if rng.random() < 0.5:
                g_crop = torch.flip(g_crop, dims=[0])
                o_crop = torch.flip(o_crop, dims=[0])
        gts.append(g_crop)
        obs.append(o_crop)
    gt = torch.stack(gts)[:, None].to(dev, non_blocking=True)
    ob = torch.stack(obs)[:, None].to(dev, dtype=torch.float32, non_blocking=True)
    return gt, ob


def sample_batch_10recipe(groups, mgroups, rng: np.random.Generator, dev):
    """10-recipe mode: like train_102b.py, sample (image, recipe-mask) pairs with replacement from one
    shape group; random crop for 200x300 (no flips; the paper states no augmentation)."""
    keys = sorted(groups.keys())
    sizes = np.array([mgroups[k][0].shape[0] for k in keys], dtype=np.float64)
    k = keys[int(rng.choice(len(keys), p=sizes / sizes.sum()))]
    T = groups[k]
    M, img_of = mgroups[k]
    idx = rng.integers(0, M.shape[0], size=BATCH)
    H, W = T.shape[-2:]
    h, w = (H, W) if (H % 8 == 0 and W % 8 == 0) else CROP_200x300
    gts, obs = [], []
    for i in idx:
        t = int(rng.integers(0, H - h + 1))
        l = int(rng.integers(0, W - w + 1))
        gts.append(T[int(img_of[int(i)]), t:t + h, l:l + w])
        obs.append(~M[int(i), t:t + h, l:l + w])
    gt = torch.stack(gts)[:, None].to(dev, non_blocking=True)
    ob = torch.stack(obs)[:, None].to(dev, dtype=torch.float32, non_blocking=True)
    return gt, ob


# --------------------------------------------------------------------------- model & step

def build_model(seed: int, dev):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    m = AyarPartialCNN().to(dev)
    n = sum(p.numel() for p in m.parameters())
    if n != EXPECTED_N_PARAMS:
        raise RuntimeError(f"parameter count {n} != expected {EXPECTED_N_PARAMS} (Fig. S2b literal)")
    return m, n


def train_step(model, opt, gt, ob):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(gt * ob, ob)
    loss = ayar_loss(pred, gt)
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite loss {loss.item()}")
    loss.backward()
    opt.step()
    return float(loss.item()), pred


@torch.no_grad()
def predict_full(model, x01: np.ndarray, obs: np.ndarray, dev):
    """fp32 inference on one full image; returns prediction in [0,1]-units and the final updated mask."""
    xt = torch.from_numpy((x01 * obs).astype(np.float32))[None, None].to(dev)
    mt = torch.from_numpy(obs.astype(np.float32))[None, None].to(dev)
    xp, mp, H, W = pad_to_8(xt, mt)
    out, mo = model(xp, mp, return_mask=True)
    return out[0, 0, :H, :W].double().cpu().numpy(), mo[0, 0, :H, :W].cpu().numpy() > 0.5


def run_validation(model, val_set, evaluate_mod, dev):
    """Inner validation (paper mode): loss, organizer missing-pixel PSNR and full_PSNR, and the share
    of hole pixels whose final updated mask is 0."""
    model.eval()
    losses, psnr, fpsnr = [], [], []
    holes0 = 0
    holes = 0
    for v in val_set:
        pred01, mfin = predict_full(model, v["x01"], ~v["mask"], dev)
        p_t = torch.from_numpy(pred01.astype(np.float32))[None, None]
        g_t = torch.from_numpy(v["x01"].astype(np.float32))[None, None]
        losses.append(float(ayar_loss(p_t, g_t)))
        raw = pred01 * v["dmax"]
        pc, _ = clip_physical(raw, v["mask"], v["dmax"])
        rec = np.where(v["mask"], pc, v["gt"])
        met = evaluate_mod.compute_metrics(v["gt"], rec, mask=v["mask"])
        psnr.append(met["PSNR"])
        fpsnr.append(met["full_PSNR"])
        holes0 += int((v["mask"] & ~mfin).sum())
        holes += int(v["mask"].sum())
    model.train()
    return {
        "val_loss": float(np.mean(losses)),
        "val_PSNR": float(np.mean(psnr)),
        "val_full_PSNR": float(np.mean(fpsnr)),
        "val_hole_mask0_frac": holes0 / max(holes, 1),
    }


def save_ckpt(model, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": meta}, path)


# --------------------------------------------------------------------------- modes

def mode_overfit(args, items, imgs, dev, log):
    fold0 = next(f for f in args.man["folds"] if int(f["fold"]) == 0)
    tr = sorted(int(it["gidx"]) for it in items if it["sequence"] in set(fold0["train_sequences"]))
    rng = np.random.default_rng(7)
    sel = [g for g in tr if imgs[g][0].shape == (200, 300)][:BATCH]
    if len(sel) != BATCH:
        raise RuntimeError("overfit: not enough 200x300 fold-0 train images")
    h, w = CROP_200x300
    gt = torch.stack([torch.from_numpy(imgs[g][0][:h, :w]) for g in sel])[:, None].to(dev)
    ob = torch.stack([torch.from_numpy(~paper_row_mask(h, w, rng)) for _ in sel])[:, None].to(dev, dtype=torch.float32)
    model, n = build_model(args.seed, dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    with torch.no_grad():
        p0 = model(gt * ob, ob)
    zero0 = float((p0 == 0).float().mean())
    hist = []
    for s in range(200):
        loss, _ = train_step(model, opt, gt, ob)
        hist.append(loss)
        if s in (0, 9, 49, 99, 149, 199):
            log({"mode": "overfit", "step": s + 1, "loss": round(loss, 6)})
    ratio = hist[0] / hist[-1]
    res = {"mode": "overfit", "n_params": n, "init_zero_output_frac": round(zero0, 4), "loss_first": hist[0],
           "loss_last": hist[-1], "fall_ratio": ratio, "bar": 10.0, "pass": bool(ratio >= 10.0)}
    log(res)
    if ratio < 10.0:
        raise RuntimeError(f"OVERFIT CHECK FAILED: loss fell {ratio:.2f}x < 10x")
    print("OVERFIT CHECK PASS", flush=True)


def mode_train(args, items, imgs, dev, log, fold: int, masks10=None):
    fobj = next(f for f in args.man["folds"] if int(f["fold"]) == fold)
    te_seq = set(fobj["test_sequences"])
    tr_seq = set(fobj["train_sequences"])
    if te_seq & tr_seq:
        raise RuntimeError(f"fold {fold}: train/test sequence overlap")
    te_g = {int(it["gidx"]) for it in items if it["sequence"] in te_seq}
    counts = {}
    for it in items:
        counts[it["sequence"]] = counts.get(it["sequence"], 0) + 1

    val_seq = choose_val_sequences(sorted(tr_seq), counts) if args.mode == "paper" else []
    fit_seq = tr_seq - set(val_seq)
    fit_g = sorted(int(it["gidx"]) for it in items if it["sequence"] in fit_seq)
    val_g = sorted(int(it["gidx"]) for it in items if it["sequence"] in set(val_seq))
    if (set(fit_g) | set(val_g)) & te_g:
        raise RuntimeError(f"fold {fold}: a test-fold image entered training or validation")
    if set(fit_g) & set(val_g):
        raise RuntimeError(f"fold {fold}: fit/val overlap")
    if len(fit_g) + len(val_g) + len(te_g) != 590:
        raise RuntimeError(f"fold {fold}: image counts do not add to 590")

    # shape-grouped CPU tensors of the fit images ONLY
    groups, gidx_of = {}, {}
    for g in fit_g:
        x = imgs[g][0]
        groups.setdefault(x.shape, []).append(torch.from_numpy(x))
        gidx_of.setdefault(x.shape, []).append(g)
    groups = {k: torch.stack(v) for k, v in groups.items()}
    mgroups = None
    n_samples = len(fit_g)
    if args.mode == "10recipe":
        mgroups = {}
        for shp, gl in gidx_of.items():
            M = np.concatenate([masks10[g] for g in gl], axis=0)
            img_of = np.repeat(np.arange(len(gl)), len(hg.OFFICIAL_RECIPES))
            mgroups[shp] = (torch.from_numpy(M), img_of)
        n_samples = len(fit_g) * len(hg.OFFICIAL_RECIPES)
    steps_per_epoch = max(1, math.ceil(n_samples / BATCH))

    val_set = []
    lin_val = None
    if args.mode == "paper":
        lin_psnr = []
        for g in val_g:
            x01, dmax = imgs[g]
            H, W = x01.shape
            m = paper_row_mask(H, W, np.random.default_rng(VAL_MASK_SEED_BASE + g), 0.30, 0.30)
            gt = x01.astype(np.float64) * dmax
            val_set.append({"gidx": g, "x01": x01, "dmax": dmax, "gt": gt, "mask": m})
            y_in = np.where(m, 0.0, gt)
            lin, _ = clip_physical(linear_2d(y_in, m), m, dmax)
            lin_psnr.append(args.evaluate.compute_metrics(gt, np.where(m, lin, gt), mask=m)["PSNR"])
        lin_val = float(np.mean(lin_psnr))

    model, n_params = build_model(args.seed, dev)
    init_hash = state_dict_sha256(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=LR)  # [assumed] Adam(0.9, 0.999), constant lr
    rng = np.random.default_rng(1000 * (fold + 1) + args.seed)
    torch.backends.cudnn.benchmark = True
    model.train()

    step_budget = args.step_budget.get(fold) if args.step_budget else None
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    head = {"mode": args.mode, "aug": args.aug, "fold": fold, "n_fit_imgs": len(fit_g), "n_val_imgs": len(val_g),
            "n_test_imgs": len(te_g), "val_sequences": sorted(val_seq), "fit_sequences": sorted(fit_seq),
            "test_sequences": sorted(te_seq), "n_samples": n_samples, "steps_per_epoch": steps_per_epoch,
            "n_params": n_params, "init_hash": init_hash, "lr": LR, "batch": BATCH, "budget_s": args.budget_s,
            "step_budget": step_budget, "started_utc": started_utc,
            "test_images_seen": 0, "val_linear_PSNR": lin_val}
    log(head)

    t0 = time.perf_counter()
    step = 0
    acc, acc_n = 0.0, 0

    planned = steps_per_epoch * args.max_epochs
    if args.mode == "paper":
        val_hist = []
        v = run_validation(model, val_set, args.evaluate, dev)
        rec = {"step": 0, "elapsed_s": round(time.perf_counter() - t0, 1), "train_loss": None, **v}
        val_hist.append(rec)
        log(rec)
    while True:
        if args.mode == "paper":
            gt, ob = sample_batch_paper(groups, rng, dev, aug=args.aug)
        else:
            gt, ob = sample_batch_10recipe(groups, mgroups, rng, dev)
        loss, _ = train_step(model, opt, gt, ob)
        step += 1
        acc += loss
        acc_n += 1
        if args.mode == "10recipe":
            # Budget: same 300 s per fold and 30-epoch cap as train_102b.py, but enforced as a hard
            # wall-clock stop. train_102b.py extrapolated a step count from the first 30 steps; here
            # those steps ran at 285 ms/step (cuDNN autotuning) against ~125 ms/step afterwards, so the
            # extrapolation would have stopped near 130 s (audit finding B2 is about this mechanism).
            if step == 30:
                torch.cuda.synchronize()
                t_w = time.perf_counter() - t0
                log({"timing_steps": 30, "timing_s": round(t_w, 2), "ms_per_step": round(t_w / 30 * 1e3, 1),
                     "planned_steps_30_epochs": planned})
            if step_budget is not None:
                done = step >= step_budget
            else:
                done = (time.perf_counter() - t0 >= args.budget_s) or step >= planned
            if step % steps_per_epoch == 0 or done:
                log({"step": step, "epoch": round(step / steps_per_epoch, 3),
                     "elapsed_s": round(time.perf_counter() - t0, 1), "train_loss": acc / acc_n})
                acc, acc_n = 0.0, 0
            if done:
                break
        else:
            if step % args.val_every == 0:
                v = run_validation(model, val_set, args.evaluate, dev)
                rec = {"step": step, "elapsed_s": round(time.perf_counter() - t0, 1), "train_loss": acc / acc_n, **v}
                val_hist.append(rec)
                log(rec)
                acc, acc_n = 0.0, 0
            if step_budget is not None:
                if step >= step_budget:
                    break
            elif time.perf_counter() - t0 >= args.budget_s:
                break
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    torch.backends.cudnn.benchmark = False

    meta = dict(head)
    meta.update({"steps_completed": step, "epochs_completed": round(step / steps_per_epoch, 3),
                 "elapsed_s": round(elapsed, 2), "selection": "last step (no selection)",
                 "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    if args.mode == "paper":
        if val_hist[-1]["step"] != step:
            v = run_validation(model, val_set, args.evaluate, dev)
            rec = {"step": step, "elapsed_s": round(time.perf_counter() - t0, 1),
                   "train_loss": (acc / acc_n) if acc_n else None, **v}
            val_hist.append(rec)
            log(rec)
        # pass criteria (blueprint 5.3 step 5)
        s80 = 0.8 * step
        ref = min((r for r in val_hist if r["step"] <= s80), key=lambda r: abs(r["step"] - s80))
        last = val_hist[-1]
        rel = (last["val_loss"] - ref["val_loss"]) / ref["val_loss"]
        meta["convergence"] = {
            "ref_step_80pct": ref["step"], "ref_val_loss": ref["val_loss"], "last_val_loss": last["val_loss"],
            "rel_change_last20pct": rel,
            "c1_plateau_abs_rel_change_lt_1pct": bool(abs(rel) < 0.01),
            "c1_non_increasing_within_1pct": bool(rel < 0.01),
            "c2_val_PSNR_beats_linear": bool(last["val_PSNR"] > lin_val),
            "val_PSNR_last": last["val_PSNR"], "val_linear_PSNR": lin_val,
            "c3_hole_mask0_frac_zero": bool(last["val_hole_mask0_frac"] == 0.0),
            "c4_no_nan": True,
        }
    meta["post_hash"] = state_dict_sha256(model.state_dict())
    ck = Path(args.weights_dir) / f"ayar_faithful_{args.mode}_fold_{fold}.pt"
    save_ckpt(model, ck, meta)
    log({"saved": str(ck), "final": {k: meta[k] for k in ("steps_completed", "epochs_completed", "elapsed_s", "finished_utc")}})
    if args.mode == "paper":
        log({"convergence": meta["convergence"]})
    del model, opt
    torch.cuda.empty_cache()
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("overfit", "paper", "10recipe"))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--starter-kit", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--budget-s", type=float, default=300.0)
    ap.add_argument("--steps-per-fold", default=None,
                    help="fold:steps,... equal-optimizer-step budget; replaces --budget-s")
    ap.add_argument("--aug", default="none", choices=("none", "flips"),
                    help="paper-mode per-sample augmentation (default: none)")
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=102)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.mode != "paper" and args.aug != "none":
        raise ValueError("--aug is only supported in paper mode")
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    dev = torch.device("cuda")
    folds = [int(f) for f in args.folds.split(",")]
    args.step_budget = None
    if args.steps_per_fold:
        args.step_budget = {int(a): int(b) for a, b in (x.split(":") for x in args.steps_per_fold.split(","))}
        if set(folds) - set(args.step_budget):
            raise ValueError(f"--steps-per-fold has no entry for folds {sorted(set(folds) - set(args.step_budget))}")
        if any(v <= 0 for v in args.step_budget.values()):
            raise ValueError(f"--steps-per-fold counts must be > 0: {args.step_budget}")

    sp = Path(args.split_manifest)
    if sha256_file(sp) != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("split manifest SHA-256 mismatch")
    args.man = json.loads(sp.read_text())
    items = args.man["items"]
    if len(items) != 590:
        raise RuntimeError("expected 590 items")
    _, args.evaluate = hg.load_organizer(args.starter_kit)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    imgs = load_images(items, Path(args.data_dir))

    if args.mode == "overfit":
        lp = log_dir / "overfit_check.jsonl"
        fh = open(lp, "w")

        def log(d):
            fh.write(json.dumps(d) + "\n")
            fh.flush()
            print(json.dumps(d), flush=True)
        mode_overfit(args, items, imgs, dev, log)
        fh.close()
        return 0

    masks10 = None
    if args.mode == "10recipe":
        t = time.perf_counter()
        shapes = {g: imgs[g][0].shape for g in imgs}
        masks10 = build_10recipe_masks(sorted(imgs), shapes, args.starter_kit, min(args.workers, 8))
        print(json.dumps({"masks10_built": len(masks10), "seconds": round(time.perf_counter() - t, 1)}), flush=True)

    metas = []
    for fold in folds:
        lp = log_dir / f"train_{args.mode}_fold_{fold}.jsonl"
        fh = open(lp, "w")

        def log(d, _fh=fh):
            _fh.write(json.dumps(d) + "\n")
            _fh.flush()
            print(json.dumps(d), flush=True)
        metas.append(mode_train(args, items, imgs, dev, log, fold, masks10))
        fh.close()
    hashes = {m["init_hash"] for m in metas}
    if len(hashes) != 1:
        raise RuntimeError(f"init hashes differ across folds: {hashes}")
    (log_dir / f"train_{args.mode}_summary.json").write_text(json.dumps(metas, indent=2))
    print(f"DONE {args.mode}: folds {[m['fold'] for m in metas]} init {next(iter(hashes))[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
