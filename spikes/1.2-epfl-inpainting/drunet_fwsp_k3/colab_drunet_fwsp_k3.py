#!/usr/bin/env python3
"""Challenge 1.2 (EPFL Fill the Gaps): Stage-1 physics base + pretrained 1-channel DRUNet Stage 2
+ 1-3 step per-image analytic FWSP readout adaptation, under strict K=3 sequence-grouped K-fold.

Runs on one Colab GPU VM. Every fold k starts from the same non-microscopy pretrained
DRUNet grayscale checkpoint (deepinv/drunet `drunet_gray.pth`, DPIR weights), is fine-tuned on
the 2 training folds only for a fixed budget (no early stopping, no test-based selection), and is
evaluated on its held-out fold with the 5 official `scar.py` mask recipes.

Pipeline per (image y, mask M; True = missing):
  0. y_in = where(M, 0, y)                         (entry sanitisation, == scar.py fill="black")
  1. Stage 1: gated Kalman-RTS (kalman_rts.py)  -> y_base, posterior std
     normalise with observed-pixel min/max: x = (y_base - lo) / rng, s = clip(std / rng, 0, 0.2)
  2. Stage 2: D = DRUNet(x, s)  (per-pixel noise-level map); residual = D - x
     y_hat = where(M, lo + rng * clip(x + residual, 0, 1), y_in)
  3. FWSP (per image, CPU): hold out whole observed rows `cal` (inside ~M), rerun 1+2 with M|cal,
     fit dW on the readout conv `m_tail` (64->1, 3x3) by retention-protected ridge
     dW = P u,  u = (P H^T H P + lam I)^-1 P H^T r   (iterated 1-3 times on the remaining residual)
     where H = 3x3x64 readout patches at cal pixels, r = y_cal - D_cal, and P projects onto the
     null space of the fold's TRAIN-feature covariance (AlphaEdit-style retention protection).
     Do-no-harm gate: 2-way row-split CV inside cal; dW is kept only if both halves improve.
     dW is applied functionally (F.conv2d on cached readout features); the module is never mutated.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kalman_rts import kalman_rts_reconstruct_2d  # noqa: E402

RECIPES: dict[str, list] = {  # identical to make_benchmark.TEST_MASK_RECIPES (official scar.py primitives)
    "undersampled_2x": [("regular_rows", {"interval": 2})],
    "undersampled_4x": [("regular_rows", {"interval": 4, "keep_every": True})],
    "random_rows_50": [("random_rows", {"fraction": 0.50})],
    "random_rows_75": [("random_rows", {"fraction": 0.75})],
    "line_gaps": [
        ("random_rows", {"fraction": 0.10}),
        ("lines", {"orientation": "horizontal", "n_lines": 15, "thickness": 3}),
    ],
}
RECIPE_NAMES = list(RECIPES)
EVAL_SEED = 42            # eval mask seed = 42 + gidx*100 + recipe_idx (same formula as make_benchmark)
TRAIN_SEED = 10_000_000   # training masks use a disjoint seed range
SIG_MAX = 0.2
DRUNET_URL = "https://huggingface.co/deepinv/drunet/resolve/main/drunet_gray.pth?download=true"
# FWSP hyper-parameters: fixed a priori (not tuned on any test fold)
FWSP_LAM_REL = 1e-2
FWSP_NULL_TAU = 1e-3
FWSP_STEPS = (1, 2, 3)

LOG_F = None


def emit(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG_F is not None:
        LOG_F.write(line + "\n")
        LOG_F.flush()


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- Stage 1 (CPU, multiprocess)
def holdout_rows(obs: np.ndarray) -> np.ndarray:
    """Self-masked calibration holdout strictly inside observed pixels (row branch of
    method._build_holdout_mask): every 4th mostly-observed row, skipping 2 at each end."""
    row_frac = obs.mean(axis=1)
    good = np.flatnonzero(row_frac > 0.7)
    cal = np.zeros_like(obs, dtype=bool)
    if good.size >= 6:
        rows = good[2:-2:4]
        cal[rows, :] = obs[rows, :]
    return cal


def stage1(y: np.ndarray, mask: np.ndarray):
    """y may hold anything (incl. NaN) at masked pixels; only observed pixels are used."""
    y_in = np.where(mask, 0.0, y)
    t0 = time.perf_counter()
    rec, std = kalman_rts_reconstruct_2d(y_in, mask)
    ms = (time.perf_counter() - t0) * 1e3
    o = y_in[~mask]
    lo = float(o.min())
    rng = float(o.max() - lo) or 1.0
    x = ((rec - lo) / rng).astype(np.float32)
    s = np.clip(std / rng, 0.0, SIG_MAX).astype(np.float32)
    return y_in, rec, x, s, lo, rng, ms


def make_mask(scar, shape, recipe_idx, seed):
    return scar.make_mask(shape, RECIPES[RECIPE_NAMES[recipe_idx]], seed=seed)


_W = {}


def _pool_init(pack_path, scar_path):
    _W["pack"] = np.load(pack_path)
    _W["scar"] = load_module(scar_path, "official_scar")


def _stage1_job(job):
    gidx, kind, j = job
    y = _W["pack"][f"img_{gidx:03d}"].astype(np.float64)
    scar = _W["scar"]
    if kind == "eval":
        mask = make_mask(scar, y.shape, j, EVAL_SEED + gidx * 100 + j)
    else:
        mask = make_mask(scar, y.shape, j % len(RECIPE_NAMES), TRAIN_SEED + gidx * 100 + j)
    y_in, rec, x, s, lo, rng, ms = stage1(y, mask)
    out = {"gidx": gidx, "kind": kind, "j": j, "mask": mask, "x": x, "s": s, "lo": lo, "rng": rng, "ms": ms}
    if kind == "eval":
        out["rec"] = rec.astype(np.float32)
        cal = holdout_rows(~mask)
        _, _, xc, sc, _, _, msc = stage1(y, mask | cal)
        out.update(cal=cal, xc=xc, sc=sc, ms_cal=msc)
    return out


def _metrics_job(job):
    from metrics_utils import compute_metrics
    gidx, j, gt, mask, recons = job
    res = []
    for name, rec in recons.items():
        m = compute_metrics(gt, rec, mask)
        res.append({"gidx": gidx, "recipe": RECIPE_NAMES[j], "method": name,
                    "psnr_missing": m["PSNR"], "psnr_full": m["full_PSNR"],
                    "ssim_missing": m["SSIM"], "ssim_full": m["full_SSIM"],
                    "spectrum_error": m["spectrum_error"], "mae_missing": m["MAE"],
                    "mse_missing": m["MSE"], "mse_full": m["full_MSE"],
                    "data_range": float(np.nanmax(gt) - np.nanmin(gt)) or 1.0})
    return res


# ---------------------------------------------------------------- main
def main() -> int:
    global LOG_F
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--scar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-train-masks", type=int, default=6)
    ap.add_argument("--w-psd", type=float, default=0.1)
    ap.add_argument("--w-grad", type=float, default=1.0)
    ap.add_argument("--n-nan-test", type=int, default=10)
    ap.add_argument("--fold-train-budget-s", type=float, default=900.0,
                    help="fixed wall-time training budget per fold: after a 30-step constant-lr warm-up the step time is "
                         "measured and total steps = min(epochs*steps_per_epoch, steps that fit the budget)")
    ap.add_argument("--workers", type=int, default=8, help="CPU worker processes (Stage 1 + metrics)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    LOG_F = open(out / "run.log", "a")
    pack = np.load(args.pack)
    man = json.loads(str(pack["manifest_json"]))
    items = man["items"]
    n_cpu = min(args.workers, os.cpu_count() or 2)

    # ---- fold sets + hard zero-leakage asserts
    folds = {}
    for f in man["folds"]:
        k = f["fold"]
        te_seq, tr_seq = set(f["test_sequences"]), set(f["train_sequences"])
        assert te_seq & tr_seq == set(), f"fold {k} sequence overlap"
        te = [x["gidx"] for x in items if x["sequence"] in te_seq]
        tr = [x["gidx"] for x in items if x["sequence"] in tr_seq]
        assert set(te) & set(tr) == set() and len(te) + len(tr) == len(items)
        assert all(items[g]["fold"] == k for g in te) and all(items[g]["fold"] != k for g in tr)
        if args.smoke:
            te, tr = te[:: max(1, len(te) // 3)][:3], tr[:: max(1, len(tr) // 12)][:12]
        folds[k] = {"test": te, "train": tr}
    emit(f"folds: " + ", ".join(f"k={k} test={len(v['test'])} train={len(v['train'])}" for k, v in folds.items()))

    # ---- Stage 1 for all needed cases, before any CUDA init (fork-safe)
    need = sorted({g for v in folds.values() for g in v["test"] + v["train"]})
    jobs = [(g, "eval", j) for g in need for j in range(len(RECIPE_NAMES))]
    jobs += [(g, "train", j) for g in need for j in range(args.n_train_masks)]
    ctx = mp.get_context("fork")
    pool = ctx.Pool(n_cpu, initializer=_pool_init, initargs=(args.pack, args.scar))
    t0 = time.time()
    S1 = {}
    for i, r in enumerate(pool.imap_unordered(_stage1_job, jobs, chunksize=4)):
        S1[(r["gidx"], r["kind"], r["j"])] = r
        if (i + 1) % 1000 == 0:
            emit(f"stage1 {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)")
    emit(f"stage1 done: {len(jobs)} Kalman-RTS cases (+self-mask) in {time.time() - t0:.0f}s on {n_cpu} CPUs")

    # ---- torch / DRUNet
    import torch
    import torch.nn.functional as F
    from deepinv.models import DRUNet
    import deepinv

    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    ck_path = out / "drunet_gray.pth"
    if not ck_path.exists():
        urllib.request.urlretrieve(DRUNET_URL, ck_path)
    ck_sha = sha256_file(ck_path)
    ck_sd = torch.load(ck_path, map_location="cpu", weights_only=True)
    header = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "deepinv": deepinv.__version__,
              "drunet_url": DRUNET_URL, "drunet_sha256": ck_sha, "n_cpu": n_cpu, "args": vars(args),
              "pack_sha256": sha256_file(args.pack), "fwsp": {"lam_rel": FWSP_LAM_REL, "null_tau": FWSP_NULL_TAU,
              "steps": FWSP_STEPS}, "sig_max": SIG_MAX}
    (out / "run_header.json").write_text(json.dumps(header, indent=2))
    emit(f"header: {json.dumps(header)}")

    def sd_hash(model) -> str:
        h = hashlib.sha256()
        for k, v in sorted(model.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()

    def fresh_model():
        m = DRUNet(in_channels=1, out_channels=1, pretrained=None)
        m.load_state_dict(ck_sd, strict=True)
        return m.to(dev)

    pre_hash = sd_hash(fresh_model())

    def pad8(t):
        H, W = t.shape[-2:]
        ph, pw = (-H) % 8, (-W) % 8
        return F.pad(t, (0, pw, 0, ph), mode="reflect") if (ph or pw) else t

    # radial PSD matrix cache (matches evaluate.py spectrum_error up to binning)
    rad_cache = {}

    def radial_w(H, W):
        if (H, W) not in rad_cache:
            fy = torch.fft.fftfreq(H, device=dev) * H
            fx = torch.fft.fftfreq(W, device=dev) * W
            r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2).long().reshape(-1)
            nb = max(1, min(H, W) // 2 - 1)
            w = torch.zeros(H * W, nb, device=dev)
            for b in range(nb):
                m = r == (b + 1)
                w[m, b] = 1.0 / max(int(m.sum()), 1)
            rad_cache[(H, W)] = w
        return rad_cache[(H, W)]

    def psd_loss(a, b):
        B, _, H, W = a.shape
        fa = torch.fft.fft2((a - a.mean((-2, -1), keepdim=True)).float())
        fb = torch.fft.fft2((b - b.mean((-2, -1), keepdim=True)).float())
        w = radial_w(H, W)
        pa = (fa.abs() ** 2).reshape(B, -1) @ w
        pb = (fb.abs() ** 2).reshape(B, -1) @ w
        eps = (1e-12 * pb.amax(1, keepdim=True).clamp(min=1e-30)).detach()
        return (torch.log10(pa + eps) - torch.log10(pb + eps)).abs().mean()

    def grad_loss(a, b):
        return ((a[..., 1:, :] - a[..., :-1, :]) - (b[..., 1:, :] - b[..., :-1, :])).abs().mean() + \
               ((a[..., :, 1:] - a[..., :, :-1]) - (b[..., :, 1:] - b[..., :, :-1])).abs().mean()

    feat_box = {}

    def tail_hook(mod, inp):
        feat_box["f"] = inp[0]

    @torch.no_grad()
    def forward_eval(model, x, s):
        """Deterministic fp32 forward; returns (D cropped [H,W] np, padded readout features [64,Hp,Wp] cpu)."""
        H, W = x.shape
        inp = torch.from_numpy(np.stack([x, s])[None]).to(dev)
        inp = pad8(inp)
        h = model.m_tail.register_forward_pre_hook(tail_hook)
        try:
            d = model.forward_unet(inp)
        finally:
            h.remove()
        f = feat_box.pop("f")[0].float().cpu()
        return d[0, 0, :H, :W].float().cpu().numpy().astype(np.float64), f

    def readout(f, w, H, W):
        """Functional readout conv on cached features (same op as m_tail)."""
        return F.conv2d(f[None], w, padding=1)[0, 0, :H, :W].double().numpy()

    def cal_patches(f, cal):
        """Rows of 3x3x64 readout patches at cal pixels -> H matrix (n_cal, 576), pixel index list."""
        fp = F.pad(f[None], (1, 1, 1, 1))[0]  # conv zero padding of m_tail
        rows = np.flatnonzero(cal.any(axis=1))
        Hs, idx = [], []
        W = cal.shape[1]
        for r in rows:
            strip = fp[:, r:r + 3, :]                                     # (64, 3, Wp+2)
            u = F.unfold(strip[None], kernel_size=3)[0]                   # (576, Wp)
            cols = np.flatnonzero(cal[r])
            Hs.append(u[:, cols].T.double().numpy())
            idx.extend([(r, c) for c in cols])
        return np.concatenate(Hs, 0), np.array(idx)

    def fwsp_fit(Hm, r, P, steps):
        PHt = P @ Hm.T
        G = PHt @ Hm @ P
        lam = FWSP_LAM_REL * max(np.trace(G) / G.shape[0], 1e-12)
        G = G + lam * np.eye(G.shape[0])
        cho = np.linalg.cholesky(G)
        delta = np.zeros(Hm.shape[1])
        for _ in range(steps):
            rhs = PHt @ (r - Hm @ delta)
            u = np.linalg.solve(cho.T, np.linalg.solve(cho, rhs))
            delta = delta + P @ u
        return delta

    def fwsp_case(fc, f_real, cal, xc_D, x_true_n, P, theta_vec, H, W):
        """Per-image FWSP for steps 1..3 on CPU. Returns {steps: (D_adapted, accepted, ms)}."""
        t0 = time.perf_counter()
        Hm, idx = cal_patches(fc, cal)
        r = x_true_n[idx[:, 0], idx[:, 1]] - xc_D[idx[:, 0], idx[:, 1]]
        rows = np.unique(idx[:, 0])
        a_rows = set(rows[0::2].tolist())
        in_a = np.array([rr in a_rows for rr in idx[:, 0]])
        t_shared = time.perf_counter() - t0
        res = {}
        for st in FWSP_STEPS:
            t1 = time.perf_counter()
            ok = bool(in_a.any() and (~in_a).any())
            if ok:
                for fit_sel, ev_sel in ((in_a, ~in_a), (~in_a, in_a)):
                    d = fwsp_fit(Hm[fit_sel], r[fit_sel], P, st)
                    before = float(np.mean(r[ev_sel] ** 2))
                    after = float(np.mean((r[ev_sel] - Hm[ev_sel] @ d) ** 2))
                    ok = ok and after < before
            if ok:
                d = fwsp_fit(Hm, r, P, st)
                w = torch.from_numpy(theta_vec + d).float().view(1, 64, 3, 3)
                D_new = readout(f_real, w, H, W)
            else:
                D_new = None
            res[st] = (D_new, ok, (t_shared + time.perf_counter() - t1) * 1e3)
        return res

    def compose(y_in, mask, x, D, lo, rng):
        """Missing pixels from x + residual (residual = D - x); observed pixels kept exactly."""
        pred = lo + rng * np.clip(x + (D - x), 0.0, 1.0)
        return np.where(mask, pred, y_in)

    def build_train_tensors(train_g):
        groups = {}
        for g in train_g:
            y = pack[f"img_{g:03d}"].astype(np.float64)
            for j in range(args.n_train_masks):
                r = S1[(g, "train", j)]
                gt_n = ((y - r["lo"]) / r["rng"]).astype(np.float32)
                groups.setdefault(y.shape, []).append(np.stack([r["x"], r["s"], r["mask"].astype(np.float32), gt_n]))
        return {shp: torch.from_numpy(np.stack(v)).to(dev) for shp, v in groups.items()}

    def train_fold(model, train_g, k):
        data = build_train_tensors(train_g)
        shapes = list(data)
        sizes = np.array([data[s].shape[0] for s in shapes], dtype=np.float64)
        n_total = int(sizes.sum())
        steps_per_epoch = max(1, math.ceil(n_total / args.bs))
        total = steps_per_epoch * args.epochs if not args.smoke else 10
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
        warm = min(30, total)
        sched = None
        rng_np = np.random.default_rng(1000 + k)
        torch.backends.cudnn.benchmark = True
        model.train()
        c = args.crop
        log, acc = [], torch.zeros(4, device=dev)
        # native bf16 needs sm_80+; T4 (sm_75) reports bf16 "supported" but emulates it slowly
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)  # T4: fp16 + loss scaling
        t0 = time.time()
        step = -1
        while step + 1 < total:
            step += 1
            si = rng_np.choice(len(shapes), p=sizes / sizes.sum())
            T = data[shapes[si]]
            N, _, Hh, Ww = T.shape
            idx = torch.from_numpy(rng_np.integers(0, N, args.bs)).to(dev)
            t, l = int(rng_np.integers(0, Hh - c + 1)), int(rng_np.integers(0, Ww - c + 1))
            b = T[idx, :, t:t + c, l:l + c]
            if rng_np.random() < 0.5:
                b = b.flip(-1)
            if rng_np.random() < 0.5:
                b = b.flip(-2)
            x, s, m, gt = b[:, 0:1], b[:, 1:2], b[:, 2:3], b[:, 3:4]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                D = model.forward_unet(torch.cat([x, s], 1))
            D = D.float()
            comp = torch.where(m > 0.5, D, x)
            l1 = ((D - gt).abs() * m).sum() / m.sum().clamp(min=1.0)
            lp = psd_loss(comp, gt)
            lg = grad_loss(comp, gt)
            loss = l1 + args.w_psd * lp + args.w_grad * lg
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            if step + 1 == warm and not args.smoke:
                torch.cuda.synchronize()
                t_w = time.time() - t0
                per_step = t_w / warm
                fit = warm + int(max(0.0, args.fold_train_budget_s - t_w) / max(per_step, 1e-6))
                planned = total
                total = max(warm + 1, min(total, fit))
                emit(f"fold {k}: warm-up {warm} steps {t_w:.1f}s ({per_step:.3f}s/step); total steps {planned} -> {total}")
            if step + 1 == warm:
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total - warm), eta_min=args.lr * 0.01)
            acc += torch.stack([loss.detach(), l1.detach(), lp.detach(), lg.detach()])
            if (step + 1) % steps_per_epoch == 0 or step + 1 == total:
                n = (step % steps_per_epoch) + 1
                v = (acc / n).tolist()   # one GPU sync per epoch
                acc.zero_()
                log.append({"epoch": len(log) + 1, "step": step + 1, "loss": v[0], "l1_missing": v[1],
                            "psd": v[2], "grad": v[3], "elapsed_s": time.time() - t0})
                emit(f"fold {k} epoch {len(log)}/{args.epochs} step {step + 1}/{total} loss={v[0]:.4f} "
                     f"l1={v[1]:.4f} psd={v[2]:.4f} grad={v[3]:.4f} ({time.time() - t0:.0f}s)")
        model.eval()
        torch.backends.cudnn.benchmark = False
        del data
        torch.cuda.empty_cache()
        return {"amp_dtype": str(amp_dtype), "epochs_completed": (step + 1) / steps_per_epoch, "n_train_samples": n_total, "steps": total, "steps_per_epoch": steps_per_epoch,
                "train_time_s": time.time() - t0, "log": log}

    @torch.no_grad()
    def null_projector(model, train_g):
        """Retention keys = readout patches of the fold's TRAIN cases at missing pixels."""
        rng_np = np.random.default_rng(7)
        C = np.zeros((576, 576))
        n = 0
        for g in train_g[:: max(1, len(train_g) // 48)][:48]:
            r = S1[(g, "train", 0)]
            _, f = forward_eval(model, r["x"], r["s"])
            fp = F.pad(f[None], (1, 1, 1, 1))
            u = F.unfold(fp, 3)[0]                              # (576, Hp*Wp)
            Hp, Wp = f.shape[1:]
            mfull = np.zeros((Hp, Wp), bool)
            mfull[:r["mask"].shape[0], :r["mask"].shape[1]] = r["mask"]
            cols = np.flatnonzero(mfull.ravel())
            cols = rng_np.choice(cols, min(400, cols.size), replace=False)
            K = u[:, cols].double().numpy()
            C += K @ K.T
            n += K.shape[1]
        C /= max(n, 1)
        ev, V = np.linalg.eigh(C)
        null = ev < FWSP_NULL_TAU * ev.max()
        P = V[:, null] @ V[:, null].T
        return P, int(null.sum()), int(n)

    def deterministic(on: bool):
        torch.backends.cudnn.deterministic = on
        torch.backends.cuda.matmul.allow_tf32 = not on
        torch.backends.cudnn.allow_tf32 = not on

    def full_pipeline(model, P, theta_vec, y, mask):
        """Whole per-image path from raw input (used by the NaN-poisoning test)."""
        y_in, rec, x, s, lo, rng, _ = stage1(y, mask)
        cal = holdout_rows(~mask)
        _, _, xc, sc, _, _, _ = stage1(y, mask | cal)
        H, W = mask.shape
        _, f = forward_eval(model, x, s)
        Dc, fc = forward_eval(model, xc, sc)
        theta_w = torch.from_numpy(theta_vec).float().view(1, 64, 3, 3)
        D0 = readout(f, theta_w, H, W)
        xc_D = readout(fc, theta_w, H, W)
        x_true_n = (y_in - lo) / rng
        fr = fwsp_case(fc, f, cal, xc_D, x_true_n, P, theta_vec, H, W)
        outs = {"stage1": rec, "drunet_ft": compose(y_in, mask, x, D0, lo, rng)}
        for st, (Dn, ok, _) in fr.items():
            outs[f"fwsp_{st}"] = compose(y_in, mask, x, Dn if ok else D0, lo, rng)
        return outs

    summary = {"header": header, "pretrained_state_hash": pre_hash, "folds": {}}
    deterministic(True)
    for k in sorted(folds):
        fk = folds[k]
        fdir = out / f"fold_{k}"
        fdir.mkdir(exist_ok=True)
        model = fresh_model()
        init_hash = sd_hash(model)
        assert init_hash == pre_hash, f"fold {k} did not start from the pretrained checkpoint"
        emit(f"fold {k}: init state hash == pretrained hash ({init_hash[:16]}), ckpt sha256 {ck_sha[:16]}")

        # ---- zero-shot pretrained DRUNet on this fold's test cases
        deterministic(True)
        model.eval()
        zs = {}
        for g in fk["test"]:
            for j in range(len(RECIPE_NAMES)):
                r = S1[(g, "eval", j)]
                D, _ = forward_eval(model, r["x"], r["s"])
                zs[(g, j)] = D

        # ---- fine-tune on Train_k only
        deterministic(False)
        tinfo = train_fold(model, fk["train"], k)
        deterministic(True)
        post_hash = sd_hash(model)
        theta = model.m_tail.weight.detach().clone()
        theta_vec = theta.view(-1).double().cpu().numpy()
        P, null_dim, n_keys = null_projector(model, fk["train"])
        emit(f"fold {k}: trained {tinfo['steps']} steps in {tinfo['train_time_s']:.0f}s; null-space dim {null_dim}/576 from {n_keys} train keys")
        torch.save({kk: v.half().cpu() for kk, v in model.state_dict().items()}, fdir / f"drunet_fold_{k}_fp16.pt")

        # ---- evaluate held-out fold
        jobs_m, rows, timing, gate = [], [], [], {st: 0 for st in FWSP_STEPS}
        reset_checks = 0
        max_gpu_cpu_diff = 0.0
        for g in fk["test"]:
            y = pack[f"img_{g:03d}"].astype(np.float64)
            for j in range(len(RECIPE_NAMES)):
                r = S1[(g, "eval", j)]
                mask, x, lo, rng = r["mask"], r["x"], r["lo"], r["rng"]
                H, W = mask.shape
                y_in = np.where(mask, 0.0, y)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                Dg, f = forward_eval(model, x, r["s"])
                Dc, fc = forward_eval(model, r["xc"], r["sc"])
                t_gpu = (time.perf_counter() - t0) * 1e3
                D0 = readout(f, theta.float().cpu(), H, W)
                max_gpu_cpu_diff = max(max_gpu_cpu_diff, float(np.abs(D0 - Dg).max()))
                xc_D = readout(fc, theta.float().cpu(), H, W)
                fr = fwsp_case(fc, f, r["cal"], xc_D, (y_in - lo) / rng, P, theta_vec, H, W)
                recons = {"stage1": r["rec"].astype(np.float64),
                          "drunet_zeroshot": compose(y_in, mask, x, zs[(g, j)], lo, rng),
                          "drunet_ft": compose(y_in, mask, x, D0, lo, rng)}
                trow = {"gidx": g, "recipe": RECIPE_NAMES[j], "stage1_ms": r["ms"], "drunet_2fwd_gpu_ms": t_gpu}
                for st, (Dn, ok, ms) in fr.items():
                    recons[f"fwsp_{st}"] = compose(y_in, mask, x, Dn if ok else D0, lo, rng)
                    gate[st] += int(ok)
                    trow[f"fwsp_{st}_cpu_ms"] = ms
                    trow[f"fwsp_{st}_accepted"] = ok
                timing.append(trow)
                # weight reset verification: module readout still equals theta_k
                assert torch.equal(model.m_tail.weight, theta), "readout weights drifted"
                reset_checks += 1
                jobs_m.append((g, j, y, mask, recons))
                if len(jobs_m) >= 240:  # flush metrics in chunks to bound RAM
                    for res in pool.imap(_metrics_job, jobs_m, chunksize=4):
                        rows.extend(res)
                    jobs_m = []
        assert sd_hash(model) == post_hash, f"fold {k}: model state changed during evaluation"
        emit(f"fold {k}: eval forward+FWSP done for {len(timing)} cases; gate accepts {gate}; "
             f"max |GPU forward - CPU readout| = {max_gpu_cpu_diff:.2e}")
        for res in pool.imap(_metrics_job, jobs_m, chunksize=4):
            rows.extend(res)
        del jobs_m

        # ---- NaN-poisoning leak test (full pipeline from raw input)
        nan_res = []
        test_cases = [(g, j) for g in fk["test"] for j in range(len(RECIPE_NAMES))]
        pick = test_cases[:: max(1, len(test_cases) // args.n_nan_test)][: args.n_nan_test]
        for g, j in pick:
            y = pack[f"img_{g:03d}"].astype(np.float64)
            mask = S1[(g, "eval", j)]["mask"]
            yp = y.copy()
            yp[mask] = np.nan
            n_nan = int(np.isnan(yp).sum())
            assert n_nan == int(mask.sum()) > 0
            a = full_pipeline(model, P, theta_vec, y, mask)
            b = full_pipeline(model, P, theta_vec, yp, mask)
            diffs = {kk: float(np.max(np.abs(a[kk] - b[kk]))) for kk in a}
            finite = all(np.isfinite(b[kk]).all() for kk in b)
            nan_res.append({"gidx": g, "recipe": RECIPE_NAMES[j], "n_nan_input_pixels": n_nan,
                            "output_finite": finite, "max_diff": diffs})
        nan_max = max(max(r_["max_diff"].values()) for r_ in nan_res)
        nan_all_finite = all(r_["output_finite"] for r_ in nan_res)
        emit(f"fold {k}: NaN-poisoning test on {len(nan_res)} cases: max_diff={nan_max!r} outputs_finite={nan_all_finite}")

        fold_sum = {"fold": k, "n_test_images": len(fk["test"]), "n_cases": len(timing),
                    "n_train_images": len(fk["train"]), "init_hash": init_hash, "post_train_hash": post_hash,
                    "post_eval_hash_equal": True, "readout_reset_checks": reset_checks,
                    "null_space_dim": null_dim, "null_space_keys": n_keys, "gate_accepts": gate,
                    "max_gpu_cpu_readout_diff": max_gpu_cpu_diff, "nan_test_max_diff": nan_max,
                    "nan_test_outputs_finite": nan_all_finite, "train": tinfo}
        (fdir / f"metrics_fold_{k}.json").write_text(json.dumps(rows))
        (fdir / f"timing_fold_{k}.json").write_text(json.dumps(timing))
        (fdir / f"nan_test_fold_{k}.json").write_text(json.dumps(nan_res, indent=1))
        (fdir / f"summary_fold_{k}.json").write_text(json.dumps(fold_sum, indent=1))
        (fdir / "DONE").write_text("ok")
        summary["folds"][k] = fold_sum
        emit(f"FOLD_DONE {k}")
        del model
        torch.cuda.empty_cache()

    pool.close()
    (out / "summary_all.json").write_text(json.dumps(summary, indent=1))
    emit("ALL_DONE")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        emit("FATAL\n" + traceback.format_exc())
        raise
