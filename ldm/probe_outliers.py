#!/usr/bin/env python
"""Probe where the ancestral sampler's rare far outliers come from (e137_ddpm_10M: 2 of 10M events
at |r| = 80 m and 150 m). Run from ldm/ on a GPU node:

    python probe_outliers.py rays                 # eps_hat on rays x = s*u: does the output saturate?
    python probe_outliers.py screen  -n 50000000  # the t = 999 step alone on n draws: tail of |x_998|
    python probe_outliers.py chains  -n 100000 --top 2000    # full chains from the screen's tail + random
    add --first-t 998 (start the chain one step later) or --clip 10 (clamp x0_hat) to test a fix

Outputs go to samples/outlier_probe/ (npz + printed tables). Everything is in network units x = r / 50 mm.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ldm.models.diffusion.event_ddpm import load_event_ddpm  # noqa: E402

RUN = "logs/2026-11-17T00-25-22_ibd-ddpm"
CKPT = f"{RUN}/checkpoints/epoch=000137.ckpt"
CFG = f"{RUN}/configs/2026-11-17T00-25-22-project.yaml"
OUT = "samples/outlier_probe"
B = 262_144
CLIP = 0.0      # > 0: clamp x0_hat to [-CLIP, CLIP] in every step (set by --clip)


def load():
    m = load_event_ddpm(OmegaConf.load(CFG), CKPT)
    m.eval()
    return m


def eps(m, x, t):
    return m.model(x, torch.full((len(x),), t, device=x.device, dtype=torch.long))


def step(m, x, t, noise=True):
    """One ancestral step x_t -> x_{t-1}, as DDPM.p_sample with clip_denoised=False. Also returns x0_hat."""
    tt = torch.full((len(x),), t, device=x.device, dtype=torch.long)
    e = m.model(x, tt)
    x0 = m.sqrt_recip_alphas_cumprod[t] * x - m.sqrt_recipm1_alphas_cumprod[t] * e
    x0u = x0.clamp(-CLIP, CLIP) if CLIP > 0 else x0
    mean = m.posterior_mean_coef1[t] * x0u + m.posterior_mean_coef2[t] * x
    if t > 0 and noise:
        mean = mean + (0.5 * m.posterior_log_variance_clipped[t]).exp() * torch.randn_like(x)
    return mean, x0, e


@torch.no_grad()
def rays(m, a):
    torch.manual_seed(0)
    u = torch.randn(64, 3, device=m.device)
    u = u / u.norm(dim=1, keepdim=True)
    ab = m.alphas_cumprod
    print("|eps_hat| on rays x = s*u (median / max over 64 directions); ideal for large s is ~ s/sqrt(1-ab)")
    print(f"{'t':>5} {'1-ab':>9} " + " ".join(f"{'s=' + str(s):>15}" for s in a.scales))
    for t in [999, 998, 995, 980, 900, 700, 500, 300, 100, 30, 10, 1, 0]:
        row = []
        for s in a.scales:
            n = eps(m, s * u, t).norm(dim=1)
            row.append(f"{n.median():7.2f}/{n.max():7.2f}")
        print(f"{t:5d} {1 - ab[t].item():9.2e} " + " ".join(f"{c:>15}" for c in row))
    # Output bound: what is the largest |eps_hat| the head can produce at all?
    big = eps(m, 1e4 * u, 500).norm(dim=1)
    print(f"\n|eps_hat| at s = 1e4, t = 500: median {big.median():.2f}, max {big.max():.2f}")
    print("schedule: sqrt(1/ab) at t = 999, 998, 997:",
          [round(float(m.sqrt_recip_alphas_cumprod[t]), 1) for t in (999, 998, 997)],
          " coef1(x0) at 999, 998:", [float(m.posterior_mean_coef1[t]) for t in (999, 998)])


@torch.no_grad()
def screen(m, a):
    """First step only, on a.n draws of x ~ N(0, I) at a.first_t. Keeps the top a.top events by |x_{first_t - 1}|."""
    torch.manual_seed(a.seed)
    T = a.first_t
    norms, keep_x, keep_xT, keep_e = [], [], [], []
    t0 = time.time()
    for i in range(0, a.n, B):
        xT = torch.randn(min(B, a.n - i), 3, device=m.device)
        x, x0, e = step(m, xT, T)
        nx = x.norm(dim=1)
        norms.append(nx.cpu())
        k = min(a.top, len(nx))
        idx = nx.topk(k).indices
        keep_x.append(x[idx].cpu()); keep_xT.append(xT[idx].cpu()); keep_e.append(e[idx].cpu())
    norms = torch.cat(norms).numpy()
    X, XT, E = torch.cat(keep_x), torch.cat(keep_xT), torch.cat(keep_e)
    order = X.norm(dim=1).argsort(descending=True)[:a.top]
    X, XT, E = X[order].numpy(), XT[order].numpy(), E[order].numpy()
    print(f"{a.n:,} first steps in {time.time() - t0:.0f} s")
    print("|x| after the first step, quantiles (a chi_3 of unit Gaussians has 99.9999% at ~5.9):")
    for q in [0.5, 0.99, 0.9999, 1 - 1e-6, 1 - 1e-7]:
        print(f"  q = {q}: {np.quantile(norms, q):8.2f}")
    print(f"  max: {norms.max():.1f};  count |x_998| > 6: {(norms > 6).sum()}, > 10: {(norms > 10).sum()}, "
          f"> 30: {(norms > 30).sum()}")
    print("top 10 by |x_998|: |x_T|, |x_998|, |x_T - eps_hat|")
    for j in range(10):
        print(f"  {np.linalg.norm(XT[j]):6.2f} {np.linalg.norm(X[j]):8.2f} {np.linalg.norm(XT[j] - E[j]):8.3f}")
    os.makedirs(OUT, exist_ok=True)
    tag = f"t{T}" + (f"_clip{CLIP:g}" if CLIP > 0 else "")
    np.savez(f"{OUT}/screen_{tag}.npz", hist=np.histogram(norms, bins=np.linspace(0, 50, 501))[0],
             x998=X, xT=XT, eps=E, n=a.n, seed=a.seed)
    print(f"-> {OUT}/screen_{tag}.npz")


@torch.no_grad()
def run_chain(m, x, first_t):
    """Ancestral chain from x at first_t down to 0. Per event: max |x_t| and max |x0_hat| over t, and the t of each."""
    n = len(x)
    max_x = x.norm(dim=1).clone(); t_max_x = torch.full((n,), first_t, device=x.device)
    max_x0 = torch.zeros(n, device=x.device); t_max_x0 = torch.zeros(n, device=x.device, dtype=torch.long)
    for t in range(first_t, -1, -1):
        x, x0, _ = step(m, x, t)
        nx, nx0 = x.norm(dim=1), x0.norm(dim=1)
        up = nx > max_x; max_x[up] = nx[up]; t_max_x[up] = t
        if t <= 990:      # x0_hat at the very top is ~ x/sqrt(ab), huge for every event; skip it
            up = nx0 > max_x0; max_x0[up] = nx0[up]; t_max_x0[up] = t
    return x, max_x, t_max_x, max_x0, t_max_x0


@torch.no_grad()
def chains(m, a):
    T = a.first_t
    tag = f"t{T}" + (f"_clip{CLIP:g}" if CLIP > 0 else "")
    s = np.load(f"{OUT}/screen_{tag}.npz")
    torch.manual_seed(a.seed + 1)
    res = {}
    sets = {"tail": torch.tensor(s["x998"][:a.top], device=m.device)}
    # Random controls: full chains from t = 999 (as sample.py does).
    if a.n > 0:
        sets["random"] = None
    for name, x in sets.items():
        t0 = time.time()
        if x is None:
            out = [run_chain(m, torch.randn(min(B, a.n - i), 3, device=m.device), T) for i in range(0, a.n, B)]
        else:
            out = [run_chain(m, x[i:i + B], T - 1) for i in range(0, len(x), B)]
        xf, mx, tmx, mx0, tmx0 = (torch.cat([o[k] for o in out]).cpu().numpy() for k in range(5))
        r = np.linalg.norm(xf, axis=1) * m.scale_mm
        res[name] = dict(r=r, max_x=mx, t_max_x=tmx, max_x0=mx0, t_max_x0=tmx0, start=None if x is None else x.cpu().numpy())
        print(f"\n== {name}: {len(r):,} chains in {time.time() - t0:.0f} s")
        print(f"  final |r| quantiles 50/99.99/max: {np.median(r):.1f} / {np.quantile(r, 0.9999):.1f} / {r.max():.1f} mm;"
              f"  > 412 mm: {(r > 412).sum()}, > 1 m: {(r > 1000).sum()}")
        top = np.argsort(-r)[:8]
        print("  largest finals: |r| mm, max|x_t| (at t), max|x0_hat| for t<=990 (at t)" +
              (", |x_998| start" if x is not None else ""))
        for j in top:
            st = f", {np.linalg.norm(res[name]['start'][j]):.2f}" if x is not None else ""
            print(f"    {r[j]:10.1f}  {mx[j]:8.2f} ({tmx[j]:4d})  {mx0[j]:9.2f} ({tmx0[j]:4d}){st}")
    np.savez(f"{OUT}/chains_{tag}.npz", **{f"{k}_{f}": v for k, d in res.items() for f, v in d.items() if v is not None})
    print(f"-> {OUT}/chains_{tag}.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["rays", "screen", "chains"])
    ap.add_argument("-n", type=int, default=50_000_000)
    ap.add_argument("--top", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--first-t", type=int, default=999, help="first timestep (sample.py ancestral: 999)")
    ap.add_argument("--clip", type=float, default=0.0, help="clamp x0_hat to +-CLIP (network units, 50 mm)")
    ap.add_argument("--scales", type=float, nargs="+", default=[1, 3, 6, 10, 30, 100, 1000])
    a = ap.parse_args()
    global CLIP
    CLIP = a.clip
    m = load()
    print(f"device {m.device}, {torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}")
    with m.ema_scope():
        {"rays": rays, "screen": screen, "chains": chains}[a.what](m, a)


if __name__ == "__main__":
    main()
