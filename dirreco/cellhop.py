"""Matched incident-count cell-hop comparison (config `kind: cellhop`; run with run.py).

Reproduces the design of Max's observable cell-hop study (Paper C, "Cell-hop readout at matched
incident count"), so its numbers can be rerun with other estimators or refinements:

  * Pool: events with finite coordinates, shuffled once (seeded) and split into reference /
    reserve / test fractions (default 60/20/20); then the cohort r_perp <= cohort_mm (225) is
    kept in each part.
  * Measurement: E incident events drawn from the test part. The prompt vertex v is held fixed
    and the displacement r is rotated to the true direction: h = Q(v + R(theta) r) - Q(v), with
    Q = floor(./pitch) per axis (infinite lattice, cell edges at integer multiples of the pitch).
    Only nonzero hops are kept, so the usable count varies from draw to draw (column n_use).
    The same draws (keyed by E, direction index and trial) are used at every pitch.
  * Templates: `banks` fixed reference banks of bank_mult * E incident events per E (the same at
    every pitch), each digitised the same way at every candidate angle psi of the scan, nonzero
    hops kept, normalised to unit sum. They are built once per (pitch, E, bank).
  * Methods (from the config's `methods:` block, reusing their scan grid and refinement):
      centroid (discrete)  direction of the mean nonzero hop (no template; bank = -1)
      fnd                  || m / sum(m) - T(psi) ||_2 on the hop lattice (normalised FND)
      emd_sliced           mean (or max) over n_proj fixed directions of the 1D W1 between the
                           measured and template hop distributions on the lattice sites
    The estimate is the refined minimum psi* of the loss (templates are rotated, data are not).
  * Lattice: hops up to H = ceil(cohort_mm / pitch) + 1 cells per axis (7x7, 13x13, 93x93 at
    150, 50, 5 mm), which holds every possible hop of the cohort without clipping.

Writes logs/trials.csv with the engine's columns (sweep_var = "E", N = n_total = E) plus `bank`
and `n_use` (usable hops in that draw). A draw with no nonzero hop gives theta_hat = NaN.
"""
import multiprocessing as mp
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import load_events, wrap
from .engine import expand_theta, git_receipt
from .methods import build
from .methods.centroid import Centroid
from .methods.emd import EMDSliced, _lattice_sliced_w1
from .methods.template import CHUNK, FND, ScanMethod, _chunks, _rotations

_G = {}  # worker globals (inherited through fork)


# ----------------------------------------------------------------------------- design
def _split(pool, cfg):
    d = cfg.get("design", {})
    fr = d.get("split", [0.6, 0.2, 0.2])
    cohort = float(d.get("cohort_mm", 225.0))
    finite = np.isfinite(pool.vtx).all(axis=1) & np.isfinite(pool.cap).all(axis=1)
    ids = np.flatnonzero(finite)
    ids = ids[np.random.default_rng([cfg["seed"], 5]).permutation(len(ids))]
    n_ref, n_res = int(round(fr[0] * len(ids))), int(round(fr[1] * len(ids)))
    rp = np.hypot(pool.disp[:, 0], pool.disp[:, 1])
    keep = lambda a: np.sort(a[rp[a] <= cohort])  # noqa: E731
    return keep(ids[:n_ref]), keep(ids[n_ref + n_res:]), cohort, finite.sum(), (rp[finite] <= cohort).mean()


def _hops(vtx, disp, angles_deg, pitch):
    """(len(angles), n, 2) integer cell hops of the events with displacement rotated CCW by each
    angle about the fixed prompt vertex."""
    rx, ry = _rotations(disp[:, 0], disp[:, 1], np.atleast_1d(angles_deg))
    vx, vy = np.floor(vtx[:, 0] / pitch), np.floor(vtx[:, 1] / pitch)
    hx = np.floor((vtx[None, :, 0] + rx) / pitch) - vx[None, :]
    hy = np.floor((vtx[None, :, 1] + ry) / pitch) - vy[None, :]
    return hx.astype(np.int64), hy.astype(np.int64)


def _hist(hx, hy, H):
    """Counts of the NONZERO hops on the (2H+1)^2 lattice, one row per angle."""
    S = 2 * H + 1
    if np.abs(hx).max(initial=0) > H or np.abs(hy).max(initial=0) > H:
        raise ValueError("hop outside the lattice support; increase H")
    F = hx.shape[0]
    flat = (hx + H) * S + (hy + H) + (np.arange(F) * S * S)[:, None]
    C = np.bincount(flat.ravel(), minlength=F * S * S).reshape(F, S * S).astype(float)
    C[:, H * S + H] = 0.0
    return C


def _templates(vtx, disp, phis, pitch, H):
    S2 = (2 * H + 1) ** 2
    out = []
    for ph in _chunks(np.asarray(phis, float), max(len(vtx), S2)):
        C = _hist(*_hops(vtx, disp, ph, pitch), H)
        out.append(C / np.maximum(C.sum(axis=1, keepdims=True), 1.0))
    return np.concatenate(out)


class _Lat:
    """What _lattice_sliced_w1 needs: the normalised measured hop distribution and site vectors."""
    def __init__(self, m, H, pitch):
        self.meas = m
        ii = (np.arange(2 * H + 1) - H) * pitch
        self.sites = np.stack(np.meshgrid(ii, ii, indexing="ij"), -1).reshape(-1, 2)


# ----------------------------------------------------------------------------- worker
def _run_task(task):
    pitch, E = task
    t0 = time.time()
    cfg, pool, ref_ids, test_ids = _G["cfg"], _G["pool"], _G["ref"], _G["test"]
    d = cfg.get("design", {})
    H = int(np.ceil(_G["cohort"] / pitch)) + 1
    S = 2 * H + 1
    thetas = expand_theta(cfg["sweep"].get("theta_true"))
    K = cfg["sweep"]["K"]
    methods = _G["methods"]
    scans = {k: m for k, m in methods.items() if isinstance(m, ScanMethod)}
    phis = next(iter(scans.values())).phis if scans else None

    # fixed reference banks (same event IDs at every pitch), digitised at every scan angle
    banks = []
    for b in range(int(d.get("banks", 2))):
        ids = np.random.default_rng([cfg["seed"], 4, E, b]).choice(
            ref_ids, int(d.get("bank_mult", 20)) * E, replace=False)
        banks.append(_templates(pool.vtx[ids, :2], pool.disp[ids], phis, pitch, H) if scans else None)

    # nonzero-hop fraction of the test cohort at theta = 0 (a pool property, for the eff column)
    eff = float(np.mean(np.any(np.concatenate(_hops(pool.vtx[test_ids, :2], pool.disp[test_ids],
                                                    0.0, pitch)) != 0, axis=0)))
    rows = []
    for di, th in enumerate(thetas):
        base = dict(pitch_mm=pitch, grid_size=S, sweep_var="E", N=E, n_total=E, theta_true=th,
                    eff=eff, theta0=np.nan)
        for k in range(K):
            ids = np.random.default_rng([cfg["seed"], 3, E, di, k]).choice(test_ids, E, replace=False)
            hx, hy = _hops(pool.vtx[ids, :2], pool.disp[ids], th, pitch)
            nz = (hx[0] != 0) | (hy[0] != 0)
            n_use = int(nz.sum())
            m = _hist(hx, hy, H)[0]
            for label, meth in methods.items():
                if isinstance(meth, Centroid):
                    est = (float(np.degrees(np.arctan2(hy[0][nz].mean(), hx[0][nz].mean())))
                           if n_use else np.nan)
                    rows.append(dict(base, bank=-1, trial=k, method=label, theta_hat=est, n_use=n_use))
            if not scans:
                continue
            mn = m / max(m.sum(), 1.0)
            lat = _Lat(mn, H, pitch)
            for b, T in enumerate(banks):
                losses = {}
                for label, meth in scans.items():
                    key = (type(meth).__name__, meth.loss_options())
                    if key not in losses:
                        if isinstance(meth, FND):
                            losses[key] = np.sqrt(((mn[None, :] - T) ** 2).sum(axis=1))
                        else:
                            losses[key] = _lattice_sliced_w1(lat, T, meth.n_proj, meth.reduce)
                    est = float(wrap(meth.refine_min(losses[key]))) if n_use else np.nan
                    rows.append(dict(base, bank=b, trial=k, method=label, theta_hat=est, n_use=n_use))
    return rows, f"dx={pitch:g} E={E}: H={H} ({S}x{S}), eff={eff:.4f} ({time.time() - t0:.1f}s)"


# ----------------------------------------------------------------------------- driver
def _check_methods(methods):
    phis = None
    for label, m in methods.items():
        if isinstance(m, Centroid):
            if not m.discrete:
                raise ValueError(f"{label}: cellhop needs the cell (discrete) centroid")
        elif isinstance(m, FND):
            if m.bin_mm or m.width_mm:
                raise ValueError(f"{label}: cellhop FND bins on the hop lattice; drop bin_mm/width_mm")
        elif isinstance(m, EMDSliced):
            if m.ref_mult != 1:
                raise ValueError(f"{label}: the template size is design.bank_mult in cellhop; drop ref_mult")
        else:
            raise ValueError(f"{label}: method type {type(m).__name__} is not supported by kind: cellhop")
        if isinstance(m, ScanMethod):
            if m.zoom is not None or not m.circular:
                raise ValueError(f"{label}: cellhop needs a full-circle scan without zoom")
            if phis is not None and not np.array_equal(phis, m.phis):
                raise ValueError("cellhop: all scan methods must share one scan grid")
            phis = m.phis


def run(cfg, out_dir, jobs=1, resume=False):
    if resume:
        raise SystemExit("kind: cellhop does not support --resume (rerun the study)")
    out_dir = Path(out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    cfg.setdefault("seed", int(time.time()) % 2**31)
    with open(out_dir / "logs" / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    for old in (out_dir / "logs").glob("git_diff_*.patch"):
        old.unlink()

    def log(msg):
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    started = datetime.now()
    log(f"Started {started.isoformat(timespec='seconds')} on {platform.node()}"
        f" | slurm job {os.environ.get('SLURM_JOB_ID', '-')} | python {platform.python_version()},"
        f" numpy {np.__version__} | {' '.join(sys.argv)}")
    log(git_receipt(out_dir / "logs", f"{started:%Y%m%dT%H%M%S}"))
    pool = load_events(**(cfg.get("data") or {}))
    pool.disp
    methods = {label: build(label, spec) for label, spec in cfg["methods"].items()}
    _check_methods(methods)
    ref_ids, test_ids, cohort, n_fin, frac = _split(pool, cfg)
    _G.update(cfg=cfg, pool=pool, ref=ref_ids, test=test_ids, cohort=cohort, methods=methods)
    sw = cfg["sweep"]
    tasks = [(float(p), int(E)) for p in sw["pitch_mm"] for E in sw["E"]]
    log(f"{len(pool):,} events, {n_fin:,} finite, cohort r_perp <= {cohort:g} mm keeps {100 * frac:.4f}% | "
        f"reference {len(ref_ids):,}, test {len(test_ids):,} | {len(tasks)} (pitch, E) tasks x "
        f"{len(expand_theta(sw.get('theta_true')))} directions x K={sw['K']} | methods: {', '.join(methods)} | jobs={jobs}")

    out_csv = out_dir / "logs" / "trials.csv"
    if out_csv.exists():
        out_csv.unlink()
    first = True
    t_start = time.time()
    order = sorted(tasks, key=lambda t: (-t[1], t[0]))  # largest E (and finest pitch) first
    if jobs > 1:
        with mp.get_context("fork").Pool(jobs) as p:
            it = p.imap_unordered(_run_task, order, chunksize=1)
            for i, (rows, msg) in enumerate(it, 1):
                log(f"({i}/{len(tasks)}) {msg}")
                pd.DataFrame(rows).to_csv(out_csv, mode="a", header=first, index=False)
                first = False
    else:
        for i, t in enumerate(order, 1):
            rows, msg = _run_task(t)
            log(f"({i}/{len(tasks)}) {msg}")
            pd.DataFrame(rows).to_csv(out_csv, mode="a", header=first, index=False)
            first = False
    log(f"Finished {datetime.now().isoformat(timespec='seconds')}, {time.time() - t_start:.1f}s -> {out_csv}")
    return out_dir
