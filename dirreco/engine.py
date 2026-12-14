"""Sweep engine: data -> (augment, cut, split-half sample) -> methods -> trials.csv.

For every grid point (augmentation x pitch x N-or-n_total x theta_true) it runs K trials.
Each trial draws N + R disjoint usable events, R = N x the largest ref_mult among the methods
(R = N by default): R form the reference (theta = 0; a method with a smaller ref_mult uses the
first of them) and N form the measurement, which is rotated CCW by theta_true (equivalently: the detector bins are
rotated by -theta_true before binning). With sweep.same_samples: true the same K draws are
reused for every theta_true, so any angle is obtained from the same data. Every method then returns an
estimate. One CSV row is written per (grid point, trial, method). Nothing is
summarised here; see results.summarize().
"""
import itertools
import multiprocessing as mp
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import augment as aug
from .data import REPO, Geometry, load_events, pool_size, theta0_disp
from .methods import build
from .methods.template import ScanMethod

# Worker globals (inherited through fork, so the 450 MB pool is shared, not copied).
_POOL = None
_REF = None     # separate reference pool (data.ref_from), else None: references come from _POOL
_CFG = None
_METHODS = None
_AUGS = None
_CACHE = {}


# ----------------------------------------------------------------------------- config
def expand_theta(spec):
    if spec is None:
        return [0.0]
    if isinstance(spec, dict):
        return list(np.arange(spec["start"], spec["stop"] + spec["step"] / 2.0, spec["step"]))
    return [float(t) for t in spec]


def expand_augments(spec):
    """-> list of (columns dict, resolved step list); list-valued params are swept."""
    steps = (spec or {}).get("steps", [])
    if not steps:
        return [({}, [])]
    per_step = []
    for st in steps:
        keys = [k for k in st if k != "type"]
        vals = [st[k] if isinstance(st[k], list) else [st[k]] for k in keys]
        per_step.append([dict(type=st["type"], **dict(zip(keys, combo)))
                         for combo in itertools.product(*vals)])
    out = []
    for combo in itertools.product(*per_step):
        cols = {f"aug_{s['type']}_{k}": v for s in combo for k, v in s.items() if k != "type"}
        out.append((cols, list(combo)))
    return out


def make_tasks(cfg, n_augs):
    sw = cfg["sweep"]
    specs = [("N", int(v)) for v in sw.get("N", [])] + \
            [("n_total", int(v)) for v in sw.get("n_total", [])]
    if not specs:
        raise ValueError("sweep needs an `N` and/or `n_total` list")
    tasks = []
    sid = 0  # sample-stream id: one per (augmentation, pitch, N spec), shared across theta_true
    for ai in range(n_augs):
        for pitch in sw["pitch_mm"]:
            for var, val in specs:
                for th in expand_theta(sw.get("theta_true")):
                    tasks.append((len(tasks), sid, ai, float(pitch), var, val, float(th)))
                sid += 1
    return tasks


# ----------------------------------------------------------------------------- worker
def _pools(ai):
    key = ("aug", ai)
    if key not in _CACHE:
        for k in [k for k in _CACHE if k[0] == "aug"]:
            del _CACHE[k]
        steps = _AUGS[ai][1]
        if steps:
            rng = np.random.default_rng([_CFG["seed"], 0, ai])
            meas = aug.apply(_POOL, steps, rng)
            ref = meas if _CFG.get("augment", {}).get("apply_to", "both") == "both" else _POOL
        else:
            meas = _POOL
            ref = _REF if _REF is not None else _POOL
        _CACHE[key] = (meas, ref)
    return _CACHE[key]


def _usable(ai, geom):
    key = ("cut", ai, geom)
    if key not in _CACHE:
        cut_keys = [k for k in _CACHE if k[0] == "cut"]
        for k in cut_keys[:max(0, len(cut_keys) - 3)]:
            del _CACHE[k]
        meas, ref = _pools(ai)
        m_ok = np.flatnonzero(geom.usable_mask(meas))
        r_ok = m_ok if ref is meas else np.flatnonzero(geom.usable_mask(ref))
        _CACHE[key] = (m_ok, r_ok, len(m_ok) / len(meas), theta0_disp(meas.disp[m_ok]))
    return _CACHE[key]


def _draw(rng, m_ok, r_ok, N, R):
    """N measurement + R reference events, disjoint. R = N reproduces the split-half draw
    (same random stream as before ref_mult existed)."""
    if m_ok is r_ok:
        idx = rng.choice(m_ok, N + R, replace=False)
        return idx[R:], idx[:R]
    mi = rng.choice(m_ok, N, replace=False)
    cand = rng.choice(r_ok, N + R, replace=False)
    return mi, cand[~np.isin(cand, mi)][:R]


def _run_task(task):
    tid, sid, ai, pitch, var, val, th = task
    t0 = time.time()
    cfg = _CFG
    geom = Geometry(pitch, cfg.get("detector", {}).get("width_mm", 450.0))
    meas_pool, ref_pool = _pools(ai)
    m_ok, r_ok, eff, th0 = _usable(ai, geom)
    N = val if var == "N" else int(round(val * eff))
    tag = f"dx={pitch:g} {var}={val} th={th:g} {_AUGS[ai][0] or ''}".strip()
    separate = _REF is not None
    if N < cfg["sweep"].get("min_N", 5) or (len(m_ok) < N or len(r_ok) < N if separate
                                            else min(len(m_ok), len(r_ok)) < 2 * N):
        return tid, [], f"[skip] {tag}: N={N}, usable={len(m_ok)}"
    base = dict(pitch_mm=pitch, grid_size=geom.grid_size, sweep_var=var, N=N,
                n_total=(val if var == "n_total" else N / eff), theta_true=th,
                eff=eff, theta0=th0, **_AUGS[ai][0])
    # Reference size: the largest ref_mult among methods that run here and fit in the pool.
    # Methods with a smaller ref_mult use the first N * ref_mult reference events.
    avail = len(r_ok) + N if separate else min(len(m_ok), len(r_ok))
    active, too_big = {}, []
    for label, m in _METHODS.items():
        if not m.applicable(N, geom):
            continue
        if m.needs_ref and N * (1 + m.ref_mult) > avail:
            too_big.append(label)
            continue
        active[label] = m
    R = N * max([m.ref_mult for m in active.values() if m.needs_ref] or [1])
    landscape = cfg.get("kind", "trials") == "landscape"
    # same_samples: true -> every theta_true sees the identical K samples (the "rotate the
    # bins, keep the data" construction); false -> fresh samples per theta_true.
    same = cfg["sweep"].get("same_samples", False)
    rng = np.random.default_rng([cfg["seed"], 1, sid] if same else [cfg["seed"], 2, tid])
    rows = []
    for k in range(cfg["sweep"]["K"]):
        if separate:
            mi, ri = rng.choice(m_ok, N, replace=False), rng.choice(r_ok, R, replace=False)
        else:
            mi, ri = _draw(rng, m_ok, r_ok, N, R)
        meas = meas_pool.take(mi).rotated(th)
        ref_all = ref_pool.take(ri)
        refs = {}
        losses = {}
        for label, m in active.items():
            k_ref = m.ref_mult * N
            if k_ref not in refs:
                refs[k_ref] = ref_all if k_ref == R else ref_all.take(slice(0, k_ref))
            ref = refs[k_ref]
            if isinstance(m, ScanMethod):
                key = m.loss_key(geom)
                if key not in losses:
                    losses[key] = m.loss(meas, ref, geom)
                if landscape:
                    rows += [dict(base, trial=k, method=label, phi=p, loss=l)
                             for p, l in zip(m.phis, losses[key])]
                    continue
                est = m.estimate(meas, ref, geom, losses=losses[key])
            elif landscape:
                continue
            else:
                est = m.estimate(meas, ref, geom)
            rows.append(dict(base, trial=k, method=label, theta_hat=est))
    note = f" | skipped (pool too small for ref_mult): {', '.join(too_big)}" if too_big else ""
    return tid, rows, f"{tag}: N={N} R={R} K={cfg['sweep']['K']} ({time.time() - t0:.1f}s){note}"


def _init_worker():
    """Per-worker setup. With several GPUs visible (e.g. --gres=gpu:4 and --jobs 4), pin
    worker i to GPU i mod n_gpus before anything initialises CUDA in this process."""
    _CACHE.clear()
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    ident = mp.current_process()._identity
    if len(gpus) > 1 and ident:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus[(ident[0] - 1) % len(gpus)]


# ----------------------------------------------------------------------------- driver
def _data_args(cfg):
    """(load_events kwargs of the measurement pool, ref_from). data.ref_from: k draws every
    reference (template) from events [k, end) instead of the measurement pool, e.g. above a CNN's
    holdout, so large templates fit while the measured events stay held out. Needs k >= max_events."""
    d = dict(cfg.get("data") or {})
    ref_from = d.pop("ref_from", None)
    if ref_from is not None:
        if not d.get("max_events") or int(ref_from) < int(d["max_events"]):
            raise ValueError("data.ref_from must be >= data.max_events (disjoint pools)")
        if cfg.get("augment"):
            raise ValueError("data.ref_from does not support augment")
    return d, ref_from


def preflight(cfg):
    """Cheap checks before anything is written or deleted: every method builds, the data
    files exist, and each method accepts the pool (Method.check_pool). Raises on failure."""
    methods = {label: build(label, spec) for label, spec in cfg["methods"].items()}
    n = pool_size(**_data_args(cfg)[0])
    for label, m in methods.items():
        m.check_pool(label, n, cfg.get("data"))
    expand_augments(cfg.get("augment"))
    return methods


def _kv(v):
    """Normalise one key value so a task's own values and the same values read back from CSV compare equal."""
    try:
        return round(float(v), 9)
    except (TypeError, ValueError):
        return str(v)


def _task_key(task):
    """Grid-point key of a task, built from the columns its rows carry (see `base` in _run_task)."""
    _, _, ai, pitch, var, val, th = task
    aug_cols = _AUGS[ai][0]
    return (_kv(pitch), var, _kv(val), _kv(th)) + tuple((k, _kv(aug_cols[k])) for k in sorted(aug_cols))


def _done_keys(out_csv, K):
    """Grid points already complete in an existing trials.csv/landscape.csv. A task's rows are
    appended in one write (trial-major), so only the last task can be cut short by a kill. It is
    kept only if the file ends in a newline and its last trial (K - 1) has as many rows as its
    first; otherwise its rows are cut off. The cut is textual: values are never re-serialised
    (pandas' default float parser is not round-trip, so read + write can move a value by 1 ulp)."""
    lines = out_csv.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines = lines[:-1]                      # a row cut mid-write
    if len(lines) < 2:                          # header only, or nothing usable
        out_csv.unlink()
        return set()
    df = pd.read_csv(StringIO("".join(lines)))
    aug = sorted(c for c in df.columns if c.startswith("aug_"))
    val = np.where(df["sweep_var"] == "N", df["N"], df["n_total"])
    cols = [df["pitch_mm"], df["sweep_var"], val, df["theta_true"]] + [df[c] for c in aug]
    keys = [(_kv(p), s, _kv(v), _kv(t)) + tuple(zip(aug, map(_kv, rest)))
            for p, s, v, t, *rest in zip(*cols)]
    last = keys[-1]
    start = len(keys)                           # first row of the last task's (contiguous) block
    while start > 0 and keys[start - 1] == last:
        start -= 1
    trial = df["trial"].values[start:]
    if trial.max() != K - 1 or (trial == K - 1).sum() != (trial == 0).sum():
        keys = keys[:start]
        lines = lines[:1 + start]
    if len(lines) < 2:
        out_csv.unlink()
        return set()
    out_csv.write_text("".join(lines))          # unchanged unless a partial task was cut off
    return set(keys)


def git_receipt(logs_dir, stamp):
    """One-line description of the code state for run.log: commit, branch, and whether tracked files
    outside results/ differ from it (results/ is excluded: other runs rewrite their tracked logs and
    plots). If they do, the diff is saved to logs_dir/git_diff_<stamp>.patch so the run can be tied
    to the exact code. Untracked files are not checked. Never raises."""
    import subprocess

    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True,
                              timeout=30, check=True).stdout.rstrip()  # keep porcelain's leading status column
    try:
        commit = git("rev-parse", "HEAD")
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        code = [".", ":(exclude)results"]
        changed = git("status", "--porcelain", "--untracked-files=no", "--", *code).splitlines()
    except Exception as e:                      # no git, not a repo, timeout
        return f"git: unavailable ({type(e).__name__})"
    if not changed:
        return f"git {commit} ({branch}, clean outside results/)"
    patch = Path(logs_dir) / f"git_diff_{stamp}.patch"
    try:
        patch.write_text(git("diff", "HEAD", "--", *code) + "\n")
        where = f"diff in logs/{patch.name}"
    except Exception as e:
        where = f"diff not saved ({type(e).__name__})"
    files = ", ".join(l[3:] for l in changed[:8]) + (" ..." if len(changed) > 8 else "")
    return f"git {commit} ({branch}, DIRTY: {len(changed)} tracked file(s) changed outside results/: {files}; {where})"


def run(cfg, out_dir, jobs=1, resume=False, shard=None):
    """Run a resolved config: writes config.yaml and trials.csv (or landscape.csv)
    into out_dir/logs/ and prints timestamped progress, including when and where it ran
    (run.py copies everything printed into logs/run.log). Returns out_dir.

    resume=True keeps the grid points already in trials.csv and runs only the rest. Seeds are
    per task (or per sample stream with same_samples), so the result is identical to an
    uninterrupted run; run.py checks that the config matches the saved one.

    shard=(i, n) runs only every n-th grid point (shard i of n) of the full task list, ordered
    largest N first so each shard gets a share of the slowest points. Task and sample ids, and so
    the seeds, are those of the full grid, so the n shards together equal one unsharded run
    (run.py --merge-shards n joins them)."""
    global _POOL, _REF, _CFG, _METHODS, _AUGS
    out_dir = Path(out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    cfg.setdefault("seed", int(time.time()) % 2**31)

    def log(msg):
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    if not resume:
        with open(out_dir / "logs" / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        for old in (out_dir / "logs").glob("git_diff_*.patch"):   # belong to the run being replaced
            old.unlink()

    started = datetime.now()
    log(f"Started {started.isoformat(timespec='seconds')} on {platform.node()}"
        f" | slurm job {os.environ.get('SLURM_JOB_ID', '-')} | python {platform.python_version()},"
        f" numpy {np.__version__} | {' '.join(sys.argv)}")
    log(git_receipt(out_dir / "logs", f"{started:%Y%m%dT%H%M%S}"))
    log(f"Loading events ({cfg.get('data') or 'default dataset'}) ...")
    data, ref_from = _data_args(cfg)
    _POOL = load_events(**data)
    _POOL.disp                     # computed once here, so forked workers share it instead of each copying
    _REF = None
    if ref_from is not None:
        _REF = load_events(**{k: v for k, v in data.items() if k != "max_events"}, first_event=ref_from)
        _REF.disp
        log(f"Reference pool: events [{int(ref_from):,}, end) = {len(_REF):,} events")
    _CFG = cfg
    _METHODS = {label: build(label, spec) for label, spec in cfg["methods"].items()}
    for label, m in _METHODS.items():
        m.check_pool(label, len(_POOL), cfg.get("data"))
    _AUGS = expand_augments(cfg.get("augment"))
    tasks = make_tasks(cfg, len(_AUGS))
    if shard is not None:
        i, n = shard
        tasks = sorted(tasks, key=lambda t: (-t[5], t[0]))[i::n]
        tasks.sort(key=lambda t: t[0])
        log(f"Shard {i} of {n}: {len(tasks)} grid points")
    log(f"{len(_POOL):,} events | {len(tasks)} grid points x K={cfg['sweep']['K']} | "
        f"methods: {', '.join(_METHODS)} | jobs={jobs}")

    out_csv = out_dir / "logs" / ("landscape.csv" if cfg.get("kind") == "landscape" else "trials.csv")
    if resume and out_csv.exists():
        done = _done_keys(out_csv, cfg["sweep"]["K"])
        n_all = len(tasks)
        tasks = [t for t in tasks if _task_key(t) not in done]
        log(f"Resuming: {n_all - len(tasks)} of {n_all} grid points already in {out_csv.name}, "
            f"{len(tasks)} to run")
    elif out_csv.exists():
        out_csv.unlink()
    first = not out_csv.exists()
    t_start = time.time()

    def handle(result, i):
        nonlocal first
        tid, rows, msg = result
        log(f"({i}/{len(tasks)}) {msg}")
        if rows:
            pd.DataFrame(rows).to_csv(out_csv, mode="a", header=first, index=False)
            first = False

    if jobs > 1:
        # Largest N first, so the slowest grid points don't form a tail with idle workers.
        # (Seeds are fixed per task/sample id, so the order does not change the results.)
        ordered = sorted(tasks, key=lambda t: -t[5])
        # ProcessPoolExecutor, not mp.Pool: if a worker dies (e.g. OOM-killed), Pool silently
        # replaces it, loses its task and waits forever (job 1123034 idled 42 min until its time
        # limit); the executor raises BrokenProcessPool instead, so the run stops at once and
        # --resume picks up the missing grid points.
        with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork"),
                                 initializer=_init_worker) as ex:
            futs = [ex.submit(_run_task, t) for t in ordered]
            for i, f in enumerate(as_completed(futs), 1):
                handle(f.result(), i)
    else:
        _init_worker()
        for i, t in enumerate(tasks, 1):
            handle(_run_task(t), i)

    log(f"Finished {datetime.now().isoformat(timespec='seconds')}, "
        f"{time.time() - t_start:.1f}s -> {out_csv}")
    return out_dir
