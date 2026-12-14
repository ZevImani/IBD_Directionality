#!/usr/bin/env python
"""Run a study config: data -> reco methods -> results/studies/<name>[_<tag>]/.

    python run.py configs/scaling.yaml
    python run.py configs/scaling.yaml --K 5 --pitch 50,5 --N 1000,10000 --jobs 8 --tag test
    python run.py configs/smoke.yaml --methods centroid_disc,emd_sliced
    python run.py configs/ldm_closure.yaml --data ldm/samples/<name> --tag gen   (generated events)

Writes plots/*.png (the config's `plots:` list) and logs/: config.yaml (resolved),
trials.csv (or landscape.csv), summary.csv and run.log (everything printed, including
start and end times, host and Slurm job id). Slurm output goes to results/slurm_logs/.

Rerunning a study replaces its folder. Runs that override the grid, methods or seed are
saved as <name>_custom unless --tag is given, so a quick test never replaces a full run.

    python run.py configs/paper_angle.yaml --jobs 30 --resume     (after a timeout)

--resume keeps the grid points already in trials.csv and runs only the missing ones, with the
same per-task seeds, so the result equals an uninterrupted run. The command line must resolve
to the same config as the saved logs/config.yaml (same overrides and --tag); --jobs may differ.

Sharding (e.g. a Slurm array over GPUs): --shard i/n runs every n-th grid point of the full grid
into <name>_shard<i>of<n>/, with the full grid's seeds; then --merge-shards n joins the shards'
trials.csv into <name>/ and finishes as --resume (runs anything missing, writes summary and plots).

    python run.py configs/phase_space_t20.yaml --shard 0/2 --jobs 6      (one per array task)
    python run.py configs/phase_space_t20.yaml --merge-shards 2
"""
import argparse
import os
import shutil
import sys

# Parallelism comes from --jobs; multithreaded BLAS inside each worker oversubscribes the
# node and was measured 200x slower (POT distance matrices). Set before numpy is imported;
# export e.g. OMP_NUM_THREADS=8 yourself to override (e.g. for a GPU/torch method with --jobs 1).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import yaml  # noqa: E402

from dirreco import cellhop, engine, plots, results  # noqa: E402


class _Tee:
    """Copy everything written to stdout/stderr into the study's logs/run.log."""
    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, s):
        self.stream.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _list(s, typ=float):
    return [typ(v) for v in s.split(",")] if s else None


def _merge_shards(out, n, cfg):
    """Join <out>_shard<i>of<n>/logs/{config.yaml,trials.csv} into <out>/logs/. Each shard's saved
    config must equal the current one (as for --resume); trials are concatenated."""
    import pandas as pd
    shards = [out.parent / f"{out.name}_shard{i}of{n}" for i in range(n)]
    frames = []
    for d in shards:
        saved = yaml.safe_load(open(d / "logs" / "config.yaml"))
        want = dict(cfg, seed=cfg.get("seed", saved.get("seed")))
        if saved != want:
            diff = sorted(k for k in set(saved) | set(want) if saved.get(k) != want.get(k))
            sys.exit(f"--merge-shards: {d.name} config differs in {diff}")
        frames.append(pd.read_csv(d / "logs" / "trials.csv"))
    if out.exists():
        shutil.rmtree(out)
    (out / "logs").mkdir(parents=True)
    shutil.copy(shards[0] / "logs" / "config.yaml", out / "logs" / "config.yaml")
    pd.concat(frames, ignore_index=True).to_csv(out / "logs" / "trials.csv", index=False)
    with open(out / "logs" / "run.log", "w") as f:
        for d in shards:
            f.write(f"===== {d.name}/logs/run.log\n" + (d / "logs" / "run.log").read_text())
    print(f"Merged {n} shards ({sum(len(x) for x in frames):,} trial rows) into {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--K", type=int, help="trials per grid point")
    ap.add_argument("--pitch", help="comma list, overrides sweep.pitch_mm")
    ap.add_argument("--N", help="comma list, overrides sweep.N (and drops n_total)")
    ap.add_argument("--n-total", help="comma list, overrides sweep.n_total (and drops N)")
    ap.add_argument("--methods", help="comma list of method labels to keep")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--jobs", type=int, default=1, help="worker processes (fork)")
    ap.add_argument("--data", help="directory with vertices.npy + captures.npy, paired 1:1 (e.g. from "
                    "ldm/sample.py); replaces the config's data block")
    ap.add_argument("--tag", help="appended to the run directory name")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="keep the grid points already in the run's trials.csv and run only the rest")
    ap.add_argument("--shard", help="i/n: run shard i of n of the grid (seeds of the full grid) "
                    "into <name>_shard<i>of<n>/")
    ap.add_argument("--merge-shards", type=int, metavar="N",
                    help="join <name>_shard<i>of<N>/ into <name>/, then finish as --resume")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    sw = cfg["sweep"]
    if a.K:
        sw["K"] = a.K
    if a.pitch:
        sw["pitch_mm"] = _list(a.pitch)
    if a.N:
        sw["N"] = _list(a.N, int)
        sw.pop("n_total", None)
    if a.n_total:
        sw["n_total"] = _list(a.n_total, int)
        sw.pop("N", None)
    if a.methods:
        keep = a.methods.split(",")
        missing = set(keep) - set(cfg["methods"])
        if missing:
            ap.error(f"methods not in config: {sorted(missing)}")
        cfg["methods"] = {k: v for k, v in cfg["methods"].items() if k in keep}
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.data:
        d = os.path.abspath(a.data)
        cfg["data"] = {"vertices": os.path.join(d, "vertices.npy"),
                       "captures": os.path.join(d, "captures.npy"), "capture_offset": 0}

    overridden = any(v is not None for v in (a.K, a.pitch, a.N, a.n_total, a.methods, a.seed, a.data))
    tag = a.tag or ("custom" if overridden else None)
    name = cfg["name"] + (f"_{tag}" if tag else "")
    shard = None
    if a.shard:
        if a.merge_shards:
            ap.error("--shard and --merge-shards are exclusive")
        i, n = (int(v) for v in a.shard.split("/"))
        if not 0 <= i < n:
            ap.error(f"--shard {a.shard}: need 0 <= i < n")
        shard = (i, n)
        name += f"_shard{i}of{n}"
    out = results.STUDIES_DIR / name
    if a.merge_shards:
        _merge_shards(out, a.merge_shards, cfg)
        a.resume = True
    try:
        engine.preflight(cfg)        # a bad config must not delete the previous run's results
    except Exception as e:
        sys.exit(f"Config check failed, {out} left untouched: {type(e).__name__}: {e}")
    if a.resume:
        saved_path = out / "logs" / "config.yaml"
        if not saved_path.exists():
            sys.exit(f"--resume: no {saved_path}; nothing to resume")
        saved = yaml.safe_load(open(saved_path))
        cfg.setdefault("seed", saved.get("seed"))
        if saved != cfg:
            diff = sorted(k for k in set(saved) | set(cfg) if saved.get(k) != cfg.get(k))
            sys.exit(f"--resume: config differs from {saved_path} in {diff}; "
                     "use the same config file, overrides and --tag as the original run")
    else:
        if out.exists():
            shutil.rmtree(out)
        (out / "logs").mkdir(parents=True)
    logf = open(out / "logs" / "run.log", "a" if a.resume else "w")
    sys.stdout, sys.stderr = _Tee(sys.__stdout__, logf), _Tee(sys.__stderr__, logf)
    if shard is not None and cfg.get("kind") == "cellhop":
        sys.exit("--shard: not supported for kind: cellhop")
    if cfg.get("kind") == "cellhop":
        cellhop.run(cfg, out, jobs=a.jobs, resume=a.resume)
    else:
        engine.run(cfg, out, jobs=a.jobs, resume=a.resume, shard=shard)

    run = results.load_run(out)
    if run.summary is not None:
        run.summary.to_csv(out / "logs" / "summary.csv", index=False)
    if not a.no_plot:
        plots.make_plots(run)
    print(f"Run directory: {out}")


if __name__ == "__main__":
    main()
