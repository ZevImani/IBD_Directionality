# One-off timing probe (2026-12-03): emd_sliced split-half, numpy (device None) vs torch on cuda.
# Run from the repo root on a GPU node: python results/studies/phase_space_fine_timing_probe.py
import time
import numpy as np
from dirreco.data import Geometry, load_events
from dirreco.methods import build

spec = {"type": "emd_sliced", "n_proj": 32, "scan": [-180, 175, 5], "zoom": [5, 1], "refine": "parabolic"}
ev = load_events(max_events=1_200_000)
geom = Geometry(1.0)
usable = np.flatnonzero(geom.usable_mask(ev))
rng = np.random.default_rng(3)
for N in (300, 1000, 10000, 100000, 500000):
    idx = rng.choice(usable, 2 * N, replace=False)
    meas, ref = ev.take(idx[:N]).rotated(10.0), ev.take(idx[N:])
    row = []
    for dev in (None, "cuda"):
        if dev is None and N > 100000:
            row.append("   (skip)"); continue
        m = build("s", dict(spec, device=dev) if dev else spec)
        th = m.estimate(meas, ref, geom)                       # warm-up (CUDA init, caches)
        reps = 3 if N <= 10000 else 1
        t0 = time.time()
        for _ in range(reps):
            th2 = m.estimate(meas, ref, geom)
        row.append(f"{(time.time() - t0) / reps:8.3f} s (theta {th2:+.4f})")
    print(f"N={N:7d}  numpy {row[0]}   cuda {row[1]}", flush=True)
