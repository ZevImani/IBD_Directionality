# Cluster runs: sizing notes

The first resource requests (`reproduce_cpu.sh`, `reproduce_gpu.sh`) came from a cost model built on measured timings and memory (2026-11-16). Scripts with a measured run have since been resized to about 1.25× that measurement (2026-11-26). Each script's header gives the source of every number in its request.

The 2026-11-16 model:

- **Timings:** one estimate of every method at the expensive grid points of each config, on job 61267943 (`gpu_test`: an A100 MIG 3g.20gb slice and 1 core).
- **Totals:** those timings were summed over every config's real task grid, using the engine's own task expansion, and counting shared loss curves once.
- **Model check:** a reduced `emd_compare` run took 160 s against 180 s predicted.
- **Wall time:** the per-task costs were scheduled the way the engine runs them (largest N first, a `ProcessPoolExecutor` over the workers). Workers running GPU code at the same time share the GPU. Each study adds about 45 s for imports, event loading and plots, and each GPU worker adds a 60 s CUDA warm-up.
- **Requests:** time and memory are 1.2× the expected values.

| Script | Studies | Compute | Expected | Request |
|---|---|---|---|---|
| `reproduce_cpu.sh` | capacity_exposure, scaling, fnd_refine, smearing, phase_space, angle_sweep | 2.6 CPU-h (2.3 of it angle_sweep) | **11.4 min measured**; memory 15.2 GB modelled (smearing; the measured 7.05 GiB missed it, see below) | sapphire, 16 cores, 19 GB, 15 min |
| `reproduce_gpu.sh` | landscape, emd_compare | 4.5 GPU-h on a MIG slice + 0.6 CPU-h | 1.94 h, 4.1 GB | iaifi_gpu, 1 A100, 4 cores, 5 GB, 2 h 20 min |
| `reproduce_gpu.sh`, 4-GPU variant | same | same | 43 min | `--gres=gpu:4 -c 5 --mem=7G -t 00:52:00 --export=ALL,JOBS=4` |
| `emd_crlb.sh` | emd_crlb | 13.3 CPU-h measured (K = 2 one-core run predicted 11.1: load factor 1.2) | **40.8 min, 18.5 GiB measured** (24 workers, old code; new code modelled 37 min) | sapphire, 24 cores, 24 GB, 51 min |
| `paper_main.sh` | paper_main (timed 2026-11-26: K = 2 run 430 s on one core, job 63819397) | 14.3 CPU-h (K = 2 run x 100 x 1.2) | 39.7 min modelled; **39.2 min, 14.76 GiB measured** (job 63825859, 28 workers) | sapphire, 28 cores, 19 GB (was 28), 51 min |
| `paper_angle.sh` | paper_angle (60 tasks, K = 500). Job 64386735 (40 workers, 23 min) timed out with the 30 N = 300 tasks done and none of the 30 N = 3k; the script now passes `--resume` whenever `logs/config.yaml` exists | Remaining 30 N = 3k tasks: ~7.3 CPU-h, **measured** per-trial cost at 16 workers (interactive 64536612, 2026-11-28): 1.8 s (150/50 mm), 1.6 s (5 mm), + 27 s one-off setup per worker | 32.4 min on 15 workers in two waves (927 s + 900 s of tasks, + 26 s start-up + 90 s plots), 7.95 GiB (measured, 16 workers) | sapphire, 15 cores, 10 GB (was 40 / 26 GB), 41 min (was 23) |
| `cnn_capacity.sh` | cnn_capacity (ran 2026-11-28, job 64372883, 4 workers) | 581 s of tasks on 4 workers sharing 1 GPU (run.py 148 s; modelled 790 s on one worker) | 5.8 min, 8.0 GiB modelled; **4.3 min, 4.72 GiB measured** | iaifi_gpu, 1 A100, 4 cores, 6 GB (was 10), 6 min (was 12); `-c 1 --mem=3G -t 00:15:00` for one worker (modelled from this run) |
| `crlb_angle.sh` | — (`python -m dirreco.fisher --theta 0,...,45` at 50, 100, 150 mm → `results/crlb/crlb_angle.*`, not `crlb.*`) | ~0.08 CPU-h | ~4.0 min modelled; **4.7 min, 1.23 GiB measured** (job 64372939; 16–17 / 6 / 2 s per θ) | sapphire, 4 cores, 1.6 GB (was 2.2), 6 min (finer pitches: use `crlb.sh`'s 2.2 GB) |
| `crlb.sh` | — (`python -m dirreco.fisher`: Gaussian self-test + real pool → `results/crlb/`) | ~0.25 CPU-h | **3.8–4.8 min, 1.26–1.71 GiB measured** (two runs) | sapphire, 4 cores, 2.2 GB, 6 min |
| `scan_window.sh` | scan_window (27 tasks, K = 200). **Done 2026-12-01** (resume job 65171119, 41.9 min, 5.44 GiB; nothing left to run). Job 65105639 (11 workers, 41 min) timed out with 20 of 27 grid points done (all 18 N ≤ 300 and 2 of 9 N = 1k); the script now passes `--resume` whenever `logs/config.yaml` exists, like `paper_angle.sh` | Remaining 7 N = 1k tasks: **measured** 2405–2416 s per task in 65105639 (12.0 s per trial; a lower bound for the 7 lost tasks, still running at 2418 s), 1.24× the superseded K = 2 model (~1950 s) | 43–44 min on 7 workers in one wave (2420–2500 s of tasks + 50 s start-up + ~90 s plots, unmeasured); memory 8.25 GiB measured at 11 workers (~5.5 GiB modelled at 7); GPU ~18 of 80 GB | iaifi_gpu, 1 A100, 7 cores (was 11), 10 GB (was 14), 53 min (was 41). Fresh run: `sbatch -c 11 --export=ALL,JOBS=11 slurm/scan_window.sh` (same `-t` and `--mem`) |
| `phase_space_fine.sh` | phase_space_fine (179 tasks, K = 200; `emd_sliced` on the GPU). **Done 2026-12-04** (resume job 66032502, 9.6 min, 9.97 GiB; nothing left to run). Timed 2026-12-03, interactive gpu_test 65960266 (MIG 3g.20gb, 4 workers): K = 2 run 106 s, 422 s of tasks, 4.83 GB PSS. Job 65961563 (12 workers) **timed out** at 1:16 with 82 of 179 points done (all N ≥ 20k); 97 N ≤ 10k tasks left, the script passes `--resume` | Remaining 97 tasks: 44.8 K = 2 task-s × 110 (measured full/K = 2 ratio at N = 10k: 105) = 4,930 worker-s. The first-run model (K = 2 × 100) was ~1.9× low at N = 200k–500k (500k tasks 2183–2201 s against ~1100 s), about right at N ≤ 100k | ~9 min on 12 workers (6.9 min of tasks + ~1 min start-up + ~1 min plots); 10.89 GB measured at 12 workers | iaifi_gpu, 1 A100, 12 cores, 13 GB (was 15), 15 min (was 1 h 16 min). Fresh run of the whole grid: `sbatch -t 02:30:00 slurm/phase_space_fine.sh` |
| `landscape_paper.sh` | landscape_paper (2 tasks, K = 200; timed 2026-12-10, interactive 879366) | K = 2: 3.4 / 4.0 s per task, 1.04 GB | ~10 min modelled; done 2026-12-10 (job 892273): **9.2 min, 1.70 GiB measured** | sapphire,shared, 2 cores, 2 GB, 11 min (was 15) |
| `landscape_paper_sinkhorn.sh` | landscape_paper_sinkhorn (2 tasks, K = 20; Sinkhorn 1.7 s per angle per trial on a MIG slice, interactive 879366) | 6.8 GPU-h on MIG slices | 3.4 h modelled (one pitch per GPU); done 2026-12-10 (job 892277): **1 h 22 min, 2.14 GiB measured** (a full A100 is 2.5x a MIG slice here) | iaifi_gpu, 2 A100, 2 cores, 3 GB (was 4), 1 h 35 min (was 4 h) |
| `smearing_paper.sh` | smearing_paper (72 tasks, K = 200; timed 2026-12-10, interactive 879366) | 12.4 CPU-h (4.7 s per trial at N = 10k, 0.45 s at 1k, x 1.2) | ~22 min modelled; memory 1.35 GB per worker + 1.04 base, modelled; done 2026-12-10 (job 892281): **22.2 min, 36.9 GiB measured**, 91% CPU | sapphire,shared, 36 cores, 43 GB (was 57), 26 min (was 40) |
| `capacity_paired.sh` | capacity_paired (30 tasks, K = 200; timed 2026-12-10, interactive 879366) | ~0.6 GPU-h on one worker (9 s per K = 1 grid, x 200 x 1.2) | ~21 min modelled on 2 workers; 3.38 GB at 1 worker; done 2026-12-10 (job 892284): **11.5 min, 3.73 GiB measured** (2 workers on one GPU) | iaifi_gpu, 1 A100, 2 cores, 5 GB (was 6), 14 min (was 35) |
| `capacity_paper.sh` | capacity_paper (60 tasks, K = 200; timed 2026-12-10, interactive 1118523) | K = 2: 68.4 s of tasks on 2 workers, n_total = 1e5 tasks 8–17.5 s each; 4.12 GB | ~2.2 h modelled (68.4 s × 100 × 1.15). **Run 1 (job 1123034): TIMEOUT, 58/60 points.** The two 5 mm n_total = 1e5 workers were OOM-killed at 5 GB (4.12 GB was one process's peak; the step's sacct MaxRSS was 5.10 GB); `mp.Pool` then idled 42 min to the limit (68% CPU overall). dx = 50 n_total = 1e5 took ~1970 s per task at K = 200. **Run 2 (resume, interactive gpu_test 1179133, 10 GB):** the two points took 1512–1526 s in parallel, wall 26 min, sacct MaxRSS 4.89 GB. | resume: iaifi_gpu, 1 A100, 2 cores, 8 GB, 45 min (a fresh run: 2 h 30 min, 8 GB) |
| `capacity_paper_fndcell.sh` | capacity_paper_fndcell (60 tasks, K = 200; cell-hop FND on capacity_paper's draws) | Modelled ~1–2 CPU-h from capacity_paper (not timed first) | ~35 min modelled; done 2026-12-11 (job 1709174): **24.5 min wall (preflight 21 s, run 23 min, plots 43 s), 1.48 CPU-h (3.6 of 4 cores busy), MaxRSS 2.33 GB**; the two 50 mm n_total = 1e5 tasks took 1356–1371 s and set the wall time | sapphire,shared, 4 cores, 3 GB (was 12), 30 min (was 1 h 30) |
| `paper_angle_fnd.sh` | paper_angle_fnd (36 tasks, K = 500; timed 2026-12-10, interactive 879366) | 0.55 CPU-h (6.6 s per K = 2 grid, x 250 x 1.2) | ~10 min modelled; 1.09 GB at 1 worker; done 2026-12-10 (job 892286): **9.2 min, 1.63 GiB measured** | sapphire,shared, 4 cores, 2 GB, 11 min (was 15) |
| `paper_angle_full.sh` | paper_angle_full (288 tasks, K = 500; timed 2026-12-14, interactive 2343413, 8 workers) | K = 20 at 150 mm, N = 3000: 0.33 s per trial per worker (1.8x single-core); ~8.5 CPU-h at 16 workers | ~35 min modelled at 16 workers (0.40 s per N = 3000 trial assumed); done 2026-12-14 (job 2343998): **38.4 min wall (run 37.5 min), 9.86 CPU-h (15.4 of 16 cores busy, 96%), MaxRSS 3.25 GiB** | sapphire,shared, 16 cores, 4 GB (was 10), 45 min (was 50) |
| `phase_space_t20.sh` + `phase_space_t20_merge.sh` | phase_space_t20 (180 points, K = 200, 2-task array via `run.py --shard`; timed 2026-12-13, interactive gpu_test 2314301) | K = 2: 315.5 s of tasks on a MIG slice; modelled 34,700 worker-s (× 110), ~100 min per shard on 6 workers | done 2026-12-14 (array 2316849, merge 2316850): **33.7 / 37.6 min per shard (2.8× under the model), 6.84 GB peak, 4.9 of 5 cores**; merge 45 s | iaifi_gpu, 1 A100 per task, 5 cores, 8 GB (was 7), 45 min (was 1 h 45); merge sapphire,shared, 1 core, 2 GB, 10 min |

**Measured on the first full runs (2026-11-16 to 11-30, `seff`/`sacct`):**

| Job | Expected | Wall time | Peak memory | CPU efficiency |
|---|---|---|---|---|
| `reproduce_cpu.sh` (61323086) | 15.7 min, 15.4 GB | 11.4 min | 7.05 GB | 69% |
| `reproduce_gpu.sh` (61323105, 1 A100-80GB) | 1.94 h, 4.1 GB | 1.99 h (landscape 15 min, emd_compare 1 h 44 min) | 3.98 GB | 71% |
| `crlb.sh` (61356541; 61359345) | ~4 min, 1.8 GB | 3.8 min; 4.8 min | 1.71 GiB; 1.26 GiB | — |
| `emd_crlb` (2026-11-26, interactive 63795499 step 1, 24 workers) | 33 min, 20.4 GB | 40.8 min (run 40.0) | 18.5 GiB | — |
| `paper_main.sh` (63825859, 2026-11-26, 28 workers) | 39.7 min, 22 GiB | 39.2 min (run 38.2) | 14.76 GiB (15,472,700 KiB): `--mem` 28G → 19G | — |
| `cnn_capacity.sh` (64372883, 2026-11-28, 4 workers, 1 A100-80GB) | 5.8 min, 8.0 GiB | 4.3 min (run 148 s; ~110 s start-up and plots) | 4.72 GiB (4,951,452 KiB): `--mem` 10G → 6G, `-t` 12 → 6 min | — |
| `crlb_angle.sh` (64372939, 2026-11-28) | 4.0 min, ~1.7 GiB | 4.7 min | 1.23 GiB (1,292,780 KiB): `--mem` 2200M → 1600M, `-t` 6 min kept | — |
| `paper_angle.sh` (64386735, 2026-11-28, 40 workers, holy8a30310) | 17.5 min, 20.7 GiB | **TIMEOUT** at 23:11: the 30 N = 300 tasks finished (135–320 s each), but none of the 30 N = 3k tasks did (1361 s each, so > 2.67 s per trial) | 17.0 GiB (17,774,416 KiB) | — |
| `paper_angle.sh` resume (64537940, 2026-11-28, 15 workers, holy8a24111) | 32.4 min, 7.95 GiB | 28.7 min (run 27.7): the 30 N = 3k tasks took 817–860 s at 150/50 mm in wave 1, 802–823 s (50 mm) and 741–752 s (5 mm) in wave 2 | 7.80 GiB (8,182,728 KiB) | — |
| `scan_window.sh` (65105639, 2026-11-30, 11 workers, 1 A100-80GB, holygpu8a27103) | 35.3 min, 11.7 GiB | **TIMEOUT** at 41:07: the 18 N ≤ 300 tasks finished (N = 300 212–222 s, N = 100 56–63 s); 2 of the 9 N = 1k tasks finished at 2405 and 2416 s, the other 7 were lost at 2418 s (modelled 1950 s) | 8.25 GiB (8,653,844 KiB) | — |
| `scan_window.sh` resume (65171119, 2026-12-01, 7 workers, 1 A100-80GB, holygpu8a27102) | 43–44 min, ~5.5 GiB | 41.9 min: 34 s checks + 18 s run.py start and load, the 7 N = 1k tasks 2201–2436 s in one wave (65105639: 2405–2416 s; 7 workers instead of 11 made no consistent difference), plots 27 s (modelled ~90 s) | 5.44 GiB (5,701,008 KiB; modelled 5.5) | — |
| `phase_space_fine.sh` (65961563, 2026-12-03, 12 workers, 1 A100, holygpu8a27103) | 59 min (+1.5 start-up), 13.1 GB | **TIMEOUT** at 1:16:16: 82 of 179 points done. N = 500k 2183–2201 s per task (modelled ~1100), 200k 789–945 s (~520), 100k 468–1364 s, 50k 281–647 s; 53,700 worker-s done against 42,200 modelled for the whole grid | 10.89 GB (seff) | 98% of 12 cores |
| `phase_space_fine.sh` resume (66032502, 2026-12-04, 12 workers, 1 A100, holygpu8a27103) | ~9 min, 13 GB requested | 9.6 min: run.py 555 s for the 97 N ≤ 10k tasks (N = 100 34–90 s), plus start-up and 7 plots | 9.97 GiB (10,459,484 KiB) | 11.0 of 12 cores (TotalCPU 1:45:52) |
| `phase_space_t20.sh` (2316849_0 / _1, 2026-12-13, 6 workers each, 1 A100-80GB, holygpu8a27103) | ~100 min, 7 GB | 33:44 / 37:33 | 6.84 / 6.45 GB (6,844,864 / 6,449,468 KiB): `--mem` 7G → 8G, `-t` 1:45 → 0:45 | 4.9 of 5 cores (TotalCPU 2:45:28 / 3:02:59) |

**Cost per trial at N = 3k against workers per node (sapphire, Xeon 8480CL; the same 7 methods: centroid ×2, `fnd_parab`, four `emd_sliced` variants with templates of up to 60k events; no `emd_exact`):**

| Workers busy | Cost per trial | Source |
|---|---|---|
| 16 | 1.8 s at 150/50 mm, 1.6 s at 5 mm, + 27 s one-off per-worker setup | interactive 64536612 (2026-11-28, `--N 3000 --K 10 --jobs 16`: first wave 44.5–45.7 s per task, second wave 16.1–17.9 s) |
| 15 | 1.58–1.66 s at 150/50 mm, 1.48–1.50 s at 5 mm (after the 27 s setup) | `paper_angle` resume, job 64537940 |
| 28 | ~1.9 s (400–408 s per K = 200 task at 150/50 mm, 346–363 s at 5–25 mm) | `paper_main`, job 63825859 |
| 40, then 30 | > 2.67 s (no task reached 500 trials in 1361 s) | `paper_angle`, job 64386735 |

The cost per trial rises with the number of busy workers, probably from memory-bandwidth contention in the sliced-EMD sorts of the 60k-event templates (other jobs on a shared sapphire node add to it). So adding workers past about 16–28 does not shorten an N = 3k study in proportion, and a load factor fitted at one worker count doesn't transfer to another. To size another N = 3k study, take the per-trial cost measured at the worker count you will use. Interpolating up to 30+ workers is unsafe: in 64386735, reaching r = 2.2 s at 30 workers would need more than ~3.3 s during the 12 minutes at 40. Fewer workers in two waves also lets `--resume` keep the first wave if the job times out.

The GPU job came in close to the model: the assumed 2.5× full-A100 / MIG speed-up is about right, perhaps slightly lower. The 2 h 20 min request leaves only about 15% headroom, so raise `-t` before increasing K. The CPU job's MaxRSS (7.05 GiB) is less than half its request, but `--mem` should **not** drop to 9 GB. sacct samples memory every 30 s, and `smearing` (the modelled 15.2 GB peak) ran for only 3 s, so its peak was almost certainly not sampled. 9 GB is enough only when `smearing` is left out.

emd_crlb took 40 min rather than the modelled 33 because of the task order, not the cost per task. The engine sorts tasks by N only. With 24 workers, 6 of the N = 1k tasks (`emd_exact`, about 30 min each) waited for the N = 3k tasks to finish. Simulating that order on the measured task times reproduces the 40.0 min. When sizing `--jobs`, check whether all of the slowest tasks can start in the first wave.

The model assumed a full A100 is 2.5× faster than the 3g.20gb MIG slice the timings came from. That is the ratio of SMs (108 vs 42) and of memory bandwidth. With 20% headroom, the job only fits if the speed-up is at least about 2.1×:

| Speed-up | 1-GPU job | 4-GPU job |
|---|---|---|
| 2.5× (assumed) | 1.94 h | 43 min |
| 2.0× | 2.36 h (times out) | 50 min |
| 1.0× (no gain) | 4.6 h | — |

The first run's log shows the per-task seconds. If the speed-up comes in low, raise `-t` before rerunning.

The CPU timings come from one core of a gpu_test node. They assume sapphire cores are no slower when all 16 workers are busy.

Where the GPU time goes in `emd_compare` (MIG-slice GPU-h, plus 0.6 CPU-h in every case):

| Sinkhorn variants | GPU-h |
|---|---|
| **Balanced and reach100, both to N=10k (current config)** | **4.0** |
| Balanced and reach100, capped at N=5k | 1.3 |
| No Sinkhorn | 0.55 |

The two N=10k Sinkhorn points take 2.7 of the 4.0 GPU-h. `landscape` is 0.5 GPU-h; its two Sinkhorn methods take almost all of that.

## Cost per estimate (MIG slice / one CPU core)

Scan methods are priced per scan angle and scale linearly with the number of angles. These figures are for `emd_compare`'s ±15° scan, which has 31 angles.

| Method | N=1k | N=5k | N=10k | Notes |
|---|---|---|---|---|
| `emd_sinkhorn` (p=1, debias, scaling 0.9) | ~0.5 s (first CUDA call: 60 s warm-up) | 12.4 s | 48.5 s | ∝ N² (tensorized); GPU 1.7 / 2.3 GB at 5k / 10k |
| `emd_sinkhorn` + `reach` | ~0.5 s | 12.2 s | 49 s | same as balanced |
| `emd_sinkhorn` debias: false | — | 6.0 s | — | about half (no self terms) |
| `emd_sinkhorn` p=2 | 0.45 s | 12.6 s | — | |
| `mmd` (energy / gaussian / laplacian) | <0.1 s | 0.2–1.1 s | 0.8 s | single pass |
| `emd_sliced_kr` (λ = 30 or 100 mm) | 0.14 s | 0.14 s | 0.15 s | launch-bound, flat in N |
| `emd_exact` (CPU) | 2.2 s | — | — | 0.5 s at N=500; ∝ N^2.1 here |
| `emd_exact` kr (CPU) | 2.5–3.0 s | — | — | |
| `emd_exact` partial (CPU) | 7.4 s | — | — | slowest exact variant |
| `fnd` (CPU), 360 angles | 0.3 s | — | 0.38 s | 3.6 s at 100k (Δx=5); 5.0 s at 100k (Δx=1, G=450) |
| `fnd` by pitch, 360 angles (under 16-worker load, from `scaling`/`phase_space` run.log, job 61323086) | 0.5 s at Δx=1 (G² = 202,500-bin floor); ≤ 0.16 s at Δx ≥ 5 | | 1.0 s (Δx=1), 0.55 (5), 0.47 (10), 0.40 (25), 0.36 (50), 0.3 (100–150) | |
| `emd_paired`, `emd_sliced`, `centroid` (CPU) | ≤0.1 s | | | 0.06 s for `emd_paired` at 100k |

Fixed costs:

- **Event pool:** loading takes 13 s and 0.5 GB. Forked workers share it, so it is counted once.
- **GPU workers:** the CUDA context adds about 1 GB of host RSS per worker.
- **`smearing` workers:** each smeared copy of the pool adds 0.43 GB per worker.

Measured peak memory (PSS of the whole process tree):

| Run | Peak PSS |
|---|---|
| 1 GPU worker | 1.66 GB |
| `smearing`, 3 workers | 4.33 GB (about 0.75 GB main + 1.2 GB per worker) |
| `capacity_exposure` at N≈1M, 2 workers | 1.46 GB |

## Re-measuring

After a run, `seff <jobid>` gives the real CPU efficiency and peak memory. To size a new method, run it on a reduced grid under `slurm/memwatch.sh python run.py ... --K 2`. The script prints the peak PSS summed over the process tree. Request `-c` from that efficiency, not with a spare core: the single-process GPU scripts (`cnn/submit_train.sh`, `ldm/submit_{train,sample,eval}.sh`) keep one core busy and request `-c 1`. At `-c 2`, jobs 63312878, 63475903, 63825910 and 63825937 ran at 45–49 % and drew a FASRC low-utilization email (2026-12-02).

The engine starts the largest-N grid points first when `--jobs > 1`, so the slowest tasks don't form a tail. Seeds are per task, so the results don't depend on task order.
