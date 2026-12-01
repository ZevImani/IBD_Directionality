#!/bin/bash
# scan_window (configs/scan_window.yaml): emd_compare's +-15 deg scan window replayed against paper_main's
# full-circle zoom on the same samples, plus the solver-equivalence methods (emd_exact_full, POT, CPU;
# emd_sinkhorn_full, geomloss, GPU). 27 tasks = pitch 150/50/5 mm x N 100/300/1000 x theta_true 0/10/25,
# K = 200, same_samples. One GPU, shared by all workers (mmd x 6 and Sinkhorn run on cuda, the rest on CPU).
# Submit from the repo root (the same line resumes or starts fresh, see "Resume" below):
#   sbatch slurm/scan_window.sh
#
# Resume: if results/studies/scan_window/logs/config.yaml exists, the script passes --resume (as paper_angle.sh),
#   so run.py keeps the grid points already in trials.csv and runs only the rest with the same per-task seeds
#   (bit-identical to an uninterrupted run, checked in ce69319). The config must be unchanged: run.py exits
#   if it differs from the saved logs/config.yaml. Without that file it is a fresh run of all 27 tasks.
#   (run.py --resume with no saved config exits with an error, hence the check here.)
#
# State on 2026-12-01: first K = 200 run, job 65105639, TIMED OUT (details below). trials.csv holds 20 of 27
#   grid points (56,000 rows = 20 x 200 x 14 methods): all 18 N <= 300 points, and N = 1k at (50 mm, 25 deg)
#   and (5 mm, 10 deg). 7 N = 1k grid points remain. This request is sized for that resume.
# DONE 2026-12-01: resume job 65171119 ran the 7 N = 1k points (tasks 2201-2436 s, wall 41:56 of 53 min,
#   MaxRSS 5.44 GiB of 10G, plots 27 s). All 27 grid points are in trials.csv; resubmitting is a no-op resume.
#
# MEASURED, job 65105639 (2026-11-30, iaifi_gpu, 1 A100-SXM4-80GB, holygpu8a27103, -c 11, --mem=14G, -t 41 min):
#   TIMEOUT at 41:07. Job start 19:02:50 -> GPU checks done, script echo 19:03:16 (26 s: conda, nvidia-smi,
#   torch/geomloss check) -> run.py start 19:03:24 (8 s) -> 9M events loaded 19:03:39 (15 s) -> killed 19:43:57
#   (2418 s after load). All 9 N = 1k tasks started in wave 1; 2 finished at 2404.7 s and 2415.9 s (12.0 s per
#   trial), the other 7 were still running at 2418 s and were lost. The remaining 2 workers ran the 18 small
#   tasks: N = 300 212-222 s, N = 100 56-63 s each (results/slurm_logs/scan_window-65105639.out, logs/run.log).
#   sacct batch MaxRSS 8,653,844K = 8.25 GiB (11 workers + main).
#   The old MODEL (K = 2 timing below + 1.2 CPU load + MVA GPU queueing) predicted ~1950 s per N = 1k task: it
#   was 1.24x too low and is SUPERSEDED by the measurement.
# K = 2 timing (history): interactive gpu_test 65086304 (2026-11-30, 1 core, MIG 3g.20gb): 174.5 s for all 27
#   tasks; N = 1k task 16.5 s = 13.9 emd_exact_full (CPU) + 2.9 GPU methods (2.7 Sinkhorn) + 0.4 rest.
#
# Workers (resume): -c 7 = one per remaining N = 1k task. Each task is a serial floor (~2416 s+); more workers
#   cannot shorten it, and all 7 must start in wave 1 so the wall time is one task long.
#   Fewer busy workers than in 65105639 (7 vs 11, then 9) may make each task a little faster (less CPU and GPU
#   contention), but the request does not count on it.
# Time (resume): 26 s checks + 8 s run.py start + 15 s load + ~1 s reading trials.csv + T_task + ~90 s plots
#   (UNMEASURED: 65105639 never reached them; 6 figures, the two solver figures bootstrap 1000x, one over
#   paper_main's 10 MB trials.csv). T_task: 2416 s is the measured value but a LOWER BOUND for the 7 lost
#   tasks (they were the 7 slowest of 9 and all still running at 2418 s); the N = 300 tasks spread +-2.5%, so
#   expect ~2420-2500 s. -> 50 + 2420..2500 + 90 = 2560-2640 s = 42.7-44.0 min x 1.2 = 51-53 -> 53 min.
#   The trials are safe if the tasks end by 3180 - 50 = 3130 s (1.30x the measured 2416 s); a timeout during
#   the plots loses nothing (re-plot with: python plot.py scan_window). A timeout in the tasks loses all 7
#   (all in wave 1), hence the margin over the 1.15x default.
# Memory: 8.25 GiB MEASURED at 11 workers. At 7 workers ~0.7 main + 7 x 0.69 (= (8.25 - 0.7) / 11) = 5.5 GiB
#   (modelled). --mem=10G keeps the 11-worker measurement x 1.2 as the bound, so it also covers a fresh run.
# GPU memory: <= ~2.5 GB per worker (CUDA context + geomloss batches capped at batch_bytes = 2e9 in
#   dirreco/methods/emd.py) x 7 = ~18 GB of 80. Do NOT run 7+ workers on a 20 GB gpu_test MIG slice.
# Fresh run (no logs/config.yaml): needs >= 9 workers so all 9 N = 1k tasks are in wave 1, and 11 so the 18
#   small tasks (9 x ~217 + 9 x ~58 = ~2475 s of work, measured) fit on the 2 spare workers (~1240 s each)
#   alongside them (10 workers: one worker gets ~2475 s, longer than the N = 1k tasks):
#     sbatch -c 11 --export=ALL,JOBS=11 slurm/scan_window.sh
#   Expected ~2418+ s of tasks + ~140 s fixed = ~43-44 min, 8.25 GiB: the same -t 53 and --mem=10G cover it.
#   Override workers in general with: sbatch -c <n> --export=ALL,JOBS=<n> ... (JOBS defaults to the core count).
# Partition: iaifi_gpu, 1 GPU (the user's budget is 2-3 GPUs; on 2026-12-01 job 65096616 holds 1 more until ~09:36).
# Disk: trials.csv grows 6.2 -> ~8.7 MB, plus 6 PNGs. Home had 14 GB free on 2026-12-01.
#SBATCH -J scan_window
#SBATCH -p iaifi_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 7
#SBATCH --mem=10G
#SBATCH -t 00:53:00
#SBATCH -o results/slurm_logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# Mail goes to the address on your cluster account; add --mail-user=<address> on the sbatch line to override.

set -eo pipefail          # no -u yet: ~/.bashrc and conda's activate scripts use unset variables
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc >/dev/null 2>&1 || true
conda activate ldm
set -u
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
nvidia-smi --query-gpu=name,memory.total --format=csv
# Fail in seconds if the GPU path is broken: torch must see cuda, and geomloss and POT must import and run.
python -c "
import sys, torch, ot, geomloss
ok = torch.cuda.is_available(); print('torch.cuda.is_available():', ok)
if not ok: sys.exit(1)
x = torch.randn(1, 50, 2, device='cuda'); print('geomloss sinkhorn check:', float(geomloss.SamplesLoss('sinkhorn', p=1, blur=1.0)(x, x + 1)))
"
JOBS=${JOBS:-$SLURM_CPUS_PER_TASK}
SAVED=results/studies/scan_window/logs/config.yaml
if [ -f "$SAVED" ]; then
    MODE=resume; RESUME=--resume
else
    MODE=fresh;  RESUME=
fi
echo "=== scan_window  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
if [ "$MODE" = resume ]; then
    echo "    ($SAVED exists: running only the grid points missing from trials.csv)"
else
    echo "    (no $SAVED: fresh run of all 27 grid points; use -c 11 --export=ALL,JOBS=11, see header)"
fi
python run.py configs/scan_window.yaml --jobs "$JOBS" $RESUME     # $RESUME unquoted: empty when fresh
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
