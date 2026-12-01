#!/bin/bash
# scan_window (configs/scan_window.yaml): emd_compare's +-15 deg scan window replayed against paper_main's
# full-circle zoom on the same samples, plus the solver-equivalence methods (emd_exact_full, POT, CPU;
# emd_sinkhorn_full, geomloss, GPU). 27 tasks = pitch 150/50/5 mm x N 100/300/1000 x theta_true 0/10/25,
# K = 200, same_samples. One GPU, shared by all workers (mmd x 6 and Sinkhorn run on cuda, the rest on CPU).
# Submit from the repo root:
#   sbatch slurm/scan_window.sh
#
# Nothing here is measured at K = 200 yet: the request is MODELLED from a K = 2 timing. Check seff after the run.
#
# TIMED 2026-11-30 (interactive gpu_test job 65086304, 1 core, A100 MIG 3g.20gb, holygpu7c26203, Ice Lake):
#   python run.py configs/scan_window.yaml --K 2 --jobs 1 --tag timing --no-plot   (step 65086304.3)
#   174.5 s for all 27 tasks (results/studies/scan_window_timing/logs/run.log). Per task at K = 2:
#   N = 100 0.3 s, N = 300 1.5 s, N = 1000 16.4-16.7 s, the same at every pitch and theta; +5 s CUDA warm-up
#   on the first task. Breakdown at 150 mm, N = 1000 (same job, results/studies/scan_window_timing_{exact,gpu,
#   sinkhorn}/logs/run.log): emd_exact_full 13.9 s (CPU), the 7 GPU methods 2.9 s (emd_sinkhorn_full 2.7),
#   so sliced + centroids ~0.4 s.
#   x 100 (K = 200) on one worker: N = 1k task = 1390 s CPU exact + 40 s other CPU + 290 s GPU (MIG slice);
#   N = 300 150 s; N = 100 30 s. 4.6 worker-hours in total.
# Per-task model under load (N = 1k, per trial = 200th of a task):
#   CPU: (1390 + 40) / 200 x 1.2 = 8.6 s. The 1.2 load factor is MEASURED for emd_exact at N = 1k: emd_crlb's
#     K = 200 run on 24 workers took 1.16-1.28x its one-core K = 2 timing (slurm/paper_main.sh header).
#     iaifi_gpu nodes (holygpu8a, Ice Lake like the timing node, per `scontrol show node` features) have not
#     been timed themselves.
#   GPU: 290 / 200 / 2.5 = 0.58 s on a full A100 (2.5x a 3g.20gb slice: slurm/README, "about right, perhaps
#     slightly lower"). The 9 N = 1k workers queue for the one GPU (no MPS, kernels time-slice). A closed-queue
#     (MVA) model with 9 workers, 8.6 s think + 0.58 s service: 1.05 s per trial incl. waiting, GPU ~55% busy.
#   -> N = 1k task 200 x (8.6 + 1.05) = 1925 s; ~1950 s allowing for the N <= 300 workers' GPU calls.
#      Speed-up sensitivity (same model): 2.0x -> ~2050 s, 1.5x -> ~2300 s, 1.0x (no gain) -> ~2900 s.
# Workers: --jobs = $SLURM_CPUS_PER_TASK = 11. The engine runs largest N first (imap_unordered, chunksize 1),
#   so the 9 N = 1k tasks take 9 workers in wave 1 and the other workers take the 18 small tasks
#   (9 x 180 + 9 x 36 s with the 1.2 load = 1944 s of work):
#     9 workers:  small tasks after the big ones -> 1950 + 180 + 36 = 2170 s
#     10 workers: one worker gets all 1944 s of small tasks, a tie with the 1950 s N = 1k tasks (no margin)
#     11 workers: 972 s each, half the N = 1k task -> wall set by the N = 1k tasks   <- chosen
#     12+ workers: no shorter (the N = 1k task is the floor), only more CUDA contexts and GPU contention.
#   Override with: sbatch -c <n> --export=ALL,JOBS=<n> ... (JOBS defaults to the core count).
# Time: 1950 s tasks + ~165 s fixed (30 s conda/nvidia-smi/checks as cnn_capacity 64372883, 25 s run.py start,
#   15 s 9M-event load uncached (14 s in 65086304), 5 s CUDA warm-up, 90 s plots incl. the solver figure that
#   bootstraps paper_main's 10 MB trials.csv) = 2115 s = 35.3 min x 1.15 = 40.5 -> 41 min.
#   Covers a GPU speed-up down to ~1.6x; at 1.5x it is ~41 min (borderline), at 1.0x it times out (~51 min).
#   run.py is not given --resume: all 9 N = 1k tasks run in wave 1, so a timeout loses them whatever.
# Memory (MODELLED, no multi-worker measurement for this study): the K = 2 single process with CUDA, the 9M
#   pool and every method peaked at 1.41 GiB (sacct 65086304.3). With fork: main ~0.7 GiB (pool shared; the
#   emd_crlb / paper_main model) + 11 workers x ~1.0 GiB (CUDA context + torch per worker, slurm/README fixed
#   costs; cnn_capacity measured 0.77 per CUDA worker; exact EMD at N = 1k needs only an 8 MB cost matrix)
#   = 11.7 GiB x 1.15 = 13.4 -> 14G.
# GPU memory: iaifi_gpu has A100-SXM4-80GB only (sinfo, 2026-11-30). geomloss tensorized batches are capped at
#   batch_bytes = 2e9 (dirreco/methods/emd.py): at N = 1k all 72 scan angles fit one batch, 3 x 288 MB cost
#   matrices for the debiased Sinkhorn + temporaries -> <= ~2 GB + ~0.5 GB context per worker; torch's caching
#   allocator keeps that per process, so 11 x 2.5 = ~28 GB of 80. Fits. It would NOT fit a 20 GB MIG slice:
#   don't run this worker count on gpu_test.
# Partition: iaifi_gpu, 1 GPU (the user's GPU budget is 2-3; another iaifi_gpu job may be running).
# Disk: trials.csv ~8.4 MB (the K = 2 run wrote 84 KB), plus a few PNGs. Home had 17 GB free on 2026-11-30.
#SBATCH -J scan_window
#SBATCH -p iaifi_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 11
#SBATCH --mem=14G
#SBATCH -t 00:41:00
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
echo "=== scan_window  $(date)  on $(hostname)  jobs=$JOBS"
python run.py configs/scan_window.yaml --jobs "$JOBS"
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
