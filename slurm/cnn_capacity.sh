#!/bin/bash
# cnn_capacity (configs/cnn_capacity.yaml): CNN cont/disc vs centroids and full-circle FND at 150 / 50 / 5 mm,
# N = 30-10k, theta_true 0 and 37, K = 200. One GPU; the CNN runs on cuda, FND (most of the work) on CPU workers.
# Submit from the repo root:
#   sbatch slurm/cnn_capacity.sh
#   sbatch -c 1 --mem=4G -t 00:19:00 slurm/cnn_capacity.sh        # one worker, as cnn_p50_check / cnn_angle ran
#
# MODELLED (2026-11-28), not measured: no K = 200 run of this config exists yet. Re-time first if possible
# (interactive GPU node, ~2 min):  python run.py configs/cnn_capacity.yaml --K 2 --jobs 1 --tag timing
#   then per-task seconds x 100 (K) x 1.2 (load) and redo the schedule below.
# Base timings (both on a gpu_test A100 MIG 3g.20gb slice, 1 core, --jobs 1):
#   cnn_p50_check (job 61354112, results/studies/cnn_p50_check/logs/run.log): 50 mm, same methods and the
#     SAME fnd_parab scan (full circle, 1 deg), K = 1000. Per trial: N = 10k 212 ms, 3k 60, 1k 22.9, 300 14.0,
#     100 11.8, 30 11.5. Used as is for 50 mm and 150 mm (FND cost ~ 360 x N there; G^2 = 81 / 9 bins).
#   cnn_angle (job 63475321): centroid x2 + cnn x2 at 50 mm = 11.3 ms per trial (N = 1k), 14.6 ms (10k).
#     -> FND alone at 50 mm: 197 ms (10k), 47.5 (3k), 11.6 (1k), 2.7 (300), ~0.5 (<= 100).
#   5 mm (MODEL): grid G = 90, so each estimate also bincounts and diffs 360 x 8100 bins whatever N is.
#     Floor 160 ms = 360 x 8100 x 55 ns (FND's per event-angle cost at 50 mm, 197 ms / 3.6M); this matches
#     slurm/README's "<= 0.16 s at dx >= 5, N <= 1k" and its 5 mm / 50 mm ratio at N = 10k (0.55 / 0.36 s).
#     CNN at 5 mm (81x81, ResNet-50, batch 1, one model): 15 ms per call assumed, never timed.
#     -> 5 mm per trial = FND_50(N) + 160 + 15 ms: 372 ms (10k), 223 (3k), 187 (1k), 176-178 (<= 300).
#   Sum over 36 tasks x K = 200: 266 s (150 + 50 mm) + 524 s (5 mm) = 790 s on one worker. Longest task:
#     5 mm, N = 10k, 74 s.
# Workers: --jobs = $SLURM_CPUS_PER_TASK = 4. FND is ~90% of the work and runs on CPU while the GPU idles, so
#   more workers shorten the time the GPU is held. Each worker builds its own CUDA context and models (lazily,
#   after the fork; reproduce_gpu.sh ran 3 CUDA workers on one GPU this way, job 61323105). The engine's
#   order (largest N first, imap_unordered) simulated with x 1.2 load: 1 worker 790 s, 2 474 s, 4 241 s,
#   6 172 s. 4 workers chosen: 6 saves ~70 s but adds two more CUDA contexts (~1.1 GB host RSS each).
#   NOTE: the CNN has only ever run with --jobs 1; with 4 workers it is first exercised here.
# Time: 241 s + ~90 s start-up (2M events, 5 x 283 MB checkpoints read at preflight and again at build,
#   per-worker CUDA init) + ~15 s plots = ~5.8 min x 1.3 = 7.5 min. Requested 12 min, not 8: two thirds of
#   the compute (5 mm FND floor, 5 mm CNN) is untimed, a 2x miss there would need 8.2 min, and run.py has no
#   --resume, so a timeout loses the whole run. Resize to 1.25x measured after the first run.
#   With one worker (-c 1): 790 + 105 s = 15 min x 1.25 = 19 min.
# Host memory (MODEL): cnn_p50_check measured MaxRSS 1.92 GiB (2,018,364 KiB) with 1 worker in-process, 2
#   checkpoints. Main without CUDA but with all 5 checkpoints: 1.92 - 1.05 (CUDA) + 3 x 0.26 = 1.65 GiB.
#   Per GPU worker 1.6 GiB: 1.08 CUDA context (reproduce_gpu.sh: 3.98 GB for main + 3 workers) + 0.3
#   (CPU copies while building 3 models) + 0.2 (FND chunk: 4M angle-events x ~5 arrays of 8 B).
#   1.65 + 4 x 1.6 = 8.0 GiB x 1.25 = 10G. The 2M-event pool is shared through fork.
# GPU memory: batch-1 inference (one 5x5 / 9x9 / 81x81 image per estimate, dirreco/methods/cnn.py), so per
#   worker ~1-2 GB (context + 3 ResNet-50s at 94 MB). Training's 47.6 GB peak was at batch 256 with gradients.
# Partition: iaifi_gpu, 1 A100-80GB, as cnn/submit_train.sh (job 63825937 ran there). This uses 1 of the 2-3
#   GPU budget.
# Disk: trials.csv ~5 MB (36 points x 200 x ~5 methods).
#SBATCH -J cnn_capacity
#SBATCH -p iaifi_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=10G
#SBATCH -t 00:12:00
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
# Fail in seconds if torch cannot see the GPU: the CNN would otherwise fall back to the CPU and time out.
python -c "import torch, sys; ok = torch.cuda.is_available(); print('torch.cuda.is_available():', ok); sys.exit(0 if ok else 1)"
JOBS=${JOBS:-$SLURM_CPUS_PER_TASK}
echo "=== cnn_capacity  $(date)  on $(hostname)  jobs=$JOBS"
python run.py configs/cnn_capacity.yaml --jobs "$JOBS"
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
