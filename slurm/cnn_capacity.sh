#!/bin/bash
# cnn_capacity (configs/cnn_capacity.yaml): CNN cont/disc vs centroids and full-circle FND at 150 / 50 / 5 mm,
# N = 30-10k, theta_true 0 and 37, K = 200. One GPU; the CNN runs on cuda, FND (most of the work) on CPU workers.
# Submit from the repo root:
#   sbatch slurm/cnn_capacity.sh
#   sbatch -c 1 --mem=3G -t 00:15:00 slurm/cnn_capacity.sh        # one worker (modelled, see below)
#
# Requests = ~1.25 x MEASURED (2026-11-28, job 64372883, K = 200, 4 workers, 1 A100-SXM4-80GB on
#   holygpu8a27203, code from before the tie fix a16cfaa; requested 4 cores / 10G / 12 min from the model below):
#   Time: Elapsed 00:04:19 = 259 s = ~29 s conda + nvidia-smi + torch check, 70 s run.py imports and checkpoint
#     preflight (.out 01:10:30 -> run.log 01:11:40), 9 s 2M-event load and model build, 148 s tasks, 3 s plots.
#     259 x 1.25 = 324 s = 5.4 min -> 6 min (1.39x; whole minutes, 5 would be 1.16x).
#     The model said 5.8 min; per-task times matched it (5 mm, N = 10k: 75 s measured vs 74 modelled).
#     Task seconds sum to 581 s on 4 workers sharing the GPU (results/studies/cnn_capacity/logs/run.log).
#   Memory: MaxRSS 4,951,452 KiB = 4.72 GiB (modelled 8.0) x 1.25 = 5.9 -> 6G (1.27x).
#   One worker (-c 1), MODELLED from this run: 581 s of tasks + ~110 s start-up/plots = 11.5 min x 1.25
#     = 14.4 -> 15 min. Memory: 4.72 GiB = 1.65 main (model below) + 4 x 0.77 per worker, so one worker
#     ~2.4 GiB x 1.25 = 3.0 -> 3G. Not run this way with 5 checkpoints; check seff if used.
# The FND rows of 64372883 predate the tie-aware argmin (a16cfaa); a rerun with this script fixes them.
#
# The model the first request came from (2026-11-28), kept for the per-method reasoning:
# Base timings (both on a gpu_test A100 MIG 3g.20gb slice, 1 core, --jobs 1):
#   cnn_p50_check (job 61354112, results/studies/cnn_p50_check/logs/run.log): 50 mm, same methods and the
#     SAME fnd_parab scan (full circle, 1 deg), K = 1000. Per trial: N = 10k 212 ms, 3k 60, 1k 22.9, 300 14.0,
#     100 11.8, 30 11.5. Used as is for 50 mm and 150 mm (FND cost ~ 360 x N there; G^2 = 81 / 9 bins).
#   cnn_angle (job 63475321): centroid x2 + cnn x2 at 50 mm = 11.3 ms per trial (N = 1k), 14.6 ms (10k).
#     -> FND alone at 50 mm: 197 ms (10k), 47.5 (3k), 11.6 (1k), 2.7 (300), ~0.5 (<= 100).
#   5 mm: grid G = 90, so each estimate also bincounts and diffs 360 x 8100 bins whatever N is.
#     Floor 160 ms = 360 x 8100 x 55 ns (FND's per event-angle cost at 50 mm, 197 ms / 3.6M); this matches
#     slurm/README's "<= 0.16 s at dx >= 5, N <= 1k" and its 5 mm / 50 mm ratio at N = 10k (0.55 / 0.36 s).
#     CNN at 5 mm (81x81, ResNet-50, batch 1, one model): 15 ms per call assumed.
#     -> 5 mm per trial = FND_50(N) + 160 + 15 ms: 372 ms (10k), 223 (3k), 187 (1k), 176-178 (<= 300).
#   Sum over 36 tasks x K = 200: 266 s (150 + 50 mm) + 524 s (5 mm) = 790 s on one worker. Longest task:
#     5 mm, N = 10k, 74 s.
# Workers: --jobs = $SLURM_CPUS_PER_TASK = 4. FND is ~90% of the work and runs on CPU while the GPU idles, so
#   more workers shorten the time the GPU is held. Each worker builds its own CUDA context and models (lazily,
#   after the fork). The engine's order (largest N first, imap_unordered) simulated with x 1.2 load: 1 worker
#   790 s, 2 474 s, 4 241 s, 6 172 s. 4 workers chosen: 6 saves ~70 s but adds two more CUDA contexts.
#   64372883 confirmed the CNN runs with 4 CUDA workers on one GPU.
# Host memory model: main without CUDA but with all 5 checkpoints 1.65 GiB (cnn_p50_check MaxRSS 1.92 GiB
#   - 1.05 CUDA + 3 x 0.26); per GPU worker 1.6 GiB modelled (CUDA context + model copies + FND chunk);
#   measured 4.72 GiB total means ~0.77 per worker. The 2M-event pool is shared through fork.
# GPU memory: batch-1 inference (one 5x5 / 9x9 / 81x81 image per estimate, dirreco/methods/cnn.py), so per
#   worker ~1-2 GB (context + 3 ResNet-50s at 94 MB). Training's 47.6 GB peak was at batch 256 with gradients.
# Partition: iaifi_gpu, 1 A100-80GB, as cnn/submit_train.sh (job 63825937 ran there). This uses 1 of the 2-3
#   GPU budget.
# Disk: trials.csv ~5 MB (36 points x 200 x ~5 methods).
#SBATCH -J cnn_capacity
#SBATCH -p iaifi_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=6G
#SBATCH -t 00:06:00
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
