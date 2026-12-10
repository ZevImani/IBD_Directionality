#!/bin/bash
# landscape_paper_sinkhorn: the Sinkhorn curve of Paper C's objective-shapes figure
# (configs/landscape_paper_sinkhorn.yaml): full circle, 1-deg steps, 150 and 5 mm, N = 10k, K = 20. 2 tasks.
# GPU (geomloss). Two GPUs, one worker each (run.py pins worker i to GPU i). Submit from the repo root:
#   sbatch slurm/landscape_paper_sinkhorn.sh
# The script passes --resume when logs/config.yaml exists, but a task is one whole pitch, so a timeout
# loses the unfinished pitch.
#
# TIMED 2026-12-10 (interactive gpu_test 879366, A100 MIG 3g.20gb): 12 angles x K = 3 took 60 s (5 mm) and
#   64 s (150 mm): 1.7 s per angle per trial, the same at both pitches (the cost is the N = 10k x 10k
#   Sinkhorn solve, not the pitch).
#   Per task: 360 angles x 20 trials x 1.7 s = 12,240 s = 3.4 h on a MIG slice; a full A100 should be
#   faster (not measured). 2 tasks on 2 GPUs in parallel -> 3.4 h x 1.15 -> 4 h.
# Memory: host side ~1 GB pool + CUDA context per worker, modelled ~3 GB -> 4G. GPU: ~0.4 GB per solve.
# MEASURED 2026-12-10 (job 892277, 2 full A100s): 1 h 22 min (2.5x faster than the MIG-slice model),
#   MaxRSS 2.14 GiB, 1.95 of 2 cores busy -> 1 h 35 min, 3G (1.15x).
#SBATCH -J landscape_paper_sinkhorn
#SBATCH -p iaifi_gpu
#SBATCH --gres=gpu:2
#SBATCH -c 2
#SBATCH --mem=3G
#SBATCH -t 01:35:00
#SBATCH -o results/slurm_logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -eo pipefail          # no -u yet: ~/.bashrc and conda's activate scripts use unset variables
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc >/dev/null 2>&1 || true
conda activate ldm
set -u
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, sys; ok = torch.cuda.is_available(); print('torch.cuda.is_available():', ok); sys.exit(0 if ok else 1)"
JOBS=${JOBS:-$SLURM_CPUS_PER_TASK}
SAVED=results/studies/landscape_paper_sinkhorn/logs/config.yaml
if [ -f "$SAVED" ]; then MODE=resume; RESUME=--resume; else MODE=fresh; RESUME=; fi
echo "=== landscape_paper_sinkhorn  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
python run.py configs/landscape_paper_sinkhorn.yaml --jobs "$JOBS" $RESUME     # $RESUME unquoted: empty when fresh
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
