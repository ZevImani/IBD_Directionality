#!/bin/bash
# capacity_paired: all four estimators on the same draws for Paper C's capacity figure
# (configs/capacity_paired.yaml): centroid x2, |sin| FND, EMD 20N (continuous; cell-hop >= 50 mm), CNN
# cont/disc; 150/50/5 mm, N = 100-10k, theta_true 0/30, K = 200, draws from the CNN's held-out first 2M
# events. 30 tasks. GPU (CNN; EMD also runs on cuda). Submit from the repo root:
#   sbatch slurm/capacity_paired.sh
# The script passes --resume when logs/config.yaml exists.
#
# TIMED 2026-12-10 (interactive gpu_test 879366, A100 MIG 3g.20gb, 1 worker; results/studies/
#   capacity_paired_timing): K = 1 run of the full grid, 11.4 s of tasks (first task 3.5 s with warm-up;
#   N = 10k 0.4-0.9 s per task), ~100 s start-up (reading the five ResNet-50 checkpoints), MaxRSS 3.38 GB.
#   All 7 methods ran; EMD skips 150 mm at N = 10k (pool too small for 21N), as the config says.
#   K = 200: ~9 s x 200 x 1.2 = 2160 s on one worker. 2 workers on the GPU (cnn_capacity: 4 workers on one
#   GPU scaled well) -> ~1100 s + ~120 s start-up + plots ~ 21 min x 1.25 -> 26 min; 35 min requested
#   because the 2-worker GPU speed-up is assumed, not measured.
# Memory: 3.38 GB at 1 worker; cnn_capacity used 4.72 GiB at 4 workers -> 6G.
# MEASURED 2026-12-10 (job 892284, 2 workers on one A100): 11.5 min, MaxRSS 3.73 GiB, 1.86 of 2 cores busy
#   -> 14 min, 5G (1.15x).
#SBATCH -J capacity_paired
#SBATCH -p iaifi_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=5G
#SBATCH -t 00:14:00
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
SAVED=results/studies/capacity_paired/logs/config.yaml
if [ -f "$SAVED" ]; then MODE=resume; RESUME=--resume; else MODE=fresh; RESUME=; fi
echo "=== capacity_paired  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
python run.py configs/capacity_paired.yaml --jobs "$JOBS" $RESUME     # $RESUME unquoted: empty when fresh
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
