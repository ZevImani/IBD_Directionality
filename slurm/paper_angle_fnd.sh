#!/bin/bash
# paper_angle_fnd: FND's dependence on theta_true mod 1 deg, parabola vs |sin| fit, for Paper C's direction
# section (configs/paper_angle_fnd.yaml): theta_true 0/0.25/0.5/0.75, 150/50/5 mm, N = 300/3k/10k, K = 500.
# 36 tasks. CPU only. Submit from the repo root:
#   sbatch slurm/paper_angle_fnd.sh
# The script passes --resume when logs/config.yaml exists.
#
# TIMED 2026-12-10 (interactive gpu_test 879366, 1 core, CUDA hidden): K = 2 run of the full grid, 6.6 s of
#   tasks (N = 10k: 0.3-0.4 s at 150/50 mm, 0.7 s at 5 mm), MaxRSS 1.09 GB.
#   K = 500: x 250 x 1.2 = 1980 s of tasks; 4 workers -> ~500 s + ~60 s load + plots ~ 10 min x 1.25 -> 15 min.
# Memory: 1.09 GB at 1 worker; the others add small cut masks -> 2G.
# MEASURED 2026-12-10 (job 892286): 9.2 min, MaxRSS 1.63 GiB, 3.56 of 4 cores busy -> 11 min, 2G (1.15x).
#SBATCH -J paper_angle_fnd
#SBATCH -p sapphire,shared
#SBATCH -c 4
#SBATCH --mem=2G
#SBATCH -t 00:11:00
#SBATCH -o results/slurm_logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -eo pipefail          # no -u yet: ~/.bashrc and conda's activate scripts use unset variables
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc >/dev/null 2>&1 || true
conda activate ldm
set -u
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
export CUDA_VISIBLE_DEVICES=""
JOBS=${JOBS:-$SLURM_CPUS_PER_TASK}
SAVED=results/studies/paper_angle_fnd/logs/config.yaml
if [ -f "$SAVED" ]; then MODE=resume; RESUME=--resume; else MODE=fresh; RESUME=; fi
echo "=== paper_angle_fnd  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
python run.py configs/paper_angle_fnd.yaml --jobs "$JOBS" $RESUME     # $RESUME unquoted: empty when fresh
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
