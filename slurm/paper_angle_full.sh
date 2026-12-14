#!/bin/bash
# paper_angle_full: full-circle direction sweep for Paper C §3.5 / Supplementary Fig. S3
# (configs/paper_angle_full.yaml): cell centroid + cell-hop FND (20N template, |sin| fit and parabola),
# theta_true 0-355 deg in 5-deg steps with fresh draws per angle, 150/50 mm, N = 300/3000, K = 500.
# 288 tasks. CPU only. Submit from the repo root:
#   sbatch slurm/paper_angle_full.sh
# The script passes --resume when logs/config.yaml exists.
#
# TIMED 2026-12-14 (interactive test 2343413, 8 workers):
#   K = 2, full grid: 14.2 s wall (N = 300: 0.10 s per task, N = 3000: 0.66 s per task).
#   K = 20, 150 mm, N = 3000, 72 angles: 59.0 s wall -> 0.33 s per trial per worker at 8 workers
#   (1.8x the single-core 0.18 s of paper_angle_fndcell, interactive 2314573: worker contention).
#   MaxRSS 0.81 GB (largest process). Angle figure: 8 s.
# K = 500 at 16 workers, assuming 0.40 s per N = 3000 trial (contention a bit above 8 workers') and
#   0.05 s per N = 300 trial (single-core 0.028 s x 1.8):
#   72,000 x 0.40 / 16 = 1800 s + 72,000 x 0.05 / 16 = 225 s + ~40 s load/plot -> ~35 min x 1.25 -> 45 min.
# Memory: modelled before the run; paper_angle (more methods) used 7.95 GiB at 15 -> 10G.
# MEASURED 2026-12-14 (job 2343998): 38.4 min wall, 9.86 CPU-h (15.4 of 16 cores), MaxRSS 3.25 GiB
#   -> resized x1.15: 45 min, 4G.
#SBATCH -J paper_angle_full
#SBATCH -p sapphire,shared
#SBATCH -c 16
#SBATCH --mem=4G
#SBATCH -t 00:45:00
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
SAVED=results/studies/paper_angle_full/logs/config.yaml
if [ -f "$SAVED" ]; then MODE=resume; RESUME=--resume; else MODE=fresh; RESUME=; fi
echo "=== paper_angle_full  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
python run.py configs/paper_angle_full.yaml --jobs "$JOBS" $RESUME     # $RESUME unquoted: empty when fresh
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
