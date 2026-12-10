#!/bin/bash
# landscape_paper: Paper C objective-shapes figure at paper grade (configs/landscape_paper.yaml): image L2,
# FND, index-paired, sliced W1; full circle, 1-deg steps; 150 and 5 mm; N = 10k; K = 200. 2 tasks. CPU.
# Sinkhorn is a separate GPU job (slurm/landscape_paper_sinkhorn.sh). Submit from the repo root:
#   sbatch slurm/landscape_paper.sh
#
# TIMED 2026-12-10 (interactive gpu_test 879366, 1 core, CUDA hidden; results/studies/landscape_paper_timing):
#   K = 2: 3.4 s (150 mm), 4.0 s (5 mm); MaxRSS 1.04 GB at 1 worker.
#   K = 200: 340 / 400 s x 1.2 (load) = 410 / 480 s, one task per worker; + ~60 s load, ~30 s plot
#   -> ~10 min x 1.25 -> 15 min. Memory: 1.04 GB + a second worker's copies, ~1.5 GB x 1.15 -> 2G.
# MEASURED 2026-12-10 (job 892273): 9.2 min, MaxRSS 1.70 GiB, 1.68 of 2 cores busy -> 11 min, 2G (1.15x).
#SBATCH -J landscape_paper
#SBATCH -p sapphire,shared
#SBATCH -c 2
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
SAVED=results/studies/landscape_paper/logs/config.yaml
if [ -f "$SAVED" ]; then MODE=resume; RESUME=--resume; else MODE=fresh; RESUME=; fi
echo "=== landscape_paper  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
python run.py configs/landscape_paper.yaml --jobs "$JOBS" $RESUME     # $RESUME unquoted: empty when fresh
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
