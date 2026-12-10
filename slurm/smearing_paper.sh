#!/bin/bash
# smearing_paper: Paper C vertex-smearing study at paper grade (configs/smearing_paper.yaml): sigma_smear
# 0-50 mm on measurement and reference, centroid x2, |sin| FND, EMD 20N template (continuous, cell-hop
# >= 50 mm), full circle, 150/50/5 mm, N = 1k and 10k, theta_true 0/30, K = 200. 72 tasks. CPU only.
# Submit from the repo root:
#   sbatch slurm/smearing_paper.sh
# The script passes --resume when logs/config.yaml exists (after a timeout, resubmit the same command).
#
# TIMED 2026-12-10 (interactive gpu_test 879366, 1 core, CUDA hidden; sigma = 0 and 50 only; results/studies/smearing_paper_timing{,1k}):
#   N = 10k, K = 1: 4.3-5.7 s per trial (10.1 s for the first task: warm-up), MaxRSS 2.39 GB.
#   N = 1k, K = 2: 0.8-1.1 s per task (0.4-0.55 s per trial), MaxRSS 2.18 GB. Smearing level and pitch
#   barely change the cost (EMD's 20N template dominates).
#   K = 200 x 1.2 (load): N = 10k ~1130 s per task (36 tasks), N = 1k ~110 s (36 tasks); 12.4 CPU-h.
# Workers: 36. Tasks run largest N first: one wave of the 36 N = 10k tasks (~1130 s), then the 36 N = 1k
#   tasks (~110 s) -> 1240 s + ~60 s load + plots ~ 22 min; x 1.25 for contention at 36 workers
#   (paper_main: 1.9 s per trial at 28 workers vs 1.6 at 15) and margin -> 40 min.
# Memory: each worker caches one smeared copy of the 9M-event pool plus cut masks: 2.39 - 1.04 (no-smear
#   base) = 1.35 GB per worker -> 1.04 + 36 x 1.35 = 49.6 GB x 1.15 -> 57G (modelled, not measured at 36).
#   Check seff afterwards and resize.
# MEASURED 2026-12-10 (job 892281): 22.2 min (as modelled), MaxRSS 36.9 GiB, 32.7 of 36 cores busy (91%;
#   36 workers keep the 36 N = 10k tasks in one wave) -> 26 min, 43G (1.15x).
#SBATCH -J smearing_paper
#SBATCH -p sapphire,shared
#SBATCH -c 36
#SBATCH --mem=43G
#SBATCH -t 00:26:00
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
SAVED=results/studies/smearing_paper/logs/config.yaml
if [ -f "$SAVED" ]; then MODE=resume; RESUME=--resume; else MODE=fresh; RESUME=; fi
echo "=== smearing_paper  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
python run.py configs/smearing_paper.yaml --jobs "$JOBS" $RESUME     # $RESUME unquoted: empty when fresh
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
