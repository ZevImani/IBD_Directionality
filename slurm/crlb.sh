#!/bin/bash
# Data-driven Cramer-Rao bound (dirreco/fisher.py): Gaussian self-test, then the real pool -> results/crlb/.
# Submit from the repo root:
#   sbatch slurm/crlb.sh
#
# Requests = ~1.25 x MEASURED (sapphire, 4 cores, 2026-11-16; the default run's code is unchanged since):
#   Two runs: job 61356541 3.8 min, MaxRSS 1.71 GiB; job 61359345 (wrote the current results/crlb/crlb.txt)
#   4.8 min, MaxRSS 1.26 GiB. The old "1.8 GB measured" in this header was 61356541's MaxRSS
#   (1,796,656 KiB = 1.84 GB). Sized on the larger of each:
#   Time: 4.8 min x 1.25 = 6 min.   Memory: 1.71 GiB x 1.25 = 2.14 GiB -> 2200M.
#   (sacct samples every 30 s, so a short peak can be missed. If it is OOM-killed, go back to 3G.)
#SBATCH -J crlb
#SBATCH -p sapphire
#SBATCH -c 4
#SBATCH --mem=2200M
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
export CUDA_VISIBLE_DEVICES=""
python -u -m dirreco.fisher --selftest
python -u -m dirreco.fisher
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
