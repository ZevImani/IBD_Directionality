#!/bin/bash
# CRLB vs theta (dirreco/fisher.py --theta): continuous and cell-hop bounds at theta = 0-45 deg, CPU only.
# Submit from the repo root:
#   sbatch slurm/crlb_angle.sh                                   # 50, 100, 150 mm
#   sbatch --export=ALL,PITCHES=100,150 slurm/crlb_angle.sh      # see OUTPUT before dropping 50
#
# OUTPUT: fisher.py picks the file name itself (there is no output-path option): any --theta other than "0"
#   writes results/crlb/crlb_angle.{csv,txt}, so results/crlb/crlb.csv (read by the crlb and capacity figures)
#   is NOT touched. But crlb_angle.csv is rewritten whole with only the pitches of this run. The tracked copy
#   holds the 50 mm sweep (interactive job 63475321) that the angle figure draws for cnn_angle, so 50 is kept
#   in PITCHES: it is recomputed (fisher.py is deterministic on the real pool) rather than lost.
#   The default K = 4,8,12 adds crlb_cont_K4/K12 columns that the 50 mm file (run with --K 8) lacked;
#   crlb_cont (= K8) and crlb_disc, the columns the figure uses, do not depend on K.
#
# Requests = ~1.25 x MEASURED per-pitch times (2026-11-28):
#   Per theta, per pitch, default K, sapphire, 4 cores: results/crlb/crlb.txt from crlb.sh job 61359345:
#     50 mm 14 s, 100 mm 6 s, 150 mm 2 s -> 22 s per theta (the 50 mm theta sweep in 63475321, --K 8,
#     took 5-6 s per theta, so K = 12 is most of the 14 s).
#   10 theta x 22 s = 220 s, + ~1 s per theta for the rotated copy of the 9M-event pool, + ~10 s imports
#   and loading (63475321 steps .1/.2, probably the 50 mm sweep: 66-67 s for ~57 s of work) = ~4.0 min
#   x 1.25 = 5.0 -> 6 min (rounded up; the same as crlb.sh).
#   Memory: crlb.sh MaxRSS 1.26-1.71 GiB (61359345, 61356541) on the full pool; the theta sweep steps
#   1.16-1.25 GiB. The rotated copy (9M x 2 x 8 B = 0.14 GB, at most ~3 alive) fits inside the larger value:
#   1.71 GiB x 1.25 = 2.14 GiB -> 2200M, as crlb.sh.
#SBATCH -J crlb_angle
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
PITCHES=${PITCHES:-50,100,150}
THETAS=${THETAS:-0,5,10,15,20,25,30,35,40,45}
echo "=== crlb_angle  $(date)  on $(hostname)  pitches=$PITCHES  theta=$THETAS"
python -u -m dirreco.fisher --pitches "$PITCHES" --theta "$THETAS"
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
