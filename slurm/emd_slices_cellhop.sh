#!/bin/bash
# emd_slices_cellhop: slice-count check for EMD on cell-hop readout (configs/emd_slices_cellhop.yaml):
# sliced W1 with 8 (as in cellhop_matched), 32 and 180 projections on the same draws and banks,
# pitch 150 / 50 / 5 mm, E = 1000 and 10000, theta_true = 0, 30, 137, K = 50. 6 tasks. CPU only.
# Submit from the repo root:
#   sbatch slurm/emd_slices_cellhop.sh
# No --resume for kind: cellhop, so a timeout loses the run.
#
# Sizing (2026-12-09), from the K = 2 timing run (results/studies/emd_slices_cellhop_timing; step
# 827103.2 on a 1-core gpu_test job, sharing that core with another run, so its wall time is ~2x CPU):
#   TotalCPU 304 s for 6 tasks x 3 directions x K = 2. Nearly all of it is the two 5 mm tasks (93 x 93
#   lattice; the 180-projection sorts dominate): about 23 s per (direction, trial) evaluation, the same
#   at E = 1000 and 10000. 50 and 150 mm: about 1.8 and 1.6 s per evaluation.
#   K = 50 x 3 directions = 150 evaluations per task: 5 mm ~3450 s, 50 mm ~270 s, 150 mm ~240 s.
# Workers: 2. Task order is largest E first, finest pitch first (dirreco/cellhop.py):
#   worker A: 5 mm E=1e4 (3450 s), then 50 and 150 mm E=1e3 (~510 s)  -> ~3960 s
#   worker B: 50 and 150 mm E=1e4 (~510 s), then 5 mm E=1e3 (3450 s)  -> ~3960 s
#   Both cores busy to the end.
# Time: 60 s event load + 3960 s = 4020 s = 67 min x 1.15 = 77 min; raised to 90 min because the per-
#   evaluation cost comes from a contended K = 2 run and a timeout loses everything (no resume).
# Memory: MaxRSS 0.96 GiB at 1 worker (827103.2); cellhop_matched used 1.45 GiB at 4 workers
#   (697917.1). 2 workers ~1.2 GiB x 1.15 -> 2G (rounded up).
# Measured (job 832404, 2026-12-10): Elapsed 1:04:57, TotalCPU 2:07:43 (1.97 of 2 cores), MaxRSS 1.17 GiB.
#   The two 5 mm tasks took 3800 s each, close to the 3450 s estimate. A rerun fits -t 01:15:00, --mem=2G.
#SBATCH -J emd_slices_cellhop
#SBATCH -p sapphire,shared
#SBATCH -c 2
#SBATCH --mem=2G
#SBATCH -t 01:30:00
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
echo "=== emd_slices_cellhop  $(date)  on $(hostname)  jobs=$JOBS"
python run.py configs/emd_slices_cellhop.yaml --jobs "$JOBS" --no-plot
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
