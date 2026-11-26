#!/bin/bash
# Re-run every CPU study and make its figures.   Submit from the repo root:
#   sbatch slurm/reproduce_cpu.sh                                  # all CPU studies, ~11.4 min measured
#   STUDIES="scaling smearing" sbatch slurm/reproduce_cpu.sh
#
# Requests (resized 2026-11-26 from the first full run, job 61323086, 2026-11-16, 16 cores on sapphire):
#   Time: 11.4 min measured x 1.25 = 14.3 -> 15 min. The model had predicted 15.7 min. angle_sweep took
#     7.1 min of it (424 s), fnd_refine 95 s, the other four 3-30 s each (run.log), plus load and plots.
#     That run predates the refactor (it wrote to results/runs/) and has not been re-timed since.
#   Memory: kept at 19G, NOT 1.25 x the measured 7.05 GiB MaxRSS. sacct samples memory every 30 s
#     (JobAcctGatherFrequency=task=30), and smearing ran for 3 s, so its peak was almost surely missed.
#     smearing gives each of its 12 tasks a private smeared copy of the pool. Measured with memwatch at
#     3 workers: 4.33 GB = 0.75 main + 1.2 per worker. 12 tasks at once -> 0.75 + 12 x 1.2 = 15.2 GB
#     x 1.25 = 19G. Every other study is covered by the 7.05 GiB measurement.
#     Without smearing (STUDIES=...): --mem=9G (7.05 x 1.25).
#SBATCH -J emd_cpu
#SBATCH -p sapphire
#SBATCH -c 16
#SBATCH --mem=19G
#SBATCH -t 00:15:00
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
JOBS=${JOBS:-$SLURM_CPUS_PER_TASK}
STUDIES=${STUDIES:-"capacity_exposure scaling fnd_refine smearing phase_space angle_sweep"}
for s in $STUDIES; do
    echo "=== $s  $(date)"
    python run.py configs/$s.yaml --jobs "$JOBS"
done
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
