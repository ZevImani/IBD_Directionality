#!/bin/bash
# Joins the two phase_space_t20 shards (slurm/phase_space_t20.sh) into results/studies/phase_space_t20/ and
# writes summary.csv and the plots (run.py --merge-shards 2: concatenates trials.csv, then finishes as
# --resume, so it would also run any grid point a shard missed, on the CPU only if no EMD point is missing).
# Submit with a dependency on the array (see slurm/phase_space_t20.sh):
#   sbatch --dependency=afterok:<array job id> slurm/phase_space_t20_merge.sh
# Size: reading ~20 MB of trials, summary and one 3-panel plot: about a minute (the K = 2 timing run's
#   load + plot took ~30 s), 1 core; memory ~1.5 GB (the event pool is loaded at start-up: 1.36 GB MaxRSS
#   in the paper_angle_fndcell timing run) x 1.15 -> 2G. 10 min is the FASRC minimum request.
#SBATCH -J phase_space_t20_merge
#SBATCH -p sapphire,shared
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 00:10:00
#SBATCH -o results/slurm_logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc >/dev/null 2>&1 || true
conda activate ldm
set -u
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
python run.py configs/phase_space_t20.yaml --merge-shards 2 --jobs 1
