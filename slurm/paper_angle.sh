#!/bin/bash
# paper_angle: the headline angle study (configs/paper_angle.yaml): centroid x2, full-circle FND, sliced EMD
# split-half and 20N template (continuous, and cell-hop from 50 mm up) at theta_true = 0-45 deg in 5-deg steps,
# pitch 150 / 50 / 5 mm, N = 300 and 3000, K = 500, same samples. 60 tasks. CPU only.
# Submit from the repo root:
#   sbatch slurm/paper_angle.sh
#
# MODELLED (2026-11-28), not timed: no run of this config exists yet. Re-time first if possible
# (interactive CPU node, ~2 min):  python run.py configs/paper_angle.yaml --K 2 --jobs 1 --tag timing
#   then per-task seconds x 250 (K) x 1.2 (load) and redo the schedule below.
# Base: paper_main's K = 2 one-core run (interactive job 63819397, 2026-11-26, holy8a Sapphire Rapids,
#   results/studies/paper_main_timing/logs/run.log). Same methods and settings plus emd_exact (max_N 1000).
#   - N = 3000 (no emd_exact there, so as measured): 150 mm 3.0-3.1 s, 50 mm 3.2 s, 5 mm 2.9 s per K = 2
#     task; theta 0 and 30 cost the same.
#   - N = 300: 1.4 s per K = 2 task at every pitch, but emd_exact is most of it. Its share: 6.6 s per
#     estimate at N = 1k (emd_crlb.sh header) x (300/1000)^2.1 (slurm/README) = 0.53 s, x 2 trials =
#     1.05 s. The rest checks out: N = 1k tasks 14.2 s - 2 x 6.6 = 1.0 s, and N = 3k's 3.0 s / 10 = 0.3 s,
#     so non-exact ~0.1 s per 100 events. Modelled 0.4 s (rounded up); 1.4 s is a hard upper bound.
#   Scale: x 250 (K = 500 vs 2) x 1.2 (load factor: emd_crlb's K = 2 one-core run predicted 11.1 CPU-h,
#   its K = 200 run on 24 workers summed 13.3; paper_main came in at 39.2 min vs 39.7 modelled with it):
#     N = 3k: 150 mm 915 s, 50 mm 960 s, 5 mm 870 s (10 tasks each) = 7.6 CPU-h
#     N = 300: 120 s per task (upper bound 420 s), 30 tasks = 1.0 CPU-h (bound 3.5)
#     -> 8.6 CPU-h in total (bound 11.1). (A K factor of 500 instead of 250 would give ~23 CPU-h.)
# Workers: the engine orders tasks by N only (all N = 3k first, then N = 300, imap_unordered). Simulated
#   on the costs above (run time, before load/plots):
#     workers        24     30     32     36     40     48
#     model (min)   29.8   18.0   17.2   16.0   16.0   16.0
#     bound (min)   30.0   23.0   23.0   22.2   21.0   16.0
#   From 34 workers the model sits on its floor, the longest single task (50 mm, N = 3k, 960 s). 40 chosen:
#   all 30 N = 3k tasks start in the first wave, and the 10 spare workers absorb N = 300 tasks up to the
#   hard upper bound within the time request. 48 would make even the bound 16 min, for 8 more cores held.
# Time: 16.0 min + 1.5 min load/plots (paper_main: 1.0 min) = 17.5 min x 1.3 = 22.75 -> 23 min.
#   The N = 300 upper bound (emd_exact never dropped) gives 21.0 + 1.5 = 22.5 min, also inside 23.
#   Sapphire Rapids timings only; shared's Cascade Lake cores are untimed and run.py has no resume.
# Memory: paper_main measured MaxRSS 14.76 GiB on 28 workers (job 63825859) = ~0.7 GiB main + 0.50 per
#   worker (emd_crlb: 0.74 per worker on older code). paper_angle's largest template is 20 x 3000 = 60k
#   events (paper_main: 200k), so per worker it is probably less, but that is not measured; 0.50 is kept.
#   0.7 + 40 x 0.50 = 20.7 GiB x 1.25 = 25.9 -> 26G.
# Disk: trials.csv ~30 MB (60 points x 500 trials x 5-7 methods), untracked.
#SBATCH -J paper_angle
# Partition: sapphire only (as paper_main.sh). If sapphire queues long: sbatch -p sapphire,shared -t 00:30:00 ...
#   (the 30 min assumes Cascade Lake is <= 1.3x slower, as paper_main.sh's 1:05 alternative does; untimed)
#SBATCH -p sapphire
#SBATCH -c 40
#SBATCH --mem=26G
#SBATCH -t 00:23:00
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
echo "=== paper_angle  $(date)  on $(hostname)  jobs=$JOBS"
python run.py configs/paper_angle.yaml --jobs "$JOBS"
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
