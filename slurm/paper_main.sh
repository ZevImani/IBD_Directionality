#!/bin/bash
# paper_main: the headline study (configs/paper_main.yaml): centroid, full-circle FND, sliced and
# exact EMD vs the CRLB at 7 pitches x 5 N x 2 angles, K = 200, same samples. CPU only.
# Submit from the repo root:
#   sbatch slurm/paper_main.sh
#
# *** PROVISIONAL: resize after the K = 2 timing run. *** The request is a MODEL, not a measurement.
#   Timing run (interactive CPU node, ~8-10 min modelled, e.g. salloc -p test -c 2 --mem=4G -t 0:30:00):
#     python run.py configs/paper_main.yaml --K 2 --jobs 1 --tag timing
#   Scale its run.log to K = 200 on this job: per-task seconds x 100 (K) x 1.2 (load factor: emd_crlb's
#   K = 2 one-core run, 400 s, predicted 11.1 CPU-h; its K = 200 run on 24 workers summed 13.3 CPU-h).
#   The engine orders tasks by N only (largest first), so with 28 workers the 14 N = 10k and 14 N = 3k
#   tasks start at once and the N = 1k tasks (emd_exact, the slowest) start as the N = 3k ones finish:
#     wall ~ max(T_3k,max + T_1k,max,  T_10k,max + 2 x T_300,max) + 1.5 min   ->   -t = 1.25 x wall.
#   If the 1 mm tasks are much slower than modelled, the N = 1k, 1 mm task sets the tail.
#
# Model (2026-11-26) for 70 tasks: 7 pitches x 5 N x 2 theta, K = 200:
#   Base: emd_crlb's measured per-task seconds (K = 200, old code, 24 workers on a Sapphire Rapids node,
#     interactive job 63795499 step 1, results/studies/emd_crlb/logs/run.log). N = 1k tasks 1735-1919 s
#     (emd_exact, code unchanged), N = 10k 1955-2297 s, N = 3k 542-683 s.
#   - emd_exact_disc* dropped: their share is kept in the model anyway (small, not separable; conservative).
#   - Shared-sort emd_sliced: N = 10k continuous part x 0.66 (README: sliced 1.96 -> 0.57 s, t20
#     6.2 -> 4.8 s), N = 3k x 0.7, N <= 1k only the non-exact part x 0.7.
#   - fnd_parab, full 1-deg circle (360 angles), per estimate under load, from scaling/phase_space
#     run.logs (job 61323086, 16 workers): N = 10k 1.0 s at 1 mm (G = 450), 0.55 (5), 0.47 (10),
#     0.40 (25), 0.36 (50), 0.3 (100-150); N <= 1k 0.5 s at 1 mm (the G^2 = 202,500-bin floor), <= 0.16
#     elsewhere. Adds <= 200 s per task.
#   - 25 and 10 mm cost like 5 mm (continuous only; cell-hop EMD needs pitch >= 50).
#   -> 15.7 CPU-h; longest task ~1870 s (N = 1k at 100/150 mm). Engine schedule simulated:
#      24 workers 53 min, 28 workers 39 min, 42 workers 31 min. 28 chosen: the jump at 28 is the N = 1k
#      tasks no longer waiting for a free worker.
#   Time: 39 + 1.5 min load/plots = 40.5 min x 1.25 = 51 min, on Sapphire Rapids cores. shared's
#     Cascade Lake cores have never been timed; if the job lands there it may run out of time
#     (pass -p sapphire to avoid that, or -t 01:05:00).
#   Memory: emd_crlb measured MaxRSS 18.5 GiB with 24 workers (63795499.1) = ~0.7 main + 0.74 per worker;
#     28 workers, with more N = 10k (200k-event template) tasks running at once -> ~22 GiB x 1.25 = 28G.
#     FND's chunked histograms add ~0.2 GB per worker, transient, not at the same time as the EMD peak.
#   Alternative: sbatch -c 42 --mem=41G -t 00:41:00 slurm/paper_main.sh: every N >= 1k task starts at
#     once, 31 + 1.5 min modelled; memory 0.7 + 42 x 0.76 = 32.6 GiB x 1.25. Fits a shared node (48 cores).
#   Disk: trials.csv ~15 MB.
#SBATCH -J paper_main
# Partition: sapphire only (2026-11-26). The request is from Sapphire Rapids timings and run.py has no resume,
#   so a timeout on shared's untimed Cascade Lake cores loses the run. If sapphire queues long:
#   sbatch -p sapphire,shared -t 01:05:00 ...
#SBATCH -p sapphire
#SBATCH -c 28
#SBATCH --mem=28G
#SBATCH -t 00:51:00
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
echo "=== paper_main  $(date)  on $(hostname)"
python run.py configs/paper_main.yaml --jobs "$JOBS"
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
