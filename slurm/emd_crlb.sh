#!/bin/bash
# emd_crlb: EMD vs centroid vs CRLB, continuous and cell-hop readout (configs/emd_crlb.yaml).
# CPU only (torch runs the large-template sliced W1 on the CPU workers). Submit from the repo root:
#   sbatch slurm/emd_crlb.sh
#   python -m dirreco.selftest_emd     # optional first, on an interactive node: checks + timings
#
# Requests = 1.25 x MEASURED (2026-11-26, interactive job 63795499 step 1: K = 200, 24 workers, Sapphire
#   Rapids node holy8a24401, code from before the shared-sort emd_sliced):
#   Time: step elapsed 40.8 min (run 40.0 min + load/plots) x 1.25 = 51 min.
#     The tail is the N = 1k tasks (emd_exact, 1735-1919 s each). The engine orders tasks by N only, so
#     with 24 workers 6 of them wait for the N = 3k tasks (542-683 s). Simulating that schedule on the
#     measured task times gives 40.0 min, matching the run.
#     The new code only speeds up emd_sliced: 3.5x, and emd_sliced_t20 1.3x (FINDINGS.md EMD notes). The model
#     is 36.7 min on 24 workers; emd_exact is unchanged, so most of the tail stays. Not re-measured,
#     so the request stays on the measured 40.8 min.
#     With 30 workers every N >= 1k task starts at once: 32 min modelled, so
#     sbatch -c 30 --mem=29G -t 00:42:00 slurm/emd_crlb.sh  (memory (0.7 + 30 x 0.74) x 1.25 = 28.6 GiB).
#     Measured on Sapphire Rapids only; shared's Cascade Lake cores were never timed. If the job lands
#     there it may run out of time (pass -p sapphire, or -t 01:05:00).
#   Memory: MaxRSS 18.5 GiB (19,362,148 KiB) x 1.25 = 23.1 -> 24G. The earlier model was 0.75 GB main
#     + 0.82 GB per worker (summed PSS, 4 workers) = 20.4 GB.
#   Compute: 13.3 CPU-h (sum of run.log task seconds). The K = 2 one-core run (400 s, job 63595732)
#     predicted 11.1, so the load factor at 24 workers is 1.2.
#   Per-estimate cost (gpu_test, one core, 2026-11-25) at N = 10k: emd_sliced_t20 6.3 s (torch CPU),
#     emd_sliced 1.7 s, *_disc_t20 0.7 s each; at N = 1k: emd_exact 6.6 s (continuous POT, max_N 1000).
#SBATCH -J emd_crlb
# Partition: sapphire only (2026-11-26). The request is from Sapphire Rapids timings and run.py has no resume,
#   so a timeout on shared's untimed Cascade Lake cores loses the run. If sapphire queues long:
#   sbatch -p sapphire,shared -t 01:05:00 ...
#SBATCH -p sapphire
#SBATCH -c 24
#SBATCH --mem=24G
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
echo "=== emd_crlb  $(date)"
python run.py configs/emd_crlb.yaml --jobs "$JOBS"
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
