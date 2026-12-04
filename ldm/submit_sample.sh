#!/bin/bash
# Generate events with a trained model, then run the quality tests on them. Submit from ldm/:
#   sbatch submit_sample.sh logs/<run>/checkpoints/last.ckpt <name> [n_events] [extra sample.py args]
#   sbatch submit_sample.sh logs/<run>/checkpoints/last.ckpt closure_v1 2000000
#   sbatch submit_sample.sh logs/<run>/checkpoints/last.ckpt full_v1 9000000 --ddim-steps 0   # ancestral DDPM
# Writes samples/<name>/{vertices,captures}.npy + meta.json, and samples/<name>/eval/ (evaluate.py).
#
# Requests = ~1.2x the cost MEASURED on 2026-11-16 on an A100 MIG 3g.20gb slice:
#   Sampling is compute-bound (5.6 TFLOP/s fp32) and linear in steps and events:
#     DDIM-250: 560 us/event (262k events in 147 s), GPU peak 4.1 GB at the default batch of 262,144.
#     DDIM-1000 (the default): ~2.2 ms/event -> 2M events ~75 min, 9M events ~5.6 h.
#   evaluate.py: ~1 min, 1.6 GB (measured on CPU).
#   Default request fits 2M events at 1000 steps: 1.2 x 77 min -> -t 0-01:35. For 9M events pass
#   -t 0-06:45 on the sbatch line. Host RAM for sampling not measured (estimate ~3.5 GB for 9M) -> 5G.
#   iaifi_gpu is full A100-SXM4-80GB, 2.5x the MIG rate: 0.88 ms/event for DDIM-1000 or ancestral
#     (job 63825910, e137_ddpm: 2M in 1754 s, job 31.9 min, MaxRSS 0.70 GB with evaluate.py).
#     10M ancestral (e137_ddpm_10M, 2026-12-03): 10M x 0.88 ms = 147 min + ~2 min evaluate, x1.15
#     -> -t 0-02:55. Host RAM not measured at 10M: ~0.85 GB of float64 arrays on top of 0.7 GB -> --mem=3G.
#     Measured (job 65961442, 2026-12-04): 2:29:00 (sampling 8748 s = 0.87 ms/event), MaxRSS 1.07 GB.
#     sbatch -t 0-02:55 --mem=3G submit_sample.sh logs/2026-11-17T00-25-22_ibd-ddpm/checkpoints/epoch=000137.ckpt \
#         e137_ddpm_10M 10000000 --ddim-steps 0 --seed 2
#   sample.py writes its measured time to samples/<name>/meta.json ("seconds").
#   CPU: one Python thread drives the GPU -> -c 1 (ldm_eval_gen at -c 2 used ~0.93 cores, 2026-11-24/26).
#SBATCH -J ldm_sample
#SBATCH -p iaifi_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 1
#SBATCH --mem=5G
#SBATCH -t 0-01:35
#SBATCH -o logs/slurm-%x-%j.out
#SBATCH --mail-type=END,FAIL
# Mail goes to the address on your cluster account; add --mail-user=<address> on the sbatch line to override.

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc >/dev/null 2>&1 || true
conda activate ldm
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib

CKPT=${1:?checkpoint}; NAME=${2:?name}; N=${3:-2000000}
shift $(( $# < 3 ? $# : 3 ))
python -u sample.py -r "$CKPT" -n "$N" -o "samples/$NAME" "$@"
python -u evaluate.py "samples/$NAME"
