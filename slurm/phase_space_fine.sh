#!/bin/bash
# phase_space_fine (configs/phase_space_fine.yaml): sigma_theta over (pitch, N) at K = 200 for the paper's 3D
# phase-space figure. 12 pitches (0.5-150 mm) x 15 N (100-500k), theta_true = 0: 179 tasks (N = 500k at 150 mm
# is skipped, usable pool < 2N). Methods: centroid cont/disc and emd_sliced (device: cuda) at all N, fnd_parab
# (CPU) at N <= 100k. One GPU, shared by all workers. Submit from the repo root (the same line resumes or
# starts fresh, see "Resume"):
#   sbatch slurm/phase_space_fine.sh
#
# TIMED 2026-12-03 (interactive gpu_test 65960266, A100 MIG 3g.20gb, 4 cores, holygpu7c26105; working tree at
#   80fbd46 + the emd_sliced device change): K = 2 run of the full grid, --jobs 4:
#   run 106.3 s, 422 s of task time summed over 179 tasks (workers ~100% busy). By N, summed task s (max):
#   N = 500k 157 s (19.6, the first wave incl. CUDA warm-up; 10.7-11.9 after), 200k 52 (5.1),
#   100k 78 (10.8, FND at 1 mm), 50k 40 (5.7), <= 30k 1.0-3.9 per task. Peak PSS 4,834 MB (slurm/memwatch.sh;
#   sacct MaxRSS 4.02 GiB), 6:46 CPU in 2:15 = 3.0 of 4 cores.
#   Per estimate, one process on the MIG slice (logs/emd_device_probe.py in results/studies/phase_space_fine_timing):
#   emd_sliced cuda 0.019 / 0.029 / 0.215 / 1.16 s at N = 1k / 10k / 100k / 500k; numpy 0.041 / 0.56 / 6.27 s.
# Model: K = 200 = task seconds x 100 (per-task overhead and warm-up scaled too: conservative) = 42,200
#   worker-s = 11.7 worker-h at 4 workers per 3g.20gb slice. The longest task is ~1100 s (N = 500k or 1 mm 100k).
# Workers: 12 on a full A100. A full A100 has 7/3 of a 3g.20gb slice's compute, so 12 workers load it like
#   ~5 per slice, close to the timed 4: per-task times should carry over. 42,200 / 12 = 3517 s = 59 min; all 11
#   N = 500k tasks start in wave 1 (largest N first). More workers would put more processes on the one GPU than
#   were timed (16: modelled 44 min if the GPU keeps up, unmeasured).
# Time: 59 min + ~1.5 min start-up, load and 5 plots (the timing run: 28 s outside run.py) = 60.5 min x 1.25
#   (a x100 extrapolation from K = 2) = 76 min.
# Memory: 4.83 GB PSS at 4 workers = ~0.7 main + ~1.03 per worker (CUDA context ~1 GB host each, as in
#   slurm/README.md) -> 0.7 + 12 x 1.03 = 13.1 GB x 1.15 = 15G.
# GPU memory: <= ~1 GB per worker (context + N = 500k projections) x 12: fits a 40 or 80 GB A100.
# Cores: one per worker (-c 12); FND runs on the CPU in each worker, EMD launches from it.
# Resume: if results/studies/phase_space_fine/logs/config.yaml exists, the script passes --resume, so a timeout
#   only costs the tasks still running (seeds are per grid point; bit-identical to an uninterrupted run).
#   The --tag timing run writes to phase_space_fine_timing, so it does not trigger a resume here.
# Partition: iaifi_gpu, 1 GPU (budget 2-3 GPUs). Disk: trials.csv ~179 x 200 x <= 4 rows, ~15 MB.
#
# FIRST RUN 2026-12-03, job 65961563 (holygpu8a27103, 12 workers): TIMEOUT at 1:16:16 with 82 of 179 grid
#   points done (every N >= 20k, 10 of 12 at N = 10k, 1 at 5k). The model above was ~1.9x low at large N:
#   N = 500k tasks took 2183-2201 s (modelled ~1100), N = 200k 789-945 s (~520); at N = 5k-100k the full/K = 2
#   ratio was 66-120 (the model's x100 held). 12 processes on one A100 do not keep the MIG-slice per-task
#   times. 53,700 worker-s of tasks done, more than the 42,200 modelled for the whole grid. seff: 98% CPU
#   efficiency over 12 cores, MaxRSS 10.89 GB.
# RESUME (sizes below): 97 tasks left, all N <= 10k: 44.8 task-s at K = 2 x 110 (measured 10k ratio, 105)
#   = 4,930 worker-s / 12 = 6.9 min, longest task ~2-3 min (N = 10k at 2 mm). + ~1 min checks, start-up and load,
#   + ~1 min for 5 plots from the full trials.csv = 9 min x 1.25 = 11 -> 15 min. Memory 10.89 GB x 1.15 = 13G.
#   MEASURED 2026-12-04, job 66032502: 9:36 (run.py 555 s), MaxRSS 9.97 GiB, 11.0 of 12 cores busy. All 179 points done.
#   For a fresh run of the whole grid, override: sbatch -t 02:30:00 --mem=13G slurm/phase_space_fine.sh
#   (75 min of measured work through N >= 20k + ~7 min, x 1.25, plus start-up; unmeasured as one run).
#SBATCH -J phase_space_fine
#SBATCH -p iaifi_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=13G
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
nvidia-smi -L
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA: emd_sliced has device: cuda'"
JOBS=${JOBS:-$SLURM_CPUS_PER_TASK}
SAVED=results/studies/phase_space_fine/logs/config.yaml
if [ -f "$SAVED" ]; then
    MODE=resume; RESUME=--resume
else
    MODE=fresh;  RESUME=
fi
echo "=== phase_space_fine  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
if [ "$MODE" = resume ]; then
    echo "    ($SAVED exists: running only the grid points missing from trials.csv)"
else
    echo "    (no $SAVED: fresh run of all 179 grid points)"
fi
python run.py configs/phase_space_fine.yaml --jobs "$JOBS" $RESUME     # $RESUME unquoted: empty when fresh
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
