#!/bin/bash
# capacity_paper: Paper C Fig. 4 and the exposure figure, every estimator on the same draws over the same
# range (configs/capacity_paper.yaml): centroid x2, |sin| FND with N and 20N references, EMD 20N
# (continuous; cell-hop >= 50 mm), CNN cont/disc (chunked above N = 10k); 150/50/5 mm; N = 100-10k and
# n_total = 1k-100k; theta_true 0/30; K = 200; measured events from the CNN holdout [0, 2M), references
# from [2M, end). 60 tasks. GPU (CNN; EMD 20N templates on cuda). Submit from the repo root:
#   sbatch slurm/capacity_paper.sh
# The script passes --resume when logs/config.yaml exists.
#
# TIMED 2026-12-10 (interactive gpu_test 1118523, A100 MIG 3g.20gb, 2 workers; results/studies/
#   capacity_paper_timing): K = 2 run of the full grid, 68.4 s of tasks after ~60 s start-up (loading
#   both pools and five ResNet-50 checkpoints), wall 2:12, MaxRSS 4.12 GB. All 8 methods ran at every
#   point they apply to (cell-hop EMD/CNN not at 5 mm, by design). The n_total = 1e5 tasks dominate:
#   8-17.5 s per task at K = 2 (N = 7.7k-100k, 20N templates up to 2M events).
#   NOTE: 4.12 GB was /usr/bin/time's single-process peak; the step's sacct MaxRSS (all processes)
#   was 5.10 GB, and that is sampled, so short peaks can be higher.
# RUN 1, 2026-12-10, job 1123034 (5G, 2:20, -c 2): TIMEOUT after 58/60 grid points. The two
#   dx=5 n_total=1e5 workers (N = 99.6k, R = 2M) were OOM-killed at the 5G limit; mp.Pool then
#   waited for their lost tasks and idled 42 min to the time limit (hence 68% CPU over the whole job;
#   2 cores fully busy while working). The engine now uses ProcessPoolExecutor, which stops on a
#   dead worker. Measured at K = 200: dx=50 n_total=1e5 took 1961-1987 s per task (2 in parallel),
#   dx=150 208 s, everything with n_total <= 3e4 or N <= 1e4 <= 623 s. GPU util 4% (CNN + EMD only).
# RUN 2 (resume, the two dx=5 n_total=1e5 points in parallel): at K = 2 they took 16.5 s vs 17.5 s
#   for dx=50, so ~2000 s each + ~1 min start-up = ~35 min, x 1.15 -> 40 min; 45 min requested.
#   Memory: OOM at 5G, sampled peak 5.10 GB is a lower bound -> 8G.
#   Ran instead on interactive gpu_test 1179133 (MIG 3g.20gb, 2 cores, 10G), 2026-12-10: 1512-1526 s
#   per point, wall 26 min incl. plots, 195% CPU, sacct MaxRSS 4.89 GB (both workers + parent).
#   A fresh full run would need ~2.1 h (87 min for the other 58 points + 26 min) -> -t 2:30, --mem 8G.
#SBATCH -J capacity_paper
#SBATCH -p iaifi_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:45:00
#SBATCH -o results/slurm_logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -eo pipefail          # no -u yet: ~/.bashrc and conda's activate scripts use unset variables
cd "$SLURM_SUBMIT_DIR"
source ~/.bashrc >/dev/null 2>&1 || true
conda activate ldm
set -u
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, sys; ok = torch.cuda.is_available(); print('torch.cuda.is_available():', ok); sys.exit(0 if ok else 1)"
JOBS=${JOBS:-$SLURM_CPUS_PER_TASK}
SAVED=results/studies/capacity_paper/logs/config.yaml
if [ -f "$SAVED" ]; then MODE=resume; RESUME=--resume; else MODE=fresh; RESUME=; fi
echo "=== capacity_paper  $(date)  on $(hostname)  jobs=$JOBS  mode=$MODE"
python run.py configs/capacity_paper.yaml --jobs "$JOBS" $RESUME     # $RESUME unquoted: empty when fresh
echo "=== done $(date)   (check usage afterwards with: seff $SLURM_JOB_ID)"
