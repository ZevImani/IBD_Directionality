# IBD directional reconstruction in segmented detectors

This repository accompanies a paper in preparation on the limits of directional reconstruction in segmented antineutrino detectors. In inverse beta decay (IBD), the displacement from the prompt vertex to the neutron capture carries a weak memory of the antineutrino direction. The code measures how well different estimators recover that direction from N events, as a function of the segment pitch Δx, the event count, the exposure, vertex smearing and the direction itself, and compares them with the Cramér–Rao bound (CRLB).

Estimators:

- the **centroid** of the displacements, on exact positions or on detector cells;
- **FND**, template matching with the Frobenius norm of the difference of 2D histograms;
- **optimal-transport (EMD) template matching**: sliced, exact and entropic (Sinkhorn) Wasserstein distances, balanced and unbalanced, plus kernel (MMD) baselines;
- a **CNN** (ResNet-50).

The repository also has a diffusion-model generator for IBD events (`ldm/`), used for a closure test.

The physics and the original analysis scripts are by Max Dornfest. The pipeline here is a refactor of those scripts, which are kept in `archive/`. Detailed results, the run history of every study and the validation checks are in **[docs/FINDINGS.md](docs/FINDINGS.md)**.

```
dataset/*.npy ──► data + augment ──► reco methods ──► trials.csv ──► summary.csv ──► figures
                 dirreco/data.py     dirreco/methods/   dirreco/engine.py  dirreco/results.py  dirreco/plots.py
                 dirreco/augment.py
                            driven by   configs/<study>.yaml   via   run.py  /  plot.py
```

## Setup

**Environment.** Everything (pipeline, CNN, LDM) runs in one conda environment with Python 3.8:

```bash
cd ldm && conda env create -f environment.yaml && cd ..   # creates the env "ldm"
conda activate ldm
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib    # needed if the system libstdc++ is too old for matplotlib/PIL
```

Most methods run on a CPU. `emd_sinkhorn` and `mmd` use geomloss and want a GPU; `emd_sliced` and `cnn` use one if present.

**Data.** The Monte Carlo event pool (456 MB) is not in git:

| File | Shape | Size |
|---|---|---|
| `fid_vertices.npy` | (8,999,997 × 3) | 216 MB |
| `fid_captures.npy` | (9,999,999 × 3) | 240 MB |

Positions are MC truth in mm, and `captures[3:]` pairs 1:1 with `vertices[:]`. The files are available from the authors on request; put them in `dataset/`. On the FASRC cluster, iaifi_lab members can link the shared copy: `ln -s /n/holylabs/LABS/iaifi_lab/Lab/emd_paper_dataset dataset`.

**What's in git:** code, configs, Slurm scripts, docs, Max's original result tables (`results/legacy_tables/`), the CRLB tables (`results/crlb/`) and, for each study, its figures plus `summary.csv`, the resolved `config.yaml` and `run.log`.

**What's not in git:** the dataset, the model weights (`cnn/checkpoints/`; train them with `cnn/`), the LDM training runs, and the per-trial `trials.csv` files (rerun the study to get them).

## Quick start

```bash
python run.py configs/smoke.yaml --jobs 4         # ~30 s: every method runs, sign convention
python run.py configs/paper_main.yaml --jobs 16   # a study -> results/studies/paper_main/
python plot.py paper_main                         # re-plot from the saved run
python plot.py paper_main --format png,pdf        # also write vector PDFs
python plot.py legacy:capacity_exposure           # plot Max's original tables with the same code
```

**`run.py` overrides:** `--K`, `--pitch 50,5`, `--N 1000,5000`, `--n-total ...`, `--methods a,b`, `--seed`, `--jobs`, `--tag`, `--no-plot`.
- `--data DIR` runs the study on `DIR/vertices.npy` + `DIR/captures.npy`, paired 1:1 (for example generated events from `ldm/sample.py`).
- A run with overrides writes to `<study>_custom/`, or to `<study>_<tag>/` with `--tag`.
- `run.py` pins BLAS/OpenMP to one thread per worker, because multithreaded BLAS inside `--jobs` workers was 200× slower.

**Resuming and splitting runs.** Each grid point has its own seed, so results don't depend on `--jobs`, and a run can be resumed or split.
- `--resume`, with the same config, overrides and `--tag`, keeps the grid points already in `trials.csv` and runs only the missing ones. The result is bit-identical to an uninterrupted run.
- `--shard i/n` runs shard i of n of the grid into `<study>_shard<i>of<n>/`, and `--merge-shards n` joins the shards into `<study>/`.

**On a Slurm cluster.** `slurm/` has a submit script for each large study, for example `sbatch slurm/paper_main.sh`. The requests are sized from measured runs ([slurm/README.md](slurm/README.md)), and the partition names are FASRC's. `slurm/reproduce_cpu.sh` and `slurm/reproduce_gpu.sh` rerun the early exploratory studies in one job each.

## Layout

| Path | What |
|---|---|
| `run.py`, `plot.py` | The two entry points: run a study, (re)draw its figures |
| `configs/` | One YAML per study: sweep, methods, augmentations, figures |
| `dirreco/data.py` | Loads the paired vertex/capture pool; `Geometry` (cells, the \|r\| > Δx/√2 cut, binning) |
| `dirreco/augment.py` | Input augmentations (vertex smearing) |
| `dirreco/methods/` | Reconstruction methods, one registry |
| `dirreco/engine.py` | Sweep runner: sampling, θ injection, per-trial output |
| `dirreco/cellhop.py` | Runner for `kind: cellhop` configs (matched incident-count design on cell hops) |
| `dirreco/results.py` | Summary statistics; readers for runs and legacy tables |
| `dirreco/plots.py` | Every figure, each a function of a run |
| `dirreco/fisher.py` | Data-driven Cramér–Rao bound on θ per pitch, continuous and cell-hop readout (`python -m dirreco.fisher` → `results/crlb/`) |
| `dirreco/selftest_emd.py` | Equivalence and injection-recovery checks for the EMD methods |
| `results/studies/<study>/` | One folder per study, replaced on rerun: `plots/`, and `logs/` with `config.yaml`, `summary.csv`, `run.log` and (local only) `trials.csv`. `<study>_timing/` folders are short K = 1–2 runs used to size Slurm requests |
| `results/legacy_tables/` | Max's original `.txt` tables, inputs for `plot.py legacy:*` |
| `cnn/` | The ResNet-50 direction CNN: training and evaluation. See [cnn/README.md](cnn/README.md) |
| `ldm/` | Diffusion generator for IBD events, its quality tests and the closure test. See [ldm/README.md](ldm/README.md) |
| `slurm/` | Submit scripts and their sizing notes |
| `archive/` | Max's pre-refactor scripts and docs, kept for reference (not maintained) |
| `docs/FINDINGS.md` | Results, run history and validation |

## How a run works

For each grid point (augmentation × pitch × N or n_total × θ_true), the engine:

1. **Augments** the pool, for example by smearing the vertices. `apply_to: both` augments the measurement and the reference; `apply_to: meas` leaves the template clean.
2. **Cuts** to usable events, |r| > Δx/√2 for the displacement r, and records the efficiency `eff`. It also records `theta0` = σ⊥/r̄, the centroid's asymptotic Θ on that sample.
3. **Runs K trials.** Each trial draws disjoint usable events: N for the measurement, rotated counterclockwise by θ_true, and N (or k·N, see `ref_mult`) for the reference at θ = 0. `data: {max_events: M, ref_from: M}` takes measurements from events [0, M) and references from [M, end), for example to keep the measurement inside a CNN's held-out set.
4. **Estimates** θ̂ with every method and writes one row per trial and method to `trials.csv`.

`summary.csv` holds, per grid point and method: `K mean bias sigma sigma_err sigma_circ rho Theta Theta_err Theta_exp eta`. σ is the ddof = 1 standard deviation of θ̂ − θ_true about its circular mean, and `sigma_err` = σ/√(2(K−1)). Θ = σ√N, Θ_exp = σ√n_total and η = (theta0/Θ)².

`kind: cellhop` configs use a different runner, which follows Max's design: a fixed number of incident events per trial, only nonzero cell hops enter the estimators, and the templates rotate while the measurement doesn't ([details](docs/FINDINGS.md#method-details)).

`logs/run.log` records the host, Slurm job, versions, command and git commit of each run; if tracked files differed from that commit, the diff is saved next to it.

## Reconstruction methods

| `type` | What it does |
|---|---|
| `centroid` | atan2 of the mean displacement. `discrete: true` uses cell centres (the detector readout). `weight_power: p` (default 1) takes the direction of Σ r_k^p û_k instead, with r the displacement length in that readout: 0.5 = √r weighting, 0 = unit-vector (circular) mean; zero-length cell hops get weight 0 |
| `fnd` | Template matching with the Frobenius norm of the difference of 2D count histograms (bin = pitch by default; `bin_mm` decouples it). `discrete: true`: histogram of measured cell hops against cloud-in-cell templates |
| `emd_sliced` | Sliced Wasserstein-1 distance on unbinned points (`n_proj` directions; `reduce: max` for max-sliced). `discrete: true`: cell-hop readout |
| `emd_exact` | Exact 2D W1 (POT network simplex); `unbalanced: kr` (Kantorovich–Rubinstein) or `partial`. `discrete: true`: cell-hop readout |
| `emd_sinkhorn` | Entropic OT / Sinkhorn divergence (geomloss); `reach` makes it unbalanced |
| `emd_sliced_kr` | Sliced unbalanced W1: exact 1D Kantorovich–Rubinstein per direction |
| `emd_paired` | Index-paired proxy from the original scripts: mean distance over a fixed random pairing. An upper bound on the OT cost, not W1; kept for comparison |
| `mmd` | Kernel distances (energy, Gaussian, Laplacian); not optimal transport |
| `image_l2` | L2 distance between histograms, with the measurement rotated as an image |
| `cnn` | ResNet-50 trained by `cnn/train.py`. Needs no reference sample, but needs a held-out event range (`data: {max_events: ...}`) |

Template methods search for the rotation φ that best matches the reference:

- `scan: [lo, hi, step]` (degrees, inclusive) is the search grid; `[-180, 179, 1]` is the full circle.
- `zoom: [half_width, step]` makes the search two-stage: the coarse `scan` finds the basin, and a fine grid around it is refined. It covers the full circle at a fraction of the cost.
- `refine` locates the minimum: `argmin`, `parabolic` (3-point fit), `sine` (global fit a\|sin((φ−φ₀)/2)\| + c) or `harmonic` (phase of the first Fourier coefficient of the full-circle loss).
- `ref_mult: k` uses a template of k·N events, which approximates a noiseless template. The paper's EMD and FND use k = 20.
- Any method also takes `max_N`, `min_pitch` and `max_grid`; grid points outside them are skipped.

Option lists and implementation notes for each method are in [docs/FINDINGS.md](docs/FINDINGS.md#method-details) and the [EMD notes](docs/FINDINGS.md#emd-notes).

**Extending the pipeline:**
- **A method** is one file in `dirreco/methods/`, decorated with `@register("name")`, plus an import line in `methods/__init__.py`; `dirreco/methods/cnn.py` is a complete example. A template-matching method subclasses `template.ScanMethod` and implements only `loss(meas, ref, geom)`, and gets scanning, refinement and landscape output for free.
- **An augmentation** is a function decorated with `@register` in `augment.py`.
- **A figure** is a function decorated with `@figure` in `plots.py`.
- **A study** is a config in `configs/`.

## Studies

Paper numbers come from studies with K ≥ 200 trials per grid point and full-circle searches:

| Study | What it measures |
|---|---|
| `paper_main`, `paper_main_fnd` | Headline grid: centroids, FND and sliced/exact W1 against the CRLB, pitch 1–150 mm, N = 10²–10⁴ |
| `emd_crlb` | EMD vs centroid vs CRLB with N-event and 20N-event templates, both readouts |
| `phase_space_fine` | σ over 12 pitches (0.5–150 mm) × 15 event counts (10²–5·10⁵) |
| `phase_space_t20` | The same grid for the centroid, EMD and FND with 20N templates (EMD and FND to N = 10⁵) |
| `capacity_paper`, `capacity_paper_fndcell` | All estimators on the same events, at fixed usable and at fixed incident counts, 150/50/5 mm |
| `cellhop_matched` | Matched incident-count comparison on cell hops |
| `landscape_paper`, `landscape_paper_sinkhorn` | Shape of each objective L(φ) over the full circle |
| `smearing_paper` | Vertex smearing 0–50 mm |
| `paper_angle`, `paper_angle_fnd`, `paper_angle_fndcell` | Dependence on the direction relative to the cell lattice |
| `fnd_refinement` | Locating the FND minimum: parabola, \|sin\| fit, harmonic |
| `scan_window` | ±15° search window vs full circle; exact vs sliced vs Sinkhorn W1 |
| `emd_slices`, `emd_slices_cellhop` | Convergence in the number of sliced-W1 projections |
| `cnn_capacity`, `cnn_angle` | CNN vs centroid |
| `ldm_closure` | Closure test: the same study on simulated and on generated events |

The other configs are exploratory or diagnostic, including the first port of Max's studies (`capacity_exposure`, `scaling`, `smearing`, `phase_space`, `angle_sweep`, …); they are kept as the record behind the findings. [docs/FINDINGS.md](docs/FINDINGS.md#studies) lists every config with its settings, run dates and results.

## Paper figures

| Figure | Study | `plot.py` figure name |
|---|---|---|
| Objective shapes | `landscape_paper` | `landscape_shapes` |
| σ over pitch and event count | `phase_space_t20` | `phase2d_multi` |
| Capacity (fixed usable events) | `capacity_paper` | `capacity_pitch_cell` |
| Exposure (fixed incident events) | `capacity_paper` | `exposure_pitch_cell` |
| Matched incident count, cell hops | `cellhop_matched` | `cellhop` |
| Vertex smearing (supplement) | `smearing_paper` | `smearing` |
| FND refinement (appendix) | `fnd_refinement` | `capacity_cont` |

Each is redrawn by `python plot.py <study> --format png,pdf` into `results/studies/<study>/plots/<name>.{png,pdf}`. The paper's file names add the study as a prefix and sometimes a revision suffix.

**Some figures in the paper can't be regenerated from this repository.** The multi-task CNN (CoordConv MTCNN) results, the closure test with that CNN, the full-circle angle sweep and several overlay and diagnostic figures were made with Max Dornfest's separate analysis code, which isn't included here. The CNN in `cnn/` is a different network (ResNet-50) and doesn't reproduce them.

## Checks

| Command | Covers |
|---|---|
| `python run.py configs/smoke.yaml --jobs 4` | Every method runs; an injected θ is recovered with the right sign (~30 s) |
| `python -m dirreco.selftest_emd` | Sliced, large-template and cell-hop EMD equivalences, injection recovery, timings (last output: `results/selftest_emd.log`) |
| `python -m dirreco.fisher` | Cramér–Rao bounds into `results/crlb/`, with a Gaussian self-test |
| `cd ldm && python test_sampler.py` | Diffusion sampler step ratios and exact-denoiser bias (~10 s, CPU) |

## License

MIT; see [LICENSE](LICENSE). `ldm/ldm/` is vendored from [CompVis latent-diffusion](https://github.com/CompVis/latent-diffusion) under its own MIT license ([ldm/LICENSE](ldm/LICENSE)).
