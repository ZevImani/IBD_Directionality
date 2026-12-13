# IBD directional reconstruction (Paper C)

This repo measures how well different estimators recover the neutrino direction from
prompt→capture displacements in a segmented detector. It compares estimators as a function
of segment pitch Δx, event count N, exposure, smearing and so on. The physics and code originate with
Max Dornfest (FROST / Paper C). The 2026-11-16 refactor collapsed his ~25 scripts into one pipeline.

```
dataset/*.npy ──► data + augment ──► reco methods ──► trials.csv ──► summary.csv ──► figures
                 dirreco/data.py     dirreco/methods/   dirreco/engine.py  dirreco/results.py  dirreco/plots.py
                 dirreco/augment.py
                            driven by   configs/<study>.yaml   via   run.py  /  plot.py
```

## Setup

**1. Environment.** Everything (pipeline, CNN, LDM) runs in one conda env, Python 3.8:

```bash
cd ldm && conda env create -f environment.yaml && cd ..   # once; creates the env "ldm"
```

**2. Data.** The MC event pool is 436 MB and is not in git:

| File | Shape | Size |
|---|---|---|
| `fid_vertices.npy` | (8,999,997 × 3) | 216 MB |
| `fid_captures.npy` | (9,999,999 × 3) | 240 MB |

On FASRC (iaifi_lab members), link the shared copy into the repo:

```bash
ln -s /n/holylabs/LABS/iaifi_lab/Lab/emd_paper_dataset dataset
```

Off the cluster, ask the maintainer for `fid_vertices.npy` and `fid_captures.npy` (~460 MB) and put them in `dataset/`.

**3. What's in git.** Code, configs, Slurm scripts, docs, Max's original tables (`results/legacy_tables/`), and, for each study, its figures plus `summary.csv`, `config.yaml` and `run.log`.

Not in git, so regenerate it if you need it:
- the dataset
- model weights (`cnn/checkpoints/`)
- LDM training runs
- per-trial `trials.csv` files (rerun the study)
- the `legacy_*` re-plots (`python plot.py legacy:<study>`)

## Quick start

```bash
conda activate ldm
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib       # required: system libstdc++ is too old for matplotlib/PIL

python run.py configs/smoke.yaml --jobs 4      # ~30 s, every method, sanity check (a check, not a study: not in the Studies table)
python run.py configs/scaling.yaml --jobs 16   # a full study -> results/studies/scaling/
python plot.py scaling                         # re-plot the latest scaling run
python plot.py legacy:capacity_exposure        # plot Max's original tables with the same code
python plot.py paper_main --format png,pdf      # also write vector PDFs (e.g. for the paper)
```

`run.py` overrides: `--K`, `--pitch 50,5`, `--N 1000,5000`, `--n-total ...`, `--methods a,b`,
`--seed`, `--jobs`, `--tag`, `--no-plot` (skip figures), and `--data DIR`, which runs the study on `DIR/vertices.npy` + `DIR/captures.npy` (paired 1:1, e.g. generated events from `ldm/sample.py`). Results don't depend on `--jobs`, because each grid point has its own seed.

After a timeout, `--resume` (same config, overrides and `--tag` as the original run; `--jobs` may differ) keeps the grid points already in `trials.csv` and runs only the missing ones. A task cut off mid-write is dropped and rerun. Seeds are per grid point, so the result is identical to an uninterrupted run (checked 2026-11-28 on `paper_angle` at K = 2, interactive job 64536612: full run vs. half stripped plus a partial task, resumed, bit-identical).
On the cluster:

- `sbatch slurm/reproduce_cpu.sh` runs every CPU study and makes its figures (sapphire, 16 cores, 19 GB, 19 min).
- `sbatch slurm/reproduce_gpu.sh` runs `landscape` and `emd_compare` (iaifi_gpu, 1 A100, 4 cores, 5 GB, 2 h 20 min).

Each request is 1.2× the modelled time and memory. The GPU estimate assumes, without having measured it, that a full A100 is 2.5× faster than the MIG slice the timings came from.

Both take `STUDIES="a b"` to run a subset. The requests come from measured per-method costs; see [slurm/README.md](slurm/README.md).
`run.py` pins BLAS/OpenMP to 1 thread per worker. Multithreaded BLAS inside `--jobs` workers was
measured 200× slower. To give a single process more threads, export `OMP_NUM_THREADS` yourself.

## Layout

| Path | What |
|---|---|
| `run.py`, `plot.py` | The only two entry points |
| `configs/` | One YAML per study (sweep, methods, augmentations, figures) |
| `dirreco/data.py` | Loads the paired vertex/capture pool; `Geometry` (cells, Δx/√2 veto, binning) |
| `dirreco/augment.py` | Input augmentations (currently `smear`) |
| `dirreco/methods/` | Reconstruction methods, one registry |
| `dirreco/engine.py` | Sweep runner: split-half sampling, θ injection, per-trial output |
| `dirreco/cellhop.py` | Runner for `kind: cellhop` configs: Max's matched incident-count cell-hop design (see [How a run works](#how-a-run-works)) |
| `dirreco/results.py` | Summary statistics; readers for runs and legacy tables |
| `dirreco/plots.py` | Every figure, each a function of a run |
| `dataset/` | `fid_vertices.npy`, `fid_captures.npy` (MC truth, mm; `captures[3:]` ↔ `vertices[:]`). Not in git; see [Setup](#setup) |
| `results/studies/<name>/` | One folder per study, replaced on rerun (only after the config passes a check: methods build, data files exist, the CNN holdout holds; otherwise `run.py` exits and leaves the old folder): `plots/*.png`, and `logs/` with `config.yaml` (resolved), `trials.csv` (every estimate; local only, not in git), `summary.csv` (σ, bias, Θ, η per grid point) and `run.log` (all output, with start/end time, host and Slurm job id). Runs with CLI overrides go to `<name>_custom` (ignored by git) or `<name>_<tag>`. |
| `results/slurm_logs/` | Slurm job output (`<job name>-<job id>.out`, not in git). Not read by any code; useful when a job fails before Python starts |
| `results/legacy_tables/` | Max's original `.txt` tables (read-only inputs for `plot.py legacy:*`) |
| `results/plots/` | Data-only figures (`plot.py data --figure hits`), and `legacy_*/` figures from the legacy tables (not in git) |
| `archive/` | Pre-refactor scripts, the old README, Max's docs and audits (in git); run logs and tarballs (local only) |
| `cnn/` | ResNet-50 direction CNN (Zev's; not Max's CoordConv MTCNN): training (`python -m cnn.train`), shared image builder. See `cnn/README.md` |
| `ldm/` | Diffusion generator for IBD events (DDPM on the displacement, no autoencoder), its quality tests (`evaluate.py`) and the closure test (`closure.py`). See `ldm/README.md` |
| `dirreco/fisher.py` | Data-driven Cramér–Rao bound on θ per pitch, continuous and cell-hop readout (`python -m dirreco.fisher` → `results/crlb/`) |

## How a run works

For each grid point (augmentation × pitch × N or n_total × θ_true), the engine:

1. **Augments** the pool. `apply_to: both` augments measurement and reference alike; `apply_to: meas` leaves the template clean.
2. **Cuts** usable events (|r| > Δx/√2) and records `eff`. It also records `theta0` = σ⊥/r̄ of that sample, the centroid's asymptotic Θ.
3. **Runs K trials.** Each trial draws 2N disjoint usable events: N form the reference at θ = 0, and N form the measurement, rotated CCW by θ_true. With `data: {max_events: M, ref_from: M}` (2026-12-10) the measurement comes from events [0, M) and every reference from [M, end), e.g. to keep measured events inside a CNN holdout while large templates still fit.
4. **Estimates.** Every method returns θ̂, and the engine writes one row per trial and method to `trials.csv`.

**`kind: cellhop`** (`dirreco/cellhop.py`, 2026-12-09) runs Max's matched incident-count design instead of the steps above. The pool is restricted to finite events with r⊥ ≤ `cohort_mm` (225), shuffled once with seed `[seed, 5]` and split 60/20/20 into reference, reserve and test. Each trial draws E incident test events; the prompt vertex stays fixed while the displacement is rotated by θ_true, and only nonzero cell hops h = Q(v + R_θ r) − Q(v) enter the estimators (`n_use` per trial). Two fixed reference banks of 20E incident events (`banks`, `bank_mult`) are digitised at every 1° scan angle, so the templates rotate and the measurement doesn't. Histograms span (2H+1)², H = ⌈cohort/Δx⌉ + 1, with no clipping. Supported methods: discrete `centroid`, `fnd` (`normalise`, `refine`) and `emd_sliced` on lattice sites, each with one shared full-circle scan and no zoom. The sweep is `pitch_mm` × `E` × `theta_true`; there is no `--resume`. Figures: `cellhop` (RMSE vs E per pitch) and `cellhop_pitch` (RMSE vs pitch at one E).

`logs/run.log` records where and how each run (or resume) started: host, Slurm job, Python and numpy versions, the command, and, since 2026-12-01, the git commit and branch. If tracked files outside `results/` differ from that commit, the line says DIRTY, lists them, and saves the diff to `logs/git_diff_<start time>.patch` (a fresh run deletes old patches; a resume adds one). Runs before 2026-12-01 have no commit recorded; `run.log` start times against `git log` give an approximate mapping.

`summary.csv` holds, per grid point and method: `K mean bias sigma sigma_err sigma_circ rho Theta Theta_err Theta_exp eta`.
σ is the ddof=1 std of θ̂ − θ_true about its circular mean, and `sigma_err` = σ/√(2(K−1)).
Θ = σ√N, Θ_exp = σ√n_total and η = (theta0/Θ)².
Because the per-trial estimates are stored, new figures of merit don't require a rerun. This only holds where `trials.csv` exists: it isn't in git, so in a fresh clone you have to rerun the study. The figures that need it are `methods_compare` and `pair`.

## Reconstruction methods

| `type` | Options | Notes |
|---|---|---|
| `centroid` | `discrete` | atan2 of the mean displacement. `discrete: true` snaps vertex and capture to cell centres |
| `fnd` | `scan`, `refine`, `bin_mm`, `width_mm`, `normalise`, `discrete` | Frobenius norm of 2D count-histogram differences (Max's "continuous FND"). Events rotated off the grid are dropped. Diagnostic options (issue 6; defaults reproduce the plain FND bit for bit): `bin_mm` = histogram bin, decoupled from the pitch (the sample still follows the pitch); `width_mm` = grid width (450); `normalise` = divide both histograms by their in-grid counts. `discrete: true` (2026-12-11): cell-hop readout, as `emd_sliced` discrete: the histogram of measured cell hops against cloud-in-cell templates on the hop lattice (`HopLattice`), loss N‖m − T(−φ)‖; templates for a 1° full-circle scan are built at the angles mod 90 and quarter-turned (`selftest_emd` check 2). |
| `emd_paired` | `scan`, `refine` | The **index-paired proxy** (Max's "W1 proxy"): mean‖R(φ)mᵢ − rᵢ‖ over a fixed, random index pairing of measurement and reference events. A fixed coupling, so an upper bound on the empirical OT cost, not W1. Used by the legacy tables behind `capacity_exposure`, `scaling`, `emd_sparsity` and `smearing` (Max's `EMD_std`/`EMD_para_std` columns, i.e. the old EMD curves of Max's Figs 3–5) and by the studies `capacity_exposure`, `scaling`, `smearing`, `landscape`, `emd_compare` (`capacity_balanced`, `scaling`) and `smoke` |
| `emd_exact` | `scan`, `refine`, `unbalanced` (null \| `partial` \| `kr`), `mass` (0.9), `lam` (mm), `max_N` (2000), `discrete` | **New.** Exact 2D W1 (POT network simplex). `kr` = exact unbalanced W1 (Kantorovich–Rubinstein: create/destroy mass at `lam` per unit). `partial` = exact partial OT moving only `mass`. `discrete: true` = cell-hop readout (see EMD notes); accepts `ref_mult` |
| `emd_sinkhorn` | `scan`, `refine`, `p` (1\|2), `blur` (mm), `scaling` (0.9), `debias`, `reach` (mm), `device`, `backend` | **New.** Entropic W_p / Sinkhorn divergence (geomloss, GPU). `reach: <mm>` = unbalanced (KL marginals) |
| `emd_sliced` | `scan`, `refine`, `n_proj`, `reduce` (mean\|max), `discrete`, `device` | **New.** Sliced W1 on unbinned points; `reduce: max` = max-sliced W1. `discrete: true` = cell-hop readout. Accepts `ref_mult` (exact unequal-size 1D W1, torch) |
| `emd_sliced_kr` | `scan`, `refine`, `n_proj`, `lam` (mm), `bin_width` (mm), `device` | **New.** Sliced unbalanced W1 (`suw1`): exact 1D KR per direction via the max-plus DP (torch, GPU) |
| `mmd` | `scan`, `refine`, `kernel` (energy\|gaussian\|laplacian), `blur` (mm) | **New.** Kernel-distance baselines (geomloss); not optimal transport |
| `image_l2` | `scan`, `refine` | L2 between histograms, with the measurement rotated as an image |
| `cnn` | `checkpoint` (path or list, one per pitch), `device` | **New.** ResNet-50 trained by `cnn/train.py` (distinct from Max's CoordConv MTCNN); no reference sample. Needs `data: {max_events: 2000000}` (train/eval split; enforced at start-up). Skips pitches without a model and N outside the training range (30–10⁴); with `chunk: true` (2026-12-10) a sample above the range is split into equal chunks inside it and the size-weighted mean of the chunks' unit vectors is the estimate |

The scan options work like this:

- `scan: [lo, hi, step]` is inclusive. `[-180, 179, 1]` is the full circle; `[-15, 15, 1]` is Max's clipped window.
- `refine` is one of:
  - `argmin`: the best grid point;
  - `parabolic`: a 3-point vertex fit around it;
  - `sine`: Gabe's global fit a|sin((φ−φ₀)/2)|+c.
  - `harmonic` (2026-12-09): the phase of the first Fourier coefficient of L² over a full-circle scan, in closed form. Finite counts add a constant to L², so E[L²] ≈ A sin²((φ−φ₀)/2) + B = const − (A/2) cos(φ−φ₀) (checked on `fnd_landscape`: R² ≥ 0.986 at 5–50 mm). No argmin, so no ties. Needs a full-circle `scan`; no `zoom`.
- `zoom: [half_width, step]` makes the scan two-stage: the `scan` grid (e.g. `[-180, 175, 5]`) finds the basin, then a `step` grid of ±`half_width` around it is evaluated and refined (re-centred if its minimum is on an edge). It searches the whole circle, so unlike the ±15° window it doesn't clip small-N estimates, and it costs 83 loss evaluations instead of 360. It gives the same answer as a full 1° scan (checked in `dirreco/selftest_emd.py`). Works with `argmin` and `parabolic`.
- `ref_mult: k` (any method that supports it) uses a template of k·N events instead of N, which approximates a noiseless template. FND supports it since 2026-12-10: the template's counts are scaled by N/(kN), the expected counts of an N-event sample (ref_mult 1 unchanged). The engine draws N + k·N disjoint events per trial; methods with a smaller `ref_mult` use the first events of the same reference. With `ref_mult` absent or 1, the draws are exactly the old split-half draws. A method is skipped at grid points where the usable pool can't supply N(1+k) events.

EMD notes (code: [dirreco/methods/emd.py](dirreco/methods/emd.py)):

- **Origin.** The family is ported from the proton/electron inference project (`inference_loop/protoninfer/losses.py`, `.../unbalanced_sliced/unbalanced_study.py`):

  | Proton project | Here |
  |---|---|
  | emd/w1, uemd, w2 | `emd_sinkhorn` (`reach`, `p: 2`) |
  | sw | `emd_sliced` |
  | suw1 | `emd_sliced_kr` |
  | exact_w1, exact_kr | `emd_exact` (`kr`) |
  | energy/gmmd/lmmd | `mmd` |

  Max-sliced (`reduce: max`) and Sinkhorn without debiasing (`debias: false`) were on that project's "not yet tried" list.
- **Not ported:**
  - `sw_mass`: here measurement and reference both have N events, so it equals `emd_sliced` exactly.
  - POT's `sinkhorn_unbalanced2`: the same objective as `emd_sinkhorn` + `reach`, but not log-domain, so it underflows at mm-scale costs.
  - POT's non-entropic KL solver `mm_unbalanced2`: 75 s per estimate at N=500, and it returned −11° for a 10° injection.
- **Mass and λ.** Every event carries mass 1/N_ref, as the proton losses divide by the target mass. With equal N the totals match, but unbalanced OT still differs from balanced: moving mass farther than about 2λ (or the reach) costs more than destroying and re-creating it, so the far tail stops pulling on the fit.
  - `lam` and `reach` are lengths in mm. Usable displacements have median |r| of 50–120 mm and a maximum of about 370 mm, so `emd_compare` uses 30 mm (aggressive) and 100 mm (far tail only).
- **Validation (2026-11-16, N=300 real displacements):**
  - The 1D KR dynamic programme matches the exact LP to 0.2% (0.25 mm bins).
  - Exact KR with λ→∞ equals exact W1 exactly.
  - Sliced KR with λ→∞ matches sliced W1 to 0.1%.
  - Sinkhorn with huge `reach` matches balanced Sinkhorn to 0.05%.
  - Every variant recovers a 10° injection within noise.
  - Sinkhorn's distance to exact W1 is set by `scaling`, not by blur or float precision: the loss-curve shape error over φ is 0.43 mm at 0.9 and 0.21 mm at 0.95, on a 6 mm landscape.
- **Speed.** `emd_sliced_kr` costs grow with λ/`bin_width`, the number of DP levels: 0.03 s per estimate at λ=30 mm, but 88 s at λ=10⁴ on CPU.
- **`emd_sliced` shares its sorts across the scan (2026-11-26).** Rotating the measurement by φ and projecting on u_a is the same as projecting it on u_(a−φ). The old code still re-sorted the measurement for every (φ, slice) pair. It now sorts each distinct direction once, and treats u_(d+180°) as u_d reversed and negated. The loss is unchanged: it agrees with the old code to < 10⁻¹³ mm (`selftest_emd` check 0), so earlier results stand.
  - The reuse is complete when `n_proj` divides 180 and the scan angles are whole degrees. That gives at most 180 sorts per loss call.
  - Measured on one CPU core at N = 10k, with a 5° full circle plus an 11-point 1° zoom: `n_proj: 32` (the default) takes 1.96 → 0.57 s (3.5×), and `n_proj: 36` takes 2.06 → 0.33 s (6.3×).
  - With `ref_mult: 20`, the searches into the 200k-event template dominate, so the gain is only 1.3–1.4× (6.2 → 4.8 s).
  - **The reference sort is also shared across the coarse scan and the zoom stages of one estimate (2026-11-26).** The large-template path sorts the 32 × 20N projections of the template once per estimate instead of once per stage (up to 5). The losses are bit-identical (`selftest_emd` check 1). At N = 10k this takes `emd_sliced_t20` from 4.8 to 4.3 s per estimate (one core, interactive job 63819397, 2026-11-26; `results/selftest_emd.log`). The searches into the template, not its sort, dominate.
  - Changing `n_proj` changes the estimator slightly, so results with 36 directions are not identical to earlier runs with 32.
- **The slice count barely matters (2026-12-09, `emd_slices`, K = 200, paired draws, interactive job 827103).** RMSE ratio to 180 projections, continuous readout, 20N template, 95% paired bootstrap intervals in brackets:
  - 32 projections: 1.000 at every pitch (150/50/5 mm) and N (10²–10⁴), all intervals inside [0.997, 1.004]. The per-trial difference from 180 is 3% of the RMSE at N = 100 and < 1% at N ≥ 1000.
  - 8 projections: 1.016 [1.004, 1.028] at 5 mm and 1.012 [1.003, 1.022] at 50 mm for N = 100, 0.990 [0.983, 0.997] at 150 mm; within 0.2% at N ≥ 1000.
  - So the 32 of `paper_main`/`paper_angle`/`phase_space_fine` is converged, and 8 costs at most ~1.6%.
  - *Cell-hop readout (2026-12-10, `emd_slices_cellhop`, the `cellhop_matched` design, K = 50 × θ_true 0/30/137° × 2 banks, paired, job 832404).* RMSE ratio to 180 projections, 95% bootstrap over trials (resampled jointly across directions and banks):

    | Δx (mm) | E | RMSE, 180 (°) | 8 / 180 | 32 / 180 |
    |---|---|---|---|---|
    | 150 | 10³ | 7.73 | 1.000 [0.994, 1.006] | 1.000 [1.000, 1.000] |
    | 150 | 10⁴ | 2.60 | 1.000 [0.998, 1.002] | 1.000 [1.000, 1.000] |
    | 50 | 10³ | 4.84 | 1.004 [0.994, 1.013] | 0.997 [0.993, 1.000] |
    | 50 | 10⁴ | 1.77 | 1.003 [0.999, 1.006] | 1.000 [1.000, 1.000] |
    | 5 | 10³ | 4.55 | 1.002 [0.995, 1.009] | 1.000 [0.999, 1.001] |
    | 5 | 10⁴ | 1.67 | 1.002 [0.997, 1.006] | 1.000 [1.000, 1.000] |

    Every interval contains 1. Per direction, 8/180 is 0.999–1.007. The per-trial difference from 180 is 1–9% of the RMSE for 8 projections and ≤ 2% for 32. So the 8 projections of `cellhop_matched` are converged too.
- **`emd_sliced` on the GPU (2026-12-03).** With the default `device: null`, the split-half (equal-size) loss runs in numpy on the CPU; only `ref_mult` > 1 uses torch (GPU if present). Setting `device: cuda` (or `cpu`) sends the split-half loss through the same torch path with c = 1. It's the same loss (`selftest_emd` checks 0 and 1, < 10⁻⁹ mm), so existing studies are unchanged. It's for large N: one estimate takes 0.029 / 0.215 / 1.16 s at N = 10k / 100k / 500k on an A100 MIG 3g.20gb slice, against 0.56 / 6.3 s in numpy on one core (2026-12-03, interactive job 65960266; selftest passes on cuda, max diff 1.8e-15 mm). Below N ≈ 1k the numpy path is as fast (0.01–0.04 s).
- **Readout.** By default, EMD methods act on the true, continuous displacement clouds; the pitch enters only through the usable cut. So they correspond to `centroid_cont` and the continuous CRLB, not to `centroid_disc`. Rotating cell-centre points doesn't work: they sit on the lattice, so the loss has a spurious minimum at φ = 0 (θ̂ = 0.04° for a 10° injection in a test).
- **`discrete: true`** (`emd_sliced`, `emd_exact`) is the detector-level version. The measurement is never rotated: it is the histogram of its cell hops on the lattice ℤ²·Δx, which is what `centroid_disc` sees. For each hypothesis φ, the template is forward-modelled from the reference's *true* displacements: rotate them by −φ, then deposit each one cloud-in-cell on the hop lattice. That is the exact expected hop distribution for a vertex phase uniform within its cell, as in `dirreco/fisher.py`. It is smooth in φ, so there is no lattice artefact. W1 is computed between the two lattice histograms, with ground cost equal to the distance between hops. The method assumes the template comes from MC with truth, as a real analysis template would. Checked against a Monte Carlo over vertex phases, and it recovers 10° injections (`python -m dirreco.selftest_emd`).
- Timing on an A100 MIG 3g.20gb slice, per scan angle (Sinkhorn at `scaling` 0.7; 0.9 needs about 3.4× more iterations):

  | Method | N | Time per angle |
  |---|---|---|
  | `emd_sinkhorn` | 1,000 | 6 ms |
  | `emd_sinkhorn` | 5,000 | 0.15 s |
  | `emd_sinkhorn` | 10,000 | 0.6 s |
  | `emd_exact` (CPU) | 500 | about 0.05 s |

  With `reach`, Sinkhorn costs the same. Exact OT grows roughly as N³.

Methods with an identical loss share one loss evaluation per trial, so `fnd_parab` + `fnd_sine` cost one FND.
Any method also accepts `max_N`, `min_pitch` and `max_grid`; where these exclude it, its rows are skipped.

**Adding a method** takes one file in `dirreco/methods/` plus an import line in `methods/__init__.py` (`dirreco/methods/cnn.py` is a complete example):

```python
from . import Method, register

@register("cnn")
class CNN(Method):
    needs_ref = False
    def __init__(self, checkpoint, **common):
        super().__init__(**common)
        self.model = load_model(checkpoint)           # torch is in the ldm env
    def estimate(self, meas, ref, geom):              # meas/ref: Events (.vtx .cap .disp), geom: Geometry
        img = geom.hist(meas.disp[:, 0], meas.disp[:, 1])   # or any representation you like
        return float(self.model(img))                 # degrees, CCW from +x
```

Then reference it from a config, e.g. `cnn_v1: {type: cnn, checkpoint: path/to.pt}`.
A template-matching method should instead subclass `template.ScanMethod` and implement only `loss(meas, ref, geom)`; it then gets scanning, refinement and landscape output for free.
**Adding an augmentation** works the same way: decorate a function with `@register` in `augment.py` (see the docstring there).
To add a figure, decorate a function with `@figure` in `plots.py`.

## Studies

**Retired as exploratory (decision 2026-11-28):** `capacity_exposure` (K = 25), `scaling` (20), `fnd_refine` (25), `smearing` (15), `phase_space` (5), `angle_sweep` (10), `emd_compare` (25) and `cnn_p50_check` (K = 1000, but its FND rows predate the tie fix). They won't be rerun. Their configs and results stay as the record behind the findings below, but paper numbers come from `paper_main`, `paper_main_fnd`, `paper_angle`, `cnn_capacity`, `emd_crlb` and `cnn_angle`. In all eight, the FND rows predate the tie-aware argmin (issue 6).

| Config | Replaces (now in `archive/code/`) | Figures |
|---|---|---|
| `capacity_exposure` | `run_production_exposure_suite_v3_0` + `plot_final_paper_figures_v3_0` | capacity, exposure (Figs 3–4) |
| `scaling` | `run_unclipped_universal_scaling_v4_0`, `run_emd_sparsity_sweep_v1_0` + `plot_unclipped_universal_scaling_v6_0` | scaling (Fig 5) |
| `fnd_refine` | `run_gabe_vs_parabolic_full_suite_v1_0` + `plot_gabe_benchmark_suite_v1_0` | capacity, exposure, pair |
| `smearing` | `run_smearing_sensitivity_suite_v1_0` + `plot_smearing_sensitivity_v1_0` | smearing |
| `phase_space` | `run_pitch_vs_N_matrix_sweep_v1_0`, `run_dense_kink_sweep_v1_0` (see config comment) + `plot_3d_phase_space_perfected` | phase3d |
| `angle_sweep` | `paper_c_stats_package_v0_6_6_4 --mode angle-sweep` + `plot_full360_publication_v5` | full360 |
| `landscape` | `compute_and_plot_zev_benchmark_v3`, `plot_l2_vs_fnd_vs_emd_v3` | landscape |
| `emd_compare` | — (new: 13 EMD/OT/kernel variants (Sinkhorn: balanced and reach100 only), balanced and unbalanced, vs FND/centroid; GPU; results in issue 1) | capacity_balanced, capacity_unbalanced, capacity_variants, scaling |
| `cnn_p50_check` | — (new; CNN vs centroids/FND at 50 mm on held-out events; results in `cnn/README.md`) | methods, angle |
| `cnn_angle` | — (new; CNN vs centroid over θ_true = 0–45° at 50 mm, same samples at every angle; results in `cnn/README.md`) | angle, methods |
| `emd_crlb` | — (new; EMD vs centroid vs CRLB, like for like: continuous and cell-hop readout, split-half and 20N templates, full-circle scan, K = 200, θ_true 0 and 30°; `sbatch slurm/emd_crlb.sh`) | crlb_th0, crlb_th30, capacity_cont, capacity_disc |
| `paper_main` | — (new; headline study: centroid ×2, `fnd_parab`, `emd_sliced` split-half and 20N template, continuous and cell-hop (≥ 50 mm), `emd_exact` N ≤ 1k; pitch 1–150 mm (7 values), N = 100–10⁴, θ_true 0 and 30°, K = 200, full-circle searches; `sbatch slurm/paper_main.sh`; ran 2026-11-26, job 63825859; headline pitch figures take FND from `paper_main_fnd`; the `fnd_parab` rows of its `summary.csv`/`trials.csv` and its `capacity_cont`/`capacity_disc` FND panels predate the tie fix and are stale; result in issue 10) | crlb_th0, crlb_th30, capacity_cont, capacity_disc, pitch_eta, pitch_ratio, pitch_exposure |
| `cnn_capacity` | — (new; CNN cont/disc vs centroids/FND at 150, 50, 5 mm, K = 200; ran 2026-11-28, job 64372883; rerun after the tie fix on interactive job 64386842; results in `cnn/README.md`) | capacity_cont, capacity_disc |
| `fnd_bins` | — (new; FND fine-pitch diagnosis, issue 6: histogram bin 10/25/50/150 mm and pitch, `normalise`, 900 mm grid, at pitch 1/5/10/50 mm, N = 1k–10k, θ_true = 0, K = 200, full circle) | bin_scan, capacity |
| `fnd_landscape` | — (new; full-circle FND L(φ) at 1/5/10/50 mm, N = 1k/10k, K = 20, with single trials and the tied-minimum fraction) | landscape_N1000, landscape_N10000 |
| `paper_main_fnd` | — (new; `paper_main`'s grid with FND and both centroids only, rerun after the tie-aware argmin (issue 6); supersedes `paper_main`'s `fnd_parab` rows) | capacity_cont |
| `fnd_refinement` | — (new 2026-12-09; FND minimum refinement at paper grade: `fnd_parab`, `fnd_sine` and `fnd_harm` on shared loss curves, with both centroids; `paper_main_fnd`'s seed, sweep and K = 200, so the draws are identical and `fnd_parab` reproduces it; supersedes the exploratory `fnd_refine`) | capacity_cont, capacity_disc |
| `cellhop_matched` | — (new 2026-12-09, `kind: cellhop`; Paper C's matched incident-count cell-hop comparison, rerun in our pipeline with Max's design: cell centroid, `fnd_sine`, `fnd_parab`, `emd_sliced` (8 projections), pitch 5–150 mm (7 values), E = 10²/10³/10⁴, 7 directions × K = 50, two 20E reference banks; seed 16; 285 s on 4 cores, job 697917; result in issue 6) | cellhop, cellhop_pitch |
| `emd_slices` | — (new 2026-12-09; slice-count check for EMD: `emd_sliced` with 8, 32 and 180 projections, 20N template, continuous readout, on the same draws, plus `centroid_cont`; pitch 150/50/5 mm, N = 10²/10³/10⁴, θ_true 0 and 30°, K = 200; seed 18; 15 min on an A100 MIG slice, interactive job 827103; result under the EMD notes) | none (numbers only) |
| `emd_slices_cellhop` | — (new 2026-12-09, `kind: cellhop`; the same check on the `cellhop_matched` design: 8/32/180 projections, pitch 150/50/5 mm, E = 10³/10⁴, θ_true 0/30/137°, K = 50; seed 19; 65 min on 2 cores, job 832404; result under the EMD notes) | none (numbers only) |
| `landscape_paper` | — (done 2026-12-10, job 892273, results in issue 13; Fig. 2 = `landscape_all` (Sinkhorn overlaid from `landscape_paper_sinkhorn`); paper-grade successor of `landscape` for Paper C's objective-shapes figure: image L2, FND, index-paired, sliced W1 (32 projections), full circle in 1° steps, pitch 150/5 mm, N = 10⁴ against an independent 10⁴ reference, K = 200; seed 20; CPU; `sbatch slurm/landscape_paper.sh`) | landscape, landscape_all |
| `landscape_paper_sinkhorn` | — (done 2026-12-10, job 892277, results in issue 13; the Sinkhorn curve for the same figure, split off for cost: 1.7 s per angle per trial on an A100 MIG slice, so K = 20; same seed and draws as `landscape_paper`'s first 20 trials; GPU; `sbatch slurm/landscape_paper_sinkhorn.sh`) | landscape |
| `smearing_paper` | — (done 2026-12-10, job 892281, results in issue 13; paper-grade successor of `smearing`: σ_smear 0–50 mm applied to measurement *and* reference (`apply_to: both`), centroid ×2, `fnd_sine`, EMD 20N template (continuous and cell-hop ≥ 50 mm), full-circle searches, pitch 150/50/5 mm, N = 10³/10⁴, θ_true 0/30°, K = 200; seed 22; CPU; `sbatch slurm/smearing_paper.sh`) | smearing |
| `capacity_paired` | — (done 2026-12-10, job 892284, results in issue 13; Fig. 4 = `capacity_pitch` (one column per pitch, cell readout with continuous EMD/CNN at 5 mm, paired ratio to the cell centroid); all four estimators on the same draws for Paper C's capacity figure: centroid ×2, `fnd_sine`, EMD 20N (continuous; cell-hop ≥ 50 mm), CNN (`cnn_capacity`'s checkpoints), pitch 150/50/5 mm, N = 10²–10⁴, θ_true 0/30°, K = 200; draws from the CNN's held-out first 2M events, so EMD skips 150 mm at N = 10⁴ (needs 21N = 210k usable, pool has ~154k); seed 23; GPU; `sbatch slurm/capacity_paired.sh`) | capacity_disc, capacity_cont, capacity_pitch, methods |
| `capacity_paper` | — (new 2026-12-10; successor of `capacity_paired` for Paper C Fig. 4 and the exposure figure: every estimator on the same draws over the same range. Adds `fnd_sine_t20` (FND with a 20N template, like EMD), references from events [2M, end) (`data.ref_from`, so 20N templates fit everywhere, incl. 150 mm N = 10⁴), an `n_total` sweep 10³–10⁵ at every pitch, and the CNN with `chunk: true` above N = 10⁴; pitch 150/50/5 mm, N = 10²–10⁴, θ_true 0/30°, K = 200; seed 24; GPU; K = 2 timing on interactive 1118523; finished 2026-12-10: 58 points in batch 1123034 (timed out after an OOM), the last two (5 mm, n_total = 10⁵) resumed on interactive 1179133; `sbatch slurm/capacity_paper.sh`) | capacity_pitch, exposure_pitch, fnd_reference, methods |
| `capacity_paper_fndcell` | — (done 2026-12-11, job 1709174; rerun 2026-12-13, job 2141507, with `fnd_parab_disc_t20` added, which Figs. 4/5 now use; results in issue 14; cell-hop FND, parabola and `fnd_sine_disc_t20`, on `capacity_paper`'s draws, same seed/sweep, for a like-for-like Fig. 4: FND there binned the exact displacements while the other methods read cell hops at 150/50 mm. `centroid_disc` is bit-identical to `capacity_paper`'s at 150/50 mm (8000/8000 trials). Fig. 4 = `capacity_paper` `capacity_pitch_cell`, exposure figure = `exposure_pitch_cell` (both take FND from here via `sources:`); CPU; `sbatch slurm/capacity_paper_fndcell.sh`, which also re-renders Fig. 1 without the index-paired curve (`landscape_paper` `landscape_shapes`) and the smearing PDF) | fnd_cell |
| `paper_angle_fnd` | — (done 2026-12-10, job 892286, results in issue 13; does the |sin| fit remove FND's dependence on θ_true mod 1° (Max's full360 alternation, 5.42 vs 8.69° at 5 mm)? θ_true = 0, 0.25, 0.5, 0.75°, `fnd_parab` and `fnd_sine` on shared loss curves plus both centroids, pitch 150/50/5 mm, N = 300/3000/10⁴, K = 500, same samples; seed 24; CPU; `sbatch slurm/paper_angle_fnd.sh`) | angle |
| `paper_angle` | — (new; headline angle study: `paper_main`'s methods minus `emd_exact`, θ_true 0–45° in 5° steps, same samples, pitch 150/50/5 mm, N = 300 and 3000, K = 500, full-circle searches; `sbatch slurm/paper_angle.sh`. Done 2026-11-28: N = 300 in job 64386735 (timed out), N = 3000 resumed in job 64537940; result in issue 9) | angle, methods, methods_cont |
| `scan_window` | — (new; Max's review 2026-11-29: does `emd_compare`'s low-N edge over the centroid come from its truth-centred ±15° window? `emd_sliced`, `emd_sliced_max` and the three `mmd` kernels, each as `_w15` (emd_compare's `scan: [-15, 15, 1]`) and `_full` (paper_main's full-circle zoom) on the same samples, plus both centroids, and `emd_exact_full` (N ≤ 1k) and `emd_sinkhorn_full` for solver equivalence (issue 11); window fixed while θ_true = 0, 10, 25°; pitch 150/50/5 mm, N = 100/300/1000, K = 200, same samples; GPU (geomloss). The ±15°-clipped centroid comparator is computed post hoc by `@figure scan_window`. Done 2026-12-01: job 65105639 timed out at 20 of 27 grid points, job 65171119 resumed the 7 N = 1k points; result in issues 11 and 12) | scan_window_p150, scan_window_p50, scan_window_p5, scan_window_p50_disc, solver, solver_paper_main |
| `phase_space_fine` | — (new 2026-12-03; K = 200 successor of `phase_space` for the paper's 3D phase-space figure: 12 pitches 0.5–150 mm × 15 N 100–500k, θ_true = 0; centroid ×2 and unbinned `emd_sliced` (paper_main settings, `device: cuda`) at all N, `fnd_parab` to N = 100k; `sbatch slurm/phase_space_fine.sh`; K = 2 timing on interactive job 65960266. **Done 2026-12-04** (job 65961563, timed out at 82/179 points, + resume 66032502). The sheet is flat along N: a plane fit log σ = a + b log Δx + c log N gives c = −0.507 for the centroids and `emd_sliced`, −0.509 for `fnd_parab` (σ ∝ N^−1/2, 100 to 500k). Along Δx it bends slightly, the same at every N: rms residual 0.032 dex (`centroid_disc`), 0.046 (`centroid_cont`), 0.044 (`emd_sliced`) against 0.021 dex statistical, with 150 mm 0.01–0.11 dex below the plane (`centroid_disc`); b = −0.04 to −0.07. `fnd_parab` has b = −0.46 and falls below its plane at 1 mm, N ≤ 200 (residual down to −0.26 dex). The bend is the centroid's Θ0(Δx) under the radial cut (150 °√N at 0.5 mm → 96 at 150 mm): σ√N/Θ0 is 1.00 for `centroid_cont` (pitch medians 0.97–1.03) and 1.40 ≈ √2 for `emd_sliced` (split-half; 1.38–1.44 by pitch, 1.31–1.48 by N); `centroid_disc` adds 9/14/17/23% at 50/75/100/150 mm, ≤ 3% below. FND/`centroid_disc` = 11× at 1 mm → 1.45× at 150 mm. `phase3d_edge` shows the sheet as two near edge-on views) | phase3d, phase3d_emd_overlay, phase3d_cont_emd, phase3d_emd, phase3d_fnd, phase3d_edge, phase3d_edge_emd |
| `ldm_closure` | — (new; run on real, then with `--data ldm/samples/<name> --tag gen`, then `ldm/closure.py`) | capacity, closure |
| — | `plot_detector_cross_sections_v1_0` | `plot.py data --figure hits` |
| — | `compute_crlb_and_parabolic_v1_0` | its Θ0 (the centroid's asymptotic error, not a bound) is the `theta0` column of every run; the Fisher bound is separate, `results/crlb/crlb.csv` (issue 3) |

Not ported:

- `append_emd_to_pitch_sweep`, whose marginal-W1 number is superseded by `emd_sliced`/`emd_exact`.
- The 12-test statistics suite (KS, Kuiper, KL, …) of the old `DataProcessor`.
- Gabe's toy loss-basin illustration, which used synthetic numbers.

## Validation of the refactor (2026-11-16)

- **Same estimator code.** On identical samples, `centroid` (both variants), `fnd` (argmin, and parabolic on both the clipped and full-circle scans) and `emd_paired` reproduce Max's inline code exactly; only `emd_paired` shows 1e-14 rounding differences.
- **Same statistics.** A rerun of `capacity_exposure` (3 pitches × 3 n_total, K=25) reproduces Max's N_usable exactly. Its σ values agree with his table within the K=25 errors (all pulls < 2.5σ).
- **Sign convention.** Injecting θ_true = 30° is recovered with the right sign by every method (checked with `configs/smoke.yaml`).

## Deliberate differences from Max's code

- **One rotation convention (CCW) everywhere.** This removes the centroid sign flip seen in his 360° sweep (old issue 3).
- **Sine-fit sign.** The ported `refine: sine` returns −φ₀. Max's version returned +φ₀, so in `stats_gabe_vs_parab_residuals_*` `th_sine ≈ −th_parab`. The "Yepez residual" figure therefore shows ≈2|θ̂|, not a parab-vs-sine difference. His σ columns are unaffected, since a sign flip doesn't change a spread.
- **σ uses ddof=1** (his tables mostly used ddof=0, which is 2% lower at K=25), and each figure draws a **per-pitch bound** instead of the constant 129.58: since 2026-11-26 the CRLB of the method's readout from `results/crlb/crlb.csv` (cell-hop where resolved, ≥ 50 mm; otherwise continuous), with `theta0` only for untabulated pitches. Legacy plots fall back to 129.58 and say so in the legend.
- **Smearing.** N counts events *after* the cut, and the discrete centroid hops the smeared vertex and capture cells. Max instead drew N before the cut and quantised the displacement.
- **Angle sweep uses one dataset for all angles.** `sweep.same_samples: true` in `angle_sweep.yaml` makes any angle from the same data, as Max did, by rotating the detector bins relative to the point cloud. A side effect of the 1° full-circle FND scan: θ_true and the scan angle combine, so each sample's loss curve only shifts. FND's σ therefore depends only on θ_true mod 1°. Max's table has exactly two FND σ values per pitch (150 mm: 0.748 at integer θ, 0.800 at half-integer θ). The flat FND σ in `full360` reflects the scan grid, not measured lattice isotropy. The discrete centroid has no scan, so its curve does probe the lattice orientation.

## Open physics issues

These are carried over from the old README; the details are in `archive/README_2026-11-16.md`.

1. **The index-paired proxy (`emd_paired`) is not W1.** The real OT estimators, balanced and unbalanced, now exist and are validated against their exact references (see EMD notes).
   **`emd_compare` results (2026-11-17, Slurm job 61323105, K=25):** σ_θ [deg] at N=10k:

   | Method | 150 mm | 50 mm | 5 mm | 1 mm |
   |---|---|---|---|---|
   | `centroid_disc` | 1.05 | 1.54 | 1.93 | 1.04 |
   | `emd_sliced` / `emd_sliced_kr100` | 1.49 | 1.68 | 2.35 | 1.92 |
   | `mmd_energy` | 1.47 | 1.71 | 2.37 | 1.96 |
   | `emd_sinkhorn` | 1.49 | 1.84 | 2.61 | 2.01 |
   | `emd_sinkhorn_reach100` | 1.73 | 2.24 | 3.05 | 2.23 |
   | `fnd_parab` | 1.64 | 2.52 | 8.89 | 7.83 |
   | `emd_paired` | 2.46 | 4.67 | 7.19 | 5.86 |

   - **Real OT works and the index-paired proxy does not.** The real OT estimators beat `emd_paired` by 1.7–3.6×. Sliced W1 matches Sinkhorn, and at N ≤ 1k it also matches exact W1 within errors. It costs about 0.1 s per estimate on that ±15° scan; for full-circle scans see the speed note in the EMD notes.
   - **Unbalanced variants don't help.** KR with λ = 100 mm is identical to balanced. KR30, reach100 and especially partial-90% are equal or worse.
   - **No significant advantage over the centroid on the tested grid.** At N = 10k the OT methods trail the discrete centroid by 1.2–1.9×. At low N some ±15°-window methods show a smaller σ than the unrestricted centroid (Max's review, memo §12). **That is the window (issue 12):** a ±15° window centred on the truth acts as a prior, and against the centroid clipped to the same window the windowed methods are 1.10–1.44× worse in RMSE.
   - **Loss shapes.** `landscape` shows that Sinkhorn, energy MMD and `emd_paired` have a wide, quadratic minimum, while FND and sliced W1 rise roughly linearly. `image_l2` has a false minimum at 5 mm.
   - With K=25, σ is only known to ±14%, so treat differences under about 30% as noise.
2. **K = 25 is too few.** Use K ≥ 200 for paper numbers; `sigma_err` is now reported.
3. **`theta0` is not a true bound.** It is the centroid's asymptotic error, not a CRLB; the centroid reaches η ≥ 1 in places.
   **Now computed (2026-11-16):** `python -m dirreco.fisher` (or `sbatch slurm/crlb.sh`) gives the Cramér–Rao bound Θ_CRLB [deg·√N_usable] from the full pool, in `results/crlb/crlb.csv`.
   - *Continuous readout* (exact r_xy): 146.6 (no cut), 128.8 (50 mm), 108.1 (100 mm), 95.1 (150 mm). That is 1–2% below `theta0`, so the continuous centroid is 96–99% efficient (η vs the CRLB).
   - *Cell-hop readout* (what `centroid_disc` and the detector see), resolved by the 9M pool only at ≥ 50 mm: 138.5 (50 mm), 126.0 (100 mm), 116.8 (150 mm).
   - The existing centroid numbers agree with these bounds within their K = 20–25 errors. FND reaches η ≈ 0.3–0.65 and the index-paired proxy (`emd_paired`, N_ref = N) 0.1–0.3 of the cell-hop bound.
   - Validation: on Gaussian displacements the continuous bound equals `theta0` to 0.2% at every pitch, as it must.
4. **FND has a 1–2° bias** in Max's 360° sweep. **Not reproduced (2026-11-28, `paper_angle`, K = 500):** with the CCW convention and the tie-aware argmin, FND's bias is −0.38 to +0.41° at 50 and 150 mm (N = 300, 3000), every value within 1.6σ of zero (issue 9).
5. **The audit used unpaired data.** `archive/audit/w1_audit_output.txt` Parts 2–4 loaded `fid_captures.npy` alone, so their numbers are invalid.
6. **FND at fine pitch: the histogram bin, not the pitch (diagnosed 2026-11-28, `fnd_bins` + `fnd_landscape`, interactive job 64375235).**
   - *Symptom* (`paper_main`, full circle, K = 200; these are `paper_main`'s FND rows from before the tie fix, which moved N ≤ 1k; the paper's FND numbers come from `paper_main_fnd`): FND's efficiency relative to the continuous centroid, (Θ_centroid/Θ_FND)², falls with pitch: about 0.28 at 150 mm, 0.20 at 50 mm, 0.13 at 25 mm, 0.06 at 10 mm, 0.03 at 5 mm and 0.01 at 1 mm. It is flat in N at every pitch. The earlier "σ ≈ 8° floor" at 1–5 mm in `emd_compare` was the ±15° window: θ̂ was nearly uniform on it.
   - *Cause: FND bins at the pitch.* With the event sample held fixed (veto and N set by the pitch) and only the histogram bin changed (`bin_mm`), the efficiency depends on the bin alone and hardly on the pitch:

     | FND bin | 10 mm | 25 mm | 50 mm | 150 mm | = pitch |
     |---|---|---|---|---|---|
     | pitch 1 mm | 0.05–0.08 | 0.13–0.16 | 0.20–0.23 | 0.09–0.13 | 0.007–0.011 |
     | pitch 5 mm | 0.05–0.06 | 0.10–0.14 | 0.14–0.20 | 0.08–0.09 | 0.03 |
     | pitch 10 mm | (= pitch) | 0.11–0.15 | 0.19–0.23 | 0.09–0.11 | 0.05–0.07 |
     | pitch 50 mm | 0.06–0.08 | 0.12–0.15 | (= pitch) | 0.08–0.11 | 0.20–0.27 |

     The ranges cover N = 1k/3k/10k at θ_true = 0, K = 200. The best bin is about 50 mm at every pitch, and even there FND reaches only about 0.2 of the centroid's efficiency (`fnd_bins/plots/bin_scan.png`).
   - *Mechanism* (`fnd_landscape/plots/landscape_N*.png`). The mean L(φ) is smooth, with its minimum at φ = 0 at every pitch, but single trials at fine bins are dominated by noise that is uncorrelated from one degree to the next. At low occupancy L² ≈ n_in + n_ref − 2·(number of coincident events), and that coincidence count is Poisson noise. The 1° step rms of single-trial L(φ), as a fraction of the mean depth, is 0.97 (1 mm, N = 1k), 0.12 (1 mm, 10k), 0.14 (5 mm, 1k) and 0.02 (5 mm, 10k). With 50 mm bins the single trials are smooth. The mean curve shows no lattice or quantisation structure: the residual ripple is 2% of the depth at 1 mm, N = 10k, which is the per-trial noise divided by √20.
   - *Ruled out:* `normalise` (dividing by in-grid counts) gives identical numbers. A 900 mm grid (`width_mm`) is identical at 1 and 5 mm, so events leaving the grid don't matter. At 10 and 50 mm it differs only because doubling the width moves the origin between a bin edge and a bin centre.
   - *Ties.* At 1 mm, N = 100, the integer loss is flat over many φ, and `np.argmin` takes the first φ of the scan. θ̂ = −φ therefore skews positive: 145 of 200 trials have θ̂ > 0, which gives the "+94° bias". It also gives +8° at 1 mm, N = 1k. In `fnd_landscape`, 1 trial in 20 is tied at N = 1k and none at 10k. **Fixed 2026-11-28:** `ScanMethod` now resolves tied minima at the centre of the tied run (or the circular mean of several runs). Untied losses are unchanged, so no EMD number moves: no EMD trial in `paper_main` was tied. In `paper_main`, 20–45% of FND trials at N = 100 were tied at *every* pitch (the coarse grids give flat integer plateaus), 4–15% at N = 300, 1–4.5% at N = 1k and about 0 at N ≥ 3k. `paper_main_fnd` reruns FND on the paper_main grid. Older studies with FND rows (`angle_sweep`, `emd_compare`, `scaling`, `capacity_exposure`, `cnn_p50_check`, and `cnn_capacity` job 64372883, since rerun on job 64386842) predate the fix.
   - *Refinement (2026-12-09, `fnd_refinement`, job 683355, K = 200, θ_true 0 and 30°, same draws as `paper_main_fnd`, whose `fnd_parab` and centroid rows it reproduces bit for bit).* Much of the fine-pitch penalty is the 3-point parabola, not the histogram. The finite-count noise adds a constant to L², so the loss is rounded at its minimum and the parabola reads noise there; whole-curve refinements average it. RMSE ratio to the continuous centroid, N = 1k–10k:

     | pitch | 150 | 100 | 50 | 25 | 10 | 5 | 1 mm |
     |---|---|---|---|---|---|---|---|
     | parabolic | 1.77–1.82 | 1.74–1.91 | 2.16–2.25 | 2.54–2.84 | 3.95–4.60 | 5.29–6.19 | 9.6–11.5 |
     | sine | 1.35–1.51 | 1.70–1.80 | 1.71–1.96 | 1.71–1.84 | 1.68–2.11 | 1.93–2.61 | 2.26–9.38 |
     | harmonic | 1.41–1.56 | 1.66–1.73 | 1.71–1.99 | 1.69–1.85 | 1.70–1.97 | 1.81–2.28 | 2.09–3.09 |

     `sine` and `harmonic` agree within ±4% wherever the loss is deep (N ≥ 1k at ≥ 25 mm, N ≥ 3k at 5–10 mm). `harmonic` is better at low N and fine pitch, e.g. 0.60× the sine RMSE at 5 mm, N = 300 and 0.33× at 1 mm, N = 1k. With either, FND/centroid is about 1.7–2.0 from 5 to 100 mm at N ≥ 3k, nearly flat in pitch; |bias| ≤ 0.8° for N ≥ 1k. At N ≤ 300 all three have 1–7° biases at some points.
   - *Cell-hop readout at matched incident count (2026-12-09, `cellhop_matched`, job 697917, 0 failures).* Pooled RMSE over 7 directions × 50, at E = 10⁴ (ranges over the two reference banks):

     | pitch (mm) | 150 | 100 | 75 | 50 | 25 | 10 | 5 |
     |---|---|---|---|---|---|---|---|
     | cell centroid (°) | 2.32 | 2.01 | 1.76 | 1.63 | 1.51 | 1.50 | 1.49 |
     | `fnd_sine` / centroid | 1.10 | 1.15–1.17 | 1.17–1.19 | 1.25–1.26 | 1.33 | 1.33–1.35 | 1.33–1.36 |
     | `fnd_parab` / centroid | 1.14–1.15 | 1.17–1.19 | 1.22–1.24 | 1.31 | 1.52 | 1.95–2.07 | 2.55–2.88 |
     | `emd_sliced` / centroid | 1.05 | 1.02–1.04 | 1.03–1.04 | 1.00–1.02 | 0.99–1.00 | 0.98–1.01 | 0.98–1.01 |

     With the |sin| fit, FND at E = 10⁴ is flat from 5 to 50 mm (1.98–2.05°; 25/50 mm ratio 0.994 [0.933, 1.055] and 0.978 [0.925, 1.038] by bank), so the intermediate-pitch optimum of Max's parabolic run is gone. At E = 100 it is lowest at 10–75 mm (22–23°, vs 26–30° at 5 mm and 33° at 150 mm). Our `fnd_parab` reproduces Max's 5 mm penalty (2.6–2.9× vs his 2.7×). Our centroid is 10/3/6% below Max's at 150/50/5 mm (2.59/1.68/1.58°) on different draws; the delta-method prediction from whole-pool hop moments (2.44/1.65/1.50°) puts both within about 1.5σ, on opposite sides. Max's CNNs (his draws) have CNN/centroid 1.04–1.11, 1.13–1.16 and 1.51–1.52 at 150/50/5 mm, so unpaired they beat |sin| FND at 50 mm and lose at 5 mm.
   - *For the paper:* FND as defined (bin = pitch) is a histogram estimator whose resolution is lost as the pitch shrinks. That is a property of the estimator, not a bug. Below about 25 mm its numbers mean "bin too fine". With a decoupled bin it is still at most about 0.2 of the centroid's efficiency.
7. **The CNN doesn't beat the centroid at 50 mm (new, `cnn_p50_check`, K = 2000 per N).** Details and figures are in [cnn/README.md](cnn/README.md#results-so-far-50-mm-pitch).
   - With exact positions it is 1–2% worse than the continuous centroid. With cell readout it is 1–2% better than the discrete centroid. Both centroids already sit at their CRLB.
   - **Orientation (`cnn_angle`, 0–45°).** The cell-hop CRLB is flat with angle (138.4–138.5 at 50 mm; `python -m dirreco.fisher --theta ...` → `results/crlb/crlb_angle.csv`). It is flat at coarser pitch too (2026-11-28, job 64372939): 125.97–126.07 at 100 mm and 116.84–117.06 at 150 mm, a spread of at most 0.2% over 0–45°. The continuous CRLB has no angle dependence by construction.
     - The CNN's Θ varies by about ±3% with angle, irregularly. The network is not exactly rotation-equivariant.
     - It also has a relative bias of up to +0.15° that depends on angle and doesn't shrink with N. That is a systematic floor which would matter at N ≳ 10⁶.
   - **150 and 5 mm (`cnn_capacity`, 2026-11-28, job 64372883, K = 200).** With cell readout the CNN matches the discrete centroid at 150 mm (Θ ratio 1.006, range 0.96–1.03). With exact positions it is 4–7% worse at 50–150 mm. At 5 mm it is 2.5% better, which is at about the continuous CRLB. See `cnn/README.md`.
8. **EMD reaches the CRLB only with a large template (new, `emd_crlb`, 2026-11-26, interactive job 63795499, K = 200, θ_true 0 and 30°, full-circle zoom).**
   η = (Θ_CRLB/Θ)², averaged over N = 100–10⁴ and both angles. The bound is from `results/crlb/crlb.csv`: continuous for the continuous methods, cell-hop for `*_disc`. Single grid points scatter by about ±0.15 (σ_err ≈ 5% in Θ at K = 200).

   | Method | 1 mm | 5 mm | 50 mm | 100 mm | 150 mm |
   |---|---|---|---|---|---|
   | `centroid_cont` | 0.91 | 0.93 | 1.01 | 1.02 | 0.95 |
   | `emd_sliced` (N-event template) | 0.45 | 0.48 | 0.49 | 0.47 | 0.48 |
   | `emd_sliced_t20` (20N template) | 0.89 | 0.92 | 0.97 | 0.98 | 0.90 |
   | `emd_exact` (N-event template, N ≤ 1k) | 0.40 | 0.40 | 0.47 | 0.42 | 0.48 |
   | `centroid_disc` | – | – | 0.98 | 0.98 | 0.97 |
   | `emd_sliced_disc` (N-event template) | – | – | 0.51 | 0.52 | 0.58 |
   | `emd_sliced_disc_t20` (20N template) | – | – | 0.94 | 0.92 | 0.91 |
   | `emd_exact_disc` (N-event template) | – | – | 0.47 | 0.49 | 0.55 |
   | `emd_exact_disc_t20` (20N template) | – | – | 0.89 | 0.86 | 0.87 |

   - **Template noise is the whole EMD–centroid gap.** On the same samples, Θ_EMD/Θ_centroid is 1.29–1.48 with the split-half template, close to the two-sample √2 = 1.41. With the 20N template it is 1.00–1.035, in both readouts (cell-hop at 50–150 mm only) and at every pitch tested.
   - So W1 with a (nearly) noiseless template reaches the CRLB, but the centroid does too. EMD shows no significant advantage over the centroid on the tested grid. The draft's "W1 saturates the CRLB" holds only for the large-template estimator. The split-half EMD sits at η ≈ ½.
   - Sliced W1 matches exact W1 within errors, so `emd_sliced` is enough for the paper. The paired check in issue 11 refines this: exact W1 is never better, and at N ≤ 300 it is 1–11% worse.
   - Decision (2026-11-26): the paper headlines `emd_sliced` + `ref_mult: 20` (continuous and cell-hop), shows split-half `emd_sliced` as the two-sample reference, and uses `emd_exact` as a small-N check.
   - Note: the `eta` column of `summary.csv` uses `theta0` (the centroid's asymptotic error, 1–2% above the CRLB), so it reads about 3% high against the true bound.
9. **Performance is flat in lattice orientation (`paper_angle`, 2026-11-28, jobs 64386735 + 64537940, K = 500).** θ_true = 0–45° in 5° steps, the same samples at every angle, pitch 150/50/5 mm, N = 300 and 3000, full-circle searches (`paper_angle/plots/angle.png`).
   - *Continuous readout is flat by construction.* With `same_samples`, each angle rotates the same events. The centroid and EMD are rotation-equivariant, and FND is equivariant on its 1° scan grid, so their rows are identical at all 10 angles (see "Angle sweep uses one dataset for all angles" above). This part of the study shows equivariance, not a measured isotropy.
   - *Cell readout (the real test): no θ dependence.* `centroid_disc`, `emd_sliced_disc` and `emd_sliced_disc_t20`, at 50 and 150 mm (plus `centroid_disc` at 5 mm), give 14 curves of σ(θ). The curves are correlated across angles (residual correlation 0.65–0.92 at 50–150 mm, 1.00 at 5 mm), so the test is a GLS χ² about a constant, with the 10×10 covariance from a paired bootstrap over trials (2000 resamples). All 14 are consistent with flat: χ²/9 = 6.4–15.5, p = 0.08–0.69. The spread in Θ over angle is 3–10% at 50–150 mm and 0.7% at 5 mm, which is within the per-point noise. That agrees with the cell-hop CRLB, which is flat to 0.2% (issue 7).
   - *Bias.* Every row has |bias| ≤ 0.72° and |bias|/(σ/√K) ≤ 2.7 (the largest is `centroid_disc` at 150 mm, one of 10 angles). No method has an angle-dependent bias. FND's old 1–2° bias (issue 4) is gone.
   - *Relative to the centroid* (paired ratio panel): the cell-readout ratios are flat too. `emd_sliced_disc_t20`/`centroid_disc` = 1.01–1.07 at 150 mm and 1.00–1.03 at 50 mm. Split-half `emd_sliced_disc` is 1.21–1.39, and FND/`centroid_cont` is 1.8 (150 mm), 2.1–2.2 (50 mm) and 5.6 (5 mm).
   - For the paper: pillar 3 holds. The reconstruction doesn't depend on how the cloud sits relative to the lattice, for any method in either readout, at the N and pitches tested.
10. **Headline pitch result (`paper_main` + `paper_main_fnd`, K = 200, θ_true 0 and 30° pooled; `@figure pitch`, 2026-11-29).** Three views of the same grid at N = 100, 1k and 10k, one row per readout: `pitch_eta` (η against the CRLB of the readout; the cell row uses the continuous CRLB below 50 mm, where the cell-hop bound isn't resolved), `pitch_ratio` (σ over σ of the same-readout centroid, paired within each study), and `pitch_exposure` (σ√n_total, the error per *recorded* event). FND comes from `paper_main_fnd` (after the tie fix, seed 15), so its ratio uses that run's centroid.
   - *Pooling the angles doesn't reduce the scatter.* `paper_main` uses `same_samples`, so θ_true = 0 and 30° reuse the same events: continuous-readout residuals are identical at both angles, and cell-readout ones are strongly correlated. The bootstrap resamples whole trials (`cea467a`), so each η still carries about ±10% per point (K = 200). Over 35 grid points the centroids span η = 0.74–1.30 (median 0.96 continuous, 0.99 cell-hop at ≥ 50 mm), consistent with 1. The paired ratio removes that shared scatter and is the figure to quote.
   - *Ratios to the centroid (min–max over pitch and N, median):* `emd_sliced_t20` (N_ref = 20N) 0.97–1.05 (1.02), `emd_sliced_disc_t20` (20N) 0.97–1.07 (1.03); split-half (N_ref = N) `emd_sliced` 1.22–1.64 (1.41), `emd_sliced_disc` 1.20–1.56 (1.32), `emd_exact` 1.28–1.74 (1.52, N ≤ 1k). FND: 1.7–1.9 at 100–150 mm, 2.2–2.4 at 50, 2.6–3.2 at 25, 4.0–4.6 at 10, 5.3–6.2 at 5 and 6.3–11.5 at 1 mm (issue 6: the bin = pitch histogram). No method shows a significant advantage over the centroid on the tested grid: continuous readout at all 7 pitches, cell readout at ≥ 50 mm only for EMD (`paper_main` runs `emd_sliced_disc*` with `min_pitch: 50`; below that only `centroid_disc` has cell rows). None of the EMD ratios depend on pitch.
   - *Exposure.* Per recorded event the bound is CRLB/√ε: 146.7–147.7 from 1 to 25 mm, then 154 (continuous) / 166 (cell-hop) at 50 mm, 205 / 239 at 100 mm and 343 / 422 at 150 mm. The veto loss dominates above 50 mm, and the centroid and the 20N-template EMD follow the bound. Below about 25 mm a finer pitch gains nothing for them; only FND gets worse.
11. **Solver equivalence (Max's review 2026-11-29: "show or cite that simplex, Sinkhorn and sliced are equally good").**
   - *Exact vs sliced W1, paired (`paper_main`, K = 200, full-circle zoom, split-half template; computed 2026-11-30 on interactive job 65086304 with `plots.solver_ratios`, the paired trial bootstrap of `@figure pitch`, 95% CIs; figure `scan_window/plots/solver_paper_main.png`).* σ(`emd_exact`)/σ(`emd_sliced`) on the same trials:

     | N | 150 mm | 100 mm | 50 mm | 25 mm | 10 mm | 5 mm | 1 mm |
     |---|---|---|---|---|---|---|---|
     | 100 | 1.022 [1.000, 1.046] | 1.035 [1.004, 1.070] | 1.060 [1.010, 1.116] | 1.101 [1.040, 1.171] | 1.082 [1.030, 1.143] | 1.083 [1.017, 1.155] | 1.089 [1.025, 1.142] |
     | 300 | 1.007 [0.988, 1.027] | 1.011 [0.982, 1.043] | 1.053 [1.017, 1.091] | 1.008 [0.967, 1.050] | 1.049 [0.998, 1.105] | 1.106 [1.056, 1.157] | 1.084 [1.023, 1.150] |
     | 1000 | 1.005 [0.987, 1.021] | 0.997 [0.975, 1.019] | 0.989 [0.961, 1.018] | 1.004 [0.963, 1.042] | 1.021 [0.990, 1.053] | 1.033 [1.000, 1.070] | 1.017 [0.989, 1.052] |

     - At N = 1k the two agree: 0.99–1.03, every CI contains 1.
     - At N = 100–300, exact W1 is slightly *worse*: 1.01–1.11, with the CI above 1 in 9 of 14 cells (one more, 150 mm at N = 100, touches 1). Sliced W1 is never significantly worse than exact W1 on this grid.
     - So "equally good" holds at N ≥ 1k. At small N, sliced is as good as or slightly better than exact, which supports using `emd_sliced` for the headline. Sliced W1 is a different metric from W1 (Bonnotte 2013; Nadjahi et al. 2020), so this is an empirical equivalence of the direction estimates, not of the distances.
   - *Sinkhorn (`scan_window`, 2026-12-01, jobs 65105639 + 65171119, K = 200, θ_true 0/10/25° pooled over the same samples, full-circle zoom, split-half template; `scan_window/plots/solver.png`).* `emd_sinkhorn_full` (geomloss, p = 1, blur 1 mm, scaling 0.9) runs next to `emd_exact_full` and `emd_sliced_full` on the same trials. Paired σ ratios, 95% CIs:

     | Ratio | N | 150 mm | 50 mm | 5 mm |
     |---|---|---|---|---|
     | exact / sliced | 100 | 1.026 [0.996, 1.056] | 1.047 [1.002, 1.095] | 1.098 [1.031, 1.167] |
     | | 300 | 1.000 [0.980, 1.017] | 1.043 [1.011, 1.079] | 1.042 [1.003, 1.083] |
     | | 1000 | 1.011 [0.996, 1.027] | 0.997 [0.969, 1.027] | 1.012 [0.978, 1.047] |
     | Sinkhorn / sliced | 100 | 1.042 [0.998, 1.090] | 1.069 [1.014, 1.126] | 1.124 [1.044, 1.201] |
     | | 300 | 1.010 [0.972, 1.050] | 1.084 [1.016, 1.163] | 1.072 [0.995, 1.146] |
     | | 1000 | 1.012 [0.973, 1.050] | 1.082 [1.020, 1.146] | 1.089 [1.004, 1.176] |
     | Sinkhorn / exact | 100 | 1.016 [0.978, 1.052] | 1.021 [0.990, 1.055] | 1.024 [0.991, 1.063] |
     | | 300 | 1.011 [0.976, 1.050] | 1.039 [0.984, 1.100] | 1.029 [0.976, 1.082] |
     | | 1000 | 1.001 [0.973, 1.027] | 1.086 [1.033, 1.144] | 1.076 [1.015, 1.152] |

     - Exact vs sliced reproduces the `paper_main` result on independent samples: 1.00–1.10, equal at N = 1k, exact slightly worse at N ≤ 300.
     - Sinkhorn is 1.01–1.12× sliced (CI above 1 in 5 of 9 cells) and 1.00–1.09× exact. It matches both at 150 mm. At 5 and 50 mm, N = 1k, it is about 8% worse than both, with CIs above 1. Not investigated; candidates are the ε-scaling schedule (0.9) and the 1 mm blur relative to the displacement scale.
     - *For the paper:* the three solvers give direction errors within about 10% of each other on this grid, and **sliced W1 is never significantly worse than exact W1 or Sinkhorn**. Quote sliced as the headline, with exact and Sinkhorn as checks.
12. **The ±15° window, not the estimator, gave `emd_compare`'s low-N edge (`scan_window`, 2026-12-01, jobs 65105639 + 65171119, K = 200; Max's review, memo §12).** Each scan method ran twice on the same samples: with `emd_compare`'s fixed `scan: [-15, 15, 1]` (`_w15`) and with `paper_main`'s full-circle zoom (`_full`). The window stays at ±15° while θ_true = 0, 10, 25°. Pitch 150/50/5 mm, N = 100/300/1000, continuous readout. The fair comparator is `centroid_cont` clipped to ±15° post hoc, which carries the same prior (`@figure scan_window`, `scan_window/plots/scan_window_p{150,50,5}.png`). Numbers below are RMSE about θ_true for `emd_sliced`; `mmd_energy` matches it to within 2% in both scans.
   - *The "advantage" comes from the window.* The windowed `emd_sliced` beats the unclipped centroid only where the centroid's σ is ≥ 14°, so a ±15° box is a strong prior: N = 100 at 5 and 50 mm with θ_true inside the window (RMSE ratio 0.77–0.86). At 150 mm, or at N ≥ 300, it is worse (θ_true = 0: 1.10–1.44). Against the clipped centroid it is worse everywhere: 1.10–1.44 for θ_true inside the window, and 1.00–1.25 at 25°.
   - *A truth-centred window hides its own failure mode.* At θ_true = 10° the windowed estimate is pulled toward the centre by up to −5.7° at N = 100. At 25°, outside the window, it is biased by −10 to −15° (θ̂ pinned at +15°). At θ_true = 0, N = 100, θ̂ hits the window edge in 28–57% of trials, against 11–33% of unclipped centroid estimates falling beyond ±15°.
   - *Full circle, the fair test:* `emd_sliced_full`/`centroid_cont` RMSE = 1.31–1.51 at every pitch, N and angle, the split-half √2 of issues 8 and 10. `mmd_energy` is 0.98–1.01× `emd_sliced`; `emd_sliced_max` (1.03–1.15×) and the 50 mm Gaussian/Laplacian MMD kernels (1.05–1.20×) are worse.
   - Figure caveat: the outlier row (|res| > 3σ of the unclipped centroid) is 1.0 for the windowed methods at θ_true = 25°, N = 1k. That only reflects the −10° pinned bias exceeding 3σ ≈ 10°; it is not an outlier rate.
   - *For the paper:* the low-N "EMD beats the centroid" reading of `emd_compare` is a window artefact. With an unbiased full-circle search, no EMD or MMD variant beats the centroid on this grid, consistent with issues 8 and 10.
13. **Paper-grade reruns (2026-12-10, overnight jobs 892273/892277/892281/892284/892286, all completed).**
   - *FND vs θ_true mod 1° (`paper_angle_fnd`, K = 500).* Neither refinement depends on the sub-degree offset. Across θ_true = 0, ¼, ½, ¾°, σ varies by ≤ 3% at N ≥ 3k (`fnd_parab` 8.14–8.34° and `fnd_sine` 2.76–2.78° at 5 mm, N = 10⁴; `fnd_sine` 1.30° flat at 150 mm), within σ_err. Max's full360 alternation (5.42 vs 8.69° at 5 mm) is consistent with K = 10 noise: with `same_samples`, integer and half-integer angles each reuse one fixed set of 10 trials. Our `angle_sweep` (K = 10) shows the same scatter (7.7–9.2°). The |sin| fit's gain is in level, not in angle dependence: FND/centroid at N = 10⁴ is 5.9 → 2.0 at 5 mm, 1.9 → 1.7 at 50 mm and 1.75 → 1.40 at 150 mm (parabola → |sin|).
   - *Capacity, all estimators on the same draws (`capacity_paired`, K = 200, CNN holdout pool).* Ratios to the same-readout centroid over N = 10²–10⁴: `emd_sliced_t20` 0.96–1.04 (continuous), `emd_sliced_disc_t20` 0.98–1.07 (cell, 50/150 mm); CNN 0.95–1.07 (continuous: 0.95–0.98 at 5 mm, 1.02–1.07 at 150 mm) and 0.96–1.03 (cell); `fnd_sine` 1.4–1.6 (150 mm), 1.7–2.0 (50 mm), 2.0–2.3 at 5 mm for N ≥ 10³, rising to 4.4–5.6 at N ≤ 300. No estimator beats the centroid by more than ~5% anywhere. EMD has no 150 mm, N = 10⁴ point (pool too small for 21N).
   - *Smearing, reference smeared too (`smearing_paper`, K = 200).* σ_smear ≤ 10 mm costs ≤ 26%; 50 mm roughly doubles σ for the centroid (×1.8–2.3) at every pitch and N. EMD (20N) tracks its centroid within 0.96–1.11 at every smearing level, both readouts. FND degrades faster, and at 5 mm, N = 10³ it breaks down (10.5° → 37° at 30 mm, 65° at 50 mm). θ_true = 0 and 30° agree to 0.02° (same draws), so the figure shows θ_true = 0 with one row per N.
   - *Objective shapes (`landscape_paper` K = 200, `landscape_paper_sinkhorn` K = 20; N = 10⁴, full circle).* Sliced W1 and FND have a cusp-like (∝ |φ|) minimum; Sinkhorn and the index-paired proxy are quadratic near φ = 0. `image_l2` is not a usable objective: at 150 mm its minimum is a one-bin spike at φ = 0 (the grids coincide only there, since θ_true = 0) on top of a plateau at 0.2, and at 5 mm it has spikes at φ = 0 and ±90°. Sinkhorn is in a separate figure (`landscape_paper_sinkhorn/plots/landscape.png`); the paper figure needs the two overlaid.
14. **Fig. 4 like for like: FND on cell hops (`capacity_paper_fndcell`, run 1 2026-12-11, job 1709174; rerun with the parabola 2026-12-13, job 2141507; K = 200).** Cell-hop FND (20N template, cell-hop histogram against cloud-in-cell templates) on `capacity_paper`'s draws at 150 and 50 mm, refined two ways on the same loss curves: `fnd_parab_disc_t20` (parabola; Figs. 4 and 5 since the rerun) and `fnd_sine_disc_t20` (|sin| fit; run 1 had only this one). Preflight passed both times (cloud-in-cell templates match Monte Carlo; quarter-turned templates match direct ones to 1e-16; injection recovery at 150/50 mm). `centroid_disc` is identical to `capacity_paper`'s on all 8000 trials at 150/50 mm, so the ratios are paired, and the rerun's `fnd_sine_disc_t20` reproduces run 1's on all 8000 trials. Paired σ ratio to the cell centroid, pooled over θ_true = 0/30° (`capacity_paper/plots/capacity_pitch_cell.png`, 95% bootstrap CIs; both refinements in `capacity_paper_fndcell/plots/fnd_cell.png`):
   - *150 mm:* parabola 1.11–1.15 over N = 10²–10⁴, 1.10–1.14 over the n_total sweep (|sin| fit 1.05–1.10 and 1.06–1.11). By angle, parabola 1.00–1.15 at θ_true = 0° and 1.12–1.23 at 30° (|sin| fit 0.95–1.07 and 1.11–1.19). On the same draws, cell-hop EMD is 1.01–1.06 and the cell-hop CNN 1.00–1.04.
   - *50 mm:* parabola 1.16–1.30 over N, 1.07–1.28 over n_total (|sin| fit 1.13–1.29, 1.06–1.26); cell-hop EMD 0.98–1.03, CNN 0.97–1.01.
   - *Against the old Fig. 4 FND* (`fnd_sine_t20`, exact displacements binned at the pitch): at 150 mm that one was 0.81–0.87× the cell centroid, because it read more information than the cell-hop methods, not because FND is better. On cell hops the advantage is gone. At 50 mm the two FNDs are close (old 1.01–1.17, cell-hop parabola 1.07–1.30).
   - *For the paper:* once every estimator reads cell hops, FND is the weakest at 150 and 50 mm (7–30% above the cell centroid with the parabola), and the centroid, sliced W1 and the CNN agree within ~5%. The ranking of the old Fig. 4 holds, now from a like-for-like comparison.
   - *Bias at 150 mm, θ_true = 30°: the |sin| fit (diagnosed 2026-12-13, interactive 2137635, K = 40–100 on fresh draws; script and logs in `~/diag_fndcell/`, outside the repo).* Paired against the cell centroid on the same events, θ̂_FND − θ̂_centroid = −0.74 to −0.92° at every N ≥ 230 in the job (±0.04° at N = 10⁴, ~20σ), flat in N. On the same loss curves, the offset vs the centroid at N = 10⁴ is −0.85 ± 0.07° with the |sin| fit, −0.17 ± 0.08° with the parabola, −0.07 ± 0.09° with the plain argmin and −0.17 ± 0.08° at the fine-scan (0.02°) minimum of the loss; at N = 300 it is −0.85 ± 0.42° vs −0.02 ± 0.47°. So the loss minimum is (nearly) unbiased and the full-circle |sin| fit moves it: the cell-hop loss is not |sin|-shaped far from the minimum, and at 30° its shape is asymmetric about θ_true relative to the lattice axes (at 0° it is symmetric, hence no bias there). Not the vertex cell phase: vertices span ±27 m, their in-cell phase is uniform to ~1%, and forcing it uniform leaves the offset unchanged. At 50 mm (N = 10³) every refinement agrees (offsets ≤ 0.1 ± 0.3°). A residual ~−0.2° (2–3σ) at the loss minimum is about what cell-hop EMD shows on the same draws in `capacity_paper` (paired ≈ −0.2° at N = 10⁴), so it is likely common to the cloud-in-cell templates; not investigated.
   - *Rerun with the parabola (job 2141507, K = 200, same draws).* The bias is gone: at 150 mm, θ_true = 30°, the paired offset vs the centroid is −0.04 to −0.26° at every N ≥ 230 (|sin| fit −0.74 to −0.92°); at N = 10⁴ it is −0.18 ± 0.05° (θ_true = 30°) and −0.13 ± 0.03° (0°), the ~−0.2° residual above. At 50 mm the two refinements agree to ≤ 0.1° at N ≥ 3000. The price is σ: at 150 mm the parabola is 1–7% wider than the |sin| fit at every point (most at θ_true = 0°, 3–7%), 0–7% at 50 mm. The K = 100 diagnosis did not resolve this (it saw 1.41 vs 1.42° at N = 10⁴). RMSE about θ_true still favors the parabola where the bias matters: 1.49° vs 1.74° at 150 mm, θ_true = 30°, N = 10⁴ (bias −0.34 vs −1.03°, σ 1.45 vs 1.41°). Figs. 4 and 5 show σ about each angle's mean, so they make cell-hop FND look 2–5% worse than the |sin| fit would, in exchange for an estimator whose bias and RMSE can be quoted.
   - Fig. 4's ratio row now spans 0.90–1.60 (`ratio_range` in the config) so FND stays on scale; points past the range (5 mm FND at N = 100, 2.19) are marked with an arrow and their value at the edge.
