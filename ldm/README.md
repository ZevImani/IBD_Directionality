# ldm: diffusion generator for IBD events

A denoising diffusion model (DDPM) that generates IBD events, i.e. the displacement
r = capture − vertex, for the direction-reconstruction studies in `emd_paper/`. It is a fork of
CompVis latent-diffusion, but **there is no autoencoder**. One event is 2–3 numbers, so the
diffusion runs directly in data space with a small residual MLP as the denoiser.

```
dataset/*.npy ─► ldm/data/ibd.py ─► main.py (train EventDDPM) ─► sample.py ─► samples/<name>/{vertices,captures}.npy
                                                                                │
                      evaluate.py (quality tests vs held-out real) ◄────────────┤
                      run.py --data ldm/samples/<name>  +  closure.py  ◄────────┘  (closure test)
```

## Quick start (from `ldm/`)

```bash
conda activate ldm; export LD_LIBRARY_PATH=$CONDA_PREFIX/lib

sbatch submit_train.sh                                              # train (GPU)
sbatch submit_sample.sh logs/<run>/checkpoints/last.ckpt v1 2000000 # generate 2M events + evaluate.py
cd .. && python run.py configs/ldm_closure.yaml --jobs 16           # closure test, real events
python run.py configs/ldm_closure.yaml --data ldm/samples/v1 --tag gen --jobs 16
python ldm/closure.py ldm_closure ldm_closure_gen                   # sigma_gen / sigma_real per method
```

## What is modelled, and why

Facts about the MC pool that the design rests on (all checked on the full 9M events):

- **The vertex is uniform in a 40 m cube and independent of r.** Correlations are below 0.003. Mean r_x within 400 mm of a wall differs from the bulk by 0.16 mm, and 0.4% of captures are clipped to the wall.
  - So only r is learned. `sample.py` draws vertices uniformly in the same cube, which also makes the cell phase uniform, as in the real pool.
  - Generated events reproduce the real *marginal* p(r), wall-clipped events included. They do not reproduce the tiny vertex–r correlation at the walls, which no method uses.
- **The signal is small.** Mean r = (16.8, 0.0, 0.9) mm on a width of 44 mm. A bias δ in mean r_y rotates the direction by δ/16.8 rad, and a bias in the width scales θ₀ = std(r_y)/mean(r_x) and with it every method's σ_θ. The generator must get the first two moments right to ~0.1%.
- **y → −y is an exact symmetry** (beam along +x): KS p = 0.43, mean r_y = −0.015 ± 0.015 mm.
  - Training flips r_y at random (`flip_y`).
  - `sample.py` randomises the sign of r_y, so the generated mean r_y is exactly 0 in expectation.
  - **The y–z (axial) symmetry does not hold:** mean r_z = +0.90 mm (61σ), and the r_y/r_z KS p = 4e-39. So z is never symmetrised.
- **z is unused downstream.** `dims: 3` (default) models (r_x, r_y, r_z), so files are complete events. `dims: 2` models only (r_x, r_y), which is all `dirreco` and `cnn` use. That is easier to learn, and r_z is then written as 0.
- **Normalisation.** The network sees x = r / 50 mm: one isotropic scale and no centring, so rotations commute with it.

## Model and sampler choices (and the tests behind them)

| Choice | Value | Why |
|---|---|---|
| Denoiser | `EventMLP`: 6 residual blocks, width 512, FiLM time conditioning, ~6M params | Events are vectors; a UNet does not apply |
| Noise schedule | cosine, T = 1000 | With an **exact** Gaussian denoiser, the LDM "linear" schedule (ᾱ_T = 7e-4) biases mean r_x by −0.5 mm at any step count; cosine (ᾱ_T = 2e-9) does not |
| Sampler for paper data | DDIM, 1000 steps, η = 0 (`sample.py` default) or ancestral DDPM (`--ddim-steps 0`) | Exact-denoiser test (`test_sampler.py`, with the t = 999 guard below): DDIM-100 gives std −1.2%, mean r_x −0.18 mm; DDIM-250 −0.49% / −0.05 mm; DDIM-500 −0.25% / −0.05 mm; DDIM-1000 −0.12% / −0.02 mm; ancestral −0.26% / 0.00 mm (2026-11-26) |
| Monitoring during training | DDIM-250 on 100k events every 2 epochs (`val/gen_*`) | Cheap; read its ~0.4% width deficit as sampler error, not model error |
| No sampler steps out of t = 999 | `make_ddim_timesteps` drops timesteps with ᾱ < 1e-6 (cosine: DDIM-1000 starts at t = 998, DDIM-500 at 997); since 2026-12-04 the ancestral chain (`EventDDPM.p_sample_loop`) starts at `ancestral_first_t`, the same rule (t = 998) | The cosine schedule clips the last β to 0.999, so ᾱ₉₉₉ = 10⁻³ ᾱ₉₉₈ (2.4e-9). A deterministic step out of it multiplies the network's ε error by √1000 ≈ 32 (DDIM-1000) or ≈ 63 (DDIM-500). With the trained model this gave ~1e-4 outliers up to 277 m and mean r_x +0.95 / +2.0 mm. Starting at 998 or ancestral sampling both matched real (`samples/sampler_ab/results.txt`, 2026-11-24). The exact-denoiser test cannot see this, because its ε has no error. Ancestral sampling's t = 999 step also multiplies ε errors by 31.6. For a *constant* ε error the 998 noisy steps after it wash that out (response 1.01× that of a chain started at t = 998, `test_ancestral`, 2026-11-26), but for the rare large errors at |x_T| ≳ 5.3 it does not: ancestral from t = 999 gives far outliers at ~2–7e-7 (see the `e137_ddpm_10M` entry below, 2026-12-04). Guarded since 2026-12-04; `test_ancestral_first_step` checks the first-step gain (1.5× from t = 998, 31.6× from 999). Samples made before then (`e137_ddpm`, `e137_ddpm_10M`) have `first_t: 999` in `meta.json` |
| Precision | fp32 throughout | Moments are needed to 0.1% |

These sampler-bias numbers are floors, measured with the analytically exact noise predictor. A trained model can only add to them.

The training split matches `cnn/`, so the generator never sees events used by `run.py` studies:

| Events | Use |
|---|---|
| `[0, 2M)` | `eval`: reserved for `run.py` studies (`data: {max_events: 2000000}`) and for `evaluate.py` |
| `[2M, 2.5M)` | validation (loss, checkpoint choice, `val/gen_*`) |
| `[2.5M, end)` | training (~6.5M events) |

## Testing the generated data

Quality is judged at three levels, from cheap to the one that matters for the paper.

**1. During training** (W&B / `logs/<run>/testtube/.../metrics.csv`):

- `val/gen_dmean_{x,y,z}` and `val/gen_dstd_*`: moment offsets in mm.
- `val/gen_w1_*`: 1D Wasserstein distance.
- `val/gen_theta0_50_ratio` and `val/gen_eff50_ratio`.
- `val/gen_angle_deg`: centroid angle of the generated sample.
- `logs/<run>/images/train/marginals_*.png`: marginals with ratio panels.

Pick checkpoints on these, not only on the loss.

**2. `evaluate.py samples/<name>`:**

- **Method.** Two-sample tests against real events the model never saw. Every number is shown next to the same test between two disjoint *real* halves (B vs A), which is what a perfect generator would score at that sample size.
- **Tests:**
  - moments with pulls;
  - **per-pitch usable fraction, θ₀ and centroid angle**;
  - KS/W1 of 6 projections, and tail fractions;
  - χ²/ndf of the 2D (r_x, r_y) histogram and of the detector's cell-hop histogram per pitch;
  - classifier two-sample test (C2ST, gradient-boosted trees, AUC);
  - memorization: nearest-neighbour distance to the 6.5M training events vs unseen real events.
- **Validated on known inputs (1M events):**
  - *Real events posing as generated:* every test matches the baseline, AUC = 0.5001, and the memorization test correctly flags the half of that sample taken from the training split.
  - *r_y stretched by 1%:* caught by the std_y pull (7.8σ), the θ₀ ratio (1.007 vs 1.000), KS on |r| (p = 3e-7) and the cell-hop χ².
  - The C2ST moves only 1.6σ for this distortion, so for small width errors the physics tests are the more sensitive ones.

**3. Closure test** ([configs/ldm_closure.yaml](../configs/ldm_closure.yaml) + [closure.py](closure.py)):

- Run the same study (centroid ×2, FND, sliced EMD; pitch 150/50/5 mm; N = 100–10⁴; K = 1000) on real `[0, 2M)` and on 2M generated events, and compare σ_θ per method and grid point (ratio and pull) and the biases.
- This tests exactly what the paper uses. Generate the same pool size as the real run, so finite-pool trial overlap is identical.
- **Results (epoch 137, DDIM-1000; σ_gen/σ_real has an error of ±0.032 at K = 1000):**
  - `ldm_closure_gen_e137`, before the t = 999 fix: the centroid ratio is 1.2–15. The outliers dominate it.
  - `ldm_closure_gen_e137_fix` (first_t = 998, job 63599773): every ratio is within 0.96–1.11. The centroid at 150 mm is 1.10–1.11, about 3σ high, because the few remaining far outliers (up to 14 m) weigh on the mean.
  - `ldm_closure_gen_e137_fix_cut` (the same samples with |r| > 412 mm removed, 13 of 2M events; interactive job 63795499, 2026-11-26): **every method, pitch and N passes**, with ratios 0.96–1.05, all within about 1.5σ.
  - **Bias offset: consistent with pool noise.** At N = 10⁴, gen − real bias is +0.30 / +0.26 / +0.30° for `centroid_cont` at 5 / 50 / 150 mm, and +0.42° for `centroid_disc` at 150 mm.
    - Each fixed pool has its own direction offset, with rms Θ/√(eff·2M) = 0.10 / 0.11 / 0.24° (continuous) and 0.30° (cell-hop at 150 mm). That makes these differences 2.0 / 1.7 / 0.9σ and 1.0σ. The pitches share one pool, so they are not independent.
    - The real pool itself sits at −0.09° (mean r_y = −0.026 mm). FND and EMD cancel the pool mean through their template, and their gen − real biases are ≤ 0.07° at 5 and 150 mm.
    - The raw model mean r_y is 0.0007 mm before `sample.py` randomises the y sign (`samples/e137_fix/meta.json`). That sign flip adds about 0.03 mm (0.1°) of pool noise.
    - `closure.py` tests the gen bias against 0 using σ/√K only. It should print gen − real with the pool error above (open).
  - Next (decided 2026-11-26): regenerate 2M events with the ancestral DDPM sampler, to remove the outliers without an |r| cut. Use `--seed 1`: with the default seed 0, `sample.py` reuses the vertices and y signs of `e137_fix`.
  - **`ldm_closure_gen_e137_ddpm`: the paper sample** (ancestral DDPM, `--seed 1`, 2M events; jobs 63825910 + 63825923, 2026-11-26). It needs no |r| cut: 0 generated events lie beyond the real max |r| (369 vs 384 mm).
    - Closure: σ_gen/σ_real is 0.93–1.08 for every method, pitch and N, and every bias pull is ≤ 2.0. Scope (`configs/ldm_closure.yaml`): θ_true = 0 only, FND and EMD on a ±30° scan, pitch 150/50/5 mm, N = 100/1k/10k. Other angles and full-circle searches are untested.
    - `evaluate.py` (`samples/e137_ddpm/eval/report.txt`): C2ST AUC = 0.5013 (real vs real: 0.4997), θ₀ gen/real = 1.002–1.009. The AUC is evidence for one classifier (gradient-boosted trees on 300k events per class) only, not for every possible test. "Within 1%" refers to θ₀ gen/real, not to every closure point or marginal.
    - Usable fraction gen/real (the Δx/√2 veto): 1.000 at 5 mm, 0.997 at 50 mm, 0.993 at 100 mm and **0.984 at 150 mm (−1.4%)**: the generated displacements pass the veto slightly less often at coarse pitch, consistent with the narrow width below.
    - Still off: the cell-hop χ²/ndf is 1.33–1.49 at 50–150 mm, against 0.80–1.25 for real vs real (only 50 mm is significant, p = 0.003; see below), and std_x/std_y are 0.4% narrow (pulls −4.0/−3.2). P(|r_xy| > 100 mm) is 1.7% low.
    - **Ancestral sampling still makes rare far outliers** (`samples/e137_ddpm_10M`: same checkpoint and sampler, `--seed 2`, 10M events; job 65961442, 2026-12-04). 2 of 10M events have |r| = 80 m (index 6484063) and 150 m (index 7380187), in sampling batches 24 and 28. A third is at 384.2 mm, inside the real range (A max 384, B max 412). That is a rate of ~2e-7, so 0 of 2M in `e137_ddpm` is consistent with it. The two outliers raise the full-set std r_x from 43.9 to 65.6 mm; without them the moments match real. `evaluate.py` reads only the first 1M events and missed them (its max |r| was 351 mm). The set was packaged for Max on 2026-12-04 with the two rows flagged (`outliers.txt`, cut |r| > 412 mm).
      - **Cause (found 2026-12-04, interactive job 66167178, A100 MIG 3g.20gb; `probe_outliers.py`, outputs in `samples/outlier_probe/`): the ancestral step out of t = 999, plus a denoiser whose output is bounded.**
      - The output head is LayerNorm → SiLU → Linear, so |ε̂| ≤ ~8 for any input. At t ≥ 980 the ideal ε̂ is x itself; the network matches it to |x| ≈ 3, is 6% short at |x| = 6, and falls to |ε̂| ≈ 3.5 at |x| = 10 (training x_t there is N(0, I), so |x| > 6 is never seen).
      - At t = 999 the error |x_T − ε̂| is multiplied by coef1 · √(1/ᾱ₉₉₉) = 0.00156 × 20291 ≈ 31.6. For tail draws |x_T| ≈ 5.3–6.0 the error is 0.3–0.46, so x₉₉₈ lands at |x| ≈ 7–15 (13 of 50M above 10; a Gaussian would give ~1e-21).
      - From there the chain cannot come back: ε̂ is saturated, so x̂₀ ≈ x_t/√ᾱ_t and |x_t| grows steadily to ~5000 (250 m) at t = 0. Full chains from the 2,000 largest |x₉₉₈| of 50M first steps: every start with |x₉₉₈| ≥ 8 ran away, about half of 7–8, none below 7 (34 runaways, final |r| 80–255 m). 100k random chains: 0 beyond 285 mm.
      - Rate: 34 / 50M = 6.8e-7 on the MIG slice, against 2 / 10M in production on a full A100-80GB (p ≈ 0.01 for ≤ 2 if the rates were equal). Not resolved; plausibly different rounding near the |x_T| ≈ 5.3 threshold.
      - **Both candidate fixes remove it** on the same 50M screen + 2,000-chain tail: starting the ancestral chain at t = 998 (first-step max |x| 6.2, 0 runaways, max final |r| 286 mm), or clamping x̂₀ to ±10 (500 mm) in every step (6.5, 0, 288 mm). t = 998 is the same guard DDIM already uses and adds no parameter; the clamp changes every event's high-t steps slightly and would need its own bulk check.
      - Fixed 2026-12-04: `EventDDPM.p_sample_loop` starts at `ancestral_first_t` (t = 998), `sample.py` records it as `first_t`, `test_sampler.py` has `test_ancestral_first_step`, and `evaluate.py` scans max |r| over the full set (`full set` section). Existing samples are not regenerated: `e137_ddpm` has no runaways, and `e137_ddpm_10M` is equivalent to a guarded sample once its 2 flagged rows are dropped (the probe's non-runaway tail chains ended normally, max 287 mm; the t = 999 start changes the bulk by ~1e-3).
    - **The cell-hop misfit is the width deficit, not the vertices** (diagnosed 2026-11-29 on 1M events per sample; χ²/ndf at 50 / 100 / 150 mm):

      | Sample vs real A | 50 mm | 100 mm | 150 mm |
      |---|---|---|---|
      | real B, own vertices (baseline) | 1.25 | 1.02 | 0.80 |
      | real B r, uniform vertices | 1.29 | 1.43 | 0.76 |
      | gen (as in the report) | 1.49 | 1.37 | 1.33 |
      | gen r, real B vertices | 1.39 | 1.80 | 1.22 |
      | gen r × 1.004 | 1.36 | 1.18 | 0.98 |
      | gen r × 1.008 | 1.66 | 1.67 | 1.20 |

      - The real vertex phase is uniform (KS p = 0.96 / 1.0 / 0.12), so `sample.py`'s uniform vertices are right.
      - Undoing the 0.4% width deficit brings 100 and 150 mm to baseline, and overshooting makes it worse. Too narrow means too many zero-hop events: gen/real is 1.010 / 1.005 / 1.0035.
      - Only 50 mm is significant (p = 0.003). At ndf 19–29 the sd of χ²/ndf is 0.26–0.32, so a single draw moves it by about 0.3 (compare the first two rows at 100 mm).
      - About 0.26% of the deficit is the ancestral sampler's own bias with an exact denoiser (the sampler table above; DDIM-1000: 0.12%). The rest comes from the network.
      - Its effect on the analysis is θ₀ gen/real = 1.002–1.009, and the closure passes, so nothing is changed for the paper.
    - Marginals with ratio panels: [figures/marginals_e137_ddpm.png](figures/marginals_e137_ddpm.png) (a copy of `samples/e137_ddpm/eval/marginals.png`, which is untracked).

## What the generator is (and isn't) good for in this paper

- **Not a replacement for MC at the sizes used so far.** The pool has 9M events. At N ≤ 10⁴ and K ≤ 200, real MC is free and exact.
- **Independent trials at large N.** Every trial draws its N measurement events from one pool of M usable events. Two trials then share ~N²/M events, so for a method without a reference sample (centroid, CNN) the trial-to-trial correlation is ρ ≈ N/M. The sample std of K such trials is low by a factor √(1−ρ) ≈ 1 − N/2M.
  - For example, about 5% at n_total = 1M (`capacity_exposure`), and more for `phase_space`'s N = 500k on the smaller usable pools at large pitch.
  - For template methods, the meas–meas and ref–ref overlaps (positive) and the meas–ref cross-overlaps (negative) cancel at linear order.
  - A generator gives fresh events per trial, valid up to the largest N where the closure test passed.
- **A noiseless template.** FND/EMD draw a reference of N events, so template noise is part of their σ. A reference of 10⁷ generated events removes it, which separates estimator noise from template noise.
- **The learned score.** The model learns ∇ log p of the (noised) displacement distribution, which is exactly what the Fisher information for the direction needs: I = E[(s·Jr)²], with J the 90° rotation. This gives a CRLB cross-check that is independent of [dirreco/fisher.py](../dirreco/fisher.py), which computes the bound directly from the real pool. Taken one step further, a likelihood-ratio / maximum-likelihood direction estimator would be the optimal reference method.
- **Conditional generation**, if MC with other settings exists (neutron energy, detector material, smearing). Conditioning on the setting would let one interpolate between them. The conditioning machinery from the original code (cross-attention, `conditioning_key`) is still in `ddpm.py`.

## Files

| File | What |
|---|---|
| `configs/ibd-ddpm.yaml` | The model/data/trainer config |
| `ldm/data/ibd.py` | Loads the paired pool and splits it; fast batched `IterableDataset`; `IBDDataModule` |
| `ldm/modules/diffusionmodules/mlp.py` | `EventMLP` denoiser |
| `ldm/models/diffusion/event_ddpm.py` | `EventDDPM(DDPM)`: vector inputs, `sample_events()`, per-epoch generation metrics and plots |
| `ldm/ibd_metrics.py` | θ₀, usable cut, centroid angle, marginal comparison figure |
| `main.py` | Training entry point (Lightning); `--resume <run dir or ckpt>` |
| `sample.py`, `evaluate.py`, `closure.py` | Generate; test vs held-out real; compare a study run on real vs generated (σ ratio, and gen − real bias with each pool's own direction error) |
| `closure_compare.py` | Several generated closure runs against one real run, side by side; its `ratios()` is shared with `closure.py` |
| `cut_outliers.py`, `submit_cut_closure.sh` | Copy a sample without events beyond the real pool's max \|r\| (or `--cut`); rerun `evaluate.py` + the closure on it (one CPU job) |
| `test_sampler.py` | No-network sampler tests (~10 s, CPU): no DDIM step with ᾱ ratio > 10; exact-denoiser bias per step count; ε-error amplification ≤ 1.5× continuous time; the same exact-bias and amplification checks for the ancestral sampler, through DDPM's own posterior code. Uses the schedule in `configs/ibd-ddpm.yaml`; `submit_eval.sh` runs it first |
| `submit_eval.sh` | `bash submit_eval.sh <ckpt> <name>`: sample + `evaluate.py` (GPU), then the closure test (CPU), chained, with email |
| `submit_train.sh`, `submit_sample.sh` | Slurm wrappers (iaifi_gpu). Their headers give the costs measured on an A100 MIG slice: training 63 s/epoch + 62 s per validation (5.2 h for 200 epochs); sampling 2.2 ms/event at 1000 DDIM steps |

Changes to the shared library code from upstream and the old proton version:

- DDIM/PLMS samplers work for any data shape and on CPU.
- DDIM classifier-free guidance is restored.
- An off-by-one at S = T DDIM steps is fixed.
- The DDPM loss reduction is shape-agnostic.
- The missing `ldm.emd_loss` import and the image-EMD loss types are removed.

The proton/electron/LArTPC configs, loaders, scripts, momentum embedder and renoising tests were removed. They are still in `~/latent-diffusion`.

`main.py` flags: `--base` config(s), `--logdir` (also the W&B project), `--log_wandb`, `--train`, `--gpus 0,`, `--resume`, `--scale_lr False` (the config's LR is absolute), `--seed`. Any `key.sub=value` argument overrides the config.

## Acknowledgements

Fork of [CompVis/latent-diffusion](https://github.com/CompVis/latent-diffusion) ([paper](https://arxiv.org/abs/2112.10752)), which builds on [OpenAI's ADM](https://github.com/openai/guided-diffusion) and [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch).
