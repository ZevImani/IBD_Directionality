#!/usr/bin/env python
"""Sampler tests that need no trained network (CPU, a few seconds).

    python test_sampler.py                 (from ldm/; exit code 1 on any failure; pytest also works)

The noise schedule is read from configs/ibd-ddpm.yaml, so a schedule change is tested too. The data
are a Gaussian toy with the IBD scale (mean 16.8 mm, std 44 mm per axis, i.e. 0.336 / 0.88 in model
units). For Gaussian data the exact noise predictor is known analytically, and a deterministic DDIM
sampler is then an affine map of its starting noise. Running two starting points (0 and 1) gives the
output mean and std exactly, with no sampling noise.

  test_step_ratios         Every DDIM step the sampler takes has alpha_bar[prev] / alpha_bar[t] <= 10.
                           A step with ratio r multiplies eps-prediction errors by ~sqrt(r). The
                           cosine schedule's clipped last beta gives r = 1000 at t=999 (r = 4000 for
                           DDIM-500), which produced 277 m outliers and a +1 mm mean shift with the
                           trained model (samples/sampler_ab, 2026-11-24).
  test_exact_bias          With the EXACT predictor, the output mean and std match the truth within the
                           discretisation error of each step count (the old "exact-denoiser test").
  test_error_amplification The exact predictor plus a constant error delta: the output moves by
                           delta * D. D must be within 1.5x of the continuous-time value
                           s * asinh(sigma_start / s). Analytic: guarded DDIM gives 1.08-1.19x; the
                           unguarded cosine sampler gives 3.6x (S=1000) and 6.5x (S=500).
                           The exact-bias test alone cannot see this: its predictor has no error.
  test_ancestral           The ancestral DDPM sampler (sample.py --ddim-steps 0), through DDPM's own
                           register_schedule / q_posterior / p_mean_variance. Each step's mean is affine
                           in x_t and its noise additive, so the output mean and std propagate exactly.
                           Exact predictor: mean and std match the truth. Constant eps error: the output
                           response starting at t=999 is within 1.5x of starting at t=998. A single
                           t=999 step multiplies eps errors by 31.6 (vs posterior std 1.0), but the
                           998 noisy steps after it wash that out: measured 1.01x (2026-11-26).
                           That holds for small constant errors only (see the next test).
  test_ancestral_first_step EventDDPM.p_sample_loop starts at ancestral_first_t (t=998 for cosine), and
                           that first step multiplies eps errors by at most MAX_STEP_AMP. From t=999 it
                           is 31.6x: for tail draws |x_T| > ~5.3 the trained network's eps error is
                           0.3-0.5, x_998 lands at |x| ~ 7-15 and the chain runs away to |r| = 80-250 m
                           (~2-7e-7 of events; e137_ddpm_10M and probe_outliers.py, 2026-12-04).

Each cliff test also runs the sampler with the guard switched off (min_alpha_cumprod=0). If the schedule
has a cliff, that control must fail, which shows the test can detect it.
"""
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ldm.models.diffusion.ddim import DDIMSampler  # noqa: E402
from ldm.models.diffusion.plms import PLMSSampler  # noqa: E402
from ldm.models.diffusion.ddpm import DDPM  # noqa: E402
from ldm.models.diffusion.event_ddpm import EventDDPM, ancestral_first_t  # noqa: E402
from ldm.modules.diffusionmodules.util import make_beta_schedule, make_ddim_timesteps  # noqa: E402

CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "ibd-ddpm.yaml")
P = OmegaConf.load(CFG).model.params
T = int(P.get("timesteps", 1000))
SCALE_MM = float(P.get("scale_mm", 50.0))
BETAS = make_beta_schedule(P.get("beta_schedule", "linear"), T, linear_start=P.get("linear_start", 1e-4),
                           linear_end=P.get("linear_end", 2e-2), cosine_s=P.get("cosine_s", 8e-3))
AC = np.cumprod(1 - BETAS)
M, S = 16.8 / SCALE_MM, 44.0 / SCALE_MM          # toy data mean / std per axis, model units
STEPS = (100, 250, 500, 1000)                     # DDIM step counts to test
MAX_RATIO = 10.0
MAX_AMPLIFICATION = 1.5
MAX_STEP_AMP = 3.0      # eps-error gain of the ancestral chain's first step (from t=998: 1.5; t=999: 31.6)
# (max |mean - truth| mm, max |std/truth - 1|) per step count. Analytic values for the cosine schedule
# (2026-11-24): S=1000 -0.023 mm / -0.12%; 500 -0.046 / -0.25%; 250 -0.046 / -0.49%; 100 -0.18 / -1.2%.
BIAS_TOL = {1000: (0.05, 0.002), 500: (0.07, 0.004), 250: (0.08, 0.007), 100: (0.25, 0.016)}
HAS_CLIFF = (AC[:-1] / AC[1:]).max() > MAX_RATIO  # the raw schedule has a step with ratio > 10


class GaussianToy:
    """Stand-in for EventDDPM: the exact eps-predictor for x0 ~ N(M, S^2) per axis, plus `delta`."""

    def __init__(self, delta=0.0):
        self.num_timesteps = T
        self.betas = torch.tensor(BETAS, dtype=torch.float64)
        self.alphas_cumprod = torch.tensor(AC, dtype=torch.float64)
        self.alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), self.alphas_cumprod[:-1]])
        self.device = torch.device("cpu")
        self.parameterization = "eps"
        self.delta = delta

    def apply_model(self, x, t, c):
        a = self.alphas_cumprod[t].to(x.dtype)[:, None]
        return (1 - a).sqrt() * (x - a.sqrt() * M) / (a * S ** 2 + 1 - a) + self.delta


class AncestralToy(torch.nn.Module):
    """DDPM's own schedule buffers and posterior code with the exact Gaussian eps-predictor (+ delta)."""
    predict_start_from_noise = DDPM.predict_start_from_noise
    q_posterior = DDPM.q_posterior
    p_mean_variance = DDPM.p_mean_variance

    def __init__(self, delta=0.0):
        super().__init__()
        self.v_posterior, self.parameterization, self.delta = 0.0, "eps", delta
        DDPM.register_schedule(self, beta_schedule=P.get("beta_schedule", "linear"), timesteps=T,
                               linear_start=P.get("linear_start", 1e-4), linear_end=P.get("linear_end", 2e-2),
                               cosine_s=P.get("cosine_s", 8e-3))
        self.toy = GaussianToy(delta)

    def print_me(self, *a, **k):
        pass

    def model(self, x, t):
        return self.toy.apply_model(x, t, None)


def ancestral_moments(delta=0.0, first_t=T - 1):
    """Exact output (mean, std) per axis of DDPM.p_sample_loop's chain started at first_t from N(0, 1):
    x_{t-1} = mu(x_t) + sigma_t z with mu affine, so mean and variance propagate exactly."""
    toy = AncestralToy(delta)
    m, v = 0.0, 1.0
    x = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    with torch.no_grad():
        for t in range(first_t, -1, -1):
            mu, _, logv = toy.p_mean_variance(x, torch.full((2,), t, dtype=torch.long), clip_denoised=False)
            mu = mu[:, 0].double().numpy()
            a = mu[1] - mu[0]
            m, v = mu[0] + a * m, a * a * v + (0.0 if t == 0 else float(np.exp(logv[0, 0].double())))
    return m, np.sqrt(v)


def ddim_affine(n_steps, delta=0.0, guard=1e-6):
    """(offset, gain, first_t): the DDIM output is offset + gain * z for starting noise z (per axis)."""
    smp = DDIMSampler(GaussianToy(delta))
    smp.make_schedule(n_steps, ddim_eta=0.0, verbose=False, min_alpha_cumprod=guard)
    z = torch.tensor([[0.0] * 3, [1.0] * 3], dtype=torch.float64)
    with torch.no_grad():
        x, _ = smp.ddim_sampling(None, (2, 3), x_T=z)
    x = x[:, 0].double().numpy()
    return x[0], x[1] - x[0], int(smp.ddim_timesteps[-1])


def step_ratios(n_steps, guard):
    ts = make_ddim_timesteps("uniform", n_steps, T, verbose=False, alphas_cumprod=AC, min_alpha_cumprod=guard)
    prev = np.r_[AC[0], AC[ts[:-1]]]
    return prev / AC[ts], ts


# ------------------------------------------------------------------------------------------- tests
def test_step_ratios():
    for n in STEPS:
        r, ts = step_ratios(n, 1e-6)
        print(f"  DDIM-{n:4d}: first t={ts[-1]}, max step ratio {r.max():.1f} (limit {MAX_RATIO:g})")
        assert r.max() <= MAX_RATIO, f"DDIM-{n}: a step with alpha_bar ratio {r.max():.0f} amplifies errors ~{np.sqrt(r.max()):.0f}x"
    plms = PLMSSampler(GaussianToy())
    plms.make_schedule(1000, verbose=False)
    assert plms.ddim_timesteps[-1] == step_ratios(1000, 1e-6)[1][-1], "PLMS does not use the guarded timesteps"
    if HAS_CLIFF:
        r, ts = step_ratios(1000, 0)
        print(f"  control, guard off: DDIM-1000 first t={ts[-1]}, max step ratio {r.max():.0f} (must exceed the limit)")
        assert r.max() > MAX_RATIO, "control: the test no longer sees the schedule's cliff"


def test_exact_bias():
    for n in STEPS:
        off, gain, t0 = ddim_affine(n)
        dmean, dstd = (off - M) * SCALE_MM, gain / S - 1
        tm, ts = BIAS_TOL[n]
        print(f"  DDIM-{n:4d} (first t={t0}): mean {dmean:+.3f} mm (tol {tm}), std {100 * dstd:+.3f}% (tol {100 * ts:.1f}%)")
        assert abs(dmean) <= tm and abs(dstd) <= ts, f"DDIM-{n}: exact-denoiser bias too large"


def test_error_amplification(delta=1e-3):
    def amp(n, guard):
        off0, _, t0 = ddim_affine(n, 0.0, guard)
        offd, _, _ = ddim_affine(n, delta, guard)
        sigma = np.sqrt((1 - AC[t0]) / AC[t0])
        return ((offd - off0) / delta) / (-S * np.arcsinh(sigma / S)), t0

    for n in STEPS:
        a, t0 = amp(n, 1e-6)
        print(f"  DDIM-{n:4d} (first t={t0}): error response {a:.2f}x continuous time (limit {MAX_AMPLIFICATION})")
        assert 0.8 <= a <= MAX_AMPLIFICATION, f"DDIM-{n}: eps errors amplified {a:.1f}x"
    if HAS_CLIFF:
        for n in (500, 1000):
            a, t0 = amp(n, 0)
            print(f"  control, guard off: DDIM-{n} (first t={t0}): {a:.2f}x (must exceed the limit)")
            assert a > MAX_AMPLIFICATION, "control: the test no longer sees the amplification"


def test_ancestral(delta=1e-3):
    m, s = ancestral_moments()
    dmean, dstd = (m - M) * SCALE_MM, s / S - 1
    print(f"  ancestral T={T}: mean {dmean:+.4f} mm (tol 0.05), std {100 * dstd:+.3f}% (tol 0.4%)")
    assert abs(dmean) <= 0.05 and abs(dstd) <= 0.004, "ancestral: exact-denoiser bias too large"
    resp = {ft: (ancestral_moments(delta, ft)[0] - ancestral_moments(0.0, ft)[0]) / delta for ft in (T - 1, T - 2)}
    r = resp[T - 1] / resp[T - 2]
    print(f"  ancestral error response: from t={T - 1} {resp[T - 1]:.3f}, from t={T - 2} {resp[T - 2]:.3f}"
          f" -> {r:.3f}x (limit {MAX_AMPLIFICATION})")
    assert 1 / MAX_AMPLIFICATION <= r <= MAX_AMPLIFICATION, f"ancestral: the t={T - 1} step amplifies eps errors {r:.1f}x"


def first_step_gain(t):
    """Gain from an eps error to the mean of x_{t-1} in one ancestral step: coef1 * sqrt((1-ab)/ab)."""
    ab, ab_prev = AC[t], (AC[t - 1] if t > 0 else 1.0)
    return np.sqrt(ab_prev) * BETAS[t] / (1 - ab) * np.sqrt((1 - ab) / ab)


class _LoopStub:
    """Just enough of EventDDPM to run its p_sample_loop and record the timesteps it visits."""
    def __init__(self):
        self.betas = torch.tensor(BETAS)
        self.alphas_cumprod = torch.tensor(AC)
        self.log_every_t, self.clip_denoised, self.visited = 200, False, []

    def p_sample(self, x, t, clip_denoised):
        self.visited.append(int(t[0]))
        return x


def test_ancestral_first_step():
    stub = _LoopStub()
    EventDDPM.p_sample_loop(stub, (2, 3))
    ft = ancestral_first_t(AC)
    assert stub.visited == list(range(ft, -1, -1)), f"p_sample_loop visits t={stub.visited[0]}..{stub.visited[-1]}, expected {ft}..0"
    g = first_step_gain(ft)
    print(f"  EventDDPM.p_sample_loop: t={ft}..0 ({len(stub.visited)} steps); first-step eps gain {g:.2f}x (limit {MAX_STEP_AMP})")
    assert g <= MAX_STEP_AMP, f"ancestral first step (t={ft}) amplifies eps errors {g:.1f}x"
    if HAS_CLIFF:
        g0 = first_step_gain(ancestral_first_t(AC, 0.0))
        print(f"  control, guard off: first t={T - 1}, gain {g0:.1f}x (must exceed the limit)")
        assert g0 > MAX_STEP_AMP, "control: the test no longer sees the t=999 amplification"


if __name__ == "__main__":
    print(f"schedule {P.get('beta_schedule')} T={T}: alpha_bar_T = {AC[-1]:.2g}, raw schedule has a cliff: {HAS_CLIFF}")
    failed = []
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        print(name)
        try:
            fn()
            print("  PASS")
        except AssertionError as e:
            print(f"  FAIL: {e}")
            failed.append(name)
    print("ALL PASSED" if not failed else f"FAILED: {', '.join(failed)}")
    sys.exit(1 if failed else 0)
