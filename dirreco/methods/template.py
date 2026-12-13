"""Template-matching (scan) methods.

Each ScanMethod defines a loss L(phi) between the measurement rotated CCW by phi and the
reference sample (at theta = 0). The estimate is theta_hat = -phi*, where phi* is the
refined minimum of L over the scan grid.

Common options (all scan methods):
  scan:   [lo, hi, step] in degrees, inclusive. [-180, 179, 1] = full circle (circular
          refinement); [-15, 15, 1] = Max's clipped window.
  Tied minima (several phi with exactly the smallest loss, e.g. FND's integer loss) resolve to
  the centre of the tied run (a parabola through its outer neighbours refines it), or to the
  circular mean of the tied angles if they form several runs. A flat loss returns the scan start.
  Untied losses take the plain np.argmin path.
  refine: argmin    -- grid point with the smallest loss
          parabolic -- 3-point parabolic vertex around the argmin ("Paper C")
          sine      -- global fit L = a|sin((phi - phi0)/2)| + c (Gabe's CFND)
          harmonic  -- phase of the first Fourier coefficient of L^2 over a full-circle scan.
                       Finite counts add a constant to L^2, so E[L^2] = A sin^2((phi-phi0)/2) + B
                       = const - (A/2) cos(phi - phi0); its phase is phi0 in closed form, with no
                       fit and no argmin (ties don't arise). A flat loss returns the scan start.
"""
import numpy as np
from scipy.optimize import curve_fit

from . import Method, register
from ..data import wrap

CHUNK = 4_000_000  # max (angles x events) values held in memory at once


def _abs_sine(phi, a, phi0, c):
    return a * np.abs(np.sin(np.radians(phi - phi0) / 2.0)) + c


def _harmonic_phase(L, phis):
    """Phase (deg) of the first Fourier coefficient of L^2 on a uniform full-circle grid,
    i.e. the minimum of the best-fitting const - (A/2) cos(phi - phi0). Flat loss -> phis[0]."""
    L2 = np.asarray(L, dtype=float) ** 2
    if np.ptp(L2) == 0:
        return float(phis[0])
    t = np.radians(phis)
    return float(np.degrees(np.arctan2(-(L2 * np.sin(t)).sum(), -(L2 * np.cos(t)).sum())))


def _rotations(x, y, phis):
    """(len(phis), N) arrays of x, y rotated CCW by each phi."""
    t = np.radians(phis)[:, None]
    c, s = np.cos(t), np.sin(t)
    return c * x[None, :] - s * y[None, :], s * x[None, :] + c * y[None, :]


def _chunks(phis, n_events):
    step = max(1, CHUNK // max(1, n_events))
    for i in range(0, len(phis), step):
        yield phis[i:i + step]


def _tied(L):
    """Sorted indices of all minima if more than one phi attains the minimum, else None
    (then callers keep the plain np.argmin path, so untied results are unchanged)."""
    idx = np.flatnonzero(L == np.min(L))
    return idx if len(idx) > 1 else None


def _runs(idx, n, circular):
    """Contiguous runs [(start, length)] of the sorted indices idx on a grid of n points;
    on a circular grid a run may wrap from n - 1 to 0."""
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[cuts + 1]]
    ends = np.r_[idx[cuts], idx[-1]]
    runs = [[int(a), int(b - a + 1)] for a, b in zip(starts, ends)]
    if circular and len(runs) > 1 and idx[0] == 0 and idx[-1] == n - 1:
        last = runs.pop()
        runs[0] = [last[0], last[1] + runs[0][1]]
    return [tuple(r) for r in runs]


def _tie_centre(phis, idx, circular):
    """Mean angle of the tied grid points (circular mean on a full-circle grid)."""
    a = np.asarray(phis)[idx]
    if not circular:
        return float(a.mean())
    t = np.radians(a)
    return float(np.degrees(np.arctan2(np.sin(t).mean(), np.cos(t).mean())))


class ScanMethod(Method):
    """zoom: [half_width, step] (deg) turns the scan into a two-stage search: the `scan` grid
    (e.g. the full circle at 5 deg) locates the minimum, then a fine grid of +-half_width around
    it is evaluated and refined (re-centred, up to 3 times, if its minimum sits on an edge).
    Unbiased like a full 1-deg circle scan, at a fraction of the loss evaluations."""

    def __init__(self, scan=(-180, 179, 1), refine="parabolic", zoom=None, **common):
        super().__init__(**common)
        lo, hi, step = scan
        self.phis = np.arange(lo, hi + step / 2.0, step, dtype=float)
        self.step = float(step)
        self.circular = abs(len(self.phis) * step - 360.0) < 1e-9
        if refine not in ("argmin", "parabolic", "sine", "harmonic"):
            raise ValueError(f"refine must be argmin|parabolic|sine|harmonic, got {refine}")
        self.refine = refine
        if refine == "harmonic" and not self.circular:
            raise ValueError("refine: harmonic needs a full-circle scan, e.g. [-180, 179, 1]")
        self.zoom = None
        if zoom is not None:
            if refine in ("sine", "harmonic"):
                raise ValueError("zoom works with refine: argmin | parabolic")
            self.zoom = (float(zoom[0]), float(zoom[1]))

    # --- to implement -------------------------------------------------------
    def loss(self, meas, ref, geom):
        """Return L(phi) for phi in self.phis."""
        raise NotImplementedError

    def loss_options(self):
        """Options that change loss() (not refine). Methods with equal keys share losses."""
        return ()

    # --- shared -------------------------------------------------------------
    def loss_key(self, geom):
        return (type(self).__name__, self.phis.tobytes(), self.loss_options(), geom, self.ref_mult)

    def loss_at(self, meas, ref, geom, phis):
        """loss() on an arbitrary angle grid (used by the zoom stage)."""
        saved = self.phis
        self.phis = np.asarray(phis, dtype=float)
        try:
            return self.loss(meas, ref, geom)
        finally:
            self.phis = saved

    def estimate(self, meas, ref, geom, losses=None):
        L = self.loss(meas, ref, geom) if losses is None else losses
        if self.zoom is None:
            return float(wrap(-self.refine_min(L)))
        half, step = self.zoom
        offs = np.arange(-half, half + step / 2.0, step)
        idx = _tied(L)
        centre = self.phis[int(np.argmin(L))] if idx is None else _tie_centre(self.phis, idx, self.circular)
        for _ in range(4):
            phis = centre + offs
            Lf = self.loss_at(meas, ref, geom, phis)
            idx = _tied(Lf)
            if idx is None:
                i = int(np.argmin(Lf))
                if 0 < i < len(phis) - 1:
                    break
                centre = phis[i]
            else:
                if 0 < idx[0] and idx[-1] < len(phis) - 1:
                    break
                centre = _tie_centre(phis, idx, False)
        return float(wrap(-self.refine_min(Lf, phis, step, circular=False)))

    def refine_min(self, L, phis=None, step=None, circular=None):
        phis = self.phis if phis is None else phis
        step = self.step if step is None else step
        circular = self.circular if circular is None else circular
        n = len(L)
        if self.refine == "harmonic":
            return _harmonic_phase(L, phis)
        idx = _tied(L)
        if idx is not None:
            return self._refine_tied(L, phis, step, circular, idx)
        i = int(np.argmin(L))
        if self.refine == "argmin":
            return phis[i]
        if circular:
            im, ip = (i - 1) % n, (i + 1) % n
        elif 0 < i < n - 1:
            im, ip = i - 1, i + 1
        else:
            im = ip = None
        phi = phis[i]
        if im is not None:
            dp, dz, dm = L[ip], L[i], L[im]
            denom = dp - 2.0 * dz + dm
            phi = phis[i] + (-0.5 * (dp - dm) / denom if denom > 0 else 0.0) * step
        if self.refine == "parabolic":
            return phi
        try:
            popt, _ = curve_fit(_abs_sine, phis, L, p0=[np.ptp(L), phis[i], np.min(L)], maxfev=1500)
            return popt[1]
        except Exception:
            return phi

    def _refine_tied(self, L, phis, step, circular, idx):
        """Several phi share the minimum (integer losses such as FND's at low occupancy).
        One contiguous run: its centre, then (parabolic / sine) a parabola through the run and
        its two outer neighbours, which sit (w + 1)/2 steps from the centre. Several runs: the
        (circular) mean of the tied angles. Unlike np.argmin, neither favours the scan start."""
        n = len(L)
        if len(idx) == n:
            # Flat loss, no information: keep the old answer (the scan start). The grid centre
            # would sit next to theta_true = 0 and flatter the method.
            return phis[0]
        runs = _runs(idx, n, circular)
        if len(runs) > 1:
            return _tie_centre(phis, idx, circular)
        start, w = runs[0]
        phi = phis[start] + 0.5 * (w - 1) * step
        if self.refine == "argmin":
            return phi
        im, ip = start - 1, start + w
        if circular:
            im, ip = im % n, ip % n
        if (circular and w < n - 1) or (0 <= im and ip < n):
            dp, dz, dm = L[ip], L[start], L[im]
            denom = dp - 2.0 * dz + dm
            phi += (-0.5 * (dp - dm) / denom if denom > 0 else 0.0) * 0.5 * (w + 1) * step
        if self.refine == "parabolic":
            return phi
        try:
            popt, _ = curve_fit(_abs_sine, phis, L, p0=[np.ptp(L), phi, np.min(L)], maxfev=1500)
            return popt[1]
        except Exception:
            return phi


def _hop_templates_quarter(lat, psis):
    """lat.templates(psis) built from the angles mod 90 only. The hop lattice is square and
    centred on hop 0, and cloud-in-cell deposits commute with a quarter turn ((x, y) ->
    (-y, x) maps floor/frac weights onto the turned sites), so the template at psi + 90 q is
    np.rot90 of the one at psi, q times. A 1-degree full-circle scan then deposits 90 angles,
    not 360. Equal to the direct templates up to rounding (cos 90 deg is 6e-17, not 0)."""
    psis = np.asarray(psis, dtype=float)
    q = np.floor_divide(psis, 90.0)
    base = np.round(psis - 90.0 * q, 9)
    ub, inv = np.unique(base, return_inverse=True)
    S = lat.S
    Tb = lat.templates(ub).reshape(len(ub), S, S)
    out = np.empty((len(psis), S * S))
    for i, (j, k) in enumerate(zip(inv, q.astype(np.int64) % 4)):
        out[i] = np.rot90(Tb[j], k).ravel()
    return out


@register("fnd")
class FND(ScanMethod):
    """Frobenius norm of the difference of 2D count histograms on the detector grid
    (continuous displacements, re-binned after each rotation). Events that leave the grid
    are dropped. The loss is an integer norm, so at low N or occupancy it is flat over runs of
    phi; ScanMethod resolves tied minima at their centre (README open issue 6).

    Diagnostic options (defaults reproduce the plain FND bit for bit):
      bin_mm:    histogram bin width, decoupled from the detector pitch (default: the pitch).
                 The event sample (veto cut, N) still follows the pitch, so runs stay paired.
      width_mm:  histogram grid width (default: the detector width, 450 mm).
      normalise: divide both histograms by their in-grid counts before the norm.
    ref_mult: k > 1 takes the template from k*N events and scales its counts by N/(kN), i.e. the
      expected counts of an N-event sample (a near-noiseless template, as EMD's ref_mult). With
      ref_mult 1 the loss is the plain FND bit for bit.
    discrete: true -- cell-hop readout, as centroid_disc and emd_sliced discrete: the measurement
      is the histogram of its cell hops (never rotated), and the template for each phi is the
      reference's true displacements rotated by -phi and deposited cloud-in-cell on the hop
      lattice (methods.emd.HopLattice: the expected hop distribution for a uniform vertex phase).
      Loss = N * ||m - T(-phi)||_2 with m, T normalised, i.e. the count-scale FND against an
      expected template (any ref_mult). The lattice holds every hop, so nothing leaves the grid;
      bin_mm / width_mm / normalise do not apply."""

    def __init__(self, bin_mm=None, width_mm=None, normalise=False, discrete=False, **kw):
        super().__init__(**kw)
        self.bin_mm, self.width_mm, self.normalise = bin_mm, width_mm, bool(normalise)
        self.discrete = bool(discrete)
        if self.discrete and (bin_mm is not None or width_mm is not None or self.normalise):
            raise ValueError("fnd: discrete: true takes no bin_mm / width_mm / normalise")

    def supports_ref_mult(self):
        return True

    def loss_options(self):
        if self.discrete:
            return ("discrete",)
        if self.bin_mm is None and self.width_mm is None and not self.normalise:
            return ()
        return (self.bin_mm, self.width_mm, self.normalise)

    def _grid(self, geom):
        if self.bin_mm is None and self.width_mm is None:
            return geom
        from ..data import Geometry
        g = Geometry(float(self.bin_mm or geom.pitch), float(self.width_mm or geom.width))
        if abs(g.width / g.pitch - g.grid_size) > 1e-9:
            raise ValueError(f"fnd: width {g.width:g} mm is not a multiple of bin {g.pitch:g} mm")
        return g

    def loss(self, meas, ref, geom):
        if self.discrete:
            from .emd import HopLattice          # emd imports this module; import late
            lat = HopLattice(meas, ref, geom)
            T = _hop_templates_quarter(lat, -self.phis)                     # (phi, S^2), unit sum
            return len(meas.disp) * np.sqrt(((T - lat.meas[None, :]) ** 2).sum(axis=1))
        geom = self._grid(geom)
        G2 = geom.grid_size ** 2
        r = ref.disp
        H_ref = geom.hist(r[:, 0], r[:, 1]).ravel()
        if self.normalise:
            H_ref = H_ref / max(H_ref.sum(), 1.0)
        elif len(r) != len(meas.disp):          # ref_mult > 1: expected counts of an N-event sample
            H_ref = H_ref * (len(meas.disp) / len(r))
        x, y = meas.disp[:, 0], meas.disp[:, 1]
        out = []
        for ph in _chunks(self.phis, max(len(x), G2)):
            rx, ry = _rotations(x, y, ph)
            b = geom.bin_index(rx, ry)
            b = np.where(b >= 0, b + (np.arange(len(ph)) * G2)[:, None], -1)
            H = np.bincount(b[b >= 0], minlength=len(ph) * G2).reshape(len(ph), G2)
            if self.normalise:
                H = H / np.maximum(H.sum(axis=1, keepdims=True), 1.0)
            out.append(np.sqrt(((H - H_ref[None, :]) ** 2).sum(axis=1)))
        return np.concatenate(out)


@register("image_l2")
class ImageL2(ScanMethod):
    """Pixel-space baseline: L2 between the normalised reference histogram and the
    measurement histogram rotated as an image (scipy.ndimage, bilinear)."""

    def loss(self, meas, ref, geom):
        from scipy.ndimage import rotate
        H_ref = geom.hist(ref.disp[:, 0], ref.disp[:, 1])
        H_ref /= max(H_ref.sum(), 1.0)
        H = geom.hist(meas.disp[:, 0], meas.disp[:, 1])
        H /= max(H.sum(), 1.0)
        # H is indexed [ix, iy]; ndimage's positive angle on axes (0, 1) is CCW in (x, y).
        return np.array([np.linalg.norm(H_ref - rotate(H, phi, axes=(0, 1), reshape=False, order=1))
                         for phi in self.phis])
