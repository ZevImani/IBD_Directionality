"""Vector-centroid estimator: direction of the (r^p-weighted) sum of unit displacements."""
import numpy as np

from . import Method, register


@register("centroid")
class Centroid(Method):
    """theta = direction of sum_k r_k^p u_k, with r_k = |d_k| and u_k = d_k / r_k.

    discrete=False : true (continuous) displacements -- the unbinned limit.
    discrete=True  : vertex and capture snapped to their cell centres ("cell hopping"),
                     i.e. what a segmented detector actually reads out; r_k is then the
                     cell displacement.
    weight_power p : 1 (default) is the plain vector centroid atan2(<dy>, <dx>);
                     0.5 is sqrt(r) weighting; 0 is the unit-vector (circular) mean.
                     Zero-length displacements get weight 0 for every p.
    """
    needs_ref = False

    def __init__(self, discrete=True, weight_power=1, **common):
        super().__init__(**common)
        self.discrete = discrete
        self.weight_power = float(weight_power)

    def estimate(self, meas, ref, geom):
        d = geom.discrete_disp(meas) if self.discrete else meas.disp
        if self.weight_power != 1:
            # sum r^p u = sum r^(p-1) d; weight 0 where r = 0
            r = np.hypot(d[:, 0], d[:, 1])
            w = np.zeros_like(r)
            nz = r > 0
            w[nz] = r[nz] ** (self.weight_power - 1)
            d = d * w[:, None]
        return float(np.degrees(np.arctan2(np.mean(d[:, 1]), np.mean(d[:, 0]))))
