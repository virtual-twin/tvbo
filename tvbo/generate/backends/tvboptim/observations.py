"""TVB-compatible observation monitors for generated tvboptim code.

Each is tvboptim's own monitor placed on the grid TVB would give it: TVB rounds a period to a whole number of integration steps (``iround``), where tvboptim refuses one that is not whole, so the rounding is applied here, once the integration step is known, and tvboptim computes the rest.
"""

import dataclasses
import math

import jax.numpy as jnp
from tvboptim.observations.tvb_monitors import FirstOrderVolterraHRFKernel, HRFBold, TemporalAverage

from tvbo.specify.elaboration.observation_sampling import tvb_iround


class TVBTemporalAverage(TemporalAverage):
    """tvboptim's ``TemporalAverage`` over windows of ``iround(period / dt)`` steps, as TVB counts them."""

    def _on_grid(self, dt):
        return TemporalAverage(voi=self.voi, period=tvb_iround(self.period / dt) * dt)

    def __call__(self, sol, t_offset=0.0):
        """Average *sol* over consecutive windows, dropping the trailing partial window as TVB does."""
        return self._on_grid(self._resolve_dt(sol))(sol, t_offset=t_offset)

    def prepare(self, grid, sample, variable_names):
        """The block-wise form of the same average."""
        return self._on_grid(grid.dt).prepare(grid, sample, variable_names)


class TVBStockHRFKernel(FirstOrderVolterraHRFKernel):
    """The first-order Volterra HRF as TVB's ``Bold`` monitor samples and applies it.

    TVB evaluates the kernel on ``arange(0, hrf_length, hrf_length / n)``, endpoint excluded, and its stock buffer weights the newest sample with the kernel's last tap and the sample ``d`` steps back with tap ``d - 1``, which is this kernel rolled by one. ``hrf_length`` is the span the formula is evaluated over; ``duration`` only sets how many taps tvboptim asks for.
    """

    hrf_length: float = 20_000.0

    def __call__(self, t, downsample_dt):
        """The rolled kernel, one tap per entry of *t*."""
        taps = t.shape[0]
        return jnp.roll(super().__call__(jnp.arange(taps) * (self.hrf_length / taps), downsample_dt), 1)


class TVBBold(HRFBold):
    """FirstOrderVolterra BOLD monitor with TVB stock-buffer semantics: tvboptim's ``HRFBold`` convolving with :class:`TVBStockHRFKernel`.

    The grid is TVB's: the interim average spans ``iround(downsample_period / dt)`` steps, a sample is reported every ``iround(period / dt)`` steps floored to whole interim samples, and the kernel has ``ceil(hrf_length / 4 ms)`` taps whatever the interim period.
    """

    def __init__(
        self,
        k_1=5.6,
        V_0=0.02,
        period=1000.0,
        downsample_period=4.0,
        hrf_length=20000.0,
        tau_s=0.8,
        tau_f=0.4,
        scaling=1.0 / 3.0,
        voi=None,
        history=None,
    ):
        kernel = TVBStockHRFKernel(tau_s=tau_s, tau_f=tau_f, scaling=scaling, duration=hrf_length, hrf_length=hrf_length)
        super().__init__(
            k_1=k_1, V_0=V_0, period=period, downsample_period=downsample_period, kernel=kernel, voi=voi, history=history
        )

    def _on_grid(self, dt):
        interim_steps = tvb_iround(self.downsample_period / dt)
        interim_period = interim_steps * dt
        taps = math.ceil(0.25 * self.kernel.hrf_length)
        return HRFBold(
            k_1=self.k_1,
            V_0=self.V_0,
            period=(tvb_iround(self.period / dt) // interim_steps) * interim_period,
            downsample_period=interim_period,
            # Half a tap short of the last one, so the tap count tvboptim takes as ceil(duration / interim_period) is exact.
            kernel=dataclasses.replace(self.kernel, duration=(taps - 0.5) * interim_period),
            voi=self.voi,
            history=self.history,
        )

    def __call__(self, sol, t_offset=0.0):
        """Convolve *sol* with the HRF after averaging to the interim grid, then report at every period."""
        return self._on_grid(self._resolve_dt(sol))(sol, t_offset=t_offset)

    def prepare(self, grid, sample, variable_names):
        """The block-wise form of the same convolution."""
        return self._on_grid(grid.dt).prepare(grid, sample, variable_names)
