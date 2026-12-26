"""tvbo's native solvers for tvboptim: wrappers that delegate the integration step and transform what goes in or comes out, and the adaptive methods tvboptim has no native step for.

tvboptim owns the step (`NativeSolver.step`) and wraps it itself in `BoundedSolver`; tvbo wraps it the same way where a declaration asks for something tvboptim does not do. Every integration path funnels through `solver.step`, so one wrapper covers all of them. tvboptim is imported when a wrapper is first built, as a backend dependency.
"""

from __future__ import annotations

from functools import cache

__all__ = ["adaptive_solver", "delegating_solver", "ModelEventSolver"]


@cache
def delegating_solver():
    """The base class of tvbo's solver wrappers: a `NativeSolver` holding *base_solver* and reading its scan settings from it.

    It skips `NativeSolver.__init__`, as `BoundedSolver` does, so wrapping cannot silently drop a block size or a gradient horizon.
    """
    from tvboptim.experimental.network_dynamics.solvers import NativeSolver

    class DelegatingSolver(NativeSolver):
        """A native solver that delegates its step and its scan settings to *base_solver*."""

        def __init__(self, base_solver):
            self.base_solver = base_solver

        @property
        def block_size(self):
            return self.base_solver.block_size

        @property
        def recompute_coupling_per_stage(self):
            return self.base_solver.recompute_coupling_per_stage

        @property
        def grad_horizon(self):
            return self.base_solver.grad_horizon

        @property
        def stage_time_centroid(self):
            return self.base_solver.stage_time_centroid

        def step(self, dynamics_fn, t, state, dt, params, noise_sample=0.0):
            return self.base_solver.step(dynamics_fn, t, state, dt, params, noise_sample)

    return DelegatingSolver


@cache
def adaptive_solver(method: str, abs_tol: float, rel_tol: float):
    """The native solver class that integrates each step by diffrax's *method* (``Dopri5``, ``Tsit5``), choosing its own substeps from the two tolerances, neither held below what the state's precision resolves.

    A step ends on the declared step size, so the output grid, the delay history, a streamed observable, bounds and model events work as for any native solver, which tvboptim's `DiffraxSolver` leaves out. Noise enters at the end of the step, as in tvboptim's `RungeKutta4`. A step that fails, on a state that is no longer finite or needs more substeps than diffrax allows, returns NaN, so one diverging run of a sweep leaves the others as they are.
    """
    import diffrax
    import jax
    import jax.numpy as jnp
    from tvboptim.experimental.network_dynamics.solvers import Euler

    solver = getattr(diffrax, method)()

    def controller(precision):
        """The step size control at the two tolerances, neither below *precision*, the relative rounding error of the state.

        A trial that overflows has an error diffrax reads as not a number, and would reject at the same size without end; it counts as infinite here, so the next trial is shorter.
        """
        rms = diffrax.PIDController.norm

        def norm(error):
            size = rms(error)
            return jnp.where(jnp.isnan(size), jnp.inf, size)

        return diffrax.PIDController(rtol=max(rel_tol, precision), atol=max(abs_tol, precision), norm=norm)

    class AdaptiveSolver(Euler):
        """A native solver whose step adds the change an adaptive integration over the step size arrives at."""

        stage_time_centroid = 0.5

        def step(self, dynamics_fn, t, state, dt, params, noise_sample=0.0):
            """The state one step on, and the auxiliaries at the state the step starts from."""

            def evaluate(time, y):
                result = dynamics_fn(time, y, params)
                return result if isinstance(result, tuple) else (result, jnp.array([]))

            # Solved over the time since the step began: at single precision the ends of a short step late in a run round to a different length.
            solution = diffrax.diffeqsolve(
                diffrax.ODETerm(lambda elapsed, y, _: evaluate(t + elapsed, y)[0]),
                solver,
                t0=0.0,
                t1=dt,
                dt0=dt,
                y0=state,
                stepsize_controller=controller(float(jnp.finfo(jnp.result_type(*jax.tree.leaves(state))).eps)),
                adjoint=diffrax.DirectAdjoint(),
                throw=False,
            )
            solved = solution.result == diffrax.RESULTS.successful
            change = jax.tree.map(lambda end, start: jnp.where(solved, end[0] - start, jnp.nan), solution.ys, state)
            auxiliaries = evaluate(t, state)[1]
            return super().step(lambda *_: (change, auxiliaries), t, state, 1.0, params, noise_sample)

    return AdaptiveSolver


def ModelEventSolver(base_solver, apply):
    """Wrap a native solver so the events a model declares act after each step: ``apply(state, params)`` returns the stepped state with every event whose condition holds applied.

    The affect lands before the coupling history and the recorded output read the step's state, so both see it, as LEMS and Brian2 apply a reset within the step that crossed the threshold.
    """

    class _ModelEventSolver(delegating_solver()):
        """A native solver that applies a model's events to the state each step returns."""

        def step(self, dynamics_fn, t, state, dt, params, noise_sample=0.0):
            """Integration step, then the model's events on the stepped state."""
            next_state, auxiliaries = self.base_solver.step(dynamics_fn, t, state, dt, params, noise_sample)
            return apply(next_state, params), auxiliaries

    return _ModelEventSolver(base_solver)
