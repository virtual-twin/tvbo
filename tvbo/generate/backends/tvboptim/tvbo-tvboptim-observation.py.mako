# -*- coding: utf-8 -*-
<%doc>
The observations of a tvboptim program, one monitor class or constant each and the reducers they fold through, laid out from `monitors` (`tvbo.generate.backends.tvboptim.program.monitors.monitors`).
</%doc>
<%namespace name="reducers" file="tvbo-tvboptim-reducers.py.mako"/>\
"""Observation classes derived from AbstractMonitor for tvboptim."""

import math
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from types import SimpleNamespace
from tvboptim.experimental.network_dynamics.result import NativeSolution
from tvboptim.observations.tvb_monitors.downsampling import AbstractMonitor
from tvbo.run.results.observations import ObservationResult


def _load_constant(path, key):
    """Load a lazily-stored observer constant (a sourced/produced operator too large to inline) as a jax array, or as text when it holds text such as group labels, which no expression computes on.

    Read once when the reducer is built, so it is captured as a concrete constant in the traced update and never re-read per step. Reuses tvbo's array store, so an h5 or zarr companion is read the same way the network is. A packed kit stages these constants into its own ``constants/`` dir, so when the author's absolute path is absent (a frozen kit run on another machine) the file is resolved by basename under ``$TVBO_CONSTANTS_DIR`` or the run dir's ``constants/``."""
    import numpy as np

    from tvbo.specify.sources.companion_store import LazyArrayStore
    from tvbo.specify.sources.matrix_io import resolve_staged_path
    values = np.asarray(LazyArrayStore(resolve_staged_path(path), {}).read_dataset(key))
    return values if values.dtype.kind in "OSU" else jnp.asarray(values)


${reducers.clock_helpers()}\


% if bids_observations:
from tvbo.specify.datamodel import Network as _TvboNetwork

_bids_network = _TvboNetwork.from_bids(
    ${repr(bids_dir)},
% if 'structural_measures' in bids_measures:
    structural_measures=${bids_measures['structural_measures']},
% endif
    observational_measures=${bids_observations},
)
% endif

% if embedded_arrays:
# Embedded once and shared by the sources and the arguments that name them.
% for name, value in embedded_arrays:
${name} = ${value}
% endfor
% endif

% for module, name in monitor_classes:
from ${module} import ${name} as _Ext${name}
% endfor

% if folded:
_FOLDED = ${repr(folded)}
"""What each reduced observation reports beside its values: the name of the variable it observes, ``None`` where its axes hold no variable, and the integration steps between two of its samples, ``None`` where it folds time away."""


def _folded_observation(name, value, dt):
    """The observation *name* as every path reports it, from the *value* its reducer finalized: with its variable axis before the node axis, the variable's name and its sample times.

    Sample m covers the period ``(m*period, (m+1)*period]`` of the measured window and is stamped at its end. A value with neither a variable nor a time axis, such as a node-by-node matrix, is returned as it is.
    """
    _variable, _period = _FOLDED[name]
    if _variable is None and _period is None:
        return value
    return ObservationResult(
        ys=value if _variable is None else value[..., None, :],
        ts=None if _period is None else (jnp.arange(value.shape[0]) + 1) * _period * dt,
        variable_names=None if _variable is None else (_variable,),
    )


% endif
% for monitor in monitors:
% if monitor.reducer:
${reducers.reducer(monitor.reducer)}
% endif
% if monitor.kind == 'bound':
# ${monitor.title} <- ${monitor.source} (runtime-bound)

% elif monitor.kind == 'edges':
# ${monitor.title} - edge data from network
${monitor.name} = ${monitor.value}

% elif monitor.kind == 'bids':
# ${monitor.title} - static data loaded from BIDS
${monitor.name} = jnp.asarray(_bids_network.observations['${monitor.measure}'])

% elif monitor.kind == 'external':

class ${monitor.class_name}(eqx.Module):
    """${monitor.label} observation (external class wrapper).

    ${monitor.description}

    Uses: ${monitor.module}.${monitor.wraps}
    """
    # External monitor instance
    _monitor: eqx.Module
% if monitor.warmup:
    _warmup: jax.Array = None
% endif

    def __init__(self, voi=${monitor.variable}, dt: float = ${settle['dt']}${', warmup=None' if monitor.warmup else ''}, **kwargs):
        """Initialize observation using external class.

        Args:
            voi: Variable of interest index, or None for every recorded variable (default: ${monitor.variable})
            dt: Time step (default: ${settle['dt']})
            **kwargs: Additional arguments passed to ${monitor.wraps}
        """
        # Merge default constructor args with kwargs (filter out internal keys)
        _init_kwargs = {${monitor.arguments}}
        # Filter out internal keys not meant for external class
        _internal_keys = {'result', 'model_fn', 'state'}
        _init_kwargs.update({k: v for k, v in kwargs.items() if k not in _internal_keys})
% if monitor.takes_variable:
        _init_kwargs.setdefault('voi', voi)
% endif

        self._monitor = _Ext${monitor.wraps}(**_init_kwargs)
% if monitor.warmup:
        self._warmup = warmup
% endif

    def __call__(self, result):
        """Process the run, reporting only its measured part.

        The settle is the head of the same window, so the monitor's own warm-up is real signal. How much settle this window carries is read from its own length, not assumed of it, so a caller handing over a short window -- a fitting loop's tuning window, already settled -- has nothing cut from it.
        """
% if not monitor.warmup and not settle['n_transient']:
        return self._monitor(result)
% elif monitor.warmup:
        # Kernel-bearing (warmup declared): the class keeps its ${monitor.warmup}-step support in front of t = 0 and eats it, so its first output is already the first measured sample and there is no arithmetic on the output at all. A settle too short to fill the support opens the class on zeros, exactly as it would at t = 0.
        _data = result.data if hasattr(result, 'data') else result
        _n_settle = max(0, _data.shape[0] - ${settle['n_measured']})
        if self._warmup is not None and _n_settle:
            raise ValueError("${monitor.name}: a carried warm-up and an in-band settle both claim the history before this window, so it would be fed twice. Pass one.")
        _cut = max(0, _n_settle - ${monitor.warmup})
        _pad = ${monitor.warmup} - min(_n_settle, ${monitor.warmup})
        _win, _wt = _data[_cut:], (result.time[_cut:] if getattr(result, "time", None) is not None else None)
        if _pad:
            # A carried warm-up is the history the window continues, cut to the variables the window records, the head of those a settle records; without one the class opens on zeros, as at t = 0.
            _head = jnp.zeros((_pad,) + _win.shape[1:], _win.dtype) if self._warmup is None else self._warmup[-_pad:, : _win.shape[1]].astype(_win.dtype)
            _win = jnp.concatenate([_head, _win], axis=0)
            if _wt is not None:
                _wt = jnp.concatenate([_wt[:1] - jnp.arange(_pad, 0, -1) * ${settle['dt']}, _wt], axis=0)
        _out = self._monitor(type(result)(_wt, _win, dt=getattr(result, "dt", ${settle['dt']}), variable_names=getattr(result, "variable_names", None)))
        if getattr(_out, "ts", None) is None:
            return _out
        # The class emitted over the measured window alone, so it is stamped on the measured clock: sample m at the end of the period it covers.
        return type(_out)((jnp.arange(_out.ys.shape[0]) + 1) * ${monitor.grid * settle['dt']}, _out.ys,
                          dt=getattr(_out, "dt", None), variable_names=getattr(_out, "variable_names", None))

    def cold(self):
        """A copy holding no history, which a loop reopens on its cold start."""
        return _without(self, "_warmup")

    def open_warmup(self, n_nodes):
        """This monitor holding the zero warm-up a window with no history before it opens on, so a loop that carries it holds one shape from the first window on."""
        return eqx.tree_at(lambda _m: _m._warmup, self, jnp.zeros((${monitor.warmup}, ${len(recorded_variable_names)}, n_nodes)), is_leaf=lambda _x: _x is None)

    def carry_warmup(self, result):
        """This monitor holding the last ${monitor.warmup} steps of *result* behind whatever it held, the history the class reads in front of the next window."""
        _data = result.data if hasattr(result, 'data') else result
        _w = _data if self._warmup is None else jnp.concatenate([self._warmup, _data.astype(self._warmup.dtype)], axis=0)
        _short = ${monitor.warmup} - _w.shape[0]
        if _short > 0:
            _w = jnp.concatenate([jnp.zeros((_short,) + _w.shape[1:], _w.dtype), _w], axis=0)
        return eqx.tree_at(lambda _m: _m._warmup, self, _w[-${monitor.warmup}:], is_leaf=lambda _x: _x is None)
% else:
        # Memoryless (no warmup declared): one output per period with nothing behind it, so the settle's own output samples are the ones to drop. Codegen has required the settle to span whole periods, so this cut lands on a sample boundary.
        _out = self._monitor(result)
        _data = result.data if hasattr(result, 'data') else result
        _cut = max(0, _data.shape[0] - ${settle['n_measured']}) // ${monitor.grid}
        if getattr(_out, "ts", None) is None or not _cut:
            return _out
        return type(_out)(_out.ts[_cut:], _out.ys[_cut:], dt=getattr(_out, "dt", None), variable_names=getattr(_out, "variable_names", None))
% endif

% elif monitor.kind == 'observer':
## The reducer is the definition, so its fold over the whole trajectory is the value a sweep streams.
class ${monitor.class_name}(AbstractMonitor):
    """${monitor.label} observation (dynamics observer)."""
    dt: float = eqx.field(static=True, default=${settle['dt']})
% if monitor.has_memory:
    _warmup: object = None
% endif

    def __init__(self, voi: int = ${monitor.reducer.column}, period: float = None, dt: float = ${settle['dt']}${', warmup=None' if monitor.has_memory else ''}, **kwargs):
        self.voi = voi
        self.period = period if period is not None else ${monitor.period}
        self.dt = dt
% if monitor.has_memory:
        self._warmup = warmup
% endif

    def __call__(self, result):
        # One big block over the whole window == the post-scan reduction, less the settle. The settle is DERIVED from the window handed in rather than declared, because this call holds that window: a caller integrating a shorter one -- a fitting loop's tuning window -- would otherwise be cut by a settle it never ran.
        _data = result.data if hasattr(result, 'data') else result
        _skip = max(0, _data.shape[0] - ${settle['n_measured']})
% if monitor.has_memory:
        _init, _update, _finalize = _reduction_${monitor.name}(s_var=${monitor.reducer.column}, dt=self.dt, skip=_skip, memory=self._warmup)
% else:
        _init, _update, _finalize = _reduction_${monitor.name}(s_var=${monitor.reducer.column}, dt=self.dt, skip=_skip)
% endif
        _acc = _init(_data[0], _data.shape[0])
        _acc = _update(_acc, _data)
        _observed = _folded_observation(${repr(monitor.name)}, _finalize(_acc), self.dt)
% if monitor.stamps:
        _final = _observed.ys
        _time = result.time[_skip:] if getattr(result, "time", None) is not None else None
        _n_out = _final.shape[0]
        _ts = ${monitor.stamps}
        _names = ${monitor.variable_names}
        return NativeSolution(ts=_ts, ys=_final, dt=${monitor.stamp_period}, variable_names=_names)
% else:
        return _observed
% endif
% if monitor.has_memory:

    def cold(self):
        """A copy holding no history, which a loop reopens on its cold start."""
        return _without(self, "_warmup")

    def open_warmup(self, n_nodes):
        """This monitor holding the memory a window with no history before it opens on, the reducer's own cold start: a zero ring for a kernel, the declared initial states for an observer. A loop seeds its carry with it, so the carry has one shape from the first window on."""
        _init, _update, _finalize = _reduction_${monitor.name}(s_var=${monitor.reducer.column}, dt=self.dt)
        _acc = _init(jnp.zeros((1, n_nodes)), 0)
        return eqx.tree_at(lambda _m: _m._warmup, self, ${monitor.memory}, is_leaf=lambda _x: _x is None)

    def carry_warmup(self, result):
        """This monitor with its memory advanced over *result*, so the window after it continues where *result* ended, as one fold over both would.

        Holding a memory, *result* is the window just reported, and must be a whole number of ${monitor.memory_period}-step output periods: the memory continues only on the grid it was built on, and the next window's samples are laid on that grid. Holding none, *result* is a settle that ran as a scan of its own before the measured window, of any length, and fills the memory from its last step back, as an in-band settle folded ahead of the window would.
        """
        _data = result.data if hasattr(result, 'data') else result
        if self._warmup is not None and _data.shape[0] % ${monitor.memory_period}:
            raise ValueError(
                f"${monitor.name}: a carried memory continues only across whole ${monitor.memory_period}-step output periods, "
                f"and the window handed to carry_warmup is {_data.shape[0]} steps. Size the loop's window from the period."
            )
% if monitor.input_stride > 1:
        if _data.shape[0] % ${monitor.input_stride}:
            raise ValueError(
                f"${monitor.name}: the observer takes every ${monitor.input_stride}th input, so a window of {_data.shape[0]} steps would shift which inputs the next window takes."
            )
% endif
% if monitor.convolves:
        if self._warmup is None:
            _init, _update, _finalize = _reduction_${monitor.name}(s_var=${monitor.reducer.column}, dt=self.dt, settle=_data)
            _acc = _init(_data[0], 0)
        else:
            _init, _update, _finalize = _reduction_${monitor.name}(s_var=${monitor.reducer.column}, dt=self.dt, memory=self._warmup)
            _acc = _update(_init(_data[0], _data.shape[0]), _data)
% else:
        _init, _update, _finalize = _reduction_${monitor.name}(s_var=${monitor.reducer.column}, dt=self.dt, memory=self._warmup)
        _acc = _init(_data[0], _data.shape[0])
        # Whole periods fold as the monitor emits them; what a settle has left over only advances the states.
        _whole = _data.shape[0] - _data.shape[0] % ${monitor.memory_period}
        if _whole:
            _acc = _update(_acc, _data[:_whole])
        if _whole < _data.shape[0]:
            _acc = _update(_acc, _data[_whole:])
% endif
        _memory = ${monitor.memory}
        if self._warmup is not None:
            _memory = jax.tree_util.tree_map(lambda _new, _old: _new.astype(_old.dtype), _memory, self._warmup)
        return eqx.tree_at(lambda _m: _m._warmup, self, _memory, is_leaf=lambda _x: _x is None)
% endif

% else:

class ${monitor.class_name}(AbstractMonitor):
    """${monitor.label} observation.

    ${monitor.description}
% if monitor.steps:
    Pipeline: ${monitor.steps}
% endif
    """
    # AbstractMonitor fields (voi and period are inherited)
    dt: float = eqx.field(static=True, default=${settle['dt']})

% for read in monitor.reads:
    # Referenced observation monitor: ${read}
    _${read}_monitor: eqx.Module = None
% endfor
% if monitor.segmented:
    # The ${monitor.held_rows} kernel-rate rows the steps before the kernel made of the history in front of this window; None opens the kernel on zeros.
    _warmup: jax.Array = None
    # The trajectory of a solution handed over as history, which the steps before the kernel process where the monitor runs, under the caller's jit as tvboptim's HRFBold processes it.
    _history: jax.Array = None
% elif monitor.has_memory:
    # The ${monitor.warmup} steps in front of this window, for a caller that hands over successive windows; None when the window brings its own settle.
    _warmup: jax.Array = None
% endif

    def __init__(self, voi=${monitor.variable}, period: float = None, dt: float = ${settle['dt']}${''.join(f', {kernel}_params=None' for kernel in monitor.kernels)}${', history=None' if monitor.segmented else ', warmup=None' if monitor.has_memory else ''}):
        self.voi = self._normalize_voi(voi)
        self.period = period if period is not None else dt
        self.dt = dt
% if monitor.segmented:
        # A solution is processed like the window and cut to the kernel's rows; an array is taken as already processed, as tvboptim's HRFBold takes it.
        self._history = self._window(history) if hasattr(history, 'ys') else None
        self._warmup = None if history is None or hasattr(history, 'ys') else jnp.asarray(history)
% elif monitor.has_memory:
        self._warmup = None if warmup is None else self._fit_warmup(jnp.asarray(warmup))
% endif



% for read in monitor.reads:
        self._${read}_monitor = ${monitor.reads[read]}(dt=dt)
% endfor
% if monitor.equation:

    def _observe(self, data):
        """The observed signal ``${monitor.equation.text}`` at every step of *data*, the recorded trajectory, reading ${', '.join(source for source, _ in monitor.equation.sources)} from their own columns."""
% for source, column in monitor.equation.sources:
        _${source} = data[:, ${column}:${column + 1}, :]
% endfor
        return ${monitor.equation.value}
% endif

% if monitor.segmented:
    @staticmethod
    def _fit_history(h):
        """`h`, cut or zero-opened to the ${monitor.held_rows} rows the kernel's support spans."""
        h = h[-${monitor.held_rows}:]
        _short = ${monitor.held_rows} - h.shape[0]
        return h if not _short else jnp.vstack([jnp.zeros((_short,) + h.shape[1:], dtype=h.dtype), h])

    def _held(self):
        """The kernel-rate rows in front of this window, or None where the kernel opens on zeros."""
        return self._warmup if self._history is None else self._fit_history(self._segment(self._history))

    def _window(self, result):
        """The trajectory this pipeline reads, whole."""
        return ${monitor.observed}

    def cold(self):
        """A copy holding no history, neither carried nor handed, which a loop reopens on its cold start."""
        return _without(self, "_warmup", "_history")

    def open_warmup(self, n_nodes):
        """A copy whose kernel opens on zeros and carries its history forward, for a caller whose windows bring no settle of their own."""
        return eqx.tree_at(lambda _m: _m._warmup, self, jnp.zeros((${monitor.held_rows}, ${monitor.n_observed}, n_nodes)), is_leaf=lambda _x: _x is None)

    def carry_warmup(self, result):
        """A copy carrying this window, processed on its own, as the next window's history."""
        _w, _held = self._segment(self._window(result)), self._held()
        # Cast back, so a scan carrying this monitor sees one dtype however the window it is handed was integrated.
        _w = self._fit_history(_w) if _held is None else self._fit_history(jnp.concatenate([_held, _w], axis=0)).astype(_held.dtype)
        return eqx.tree_at(lambda _m: (_m._warmup, _m._history), self, (_w, None), is_leaf=lambda _x: _x is None)

    def _segment(self, _data):
        """The steps before the kernel, run on one segment, the history or the window, on its own."""
% elif monitor.has_memory:
    @staticmethod
    def _fit_warmup(w):
        """`w`, cut or zero-opened to the ${monitor.warmup} steps the kernel's support spans."""
        w = w[-${monitor.warmup}:]
        _short = ${monitor.warmup} - w.shape[0]
        return w if not _short else jnp.concatenate([jnp.zeros((_short,) + w.shape[1:], w.dtype), w], axis=0)

    def _window(self, result):
        """The trajectory this pipeline reads, whole: a settle it carries is its head, not something taken off it."""
        return ${monitor.observed}

    def cold(self):
        """A copy holding no history, which a loop reopens on its cold start."""
        return _without(self, "_warmup")

    def open_warmup(self, n_nodes):
        """A copy whose kernel opens on zeros and carries its warm-up forward, for a caller whose windows bring no settle of their own."""
        return eqx.tree_at(lambda _m: _m._warmup, self, jnp.zeros((${monitor.warmup}, ${monitor.n_observed}, n_nodes)), is_leaf=lambda _x: _x is None)

    def carry_warmup(self, result):
        """A copy carrying this window's tail, so the next window's convolution opens where this one ended."""
        _w = self._window(result)
        if self._warmup is None:
            return eqx.tree_at(lambda _m: _m._warmup, self, self._fit_warmup(_w), is_leaf=lambda _x: _x is None)
        # Cast back, so a scan carrying this monitor sees one dtype however the window it is handed was integrated.
        _w = self._fit_warmup(jnp.concatenate([self._warmup, _w], axis=0)).astype(self._warmup.dtype)
        return eqx.tree_at(lambda _m: _m._warmup, self, _w)

% endif
% if not monitor.segmented:
    def __call__(self, result):
% for read in monitor.reads:
        _${read}_result = self._${read}_monitor(result)
% endfor
        _data = ${monitor.observed}
        _time = result.time
% if monitor.variable_names:
        _variable_names = ${monitor.variable_names}
% endif
% if monitor.takes_settle:
        # The settle THIS window carries: its own length, less the measured window the recipe declares. Read from the shape, which is known while tracing, so an algorithm's tuning window — shorter than the measurement, and settled already — is seen to carry none.
        _n_settle = max(0, _data.shape[0] - ${settle['n_measured']})
% if monitor.warmup:
        # The kernel keeps its ${monitor.warmup}-step support in front of t=0 and eats it, so its output already lands on the measured window.
        _cut = max(0, _n_settle - ${monitor.warmup})
% else:
        # No kernel here needs warm-up, so the settle never enters the pipeline at all.
        _cut = _n_settle
% endif
        if _cut:
            _data = _data[_cut:]
        if _n_settle and _time is not None:
            # The whole settle comes off the axis even when the kernel keeps part of it as signal: what is reported is the measured window, so that is the clock it is reported on.
            _time = _time[_n_settle:]
% if monitor.warmup:
        # What this window's own settle does not cover of the support comes from the warm-up carried in, and is zeros where there is none.
        _pad = ${monitor.warmup} - min(_n_settle, ${monitor.warmup})
        if _pad:
            _head = jnp.zeros((_pad,) + _data.shape[1:], _data.dtype) if self._warmup is None else self._warmup[-_pad:].astype(_data.dtype)
            _data = jnp.concatenate([_head, _data], axis=0)
% endif
% endif
% endif


% if monitor.segmented:
% for names, value in monitor.segment_lines:
        ${names} = ${value}
% endfor
        return ${monitor.joined}

    def __call__(self, result):
% for read in monitor.reads:
        _${read}_result = self._${read}_monitor(result)
% endfor
        _data = self._window(result)
        _time = result.time
        _variable_names = ${monitor.variable_names}
% if not monitor.takes_settle:
        _head = self._held()
% else:
        # The settle THIS window carries: its own length, less the measured window the recipe declares. Read from the shape, which is known while tracing, so an algorithm's tuning window, shorter than the measurement and settled already, is seen to carry none.
        _n_settle = max(0, _data.shape[0] - ${settle['n_measured']})
        if _n_settle:
            # A settle carried in the window is its history: processed on its own and joined at the kernel's input like one handed over.
            _head = self._fit_history(self._segment(_data[:_n_settle]))
            _data = _data[_n_settle:]
            if _time is not None:
                _time = _time[_n_settle:]
        else:
            _head = self._held()
% endif
% for names, value in monitor.kernel_lines:
        ${names} = ${value}
% endfor
        _window_segment = self._segment(_data)
        # Without a history the kernel opens on zeros, in the default float dtype as tvboptim's HRFBold pads.
        ${monitor.joined} = jnp.vstack([jnp.zeros((${monitor.held_rows},) + _window_segment.shape[1:]) if _head is None else _head, _window_segment])
% endif
% for names, value in monitor.lines:
        ${names} = ${value}
% endfor
% if monitor.tail:
        ${monitor.result} = ${monitor.result}[-${monitor.tail}:]
% endif
% if monitor.aggregated:
        # Folded over time, so an array per node rather than a trajectory.
        return ${monitor.aggregated}
% else:
        _final = ${monitor.result}
        if isinstance(_final, NativeSolution):
            return _final

% if monitor.stamps:
        _n_out = _final.shape[${monitor.time_axis}]
        _ts = ${monitor.stamps}
        _out_dt = ${monitor.stamp_period}
% else:
        _is_scalar = _final.ndim == 0 if hasattr(_final, 'ndim') else True
        if _is_scalar:
            _ts = None  # Scalar result has no time dimension
            _out_dt = self.dt
        elif _time is not None and len(_time) == ${monitor.n_samples}:
            _ts = _time
            _out_dt = self.dt
% if monitor.tail and not monitor.reported_period:
        elif _time is not None and len(_time) > ${monitor.n_samples} > 1:
            # A trailing window keeps the samples it cut, so it keeps their own time stamps.
            _ts = _time[-${monitor.n_samples}:]
            _out_dt = self.dt
% endif
% if monitor.reported_period:
        elif _time is not None and len(_time) > ${monitor.n_samples} > 1:
            # A sample that reports a period covers it, so it is stamped at the END of the period it covers: the first lands one whole period into the measured window, not on its first step. Verified against where a delta actually moves the output, not read off the emitting code.
            _ts = _time[0] - self.dt + (jnp.arange(${monitor.n_samples}) + 1) * ${monitor.reported_period}
% if monitor.stamped_in_window:
## A window's mean is stamped instead at the mean time of the samples it averages, as tvboptim's TemporalAverage labels it.
            _ts = _ts - (${monitor.reported_period} - self.dt) / 2
% endif
            _out_dt = ${monitor.reported_period}
% else:
        elif _time is not None and len(_time) > ${monitor.n_samples} > 1:
            # The pipeline subsampled the time series but declares no output period, so its outputs are spread uniformly across the recorded span.
            _ts = jnp.linspace(_time[0], _time[-1], ${monitor.n_samples})
            _out_dt = self.dt * (len(_time) - 1) / (${monitor.n_samples} - 1)  # from shapes, so it stays a static float under jit
% endif
        else:
            _ts = jnp.arange(${monitor.n_samples}) * self.dt
            _out_dt = self.dt
% endif
% if monitor.outputs:
        return ObservationResult(
            ts=_ts,
            ys=_final,
            dt=_out_dt,
            variable_names=${'_variable_names if jnp.ndim(_final) == 3 else None' if monitor.variable_names else 'None'},
% for output in monitor.outputs:
            ${output}=_${output},
% endfor
        )
% else:
        return NativeSolution(ts=_ts if _ts is not None else jnp.array([0.0]), ys=_final, dt=_out_dt, variable_names=${'_variable_names if jnp.ndim(_final) == 3 else None' if monitor.variable_names else 'None'})
% endif
% endif

% endif
% endfor
% if streamed_reducers:


_STREAMING_WARMUP_STEPS = max([${', '.join(f'_warmup_{r.name}' for r in streamed_reducers if r.form == 'convolution') or '0'}])
"""Raw integration steps of settle any streaming reducer here consumes as warm-up.

`_settle_rows` trims every settle to this before it reaches the reducers: warming the ring costs the longest kernel's support, never the whole settle, and one tail serves every reducer without starving any. Zero when nothing streamed carries a kernel.
"""


def _settle_rows(sol):
    """The tail of a settle's raw, undecimated rows ``[S, n_states, n]`` a streaming reducer can reach, or None when no streamed reducer carries a kernel.

    A reducer carries its own stride and its own source column, so it decimates its own tail rather than being handed a pre-decimated one; ``_warmed`` by contrast takes the solution itself. The tail is `_STREAMING_WARMUP_STEPS` long, the longest support any streamed kernel warms, because every row handed over is captured as a constant of the compiled fold: a 60 s settle at 0.1 ms on 379 nodes is 3.6 GB baked into each exploration's observable to warm a 20 s support.
    """
    return None if sol is None or not _STREAMING_WARMUP_STEPS else sol.ys[-_STREAMING_WARMUP_STEPS:]


def _compose_reducers(*reducers):
    """Fuse several (init, update, finalize) triples into one whose carry is the tuple
    of per-reducer carries; finalize returns the tuple of per-reducer values. Each
    reducer scans the block independently — no cross-talk, order matches ``reducers``."""
    def _init(template, n_steps):
        return tuple(_r[0](template, n_steps) for _r in reducers)
    def _update(accs, block):
        return tuple(_r[1](_a, block) for _r, _a in zip(reducers, accs))
    def _finalize(accs):
        return tuple(_r[2](_a) for _r, _a in zip(reducers, accs))
    return (_init, _update, _finalize)


# name -> (reducer_factory, source column index) for every Observation.dynamics observer.
_STREAMING_REDUCERS = {
% for r in streamed_reducers:
    ${repr(r.name)}: (_reduction_${r.name}, ${r.column}),
% endfor
}


def _stream_reduction(names, dt, skip=0, settle=None, progress=False):
    """The fused reduction a set of streamed observables folds through, and the one place that builds it.

    Every site that streams -- a base run's measured window, an exploration cell, a bundle of trajectory-free observables, the fold after tuning -- differs only in which names it folds, where its settle rows come from, and whether it reports progress; each one composing the triples itself is how the four came to pass `skip` and `settle` in three different combinations. *names* are folded in the order given, which is the order `_compose_reducers` returns their values in, so a caller may zip its own name list against the result. Each factory takes `skip`, `settle` and `progress` whether or not it has any use for them, so no site has to know which kind of reducer a name resolves to.
    """
    _init, _update, _finalize = _compose_reducers(*[
        _STREAMING_REDUCERS[_n][0](_STREAMING_REDUCERS[_n][1], dt, skip=skip, settle=settle, progress=progress)
        for _n in names
    ])
    return _init, _update, lambda accs: tuple(_folded_observation(_n, _v, dt) for _n, _v in zip(names, _finalize(accs)))
% endif


_KERNEL_REACH_STEPS = max(${[0, *kernel_reach]}${' + [_STREAMING_WARMUP_STEPS]' if streamed_reducers else ''})
"""Integration steps of settle the longest kernel of any observation here convolves back over, streamed or not, which is what a settle folded to its tail has to keep for them."""
