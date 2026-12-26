# -*- coding: utf-8 -*-
<%doc>
The external inputs of a tvboptim program, one class per event a run integrates, laid out from `input_classes` (`tvbo.generate.backends.tvboptim.program.inputs.input_classes`). An event is read by its name in the equations of the model, a stimulus `P` as `P`.
</%doc>
% for event in input_classes:

% if event.kind == 'triggered':
class ${event.name}Input(AbstractExternalInput):
    """Closed-loop (state-triggered) external input: ${event.name}.

    ${event.description}

    Arms when the condition ``${event.condition_text}`` crosses zero (${'upward' if event.direction >= 0 else 'downward'})
    within the window [${event.window[0]}, ${event.window[1]}] s, then emits the affect waveform as a
    function of ``tau`` = t - t_trigger:  ${event.waveform_text}

    Triggering is detected by a per-step sign change of the condition (checked in
    update_state on the post-step state); there is no sub-step root polish, so the
    onset resolves to the integration step (dt). Per-node: each node arms
    independently on its own condition crossing.
    """

    N_OUTPUT_DIMS = 1
    DEFAULT_PARAMS = Bunch(
        % for pname, default in event.defaults.items():
        ${pname}=${default},
        % endfor
    )
    WINDOW_LO = ${event.window[0]}
    WINDOW_HI = ${event.window[1]}
    CROSS_DIR = ${event.direction}
    COND_IDX = ${tuple(event.condition_rows.values())}

    def prepare(self, network, dt: float):
        _n = network.graph.n_nodes
        _mask = ${event.mask}
        input_data = Bunch(mask=_mask, dt=dt)
        # armed / trigger time / previous (direction-adjusted) condition / step
        # counter — per node. cond_prev starts at +inf so (cond_prev < 0) is False
        # on the first step: no false trigger regardless of crossing direction.
        input_state = Bunch(
            armed=jnp.zeros(_n),
            t_trigger=jnp.zeros(_n),
            cond_prev=jnp.full(_n, jnp.inf),
            step=jnp.array(0.0),
        )
        return input_data, input_state

    def compute(self, t, state, input_data, input_state, params):
        % for pname in event.defaults:
        ${pname} = params.${pname}
        % endfor
        tau = t - input_state.t_trigger          # per-node time since each node's trigger
        _wave = ${event.waveform}
        signal = jnp.where(input_state.armed > 0.5, _wave, 0.0)
        return (signal * input_data.mask)[None, :]

    def update_state(self, input_data, input_state, new_state):
        # Evaluate the condition on the post-step state (per node)
        % for state, row in event.condition_rows.items():
        ${state} = new_state[${row}]
        % endfor
        _cond = self.CROSS_DIR * (${event.condition})
        _t_now = input_state.step * input_data.dt
        _crossed = (input_state.cond_prev < 0.0) & (_cond >= 0.0)
        _in_win = (_t_now >= self.WINDOW_LO) & (_t_now < self.WINDOW_HI)
        _fire = _crossed & _in_win & (input_state.armed < 0.5)
        return Bunch(
            armed=jnp.where(_fire, 1.0, input_state.armed),
            t_trigger=jnp.where(_fire, _t_now, input_state.t_trigger),
            cond_prev=_cond,
            step=input_state.step + 1.0,
        )
% elif event.kind == 'recorded':
class ${event.name}Input(AbstractExternalInput):
    """Data-driven external input played from another run's recording: ${event.name}(t).

    ${event.description}

    The samples are the run-time resolution of the `data` parameter's DataRef (sampling_rate=${event.sampling_rate}/ms, onset=${event.onset} ms, linear), injected by the caller rather than inlined, laid out (trial, sample, channel). Node k plays column `channel[k]` of trial `trial`; a random-seed axis writes `trial` per cell, so each seed of an ensemble plays its own recorded trial. `data`, `trial`, `channel` and `amplitude` are live config leaves. Outside the sampled span the stimulus is silent.
    """

    N_OUTPUT_DIMS = 1
    TRIAL_BANK = True
    ONSET = ${event.onset}
    SAMPLING_RATE = ${event.sampling_rate}

    def __init__(self, **kwargs):
        _samples = _stimulus_samples(${repr(event.name)})
        _n_channels = _samples.shape[-1]
        % if event.channel is not None:
        _channel = jnp.asarray(${event.channel}, dtype=float)
        % else:
        _channel = None
        % endif
        self.DEFAULT_PARAMS = Bunch(data=_samples, trial=0.0, channel=_channel, amplitude=${event.amplitude})
        super().__init__(**kwargs)

    def prepare(self, network, dt: float):
        _n = network.graph.n_nodes
        _n_channels = self.params.data.shape[-1]
        # Undeclared, the columns are the nodes themselves, or one column is broadcast to all of them.
        if self.params.channel is None and _n_channels not in (1, _n):
            raise ValueError(
                "stimulus ${event.name}: the recording has %d channels for %d nodes; declare `channel`, the column "
                "each node plays." % (_n_channels, _n)
            )
        _mask = ${event.mask}
        return Bunch(mask=_mask), Bunch()

    def compute(self, t, state, input_data, input_state, params):
        _data = params.data
        _n_samples = _data.shape[1]
        # A single recorded trial is played by every seed; a bank of them is indexed by the cell's trial.
        _row = _data[0] if _data.shape[0] == 1 else jnp.take(_data, jnp.asarray(params.trial).astype(jnp.int32), axis=0)
        _x = (t - self.ONSET) * self.SAMPLING_RATE
        _i0 = jnp.clip(jnp.floor(_x), 0, _n_samples - 2).astype(jnp.int32)
        _w = jnp.clip(_x - _i0, 0.0, 1.0)
        if params.channel is None:
            _ch = jnp.zeros(state.shape[1], dtype=jnp.int32) if _data.shape[-1] == 1 else jnp.arange(state.shape[1])
        else:
            _ch = jnp.asarray(params.channel).astype(jnp.int32)
        _v = _row[_i0, _ch] * (1.0 - _w) + _row[_i0 + 1, _ch] * _w
        _sounding = (_x >= 0.0) & (_x <= _n_samples - 1)
        return (jnp.where(_sounding, _v, 0.0) * params.amplitude * input_data.mask)[None, :]

    def update_state(self, input_data, input_state, new_state):
        return input_state
% elif event.kind == 'file':
class ${event.name}Input(DataInput):
    """Data-driven external input: ${event.name}(t), interpolated from a file.

    ${event.description}

    Source: ${event.location}  (sampling_rate=${event.sampling_rate}/ms, onset=${event.onset} ms, ${event.interpolation})

    The samples go to tvboptim's DataInput, which interpolates them with diffrax inside the scan, so the declared interpolation is the one the solver runs. Outside the sampled span the stimulus is silent. `amplitude` (${event.amplitude}) scales it as a live config leaf, so a sweep or a gradient fit can write the drive's gain.

    The interpolation kind is construction metadata, not a parameter: the solve snapshots every entry of `params` into the config it jits, and a string is not a valid JAX type there. It lives on the class and is lent to the base class only where a tvboptim release reads it off `params`: prepare() in 0.4, compute() in 0.5. A DataInput that keeps the kind as its own attribute reads neither, which is why the class drops it from `params` only when it is there.
    """

    INTERPOLATION = "${event.interpolation}"

    def __init__(self, **kwargs):
        import numpy as _np
        _samples = jnp.asarray(_np.load(${repr(str(event.location))}), dtype=jnp.float32)
        _samples = _samples.reshape(-1) if _samples.ndim == 1 else _samples.reshape(_samples.shape[0], -1)
        _times = ${event.onset} + jnp.arange(_samples.shape[0], dtype=jnp.float32) / ${event.sampling_rate}
        super().__init__(times=_times, data=_samples, interpolation="${event.interpolation}")
        # `amplitude` rides beside the samples as a live config leaf, which is what lets a sweep or a gradient fit write the drive's gain.
        _gain = Bunch(amplitude=${event.amplitude})
        _gain.update(kwargs)
        self.DEFAULT_PARAMS = Bunch(self.DEFAULT_PARAMS, **_gain)
        self.params = Bunch(self.params, **_gain)
        self.DEFAULT_PARAMS.pop("interpolation_type", None)
        self.params.pop("interpolation_type", None)

    def prepare(self, network, dt: float):
        """Lend the interpolation kind to `params` for the base class's prepare(), then take it back.

        tvboptim 0.4's DataInput reads it there to build its interpolator; left in `params`, it would be a string in the jitted solve config.
        """
        self.params.interpolation_type = self.INTERPOLATION
        try:
            input_data, input_state = super().prepare(network, dt)
        finally:
            self.params.pop("interpolation_type")
        input_data.mask = ${event.mask}
        input_data.t_lo = self.params.times[0]
        input_data.t_hi = self.params.times[-1]
        return input_data, input_state

    def compute(self, t, state, input_data, input_state, params):
        # An interpolation holds its endpoint value beyond the sampled span; the stimulus is silent there.
        signal = super().compute(t, state, input_data, input_state, Bunch(params, interpolation_type=self.INTERPOLATION))
        _sounding = (t >= input_data.t_lo) & (t <= input_data.t_hi)
        return jnp.where(_sounding, signal, 0.0) * params.amplitude * input_data.mask
% else:
class ${event.name}Input(AbstractExternalInput):
    """External input: ${event.name}(t).

    ${event.description}

    Equation: ${event.text}
    """

    N_OUTPUT_DIMS = 1
    DEFAULT_PARAMS = Bunch(
        % for pname, default in event.defaults.items():
        ${pname}=${default},
        % endfor
        % if event.drawn_nodes:
        trial=0.0,
        % endif
    )
    % if event.drawn_nodes:

    # Keyed by fold_in(key(SUBSET_SEED), trial) so adding trials never perturbs the existing ones.
    SUBSET_SEED = ${event.drawn_nodes.seed}
    SUBSET_K = ${event.drawn_nodes.count}
    SUBSET_N_TRIALS = ${event.drawn_nodes.n_trials}
    % endif
    % if event.draw:

    # ${event.draw[0]} drawn afresh at every integration step (axis: time), pre-generated once in `prepare`.
    STOCH_N_STEPS = ${input_steps}
    INV_DT = ${input_steps_per_time}
    SCAN_T0 = ${-settle['transient_time']}   # the scan's own start on the measurement clock
    % endif

    def prepare(self, network, dt: float):
        % if event.draw:
        # Pre-generate the iid per-step sequence (indexed by step = round((t - scan_t0)/dt)).
        _u = ${event.draw[1]}
        % endif
        % if event.drawn_nodes:
        # Pre-sample every trial's mask (pure array -> vmap/pmap-safe).
        % if event.drawn_nodes.pool:
        _pool = jnp.asarray(${event.drawn_nodes.pool})
        % else:
        _pool = jnp.arange(network.graph.n_nodes)
        % endif
        def _draw_mask(_k):
            _idx = jax.random.choice(_k, _pool, shape=(self.SUBSET_K,), replace=False)
            return jnp.zeros(network.graph.n_nodes).at[_idx].set(1.0)
        _keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(self.SUBSET_SEED), i))(jnp.arange(self.SUBSET_N_TRIALS))
        _masks = jax.vmap(_draw_mask)(_keys)
        % if event.draw:
        return Bunch(masks=_masks, u=_u), Bunch()
        % else:
        return Bunch(masks=_masks), Bunch()
        % endif
        % elif event.nodes:
        _mask = ${event.mask}
        % if event.draw:
        return Bunch(mask=_mask, u=_u), Bunch()
        % else:
        return Bunch(mask=_mask), Bunch()
        % endif
        % else:
        % if event.draw:
        return Bunch(u=_u), Bunch()
        % else:
        return Bunch(), Bunch()
        % endif
        % endif

    def compute(self, t, state, input_data, input_state, params):
        # Unpack parameters
        % for pname in event.defaults:
        ${pname} = params.${pname}
        % endfor
        % if event.draw:
        # Per-step iid sample: index the pre-generated sequence by step number, counted from the scan start so the settle draws its own samples; rounded, because a step time on a grid that starts off zero lands a hair under its index.
        _step = jnp.int32(jnp.clip(jnp.round((t - self.SCAN_T0) * self.INV_DT), 0, input_data.u.shape[0] - 1))
        ${event.draw[0]} = input_data.u[_step]
        % endif

        # Evaluate event equation
        signal = ${event.signal}

        % if event.drawn_nodes:
        # This trial's pre-sampled random-subset mask (params.trial is a state.external leaf).
        _mask = input_data.masks[jnp.int32(params.trial)]
        return (signal * _mask)[None, :]
        % elif event.nodes:
        # Apply spatial mask (broadcast to [1, n_nodes])
        return (signal * input_data.mask)[None, :]
        % else:
        # Global: broadcast to all nodes
        if jnp.ndim(signal) == 0:
            return jnp.full((1, state.shape[1]), signal)
        return signal[None, :]
        % endif

    def update_state(self, input_data, input_state, new_state):
        return input_state
% endif

% endfor
