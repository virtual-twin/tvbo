# -*- coding: utf-8 -*-
<%doc>The loop of each tuning algorithm, as `tvbo.generate.backends.tvboptim.program.tuning` resolves it, and its mapping over a cohort.</%doc>
<%def name="handed_rows(name, rows)">\
## Writes the newest rows of `_passed_buffer`, as many as the variable *rows* names and whatever the buffer's rank, into the end of the buffer of *name*.
        if _passed_buffer.ndim == 3:
            _${name}_buffer = _${name}_buffer.at[-${rows}:, :, :].set(_passed_buffer[-${rows}:])
        elif _passed_buffer.ndim == 2:
            _${name}_buffer = _${name}_buffer.at[-${rows}:, 0, :].set(_passed_buffer[-${rows}:, :])
        else:
            _${name}_buffer = _${name}_buffer.at[-${rows}:, 0, :].set(_passed_buffer[-${rows}:])
</%def>\
<%!
from tvbo.generate.backends.tvboptim.literals import set_literal
%>\
% if has_algorithms:
from jax.experimental import io_callback
from tvbo.generate.backends.tvboptim.callbacks import WallClock
% if any(algo.clock for algo in tunings):
from tvbo.generate.backends.tvboptim.stages import first_full_window

% endif

% for algo in tunings:
<%
    window, clock, best, sources = algo.window, algo.clock, algo.selection, algo.window.sources if algo.window else []
    # An analysis settles from the state it is given, so it takes the opening the evaluated window ran from, not the one the tuning stopped at.
    evaluated = '_post_state if post_state is not None else state' if sourced_analyses else 'state'
%>
def run_${algo.name}(
    state: Any,
    model_fn: Callable,
    key: jax.random.PRNGKey,
    n_iterations: int,
% for pname in algo.hyperparameters.keys():
    ${pname}: float,
% endfor
% for inp_name in algo.inputs:
    ${inp_name}: jnp.ndarray,
% endfor
    post_model_fn: Callable = None,
    post_state: Any = None,
% if sourced_analyses:
    network: Any = None,  # what the analyses behind the post-tuning observations are evaluated on
% endif
    run_post_tuning: bool = True,  # set False when called as a nested inner loop
% if algo.wall_time_budget is not None:
    evaluate_on_stop: bool = False,  # evaluate the tuned model when the budget stops this call, as a staged caller asks of every stage
% endif
    raw: bool = False,  # vmap-safe: skip pre_tuning sim, the wall clock and AlgorithmResult wrapping, return a Bunch of raw JAX arrays (for jax.vmap over a subject cohort)
% if best:
    selection: dict = None,  # best-iterate carry from the previous stage; None starts fresh
    restore_best: bool = True,  # restore the best iterate into the returned state; a scope-run caller passes False on every stage but the last
% endif
% if window:
% for src_obs in sources:
    ${src_obs}_buffer: jnp.ndarray = None,  # Optional: passed from previous algorithm
% endfor
% endif
% if window and window.largest:
    max_window_size: int = None,  # M: fixed ring size (>= every stage's window_size). Set -> masked ring drives the sliding window with a TRACED window_size so the tuning scan compiles ONCE across stages; None (or a non-maskable reducer) -> contiguous per-stage path.
% endif
% if clock:
    stage_clock: int = None,  # periods this trajectory has run before this call; None starts the clock here
    window_valid: int = None,  # how many of a handed buffer's newest rows hold samples; None counts every row
% endif
    monitors: dict = None,
    verbose: bool = True,
    print_every: int = None,
    save_every: int = None,
% if window:
    resync_every: int = None,  # streaming-reducer float-drift re-sync period (default = window_size; 0 disables)
% endif
) -> Bunch:
    import copy
    import equinox as eqx

    _raw_model_fn = model_fn  # un-jitted; the tuning core takes it as a STATIC arg (stable identity across stages -> jit caches the scan once)
    model_fn = jax.jit(model_fn)  # tvboptim's solve fn is un-jitted by design (its tests jit it); jit once so warmup/tuning calls fuse+cache instead of eager per-step dispatch
    post_model_fn = None if post_model_fn is None else jax.jit(post_model_fn)  # same: the post-tuning evaluation is the longest solve in a fit, and it arrives un-jitted from prepare()

    def _smart_interval(n):
        """Compute smart interval: 1 for 0-10, 10 for 10-100, 100 for 100-1000, etc."""
        if n <= 10:
            return 1
        return 10 ** (len(str(n)) - 2)

    if print_every is None:
        print_every = _smart_interval(n_iterations)
    if save_every is None:
        save_every = _smart_interval(n_iterations)
    state = jax.tree_util.tree_map(lambda _leaf: _leaf, state)  # fresh container; trace-safe (deepcopy of a jax typed key asserts under trace)
    _algo_t0 = time.perf_counter()

    result_history = Bunch(
% for obs in algo.simulated:
        ${obs}=[],
% endfor
% for function in algo.functions:
        ${function.name}=[],
% endfor
% for rule in algo.rules:
        ${rule.target}=[],
% endfor
    )

% for obs in algo.collected:
    _${obs}_samples = []
% endfor

    if raw:
        pre_tuning = None  # raw skips the diagnostic pre-sim; the host-side numpy wrap of a traced trajectory is not vmap-safe
    else:
        # The tracing of the per-period simulation is the algorithm's work, which the window fill reuses, so it runs before the pause.
        model_fn.trace(state)
        with _${algo.name}_clock.paused():  # the diagnostic simulation of the stage's starting point, compiled and run, is no part of the algorithm's time
            pre_tuning = jax.block_until_ready(model_fn(state))

    # Monitors of the observations only a monitor computes (created once, reused in loop)
    if monitors is None:
        monitors = {}
% if window or algo.monitors:
    n_nodes = state.dynamics.${var_names[0]}.shape[0] if hasattr(state.dynamics, '${var_names[0]}') else N_NODES
% endif
% for obs, obs_class in algo.monitors:
    _${obs}_monitor = monitors.get('${obs}') if monitors.get('${obs}') is not None else ${obs_class}()
% endfor
% if algo.monitors:
    # Every window here is one iteration long and brings no settle, so a monitor with memory opens on its cold start once and carries its history from then on, and one that cannot carry it is refused rather than left to open every window empty. Seeded before the scan, because the carry it lives in cannot change shape inside one.
% for _mon_obs in algo.remembering:
    if not all(hasattr(_${_mon_obs}_monitor, _method) for _method in ('open_warmup', 'carry_warmup', 'cold')):
        raise TypeError(
            "observation '${_mon_obs}' reads history from before the window it is handed, and its monitor "
            f"{type(_${_mon_obs}_monitor).__name__} cannot carry it (it needs open_warmup, carry_warmup and cold), so every window "
            "of this loop would open on an empty history, or a reset stage on a warm one. Pass a monitor that carries its warm-up, or declare `warmup` on the observation's class_reference so that the generated one does."
        )
    if _${_mon_obs}_monitor._warmup is None:
        _${_mon_obs}_monitor = _${_mon_obs}_monitor.open_warmup(n_nodes)
% endfor
% endif

% if window:
% if window and window.masked:
    _M = int(max_window_size) if max_window_size is not None else int(window_size)  # physical ring size (== window_size on the contiguous path)
% endif

% if clock:
    # The fill is part of the stage: no period runs ahead of the scan, the ring opens on what was handed in, and the scan counts which of its samples a window may hold.
    _clock0 = 0 if stage_clock is None else int(stage_clock)
    _valid0 = int(window_size)
% for src_obs in sources:
    _${src_obs}_buffer = jnp.zeros((${'_M' if window.masked else 'int(window_size)'}, 1, n_nodes))
    _${src_obs}_held = 0
% if clock['drops_handed_in']:
    if ${src_obs}_buffer is not None and stage_clock is not None:  # samples from before the clock started are kept out with `window_start`
% else:
    if ${src_obs}_buffer is not None:
% endif
        _passed_buffer = ${src_obs}_buffer
        _${src_obs}_held = min(int(_passed_buffer.shape[0]), int(window_size))
        if window_valid is not None:
            _${src_obs}_held = min(_${src_obs}_held, int(window_valid))
    if _${src_obs}_held:
${handed_rows(src_obs, '_%s_held' % src_obs)}\
    _valid0 = min(_valid0, _${src_obs}_held)
% endfor
    _first_full = first_full_window(_clock0, _valid0, int(window_size), ${clock['excluded']})
    if _first_full > int(n_iterations) - 1:
        raise ValueError(f"${algo.name} runs {int(n_iterations)} periods on the stage clock (at period {_clock0} of its trajectory, {_valid0} samples in hand), but its first window of {int(window_size)} samples is complete only in period {_first_full + 1} of the stage; a stage under `window_fill: in_stage` has to be long enough to complete its first window.")
    if verbose:
        logger.info(f"  Stage clock at period {_clock0}: {_valid0} of {int(window_size)} window samples in hand, first full window in period {_first_full + 1} of {int(n_iterations)}")
% else:
% for src_obs in sources:
    # Warmup fill as an inner lax.scan (functional; vmap-safe; == the host for-loop).
    def _warmup_step_${src_obs}(_wc, _):
        state, key, _buf, _mon = _wc
        key, subkey = jax.random.split(key)
        _wr = model_fn(state)
        state = eqx.tree_at(lambda s: s.initial_state.dynamics, state, _wr.data[-1][:${len(state_names)}])
        state = _carry_delay_history(state, _wr)  # the next TR's delay lines continue from this one's
        if getattr(state, 'noise', None) is not None and getattr(state.noise, 'key', None) is not None:
            state = eqx.tree_at(lambda s: s.noise.key, state, subkey)
        elif hasattr(state, '_internal') and getattr(state._internal, 'noise_samples', None) is not None:
            state = eqx.tree_at(lambda s: s._internal.noise_samples, state,
                                jax.random.normal(key=subkey, shape=state._internal.noise_samples.shape))
        _wd = _mon(_wr)
        _wd = _wd.data if hasattr(_wd, 'data') else _wd
        _buf = jnp.roll(_buf, -1, axis=0)
        if _wd.ndim == 2:
            _buf = _buf.at[-1, 0, :].set(_wd[0, :])
        elif _wd.ndim == 3:
            _buf = _buf.at[-1, :, :].set(_wd[0, :, :])
        else:
            _buf = _buf.at[-1, 0, :].set(_wd)
% if src_obs in algo.remembering:
        _mon = _mon.carry_warmup(_wr)
% endif
        return (state, key, _buf, _mon), None

    def _run_warmup_${src_obs}(state, key, _buf, _mon, _nsteps):
        if _nsteps <= 0:
            return state, key, _buf, _mon
        (state, key, _buf, _mon), _ = jax.lax.scan(
            _warmup_step_${src_obs}, (state, key, _buf, _mon), None, length=_nsteps)
        return state, key, _buf, _mon

% if window and window.masked:
    # The last window_size slots hold what the contiguous path holds, so the trajectory is identical; leading slots sit outside the window and stay zero.
    _${src_obs}_buffer = jnp.zeros((_M, 1, n_nodes))
    if ${src_obs}_buffer is not None:
        _passed_buffer = ${src_obs}_buffer
        _passed_len = _passed_buffer.shape[0]
        _take = min(int(_passed_len), int(window_size))
${handed_rows(src_obs, '_take')}\
        _remaining = int(window_size) - _take
        if verbose:
            logger.info(f"  Carried last {_take} ${src_obs} samples into ring (M={_M}); warmup remaining {_remaining}...")
        state, key, _${src_obs}_buffer, _${src_obs}_monitor = _run_warmup_${src_obs}(
            state, key, _${src_obs}_buffer, _${src_obs}_monitor, _remaining)
    else:
        if verbose:
            logger.info(f"  Warmup: filling last {int(window_size)} of ${src_obs} ring (M={_M})...")
        state, key, _${src_obs}_buffer, _${src_obs}_monitor = _run_warmup_${src_obs}(
            state, key, _${src_obs}_buffer, _${src_obs}_monitor, int(window_size))
% else:
    if ${src_obs}_buffer is not None:
        _passed_buffer = ${src_obs}_buffer
        _passed_len = _passed_buffer.shape[0]

        if _passed_len >= int(window_size):
            if _passed_buffer.ndim == 2:
                _${src_obs}_buffer = _passed_buffer[-int(window_size):].reshape((int(window_size), 1, n_nodes))
            elif _passed_buffer.ndim == 3:
                _${src_obs}_buffer = _passed_buffer[-int(window_size):]
            else:
                _${src_obs}_buffer = _passed_buffer[-int(window_size):].reshape((int(window_size), 1, n_nodes))
            _buffer_idx = int(window_size)
            if verbose:
                logger.info(f"  Using passed ${src_obs} buffer ({_passed_len} samples, using last {int(window_size)})")
        else:
            _${src_obs}_buffer = jnp.zeros((int(window_size), 1, n_nodes))
            if _passed_buffer.ndim == 2:
                for _pi in range(_passed_len):
                    _${src_obs}_buffer = _${src_obs}_buffer.at[int(window_size) - _passed_len + _pi, 0, :].set(_passed_buffer[_pi, :])
            elif _passed_buffer.ndim == 3:
                _${src_obs}_buffer = _${src_obs}_buffer.at[-_passed_len:, :, :].set(_passed_buffer)
            else:
                for _pi in range(_passed_len):
                    _${src_obs}_buffer = _${src_obs}_buffer.at[int(window_size) - _passed_len + _pi, 0, :].set(_passed_buffer[_pi])
            _buffer_idx = _passed_len
            if verbose:
                logger.info(f"  Passed ${src_obs} buffer too small ({_passed_len} < {int(window_size)}), running warmup for remaining {int(window_size) - _passed_len} samples...")
            state, key, _${src_obs}_buffer, _${src_obs}_monitor = _run_warmup_${src_obs}(
                state, key, _${src_obs}_buffer, _${src_obs}_monitor, int(window_size) - _passed_len)
            _buffer_idx = int(window_size)
            if verbose:
                logger.info(f"  Warmup complete. Buffer filled with {_buffer_idx} samples.")
    else:
        # No buffer passed - run warmup phase
        _${src_obs}_buffer = jnp.zeros((int(window_size), 1, n_nodes))
        _buffer_idx = 0

        if verbose:
            logger.info(f"  Warmup: filling ${src_obs} buffer with {int(window_size)} samples...")

        state, key, _${src_obs}_buffer, _${src_obs}_monitor = _run_warmup_${src_obs}(
            state, key, _${src_obs}_buffer, _${src_obs}_monitor, int(window_size))
        _buffer_idx = int(window_size)
        if verbose:
            logger.info(f"  Warmup complete. Buffer filled with {_buffer_idx} samples.")
% endif
% endfor
% endif
% endif

    # Routed through the module-level jitted core, so a multi-stage schedule reuses one compiled scan.
    _rec_positions = [_ri for _ri in range(n_iterations) if (_ri + 1) % save_every == 0 or _ri == 0]
    _rec_idx = jnp.asarray(_rec_positions)  # record positions for the post-scan result_history rebuild
% if window and window.reducers:
    _resync_period = jnp.asarray(int(window_size) if resync_every is None else int(resync_every), jnp.int32)
% endif
% if window and window.masked:
    _ws0 = jnp.asarray(int(window_size), jnp.int32)
    _use_ring = max_window_size is not None
% endif
% if best:
% if best.per_stage:
    # Every stage ranks its own iterations: the comparison restarts here, the earlier stages' records ride along, and the offset keeps the recorded index global.
    _sel_stages = [] if selection is None else list(selection['stages'])
    _sel_offset0 = jnp.asarray(0) if selection is None else selection['offset']
    selection = None
% endif
    if selection is None:
        # Seeded from the entry state so the carry has its shapes; iteration -1 means nothing eligible has been seen yet.
        selection = {
            'value': jnp.asarray(${best.worst}, dtype=jnp.result_type(float)),
            'iteration': jnp.asarray(-1),
            'offset': ${'_sel_offset0' if best.per_stage else 'jnp.asarray(0)'},
            'ic': state.initial_state,
% for _tn, _path in best.targets:
            'p__${_tn}': state.${_path},
% endfor
        }
% endif
    def _canon(_x):
        # Stripping weak_type lets a fresh first stage and the scan's own outputs share one jit specialization.
        _a = _x if hasattr(_x, "dtype") else jnp.asarray(_x)
        if jax.dtypes.issubdtype(_a.dtype, jax.dtypes.prng_key):
            return _a
        return jax.lax.convert_element_type(_a, _a.dtype)
    _canon_tree = lambda _t: jax.tree_util.tree_map(_canon, _t)
    _ls_final, _ys_all = _${algo.name}_tuning_core(
        _canon_tree(state),
        _canon_tree(key),
% for src_obs in sources:
        _canon_tree(_${src_obs}_buffer),
% endfor
% for obs, obs_class in algo.monitors:
        _canon_tree(_${obs}_monitor),
% endfor
% for pname in algo.hyperparameters.keys():
% if pname != 'window_size':
        _canon_tree(${pname}),
% endif
% endfor
% for inp_name in algo.inputs:
        _canon_tree(${inp_name}),
% endfor
% if window and window.reducers:
        _canon_tree(_resync_period),
% endif
% if window and window.masked:
        _canon_tree(_ws0),
% endif
% if clock:
        _canon_tree(jnp.asarray(_clock0, jnp.int32)),
        _canon_tree(jnp.asarray(_valid0, jnp.int32)),
% endif
% if best:
        _canon_tree(selection),
% endif
        model_fn=_raw_model_fn,
        n_iterations=n_iterations,
        print_every=print_every,
        save_every=save_every,
        timed=not raw,
        verbose=verbose,
% if window and window.masked:
        use_ring=_use_ring,
% endif
    )
    state = _ls_final['state']
% if algo.wall_time_budget is not None:
    _halted_at = int(_ls_final['_halted_at'])
    _stopped_at = _halted_at if _halted_at >= 0 else None  # the recorded iteration the budget halted the loop at
% endif
% if best:
    _selection = dict(_ls_final['sel'])
    _selection['offset'] = _selection['offset'] + n_iterations  # the next stage's iterations count on from here
% if best.per_stage:
    _sel_stages.append((_selection['iteration'], _selection['value']))
    _selection['stages'] = tuple(_sel_stages)
    _selected_iteration = jnp.stack([_it for _it, _v in _sel_stages])
    _selected_value = jnp.stack([_v for _it, _v in _sel_stages])
% else:
    _selected_iteration = _selection['iteration']
    _selected_value = _selection['value']
% endif
    if restore_best${' or _stopped_at is not None' if algo.wall_time_budget is not None else ''}:
        # The best iterate replaces the final one${', after the last stage or the stage the budget stopped' if algo.wall_time_budget is not None else ''}; -1 (no eligible iteration) keeps the final iterate.
        _sel_hit = _selection['iteration'] >= 0
% for _tn, _path in best.targets:
        state = eqx.tree_at(lambda s: s.${_path}, state, jnp.where(_sel_hit, _selection['p__${_tn}'], state.${_path}))
% endfor
        state = eqx.tree_at(lambda s: s.initial_state, state,
                            jax.tree_util.tree_map(lambda _b, _f: jnp.where(_sel_hit, _b, _f), _selection['ic'], state.initial_state))
        if verbose:
            logger.info(f"  ${algo.name}: restored iteration {int(_selection['iteration'])} (${best.criterion}={float(_selection['value']):.6g}) as the tuned state" if int(_selection['iteration']) >= 0 else "  ${algo.name}: no iteration was eligible for selection, kept the final iterate")
% endif
    # Tuning ends here; the scan dispatches asynchronously, so its output must land before the split from the full-duration eval below is honest.
    if verbose:
        jax.block_until_ready(state)
    _tune_t1 = time.perf_counter()
% for src_obs in sources:
% if window and window.masked:
    # Return the M-ring's last window_size rows, so a next-stage call carries what the contiguous path does.
    _${src_obs}_buffer = _ls_final['${src_obs}__buf'][-int(window_size):] if max_window_size is not None else _ls_final['${src_obs}__buf']
% else:
    _${src_obs}_buffer = _ls_final['${src_obs}__buf']
% endif
% endfor
% for obs, obs_class in algo.monitors:
    _${obs}_monitor = _ls_final['${obs}__mon']
% endfor
    # Rebuild result_history: scalars subsampled at record positions; param snapshots from the carried buffers.
    result_history = Bunch(
% for _k, obs in enumerate(algo.simulated):
        ${obs}=_ys_all[${_k}][_rec_idx],
% endfor
% for _k, function in enumerate(algo.functions, start=len(algo.simulated)):
        ${function.name}=_ys_all[${_k}][_rec_idx],
% endfor
% for rule in algo.rules:
        ${rule.target}=_ls_final['${rule.target}__rec'],
% endfor
    )
% if algo.save_every is not None:
    _iterations = np.asarray(_rec_positions)  # the iteration each record was taken at, counted within this call
% endif
    if not raw:
        result_history['wall_time'] = _ys_all[-1][_rec_idx]
% if algo.wall_time_budget is not None:
    # The budget halts the loop at a recorded iteration; the history and the collected samples end with it.
    if _stopped_at is not None:
        _n_kept = sum(_p <= _stopped_at for _p in _rec_positions)
        result_history = Bunch({_k: _v[:_n_kept] for _k, _v in result_history.items()})
% if algo.save_every is not None:
        _iterations = _iterations[:_n_kept]
% endif
        if verbose:
            logger.info(f"  ${algo.name}: wall-time budget of ${algo.wall_time_budget} s used up at iteration {_stopped_at}")
% endif

    # The evaluation is the experiment at the tuned values: post_state opens at the experiment's own opening and post_model_fn runs any declared settle under them, where the loop's last mid-trajectory state lands a different attractor in a multistable model.
    if run_post_tuning${' or (evaluate_on_stop and _stopped_at is not None)' if algo.wall_time_budget is not None else ''}:
% if stream_plan['names']:
        # ${', '.join(stream_plan['names'])} fold into the integrator carry, so ${', '.join(stream_plan['deliverables'])} come from the streamed value alone and no fit-scale trajectory is materialised.
        if post_model_fn is not None and post_state is not None:
            import copy
            _post_state = copy.deepcopy(post_state)
            _post_state.dynamics = state.dynamics
            _post_state.coupling = state.coupling
            _streamed = post_model_fn(_post_state)
            _stream_vals = {_n: _v for _n, _v in zip(
                ${repr(stream_plan['names'])}, _streamed if isinstance(_streamed, (tuple, list)) else (_streamed,))}
            post_tuning = None
            post_tuning_observations = compute_all_observations(
                None, ${'_post_state, network=network' if sourced_analyses else 'state'},
                only=${set_literal(list(stream_plan['names']) + list(stream_plan['deliverables']))}, precomputed=_stream_vals,
% if algo.inputs:
                network_obs={${', '.join("'%s': %s" % (n, n) for n in algo.inputs)}},
% endif
            )
        else:
            post_tuning = None
            post_tuning_observations = None
% else:
        if post_model_fn is not None and post_state is not None:
            import copy
            _post_state = copy.deepcopy(post_state)
            _post_state.dynamics = state.dynamics
            _post_state.coupling = state.coupling
% if has_transient:
            post_tuning, _post_settle = post_model_fn(_post_state)   # the window and the settle behind it, which a kernel observation warms on as in a bare run
        else:
            post_tuning, _post_settle = model_fn(state), None
% else:
            post_tuning = post_model_fn(_post_state)
        else:
            post_tuning = model_fn(state)
% endif

% if algo.inputs:
        # Scores against this call's `${', '.join(algo.inputs)}`, since the module-level default would score a per-subject run against the wrong target.
        post_tuning_observations = compute_all_observations(
            post_tuning, ${evaluated},
            network_obs={${', '.join("'%s': %s" % (n, n) for n in algo.inputs)}}${', settle=_post_settle' if has_transient else ''}${hands_network})
% else:
        post_tuning_observations = compute_all_observations(post_tuning, ${evaluated}${', settle=_post_settle' if has_transient else ''}${hands_network})
% endif
% endif
    else:
        post_tuning = None
        post_tuning_observations = None

    # result_history is already stacked arrays (scan ys + carried buffers); no list->array rebuild here keeps run_${algo.name} vmap-traceable for subject-batching.

    # Convert collected observation samples to arrays (for passing to next algorithm)
% for _k, obs in enumerate(algo.collected, start=len(algo.simulated) + len(algo.functions)):
    # Collectible samples were emitted as scan ys (index after obs-means + functions).
    _${obs}_buffer_out = _ys_all[${_k}]${'' if algo.wall_time_budget is None else '[:_stopped_at + 1] if _stopped_at is not None else _ys_all[%d]' % _k}
% endfor

    # Collect monitors for passing to next algorithm (hemodynamic continuity)
    _monitors_out = {}
% for obs, obs_class in algo.monitors:
    _monitors_out['${obs}'] = _${obs}_monitor
% endfor

    if verbose:
        logger.info(f"${algo.name} complete! (tuning {_tune_t1 - _algo_t0:.1f}s, {n_iterations} iters; post-tuning eval {time.perf_counter() - _tune_t1:.1f}s)")

    if raw:
        # vmap-safe cohort return: pure jnp arrays only; no AlgorithmResult/DataArray wrapping (host-side numpy conversion breaks under jax.vmap). Wrap per-subject host-side after the vmap.
        return Bunch(
            state=state,
            history=result_history,
            post_tuning_observations=post_tuning_observations,
            monitors=_monitors_out,
% for _name, _value in algo.returned.items():
            ${_name}=${_value},
% endfor
        )

    # An update rule with no restoring force can drive estimates non-finite, and returning them would write a NaN result as a "successful" run.
% if algo.rules:
    _nonfinite_estimates = [
        _nm for _nm, _arr in (
% for rule in algo.rules:
            ('${rule.target}', ${rule.held}),
% endfor
        )
        if not bool(jnp.all(jnp.isfinite(jnp.asarray(_arr))))
    ]
    if _nonfinite_estimates:
        raise RuntimeError(
            "${algo.name} tuning diverged: non-finite estimate(s) "
            f"{_nonfinite_estimates}. The update rule has no restoring force, so "
            "online every-TR updates over a long/hot schedule let parameters run "
            "away — reduce eta or n_iterations (or batch weight updates). Failing "
            "loud so a NaN fit is not recorded as a successful result."
        )
% endif

    # Build hyperparameters Bunch for AlgorithmResult
    _hyperparams = Bunch(
% for pname, pval in algo.hyperparameters.items():
        ${pname}=${pval},
% endfor
    )

% if window:
    # Each windowed observation over the window the last iteration read: whole, where the history keeps one mean per record.
    _last_window = Bunch(
% for name, read in window.reads.items():
        ${name}=${read.call}(_${read.source}_buffer${read.settings}),
% endfor
    )
% endif
    return AlgorithmResult(
        name='${algo.name}',
        state=state,
        history=result_history,
        pre_tuning=pre_tuning,
        post_tuning=post_tuning,
        post_tuning_observations=post_tuning_observations,
        n_iterations=n_iterations,
        hyperparameters=_hyperparams,
        state_names=${recorded_variable_names},
        # Additional fields for algorithm chaining
        monitors=_monitors_out,
% if algo.save_every is not None:
        iterations=_iterations,
% endif
% if window:
        last_window=_last_window,
% endif
% for _name, _value in algo.returned.items():
        ${_name}=${_value},
% endfor
    )


_${algo.name}_clock = WallClock()  # started by the run before the algorithm's first stage


def _${algo.name}_tuning_core_impl(
    state,
    key,
% for src_obs in sources:
    _${src_obs}_buffer,
% endfor
% for obs, obs_class in algo.monitors:
    _${obs}_monitor,
% endfor
% for pname in algo.hyperparameters.keys():
% if pname != 'window_size':
    ${pname},
% endif
% endfor
% for inp_name in algo.inputs:
    ${inp_name},
% endfor
% if window and window.reducers:
    _resync_period,
% endif
% if window and window.masked:
    ws0,
% endif
% if clock:
    clock0,
    valid0,
% endif
% if best:
    _sel_in,
% endif
    model_fn,
    n_iterations,
    print_every,
    save_every,
    timed,
    verbose,
% if window and window.masked:
    use_ring,
% endif
):
    """Compile-once tuning core: the tuning `lax.scan` under a STABLE module-level
    `jax.jit` so a multi-stage schedule (varying eta / window / resync) reuses ONE
    compiled scan across stages instead of recompiling per stage. Per-stage-varying
    scalars enter TRACED (eta, resync period, ring window ws0); model_fn is a STATIC
    arg with stable identity so the jit cache keys the same across stages."""
    import equinox as eqx
    # Update rule functions
% for rule in algo.rules:
    def ${rule.name}(${rule.target}, ${', '.join(rule.parameters[:-1] + ['eta_scale=1.0'] if rule.warms_up else rule.parameters)}):
% if rule.warms_up:
        ${rule.rate} = ${rule.rate} * eta_scale
% endif
        updated = ${rule.code}
        return ${'updated' if rule.bounds is None else f'jnp.clip(updated, {rule.bounds[0]}, {rule.bounds[1]})'}
% endfor
% if window and window.reducers:
    # The scaffolding is backend-shaped and the accumulator math is the resolved spec: resync rebuilds from the window, add and evict fold one sample, emit reads out.
    from types import SimpleNamespace as _StreamReducer
    def _make_windowed_reducer(s_var=0, skip_t=0):
        def _samp(x):
            return x if x.ndim == 1 else x[s_var, :]
        def add(acc, x_new):
            ${window.fold['held']} = acc
            v = _samp(x_new)
% for _lhs, _rhs in window.fold['add']:
            ${_lhs} = ${_rhs}
% endfor
            return (${window.fold['held']})
        def evict(acc, x_old):
            ${window.fold['held']} = acc
            v = _samp(x_old)
% for _lhs, _rhs in window.fold['evict']:
            ${_lhs} = ${_rhs}
% endfor
            return (${window.fold['held']})
        def emit(acc):
            ${window.fold['held']} = acc
            return ${window.fold['emit']}
        def resync(buffer):
            b = buffer[skip_t:]
            x = b[:, s_var, :] if b.ndim == 3 else b
% for _lhs, _rhs in window.fold['resync']:
            ${_lhs} = ${_rhs}
% endfor
            return (${window.fold['held']})
% if window and window.masked:
        def resync_masked(buffer, ws):
            # Equals resync(buffer[-ws:]) with `ws` traced, so the scan compiles once across stage window sizes.
            _MM = buffer.shape[0]
            x = buffer[:, s_var, :] if buffer.ndim == 3 else buffer
            L = jnp.asarray(ws, jnp.int32) - skip_t
            m = (jnp.arange(_MM) >= (_MM - L)).astype(x.dtype).reshape((_MM, 1))
% for _lhs, _rhs in window.fold['resync_masked']:
            ${_lhs} = ${_rhs}
% endfor
            return (${window.fold['held']})
        return _StreamReducer(add=add, evict=evict, emit=emit, resync=resync, resync_masked=resync_masked)
% else:
        return _StreamReducer(add=add, evict=evict, emit=emit, resync=resync)
% endif
% endif
% for dobs_name, reducer in (window.reducers if window else {}).items():
    # Built exactly from the ring buffer and re-synced every _${dobs_name}_resync_every steps to reset float drift.
    _${dobs_name}_reducer = _make_windowed_reducer(s_var=${reducer.s_var}, skip_t=${reducer.skip_t})
    _${dobs_name}_resync_every = _resync_period  # traced period -> tuning scan compiles once across stage window sizes
% if window and window.masked:
    _${dobs_name}_acc = (
        _${dobs_name}_reducer.resync_masked(_${reducer.source}_buffer, ws0)
        if use_ring
        else _${dobs_name}_reducer.resync(_${reducer.source}_buffer))
% else:
    _${dobs_name}_acc = _${dobs_name}_reducer.resync(_${reducer.source}_buffer)
% endif
% endfor

    if verbose:
        logger.info(f"Running ${algo.name} algorithm for {n_iterations} iterations...")

    # Functional lax.scan tuning loop, byte-identical to the host for-loop (mutations -> eqx.tree_at; record positions == host `(i+1)%save_every==0 or i==0`).
    _rec_positions = [_ri for _ri in range(n_iterations) if (_ri + 1) % save_every == 0 or _ri == 0]
    _rec_idx = jnp.asarray(_rec_positions)
    _n_records = len(_rec_positions)
    _wall_dtype = jnp.result_type(float)
    _no_wall = jnp.asarray(jnp.nan, _wall_dtype)
% for rule in algo.rules:
    _rec_${rule.target}_buf0 = jnp.zeros((_n_records,) + tuple(jnp.shape(${rule.held})), dtype=jnp.asarray(${rule.held}).dtype)
% endfor

    def _tuning_step(_ls, _i):
        state = _ls['state']
        key = _ls['key']
% for src_obs in sources:
        _${src_obs}_buffer = _ls['${src_obs}__buf']
% endfor
% for dobs_name in (window.reducers if window else ()):
        _${dobs_name}_acc = _ls['${dobs_name}__acc']
% endfor
% for obs, obs_class in algo.monitors:
        _${obs}_monitor = _ls['${obs}__mon']
% endfor
% for rule in algo.rules:
        _rec_${rule.target}_buf = _ls['${rule.target}__rec']
% endfor
        _wptr = _ls['wptr']
% if clock:
        _clock = _ls['clock']  # periods this trajectory ran before this one
        _nvalid = _ls['nvalid']  # how many of the ring's newest samples a window may hold
% endif
% for _tobs, _ in algo.averaged:
        _${_tobs}_ring = _ls['${_tobs}__ring']
        _${_tobs}_nfill = _ls['${_tobs}__nfill']
% endfor
% if window and window.masked:
        _ws = _ls['ws']  # traced window length (masked ring); unused on the contiguous (use_ring=False) path
% endif
% if best:
        _sel = _ls['sel']
% endif
        key, subkey = jax.random.split(key)
        result = model_fn(state)
        state = eqx.tree_at(lambda s: s.initial_state.dynamics, state, result.data[-1][:${len(state_names)}])
        state = _carry_delay_history(state, result)  # the next TR's delay lines continue from this one's
        if getattr(state, 'noise', None) is not None and getattr(state.noise, 'key', None) is not None:
            state = eqx.tree_at(lambda s: s.noise.key, state, subkey)
        elif hasattr(state, '_internal') and getattr(state._internal, 'noise_samples', None) is not None:
            state = eqx.tree_at(lambda s: s._internal.noise_samples, state,
                                jax.random.normal(key=subkey, shape=state._internal.noise_samples.shape))

% if window:
% for src_obs in sources:
        _${src_obs}_sample = _${src_obs}_monitor(result)
        _${src_obs}_sample_data = _${src_obs}_sample.data if hasattr(_${src_obs}_sample, 'data') else _${src_obs}_sample
% for dobs_name, reducer in ((n, r) for n, r in window.reducers.items() if r.source == src_obs):
        # Read pre-roll, as the sample falls out when the window slides.
% if window and window.masked:
        if use_ring:
            _${dobs_name}_evict = _${src_obs}_buffer[_${src_obs}_buffer.shape[0] - (_ws - ${reducer.skip_t}), ${reducer.s_var}, :]
        else:
            _${dobs_name}_evict = _${src_obs}_buffer[${reducer.skip_t}, ${reducer.s_var}, :]
% else:
        _${dobs_name}_evict = _${src_obs}_buffer[${reducer.skip_t}, ${reducer.s_var}, :]
% endif
% endfor
        _${src_obs}_buffer = jnp.roll(_${src_obs}_buffer, -1, axis=0)
        if _${src_obs}_sample_data.ndim == 2:
            _${src_obs}_buffer = _${src_obs}_buffer.at[-1, 0, :].set(_${src_obs}_sample_data[0, :])
        elif _${src_obs}_sample_data.ndim == 3:
            _${src_obs}_buffer = _${src_obs}_buffer.at[-1, :, :].set(_${src_obs}_sample_data[0, :, :])
        else:
            _${src_obs}_buffer = _${src_obs}_buffer.at[-1, 0, :].set(_${src_obs}_sample_data)
% for dobs_name, reducer in ((n, r) for n, r in window.reducers.items() if r.source == src_obs):
        # Drop the leaving sample and fold in the arriving one, leaving the accumulator holding exactly the window.
        _${dobs_name}_acc = _${dobs_name}_reducer.evict(_${dobs_name}_acc, _${dobs_name}_evict)
        _${dobs_name}_acc = _${dobs_name}_reducer.add(_${dobs_name}_acc, _${src_obs}_buffer[-1, ${reducer.s_var}, :])
% endfor
% if src_obs in algo.remembering:
        _${src_obs}_monitor = _${src_obs}_monitor.carry_warmup(result)
% endif
% endfor
% if clock:
        _win_len = ${('(_ws if use_ring else _%s_buffer.shape[0])' if window.masked else '_%s_buffer.shape[0]') % sources[0]}
        _was_full = _nvalid >= _win_len
% if clock['excluded']:
        # A sample whose period ends before `window_start` enters no window and breaks the run of samples that may; the window is full once its newest `window_size` samples all count.
        _nvalid = jnp.where(_clock >= ${clock['excluded']}, jnp.minimum(_nvalid + 1, _win_len), 0)
% else:
        # Without `window_start` every sample counts, so the window is full once the samples handed in and the ones taken since make up `window_size`.
        _nvalid = jnp.minimum(_nvalid + 1, _win_len)
% endif
        _win_full = _nvalid >= _win_len
% endif
% for dobs_name, reducer in (window.reducers if window else {}).items():
        # Periodic exact re-sync (float-drift reset; add/evict not exactly reversible); resync_every<=0 disables it.${' The period that completes the first window on the stage clock re-syncs too.' if clock else ''}
        _${dobs_name}_acc = jax.lax.cond(
            (_${dobs_name}_resync_every > 0) & ((_i + 1) % jnp.maximum(_${dobs_name}_resync_every, 1) == 0)${' | (_win_full & ~_was_full)' if clock else ''},
% if window and window.masked:
            (lambda _a: _${dobs_name}_reducer.resync_masked(_${reducer.source}_buffer, _ws))
            if use_ring
            else (lambda _a: _${dobs_name}_reducer.resync(_${reducer.source}_buffer)),
% else:
            lambda _a: _${dobs_name}_reducer.resync(_${reducer.source}_buffer),
% endif
            lambda _a: _a, _${dobs_name}_acc)
% endfor

% endif
% for measure in algo.measures:
<% obs = measure.name %>\
% if measure.how == 'reduced':
        # What the call on the whole buffer returns, up to rounding, at O(N^2) a step in place of O(window*N^2).
        ${obs} = _${obs}_reducer.emit(_${obs}_acc)
% elif measure.how == 'windowed':
<% read = window.reads[obs] %>\
        ${obs} = ${read.call}(_${read.source}_buffer${read.settings})
% elif measure.how == 'mean' and measure.periods:
        _${obs}_ring = jnp.roll(_${obs}_ring, -1, axis=0).at[-1].set(jnp.mean(result.data[:, ${measure.column}], axis=0))
        _${obs}_nfill = jnp.minimum(_${obs}_nfill + 1, ${measure.periods})
        ${obs} = jnp.sum(_${obs}_ring, axis=0) / _${obs}_nfill  # over the last ${measure.periods} periods, or all of them while fewer have run
% elif measure.how == 'mean':
        ${obs} = jnp.mean(result.data[${measure.start}:, ${measure.column}], axis=0)  # over the declared window, per node
% elif measure.how == 'sample':
        ${obs} = jnp.squeeze(_${obs}_sample_data)
% else:
        _${obs}_result = _${obs}_monitor(result)
        ${obs} = _${obs}_result.data if hasattr(_${obs}_result, 'data') else _${obs}_result
        ${obs} = jnp.squeeze(${obs})  # Remove extra dimensions for scalar/vector operations
        # The raw sample of every step goes out with the scan, for the next algorithm.
        if hasattr(_${obs}_result, 'ys') and _${obs}_result.ys.ndim >= 3:
            _${obs}_collect = _${obs}_result.ys[0, 0, :]
        else:
            _${obs}_collect = ${obs}
% if obs in algo.remembering:
        _${obs}_monitor = _${obs}_monitor.carry_warmup(result)
% endif
% endif
% endfor

% if algo.warms_up:
        eta_scale = (_i + 1) / n_iterations
% endif

        # Sparse recording: param snapshots -> carried buffers (lax.cond @ _do_rec); obs/function scalars -> scan ys, subsampled after. Byte-identical to the host `.append`.
% for function in algo.functions:
        _${function.name}_val = ${function.call}
% if function.waits:
        _${function.name}_val = jnp.where(_win_full, _${function.name}_val, jnp.nan)  # computed from the window, so not a number before the first full one
% endif
% endfor
        _do_rec = ((_i + 1) % save_every == 0) | (_i == 0)
        def _rec_write(_carry_rec):
            _bufs, _p = _carry_rec
            _bufs = (
% for _ri2, rule in enumerate(algo.rules):
                jax.lax.dynamic_update_index_in_dim(_bufs[${_ri2}], ${rule.held}, _p, 0),
% endfor
            )
            return _bufs, _p + 1
        (
% for rule in algo.rules:
            _rec_${rule.target}_buf,
% endfor
        ), _wptr = jax.lax.cond(
            _do_rec, _rec_write, lambda _c: _c,
            ((
% for rule in algo.rules:
                _rec_${rule.target}_buf,
% endfor
            ), _wptr))
% if best:

        # Best-iterate selection: ${best.criterion} was measured on the parameters in effect this iteration, so they and the settled state are its snapshot; the offset makes the index global across stages.
        _sel_gi = _sel['offset'] + _i
        _sel_crit = ${best.value}
        _sel_better = (${best.eligible} >= ${best.first}) & (_sel_crit ${best.compare} _sel['value'])${' & _win_full' if best.waits else ''}
        _sel = {
            'value': jnp.where(_sel_better, _sel_crit, _sel['value']).astype(_sel['value'].dtype),
            'iteration': jnp.where(_sel_better, _sel_gi, _sel['iteration']).astype(_sel['iteration'].dtype),
            'offset': _sel['offset'],
            'ic': jax.tree_util.tree_map(lambda _n, _o: jnp.where(_sel_better, _n, _o), state.initial_state, _sel['ic']),
% for _tn, _path in best.targets:
            'p__${_tn}': jnp.where(_sel_better, state.${_path}, _sel['p__${_tn}']),
% endfor
        }
% endif

        # NOW compute and apply update rules (after recording)
% if 'update_every' in algo.hyperparameters:
        # Batched-update cadence (cf. EIBalance.update_every); ue==1 -> always-True predicate -> byte-identical online path.
        _apply_update = ((_i + 1) % jnp.maximum(jnp.asarray(update_every, jnp.int32), 1)) == 0
% endif
% for rule in algo.rules:
        new_${rule.target} = ${rule.name}(
            ${rule.held},
% for argument in rule.arguments:
            ${argument},
% endfor
        )
% if rule.gate:
        new_${rule.target} = jnp.where(${rule.gate}, new_${rule.target}, ${rule.held})
% endif
        state = eqx.tree_at(lambda s: s${rule.held.removeprefix('state')}, state, new_${rule.target})
% endfor

        # ── Progress logging: scan-safe host callback, fires only at print_every ──
% if algo.progress:
        if verbose:  # trace-time gate: batched/vmap runs (verbose=False) emit no host callback
            def _log_cb(_ii, *_vals):
                if logger.isEnabledFor(logging.INFO):
                    _pn = ${list(algo.progress)}
                    logger.info("  %d/%d: %s" % (int(_ii) + 1, n_iterations,
                        ", ".join("%s=%.4f" % (_pn[_z], float(_vals[_z])) for _z in range(len(_pn)))))
            def _do_log():
                jax.debug.callback(_log_cb, _i, ${', '.join(algo.progress.values())})
                return 0
            jax.lax.cond((_i + 1) % print_every == 0, _do_log, lambda: 0)
% endif
        # Per-step recorded values: obs-mean/function scalars (subsampled after) + collectible raw samples (kept in full for chaining); the per-step ys add the wall time.
        _recorded = (
% for obs in algo.simulated:
            ${algo.progress[obs]},
% endfor
% for function in algo.functions:
            _${function.name}_val,
% endfor
% for cobs in algo.collected:
            _${cobs}_collect,
% endfor
        )
        # The seconds since the algorithm began, read on the host at a recorded iteration once the iteration's simulation, every update target and every recorded value have been computed: the callback takes the sum of all of them, which depends on every element and is defined on an empty array. A loop its caller batches (`timed` false, a trace-time gate) reads none, as vmap refuses an ordered host callback inside a cond.
        _computed = [result.data, ${''.join('%s, ' % _t for _t in algo.held.values())}*_recorded]
        _wall = jax.lax.cond(
            _do_rec,
            lambda: io_callback(lambda _after: np.asarray(_${algo.name}_clock.elapsed(), _wall_dtype), jax.ShapeDtypeStruct((), _wall_dtype), sum(jnp.sum(_x) for _x in jax.tree_util.tree_leaves(_computed)), ordered=True),
            lambda: _no_wall) if timed else _no_wall
        _ys = (*_recorded, _wall)
        _ls_out = {
            'state': state, 'key': key,
% for _key, _held in algo.carried.items():
            '${_key}': ${_held},
% endfor
% for rule in algo.rules:
            '${rule.target}__rec': _rec_${rule.target}_buf,
% endfor
            'wptr': _wptr,
% if clock:
            'clock': _clock + 1, 'nvalid': _nvalid,
% endif
% for _tobs, _ in algo.averaged:
            '${_tobs}__ring': _${_tobs}_ring,
            '${_tobs}__nfill': _${_tobs}_nfill,
% endfor
% if window and window.masked:
            'ws': _ws,
% endif
% if best:
            'sel': _sel,
% endif
% if algo.wall_time_budget is not None:
            '_halted_at': jnp.where(_do_rec & (_wall >= ${algo.wall_time_budget}), _i, -1),
% endif
        }
        return _ls_out, _ys

% if algo.averaged:
    _tail_ring_row = jax.eval_shape(lambda _s: jnp.mean(model_fn(_s).data[:, 0], axis=0), state)  # one period's per-node mean, the same shape for every recorded variable
% endif
    _ls_init = {
        'state': state, 'key': key,
% for _key, _held in algo.carried.items():
        '${_key}': ${_held},
% endfor
% for rule in algo.rules:
        '${rule.target}__rec': _rec_${rule.target}_buf0,
% endfor
        'wptr': jnp.asarray(0),
% if clock:
        'clock': clock0, 'nvalid': valid0,
% endif
% for _tobs, _tk in algo.averaged:
        '${_tobs}__ring': jnp.zeros((${_tk},) + _tail_ring_row.shape, _tail_ring_row.dtype),
        '${_tobs}__nfill': jnp.asarray(0, jnp.int32),
% endfor
% if window and window.masked:
        'ws': ws0,
% endif
% if best:
        'sel': _sel_in,
% endif
% if algo.wall_time_budget is not None:
        '_halted_at': jnp.asarray(-1),
% endif
    }
% if algo.wall_time_budget is not None:
    _halted_ys = jax.tree_util.tree_map(lambda _s: jnp.full(_s.shape, jnp.nan, _s.dtype), jax.eval_shape(_tuning_step, _ls_init, jnp.asarray(0))[1])

    def _budgeted_step(_ls, _i):
        """The tuning step until the wall-time budget is used up, then the carry unchanged: no later iteration simulates or updates."""
        return jax.lax.cond(_ls['_halted_at'] >= 0, lambda: (_ls, _halted_ys), lambda: _tuning_step(_ls, _i))

    _ls_final, _ys_all = jax.lax.scan(_budgeted_step, _ls_init, jnp.arange(n_iterations))
% else:
    _ls_final, _ys_all = jax.lax.scan(_tuning_step, _ls_init, jnp.arange(n_iterations))
% endif
    return _ls_final, _ys_all


_${algo.name}_tuning_core = jax.jit(
    _${algo.name}_tuning_core_impl, static_argnames=("model_fn", "n_iterations", "print_every", "save_every", "timed", "verbose"${', "use_ring"' if window and window.masked else ''}))


% if algo.cohort:
def run_cohort_${algo.name}(
    algo_state,
    model_fn,
    key,
% for _bi in algo.cohort:
    ${_bi},
% endfor
% for _si in algo.shared:
    ${_si}=None,
% endfor
    save_every: int = None,
    resync_every: int = None,
    batch_size: int = None,
% if algo.resets:
    reopen=None,
% endif
):
    """On-device cohort: vectorise the full ${algo.name} fit over subjects.

    ${', '.join(algo.cohort)} carries a leading subject axis (n_subjects, ...); the
    shared network lives in model_fn's closure, so only the per-subject target(s) + RNG
    vary per lane. Every fit runs pure-jnp via run_${algo.name}(raw=True) — no host
    wrapping inside the vmap. Returns the batched tuned state (leading subject axis);
    wrap/save per subject on the host after this returns.

    ``batch_size`` bounds how many subjects vectorise together: the whole cohort in
    one ``vmap`` by default, or a Python loop of ``batch_size``-wide ``vmap`` slices
    concatenated on the subject axis when a smaller width is requested (or the memory
    budget resolves one). Each slice is a plain ``vmap`` run on its own, so only one
    slice's working memory is live at a time. A narrower slice changes XLA's fusion
    order, so per-subject results match the whole-cohort ``vmap`` to floating-point
    rounding (~1 ULP), not bit-for-bit.${'''

    ``reopen`` maps a stage's tuned state to the state a ``reset_state`` stage opens from, as the single-subject schedule reopens it; such a stage also opens its monitors and window buffers cold and draws its noise from the lane's own key.''' if algo.resets else ''}"""
% if algo.resets:
    if reopen is None:
        raise TypeError("run_cohort_${algo.name}: a stage declares reset_state, so the call needs `reopen`, the map from a tuned state to the state that stage opens from")
% endif
    _n_subjects = ${algo.cohort[0]}.shape[0]
    _keys = jax.random.split(key, _n_subjects)
    _stage_defs = [
% for sd in algo.cohort_stages:
        ${repr(sd)},
% endfor
    ]
    def _fit_one_subject(${', '.join('_lane_%d' % i for i in range(len(algo.cohort)))}, _skey):
        _st = algo_state
        _mon = None
% if best:
        _sel = None
% endif
% if window:
% for src_obs in sources:
        _buf_${src_obs} = None
% endfor
% endif
% if clock:
        _clock, _valid = None, None
% endif
        for _si, _sd in enumerate(_stage_defs):
% if algo.resets:
            if _sd.get('reset_state'):
                _st, _mon = reopen(_st), None
% if window:
% for src_obs in sources:
                _buf_${src_obs} = None
% endfor
% endif
% if clock:
                _clock, _valid = None, None
% endif
% endif
            _r = run_${algo.name}(
                _st, model_fn, ${"(_skey if _sd.get('reset_state') else jax.random.fold_in(_skey, _si))" if algo.resets else 'jax.random.fold_in(_skey, _si)'}, _sd['n_iterations'],
% for hp in algo.hyperparameters.keys():
                ${hp}=_sd['${hp}'],
% endfor
% for _i, _bi in enumerate(algo.cohort):
                ${_bi}=_lane_${_i},
% endfor
% for _si2 in algo.shared:
                ${_si2}=${_si2},
% endfor
% if window:
% for src_obs in sources:
                ${src_obs}_buffer=_buf_${src_obs},
% endfor
                resync_every=resync_every,
% endif
% if clock:
                stage_clock=_clock, window_valid=_valid,
% endif
                monitors=_mon, raw=True, run_post_tuning=False, verbose=False,
                save_every=save_every,
% if best:
                selection=_sel, restore_best=${'True' if best.per_stage else '(_si == len(_stage_defs) - 1)'},
% endif
            )
            _st = _r.state
% if best:
            _sel = _r.get('selection', _sel)
% endif
% if window:
% for src_obs in sources:
            _buf_${src_obs} = _r.get('${src_obs}_buffer', _buf_${src_obs})
% endfor
% endif
% if clock:
            _clock, _valid = _r.get('stage_clock', None), _r.get('window_valid', None)
% endif
            _mon = _r.get('monitors', _mon)
        return _st
    _example = (${', '.join('%s[0]' % bi for bi in algo.cohort)}, _keys[0])
    _bs = resolve_cohort_batch_size(batch_size, _n_subjects, _fit_one_subject, _example)
    if _bs >= _n_subjects:
        return jax.vmap(_fit_one_subject)(${', '.join(algo.cohort)}, _keys)
    _chunks = [
        jax.vmap(_fit_one_subject)(${', '.join('%s[_i:_i + _bs]' % bi for bi in algo.cohort)}, _keys[_i:_i + _bs])
        for _i in range(0, _n_subjects, _bs)
    ]
    return jax.tree_util.tree_map(lambda *_c: jnp.concatenate(_c, axis=0), *_chunks)

% endif
% endfor
% endif
