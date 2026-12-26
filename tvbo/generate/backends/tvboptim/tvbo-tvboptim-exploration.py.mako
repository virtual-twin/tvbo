## -*- coding: utf-8 -*-
<%doc>One exploration of a tvboptim program, *expl* as `tvbo.generate.backends.tvboptim.program.cells` resolves it: a function that builds its grid, runs its cells and returns their container.</%doc>
<%page args="expl"/>\
<%namespace name="search" file="tvbo-tvboptim-search.py.mako"/>\
<%namespace name="sweep" file="tvbo-tvboptim-sweep.py.mako"/>\
<%!
from tvbo.generate.backends.tvboptim.analyses import render_recorded_observable
from tvbo.generate.backends.tvboptim.literals import format_channel_index, set_literal
from tvbo.generate.backends.tvboptim.monitors import monitor_class_name
from tvbo.generate.backends.tvboptim.program.sweep_axes import axis_count, axis_label, axis_slot
from tvbo.generate.backends.tvboptim.starts import initial_condition_draw, initial_state_key
from tvbo.generate.printing.template_helpers import docstring_text
%>\
<%def name="map_trials(mode, batch, arrays)">\
        # Exploration.parallel_mode maps the trials: vmap batches them all, pmap shards them over devices, and lax_map or auto runs them in sequence, parallel_batch_size at a time (default 1).
        _of_cell = lambda *_trial: _run_trial(s, *_trial)
% if mode in ('vmap', 'pmap'):
        trial_results = jax.${mode}(_of_cell)(${', '.join(arrays)})
% else:
        trial_results = jax.lax.map(lambda _trial: _of_cell(*_trial), (${', '.join(arrays)},), batch_size=${batch if batch else 1})
% endif
</%def>\
<%def name="folded_cells(names, block_size)">\
% if has_transient:
        _folded_model_fn = _settled_fold(_network, _own, ${repr(names)}, ${block_size})

        def _folded(s):
            """The cell's streamed observations by name, folded in-carry over the measured window from the cell's own settle, so no cell holds its trajectory."""
            return dict(zip(${repr(names)}, _folded_model_fn(s)))
% else:
        _folded_model_fn, _ = prepare(
            _network, get_solver(block_size=${block_size}),
            t0=${scan_t0}, t1=${t1_default}, dt=${dt},
            reduce=_stream_reduction(${repr(names)}, ${dt}, settle=_settle_rows(settle)),
        )

        def _folded(s):
            """The cell's streamed observations by name, folded in-carry over the measured window, so no cell holds its trajectory."""
            return dict(zip(${repr(names)}, _folded_model_fn(s)))
% endif

</%def>
def ${expl['name']}(state, model_fn, settle=None${', opening=None' if has_transient else ''}, **kwargs):
    """${docstring_text(expl['label'])} - ${docstring_text(expl['summary'])}.
% if has_transient:

    With a *network* every cell runs the declared settle under its own values, which takes the base run's *settle* and the *opening* state that settle started from.
% endif
    """
    _network = kwargs.get('network')
% if any(ax['builder_expr'] for ax in expl['axes']):
    # The observations the main run computed before this exploration, defined ahead of the graph rebuild that sizes the delay buffer from a builder-produced length axis.
    _base_obs = kwargs.get('base_observations') or Bunch()
    def _bov(_name):
        assert _name in _base_obs, (
            f"builder for '${expl['name']}' references base observation '{_name}', which the "
            "main run did not compute (run mode='all' so base observations are available)")
        _o = _base_obs[_name]
        return _o.data if hasattr(_o, 'data') else _o
    # The cross-experiment counterpart of _bov, resolved by run() against results_root and keyed axis::arg.
    _builder_data = kwargs.get('builder_data') or {}
    def _bdv(_key):
        assert _key in _builder_data, (
            f"builder for '${expl['name']}' sources argument {_key!r} from another experiment "
            "via a used: DataRef, but it was not resolved — run() resolves builder_data before "
            "the run; ensure the source experiment has run and results_root points at it")
        return _builder_data[_key]
% endif
% for _lax in expl['built_before']:
    # Materialised here, ahead of the graph rebuild that sizes the delay buffer from it, so the builder is called ONCE: the grid binding below reuses this value rather than re-evaluating an expression that may read base observations or cross-experiment data.
    _axisvals_${_lax['name']} = jnp.asarray(${_lax['builder_expr']})
% endfor
% if expl['trial_network']:
    if _network is None:
        raise ValueError("${expl['name']}: every trial integrates its own realisation of the network, which takes the network to rebuild (run_experiment passes network=...)")
    # Prepared once, outside jit, on the union of the trials' realisations; each trial then writes its own leaves over it.
    _lanes = _trial_network_lanes(${expl['n_trials']}, '${expl['name']}')
    _network = _rebuilt_on(_network, _union_graph(_network.graph, _lanes))
% endif
% if expl['longest_tract']:
    if _network is not None and hasattr(_network.graph, 'lengths'):
        # Rebuilt once outside jit/vmap so the buffer covers the longest delay any cell can reach - the longest swept tract over the slowest swept speed; the axes then sweep the live `speed` / `lengths` leaves, which prepare() no longer re-reads.
        _v_build = ${conduction_speed}
        _lengths = _network.graph.lengths
        _length_graph = DenseLengthGraph(
            _network.graph.weights, _lengths, speed=_v_build,
            region_labels=_network.graph.region_labels,
            # A hair of headroom, so a float32 ULP never lands the buffer under the graph's own max(delay).
            max_delay_bound=${expl['longest_tract']} / ${expl['slowest_speed']} * (1.0 + 1e-4),
        )
        _network = _rebuilt_on(_network, _length_graph)
% endif
% if expl['longest_delay']:
    if _network is not None:
        assert hasattr(_network.graph, 'delays') and not hasattr(_network.graph, 'lengths'), (
            "a `network.edges.delay` axis sweeps the graph's `delays` leaf, which only a "
            "delay graph carries; this network measures tract lengths, so its delays are "
            "lengths / conduction_speed - sweep `network.conduction_speed` instead")
        # Same rule for the other per-edge leaf that feeds a delay, on the graph that states it directly.
        _delays = _network.graph.delays
        _delay_graph = DenseDelayGraph(
            _network.graph.weights, _delays, region_labels=_network.graph.region_labels,
            max_delay_bound=${expl['longest_delay']} * (1.0 + 1e-4),
        )
        _network = _rebuilt_on(_network, _delay_graph)
% endif
    if _network is not None:
        # The same window a bare run measures, prepared once for every cell.
        _solver = get_solver(block_size=${solver_block})
        _expl_model_fn_raw, _expl_state = prepare(_network, _solver, t0=${scan_t0}, t1=${t1_default}, dt=${dt})
        _expl_state = copy.deepcopy(_expl_state)  # isolate from shared network params
        % if has_transient:
        if settle is None or opening is None:
            raise TypeError("${expl['name']}: a cell on a network runs the declared settle under its own values, so the call needs the base run's `settle` and the `opening` state that settle started from")
        # A cell is the experiment at its own values, so it opens at the initial condition the base run's settle opened from and `_own` runs the declared settle from there, at the cell's values, before its measured window.
        _expl_state = _apply_seed_params(_expl_state)
        _expl_state.initial_state.dynamics = jnp.asarray(opening)
        _own = _own_settle(_network, settle)
        % else:
        # The main run's IC construction, so the sweep starts from the declared state rather than cold.
        % if sv_distribution_info:
        _expl_state = _sample_initial_conditions(_expl_state)
        % endif
        _expl_state = _apply_seed_params(_apply_seed_dynamics(_apply_node_overrides(_expl_state)))
        % endif
        % if stochastic_param_info:
        _inject_stochastic_trajectories(_expl_state, ${settle['total_duration']}, ${dt}, key=jax.random.key(${list(stochastic_param_info.values())[0]['seed']}))
        % endif
% if state_only_aux:
        def _expl_model_fn(s):
            return _realign_state_auxiliaries(_expl_model_fn_raw(s), s.dynamics)
% else:
        _expl_model_fn = _expl_model_fn_raw
% endif
    else:
        _expl_model_fn = model_fn
        _expl_state = state
% if has_transient:
        _own = lambda s: (s, settle)   # a passed-in model carries no network to settle again, so its cells keep the base run's
% endif
% if expl['trial_network']:
    # The stacks ride in the state, like the other per-cell slots, where each trial indexes its own.
    for _leaf, _lane in _lanes.items():
        _expl_state.dynamics[f'_network_{_leaf}'] = _lane
% endif

% if expl['strategy'] == 'nsga2':
${search.nsga2_body(expl)}\
% elif expl['branch_seed']:
${sweep.branch_analysis_body(expl, dt, warmstart_solver_kwargs)}\
% elif expl['sweep_seeding'] == 'from_previous':
${sweep.warmstart_sweep_body(expl, dt, warmstart_solver_kwargs)}\
% else:
% if expl['axes']:
    grid_state = copy.deepcopy(_expl_state)
    _axis_label_by_id = {}

    def _ax(label, axis):
        """Bind an axis, remembering the path the recipe declared it as.

        `Space` names its dataframe columns after each swept leaf's pytree keypath, from which the
        declared path cannot be recovered (`network.conduction_speed` comes back as `graph.2`), so
        the label travels with the object instead of being guessed back from the column name.
        """
        _axis_label_by_id[id(axis)] = label
        return axis

    # Points of an axis that may be ARRAY-valued. Its grid coordinate is the point index (an xarray coord holds scalars), while its per-cell column holds whole arrays, so the cells are converted with the points that only exist here.
    _array_axis_points = {}
    % if any(ax['across'] for ax in expl['axes']):
    # The graph's own topology, read once before any axis is bound so a second per-edge axis cannot see the first one's DataAxis in place of the weights.
    _edge_pattern = jnp.asarray(grid_state.graph.weights) != 0
    _across_edges = lambda _v: jnp.where(_edge_pattern, _v, 0.0)
    % endif
    % for _leaf, _factor in expl['on_clock'].items():
    # A swept ${_leaf} value enters the leaf on the integration's clock, as the network's own does; the axis keeps the value as declared.
    _${_leaf}_on_clock = lambda _v: _v * ${repr(_factor)}
    _${_leaf}_across_edges = lambda _v: _across_edges(_${_leaf}_on_clock(_v))
    % endfor
    % for ax in expl['axes']:
    % if ax['builder_expr']:
    ## A length or delay axis was materialised above to size the delay buffer, so it is reused, never built twice.
    % if ax not in expl['built_before']:
    _axisvals_${ax['name']} = jnp.asarray(${ax['builder_expr']})
    % endif
    _array_axis_points["${axis_label(ax)}"] = _axisvals_${ax['name']}
    # An array-valued axis takes a group of its own, since product mode meshgrids only 1-D points${'; whole per-edge matrices are taken as they are, one scalar per point is written across the edges' if ax['across'] else ''}.
    grid_state.${axis_slot(ax)} = _ax('${axis_label(ax)}', DataAxis(
        _axisvals_${ax['name']}, group="${ax['name']}" if _axisvals_${ax['name']}.ndim > 1 else None${f", wrap={ax['across']} if _axisvals_{ax['name']}.ndim == 1 else {ax['whole']}" if ax['across'] else ''}))
    % elif ax['scope'] == 'execution':
    grid_state.${ax['path']} = _ax('${ax['label']}', DataAxis(jnp.asarray(${ax['values']}, dtype=jnp.uint32)))
    % elif ax['values']:
    grid_state.${axis_slot(ax)} = _ax('${axis_label(ax)}', DataAxis(${ax['values']}${f", wrap={ax['across']}" if ax['across'] else ''}))
    % else:
    grid_state.${axis_slot(ax)} = _ax('${axis_label(ax)}', GridAxis(low=${ax['lo']}, high=${ax['hi']}, n=${axis_count(ax)}${f", wrap={ax['across']}" if ax['across'] else ''}))
    % endif
    % endfor
    % if expl['mode'] == 'zip':
    from tvbo.generate.backends.tvboptim.callbacks import refuse_unequal_zip
    refuse_unequal_zip(${repr(expl['name'])}, grid_state, _axis_label_by_id, ${repr([ax['label'] for ax in expl['axes'] if ax['referenced']])})
    % endif
    grid = Space(grid_state, mode="${expl['mode']}")
    _n_cells = len(grid)
    # A shard or a `--limit` sample is a strided slice of the grid this script built, still vectorised, reassembled by parameter value downstream; a slice that keeps every cell leaves the grid as built.
    _cells = sweep_slice(_n_cells, kwargs.get('shard'), kwargs.get('limit'))
    _taken = len(range(_n_cells)[_cells])
    if not _taken:
        logger.info(f"exploration ${expl['name']}: none of its {_n_cells} cells falls in this task's share, so it runs none")
        return None
    if _taken < _n_cells:
        grid = grid[_cells]
% endif

% if expl['hands_opening']:
    def _expl_cell(s):
        """A cell's measured window, the settle that ran before it and the settled state the window opened from."""
        _opened, _settle = _own(s)
        return _expl_model_fn(_opened), _settle, _opened
% elif has_transient:
    # A cell's measured window and the settle that ran before it.
    _expl_cell = _settled_first(_own, _expl_model_fn)
% else:
    def _expl_cell(s):
        """A cell's measured window and the settle the base run handed over."""
        return _expl_model_fn(s), settle
% endif

    # Each observable warms its kernels on the settle of the cell it measures.
% if expl['streams']:
    # Every recorded observable folds into the integrator carry, so peak memory is O(batch·block·n_node) and the whole grid vmaps on one device; a passed-in model_fn falls back to the post-scan path.
    if _network is not None:
${folded_cells(expl['stream_names'], expl['stream_block'])}
        @jax.jit
        def observable_fn(s):
            return Bunch(**_folded(s))
    else:
        @jax.jit
        def observable_fn(s):
            result, _ = _expl_cell(s)
            return compute_all_observations(result, s, only=${set_literal(expl['stream_names'])})
% elif expl['record']:
    # Record a declared list of observations per grid point (derived via
    # compute_all_observations, `analysis` diagnostics via compute_analysis_observations),
    # stacked over the sweep into one array per name.
% if expl['record_on_host']:
    # Host pipeline callables cannot trace under jit: jit only the solves.
    _expl_cell = jax.jit(_expl_cell)
% else:
    @jax.jit
% endif
    def observable_fn(s):
${render_recorded_observable(expl['record'], derived_observation_names, network_observation_names, list(analysis_observations_dict), only_obs=expl['record_closure'], recorded_var_names=recorded_variable_names, hands_opening=expl['hands_opening'])}
% elif expl['observable_type'] == 'function_call':
    @jax.jit
    def observable_fn(s):
        result, settle = _expl_cell(s)
% for obs in expl['scored']:
        _${obs} = _warmed(${monitor_class_name(obs)}(), settle)(result)
% endfor
% if expl['score_needs_derived']:
        # Compute all observations to get derived observations
        _all_obs = compute_all_observations(result, s, settle=settle)
% endif
        return ${expl['score']}
% if expl['call_streams']:
    if _network is not None:
        # Rebinds observable_fn to read the function's inputs from the values folded in-carry; the definition above serves a passed-in model_fn.
${folded_cells(expl['score_folds'], base_block)}
        @jax.jit
        def observable_fn(s):
            _all_obs = compute_all_observations(None, s, only=${expl['score_closure']}, precomputed=_folded(s))
            return ${expl['folded_score']}
% endif
% else:
% if not expl['observable']:
<%doc>
    A sweep naming its outputs takes the `record:` branch above, where render_recorded_observable already evaluates the `analysis` diagnostics per cell; reaching here means `record:` is empty, so no analysis list is threaded.
</%doc>
% if expl['bundles']:
    # Each grid point returns only its declared observations' values, never its trajectory, so trial vmaps and grid axes stay tractable.
% if expl['on_host']:
    # Host pipeline callables cannot trace under jit: jit only the solves.
    _expl_cell_jit = jax.jit(_expl_cell)
    def observable_fn(s):
        result, settle = _expl_cell_jit(s)
        return keep_recorded(compute_all_observations(result, s, settle=settle))
% else:
    @jax.jit
    def observable_fn(s):
        result, settle = _expl_cell(s)
        return keep_recorded(compute_all_observations(result, s, settle=settle))
% endif
% if expl['bundle_streams']:
    if _network is not None:
        # Rebinds observable_fn so the deliverables come from the values folded in-carry; the definition above serves a passed-in model_fn.
${folded_cells(stream_plan['names'], base_block)}
        @jax.jit
        def observable_fn(s):
            return keep_recorded(compute_all_observations(None, s, precomputed=_folded(s)))
% endif
% else:
    # No observable and no observation: the cell returns the channels of its trajectory.
    @jax.jit
    def observable_fn(s):
        result, _ = _expl_cell(s)
        return result.data[:, ${format_channel_index(cell_indices, len(recorded_variable_names))}]
% endif
% else:
    @jax.jit
    def observable_fn(s):
        result, settle = _expl_cell(s)
% if expl['observable'] in derived_observation_names:
        # ${expl['observable']} is computed from other observations, so it has no monitor of its own.
        obs_result = getattr(compute_all_observations(result, s, settle=settle), '${expl['observable']}', None)
% else:
        obs_result = _warmed(${monitor_class_name(expl['observable'])}(), settle)(result)
% endif
        return sampled(obs_result, ${repr(expl['output_key'])})
% endif
% endif

% if expl['node_axes']:
    ## Wrap observable_fn to reconstruct array parameters from element slots.
    ## Space sweeps dummy scalar slots (_K_el0, _K_el1), which we pack back
    ## into the original array parameter before running the simulation.
    _element_base_fn = observable_fn
    def observable_fn(s):
        % for ax in expl['node_axes']:
        s.${ax['path']} = s.${ax['path']}.at[${ax['element_idx']}].set(s.${axis_slot(ax)})
        % endfor
        return _element_base_fn(s)
% endif

% if expl['start_axes']:
    ## Each cell's swept value is written into the variable's row; the swept SV carries no distribution, so nothing resamples it after.
    _ic_base_fn = observable_fn
    def observable_fn(s):
        % for ax in expl['start_axes']:
        s.initial_state.dynamics = s.initial_state.dynamics.at[${ax['row']}].set(s.${ax['path']})
        % endfor
        return _ic_base_fn(_refill_history(s))
% endif

% if expl['seeds_opening']:
    def _at_cell_seed(s):
        """*s* opened from the initial state its cell's seed draws, under the declared per-node overrides and any supplied operating point, as the experiment declared at that seed opens."""
        return _apply_seed_dynamics(_apply_node_overrides(_sample_initial_conditions(s, s.dynamics._noise_seed)))
% endif
% if expl['seeds'] and (has_noise or expl['seeds_opening']):
    ## config.noise.key is a live runtime leaf read per solve, so varying it per cell needs no re-prepare and composes with the vmap. The seed is applied before the initial-condition axes, whose swept value is written over the state it draws.
    _seed_base_fn = observable_fn
    def observable_fn(s):
        % if has_noise:
        s.noise.key = jax.random.key(jnp.asarray(s.dynamics._noise_seed, dtype=jnp.uint32))
        % endif
        % if expl['seeds_opening'] and expl['n_trials'] <= 1:
        ## Each trial of an ensemble draws its own initial state under the cell's seed instead (`_sample_ics`).
        s = _at_cell_seed(s)
        % endif
        % for _tev in trial_bank_events:
        ## The cell's position along the seed axis is the recorded trial it plays, so seed i of the ensemble meets trial i of the recording.
        s.external.${_tev.name}.trial = jnp.argmax(jnp.asarray(${expl['seeds']}) == jnp.asarray(s.dynamics._noise_seed)).astype(float)
        % endfor
        return _seed_base_fn(s)
% endif

% if expl['seeds_starts'] or expl['trial_starts']:
    # A cell of the seed axis is the experiment at that seed, and a trial of the ensemble that experiment's trial, so each starts from the parameters create_network() draws for it, over the same edges.
    if _network is None:
        raise ValueError("${expl['name']}: every ${'cell of the seed axis' if expl['seeds_starts'] else 'trial of the ensemble'} draws its own parameter starts, which takes the network they are drawn over (run_experiment passes network=...)")
    _start_n = _network.graph.weights.shape[0]
    _start_edges = ${'_compact_edge_list(_network.graph)[0]' if edge_parameter_starts else 'None'}
% endif
% if expl['trial_starts'] and not expl['seeds']:
    _run_seed = ${random_seed} if kwargs.get('random_seed') is None else kwargs['random_seed']
% endif
% if expl['trials_mapped']:
    _n_trials = ${expl['n_trials']}
% if stochastic_param_info:
    # One realization of every random input per trial.
    # Sized over the whole integrated window, settle included, which is what `test_the_draw_spans_the_settle_and_the_window` pins: the dynamics index the draw from the settle's start, so a trial's settle reads the leading rows and its measured window the rows after them.
    _n_steps_stoch = int(${settle['total_duration']} / ${dt}) + 2
    _trial_keys = jax.random.split(jax.random.key(${next(iter(stochastic_param_info.values()))['seed']}), _n_trials)
    % for _name, _draw in expl['draws'].items():
    _trial_noises_${_name} = jax.vmap(lambda k: ${_draw})(_trial_keys)
    % endfor
% endif
% if sv_distribution_info:
    # Keyed fold_in(fold_in(key(seed), sv_index), i): the variable index first decorrelates variables sharing a seed, the trial index keeps each IC independent of n_trials.
    def _sample_ics(i, seed=None):
        ic = _expl_state.initial_state.dynamics  # (n_states, n_nodes)
    % for _si, (_sv_name, _sv_info) in enumerate(sv_distribution_info.items()):
        _k${_si} = jax.random.fold_in(jax.random.fold_in(${initial_state_key(_sv_info)}, ${_si}), i)
        ic = ic.at[${_sv_info['idx']}].set(${initial_condition_draw(_sv_info, '_k%d' % _si, 'ic[%s].shape' % _sv_info['idx'])})
    % endfor
        return ic

% if expl['seeds_opening']:
    def _cell_trial_ics(s):
        """The initial state of every trial of the cell *s*, drawn under the cell's seed."""
        return jax.vmap(lambda i: _sample_ics(i, s.dynamics._noise_seed))(jnp.arange(_n_trials))
% else:
    _trial_ics = jax.vmap(_sample_ics)(jnp.arange(_n_trials))  # (n_trials, n_states, n_nodes)
% endif
% endif

    _base_trial_observable = observable_fn

    def _run_trial(s, ${', '.join(name for name, _ in expl['trial_inputs'])}):
% if expl['trial_starts']:
        _apply_parameter_starts(s, ${'s.dynamics._noise_seed' if expl['seeds'] else '_run_seed'}, _start_n, _start_edges, trial=_ti)
% endif
% if expl['trial_network']:
        _on_trial_network(s, _ti)
% endif
% for _sp_name in stochastic_param_info:
        s.dynamics._stoch_${_sp_name} = _tn_${_sp_name}
% endfor
% if sv_distribution_info:
        s.initial_state.dynamics = ic
        s = _refill_history(s)
% endif
        return _base_trial_observable(s)

% if expl['on_host']:
    # A host pipeline callable cannot trace under jit, so trials run in a host loop with each solve still jitted.
    def observable_fn(s):
% if expl['seeds_opening']:
        _trial_ics = _cell_trial_ics(s)
% endif
        _trial_outs = [_run_trial(s, *_trial) for _trial in zip(${', '.join(array for _, array in expl['trial_inputs'])})]
        trial_results = jax.tree.map(lambda *_xs: jnp.stack([jnp.asarray(_x) for _x in _xs]), *_trial_outs)
% else:
    @jax.jit
    def observable_fn(s):
% if expl['seeds_opening']:
        _trial_ics = _cell_trial_ics(s)
% endif
${map_trials(expl['parallel_mode'], expl['parallel_batch_size'], [array for _, array in expl['trial_inputs']])}\
% endif
% if expl['average'] == 'trials':
        return jax.tree.map(lambda _l: jnp.mean(_l, axis=0), trial_results)  # per-leaf so a Bunch of streamed observables averages over trials (jnp.mean fails on a Bunch)
% else:
        return trial_results
% endif
% endif

% if expl['trials_looped']:
    # ${expl['n_trials']} trials differing through live state leaves, run host-side because a per-trial observable may end in numpy, each solve still jitted.
    _n_trials = ${expl['n_trials']}

    _base_trial_observable = observable_fn

    def observable_fn(s):
        % if has_noise:
        _base_key = s.noise.key
        % endif
        def _run_trial(_ti):
            % if has_noise:
            s.noise.key = jax.random.fold_in(_base_key, _ti)
            % endif
            % for _sev in subset_mask_events + trial_bank_events:
            s.external.${_sev.name}.trial = float(_ti)
            % endfor
            % if expl['trial_starts']:
            _apply_parameter_starts(s, ${'s.dynamics._noise_seed' if expl['seeds'] else '_run_seed'}, _start_n, _start_edges, trial=_ti)
            % endif
            % if expl['trial_network']:
            _on_trial_network(s, _ti)
            % endif
            return _base_trial_observable(s)
        # Runs OUTSIDE jit, so it writes the caller's live state: restore the leaves or the next cell's ensemble folds on top of trial n-1's key.
        try:
            _trial_outs = [_run_trial(_ti) for _ti in range(_n_trials)]
        finally:
            % if has_noise:
            s.noise.key = _base_key
            % endif
            % for _sev in subset_mask_events + trial_bank_events:
            s.external.${_sev.name}.trial = 0.0
            % endfor
            pass
        trial_results = jax.tree.map(lambda *_xs: jnp.stack([jnp.asarray(_x) for _x in _xs]), *_trial_outs)
    % if expl['average'] == 'trials':
        return jax.tree.map(lambda _l: jnp.mean(_l, axis=0), trial_results)  # per-leaf so a Bunch of streamed observables averages over trials (jnp.mean fails on a Bunch)
    % else:
        return trial_results
    % endif
% endif

% if expl['seeds_starts']:
% if not expl['algorithms']:
    _start_base_fn = observable_fn
    def observable_fn(s):
        return _start_base_fn(_apply_parameter_starts(s, s.dynamics._noise_seed, _start_n, _start_edges))
% endif

% endif
% if expl['algorithms']:
    # ── Algorithm-wired exploration (Exploration.algorithms) ─────────────────
    # The wired algorithm chain runs AT EACH sweep point before the observable.
    # Algorithms are iterative/stateful (Python loops, e.g. FIC) — NOT vmappable
    # Tuning integrates each algorithm's own simulation_period, then the full-duration observable runs from the point's declared ICs; `_network` is used so the delay buffer is sized from the same graph the sweep runs.
    if _network is None:
        raise ValueError(
            "algorithm-wired exploration needs a rebuildable network (run_experiment passes "
            "network=...); a passed-in model_fn carries no graph to build the tuning model from."
        )
% for _algo in expl['algorithms']:
    _tune_model_fn_${_algo.name}, _tune_state_${_algo.name} = prepare(_network, get_solver(), t1=${_algo.simulation_period}, dt=${dt})
% endfor
    def _algo_point_fn(_pt_state):
        # Bunch.copy() rebuilds the containers and shares the leaves, which is what a deepcopy cannot do here: the state carries a PRNG key, and deep-copying one while it is traced asserts, so a deepcopy pins the whole sweep to the sequential path.
        _ps = _pt_state.copy()
% if expl['seeds_opening']:
        _ps = _at_cell_seed(_ps)   # the cell's own opening, which the tuning below starts from too
% endif
% if expl['seeds_starts']:
        _ps = _apply_parameter_starts(_ps, _ps.dynamics._noise_seed, _start_n, _start_edges)   # the cell's own start, which the tuning below then updates
% endif
% for _algo in expl['algorithms']:
        _ts = _tune_state_${_algo.name}.copy()
        for _k in _ps.dynamics.keys():
            if not _k.startswith('_'):
                _ts.dynamics[_k] = _ps.dynamics[_k]
        for _cn in _ps.coupling.keys():
            for _k in _ps.coupling[_cn].keys():
                if not _k.startswith('_'):
                    _ts.coupling[_cn][_k] = _ps.coupling[_cn][_k]
        _ts.initial_state.dynamics = _ps.initial_state.dynamics
        _ts = _refill_history(_ts)
        # A swept stimulus parameter lives on the external inputs, so it is carried too; without it the tuning would run against the default drive.
        for _en in (list(_ps.external.keys()) if getattr(_ps, 'external', None) is not None else []):
            if getattr(_ts, 'external', None) is not None and _en in _ts.external:
                for _k in _ps.external[_en].keys():
                    if not _k.startswith('_'):
                        _ts.external[_en][_k] = _ps.external[_en][_k]
% for _nax in [ax for ax in expl['axes'] if ax['scope'] == 'noise']:
        _ts.noise.${_nax['name']} = _ps.noise.${_nax['name']}   # a swept noise amplitude drives the tuning too, not only the measurement
% endfor
        _algo_res_${_algo.name} = run_${_algo.name}(
% if has_noise and expl['seeds']:
            _ts, _tune_model_fn_${_algo.name}, jax.random.key(jnp.asarray(_ps.dynamics._noise_seed, dtype=jnp.uint32)),   # the cell's own seed drives the tuning noise too, so a seed axis is a real tuning ensemble
% else:
            _ts, _tune_model_fn_${_algo.name}, jax.random.key(${random_seed}),
% endif
            n_iterations=${_algo.n_iterations},
% for _hp_name, _hp_val in _algo.hyperparameters.items():
            ${_hp_name}=${_hp_val},
% endfor
## Mirrors the flat call site: data-source files from kwargs, network and dataset targets from their module-level globals.
% for name, value in _algo.inputs.items():
            ${name}=${value},
% endfor
            verbose=False,
            run_post_tuning=False,
            raw=True,
        )
        _rs = _algo_res_${_algo.name}.state
        for _k in _rs.dynamics.keys():
            if not _k.startswith('_'):
                _ps.dynamics[_k] = _rs.dynamics[_k]
        for _cn in _rs.coupling.keys():
            for _k in _rs.coupling[_cn].keys():
                if not _k.startswith('_'):
                    _ps.coupling[_cn][_k] = _rs.coupling[_cn][_k]
% endfor
        _point_out = observable_fn(_ps)
% if expl['returns_bunch']:
        # The value each update rule reached at this cell, recorded beside the observations as `algorithm_<name>_<target>` (single underscores: a swept output's name may not carry the container's `__` separator).
% for _algo in expl['algorithms']:
% for _tn, _tck in _algo.targets:
% if _tck:
        _point_out['algorithm_${_algo.name}_${_tn}'] = _ps.coupling['${_tck}']['${_tn}']
% else:
        _point_out['algorithm_${_algo.name}_${_tn}'] = _ps.dynamics['${_tn}']
% endif
% endfor
% endfor
% endif
        return _point_out

% if expl['axes']:
% if expl['on_host']:
    # A host pipeline callable cannot trace, so the grid runs cell by cell with each tuning scan still jitted.
    exec_runner = SequentialExecution(progress_ticker(grid.N, label="grid cell")(_algo_point_fn), grid)
    _grid_cells = ${timed(expl['name'], 'exec_runner.run()', ', read=lambda _cells: _cells.results')}
% else:
    # The tuning core is a jitted lax.scan, so the grid runs through the same mapped path a plain sweep uses rather than a host loop that re-enters JAX per cell. The win is compiling once for the whole grid, not the batch width: on CPU each cell's scan already spreads over several cores, so a wide vmap costs more intra-op parallelism than it gains. Measured on a 100-node network, four cells: host loop 228 s, mapped at width 1 107 s, mapped at width 4 182 s.  `n_parallel` sets the width, and `auto` resolves it against the memory budget.
    _n_vmap = resolve_exploration_n_vmap(${repr(expl['n_parallel'])}, grid.N, _algo_point_fn, _expl_state)
    _n_pmap = resolve_exploration_n_pmap(grid.N, _n_vmap)
    _n_map = max(1, -(-grid.N // _n_pmap))
    _n_batches = max(1, _n_pmap * -(-_n_map // _n_vmap))
    exec_runner = ParallelExecution(
        progress_ticker(_n_batches, label="grid batch")(_algo_point_fn),
        grid, n_pmap=_n_pmap, n_vmap=_n_vmap,
    )
    _grid_cells = ${timed(expl['name'], 'exec_runner.run()', ', read=lambda _cells: _cells.results')}
% endif
% else:
    _grid_cells = ${timed(expl['name'], '[_algo_point_fn(_expl_state)]')}
% endif
% else:
% if expl['axes']:
% if expl['on_host']:
    # A host pipeline callable cannot trace under jit, so grid cells run sequentially with each solve still jitted.
    exec_runner = SequentialExecution(progress_ticker(grid.N, label="grid cell")(observable_fn), grid)
    _grid_cells = ${timed(expl['name'], 'exec_runner.run()', ', read=lambda _cells: _cells.results')}
% else:
    _n_vmap = resolve_exploration_n_vmap(${repr(expl['n_parallel'])}, grid.N, observable_fn, _expl_state)
    _n_pmap = resolve_exploration_n_pmap(grid.N, _n_vmap)
    # Batch count for the i/N progress line: n_pmap devices × ceil(cells/n_vmap) chunks.
    _n_map = max(1, -(-grid.N // _n_pmap))
    _n_batches = max(1, _n_pmap * -(-_n_map // _n_vmap))
    exec_runner = ParallelExecution(
        progress_ticker(_n_batches, label="grid batch")(observable_fn),
        grid, n_pmap=_n_pmap, n_vmap=_n_vmap,
    )
    _grid_cells = ${timed(expl['name'], 'exec_runner.run()', ', read=lambda _cells: _cells.results')}
% endif
% else:
    # Trial-only exploration — no parameter grid
    _grid_cells = ${timed(expl['name'], '[observable_fn(_expl_state)]')}
% endif
% endif
% if expl['axes']:
    # Tree-aware stack, for array and pytree returns alike; a parallel run is already stacked on device, so this reshapes it rather than gathering cell by cell.
    _stacked = stack_grid_cells(_grid_cells)
% else:
    (_stacked,) = _grid_cells
% endif

% if expl['algorithms']:
    # The tuning's own non-finite guard cannot branch while traced, so a batched sweep asserts it here instead, where every cell is concrete.
    _nf_cells = [
        _p for _p, _l in jax.tree_util.tree_flatten_with_path(_stacked)[0]
        if jnp.issubdtype(jnp.asarray(_l).dtype, jnp.inexact) and not bool(jnp.all(jnp.isfinite(jnp.asarray(_l))))
    ]
    if _nf_cells:
        raise RuntimeError(
            f"algorithm-wired exploration '${expl['name']}' produced non-finite values at {[jax.tree_util.keystr(_p) for _p in _nf_cells]}. "
            "The tuning diverged at one or more grid cells; failing loud so a NaN sweep is not recorded as a successful result."
        )
% endif

    # The point count mirrors the grid's own ``kwargs.get('n_<axis>', <default>)``, so a runtime n override leaves the stacked result and its recorded coordinate agreeing.
    _axes_info = [
% for ax in expl['axes']:
        Bunch(
            name=${repr(axis_label(ax))},
% if ax['builder_expr']:
            ## A vector-valued point has no scalar to key on, so the coordinate is its index; a scalar-valued one keys on the value, which an index would replace with 0..n-1 downstream.
            explored_values=(jnp.arange(len(_axisvals_${ax['name']}))
                             if _axisvals_${ax['name']}.ndim > 1 else _axisvals_${ax['name']}),
            n=len(_axisvals_${ax['name']}),
% elif ax['values']:
            explored_values=jnp.array(${ax['values']}),
            n=${ax['n']},
% else:
            lo=${ax['lo']},
            hi=${ax['hi']},
            explored_values=jnp.linspace(${ax['lo']}, ${ax['hi']}, ${axis_count(ax)}),
            n=${axis_count(ax)},
% endif
% if ax['scope'] == 'coupling':
            is_coupling=True,
            coupling_key='${ax['owner']}',
% endif
% if ax['element_idx'] is not None:
            element_idx=${ax['element_idx']},
% endif
% if ax['reduce']:
            reduce='${ax['reduce']}',
% endif
        ),
% endfor
    ]

    # Each cell's actual parameter values, read off the grid's own cell order.
    _cell_coords = None
% if expl['axes']:
    _cell_coords = cell_coordinates(grid_state, "${expl['mode']}", _cells, _axis_label_by_id)
% endif

    _node_labels = getattr(getattr(_network, 'graph', None), 'region_labels', None)
    _observations_xr = {}
% if expl['returns_bunch']:
    _dims_of = dict.fromkeys(${repr([r for r in expl['record'] if r in recorded_variable_names])}, ("time", "node")) | _OBSERVATION_DIMS
    for _obs_key, _obs_val in _stacked.items():
        if _obs_val is None or str(_obs_key).startswith('_'):
            continue
        _observations_xr[_obs_key] = cells_to_grid(label_cells(
            _obs_val, _axes_info, _cell_coords, name=str(_obs_key),
            dims=_dims_of.get(str(_obs_key)) or (), nodes=_node_labels, n_trials=${expl['n_ensemble']},
        ), _axes_info)
% if expl['over_trials']:
    # The pipeline runs host-side on the trial-stacked source, the wrapping living in tvbo.run.results.observations.
    from tvbo.run.results.observations import host_reduced_to_observations
% for name, source, call in expl['over_trials']:
    _tr_src_arr = np.asarray(_observations_xr['${source}'].data)
    _tr_out = ${call}
    _observations_xr.update(host_reduced_to_observations('${name}', _tr_out))
% endfor
% endif
% endif
    return ExplorationResult(
        name='${expl['name']}',
% if expl['axes']:
        grid=grid,
% endif
% if not expl['returns_bunch']:
        results=_stacked,
        dims=${repr(expl['cell_dims'])},
        nodes=_node_labels,
        n_trials=${expl['n_ensemble']},
% endif
        axes=_axes_info,
% if expl['axes']:
        cell_coords=_cell_coords,
        # The whole axis table: the container keeps the ARRAY-valued entries as keyed sidecars and drops the scalar ones.
        axis_points=_array_axis_points,
        # Guarded with the slicing, since an axis-less exploration is never sliced and calling it sharded would suppress the provenance sidecar.
        is_shard=kwargs.get('shard') is not None or len(grid) < _n_cells,
        cell_count=(len(grid), _n_cells),
% endif
        observable='${expl['result_label']}',
        dt=${dt},
        output_names=${cell_names if expl['returns_trajectory'] else []},
        observations=_observations_xr,
% if expl['average']:
        average='${expl["average"]}',
% endif
    )
% endif

