<%doc>
Inference codegen partials (tvboptim backend)
=============================================

The samplers of `Inference` that need no likelihood. `tvbo.generate.backends.tvboptim.program.posteriors.resolve_population_monte_carlo` resolves the declaration; the def lays out the calls, and the algorithm lives in `tvbo.generate.backends.tvboptim.population_monte_carlo`.
</%doc>
<%def name="population_monte_carlo_body(inf, has_noise, has_transient)">\
        _opening = state.copy()
% if has_transient:
        # A proposal is the experiment at its own values, so it runs the declared settle under them, as a swept cell does.
        _opening.initial_state = Bunch(dynamics=jnp.asarray(sim_result.opening), coupling=state.initial_state.coupling, external=state.initial_state.external)
        _own_${inf['name']} = _own_settle(network, result_transient)
% endif

        def _observed_${inf['name']}(_config, _observation, _needed):
% if has_transient:
            _config, _settle = _own_${inf['name']}(_config)
% endif
            _obs = compute_all_observations(model_fn(_config), _config, only=_needed, settle=${'_settle' if has_transient else 'None'}, network=network)
            return jnp.squeeze(_obs_data(_obs[_observation]))

        def _distance_${inf['name']}(_theta, _key):
            _config = _opening
% for prior in inf['priors']:
            _config = eqx.tree_at(lambda _s: _s.${prior['path']}, _config, ${prior['written']})
% endfor
% if has_noise:
            _config = eqx.tree_at(lambda _s: _s.noise.key, _config, _key)   # a realisation of its own for every proposal
% endif
            return _observed_${inf['name']}(_config, '${inf['distance']}', ${inf['distance_needs']})

        results.setdefault('inferences', Bunch())['${inf['name']}'] = InferenceResult(name='${inf['name']}', **population_monte_carlo(
            _distance_${inf['name']},
            {
% for prior in inf['priors']:
                '${prior['name']}': ${prior['distribution']},
% endfor
            },
            num_samples=${inf['num_samples']},
            seed=${inf['seed']},
% if inf['threshold_observation']:
            initial_threshold=_observed_${inf['name']}(_opening, '${inf['threshold_observation']}', ${inf['threshold_needs']}),
% endif
% for setting, value in inf['settings'].items():
            ${setting}=${value},
% endfor
            n_parallel=${repr(inf['n_parallel'])},
        ))
</%def>
