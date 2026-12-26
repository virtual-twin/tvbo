# -*- coding: utf-8 -*-
<%doc>
The class of the model a tvboptim program integrates, an `AbstractDynamics` of `tvboptim.experimental.network_dynamics`, laid out from `dfun` (`tvbo.generate.backends.tvboptim.program.model.dynamics_class`).
</%doc>

class ${dfun.name}(AbstractDynamics):
    """${dfun.name} neural mass model."""

    STATE_NAMES = ${dfun.state_names}
    INITIAL_STATE = ${dfun.initial_state}
    AUXILIARY_NAMES = ${dfun.auxiliary_names}
    % if dfun.recorded:
    VARIABLES_OF_INTEREST = ${dfun.recorded}
    % endif

    DEFAULT_PARAMS = Bunch(
        % for name, default in dfun.defaults.items():
        ${name}=${default},
        % endfor
    )

    COUPLING_INPUTS = ${dfun.channels}

    % if dfun.external:
    EXTERNAL_INPUTS = ${dict.fromkeys(dfun.external, 1)}
    % endif

    def dynamics(
        self,
        t: float,
        state: jnp.ndarray,
        params: Bunch,
        coupling: Bunch,
        external: Bunch,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        % for name in dfun.parameters:
        ${name} = params.${name}
        % endfor
        % for name, size in dfun.sizes.items():
        ${name} = ${size}
        % endfor
        % for name, drawn in dfun.drawn.items():
        % if dfun.settle_time:
        # ${name} ~ ${drawn['dist'].capitalize()}(${drawn['lo']}, ${drawn['hi']}), one pre-generated array over the settle and the measured window, indexed by step from the settle's start at t = ${-dfun.settle_time}; rounded, because a step time on a grid that starts off zero lands a hair under its index about one time in ten
        ${name} = params._stoch_${name}[jnp.int32(jnp.clip(jnp.round((t + ${dfun.settle_time}) * ${dfun.steps_per_time}), 0, params._stoch_${name}.shape[0] - 1))]
        % else:
        # ${name} ~ ${drawn['dist'].capitalize()}(${drawn['lo']}, ${drawn['hi']}), pre-generated array indexed per step
        ${name} = params._stoch_${name}[jnp.int32(jnp.clip(t * ${dfun.steps_per_time}, 0, params._stoch_${name}.shape[0] - 1))]
        % endif
        % endfor

        % for name, value in [*dfun.derived_parameters, *dfun.states, *dfun.inputs, *dfun.events]:
        ${name} = ${value}
        % endfor

        % for function in dfun.functions:
${function}
        % endfor

        % for name, value in dfun.auxiliaries:
        ${name} = ${value}
        % endfor

        % for name, value in dfun.derivatives:
        d${name}_dt = ${value}
        % endfor

        % if dfun.n_modes > 1:
        # Mode fold-back: split each variable's (n_nodes, n_modes) derivative into its n_modes scalar slots, in the same (variable, mode) order as STATE_NAMES.
        _mode_ref = jnp.atleast_2d(d${dfun.derivatives[0][0]}_dt)
        derivatives = jnp.concatenate([
            % for name, _ in dfun.derivatives:
            jnp.moveaxis(jnp.broadcast_to(jnp.atleast_2d(d${name}_dt), _mode_ref.shape), -1, 0),
            % endfor
        ], axis=0)
        % else:
        # A scalar derivative or auxiliary is broadcast to the nodes of the first state variable, so jnp.stack sees arrays of one rank.
        _per_node_shape = jnp.atleast_1d(d${dfun.derivatives[0][0]}_dt).shape

        derivatives = jnp.stack([
            % for name, _ in dfun.derivatives:
            jnp.broadcast_to(jnp.atleast_1d(d${name}_dt), _per_node_shape),
            % endfor
        ], axis=0)
        % endif

        % if not dfun.auxiliary_names:
        auxiliaries = jnp.array([])
        % elif dfun.n_modes > 1:
        auxiliaries = jnp.concatenate([
            % for name in dfun.auxiliary_names:
            jnp.moveaxis(jnp.broadcast_to(jnp.atleast_2d(${name}), _mode_ref.shape), -1, 0),
            % endfor
        ], axis=0)
        % else:
        auxiliaries = jnp.stack([
            % for name in dfun.auxiliary_names:
            jnp.broadcast_to(jnp.atleast_1d(${name}), _per_node_shape),
            % endfor
        ], axis=0)
        % endif

        return derivatives, auxiliaries
