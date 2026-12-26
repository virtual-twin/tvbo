"""The class of the model a tvboptim program integrates."""

from __future__ import annotations

from textwrap import dedent, indent
from types import SimpleNamespace
from typing import Any

from tvbo.generate.backends.tvboptim.couplings import coupling_input_channels, coupling_input_reads
from tvbo.generate.backends.tvboptim.literals import get_param_info, render_jax_default
from tvbo.generate.parts import entry
from tvbo.generate.printing.functions import generate_function
from tvbo.specify.elaboration.distributions import resolve_distribution, samples_over_time
from tvbo.specify.elaboration.events import driving_events
from tvbo.specify.elaboration.outputs import get_mode_layout, get_recorded_variable_names
from tvbo.specify.elaboration.shapes import dynamics_sizes
from tvbo.specify.elaboration.values import initial_value
from tvbo.specify.equations.inlining import referenced_parameters

_STANDALONE_STEP = 0.001
"""The step a parameter drawn over time is read at where a model is written without an experiment to state one."""


def dynamics_class(model, experiment=None, all_couplings=None, settle=None, random_seed=0) -> dict[str, Any]:
    """The class of *model* as ``dfun``: its slots and defaults, what each name its equations read is bound to, and its equations as code.

    A size of a declared shape is a constant of the class, since it fixes the extent of an array when the program is compiled. A parameter drawn over time is an array the run is handed, read at the step of the time. An input reads one row of the coupling that feeds it, and that of its own name where no network wires one. An event binds the symbol it is named after, which is how a drive reaches an equation with an input term of its own; one named after a state is a current added to the derivative of that state, under a name of its own so that the state is not rebound.
    """

    def code(record) -> str:
        return model.render_equation(record, format="jax", preserve_order=True)

    def equations(slot) -> list[tuple[str, str]]:
        return (
            [(record.name, code(record)) for record in model.in_dependency_order(slot).values()]
            if getattr(model, slot)
            else []
        )

    n_modes, slots, rows = get_mode_layout(model)
    states = list(model.state_variables)
    names, defaults, _ = get_param_info(model.parameters)
    sizes = dynamics_sizes(model, experiment)
    drawn = {
        name: resolve_distribution(parameter.distribution, random_seed)
        for name, parameter in (model.parameters or {}).items()
        if name not in sizes and parameter.distribution and samples_over_time(parameter.distribution)
    }
    traced = [name for name in names if name not in sizes and name not in drawn]
    recorded = get_recorded_variable_names(model, experiment)[1]
    inputs = list(model.coupling_inputs or {})
    channels = dict.fromkeys(inputs, 1) if experiment is None else coupling_input_channels(model, all_couplings)
    reads = {} if experiment is None else coupling_input_reads(model, all_couplings)
    external = [] if experiment is None else [str(event.name) for event in driving_events(experiment).values()]
    injected = {name: f"_ext_{name}" for name in external if name in states}

    def input_value(name) -> str:
        """The rows of a coupling an input reads: its row, or its row of every mode with the modes last, as the equations sum over them."""
        held, row = reads.get(name, (name, 0))
        if n_modes == 1:
            value = f"jnp.atleast_1d(coupling.{held})[{row}]"
        else:
            shared = channels.get(held, 1) > n_modes
            value = f"jnp.moveaxis(coupling.{held}{f'[{row * n_modes}:{(row + 1) * n_modes}]' if shared else ''}, 0, -1)"
        return f"{value} if hasattr(coupling, '{held}') else 0.0"

    def event_value(name) -> str:
        value = f"(jnp.atleast_1d(external.{name})[0] if hasattr(external, '{name}') else 0.0)"
        return f"{name} + {value}" if name in inputs else value

    def state_value(name) -> str:
        values = [f"state[{row}]" for row in rows[name]]
        return values[0] if n_modes == 1 else f"jnp.stack([{', '.join(values)}], axis=-1)"

    auxiliaries = equations("derived_variables")
    settle_time = float((settle or {}).get("transient_time") or 0.0)
    return {
        "dfun": SimpleNamespace(
            name=entry(model, "tvboptim"),
            n_modes=n_modes,
            state_names=tuple(slots),
            initial_state=tuple(initial_value(state) for state in model.state_variables.values() for _ in range(n_modes)),
            auxiliary_names=tuple(name for name, _ in auxiliaries),
            recorded=(*slots, *recorded) if recorded else (),
            defaults={name: render_jax_default(defaults.get(name, 1.0)) for name in traced},
            channels=channels,
            external=external,
            parameters=referenced_parameters(model, traced),
            sizes={name: sizes[name] for name in referenced_parameters(model, list(sizes))},
            drawn=drawn,
            settle_time=settle_time,
            steps_per_time=1.0 / (float(experiment.integration.step_size) if experiment is not None else _STANDALONE_STEP),
            derived_parameters=equations("derived_parameters"),
            states=[(name, state_value(name)) for name in states],
            inputs=[(name, input_value(name)) for name in inputs],
            events=[(injected.get(name, name), event_value(name)) for name in external],
            functions=[
                indent(dedent(generate_function(function, render_func=code)), " " * 8)
                for function in (model.functions or {}).values()
            ],
            auxiliaries=auxiliaries,
            derivatives=[
                (name, code(state) + (f" + {injected[name]}" if name in injected else ""))
                for name, state in model.state_variables.items()
            ],
        )
    }
