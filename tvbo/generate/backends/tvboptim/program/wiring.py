"""How the references of an experiment bind in a tvboptim program, and the graph its couplings need."""

from __future__ import annotations

from typing import Any

from tvbo.generate.backends.tvboptim import keypaths
from tvbo.generate.backends.tvboptim.couplings import coupling_class, coupling_input_wiring, coupling_rows_read
from tvbo.generate.backends.tvboptim.graph import edge_delay_clock_factor, emitted_graph, length_clock_factor
from tvbo.generate.backends.tvboptim.literals import coupling_param_keys, free_parameter_ref
from tvbo.specify.elaboration.optimization import fitted_dims
from tvbo.specify.elaboration.outputs import get_mode_layout
from tvbo.specify.elaboration.stimuli import active_stimulus_events


def wiring(experiment, model, all_couplings) -> dict[str, Any]:
    """How a dotted reference binds.

    ``coupling_feeds`` is the coupling behind each coupling input and ``coupling_state_key`` the key the program's state holds a coupling under, by parameter in ``coupling_of_parameter``. ``parameter_keypath`` is the state path of a reference and ``parameter_dims`` the axes of each fitted parameter by that path, which label it in the result. An external input takes a swept or fitted ``<event>.<parameter>``, and every one also reads an ``amplitude`` and, where it draws or records several trials, a ``trial``, declared or not.
    """
    external_input_parameters = {
        str(event.name): {"amplitude", "trial", *map(str, event.parameters or ())}
        for event in active_stimulus_events(experiment)
    }
    coupling_feeds, coupling_state_key = coupling_input_wiring(model, all_couplings)

    def parameter_keypath(ref):
        return keypaths.parameter_keypath(
            ref, couplings=all_couplings, coupling_key=coupling_state_key, external=set(external_input_parameters)
        )

    return {
        "external_input_parameters": external_input_parameters,
        "coupling_of_parameter": coupling_param_keys(all_couplings, coupling_state_key),
        "coupling_feeds": coupling_feeds,
        "coupling_state_key": coupling_state_key,
        "parameter_keypath": parameter_keypath,
        "parameter_dims": lambda entries: {
            parameter_keypath(free_parameter_ref(entry)): fitted_dims(entry) for entry in entries
        },
    }


def coupling_classes(all_couplings, model=None) -> dict[str, Any]:
    """The class of each coupling, by its key (:func:`tvbo.generate.backends.tvboptim.couplings.coupling_class`), which the inputs of *model* read, and whether one of them is delayed."""
    n_modes = 1 if model is None else get_mode_layout(model)[0]
    rows_read = {} if model is None else coupling_rows_read(model, all_couplings)
    return {
        "coupling_classes": {
            key: coupling_class(coupling, key, model, n_modes, rows_read.get(key, 1))
            for key, coupling in all_couplings.items()
        },
        "has_delay": any(coupling.delayed for coupling in all_couplings.values()),
    }


def graph_settings(experiment, network, has_delay) -> dict[str, Any]:
    """The graph the network's delays call for, as the run path chooses it too (:func:`tvbo.generate.backends.tvboptim.graph.emitted_graph`), and the factors that bring onto the integration's clock what the program divides or takes in the network's own unit: tract length over conduction speed, and a delay an axis states for the edges."""
    use_length_graph, use_delay_graph, representation = emitted_graph(network, has_delay)
    delay_clock_factor = length_clock_factor(experiment) if use_length_graph else 1.0
    return {
        "use_length_graph": use_length_graph,
        "use_delay_graph": use_delay_graph,
        "use_sparse": representation == "sparse",
        "delay_clock_factor": delay_clock_factor,
        "leaf_clock_factor": {
            "lengths": delay_clock_factor,
            "delays": edge_delay_clock_factor(experiment) if use_delay_graph else 1.0,
        },
    }
