<%!
from tvbo.generate.printing.template_helpers import docstring_text
from tvbo.specify.units.declared import stated_labels
%>\
"""${docstring_text(experiment.label or "A network")} on PyRates — the circuit, the models on its nodes and the window they are integrated over."""

import numpy as np

from tvbo.run.runtimes.pyrates import NodeModel, simulate

CIRCUIT = """
${circuit.replace(chr(92), chr(92) * 2).replace('"""', chr(92) + '"' * 3)}
"""

MODELS = [
% for model in models:
    NodeModel(
        operator=${repr(model["operator"])},
        nodes=${repr(model["nodes"])},
        rows=${repr(model["rows"])},
        states=${repr(model["states"])},
% for name in ("outputs", "parameters", "driven", "received", "timed"):
% if model[name]:
        ${name}=${repr(model[name])},
% endif
% endfor
% if model["equations"]:
        equations={
% for name, (read, source) in model["equations"].items():
            ${repr(name)}: (${repr(read)}, lambda ${", ".join(read)}: ${source}),
% endfor
        },
% endif
    ),
% endfor
]
% if joints:

JOINTS = ${repr(joints)}
% endif
% if sweeps:

SWEEPS = ${repr(sweeps)}
% endif


def run_experiment(${"connection_weights=None, " if joints else ""}${"connection_delays=None, " if delayed else ""}inputs=None, outputs=None, sampling_step_size=None, **options):
    """Integrate the settle and the measured window and record *outputs*, every state unless named. *inputs* are external signals and *options* go to PyRates (`tvbo.run.runtimes.pyrates.simulate`)."""
    return simulate(
        CIRCUIT,
        MODELS,
        step=${window["dt"]},
        settle=${window["n_transient"]},
        measured=${window["n_measured"]},
        method=${repr(window["method"])},
        coupling_evaluation=${repr(coupling_evaluation)},
% if joints:
        joints=JOINTS,
        weights=connection_weights,
% endif
% if delayed:
        delays=connection_delays,
% endif
% if labels:
        labels=${repr(labels)},
% endif
% if sweeps:
        sweeps=SWEEPS,
% endif
        inputs=inputs,
        outputs=outputs,
        sampling_step_size=sampling_step_size,
        **options,
    )


if __name__ == "__main__":
% if joints:
    import argparse

    parser = argparse.ArgumentParser(description="Run the circuit with the connections of these CSV files, target by source.")
    parser.add_argument("--weights", required=True)
% if delayed:
    parser.add_argument("--delays", required=True)
% endif
    connections = {f"connection_{name}": np.loadtxt(path, delimiter=",", ndmin=2) for name, path in vars(parser.parse_args()).items()}
% endif
    from tvbo.run.results.build import experiment_result

    results = experiment_result(run_experiment(${"**connections" if joints else ""}) | ${repr(stated_labels(experiment))})
    print(results)
