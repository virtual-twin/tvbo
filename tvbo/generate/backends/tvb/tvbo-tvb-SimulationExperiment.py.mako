<%!
import numpy as np
%>
<%include file="/tvbo-tvb-imports.py.mako" />
<%include file="/tvbo-tvb-model.py.mako" />
# Stable alias for the model class, bound before any later class can shadow it
# at module scope — a coupling may share the model's name (e.g. TVB has both a
# ``Linear`` model and a ``Linear`` coupling), and the later ``class Linear(Coupling)``
# would otherwise rebind the name used to construct the model.
_TVBO_MODEL_CLS = ${context['experiment'].dynamics.name}
<%include file="/tvbo-tvb-coupling.py.mako" />
<%include file="/tvbo-tvb-integration.py.mako" />
<%include file="/tvbo-tvb-noise.py.mako" />
<%include file="/tvbo-tvb-observation.py.mako" />
<%
experiment = context['experiment']

from tvbo.generate.backends.tvb.connectivity import tvb_node_fields as _tvb_node_fields
from tvbo.specify.equations.dependencies import time_dependent_equations
from tvbo.specify.elaboration.connections import connections_delayed as _connections_delayed
from tvbo.specify.elaboration.connections import has_tract
from tvbo.specify.elaboration.nodes import node_parameter_arrays
from tvbo.specify.units.declared import stated_labels

_tvb_coupling = context['coupling']
_float64 = str(getattr(experiment.execution, 'precision', None) or 'float64') == 'float64'
_simulator = 'Float64Simulator' if _float64 else 'Simulator'
_clocked = bool(time_dependent_equations(experiment.dynamics))

_n_reg = experiment.network.number_of_nodes
_undelayed = not _connections_delayed(experiment.network) and has_tract(experiment.network.lengths_matrix)
_length_factor = 0.0 if _undelayed else experiment.derived_delay_clock_factor()
_node_fields = {field: values.tolist() for field, values in _tvb_node_fields(experiment.network, _n_reg).items()}
_opening = experiment.opening_state()
_opening_state = (_opening[:, :1] if (_opening == _opening[:, :1]).all() else _opening).tolist()
timing = getattr(experiment.execution, 'timing', None)
_node_parameters = {name: values.tolist() for name, values in node_parameter_arrays(experiment.network, experiment.dynamics).items()}
%>
######### Stimulus #########
%if experiment.stimulation:
    <%include file="/tvbo-tvb-stimulus_equation.py.mako" />
%endif
%if _float64:
######### Float64 history #########
from tvb.simulator.descriptors import NDArray


def _at_float64(tvb_array):
    """TVB's history array *tvb_array* declared at float64, with its shape and mutability."""
    return NDArray(tvb_array.shape, "d", tvb_array.read_only)


class Float64SparseHistory(SparseHistory):
    """TVB's sparse delay history at the declared float64.

    TVB declares the delay buffer, the weights its coupling reads (`es_weights`, `nnz_weights`), the weights and delays they are cut from and the delayed and current states as float32 `NDArray`s, which allocate once and cast every assignment, so a coupling would read its sources and weights rounded to float32. Each of those arrays is declared here at float64; the integer index arrays stay TVB's.
    """

    weights = _at_float64(SparseHistory.weights)
    delays = _at_float64(SparseHistory.delays)
    es_weights = _at_float64(SparseHistory.es_weights)
    buffer = _at_float64(SparseHistory.buffer)
    current_state = _at_float64(SparseHistory.current_state)
    delayed_state = _at_float64(SparseHistory.delayed_state)
    nnz_weights = _at_float64(SparseHistory.nnz_weights)


class Float64Simulator(Simulator):
    """TVB's `Simulator`, its delay history a `Float64SparseHistory` on every configure."""

    def _configure_history(self, initial_conditions=None):
        self.history = Float64SparseHistory.from_simulator(self, initial_conditions)


%endif
%if _clocked:
class ClockedSimulator(${_simulator}):
    """TVB's `Simulator` that tells the integrator the time each step starts at, on the clock that opens the measured window at zero."""

    def _loop_update_stimulus(self, step, stimulus):
        self.integrator.t = (step - 1) * self.integrator.dt - ${settle['transient_time']}
        super()._loop_update_stimulus(step, stimulus)


%endif
######### Simulation #########
OPENING_STATE = np.array(${repr(_opening_state)})
"""The declared state the simulation opens on, by state variable, node and mode, with a single node standing for all where every node opens alike."""

NODE_PARAMETERS = {
%for _name, _values in _node_parameters.items():
    ${repr(_name)}: np.array(${repr(_values)}),
%endfor
}
"""The model parameters the network's nodes set for themselves, one value per node, which the model takes wherever `model_kwargs` name no other value."""


class OpenedSimulator(${'ClockedSimulator' if _clocked else _simulator}):
    """TVB's `Simulator`, opening on its `opening_state` held over the longest delay where it is given no initial conditions, for which TVB would draw a state."""

    opening_state = OPENING_STATE

    def _configure_history(self, initial_conditions=None):
        """Fill the history, leaving `initial_conditions` unset where none were given, so that every configure fills it over the delays it finds."""
        if self.initial_conditions is not None:
            super()._configure_history(initial_conditions)
            return
        self.initial_conditions = np.broadcast_to(self.opening_state, self.good_history_shape)
        try:
            super()._configure_history(initial_conditions)
        finally:
            self.initial_conditions = None


def define_simulation(connectivity, simulation_length=${settle['total_duration']}, initial_conditions=None, opening_state=OPENING_STATE, node_parameters=NODE_PARAMETERS, model_kwargs={}, coupling_kwargs={}, integration_kwargs={'dt':${settle['dt']}}, stimulus_kwargs={}):
%if experiment.stimulation:
    from tvb.datatypes.patterns import StimuliRegion
    %if experiment.stimulation.weighting:
    weight = np.array(${experiment.stimulation.weighting})
    %else:
    if 'weight' not in stimulus_kwargs:
        weight = np.zeros(connectivity.number_of_regions)
        weight[${experiment.stimulation.regions}] = 1.0
    %endif
%endif
    simulator = OpenedSimulator(
        model=_TVBO_MODEL_CLS(**{**node_parameters, **model_kwargs}),
        connectivity=connectivity,
        coupling=${'%s(**coupling_kwargs)' % _tvb_coupling.name if _tvb_coupling else 'Linear(**coupling_kwargs)'},
        conduction_speed=${experiment.network.conduction_speed.value},
        integrator=${experiment.integration.method + ('Stochastic' if (experiment.integration.noise or np.any(np.asarray(context['experiment'].noise_sigma_array)>0)) else '')}(${'noise=noise,' if (experiment.integration.noise or np.any(np.asarray(context['experiment'].noise_sigma_array)>0)) else ''}**integration_kwargs),
        monitors=monitors,
        simulation_length=simulation_length,
        initial_conditions=initial_conditions,
        %if experiment.stimulation:
        stimulus=StimuliRegion(
                    temporal=${experiment.stimulation.identifier + 'Equation'}(),
                    connectivity=connectivity,
                    weight=weight,
                    **stimulus_kwargs
                ),
        %endif
    )
    simulator.opening_state = opening_state
    return simulator


def run_experiment(connectivity, opening_state=OPENING_STATE, node_parameters=NODE_PARAMETERS, simulation_length=None, **run_options):
    """Integrate a simulator of *connectivity*, opened on *opening_state* with the nodes' *node_parameters*, over the settle and the measured window, or over *simulation_length*, and report what its monitors recorded. *run_options* go to TVB's `Simulator.run`."""
    from tvbo.run.results.tvb import tvb_recording

    def opened():
        simulator = define_simulation(connectivity, opening_state=opening_state, node_parameters=node_parameters)
        simulator.configure()
        return simulator

    def integrate(simulator):
        return simulator, simulator.current_step, simulator.run(simulation_length=simulation_length, **run_options)

%if timing:
    from tvbo.run.timing import RunTiming

    timed = RunTiming(warmup=${int(timing.warmup)}, repeats=${int(timing.repeats)})
    simulator, opening, recorded = timed.run("integration", integrate, setup=opened, read=lambda run: run[2])
    return {**tvb_recording(simulator, recorded, ${settle['transient_time']}, opening), "timing": timed.record()}
%else:
    simulator, opening, recorded = integrate(opened())
    return tvb_recording(simulator, recorded, ${settle['transient_time']}, opening)
%endif

######### Connectivity #########
def load_connectivity(weights_path, lengths_path):
    """
    Load the weights and lengths from the provided CSV files and create the Connectivity object, with the per-region fields the network declared (centres, labels, and the cortical flags, areas, hemispheres and orientations its nodes carry), as a tvbo run builds it.

    Args:
        weights_path (str): Path to the CSV file containing the weights matrix.
        lengths_path (str): Path to the CSV file containing the tract lengths matrix.

    Returns:
        Connectivity: Configured TVB Connectivity object.
    """
    weights = pd.read_csv(weights_path, header=None, float_precision="round_trip").values
    lengths = pd.read_csv(lengths_path, header=None, float_precision="round_trip").values

    SC = Connectivity(
        weights=weights,
        tract_lengths=lengths${'' if _length_factor == 1.0 else f' * {_length_factor!r}'},
        speed=np.array([${experiment.network.conduction_speed.value}]),
        **{field: np.asarray(values) for field, values in ${repr(_node_fields)}.items()},
    )
    SC.configure()

    return SC

if __name__ == "__main__":
    # Parse the command-line arguments
    parser = argparse.ArgumentParser(
        description="Run TVB simulator with custom weights and lengths."
    )

    parser.add_argument(
        "--fweights",
        type=str,
        ${f"default={fweights}" if fweights else "required=True"},
        help="Path to the CSV file containing the weights matrix.",
    )
    parser.add_argument(
        "--flengths",
        type=str,
        ${f"default={flengths}" if flengths else "required=True"},
        help="Path to the CSV file containing the tract lengths matrix.",
    )
    parser.add_argument(
        "--simulation_length",
        type=float,
        default=${settle['total_duration']},
        help="Total integrated length: the measured duration plus any declared settle.",
    )
    args = parser.parse_args()

    from pathlib import Path

    from tvbo.run.results.build import experiment_result

    recorded = run_experiment(load_connectivity(args.fweights, args.flengths), simulation_length=args.simulation_length)
    results = experiment_result(recorded | ${repr(stated_labels(experiment))})
    print(results)
    results.export(Path(__file__).parent / "derivatives")
    print(f"BIDS output: {Path(__file__).parent / 'derivatives'}")
