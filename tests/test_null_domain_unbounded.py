"""A record writes ``null`` for exactly the slots its recipe wrote as null over a curated value or an override set to none over a value, and leaves every other empty slot out.

The curated ``ReducedWongWang`` bounds ``w`` to [0, 1] and ``FastLinearCoupling`` bounds ``G`` to [0, 10]. An experiment that names them by ``iri`` and declares ``domain: null`` takes ``w`` and ``G`` unbounded; one that leaves ``domain`` out keeps the curated bound. A kit freezes the experiment to YAML and renders the frozen file, so the null has to survive the record, or the frozen ``iri`` merges the curated bound back and the fit clips the parameter to it, with a zero gradient once it passes a bound. A network JAX rebuilds from its pytree is built from its record too. A slot that holds ``None`` for any other reason, passed so by code or set so for a while and restored, is no null the recipe wrote, and is left out as before; and no document can state a null by writing the key the loader carries them under.
"""

from __future__ import annotations

import copy

import pytest
import yaml

from tvbo import Dynamics, Network, SimulationExperiment
from tvbo.cli.workflow import _freeze_spec_yaml
from tvbo.run.provenance import _as_mapping, build_provenance
from tvbo.run.study import apply_overrides
from tvbo.utils import to_yaml

FIT = """
id: 1
dynamics:
  iri: tvbo:models/ReducedWongWang
  parameters:
    w: {value: 0.6DOMAIN}
network:
  number_of_nodes: 1
  nodes: [{id: 0, label: r0}]
  edges: []
integration: {method: euler, step_size: 0.1, duration: 4.0, unit: ms}
functions:
  squared_mean: {source_code: "jnp.mean(x ** 2)", arguments: {x: {}}}
observations:
  mean_S: {source: [S], aggregation: mean}
optimizations:
  fit:
    loss: {function: squared_mean, arguments: {x: {value: observations.mean_S.data}}}
    free_parameters: [{parameter: ReducedWongWang.w}]
    algorithm: adam
    learning_rate: 0.01
    max_iterations: 2
"""
"""A fit of ``w`` of the curated model, with ``DOMAIN`` standing for what the recipe declares beside its value."""

SCALED = """
  scaled:
    equation: {rhs: "x / s"}
    arguments: {x: {}, s: {used: {experiment: 2, output: s}}}"""
"""A function whose argument reads another run's output through ``used:``, which a run or a render holds as the argument's value while it runs."""

NETWORK = """
id: 1
dynamics:
  iri: tvbo:models/ReducedWongWang
  parameters:
    w: {value: 0.6, domain: null}
network:
  number_of_nodes: 2
  nodes: [{id: 0, label: r0}, {id: 1, label: r1}]
  edges:
    - {source: 0, target: 1, parameters: {weight: {value: 1.0}}}
    - {source: 1, target: 0, parameters: {weight: {value: 1.0}}}
  coupling:
    c_glob:
      iri: tvbo:coupling_functions/FastLinearCoupling
      parameters:
        G: {value: 0.5, domain: null}
integration: {method: euler, step_size: 0.1, duration: 4.0, unit: ms}
"""
"""Exp 1 of the Pille2026 replication in small: ``w`` of the curated model and ``G`` of the curated coupling declared without a domain."""


def _marked(experiment: SimulationExperiment) -> str:
    """The line of the rendered tvboptim script that marks ``w`` as fitted."""
    code = experiment.render_code("tvboptim")
    return next(line.strip() for line in code.splitlines() if line.strip().startswith("init_state.dynamics.w ="))


def _read_back(experiment: SimulationExperiment, tmp_path) -> SimulationExperiment:
    """*experiment* written as its record and read back, as a kit freezes it and a job loads it."""
    path = tmp_path / "experiment.yaml"
    to_yaml(experiment, str(path))
    return SimulationExperiment.from_file(str(path))


def _domains(experiment: SimulationExperiment) -> tuple:
    """The domains of ``w`` and ``G``."""
    return experiment.dynamics.parameters["w"].domain, experiment.network.coupling["c_glob"].parameters["G"].domain


def _nulls(text: str) -> list[str]:
    """The lines of a YAML document that write a slot as ``null``."""
    return [line.strip() for line in text.splitlines() if line.rstrip().endswith(": null")]


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("read_back", [False, True], ids=["declared", "read-back"])
def test_a_parameter_declared_without_a_domain_is_fitted_unbounded(tmp_path, read_back):
    pytest.importorskip("tvboptim")
    experiment = SimulationExperiment.from_string(FIT.replace("DOMAIN", ", domain: null"))
    if read_back:
        experiment = _read_back(experiment, tmp_path)
    assert experiment.dynamics.parameters["w"].domain is None
    assert _marked(experiment) == "init_state.dynamics.w = Parameter(init_state.dynamics.w)"


@pytest.mark.backend_tvboptim
@pytest.mark.parametrize("read_back", [False, True], ids=["declared", "read-back"])
def test_a_parameter_that_leaves_its_domain_out_keeps_the_curated_bound(tmp_path, read_back):
    pytest.importorskip("tvboptim")
    experiment = SimulationExperiment.from_string(FIT.replace("DOMAIN", ""))
    if read_back:
        experiment = _read_back(experiment, tmp_path)
    assert _marked(experiment) == "init_state.dynamics.w = BoundedParameter("


def test_a_kit_s_frozen_spec_states_the_nulls_and_reads_back_unbounded(tmp_path):
    experiment = SimulationExperiment.from_string(NETWORK)
    spec_dir = tmp_path / "spec"
    spec_dir.mkdir()
    (spec_dir / "experiment.yaml").write_text(_freeze_spec_yaml(experiment, spec_dir, workflow_spec={"chunk": 2}))
    assert _domains(SimulationExperiment.from_file(str(spec_dir / "experiment.yaml"))) == (None, None)
    assert _nulls(experiment.to_yaml()) == ["domain: null", "domain: null"], (
        "the freeze sets the experiment's workflow back unwritten"
    )


def test_a_copy_states_the_null_and_a_value_set_on_the_slot_is_written_instead(tmp_path):
    experiment = SimulationExperiment.from_string(NETWORK)
    assert "domain: null" in to_yaml(experiment.dynamics.parameters["w"].model_copy())
    assert _domains(_read_back(copy.deepcopy(experiment), tmp_path)) == (None, None)
    apply_overrides(experiment, [("dynamics.parameters.w.domain", {"lo": 0.0, "hi": 2.0})])
    assert _domains(_read_back(experiment, tmp_path))[0].hi == 2.0


def test_a_model_built_in_python_writes_no_null():
    model = Dynamics(name="M")
    model.add_parameter("a", value=1.0)
    model.add_state_variable("x", "-a*x")
    model.add_derived_variable("y", "2*x")
    assert _nulls(model.to_yaml()) == []


def test_a_provenance_sidecar_holds_no_empty_slot(tmp_path):
    container = tmp_path / "result.h5"
    container.write_bytes(b"")

    def holds_none(value) -> bool:
        if isinstance(value, dict):
            return any(holds_none(v) for v in value.values())
        if isinstance(value, list):
            return any(holds_none(v) for v in value)
        return value is None

    assert not holds_none(_as_mapping(build_provenance(container=container, produced_by="tvbo:experiments/1")))


def test_an_experiment_written_after_its_arguments_were_bound_states_no_value_beside_the_reference(tmp_path, monkeypatch):
    from tvbo.run.analysis import analysis_io

    monkeypatch.setattr(analysis_io, "argument_value", lambda *args, **kwargs: 2.0)
    experiment = SimulationExperiment.from_string(FIT.replace("DOMAIN", "").replace("functions:", "functions:" + SCALED, 1))
    with experiment.arguments_bound(tmp_path):
        assert experiment.functions["scaled"].arguments["s"].value == 2.0
    assert _nulls(experiment.to_yaml()) == []


def test_a_network_read_from_a_sidecar_writes_no_data_file(tmp_path):
    sidecar = tmp_path / "network.yaml"
    nodes = [{"id": 0, "label": "a"}, {"id": 1, "label": "b"}]
    edges = [{"source": 0, "target": 1, "parameters": {"weight": {"value": 1.0}}}]
    sidecar.write_text(yaml.safe_dump({"number_of_nodes": 2, "nodes": nodes, "edges": edges}))
    assert "data_file" not in Network.from_file(str(sidecar)).to_yaml()


def test_a_slot_an_override_sets_to_null_over_a_curated_value_reads_back_null(tmp_path):
    experiment = SimulationExperiment.from_string(FIT.replace("DOMAIN", ""))
    apply_overrides(experiment, [("dynamics.parameters.w.domain", None)])
    assert _read_back(experiment, tmp_path).dynamics.parameters["w"].domain is None


def test_a_network_rebuilt_from_its_pytree_states_the_null():
    jax = pytest.importorskip("jax")
    network = SimulationExperiment.from_string(NETWORK).network
    leaves, tree = jax.tree_util.tree_flatten(network)
    assert jax.tree_util.tree_unflatten(tree, leaves).coupling["c_glob"].parameters["G"].domain is None


@pytest.mark.parametrize("written", [["description"], 5], ids=["slots", "number"])
def test_a_document_cannot_state_a_null_by_the_loader_s_key(written):
    with pytest.raises(ValueError, match=r"Dynamics has no key '_stated_nulls'"):
        Dynamics(name="X", _stated_nulls=written)


@pytest.mark.parametrize(
    "cls_name, slot, held",
    [
        ("StudyLayout", "templates", ("StudyTemplate", True)),
        ("Network", "coupling", ("Coupling", True)),
        ("Network", "node_selection", ("NodeSelection", False)),
        ("Parameter", "value", (None, False)),
    ],
)
def test_the_record_class_a_slot_holds_is_read_through_a_union_of_member_types(cls_name, slot, held):
    from tvbo.specify.datamodel.dialect import slot_record

    record, keyed = slot_record(cls_name, slot)
    assert (getattr(record, "__name__", None), keyed) == held


def test_the_pytree_printer_shows_a_network_s_arrays_and_not_its_stated_nulls():
    jnp = pytest.importorskip("jax.numpy")
    from tvbo.utils import format_pytree_as_string

    network = SimulationExperiment.from_string(NETWORK).network
    G = network.coupling["c_glob"].parameters["G"]
    object.__setattr__(network, "_arrays", {"weight": jnp.ones((2, 2))})
    printed = format_pytree_as_string(network, show_numerical_only=False) + format_pytree_as_string(
        G, show_numerical_only=False
    )
    assert "_arrays" in printed and "weight" in printed
    assert "_stated_nulls" not in printed


def test_a_network_rebuilt_from_its_pytree_has_the_treedef_it_was_flattened_with():
    """A null an override set on a record no ``iri`` names is restated by the rebuild, so JAX maps a network and its gradient together."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    written = NETWORK.replace(
        "      iri: tvbo:coupling_functions/FastLinearCoupling\n      parameters:\n        G: {value: 0.5, domain: null}",
        '      pre_expression: {rhs: "x_j"}\n      parameters:\n        G: {value: 0.5, domain: {lo: 0.0, hi: 3.0}}',
    )
    assert written != NETWORK
    experiment = SimulationExperiment.from_string(written)
    apply_overrides(experiment, [("network.coupling.c_glob.parameters.G.domain", None)])
    network = experiment.network
    leaves, tree = jax.tree_util.tree_flatten(network)
    assert jax.tree_util.tree_flatten(jax.tree_util.tree_unflatten(tree, leaves))[1] == tree
    object.__setattr__(network, "_arrays", {"weight": jnp.ones((2, 2))})
    gradient = jax.grad(lambda n: jnp.sum(n._arrays["weight"]))(network)
    stepped = jax.tree_util.tree_map(lambda p, d: p - 0.1 * d, network, gradient)
    assert stepped.coupling["c_glob"].parameters["G"].domain is None


def test_an_observation_settled_from_its_curated_model_keeps_the_null_its_recipe_states():
    experiment = SimulationExperiment.from_string(
        NETWORK + "observations:\n  meg:\n    iri: tvbo:observation_models/meg\n    label: null\n"
    )
    assert experiment.observations["meg"].label is None
    assert yaml.safe_load(experiment.to_yaml())["observations"]["meg"]["label"] is None


def test_a_network_that_states_a_null_of_its_own_is_rebuilt_from_its_pytree():
    jax = pytest.importorskip("jax")
    from tvbo.specify.datamodel.dialect import stated_nulls

    experiment = SimulationExperiment.from_string(NETWORK.replace("network:\n", "network:\n  description: hello\n", 1))
    apply_overrides(experiment, [("network.description", None)])
    leaves, tree = jax.tree_util.tree_flatten(experiment.network)
    rebuilt = jax.tree_util.tree_unflatten(tree, leaves)
    assert stated_nulls(rebuilt) == {"description"} and jax.tree_util.tree_flatten(rebuilt)[1] == tree


def test_a_connectome_is_rebuilt_from_its_pytree_stating_the_nulls_of_its_schema_class():
    jax = pytest.importorskip("jax")
    from tvbo.classes.network import Connectome
    from tvbo.specify.datamodel.dialect import state_nulls, stated_nulls

    coupling = {"c": {"pre_expression": {"rhs": "x_j"}, "parameters": {"G": {"value": 0.5, "domain": {"lo": 0.0, "hi": 3.0}}}}}
    connectome = Connectome(
        number_of_nodes=2,
        nodes=[{"id": 0, "label": "a"}, {"id": 1, "label": "b"}],
        edges=[{"source": 0, "target": 1, "parameters": {"weight": {"value": 1.0}}}],
        coupling=coupling,
    )
    G = connectome.coupling["c"].parameters["G"]
    G.domain = None
    state_nulls(G, {"domain"})
    leaves, tree = jax.tree_util.tree_flatten(connectome)
    rebuilt = jax.tree_util.tree_unflatten(tree, leaves)
    assert stated_nulls(rebuilt.coupling["c"].parameters["G"]) == {"domain"} and jax.tree_util.tree_flatten(rebuilt)[1] == tree
