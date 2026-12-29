"""Regression tests for ``tvbo.specify.sources.yaml_loader``.

Covers the two YAML extensions the wrapper adds on top of LinkML's ``DupCheckYamlLoader``: standard merge keys (``<<: *anchor``) and ``!include`` directives, with file-local anchor scope.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from tvbo.specify.sources import yaml_loader


def _write(path: Path, content: str) -> Path:
    path.write_text(textwrap.dedent(content))
    return path


def test_anchors_and_aliases_round_trip(tmp_path: Path) -> None:
    yaml_file = _write(
        tmp_path / "a.yaml",
        """
        defaults: &defaults
          a: 1
          b: 2
        echo: *defaults
    """,
    )
    result = yaml_loader.load_as_dict(yaml_file)
    assert result["defaults"] == {"a": 1, "b": 2}
    assert result["echo"] == {"a": 1, "b": 2}


def test_merge_keys_expand_with_overrides(tmp_path: Path) -> None:
    yaml_file = _write(
        tmp_path / "a.yaml",
        """
        defaults: &defaults
          a: 1
          b: 2
        override:
          <<: *defaults
          b: 99
          c: 3
    """,
    )
    result = yaml_loader.load_as_dict(yaml_file)
    assert result["override"] == {"a": 1, "b": 99, "c": 3}


def test_explicit_duplicate_keys_still_rejected(tmp_path: Path) -> None:
    yaml_file = _write(tmp_path / "a.yaml", "a: 1\na: 2\n")
    with pytest.raises(ValueError, match="Duplicate key"):
        yaml_loader.load_as_dict(yaml_file)


def test_include_substitutes_external_file(tmp_path: Path) -> None:
    _write(
        tmp_path / "frag.yaml",
        """
        name: Fragment
        value: 42
    """,
    )
    main = _write(
        tmp_path / "main.yaml",
        """
        wrapper: !include frag.yaml
    """,
    )
    result = yaml_loader.load_as_dict(main)
    assert result["wrapper"] == {"name": "Fragment", "value": 42}


def test_include_resolves_relative_to_source_file(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    _write(sub / "child.yaml", "id: child\n")
    main = _write(
        tmp_path / "main.yaml",
        """
        nested: !include sub/child.yaml
    """,
    )
    result = yaml_loader.load_as_dict(main)
    assert result["nested"] == {"id": "child"}


def test_anchor_scope_is_file_local_across_include(tmp_path: Path) -> None:
    _write(tmp_path / "frag.yaml", "x: *defaults\n")
    main = _write(
        tmp_path / "main.yaml",
        """
        defaults: &defaults
          a: 1
        included: !include frag.yaml
    """,
    )
    with pytest.raises(yaml.YAMLError):
        # Anchor &defaults is defined in main; *defaults inside frag.yaml must NOT resolve. Expect a YAML composer error.
        yaml_loader.load_as_dict(main)


def test_nested_includes(tmp_path: Path) -> None:
    _write(tmp_path / "inner.yaml", "value: 7\n")
    _write(tmp_path / "middle.yaml", "deeper: !include inner.yaml\n")
    main = _write(tmp_path / "main.yaml", "wrap: !include middle.yaml\n")
    result = yaml_loader.load_as_dict(main)
    assert result["wrap"] == {"deeper": {"value": 7}}


def test_loads_accepts_yaml_string(tmp_path: Path) -> None:
    yaml_text = textwrap.dedent("""
        defaults: &d
          x: 1
        echo:
          <<: *d
          y: 2
    """)
    result = yaml_loader.load_as_dict(yaml_text)
    assert result["echo"] == {"x": 1, "y": 2}


def test_long_yaml_string_is_not_mistaken_for_path() -> None:
    # Some callers pass full YAML content as a string (e.g. yaml.safe_dump of an in-memory dict). Must not trigger Path.exists() / OSError.
    long_text = "data:\n" + "\n".join(f"  key_{i}: {i}" for i in range(500))
    result = yaml_loader.load_as_dict(long_text)
    assert result["data"]["key_0"] == 0
    assert result["data"]["key_499"] == 499


def test_missing_include_raises_filenotfound(tmp_path: Path) -> None:
    main = _write(tmp_path / "main.yaml", "broken: !include does_not_exist.yaml\n")
    with pytest.raises(FileNotFoundError):
        yaml_loader.load_as_dict(main)


def test_study_from_file_materialises_an_included_experiment(tmp_path: Path) -> None:
    """A modular (`!include`-split) study loads and materialises like a monolithic one.

    ``SimulationStudy.from_file`` keeps the raw experiment dicts (``_raw_experiments``) so ``get_experiment`` can re-materialise through the iri-aware ``from_string`` path. Both the datamodel load AND that raw extraction must go through ``yaml_loader`` — a plain ``yaml.safe_load`` chokes on the ``!include`` tag, silently emptying ``_raw_experiments`` and dropping every experiment to the iri-unaware fallback. This guards that harmonisation.
    """
    import tvbo

    _write(
        tmp_path / "dyn.yaml",
        """
        name: Osc
        system_type: continuous
        output: [x]
        parameters: {a: {value: 1.0}}
        state_variables: {x: {equation: {rhs: '-a*x'}, initial_value: 0.1}}
    """,
    )
    study_yaml = _write(
        tmp_path / "Study.yaml",
        """
        key: T
        experiments:
          - id: 1
            label: e1
            dynamics: !include dyn.yaml
            network: {number_of_nodes: 1}
            integration: {method: heun, step_size: 0.1, duration: 1.0, transient_time: 0.0, unit: s}
    """,
    )

    study = tvbo.SimulationStudy.from_file(str(study_yaml))
    # The included experiment is captured (not emptied by a safe_load choke on !include)...
    assert list(getattr(study, "_raw_experiments", {})) == [1]
    # ...and materialises with the `!include`d Dynamics fully resolved.
    exp = study.get_experiment(1)
    assert exp.dynamics.name == "Osc"


def test_include_merges_into_a_mapping(tmp_path: Path) -> None:
    """An `!include`d fragment merges alongside a mapping's own keys and other anchors.

    Without this the two idioms do not compose — a fragment can only *replace* a whole slot — so every consumer of a partial fragment (a haemodynamic cascade shared by two models) has to copy it. Explicit keys must still win over merged ones, and an earlier merge over a later one, exactly as with plain anchors.
    """
    _write(
        tmp_path / "frag.yaml",
        """
        z: {rhs: 'a - z'}
        f: {rhs: 'z'}
        shared: from_fragment
    """,
    )
    main = _write(
        tmp_path / "main.yaml",
        """
        base: &base
          shared: from_anchor
          only_in_base: 1
        solo:
          <<: !include frag.yaml
          phi: {rhs: 'w'}
          z: {rhs: 'overridden'}
        combined:
          <<: [*base, !include frag.yaml]
    """,
    )
    data = yaml_loader.load_as_dict(main)

    assert set(data["solo"]) == {"z", "f", "shared", "phi"}
    assert data["solo"]["f"] == {"rhs": "z"}
    assert data["solo"]["z"] == {"rhs": "overridden"}  # explicit beats merged
    assert data["combined"]["only_in_base"] == 1
    assert data["combined"]["f"] == {"rhs": "z"}
    assert data["combined"]["shared"] == "from_anchor"  # earlier merge wins


def test_merged_include_anchors_stay_file_local(tmp_path: Path) -> None:
    """A merged fragment's anchors resolve inside the fragment and do not leak out."""
    _write(
        tmp_path / "frag.yaml",
        """
        one: &shape {rhs: 'x'}
        two: *shape
    """,
    )
    main = _write(
        tmp_path / "main.yaml",
        """
        block:
          <<: !include frag.yaml
    """,
    )
    assert yaml_loader.load_as_dict(main)["block"] == {"one": {"rhs": "x"}, "two": {"rhs": "x"}}


def test_merged_include_must_hold_a_mapping(tmp_path: Path) -> None:
    _write(tmp_path / "frag.yaml", "- 1\n- 2\n")
    main = _write(tmp_path / "main.yaml", "block:\n  <<: !include frag.yaml\n")
    with pytest.raises(Exception, match="must hold a mapping"):
        yaml_loader.load_as_dict(main)


def test_a_merged_fragment_reads_its_own_includes_from_its_own_directory(tmp_path: Path) -> None:
    """A fragment merged with `<<: !include` may itself include, merged or plain, and its paths mean what they mean in the fragment.

    The fragment is spliced into the parent as nodes and built by the parent's loader, so unless its includes are settled first a merged one is refused and a plain one is read against the parent's directory. The decoy beside the parent is the file the plain include must not pick up.
    """
    spec = tmp_path / "spec"
    (spec / "deep").mkdir(parents=True)
    _write(spec / "deep" / "base.yaml", "number_of_nodes: 3\n")
    _write(spec / "deep" / "ref.yaml", "cohort: inner\n")
    _write(spec / "ref.yaml", "cohort: middle\n")
    _write(tmp_path / "ref.yaml", "cohort: decoy\n")
    _write(
        spec / "network.yaml",
        """
        <<: !include deep/base.yaml
        label: individual
        plain: !include ref.yaml
        merged: {<<: !include deep/ref.yaml, output: weight}
        listed: [&shared {<<: !include ref.yaml, output: length}, *shared]
    """,
    )
    root = _write(tmp_path / "root.yaml", "network:\n  <<: !include spec/network.yaml\n  descriptor: SC\n")

    network = yaml_loader.load_as_dict(root)["network"]

    assert network["number_of_nodes"] == 3 and network["label"] == "individual" and network["descriptor"] == "SC"
    assert network["plain"] == {"cohort": "middle"}
    assert network["merged"] == {"cohort": "inner", "output": "weight"}
    assert network["listed"] == [{"cohort": "middle", "output": "length"}] * 2
    assert network == {**yaml_loader.load_as_dict(spec / "network.yaml"), "descriptor": "SC"}


def test_included_file_envelope_is_dropped_on_both_include_forms(tmp_path: Path) -> None:
    """`tvbo_class` / `schema_version` annotate the fragment's FILE, not the parent object.

    Every serialized TVBO artifact carries them, so splicing one into a parent slot — a Network sidecar into a study's `network:`, a Dynamics into `dynamics:` — would otherwise hand the parent class two keys that are slots of nothing. Both include forms strip them.
    Reading the file for its own sake keeps them, because that is how a caller learns which class to construct.
    """
    frag = _write(
        tmp_path / "frag.yaml",
        """
        tvbo_class: tvbo:Network
        schema_version: tvb-datamodel/0.7.0
        number_of_nodes: 3
    """,
    )
    merged = _write(
        tmp_path / "merged.yaml",
        """
        network:
          <<: !include frag.yaml
          descriptor: SC
    """,
    )
    spliced = _write(tmp_path / "spliced.yaml", "network: !include frag.yaml\n")
    assert yaml_loader.load_as_dict(merged)["network"] == {"number_of_nodes": 3, "descriptor": "SC"}
    assert yaml_loader.load_as_dict(spliced)["network"] == {"number_of_nodes": 3}
    assert "tvbo_class" in yaml_loader.load_as_dict(frag)


SHARED_FRAGMENTS = {
    "desc-io_parameter.yaml": ("Parameter", "value: 0.32\ndescription: external input\n"),
    "desc-gating_stateVariable.yaml": ("StateVariable", "initial_value: 0.3\ndomain: {lo: 0.0, hi: 1.0}\n"),
    "desc-noise_noise.yaml": ("Noise", "additive: true\nparameters:\n  sigma: {value: 0.01}\n"),
    "desc-tuning_algorithm.yaml": ("Algorithm", "type: fic\nhyperparameters:\n  - {name: eta, value: 0.1}\n"),
}
"""A parameter, a state variable, a noise and an algorithm, each a fragment a study shares between experiments, by file name: the class its envelope declares and its body."""

SHARING_EXPERIMENT = """\
id: 1
dynamics:
  iri: tvbo:models/ReducedWongWang
  parameters:
    I_o: !include desc-io_parameter.yaml
  state_variables:
    S: !include desc-gating_stateVariable.yaml
integration:
  method: Heun
  step_size: 0.1
  duration: 10.0
  noise: !include desc-noise_noise.yaml
algorithms:
  fic:
    <<: !include desc-tuning_algorithm.yaml
    n_iterations: 2
"""
"""An experiment that includes each of :data:`SHARED_FRAGMENTS` as a slot's value, and the algorithm merged with ``<<:``."""


def test_a_shared_fragment_loads_with_its_envelope_as_without_it(tmp_path: Path) -> None:
    """A fragment named for its class carries the envelope that says so; the experiment including it is the one the bare mapping gives."""
    from tvbo import SimulationExperiment

    loaded = []
    for envelope in (True, False):
        folder = tmp_path / str(envelope)
        folder.mkdir()
        for name, (cls, body) in SHARED_FRAGMENTS.items():
            (folder / name).write_text((f"tvbo_class: tvbo:{cls}\n" if envelope else "") + body)
        (folder / "exp-1_experiment.yaml").write_text(SHARING_EXPERIMENT)
        loaded.append(SimulationExperiment.from_file(str(folder / "exp-1_experiment.yaml")).model_dump())
    assert loaded[0] == loaded[1]
    assert loaded[0]["dynamics"]["parameters"]["I_o"]["value"] == 0.32
    assert loaded[0]["algorithms"]["fic"]["n_iterations"] == 2


def test_document_root_envelope_never_reaches_the_target_class(tmp_path: Path) -> None:
    """A file may name its own class; that declaration is not a slot of it.

    `tvbo validate schema` and friends dispatch on the root `tvbo_class`, so a study or dynamics file that carries one must still construct. `load` strips the envelope;
    `load_as_dict` keeps it for the dispatch itself.
    """
    from tvbo.specify.datamodel import SimulationStudy

    doc = _write(
        tmp_path / "study.yaml",
        """
        tvbo_class: tvbo:SimulationStudy
        schema_version: tvb-datamodel/0.7.0
        key: Probe
        title: probe study
    """,
    )
    assert yaml_loader.load(doc, SimulationStudy).key == "Probe"
    assert yaml_loader.load_as_dict(doc)["tvbo_class"] == "tvbo:SimulationStudy"


def test_scalar_with_unit_splits_into_the_two_slots(tmp_path: Path) -> None:
    """A quantity written as one string reaches the class as a number and a unit.

    The split is refused where the tail is not a curated unit, and where a unit is already declared beside the value: in both cases the string survives, so a contradiction is visible rather than silently resolved.
    """
    doc = _write(
        tmp_path / "params.yaml",
        """
        parameters:
          A: {name: A, value: 3.25 mV}
          B: {name: B, value: 22 mV}
          C: {name: C, value: 1.0 millivolt}
          D: {name: D, value: 3.25 mV, unit: ms}
          E: {name: E, value: 3 blorks}
          F: {name: F, value: alpha band}
    """,
    )
    params = yaml_loader.load_as_dict(doc)["parameters"]
    assert (params["A"]["value"], params["A"]["unit"]) == (3.25, "mV")
    assert (params["B"]["value"], params["B"]["unit"]) == (22, "mV")
    assert (params["C"]["value"], params["C"]["unit"]) == (1.0, "mV")
    assert (params["D"]["value"], params["D"]["unit"]) == ("3.25 mV", "ms")
    assert params["E"]["value"] == "3 blorks" and "unit" not in params["E"]
    assert params["F"]["value"] == "alpha band" and "unit" not in params["F"]
