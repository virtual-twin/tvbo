"""Numbers that reach tvbo as text, from the ontology, a LEMS file or a record, are read and never run as Python."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tvbo.ontology import owl
from tvbo.templates.tvboptim.utils import kernel_sample_count


@pytest.fixture
def acting(tmp_path):
    """A text that leaves a file behind when it is run, and that file."""
    trace = tmp_path / "ran"
    return f"__import__('pathlib').Path({str(trace)!r}).write_text('1')", trace


class _Values(list):
    """An annotation's values, as owlready2 holds them."""

    def first(self):
        return self[0] if self else None


def _variable(state_range):
    return SimpleNamespace(is_a=[], range=_Values(), stateVariableRange=_Values([state_range]), defaultValue=_Values())


@pytest.mark.parametrize(("text", "number"), [("3", 3), ("-1.", -1.0), ("pi * 2.0", 2 * np.pi), ("1/4", 0.25)])
def test_a_number_is_read_as_written_or_from_constant_arithmetic(text, number):
    read = owl.read_number(text)
    assert read == pytest.approx(number) and type(read) is type(number)


def test_a_state_range_is_read_as_numbers():
    assert owl.get_range(_variable("lo=0.0, hi=pi * 2.0")) == pytest.approx((0.0, 2 * np.pi))


def test_a_state_range_is_never_run(acting):
    text, trace = acting
    with pytest.raises(ValueError, match="not a mathematical expression"):
        owl.get_range(_variable(text))
    assert not trace.exists()


def test_a_value_annotation_is_never_run(acting, monkeypatch):
    text, trace = acting
    annotations = [SimpleNamespace(python_name="value"), SimpleNamespace(python_name="defaultValue")]
    monkeypatch.setattr(owl, "onto", SimpleNamespace(annotation_properties=lambda: annotations))
    monkeypatch.setattr(owl, "get_object_properties", lambda cls: [])
    held = owl.get_class_properties(SimpleNamespace(label=_Values(["x"]), value=[text], defaultValue=["0.5"]))
    assert held["annotation_properties"] == {"value": text, "defaultValue": 0.5}
    assert not trace.exists()


def _lems_model(value):
    constant = SimpleNamespace(symbol="a", value=value, numeric_value=None, dimension="lo=0.0, hi=1.0")
    dynamics = SimpleNamespace(state_variables={}, derived_variables={}, time_derivatives=[])
    derivatives = SimpleNamespace(constants={"a": constant}, exposures={}, dynamics=dynamics)
    return SimpleNamespace(description="", component_types={"derivatives": derivatives})


def test_a_lems_constant_is_read_and_never_run(acting):
    pytest.importorskip("lems")
    from tvbo.parse.lems_loader import lems_model_info

    text, trace = acting
    assert lems_model_info(_lems_model("3.25"))["parameters"]["a"]["value"] == 3.25
    with pytest.raises(ValueError, match="not a mathematical expression"):
        lems_model_info(_lems_model(text))
    assert not trace.exists()


def _count(n, value, **arguments):
    declared = {name: SimpleNamespace(value=v) for name, v in {"k": 4, **arguments}.items()}
    kernel = SimpleNamespace(arguments=declared, time_range=SimpleNamespace(n=n))
    return kernel_sample_count("hrf", {"k": SimpleNamespace(value=value)}, {"hrf": kernel})


def test_a_kernels_sample_count_never_runs_its_expression_or_an_argument(acting):
    text, trace = acting
    assert _count("2*k", "8", kind="gamma") == 16
    with pytest.raises(ValueError, match="reads k, which holds text"):
        _count("2*k", text)
    with pytest.raises(ValueError, match="not a mathematical expression|not an expression"):
        _count(text, 8)
    assert not trace.exists()
