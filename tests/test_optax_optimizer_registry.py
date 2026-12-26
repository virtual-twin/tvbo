"""An optimization stage names its optimizer as optax does, and may clip the gradient's global norm before each step.

- `algorithm` resolves any top-level optax optimizer (adabelief, rmsprop, ...), and a name optax has no optimizer for is refused when the code is generated, never replaced by another optimizer;
- a hyperparameter the optimizer does not take is refused the same way;
- `gradient_clip` chains `optax.clip_by_global_norm` before the optimizer, and absent it leaves the rendered code without any clipping.
"""

import sys

import numpy as np
import pytest

pytest.importorskip("optax")

import jax.numpy as jnp
import optax

from tvbo.specify.elaboration.optimization import optax_optimizer

_EXP = "tvbo/explore/database/experiments/RWW_BOLD_FC_Optimization.yaml"


@pytest.mark.parametrize("name", ["adabelief", "rmsprop", "adam", "sgd", "adamaxw"])
def test_an_optax_optimizer_resolves_by_its_name(name):
    params = {"w": jnp.asarray([1.0, -2.0])}
    grads = {"w": jnp.asarray([0.5, 0.5])}
    tx = optax_optimizer(name, 0.1)
    reference = getattr(optax, name)(learning_rate=0.1)
    updates, _ = tx.update(grads, tx.init(params), params)
    expected, _ = reference.update(grads, reference.init(params), params)
    np.testing.assert_array_equal(np.asarray(updates["w"]), np.asarray(expected["w"]))


@pytest.mark.parametrize("name", ["adabeleif", "clip_by_global_norm", "l2_loss", "chain", "_src"])
def test_a_name_that_is_no_optax_optimizer_is_refused(name):
    with pytest.raises(ValueError, match=rf"optimizer '{name}'.*no optimizer of that name"):
        optax_optimizer(name, 0.1)


def test_a_hyperparameter_the_optimizer_does_not_take_is_refused():
    with pytest.raises(ValueError, match=r"optimizer 'rmsprop' takes no hyperparameter 'b2'"):
        optax_optimizer("rmsprop", 0.1, b2=0.9)


def test_the_declared_hyperparameters_reach_the_optimizer():
    params, grads = {"w": jnp.asarray(1.0)}, {"w": jnp.asarray(0.3)}
    tx = optax_optimizer("rmsprop", 0.1, decay=0.5)
    reference = optax.rmsprop(learning_rate=0.1, decay=0.5)
    assert float(tx.update(grads, tx.init(params), params)[0]["w"]) == float(
        reference.update(grads, reference.init(params), params)[0]["w"]
    )


def test_the_gradient_is_clipped_to_its_global_norm_before_the_step():
    params = {"a": jnp.asarray([0.0, 0.0]), "b": jnp.asarray(0.0)}
    grads = {"a": jnp.asarray([3.0, 0.0]), "b": jnp.asarray(4.0)}
    tx = optax_optimizer("sgd", 1.0, gradient_clip=1.0)
    updates, _ = tx.update(grads, tx.init(params), params)
    np.testing.assert_allclose(np.asarray(updates["a"]), [-0.6, 0.0], rtol=1e-6)
    np.testing.assert_allclose(float(updates["b"]), -0.8, rtol=1e-6)


@pytest.mark.parametrize("clip", [0.0, -1.0])
def test_a_clip_that_is_not_positive_is_refused(clip):
    with pytest.raises(ValueError, match="gradient_clip"):
        optax_optimizer("adam", 0.1, gradient_clip=clip)


def _single_stage(algorithm="adam", hyperparameters=None, **slots):
    """The curated RWW fit cut to its global stage, with *algorithm*, *hyperparameters* and any further stage slots."""
    from tvbo.specify.datamodel import SimulationExperiment

    exp = SimulationExperiment.from_file(_EXP)
    stage = exp.optimizations["fc_fitting"].stages[0]
    stage.algorithm = algorithm
    stage.hyperparameters = hyperparameters or []
    for slot, value in slots.items():
        setattr(stage, slot, value)
    exp.optimizations["fc_fitting"].stages = [stage]
    return exp


def test_the_code_renders_without_optax_installed(monkeypatch):
    """Rendering needs no backend: without optax the optimizer is checked when the generated script builds it."""
    from tvbo.specify.datamodel import SimulationExperiment

    exp = SimulationExperiment.from_file(_EXP)
    monkeypatch.setitem(sys.modules, "optax", None)
    code = exp.render_code("tvboptim")
    assert "optax_optimizer(optimizer, learning_rate" in code


def test_an_unknown_algorithm_is_refused_when_the_code_is_generated():
    with pytest.raises(ValueError, match=r"optimization stage 'global_optimization'.*optimizer 'adabeleif'"):
        _single_stage("adabeleif").render_code("tvboptim")


def test_an_unknown_hyperparameter_is_refused_when_the_code_is_generated():
    from tvbo.specify.datamodel import Parameter

    with pytest.raises(ValueError, match=r"optimization stage 'global_optimization'.*takes no hyperparameter 'bogus'"):
        _single_stage("adabelief", [Parameter(name="bogus", value=1.0)]).render_code("tvboptim")


def test_the_generated_code_has_no_fallback_optimizer():
    code = _single_stage("adabelief").render_code("tvboptim")
    assert "optimizers.get(" not in code
    assert "optax_optimizer(" in code
    assert '"adabelief"' in code


def test_absent_a_clip_the_rendered_code_holds_no_clipping():
    code = _single_stage().render_code("tvboptim")
    assert "gradient_clip" not in code
    assert "clip_by_global_norm" not in code


def test_a_declared_clip_reaches_the_optimizer_of_its_stage():
    code = _single_stage(gradient_clip=0.5).render_code("tvboptim")
    assert "gradient_clip=0.5" in code


def test_a_clip_on_a_multi_stage_optimization_itself_is_refused_at_load():
    from tvbo.specify.datamodel import SimulationExperiment

    exp = SimulationExperiment.from_file(_EXP)
    exp.optimizations["fc_fitting"].gradient_clip = 1.0
    with pytest.raises(ValueError, match=r"optimization 'fc_fitting'.*gradient_clip.*each stage"):
        exp = exp.elaborate()
