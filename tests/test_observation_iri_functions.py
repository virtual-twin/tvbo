"""A curated observation model referenced by `iri` merges its helper functions.

An observation model whose pipeline calls helper functions by name (an HRF kernel, a downsample, a strided convolution) ships those functions in a `functions:` block.
`Observation` has no `functions` slot — codegen reads them from `experiment.functions` — so `fill_curated_observation` adds them to the experiment's functions. Without that, the pipeline's `function:` refs resolve to nothing and the step degrades to a passthrough.
"""

from tvbo.specify import datamodel as dm
from tvbo.specify.elaboration.observations import fill_curated_observation


def test_bold_tvb_pipeline_steps_are_function_calls():
    """Merged pipeline steps are FunctionCall (they may reference a function by name)."""
    obs = dm.Observation(name="bold", iri="tvbo:BOLD_TVB", source=["S_e"])
    fill_curated_observation(obs, {})
    assert obs.pipeline, "curated pipeline was not merged"
    assert all(isinstance(s, dm.FunctionCall) for s in obs.pipeline)


def test_strided_model_merges_helper_functions():
    """BOLD_HRF_strided ships strided_hrf + HRF helpers; they join the functions."""
    obs = dm.Observation(name="bold", iri="tvbo:BOLD_HRF_strided", source=["S_e"])
    functions: dict = {}
    fill_curated_observation(obs, functions)

    assert "strided_hrf" in functions, "the fused strided convolution function must merge"
    for helper in ("hrf_kernel", "subsample", "strided_hrf"):
        assert helper in functions, f"pipeline calls {helper} by name; it must merge"
    assert all(isinstance(f, dm.Function) for f in functions.values())

    # The pipeline references strided_hrf, so the fusion actually reaches codegen.
    names = [getattr(s, "function", None) or getattr(s, "name", None) for s in obs.pipeline]
    assert "strided_hrf" in names


def test_a_curated_function_does_not_override_a_declared_one():
    """A function the experiment declares wins."""
    sentinel = dm.Function(name="hrf_kernel", description="experiment override")
    functions = {"hrf_kernel": sentinel}
    obs = dm.Observation(name="bold", iri="tvbo:BOLD_HRF_strided", source=["S_e"])
    fill_curated_observation(obs, functions)
    assert functions["hrf_kernel"] is sentinel, "curated helper must not clobber an existing one"


def test_experiment_with_no_functions_merges_and_renders(tmp_path):
    """An experiment with no `functions:` block that references a curated model still renders: `elaborate()` merges the model's helpers as a plain dict of typed members, which `dict(experiment.functions)` in codegen reads. Guards that regression end to end."""
    from tvbo.specify.datamodel import SimulationExperiment

    spec = tmp_path / "no_funcs.yaml"
    spec.write_text(
        "id: 999\n"
        "label: none-functions iri test\n"
        "dynamics: {name: Generic2dOscillator, iri: tvbo:Generic2dOscillator}\n"
        "integration: {duration: 2000, step_size: 4.0, transient_time: 0.0}\n"
        "observations:\n"
        "  bold: {iri: tvbo:BOLD_HRF_strided, source: [V]}\n"
    )
    e = SimulationExperiment.from_file(str(spec))
    functions = e.elaborate().functions

    assert isinstance(functions, dict), "merged functions must be a plain dict"
    assert "strided_hrf" in functions and "hrf_kernel" in functions

    code = e.render(format="tvboptim")
    import ast

    ast.parse(code)
    assert "def strided_hrf" in code and "tensordot" in code
