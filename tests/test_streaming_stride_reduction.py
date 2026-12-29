"""Streaming stride reducer (``Observation.reduce: streaming`` over a pure decimation).

The simplest streamable pipeline keeps every ``k``-th sample of its source and drops the rest (``SubSampling(period=TR)``). Materialised it costs a whole trajectory to produce a ``1/k`` slice of it; folded into the integrator carry it costs only the slice. Because the reducer keeps exactly the samples the pipeline keeps, the streamed value is bit-identical rather than merely close. These tests pin:

* the resolver recognises a stride pipeline whether the stride is declared as a ``period`` (with the integration ``step_size``) or as an explicit ``step``, is opt-in, and leaves a non-stride pipeline to the BOLD path;
* the emitted reducer equals a from-scratch ``data[ds-1::ds]`` exactly, under ANY stride-aligned block decomposition (the ``prepare(reduce=...)`` path feeds blocks);
* ``streaming_post_eval_plan`` aligns its block size to the stride, so no write slot ever straddles a block boundary.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tvbo.generate.backends.tvboptim.axes import observation_dims
from tvbo.generate.backends.tvboptim.reductions import resolve_reduction, streaming_post_eval_plan
from tvbo.specify.datamodel import Argument, FunctionCall, Integrator, Observation
from tvbo.specify.elaboration.observation_axes import reduction_dims

from .reducer_harness import OBS_TEMPLATE, reducer_namespace


class _Exp:
    """Minimal experiment stub carrying the integration grid the resolver reads."""

    def __init__(self, step_size=0.0005):
        self.integration = Integrator(step_size=step_size)
        self.functions = {}
        self._source_file = None


def _stride_observation(period=0.72, step=None, reduce="streaming", name="SubSampling"):
    arguments = {}
    if period is not None:
        arguments["period"] = Argument(name="period", value=period)
    if step is not None:
        arguments["step"] = Argument(name="step", value=step)
    obs = Observation(
        name="bold_frames",
        source=["BOLD"],
        reduce=reduce,
        pipeline=[FunctionCall(callable={"name": name, "module": "tvbo.observations"}, arguments=arguments)],
    )
    return obs, _Exp()


# ── Resolver ────────────────────────────────────────────────────────────────────────────


def test_reduce_absent_keeps_the_post_scan_path():
    obs, exp = _stride_observation(reduce=None)
    assert resolve_reduction(obs, exp) is None


def test_period_and_step_size_give_the_stride():
    obs, exp = _stride_observation(period=0.72)
    red = resolve_reduction(obs, exp)
    assert red["kind"] == "stride"
    assert red["source"] == "BOLD"
    assert red["ds_steps"] == 1440  # 0.72 s / 0.0005 s


def test_explicit_step_is_honoured_without_a_period():
    obs, exp = _stride_observation(period=None, step=64)
    assert resolve_reduction(obs, exp)["ds_steps"] == 64


def test_predicate_call_without_experiment_is_side_effect_free_and_truthy():
    obs, _ = _stride_observation()
    red = resolve_reduction(obs)  # the "is this streaming?" predicate — no experiment
    assert red is not None and red["kind"] == "stride"


def test_non_stride_pipeline_falls_through_to_the_bold_path():
    # An unrecognised pipeline must NOT be silently treated as a stride: it falls through, and the BOLD resolver's error names what a streaming pipeline needs.
    obs, exp = _stride_observation(name="compute_metastability")
    with pytest.raises(ValueError, match="HRF kernel generator"):
        resolve_reduction(obs, exp)


def test_post_eval_plan_aligns_the_block_to_the_stride():
    obs, exp = _stride_observation(period=0.72)
    exp.observations = {"bold_frames": obs}
    plan = streaming_post_eval_plan(exp)
    assert plan["names"] == ["bold_frames"]
    assert plan["period_in_steps"] == 1440


def _fc_observation(name, source):
    return Observation(
        name=name,
        source=[source],
        reduce="streaming",
        pipeline=[
            FunctionCall(
                callable={"name": "compute_fc", "module": "tvboptim.observations.observation"},
                arguments={"skip_t": Argument(name="skip_t", value=10)},
            )
        ],
    )


def test_an_observation_sourcing_another_observation_is_a_deliverable_not_a_fold():
    """``fc`` declared ``reduce: streaming`` over a streamed ``bold`` is served by the deliverables closure.

    Only the raw trajectory has reducers, so however such an observation is declared it cannot be a fold: binning it into ``names`` plans a reducer the observation template never builds, and the generated evaluation dies with ``KeyError`` on the reducer table. It is computed from the streamed values it sources instead.
    """
    bold, exp = _stride_observation(period=0.72)
    exp.observations = {"bold_frames": bold, "fc": _fc_observation("fc", "bold_frames")}
    plan = streaming_post_eval_plan(exp)
    assert plan["names"] == ["bold_frames"]
    assert plan["deliverables"] == ["fc"]


def test_an_observation_named_after_the_state_it_records_stays_a_fold():
    """An observation cannot read itself, so ``BOLD`` recording the state ``BOLD`` folds as under any other name and its axes are the ones that name gives.

    Read as a reference to itself, it left the plan, and one such observation stored the whole trajectory of every cell of a sweep.
    """
    plans, dims = [], []
    for name in ("BOLD", "bold_frames"):
        obs, exp = _stride_observation(period=0.72)
        obs.name = name
        exp.observations = {name: obs}
        plans.append(streaming_post_eval_plan(exp))
        dims.append(observation_dims(exp)[name])
    assert plans[0] == {**plans[1], "names": ["BOLD"]}
    assert dims[0] == dims[1] == ("time", "variable", "node")


@pytest.mark.parametrize("name", ["fc", "x_e_pre"])
def test_an_observation_sourcing_a_state_and_another_observation_is_no_fold(name):
    """The observation template builds no reducer for an observation that sources another one, so the plan folds none, whether or not the observation is named after the state it also reads."""
    bold, exp = _stride_observation(period=0.72)
    mixed = _fc_observation(name, "x_e_pre")
    mixed.source = ["x_e_pre", "bold_frames"]
    exp.observations = {"bold_frames": bold, name: mixed}
    plan = streaming_post_eval_plan(exp)
    assert plan["names"] == ["bold_frames"]
    assert plan["deliverables"] == []


def test_a_raw_source_comoment_observation_stays_a_fold():
    """The same ``compute_fc`` pipeline over a raw state variable keeps the in-carry co-moment path."""
    _, exp = _stride_observation()
    exp.observations = {"inp_corr": _fc_observation("inp_corr", "x_e_pre")}
    plan = streaming_post_eval_plan(exp)
    assert plan["names"] == ["inp_corr"]
    assert plan["deliverables"] == []


# ── Declared axis names ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "kind,dims",
    [
        ("convolution", ("time", "variable", "node")),  # HRF-Volterra BOLD: one kept sample per TR
        ("stride", ("time", "variable", "node")),  # decimation: every k-th sample
        ("comoment", ("node_i", "node_j")),  # cumulative co-moment FC: a node-by-node matrix
        ("recurrence", ("variable", "node")),  # a folded statistic: one value per node
    ],
)
def test_each_reduction_kind_declares_its_axes(kind, dims):
    """Axis names come from the reduction's KIND, not from the array's shape.

    Shape cannot distinguish an ``(n_freq, n_node)`` spectrum from an ``(n_node, n_node)`` matrix, so the reducer that fixes the shape is what names the axes. This pins the map every consumer downstream relies on.
    """
    assert reduction_dims({"kind": kind}) == dims


@pytest.mark.parametrize("red", [None, {}, {"kind": "something_new"}])
def test_an_undeclared_reduction_yields_no_axis_names(red):
    """No declaration means no label — never a guessed one.

    The container then falls back to positional ``<name>_d<i>``, which is an honest gap; a wrong label would be silently wrong everywhere it is selected by name.
    """
    assert reduction_dims(red) == ()


def test_the_declared_dims_are_asked_of_the_experiment_not_of_the_streaming_plan():
    """Axis names describe every observation, so they are not the streaming plan's to carry.

    A streamed stride and a materialised one label the same array identically; hanging the names off the ``reduce: streaming`` plan would make the labels a property of HOW the observation was computed rather than of WHAT it is, and leave the materialised path unlabelled.
    """
    obs, exp = _stride_observation(period=0.72)
    exp.observations = {"bold_frames": obs}
    assert observation_dims(exp) == {"bold_frames": ("time", "variable", "node")}
    assert "dims" not in streaming_post_eval_plan(exp)


def test_an_experiment_declaring_no_observations_has_no_dims():
    """An empty mapping, not a missing one — the template indexes it per observation name."""
    _, exp = _stride_observation(reduce=None)
    exp.observations = {}
    assert observation_dims(exp) == {}


# ── Emitted reducer: identity vs a from-scratch stride ──────────────────────────────────


def _emit_reducer(ds_steps):
    src = OBS_TEMPLATE.get_def("render_stride_reduction").render(
        red={"kind": "stride", "source": "BOLD", "ds_steps": ds_steps},
        name="bold_frames",
        s_idx=0,
        dt=1.0,
    )
    ns = reducer_namespace()
    exec(compile(src, "<reducer>", "exec"), ns)
    return ns["_reduction_bold_frames"]


@pytest.mark.parametrize("ds", [1, 4, 25])
def test_reducer_matches_a_from_scratch_stride(ds):
    rng = np.random.default_rng(0)
    n_steps, n_node = 300, 7
    data = jnp.asarray(rng.standard_normal((n_steps, 1, n_node)))

    init, update, finalize = _emit_reducer(ds)()
    acc = update(init(data[0], n_steps), data)
    got = np.asarray(finalize(acc))

    expected = np.asarray(data[:, 0, :])[ds - 1 :: ds]
    assert got.shape == expected.shape
    assert np.array_equal(got, expected)


@pytest.mark.parametrize("block", [25, 50, 100])
def test_reducer_is_block_decomposition_invariant(block):
    rng = np.random.default_rng(1)
    ds, n_steps, n_node = 25, 300, 4
    data = jnp.asarray(rng.standard_normal((n_steps, 1, n_node)))

    init, update, finalize = _emit_reducer(ds)()
    acc = init(data[0], n_steps)
    for start in range(0, n_steps, block):
        acc = update(acc, data[start : start + block])
    got = np.asarray(finalize(acc))

    assert np.array_equal(got, np.asarray(data[:, 0, :])[ds - 1 :: ds])


@pytest.mark.parametrize("n_steps", [305, 312, 324])
def test_reducer_handles_a_partial_tail_block(n_steps):
    """A run length that is not a multiple of the block leaves a short tail.

    tvboptim's ``_blocked_scan`` runs ``n_steps // block_size`` full blocks and then ONE tail call of the remainder, so the reducer must neither write past its buffer nor leave the last slot unwritten — a stale zero row would look like a real sample. The buffer is sized ``len(range(ds-1, n_steps, ds))``, which equals the number of full blocks when ``block_size == ds``; this pins that identity for tails that do and do not themselves contain a sample.
    """
    rng = np.random.default_rng(2)
    ds, n_node = 25, 3
    data = jnp.asarray(rng.standard_normal((n_steps, 1, n_node)))

    init, update, finalize = _emit_reducer(ds)()
    acc = init(data[0], n_steps)
    n_blocks = n_steps // ds
    for b in range(n_blocks):
        acc = update(acc, data[b * ds : (b + 1) * ds])
    if n_steps % ds:
        acc = update(acc, data[n_blocks * ds :])
    got = np.asarray(finalize(acc))

    expected = np.asarray(data[:, 0, :])[ds - 1 :: ds]
    assert got.shape == expected.shape
    assert np.array_equal(got, expected)


# ── The sweep path's transient ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "skip, ds, n_steps, kept",
    [
        (0, 25, 300, 12),  # no transient: every strided sample
        (100, 25, 300, 8),  # a settle spanning whole samples
        (124, 25, 300, 7),  # a settle ending mid-sample: the straddler covers both windows and is kept by neither
        (125, 25, 300, 7),  # one step later the straddler closes inside the settle, and the count is the same
        (200_000, 1440, 1_928_000, 1200),  # the Pang2023 resting sweep
    ],
)
def test_skip_drops_exactly_the_transient_samples(skip, ds, n_steps, kept):
    """`skip` is honoured, not silently ignored, and what survives is `(n_steps - skip) // ds` whatever the settle's phase.

    A sweep folds transient and main run into ONE window and asks the reducer to drop the transient; the single-run path integrates them separately. When `skip` was accepted and discarded, a swept cell came back with `skip/ds` extra leading samples — 1,338 BOLD frames where the same experiment run alone gives 1,200 — and nothing raised.

    The grid is anchored to measurement, so a settle that is not a whole number of samples does not shift the count by its remainder: sample m covers `(skip + m*ds, skip + (m+1)*ds]` and the first one closes a full stride after t=0. The two middle rows straddle that boundary from either side and agree, which is what says the anchoring holds rather than the phase happening to line up.
    """
    init, update, finalize = _emit_reducer(ds)(skip=skip)
    data = jnp.zeros((n_steps, 1, 2))
    acc = init(data[0], n_steps)
    # One update per block, block == stride, which is how the sweep drives it.
    for b in range(n_steps // ds):
        acc = update(acc, data[b * ds : (b + 1) * ds])
    got = np.asarray(finalize(acc))

    assert got.shape[0] == kept
    assert kept == (n_steps - skip) // ds, "the expected counts are the rule, not five separately-derived numbers"


def test_skip_keeps_the_post_transient_samples_themselves():
    """The samples that survive are the post-transient ones, in order."""
    rng = np.random.default_rng(3)
    ds, skip, n_steps = 25, 100, 300
    data = jnp.asarray(rng.standard_normal((n_steps, 1, 3)))

    init, update, finalize = _emit_reducer(ds)(skip=skip)
    acc = update(init(data[0], n_steps), data)
    got = np.asarray(finalize(acc))

    every = np.asarray(data[:, 0, :])[ds - 1 :: ds]
    positions = np.arange(ds - 1, n_steps, ds)
    assert np.array_equal(got, every[positions >= skip])
