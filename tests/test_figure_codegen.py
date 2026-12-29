"""Tests for TVBO's declarative figure codegen.

Covers the two figure adapters:

* ``tvbo.report.figures.script`` — resolves a declarative :class:`Figure` into a codegen context (``build_context``), emits a self-contained ``plot.py`` (``render_code``), and emits + execs it under matplotlib Agg (``render``), plus the register/lookup API a study extends the engine through and the ``container_path`` PROV resolver.
* ``tvbo.run.workflow.kit.figures`` — lowers a figure's PROV ``used`` edges into a Snakemake render rule (``emit_figure_rules``).

Figure objects are constructed inline. Tests that need experiment result containers point at the Taher2019 replication study and skip when it (or a specific container) is absent, so the suite is robust on a fresh checkout.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures.captions import _panel_descriptor, compose_caption, panel_annotations
from tvbo.report.figures.containers import container_path, load_frame, load_layer, used_ref
from tvbo.report.figures.drawers import CUSTOM_PANELS
from tvbo.report.figures.graphs import _edge_values, _frozen_network, network_panel
from tvbo.report.figures.layers import resolve_layer
from tvbo.report.figures.registry import register_panel, register_transform
from tvbo.report.figures.script import _PANEL_NUM_LOC, build_context, output_format, render, render_code
from tvbo.report.figures.slots import (
    _AXIS_SLOTS,
    _KIND_ATTRS,
    _KIND_RENAMES,
    _KIND_SLOTS,
    _REGION_DECOR,
    _RESHAPED_OPTS,
    _RULE_DECOR,
    _TICK_SLOTS,
    LEGEND_DIRECTIVES,
    _declared_kind,
    _declared_legend,
    panel_opts,
    retired_options,
    style_kwargs,
)
from tvbo.report.figures.theme import color_dim
from tvbo.run.workflow.kit import figures as fw
from tvbo.specify.sources.array_transforms import TRANSFORMS
from tvbo.specify.sources.labelled import HOLDS, resolve_dim

# --------------------------------------------------------------------------- fixtures / gating

TAHER_BASE = Path("/Users/leonmartin_bih/projects/TVB-O/tvbo-manuscript/use-cases/replication_studies/Taher2019")
EXP3_IRI = "tvbo:exp/Taher2019/exp-3"
MISSING_IRI = "tvbo:exp/Taher2019/exp-999"  # deliberately non-existent -> placeholder

# Resolve once so every data-backed test shares the same gate.
_EXP3_CONTAINER = container_path(EXP3_IRI, TAHER_BASE) if TAHER_BASE.is_dir() else ""

requires_exp3 = pytest.mark.skipif(
    not _EXP3_CONTAINER,
    reason=f"Taher2019 exp-3 container not present under {TAHER_BASE}",
)


def _cartesian_figure(iri=EXP3_IRI, output="delta_omega", **fig_kw):
    """A minimal one-panel cartesian line Figure over *iri*/*output*."""
    return P.Figure(
        name=fig_kw.pop("name", "fig"),
        layout=fig_kw.pop("layout", "a"),
        panels={
            "a": P.Panel(
                panel_key="a",
                kind="cartesian",
                layers=[
                    P.Layer(
                        used=P.DataRef(iri=iri, output=output),
                        encoding=P.Encoding(x="KuramotoInertia.K", y=output),
                    )
                ],
            )
        },
        **fig_kw,
    )


# --------------------------------------------------------------------------- public surface


def test_public_surface():
    """The documented adapter surface is importable and well-typed. Core ships no built-in transforms/panels — the registries are filled by studies through the register API."""
    assert isinstance(TRANSFORMS, dict)
    assert isinstance(CUSTOM_PANELS, dict)
    assert callable(register_transform)
    assert callable(register_panel)
    assert callable(load_layer)
    assert callable(style_kwargs)
    assert callable(panel_annotations)


# --------------------------------------------------------------------------- container_path


@requires_exp3
def test_container_path_resolves_existing():
    """A real experiment IRI resolves to an existing, non-network ``.h5`` container."""
    path = container_path(EXP3_IRI, TAHER_BASE)
    assert path
    p = Path(path)
    assert p.is_file()
    assert p.suffix == ".h5"
    assert "network" not in p.name  # the *_network.h5 sidecar is skipped


def test_container_path_unresolved_returns_empty():
    """An unknown experiment IRI or ``None`` resolves to the empty string, not an error."""
    assert container_path(MISSING_IRI, TAHER_BASE) == ""
    assert container_path(None, TAHER_BASE) == ""
    assert container_path("", TAHER_BASE) == ""
    # Even a plausible-looking IRI under a base with no results directory stays empty.
    assert container_path(EXP3_IRI, Path("/nonexistent/base/dir")) == ""


def _results(tmp_path):
    """The study's results directory, where every container lives flat."""
    from tvbo.specify.sources.study_layout import study_path

    d = study_path("results", root=tmp_path)
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_container_path_resolves_an_analysis_container(tmp_path):
    """A layer may bind a declared analysis's own container, which is ``ana-<name>_result.h5`` beside the experiment results rather than in a directory of its own. The last IRI segment names the analysis."""
    container_path.cache_clear()  # the resolver is lru_cached
    results = _results(tmp_path)
    result = results / "ana-fig3_result.h5"
    result.write_bytes(b"")  # existence is all the resolver checks
    assert container_path("tvbo:result/Deco2014/fig3", tmp_path) == str(result.resolve())
    assert container_path("tvbo:result/Deco2014/figX", tmp_path) == ""


def test_container_path_resolves_an_experiment_container(tmp_path):
    """An experiment result is ``exp-<id>[_<entities>]_result.h5`` in the results directory, and the network companion beside it is skipped by name."""
    container_path.cache_clear()
    results = _results(tmp_path)
    result = results / "exp-1_model-TsodyksMarkram_result.h5"
    result.write_bytes(b"")
    (results / "exp-1_model-TsodyksMarkram_network.h5").write_bytes(b"")  # companion must be skipped
    got = container_path("tvbo:exp/Cortes2013/exp-1", tmp_path)
    assert got == str(result.resolve())
    assert "network" not in Path(got).name


def test_container_path_no_exp_prefix_collision(tmp_path):
    """The glob is boundary-anchored (``exp-1_*``) so a request for ``exp-1`` never grabs ``exp-10``'s container."""
    container_path.cache_clear()
    results = _results(tmp_path)
    (results / "exp-10_model-M_result.h5").write_bytes(b"")  # only exp-10 exists so far
    assert container_path("tvbo:exp/S/exp-1", tmp_path) == ""  # must NOT match exp-10
    (results / "exp-1_model-M_result.h5").write_bytes(b"")
    container_path.cache_clear()  # the "" above is memoised for these exact args
    assert container_path("tvbo:exp/S/exp-1", tmp_path).endswith("exp-1_model-M_result.h5")


def test_container_path_digit_bearing_non_experiment_iri_does_not_misbind(tmp_path):
    """A non-experiment IRI whose last segment merely CONTAINS digits (a connectome/dataset ref like ``rec-avgMatrix_atlas-HCPMMP1``) must not be read as ``exp-1`` and grab exp-1's container. Only a strict ``exp-N`` / ``expN`` / bare-``N`` key yields an exp stem."""
    container_path.cache_clear()
    results = _results(tmp_path)
    (results / "exp-1_model-M_result.h5").write_bytes(b"")  # exp-1 exists...
    # ...but a connectome IRI ending in HCPMMP1 must NOT resolve to it.
    assert container_path("tvbo:dataset/rec-avgMatrix_atlas-HCPMMP1", tmp_path) == ""
    container_path.cache_clear()
    # A genuine experiment ref still resolves.
    assert container_path("tvbo:exp/S/exp-1", tmp_path).endswith("exp-1_model-M_result.h5")


def test_used_ref_prefers_in_study_experiment_id(tmp_path):
    """A figure layer's ``used`` may bind an in-study experiment by id (``experiment: 2``) rather than a raw ``iri`` — it resolves to that experiment's container with no hardcoded study key.

    An explicit ``iri`` still wins when both are given.
    """
    container_path.cache_clear()
    results = _results(tmp_path)
    (results / "exp-2_model-M_result.h5").write_bytes(b"")
    assert used_ref(P.DataRef(experiment="2")) == "exp-2"
    assert container_path(used_ref(P.DataRef(experiment="2")), tmp_path).endswith("exp-2_model-M_result.h5")
    assert used_ref(P.DataRef(iri="tvbo:exp/S/exp-5", experiment="2")) == "tvbo:exp/S/exp-5"
    assert used_ref(P.DataRef()) is None


# --------------------------------------------------------------------------- build_context


@requires_exp3
def test_build_context_resolves_everything():
    """A mixed cartesian/heatmap/image + guarded figure resolves into the full context."""
    figure = P.Figure(
        name="mixed",
        layout="ab/cd",
        width=180,
        height=120,
        font_size=8,
        panel_number_format="({})",
        panel_number_loc="upper right",
        panels={
            "a": P.Panel(
                panel_key="a",
                kind="cartesian",
                layers=[
                    P.Layer(
                        used=P.DataRef(iri=EXP3_IRI, output="delta_omega"),
                        encoding=P.Encoding(x="KuramotoInertia.K", y="delta_omega"),
                        style=P.Style(
                            color="red",
                            opts={"linestyle": P.Argument(name="linestyle", value="--")},
                        ),
                    )
                ],
                annotations=[
                    P.Annotation(text="corner", loc="upper left"),
                    P.Annotation(text="xy", x=0.2, y=0.3),
                ],
            ),
            "b": P.Panel(
                panel_key="b",
                kind="heatmap",
                layers=[
                    P.Layer(
                        used=P.DataRef(iri=EXP3_IRI, output="omega_profile"),
                        encoding=P.Encoding(x="KuramotoInertia.K", y="mode"),
                    )
                ],
            ),
            "c": P.Panel(panel_key="c", kind="image", path="/tmp/panel_c.png"),
            "d": P.Panel(
                panel_key="d",
                kind="cartesian",
                placeholder="no data",
                layers=[
                    P.Layer(
                        used=P.DataRef(iri=MISSING_IRI, output="delta_omega"),
                        encoding=P.Encoding(x="KuramotoInertia.K", y="delta_omega"),
                    )
                ],
            ),
        },
    )
    ctx = build_context(figure, TAHER_BASE, "out.png")

    # top-level sizing / formatting contract (subplots kwargs resolved in Python)
    assert ctx["name"] == "mixed"
    assert ctx["subplots_kwargs"]["layout"] == "ab\ncd"  # '/' -> mosaic row split
    assert ctx["subplots_kwargs"]["figsize"] == (180 / 25.4, 120 / 25.4)  # mm -> inches
    assert ctx["font_size"] == 8
    assert ctx["dpi"] == 200  # default
    assert ctx["rule"] == {}  # no theme speaks, so no axis is re-placed
    assert ctx["panel_numbers"] is True
    # panel_number_loc "upper right" -> resolved into each panel's placement kwargs
    assert ctx["panels"][0]["number_kwargs"]["ha"] == "right"

    panels = {p["key"]: p for p in ctx["panels"]}
    assert set(panels) == {"a", "b", "c", "d"}

    # (a) cartesian line: container resolved, mark defaulted, style/opts merged, axopts defaulted
    a = panels["a"]
    assert a["kind"] == "cartesian"
    assert a["letter"] == "(a)"  # panel_number_format applied
    la = a["layers"][0]
    assert Path(la["container"]).is_file()
    assert la["mark"] == "line"
    assert la["style"] == {"color": "red", "linestyle": "--"}
    assert a["axopts"]["xlabel"] == "KuramotoInertia.K"
    assert a["axopts"]["ylabel"] == "delta_omega"
    # annotations -> [{text, x, y, xycoords, ...}], axes fractions unless declared otherwise
    _centred = {"ha": "center", "va": "center"}  # the default when none is declared
    assert a["annotations"] == [
        {
            "text": "corner",
            "x": 0.03,
            "y": 0.95,
            "xycoords": "axes fraction",
            "layer": None,
            "arrow": None,
            "tail": None,
            "significance": None,
            "backdrop": True,
            "kwargs": _centred,
        },  # literal text
        {
            "text": "xy",
            "x": 0.2,
            "y": 0.3,
            "xycoords": "axes fraction",
            "layer": None,
            "arrow": None,
            "tail": None,
            "significance": None,
            "backdrop": True,
            "kwargs": _centred,
        },
    ]
    assert a["placeholder"] is None

    # (b) heatmap: mark defaults to 'heatmap' from the panel kind
    b = panels["b"]
    assert b["letter"] == "(b)"
    assert b["layers"][0]["mark"] == "heatmap"
    assert Path(b["layers"][0]["container"]).is_file()

    # (c) image: carries its path, no layers/axopts to resolve
    c = panels["c"]
    assert c["kind"] == "image"
    assert c["path"] == "/tmp/panel_c.png"
    assert c["letter"] == "(c)"

    # (d) guarded panel over a missing container: placeholder text surfaced, container empty
    d = panels["d"]
    assert d["placeholder"] == "no data"
    assert d["letter"] == "(d)"
    assert d["layers"][0]["container"] == ""


def test_build_context_image_path_resolved_against_base_dir(tmp_path):
    """An ``image`` panel's path is spec-relative, so the spec stays portable; the emitted plot.py runs from an arbitrary cwd, so it must be resolved against base_dir (an absolute path is passed through). Same contract as a study .mplstyle."""
    figure = P.Figure(
        name="img",
        layout="ab",
        panels={
            "a": P.Panel(panel_key="a", kind="image", path="original_study/img/fig5.png"),
            "b": P.Panel(panel_key="b", kind="image", path="/abs/elsewhere.png"),
        },
    )
    panels = {p["key"]: p for p in build_context(figure, tmp_path, "out.png")["panels"]}
    assert panels["a"]["path"] == str(tmp_path / "original_study" / "img" / "fig5.png")
    assert panels["b"]["path"] == "/abs/elsewhere.png"


def test_build_context_default_letter_format():
    """With no ``panel_number_format`` the letter is the bare index letter."""
    ctx = build_context(_cartesian_figure(), TAHER_BASE, "out.png")
    assert ctx["panels"][0]["letter"] == "a"


def test_build_context_dataclass_flavor_kind_mark_loc():
    """Production loads figures as the *dataclass* datamodel — both ``tvbo figure render`` (``schema.Figure``) and ``SimulationStudy`` (extends ``schema.SimulationStudy``) — whose enum-valued slots are NOT ``==`` a bare string. The rest of this module builds pydantic objects (where the enum is a ``str``), so the adapter must normalise ``kind``/``mark``/``loc`` for the dataclass flavour or custom/image/heatmap dispatch and corner placement break only in production."""
    from tvbo.specify import datamodel as D

    fig = D.Figure(
        name="dc",
        layout="ab/cd",
        panel_number_loc="upper right",
        panels={
            "a": D.Panel(panel_key="a", kind="custom", render="custom_panel"),
            "b": D.Panel(panel_key="b", kind="image", path="/tmp/x.png"),
            "c": D.Panel(
                panel_key="c",
                kind="cartesian",
                number_loc="lower left",
                layers=[
                    D.Layer(used=D.DataRef(iri="tvbo:exp/x", output="v"), mark="scatter", encoding=D.Encoding(x="K", y="v"))
                ],
            ),
            "d": D.Panel(
                panel_key="d",
                kind="heatmap",
                layers=[D.Layer(used=D.DataRef(iri="tvbo:exp/x", output="m"), encoding=D.Encoding(x="K", y="n"))],
            ),
        },
    )
    ctx = build_context(fig, TAHER_BASE, "out.png")
    by = {p["key"]: p for p in ctx["panels"]}

    # kind resolves to a plain string -> custom dispatch + image/heatmap branching
    assert by["a"]["kind"] == "custom" and by["a"]["ctx"] is not None
    assert by["b"]["kind"] == "image"
    assert by["c"]["layers"][0]["mark"] == "scatter"  # explicit mark survives, not defaulted to line
    assert by["d"]["layers"][0]["mark"] == "heatmap"  # implied by the heatmap panel kind
    # Corner enum -> corner placement kwargs (figure default, and per-panel override)
    assert by["a"]["number_kwargs"]["ha"] == "right"
    assert (by["c"]["number_kwargs"]["ha"], by["c"]["number_kwargs"]["va"]) == ("left", "bottom")

    # the emitted plot.py parses and dispatches each kind
    code = render_code(fig, TAHER_BASE, "out.png")
    ast.parse(code)
    assert "_registered(_CP," in code  # custom-panel callable dispatch
    assert "pcolormesh" in code  # heatmap
    assert "imread" in code  # image


def test_register_panel_and_transform():
    """The register_* decorators populate the shared registries, so a study's code_source module adds its own custom panels/transforms; the emitted plot.py looks them up by name in these dicts."""

    @register_panel("_test_panel")
    def _panel(fig, ax, ctx):
        return "drawn"

    @register_transform("_test_tf")
    def _tf(da):
        return da

    try:
        assert CUSTOM_PANELS["_test_panel"] is _panel
        assert TRANSFORMS["_test_tf"] is _tf
        assert _panel(None, None, None) == "drawn"  # decorator returns the fn unchanged
    finally:  # keep the module-level registries clean for other tests
        CUSTOM_PANELS.pop("_test_panel", None)
        TRANSFORMS.pop("_test_tf", None)


def test_unregistered_name_error_points_at_code_modules():
    """Core ships no panels/transforms, so "declared a name but never registered it" (a missing or unimportable code_modules entry) is THE common failure. It must name the culprit and the fix rather than surfacing a bare KeyError from a generated file."""
    fig = P.Figure(
        name="oops",
        layout="a",
        panels={"a": P.Panel(panel_key="a", kind="custom", render="never_registered")},
    )
    code = render_code(fig, TAHER_BASE, "out.png")
    with pytest.raises(KeyError) as exc:
        exec(compile(code, "plot.py", "exec"), {"__name__": "__main__"})
    msg = str(exc.value)
    assert "never_registered" in msg and "code_modules" in msg

    # The adapter's own load_layer path carries the same guidance for a transform.
    with pytest.raises(KeyError, match="code_modules"):
        load_layer({"container": "x.h5", "output": "y", "transform": "nope"})


def test_render_code_emits_study_code_module_imports():
    """A figure declaring code_modules emits an import for each, so a study's code_source panels/transforms register when plot.py runs (the study load puts code/ on the path; importing the module fires the @register_* decorators).

    A figure with none emits no such import.
    """
    fig = P.Figure(
        name="withcode",
        layout="a",
        code_modules=["taher2019_figures", "myextra"],
        panels={"a": P.Panel(panel_key="a", kind="custom", render="custom_panel")},
    )
    code = render_code(fig, TAHER_BASE, "out.png")
    ast.parse(code)
    assert '_importlib.import_module("taher2019_figures")' in code
    assert '_importlib.import_module("myextra")' in code
    # no code_modules -> no study-import block
    assert "registers this study" not in render_code(_cartesian_figure(), TAHER_BASE, "out.png")


def test_study_code_module_roundtrip(tmp_path, monkeypatch):
    """End-to-end proof of the register API + code_modules + emit-wiring together.

    A study module registers a panel core tvbo never knew about; the emitted plot.py imports the module (firing the decorator), so the panel dispatches and the figure draws.
    """
    import sys
    import textwrap

    (tmp_path / "study_demo_panels.py").write_text(
        textwrap.dedent("""
        from tvbo.report.figures import register_panel

        @register_panel("demo_roundtrip_panel")
        def demo(fig, ax, ctx):
            ax.text(0.5, 0.5, "study", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
    """)
    )
    monkeypatch.syspath_prepend(str(tmp_path))  # a study load would put its code/ dir here
    assert "demo_roundtrip_panel" not in CUSTOM_PANELS  # core tvbo does not know it

    fig = P.Figure(
        name="rt",
        layout="a",
        code_modules=["study_demo_panels"],
        panels={"a": P.Panel(panel_key="a", kind="custom", render="demo_roundtrip_panel")},
    )
    out = tmp_path / "rt.png"
    try:
        render(fig, str(tmp_path), str(out))  # emitted plot.py imports the module...
        assert "demo_roundtrip_panel" in CUSTOM_PANELS  # ...which registered the panel...
        assert out.is_file() and out.stat().st_size > 0  # ...and it drew.
    finally:
        CUSTOM_PANELS.pop("demo_roundtrip_panel", None)
        sys.modules.pop("study_demo_panels", None)


# --------------------------------------------------------------------------- render_code validity


def _emit(**fig_kw) -> str:
    return render_code(_cartesian_figure(**fig_kw), TAHER_BASE, "out.png")


def test_render_code_is_valid_python():
    """The emitted plot.py parses and compiles, and contains the core scaffold."""
    code = _emit()
    ast.parse(code)  # syntactically valid
    compile(code, "<figure>", "exec")  # and compiles
    assert "bsplot.figure.subplots" in code
    assert "savefig" in code
    assert "def main():" in code


def test_render_code_passes_the_prose_rules(tmp_path, monkeypatch):
    """The emitted script passes ``scripts/check_prose.py``, docstrings included.

    The checker reads a template's comments but cannot parse its docstrings, so a docstring wrapped in the template ships, wrapped, in every script it emits; the rendered script is where the rule can hold.
    """
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_prose import check

    script = tmp_path / "plot.py"
    script.write_text(_emit(), encoding="utf-8")
    assert check(script) == []


def test_render_code_font_size_emitted():
    """The base type-size block is emitted iff a physical ``font_size`` is declared."""
    assert "_body = 9.0" in _emit(font_size=9)
    assert "_body =" not in _emit()


def test_a_theme_needs_no_style_sheet():
    """A figure with a theme, its own or its study's, starts from the backend's defaults and loads no style sheet; one without a theme keeps bsplot's."""
    themed = _emit(theme={"font_size": 7.0})
    assert "style.use(" not in themed and "plt.rcdefaults()" in themed
    for unthemed in (_emit(), _emit(style=["tvbo-palette"])):
        assert "bsplot.style.use('tvbo')" in unthemed and "plt.rcdefaults()" not in unthemed


def test_render_code_font_size_wins_over_mplstyle():
    """A declared ``font_size`` must be applied AFTER the study .mplstyle, not before.

    A study style file that sets ``font.size`` would otherwise silently override the per-figure declaration, making ``font_size:`` a no-op that is invisible in the spec and only detectable by measuring glyphs in the rendered PNG.
    """
    code = _emit(font_size=9, style=["some/study.mplstyle"])
    assert code.index("plt.style.use(") < code.index("_body = 9.0")


def test_render_code_bar_mark():
    """``mark: bar`` emits ``ax.bar``, not the line fallback.

    A spectrum read as a line implies interpolation between mode numbers that do not exist, so the distinction is part of what the panel claims, not styling.
    """
    fig = _cartesian_figure()
    fig.panels["a"].layers[0].mark = "bar"
    code = render_code(fig, TAHER_BASE, "out.png")
    assert "ax.bar(_x," in code
    assert "ax.plot(_x," not in code


def test_render_code_atlas_strip_only_where_declared():
    """A heatmap panel with ``atlas_strip`` draws the strip along the declared node axis after its axes are formatted; a panel without one emits no strip, and an axis a 2-D panel does not have is refused."""
    fig = _cartesian_figure()
    fig.panels["a"].kind = "heatmap"
    assert "_atlas_strip(ax" not in render_code(fig, TAHER_BASE, "out.png")
    fig.panels["a"].atlas_strip = P.AtlasStrip(atlas="tvbo:atlases/x", surface_atlas="Destrieux2009")
    code = render_code(fig, TAHER_BASE, "out.png")
    assert "_atlas_strip(ax, _da, _y, {" in code
    assert code.index("_apply_axopts(ax") < code.index("_atlas_strip(ax, _da")
    assert "'axis': 'y'" in code
    fig.panels["a"].atlas_strip.axis = "x"
    code = render_code(fig, TAHER_BASE, "out.png")
    assert "_atlas_strip(ax, _da, _x, {" in code
    assert "'axis': 'x'" in code
    with pytest.raises(ValueError, match="axis"):
        P.AtlasStrip(atlas="tvbo:atlases/x", surface_atlas="Destrieux2009", axis="z")


def test_atlas_strip_refused_beside_a_line():
    """A line places no node axis for an ``atlas_strip`` to line up with, so the panel is refused by name rather than generating a script that reads positions it never set."""
    fig = _cartesian_figure()
    fig.panels["a"].atlas_strip = P.AtlasStrip(atlas="tvbo:atlases/x", surface_atlas="Destrieux2009")
    with pytest.raises(ValueError, match="atlas_strip"):
        render_code(fig, TAHER_BASE, "out.png")


def test_render_code_band_mark():
    """``mark: band`` emits ``fill_between`` across two edges, not the line fallback.

    The schema has offered ``band`` since the figure spec existed while the renderer had no branch for it, so a spec asking for an error band silently got a single line through the middle of its own bounds.
    """
    fig = _cartesian_figure()
    fig.panels["a"].layers[0].mark = "band"
    code = render_code(fig, TAHER_BASE, "out.png")
    assert "_x, *_b = _edges(_ds, _da," in code
    assert "ax.fill_between(_x, _b[0], _b[1]," in code
    assert "ax.plot(_x," not in code


def test_render_code_errorbar_mark():
    """``mark: errorbar`` draws one vertical segment per x between the two edges a band would fill.

    A grouped-mean panel prints a bar at each group; a band filled between the groups implies values in between that were never measured.
    """
    fig = _cartesian_figure()
    fig.panels["a"].layers[0].mark = "errorbar"
    code = render_code(fig, TAHER_BASE, "out.png")
    assert "_x, *_b = _edges(_ds, _da," in code
    assert "ax.vlines(_x, _b[0], _b[1]," in code
    assert "ax.fill_between(_x, _b[0], _b[1]," not in code
    assert "ax.plot(_x," not in code


def test_render_code_rule_mark_takes_its_orientation_from_the_encoding():
    """``mark: rule`` draws a reference line at a value the CONTAINER holds.

    Same gap as `band`: the schema has always offered it and the renderer had no branch, so a layer marking a published value silently plotted it as a one-point line. An `x:` encoding means the value lives on x, so the line is vertical.
    """
    fig = _cartesian_figure()
    fig.panels["a"].layers[0].mark = "rule"
    code = render_code(fig, TAHER_BASE, "out.png")
    assert "_line = ax.axvline if True" in code
    assert "ax.plot(_x," not in code
    # A multi-value rule labels ONCE (not once per value -> N duplicate legend entries).
    assert '_rule_style.pop("label"' in code and "_i == 0" in code

    fig.panels["a"].layers[0].encoding = P.Encoding(y="v")
    assert "_line = ax.axvline if False" in render_code(fig, TAHER_BASE, "out.png")


def test_band_and_rule_with_a_colour_encoding_keep_their_colour_and_label():
    """Band / errorbar / rule draw a SINGLE artist above the colour fan-out, so an ``encoding.color`` must not strip their style colour or drop their legend label (only a bare line fans by colour)."""
    for mark in ("band", "errorbar", "rule"):
        layer = P.Layer(
            used=P.DataRef(iri=EXP3_IRI, output="delta_omega"),
            encoding=P.Encoding(x="KuramotoInertia.K", color="seed"),
            style=P.Style(color="C1"),
            label="lbl",
        )
        layer.mark = mark
        d = resolve_layer(layer, "cartesian", TAHER_BASE)
        assert d["style"].get("color") == "C1", f"{mark} lost its style colour"
        assert d["style"].get("label") == "lbl", f"{mark} lost its legend label"


def test_a_band_whose_output_is_not_a_pair_of_edges_is_rejected():
    """A band spans TWO series; one is a line drawn as if it were an interval."""
    import re

    import numpy as np
    import xarray as xr

    code = render_code(_cartesian_figure(), TAHER_BASE, "out.png")
    scope: dict = {"np": np, "_resolve_dim": resolve_dim}
    for name in ("_coord", "_channel", "_without_single", "_along", "_edges"):
        exec(re.search(rf"^def {name}\(.*?(?=^def |\Z)", code, re.S | re.M).group(0), scope)
    x = np.arange(5.0)
    pair = xr.DataArray(np.stack([x - 1, x + 1], axis=1), dims=("time", "bound"), coords={"time": x})
    for stored in (pair, pair.T, pair.expand_dims(variable=["v"])):
        # Stored either way round, or beside a length-1 axis such as an observation's single variable, the axis the layer names comes first.
        at, lo, hi = scope["_edges"](None, stored, "time", "r_band")
        assert list(at) == list(x) and lo[0] == -1.0 and hi[0] == 1.0
        # A layer that names no axis finds the swept one past a length-1 axis and the pair's.
        at, lo, hi = scope["_edges"](None, stored, None, "r_band")
        assert len(at) == 5 and lo[0] == -1.0 and hi[0] == 1.0
    with pytest.raises(ValueError, match="two edges"):
        scope["_edges"](None, pair.isel(bound=0), "time", "r_band")


def test_render_code_annotation_text_kwargs():
    """Annotation placement/rotation reach the emitted ``ax.text`` call.

    A label running up the side of a reference line is 90-degree rotated text; without these the drawer has no way to say so and the label overlaps the line.
    """
    fig = _cartesian_figure()
    fig.panels["a"].annotations = [
        P.Annotation(text="w", x=0.2, y=0.9, rotation=90.0, ha="right", va="top", size=6.5, font_weight="bold")
    ]
    code = render_code(fig, TAHER_BASE, "out.png")
    assert "'rotation': 90.0" in code and "'ha': 'right'" in code
    assert "'va': 'top'" in code and "'size': 6.5" in code
    assert "'weight': 'bold'" in code


def test_an_annotation_colour_names_a_palette_hue():
    """An annotation's colour resolves against the palette like every other colour option, so a key can be set in the hue of what it names."""
    from tvbo.report.plot import palette

    fig = _cartesian_figure()
    fig.panels["a"].annotations = [P.Annotation(text="speech network", x=0.5, y=0.0, color="palette.0")]
    code = render_code(fig, TAHER_BASE, "out.png")
    assert f"'color': '{palette.palette()[0]}'" in code


def test_render_code_cell_axes_walks_insets():
    """A composite panel's inset axes must be reachable from ``_cell_axes``.

    Insets carry no subplotspec, so without the child walk a grid's deliberate per-cell ticks are invisible to the snapshot and the figure-wide format pass replaces them.
    """
    import matplotlib.pyplot as plt

    ns: dict = {}
    exec(compile(_emit(), "<figure>", "exec"), ns)
    fig, ax = plt.subplots()
    inner = ax.inset_axes([0.1, 0.1, 0.4, 0.4])
    deeper = inner.inset_axes([0.1, 0.1, 0.4, 0.4])
    found = ns["_cell_axes"](ax)
    plt.close(fig)
    assert inner in found and deeper in found


def _inset_figure(**inset_kw):
    """The one-panel cartesian figure with one declared inset over the same container."""
    fig = _cartesian_figure()
    fig.panels["a"].insets = [
        P.Inset(
            bounds=inset_kw.pop("bounds", [0.55, 0.55, 0.4, 0.4]),
            kind=inset_kw.pop("kind", "cartesian"),
            layers=[
                P.Layer(
                    used=P.DataRef(iri=EXP3_IRI, output="delta_omega"),
                    encoding=P.Encoding(x="KuramotoInertia.K", y="delta_omega"),
                )
            ],
            **inset_kw,
        )
    ]
    return fig


def test_render_code_inset_draws_inside_its_host():
    """A declared inset emits its own drawer and is opened on the HOST panel's axes.

    The paper convention this serves is a zoom or thumbnail over a plot; the point of declaring it is that the panel keeps its grammar instead of becoming a custom callable whose whole interior is opaque to the spec.
    """
    code = render_code(_inset_figure(), TAHER_BASE, "out.png")
    ast.parse(code)
    assert "def _a_inset0(fig, ax, _pos=None):" in code
    assert "_iax = ax.inset_axes([0.55, 0.55, 0.4, 0.4])" in code
    # ...and it is called from the host panel, not from main().
    host = code.split("def _panel_a(fig, ax, _pos=None):")[1].split("\ndef ")[0]
    assert "_iax = ax.inset_axes(" in host and "_a_inset0(fig, _iax, _pos)" in host


def test_render_code_inset_shares_the_panel_drawing_rules():
    """An inset resolves through the same path as a panel, so a heatmap inset gets the triangle/colourbar treatment a heatmap panel gets rather than a reduced copy of it."""
    fig = _inset_figure(kind="heatmap", colorbar={"show": False})
    fig.panels["a"].insets[0].layers[0].triangle = "upper"
    code = render_code(fig, TAHER_BASE, "out.png")
    ast.parse(code)
    inset = code.split("def _a_inset0(fig, ax, _pos=None):")[1].split("\ndef ")[0]
    assert "_triangle(_C, 'upper'" in inset
    assert "fig.colorbar" not in inset  # declared off, as on a panel


def test_render_code_no_insets_emits_no_inset_machinery():
    """The common panel is unchanged: no inset declared, nothing emitted for one."""
    assert "_inset0" not in _emit()


def test_render_code_trim_margins_toggle():
    """Trimming re-crops to content, so the saved aspect can drift from width/height.

    ``trim_margins: false`` is the opt-out that preserves the declared proportions. Default (unset) trims.
    """
    assert "'bbox_inches': 'tight'" in _emit()
    assert "'bbox_inches': 'tight'" in _emit(trim_margins=True)
    assert "bbox_inches" not in _emit(trim_margins=False)


def test_render_code_panel_numbers_toggle():
    """A panel-number call is emitted iff panel numbering is on."""
    assert "_panel_number(axd[" in _emit(panel_numbers=True)
    assert "_panel_number(axd[" not in _emit(panel_numbers=False)


def test_render_code_layout_engine_is_declared_or_falls_back():
    """A declared engine is set outright; unset keeps the compressed-then-tight fallback.

    The declared name has to reach the script as a bare string: the LinkML flavour holds a permissible-value object whose ``repr()`` is its whole constructor call, which would land in the emitted module as a NameError rather than as an engine name.
    """
    default = _emit()
    assert 'fig.set_layout_engine("compressed")' in default and 'fig.set_layout_engine("tight")' in default

    for declared in ("none", "constrained", "tight"):
        code = _emit(layout_engine=declared)
        ast.parse(code)
        assert f"fig.set_layout_engine({declared!r})" in code
        assert 'fig.set_layout_engine("compressed")' not in code, "a declared engine leaves no fallback to fall into"


def test_render_code_auto_format_toggle():
    """The emitted script carries the axis rule its figure resolves to: none unless a theme states one, the curated house rule on ``auto_format: true``, and none again when the figure opts out."""
    assert "_RULE = {}" in _emit()
    assert "'ticks': 'round'" in _emit(auto_format=True) and "'spine_trim': True" in _emit(auto_format=True)
    assert "_RULE = {}" in _emit(auto_format=False)
    assert "format_fig" not in _emit(auto_format=True), (
        "tvbo applies the rule itself, so no backend pass re-derives an axis behind it"
    )


# --------------------------------------------------------------------------- placeholder / axes / matrix


def _placeholder_figure(**panel_kw):
    """A one-panel figure whose panel carries a placeholder and nothing else to draw."""
    return P.Figure(
        name="ph",
        layout="a",
        panels={"a": P.Panel(panel_key="a", kind="cartesian", placeholder="needs exp-2 (resting BOLD)", **panel_kw)},
    )


def test_placeholder_only_panel_draws_the_label():
    """A panel with a placeholder and NO layers draws the label, not an empty 0-1 axes.

    The guarded draw cannot catch this case: with nothing bound, the panel body raises nothing and the honest placeholder would silently never appear.
    """
    ctx = build_context(_placeholder_figure(), TAHER_BASE, "out.png")
    assert ctx["panels"][0]["placeholder_only"] is True

    code = render_code(_placeholder_figure(), TAHER_BASE, "out.png")
    ast.parse(code)
    body = code.split("def _panel_a(")[1].split("def ")[0]
    assert "_placeholder(ax, 'needs exp-2 (resting BOLD)')" in body


def test_placeholder_with_data_stays_a_guarded_fallback():
    """A placeholder panel that DOES bind data keeps the try/except fallback — the label is the honest stand-in for a missing container, not the panel itself."""
    figure = _cartesian_figure(iri=MISSING_IRI)
    figure.panels["a"].placeholder = "no data"
    ctx = build_context(figure, TAHER_BASE, "out.png")
    assert ctx["panels"][0]["placeholder_only"] is False

    code = render_code(figure, TAHER_BASE, "out.png")
    assert "try:" in code and "_placeholder(axd['a'], 'no data')" in code


def test_placeholder_fallback_does_not_redraw_the_declared_frame():
    """A panel that declares a paper frame (xticks/xlim) AND a placeholder must stay bare when its data is absent: the post-format frame re-apply is guarded on ``_PLACEHOLDER_AXES`` so it never draws real ticks over the honest bare box that ``_bare`` just stripped."""
    figure = _cartesian_figure(iri=MISSING_IRI)
    figure.panels["a"].placeholder = "no data"
    figure.panels["a"].xticks = [0, 1, 2]
    ctx = build_context(figure, TAHER_BASE, "out.png")
    assert ctx["panels"][0]["post_axopts"] == {"xticks": [0.0, 1.0, 2.0]}  # a real fallback keeps its declared frame
    code = render_code(figure, TAHER_BASE, "out.png")
    ast.parse(code)
    assert "if axd['a'] not in _PLACEHOLDER_AXES:" in code


LONG_LABEL = "Group-average PMAT24_A_RTCR vs input-current correlation: needs the cohort fits (Exp 47) and analysis fig4ab_input_vs_rtcr"


def _two_slots(label, tmp_path, width=70, height=28):
    """Draw two placeholder slots side by side, the left one labelled *label*, and return per slot its box in the figure, its box in pixels and its label artist with that artist's box in pixels."""
    figure = P.Figure(
        name="ph2",
        layout="ab",
        width=width,
        height=height,
        panels={
            "a": P.Panel(panel_key="a", kind="cartesian", placeholder=label),
            "b": P.Panel(panel_key="b", kind="cartesian", placeholder="needs exp-2"),
        },
    )
    ns: dict = {}
    exec(compile(render_code(figure, TAHER_BASE, str(tmp_path / "out.png")), "<figure>", "exec"), ns)
    fig = ns["main"]()
    renderer = fig.canvas.get_renderer()
    slots = []
    for ax in ns["_PLACEHOLDER_AXES"]:
        (artist,) = [t for t in ax.texts if t.get_style() == "italic"]
        slots.append((ax.get_position().bounds, ax.get_window_extent(renderer), artist, artist.get_window_extent(renderer)))
    return slots


def test_a_placeholder_label_stays_inside_its_slot(tmp_path):
    """A label longer than its slot is wrapped and sized to it: nothing of it is drawn outside the dashed box, so it never runs across a neighbour."""
    for _, slot, artist, box in _two_slots(LONG_LABEL, tmp_path):
        assert slot.x0 <= box.x0 and box.x1 <= slot.x1 and slot.y0 <= box.y0 and box.y1 <= slot.y1, (
            f"label {artist.get_text()!r} spans x {box.x0:.0f}..{box.x1:.0f}, y {box.y0:.0f}..{box.y1:.0f} px; its slot is x {slot.x0:.0f}..{slot.x1:.0f}, y {slot.y0:.0f}..{slot.y1:.0f}"
        )


def test_a_placeholder_label_moves_no_panel(tmp_path):
    """The slots sit where they would with a two-word label: a label is not part of the layout, so a long one cannot shrink its own panel or the one beside it."""
    import numpy as np

    long_, short = _two_slots(LONG_LABEL, tmp_path), _two_slots("needs exp-2", tmp_path)
    for (with_long, *_), (with_short, *_) in zip(long_, short, strict=True):
        np.testing.assert_allclose(with_long, with_short, atol=1e-9)


def test_a_placeholder_label_keeps_its_words_whole_while_a_size_takes_them(tmp_path):
    """A smaller type size is preferred over a word broken across two lines, and the whole label is drawn."""
    _, _, artist, _ = _two_slots(LONG_LABEL, tmp_path)[0]
    assert artist.get_text().replace("-\n", "-").split() == LONG_LABEL.split()  # a line may end on a hyphen the label wrote
    assert 4.0 <= artist.get_fontsize() <= 10.0


def test_a_placeholder_label_too_long_for_its_slot_is_cut_and_printed_in_full(tmp_path, capsys):
    """A label no size can fit loses words from its end, ends in an ellipsis, stays inside the slot and is printed whole, so nothing of it is lost without a word."""
    label = " ".join([LONG_LABEL] * 6)
    _, slot, artist, box = _two_slots(label, tmp_path, width=40, height=12)[0]
    drawn = artist.get_text().split()
    assert drawn[-1] == "…" and drawn[:-1] == label.split()[: len(drawn) - 1] and len(drawn) > 1
    assert slot.x0 <= box.x0 and box.x1 <= slot.x1 and slot.y0 <= box.y0 and box.y1 <= slot.y1
    assert f"placeholder cut to fit its slot: {label}" in capsys.readouterr().out


def test_a_rule_at_several_values_is_drawn_at_each_with_its_own_style():
    figure = _cartesian_figure()
    figure.panels["a"].rules = [
        P.Rule(orientation="vertical", at=[10, 100], color="muted", dash="dashed", label="onset"),
        P.Rule(orientation="vertical", at=[200]),
    ]
    axopts = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["axopts"]
    assert axopts["axvline"] == [10.0, 100.0, 200.0]
    assert axopts["axvline_label"] == ["onset", None, None], "a key names the rule once"
    assert axopts["axvline_color"] == ["#c3cbcb", "#c3cbcb", None] and axopts["axvline_dash"] == ["dashed", "dashed", None]


def test_reference_lines_are_declared_objects_carrying_their_own_colour():
    """A rule and the colour it is drawn in are one object: the paper's dashed verticals at N = 10/100/200 are three ``rules``, not an ``axvline`` list with a colour option loose beside it."""
    figure = _cartesian_figure()
    figure.panels["a"].rules = [
        *(P.Rule(orientation="vertical", at=[v], color="muted", dash="dashed") for v in (10, 100, 200)),
        P.Rule(orientation="horizontal", at=[0.0]),
    ]
    ctx = build_context(figure, TAHER_BASE, "out.png")
    axopts = ctx["panels"][0]["axopts"]
    assert axopts["axvline"] == [10.0, 100.0, 200.0], (
        "`Rule.at` is a float slot, so the spec's integers arrive as the numbers they are"
    )
    assert axopts["axhline"] == [0.0], "one entry per rule, always, so two rules keep two colours"
    assert axopts["axvline_color"] == ["#c3cbcb"] * 3, (
        "a role names the theme's colour, and is resolved before it reaches the script"
    )
    assert axopts["axvline_dash"] == ["dashed"] * 3 and "axhline_dash" not in axopts, (
        "a rule's weight and dash reach the drawing, and an unstated one leaves the default alone"
    )
    code = render_code(figure, TAHER_BASE, "out.png")
    ast.parse(code)
    assert "'axvline': [10.0, 100.0, 200.0]" in code


def test_the_retired_option_spelling_names_what_replaced_it():
    """A spec written against the old flat options fails where it is written, naming the object that replaced it — not as a matplotlib TypeError from inside the emitted script."""
    figure = _cartesian_figure()
    figure.panels["a"].opts = {"axvline": P.Argument(name="axvline", value=[10]), "elev": P.Argument(name="elev", value=30)}
    with pytest.raises(ValueError, match=r"axvline, elev are declared objects now"):
        build_context(figure, TAHER_BASE, "out.png")


def test_a_diagonal_rule_is_the_identity_line_a_scatter_is_read_against():
    """``axline`` takes slope and intercept, which the horizontal and vertical forms cannot express; [1, 0] is the agreement line of a target-versus-simulated panel."""
    figure = _cartesian_figure()
    figure.panels["a"].rules = [P.Rule(orientation="diagonal", at=[1.0, 0.0], color="palette.0")]
    axopts = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["axopts"]
    assert axopts["axline"] == [[1.0, 0.0]]
    assert axopts["axline_color"] == ["#1f7d78"]


def test_a_camera_states_a_viewpoint_as_one_thing():
    """Three loose options let a figure state two of its three numbers; one object does not."""
    figure = _cartesian_figure()
    figure.panels["a"].camera = P.Camera(elevation=22, azimuth=-60, zoom=1.4)
    axopts = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["axopts"]
    assert (axopts["elev"], axopts["azim"], axopts["zoom"]) == (22.0, -60.0, 1.4)


def test_invert_x_is_restored_after_the_format_pass():
    """``format_fig`` re-normalises every numeric axis to ascending (``min/max`` + ``set_xlim``), so a declared ``invert_x`` is re-applied afterwards — guarded like ``invert_y`` so it is idempotent — or the declared x-direction silently flips back."""
    figure = _cartesian_figure()
    figure.panels["a"].invert_x = True
    code = render_code(figure, TAHER_BASE, "out.png")
    ast.parse(code)
    assert "_iax.invert_xaxis()" in code
    assert "if _iax.get_xlim()[0] < _iax.get_xlim()[1]:" in code


def _matrix_figure():
    """A heatmap panel composed of two triangles: data below, model above the diagonal."""
    return P.Figure(
        name="fc",
        layout="a",
        panels={
            "a": P.Panel(
                panel_key="a",
                kind="heatmap",
                invert_y=True,
                aspect="equal",
                layers=[
                    P.Layer(
                        used=P.DataRef(iri=EXP3_IRI, output="fc_data"),
                        triangle="lower",
                        encoding=P.Encoding(x="region_j", y="region_i"),
                        style=P.Style(
                            colormap="seismic",
                            opts={"vmin": P.Argument(name="vmin", value=-1.0), "vmax": P.Argument(name="vmax", value=1.0)},
                        ),
                    ),
                    P.Layer(
                        used=P.DataRef(iri=EXP3_IRI, output="fc_model"),
                        triangle="upper",
                        encoding=P.Encoding(x="region_j", y="region_i"),
                        style=P.Style(colormap="seismic"),
                    ),
                ],
            )
        },
    )


def test_split_triangle_matrix_layers():
    """Two layers compose ONE matrix: each masks its half, they share a single colourbar, and the panel reads with the matrix convention (row 0 at top)."""
    ctx = build_context(_matrix_figure(), TAHER_BASE, "out.png")
    panel = ctx["panels"][0]
    assert [layer["triangle"] for layer in panel["layers"]] == ["lower", "upper"]
    assert panel["colorbar"] is True
    assert panel["axopts"]["invert_y"] is True and panel["axopts"]["aspect"] == "equal"
    # A heatmap layer's Style resolves to mesh kwargs (colormap + limits), not line kwargs.
    assert panel["layers"][0]["style"] == {"cmap": "seismic", "vmin": -1.0, "vmax": 1.0}

    code = render_code(_matrix_figure(), TAHER_BASE, "out.png")
    ast.parse(code)
    assert code.count("_triangle(_C, 'lower', 0)") == 1
    assert code.count("_triangle(_C, 'upper', 0)") == 1
    assert code.count("fig.colorbar(") == 1  # one scale for the composed matrix


def test_a_colour_encoding_drops_the_layer_wide_colour():
    """A ``color`` ENCODING supplies the colour, so the layer's fixed one is dropped — on a scatter as on a line.

    They differ in what the encoding means (a third quantity per point, versus one artist per entry) but not in who wins: a scatter shaded by ``c=`` and a fixed ``color=`` name the same keyword twice. A scatter with NO colour encoding keeps its declared colour, which is what makes a marker layer drawable.
    """
    scatter = P.Layer(
        mark="scatter",
        used=P.DataRef(iri=EXP3_IRI, output="delta_omega"),
        encoding=P.Encoding(x="K", y="delta_omega", color="region"),
        style=P.Style(color="red"),
    )
    assert "color" not in resolve_layer(scatter, "cartesian", TAHER_BASE)["style"]

    marker = P.Layer(
        mark="scatter",
        used=P.DataRef(iri=EXP3_IRI, output="delta_omega"),
        encoding=P.Encoding(x="K", y="delta_omega"),
        style=P.Style(color="red"),
    )
    assert resolve_layer(marker, "cartesian", TAHER_BASE)["style"].get("color") == "red"

    line = P.Layer(
        used=P.DataRef(iri=EXP3_IRI, output="delta_omega"),
        encoding=P.Encoding(x="K", y="delta_omega", color="region"),
        style=P.Style(color="red"),
    )
    assert "color" not in resolve_layer(line, "cartesian", TAHER_BASE)["style"]


def test_annotations_default_base_dir_resolves_a_used_binding():
    """``panel_annotations`` defaults ``base_dir`` to a ``Path``, not the str ``'.'`` — a ``used`` binding routes base_dir into ``container_path``'s Path arithmetic, which a str would break."""
    panel = P.Panel(
        panel_key="a",
        kind="cartesian",
        annotations=[P.Annotation(text="r = {:.2f}", used=P.DataRef(iri="tvbo:x", output="v"))],
    )
    out = panel_annotations(panel)  # no base_dir -> the default must not raise
    assert out[0]["layer"] is not None


def test_triangle_gap_separates_the_two_halves():
    """`triangle_gap` slides the halves apart along the diagonal, so the two quantities do not touch — without it a data/model matrix reads as one continuous field."""
    figure = _matrix_figure()
    figure.panels["a"].triangle_gap = 7
    ctx = build_context(figure, TAHER_BASE, "out.png")
    assert ctx["panels"][0]["triangle_gap"] == 7
    code = render_code(figure, TAHER_BASE, "out.png")
    assert "_triangle(_C, 'lower', 7)" in code

    ns: dict = {}
    exec(compile(code, "<figure>", "exec"), ns)
    import numpy as np

    m = np.ones((4, 4))
    out = ns["_triangle"](m, "upper", 2)
    assert out.shape == (6, 6)  # widened by the gap
    assert np.isnan(np.diagonal(out, offset=0)).all()
    assert out[0, 3] == 1.0 and np.isnan(out[0, 2])  # band of NaN before the half starts


def test_triangle_masks_the_other_half():
    """The emitted ``_triangle`` helper keeps exactly one half and NaNs the rest."""
    ns: dict = {}
    exec(compile(render_code(_matrix_figure(), TAHER_BASE, "out.png"), "<figure>", "exec"), ns)
    import numpy as np

    m = np.arange(9.0).reshape(3, 3)
    upper, lower = ns["_triangle"](m, "upper"), ns["_triangle"](m, "lower")
    assert np.isnan(np.diag(upper)).all() and np.isnan(np.diag(lower)).all()
    assert upper[0, 2] == m[0, 2] and np.isnan(upper[2, 0])
    assert lower[2, 0] == m[2, 0] and np.isnan(lower[0, 2])
    with pytest.raises(ValueError, match="square"):
        ns["_triangle"](np.zeros((2, 3)), "upper")


def test_declared_ticks_stand_over_the_axis_rule():
    """A theme's rule places the ticks nobody declared; a DECLARED tick set is the paper's own frame and must win, so it is re-applied once the rule has run."""
    figure = _cartesian_figure()
    figure.panels["a"].xlabel = "modes"
    figure.panels["a"].xticks = [50, 100, 150, 200]
    ctx = build_context(figure, TAHER_BASE, "out.png")
    post = ctx["panels"][0]["post_axopts"]
    assert post == {"xticks": [50.0, 100.0, 150.0, 200.0]}  # labels are not clobbered, ticks are

    code = render_code(figure, TAHER_BASE, "out.png")
    ast.parse(code)
    assert code.index("_axis_rule.place(") < code.rindex("{'xticks': [50.0, 100.0, 150.0, 200.0]}")
    # A placeholder-only panel has no frame to restore.
    assert build_context(_placeholder_figure(), TAHER_BASE, "o.png")["panels"][0]["post_axopts"] == {}


def test_a_plain_panel_axis_writes_its_ticks_in_full():
    """`xtick_format: plain` on a panel writes 1000.0 and 1000.1 as they are, with no `+1e3` offset at the corner, as the theme's `plain` does for every axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns: dict = {}
    exec(compile(render_code(_cartesian_figure(), TAHER_BASE, "out.png"), "<figure>", "exec"), ns)
    fig, ax = plt.subplots()
    ax.plot([999.95, 1000.15], [0.0, 1.0])
    ax.set_xlim(999.95, 1000.15)
    ax.set_xticks([1000.0, 1000.1])
    ns["_apply_tick_format"](ax, {"xtick_format": "plain"})
    fig.canvas.draw()
    offset = ax.xaxis.get_offset_text().get_text()
    labels = [t.get_text().replace("$\\mathdefault{", "").rstrip("}$") for t in ax.get_xticklabels()]
    plt.close(fig)
    assert offset == "" and labels == ["1000.0", "1000.1"]


def test_a_drawn_tick_label_states_its_tick():
    """A label that rounds its tick by a visible share of the spacing, or repeats its neighbour, is widened; a true label, and a label on another scale, is left alone."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator, FormatStrFormatter, FuncFormatter

    ns: dict = {}
    exec(compile(render_code(_cartesian_figure(), TAHER_BASE, "out.png"), "<figure>", "exec"), ns)
    cases = [
        ([0.0, 1.0, 2.2, 3.2], FormatStrFormatter("%.0f")),
        ([0.001131, 0.001134], FormatStrFormatter("%.5f")),
        ([0.0, 0.5, 1.0], FormatStrFormatter("%.1f")),
        ([1e4, 2e4, 3e4], FuncFormatter(lambda v, _pos: f"{v / 1e4:.0f}")),
        ([0.0, 0.5, 1.0, 1.5, 2.0], FixedFormatter(["0", "0.5", "1", "0.5", "1"])),
        ([0.0, 0.001], FixedFormatter(["0", "1"])),
        ([0.5, 1.5, 2.5], FixedFormatter(["1", "2", "3"])),
        ([123400.0, 123450.0], FormatStrFormatter("%.2e")),
    ]
    fig, axes = plt.subplots(1, len(cases))
    for ax, (ticks, formatter) in zip(axes, cases, strict=True):
        ax.set_ylim(ticks[0], ticks[-1])
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(formatter)
    ns["_true_ticks"](fig)
    fig.canvas.draw()
    labels = [[t.get_text() for t in ax.get_yticklabels()] for ax in axes]
    plt.close(fig)
    assert labels[0] == ["0.0", "1.0", "2.2", "3.2"]
    assert labels[1] == ["0.001131", "0.001134"]
    assert labels[2] == ["0.0", "0.5", "1.0"]
    assert labels[3] == ["1", "2", "3"]
    assert labels[4] == ["0", "0.5", "1", "0.5", "1"], "two blocks that each count from 0 were rewritten as one scale"
    assert labels[5] == ["0", "1"], "mantissas beside an exponent were rewritten as the values themselves"
    assert labels[6] == ["1", "2", "3"], "the numbers naming three bins were rewritten as the bins' centres"
    assert labels[7] == ["123400", "123450"], "two ticks printing one number in exponent notation kept it"


def test_a_spine_ends_on_the_ticks_a_panel_declares():
    """Under a rule that trims spines, the spine ends on the ticks standing when the figure is finished, the declared ones included, and runs on to the data where the data passes the outer tick; with no such rule a declared tick moves no spine."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tvbo.report.plot import axis_rule

    ns: dict = {}
    exec(compile(render_code(_cartesian_figure(), TAHER_BASE, "out.png"), "<figure>", "exec"), ns)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0.2, 0.67])
    ax.spines["top"].set_visible(False)
    ns["_apply_axopts"](ax, {"yticks": [0.25, 0.75]})
    untrimmed = ax.spines["left"].get_bounds()
    axis_rule.frame(fig, {"spine_trim": True})
    bounds = ax.spines["left"].get_bounds()
    plt.close(fig)
    assert untrimmed is None
    assert bounds == (0.2, 0.75), "the data starts at 0.2, below the first tick, so the spine starts there"


def test_a_log_axis_numbers_only_the_ticks_a_panel_declares():
    """A log axis over less than a decade labels its minor ticks as well, so the ticks a panel declares are the only ones that carry a number, on either axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns: dict = {}
    exec(compile(render_code(_cartesian_figure(), TAHER_BASE, "out.png"), "<figure>", "exec"), ns)
    fig, ax = plt.subplots()
    ax.set(xscale="log", yscale="log", xlim=(3, 9), ylim=(3, 9))
    fig.canvas.draw()
    assert any(label.get_text() for label in ax.get_xticklabels(minor=True)), "the axis labels no minor tick by itself"
    ns["_apply_axopts"](ax, {"xticks": [3, 9], "yticks": [3, 9]})
    fig.canvas.draw()
    minor = [label.get_text() for axis in (ax.xaxis, ax.yaxis) for label in axis.get_ticklabels(minor=True)]
    plt.close(fig)
    assert not any(minor)


def test_powers_of_ten_keep_their_minus_under_computer_modern():
    r"""Under the `cm` math font matplotlib's `\mathdefault` has no minus sign, so a log axis would print a dummy symbol in `10^{-1}`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tvbo.report.plot import axis_rule

    with plt.rc_context({"mathtext.fontset": "cm"}):
        fig, ax = plt.subplots()
        ax.semilogy([1, 2], [1e-3, 1e1])
        axis_rule.powers_in_math_font(fig)
        fig.canvas.draw()
        labels = [tick.get_text() for tick in ax.get_yticklabels()]
        plt.close(fig)
    assert "${10^{-1}}$" in labels and not any("mathdefault" in label for label in labels)


def test_a_log_axis_keeps_its_own_base_under_computer_modern():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tvbo.report.plot import axis_rule

    with plt.rc_context({"mathtext.fontset": "cm"}):
        fig, ax = plt.subplots()
        ax.set_xscale("log", base=2)
        ax.plot([1, 2, 4, 64], [1, 2, 3, 4])
        axis_rule.powers_in_math_font(fig)
        fig.canvas.draw()
        labels = [tick.get_text() for tick in ax.get_xticklabels()]
        plt.close(fig)
    assert {"${2^{0}}$", "${2^{6}}$"} <= set(labels)


def test_custom_panel_legend_is_applied_after_its_drawer():
    """A custom panel's `legend:` names artists its drawer creates, and a custom panel gets no axis pass before it draws, so the legend rides the post-format pass. Without it the slot was accepted and silently never drawn."""
    figure = P.Figure(
        name="cl",
        layout="a",
        panels={"a": P.Panel(panel_key="a", kind="custom", render="bars", legend=P.Legend(loc="lower right", frame=False))},
    )
    post = build_context(figure, TAHER_BASE, "o.png")["panels"][0]["post_axopts"]
    assert post == {"legend": "lower right", "legend_frame": False}

    grammar = _cartesian_figure()
    grammar.panels["a"].legend = P.Legend(loc="upper left")
    assert "legend" not in build_context(grammar, TAHER_BASE, "o.png")["panels"][0]["post_axopts"]


def test_custom_panel_labels_are_applied_after_its_drawer():
    """A custom panel's `xlabel` and `ylabel` are the panel's, not its drawer's, and a custom panel gets no axis pass before it draws, so they ride the pass that follows it. Without it both were accepted and silently never drawn."""
    figure = P.Figure(
        name="cx",
        layout="a",
        panels={
            "a": P.Panel(
                panel_key="a", kind="custom", render="bars", xlabel="PMAT Question", ylabel="Correlation", ylabel_pad=2.0
            )
        },
    )
    assert build_context(figure, TAHER_BASE, "o.png")["panels"][0]["post_axopts"] == {
        "xlabel": "PMAT Question",
        "ylabel": "Correlation",
        "ylabel_pad": 2.0,
    }

    grammar = _cartesian_figure()
    grammar.panels["a"].xlabel = "time"
    assert "xlabel" not in build_context(grammar, TAHER_BASE, "o.png")["panels"][0]["post_axopts"]


def test_custom_panel_labels_reach_the_rendered_axes(tmp_path, monkeypatch):
    """The declared labels are on the axes of the figure that is saved, whether or not the figure takes the house rule, and a label the drawer set itself gives way to the declared one."""
    import sys
    import textwrap

    import matplotlib.figure

    (tmp_path / "study_label_panels.py").write_text(
        textwrap.dedent("""
        from tvbo.report.figures import register_panel

        @register_panel("demo_unlabelled_bars")
        def bars(fig, ax, ctx):
            ax.bar([1, 2, 3], [0.2, -0.1, 0.4])
            ax.set_ylabel("drawer's own")
    """)
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    saved, savefig = [], matplotlib.figure.Figure.savefig

    def recording_savefig(self, *args, **kwargs):
        saved.append([(ax.get_xlabel(), ax.get_ylabel()) for ax in self.axes])
        return savefig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", recording_savefig)
    try:
        for auto_format in (True, False):
            saved.clear()
            figure = P.Figure(
                name="cx",
                layout="a",
                auto_format=auto_format,
                code_modules=["study_label_panels"],
                panels={
                    "a": P.Panel(
                        panel_key="a",
                        kind="custom",
                        render="demo_unlabelled_bars",
                        xlabel="PMAT Question",
                        ylabel="Correlation",
                    )
                },
            )
            render(figure, str(tmp_path), str(tmp_path / "cx.png"))
            assert saved and ("PMAT Question", "Correlation") in saved[-1], (auto_format, saved)
    finally:
        CUSTOM_PANELS.pop("demo_unlabelled_bars", None)
        sys.modules.pop("study_label_panels", None)


def test_custom_panel_caption_names_no_mark_its_drawer_did_not_declare():
    """A custom panel's layers are drawn by its registered code, so an unmarked layer is captioned by its quantities alone; the grammar's line default described bar panels as lines."""
    layer = P.Layer(used=P.DataRef(analysis="fig1c_g", output="r"), encoding=P.Encoding(x="question", y="r"))
    custom = P.Panel(panel_key="a", kind="custom", render="bars", layers=[layer])
    assert _panel_descriptor(custom) == "r vs question from analysis fig1c_g"

    custom.layers[0].mark = "bar"
    assert _panel_descriptor(custom) == "bar of r vs question from analysis fig1c_g"

    grammar = P.Panel(
        panel_key="a",
        kind="cartesian",
        layers=[P.Layer(used=P.DataRef(analysis="fig1c_g", output="r"), encoding=P.Encoding(x="question", y="r"))],
    )
    assert _panel_descriptor(grammar) == "line of r vs question from analysis fig1c_g"


def test_custom_panel_caption_leaves_out_the_data_it_only_hands_its_drawer():
    """A custom panel's layer with neither mark nor encoding binds data for the registered code to draw as it sees fit, so it adds no "custom (X_S1)" to the caption; a layer that declares an encoding still does."""
    data = [P.Layer(used=P.DataRef(analysis="trajectories", output=name)) for name in ("X_S1", "Z_S1")]
    custom = P.Panel(panel_key="b", kind="custom", render="study_overview", layers=data, description="Study structure.")
    assert _panel_descriptor(custom) == ""

    custom.layers.append(P.Layer(used=P.DataRef(analysis="fig1c_g", output="r"), encoding=P.Encoding(x="question", y="r")))
    assert _panel_descriptor(custom) == "r vs question from analysis fig1c_g"


def test_a_panel_that_says_nothing_leaves_no_letter_in_the_caption():
    """Where the figure's description explains the panels itself, a lettered panel with no label, descriptor or description of its own adds no bare "**(a)**" after it."""
    silent = P.Panel(
        panel_key="a",
        kind="custom",
        render="connectome",
        layers=[P.Layer(used=P.DataRef(analysis="connectome", output="weights"))],
    )
    spoken = P.Panel(panel_key="b", kind="custom", render="study_overview", description="Study structure.")
    figure = P.Figure(name="f", layout="ab", description="(a) Connectome.", panels={"a": silent, "b": spoken})
    assert compose_caption(figure) == "(a) Connectome. **(b)** Study structure."


def test_shared_scale_unifies_a_panel_group():
    """Hidden tick labels assert a scale the panels must actually be on, so a declared group ends on the union of its limits."""
    figure = _cartesian_figure()
    figure.share_y = ["a,b"]
    figure.share_x = ["a,b"]
    code = render_code(figure, TAHER_BASE, "out.png")
    ast.parse(code)
    assert build_context(figure, TAHER_BASE, "out.png")["shared_scales"] == {"x": [["a", "b"]], "y": [["a", "b"]]}
    assert "_share_scale(axd, ['a', 'b'], 'y')" in code
    assert "_share_scale(axd, ['a', 'b'], 'x')" in code
    assert code.index("_axis_rule.place(") < code.index(
        "_share_scale(axd, ['a', 'b'], 'y')"
    )  # the union is the last word on the limits
    assert (
        "shared={_n: [[axd[_k] for _k in _g if _k in axd] for _g in _gs] for _n, _gs in {'x': [['a', 'b']], 'y': [['a', 'b']]}.items()}"
        in code
    ), "the rule is told the groups, so it places their ticks from one common extent"

    undeclared = render_code(_cartesian_figure(), TAHER_BASE, "out.png")
    assert "_share_scale(axd, [" not in undeclared  # the helper is always defined; nothing calls it


def test_a_blanked_slot_is_not_the_axis_rules_to_place():
    """A colour-scale slot blanks its host axes and a 3-D axes has no flat frame; a rule that placed ticks or moved spines on either would draw a scale where the figure shows none."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tvbo.report.plot import axis_rule

    fig = plt.figure()
    blank, solid = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2, projection="3d")
    blank.plot([0.3, 9.7], [0.3, 9.7])
    blank.set_axis_off()
    solid.plot([0.3, 9.7], [0.3, 9.7], [0.3, 9.7])
    before = (blank.get_xlim(), blank.spines["left"].get_position(), solid.get_xlim())
    rule = {"ticks": "round", "axis_ends": "ticks", "spine_offset": 0.02, "spine_trim": True}
    axis_rule.place(fig, rule)
    axis_rule.frame(fig, rule)
    after = (blank.get_xlim(), blank.spines["left"].get_position(), solid.get_xlim())
    plt.close(fig)
    assert before == after and not blank.axison


def test_annotation_binds_a_computed_number():
    """A statistic printed on a panel is READ from the container and formatted, never typed into the spec — the figure-side of "nothing hardcoded"."""
    figure = _cartesian_figure()
    figure.panels["a"].annotations = [
        P.Annotation(text="r = {:.2f}", loc="lower left", used=P.DataRef(iri=EXP3_IRI, output="r")),
        P.Annotation(text="literal", x=0.5, y=0.5),
    ]
    ctx = build_context(figure, TAHER_BASE, "out.png")
    bound, plain = ctx["panels"][0]["annotations"]
    assert bound["layer"]["output"] == "r"
    # The container path only resolves to a real file where the Taher2019 fixture is checked out; elsewhere it is "" (the same gate the data-backed tests skip on).
    if _EXP3_CONTAINER:
        assert Path(bound["layer"]["container"]).is_file()
    assert plain["layer"] is None

    code = render_code(figure, TAHER_BASE, "out.png")
    ast.parse(code)
    assert "_format_fields('r = {:.2f}', " in code
    assert "_txt = 'literal'" in code


def test_color_encoding_draws_one_line_per_entry():
    """`color:` on a line layer fans one line per entry of that dim — or of a NON-dim coordinate, so regions are labelled by name and not by atlas number."""
    figure = _cartesian_figure()
    layer = figure.panels["a"].layers[0]
    layer.encoding = P.Encoding(x="time", color="parcel_name")
    layer.style = P.Style(colormap="turbo", color="red")
    ctx = build_context(figure, TAHER_BASE, "out.png")
    resolved = ctx["panels"][0]["layers"][0]
    assert resolved["color"] == "parcel_name" and resolved["cmap"] == "turbo"
    assert "color" not in resolved["style"]  # the map supplies it, one value per line

    code = render_code(figure, TAHER_BASE, "out.png")
    ast.parse(code)
    assert "_fan_entries(_ds, _da, 'parcel_name', 'turbo', True)" in code, "the fan reads the declared scale"

    ns: dict = {}
    exec(compile(code, "<figure>", "exec"), ns)
    import numpy as np
    import xarray as xr

    da = xr.DataArray(
        np.zeros((2, 3)),
        dims=["parcel", "time"],
        coords={"parcel": [181, 186], "parcel_name": ("parcel", ["L_V1_ROI", "L_V4_ROI"])},
    )
    # A coord or a dim only orders the lines along the map; a sibling variable measured once per entry carries the value that shades them.
    assert color_dim(None, da, "parcel_name") == ("parcel", ["L_V1_ROI", "L_V4_ROI"], None)
    assert color_dim(None, da, "parcel") == ("parcel", ["181", "186"], None)
    ds = xr.Dataset({"amplitude": xr.DataArray(np.array([2.0, 5.0]), dims=["parcel"])})
    dim, labels, values = color_dim(ds, da, "amplitude")
    assert (dim, labels) == ("parcel", ["181", "186"])  # labels come from the fanned dim, not an unrelated coord
    assert list(values) == [2.0, 5.0]


def test_colorbar_suppressed_by_opt():
    """`colorbar: false` drops the scale where the paper prints none."""
    figure = _matrix_figure()
    figure.panels["a"].colorbar = P.Colorbar(show=False)
    ctx = build_context(figure, TAHER_BASE, "out.png")
    assert ctx["panels"][0]["colorbar"] is False
    assert "fig.colorbar(" not in render_code(figure, TAHER_BASE, "out.png")


# --------------------------------------------------------------------------- render round-trip


@requires_exp3
def test_render_writes_png(tmp_path):
    """A cartesian figure over the real exp-3 container renders to a non-empty PNG."""
    out = tmp_path / "delta_omega.png"
    fig = render(_cartesian_figure(name="rt"), TAHER_BASE, str(out))
    assert out.is_file()
    assert out.stat().st_size > 0
    assert fig is not None  # render returns the matplotlib Figure


@requires_exp3
def test_render_guarded_missing_container_does_not_raise(tmp_path):
    """A guarded panel whose container is missing renders via the placeholder path."""
    out = tmp_path / "guarded.png"
    figure = P.Figure(
        name="guarded",
        layout="a",
        panels={
            "a": P.Panel(
                panel_key="a",
                kind="cartesian",
                placeholder="no data",
                layers=[
                    P.Layer(
                        used=P.DataRef(iri=MISSING_IRI, output="delta_omega"),
                        encoding=P.Encoding(x="KuramotoInertia.K", y="delta_omega"),
                    )
                ],
            )
        },
    )
    # Must not raise despite the missing container — the try/except placeholder catches it.
    render(figure, TAHER_BASE, str(out))
    assert out.is_file()
    assert out.stat().st_size > 0


# --------------------------------------------------------------------------- figure_workflow


def _rule_overrides():
    """A WorkflowConfig whose slurm block seeds figure render resources."""
    return P.WorkflowConfig(slurm=P.WorkflowEngineConfig(cpus_per_task=4, mem="8G", time="02:00:00", partition="gpu"))


def test_emit_figure_rules_resources():
    """Rule text carries a ``rule fig_...`` and a ``resources:`` block from the overrides."""
    figure = _cartesian_figure(name="taher_fig1", workflow_overrides=_rule_overrides())
    text = fw.emit_figure_rules([figure], base_dir=TAHER_BASE)

    assert "rule fig_taher_fig1:" in text
    assert "resources:" in text
    # 8G -> 8192 MiB (Slurm sizes are binary), 02:00:00 -> 120 min, cpus_per_task passed through, partition surfaced.
    assert "cpus_per_task=4" in text
    assert "mem_mb=8192" in text
    assert "runtime=120" in text
    assert 'slurm_partition="gpu"' in text
    assert "output:" in text
    assert "figures/taher_fig1.png" in text


@requires_exp3
def test_emit_figure_rules_input_is_resolved_container():
    """A layer's PROV ``used`` container becomes the render rule's ``input:``."""
    figure = _cartesian_figure(name="taher_fig1")
    text = fw.emit_figure_rules([figure], base_dir=TAHER_BASE)
    assert "input:" in text
    assert _EXP3_CONTAINER in text  # the exact resolved container path is the dependency


def test_emit_figure_rules_no_input_when_unresolved():
    """A figure whose container cannot resolve emits a rule but no ``input:`` block."""
    figure = _cartesian_figure(name="orphan", iri=MISSING_IRI)
    text = fw.emit_figure_rules([figure], base_dir=TAHER_BASE)
    assert "rule fig_orphan:" in text
    # No resolvable container -> the rule declares no inputs (can't depend on a missing file).
    assert "input:" not in text


@requires_exp3
def test_emit_figure_rules_input_from_annotation_used():
    """An annotation's PROV ``used`` registers the render rule's ``input:`` just like a layer's does — a panel whose only binding to a run is a computed statistic still waits for it."""
    figure = P.Figure(
        name="annot_only",
        layout="a",
        panels={
            "a": P.Panel(
                panel_key="a",
                kind="cartesian",
                # The layer resolves nothing; the only live edge is the annotation.
                layers=[
                    P.Layer(
                        used=P.DataRef(iri=MISSING_IRI, output="delta_omega"),
                        encoding=P.Encoding(x="KuramotoInertia.K", y="delta_omega"),
                    )
                ],
                annotations=[P.Annotation(text="r = {:.2f}", used=P.DataRef(iri=EXP3_IRI, output="delta_omega"))],
            )
        },
    )
    text = fw.emit_figure_rules([figure], base_dir=TAHER_BASE)
    assert "input:" in text
    assert _EXP3_CONTAINER in text


def test_annotation_tail_anchors_on_a_computed_point():
    """An arrow tail declared with ``tail_x``/``tail_used`` is READ from the container.

    The callout convention this serves is a paper's "this point produced that picture" arrow. Its tail has to sit on a value the run computed — a curve's height at a marked x — and typing that height into the spec would make the arrow drift the moment the curve moved, which is the whole failure mode declarative figures exist to remove.
    """
    fig = _cartesian_figure()
    fig.panels["a"].annotations = [
        P.Annotation(
            text="",
            x=0.4,
            y=0.6,
            tail_x=25.0,
            tail_used=P.DataRef(iri=EXP3_IRI, output="delta_omega"),
        )
    ]
    code = render_code(fig, TAHER_BASE, "out.png")
    ast.parse(code)
    assert "_ty = _load_scalar(" in code
    assert 'xytext=(25.0, _ty), textcoords="data"' in code
    assert 'xy=(0.4, 0.6), xycoords="axes fraction"' in code


def test_annotation_without_a_tail_keeps_the_offset_arrow():
    """``arrow`` alone still means an axes-fraction offset — the tail slots are additive."""
    fig = _cartesian_figure()
    fig.panels["a"].annotations = [P.Annotation(text="hi", x=0.4, y=0.6, arrow=[-0.1, 0.05])]
    code = render_code(fig, TAHER_BASE, "out.png")
    ast.parse(code)
    assert 'textcoords="axes fraction"' in code
    assert 'textcoords="data"' not in code


def test_a_square_heatmap_is_oriented_by_dim_name_not_by_shape():
    """Matplotlib's ``pcolormesh`` reads (y, x); a square grid cannot say which orientation it holds.

    Deciding by shape transposes every square heatmap, so a field varying along the y parameter is drawn varying along x — a wrong figure that looks entirely plausible. The dim ORDER of the bound array is what settles it.
    """
    import numpy as np
    import xarray as xr

    from tvbo.report.figures.containers import heatmap_orientation

    # rows = the y parameter, cols = the x parameter: exactly how a swept container arrives.
    C = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    da = xr.DataArray(C, dims=["rho_ppc", "rho_pfc"])
    out = heatmap_orientation(da, C, "rho_pfc", "rho_ppc", 3, 3)
    np.testing.assert_allclose(out, C)  # already (y, x): must NOT transpose

    da_t = xr.DataArray(C.T, dims=["rho_pfc", "rho_ppc"])
    out_t = heatmap_orientation(da_t, C.T, "rho_pfc", "rho_ppc", 3, 3)
    np.testing.assert_allclose(out_t, C)  # (x, y): transposed back to (y, x)


def test_a_heatmap_whose_channels_are_not_dims_keeps_the_shape_fallback():
    """A matrix addressed by index has no names to decide on, so the old test still applies."""
    import numpy as np
    import xarray as xr

    from tvbo.report.figures.containers import heatmap_orientation

    C = np.arange(6.0).reshape(2, 3)
    da = xr.DataArray(C, dims=["a", "b"])
    np.testing.assert_allclose(heatmap_orientation(da, C, "x", "y", 2, 3), C.T)
    np.testing.assert_allclose(heatmap_orientation(da, C, "x", "y", 3, 2), C)


def test_the_heatmaps_coordinate_arrays_follow_the_dim_names_too():
    """The index fallback must index each channel by ITS dim, not by axis position.

    Orientation is decided by dim name, so `_x`/`_y` have to agree: on a NON-square array whose dims run (y, x) and which carries no coordinate on either, indexing x by axis 0 hands pcolormesh an x of the y axis's length and it raises — while a square array silently transposes the field instead.
    """
    import re

    import numpy as np
    import xarray as xr

    import tvbo
    from tvbo.report.figures.containers import heatmap_orientation

    src = (Path(tvbo.__file__).parent / "report" / "figures" / "tvbo-bsplot-figure.py.mako").read_text()
    body = re.search(r"def _coord\(da, name, axis\):.*?\n    return np\.arange\(da\.shape\[axis\]\)\n", src, re.S)

    ns = {"np": np, "_resolve_dim": resolve_dim}
    exec(compile(body.group(0), "<coord>", "exec"), ns)
    _coord = ns["_coord"]

    da = xr.DataArray(np.zeros((5, 3)), dims=["rho_ppc", "rho_pfc"])  # (y, x), no coords
    _x = _coord(da, "rho_pfc", 0)
    _y = _coord(da, "rho_ppc", 1)
    assert (len(_x), len(_y)) == (3, 5)

    C = heatmap_orientation(da, np.asarray(da.values), "rho_pfc", "rho_ppc", len(_x), len(_y))
    assert C.shape == (len(_y), len(_x)), "pcolormesh(x, y, C) needs C shaped (len(y), len(x))"


# --------------------------------------------------------------- encoding resolves to a variable


def _abscissa_container(path):
    """An analysis container whose abscissa is a data VARIABLE, not a coordinate.

    This is the ordinary shape for an analysis that returns a table: `equilibrium_manifold_beta` and friends write one row per point, so both the control value and the response are variables along an anonymous row dim that carries no coordinate at all.
    """
    import numpy as np
    import xarray as xr

    beta = np.linspace(0.0, 2.65, 41)
    xr.Dataset(
        {
            "observation__beta": ("row", beta),
            "observation__rate": ("row", 0.02 + 0.05 / (1.0 + np.exp(6.227 * (beta - 2.025)))),
        }
    ).to_netcdf(path, engine="h5netcdf")
    return beta


def test_an_x_encoding_naming_a_variable_plots_against_that_variable(tmp_path):
    """`x: beta` means the values of `beta`, whichever way the container happens to store it.

    A positional-index fallback here is the worst kind of defect: it draws a smooth, plausible curve against the wrong abscissa and nothing raises. In the case that found this, the abscissa became 0..400 while the panel declared `xlim: [1, 3]`, so the figure showed the first three samples of a sigmoid as a flat line at its upper asymptote.
    """
    import numpy as np

    results = _results(tmp_path)
    beta = _abscissa_container(results / "ana-transfer_result.h5")
    container_path.cache_clear()

    fig = _cartesian_figure(iri="tvbo:result/S/transfer", output="rate", name="fig_x_var")
    fig.panels["a"].layers[0].encoding = P.Encoding(x="beta", y="rate")
    code = render_code(fig, base_dir=tmp_path)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = {}
    exec(compile(code, "<emitted>", "exec"), ns)
    mpl_fig, ax = plt.subplots()
    ns["_panel_a"](mpl_fig, ax)  # the emitted panel, drawing through whatever it resolves x with
    got = np.asarray(ax.lines[0].get_xdata())
    plt.close(mpl_fig)

    np.testing.assert_allclose(got, beta)
    assert not np.allclose(got, np.arange(len(beta))), "abscissa fell back to a positional index"


def test_an_encoding_that_names_nothing_raises_rather_than_indexing(tmp_path):
    """An unresolvable name is a mistake in the spec, and silence turns it into a wrong figure."""
    results = _results(tmp_path)
    _abscissa_container(results / "ana-transfer_result.h5")
    container_path.cache_clear()

    fig = _cartesian_figure(iri="tvbo:result/S/transfer", output="rate", name="fig_x_bad")
    fig.panels["a"].layers[0].encoding = P.Encoding(x="no_such_thing", y="rate")
    code = render_code(fig, base_dir=tmp_path)

    ns = {}
    exec(compile(code, "<emitted>", "exec"), ns)
    ds = ns["_open"](str((results / "ana-transfer_result.h5").resolve()))
    with pytest.raises(KeyError, match="names neither a coordinate"):
        ns["_channel"](ds, ns["_var"](ds, "rate"), "no_such_thing", 0)


def test_a_transform_declared_on_the_used_ref_reaches_the_plotted_values(tmp_path):
    """`transform:` is a slot on DataRef as well as on Layer, and both name the same registry.

    Honouring only one of the two is worse than rejecting the other: the schema accepts the declaration, `extra="forbid"` never fires, and the panel draws untransformed data under the axis label the transform was declared for. The study that found this had 28 such layers -- every log scale and every -log10 p in it was inert, and eight of its fourteen figures were wrong with nothing raised.
    """
    import numpy as np

    results = _results(tmp_path)
    beta = _abscissa_container(results / "ana-transfer_result.h5")
    container_path.cache_clear()

    @register_transform("_test_negate")
    def _negate(da):
        return -da

    fig = _cartesian_figure(iri="tvbo:result/S/transfer", output="rate", name="fig_ref_tf")
    layer = fig.panels["a"].layers[0]
    layer.encoding = P.Encoding(x="beta", y="rate")
    layer.used.transform = "_test_negate"
    code = render_code(fig, base_dir=tmp_path)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = {}
    exec(compile(code, "<emitted>", "exec"), ns)
    mpl_fig, ax = plt.subplots()
    ns["_panel_a"](mpl_fig, ax)
    got = np.asarray(ax.lines[0].get_ydata())
    plt.close(mpl_fig)

    assert np.all(got < 0), "the DataRef transform never reached the emitted panel"
    np.testing.assert_allclose(got, -(0.02 + 0.05 / (1.0 + np.exp(6.227 * (beta - 2.025)))))


def test_a_layer_transform_runs_before_the_selection_and_a_ref_transform_after_it():
    """The two slots differ only in where they sit relative to ``sel``, so the emitted order is the contract."""
    fig = _cartesian_figure(name="fig_tf_order")
    layer = fig.panels["a"].layers[0]
    layer.transform = "_before"
    layer.used.transform = "_after"
    layer.used.sel = {"row": P.Argument(name="row", value=0)}
    code = render_code(fig, base_dir=TAHER_BASE)

    body = code[code.index("def _panel_a") :]
    before, sel, after = (body.index(x) for x in ("'_before'", "_select(_da, ", "'_after'"))
    assert before < sel < after


@requires_exp3
def test_declared_colorbar_ticks_survive_the_shared_format_pass():
    """A panel that declares `colorbar_ticks` must get those marks, not the renderer's.

    ``bsplot.style.format_colorbar`` places ticks of its own, and it runs INSIDE the tidy-up pass — so ticks applied before it were silently replaced by the data's own min/mid/max. The bar still looked plausible, which is why the substitution went unnoticed: the panel has to be handed the list, not a flag saying one existed.
    """
    fig = _cartesian_figure()
    panel = fig.panels["a"]
    panel.kind = "heatmap"
    panel.colorbar = P.Colorbar(show=True, ticks=[-0.3, 0.3, 0.9])
    code = render_code(fig, TAHER_BASE, "out.png")
    ast.parse(code)
    assert "_COLORBAR_POST.append((_cb, None, [-0.3, 0.3, 0.9]))" in code
    body = code.split("def _format_colorbar(")[1].split("\ndef ")[0]
    shared, restore = body.index("bsplot.style.format_colorbar("), body.index("axis.set_ticks(_ticks_in_scale(cb, declared))")
    assert shared < restore, "the declared ticks must be re-applied AFTER the pass that overwrites them"


def _drawn_image_figure():
    """A figure whose one panel is the image ``drawn.png``, drawn by the script ``draw.py``."""
    return P.Figure(
        name="fig_drawn",
        layout="a",
        panels={"a": P.Panel(panel_key="a", kind="image", path="drawn.png", source="draw.py")},
    )


def test_an_image_source_is_rendered_by_the_script_not_by_writing_it(tmp_path):
    """Writing a figure's script, as freezing a workflow kit does, runs no image source; running the script renders the image before placing it."""
    (tmp_path / "draw.py").write_text(
        "import sys\nimport matplotlib.pyplot as plt\nplt.imsave(sys.argv[1], [[0.0, 1.0], [1.0, 0.0]])\n"
    )
    fig = _drawn_image_figure()
    code = render_code(fig, tmp_path, str(tmp_path / "out.png"))
    assert "_capture('draw.py', " in code
    assert not (tmp_path / "drawn.png").exists(), "generating the script ran the image's source"
    render(fig, tmp_path, str(tmp_path / "out.png"))
    assert (tmp_path / "drawn.png").is_file() and (tmp_path / "out.png").is_file()


def test_a_figure_drawn_on_its_own_lands_where_a_study_run_puts_it(tmp_path):
    """``Figure.render`` with only a study root writes the image and its script into that study's figures directory, as ``tvbo figure render`` does."""
    from tvbo.specify.sources.study_layout import study_path

    (tmp_path / "draw.py").write_text("import sys\nimport matplotlib.pyplot as plt\nplt.imsave(sys.argv[1], [[0.0, 1.0]])\n")
    image = _drawn_image_figure().render(base_dir=tmp_path)
    assert image.path.parent == study_path("figures", tmp_path)
    assert image.path.is_file() and image.script.is_file()


def test_an_image_source_resolves_from_any_directory_the_script_runs_in(tmp_path, monkeypatch):
    """A study root given relative to where the script is generated reaches the script absolute, as the image's `path` does."""
    monkeypatch.chdir(tmp_path)
    code = render_code(_drawn_image_figure(), "study", "out.png")
    assert f"base_dir={str(tmp_path.resolve() / 'study')!r}" in code


# --------------------------------------------------------------------------- animation


def _animated_figure(**animation_kw):
    """A two-panel figure animated over ``time``: a network map and the course a cursor sweeps."""
    used = dict(iri=EXP3_IRI, output="delta_omega")
    return P.Figure(
        name="fig_anim",
        layout="a/b",
        animation=P.Animation(**{"over": "time", "frames": 5, "fps": 10, **animation_kw}),
        panels={
            "a": P.Panel(
                panel_key="a",
                kind="network",
                layers=[P.Layer(used=P.DataRef(**used))],
                network={"connectome": "tvbo:DesikanKilliany"},
            ),
            "b": P.Panel(
                panel_key="b",
                kind="cartesian",
                layers=[
                    P.Layer(used=P.DataRef(**used), mark="line", frame="static", encoding=P.Encoding(x="time")),
                    P.Layer(used=P.DataRef(**used), mark="rule", frame="cursor", encoding=P.Encoding(x="time")),
                ],
            ),
        },
    )


def test_output_format_is_the_movie_when_a_figure_animates():
    """An animated figure's one output is its movie; a still beside it would be two artefacts claiming to be one figure."""
    assert output_format(_cartesian_figure()) == "png"
    assert output_format(_animated_figure()) == "gif"
    assert output_format(_animated_figure(format="mp4")) == "mp4"


def test_animation_reaches_the_context_with_its_sources():
    """The frame count is a property of the FIGURE, so every layer the frames move is collected once; a static layer says nothing about how long the movie is."""
    ctx = build_context(_animated_figure(), TAHER_BASE, "out.gif")
    assert ctx["animation"] == {"over": "time", "frames": 5, "fps": 10, "format": "gif", "still": None, "window": None}
    assert ctx["mosaic_kwargs"]["mosaic"] == "a\nb"
    assert len(ctx["animated_sources"]) == 1, "the moving map and the cursor read one output, so it is measured once"


def test_a_cursor_alone_drives_the_frames():
    """A figure whose traces are all static still animates: the cursor sweeping across them is what the frames advance through."""
    fig = _animated_figure()
    del fig.panels["a"]
    fig.layout = "b"
    fig.panels["b"].layers[1].used = P.DataRef(iri=EXP3_IRI, output="omega_profile")
    ctx = build_context(fig, TAHER_BASE, "out.gif")
    assert [pair[1] for pair in ctx["animated_sources"]] == ["omega_profile"]


def _frame_positions_fn(code: str):
    """The emitted ``_frame_positions`` bound to an in-memory container, so its arithmetic is tested without a run."""
    import numpy as np
    import xarray as xr

    source = code[code.index("def _frame_positions(") :]
    source = source[: source.index("\ndef ")]
    da = xr.DataArray(np.zeros((21, 2)), dims=("time", "node"), coords={"time": np.arange(21) * 0.5})

    namespace = {
        "np": np,
        "_open": lambda container: None,
        "_output_array": lambda ds, container, output: da,
        "_resolve_dim": resolve_dim,
        "_HOLDS": HOLDS,
    }
    exec(source, namespace)
    return namespace["_frame_positions"]


def test_an_animation_window_keeps_the_frames_inside_it():
    """`window` is read in the dimension's own coordinate: frames over [2, 6] of a half-second axis stay on samples 4 to 12, evenly spaced."""
    fig = _animated_figure(window=[2.0, 6.0])
    ctx = build_context(fig, TAHER_BASE, "out.gif")
    assert ctx["animation"]["window"] == [2.0, 6.0]
    code = render_code(fig, TAHER_BASE, "out.gif")
    assert ", [2.0, 6.0])" in code, "the window reaches the emitted frame positions"
    positions = _frame_positions_fn(code)
    assert positions([["c", "x"]], "time", 5, [2.0, 6.0]) == [4, 6, 8, 10, 12]
    assert positions([["c", "x"]], "time", None, [9.5, 30.0]) == [19, 20]
    assert positions([["c", "x"]], "time", 3) == [0, 10, 20], "without a window the whole axis is covered"


def test_an_animation_window_is_one_ascending_pair():
    """A window that is not `[start, end]` with start before end is refused rather than animating nothing."""
    for window in ([6.0, 2.0], [1.0, 2.0, 3.0]):
        with pytest.raises(ValueError, match="ascending pair"):
            build_context(_animated_figure(window=window), TAHER_BASE, "out.gif")


def test_a_still_figure_carries_no_animation_machinery():
    """The animated path is emitted only when a figure declares one — a still keeps the plain savefig."""
    code = render_code(_cartesian_figure(), TAHER_BASE, "out.png")
    ast.parse(code)
    assert "_FuncAnimation(" not in code
    assert "_compose(fig, axd)" in code


def test_render_code_emits_one_composition_shared_by_the_still_and_every_frame():
    """A frame is a full re-composition of the same mosaic, which is what keeps a still and a movie from disagreeing."""
    code = render_code(_animated_figure(), TAHER_BASE, "out.gif")
    ast.parse(code)
    assert "def _compose(fig, axd, _pos=None, _pinned=None, _settled=None):" in code
    assert "fig.subplot_mosaic(**{'mosaic': 'a\\nb'})" in code
    assert "_movie_writer('gif', 10)" in code


def test_the_still_is_saved_before_the_movie():
    """The still shows the frame it declares: saved after the movie, matplotlib's finished animation redraws frame 0 into it on the savefig draw."""
    code = render_code(_animated_figure(still=3), TAHER_BASE, "out.gif")
    ast.parse(code)
    assert code.index("_frame(min(3, len(_POS) - 1))") < code.index("_FuncAnimation(fig, _frame")


def test_a_movie_draws_ahead_only_the_panels_whose_axes_the_frames_move():
    """A network map spans the same brain on every frame, so only the course its cursor sweeps is drawn ahead of the frames to pin its axes, and the first frame is not drawn a second time as the animation's init."""
    ctx = build_context(_animated_figure(), TAHER_BASE, "out.gif")
    assert ctx["measured_panels"] == ["b"]
    code = render_code(_animated_figure(), TAHER_BASE, "out.gif")
    ast.parse(code)
    measure = code[code.index("def _measure(") : code.index("return _extents(_m)")]
    assert "_panel_b(" in measure and "_panel_a(" not in measure
    assert "init_func=lambda: []" in code

    fig = _animated_figure()
    del fig.panels["b"]
    fig.layout = "a"
    code = render_code(fig, TAHER_BASE, "out.gif")
    ast.parse(code)
    assert "def _measure(" not in code and "_PINNED = {}" in code, "a movie of fixed extents measures nothing"


def test_frame_roles_are_emitted_per_layer():
    """`static` is drawn whole, `cursor` draws the frame's own coordinate, and everything else advances."""
    code = render_code(_animated_figure(), TAHER_BASE, "out.gif")
    panel_a = code[code.index("def _panel_a") : code.index("def _panel_b")]
    panel_b = code[code.index("def _panel_b") :]

    assert "_frame_ctx(" in panel_a, "a drawer-kind panel must be handed the frame it draws"
    assert "_frame_coord(_ds, _da, 'time'" in panel_b, "the cursor reads the frame's coordinate"
    assert panel_b.count("_at(_da, 'time', _pos)") == 0, "neither a static layer nor a cursor is sliced"


def test_a_trail_layer_draws_its_history_up_to_the_frame():
    """`trail` keeps everything from the start of the animated dimension to now, so an orbit grows as it is traced instead of shrinking to one dot."""
    fig = _animated_figure()
    fig.panels["b"].layers = [
        P.Layer(used=P.DataRef(iri=EXP3_IRI, output="delta_omega"), mark="line", frame="trail", encoding=P.Encoding(x="time"))
    ]
    code = render_code(fig, TAHER_BASE, "out.gif")
    ast.parse(code)
    panel_b = code[code.index("def _panel_b") :]
    assert "_at(_da, 'time', _pos, True)" in panel_b

    import numpy as np
    import xarray as xr

    da = xr.DataArray(np.arange(10.0), dims=["time"])
    trail = {"frame_dim": "time", "frame_pos": 3, "frame": "trail"}
    assert load_frame(da, trail).values.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert load_frame(da, {**trail, "frame": "slice"}).values.tolist() == 3.0


def test_a_declared_still_is_saved_beside_the_movie():
    """A movie cannot reach a printed page, so `still:` names the frame that also becomes an image."""
    code = render_code(_animated_figure(still=2), TAHER_BASE, "out.gif")
    ast.parse(code)
    assert "_frame(min(2, len(_POS) - 1))" in code
    assert "fig.savefig('out.png'" in code


def test_an_unknown_movie_format_is_refused():
    with pytest.raises(ValueError, match="not one of gif, mp4"):
        build_context(_animated_figure(format="webm"), TAHER_BASE, "out.webm")


# --------------------------------------------------------------------------- network panel


def test_network_is_a_builtin_panel_needing_no_code_modules():
    """`kind: network` draws through the adapter's own registered panel, like surface and volume."""
    assert "network" in CUSTOM_PANELS
    code = render_code(_animated_figure(), TAHER_BASE, "out.gif")
    assert "_registered(_CP, 'network', \"custom panel\")" in code


def test_network_panel_without_a_connectome_says_so():
    """The panel draws the network, not the result, so with no connectome named and no experiment bound it says so rather than guessing."""
    with pytest.raises(ValueError, match="declare `network:`"):
        network_panel(None, None, {"opts": {}, "layers": []})


def _three_node_network(path):
    """A three-region network with positions, written as a run freezes one beside its result."""
    path.write_text(
        "label: three\n"
        "nodes:\n"
        "  - {id: 0, label: A, position: {x: 0.0, y: 0.0, z: 0.0}}\n"
        "  - {id: 1, label: B, position: {x: 10.0, y: 0.0, z: 0.0}}\n"
        "  - {id: 2, label: C, position: {x: 0.0, y: 10.0, z: 0.0}}\n"
        "edges:\n"
        "  - {source: 0, target: 1, parameters: {weight: {value: 1.0}}}\n"
        "  - {source: 1, target: 2, parameters: {weight: {value: 0.5}}}\n"
    )
    return path


def test_network_panel_draws_the_network_its_experiment_ran_on(tmp_path):
    """Unnamed, the connectome is the copy a run freezes beside its result, so a figure of a run draws the graph the run used."""
    net = _three_node_network(tmp_path / "exp-1_model-M_network.yaml")
    container = tmp_path / "exp-1_model-M_result.h5"
    assert _frozen_network([{"container": str(container)}]) == str(net)
    assert _frozen_network([{"container": str(tmp_path / "ana-x_result.h5")}]) is None


def test_a_per_edge_layer_colours_the_edges_placed_by_label(tmp_path):
    """A matrix over `node_i`/`node_j` is reconciled with the network by name along both axes, so a connectome's weights land on the edges they belong to whatever order the analysis wrote them in."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import xarray as xr

    order = ["C", "A", "B"]
    m = xr.DataArray(np.arange(9.0).reshape(3, 3), dims=["node_i", "node_j"], coords={"node_i": order, "node_j": order})
    placed = _edge_values(m, ["A", "B", "C"], "net")
    assert placed[0, 1] == m.sel(node_i="A", node_j="B").item()
    assert placed[2, 0] == m.sel(node_i="C", node_j="A").item()
    assert _edge_values(m.isel(node_j=0), ["A", "B", "C"], "net") is None, "a per-node layer is not an edge layer"

    container = tmp_path / "ana-w_result.h5"
    xr.Dataset({"w": m}).to_netcdf(container, engine="h5netcdf")
    net = _three_node_network(tmp_path / "net.yaml")
    ctx = {
        "opts": {"network": str(net), "edge_percentile": 0.0},
        "layers": [{"container": str(container), "output": "w"}],
        "base_dir": str(tmp_path),
    }

    from bsplot import graph as surface_graph

    drawn = {}
    real = surface_graph.plot_network_on_surface
    surface_graph.plot_network_on_surface = lambda G, **kw: drawn.update(G=G, **kw)
    fig, ax = plt.subplots()
    try:
        network_panel(fig, ax, ctx)
    finally:
        surface_graph.plot_network_on_surface = real
        plt.close(fig)
    assert drawn["G"]["A"]["B"]["value"] == max(placed[0, 1], placed[1, 0]), (
        "the tube between A and B takes the layer's value for that pair"
    )
    assert drawn["edge_color"] == "auto" and drawn["edge_data_key"] == "value", "the tubes are coloured by the layer"
    assert drawn.get("node_data_key") is None, "the spheres take the flat colour when the edges carry the layer"
    assert drawn["nodes"] == ["A", "B", "C"], "every region is drawn, connected or not"

    fig, ax = plt.subplots()
    network_panel(fig, ax, {**ctx, "opts": {**ctx["opts"], "labels": True}})
    assert ax.collections, "the cortex, the spheres and the tubes are drawn as one depth-sorted mesh"
    assert {t.get_text() for t in ax.texts} == {"A", "B", "C"}
    plt.close(fig)


def test_network_panel_rejects_an_unknown_projection():
    with pytest.raises(ValueError, match="projection 'oblique' is not one of"):
        network_panel(None, None, {"opts": {"network": "tvbo:DesikanKilliany", "projection": "oblique"}, "layers": []})


def test_every_axis_directive_the_adapter_applies_comes_from_a_declared_slot():
    """`Panel.opts` carries a custom callable's keywords and nothing else, so no part of how an axis is drawn may live there. Each directive the renderer applies traces either to a flat slot the schema declares — on Panel and on Inset alike, because a grid cell routes through the same code as the panel around it — or to one of the objects that keep a mark and its decoration together.

    Nothing else pins the two vocabularies together, so a directive added to one side and not the other would go unnoticed until a spec quietly stopped working.
    """
    import yaml

    classes = yaml.safe_load((Path(__file__).resolve().parent.parent / "schema" / "figure.yaml").read_text())["classes"]
    declared = {*_AXIS_SLOTS, *_TICK_SLOTS, "legend"}
    for name in ("Panel", "Inset"):
        missing = declared - set(classes[name]["attributes"]) - set(classes[name].get("slots", []))
        assert not missing, f"the adapter reads {sorted(missing)} off a {name} the schema does not declare them on"
    assert declared <= set(retired_options()) | set(_RESHAPED_OPTS), (
        "a promoted directive still written as an option must be refused by name, not passed into the emitted script"
    )
    assert set(_RULE_DECOR) == set(classes["Rule"]["attributes"]) - {"orientation", "at"}
    assert set(_REGION_DECOR) == set(classes["Region"]["attributes"]) - {"bounds"}
    assert {d.removeprefix("legend_") for d in LEGEND_DIRECTIVES} - {"legend"} <= set(classes["Legend"]["attributes"])


def test_each_kinds_vocabulary_is_the_schemas():
    """`_KIND_ATTRS` is the adapter's copy of what each kind object may declare, and every other part of the retirement is derived from it — what a drawer is handed, what the old spelling was, what the migration rewrites. An attribute added to one of these classes and not to that table would be accepted by the schema and then quietly dropped, so the two are pinned."""
    import yaml

    classes = yaml.safe_load((Path(__file__).resolve().parent.parent / "schema" / "figure.yaml").read_text())["classes"]

    def declared(name):
        own = set(classes[name]["attributes"])
        return own | (declared(classes[name]["is_a"]) if classes[name].get("is_a") else set())

    for kind, cls in (
        ("surface", "Surface"),
        ("volume", "Volume"),
        ("network", "Graph"),
        ("grid", "Grid"),
        ("colorbar", "Colorbar"),
        ("legend", "Legend"),
        ("table", "Table"),
        ("equation", "Equations"),
    ):
        assert set(_KIND_ATTRS[kind]) == declared(cls), f"{cls} and the adapter's vocabulary for `{kind}:` have drifted apart"
    assert set(_KIND_ATTRS) - {"legend"} == set(_KIND_SLOTS), (
        "every kind object is resolved by _declared_kind except the legend, whose slot _declared_legend owns because a panel-attached key shares it"
    )
    for kind, renames in _KIND_RENAMES.items():
        assert set(renames) <= set(_KIND_ATTRS[kind]), f"{kind} renames an attribute it does not declare"


def test_the_migration_rewrites_the_retired_options_into_objects_the_adapter_accepts():
    """`scripts/migrate_panel_marks.py` is what turns a spec written against the flat options into one the adapter reads, so the retirement is a command to run rather than a hand edit of every panel."""
    import sys

    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from migrate_panel_marks import convert

    spec = yaml.safe_load(
        "panels:\n"
        "  a:\n    kind: cartesian\n    opts: {axvline: {value: [10, 200]}, axvline_color: {value: muted}, xlabel: {value: N}, k: {value: 3}}\n"
        "  b:\n    kind: line3d\n    opts: {elev: {value: 22}, azim: {value: -60}, zoom: {value: 1.4}}\n"
        "  c:\n    kind: heatmap\n    opts: {region: {value: [0.1, 0.4, 0.2, 0.9]}, region_color: {value: highlight}}\n"
    )
    assert convert(spec)
    a, b, c = (spec["panels"][k] for k in "abc")
    assert a["rules"] == [{"orientation": "vertical", "at": [v], "color": "muted"} for v in (10, 200)]
    assert a["xlabel"] == "N", "a promoted directive becomes a slot of the panel"
    assert a["opts"] == {"k": {"value": 3}}, "a custom callable's own keyword stays where it was"
    assert b["camera"] == {"elevation": 22, "azimuth": -60, "zoom": 1.4} and "opts" not in b
    assert c["regions"] == [{"bounds": [0.1, 0.4, 0.2, 0.9], "color": "highlight"}]

    figure = _cartesian_figure()
    figure.panels["a"].rules = [P.Rule(**r) for r in a["rules"]]
    axopts = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["axopts"]
    assert axopts["axvline"] == [10.0, 200.0] and axopts["axvline_color"] == ["#c3cbcb"] * 2


def test_the_tick_family_is_declared_and_shares_the_theme_s_words():
    """A panel's ticks are slots, not strings in a free-form bag — and they carry the theme's own names, so a figure-wide default and a panel's override are the same word rather than two vocabularies that have to be mapped."""
    figure = _cartesian_figure()
    panel = figure.panels["a"]
    panel.tick_length, panel.tick_size, panel.nbins = 3.0, 7.0, 4
    panel.xtick_rotation, panel.xtick_format, panel.tick_prune = 45.0, "sci", "upper"
    panel.hide_yticklabels = True
    axopts = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["axopts"]
    assert axopts["tick_length"] == 3.0 and axopts["tick_size"] == 7.0 and axopts["nbins"] == 4
    assert axopts["xtick_format"] == "sci" and axopts["tick_prune"] == "upper", "an enum arrives as its value, not as its repr"
    assert axopts["xtick_rotation"] == 45.0 and axopts["hide_yticklabels"] is True
    assert set(_TICK_SLOTS) <= set(retired_options()), "the option spelling is retired, so there is one route and not two"


def test_the_theme_names_every_tick_slot_a_panel_can_override():
    """The theme is the default a panel overrides, so a panel tick slot the theme cannot state would have no figure-wide setting — and a theme slot no panel can override could not be varied per panel."""
    from tvbo.report.plot import palette

    per_panel = {"tick_size", "nbins", "tick_prune"}  # answer to one panel's neighbours, not to the house look
    shared = {s for s in _TICK_SLOTS if not s.startswith(("x", "y", "hide_"))} - per_panel
    assert shared <= set(palette.GEOMETRY), (
        f"panel tick slots with no theme-wide default: {sorted(shared - set(palette.GEOMETRY))}"
    )
    assert per_panel.isdisjoint(palette.GEOMETRY), (
        "a theme stating one of these would be fixing a decision that belongs to a single panel"
    )


def test_a_panel_declares_its_labels_limits_and_scales_rather_than_listing_them_as_options():
    """The axis family is slots on the panel, so a label is validated as a string and a limit as a pair of numbers. `opts` is left holding a custom callable's keywords and nothing else."""
    figure = _cartesian_figure()
    panel = figure.panels["a"]
    panel.xlabel, panel.ylabel, panel.title = "K", "r", "order"
    panel.xlim, panel.ylim = [0.0, 2.0], [0.0, 1.0]
    panel.yscale, panel.aspect, panel.invert_y, panel.frame = "log", "equal", True, False
    panel.ylabel_side = "right"
    axopts = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["axopts"]
    assert axopts["xlabel"] == "K" and axopts["title"] == "order"
    assert axopts["xlim"] == [0.0, 2.0] and axopts["ylim"] == [0.0, 1.0]
    assert (axopts["yscale"], axopts["ylabel_side"]) == ("log", "right"), "an enum reaches the script as its value"
    assert axopts["aspect"] == "equal" and axopts["invert_y"] is True and axopts["frame"] is False
    code = render_code(figure, TAHER_BASE, "out.png")
    ast.parse(code)


def test_a_declared_limit_written_as_a_quoted_exponent_is_a_number():
    """`xlim` is a float slot, so YAML 1.1's forced quoting of an unsigned exponent cannot reach matplotlib as text and turn the axis categorical."""
    figure = _cartesian_figure()
    figure.panels["a"].xlim = ["1.0e-4", "1.0e4"]
    axopts = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["axopts"]
    assert axopts["xlim"] == [1e-4, 1e4]


def test_the_legend_shorthands_and_the_object_are_one_slot():
    """A corner, a bare `true` and the object all reach the renderer as the same directives, so a panel that starts with a corner and later needs two columns keeps the word it had."""
    from tvbo.specify.sources.yaml_loader import _apply_dict_shorthands

    assert _apply_dict_shorthands({"legend": "upper right"})["legend"] == {"loc": "upper right"}
    assert _apply_dict_shorthands({"legend": True})["legend"] == {"show": True}

    figure = _cartesian_figure()
    for declared, expected in (
        (P.Legend(loc="upper right"), "upper right"),
        (P.Legend(show=True), True),
        (P.Legend(loc="lower left", columns=2, title="Route", frame=True, handle_length=0.6), "lower left"),
    ):
        figure.panels["a"].legend = declared
        axopts = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["axopts"]
        assert axopts["legend"] == expected
    assert axopts["legend_columns"] == 2 and axopts["legend_title"] == "Route" and axopts["legend_frame"] is True
    assert axopts["legend_handle_length"] == 0.6


def test_a_declared_legend_handle_length_reaches_the_drawn_key():
    """A panel's `handle_length` validated and was then dropped: the emitted axis code never passed it, so a scatter key sat a default handle's width from its label. It now reaches the drawn legend, and an unstated one leaves the theme's."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns: dict = {}
    exec(compile(render_code(_cartesian_figure(), TAHER_BASE, "out.png"), "<figure>", "exec"), ns)
    fig, ax = plt.subplots()
    ax.scatter([0.0], [0.0], label="FIC")
    ns["_apply_axopts"](ax, {"legend": "center right", "legend_handle_length": 0.6})
    assert ax.get_legend().handlelength == 0.6
    ns["_apply_axopts"](ax, {"legend": "center right"})
    assert ax.get_legend().handlelength == matplotlib.rcParams["legend.handlelength"]
    plt.close(fig)


def test_a_legend_switched_off_draws_none():
    """`show: false` is how one panel opts out of a key a shared inclusion turned on, without deleting what that inclusion says."""
    figure = _cartesian_figure()
    figure.panels["a"].legend = P.Legend(show=False, loc="upper right")
    assert "legend" not in build_context(figure, TAHER_BASE, "out.png")["panels"][0]["axopts"]


def test_an_unstated_legend_frame_is_the_theme_s():
    """The renderer used to box no key at all, whatever the theme said. The frame is the theme's now — TVB-O's own states `legend_frame: false`, which is why its keys are unboxed — and a panel overrides it only where it says so."""
    figure = _cartesian_figure()
    figure.panels["a"].legend = P.Legend(loc="best")
    ctx = build_context(figure, TAHER_BASE, "out.png")
    assert "legend_frame" not in ctx["panels"][0]["axopts"]
    assert ctx["spine_rcparams"]["legend.frameon"] is False, "the curated theme is the base under a figure that declares none"


def test_two_rules_of_one_orientation_keep_their_own_colours():
    """Every rule directive is one entry per rule, so a spec cannot state two thresholds and have the second one's colour win for both."""
    figure = _cartesian_figure()
    figure.panels["a"].rules = [
        P.Rule(orientation="horizontal", at=[0.25], color="muted"),
        P.Rule(orientation="horizontal", at=[0.75], color="highlight", width=1.4),
    ]
    axopts = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["axopts"]
    assert axopts["axhline"] == [0.25, 0.75]
    assert axopts["axhline_color"] == ["#c3cbcb", "#c0504d"]
    assert axopts["axhline_width"] == [None, 1.4], "a rule that states no weight leaves the default to its neighbour's"


def test_an_inset_declares_the_same_axis_surface_as_the_panel_around_it():
    """A grid cell and an inset resolve through the same code as a mosaic panel, so a directive a panel can declare must be declarable there too — or a cell would be refused with nowhere to move its option."""
    figure = _cartesian_figure()
    panel = figure.panels["a"]
    panel.insets = [
        P.Inset(
            bounds=[0.6, 0.6, 0.35, 0.35],
            kind="cartesian",
            xlabel="K",
            xlim=[0.0, 1.0],
            hide_yticklabels=True,
            legend=P.Legend(loc="upper left"),
            layers=panel.layers,
        )
    ]
    inset = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["insets"][0]
    assert inset["axopts"]["xlabel"] == "K" and inset["axopts"]["xlim"] == [0.0, 1.0]
    assert inset["axopts"]["hide_yticklabels"] is True and inset["axopts"]["legend"] == "upper left"


def test_the_migration_rewrites_the_promoted_axis_options():
    """The 21 axis options that became slots migrate the same way the marks did — including the two spellings `frame` and `legend` each carried, which the promotion collapses into one."""
    import sys

    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from migrate_panel_marks import convert

    spec = yaml.safe_load(
        "panels:\n"
        '  a:\n    kind: cartesian\n    opts: {xlabel: {value: K}, ylim: {value: ["1.0e-4", 1.0]}, yscale: {value: log}, legend: {value: "upper right"}}\n'
        "  b:\n    kind: heatmap\n    opts: {frame: {value: off}, aspect: {value: equal}, invert_y: {value: true}, colorbar: {value: true}}\n"
        "  c:\n    kind: cartesian\n    opts: {legend: {value: true}, legend_loc: {value: upper left}}\n"
    )
    assert convert(spec)
    a, b, c = (spec["panels"][k] for k in "abc")
    assert a["xlabel"] == "K" and a["yscale"] == "log" and a["legend"] == "upper right"
    assert a["ylim"] == [1e-4, 1.0], "a quoted exponent becomes the number the float slot holds"
    assert b["frame"] is False and b["aspect"] == "equal" and b["invert_y"] is True
    assert b["colorbar"] == {"show": True}, "the colorbar family moved into an object of its own"
    assert c["legend"] == "upper left", "a corner invented as a second option folds into the one slot"


def test_a_grid_cell_may_declare_the_slots_its_panel_can():
    """A cell's declared slots are resolved into the flat directives its drawable carries, and those must not then be read back as the retired option spelling — the refusal is for what a person wrote, not for what the resolution produced."""
    figure = _cartesian_figure()
    panel = figure.panels["a"]
    figure.panels["a"] = P.Panel(
        panel_key="a",
        kind="grid",
        grid={"ncols": 1},
        cell=P.Inset(kind="cartesian", ylabel="r"),
        cells=[
            P.Inset(kind="cartesian", layers=panel.layers, hide_xticklabels=True),
            P.Inset(kind="cartesian", layers=panel.layers, xlabel="K"),
        ],
    )
    cells = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["insets"]  # a grid's cells ride the inset slot
    assert [c["axopts"]["ylabel"] for c in cells] == ["r", "r"], "the template's slot reaches every cell"
    assert cells[0]["axopts"]["hide_xticklabels"] is True and cells[1]["axopts"]["xlabel"] == "K"


def test_a_builtin_kind_declares_its_geometry_as_one_object():
    """Each built-in kind's options are the object named after it, so the three mutually exclusive places a mesh comes from sit together with the settings that apply only to each, and an attribute the schema does not know is a validation error rather than a default nobody was told about."""
    figure = _cartesian_figure()
    panel = figure.panels["a"]
    figure.panels["a"] = P.Panel(
        panel_key="a",
        kind="surface",
        surface=P.Surface(
            template="fsaverage", hemi="both", view="dorsal", colormap="sequential", percentile=95.0, edge_color="muted"
        ),
        layers=panel.layers,
    )
    opts = build_context(figure, TAHER_BASE, "out.png")["panels"][0]["ctx"]["opts"]
    assert opts["hemi"] == "lh" or opts["hemi"] == "both", "the schema's hemisphere vocabulary, in the backend's spelling"
    assert (opts["view"], opts["template"], opts["percentile"]) == ("dorsal", "fsaverage", 95.0)
    assert opts["cmap"] == "viridis", "a theme colormap key resolves before the script is written"
    assert opts["edgecolor"] == "#c3cbcb", "a palette role resolves, and lands under the name the drawer reads"


def test_the_hemisphere_vocabulary_is_the_schema_s_own():
    """`left`/`right`/`both` is what every other part of the schema calls a hemisphere; the surface backend's `lh`/`rh` is a spelling, not a second vocabulary."""
    figure = _cartesian_figure()
    for declared, expected in (("left", "lh"), ("right", "rh"), ("both", "both")):
        figure.panels["a"] = P.Panel(
            panel_key="a", kind="surface", surface=P.Surface(template="fsaverage", hemi=declared), layers=[]
        )
        assert _declared_kind(figure.panels["a"])["hemi"] == expected


def test_the_colour_bar_is_one_object_wherever_it_is_drawn():
    """Nine loose `colorbar_*` options were nine chances to style a bar that is not drawn. The standalone `kind: colorbar` panel IS the bar, so the same object resolves to the unprefixed names its own drawer reads."""
    figure = _cartesian_figure()
    figure.panels["a"].kind = "heatmap"
    figure.panels["a"].colorbar = P.Colorbar(show=True, label="FC", ticks=[-0.3, 0.3, 0.9], decimals=2, fraction=0.03)
    panel = build_context(figure, TAHER_BASE, "out.png")["panels"][0]
    assert panel["colorbar"] is True and panel["colorbar_label"] == "FC"
    assert panel["colorbar_ticks"] == [-0.3, 0.3, 0.9] and panel["colorbar_decimals"] == 2
    assert panel["colorbar_kwargs"]["fraction"] == 0.03

    standalone = P.Panel(panel_key="b", kind="colorbar", colorbar=P.Colorbar(label="FC", ticks=[0.0, 1.0], width=0.3))
    assert _declared_kind(standalone) == {"label": "FC", "ticks": [0.0, 1.0], "width": 0.3}


def test_a_kind_s_words_are_refused_only_for_that_kind():
    """`color`, `labels` and `cmap` are a built-in kind's options AND perfectly good keywords for a custom callable. Retiring them everywhere would refuse the callable that has always taken them, so the refusal is per kind."""
    with pytest.raises(ValueError, match=r"surface: \{connectome: <value>\}"):
        panel_opts(P.Panel(panel_key="a", kind="surface", opts={"network": P.Argument(name="network", value="x")}))
    with pytest.raises(ValueError, match=r"volume: \{image: <value>\}"):
        panel_opts(P.Panel(panel_key="a", kind="volume", opts={"volume": P.Argument(name="volume", value="x")}))
    kept = panel_opts(
        P.Panel(
            panel_key="a",
            kind="custom",
            render="f",
            opts={"color": P.Argument(name="color", value="red"), "cmap": P.Argument(name="cmap", value="magma")},
        )
    )
    assert kept == {"color": "red", "cmap": "magma"}, "a custom callable keeps every keyword it has always taken"


def test_a_grid_declares_its_tiling_but_a_per_row_directive_stays_an_option():
    """A grid's fixed geometry is slots; `row.<name>`/`col.<name>` supplies one value per row or column of ANY directive, so it cannot be a slot of anything and stays where it was."""
    figure = _cartesian_figure()
    panel = figure.panels["a"]
    figure.panels["a"] = P.Panel(
        panel_key="a",
        kind="grid",
        grid=P.Grid(ncols=2, col_labels=["Initial", "Fitted"], wspace=0.05),
        opts={"row.view": P.Argument(name="row.view", value=["lateral", "medial"])},
        cell=P.Inset(kind="cartesian"),
        layers=panel.layers * 2,
    )
    opts = panel_opts(figure.panels["a"])
    assert opts["ncols"] == 2 and opts["col_labels"] == ["Initial", "Fitted"] and opts["wspace"] == 0.05
    assert opts["row.view"] == ["lateral", "medial"], "a per-row directive is not a fixed slot of anything"


def test_the_standalone_legend_panel_reads_the_slot_it_is():
    """A `kind: legend` panel IS the key rather than carrying one, so its entries are the same `legend:` slot every other panel uses — not a second vocabulary for the same word."""
    panel = P.Panel(
        panel_key="k",
        kind="legend",
        legend=P.Legend(labels=["up", "down"], colors=["palette.0", "muted"], loc="center", handle_length=2.2),
    )
    got = _declared_legend(panel)
    assert got["labels"] == ["up", "down"] and got["colors"] == ["palette.0", "muted"]
    assert got["loc"] == "center" and got["handlelength"] == 2.2
    assert "legend" not in got, "the panel is the key; it does not also ask for one of its own"


def test_the_migration_rewrites_a_builtin_kind_s_options_into_its_object():
    """A study written against the loose per-kind options is converted, and a `custom` panel's identically-named keywords are left exactly where they are."""
    import sys

    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from migrate_panel_marks import convert

    spec = yaml.safe_load(
        "panels:\n"
        "  a:\n    kind: heatmap\n    opts: {colorbar: {value: true}, colorbar_label: {value: FC}, colorbar_ticks: {value: [-0.3, 0.3, 0.9]}}\n"
        "  b:\n    kind: surface\n    opts: {hemi: {value: both}, view: {value: dorsal}, cmap: {value: cividis}, edgecolor: {value: muted}}\n"
        "  c:\n    kind: grid\n    opts: {ncols: {value: 3}, 'row.view': {value: [lateral, medial]}}\n"
        "  d:\n    kind: custom\n    render: f\n    opts: {color: {value: red}, cmap: {value: magma}}\n"
    )
    assert convert(spec)
    a, b, c, d = (spec["panels"][k] for k in "abcd")
    assert a["colorbar"] == {"show": True, "label": "FC", "ticks": [-0.3, 0.3, 0.9]}
    assert b["surface"] == {"hemi": "both", "view": "dorsal", "edge_color": "muted", "colormap": "cividis"}
    assert c["grid"] == {"ncols": 3} and c["opts"] == {"row.view": {"value": ["lateral", "medial"]}}
    assert d["opts"] == {"color": {"value": "red"}, "cmap": {"value": "magma"}}, "a callable's keywords are untouched"


def test_a_scale_on_a_panel_s_own_bar_is_refused_where_it_is_written():
    """`Colorbar` carries the scale fields for the standalone `kind: colorbar` panel, which is the only one that has a scale of its own. A bar attached to a panel keys the field beside it, so a `colormap` there would be read by nothing — it is refused, naming where it belongs: the layer's `style.opts`, since `Style` has no scale slot of its own."""
    with pytest.raises(ValueError, match=r"keys the field beside it.*`style: \{opts: \{vmin"):
        _declared_kind(P.Panel(panel_key="a", kind="heatmap", colorbar=P.Colorbar(label="FC", colormap="viridis")))
    assert _declared_kind(P.Panel(panel_key="b", kind="colorbar", colorbar=P.Colorbar(colormap="diverging", vmin=-1.0))) == {
        "cmap": "RdBu_r",
        "vmin": -1.0,
    }


def test_an_inherited_scale_word_is_not_retired_everywhere():
    """`Colorbar is_a ColorScale`, so `vmin` is one of its attributes — but it was never spelled `colorbar_vmin`, and it is a perfectly good keyword for a layer's style or a custom callable. Only what a spec literally wrote as `colorbar_*` is retired for every panel; the scale half belongs to the standalone bar alone."""
    universal = retired_options()
    assert "colorbar_ticks" in universal and "colorbar" in universal
    assert not {"vmin", "vmax", "symmetric", "percentile", "colormap", "center"} & set(universal)
    assert {"vmin", "vmax"} <= set(retired_options("colorbar")), "a standalone bar did write them loose"
    kept = panel_opts(
        P.Panel(
            panel_key="a",
            kind="custom",
            render="f",
            opts={"vmin": P.Argument(name="vmin", value=-1.0), "vmax": P.Argument(name="vmax", value=1.0)},
        )
    )
    assert kept == {"vmin": -1.0, "vmax": 1.0}


def test_a_declared_x_window_fits_the_y_range_to_what_it_shows():
    """With `xlim` declared and no `ylim`, the y range is inferred from the lines inside the window, not from an excursion the window hides; a reference line across the axes and a declared `ylim` are left alone."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    ns: dict = {}
    exec(compile(render_code(_cartesian_figure(), TAHER_BASE, "out.png"), "<figure>", "exec"), ns)
    t = np.linspace(0.0, 30.0, 301)
    y = np.sin(t)
    y[t < 3.0] = 40.0  # an onset transient outside the window
    fig, (windowed, declared) = plt.subplots(1, 2)
    for ax in (windowed, declared):
        ax.plot(t, y)
        ax.axhline(100.0)
    ns["_apply_axopts"](windowed, {"xlim": [10.0, 30.0]})
    ns["_apply_axopts"](declared, {"xlim": [10.0, 30.0], "ylim": [-50.0, 50.0]})
    lo, hi = windowed.get_ylim()
    assert -1.2 < lo < -0.9 and 0.9 < hi < 1.2
    assert windowed.get_autoscaley_on()
    assert declared.get_ylim() == (-50.0, 50.0)
    plt.close(fig)


def test_a_panel_can_draw_no_y_axis():
    """`hide_yaxis` removes the y spine, ticks and numbers and keeps the x axis, so a row of a recording stack shows only the time axis it shares."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = _cartesian_figure()
    fig.panels["a"].hide_yaxis = True
    code = render_code(fig, TAHER_BASE, "out.png")
    assert "'hide_yaxis': True" in code
    ns: dict = {}
    exec(compile(code, "<figure>", "exec"), ns)
    figure, ax = plt.subplots()
    ax.plot([0.0, 1.0], [0.0, 1.0])
    ns["_apply_axopts"](ax, {"hide_yaxis": True})
    figure.canvas.draw()
    assert not ax.spines["left"].get_visible() and ax.spines["bottom"].get_visible()
    assert not any(t.get_visible() and t.get_text() for t in ax.get_yticklabels())
    assert ax.yaxis.get_tick_params(which="major")["left"] is False
    plt.close(figure)


def _pinning_fns(code: str):
    """The emitted extent helpers, bound to numpy, so the pinning arithmetic is tested on real axes without a run."""
    import numpy as np

    source = code[code.index("def _extents(") : code.index("def _compose(")]
    namespace = {"np": np}
    exec(source, namespace)
    return namespace["_extents"], namespace["_union_extents"], namespace["_pin_extents"]


def test_every_frame_of_a_movie_shares_one_set_of_axes():
    """A trail grows and a slice moves, so each frame alone would autoscale to a different range; the movie pins every autoscaled axis to the union over its frames, and a declared limit stays as declared."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    code = render_code(_animated_figure(), TAHER_BASE, "out.gif")
    ast.parse(code)
    assert "_compose(fig, mosaic_layout(), _POS[_i], _PINNED, _SETTLED)" in code, (
        "every frame is composed on the pinned extents and the first frame's settled letters"
    )
    extents, union, pin = _pinning_fns(code)

    def frame(n):
        fig, ax = plt.subplots()
        ax.plot(range(n), [v * v for v in range(n)])
        return fig, {"a": ax}

    measured = []
    for n in (3, 6, 11):
        fig, axd = frame(n)
        measured.append(extents(axd))
        plt.close(fig)
    pinned = union(measured)
    assert pinned == {"a": {"x": (0.0, 10.0), "y": (0.0, 100.0)}}

    fig, axd = frame(3)
    axd["a"].set_xlim(0, 4)
    pin(axd, pinned)
    assert tuple(axd["a"].get_xlim()) == (0.0, 4.0), "a declared limit is not the movie's to move"
    assert tuple(axd["a"].dataLim.intervaly) == (0.0, 100.0)
    assert axd["a"].get_autoscaley_on(), "the axis stays autoscaled, so the theme's axis rule still places its ends"
    plt.close(fig)


def test_an_mp4_figure_is_limited_range_bt709_yuv420p(tmp_path):
    """The movie writer of the emitted script writes 4:2:0 video in limited range, tagged BT.709.

    Chromium draws a full-range (`yuvj420p`) h264 frame as a black box, and an untagged stream converted with ffmpeg's default BT.601 matrix comes back two levels off the page colour, so the written file is probed rather than the arguments read.
    """
    import shutil
    import subprocess

    import matplotlib.pyplot as plt

    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("needs ffmpeg and ffprobe")
    scope: dict = {}
    exec(compile(_emit(), "<figure>", "exec"), scope)
    fig = plt.figure(figsize=(2, 2), dpi=50, facecolor="#0b1314")
    out = tmp_path / "movie.mp4"
    writer = scope["_movie_writer"]("mp4", 5)
    with writer.saving(fig, str(out), dpi=50):
        for _ in range(3):
            writer.grab_frame()
    plt.close(fig)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=pix_fmt,color_range,color_space",
            "-of",
            "default=noprint_wrappers=1",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "pix_fmt=yuv420p" in probe
    assert "color_range=tv" in probe
    assert "color_space=bt709" in probe


def test_render_code_bar_mark_with_categories_on_y_is_horizontal():
    """``mark: bar`` with its categories named on ``y`` and no ``x`` emits ``ax.barh``, so long category names read level."""
    fig = _cartesian_figure()
    layer = fig.panels["a"].layers[0]
    layer.mark = "bar"
    layer.encoding.x, layer.encoding.y = None, "node"
    code = render_code(fig, TAHER_BASE, "out.png")
    assert "ax.barh(" in code
    assert "ax.bar(_x," not in code


@pytest.mark.parametrize("corner", ["upper left", "upper right", "lower left", "lower right"])
def test_an_inside_corner_places_the_letter_inside_the_axes_at_that_corner(corner):
    """A letter is drawn by bsplot at (x_shift, 1 + y_shift) in axes fractions, so a lower corner's shift is counted down from the top of the axes."""
    place = _PANEL_NUM_LOC[corner]
    x, y = place["x_shift"], 1.0 + place["y_shift"]
    vertical, horizontal = corner.split()
    assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
    assert (y < 0.5) == (vertical == "lower") and (x < 0.5) == (horizontal == "left")
