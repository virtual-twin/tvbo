"""bsplot figure codegen adapter.

Resolves a declarative ``Figure`` (see ``schema/figure.yaml``) into a codegen context and renders the ``tvbo/templates/bsplot/`` Mako tree into a self-contained, user-editable ``plot.py``. This is the figure sibling of the simulation adapters (``julia_model``, ``pyrates``, …): resolution lives here in Python, code *structure* lives in the Mako template.

``render_code(figure, base_dir)`` returns the script; ``render(...)`` emits and runs it — mirroring ``experiment.render_code`` / ``.run``.
"""

from __future__ import annotations

import functools
import itertools
import re
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

from tvbo.adapters.base import dense_matrix
from tvbo.templates import lookup
from tvbo.utils import as_list


def open_container(path):
    """Open a result container with xarray — public API, the opener of the emitted plot script and of the adapter's own panels alike.

    A container not on disk is refused by :func:`_on_disk`, where xarray would open an empty path as the working directory and fail on a directory.
    """
    import xarray as xr

    return xr.open_dataset(_on_disk(path), engine="h5netcdf")


def _on_disk(path) -> Path:
    """*path*, the result container a binding reads, refused with :class:`FileNotFoundError` when it is not on disk.

    An empty path means the binding reads an experiment whose container was not on disk when the script was generated. A path that is not a file, such as the one an analysis writes before the analysis has run (:func:`_container_path` with ``planned``), is refused naming that path and the command that writes it; the script holds the path, so it reads the container once it is there. A panel declaring a ``placeholder`` catches either and draws the label; one that does not gets the reason.
    """
    if not path:
        raise FileNotFoundError(
            "this binding's result container was not found when the figure was generated. Run the study so the source is on disk, then re-render."
        )
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"the result container {path} is not on disk. Run the analysis or experiment that writes it (`tvbo run <study> --analysis <name>` for an analysis), or stage the file at that path, then render the figure again."
        )
    return Path(path)


_open_ds = functools.cache(open_container)
""":func:`open_container` once per distinct path, for the adapter's custom and built-in panels."""


_TEMPLATE = "bsplot/tvbo-bsplot-figure.py.mako"


# --------------------------------------------------------------------------- registries Extension points for the layer `transform` and the `custom` panel escape hatch. Core ships no built-ins: a study ships figure-specific transforms/panels in its code_source module and decorates them with these; the emitted plot.py imports that module so the registration fires before lookup (see Figure.code_modules).

TRANSFORMS: dict = {}  # name -> fn(da) -> da       presentation-only layer reductions
CUSTOM_PANELS: dict = {}  # name -> fn(fig, ax, ctx)   bespoke `custom` panel drawers


def register_transform(name):
    """Register a presentation-only layer transform ``fn(da) -> da`` under *name* (decorator)."""

    def deco(fn):
        TRANSFORMS[name] = fn
        return fn

    return deco


def _enum_value(value):
    """The plain string behind a schema enum member, or *value* unchanged when it is already one (or None).

    A value the template embeds by ``repr()`` must be collapsed here first — ``repr()`` of an enum member is its whole constructor call, which lands in the emitted script as a ``NameError``.
    """
    if value is None:
        return None
    return str(value.value) if isinstance(value, Enum) else str(value)


def _style_dpi(entries, fallback: int = 200) -> int:
    """The resolution a figure that declares none inherits from its style sheets.

    A spec's own `dpi:` still wins. Without one the sheet decides, because the sheet is where every other size in the figure comes from and a resolution set there was silently ignored before.
    """
    import matplotlib as mpl
    import matplotlib.style  # noqa: F401 — `mpl.style` is a submodule, and reaching it off the package alone is an AttributeError the loop below would swallow

    dpi = None
    for entry in entries or ():
        if entry.get("kind") != "mplstyle":
            continue
        try:
            with mpl.rc_context():
                mpl.style.use(entry["value"])
                found = mpl.rcParams.get("savefig.dpi")
                dpi = float(found) if isinstance(found, (int, float)) else dpi
        except Exception:
            continue
    return int(dpi) if dpi else fallback


def expand_bare_axes(fig, axes, pad: float = 0.004) -> list:
    """Grow each of *axes* until it meets a neighbour's ink, and return the ones moved.

    A layout engine sizes rows and columns uniformly and reserves each cell's margins for whichever panel in that row or column needs the most of them: ticks, tick labels, an axis label. A panel that draws none of that — a schematic, a chain diagram, a captured graph — is padded to match its neighbours and prints smaller than the slot it owns, which on a print figure is millimetres of a panel that had to fit in the first place.

    The rule is about ink rather than about cells: a panel expands in each direction until it reaches the *drawn* extent of the nearest panel that could collide with it, so it can never overlap anything and needs to know nothing about how the grid was divided. Nothing shrinks, and only space no one draws in is taken. Panels are grown one at a time against where the previous one now ends, so two panels sharing a gap cannot both claim it. The layout engine is switched off first, since it would recompute these positions away on the next draw.

    Opt-in per panel (``opts: {fill_cell: true}``): a panel whose position carries meaning — aligned with the one above it, or sized to match a sibling — must keep the position the engine gave it.
    """
    from matplotlib.transforms import Bbox

    fig.canvas.draw()  # the engine has to settle before its result can be read or replaced
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    boxes = {ax: ax.get_tightbbox(renderer).transformed(inverse) for ax in fig.axes}
    fig.set_layout_engine("none")

    moved = []
    for ax in axes:
        if hasattr(ax, "zaxis"):
            continue
        # The engine pinned this panel's axis labels at an offset measured for the box it is about to leave; only a panel that moves needs its labels placed again from scratch.
        ax.xaxis._autolabelpos = True
        ax.yaxis._autolabelpos = True
        here = ax.get_position()
        others = [box for other, box in boxes.items() if other is not ax]
        beside = [b for b in others if b.y1 > here.y0 and b.y0 < here.y1]
        stacked = [b for b in others if b.x1 > here.x0 and b.x0 < here.x1]
        # With nothing in the way the panel stops at the figure's own ink, not at its edge: growing past everything else would enlarge the figure rather than fill it, and the panel would hang below its neighbours' axis labels; a lone panel has no other ink, so its frame is the figure's.
        edge = Bbox.union(others) if others else Bbox.unit()
        # A neighbour is a limit as soon as its ink reaches past this panel's edge, even where it already overlaps the cell: a panel whose labels hang into this one's slot must stop it here rather than be stepped over.
        left = max([b.x1 for b in beside if b.x0 < here.x0], default=edge.x0) + pad
        right = min([b.x0 for b in beside if b.x1 > here.x1], default=edge.x1) - pad
        bottom = max([b.y1 for b in stacked if b.y0 < here.y0], default=edge.y0) + pad
        top = min([b.y0 for b in stacked if b.y1 > here.y1], default=edge.y1) - pad
        left, right = min(left, here.x0), max(right, here.x1)  # never shrink: the engine's box is the floor
        bottom, top = min(bottom, here.y0), max(top, here.y1)
        if right <= left or top <= bottom:
            continue  # hemmed in on both sides: the engine's own box is already the honest one
        ax.set_position([left, bottom, right - left, top - bottom])
        if ax.get_aspect() != "auto" and ax.get_images():
            ax.set_aspect("auto")  # a picture keeping its own aspect would re-shrink inside the box it was just given
        # A label is placed below the lowest tick box among the axes it is aligned with, and these axes draw no ticks but still carry them. Left in place, a panel grown to the figure floor drags its neighbours' axis labels down there with it.
        ax.set_xticks([])
        ax.set_yticks([])
        boxes[ax] = Bbox([[left, bottom], [right, top]])  # the next panel grows against where this one now ends
        moved.append(ax)

    _trim_to_content(fig, moved)
    return moved


def _trim_to_content(fig, moved: list) -> None:
    """Give back any side of a grown panel that reaches past everything the figure draws.

    A panel spanning several rows is handed the margin the bottom row keeps for its axis label, and a panel hanging past every label on the page is as wrong as one printed too small. The reference is measured only now, because clearing the grown panels' ticks lets their neighbours' axis labels rise back to where they belong, and a side is never given back so far that the panel leaves the cell it was dealt.
    """
    from matplotlib.transforms import Bbox

    rest = [ax for ax in fig.axes if ax not in set(moved)]
    if not moved or not rest:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    content = Bbox.union([ax.get_tightbbox(renderer).transformed(inverse) for ax in rest])
    for ax in moved:
        here = ax.get_position()
        mid_x, mid_y = (here.x0 + here.x1) / 2, (here.y0 + here.y1) / 2
        left = content.x0 if here.x0 < content.x0 < mid_x else here.x0
        right = content.x1 if mid_x < content.x1 < here.x1 else here.x1
        bottom = content.y0 if here.y0 < content.y0 < mid_y else here.y0
        top = content.y1 if mid_y < content.y1 < here.y1 else here.y1
        if right > left and top > bottom:
            ax.set_position([left, bottom, right - left, top - bottom])


def _recipe_dict(spec):
    """A ``RenderSpec`` as a plain dict of the options it sets, so a capture recipe survives into the emitted plot script."""
    if spec is None:
        return None
    fields = spec if isinstance(spec, dict) else getattr(spec, "__dict__", {})
    return {k: v for k, v in fields.items() if v is not None and not k.startswith("_")} or None


def register_panel(name):
    """Register a ``custom``-panel callable ``fn(fig, ax, ctx)`` under *name* (decorator)."""

    def deco(fn):
        CUSTOM_PANELS[name] = fn
        return fn

    return deco


@functools.cache
def _read_mesh_cached(path: str, kind: str, mesh_format):
    """One parse per distinct mesh, so a grid of surfaces reads its file once."""
    import numpy as _np

    if kind == "network":
        from tvbo.classes.network import Network

        net = Network.from_file(path)
        read = getattr(net, "array", None)
        vertices, elements = (read("mesh/vertices"), read("mesh/elements")) if callable(read) else (None, None)
        if vertices is not None and elements is not None:
            return _np.asarray(vertices), _np.asarray(elements)
        raise ValueError(
            f"surface panel: network {path!r} carries no mesh. Its companion needs a "
            "`mesh` group (vertices + elements); a network built from edges alone has "
            "no geometry to paint on."
        )
    if path.endswith(".npz"):
        with _np.load(path) as data:
            missing = {"vertices", "faces"} - set(data)
            if missing:
                raise ValueError(
                    f"surface panel: mesh {path!r} is missing {sorted(missing)}; an npz "
                    "mesh names its arrays `vertices` (n, 3) and `faces` (m, 3)."
                )
            return _np.asarray(data["vertices"]), _np.asarray(data["faces"])
    from tvbo.data.mesh_io import read_mesh

    return read_mesh(path, mesh_format)


def _read_mesh(path: str, kind: str, mesh_format):
    """Per-caller mesh: the parse is cached (once per file), but each caller gets its OWN arrays. The cached tuple must never be handed out directly — a grid of surfaces would then share one geometry, and any in-place consumer (recenter/normalize) would corrupt it for every later cell. Copying outside the cache (not freezing) also avoids aliasing a network's own resident ``mesh/vertices`` array."""
    vertices, faces = _read_mesh_cached(path, kind, mesh_format)
    return vertices.copy(), faces.copy()


@functools.cache
def _result_mesh(path: str):
    """``(vertices, faces, labels)`` of a mesh an analysis derived, read once from its result container.

    The container holds ``vertices`` (V, 3) and ``faces`` (F, 3), the faces indexing the vertices in the order they are stored. ``labels`` names each vertex when the vertices carry a label coordinate (a parcel mesh's regions) and is ``None`` when they do not.

    Raises:
        ValueError: If the container lacks either array or they are not a triangulation of the vertices.
    """
    import numpy as _np

    from tvbo.data.dataref import match_output

    ds = _open_ds(path)
    try:
        vertices, faces = (ds[match_output(ds.data_vars, name)] for name in ("vertices", "faces"))
    except KeyError as missing:
        raise ValueError(f"surface panel: the mesh's result {path!r} needs `vertices` and `faces`: {missing}") from None
    v, f = _np.asarray(vertices.values, dtype=float), _np.asarray(faces.values)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or f.min() < 0 or f.max() >= len(v):
        raise ValueError(
            f"surface panel: the mesh's result {path!r} holds vertices of shape {v.shape} and faces of shape {f.shape} "
            f"reaching index {int(f.max())}; a mesh is (V, 3) coordinates and (F, 3) indices into them."
        )
    return v, f.astype(int), _region_labels(vertices)


def _derived_mesh(opts):
    """``(vertices, faces)`` of the mesh a surface's ``used`` binding names, each caller getting its own arrays as from :func:`_read_mesh`."""
    others = [f"`{_RETIRED_BY_KIND['surface'][k]}:`" for k in ("network", "mesh", "template") if opts.get(k)]
    if others:
        raise ValueError(f"surface panel: `used:` names the mesh, so {' and '.join(others)} cannot name another one.")
    if not opts["mesh_result"]:
        raise ValueError("surface panel: no result holds the mesh its `used:` names; run the analysis that derives it first.")
    vertices, faces, _labels = _result_mesh(str(opts["mesh_result"]))
    return vertices.copy(), faces.copy()


def _surface_mesh(ctx):
    """``(vertices, faces)`` for a ``surface`` panel, from whichever source it declares.

    Five tvbo-native sources: a tvbo ``Network`` whose companion carries a ``mesh`` group (geometry belongs to the network, and ``network_io`` already writes it), the result container of the analysis that derived the mesh, named by ``used:`` as a layer names its data, a surface mesh FILE in any format :mod:`tvbo.data.mesh_io` reads — the GIFTI/VTK/FreeSurfer that ``Mesh.mesh_file`` has always declared — an ``.npz`` holding ``vertices``/``faces``, or a named ``template:`` surface, fetched rather than committed so a parcellated map needs no mesh checked in beside the page.
    """
    opts, base = ctx.get("opts", {}), ctx.get("base_dir")
    if "mesh_result" in opts:
        return _derived_mesh(opts)
    net_path, mesh_path = opts.get("network"), opts.get("mesh")
    if net_path:
        return _read_mesh(str(resolve_path(net_path, base)), "network", None)
    if mesh_path:
        return _read_mesh(str(resolve_path(mesh_path, base)), "file", opts.get("mesh_format"))
    if opts.get("template"):
        import numpy as _np
        from bsplot.data.surface import get_surface_geometry

        template, density = str(opts["template"]), str(opts.get("density", "164k"))
        hemi = str(opts.get("hemi", "lh"))
        if hemi != "both":
            return get_surface_geometry(template=template, hemi=hemi, density=density)
        # One mesh out of two: the template ships a hemisphere at a time, while a whole-brain dorsal view is what a paper prints. Right-hemisphere faces shift past the left's vertices, which is the order `load_atlas_labels(hemi="both")` concatenates its parcels in too, so a vertex means the same region to both.
        lv, lf = get_surface_geometry(template=template, hemi="lh", density=density)
        rv, rf = get_surface_geometry(template=template, hemi="rh", density=density)
        return _np.vstack([lv, rv]), _np.vstack([lf, rf + len(lv)])
    raise ValueError(
        "surface panel: declare where the mesh comes from — `network:` (a tvbo Network whose "
        "companion carries a mesh group), `used:` (the result of the analysis that derived it), "
        "`mesh:` (a GIFTI/VTK/FreeSurfer surface, or an npz with `vertices`/`faces`), or "
        "`template:` (a named surface such as fsaverage)."
    )


def _one_map(da):
    """A layer's values as one value per vertex, refusing a layer that still holds several maps."""
    import numpy as _np

    values = _np.asarray(da.values, dtype=float).squeeze()
    if values.ndim != 1:
        raise ValueError(
            f"surface panel: expected one value per vertex, got shape {values.shape} over "
            f"dims {tuple(da.dims)}. Add a `sel:` to the layer picking a single map "
            "(e.g. `sel: {mode: 1}`)."
        )
    return values


def _labelled_vertex_values(values, da, vertex_labels):
    """A layer's *values*, one row per label of its DataArray *da* (a number, or a vector of an ``arrow`` layer), on a mesh whose vertices are named, each placed on the vertex of its own name.

    A derived mesh's vertices can be regions — a parcel mesh has one vertex per parcel — and a layer over those regions may be stored in any order, so position says nothing about which vertex a value belongs to. A vertex the layer holds no value for stays NaN and is drawn as missing, which is how a layer over fewer regions than the mesh is placed; a value whose name is no vertex has nowhere to go and is refused.
    """
    import numpy as _np

    names = _region_labels(da)
    if names is None:
        raise ValueError(
            "surface panel: the mesh's vertices are named, but the layer carries no region-label coordinate to place its values by."
        )
    index = {name: i for i, name in enumerate(vertex_labels)}
    unknown = [name for name in names if name not in index]
    if unknown:
        raise ValueError(
            f"surface panel: {len(unknown)} of the layer's {len(names)} labels name no vertex of the mesh: {unknown[:5]}"
            f"{' …' if len(unknown) > 5 else ''}."
        )
    full = _np.full((len(vertex_labels), *_np.shape(values)[1:]), _np.nan)
    full[[index[name] for name in names]] = values
    return full


def _vertex_values(da, n_vertices):
    """A layer's values on the FULL mesh, placed BY LABEL from a vertex-subset array.

    An analysis that runs on a subset of the mesh — the cortex vertices, with the medial wall cut away — returns fewer values than the mesh has vertices and carries the kept indices as a ``vertex`` coordinate. Scattering by that coordinate puts each value on its own vertex and leaves the rest NaN, which renders grey; placing them positionally would silently rotate the map into a plausible-looking wrong one.
    """
    import numpy as _np

    values = _one_map(da)
    if values.size == n_vertices:
        return values
    idx = da.coords["vertex"].values if "vertex" in da.coords else None
    if idx is None or _np.size(idx) != values.size:
        raise ValueError(
            f"surface panel: the layer supplies {values.size} values for a mesh of "
            f"{n_vertices} vertices and carries no `vertex` coordinate to place them by. "
            "This kind paints PER-VERTEX values; an analysis on a vertex subset must carry "
            "the kept indices, and a parcellated quantity must be mapped to vertices "
            "upstream, where the mapping is declared and testable."
        )
    idx = _np.asarray(idx, dtype=int)
    if idx.size and (idx.min() < 0 or idx.max() >= n_vertices):
        raise ValueError(
            f"surface panel: the layer's `vertex` coordinate reaches vertex {int(idx.max())} on "
            f"a {n_vertices}-vertex mesh — the kept-index sidecar does not match this mesh "
            "(wrong parcellation or hemisphere?)."
        )
    full = _np.full(n_vertices, _np.nan)
    full[idx] = values
    return full


@register_panel("surface")
def surface_panel(fig, ax, ctx):
    """Per-vertex values painted on a mesh — the built-in ``kind: surface``.

    A brain map is the most-drawn panel in a network-neuroscience paper and needs no study code: the mesh is geometry the network already carries, the values are a layer like any other, and everything else is presentation. Registered here rather than shipped per study, so ``kind: surface`` works with no ``code_modules``.

    A spec declares all of this as ``surface:`` — the `Surface` class names and documents every attribute, and ``_KIND_RENAMES`` says where one reaches this callable under a different word. What is only true here:

    ``symmetric`` defaults to TRUE, because a cortical map is usually signed deviations and reading those on an off-centre scale is misleading in a way no axis label catches. ``percentile`` defaults to 100. Geometry comes from whichever of ``connectome`` / ``used`` / ``mesh`` / ``template`` is given (see :func:`_surface_mesh`); on a mesh whose vertices are named, which a ``used`` result can carry, the layer's values are placed on them by label. With no layer the panel draws the bare mesh; with ``geometry: true`` the layer supplies (V, 3) vertex COORDINATES, so what it shows is the surface a reconstruction rebuilt rather than a field living on a fixed one; with ``markers: true`` the layer is a dot at each vertex over the flat mesh (see :func:`_vertex_markers`); with ``shading: smooth`` each face is split into 16 before it is drawn, so a coarse mesh blends its colours and light across faces (see :func:`_smooth_mesh`). A layer with ``mark: arrow`` is not painted but drawn over the rest as one arrow per vertex (see :func:`_vertex_arrows`).
    """
    import bsplot
    import numpy as _np

    from tvbo.adapters.colormaps import resolve as _resolve_cmap

    opts, base = ctx.get("opts", {}), ctx.get("base_dir")
    verts, faces = _surface_mesh(ctx)
    vertex_labels = _result_mesh(str(opts["mesh_result"]))[2] if opts.get("mesh_result") else None
    layers, arrow_layers = [], []
    for layer in ctx.get("layers") or []:
        (arrow_layers if layer.get("mark") == "arrow" else layers).append(layer)
    arrows = _vertex_arrows(arrow_layers, vertex_labels)
    geometry = bool(opts.get("geometry", False))
    if opts.get("markers") and (geometry or not layers):
        raise ValueError("surface panel: `markers` draws a layer's values as dots, so it needs a layer of values.")
    smooth = opts.get("shading") == "smooth"
    unblendable = {
        "markers": "`markers` draws the layer as dots over a flat, unlit mesh",
        "edgecolor": "`edge_color` would outline triangles the mesh does not have",
    }
    if smooth and any(opts.get(k) for k in unblendable):
        raise ValueError(
            f"surface panel: `shading: smooth` blends a painted layer across faces it splits into 16, so it is refused here: {'; '.join(why for k, why in unblendable.items() if opts.get(k))}."
        )
    if not layers and not (opts.get("color") or opts.get("edgecolor")):
        raise ValueError(
            "surface panel: needs a layer supplying the per-vertex values, or a `color:` / "
            "`edgecolor:` to draw the bare geometry; an `arrow` layer is drawn over either, not in place of them."
        )

    values, grey = None, None
    if layers and geometry:
        verts = _np.asarray(load_layer(layers[0]).values, dtype=float)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError(
                f"surface panel: `geometry: true` means the layer supplies (V, 3) vertex coordinates; got shape {verts.shape}."
            )
    elif layers and opts.get("atlas"):
        # A parcellated layer holds one value per REGION, so it is spread onto the vertices of the parcel it names. Placing it by name keeps a cortical map honest the way the volume kind does: the alternative, trusting array order to match the mesh atlas's own, silently rotates the map.
        da = load_layer(layers[0])
        region_values = _np.asarray(da.values, dtype=float).squeeze()
        labels = _region_labels(da)
        if labels is None:
            raise ValueError(
                "surface panel: `atlas:` paints per-region values, but the layer carries no region-label "
                "coordinate to place them by. The container must name its regions."
            )
        vertex_parcels, parcel_of = _surface_parcellation(
            str(opts["atlas"]),
            base,
            str(opts.get("surface_atlas", "Desikan2006")),
            str(opts.get("template", "fsaverage")),
            str(opts.get("density", "164k")),
            str(opts.get("hemi", "lh")),
        )
        if len(vertex_parcels) != len(verts):
            raise ValueError(
                f"surface panel: the parcellation covers {len(vertex_parcels)} vertices but the mesh has "
                f"{len(verts)} — `atlas:` places values through the surface atlas's own geometry, so `template:`, "
                "`density:` and `hemi:` must name the mesh the panel draws rather than a different one."
            )
        # A region the surface atlas does not carry is skipped rather than refused, because a cortical mesh legitimately has no parcel for a subcortical one; what is refused is a layer none of whose regions land, which is a mismatched atlas rather than a whole-brain map drawn on cortex.
        values = _np.full(len(verts), _np.nan)
        placed = set()
        for nm, value in zip(labels, region_values, strict=True):
            index = parcel_of.get(nm)
            if index is not None:
                values[vertex_parcels == index] = value
                placed.add(index)
        if opts.get("missing_color"):
            grey = _np.isin(vertex_parcels, sorted(set(parcel_of.values()) - placed))
        if not placed:
            raise ValueError(
                f"surface panel: none of the layer's {len(labels)} region labels are parcels of "
                f"{opts.get('surface_atlas', 'Desikan2006')!r} through atlas {str(opts['atlas'])!r} "
                f"({labels[:5]}{' …' if len(labels) > 5 else ''}). The panel would draw an empty mesh."
            )
    elif layers and vertex_labels is not None:
        da = load_layer(layers[0])
        values = _labelled_vertex_values(_one_map(da), da, vertex_labels)
        if opts.get("missing_color"):
            grey = _np.isnan(values)
    elif layers:
        values = _vertex_values(load_layer(layers[0]), len(verts))
        if opts.get("mask"):
            from tvbo.data.array_formats import read_array

            grey = ~read_array(resolve_path(opts["mask"], base), dims=("vertex",)).values.astype(bool)
            if grey.shape != (len(verts),):
                raise ValueError(
                    f"surface panel: mask {opts['mask']!r} has shape {grey.shape} but the mesh "
                    f"has {len(verts)} vertices — a per-vertex 0/1 mask needs exactly one value "
                    "per vertex (wrong parcellation or hemisphere sidecar?)."
                )
            values = _np.where(grey, _np.nan, values)  # also keeps it out of the limits

    parcels = None
    if opts.get("color") == "atlas":
        if opts.get("markers") or smooth:
            raise ValueError(
                "surface panel: `color: atlas` paints each vertex in its parcel's colour, so it is refused beside `markers`, which draws the mesh flat under its dots, and beside `shading: smooth`, which splits the faces into vertices no parcel is given."
            )
        atlas_mesh = (
            str(opts.get("surface_atlas", "Desikan2006")),
            str(opts.get("template", "fsaverage")),
            str(opts.get("density", "164k")),
            str(opts.get("hemi", "lh")),
        )
        vertex_parcels, _regions = _surface_atlas(*atlas_mesh)
        colours = _surface_atlas_colours(*atlas_mesh)
        if len(vertex_parcels) != len(verts):
            raise ValueError(
                f"surface panel: `color: atlas` paints {len(vertex_parcels)} parcellated vertices but the mesh has {len(verts)}; `template:`, `density:` and `hemi:` must name the mesh the panel draws."
            )
        parcels = {
            "parcel": vertex_parcels,
            "parcel_cmap": {p: colours.get(p, _NO_PARCEL) for p in _np.unique(vertex_parcels).tolist()},
            "filled_parcels": True,
        }

    vmin, vmax = _colour_limits(_limits_source(layers, values), opts, True)
    if smooth:
        n_mesh = len(verts)
        verts, faces, values, grey = _smooth_mesh(verts, faces, values, grey)
        if arrows:
            arrows["arrows"] = _np.vstack(
                [arrows["arrows"], _np.full((len(verts) - n_mesh, 3), _np.nan)]
            )  # the split adds vertices after the mesh's own, which carry no arrow

    edges = (
        {"edgecolor": str(opts["edgecolor"]), "linewidth": float(opts.get("edge_linewidth", 0.08))}
        if opts.get("edgecolor")
        else None
    )
    cmap = _resolve_cmap(resolve_colormap(opts.get("cmap")))
    missing = _rgba(opts["missing_color"]) if opts.get("missing_color") else None
    painted = (
        {
            **_vertex_markers(verts, faces, values, missing, cmap, vmin, vmax, opts.get("marker_size")),
            "color": opts.get("color") or fig.get_facecolor(),
            "shade_intensity": 0.0,
        }
        if opts.get("markers")
        else {"overlay": values, "mask": grey, "mask_colour": missing, "color": None if parcels else opts.get("color")}
    )
    bsplot.plot_surf(
        vertices=verts,
        faces=faces,
        ax=ax,
        # A merged bilateral mesh is already whole, and the backend reads `hemi` as an instruction to go find one hemisphere's geometry — which it then cannot resolve.
        hemi="lh" if str(opts.get("hemi", "lh")) == "both" else str(opts.get("hemi", "lh")),
        view=str(opts.get("view", "lateral")),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        transparency=float(opts.get("opacity", 1.0)),
        faces_kwargs=edges,
        **painted,
        **(parcels or {}),
        **arrows,
    )
    ax.set_aspect("equal")  # a surface's frame is anatomy, not a coordinate system
    ax.axis("off")
    if opts.get("title"):
        ax.set_title(str(opts["title"]))


_ARROW_STYLE = {"color": "arrow_colours", "size": "arrow_size", "width": "arrow_width", "head": "arrow_head"}
"""What an ``arrow`` layer's style may state, and the ``bsplot.plot_surf`` keyword each one sets."""


def _vertex_arrows(layers: list, vertex_labels) -> dict:
    """The ``bsplot.plot_surf`` keywords that draw a surface panel's ``arrow`` layer, or none without one.

    The layer holds one 3-D vector per vertex on ``node`` and a second dimension of three, read in ``x``, ``y``, ``z`` order by label when that dimension carries them, and each vector is placed on the vertex of its own label, which it names once, so the mesh must name its vertices; a vertex the layer holds no vector for gets no arrow. The style states the colour (unset the theme's ink) and ``size``, ``width`` and ``head`` (``_ARROW_STYLE``); any other key, and a second arrow layer, is refused rather than dropped.
    """
    import numpy as _np

    if not layers:
        return {}
    if len(layers) > 1:
        raise ValueError(f"surface panel: {len(layers)} `arrow` layers; a panel draws one vector field.")
    if vertex_labels is None:
        raise ValueError(
            "surface panel: an `arrow` layer is placed on the vertices by label, and this mesh does not name its vertices; bind one through `surface.used` whose vertices carry a `node` coordinate."
        )
    style = dict(layers[0]["style"])
    unknown = sorted(set(style) - set(_ARROW_STYLE))
    if unknown:
        raise ValueError(
            f"surface panel: an `arrow` layer's style states {unknown}, which an arrow does not take; it takes {sorted(_ARROW_STYLE)}."
        )
    da = load_layer(layers[0])
    if "node" not in da.dims or da.ndim != 2 or da.sizes[next(d for d in da.dims if d != "node")] != 3:
        raise ValueError(
            f"surface panel: an `arrow` layer holds one 3-D vector per node, on `node` and an axis of three; {layers[0]['output']!r} has dimensions {dict(da.sizes)}."
        )
    axis = next(d for d in da.dims if d != "node")
    if axis in da.coords and set(map(str, da[axis].values)) == {"x", "y", "z"}:
        da = da.sel({axis: ["x", "y", "z"]})
    names = _region_labels(da) or []
    if len(set(names)) != len(names):
        raise ValueError("surface panel: the `arrow` layer names a vertex more than once; one vector belongs to each vertex.")
    vectors = _labelled_vertex_values(_np.asarray(da.transpose("node", ...).values, dtype=float), da, vertex_labels)
    return {
        "arrows": vectors,
        "arrow_colours": style.pop("color", None) or resolve_color("ink"),
        **{_ARROW_STYLE[key]: float(value) for key, value in style.items()},
    }


def _vertex_markers(vertices, faces, values, missing, cmap, vmin, vmax, size=None) -> dict:
    """The dots ``markers: true`` draws, as the extra surfaces ``bsplot.plot_surf`` depth-sorts in one pass with the mesh.

    One sphere per vertex, so the sort that orders the mesh's faces also hides a dot behind the mesh: a lateral view of two hemispheres shows the near one's dots rather than both overplotted. Eight segments make a sphere round enough at the millimetre a dot prints at. bsplot winds its spheres inward and culls faces by winding, which would leave each dot only its far half for the mesh to cover, so they are turned outward. Each dot sits on the surface, raised by its radius along the vertex's area-weighted normal: centred on the vertex it would be half inside the mesh, and the sort by face centroid would draw the faces around the vertex over its front. A vertex without a value gets a dot in *missing*, or bsplot's grey, as a painted face would. Unset, *size* is half the median edge length.
    """
    import nibabel as nib
    import numpy as _np
    from bsplot.graph.network import create_sphere_mesh

    corners = vertices[faces]
    radius = float(size or 0.5 * _np.median(_np.linalg.norm(corners - _np.roll(corners, 1, axis=1), axis=-1)))
    unit, triangles = create_sphere_mesh((0.0, 0.0, 0.0), radius, resolution=8)
    raised = vertices + radius * _vertex_normals(vertices, faces)

    def spheres(centres):
        points = (centres[:, None, :] + unit[None]).reshape(-1, 3).astype(_np.float32)
        wound = (triangles[None, :, ::-1] + len(unit) * _np.arange(len(centres))[:, None, None]).reshape(-1, 3)
        return nib.gifti.GiftiImage(
            darrays=[
                nib.gifti.GiftiDataArray(points, intent="NIFTI_INTENT_POINTSET"),
                nib.gifti.GiftiDataArray(wound.astype(_np.int32), intent="NIFTI_INTENT_TRIANGLE"),
            ]
        )

    valued = ~_np.isnan(values)
    groups = [g for g in ((valued, _np.repeat(values[valued], len(unit)), None), (~valued, None, missing)) if g[0].any()]
    return {
        "additional_surfaces": [spheres(raised[keep]) for keep, _, _ in groups],
        "additional_overlays": [overlay for _, overlay, _ in groups],
        "additional_colors": [colour for _, _, colour in groups],
        "additional_cmaps": [cmap] * len(groups),
        "additional_vmins": [vmin] * len(groups),
        "additional_vmaxs": [vmax] * len(groups),
    }


def _vertex_normals(vertices, faces):
    """Each vertex's unit normal, the area-weighted mean of its faces' normals; zero at a vertex no face uses."""
    import numpy as _np

    corners = vertices[faces]
    normal = _np.zeros_like(vertices)
    _np.add.at(normal, faces, _np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, None, :])
    length = _np.linalg.norm(normal, axis=1, keepdims=True)
    return _np.divide(normal, length, out=_np.zeros_like(normal), where=length > 0)


SMOOTH_SHADING_LEVELS = 2
"""How many times ``shading: smooth`` splits every face in four: twice makes 16 of each, enough for a parcel mesh of a few hundred vertices to print without facets."""


def _smooth_mesh(vertices, faces, values=None, mask=None, levels=SMOOTH_SHADING_LEVELS):
    """``(vertices, faces, values, mask)`` of the mesh ``shading: smooth`` draws: every face split in four *levels* times, with the per-vertex *values* and *mask* carried onto the new vertices.

    bsplot paints a face in one colour, the mean of its corners' values, and lights it by its own normal, so a coarse mesh shows its faces twice over, as steps of colour and as steps of light, where a renderer's smooth shading blends both across them. Smaller faces do the same in a painter's algorithm. A new vertex sits on its edge's midpoint pulled along the two ends' normals, the middle of the cubic edge of a curved point-normal triangle (Vlachos et al. 2001, doi:10.1145/364338.364387), so the faces turn smoothly and the light varies across what was one face; a midpoint of the flat face would leave every one of the 16 lit alike. It takes the mean of the two ends' values, or the one value where the other end has none, and is masked where either end is, so a missing vertex still greys every face it touched. The mesh's own vertices keep their place and value, and each new face keeps its parent's winding, by which the backend culls.
    """
    import numpy as _np

    for _ in range(levels):
        n, normal = len(vertices), _vertex_normals(vertices, faces)
        edges = _np.sort(_np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        keys, inverse = _np.unique(edges[:, 0] * n + edges[:, 1], return_inverse=True)
        lo, hi = keys // n, keys % n
        span = vertices[hi] - vertices[lo]
        pull = (
            _np.einsum("ij,ij->i", span, normal[lo])[:, None] * normal[lo]
            - _np.einsum("ij,ij->i", span, normal[hi])[:, None] * normal[hi]
        )
        vertices = _np.vstack([vertices, 0.5 * (vertices[lo] + vertices[hi]) - pull / 8.0])
        (a, b, c), (ab, bc, ca) = faces.T, n + inverse.reshape(3, -1)
        faces = _np.concatenate([_np.c_[a, ab, ca], _np.c_[ab, b, bc], _np.c_[ca, bc, c], _np.c_[ab, bc, ca]])
        if values is not None:
            x, y = values[lo], values[hi]
            values = _np.concatenate([values, _np.where(_np.isnan(x), y, _np.where(_np.isnan(y), x, 0.5 * (x + y)))])
        if mask is not None:
            mask = _np.concatenate([mask, mask[lo] | mask[hi]])
    return vertices, faces, values, mask


def _atlas_spec(atlas: str, base_dir) -> Path:
    """The curated terminology file an ``atlas:`` opt names, by IRI or by path."""
    from tvbo.data.registry import iri_target, resolve_iri

    return Path(resolve_iri(atlas) if iri_target(atlas) else resolve_path(atlas, base_dir))


@functools.cache
def _atlas_crosswalk(atlas: str, base_dir):
    """``{name: entity_key}`` over every name an atlas's regions answer to.

    An entity is reachable by its key, its ``name``, each ``alternateName`` and its hemisphere-qualified ``abbreviation``. One crosswalk serves both brain-map kinds, so a connectome labelled ``L.LOG`` lands on the same region whether it is painted into a volume or onto a surface — two panels of one figure cannot disagree about which region a value belongs to.
    """
    from tvbo.utils import yaml_loader

    spec = _atlas_spec(atlas, base_dir)
    entities = (yaml_loader.load_as_dict(str(spec)).get("terminology") or {}).get("entities") or {}
    names = {}
    for key, ent in entities.items():
        side = {"left": "L", "right": "R"}.get(str(ent.get("hemisphere") or ""))
        abbreviation = ent.get("abbreviation")
        aliases = [key, ent.get("name"), *(ent.get("alternateName") or [])]
        if abbreviation and side:
            aliases.append(f"{side}.{abbreviation}")
        for nm in aliases:
            if nm:
                names[str(nm)] = key
    return names, entities


@functools.cache
def _atlas_segmentation(atlas: str, base_dir):
    """``(image, {label: code})`` for a labelled volume and every name its regions answer to.

    The segmentation is the ``dseg`` raster beside the atlas terminology, and each name resolves to its entity's ``originalLookupLabel`` — the integer the raster actually carries. That is what lets a connectome labelled ``L.LOG`` paint the voxels FreeSurfer labelled ``1011`` with no per-study translation table.
    """
    import nibabel as nib

    spec = _atlas_spec(atlas, base_dir)
    raster = spec.parent / (spec.name.split(".")[0] + ".nii.gz")
    if not raster.exists():
        raise FileNotFoundError(
            f"volume panel: atlas {atlas!r} has no segmentation beside its terminology (looked for "
            f"{raster.name} in {raster.parent})."
        )
    names, entities = _atlas_crosswalk(atlas, base_dir)
    codes = {}
    for nm, key in names.items():
        code = entities[key].get("originalLookupLabel")
        if code is not None:
            codes[nm] = int(code)
    return nib.load(str(raster)), codes


_SIDE_STRIDE = 1000
"""Offset of the right hemisphere's parcel ids across ``hemi: both``: a surface atlas numbers its parcels from zero again there, so a bare index says ``lateraloccipital`` without saying whose."""

_NO_PARCEL = (0.86, 0.86, 0.86, 1.0)
"""The base grey of a node the surface atlas has no parcel for, the grey bsplot draws a surface's unparcelled vertices in."""


def _sides(hemi: str) -> tuple[tuple[str, int], ...]:
    """``(side, first_parcel)`` for each hemisphere *hemi* names, left first, the order a ``hemi: both`` mesh concatenates them in: a side's parcel ``i`` is numbered ``first_parcel + i``, the right hemisphere's offset by ``_SIDE_STRIDE``."""
    names = ("lh", "rh") if hemi == "both" else (hemi,)
    return tuple((side, offset * _SIDE_STRIDE) for offset, side in enumerate(names))


@functools.cache
def _surface_atlas(surface_atlas: str, template: str, density: str, hemi: str):
    """``(vertex_parcels, {parcel: (side, region)})`` of a templateflow surface atlas over one hemisphere or both: a parcel id per vertex and the region each id stands for, numbered as :func:`_sides` states."""
    import bsplot
    import numpy as _np

    parts, regions = [], {}
    for side, first in _sides(hemi):
        vertex_labels, region_names = bsplot.load_atlas_labels(
            atlas=surface_atlas, hemi=side, template=template, density=density
        )
        parts.append(_np.asarray(vertex_labels) + first)
        regions.update({first + index: (side, str(region)) for index, region in enumerate(region_names)})
    return _np.concatenate(parts), regions


@functools.cache
def _surface_atlas_colours(surface_atlas: str, template: str, density: str, hemi: str) -> dict:
    """``{parcel: rgba}``, the colour the surface atlas's own label table gives each parcel :func:`_surface_atlas` numbers; read apart from the labels, so placing a value by name needs no colour table."""
    import bsplot

    return {
        first + index: tuple(float(c) for c in rgba)
        for side, first in _sides(hemi)
        for index, rgba in enumerate(
            bsplot.load_atlas_colors(atlas=surface_atlas, hemi=side, template=template, density=density)
        )
    }


@functools.cache
def _surface_parcellation(atlas: str, base_dir, surface_atlas: str, template: str, density: str, hemi: str):
    """``(vertex_labels, {node_label: parcel_index})`` for painting per-region values on a mesh.

    The surface atlas supplies one integer parcel per vertex and the region names those integers stand for; the curated terminology supplies every other name each region answers to. Joining them on the entity key is what places a value by NAME on a mesh, so a parcellated map needs neither a committed ``.annot`` beside the page nor a hand-written abbreviation table.

    A surface atlas names a region either bare, with the side left to the file (Desikan ``bankssts``, Destrieux ``G_cuneus``), or with its side already in the name (Schaefer ``7Networks_LH_Vis_1``). A parcel therefore answers to three spellings, ``ctx-<side>-<region>``, ``ctx_<side>_<region>`` and the bare name, compared without case, so one join serves every atlas templateflow carries. A spelling two parcels share, such as a bare Desikan name under ``hemi: both``, places no value: an atlas entity keyed by it raises a ``ValueError`` naming the region and the sides that carry it, and a shared spelling no entity is keyed by (``unknown``, the medial wall) is left alone.
    """
    vertex_labels, regions = _surface_atlas(surface_atlas, template, density, hemi)
    sides_of = {}
    for parcel, (side, region) in regions.items():
        for spelling in (f"ctx-{side}-{region}", f"ctx_{side}_{region}", region):
            sides_of.setdefault(spelling.lower(), {})[parcel] = side

    names, _entities = _atlas_crosswalk(atlas, base_dir)
    parcel_of = {}
    for nm, key in names.items():
        parcels = sides_of.get(key.lower(), {})
        if len(parcels) > 1:
            raise ValueError(
                f"surface panel: atlas {atlas!r} keys the region {key!r}, which {surface_atlas!r} carries as "
                f"{len(parcels)} parcels (sides {', '.join(sorted(set(parcels.values())))}) under `hemi: {hemi}`. "
                f"Key the atlas entity by its side (`ctx-lh-{key}`, `ctx-rh-{key}`) so its value lands on one parcel."
            )
        if parcels:
            (parcel_of[nm],) = parcels
    return vertex_labels, parcel_of


STRIP_SURFACE = ("fsaverage", "164k", "both")
"""The ``(template, density, hemi)`` surface an ``atlas_strip`` reads its parcel colours from."""

_STRIP_MARKS = ("heatmap", "scatter")
"""The marks whose drawing places both axes' positions, so an ``atlas_strip`` beside either one lines up with the nodes."""


def _is_shaded(layer) -> bool:
    """Whether the resolved *layer* paints a quantity on a colour scale, which a colour bar can then key."""
    return layer["mark"] in ("heatmap", "sheet") or (layer["mark"] == "scatter" and bool(layer["color"]))


def atlas_strip(ax, da, positions, strip: dict) -> None:
    """Draw a panel's ``atlas_strip``: each node of *da*, at the *positions* its rows are drawn at, in the colour its region wears in the surface atlas, placed by label through the curated atlas (see the ``AtlasStrip`` class)."""
    import bsplot
    import numpy as _np

    labels = _region_labels(da)
    if labels is None:
        raise ValueError(
            "atlas_strip: the layer carries no region-label coordinate to colour its nodes by. The container must name its regions."
        )
    _vertices, parcel_of = _surface_parcellation(strip["atlas"], strip["base_dir"], strip["surface_atlas"], *STRIP_SURFACE)
    colours = _surface_atlas_colours(strip["surface_atlas"], *STRIP_SURFACE)
    if not any(nm in parcel_of for nm in labels):
        raise ValueError(
            f"atlas_strip: none of the layer's {len(labels)} region labels are parcels of {strip['surface_atlas']!r} through atlas {strip['atlas']!r} ({labels[:5]}). The strip would be all grey."
        )
    numeric = _np.issubdtype(_np.asarray(positions).dtype, _np.number)
    bsplot.color_strip(
        ax,
        [colours.get(parcel_of.get(nm), _NO_PARCEL) for nm in labels],
        axis=strip["axis"],
        positions=positions if numeric else None,  # region names are categories, which matplotlib places at 0, 1, …
    )


def _rows_drawn(positions):
    """Where a heatmap's rows are drawn: at *positions*, or at 0, 1, … where those are names, which matplotlib places as categories."""
    import numpy as _np

    positions = _np.asarray(positions)
    return positions.astype(float) if _np.issubdtype(positions.dtype, _np.number) else _np.arange(float(len(positions)))


def placed_by_index(values) -> bool:
    """Whether a heatmap draws the cells of the coordinate *values* at their indices — public API, imported by the emitted plot script: numbers in neither ascending nor descending order, such as units in the order of a clustering, are identities and not positions."""
    import numpy as _np

    values = _np.asarray(values)
    if values.dtype.kind not in "iuf" or len(values) < 2:
        return False
    step = _np.diff(values.astype(float))
    return not (_np.all(step > 0) or _np.all(step < 0))


def row_tree(ax, labels, positions, tree: dict) -> None:
    """Draw a heatmap panel's ``row_tree`` beside its rows (see the ``RowTree`` class) — public API, imported by the emitted plot script.

    *labels* are the rows' labels in the order they are stored and *positions* where they are drawn; leaf ``k`` of the tree is the ``k``-th of the sorted labels, as :func:`tvbo.analysis.statistics.hierarchical_clustering` numbers them. Each merge is drawn as scipy's ``dendrogram`` lays it out, its leaves taken from scipy's spacing of ten onto the rows and its heights onto the panel's width, in the panel's own axes: x in axes fractions and y in data, so the tree follows the rows wherever the axis puts them and moves no limit.
    """
    import matplotlib as mpl
    import numpy as _np
    from matplotlib.collections import LineCollection
    from scipy.cluster.hierarchy import dendrogram

    drawn = dendrogram(_np.asarray(load_layer(tree["used"]).values, dtype=float), no_plot=True)
    named = _np.sort(_np.asarray(labels))  # leaf k is the k-th of the sorted labels
    if len(drawn["leaves"]) != len(named) or not _np.array_equal(named[drawn["leaves"]], _np.asarray(labels)):
        leaves = named[drawn["leaves"]].tolist() if len(drawn["leaves"]) == len(named) else drawn["leaves"]
        raise ValueError(
            f"panel {tree['panel']}: `row_tree` joins its leaves in the order {leaves}, and the heatmap's rows run {_np.asarray(labels).tolist()}. A tree beside rows in another order joins rows it did not cluster: put the matrix in the tree's leaf order in the analysis that clusters it."
        )
    rows = _rows_drawn(positions)
    y = _np.interp(drawn["icoord"], 10.0 * _np.arange(len(rows)) + 5.0, rows)
    depth = tree["pad"] + tree["fraction"] * _np.asarray(drawn["dcoord"]) / _np.max(drawn["dcoord"])
    x = -depth if tree["side"] == "left" else 1.0 + depth
    ax.add_collection(
        LineCollection(
            [_np.column_stack(merge) for merge in zip(x, y, strict=True)],
            colors=resolve_color(tree["color"] or "ink"),
            linewidths=tree["width"] or mpl.rcParams["axes.linewidth"],
            transform=ax.get_yaxis_transform(),
            clip_on=False,
        ),
        autolim=False,
    )


def row_groups(ax, labels, positions, groups: dict) -> None:
    """Draw a heatmap panel's ``row_groups`` beside its tick labels (see the ``RowGroups`` class) — public API, imported by the emitted plot script.

    *labels* and *positions* are :func:`row_tree`'s. A row is as tall as ``pcolormesh`` draws it, the distance between its neighbours' midpoints, so each group's line runs from a quarter of its first row inside that row's outer edge to a quarter of its last row inside that one's. The name stands outside the line, as far beyond its edge as a tick label stands from its tick. Both are drawn in the panel's axes as the tree is.
    """
    import matplotlib as mpl
    import numpy as _np
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy

    where = f"panel {groups['panel']}: `row_groups`"
    group_of = _group_of(groups["used"], where)
    labels = _np.asarray(labels).tolist()
    missing = [label for label in labels if label not in group_of]
    if missing:
        raise ValueError(
            f"{where} holds no group for the rows labelled {missing[:5]}{' …' if len(missing) > 5 else ''}; the groups are placed by label, so they must name every row's."
        )
    runs = _group_runs([group_of[label] for label in labels], where)
    names, colours = _group_marks(len(runs), groups, where)
    rows = _rows_drawn(positions)
    step = _np.gradient(rows) if len(rows) > 1 else _np.ones(1)
    outward = -1.0 if groups["side"] == "left" else 1.0
    x = 0.5 + outward * (0.5 + groups["pad"])
    width = groups["width"] or mpl.rcParams["axes.linewidth"]
    size = groups["label_size"] or mpl.rcParams["font.size"]
    away = width / 2 + mpl.rcParams["ytick.major.pad"]
    beside = offset_copy(ax.get_yaxis_transform(), fig=ax.figure, x=outward * away, units="points")
    inner_edge = "right" if outward < 0 else "left"  # the name's edge that faces its line
    for (_group, first, last), name, colour in zip(runs, names, colours, strict=True):
        ends = [rows[first] - step[first] / 4, rows[last] + step[last] / 4]
        ax.add_artist(
            Line2D(
                [x, x],
                ends,
                color=colour,
                linewidth=width,
                solid_capstyle="butt",
                transform=ax.get_yaxis_transform(),
                clip_on=False,
            )
        )
        if name is not None:
            ax.text(
                x,
                sum(ends) / 2,
                str(name),
                rotation=90,
                fontweight="bold",
                fontsize=size,
                color=colour,
                ha=inner_edge,
                va="center",
                transform=beside,
                clip_on=False,
            )


def backdrop(fig, entry: dict) -> None:
    """Print one of a figure's ``backdrops`` (see the ``Backdrop`` class) on its page, behind every panel — public API, imported by the emitted plot script.

    *entry* is its resolved form (:func:`_backdrops`). The tint is an image stretched over the rectangle, fading out toward the edge ``fade`` names so the page shows through there whatever its colour, or flat without one. It is an artist of the figure rather than of a panel, so a layout engine, which places the axes, leaves it out, and a trimmed save keeps it whole as it keeps every figure artist.
    """
    import numpy as _np
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
    from matplotlib.image import BboxImage
    from matplotlib.transforms import Bbox, TransformedBbox

    ramp = _np.linspace(0.0, 1.0, 256)
    shade = {"right": ramp[None, :], "left": ramp[None, ::-1], "top": ramp[:, None], "bottom": ramp[::-1, None]}.get(
        entry["fade"], _np.zeros((1, 1))
    )
    x0, y0, x1, y1 = entry["bounds"]
    tint = to_rgba(entry["color"])
    image = BboxImage(
        TransformedBbox(Bbox([[x0, y0], [x1, y1]]), fig.transFigure),
        cmap=LinearSegmentedColormap.from_list("backdrop", [tint, (*tint[:3], 0.0)]),
        norm=Normalize(0.0, 1.0),
        interpolation="bilinear",
        origin="lower",
        zorder=-1,  # below the axes, which stand at zero
    )
    image.set_data(shade)
    fig.add_artist(image)


def connector(fig, start_ax, end_ax, line: dict) -> None:
    """Draw one of a figure's ``connectors`` (see the ``Connector`` class) — public API, imported by the emitted plot script.

    *start_ax* and *end_ax* are the axes its ends stand on and *line* its entry (:func:`_connectors`). Every point keeps each coordinate in the frame it is stated in (:func:`_connector_point`): a waypoint's stated coordinate in the figure's fractions, its unset one in the frame of the point before. Each leg is a ``ConnectionPatch`` between two points, each in the frame blended from its two, so the line follows the panels wherever the layout puts them; only the last leg carries the head, and ``dot`` sets a marker of that diameter on the start.
    """
    import matplotlib as mpl
    from matplotlib.lines import Line2D
    from matplotlib.patches import ConnectionPatch
    from matplotlib.transforms import blended_transform_factory

    points = [_connector_point(start_ax, line["start"], line["connector"])]
    for x, y in line["via"]:
        before_x, before_y = points[-1]
        points.append((before_x if x is None else (x, fig.transFigure), before_y if y is None else (y, fig.transFigure)))
    points.append(_connector_point(end_ax, line["end"], line["connector"]))
    style = {
        "color": line["color"],
        "linewidth": line["width"] or mpl.rcParams["axes.linewidth"],
        "capstyle": "round",  # two legs meet at a corner without a notch
        "shrinkA": 0.0,
        "shrinkB": 0.0,
    }
    legs = list(itertools.pairwise(points))
    for n, (((xa, frame_xa), (ya, frame_ya)), ((xb, frame_xb), (yb, frame_yb))) in enumerate(legs, start=1):
        fig.add_artist(
            ConnectionPatch(
                (xa, ya),
                (xb, yb),
                blended_transform_factory(frame_xa, frame_ya),
                blended_transform_factory(frame_xb, frame_yb),
                arrowstyle=line["head"] if n == len(legs) else "-",
                **style,
            )
        )
    if line["dot"]:
        (x0, frame_x0), (y0, frame_y0) = points[0]
        frame = blended_transform_factory(frame_x0, frame_y0)
        fig.add_artist(
            Line2D(
                [x0],
                [y0],
                transform=frame,
                marker="o",
                markersize=line["dot"],
                markeredgewidth=0.0,  # the dot is as wide as declared, with no edge around it
                color=line["color"],
                linestyle="none",
            )
        )


def _connector_point(ax, end: dict, connector: int) -> tuple:
    """Where a connector's *end* stands on *ax*, as ``((x, frame), (y, frame))``: a binding's point in *ax*'s data, read from the coordinates the end names on the one point the binding selects (:func:`load_layer`) and placed where the panel draws them (:func:`_drawn_at`), or the end's axes fractions in *ax*. A coordinate the point does not carry, or carries more than one value of, is refused, naming the connector."""
    if end["layer"] is None:
        return (end["x"], ax.transAxes), (end["y"], ax.transAxes)
    from tvbo.data.dataref import resolve_dim

    da = load_layer(end["layer"])
    point = []
    for channel, name in (("x", end["x"]), ("y", end["y"])):
        held = resolve_dim(da, str(name))
        if held not in da.coords:
            raise ValueError(
                f"connector {connector}: its end stands at the coordinate {name!r} of {end['layer']['output']!r}, which has none; its coordinates are {list(map(str, da.coords))}."
            )
        values = da.coords[held].values
        if values.size != 1:
            raise ValueError(
                f"connector {connector}: its end stands at the coordinate {name!r} of {end['layer']['output']!r}, which holds {values.size} values where a point holds one; select the point with `sel`."
            )
        point.append((_drawn_at(ax, channel, name, values.ravel()[0], end, connector), ax.transData))
    return tuple(point)


def _drawn_at(ax, channel: str, name: str, value, end: dict, connector: int) -> float:
    """Where *ax* draws the *value* of the coordinate *name* along its *channel* axis, ``x`` or ``y``: at the index of the cell holding it where the heatmap layer the end stands on (``heatmap``) places its cells by index (:func:`placed_by_index`, and every ``triangle``, whose ``gap`` slides one half along one axis), otherwise where the axis's units put it, a label at its category. A value no such cell holds is refused, naming the connector."""
    import numpy as _np

    from tvbo.data.dataref import resolve_dim

    layer = end["heatmap"]
    if layer is not None:
        da = load_layer(layer)
        cells = _labels_along(da, resolve_dim(da, str(name)))
        if layer["triangle"] or placed_by_index(cells):
            held = value.item() if isinstance(value, _np.generic) else value
            if held not in cells:
                raise ValueError(
                    f"connector {connector}: its end stands at {name} = {held!r}, and no cell of the heatmap it stands on holds that value; its cells run {cells}."
                )
            slid = layer["triangle"] == {"x": "upper", "y": "lower"}[channel]
            return float(cells.index(held) + (end["gap"] if slid else 0))
    return float(getattr(ax, f"{channel}axis").convert_units(value))


def _group_of(used: dict, where: str) -> dict:
    """``{label: group}`` from the array of groups the resolved layer *used* reads, in the array's order, each entry labelled by its coordinate or, where it has none, by its position. An array of more than one dimension and one that holds a label twice are refused, naming *where*."""
    import numpy as _np

    da = load_layer(used)
    if da.ndim != 1:
        raise ValueError(
            f"{where}: the groups are one array along one axis, and {used['output']!r} has {da.ndim}: {', '.join(map(str, da.dims))}."
        )
    labels = _labels_along(da, da.dims[0])
    _refuse_repeated(labels, where)
    return dict(zip(labels, _np.asarray(da.values).tolist(), strict=True))


def _refuse_repeated(labels: list, where: str) -> None:
    """Refuse *labels* that hold one label more than once, naming *where*: an entry is placed by its label, so two entries of one label could not be told apart."""
    repeated = [label for label, n in Counter(labels).items() if n > 1]
    if repeated:
        raise ValueError(
            f"{where}: the labels {repeated[:5]} each stand for more than one entry, and an entry is placed by its label."
        )


def _labels_along(da, dim) -> list:
    """The labels of *da* along its axis *dim*: its coordinate there, or the positions 0, 1, … where it has none."""
    import numpy as _np

    return _np.asarray(da.coords[dim].values if dim in da.coords else _np.arange(da.sizes[dim])).tolist()


def _group_runs(groups: list, where: str) -> list[tuple]:
    """Each group of *groups*, the group of every entry in the order they are drawn, as ``(group, first, last)``: the positions of its first and last entry, in the order the groups first appear. A group whose entries stand apart is refused, naming *where*, since one mark per group would then span another group's entries."""
    runs, first = [], 0
    for group, members in itertools.groupby(groups):
        last = first + len(list(members)) - 1
        if any(group == seen for seen, _, _ in runs):
            raise ValueError(
                f"{where}: group {group} stands in two places in the order the entries are drawn, so one mark for it would span another group's. Order the entries by group where they are computed."
            )
        runs.append((group, first, last))
        first = last + 1
    return runs


def _group_marks(n: int, groups: dict, where: str) -> tuple[list, list]:
    """The name and the colour of each of *n* groups from the ``labels`` and ``colors`` *groups* declares: no name and ``ink`` where it declares none, and a list of another length refused, naming *where*."""
    for slot in ("labels", "colors"):
        stated = groups[slot]
        if stated and len(stated) != n:
            raise ValueError(
                f"{where}: {len(stated)} `{slot}` for {n} groups; declare one per group, in the order the groups first appear."
            )
    return groups["labels"] or [None] * n, [resolve_color(c) for c in groups["colors"] or ["ink"] * n]


def _groups_entry(groups, base_dir) -> dict:
    """A ``Groups`` record as the plain values :func:`row_groups` and :func:`_facets` read: its binding resolved as a layer's is, its names, colours and type size."""
    return {
        "used": _resolve_layer(_UsedOnly(groups.used), "cartesian", base_dir, planned=True),
        "labels": list(groups.labels or []),
        "colors": list(groups.colors or []),
        "label_size": groups.label_size,
    }


def _check_placeable(labels, table, kind: str, atlas: str) -> None:
    """Refuse a layer carrying a region the atlas does not know.

    A name with no entry cannot be placed, and the two ways of not placing it are both silent: dropping it leaves a hole that reads as missing data, and falling back to array position paints the region next to it. Asked by the VOLUME kind, whose segmentation covers the whole brain, so any unplaceable name there is a mismatched atlas. The surface kind cannot ask it: a cortical mesh legitimately carries no parcel for a subcortical region, so it skips what it cannot place and refuses only a layer none of whose regions land.
    """
    unknown = [nm for nm in labels if nm not in table]
    if unknown:
        raise ValueError(
            f"{kind} panel: {len(unknown)} region label(s) are not in atlas {atlas!r}: "
            f"{unknown[:5]}{' …' if len(unknown) > 5 else ''}. Add these spellings as `alternateName` "
            "on the atlas entities rather than translating them per study."
        )


def _colour_limits(values, opts, symmetric_default: bool):
    """``(vmin, vmax)`` for a brain map, from whichever of them the panel did not declare.

    A declared end is a fixed scale to honour, so each is filled independently. ``symmetric`` centres the range on zero, for a map of signed deviations that an off-centre scale would misread; ``percentile`` clips the range so one outlier region cannot wash the map out, at the ``100 - percentile`` and ``percentile`` percentiles, and it applies whether or not the range is centred — a one-sided quantity has outliers too. Ends that leave no range over values that have one, as a percentile of 50 or below with neither end declared or a declared ``vmin`` above the clipped top, are refused.
    """
    import numpy as _np

    vmin, vmax = opts.get("vmin"), opts.get("vmax")
    if values is None or (vmin is not None and vmax is not None):
        return vmin, vmax
    finite = _np.asarray(values)[_np.isfinite(values)]
    if not finite.size:
        return vmin, vmax
    percentile = float(opts.get("percentile", 100.0))
    if opts.get("symmetric", symmetric_default):
        lim = float(_np.percentile(_np.abs(finite), percentile)) or 1.0
        lo, hi = -lim, lim
    elif percentile < 100.0:
        lo, hi = (float(v) for v in _np.percentile(finite, [100.0 - percentile, percentile]))
    else:
        return vmin, vmax
    lo, hi = (lo if vmin is None else vmin), (hi if vmax is None else vmax)
    if lo >= hi and finite.min() < finite.max():
        raise ValueError(
            f"`percentile: {percentile:g}` and the declared ends leave the colour scale no range: it would run from {lo:g} to {hi:g} over values from {finite.min():g} to {finite.max():g}; clip at a higher percentile or change a declared end."
        )
    return lo, hi


def _limits_source(layers, values):
    """The values a brain map's colour limits are read from.

    A map that animates takes them from the WHOLE animated range rather than from the frame on screen, because limits recomputed per frame make the same colour mean a different number in every frame — an animation that looks like activity spreading when nothing but the scale moved. A still figure has one frame, so this is what it draws.
    """
    import numpy as _np

    layer = layers[0] if layers else None
    if not layer or layer.get("frame_dim") is None or layer.get("frame_pos") is None:
        return values
    return _np.asarray(load_layer({**layer, "frame_pos": None}).values, dtype=float)


def spanned_limits(values, opts):
    """``(vmin, vmax)`` of a colour bar's scale over *values*: :func:`_colour_limits`, not centred unless *opts* say ``symmetric``, with an end it leaves open spanning the finite values — public API, imported by the emitted plot script, which scales a heatmap by the same rule."""
    import numpy as _np

    vmin, vmax = _colour_limits(values, opts, False)
    finite = values[_np.isfinite(values)]
    if finite.size:
        vmin = float(finite.min()) if vmin is None else vmin
        vmax = float(finite.max()) if vmax is None else vmax
    return vmin, vmax


def _painted_on_disk(layer: dict):
    """The values a resolved *layer*'s colour scale spans, flat: its whole array, or the cells a ``triangle`` keeps of every frame's matrix as the mesh orients it (:func:`_triangle_cells`, :func:`heatmap_orientation`) unless ``color_range: whole`` scales it over that matrix, the values off every frame's diagonal under ``color_range: off_diagonal`` (:func:`off_diagonal`), or those that are not zero under ``color_range: nonzero``. Nothing while its container is not on disk."""
    import numpy as _np

    try:
        da = load_layer(layer)
    except FileNotFoundError:
        return _np.empty(0)
    values = _np.asarray(da.values, dtype=float)
    color_range = layer.get("color_range")
    if color_range == "off_diagonal" or (layer.get("triangle") and not color_range):
        n = values.shape[-1]
        values = heatmap_orientation(da, values, layer["x"], layer["y"], n, n)
        if not color_range:
            return values[..., _triangle_cells(values.shape[-2:], layer["triangle"])]
    return spanned_values(values, color_range)


def shared_colour_limits(layers: list, scale: dict) -> dict:
    """The scale every member of one ``share_color`` group is drawn at — public API, imported by the emitted plot script.

    *layers* are the resolved layers the group draws and *scale* what its members declare (:func:`_colour_groups`). The values the layers paint are pooled and scaled by the rule one colour bar follows (:func:`spanned_limits`), and the ``cmap`` and ``center`` a member declares come with the two ends, so map and bar draw each value in one colour. A layer whose container is not on disk adds nothing (:func:`_painted_on_disk`): its panel falls back to its placeholder alone, and a group with nothing on disk leaves each member the ends it declares. Each layer is read whole, since the script hands over the layers as they were resolved, bound to no frame: an animated group keeps one scale on every frame, as :func:`_limits_source` keeps one map's.
    """
    import numpy as _np

    vmin, vmax = spanned_limits(_np.concatenate([_painted_on_disk(layer) for layer in layers]), scale)
    return {**{a: scale[a] for a in ("cmap", "center") if a in scale}, "vmin": vmin, "vmax": vmax}


def _region_labels(da):
    """The region name of each value in a per-region layer, or ``None`` when it carries none.

    A per-node array is written with its node labels as a coordinate, so the name of each region travels with its value; one row or column of a per-edge matrix keeps that matrix's `node_i` or `node_j` labels and is placed the same way. Reading them off the container is what keeps a brain map a by-label placement; a container that lost them is a defect at the writer, not something to guess around here.
    """
    for dim in ("node", "region", "label", "nodes", "regions", "node_i", "node_j"):
        if dim in da.coords and da.coords[dim].ndim == 1:
            values = da.coords[dim].values
            if values.dtype.kind in "US" or values.dtype == object:
                return [str(v) for v in values]
    return None


@register_panel("volume")
def volume_panel(fig, ax, ctx):
    """Per-region values painted into a labelled volume and projected — the built-in ``kind: volume``.

    The volumetric counterpart of ``kind: surface``: same layer, same colour options, geometry from an atlas instead of a mesh. Registered here rather than shipped per study, so a glass brain needs no ``code_modules`` and no per-study index table.

    Values are placed BY LABEL through the atlas crosswalk, never by array position — a per-region array ordered differently from the atlas would otherwise paint every region with its neighbour's number and still look like a brain.

    A spec declares all of this as ``volume:`` — the `Volume` class names and documents every attribute. What is only true here: ``symmetric`` defaults to FALSE, because unlike a surface map of signed deviations a volume panel is as often a positive quantity such as a frequency; ``percentile`` defaults to 100 and ``intensity_projection`` to ``absmax``. ``outline_color`` draws every stroke of the brain outline in one colour, ``outline_width`` sets the weight of its rim with the finer strokes in proportion, and ``under_color`` paints the regions below ``vmin``, in front of every other region; unset, each keeps bsplot's own. The outline is not clipped to the axes, whose limits run through the middle of the rim.
    """
    import bsplot
    import matplotlib
    import nibabel as nib
    import numpy as _np

    from tvbo.adapters.colormaps import resolve as _resolve_cmap

    opts, base = ctx.get("opts", {}), ctx.get("base_dir")
    source = opts.get("atlas") or opts.get("volume")
    if not source:
        raise ValueError(
            "volume panel: declare where the segmentation comes from — `atlas:` (a curated atlas) or `volume:` (a dseg file)."
        )
    layers = ctx.get("layers") or []
    if not layers:
        raise ValueError("volume panel: needs a layer supplying the per-region values.")

    img, codes = _atlas_segmentation(str(source), base)
    da = load_layer(layers[0])
    values = _np.asarray(da.values, dtype=float).squeeze()
    if values.ndim != 1:
        raise ValueError(
            f"volume panel: expected one value per region, got shape {values.shape} over dims "
            f"{tuple(da.dims)}. Add a `sel:` to the layer picking a single map."
        )
    labels = _region_labels(da)
    if labels is None:
        raise ValueError(
            "volume panel: the layer carries no region-label coordinate to place its values by. Placing "
            "them positionally would paint each region with its neighbour's value, so the container must name its regions."
        )
    _check_placeable(labels, codes, "volume", str(source))

    # One pass over the segmentation, not one per region: a table indexed by label code turns a whole-volume comparison per region into a single gather.
    seg = _np.rint(_np.asarray(img.dataobj)).astype(_np.int64, copy=False)
    lookup = _np.full(max([int(seg.max(initial=0)), *(codes[nm] for nm in labels)], default=0) + 1, _np.nan)
    for nm, value in zip(labels, values, strict=True):
        lookup[codes[nm]] = value
    painted = lookup[_np.where(seg >= 0, seg, 0)]
    painted[seg < 0] = _np.nan

    vmin, vmax = _colour_limits(_limits_source(layers, values), opts, False)

    view = str(opts.get("view", "sagittal")).lower()
    if view not in ("sagittal", "coronal", "horizontal"):
        raise ValueError(f"volume panel: view {view!r} is not one of sagittal, coronal, horizontal.")
    cmap = _resolve_cmap(resolve_colormap(opts.get("cmap")))
    under = opts.get("under_color")
    if under is not None:
        # The layer on top paints the low regions, so a translucent colour lies on the page and not on the scale's lowest colour.
        cmap = matplotlib.colormaps.get_cmap(cmap).with_extremes(under="none")
    bsplot.glass_brain(
        nib.Nifti1Image(painted, img.affine),
        ax=ax,
        view=view,
        cmap=cmap,
        intensity_projection=str(opts.get("intensity_projection", "absmax")),
        vmin=vmin,
        vmax=vmax,
        edgecolor=opts.get("outline_color"),
        clip_on=False,
    )
    if under is not None and vmin is not None and (low := painted < vmin).any():
        # bsplot fits an image to the voxels it holds, so the layer on top spans the whole brain and is transparent outside the low regions.
        bsplot.volume.plot_slice(
            nib.Nifti1Image(_np.where(_np.isnan(painted), _np.nan, 1.0 + low), img.affine),
            ax=ax,
            view=view,
            cmap=matplotlib.colors.ListedColormap(["none", under]),
            vmin=1.0,
            vmax=2.0,
            intensity_projection="max",
            set_axis_extent=False,
        )
    if opts.get("outline_width") is not None:
        rim = max(stroke.get_linewidth() for stroke in ax.patches)
        for stroke in ax.patches:
            stroke.set_linewidth(stroke.get_linewidth() * opts["outline_width"] / rim)
    ax.set_aspect("equal")  # a projection's frame is anatomy, not a coordinate system
    ax.axis("off")
    if opts.get("title"):
        ax.set_title(str(opts["title"]))


# --------------------------------------------------------------------------- network

# The plot_surf camera each anatomical projection is seen through, named for the radiological plane so a spec says which view it wants.
_PROJECTIONS = {"axial": "dorsal", "coronal": "anterior", "sagittal": "lateral"}


@functools.cache
def _network_geometry(ref: str, base_dir: Path):
    """``(centres, weights, labels)`` of the connectome a ``network`` panel draws.

    Cached because an animation redraws the panel once per frame and the connectome is the one thing in it that never moves. The reference is a curated IRI or a path to a network beside the study; a path that does not exist is not quietly retried as an IRI, so a mistyped file is an error rather than a silent fall-through to some other network.
    """
    import numpy as _np

    from tvbo.classes.network import Network

    candidate = Path(str(resolve_path(ref, base_dir)))
    if ":" in str(ref) and not candidate.exists():
        network = Network(iri=str(ref))
    elif candidate.exists():
        network = Network.from_file(str(candidate))
    else:
        raise FileNotFoundError(
            f"network panel: {ref!r} is neither a curated IRI nor a file under {base_dir}. "
            "Name the connectome the panel draws as an IRI (tvbo:DesikanKilliany) or as a path to a network beside the study."
        )
    labels = [str(nm) for nm in network.node_labels]
    centres = network.get_centers()
    coords = _np.asarray([centres[i] for i in range(len(labels))], dtype=float)
    weights = dense_matrix(network, "weight")
    return coords, weights, labels


def _frozen_network(layers) -> str | None:
    """The network a layer's experiment ran on: the frozen copy a run writes beside its result container (`tvbo.data.dataref.network_companion_path`), or ``None`` when no layer's container has one."""
    from tvbo.data.dataref import network_companion_path

    for layer in layers:
        if layer.get("container"):
            candidate = network_companion_path(layer["container"])
            if candidate.exists():
                return str(candidate)
    return None


@register_panel("network")
def network_panel(fig, ax, ctx):
    """The connectome on the cortical surface, nodes as spheres and edges as tubes, coloured by a layer — the built-in ``kind: network``.

    The panel a whole-brain paper draws beside its time courses: the network the model actually ran on, with the state living on it. Registered here rather than shipped per study, so ``kind: network`` needs no ``code_modules``. It is drawn the way bsplot draws a brain network: the graph is bsplot's ``create_network``, and ``plot_network_on_surface`` renders the region spheres and connection tubes depth-sorted with a translucent ``plot_surf`` cortex (fsaverage, both hemispheres), so the network panels and the surface panels of a figure share one camera and one shading.

    A spec declares all of this as ``network:`` — the `Graph` class names and documents every attribute. What is only true here: the connectome is the one ``network:`` names, or else the network the layer's experiment ran on, read from the copy the run froze beside its result; ``symmetric`` defaults to FALSE, because a state variable is not a signed deviation from zero the way a brain map of differences is; ``projection`` picks the camera (axial from above, coronal from the front, sagittal from the left) and defaults to axial, ``edge_percentile`` to 92, and ``labels`` to off, since 87 region names on one panel is a block of text rather than a figure. A layer with one value per region colours the spheres; one with a value per pair of regions colours the tubes kept by ``edge_percentile`` on the panel's colour scale, and the spheres take ``color``. Tube radii grow with the weight from ``edge_width``, so a strong connection reads as strong; a tube ends at the surfaces of the two spheres it joins and is built in sections, so it is drawn behind a node that lies in front of it. Sizes are in millimetres of the brain. With no layer the panel draws the bare graph in ``color`` and ``edge_color``.
    """
    import numpy as _np
    from bsplot.graph import create_network, plot_network_on_surface
    from bsplot.surface import view_coords

    from tvbo.adapters.colormaps import resolve as _resolve_cmap

    opts, base = ctx.get("opts", {}), Path(ctx.get("base_dir") or ".")
    layers = ctx.get("layers") or []
    ref = opts.get("network") or _frozen_network(layers)
    if not ref:
        raise ValueError(
            "network panel: declare `network:` — the connectome whose nodes and edges the panel draws, "
            "as a curated IRI (tvbo:DesikanKilliany) or a path to a network beside the study — or bind a layer to an experiment, whose run writes its network beside the result."
        )
    coords, weights, labels = _network_geometry(str(ref), base)
    plane = str(opts.get("projection", "axial"))
    if plane not in _PROJECTIONS:
        raise ValueError(f"network panel: projection {plane!r} is not one of {sorted(_PROJECTIONS)}.")
    view = _PROJECTIONS[plane]

    node_values = edge_values = None
    if layers:
        da = load_layer(layers[0])
        edge_values = _edge_values(da, labels, str(ref))
        if edge_values is None:
            node_values = _node_values(da, labels, str(ref))
    cmap = _resolve_cmap(resolve_colormap(opts.get("cmap")))
    shown = node_values if edge_values is None else edge_values
    vmin, vmax = _colour_limits(_limits_source(layers, shown), opts, False) if shown is not None else (None, None)

    graph = create_network(
        {nm: tuple(coords[i]) for i, nm in enumerate(labels)},
        weights,
        labels=labels,
        threshold_percentile=float(opts.get("edge_percentile", 92.0)),
    )
    index = {nm: i for i, nm in enumerate(labels)}
    if node_values is not None:
        for nm in labels:
            graph.nodes[nm]["value"] = float(node_values[index[nm]])
    if edge_values is not None:
        for u, v, data in graph.edges(data=True):
            data["value"] = float(_np.fmax(edge_values[index[u], index[v]], edge_values[index[v], index[u]]))

    shaded = {"color": "auto", "cmap": cmap, "data_key": "value", "vmin": vmin, "vmax": vmax}
    node_kw = shaded if node_values is not None else {"color": resolve_color(opts.get("color", "palette.0"))}
    if edge_values is not None:
        edge_kw = shaded
    elif opts.get("edge_color") == "weight":
        from matplotlib.colors import LinearSegmentedColormap, to_rgb

        faint = 0.6 * _np.array(fig.get_facecolor()[:3]) + 0.4 * _np.array(to_rgb(resolve_color("base")))
        ramp = LinearSegmentedColormap.from_list("weight", [faint, resolve_color("ink")])
        edge_kw = {"color": "auto", "cmap": ramp, "data_key": "weight", "vmin": 0.0}
    else:
        edge_kw = {"color": resolve_color(opts.get("edge_color", "base"))}
    node_radius = float(opts.get("node_size", 2.5))
    plot_network_on_surface(
        graph,
        ax=ax,
        template="fsaverage",
        density="41k",
        view=view,
        color=resolve_color(opts.get("surface_color", "base")),
        surface_alpha=float(opts.get("surface_alpha", 0.12)),
        nodes=labels,
        node_radius=node_radius,
        node_resolution=32,
        show_edges=graph.number_of_edges() > 0,
        edge_radius=float(opts.get("edge_linewidth", 0.35)),
        edge_resolution=16,
        edge_segments=12,
        edge_trim=0.9 * node_radius,
        edge_scale={"weight": 3.0},
        edge_alpha=float(opts.get("edge_alpha", 1.0)),
        **{f"node_{k}": v for k, v in node_kw.items()},
        **{f"edge_{k}": v for k, v in edge_kw.items()},
    )
    if opts.get("labels"):
        size = float(opts.get("label_size", 4.0))
        for (x, y), nm in zip(view_coords(coords, view=view, hemi="lh"), labels, strict=True):
            ax.annotate(
                nm, (x, y), fontsize=size, ha="center", va="bottom", xytext=(0, size), textcoords="offset points", zorder=20
            )
    ax.axis("off")
    if opts.get("title"):
        ax.set_title(str(opts["title"]))


def _edge_values(da, labels: list[str], ref: str):
    """A per-edge layer as a matrix in the network's own node order, placed BY LABEL along both axes, or ``None`` when the layer has one value per node.

    A matrix whose two axes carry region labels (`node_i`, `node_j`) is reconciled with the network by name, as a per-node layer is; one without them is accepted only at the network's own square size.
    """
    import numpy as _np

    squeezed = da.squeeze()
    if squeezed.ndim != 2:
        return None
    values = _np.asarray(squeezed.values, dtype=float)
    names = [_region_labels(squeezed[dim]) for dim in squeezed.dims]
    if None in names:
        if values.shape != (len(labels), len(labels)):
            raise ValueError(
                f"network panel: the layer supplies a {values.shape} matrix for a network of {len(labels)} nodes "
                "and carries no node-label coordinates to place it by."
            )
        return values
    index = {nm: i for i, nm in enumerate(labels)}
    for axis_names in names:
        _check_placeable(axis_names, index, "network", ref)
    rows, cols = ([index[nm] for nm in axis_names] for axis_names in names)
    placed = _np.full((len(labels), len(labels)), _np.nan)
    placed[_np.ix_(rows, cols)] = values
    return placed


@register_panel("spring")
def spring_panel(fig, ax, ctx):
    """Masses on coil springs at the displacement the layers hold now — the built-in ``kind: spring``.

    One mass per entry along a layer's ``color`` dim (a node, a swept parameter, a seed), or one per layer without it; several layers add their masses side by side, so a spring and its damped sibling from two experiments hang in one panel. Colours follow the line fan over the same dim, a layer's ``style.color`` otherwise, so a mass and its trace beside it agree. The drawing is bsplot's :mod:`bsplot.mechanics`; the scale and the frame are fixed from the whole run, so a movie holds still while the masses move. A still draws the first sample.

    A spec declares the mounting as ``spring:`` (the `Springs` class). Unset, ``equilibrium`` is the experiment's own rest state (:func:`tvbo.plot.field.experiment_rest`) at each entry's swept parameters, for the variable the layer selected, so a loaded spring's shifted rest is computed, not typed; a model with no rest state draws none.
    """
    import numpy as _np
    from bsplot import mechanics

    opts = ctx.get("opts", {})
    arrangement = str(opts.get("arrangement") or "hanging")
    if arrangement not in ("hanging", "lying", "chain", "ring"):
        raise ValueError(f"spring panel: arrangement {arrangement!r} is not one of hanging, lying, chain, ring.")
    layers = ctx.get("layers") or []
    if not layers:
        raise ValueError("spring panel: bind a layer holding the displacement of each mass.")
    hues = iter(fan_colors(len(layers)))
    now, extent, colors, labels, masses, rests = [], [], [], [], [], []
    for layer in layers:
        whole = load_layer({**layer, "frame_pos": None})
        frame = _load_frame(whole, layer)
        fan = layer.get("color")
        if fan:
            axis, fan_labels, shades = fan_entries(
                _open_ds(layer["container"]), whole, fan, layer.get("cmap"), bool(layer.get("cmap_declared"))
            )
        else:
            axis, fan_labels, shades = (
                None,
                [layer["style"].get("label", "")],
                [resolve_color(layer["style"].get("color")) or next(hues)],
            )
        values = _np.asarray(whole.values, dtype=float)
        extent.extend([float(_np.nanmin(values)), float(_np.nanmax(values))])
        for i, shade in enumerate(shades):
            series, at = (whole.isel({axis: i}), frame.isel({axis: i})) if axis else (whole, frame)
            cell = {str(k): v.item() for k, v in series.coords.items() if v.ndim == 0}
            now.append(float(_np.asarray(at.values, dtype=float).ravel()[0]))
            colors.append(shade)
            if opts.get("labels"):
                value = series.coords[fan].item() if fan in series.coords else fan_labels[i]
                labels.append(str(opts.get("label_format") or "{}").format(value))
            if opts.get("mass"):
                masses.append(float(series.coords[opts["mass"]].item()))
            rests.append(
                opts["equilibrium"] if opts.get("equilibrium") is not None else _spring_rest(layer["container"], cell)
            )
    common = {
        "extent": extent,
        "masses": masses if opts.get("mass") else None,
        "colors": colors,
        "labels": labels if opts.get("labels") else None,
        "rule_color": resolve_color("base"),  # a rest mark is read against the motion, so it takes the secondary ink
    }
    if opts.get("stretch") is not None:
        common["stretch"] = float(opts["stretch"])
    if arrangement in ("hanging", "lying"):
        mechanics.springs(
            ax, now, orientation="vertical" if arrangement == "hanging" else "horizontal", equilibrium=rests, **common
        )
    elif arrangement == "chain":
        mechanics.chain(
            ax, now, walls=opts.get("walls", True) is not False, coupling_color=opts.get("coupling_color"), **common
        )
    else:
        mechanics.ring(
            ax,
            now,
            motion="radial" if opts.get("radial") else "tangential",
            coupling_color=opts.get("coupling_color"),
            **common,
        )


def _spring_rest(container: str, cell: dict):
    """Where the displacement of a spring panel's mass rests: the experiment's rest state for the variable *cell* selected (else `_spring_variable`), or ``None`` when the model has none or the container has no model or no readable sidecar."""
    from tvbo.plot import field

    try:
        variable = cell.get("variable") or _spring_variable(str(container))
        return field.experiment_rest(str(container), field.cell_key(cell))[str(variable)]
    except (ValueError, RuntimeError, KeyError, OSError):
        return None


@functools.lru_cache(maxsize=64)
def _spring_variable(container: str) -> str:
    """The state variable a spring's displacement is read as when its layer selects none: the first variable of interest of the model *container* was run with, else its first state variable. Cached, because a movie asks once per mass and frame."""
    from tvbo.plot import field

    model = field.dynamics_of(container)
    return next((n for n, sv in model.state_variables.items() if sv.variable_of_interest), next(iter(model.state_variables)))


def _node_values(da, labels: list[str], ref: str):
    """A layer's values in the network's own node order, placed BY LABEL.

    A container writes its node labels alongside its values, so the two orders are reconciled by name rather than trusted to agree. A layer that carries no labels is accepted only when it already has one value per node, which is the one case where position cannot be wrong.
    """
    import numpy as _np

    values = _np.asarray(da.values, dtype=float).squeeze()
    if values.ndim != 1:
        raise ValueError(
            f"network panel: expected one value per node, got shape {values.shape} over dims {tuple(da.dims)}. "
            "Add a `sel:` picking a single map, or animate the panel over the extra dimension."
        )
    names = _region_labels(da)
    if names is None:
        if values.size != len(labels):
            raise ValueError(
                f"network panel: the layer supplies {values.size} values for a network of {len(labels)} nodes "
                "and carries no node-label coordinate to place them by."
            )
        return values
    index = {nm: i for i, nm in enumerate(labels)}
    _check_placeable(names, index, "network", ref)
    placed = _np.full(len(labels), _np.nan)
    for nm, value in zip(names, values, strict=True):
        placed[index[nm]] = value
    return placed


def scale_colormap(name, lo=None, hi=None, center=None):
    """A declared colormap name as the map a field is drawn with, pinned to *center* where one is asked for.

    An undeclared map takes the theme's, and which of the theme's depends on what the field is: a centred scale is signed, so it takes ``diverging``; anything else takes ``sequential``. That is the rule the ``symmetric`` default already encodes for the limits, applied to the map as well, so a field of signed deviations is not drawn on a one-directional ramp.

    ``center`` fixes the map's neutral colour at a value — zero for a signed change, where the sign is the reading. The limits stay the data's own and the map is truncated to the half-range the data actually reaches, so a unit of change is the same colour distance either side of the centre and the scale carries no colour the field never takes.

    The mesh and the bar that keys it both resolve here. A bar built from the untruncated map would put the neutral colour at the middle of a scale whose field crosses the centre anywhere else, and every value the reader looks up would be wrong.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import numpy as _np

    from tvbo.adapters.colormaps import resolve as _resolve_cmap

    cmap = _resolve_cmap(resolve_colormap(name, "diverging" if center is not None else "sequential"))
    if center is None:
        return cmap
    base = plt.get_cmap(cmap)
    lo, hi, center = float(lo), float(hi), float(center)
    span = max(hi - center, center - lo) or 1.0
    frac = _np.linspace((lo - center + span) / (2 * span), (hi - center + span) / (2 * span), 256)
    return mcolors.ListedColormap(base(frac))


def label_colorbar(cb, label: str) -> None:
    """Label the colour bar *cb* with *label*, a symbol of one or two characters set upright beside a vertical bar as journals set it, so ``V`` does not read as ``>``; a longer label runs along the bar."""
    if cb.orientation == "vertical" and len(label) <= 2:
        cb.ax.set_ylabel(label, rotation=0, ha="left", va="center")
    else:
        cb.set_label(label)


@register_panel("colorbar")
def colorbar_panel(fig, ax, ctx):
    """A colour scale occupying its own mosaic slot — the built-in ``kind: colorbar``.

    Panels that share one scale cannot each own the bar: attaching it to any one of them steals that panel's width and implies the scale is local to it. The paper puts it in an empty cell instead, and so does this.

    ``shrink`` is the bar's length as a fraction of its slot, centred in it, and ``extend`` ends it in an arrow where its scale is clipped.

    A spec declares all of this as ``colorbar:`` — the `Colorbar` class names and documents every attribute. This is the one panel that states its own scale: a bar attached to another panel keys the field beside it and is refused a ``colormap`` of its own. With a layer bound, an end the bar does not declare is read from the data by the rule the surface, volume and network kinds follow (:func:`_colour_limits`): ``symmetric`` centres the scale on zero, ``percentile`` clips it, and without either it spans the data, so the bar cannot drift from what it describes. A bar in a ``share_color`` group is handed the group's scale, both ends and any ``colormap`` or ``center`` a member declares (:func:`shared_colour_limits`), and its own is one of the declarations it follows. ``center`` resolves exactly as the mesh resolves its own, so a bar keying centred heatmaps is the scale they were drawn on. ``decimals`` writes every tick number to that many places. ``ticklabels`` without ``ticks`` are spread evenly from the bar's lower end to its upper end, so ``[low, high]`` labels a quantity in arbitrary units at its two ends rather than with numbers that mean nothing; with ``ticks`` they name those ticks one to one, and lists of different lengths are refused, as is ``decimals`` beside them, since the labels replace the numbers it would write.

    Returns the bar's own axes, so a declared frame (ticks, formats, label padding) lands on the scale rather than on the blanked slot behind it.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as _np

    opts = ctx.get("opts", {})
    vmin, vmax = opts.get("vmin"), opts.get("vmax")
    layers = ctx.get("layers") or []
    if (vmin is None or vmax is None) and layers:
        vmin, vmax = spanned_limits(_np.asarray(load_layer(layers[0]).values, dtype=float), opts)

    vertical = str(opts.get("orientation", "vertical")) == "vertical"
    frac = float(opts.get("width", 0.22))
    length = float(opts.get("shrink", 0.64))
    start = (1.0 - length) / 2
    ax.axis("off")
    box = [0.0, start, frac, length] if vertical else [start, 0.0, length, frac]
    lo, hi = float(vmin if vmin is not None else 0.0), float(vmax if vmax is not None else 1.0)
    norm = mpl.colors.Normalize(vmin=lo, vmax=hi)
    mappable = mpl.cm.ScalarMappable(norm=norm, cmap=scale_colormap(opts.get("cmap"), lo, hi, opts.get("center")))
    decimals = opts.get("decimals")
    if decimals is not None and opts.get("ticklabels") is not None:
        raise ValueError(
            "colorbar panel: `decimals` writes the tick numbers and `ticklabels` replaces them with text; declare one of the two."
        )
    cb = fig.colorbar(
        mappable,
        cax=ax.inset_axes(box),
        orientation="vertical" if vertical else "horizontal",
        format=None if decimals is None else f"{{x:z.{int(decimals)}f}}",  # z: a tick that rounds to zero prints 0, not -0
        extend=str(opts.get("extend", "neither")),
    )
    theme = ctx.get("theme", {})
    cb.outline.set_linewidth(float(theme.get("axis_width", 0.6)))
    cb.outline.set_visible(bool(theme.get("colorbar_outline", True)))
    cb.ax.tick_params(direction=str(theme.get("tick_direction", "in")), labelsize=plt.rcParams["ytick.labelsize"])
    ticks, ticklabels = opts.get("ticks"), opts.get("ticklabels")
    count = tick_count(opts.get("tick_count"), ticks)
    if count:
        ticks = _np.linspace(lo, hi, count)
    if ticklabels is not None and ticks is None:
        ticks = _np.linspace(lo, hi, len(ticklabels))
    elif ticklabels is not None and len(ticklabels) != len(ticks):
        raise ValueError(
            f"colorbar panel: {len(ticklabels)} `ticklabels` for {len(ticks)} `ticks`; give one label per tick, or leave `ticks` unset to spread the labels evenly from the bar's lower end to its upper end."
        )
    if ticks is not None:
        cb.set_ticks([float(t) for t in ticks])
    if ticklabels is not None:
        cb.set_ticklabels([str(t) for t in ticklabels])
    if opts.get("label"):
        label_colorbar(cb, str(opts["label"]))
    return cb.ax


def tick_count(count, ticks) -> int | None:
    """A colour bar's declared ``tick_count``, checked: that many ticks run evenly from the bar's lower end to its upper end.

    Refused beside declared ``ticks``, which place the ticks a count would place, and below two, which span no range.
    """
    if count is None:
        return None
    if ticks is not None:
        raise ValueError("colorbar: `tick_count` spaces the ticks a declared `ticks` list places; declare one of the two.")
    if int(count) < 2:
        raise ValueError(
            f"colorbar: `tick_count` {count} spans no range; a counted bar needs at least 2 ticks, one at each end."
        )
    return int(count)


@register_panel("legend")
def legend_panel(fig, ax, ctx):
    """A free-standing key occupying its own mosaic slot — the built-in ``kind: legend``.

    A convention shared by several panels belongs to none of them; drawing it inside one both shrinks that panel and implies the convention is local to it. Papers put it in the grid's spare cell, which is what this kind is.

    The entries are parallel declared lists rather than one encoded string per entry, so each is a typed value the spec can validate: ``labels`` names them and ``colors`` / ``linestyles`` / ``markers`` / ``handles`` style them, each falling back to a sensible default when shorter than ``labels``. A colour may be a palette role or hue, resolved as every other colour is; a ``patch`` handle is a filled swatch, the sample a coloured area is keyed by.

    A key that names ``panels:`` instead takes its entries from their marks once every panel is drawn, by :func:`draw_key`, so its slot is only cleared here.

    A spec declares all of this as ``legend:`` — the same slot every other panel uses for its own key, because this panel IS one. The `Legend` class names and documents every attribute; here the entry lists are what it is for.

    The key takes no part in the layout (:func:`_out_of_layout`).
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    opts = ctx.get("opts", {})
    if opts.get("panels"):
        ax.axis("off")
        return
    labels = [str(t) for t in (opts.get("labels") or [])]
    if not labels:
        raise ValueError("legend panel: name the panels it keys in `panels:`, or its entries in `labels:`.")

    def _at(name, i, default):
        values = list(opts.get(name) or [])
        return values[i] if i < len(values) else default

    handles = []
    for i in range(len(labels)):
        color = resolve_color(str(_at("colors", i, "k")))
        handle = str(_at("handles", i, "line"))
        if handle == "patch":
            handles.append(Patch(facecolor=color, edgecolor="none"))
            continue
        if handle not in ("line", "marker"):
            raise ValueError(
                f"legend panel: entry {labels[i]!r} asks for a {handle!r} handle; a handle is `line`, `marker` or `patch`."
            )
        marker = _at("markers", i, "o" if handle == "marker" else None)
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                linestyle="none" if handle == "marker" else str(_at("linestyles", i, "-")),
                **({"marker": str(marker)} if marker else {}),
            )
        )
    ax.axis("off")
    draw_key(ax, handles, labels, opts)


def draw_key(ax, handles, labels, opts):
    """Draw a free-standing key of *handles* and *labels* in the slot *ax*, placed and titled by a ``kind: legend`` panel's *opts* — public API, imported by the emitted plot script."""
    extra = {k: opts[k] for k in ("ncols", "frameon") if opts.get(k) is not None}
    _out_of_layout(
        ax.legend(
            handles,
            labels,
            loc=str(opts.get("loc", "center")),
            title=opts.get("title"),
            handlelength=float(opts.get("handlelength", 2.2)),
            **extra,
        )
    )


@register_panel("table")
def table_panel(fig, ax, ctx):
    """Numbers set as a table, every cell read from the panel's one bound container by label — the built-in ``kind: table``.

    A column is a label along the table's ``dimension`` and a row's ``format`` names the outputs it prints (:func:`_table_cell`), so a column reads its numbers at its own label wherever the container stores it, and nothing but labels and formats is typed into the spec. Each heading is filled in its column's colour and each column's body cells in its ``fill``, both resolved against the palette in force. The text takes the figure's body size times ``text_scale`` and the rules its axis width and ink. The heading row is one body row tall where its headings fit one and otherwise just tall enough to hold them; the row labels stand left of the panel unless ``row_label_width`` gives them that share of it.
    """
    import matplotlib.pyplot as plt

    opts = ctx["opts"]
    ds = _open_ds(ctx["layers"][0]["container"])
    columns, rows = opts["columns"], opts["rows"]
    label_width = opts.get("row_label_width")
    if label_width is not None and not 0.0 < label_width < 1.0:
        raise ValueError(
            f"table: row_label_width {label_width} is not a share of the panel between 0 and 1; the columns take what the row labels leave."
        )
    background = plt.rcParams["axes.facecolor"]
    left = label_width or 0.0
    fills = [resolve_color(col.get("fill")) or "w" for col in columns]
    labels = [row["label"] for row in rows]
    ax.axis("off")
    table = ax.table(
        cellText=[[_table_cell(ds, row["format"], opts["dimension"], col["label"]) for col in columns] for row in rows],
        cellColours=[fills for _ in rows],
        rowLabels=None if label_width else labels,
        colLabels=[col.get("title") or col["label"] for col in columns],
        colColours=[resolve_color(col.get("color")) or background for col in columns],
        colWidths=[(1.0 - left) / len(columns)] * len(columns),
        cellLoc="center",
        bbox=[left, 0.0, 1.0 - left, 1.0],
    )
    for i, label in enumerate(labels if label_width else [], start=1):
        table.add_cell(i, -1, left, table[i, 0].get_height(), text=label, loc="left")
    if opts.get("corner"):
        width = table[1, -1].get_width()
        table.add_cell(0, -1, width, table[0, 0].get_height(), text=str(opts["corner"]), loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(plt.rcParams["font.size"] * opts.get("text_scale", 1.0))
    for cell in table.get_celld().values():
        cell.set_edgecolor(plt.rcParams["axes.edgecolor"])
        cell.set_linewidth(plt.rcParams["axes.linewidth"])
    _size_heading_when_drawn(ax, table, len(rows))
    return None


def _size_heading_when_drawn(ax, table, n_rows: int) -> None:
    """Size the heading row of *table* each time it is drawn, to the height the figure's layout has given the panel by then.

    A layout engine places the panels when the figure is drawn, after every panel is made, so the panel's final height is known only at draw time; the heading row is set to :func:`_heading_growth` body rows there, before the table scales its rows into the panel.
    """
    draw = table.draw

    def sized(renderer):
        cells = table.get_celld().items()
        body = [cell.get_height() for (row, _), cell in cells if row > 0]
        grow = _heading_growth(renderer, ax, table, n_rows)
        for (row, _), cell in cells:
            if row == 0 and body:
                cell.set_height(grow * body[0])
        draw(renderer)

    table.draw = sized


def _heading_growth(renderer, ax, table, n_rows: int) -> float:
    """How many body rows tall the heading row of *table* must be to hold its tallest heading, at least one.

    The heading needs its text's height plus one line of the table's type size as margin. Where that fits the body row a panel of ``n_rows + 1`` equal rows gives, the heading row is one row tall; otherwise it takes exactly what it needs and the body rows share the rest.
    """
    headings = [cell for (row, _), cell in table.get_celld().items() if row == 0]
    pad = renderer.points_to_pixels(max(cell.get_text().get_fontsize() for cell in headings))
    need = max(cell.get_text().get_window_extent(renderer).height for cell in headings) + pad
    height = ax.get_window_extent(renderer).height
    if need <= height / (n_rows + 1):
        return 1.0
    if need >= height:
        raise ValueError(
            f"table: the panel is {height * 72.0 / renderer.dpi:.0f} pt tall and its headings need {need * 72.0 / renderer.dpi:.0f} pt, leaving no room for the body rows; give the panel more height or the table a smaller `text_scale`."
        )
    return need * n_rows / (height - need)


def _table_cell(ds, fmt: str, dim: str, label) -> str:
    """One table cell: *fmt* with each named field replaced by that output of *ds* at *label* along *dim*.

    A field is an output's name, matched as a layer's ``output`` is (``{mean}`` finds ``observation__mean``), and carries the format spec written after it. A positional field (``{}``, ``{0}``) is refused, since it would print whatever stands at a position, and so is a field that is not one number at the column's label.
    """
    from tvbo.data.dataref import match_output, select_labeled

    def read(name):
        if not name:
            raise ValueError(
                f"table format {fmt!r}: a positional field names no output; a cell reads each number by the name of the output holding it, as in '{{mean:.3f}}'."
            )
        if dim not in ds.dims:
            raise KeyError(
                f"table: the bound container has no dimension {dim!r} for the columns to run along (dims {list(ds.dims)})."
            )
        if str(label) not in [str(v) for v in ds[dim].values]:
            raise KeyError(
                f"table column {label!r} is not a label along {dim!r}, which holds {[str(v) for v in ds[dim].values]}."
            )
        value = select_labeled(ds[match_output(ds.data_vars, name)], {dim: label})
        if value.size != 1:
            raise ValueError(
                f"table format {fmt!r}: output {name!r} holds {value.size} values at {dim}={label!r}, where a cell prints one; reduce it in the analysis."
            )
        return value.values.item()

    return fill_fields(fmt, read)


def fill_fields(text: str, read) -> str:
    """*text* with each format field replaced by ``read(name)`` written to the field's format spec, *name* empty for a positional field (``{}``, ``{0}``).

    The one reading of a format string every printed number takes, so a table cell, a panel annotation, a key entry and a caption sentence cannot parse the same field differently.
    """
    from string import Formatter

    parts = []
    for literal, name, spec, conversion in Formatter().parse(text):
        parts.append(literal)
        if name is None:
            continue
        value = read("" if not name or name.isdigit() else name)
        parts.append(format({"r": repr, "s": str, "a": ascii}[conversion](value) if conversion else value, spec))
    return "".join(parts)


def format_fields(text: str, layer: dict) -> str:
    """*text* with its format fields filled from the resolved *layer*, for a number a figure prints (public API, imported by the emitted script).

    A positional field (``{:.2f}``) prints the layer's one number (:func:`load_scalar`); a field naming a dimension the layer selects on prints the label selected there, text or number (:func:`_selected_label`); any other named field (``{spearman:.2f}``) prints that output of the layer's container, matched as a layer's ``output`` is and read at the layer's selection, so one label can state several numbers of one result.
    """

    def read(name):
        if name in (layer.get("sel") or {}):
            return _selected_label(layer, name)
        return load_scalar({**layer, "output": name} if name else layer)

    return fill_fields(text, read)


class _PrintedLabel(str):
    """A key label or a title whose fields a result fills: the text as written, whose ``repr`` is the call that prints it, so the emitted script gives each mark its own printed label and two marks sharing one template stay two entries."""

    def __new__(cls, text: str, layer: dict):
        label = super().__new__(cls, text)
        label.layer = layer
        return label

    def __repr__(self) -> str:
        return f"_format_fields({str(self)!r}, {self.layer!r})"


def _selected_label(layer: dict, dim: str):
    """The label along *dim* a resolved *layer* selects, as its container holds it: the nearest sampled value under a number, never the number asked for."""
    if not layer.get("output"):
        raise ValueError(
            f"a printed field names {dim!r}, which {layer.get('container')} is selected on, but the reference names no `output` to read the label from."
        )
    da = load_layer(layer)
    if dim not in da.coords or da.coords[dim].size != 1:
        raise ValueError(
            f"output {layer['output']!r} of {layer.get('container')} keeps no single label along {dim!r}, so a printed field cannot name it."
        )
    return da.coords[dim].values.item()


def _refuse_table_extras(panel, key) -> None:
    """Refuse what a ``table`` panel's binding states beyond its one container.

    The rows name the outputs and the columns the labels, so a second layer, a layer's ``output``, ``sel`` or ``transform``, or a mark, encoding or style on it would be accepted and then ignored.
    """
    layers = list(getattr(panel, "layers", None) or [])
    if len(layers) != 1:
        raise ValueError(
            f"panel {key}: a table reads the outputs its rows name from one container, bound by one layer; it has {len(layers)}."
        )
    layer = layers[0]
    stated = [
        k for k in ("mark", "encoding", "style", "transform", "label", "triangle", "frame", "twin") if getattr(layer, k, None)
    ]
    stated += [f"used.{k}" for k in ("output", "sel", "transform") if getattr(layer.used, k, None)]
    if stated:
        raise ValueError(
            f"panel {key}: a table's layer names where its outputs are and nothing else, but states {', '.join(stated)}; the rows' formats name the outputs."
        )


@register_panel("equation")
def equation_panel(fig, ax, ctx):
    """The equations of the experiment a panel's ``equation.used`` names, one per line — the built-in ``kind: equation``.

    The lines are the experiment's equations as a network of its nodes, the coupling substituted for the input it feeds (:func:`_experiment_equations`), each set by matplotlib's mathtext at the figure's body size, as one block centred in the slot with its lines aligned left and left out of the layout (:func:`_out_of_layout`). The container is read when the panel is drawn, as a layer's is, so a kit's script, bound to the container the run will write, typesets the equations once the run has written them, and a result not on disk raises :class:`FileNotFoundError` for a declared ``placeholder`` to catch.
    """
    ax.axis("off")
    lines = [_mathtext(line) for line in _experiment_equations(ctx["opts"]["container"], bool(ctx["opts"].get("reorder")))]
    _out_of_layout(
        ax.text(0.5, 0.5, "\n".join(lines), ha="center", va="center", multialignment="left", transform=ax.transAxes)
    )


_BLOCK = "tvbo-slot-block"
"""The gid of a key or an equation drawn out of the layout (:func:`_out_of_layout`)."""


def _out_of_layout(block):
    """Leave *block*, the key of a legend panel or the equations of an equation panel, out of the layout, so a layout engine sizes its slot from the mosaic alone and a block larger than its slot cannot shrink the axes beside it.

    Such a block may spread into the margins around its slot, where a key taller than the axes beside it belongs. :func:`refuse_colliding_blocks` refuses one that runs into another panel or off the figure, and :func:`saved_kwargs` keeps it in a trimmed file.
    """
    block.set_in_layout(False)
    block.set_gid(_BLOCK)


def _printed_extents(ax, renderer) -> list:
    """What the panel *ax* prints, one box per piece in display units: its axes box and axes when they are drawn, and each artist it lays out. A box per piece, not their union, so a block standing in a gap between two of them, as an equation under a heading its neighbour carries above, is not taken for one inside the panel. Its insets and grid cells are axes of their own (:func:`~tvbo.plot.axis_rule.figure_axes`) and are left out here."""
    from matplotlib.axis import Axis
    from matplotlib.spines import Spine

    drawn = [
        a
        for a in ax.get_children()
        if a.get_visible()
        and a.get_in_layout()
        and a is not ax.patch
        and a not in ax.child_axes
        and not isinstance(a, (Axis, Spine))
    ]
    extents = [a.get_tightbbox(renderer) for a in drawn]
    if ax.axison:
        extents += [ax.bbox, ax.xaxis.get_tightbbox(renderer), ax.yaxis.get_tightbbox(renderer)]
    return [e for e in extents if e is not None and e.width > 0 and e.height > 0]  # an empty title measures as the null box


def _hosts(ax, parents) -> list:
    """*ax* and every axes it is drawn in, an inset or grid cell's *parents* entry naming the axes holding it, the panel of the mosaic last."""
    chain = [ax]
    while chain[-1] in parents:
        chain.append(parents[chain[-1]])
    return chain


def refuse_colliding_blocks(fig) -> None:
    """Refuse a key or an equation, drawn out of the layout (:func:`_out_of_layout`), that runs into another panel or off the figure — public API, called by the emitted plot script once the layout has run.

    What every panel, inset and grid cell prints (:func:`~tvbo.plot.axis_rule.figure_axes`) is read by :func:`_printed_extents`, and another block counts too. A block drawn in an inset or a grid cell stands inside the axes holding it, which do not count against it; a neighbouring cell does. The message names both panels of the mosaic, so the slot can be widened in the mosaic's ratios or the block shortened.
    """
    from tvbo.plot.axis_rule import figure_axes

    blocks = fig.findobj(lambda artist: artist.get_gid() == _BLOCK)
    if not blocks:
        return
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    axes = figure_axes(fig)
    parents = {child: ax for ax in axes for child in ax.child_axes}
    printed = [(ax, ax, extent) for ax in axes if ax.get_visible() for extent in _printed_extents(ax, renderer)]
    printed += [(block, block.axes, block.get_window_extent(renderer)) for block in blocks]
    for block in blocks:
        hosts = _hosts(block.axes, parents)
        extent = block.get_window_extent(renderer).padded(-1.0)  # the pixel a neighbour may share
        what = f"panel {hosts[-1].get_label()}: its {'key runs' if block is block.axes.get_legend() else 'equations run'}"
        if not fig.bbox.padded(1.0).contains(extent.x0, extent.y0) or not fig.bbox.padded(1.0).contains(extent.x1, extent.y1):
            raise ValueError(f"{what} off the figure; widen its slot in the mosaic's ratios or shorten what it prints.")
        for owner, ax, other in printed:
            if owner is not block and owner not in hosts and extent.overlaps(other):
                raise ValueError(
                    f"{what} into panel {_hosts(ax, parents)[-1].get_label()}; widen its slot in the mosaic's ratios or shorten what it prints."
                )


def saved_kwargs(fig, kwargs: dict) -> dict:
    """*kwargs* for ``savefig``, a trimmed save (``bbox_inches="tight"``) given the region that also holds every block drawn out of the layout (:func:`_out_of_layout`), which matplotlib's tight box leaves out — public API, called by the emitted plot script."""
    from matplotlib import rcParams
    from matplotlib.transforms import Bbox

    blocks = fig.findobj(lambda artist: artist.get_gid() == _BLOCK)
    if kwargs.get("bbox_inches") != "tight" or not blocks:
        return kwargs
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    to_inches = fig.dpi_scale_trans.inverted()
    region = Bbox.union([fig.get_tightbbox(renderer), *(b.get_window_extent(renderer).transformed(to_inches) for b in blocks)])
    rest = {k: v for k, v in kwargs.items() if k != "pad_inches"}
    return {**rest, "bbox_inches": region.padded(kwargs.get("pad_inches", rcParams["savefig.pad_inches"]))}


@functools.cache
def _experiment_equations(container: str, reorder: bool = False) -> tuple[str, ...]:
    """The equations of the experiment whose result is *container* as a network of its nodes, as LaTeX, one line per state variable with each coupling substituted for the input it feeds, as written unless *reorder* (:func:`~tvbo.utils.report.network_equations_latex`).

    The experiment is rebuilt from the recipe its run froze beside the container (:func:`~tvbo.data.dataref.result_record`), from its dynamics, its network's couplings and the parameters its nodes set, which are all the equations read, so the network's own data need not be on disk. Read once per container, so a movie typesets them once.

    Raises:
        FileNotFoundError: The container is not on disk (:func:`_on_disk`).
        ValueError: The container has no recipe or its recipe records no dynamics, as an analysis result's does (:func:`~tvbo.data.dataref.run_dynamics`).
    """
    from tvbo import SimulationExperiment
    from tvbo.data.dataref import result_record, run_dynamics
    from tvbo.utils import report

    recipe = {"dynamics": run_dynamics(str(_on_disk(container)))}
    network = result_record(container).get("network") or {}
    if network.get("coupling"):
        nodes = [{"id": n["id"], "parameters": n["parameters"]} for n in network.get("nodes") or [] if n.get("parameters")]
        recipe["network"] = {"coupling": network["coupling"], **({"nodes": nodes} if nodes else {})}
    return tuple(report.network_equations_latex(SimulationExperiment.from_dict(recipe), reorder))


@functools.cache
def _mathtext(latex: str) -> str:
    r"""*latex*, a display equation of the report, as matplotlib text in math mode, refused with mathtext's own parse error when mathtext cannot set it.

    Mathtext sets an equation in text style, which shrinks a fraction's numerator and denominator, where the report's display sets a fraction standing in the equation itself at full size. A fraction outside every brace group is therefore written ``\dfrac``, so it reads as the report's does, and one inside a group (an exponent, a subscript, another fraction, a function's argument) keeps mathtext's smaller size. The check runs here rather than at the draw, because the draw happens when the figure is saved, outside the panel a ``placeholder`` guards, and fails there for the whole figure. The report typesets an equation written in branches as ``cases``, which mathtext has no command for.
    """
    from matplotlib.mathtext import MathTextParser

    depth, pieces = 0, []
    for piece in re.split(r"(\\frac\b|(?<!\\)[{}])", latex):
        depth += {"{": 1, "}": -1}.get(piece, 0)
        pieces.append(r"\dfrac" if piece == r"\frac" and depth == 0 else piece)
    text = f"${''.join(pieces)}$"
    try:
        MathTextParser("path").parse(text)
    except ValueError as err:
        raise ValueError(f"equation panel: matplotlib's mathtext cannot set {text}: {str(err).splitlines()[-1]}") from None
    return text


def box_mark(ax, ds, da, layer: dict) -> None:
    """Draw a resolved ``box`` layer on *ax* — public API, imported by the emitted plot script.

    One box per category along the dimension the layer's ``x`` names, each at its category's label, over the finite values along every other dimension, by matplotlib's own quartile and 1.5 interquartile-range whisker rule. A ``color`` channel naming that dimension fills each box in its entry's colour (:func:`fan_entries`), and a colour that varies along another dimension is refused, since a box summarises its category; a layer ``color`` fills every box alike. Box, whiskers, caps, median and outliers are drawn in the theme's ink at the layer's ``linewidth`` option, or else at the theme's line width.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from tvbo.data.dataref import resolve_dim

    dim = resolve_dim(da, str(layer["x"]))
    if dim not in da.dims:
        raise ValueError(
            f"box layer {layer['output']!r}: x {layer['x']!r} names no dimension of its array (dims {list(da.dims)})."
        )
    labels = [str(v) for v in (da.coords[dim].values if dim in da.coords else range(da.sizes[dim]))]
    groups = [np.asarray(da.isel({dim: i}).values, dtype=float).ravel() for i in range(len(labels))]
    kw = dict(layer["style"])
    fill, alpha, label = kw.pop("color", None), kw.pop("alpha", None), kw.pop("label", None)
    fills = [fill] * len(labels)
    if layer["color"]:
        along, _labels, fills = fan_entries(ds, da, layer["color"], layer["cmap"], bool(layer.get("cmap_declared")))
        if along != dim:
            raise ValueError(
                f"box layer {layer['output']!r}: colour {layer['color']!r} varies along {along!r}, and a box summarises one category of {dim!r}; colour by {dim!r}."
            )
    ink, width = plt.rcParams["axes.edgecolor"], kw.pop("linewidth", plt.rcParams["lines.linewidth"])
    line = {"color": ink, "linewidth": width}
    drawn = ax.boxplot(
        [g[np.isfinite(g)] for g in groups],
        positions=np.arange(len(labels)),
        tick_labels=labels,
        patch_artist=True,
        boxprops={"edgecolor": ink, "linewidth": width},
        whiskerprops=line,
        capprops=line,
        medianprops=line,
        flierprops={"markeredgecolor": ink, "markeredgewidth": width},
        **({"label": label} if label else {}),
        **kw,
    )
    for patch, colour in zip(drawn["boxes"], fills, strict=True):
        patch.set_facecolor("none" if colour is None else colour)
        if alpha is not None:
            patch.set_alpha(alpha)


def network_layer(path: str, output: str, source_dir: str):
    """The layer *output* of the network whose sidecar is *path*, as the network delivers it — public API, imported by the emitted plot script.

    What a figure layer reads when its ``used:`` names a network (:func:`tvbo.data.dataref.names_a_network`): an edge layer with the network's own sources read and its transforms applied, or a per-node quantity, labelled by node, through :func:`tvbo.data.cohort.read_network`, the reader a study analysis uses. *source_dir* is the study root the network's own references resolve against. The layer's selection is applied afterwards, as on any other layer.
    """
    from tvbo.data.cohort import read_network

    return read_network(SimpleNamespace(output=output, sel=None), Path(path), source_dir=source_dir)


def heatmap_orientation(da, C, x, y, nx, ny):
    """A heatmap's array as ``(y, x)``, the order ``pcolormesh`` reads, any further axes (an animation's frames) kept in front (public API).

    Decided by DIM NAME whenever the encoding names dims of the array. A SQUARE grid makes the two orientations indistinguishable by shape, so a shape test transposes half of them at random — silently swapping which axis the field varies along, which is a wrong figure rather than an ugly one. Falls back to the shape test only when the encoded channels are not dims of the array (a matrix addressed by index), where names cannot decide it.

    Shared with the emitted plot.py, which imports it: the orientation is a keying decision, so it lives beside the other reference resolvers rather than being inlined per script.

    Args:
        da: The layer's DataArray, consulted for its dim ORDER only.
        C: Its values.
        x: Name encoded on the x channel.
        y: Name encoded on the y channel.
        nx: Length of the x coordinate, for the fallback.
        ny: Length of the y coordinate, for the fallback.
    """
    import numpy as np

    dims = [str(d) for d in getattr(da, "dims", ())]
    if str(x) in dims and str(y) in dims:
        return np.moveaxis(C, [dims.index(str(y)), dims.index(str(x))], [-2, -1])
    return np.swapaxes(C, -1, -2) if C.shape[-2:] == (nx, ny) else C


def triangle(C, which, gap=0):
    """One triangle of a square matrix, the other half NaN, so two layers compose one image — public API, imported by the emitted plot script.

    The halves are named as drawn: with the matrix convention (row 0 at top, ``invert_y``) ``upper`` is the top-right triangle. ``gap`` widens the matrix by that many cells and slides the two halves apart along the diagonal, leaving a blank band between them — without it the two quantities touch and read as one field.
    """
    import numpy as np

    keep = _triangle_cells(C.shape, which)
    n, g = C.shape[0], int(gap)
    out = np.full((n + g, n + g), np.nan)
    if which == "upper":
        out[:n, g:] = np.where(keep, C, np.nan)  # slid right, above the band
    else:
        out[g:, :n] = np.where(keep, C, np.nan)  # slid down, below the band
    return out


@functools.cache
def _image_style_keys() -> frozenset:
    """The style keys the image of a ``shading: averaged`` layer takes: the properties an image sets, the ends of its scale and the keys the plot script's ``_mesh_style`` reads, none of those :func:`averaged_image` fixes itself."""
    from matplotlib.artist import ArtistInspector
    from matplotlib.image import AxesImage

    taken = set(ArtistInspector(AxesImage).get_setters()) | set(_SHARED_SCALE)
    return frozenset(taken - {"extent", "interpolation", "interpolation_stage"})


def averaged_image(ax, x, y, values, **style):
    """Draw *values* on *ax* as the image a ``shading: averaged`` heatmap layer is, returning it — public API, called by the emitted plot script.

    Each printed pixel takes a weighted mean of the values of the cells around it and is coloured after, as matplotlib 3.4's ``imshow`` drew every image (``interpolation_stage="data"``), so a matrix with more cells than the print has pixels shows the structure of its cells. The cells stand where ``pcolormesh`` puts them, centred on *x* and *y*, on axes that run as its do, and a coordinate of labels places them in its order through the axis's units as the mesh's does; the axes keep spanning every layer of the panel, and *style* is the mesh's. A cell without a value blanks every pixel whose mean reaches it. Refused when either coordinate is spaced unevenly, which an image cannot draw.
    """
    import numpy as _np

    values = _np.asanyarray(values)
    edges = []
    for dim, name, centres in ((1, "x", x), (0, "y", y)):
        axis = getattr(ax, f"{name}axis")
        axis.update_units(centres)
        centres = _np.asarray(axis.convert_units(centres), dtype=float)
        step = _np.diff(centres)
        if step.size and not _np.allclose(step, step[0]):
            raise ValueError(
                f"`shading: averaged` draws the matrix as an image of evenly spaced cells, and the layer's {name} coordinate is spaced unevenly."
            )
        if step.size and step[0] < 0:
            centres, values = centres[::-1], _np.flip(values, axis=dim)
        half = step[0] / 2 if step.size else 0.5
        edges.append((centres[0] - abs(half), centres[-1] + abs(half)))
    image = ax.imshow(
        values,
        origin="lower",
        extent=(*edges[0], *edges[1]),
        aspect="auto",
        interpolation="auto",
        interpolation_stage="data",
        **style,
    )
    ax.autoscale_view()
    return image


def spanned_values(values, color_range):
    """The values of a heatmap's matrix, oriented as the mesh draws it, that its colour scale spans under *color_range*, flat: those off every frame's diagonal under ``off_diagonal`` (:func:`_off_diagonal`), those that are not zero under ``nonzero``, every one under ``whole`` or unset — public API, imported by the emitted plot script, and the rule a ``share_color`` group reads its members by (:func:`_painted_on_disk`)."""
    import numpy as _np

    if color_range == "off_diagonal":
        return _off_diagonal(values)
    if color_range == "nonzero":
        return values[values != 0]
    return _np.ravel(values)


def _off_diagonal(values):
    """The values of a square matrix off its diagonal, flat, from every matrix of a stack — what a ``color_range: off_diagonal`` heatmap's colour scale spans (:func:`spanned_values`).

    The diagonal of a connectivity or FC matrix holds each node's value with itself, a 1 or a 0 the analysis set rather than measured, and would otherwise set one end of the scale. Refused on an array whose last two axes are not square, which has no diagonal, and on a matrix of one node, which has nothing off it.
    """
    import numpy as np

    values = np.asarray(values, dtype=float)
    if values.ndim < 2 or values.shape[-1] != values.shape[-2] or values.shape[-1] < 2:
        raise ValueError(
            f"`color_range: off_diagonal` scales a square matrix of two nodes or more over its values off the diagonal, and this layer paints an array of shape {values.shape}."
        )
    return values[..., ~np.eye(values.shape[-1], dtype=bool)].ravel()


def _triangle_cells(shape, which):
    """The cells of a square matrix of *shape* that :func:`triangle` keeps for *which*, the diagonal excluded."""
    import numpy as np

    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError(f"triangle needs a square matrix, got shape {tuple(shape)}")
    ones = np.ones(shape, dtype=bool)
    return np.triu(ones, 1) if which == "upper" else np.tril(ones, -1)


def registered(registry, name, kind):
    """Look a spec-declared name up in a registry, or raise an actionable error (public API).

    Shared by the adapter and the emitted plot.py, which imports it, so both report a miss the same way. The registries are empty until a figure's code_modules are imported and their register_* decorators run, so a miss almost always means code_modules is missing the module, or importing it failed.
    """
    try:
        return registry[name]
    except KeyError:
        known = ", ".join(sorted(registry)) or "none — no code_modules registered anything"
        raise KeyError(
            f"{kind} {name!r} is not registered (registered: {known}). Declare the module "
            f"that defines it in the figure's code_modules; it must be importable from here."
        ) from None


def resolve_path(p, base_dir):
    """Resolve a spec-relative file reference against *base_dir* (the study dir) — public API.

    A file a figure points at (an ``image`` panel's path, a study .mplstyle) is written relative to the spec that declares it, so the spec stays portable; the emitted plot.py runs from an arbitrary cwd and needs an absolute one. An absolute path is passed through untouched. Returns *p* unchanged when it is empty.

    A ``custom`` panel resolving its own study-relative input (``ctx["opts"]`` naming a tvbo Network yaml, say) should call this with ``ctx["base_dir"]`` so it follows the same rule as the rest of the spec rather than re-implementing the join.
    """
    if not p:
        return p
    p = str(p)
    return p if Path(p).is_absolute() else str((Path(base_dir) / p).resolve())


_SHIPPED_PALETTE = "tvbo-palette"
"""A style layer spelling ``theme: {iri: tvbo:themes/default}``, kept because it reads well in a list of layers."""

_SHIPPED_THEME = "tvbo:themes/default"

COLOR_OPTS = frozenset(
    {
        "color",
        "missing_color",
        "axhline_color",
        "axvline_color",
        "axline_color",
        "region_color",
        "edge_color",
        "edgecolor",
        "node_edgecolor",
        "facecolor",
        "coupling_color",
        "outline_color",
        "under_color",
    }
)
"""Every option whose value is a colour, and so the only ones a palette role is resolved in.

An allowlist rather than a name match, because a match on ``color`` would also catch ``colorbar_label`` (display text), ``colorbar_ticks`` and six more ``colorbar_*`` options that are not colours — a project key could then silently replace a caption with a hex. ``edgecolors`` is deliberately absent: a scatter takes a sequence there, which no role can name.
"""


def resolve_color(value):
    """A declared colour as a drawn one — public API, and the only place the translation happens.

    A palette role (``highlight``) or hue (``palette.2``) resolves against the palette in force; a hex, a backend colour name, a sequence or ``None`` passes through untouched, so a spec written before the palette existed draws exactly as it did. A ``custom`` panel colouring by role should call this rather than reading the palette itself, so one rule covers the grammar and the escape hatch alike.
    """
    from tvbo.plot import palette

    return palette.as_color(value)


def _rgba(value):
    """A declared colour, palette roles included, as the RGBA row a mesh's face colours are written with."""
    import numpy as _np
    from matplotlib.colors import to_rgba

    return _np.asarray(to_rgba(resolve_color(value)))


def resolve_colormap(value, default: str = "sequential"):
    """A declared colormap as a resolvable name — public API, and the only place the translation happens.

    A key the project's theme declares (``diverging``, or its own ``meg``) becomes whatever that key holds; anything else is left for the backend's own registry, so ``cividis`` and ``parula`` are untouched. ``None`` takes *default*, which is how a mark that names no scale lands on the project's rather than on matplotlib's.
    """
    from tvbo.plot import palette

    return palette.as_colormap(value, default)


def fan_colors(n: int) -> list:
    """Colours for a categorical line fan — public API, imported by the emitted plot script.

    A fan over a categorical dim asserts unrelated entries, and the palette's own doctrine (see ``palette.ramp``) gives unrelated entries hues rather than samples of an ordered ramp. Beyond the distinct hues a cycle would hand two categories one colour, so a larger fan falls back to even samples of the sequential scale, which stay pairwise distinct.
    """
    from tvbo.plot import palette

    hues = palette.palette()
    if n <= len(hues):
        return list(hues[:n])
    return palette.ramp(n, lo=0.0, hi=1.0)


def color_dim(ds, da, name):
    """The dimension a colour encoding iterates, the labels for its entries, and the quantity to shade them by — public API, imported by the emitted plot script.

    ``color`` may name a dimension (labels are its coordinate values, or indices when it has none), a NON-dimension coordinate defined along one — which is how a panel draws one line per region and still labels them by name rather than by atlas number — or a per-entry QUANTITY stored beside the plotted array. Only the last carries a value per line, so only it returns one; the other two shade by position along the map, which orders the lines but says nothing about them.
    """
    import numpy as _np

    from tvbo.data.dataref import match_output

    if name in da.dims:
        vals = da.coords[name].values if name in da.coords else _np.arange(da.sizes[name])
        return name, [str(v) for v in vals], None
    if name in da.coords:
        coord = da.coords[name]
        return str(coord.dims[0]), [str(v) for v in _np.asarray(coord.values)], None
    try:  # a sibling variable measured once per entry
        sib = ds[match_output(ds.data_vars, name)]
    except KeyError:
        raise KeyError(
            f"colour encoding {name!r} is neither a dim, a coord, nor a variable of this container (dims {tuple(da.dims)}, coords {tuple(da.coords)})."
        ) from None
    dims = [str(d) for d in sib.dims if d in [str(x) for x in da.dims]]
    if len(dims) > 1:  # a length-1 axis cannot be the fan axis, so a singleton `variable` axis still shades per node
        dims = [d for d in dims if sib.sizes[d] > 1] or dims
    if len(dims) != 1:
        raise KeyError(
            f"colour encoding {name!r} must be measured along exactly one axis of the plotted array to give each line a value; it has dims {tuple(sib.dims)}."
        )
    dim = dims[0]
    labels = (
        [str(v) for v in _np.asarray(da.coords[dim].values)] if dim in da.coords else [str(i) for i in range(da.sizes[dim])]
    )
    return dim, labels, _np.asarray(sib.values, dtype=float).squeeze()


def fan_entries(ds, da, name, cmap, declared):
    """The axis a colour fan iterates, a label per entry and a colour per entry (see `color_dim`) — public API, imported by the emitted plot script.

    A categorical fan takes the palette's hues (`fan_colors`) unless the layer declared its own scale; a NUMERIC fan (a quantity stored per entry) is ordered, which is exactly what the ramp is for. One rule, so a line fan, the dots that ride on it and the masses of a spring panel cannot be coloured apart.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import numpy as _np

    dim, labels, values = color_dim(ds, da, name)
    ramp = plt.get_cmap(scale_colormap(cmap))
    if values is not None:
        norm = mcolors.Normalize(vmin=float(_np.nanmin(values)), vmax=float(_np.nanmax(values)))
        return dim, labels, [ramp(norm(v)) for v in _np.atleast_1d(values)]
    if declared:
        return dim, labels, [ramp(i / max(len(labels) - 1, 1)) for i in range(len(labels))]
    return dim, labels, list(fan_colors(len(labels)))


def _resolve_colors(kw: dict) -> dict:
    """*kw* with every colour-bearing option resolved against the palette."""
    return {k: (resolve_color(v) if k in COLOR_OPTS else v) for k, v in kw.items()}


_HOUSE_RULE = "tvbo:themes/bsplot"
"""The curated axis rule a figure that asks for one with ``auto_format: true`` is drawn by."""

_FIGURE_LOOK = (
    "font_size",
    "dpi",
    "trim_margins",
    "pad",
    "format",
    "spines",
    "spine_offset",
    "layout_engine",
    "margins",
    "wspace",
    "hspace",
    "panel_pad",
    "panel_numbers",
    "panel_number_format",
    "panel_number_loc",
    "panel_number_offset",
    "style",
)
"""The look slots a Figure carries directly. Each is the same word on the Theme, where it is the study's default and the figure's own value is the override."""

_KEYED_LOOK = ("colormaps", "opts")
"""The look slots written as ``{key: value}``: a theme adds one key without restating the others."""


def adopt_theme(figure, theme):
    """Hand *figure* the theme of the study it belongs to, and return it.

    A study states its look once (``SimulationStudy.theme``) and its figures are separate records, so the one rule has to travel with each of them to wherever it is rendered or captioned. Loading a study does this for every figure in its ``figures`` list; a caller that builds a Figure by hand and wants a study's look calls it directly.
    """
    object.__setattr__(figure, "_study_theme", theme)
    return figure


def _stated(theme) -> dict:
    """What a Theme states, as plain Python: a slot left unset is absent, so it never hides the layer beneath it.

    An unset multivalued slot arrives empty rather than None and is dropped with the rest. The keyed ``colormaps`` and ``opts`` are flattened to ``{key: value}`` whichever way they were written, as records or as a plain mapping in a curated file.
    """
    from tvbo.plot.palette import keyed_values

    if theme is None:
        return {}
    out = {k: v for k, v in (_plain(theme) or {}).items() if v not in (None, [], {})}
    for keyed in _KEYED_LOOK:
        if keyed in out:
            out[keyed] = keyed_values(out[keyed])
    return out


@functools.cache
def _curated_theme(iri: str) -> dict:
    """The statements of the curated theme *iri* names."""
    from tvbo.data.registry import resolve_iri
    from tvbo.utils.yaml_loader import load_as_dict, strip_envelope

    curated = strip_envelope(load_as_dict(str(resolve_iri(str(iri)))))
    curated.pop("iri", None)
    return _stated(curated)


def _layer(under: dict, over: dict) -> dict:
    """*over* laid on *under*: a stated slot replaces the one beneath it. The colormap roles and the raw backend settings merge key by key instead, so a theme adds one of either without restating the rest."""
    merged = {**under, **over}
    for keyed in _KEYED_LOOK:
        if under.get(keyed) or over.get(keyed):
            merged[keyed] = {**(under.get(keyed) or {}), **(over.get(keyed) or {})}
    return merged


def theme_spec(figure, base_dir=None) -> dict:
    """The look a figure is drawn in: every layer that states one, weakest first.

    TVB-O's shipped theme is the base. Over it comes the curated house axis rule when the figure asks for a rule with ``auto_format: true``, then the theme of the figure's study, then the figure's own theme, then the look slots the figure carries directly. Each theme brings the curated one it names by ``iri`` in underneath its own statements. ``auto_format: false`` then switches the axis rule off for this figure, whoever stated it.

    Returns the whole look as one plain dict, colours, geometry and axis rule together, because all of it travels to the same emitted script: the colours become the palette it puts in force, the geometry the rcParams applied after every style layer, the rule the pass run over the drawn axes. A figure that declares nothing, and one that declares a single tick length, get the same look everywhere they did not speak.
    """
    from tvbo.plot import axis_rule, palette

    look = {**palette.DEFAULT, **palette.DEFAULT_GEOMETRY}
    auto = getattr(figure, "auto_format", None)
    if auto is True:
        look = _layer(look, {slot: value for slot, value in _curated_theme(_HOUSE_RULE).items() if slot in axis_rule.SLOTS})
    for stated in (_stated(getattr(figure, "_study_theme", None)), _stated(getattr(figure, "theme", None))):
        iri = stated.pop("iri", None)
        if iri:
            look = _layer(look, _curated_theme(str(iri)))
        look = _layer(look, stated)
    look = _layer(look, _stated({slot: getattr(figure, slot, None) for slot in _FIGURE_LOOK}))
    if auto is False:
        for slot in axis_rule.SLOTS:
            look.pop(slot, None)
    return look


_THEME_RCPARAMS = {
    "tick_length": ("xtick.major.size", "ytick.major.size"),
    "tick_width": ("xtick.major.width", "ytick.major.width"),
    "tick_direction": ("xtick.direction", "ytick.direction"),
    "tick_pad": ("xtick.major.pad", "ytick.major.pad"),
    "minor_ticks": ("xtick.minor.visible", "ytick.minor.visible"),
    "minor_tick_length": ("xtick.minor.size", "ytick.minor.size"),
    "minor_tick_width": ("xtick.minor.width", "ytick.minor.width"),
    "axis_width": ("axes.linewidth",),
    "label_pad": ("axes.labelpad",),
    "title_pad": ("axes.titlepad",),
    "line_width": ("lines.linewidth",),
    "marker_size": ("lines.markersize",),
    "legend_frame": ("legend.frameon",),
    "legend_handle_length": ("legend.handlelength",),
    "legend_pad": ("legend.borderaxespad",),
    "grid_lines": ("axes.grid",),
    "grid_width": ("grid.linewidth",),
    "grid_style": ("grid.linestyle",),
    "grid_below": ("axes.axisbelow",),
    "font_weight": ("font.weight",),
    "label_weight": ("axes.labelweight",),
    "title_weight": ("axes.titleweight",),
    "title_loc": ("axes.titlelocation",),
    "math_font": ("mathtext.fontset",),
    "unicode_minus": ("axes.unicode_minus",),
    "exponent_as_power": ("axes.formatter.use_mathtext",),
    "axis_margin": ("axes.xmargin", "axes.ymargin"),
    "mirror_ticks": ("xtick.top", "ytick.right"),
    "marker_edge_width": ("lines.markeredgewidth",),
    "bar_edge_width": ("patch.linewidth",),
    "line_cap": ("lines.solid_capstyle", "lines.dash_capstyle"),
    "dash_cap": ("lines.dash_capstyle",),  # after `line_cap`, whose value it replaces for broken lines
    "errorbar_cap_size": ("errorbar.capsize",),
    "legend_loc": ("legend.loc",),
    "legend_label_spacing": ("legend.labelspacing",),
    "legend_handle_text_pad": ("legend.handletextpad",),
    "legend_marker_scale": ("legend.markerscale",),
    "transparent": ("savefig.transparent",),
    "wspace": ("figure.subplot.wspace",),
    "hspace": ("figure.subplot.hspace",),
}
"""Which rcParams each Theme slot fixes, value unchanged. The one place the spec's vocabulary meets matplotlib's, so a second backend replaces this table rather than the schema."""

_THEME_COLOUR_RCPARAMS = {
    "marker_edge_color": ("lines.markeredgecolor", "scatter.edgecolors"),
}
"""Which rcParams each colour-valued Theme slot fixes, its palette role or hue resolved to the colour it names."""

_THEME_RCPARAM_VALUES = {
    "tick_format": {
        "sci": {"axes.formatter.limits": [-2, 3], "axes.formatter.use_mathtext": True},
        "plain": {"axes.formatter.limits": [-99, 99], "axes.formatter.useoffset": False},
        "shortest": {},
        "repr": {},
    },
    "spines": {
        "box": {f"axes.spines.{side}": True for side in ("top", "right", "left", "bottom")},
        "open": {"axes.spines.top": False, "axes.spines.right": False},
    },
    "editable_text": {
        True: {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"},
        False: {"pdf.fonttype": 3, "ps.fonttype": 3, "svg.fonttype": "path"},
    },
    "text_hinting": {True: {"text.hinting": "force_autohint"}, False: {"text.hinting": "none"}},
}
"""The Theme slots whose value selects a set of rcParams rather than being one."""

_TYPE_SCALES = {
    "label_scale": ("axes.labelsize",),
    "tick_label_scale": ("xtick.labelsize", "ytick.labelsize"),
    "title_scale": ("axes.titlesize",),
    "legend_scale": ("legend.fontsize",),
}
"""Which rcParams each type-scale slot sizes, as a multiple of the body size."""

_BODY_SIZED = ("font.size", "figure.titlesize")
"""The rcParams a declared body size fixes at that size itself."""

_SCRIPT_LOOK = ("colorbar_outline", "panel_number_weight", "panel_number_case", "panel_number_scale", "unit_format")
"""The Theme slots the emitted script or the caption applies itself, so they are neither an rcParam nor part of the axis rule."""

THEME_CONSUMERS = frozenset(
    {
        *_THEME_RCPARAMS,
        *_THEME_COLOUR_RCPARAMS,
        *_THEME_RCPARAM_VALUES,
        *_TYPE_SCALES,
        *_FIGURE_LOOK,
        *_SCRIPT_LOOK,
        "font_family",
        "mono_font",
        "opts",
    }
)
"""Every geometry slot of a Theme the adapter reads outside the axis rule. With the rule's own slots it covers the whole Theme, which a test pins, so a slot added to the schema cannot be accepted and then ignored."""

_GENERIC_FONT_FAMILIES = ("sans-serif", "serif", "monospace", "cursive", "fantasy")

_FREE_FONTS = {"Arial": "Liberation Sans", "Helvetica": "TeX Gyre Heros"}
"""The free font of the same letter widths for each proprietary one, which a machine without the original, such as tvbo's image, draws in its place, so text stays as wide."""

_FREE_TRUETYPE_FONTS = {**_FREE_FONTS, "Helvetica": "Liberation Sans"}
"""The free fonts of a figure with `editable_text`, which embeds its fonts as TrueType: TeX Gyre Heros holds PostScript outlines, and an EPS that embeds those as TrueType cannot be opened. Liberation Sans has Helvetica's letter widths too."""


def theme_rcparams(theme: dict) -> dict:
    """The Theme's geometry as rcParams, applied after every style layer so a declared look always wins.

    Only what the theme states: a slot left unset is not a value, so the layer underneath keeps it.
    """
    out: dict = {}
    for slot, choices in _THEME_RCPARAM_VALUES.items():
        value = theme.get(slot)
        if value is None:
            continue
        if value not in choices:
            raise ValueError(f"theme {slot}: {value!r} is not one of {', '.join(map(str, choices))}")
        out.update(choices[value])
    for slot, params in _THEME_RCPARAMS.items():
        value = theme.get(slot)
        if value is None:
            continue
        out.update(dict.fromkeys(params, value))
    for slot, params in _THEME_COLOUR_RCPARAMS.items():
        if theme.get(slot) is not None:
            out.update(dict.fromkeys(params, resolve_color(theme[slot])))
    for side, free in (theme.get("margins") or {}).items():
        if free is not None:
            out[f"figure.subplot.{side}"] = free if side in ("left", "bottom") else 1 - free
    if theme.get("panel_pad"):
        width, height = theme["panel_pad"]
        out.update({"figure.constrained_layout.w_pad": width, "figure.constrained_layout.h_pad": height})
    stated = [str(f) for f in (theme.get("font_family") or [])]
    free_fonts = _FREE_TRUETYPE_FONTS if theme.get("editable_text") else _FREE_FONTS
    faces = list(dict.fromkeys(name for f in stated for name in (f, free_fonts.get(f)) if name))
    if faces:
        if faces[0] in _GENERIC_FONT_FAMILIES:
            out["font.family"] = faces[0]
            if len(faces) > 1:
                out[f"font.{faces[0]}"] = faces[1:]
        else:
            out["font.family"] = "sans-serif"
            out["font.sans-serif"] = faces
    mono = [str(f) for f in (theme.get("mono_font") or [])]
    if mono:
        out["font.monospace"] = mono
    out.update(theme.get("opts") or {})  # the raw backend settings a theme states beat every slot it also states
    return out


def type_scales(theme: dict) -> dict:
    """``{rcParam: multiple of the body size}`` for the type sizes a theme fixes.

    With a body size declared every text size in the figure follows from it, each at its own scale and at the body size where none is stated, so no style sheet's size survives beside a declared one. Without one only the stated scales apply, to whatever body size the style sheets leave in force when the script runs.
    """
    stated = {
        param: float(theme[slot]) for slot, params in _TYPE_SCALES.items() if theme.get(slot) is not None for param in params
    }
    if theme.get("font_size"):
        every = [param for params in _TYPE_SCALES.values() for param in params]
        return {**dict.fromkeys((*_BODY_SIZED, *every), 1.0), **stated}
    if theme.get("panel_number_scale") is not None:
        stated["figure.titlesize"] = float(theme["panel_number_scale"])  # the size an unsized panel letter takes
    return stated


def letter_case(ident, case):
    """A panel letter in the case the theme draws letters in, or as typed where it states none."""
    if ident is None or case is None:
        return ident
    return str(ident).upper() if str(case) == "upper" else str(ident).lower()


def _style_entries(figure, base_dir, styles=None, themed=False) -> list:
    """Classify each style layer as a registered bsplot style or a path to an .mplstyle.

    The layers are *styles* where the caller has resolved them against the study's theme, and the figure's own ``style`` otherwise. With none declared, a *themed* figure has no layer at all, its theme being the whole look, and one without a theme takes bsplot's ``tvbo`` style.

    These are the looks TVB-O does not own: bsplot's registered styles, a journal's sheet, the rcParams of a paper being reproduced. Colour is not among them — a figure's colours come from its ``theme``, which is applied after every layer here, so a sheet cannot quietly reintroduce a cycle the project has replaced. ``tvbo-palette`` is read as the theme rather than as a layer, and is dropped here. Only the path form is resolved against base_dir; a registered name is not a filesystem reference.
    """
    styles = [s for s in (styles or getattr(figure, "style", None) or []) if str(s) != _SHIPPED_PALETTE]
    out = []
    for s in styles or ([] if themed else ["tvbo"]):
        s = str(s)
        if s.endswith((".yaml", ".yml")):
            raise ValueError(
                f"figure style {s!r}: a palette is no longer a style layer. Declare it as the figure's theme instead "
                f"— `theme: {{iri: {_SHIPPED_THEME}}}` for TVB-O's own, or `theme: !include {s}` for this file."
            )
        kind = "mplstyle" if (s.endswith(".mplstyle") or "/" in s or "\\" in s) else "named"
        out.append({"kind": kind, "path": kind == "mplstyle", "value": resolve_path(s, base_dir) if kind == "mplstyle" else s})
    return out


def _plain(value):
    """*value* as plain Python: an enum member as its text, a record as the mapping of its public attributes.

    The emitted script embeds opts by ``repr``, so anything that is not already a builtin becomes a NameError at render time rather than a value. One conversion at the boundary, so no consumer has to unwrap the datamodel's representation itself.
    """
    if isinstance(value, (str, bytes)) or value is None:
        return value
    if isinstance(value, Enum):
        return _enum_value(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "__dict__") and not isinstance(value, (int, float, bool)):
        return {k: _plain(v) for k, v in vars(value).items() if not k.startswith("_")}
    return value


def _arg_dict(coll) -> dict:
    """Resolve an Argument collection (dict or list-of-Argument) into ``{name: value}``."""
    if not coll:
        return {}
    items = coll.items() if isinstance(coll, dict) else [(a.name, a) for a in coll]
    return {key: _plain(getattr(arg, "value", arg)) for key, arg in items}


def _style_kwargs(style) -> dict:
    """Resolve a layer/panel Style into matplotlib kwargs, colours included."""
    if style is None:
        return {}
    kw: dict = {}
    if getattr(style, "color", None):
        kw["color"] = style.color
    if getattr(style, "opacity", None) is not None:
        kw["alpha"] = style.opacity
    kw.update(_arg_dict(getattr(style, "opts", None)))
    return _resolve_colors(kw)


def _heatmap_kwargs(style) -> dict:
    """Resolve a Style into pcolormesh kwargs: the colormap, opacity and raw opts.

    A field's colour scale is part of what it shows (a diverging map centred on zero for a correlation matrix), so ``Style.colormap`` and explicit ``vmin``/``vmax`` opts route here. ``Style.color`` — a line colour — is not a mesh property and is dropped.

    ``center`` pins the map's neutral colour to a value and truncates the map to the half-range the data reaches, keeping the limits the data's own: a unit of change is the same colour distance either side of the centre, and the bar shows no colour the field never takes.
    """
    if style is None:
        return {}
    kw: dict = {}
    if getattr(style, "colormap", None):
        kw["cmap"] = style.colormap
    if getattr(style, "opacity", None) is not None:
        kw["alpha"] = style.opacity
    kw.update(_arg_dict(getattr(style, "opts", None)))
    if kw.get("cmap") is not None:
        kw["cmap"] = resolve_colormap(kw["cmap"])
    return _resolve_colors(kw)


_AXIS_SLOTS = (
    "xlabel",
    "ylabel",
    "zlabel",
    "title",
    "xlabel_pad",
    "ylabel_pad",
    "zlabel_pad",
    "xlabel_side",
    "ylabel_side",
    "xlim",
    "ylim",
    "zlim",
    "xscale",
    "yscale",
    "aspect",
    "box_aspect",
    "invert_x",
    "invert_y",
    "invert_z",
    "frame",
    "hide_yaxis",
)
"""What a panel's axes say, how far they run and what shape they are drawn in — declared outright, beside the tick family. Each is named as the renderer's own directive, so the slot and the thing it sets are one word."""

_AXIS_ENUMS = frozenset({"xlabel_side", "ylabel_side", "xscale", "yscale"})
_AXIS_LIMITS = frozenset({"xlim", "ylim", "zlim"})
_TICK_SLOTS = (
    "tick_size",
    "xtick_size",
    "ytick_size",
    "tick_length",
    "tick_prune",
    "nbins",
    "xticks",
    "yticks",
    "xticklabels",
    "yticklabels",
    "hide_xticklabels",
    "hide_yticklabels",
    "xtick_rotation",
    "ytick_rotation",
    "xtick_format",
    "ytick_format",
    "xtick_side",
    "ytick_side",
)
"""The tick directives a panel declares outright. Named exactly as the theme's own, so a figure-wide default and a panel's override are the same word."""

_TICK_ENUMS = frozenset({"tick_prune", "xtick_format", "ytick_format", "xtick_side", "ytick_side"})

_PANEL_SLOTS = ("fill_cell", "triangle_gap")
"""Directives belonging to no family: one panel's answer to a layout question, declared on the panel itself."""

_FLAT_SLOTS = (*_TICK_SLOTS, *_AXIS_SLOTS, *_PANEL_SLOTS)
"""Every directive a panel declares as a plain value rather than inside an object. One loop resolves them all; the two sets below say which need converting on the way."""

_SLOT_ENUMS = _AXIS_ENUMS | _TICK_ENUMS
_SLOT_FLOATS = _AXIS_LIMITS | {"xticks", "yticks"}
_SLOT_TEXTS = frozenset({"xticklabels", "yticklabels"})

_RULE_DECOR = ("color", "width", "dash", "label", "above")
_REGION_DECOR = ("color", "fill", "opacity", "width", "dash")
_RULE_DIRECTIVES = tuple(f"{k}{s}" for k in ("axhline", "axvline", "axline") for s in ("", *(f"_{d}" for d in _RULE_DECOR)))
_REGION_DIRECTIVES = ("region", *(f"region_{d}" for d in _REGION_DECOR))
_LEGEND_DIRECTIVES = (
    "legend",
    "legend_frame",
    "legend_columns",
    "legend_title",
    "legend_handle_length",
    "legend_order",
)
_KEY_ENTRY_DIRECTIVES = ("legend_order", "key_markers")
"""The directives that shape the key's entries rather than its placement, read by the template's ``_key_entries``: the labels the legend's ``order`` keys first, and, gathered from the layers, the labels keyed by their marker alone."""
_DRAWER_DIRECTIVES = (*_LEGEND_DIRECTIVES, "xlabel", "ylabel", "xlabel_pad", "ylabel_pad")
"""What a custom panel declares about its axes that only the template can honour: its drawer owns the interior and gets no axis pass, so the labels and the legend go on once it has drawn."""
_CAMERA_DIRECTIVES = ("elev", "azim", "zoom")

# The flat directives a grammar panel's axes are drawn from — the backend-independent set the template applies uniformly. Every one now has a declared slot behind it; the names survive as the renderer's own vocabulary, which is where the spec's words stop and matplotlib's begin.
_AXIS_OPTS = {
    *_AXIS_SLOTS,
    *_TICK_SLOTS,
    *_RULE_DIRECTIVES,
    *_REGION_DIRECTIVES,
    *_LEGEND_DIRECTIVES,
    *_CAMERA_DIRECTIVES,
}

_RESHAPED_OPTS = {
    "axhline": "rules: [{orientation: horizontal, at: <value>}]",
    "axvline": "rules: [{orientation: vertical, at: <value>}]",
    "axline": "rules: [{orientation: diagonal, at: [<slope>, <intercept>]}]",
    "axhline_color": "the `color` of the rule it belongs to",
    "axvline_color": "the `color` of the rule it belongs to",
    "axline_color": "the `color` of the rule it belongs to",
    "region": "regions: [{bounds: [x0, x1, y0, y1]}]",
    "region_color": "the `color` of the region it belongs to",
    "elev": "camera: {elevation: <deg>}",
    "azim": "camera: {azimuth: <deg>}",
    "zoom": "camera: {zoom: <factor>}",
    "legend": "legend: <corner>, or legend: {loc: <corner>, frame: <bool>, columns: <n>} — a panel slot either way",
    "legend_loc": "legend: {loc: <corner>}",
}
"""The retirements that changed a spec's SHAPE rather than a name, so there is no attribute to point at and the replacement is spelled out. Every retirement that IS a rename is derived by :func:`retired_options`.

Kept as a lookup rather than dropped silently: a retired option would otherwise be carried into the emitted script as an unknown keyword and surface as a matplotlib TypeError with nothing pointing back at the spec that wrote it.
"""


# Axis directives re-applied once the theme's axis rule has run. The whole tick family plus the frame the panel declared: what a paper prints ranges and tick marks for is intent, and no rule may quietly replace it.
_POST_FORMAT_OPTS = {
    *_TICK_SLOTS,
    "xlabel_side",  # re-applied beside the tick side, which also moves the label and would win alone
    "ylabel_side",
    "xlim",
    "ylim",
    "zlim",
    "xscale",
    "yscale",
    "aspect",
    "box_aspect",
    "frame",
}


_KIND_SLOTS = ("surface", "volume", "network", "grid", "colorbar", "spring", "table", "equation")
"""The panel slots that carry a whole kind's options as one object. Ordered, so what a panel resolves to does not depend on the order its slots happen to be declared in."""

_SCALE_ATTRS = ("colormap", "vmin", "vmax", "symmetric", "percentile")
"""What a `ColorScale` answers, spliced into each kind below exactly as `is_a ColorScale` splices it in the schema."""

_KIND_ATTRS = {
    "surface": (
        *_SCALE_ATTRS,
        "connectome",
        "used",
        "mesh",
        "mesh_format",
        "template",
        "density",
        "hemi",
        "view",
        "atlas",
        "surface_atlas",
        "mask",
        "geometry",
        "color",
        "shading",
        "markers",
        "marker_size",
        "missing_color",
        "edge_color",
        "edge_width",
    ),
    "volume": (
        *_SCALE_ATTRS,
        "atlas",
        "image",
        "view",
        "intensity_projection",
        "outline_color",
        "outline_width",
        "under_color",
    ),
    "network": (
        *_SCALE_ATTRS,
        "connectome",
        "projection",
        "labels",
        "label_size",
        "surface_color",
        "surface_alpha",
        "color",
        "node_size",
        "edge_color",
        "edge_alpha",
        "edge_width",
        "edge_percentile",
    ),
    "spring": ("arrangement", "equilibrium", "mass", "labels", "label_format", "walls", "radial", "stretch", "coupling_color"),
    "grid": (
        "ncols",
        "nrows",
        "left",
        "right",
        "top",
        "bottom",
        "wspace",
        "hspace",
        "col_labels",
        "row_labels",
        "col_label_size",
        "col_label_pad",
        "row_label_rotation",
        "between",
        "trailing",
        "facet",
        "groups",
    ),
    "colorbar": (
        *_SCALE_ATTRS,
        "center",
        "show",
        "label",
        "ticks",
        "tick_count",
        "ticklabels",
        "decimals",
        "fraction",
        "pad",
        "aspect",
        "orientation",
        "location",
        "width",
        "shrink",
        "extend",
    ),
    "table": ("dimension", "columns", "rows", "corner", "row_label_width", "text_scale"),
    "equation": ("used", "reorder"),
    "legend": (
        "show",
        "loc",
        "frame",
        "columns",
        "title",
        "panels",
        "labels",
        "colors",
        "linestyles",
        "markers",
        "handles",
        "handle_length",
        "order",
    ),
}
"""Every attribute of the object each built-in kind's loose options became, in the schema's own words. The one list per kind: what a panel may declare, what the drawing code is handed, and what the retired spelling was are all read off it below."""

_KIND_RENAMES = {
    "surface": {
        "connectome": "network",
        "used": "mesh_result",
        "colormap": "cmap",
        "edge_color": "edgecolor",
        "edge_width": "edge_linewidth",
    },
    "volume": {"image": "volume", "colormap": "cmap"},
    "network": {
        "connectome": "network",
        "colormap": "cmap",
        "edge_width": "edge_linewidth",
    },
    "grid": {},
    "spring": {},
    "table": {},
    "equation": {"used": "container"},
    "colorbar": {
        "show": "colorbar",
        **{
            a: f"colorbar_{a}"
            for a in (
                "label",
                "ticks",
                "tick_count",
                "ticklabels",
                "decimals",
                "fraction",
                "pad",
                "aspect",
                "orientation",
                "location",
                "shrink",
                "extend",
            )
        },
    },
    "legend": {"handle_length": "handlelength", "columns": "ncols", "frame": "frameon"},
}
"""Only where a drawer spells an attribute differently from the spec. Everything absent here keeps the word the spec uses, which is most of them."""


def _directives(kind: str, renames: dict) -> dict:
    """One kind's attributes mapped to the names its drawing code reads."""
    return {attr: renames.get(attr, attr) for attr in _KIND_ATTRS[kind]}


_KIND_DIRECTIVES = {kind: _directives(kind, _KIND_RENAMES[kind]) for kind in _KIND_ATTRS}

# The standalone `kind: colorbar` panel IS the bar, so its drawer reads the unprefixed names. Same object and same words in the spec; only where they land differs.
_COLORBAR_PANEL_DIRECTIVES = _directives("colorbar", {"colormap": "cmap"})

# What the drawing code reads for a panel OF that kind, which is where the standalone bar parts company with an attached one.
_KIND_SPELLING = {**_KIND_DIRECTIVES, "colorbar": _COLORBAR_PANEL_DIRECTIVES}

_RETIRED_BY_KIND = {kind: {v: a for a, v in spelling.items()} for kind, spelling in _KIND_SPELLING.items()}
"""Each kind's retired option, and the attribute that replaced it. Derived, so a kind's vocabulary is stated once and the refusal cannot fall behind it. Per kind because `color`, `cmap` and `labels` are still perfectly good keywords for a `custom` callable and must not be refused there."""

HEMISPHERES = {"left": "lh", "right": "rh", "both": "both"}
"""The schema's hemisphere vocabulary in the surface backend's spelling. One vocabulary in the spec, whatever each backend calls it."""


def retired_options(kind: str = "") -> dict[str, tuple[str, str]]:
    """Every panel option of *kind* that is a declared slot now, mapped to the ``(slot, attribute)`` that replaced it.

    An empty ``slot`` means the option became a slot of the panel itself. This is the single statement of the renaming half of the retirement: :func:`_panel_opts` refuses from it and ``scripts/migrate_panel_marks.py`` rewrites from it, so what a spec is converted into is exactly what the renderer will accept. The retirements that are a change of SHAPE rather than of name — a rule, a region, a viewpoint — are ``_RESHAPED_OPTS``, because there is no attribute to point at.
    """
    return {
        **{name: ("", name) for name in _FLAT_SLOTS},
        **{
            option: ("colorbar", attr)
            for attr, option in _KIND_DIRECTIVES["colorbar"].items()
            if option.startswith("colorbar")  # only the `colorbar_*` spellings; a bare `vmin` is a good keyword anywhere else
        },
        **{option: (kind, attr) for option, attr in _RETIRED_BY_KIND.get(kind, {}).items()},
    }


def _declared_kind(panel) -> dict:
    """A panel's kind object — its surface, volume, graph, tiling or colour bar — as the flat directives its drawer reads.

    One object per kind rather than loose options, so the three mutually exclusive places a mesh comes from sit together with the settings that apply only to each, and so a misspelt attribute is a validation error instead of a default nobody was told about.
    """
    out: dict = {}
    kind = _enum_value(getattr(panel, "kind", None))
    for slot in _KIND_SLOTS:
        obj = getattr(panel, slot, None)
        if obj is None:
            continue
        renames = _COLORBAR_PANEL_DIRECTIVES if (slot == "colorbar" and kind == "colorbar") else _KIND_DIRECTIVES[slot]
        items = obj.items() if isinstance(obj, dict) else vars(obj).items()
        if slot == "colorbar" and kind != "colorbar":
            stated = [a for a in _SCALE_ATTRS if dict(items).get(a) is not None]
            if stated:
                raise ValueError(
                    f"panel colorbar: {', '.join(stated)} names a colour scale, and a bar attached to a panel keys the "
                    f"field beside it rather than a scale of its own — state it on that layer's `style: {{opts: {{vmin: …, vmax: …}}}}`, or use a "
                    f"standalone `kind: colorbar` panel, which does carry its own."
                )
        for attr, raw in items:
            if attr.startswith("_") or raw is None:
                continue
            if isinstance(raw, (list, tuple)):
                if not raw:
                    continue  # a multivalued slot nobody declared arrives as [], which is not a declaration of nothing
                value = [_plain(v) for v in raw]
            elif isinstance(raw, (bool, int, float)):
                value = raw
            elif attr == "used":
                value = _plain(raw)  # a binding: _resolve_drawable finds its container, knowing the study
            elif attr == "groups":
                value = raw  # kept whole: its binding's `sel` resolves only from the record (_groups_entry)
            else:
                value = _enum_value(raw)  # an enum member, whichever of the two loaders produced it
            out[renames.get(attr, attr)] = HEMISPHERES.get(value, value) if attr == "hemi" else value
    if out.get("cmap") is not None:
        out["cmap"] = resolve_colormap(out["cmap"])
    return _resolve_colors(out)


# What each kind's own options were before they became one object, per kind, because most of these words — `color`, `labels`, `cmap`, `width` — are still perfectly good keywords for a `custom` callable and must not be refused there.
def _panel_opts(panel) -> dict:
    """Resolve ``Panel.opts`` (Argument dict) into a plain ``{name: value}`` dict, refusing the retired spellings.

    The refusal is for what a person wrote. A grid cell arrives with its directives already resolved out of the slots the template and the cell declared, so it says so and is passed through — checking a machine-built dict against the retired names would reject the very spelling the resolution produces.
    """
    opts = _arg_dict(getattr(panel, "opts", None))
    kind = _enum_value(getattr(panel, "kind", None)) or ""
    renamed = {
        option: f"{slot}: {{{attr}: <value>}}" if slot else f"{attr}: <value> as a panel slot, not an option"
        for option, (slot, attr) in retired_options(kind).items()
    }
    replaced = {**_RESHAPED_OPTS, **renamed}
    retired = [] if getattr(panel, "opts_are_resolved", False) else [k for k in opts if k in replaced]
    if retired:
        lines = "\n  ".join(f"{k}: → {replaced[k]}" for k in sorted(retired))
        raise ValueError(f"panel opts {', '.join(sorted(retired))} are declared objects now, not options:\n  {lines}")
    return {**opts, **_declared_marks(panel)}


def _per_mark(marks: list, prefix: str, decor: tuple) -> dict:
    """One entry per mark for each decoration any of them states, keyed ``<prefix>_<attribute>``.

    Parallel lists rather than one value, so two marks of a family keep the different colours they were given instead of the last one winning for both. A decoration none of them states is left out entirely, so the renderer's own default stands.
    """
    out = {}
    for attr in decor:
        given = [m.get(attr) for m in marks]
        if any(v is not None for v in given):
            out[f"{prefix}_{attr}"] = [resolve_color(v) if attr == "color" and v is not None else v for v in given]
    return out


def _declared_marks(panel) -> dict:
    """A panel's declared axes, ticks, legend, rules, regions and camera as the directives the renderer draws them with.

    The spec states them outright — a rule carries the colour it is drawn in, so the two cannot be given apart; a label, a limit and a scale are slots the schema declares rather than strings in a free-form bag — and this is the one place that shape meets the flat directives the drawing code takes.

    Rules and regions come out as parallel lists, one entry per mark, a horizontal or vertical rule at several values being as many marks, so two rules of the same orientation keep the different colours they were given rather than the last one winning for both.

    A multivalued slot cannot tell "unset" from "empty": both arrive as ``[]``. Empty is therefore read as unset, because the alternative silently strips every tick from every axis of every figure whose panels declare none. A panel that wants a bare axis says ``hide_xticklabels``, which is a slot of its own.
    """
    out: dict = {}
    rules = _plain(getattr(panel, "rules", None)) or []
    for orientation, kind in (("horizontal", "axhline"), ("vertical", "axvline"), ("diagonal", "axline")):
        drawn = [r for r in rules if str(r["orientation"]) == orientation and r.get("at")]
        if not drawn:
            continue
        if kind == "axline":
            out[kind] = [[float(v) for v in r["at"]] for r in drawn]
        else:
            drawn = [{**r, "at": at} for r in drawn for at in r["at"]]
            out[kind] = [float(r["at"]) for r in drawn]
        out.update(_per_mark(drawn, kind, _RULE_DECOR))
    regions = _plain(getattr(panel, "regions", None)) or []
    if regions:
        out["region"] = [[float(v) for v in r["bounds"]] for r in regions]
        out.update(_per_mark(regions, "region", _REGION_DECOR))
    for slot in _FLAT_SLOTS:
        raw = getattr(panel, slot, None)
        if raw is None or (slot in _SLOT_FLOATS | _SLOT_TEXTS and len(raw) == 0):
            continue  # a multivalued slot nobody declared arrives empty, which must not read as a declaration of nothing
        if slot in _SLOT_TEXTS:
            out[slot] = _tick_texts(raw)
            continue
        out[slot] = (
            [float(v) for v in raw] if slot in _SLOT_FLOATS else (_enum_value(raw) if slot in _SLOT_ENUMS else _plain(raw))
        )
    out.update(_declared_kind(panel))
    out.update(_declared_legend(panel))
    camera = _plain(getattr(panel, "camera", None)) or {}
    for slot, key in (("elevation", "elev"), ("azimuth", "azim"), ("zoom", "zoom")):
        if camera.get(slot) is not None:
            out[key] = float(camera[slot])
    return out


def _tick_texts(raw) -> dict:
    """A tick-label slot as ``{printed label: text}``, from either spelling of the keyed collection."""
    plain = _plain(raw)
    pairs = plain.items() if isinstance(plain, dict) else ((member["label"], member) for member in plain)
    return {str(key): member["text"] if isinstance(member, dict) else str(member) for key, member in pairs}


def _declared_legend(panel) -> dict:
    """A panel's ``legend`` slot as the renderer's legend directives, in whichever of its three spellings it was written.

    ``legend: true`` asks for a key wherever the backend finds room, ``legend: upper right`` fixes the corner, and the object states the rest. Absent, ``false`` and ``show: false`` all mean no key — the last so a panel can switch off what a shared inclusion turned on without deleting what it says.

    ``frame`` is deliberately absent from the result when the spec does not state it: the renderer then leaves ``legend.frameon`` to the theme, rather than boxing or unboxing a key nobody asked about.

    A standalone ``kind: legend`` panel IS the key rather than carrying one, so the same object resolves to the entries and placement its drawer reads directly. One word in the spec either way.
    """
    raw = getattr(panel, "legend", None)
    if raw is None or raw is False:
        return {}
    if isinstance(raw, str):
        spec = {"loc": raw}
    elif raw is True:
        spec = {}
    else:
        items = raw.items() if isinstance(raw, dict) else vars(raw).items()
        spec = {k: v for k, v in items if not k.startswith("_") and v is not None and v != []}
    if spec.get("show") is False:
        return {}
    if _enum_value(getattr(panel, "kind", None)) == "legend" and spec.get("order") and not spec.get("panels"):
        raise ValueError(
            f"panel {getattr(panel, 'panel_key', '?')}: a free-standing key lists its `labels` in the order they are written, so `order` has nothing to reorder."
        )
    if _enum_value(getattr(panel, "kind", None)) == "legend":
        return {  # the panel IS the key, so its drawer reads the entries and the placement unprefixed
            _KIND_DIRECTIVES["legend"].get(k, k): (_enum_value(v) if k == "loc" else _plain(v))
            for k, v in spec.items()
            if k != "show"
        }
    out: dict = {"legend": _enum_value(spec["loc"]) if spec.get("loc") is not None else True}
    for slot, key in (
        ("frame", "legend_frame"),
        ("columns", "legend_columns"),
        ("title", "legend_title"),
        ("handle_length", "legend_handle_length"),
        ("order", "legend_order"),
    ):
        if spec.get(slot) is not None:
            out[key] = _plain(spec[slot])
    return out


# Axis directives whose only sensible value is a number, so a numeric-looking string is a parse accident rather than an intent. `aspect: equal` and the tick-format words are deliberately absent.
_NUMERIC_AXIS_OPTS = {
    "xlim",
    "ylim",
    "zlim",
    "region",
    "axhline",
    "axvline",
    "axline",
    "nbins",
    "tick_size",
    "xtick_size",
    "ytick_size",
    "tick_length",
    "xtick_rotation",
    "ytick_rotation",
    "xlabel_pad",
    "ylabel_pad",
    "zlabel_pad",
    "elev",
    "azim",
    "zoom",
}


def _as_number(v):
    """A numeric-looking string as a number, recursively through lists; anything else unchanged.

    YAML 1.1 needs a signed exponent to read a float, so ``[1.0e-4, 1.0e4]`` parses as one float and one string and matplotlib turns that axis categorical -- a declared limit then fails several layers down as "Failed to convert value(s) to axis units", naming neither the figure nor the key.
    """
    if isinstance(v, (list, tuple)):
        return type(v)(_as_number(x) for x in v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def _axopts(panel) -> dict:
    """Axis-level directives for a grammar panel (labels, limits, ticks, legend).

    Every one of them is a declared slot, resolved by :func:`_declared_marks`; ``Panel.opts`` reaches this only for a figure whose custom callable shares a name with one, and is filtered to the same recognised set. The paper's LaTeX axis labels and its shared ranges live here rather than defaulting to the bare variable name.
    """
    return {k: (_as_number(v) if k in _NUMERIC_AXIS_OPTS else v) for k, v in _panel_opts(panel).items() if k in _AXIS_OPTS}


_ANNOT_LOC = {
    "upper left": (0.03, 0.95),
    "upper right": (0.97, 0.95),
    "lower left": (0.03, 0.05),
    "lower right": (0.97, 0.05),
    "center": (0.5, 0.5),
}

# How much larger than the body font a panel letter is drawn when the figure does not say. Journals set panel letters well above the body size; matching the body size makes the letter read as another tick label.
_PANEL_NUMBER_SCALE = 1.6

# Panel-number placement per corner -> kwargs for the emitted `_panel_number`: an inside corner goes to bsplot.panels.add_panel_number, whose coord="axes" mode lands the label at (x_shift, 1.0 + y_shift) with ha/va hugging it just inside the spine; "outside" makes it the axes' left title.
_PANEL_NUM_LOC = {
    "upper left": {"x_shift": 0.02, "y_shift": -0.02, "ha": "left", "va": "top"},
    "upper right": {"x_shift": 0.98, "y_shift": -0.02, "ha": "right", "va": "top"},
    "lower left": {"x_shift": 0.02, "y_shift": -0.98, "ha": "left", "va": "bottom"},
    "lower right": {"x_shift": 0.98, "y_shift": -0.98, "ha": "right", "va": "bottom"},
    "outside upper left": {"outside": True},
}


def _group_axis(opts, axis: str) -> dict | None:
    """A categorical axis whose entries fall into named groups, from ``<axis>groups`` opts.

    A paper labels 47 task contrasts as seven families, not as 47 tick labels: one name per family, centred on its block, with a rule between blocks. The same shape recurs wherever a categorical axis has structure — ROIs by system, nodes by module, subjects by cohort — so it is an axis feature rather than something a bespoke panel redraws each time.

    ``bounds`` are the cumulative COUNTS at which each group ends, which is what makes the group sizes readable off the declaration and the last bound the axis length. Entry *i* of a categorical axis is drawn centred on coordinate *i*, so the boundary after count
    *n* lies half a unit below it — the rules and the label centres carry that shift, and a bound is therefore declared as "how many", never as a plotted coordinate.
    """
    spec = opts.get(f"{axis}groups")
    if not spec:
        return None
    spec = dict(spec) if isinstance(spec, dict) else {"bounds": spec}
    bounds = [float(b) for b in (spec.get("bounds") or [])]
    labels = [str(t) for t in (spec.get("labels") or [])]
    if not bounds:
        raise ValueError(f"`{axis}groups` needs `bounds:` — the cumulative index where each group ends.")
    if labels and len(labels) != len(bounds):
        raise ValueError(
            f"`{axis}groups` has {len(bounds)} bounds and {len(labels)} labels; a group is "
            "one bound and one name, so the two lists have to be parallel."
        )
    starts = [0.0] + bounds[:-1]
    edge = float(spec.get("edge_offset", -0.5))  # count -> plotted coordinate of the gap
    return {
        "axis": axis,
        "rules": [b + edge for b in bounds[:-1]],  # interior only: the last is the axis end
        "rule_kwargs": {"color": str(spec.get("color", "k")), "linewidth": float(spec.get("linewidth", 0.6))},
        "labels": [
            # Not strict on `labels`: it is optional, and the check above already rejects a partial list.
            {"text": t, "at": (s + e) / 2.0 + edge}
            for (s, e), t in zip(zip(starts, bounds, strict=True), labels, strict=False)
        ],
        "pad": float(spec.get("pad", 0.04)),
        "kwargs": {
            "ha": "right" if axis == "y" else "center",
            "va": "center" if axis == "y" else "top",
            **{k: spec[k] for k in ("rotation", "size", "color") if k in spec},
        },
    }


def _annotations(panel, base_dir=Path(".")) -> list:
    """Resolve ``Panel.annotations`` into ``[{text, x, y, xycoords, layer, ...}]``, ``xycoords`` naming the units of ``x``, ``y`` and an arrow's offset as ``ax.annotate`` does: ``"axes fraction"``, or ``"data"`` where the annotation declares ``coordinate_system: data``.

    An annotation with a ``used:`` binding carries its resolved layer, so the emitted script reads the number out of the container and formats ``text`` with it — a panel's printed statistic is computed from the run, never typed into the spec. A data position has no default and no named corner, so ``coordinate_system: data`` without both ``x`` and ``y``, or beside ``loc``, is refused.
    """
    out = []
    for a in getattr(panel, "annotations", None) or []:
        if _in_caption(a):
            if getattr(a, "significance", None) is not None:
                raise ValueError(
                    f"annotation {a.text!r} of panel {getattr(panel, 'panel_key', '?')!r} declares `significance` with `placement: caption`: the asterisks belong to a label drawn on the panel, and a caption states the test in words."
                )
            continue
        loc = getattr(a, "loc", None)
        xycoords = "data" if _enum_value(getattr(a, "coordinate_system", None)) == "data" else "axes fraction"
        if xycoords == "data" and (loc is not None or getattr(a, "x", None) is None or getattr(a, "y", None) is None):
            raise ValueError(
                f"annotation {a.text!r} of panel {getattr(panel, 'panel_key', '?')!r} declares `coordinate_system: data`, which places it at an `x` and a `y` in the data's units: give both, and no `loc`, which names a corner of the axes."
            )
        if loc in _ANNOT_LOC:
            x, y = _ANNOT_LOC[loc]
        else:
            x = a.x if getattr(a, "x", None) is not None else 0.5
            y = a.y if getattr(a, "y", None) is not None else 0.95
        used = getattr(a, "used", None)
        layer = _resolve_layer(_UsedOnly(used), "cartesian", base_dir, planned=True) if used is not None else None
        arrow = [float(v) for v in (getattr(a, "arrow", None) or [])] or None
        tail_used = getattr(a, "tail_used", None)
        tail = None
        if tail_used is not None and getattr(a, "tail_x", None) is not None:
            tail = {"x": float(a.tail_x), "layer": _resolve_layer(_UsedOnly(tail_used), "cartesian", base_dir, planned=True)}
        text_kwargs = _resolve_colors(
            {k: getattr(a, k) for k in ("rotation", "ha", "va", "size", "color") if getattr(a, k, None) is not None}
        )
        if getattr(a, "font_weight", None) is not None:
            text_kwargs["weight"] = _enum_value(a.font_weight)
        text_kwargs.setdefault("ha", "center")
        text_kwargs.setdefault("va", "center")
        frame = bool(getattr(a, "frame", None))
        if frame and (arrow or tail):
            raise ValueError(
                f"annotation {a.text!r} of panel {getattr(panel, 'panel_key', '?')!r}: `frame` boxes a label that stands alone, and this one points along an arrow."
            )
        out.append(
            {
                "text": a.text,
                "x": x,
                "y": y,
                "xycoords": xycoords,
                "layer": layer,
                "arrow": arrow,
                "tail": tail,
                "significance": _significance(a, base_dir),
                "backdrop": getattr(a, "backdrop", None) is not False,
                **({"frame": True} if frame else {}),
                "kwargs": text_kwargs,
            }
        )
    return out


SIGNIFICANCE_LEVELS = (0.05, 0.01, 0.001)
"""The thresholds an annotation's ``significance`` counts asterisks against when it declares none."""


def _title(panel, key, base_dir) -> str | None:
    """The heading of a panel, its named fields printed from the outputs and selected labels of ``title_used`` where it declares one; ``label`` is the older spelling a spec may still carry."""
    title, used = getattr(panel, "title", None), getattr(panel, "title_used", None)
    if used is None:
        return title or getattr(panel, "label", None)
    if not title:
        raise ValueError(f"panel {key}: `title_used` fills the fields of a `title`, and the panel declares none.")
    return _PrintedLabel(title, _resolve_layer(_UsedOnly(used), "cartesian", base_dir, planned=True))


def _significance(annotation, base_dir=Path(".")) -> dict | None:
    """An annotation's ``significance`` as ``{layer, levels}``: where the render script reads the p-value, and the thresholds it sets one asterisk for."""
    declared = getattr(annotation, "significance", None)
    if declared is None:
        return None
    levels = [float(v) for v in (getattr(declared, "levels", None) or SIGNIFICANCE_LEVELS)]
    if any(not 0.0 < v < 1.0 for v in levels):
        raise ValueError(
            f"annotation {annotation.text!r}: every `significance.levels` threshold lies strictly between 0 and 1, got {levels}."
        )
    return {"layer": _resolve_layer(_UsedOnly(declared.used), "cartesian", base_dir, planned=True), "levels": levels}


def significance_marks(p_value: float, levels=SIGNIFICANCE_LEVELS) -> str:
    """The asterisks a p-value earns: one per threshold in *levels* it is below (public API)."""
    return "*" * sum(p_value < float(level) for level in levels)


def _in_caption(annotation) -> bool:
    """Whether *annotation* is written into the caption (``placement: caption``) rather than drawn."""
    return str(getattr(annotation, "placement", None) or "panel") == "caption"


def _binding_key(annotation) -> tuple[str, str]:
    """What makes two bound caption annotations one statement: the template text and the data reference it is formatted with.

    The rendered sentence cannot tell them apart: two outputs may hold the same number.
    """
    import json

    return (str(annotation.text), json.dumps(_plain(annotation.used), sort_keys=True, default=str))


def load_scalar(layer: dict) -> float:
    """The one number a resolved layer names, for a statistic a figure prints instead of plots (public API).

    An output holding several values is refused: a label or a caption states one number, and the first of many would be a plausible wrong one.
    """
    import numpy as np

    values = np.asarray(load_layer(layer).values).ravel()
    if values.size != 1:
        raise ValueError(
            f"output {layer.get('output')!r} of {layer.get('container')} holds {values.size} values where an annotation prints one; name the one with `sel:`."
        )
    return float(values[0])


def _caption_annotations(panel, base_dir) -> list[tuple]:
    """What a panel's ``placement: caption`` annotations, and those of its insets and grid cells, add to its caption clause, as ``(identity, sentence)`` pairs, each ``text`` formatted with the value its ``used:`` binding reads under *base_dir*.

    The identity is what a sibling panel's annotation must share to be the same statement: :func:`_binding_key` for a bound annotation, the sentence itself for a literal one. Without *base_dir* a bound text keeps its format field (``N={:.0f}``). A binding whose container is absent contributes nothing when the panel declares a ``placeholder``, since the panel then draws that label instead of the data; without one it raises, as rendering the panel would.
    """
    sentences = []
    owners = [panel, *(inset for _, inset in _items(getattr(panel, "insets", None))), *(getattr(panel, "cells", None) or [])]
    for owner, a in ((o, a) for o in owners for a in getattr(o, "annotations", None) or []):
        if not _in_caption(a):
            continue
        used = getattr(a, "used", None)
        literal = _sentence(str(a.text))
        if used is None:
            sentences.append((literal, literal))
            continue
        key = _binding_key(a)
        if base_dir is None:
            sentences.append((key, literal))
            continue
        placeholder = getattr(owner, "placeholder", None) or getattr(panel, "placeholder", None)
        layer = _resolve_layer(_UsedOnly(used), "cartesian", Path(base_dir))
        if not layer.get("container"):
            if placeholder:
                continue
            raise FileNotFoundError(
                f"caption annotation {a.text!r} of panel {getattr(panel, 'panel_key', '?')!r} reads a container that is not under {base_dir}, and the panel declares no placeholder."
            )
        sentences.append((key, _sentence(format_fields(str(a.text), layer))))
    return sentences


class _UsedOnly:
    """A Layer-shaped view of a bare ``DataRef``, so an annotation binding resolves through the one layer resolver instead of a copy of it."""

    mark = None
    encoding = None
    transform = None
    style = None
    triangle = None

    def __init__(self, used):
        self.used = used


_RESULTS_DIR: ContextVar[Path | None] = ContextVar("results_dir", default=None)


@contextmanager
def reading_results(results_dir: Path | None):
    """Resolve the containers a figure reads from its own study in *results_dir* for the duration of the block, in place of that study's results directory; ``None`` keeps the study's own. A ``--limit`` sample's figures read the sample this way."""
    token = _RESULTS_DIR.set(results_dir)
    try:
        yield
    finally:
        _RESULTS_DIR.reset(token)


_CONTAINERS: ContextVar[dict[str, str] | None] = ContextVar("containers", default=None)


@contextmanager
def reading_containers(paths: dict[str, str]):
    """Read each ``used`` reference in *paths* from the container it maps to for the duration of the block, whether or not that file exists yet. A workflow kit binds its frozen figure scripts to the results its own rules will write this way."""
    token = _CONTAINERS.set(paths)
    try:
        yield
    finally:
        _CONTAINERS.reset(token)


def _layer_container(ref, base_dir: Path, *, planned: bool = False) -> str:
    """The container a layer reads: the path :func:`reading_containers` binds *ref* to, else :func:`_container_path` under the study's results, with its *planned*."""
    return (_CONTAINERS.get() or {}).get(str(ref)) or _container_path(ref, base_dir, _RESULTS_DIR.get(), planned=planned)


@functools.cache
def _container_path(iri, base_dir: Path, results_dir: Path | None = None, *, planned: bool = False) -> str:
    """Resolve a ``used`` edge's IRI/key to its result container under ``base_dir``, or under *results_dir* when given, which stands in for the study's own results directory (the one :func:`reading_results` names while a figure reads a sample).

    One layout: the study's results directory (:mod:`tvbo.utils.study_layout`, role ``results``) holds every container flat, ``exp-<id>[_<entities>]_result.h5`` for a run and ``ana-<name>_result.h5`` for an analysis, so a figure reads the same directory the run and the analyses wrote. Both are found by :mod:`tvbo.data.dataref` — :func:`~tvbo.data.dataref.locate_exp_container` for a run, :func:`~tvbo.data.dataref.locate_analysis_container` for an analysis — the lookups every cross-experiment reader shares, so a figure cannot read a different container than a warm start or a report does. A container named by its own ``.h5`` file, such as another tree's run, is read where it lies, under ``base_dir`` before the working directory.

    An IRI that names a study (``tvbo:exp/<study>/exp-N``) is resolved against that study's root rather than ``base_dir``, so a figure owned by a study-of-studies can read a member's run; the name is matched within the tree the referring study belongs to and an unmatched or ambiguous one raises.

    An IRI that names a network (:func:`~tvbo.data.dataref.network_file`) names no container and returns ``""``: the layer reads the network where it is declared (:func:`network_layer`), and a render rule has no product of the study to wait for.

    Returns ``""`` when the container is not there, which a panel declaring a ``placeholder`` relies on: the generated script draws the honest label instead of a plot, so a partially-run study still renders. With *planned*, an analysis whose container is not there returns the path the analysis writes instead (:func:`~tvbo.data.dataref.analysis_container_path`, under the results directory the lookup read), so a script generated before the analysis ran reads its container once it is written and a render rule names the file it waits for; an experiment returns ``""`` either way, since its container's name carries its run's entities, which the reference does not give. The drawing of a figure and its rule's inputs pass *planned*; a reader that asks whether the container exists (a caption's number, whether a figure joins a kit's default target, which author path a kit rewrites) does not. A panel without a placeholder gets a named error from :func:`open_container` at render time. Several runs of one experiment raise :class:`~tvbo.data.dataref.AmbiguousContainerError` instead, since drawing whichever sorts first is how a figure comes to show one run's experiments against another run's analyses.
    """
    if not iri:
        return ""
    from tvbo.adapters.bids import entity_value
    from tvbo.data.dataref import (
        analysis_container_path,
        iri_scope,
        locate_analysis_container,
        locate_exp_container,
        network_file,
    )
    from tvbo.data.dataref import experiment_id as _experiment_id
    from tvbo.utils.study_layout import sibling_study_root, study_path

    for direct in (Path(base_dir) / str(iri), Path(str(iri))):  # a container named by its file, read where it lies
        if direct.suffix == ".h5" and direct.is_file():
            return str(direct.resolve())
    # An IRI naming a study names a container in THAT study's results, not in the referring study's: `tvbo:exp/Jansen1995/exp-1` read from the manuscript root must not find the root's own exp-1.
    _kind, owner, _name = iri_scope(iri)
    if owner:
        base_dir = sibling_study_root(owner, base_dir) or base_dir
    if network_file(iri, base_dir) is not None:
        return ""  # a network is read where it is declared (`network_layer`), not from a container
    key = re.split(r"[:/#]", str(iri))[-1]  # last IRI segment (e.g. "exp-3" or "fig3")
    results = (None if owner else results_dir) or study_path("results", root=base_dir)
    # Only an experiment reference (exp-N / expN / bare N) names a run. A digit-bearing but non-experiment IRI (e.g. rec-avgMatrix_atlas-HCPMMP1) must NOT be misread as exp-1 — the strict matcher DataRef.experiment_id already uses decides.
    eid = _experiment_id(iri)
    if not eid and not entity_value(key):
        return ""  # a key with no alphanumeric character names no analysis container
    try:
        path = locate_exp_container(results, eid) if eid else locate_analysis_container(results, key)
    except FileNotFoundError:
        if eid or not planned:
            return ""
        path = analysis_container_path(results, key)
    return str(Path(path).resolve())


# --------------------------------------------------------------------------- custom panels The ``custom`` escape hatch: a registered ``fn(fig, ax, ctx)`` draws a bespoke sub-panel the grammar can't (yet) express. ``ctx`` carries the resolved layers (container paths, transforms, selectors already resolved by ``build_context``) plus the panel's ``opts``, so a callable opens the container(s) itself and draws exactly what the paper needs. A study registers its own the same way it registers a transform.


def load_layer(layer: dict):
    """Open a custom panel's resolved layer into a DataArray (public API).

    A registered ``custom`` panel receives ``ctx`` with a ``layers`` list of resolved-layer dicts (container path, output, transform, selector — all resolved by ``build_context``); it calls ``bsplot.load_layer(ctx["layers"][i])`` to open the i-th one as an xarray ``DataArray`` with the declared ``transform``, ``.sel`` and ``encoding.display`` already applied, the selection taken as every ``DataRef`` reader takes it (:func:`~tvbo.data.dataref.select_labeled`). A layer whose ``used`` names a network reads that network's layer instead (:func:`network_layer`). A ``Layer.transform`` runs before the selection and a ``DataRef.transform`` after it, which is the order the two slots are documented in and the only thing that distinguishes them, and a ``Layer.transform`` over a container whose cells were padded onto one grid is refused where the whole array it reads reaches that padding or sets timing records of different machine classes side by side (:func:`~tvbo.data.dataref.refuse_padding`), which a selection made after it cannot narrow; the display conversion runs last (:func:`to_display`), so the selection reads the stored values. The shared container cache means opening the same file across panels is free.

    Under an animation the emitted script binds ``frame_dim``/``frame_pos`` onto each layer before handing the context over, so a drawer that knows nothing about animation still draws the frame the rest of the figure is at.
    """
    name, ref_name = layer.get("transform"), layer.get("ref_transform")
    fn = registered(TRANSFORMS, name, "transform") if name else None  # spec error before any IO
    ref_fn = registered(TRANSFORMS, ref_name, "transform") if ref_name else None
    from tvbo.data.dataref import network_trial, output_array, refuse_padding, select_labeled

    if layer.get("network"):
        ds, sel = None, layer.get("sel")
        da = network_layer(layer["network"], layer["output"], layer["network_root"])
    else:
        ds = _open_ds(layer["container"])
        trial, sel = network_trial(layer["output"], layer.get("sel"))
        da = output_array(ds, layer["container"], layer["output"], trial)
    if fn:
        refuse_padding(da, sel)
        da = fn(da)
    da = select_labeled(da, sel)
    if ref_fn:
        da = ref_fn(da)
    return _load_frame(to_display(da, layer.get("display"), ds), layer)


def cut_to(arr, coords):
    """*arr* at the plotted array's own place on every axis the two share, so a quantity read beside the plotted one is the one recorded with it — public API, imported by the emitted plot script.

    A scalar coord (its node, its trial, the frame an animation shows) picks its entry, and a 1-D coord picks the entries it holds (the trail of an animation, the same nodes in another order) unless its values are *arr*'s own on that axis, which are already aligned. The ``time`` axis takes the nearest sample within half of *arr*'s widest sampling step, so a frame lands on the sample recorded at it; every other axis takes the exact entry, so a sibling recorded on a subset of nodes, trials or sweep values raises ``KeyError`` rather than pairing with a neighbour. Where the two were gathered from cells of different lengths and one cell is taken, the padding of *arr* is taken off as it was from the plotted array (:func:`~tvbo.data.dataref.trim_to_cell`).
    """
    import numpy as np

    from tvbo.data.dataref import trim_to_cell

    for k, v in coords.items():
        if k not in arr.dims or v.dims not in ((), (k,)) or (v.dims and np.array_equal(v.values, arr[k].values)):
            continue
        steps = np.abs(np.diff(arr[k].values)) if k == "time" else []
        near = {"method": "nearest", "tolerance": steps.max() / 2} if len(steps) else {}
        arr = arr.sel({k: v.values}, **near)
    return trim_to_cell(arr, cells=arr.dims)


def _with_sibling(da, ds, channel, name):
    """*da* with the variable *name* of its container *ds* as a coordinate, at *da*'s own place on the axes they share (:func:`cut_to`) and without the length-1 axes only the variable has; a name *ds* does not settle is refused for ``display.``*channel*."""
    from tvbo.data.dataref import declared_axes, match_output

    try:
        key = match_output(ds.data_vars, name)
    except KeyError as unmatched:
        raise ValueError(
            f"`display.{channel}`: {name!r} is not a coordinate of the array this layer draws (coordinates {list(da.coords)}), and no one variable beside it: {unmatched.args[0]}"
        ) from unmatched
    sibling = cut_to(declared_axes(ds[key], key), da.coords)
    sibling = sibling.squeeze([d for d in sibling.dims if d not in da.dims and sibling.sizes[d] == 1])
    return da.assign_coords({name: (sibling.dims, sibling.values)})


def to_display(da, display, ds=None):
    """*da* as its axes show it, from a resolved layer's ``display`` (:func:`_resolve_display`) — public API, imported by the emitted plot script.

    Each channel counts the coordinate it names from its origin and multiplies it by its factor or, where the array has no such coordinate, the layer's own values if that channel draws them. A channel naming another variable of the array's container *ds*, such as the wall time recorded beside a loss, puts that variable on the array as a coordinate (:func:`cut_to`) and converts it there. A channel naming none of these, or naming a coordinate of labels, is refused, since converting anything else would draw a plausible wrong axis. Callers run it after the layer's ``sel``, so the selection reads the stored values, and nothing is written back to the container.
    """
    import numpy as np

    for channel, shown in (display or {}).items():
        name, factor, origin = shown["name"], shown["factor"], shown.get("origin", 0.0)
        if ds is not None and name is not None and name not in da.coords and not shown["values"]:
            da = _with_sibling(da, ds, channel, name)
        if name is not None and name in da.coords:
            if not np.issubdtype(da.coords[name].dtype, np.number):
                raise ValueError(
                    f"`display.{channel}`: coordinate {name!r} holds labels, not numbers, so there is nothing to convert."
                )
            da = da.assign_coords({name: (da.coords[name] - origin) * factor})
        elif shown["values"]:
            da = (da - origin) * factor
        else:
            raise ValueError(
                f"`display.{channel}`: {name!r} is not a coordinate of the array this layer draws (coordinates {list(da.coords)}), and {channel} does not draw the layer's own values, so there is nothing to convert."
            )
    return da


def _load_frame(da, layer: dict):
    """``da`` at the frame bound onto ``layer`` (`at_frame`), or whole for a ``static`` layer."""
    if layer.get("frame") == "static":
        return da
    return at_frame(da, layer.get("frame_dim"), layer.get("frame_pos"), layer.get("frame") == "trail")


def at_frame(da, dim, pos, trail: bool = False):
    """A layer at one frame of an animation, or with *trail* its history up to that frame — public API, imported by the emitted plot script.

    A layer that does not carry the animated dimension *dim*, or a still (*pos* ``None``), is returned whole, which is what makes the common case need no annotation: the moving quantity moves and the backdrop behind it does not. *dim* may be the declared or the stored spelling of the axis (:func:`tvbo.data.dataref.resolve_dim`).
    """
    from tvbo.data.dataref import resolve_dim

    dim = resolve_dim(da, str(dim)) if dim is not None else dim
    if pos is None or dim not in da.dims:
        return da
    return da.isel({dim: slice(0, pos + 1) if trail else pos})


def _items(coll):
    """Yield ``(key, value)`` from a keyed dict or a list of keyed objects."""
    if coll is None:
        return []
    if isinstance(coll, dict):
        return list(coll.items())
    return [(getattr(v, "panel_key", None) or getattr(v, "name", i), v) for i, v in enumerate(coll)]


def _sel_dict(used):
    """Resolve ``DataRef.sel`` (Argument dict) into a plain ``{dim: value}``, or ``None`` when it selects nothing.

    The emitted script and :func:`load_layer` apply it with :func:`~tvbo.data.dataref.select_labeled`, key by key: the nearest coordinate for a number (the sampled K-values on a continuous sweep) and the exact label for a name, so one selection can name a hemisphere and a swept coupling at once.
    """
    from tvbo.data.dataref import sel_dict

    return {dim: _plain(value) for dim, value in sel_dict(used).items()} or None


def _used_ref(used):
    """The container key for a figure layer's ``used`` DataRef.

    An explicit ``iri`` pointer wins; otherwise an in-study ``experiment`` id resolves to its ``exp-<id>`` stem and an in-study ``analysis`` to its ``ana-<name>`` one, both of which ``_container_path`` finds in the study's results directory. The short forms are preferred for same-study bindings — they need no hardcoded study key in an IRI string and (via the ``used`` edge) register the dependency, so the source runs first.
    """
    iri = getattr(used, "iri", None)
    if iri:
        return str(iri)
    exp = getattr(used, "experiment", None)
    if exp is not None:
        return f"exp-{exp}"
    ana = getattr(used, "analysis", None)
    return str(ana) if ana is not None else None


def _refuse_unread_slots(used) -> None:
    """Refuse a figure binding that declares ``reconcile: by_label`` or a ``coordinate``, naming it.

    A figure draws what a binding reads in its container's order and lays nothing out on another node order, so the directive would pass for an alignment that never happened; and it draws the values a binding reads, so a ``coordinate`` to hand over in their place would be ignored. Every binding a figure opens is checked here before its container is looked up: by :func:`_resolve_layer` a layer of any panel, inset or grid cell, its ``label_used``, and an annotation's ``used``, ``tail_used`` and ``significance``, and by :func:`_bound_container` a surface's mesh and an equation panel's experiment. An unset ``reconcile`` reads the container's order where there are no nodes to lay it out on, so only a declared ``by_label`` is refused.
    """
    from tvbo.data.dataref import reconcile_mode, reference_text

    if reconcile_mode(used) == "by_label":
        raise ValueError(
            f"`reconcile: by_label` on {reference_text(used)} lays it out on a node order by label, and a figure draws what it reads in its container's order, so it would pass for an alignment that never happened. "
            "A `surface`, `volume` or `network` panel places a per-node layer on its nodes by label without it; on a figure's bindings, drop `reconcile`."
        )
    if getattr(used, "coordinate", None) is not None:
        raise ValueError(
            f"`coordinate: {used.coordinate}` on {reference_text(used)} hands over a coordinate in place of the values, and a figure draws the values its binding reads. Draw the coordinate as an axis of those values through the layer's `encoding`, or read it in an analysis and bind that."
        )


def _bound_container(ref: dict, base_dir, subject: str) -> str:
    """The result container a kind object's ``used`` binding names, found by the lookup a layer's ``used`` takes, or the path its analysis writes while that analysis has not run (:func:`_container_path` with ``planned``).

    A surface's mesh is the container's ``vertices`` and ``faces`` together and an equation panel's experiment is the recipe beside the container, so such a binding says only where the result is: an ``output``, ``sel`` or ``transform`` on it would be accepted and then ignored, and is refused instead, naming *subject*, as ``reconcile: by_label`` and a ``coordinate`` are on every figure binding (:func:`_refuse_unread_slots`).
    """
    used = SimpleNamespace(**ref)
    _refuse_unread_slots(used)
    stated = sorted(name for name in ("output", "sel", "transform") if ref.get(name))
    if stated:
        raise ValueError(f"{subject}'s `used:` names where its result is and nothing else, but states {', '.join(stated)}.")
    return _layer_container(_used_ref(used), base_dir, planned=True)


def _equation_container(panel, key, opts: dict, base_dir) -> str:
    """The result container a ``kind: equation`` panel typesets the experiment of, from its resolved *opts*.

    Refused, naming the panel: a panel without ``equation``, which has nothing to typeset, and a layer on it, which it would ignore, since it typesets the experiment's recipe and draws no data.
    """
    if opts.get("container") is None:
        raise ValueError(
            f"panel {key}: a `kind: equation` panel typesets the equations of the experiment its `equation: {{used: …}}` names, and it names none."
        )
    layers = list(getattr(panel, "layers", None) or [])
    if layers:
        raise ValueError(
            f"panel {key}: an equation panel typesets the recipe of the experiment its `equation.used` names and draws no layer; it has {len(layers)}."
        )
    return _bound_container(opts["container"], base_dir, f"panel {key}: the experiment")


def _resolve_layer(layer, panel_kind, base_dir, animation=None, *, planned=False):
    """Resolve one ``Layer`` into the flat dict the template/callables consume.

    Under an ``animation`` the layer also gets its frame role. Undeclared, the role is read off the data: a layer carrying the animated dimension is what moves, one that does not is the fixed backdrop. That inference is the whole reason a two-panel movie needs no per-layer annotation, and a `frame:` on the layer overrides it.

    Every layer and annotation binding a figure draws or prints passes through here, so a ``used`` declaring ``reconcile: by_label`` or a ``coordinate`` is refused here (:func:`_refuse_unread_slots`), before anything is opened.

    A ``used`` naming a network (:func:`~tvbo.data.dataref.names_a_network`) is read from that network (:func:`network_layer`), and the entry carries its sidecar under ``network``; an entry gains ``twin`` when the layer is drawn on its panel's second y axis. Both keys are absent otherwise, so an entry that uses neither is what it always was.

    *planned* is :func:`_container_path`'s: a binding the script draws passes it, so an analysis not yet run is read from the path it writes once it is there; the caption composer does not, since it leaves out the sentence of a placeholder panel whose container is absent.

    The encoding's ``display`` is resolved here to the factor each converted channel is drawn at (:func:`_resolve_display`), so a malformed conversion is refused before any script is written.
    """
    from tvbo.data.dataref import names_a_network

    used, enc = layer.used, getattr(layer, "encoding", None)
    _refuse_unread_slots(used)
    container = _layer_container(_used_ref(used), base_dir, planned=planned)
    network = names_a_network(used, base_dir)
    # str() collapses the MarkType enum (dataclass flavor) to a plain string the template compares.
    mark = str(layer.mark) if layer.mark else ("heatmap" if panel_kind == "heatmap" else "line")
    style = getattr(layer, "style", None)
    triangle = getattr(layer, "triangle", None)
    color = getattr(enc, "color", None)
    kwargs = _heatmap_kwargs(style) if mark == "heatmap" else _style_kwargs(style)
    label = getattr(layer, "label", None)
    # A `color` ENCODING means one of two things, and the mark decides which. On a `scatter` it is a THIRD QUANTITY per point — the paper's convention of shading a cloud by the variable it is not plotted against — drawn as one artist with `c=`. On a line it fans one artist per entry along the named dim, each labelled with its own coordinate value. Every other mark draws a single artist that keeps its own colour and label.
    _shades_points = bool(color) and mark == "scatter"
    _fans_by_color = bool(color) and mark not in (
        "scatter",
        "bar",
        "area",
        "heatmap",
        "band",
        "errorbar",
        "rule",
        "box",
        "sheet",
    )
    if mark == "box" and not getattr(enc, "x", None):
        raise ValueError(
            f"box layer reading {used.output!r}: a box is drawn per category along the dimension `x` names, and this layer names none."
        )
    if mark == "arrow" and panel_kind != "surface":
        raise ValueError(
            f"arrow layer reading {used.output!r}: an arrow is drawn on a mesh's vertices, so only a `surface` panel takes one; this panel is {panel_kind!r}."
        )
    arrow_extras = [
        slot
        for slot, stated in (("label", label), ("style.colormap", getattr(style, "colormap", None)), ("encoding.color", color))
        if stated
    ]
    if mark == "arrow" and arrow_extras:
        raise ValueError(
            f"arrow layer reading {used.output!r}: {arrow_extras} would be dropped, since every arrow of a layer is drawn in the one `style.color` and a surface panel keys no artist by a label."
        )
    outline = _plain(getattr(layer, "outline", None))
    if outline is not None and mark != "heatmap":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `outline` traces the cells a heatmap layer paints, and this layer paints none."
        )
    straight = outline is not None and _enum_value(outline.get("edge")) == "straight"
    if straight and not triangle:
        raise ValueError(
            f"heatmap layer reading {used.output!r}: `edge: straight` draws the diagonal of a `triangle`, and this layer paints its whole matrix."
        )
    detail = getattr(enc, "detail", None)
    if detail and mark != "line":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `detail` splits a `line` layer into one line per entry, and a {mark} draws no lines to split."
        )
    if detail and color:
        raise ValueError(
            f"line layer reading {used.output!r}: `detail` draws its parts alike and `color` tells them apart; declare one of the two."
        )
    size = getattr(enc, "size", None)
    if size and mark != "scatter":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `size` scales the marks of a `scatter` layer, and a {mark} draws none."
        )
    needed = ("x", "y", *(("z",) if panel_kind == "line3d" else ()), "color")
    if mark == "sheet" and (missing := [channel for channel in needed if not getattr(enc, channel, None)]):
        raise ValueError(
            f"sheet layer reading {used.output!r}: a sheet names a quantity for each of {', '.join(f'`{c}`' for c in needed)}, and this layer names none for {', '.join(f'`{c}`' for c in missing)}."
        )
    shading = _enum_value(getattr(layer, "shading", None))
    if shading and mark != "heatmap":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `shading` sets how a heatmap fills its cells, and this layer paints none."
        )
    if shading == "averaged" and outline is not None:
        raise ValueError(
            f"heatmap layer reading {used.output!r}: `shading: averaged` draws the matrix as an image, which has no cells for an `outline` to trace."
        )
    if shading == "averaged" and (refused := sorted(set(kwargs) - _image_style_keys())):
        raise ValueError(
            f"heatmap layer reading {used.output!r}: `shading: averaged` draws the matrix as an image, which takes no {', '.join(f'`{k}`' for k in refused)} from the layer's style."
        )
    if shading == "gouraud" and (outline is not None or triangle):
        raise ValueError(
            f"heatmap layer reading {used.output!r}: `shading: gouraud` blends the colour between values, so there are no cells for an `outline` to trace and no values in a `triangle`'s masked half to blend toward."
        )
    color_range = _enum_value(getattr(layer, "color_range", None))
    if color_range and mark != "heatmap":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `color_range` sets what a heatmap's colour scale spans, and this layer paints no cells."
        )
    if color_range == "whole" and not triangle:
        raise ValueError(
            f"heatmap layer reading {used.output!r}: `color_range: whole` scales a `triangle` over the whole matrix it is half of, and this layer already paints its whole matrix."
        )
    if label and mark != "heatmap" and not _fans_by_color:
        kwargs["label"] = str(label)  # matplotlib reads the legend entry off the artist
    label_used, legend_marker = getattr(layer, "label_used", None), bool(getattr(layer, "legend_marker", None))
    for slot, stated in (("label_used", label_used is not None), ("legend_marker", legend_marker)):
        if stated and "label" not in kwargs:
            raise ValueError(
                f"{mark} layer reading {used.output!r}: `{slot}` shapes the key entry of the layer's `label`, and this layer keys no artist by a label of its own."
            )
    if label_used is not None:
        kwargs["label"] = _PrintedLabel(
            str(label), _resolve_layer(_UsedOnly(label_used), "cartesian", base_dir, planned=planned)
        )
    if legend_marker and mark != "line":
        raise ValueError(
            f"{mark} layer reading {used.output!r}: `legend_marker` keys a `line` layer by its marker without the line, and a {mark} has no line to leave out."
        )
    if legend_marker and kwargs.get("marker") in (None, "", "None", "none"):
        raise ValueError(
            f"line layer reading {used.output!r}: `legend_marker` keys the layer by its marker alone, and its style declares no `marker`."
        )
    if _fans_by_color or _shades_points or (mark in ("box", "sheet") and color):
        kwargs.pop("color", None)  # a per-entry/per-point colour and a layer-wide one collide
    values = _value_channel(mark, panel_kind, enc)
    return {
        **({"network": str(network), "network_root": str(base_dir)} if network else {}),
        **({"twin": True} if getattr(layer, "twin", None) else {}),
        **(
            {
                "outline": {
                    "color": resolve_color(outline.get("color") or "ink"),
                    "width": outline.get("width"),
                    "straight": straight,
                }
            }
            if outline is not None
            else {}
        ),
        "container": container,
        "output": used.output,
        "mark": mark,
        "x": getattr(enc, "x", None),
        "y": getattr(enc, "y", None),
        "z": getattr(enc, "z", None),
        "color": color,
        "cmap": resolve_colormap(getattr(style, "colormap", None)),
        "cmap_declared": bool(getattr(style, "colormap", None)),
        "transform": getattr(layer, "transform", None),
        "ref_transform": getattr(used, "transform", None),
        "sel": _sel_dict(used),
        "triangle": str(triangle) if triangle else None,
        **({"shading": shading} if shading else {}),
        **({"color_range": color_range} if color_range not in (None, "drawn") else {}),
        **({"detail": str(detail)} if detail else {}),
        **({"size": str(size)} if size else {}),
        **({"channels": [str(getattr(enc, channel)) for channel in needed]} if mark == "sheet" else {}),
        **({"legend_marker": True} if legend_marker else {}),
        "style": kwargs,
        "frame": _frame_role(layer, animation),
        "value_channel": values,
        "display": _resolve_display(used, enc, mark, values, container, base_dir),
    }


def _display_scale(scale, container, name, where: str, absent: bool = False) -> dict:
    """What one ``DisplayScale`` makes of the quantity *name* of *container*: the ``factor`` its numbers are drawn at, the ``unit`` that puts them in where one is declared, and the ``origin`` they are counted from where one is, each from what the study declares (:mod:`tvbo.data.result_units`), where no unit means dimensionless. *container* is ``None`` for a network, which declares no unit, and for a run that is *absent*, whose declaration cannot be asked."""
    from tvbo.data.result_units import declared_value, unit_of
    from tvbo.utils.units import unit_factor

    def ratio(source, target):
        source = source or "dimensionless"
        try:
            return float(unit_factor(source, target))
        except ValueError:
            raise ValueError(
                f"{where}: {name!r} is {source!r} by its declaration, which does not convert to {target!r}."
            ) from None

    unit, factor, origin = _enum_value(scale.unit), scale.factor, scale.origin
    if (unit is None) == (factor is None) and (unit is not None or origin is None):
        raise ValueError(f"{where}: state the `unit` to show or a `factor`, one of the two, or an `origin`.")
    if factor is not None and not float(factor) > 0:
        raise ValueError(
            f"{where}: factor {factor} is not positive. A display factor rescales an axis; `invert_x` or `invert_y` turns one round."
        )
    if absent:
        return {"factor": 1.0, **({"unit": str(unit)} if unit is not None else {})}
    stored = unit_of(container, name) if container and (unit is not None or origin is not None) else None
    shown = {"factor": ratio(stored, unit) if unit is not None else float(factor or 1.0)}
    if unit is not None:
        shown["unit"] = str(unit)
    if origin is not None:
        try:
            shown["origin"] = float(origin)
        except ValueError:
            if container is None:
                raise ValueError(
                    f"{where}: `origin` {origin!r} names a parameter of a run, and this layer reads a network."
                ) from None
            value, counted_in = declared_value(container, origin)
            shown["origin"] = value * (ratio(counted_in, stored) if counted_in and stored else 1.0)
    return shown


def _resolve_display(used, enc, mark, values, container, base_dir) -> dict:
    """The encoding's ``display`` as ``{channel: {name, factor, values}}``, with the ``unit`` and ``origin`` of a channel that declares them, what :func:`to_display` converts and an axis label names: the name the channel encodes, how its numbers are drawn (:func:`_display_scale`), and whether the channel is *values*, the one that draws the layer's own values (:func:`_value_channel`).

    Refused, naming the channel: a key that is not ``x``, ``y``, ``z`` or ``color``, a factor that is not positive, a coordinate two channels convert (it would be multiplied twice), and any conversion on a ``stream`` layer, which draws the model's field from the run's sidecar, where the conversion does not reach. A run that is not on disk has no numbers to convert, so its factor is a stand-in and only the unit to show is kept.
    """
    from tvbo.data.dataref import names_a_network, reference_text
    from tvbo.data.result_units import declaring_container
    from tvbo.utils import keyed_items

    declaring = declaring_container(container, base_dir) if container else None
    absent = not container and not names_a_network(used, base_dir)
    out: dict = {}
    for channel, scale in keyed_items(getattr(enc, "display", None), "display"):
        channel = str(channel)  # the dataclass form keys by a str subclass, whose repr the emitted script cannot read
        where = f"`display.{channel}` on the layer reading {reference_text(used)}"
        if channel not in ("x", "y", "z", "color"):
            raise ValueError(f"{where}: {channel!r} is not a channel; a display converts `x`, `y`, `z` or `color`.")
        if mark == "stream":
            raise ValueError(
                f"{where}: a `stream` layer draws the model's field from the run's sidecar, which a display conversion does not reach."
            )
        name = getattr(enc, channel, None)
        twin = next((c for c, shown in out.items() if name is not None and shown["name"] == name), None)
        if twin is not None:
            raise ValueError(f"{where}: {name!r} is converted by `display.{twin}` already; declare its conversion once.")
        out[channel] = {
            "name": name,
            "values": channel == values,
            **_display_scale(scale, declaring, name or used.output, where, absent),
        }
    return out


def _value_channel(mark, panel_kind, enc) -> str | None:
    """The channel a layer draws its own values on: the colour of a heatmap or a brain map, x for a vertical rule or a horizontal bar or error bar, none on a 3-D panel (whose channels each name a coordinate), and y otherwise."""
    x, y = getattr(enc, "x", None), getattr(enc, "y", None)
    if mark == "heatmap" or panel_kind in ("surface", "volume", "network", "colorbar"):
        return "color"
    if panel_kind == "line3d" or mark == "sheet":
        return None
    if (mark == "rule" and x) or (mark in ("bar", "errorbar") and y and not x):
        return "x"
    return "y"


def _shown_as(layer, channel) -> dict:
    """The conversion the numbers on *channel* of the resolved *layer* went through, empty where none did: the channel's own ``display``, or that of another channel naming the same coordinate, which :func:`to_display` converts once for both."""
    display, name = layer["display"], layer[channel]
    shared = (shown for shown in display.values() if name is not None and shown["name"] == name and not shown["values"])
    return display.get(channel) or next(shared, {})


def _default_label(layer, channel, fallback="") -> str:
    """The label a panel that declares none prints on *channel*: the name the resolved *layer* encodes there, or *fallback*, with the factor it is displayed at before it (`1000 × K`) where no unit says what it is displayed in."""
    text, shown = layer[channel] or fallback, _shown_as(layer, channel)
    return f"{shown['factor']:g} × {text}" if text and shown and "unit" not in shown and shown["factor"] != 1 else text


def _shown_unit(layer, channel, values: bool, base_dir) -> str | None:
    """The unit *channel* of a resolved *layer* is read in: the one its ``display`` converts to, else the one declared for the quantity it draws (:func:`tvbo.data.result_units.unit_of`), which is the coordinate the channel names or, where *values*, the layer's output. ``None`` where the figure rescales or transforms the quantity, since what it draws is then in no declared unit."""
    from tvbo.data.result_units import declaring_container, unit_of

    shown = _shown_as(layer, channel)
    if "unit" in shown:
        return shown["unit"]
    name = layer[channel] or (layer["output"] if values else None)
    transformed = layer["transform"] or layer["ref_transform"]
    if name is None or not layer["container"] or transformed or shown.get("factor", 1.0) != 1.0:
        return None
    return unit_of(declaring_container(layer["container"], base_dir), name)


def _label_units(drawables, unit_format: str | None, base_dir) -> None:
    """Put the unit of what each axis and colour bar shows behind its label, in place, across panels, insets and grid cells: the theme's ``unit_format`` of the unit's symbol, from the first layer drawn on the axis (:func:`_shown_unit`). An empty or blank label stays as it is, and each label of a custom drawer takes the unit of the first layer that encodes its channel. The layers a custom drawer is handed carry the same text as ``unit_text``, by channel, for the axes the drawer makes itself."""
    from tvbo.utils.units import unit_to_symbol

    def text(layer, channel, values=False):
        symbol = unit_to_symbol(_shown_unit(layer, channel, values, base_dir)) if unit_format else ""
        return unit_format.format(symbol) if symbol else ""

    def write(labels, slot, layer, channel, values=False):
        if (labels.get(slot) or "").strip():
            labels[slot] += text(layer, channel, values)

    for drawable in drawables:
        layers, kind, twin = drawable["layers"], drawable["kind"], drawable.get("twin")
        drawn = [layer for layer in layers if not layer.get("twin")]
        for layer in layers if kind == "custom" else ():
            layer["unit_text"] = {channel: text(layer, channel) for channel in "xyz" if layer[channel]}
        for channel in "xyz" if drawn else "":
            first = next((layer for layer in drawn if layer[channel]), drawn[0]) if kind == "custom" else drawn[0]
            values = kind == "cartesian" and channel == first["value_channel"]
            for labels in (drawable["axopts"], drawable["post_axopts"]):
                write(labels, f"{channel}label", first, channel, values)
        painted = next((layer for layer in layers if _is_shaded(layer)), None)
        if painted:
            write(drawable, "colorbar_label", painted, "color", painted["value_channel"] == "color")
        if kind == "colorbar" and drawable["ctx"] and drawable["ctx"]["layers"]:
            write(drawable["ctx"]["opts"], "label", drawable["ctx"]["layers"][0], "color", True)
        second = next((layer for layer in layers if layer.get("twin")), None)
        for labels in (twin["axopts"], twin["post"]) if twin else ():
            write(labels, "ylabel", second, "y", True)
        _label_units(drawable["insets"], unit_format, base_dir)


def _frame_role(layer, animation) -> str | None:
    """This layer's declared frame role, or ``None`` for a figure that does not animate.

    The role is resolved here rather than in the template so the emitted script carries a decision, not a rule to re-derive. An undeclared role stays ``None`` and the script reads it off the opened data — the dimension a layer carries is only knowable once the container is open, which is after codegen. A `stream` layer is `static` unless declared: it draws the model's field, which no frame changes.
    """
    if animation is None:
        return None
    declared = getattr(layer, "frame", None)
    if not declared and str(getattr(layer, "mark", None) or "") == "stream":
        return "static"
    return str(declared) if declared else None


# Interior drawn by a callable or sub-axes rather than by the grammar.
_DRAWER_KINDS = {"custom", "surface", "volume", "network", "grid", "line3d", "spring", "table", "equation"}

# Kinds whose interior is a built-in callable, needing no `render:` and no code_modules.
_BUILTIN_PANELS = {"surface", "volume", "network", "colorbar", "legend", "spring", "table", "equation"}

# Kinds whose axes span what no frame moves (a mesh, a brain, a picture, a key), so a movie has no extent to pin on them.
_FIXED_EXTENT_KINDS = {"surface", "volume", "network", "image", "colorbar", "legend"}


class _GridCell:
    """One cell of a ``grid`` panel: the shared ``cell:`` template with this cell's overrides.

    Shaped like a Panel so it resolves through :func:`_resolve_drawable` — a grid cell must draw exactly as the same kind draws in a mosaic slot, and a second resolution path is how the two would drift apart. It carries the grid's ``placeholder``, so a cell whose data is missing falls back to the grid's label as a mosaic panel falls back to its own, and a cell drawn from data shows none.
    """

    opts_are_resolved = True
    """Its ``opts`` are the directives the template's and the cell's declared slots resolved to, not what anyone wrote."""

    def __init__(self, template, cell, layers, opts, placeholder):
        self.kind = getattr(cell, "kind", None) or getattr(template, "kind", None)
        self.render = getattr(cell, "render", None) or getattr(template, "render", None)
        self.path = getattr(cell, "path", None) or getattr(template, "path", None)
        self.label = getattr(cell, "label", None)
        self.layers = layers
        self.opts = opts
        self.annotations = getattr(cell, "annotations", None)
        self.legend = getattr(cell, "legend", None)
        self.placeholder = placeholder
        self.number = self.number_loc = self.insets = None


_GRID_GAP = 0.02
"""The gap between a grid's cells, across and down, as a fraction of the panel, where the grid declares no ``wspace`` or ``hspace``."""


def _grid_geometry(opts, n_cells, places=None, groups=()):
    """Cell boxes and label anchors of a ``grid``, in the host panel's axes fractions.

    Rows and columns are labelled ONCE, at the left and top, which is the whole reason a paper's composite panel is one lettered panel rather than n of them: declaring each cell as its own mosaic entry repeats the row name in every cell and renumbers panels the paper letters once. The label strips are reserved out of the drawable area (``left`` and ``top``), so the cells shrink to make room instead of being drawn over.

    A column header sits just above the cells rather than at the panel's own top: parked at a fixed fraction it would leave a dead band whenever ``top`` is opened up for something else, and stop reading as belonging to its column. ``between`` writes text in the gap BEFORE each cell, which is what turns a row of maps into a paper's decomposition equation ``y = a1 x psi_1 + a2 x psi_2 + ...``.

    An unset ``nrows`` holds every cell, so declaring only ``ncols`` wraps rather than drops. An explicit ``nrows`` still caps the grid — cropping the extras deliberately.
    ``bottom`` is ``top``'s counterpart and ``right`` is ``left``'s: cells that carry tick labels or a shared axis label need that strip reserved, or the labels are drawn outside the panel's own box — and on the right that is the panel next door.

    ``xlabel``/``ylabel`` name the quantity the cells SHARE, once, in the reserved strip — the same argument that makes row and column labels grid-level rather than per-cell, applied to the axes. They are what a paper prints under and beside such a block instead of repeating one axis title ten times, and they are inert as per-cell opts because a grid's own axes is turned off. ``ylabel_side: right`` puts the label opposite ``left``, which is where it belongs when the cells carry their ticks on the right. Both sit at the strip's OUTER edge, because the strip also holds the tick labels of the cells nearest it and an axis title anchored just outside the cells is drawn straight over them.

    Every fraction is of the HOST PANEL, cells included: a cell is ``cw - wspace`` wide, so a ``wspace`` approaching ``cw`` collapses the cells rather than merely separating them.

    *places* are the cells' ``(row, column)``, which a faceted grid's groups decide (:func:`_facets`); unset, the cells fill the rows in turn. *groups* are a faceted grid's groups as ``(first row, last row, name, colour)``, each name written in the left strip as a row label is, centred on its group's rows, bold and in its colour.
    """
    rows = list(opts.get("row_labels") or [])
    cols = list(opts.get("col_labels") or [])
    ncols = int(opts.get("ncols") or (1 + max(c for _, c in places) if places else n_cells) or 1)
    places = places or [divmod(n, ncols) for n in range(n_cells)]
    nrows = int(opts.get("nrows") or 1 + max((r for r, _ in places), default=0))
    wspace, hspace = float(opts.get("wspace", _GRID_GAP)), float(opts.get("hspace", _GRID_GAP))
    named = [group for group in groups if group[2] is not None]
    left = float(opts.get("left", 0.16 if rows or named else 0.0))
    right = float(opts.get("right", 0.0))
    top = float(opts.get("top", 0.10 if cols else 0.0))
    bottom = float(opts.get("bottom", 0.0))
    cw, ch = (1.0 - left - right) / ncols, (1.0 - top - bottom) / nrows

    boxes = []
    for r, c in places:
        if r >= nrows:
            break
        boxes.append([left + c * cw + wspace / 2, 1.0 - top - (r + 1) * ch + hspace / 2, cw - wspace, ch - hspace])

    def _text(text, x, y, **kw):
        kwargs = {"ha": "center", "va": "center", **kw}
        return {
            "text": str(text),
            "x": x,
            "y": y,
            "xycoords": "axes fraction",
            "layer": None,
            "arrow": None,
            "tail": None,
            "significance": None,
            "kwargs": kwargs,
        }

    labels = []
    _col_size = {"size": float(opts["col_label_size"])} if opts.get("col_label_size") else {}
    for c, text in enumerate(cols[:ncols]):
        labels.append(
            _text(text, left + (c + 0.5) * cw, 1.0 - top + float(opts.get("col_label_pad", 0.012)), va="bottom", **_col_size)
        )
    rotation = float(opts.get("row_label_rotation", 0.0))

    def _row_label(text, middle, **kw):
        return _text(
            text,
            left * (0.55 if rotation else 0.9),
            1.0 - top - middle * ch,
            ha="center" if rotation else "right",
            **({"rotation": rotation} if rotation else {}),
            **kw,
        )

    for r, text in enumerate(rows[:nrows]):
        labels.append(_row_label(text, r + 0.5))
    size = getattr(opts.get("groups"), "label_size", None)
    for first, last, name, colour in named:
        labels.append(
            _row_label(name, (first + last + 1) / 2, weight="bold", color=colour, **({"size": size} if size else {}))
        )
    for n, text in enumerate(list(opts.get("between") or [])[:n_cells]):
        if str(text).strip():
            r, c = places[n]
            labels.append(_text(text, left + c * cw, 1.0 - top - (r + 0.5) * ch))
    if opts.get("trailing"):
        r, c = places[n_cells - 1]
        labels.append(_text(opts["trailing"], min(left + (c + 1) * cw + wspace / 4, 0.99), 1.0 - top - (r + 0.5) * ch))
    if opts.get("xlabel"):
        labels.append(_text(opts["xlabel"], left + ncols * cw / 2, float(opts.get("xlabel_pad", 0.01)), va="bottom"))
    if opts.get("ylabel"):
        pad = float(opts.get("ylabel_pad", 0.01))
        on_right = str(opts.get("ylabel_side", "left")) == "right"
        labels.append(_text(opts["ylabel"], 1.0 - pad if on_right else pad, 1.0 - top - nrows * ch / 2, rotation=90))
    return boxes, labels


def _grid_cells(panel, key, base_dir, opts) -> tuple:
    """Resolve a ``grid`` panel into positioned cell drawables, its label annotations and the bands behind its groups.

    Cells come from ``cells:`` (one entry each, with its own layers), from the panel's ``layers:``, one cell per layer drawn by the shared ``cell:`` template, or, with ``facet``, from its one layer, one cell per label along that dimension, each drawing the layer at its label and titled by it (:func:`_facets`).

    An opt named ``row.<name>`` or ``col.<name>`` supplies ``<name>`` one value per row or column, which is how an option that belongs to the ROW — the same frames shown laterally and then medially — is declared once instead of repeated in every cell of it.
    """
    template = getattr(panel, "cell", None)
    template_opts = _panel_opts(template) if template is not None else {}
    declared = list(getattr(panel, "cells", None) or [])
    layers = list(getattr(panel, "layers", None) or [])
    if declared and layers:
        raise ValueError(
            f"grid panel {key!r}: declare either `cells:` (a cell each, with its own "
            "layers) or `layers:` (one cell per layer, all drawn by `cell:`) — not both."
        )
    if not declared and not layers:
        raise ValueError(f"grid panel {key!r}: nothing to draw. Give it `layers:` (one cell each) or `cells:`.")
    if template is None and not declared:
        raise ValueError(
            f"grid panel {key!r}: `layers:` fills the grid with cells drawn by `cell:`, "
            "which declares what kind of cell they are; it is missing."
        )
    facet = opts.get("facet")
    if opts.get("groups") is not None and not facet:
        raise ValueError(f"grid panel {key!r}: `groups` orders the cells a `facet` draws, and this grid names no `facet`.")

    items, facets, places, groups = declared or layers, [], None, []
    if facet:
        faceted = _facets(panel, key, base_dir, opts)
        if faceted is None:
            return [], [], []
        facets, places, groups = faceted
        items = layers * len(facets)
    ncols = int(opts.get("ncols", len(items)) or 1)
    places = places or [divmod(n, ncols) for n in range(len(items))]
    row_opts = {k.split(".", 1)[1]: v for k, v in opts.items() if k.startswith("row.")}
    col_opts = {k.split(".", 1)[1]: v for k, v in opts.items() if k.startswith("col.")}
    cells = []
    for n, item in enumerate(items):
        r, c = places[n]
        merged = dict(template_opts)
        merged.update({k: v[min(r, len(v) - 1)] for k, v in row_opts.items() if len(v)})
        merged.update({k: v[min(c, len(v) - 1)] for k, v in col_opts.items() if len(v)})
        cell = item if declared else None
        merged.update(_panel_opts(cell) if cell is not None else {})
        if facets:
            merged["title"] = str(facets[n])
        cell_layers = list(getattr(cell, "layers", None) or []) if declared else [item]
        cells.append(_GridCell(template, cell, cell_layers, merged, getattr(panel, "placeholder", None)))

    boxes, labels = _grid_geometry(opts, len(cells), places, groups)
    resolved = [
        dict(_resolve_drawable(cell, f"{key}_cell{i}", base_dir), bounds=box)
        for i, (cell, box) in enumerate(zip(cells, boxes, strict=False))  # nrows crops: fewer boxes than cells is legal
    ]
    for entry, label in zip(resolved, facets, strict=False):
        entry["layers"][0]["sel"] = {**(entry["layers"][0]["sel"] or {}), facet: label}
    record = opts.get("groups")
    if getattr(record, "opacity", None) is None:
        return resolved, labels, []
    hspace = float(opts.get("hspace", _GRID_GAP))
    reach = hspace - (hspace / 2 if record.gap is None else record.gap)
    return resolved, labels, _group_bands(groups, boxes, places, record.opacity, reach)


def _facets(panel, key, base_dir, opts) -> tuple | None:
    """A faceted grid's cells, read when the script is generated, since they decide how many cells there are (see the ``Grid`` class's ``facet`` and the ``CellGroups`` class).

    Returns ``(labels, places, groups)``: the label of the layer each cell draws, in the order the cells are drawn; each cell's ``(row, column)``, each group starting a row and wrapping at ``ncols`` within itself, or held in one row where ``ncols`` is unset; and each group as ``(first row, last row, name, colour)``, the cells forming one group where the grid declares no ``groups``. The labels are read from the study's own containers, also while a kit binds its script to the ones its rules will write (:func:`reading_containers`). Returns ``None`` when a container is not on disk and the grid declares a ``placeholder``, which then is the panel; without one that is refused.
    """
    from tvbo.data.dataref import resolve_dim

    facet, template = opts["facet"], panel.cell
    declared, layers = list(getattr(panel, "cells", None) or []), list(getattr(panel, "layers", None) or [])
    if declared or len(layers) != 1:
        stated = f"{len(declared)} `cells:`" if declared else f"{len(layers)} layers"
        raise ValueError(f"grid panel {key!r}: `facet` draws a cell per label of one layer, and this grid declares {stated}.")
    if getattr(template, "title", None) is not None:
        raise ValueError(
            f"grid panel {key!r}: `facet` titles each cell by its label, and `cell:` declares a `title` the labels would replace."
        )
    (layer,) = layers
    if facet in (_sel_dict(layer.used) or {}):
        raise ValueError(
            f"grid panel {key!r}: `facet` draws a cell per label of {facet!r}, and its layer already selects one."
        )
    record = opts.get("groups")
    where = f"grid panel {key!r}: `groups`"
    try:
        with reading_containers({}):  # the study's own containers: a kit's are written after its script is generated
            groups = _groups_entry(record, base_dir) if record is not None else None
            da = load_layer(_resolve_layer(layer, _enum_value(template.kind), base_dir, planned=True))
            group_of = _group_of(groups["used"], where) if groups else None
    except FileNotFoundError as err:
        if getattr(panel, "placeholder", None):
            return None
        raise ValueError(f"grid panel {key!r}: `facet` reads its labels when the script is generated, and {err}") from err
    dim = resolve_dim(da, facet)
    if dim not in da.dims:
        raise ValueError(
            f"grid panel {key!r}: `facet` names {facet!r}, which is no axis of {layer.used.output!r}: {', '.join(map(str, da.dims))}."
        )
    labels = _labels_along(da, dim)
    _refuse_repeated(labels, f"grid panel {key!r}: `facet` {facet!r}")
    runs = [(None, 0, len(labels) - 1)]
    if group_of is not None:
        if set(group_of) != set(labels):
            raise ValueError(
                f"{where} places the labels {list(group_of)}, and the layer's {facet!r} runs over {labels}. A cell is drawn per label, so the groups must place every label of the layer and no other."
            )
        labels, runs = list(group_of), _group_runs(list(group_of.values()), where)
    names, colours = _group_marks(len(runs), groups, where) if groups else ([None], [None])
    ncols = int(opts.get("ncols") or max(last - first + 1 for _, first, last in runs))
    places, spans = [], []
    for (_group, first, last), name, colour in zip(runs, names, colours, strict=True):
        start = places[-1][0] + 1 if places else 0
        places += [(start + i // ncols, i % ncols) for i in range(last - first + 1)]
        spans.append((start, places[-1][0], name, colour))
    return labels, places, spans


def _group_bands(groups, boxes, places, opacity, reach) -> list:
    """The band of its colour behind each of a faceted grid's *groups*, as ``{bounds, color, opacity}`` in the host panel's axes fractions: across the panel, from the bottom of the group's last row of cells to *reach* above the top of its first (see the ``CellGroups`` class). A group ``nrows`` crops away has none."""
    bands = []
    for first, last, _name, colour in groups:
        own = [box for box, (r, _c) in zip(boxes, places, strict=False) if first <= r <= last]
        if own:
            bottom, top = min(b[1] for b in own), max(b[1] + b[3] for b in own) + reach
            bands.append({"bounds": [0.0, bottom, 1.0, top - bottom], "color": colour, "opacity": float(opacity)})
    return bands


def _inset_bounds(inset, key, i) -> list:
    """An inset's declared ``[x0, y0, w, h]``, which only a grid cell may leave unset."""
    bounds = [float(b) for b in (getattr(inset, "bounds", None) or [])]
    if len(bounds) != 4:
        raise ValueError(
            f"panel {key!r} inset {i}: `bounds:` must be [x0, y0, width, height] in host-axes "
            f"fractions, got {bounds or 'nothing'}. Only a `grid` cell may omit them — there "
            "the grid computes the position from the row and column the cell lands in."
        )
    return bounds


def _strip_entry(strip, base_dir) -> dict:
    """A panel's ``atlas_strip`` as its template entry: the recipe with its ``axis`` as plain text and ``positions``, the name of the emitted script's variable holding that axis's node positions."""
    axis = _enum_value(strip.axis)
    return {**_recipe_dict(strip), "axis": axis, "positions": f"_{axis}", "base_dir": str(base_dir)}


def _row_marks(panel, key, layers, opts, base_dir) -> dict:
    """A panel's ``row_tree`` and ``row_groups`` as template entries, ``None`` where it declares none, read when the script draws them (:func:`row_tree`, :func:`row_groups`). Both stand beside the rows of the panel's last layer, so a panel whose last layer is no heatmap is refused, as is a tree above or below the rows."""
    tree, groups = getattr(panel, "row_tree", None), getattr(panel, "row_groups", None)
    for slot, stated in (("row_tree", tree), ("row_groups", groups)):
        if stated is not None and (not layers or layers[-1]["mark"] != "heatmap"):
            raise ValueError(
                f"panel {key}: `{slot}` stands beside the rows of the panel's last layer, which only a heatmap layer draws; this panel's last layer is {layers[-1]['mark'] if layers else 'missing'!r}."
            )
    side = _enum_value(getattr(tree, "side", None)) or "left"
    if side not in ("left", "right"):
        raise ValueError(f"panel {key}: `row_tree` stands on the `left` or `right` of the rows it joins, not {side!r}.")
    entries = {"row_tree": None, "row_groups": None}
    if tree is not None:
        entries["row_tree"] = {
            "panel": key,
            "used": _resolve_layer(_UsedOnly(tree.used), "cartesian", base_dir, planned=True),
            "side": side,
            "fraction": 0.2 if tree.fraction is None else tree.fraction,
            "pad": tree.pad or 0.0,
            "color": tree.color,
            "width": tree.width,
        }
    if groups is not None:
        entries["row_groups"] = {
            **_groups_entry(groups, base_dir),
            "panel": key,
            "side": opts.get("ytick_side") or "left",
            "pad": 0.1 if groups.pad is None else groups.pad,
            "width": groups.width,
        }
    return entries


def draws(panel) -> bool:
    """Whether *panel* declares something to draw, so that a `placeholder` stands in only where its data is missing."""
    declared = any(getattr(panel, slot, None) for slot in ("layers", "cells", "render", "path"))
    return declared or str(panel.kind) in _BUILTIN_PANELS


def _resolve_drawable(panel, key, base_dir, animation=None, keyed: bool = False) -> dict:
    """Resolve one drawable — a mosaic Panel or an Inset — into its template entry.

    An inset is a panel in everything that draws, so both go through this one function and the template emits both from one partial. Splitting them would let an inset's heatmap, triangle gap or colourbar quietly diverge from the identical panel beside it.
    """
    kind = str(panel.kind)  # datamodel enum -> plain string (flavor-agnostic)
    opts = _panel_opts(panel)
    if kind == "table":
        _refuse_table_extras(panel, key)
    elif getattr(panel, "table", None) is not None:
        raise ValueError(f"panel {key}: `table` sets what a `kind: table` panel prints, and this panel is a {kind!r} one.")
    if kind == "equation":
        opts["container"] = _equation_container(panel, key, opts, base_dir)
    elif getattr(panel, "equation", None) is not None:
        raise ValueError(
            f"panel {key}: `equation` names the experiment a `kind: equation` panel typesets, and this panel is a {kind!r} one."
        )
    if opts.get("mesh_result") is not None:
        opts["mesh_result"] = _bound_container(opts["mesh_result"], base_dir, "surface panel: the mesh")
    # A grid's `layers:` belong to its cells, so they are not also drawn on the host axes.
    cells, cell_labels, bands = _grid_cells(panel, key, base_dir, opts) if kind == "grid" else ([], [], [])
    layers = (
        []
        if kind == "grid"
        else [
            _resolve_layer(layer, kind, base_dir, animation, planned=True) for layer in (getattr(panel, "layers", None) or [])
        ]
    )
    # A callable-drawn kind gets the whole opts dict; grammar panels read the axis subset.
    ctx = (
        {
            "layers": layers,
            "opts": opts,
            "key": key,
            "base_dir": str(base_dir),
            "path": resolve_path(getattr(panel, "path", None), base_dir),
            "source": getattr(panel, "source", None),
            "capture": _recipe_dict(getattr(panel, "capture", None)),
        }
        if kind == "custom" or kind in _BUILTIN_PANELS
        else None
    )
    # One colourbar per panel (not per layer — a split matrix is two layers, one scale), suppressed with `colorbar: false` where the paper prints none. It is slim by default: matplotlib's own default steals ~20% of a small panel's width. A heatmap is unreadable without its scale, so it carries one by default; a scatter shaded by a third quantity still reads as a scatter, and a row of them conventionally shares ONE bar, so that case opts in with `colorbar: true`.
    _mappable = any(_is_shaded(layer) for layer in layers)
    _default_on = any(layer["mark"] == "heatmap" for layer in layers)
    colorbar = _mappable and bool(opts.get("colorbar", _default_on))
    colorbar_kwargs = {"fraction": opts.get("colorbar_fraction", 0.046), "pad": opts.get("colorbar_pad", 0.04)}
    # A scale drawn under its own x-axis, the way a scatter's third quantity is conventionally keyed.
    for name, kw in (("colorbar_orientation", "orientation"), ("colorbar_location", "location")):
        if opts.get(name):
            colorbar_kwargs[kw] = str(opts[name])
    if opts.get("colorbar_aspect"):
        colorbar_kwargs["aspect"] = float(opts["colorbar_aspect"])
    if opts.get("colorbar_shrink") is not None:
        colorbar_kwargs["shrink"] = float(opts["colorbar_shrink"])
    if opts.get("colorbar_extend"):
        colorbar_kwargs["extend"] = str(opts["colorbar_extend"])
    # Default the axis labels to the first layer's x-dim / output and the display it declares; opts override them.
    axopts = _axopts(panel)
    axopts.update(_key_entries(layers, key, axopts, keyed))
    # A DECLARED frame (the paper's own tick marks and ranges) is re-applied after the theme's axis rule has placed everything nobody declared, so intent written in the spec is never replaced by it. A custom panel's declared labels and legend go on then too, because its drawer gets no axis pass of its own and nothing else would apply them.
    post = {k: v for k, v in axopts.items() if k in _POST_FORMAT_OPTS or (kind == "custom" and k in _DRAWER_DIRECTIVES)}
    if kind in ("cartesian", "heatmap", "line3d") and layers:
        axopts.setdefault("xlabel", _default_label(layers[0], "x"))
        axopts.setdefault("ylabel", _default_label(layers[0], "y", layers[0]["output"]))
    if kind == "line3d" and layers:
        axopts.setdefault("zlabel", _default_label(layers[0], "z"))
    twin = _twin_axis(panel, key, kind, layers, axopts)
    grid_lines = _panel_grid(panel, key, kind)
    type_scales = _panel_type_scales(panel, key, kind)
    placeholder = getattr(panel, "placeholder", None)
    # A built-in kind names no `render:` and falls back to the callable core registers.
    render = getattr(panel, "render", None) or (kind if kind in _BUILTIN_PANELS else None)
    path = resolve_path(getattr(panel, "path", None), base_dir)
    # Nothing to draw at all, not even a grid's cells: the placeholder IS the panel, not a fallback. Without this the guarded draw succeeds silently (no layer raises) and the slot renders as an empty 0-1 axes instead of the honest label.
    placeholder_only = bool(placeholder) and not (cells if kind == "grid" else draws(panel))
    source = getattr(panel, "source", None)
    # An image with a `source` is a build product the script renders before drawing it, from a source resolved as `path` is so the script runs from any directory; writing the script runs nothing.
    capture = (
        {
            "source": str(source),
            "spec": _recipe_dict(getattr(panel, "capture", None)),
            "base_dir": str(Path(base_dir).resolve()),
        }
        if kind == "image" and source and path
        else None
    )
    strip = getattr(panel, "atlas_strip", None)
    if strip and (not layers or layers[-1]["mark"] not in _STRIP_MARKS):
        raise ValueError(
            f"panel {key}: `atlas_strip` is drawn beside the node axis of the panel's last layer, which only a {' or '.join(_STRIP_MARKS)} layer places; this panel's last layer is {layers[-1]['mark'] if layers else 'missing'!r}."
        )
    return {
        "key": key,
        "kind": kind,
        "fill_cell": bool(opts.get("fill_cell")),
        "aspect": opts.get("aspect"),
        "drawer": kind in _DRAWER_KINDS,
        "title": _title(panel, key, base_dir),
        "path": path,
        "capture": capture,
        "render": render,
        "placeholder": placeholder,
        "placeholder_only": placeholder_only,
        "layers": layers,
        "colorbar": colorbar,
        "colorbar_kwargs": colorbar_kwargs,
        "colorbar_label": opts.get("colorbar_label"),
        "colorbar_outline_width": 0.5,
        # Ticks written out to this many decimals instead of a shared multiplier. A slim bar has nowhere to put an exponent, so a range like 1e-4 otherwise reads as "3, 0, -1" — the axis is then silently wrong by four orders of magnitude.
        "colorbar_decimals": opts.get("colorbar_decimals"),
        # A paper's colourbar tick set is declared intent exactly as `xticks` is, and often carries meaning of its own — the two end values of a deliberately narrow range.
        "colorbar_ticks": opts.get("colorbar_ticks"),
        "colorbar_tick_count": tick_count(opts.get("colorbar_tick_count"), opts.get("colorbar_ticks")),
        # Cells of blank band between two triangle layers, so the halves read as two quantities rather than one field (the paper's own `extra_diagonal`).
        "triangle_gap": int(opts.get("triangle_gap", 0) or 0),
        "atlas_strip": _strip_entry(strip, base_dir) if strip else None,
        **_row_marks(panel, key, layers, opts, base_dir),
        "bands": bands,
        "axopts": axopts,
        "post_axopts": {} if placeholder_only else post,
        "ctx": ctx,
        "annotations": _annotations(panel, base_dir) + cell_labels,
        "groups": [g for g in (_group_axis(opts, "x"), _group_axis(opts, "y")) if g],
        "number_loc": getattr(panel, "number_loc", None),
        "number": getattr(panel, "number", None),
        **({"twin": twin} if twin else {}),
        **({"grid_lines": grid_lines} if grid_lines else {}),
        **({"type_scales": type_scales} if type_scales else {}),
        "insets": cells
        + [  # a grid cell IS an inset; only who computes the bounds differs
            dict(_resolve_drawable(inset, f"{key}_inset{i}", base_dir), bounds=_inset_bounds(inset, key, i))
            for i, inset in enumerate(getattr(panel, "insets", None) or [])
        ],
    }


_TWIN_SLOTS = {"label": "ylabel", "limits": "ylim", "ticks": "yticks", "scale": "yscale"}
"""Each `SecondAxis` attribute and the panel directive it is on the twin, so the twin is drawn by the pass that draws the panel's own axes."""


def _twin_axis(panel, key, kind, layers, axopts) -> dict | None:
    """A panel's second y axis as its template entry: the directives drawn on it, the colour of its labels and ticks, and the panel's legend as the keyword arguments of the one key drawn on the twin, which holds the marks of both axes and sits above them.

    ``None`` when no layer declares ``twin``. A ``twin_y`` no layer is drawn on, and a twin layer on any kind but ``cartesian``, are refused. The declared limits, ticks and scale are re-applied after the theme's axis rule, as a panel's are (``post``).
    """
    declared = getattr(panel, "twin_y", None)
    if not any(layer.get("twin") for layer in layers):
        if declared is not None:
            raise ValueError(
                f"panel {key}: `twin_y` describes a second axis no layer is drawn on; mark that layer `twin: true`."
            )
        return None
    if kind != "cartesian":
        raise ValueError(
            f"panel {key}: a `twin: true` layer is drawn on a second y axis, which only a `cartesian` panel has, not a {kind!r} one."
        )
    spec = _plain(declared) or {}
    axopts_twin = {
        directive: ([float(v) for v in spec[slot]] if slot in ("limits", "ticks") else _enum_value(spec[slot]))
        for slot, directive in _TWIN_SLOTS.items()
        if spec.get(slot) not in (None, [])
    }
    legend = {k: axopts.pop(k) for k in (*_LEGEND_DIRECTIVES, *_KEY_ENTRY_DIRECTIVES) if k in axopts}
    return {
        "axopts": axopts_twin,
        "post": {k: v for k, v in axopts_twin.items() if k in _POST_FORMAT_OPTS},
        "color": resolve_color(spec.get("color")),
        "legend": _legend_kwargs(legend) if legend.get("legend") else None,
        "entries": {k: legend[k] for k in _KEY_ENTRY_DIRECTIVES if k in legend},
    }


def _keyed_panels(figure) -> dict:
    """``{key panel: [panels it keys]}`` for every ``kind: legend`` panel that names ``panels``, refused where one is unknown, draws no marks of its own, or stands beside entries typed by hand."""
    panels = dict(_items(figure.panels))
    keyed = {}
    for key, panel in panels.items():
        legend = getattr(panel, "legend", None)
        sources = [str(s) for s in (getattr(legend, "panels", None) or [])]
        if not sources:
            continue
        if _enum_value(getattr(panel, "kind", None)) != "legend":
            raise ValueError(
                f"panel {key}: `legend.panels` names what a `kind: legend` panel keys; a panel's own key takes its entries from its own marks."
            )
        typed = [slot for slot in ("labels", "colors", "linestyles", "markers", "handles") if getattr(legend, slot, None)]
        if typed:
            raise ValueError(
                f"panel {key}: `legend.panels` takes labels and looks from the marks, so {', '.join(f'`{t}`' for t in typed)} beside it would be ignored."
            )
        stray = [
            s
            for s in sources
            if s not in panels or _enum_value(getattr(panels[s], "kind", None)) in ("legend", "colorbar", "grid")
        ]
        if stray:
            raise ValueError(
                f"panel {key}: `legend.panels` names {stray}, which are not panels that draw marks; the figure has {list(panels)}."
            )
        keyed[key] = sources
    return keyed


def _key_entries(layers, key, axopts, keyed: bool = False) -> dict:
    """The key-entry directives the layers of panel *key* declare: the labels keyed by their marker alone, and the declared ``order`` with each label written as a template standing for the labels printed from it.

    Refused where the panel draws no key and no free-standing one names it (*keyed*), since the entry they shape is never drawn.
    """
    labels = [layer["style"].get("label") for layer in layers]
    markers = [label for label, layer in zip(labels, layers, strict=True) if layer.get("legend_marker")]
    printed = [label for label in labels if isinstance(label, _PrintedLabel)]
    if (markers or printed) and not (axopts.get("legend") or keyed):
        slots = [slot for slot, stated in (("legend_marker", markers), ("label_used", printed)) if stated]
        raise ValueError(
            f"panel {key}: {' and '.join(f'`{s}`' for s in slots)} shape an entry of the key, and the panel declares no `legend`."
        )
    order = _printed_order(axopts.get("legend_order"), printed)
    return {**({"key_markers": markers} if markers else {}), **({"legend_order": order} if order else {})}


def _printed_order(order, printed) -> list:
    """A key's declared *order* with each label written as a template standing for the labels *printed* from it."""
    return [match for name in order or [] for match in ([p for p in printed if p == name] or [name])]


def _shared_keys(keyed: dict, panels: list[dict]) -> list[dict]:
    """The free-standing keys of :func:`_keyed_panels` as the template draws them: the key's panel, each panel it keys with the labels keyed there by their marker alone, the key's options, and whether a keyed panel may stand as its placeholder, which leaves the key without that panel's marks."""
    by_key = {p["key"]: p for p in panels}
    keys = []
    for key, sources in keyed.items():
        drawn = [by_key[s] for s in sources]
        labels = [layer["style"].get("label") for p in drawn for layer in p["layers"]]
        opts = by_key[key]["ctx"]["opts"]
        order = _printed_order(opts.get("order"), [label for label in labels if isinstance(label, _PrintedLabel)])
        markers = [(p["twin"]["entries"] if p.get("twin") else p["axopts"]).get("key_markers") for p in drawn]
        keys.append(
            {
                "key": key,
                "sources": list(zip(sources, markers, strict=True)),
                "opts": {**opts, **({"order": order} if order else {})},
                "partial": any(p["placeholder"] for p in drawn),
            }
        )
    return keys


def _legend_kwargs(directives: dict) -> dict:
    """A panel's resolved legend directives as the keyword arguments of the backend's legend call; an unstated one is left to the theme."""
    out = {"loc": directives["legend"]} if isinstance(directives["legend"], str) else {}
    for directive, kwarg, cast in (
        ("legend_frame", "frameon", bool),
        ("legend_columns", "ncols", int),
        ("legend_title", "title", str),
        ("legend_handle_length", "handlelength", float),
    ):
        if directives.get(directive) is not None:
            out[kwarg] = cast(directives[directive])
    return out


def output_format(figure) -> str:
    """The file extension a figure's render writes, without the dot.

    An animated figure's output is its movie, so the animation's container replaces the still's format rather than sitting beside it — a figure written as both a png and a gif is two artefacts claiming to be one figure. Asked by ``figure_outputs`` and by the renderer, so the name they agree on is derived once.
    """
    animation = _animation(figure)
    if animation:
        return animation["format"]
    return str(theme_spec(figure).get("format") or "png").lstrip(".")


def _animated_sources(drawables) -> list:
    """``(container, output)`` of every layer whose data the frames advance through.

    Collected across panels, their insets and their grid cells, because the frame count is a property of the FIGURE: two panels reading different runs must not end up at different instants. A `static` layer is left out — it is the backdrop, and its length says nothing about how long the movie is. A `cursor` layer is measured: it marks the frame at its own coordinate, so its data bounds the frames like a moving layer's, and in a figure where the cursor is the only thing that moves it is what the frames advance through.
    """
    sources: list = []
    for drawable in drawables:
        for layer in drawable.get("layers") or []:
            if layer.get("frame") == "static":
                continue
            pair = [layer["container"], layer["output"]]
            if pair not in sources:
                sources.append(pair)
        sources.extend(pair for pair in _animated_sources(drawable.get("insets") or []) if pair not in sources)
    return sources


def _measured_panels(drawables) -> list:
    """Keys of the panels a movie draws ahead of its frames to pin their axes: those with a layer the frames may move, on axes whose extent follows the values drawn.

    Every other panel spans the same extent on every frame, so drawing it ahead only repeats work, and for a surface that work is the costliest draw in the figure.
    """
    return [
        d["key"]
        for d in drawables
        if d["kind"] not in _FIXED_EXTENT_KINDS and any(layer.get("frame") != "static" for layer in d["layers"])
    ]


def _animation(figure) -> dict | None:
    """The figure's animation as the flat dict the template consumes, or ``None`` for a still."""
    spec = getattr(figure, "animation", None)
    if spec is None:
        return None
    fmt = str(getattr(spec, "format", None) or "gif").lstrip(".").lower()
    if fmt not in ("gif", "mp4"):
        raise ValueError(f"figure animation: format {fmt!r} is not one of gif, mp4.")
    frames = getattr(spec, "frames", None)
    still = getattr(spec, "still", None)
    return {
        "over": str(spec.over),
        "frames": int(frames) if frames is not None else None,
        "fps": int(getattr(spec, "fps", None) or 20),
        "format": fmt,
        "still": int(still) if still is not None else None,
        "window": _animation_window(getattr(spec, "window", None)),
    }


def _animation_window(window) -> list[float] | None:
    """``Animation.window`` as ``[start, end]`` floats, refusing anything that is not one ascending pair."""
    if not window:
        return None
    bounds = [float(v) for v in window]
    if len(bounds) != 2 or bounds[0] >= bounds[1]:
        raise ValueError(f"figure animation: window {bounds} must be one ascending pair [start, end].")
    return bounds


_PANEL_GRID = {"horizontal": "y", "vertical": "x", "both": "both"}
"""The axis matplotlib grids for each of a panel's ``grid_lines``: horizontal lines stand at the y ticks."""


def _panel_grid(panel, key, kind) -> str | None:
    """The matplotlib axis a panel's declared ``grid_lines`` grids, ``"none"`` for a panel that clears the theme's grid, or None when it declares none.

    Only a panel with two data axes has ticks to stand grid lines at, so any other kind refuses the slot rather than accepting and ignoring it.
    """
    grid = getattr(panel, "grid_lines", None)
    if grid is None:
        return None
    if kind not in ("cartesian", "heatmap"):
        raise ValueError(
            f"panel {key}: `grid_lines` stands lines at the ticks of a `cartesian` or `heatmap` panel, not a {kind!r} one."
        )
    return _PANEL_GRID.get(_enum_value(grid), "none")


def _panel_type_scales(panel, key, kind) -> dict:
    """A panel's own ``title_scale`` and ``legend_scale`` as the rcParams they size, each a multiple of the body size, read as the theme's own type scales are.

    A scale for text the panel does not print would be accepted and ignored, so a ``title_scale`` without a title and a ``legend_scale`` on a panel with no legend are refused.
    """
    has = {
        "title_scale": bool(getattr(panel, "title", None)),
        "legend_scale": bool(getattr(panel, "legend", None)) or kind == "legend",
    }
    out = {}
    for slot, printed in has.items():
        scale = getattr(panel, slot, None)
        if scale is None:
            continue
        if not printed:
            raise ValueError(
                f"panel {key}: `{slot}` sizes text this panel does not print; it declares no {slot.split('_')[0]}."
            )
        out.update(dict.fromkeys(_TYPE_SCALES[slot], float(scale)))
    return out


_SCATTER_EDGE_ALIASES = {"linewidth": "linewidths", "lw": "linewidths", "edgecolor": "edgecolors", "ec": "edgecolors"}
"""The other spellings matplotlib's ``scatter`` takes for its point outline's weight and colour."""


def _theme_reach(drawables, theme: dict) -> None:
    """Carry the theme's declared line weights and tick direction to the marks matplotlib does not take them from, in place, across panels, insets and grid cells.

    ``axis_width`` frames every colour bar, ``colorbar_outline`` draws or hides a standalone one's frame and ``tick_direction`` ticks it, ``line_width`` draws every panel rule that states no width of its own, and ``marker_edge_width`` and ``marker_edge_color`` outline every scatter point whose layer states no ``linewidths`` or ``edgecolors`` of its own; a scatter takes neither from the rcParams, and its layer's colour would otherwise colour the edge too. ``tick_format: shortest`` or ``repr``, which no rcParam states, becomes the tick format of every cartesian and heatmap axis that declares none of its own. A slot the theme leaves unset changes nothing, so each mark keeps what it is drawn with without a theme.
    """
    bar = {slot: theme[slot] for slot in ("axis_width", "colorbar_outline", "tick_direction") if theme.get(slot) is not None}
    rule_width = theme.get("line_width")
    edges = {}
    if theme.get("marker_edge_width") is not None:
        edges["linewidths"] = float(theme["marker_edge_width"])
    if theme.get("marker_edge_color") is not None:
        edges["edgecolors"] = resolve_color(theme["marker_edge_color"])
    for drawable in drawables:
        if theme.get("tick_format") in ("shortest", "repr") and drawable["kind"] in ("cartesian", "heatmap"):
            for opts in (drawable["axopts"], *([drawable["post_axopts"]] if not drawable.get("placeholder_only") else [])):
                opts.setdefault("xtick_format", theme["tick_format"])
                opts.setdefault("ytick_format", theme["tick_format"])
        if "axis_width" in bar:
            drawable["colorbar_outline_width"] = float(bar["axis_width"])
        if bar and drawable["kind"] == "colorbar" and drawable["ctx"] is not None:
            drawable["ctx"]["theme"] = bar
        for rule in ("axhline", "axvline", "axline"):
            if rule_width is not None and rule in drawable["axopts"]:
                widths = drawable["axopts"].get(f"{rule}_width") or [None] * len(drawable["axopts"][rule])
                drawable["axopts"][f"{rule}_width"] = [float(rule_width) if w is None else w for w in widths]
        for layer in drawable["layers"]:
            if edges and layer["mark"] == "scatter":
                own = {_SCATTER_EDGE_ALIASES.get(k, k) for k in layer["style"]}
                layer["style"].update({k: v for k, v in edges.items() if k not in own})
        _theme_reach(drawable["insets"], theme)


def outline_cells(ax, mesh, color, width=None, straight=False) -> None:
    """Trace the edge of the cells *mesh* paints on *ax*: the rim of a whole matrix, the stepped edge of a triangle, the border of any region its masked or non-finite cells leave.

    An edge is drawn wherever a painted cell meets an unpainted one or the border of the grid, so the line follows exactly the cells the reader sees, at the mesh's own cell corners. With *straight* the painted cells are one triangle and its outline is the three straight sides through the corners of its bounding cells, the diagonal drawn as one line rather than a staircase. *width* unset takes the axes' line weight. The line is not clipped, so the half of it outside the matrix is drawn too.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    corners = np.asarray(mesh.get_coordinates())
    values = mesh.get_array()
    painted = ~(np.ma.getmaskarray(values) | ~np.isfinite(np.ma.getdata(values).astype(float)))
    painted = painted.reshape(corners.shape[0] - 1, corners.shape[1] - 1)
    style = {
        "linewidth": plt.rcParams["axes.linewidth"] if width is None else float(width),
        "capstyle": "projecting",
        "zorder": mesh.get_zorder() + 0.5,
        "clip_on": False,
    }
    if straight:
        rows, cols = np.nonzero(painted)
        r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
        around = [((r0, c0), (r0, c0)), ((r0, c1), (r0, c1 + 1)), ((r1, c1), (r1 + 1, c1 + 1)), ((r1, c0), (r1 + 1, c0))]
        ax.add_patch(
            Polygon([corners[corner] for cell, corner in around if painted[cell]], fill=False, edgecolor=color, **style)
        )
        return
    rim = np.pad(painted, 1)
    rows, cols = np.nonzero(rim[1:, 1:-1] != rim[:-1, 1:-1])
    down_rows, down_cols = np.nonzero(rim[1:-1, 1:] != rim[1:-1, :-1])
    segments = np.concatenate(
        [
            np.stack([corners[rows, cols], corners[rows, cols + 1]], axis=1),
            np.stack([corners[down_rows, down_cols], corners[down_rows + 1, down_cols]], axis=1),
        ]
    )
    ax.add_collection(LineCollection(segments, colors=color, linewidths=style.pop("linewidth"), **style), autolim=False)


def _script_helpers(drawables) -> list[str]:
    """The adapter helpers the emitted script imports beyond its fixed set: ``box_mark`` for a box layer, ``network_layer`` for a layer reading a network, ``outline_cells`` for an outlined heatmap layer, ``row_tree`` and ``row_groups`` for a heatmap panel's tree and groups and ``shared_colour_limits`` for a member of a ``share_color`` group (marked by :func:`_colour_groups`), found across panels, insets and grid cells. Imported only where used, so a script that needs none is what it always was."""
    found: set = set()
    for drawable in drawables:
        found |= {"shared_colour_limits"} if drawable.get("colour_group") is not None else set()
        for layer in drawable.get("layers") or []:
            found |= {"box_mark"} if layer["mark"] == "box" else set()
            found |= {"network_layer"} if layer.get("network") else set()
            found |= {"outline_cells"} if layer.get("outline") else set()
            found |= {"shared_colour_limits"} if layer.get("colour_group") is not None else set()
        found |= {name for name in ("row_tree", "row_groups") if drawable.get(name)}
        found |= set(_script_helpers(drawable.get("insets") or []))
    return sorted(found)


_SHARED_SCALE = tuple(_COLORBAR_PANEL_DIRECTIVES[a] for a in (*_SCALE_ATTRS, "center"))
"""What a member of a ``share_color`` group declares for the whole group, in the names a colour bar's options and a heatmap layer's style both carry: a colour bar any of them, a heatmap layer its ``colormap`` and, in ``style.opts``, its two ends and ``center``."""


def _nested(drawable):
    """*drawable* and every inset and grid cell inside it, at any depth."""
    yield drawable
    for inset in drawable["insets"]:
        yield from _nested(inset)


def _colour_members(drawable, where):
    """What *drawable* puts on the scale of the ``share_color`` group *where* names, as ``(member, the scale it declares, its name in an error, the layers it reads)``: each heatmap layer it draws, and itself when it is a colour bar.

    A kind a drawer paints (``_DRAWER_KINDS``) is refused, since its drawing takes no limits from a group; a ``grid`` is not, since it only holds cells, each a drawable of its own.
    """
    kind, key = drawable["kind"], drawable["key"]
    if drawable["drawer"] and kind != "grid":
        raise ValueError(
            f"{where}: {key!r} is a {kind} panel, whose drawing takes no limits from a group; a group sets the scale of heatmap layers and colour bars."
        )
    for layer in drawable["layers"]:
        if layer["mark"] == "heatmap":
            yield (
                layer,
                {a: layer["style"].get(a) for a in _SHARED_SCALE},
                f"heatmap layer {layer['output']!r} in {key!r}",
                [layer],
            )
    if kind == "colorbar":
        ctx = drawable["ctx"]
        yield drawable, {a: ctx["opts"].get(a) for a in _SHARED_SCALE}, f"colour bar {key!r}", ctx["layers"]


def _share_groups(figure, slot) -> list[list[str]]:
    """The panel keys of each group the figure's ``share_<slot>`` lists, each entry split at its commas, blanks dropped."""
    return [[k.strip() for k in str(g).split(",") if k.strip()] for g in (getattr(figure, f"share_{slot}", None) or [])]


def _colour_groups(figure, panels) -> list[dict]:
    """Each ``share_color`` group of *figure* as the arguments of :func:`shared_colour_limits`: the layers its values are pooled from and the scale its members declare.

    A group reaches every heatmap layer and every ``kind: colorbar`` drawable in its panels, their insets and grid cells included (:func:`_colour_members`), and marks each with the group's index under ``colour_group``, which the emitted script draws it at. Refused, naming the group: a key that is no panel of the figure, a panel in two groups, a panel that draws no heatmap and holds no colour bar, a group that reads no layer, and two members declaring one end, rule, colormap or centre of the scale differently.
    """
    drawables = {p["key"]: p for p in panels}
    keyed = _share_groups(figure, "color")
    entries = [",".join(keys) for keys in keyed]
    owner: dict = {}
    groups = []
    for index, (entry, keys) in enumerate(zip(entries, keyed, strict=True)):
        where = f"share_color group {entry!r}"
        layers, declared = [], {}
        for key in dict.fromkeys(keys):
            if key not in drawables:
                raise ValueError(f"{where}: there is no panel {key!r} in the figure.")
            if owner.setdefault(key, index) != index:
                raise ValueError(
                    f"{where}: panel {key!r} is in two `share_color` groups, this one and {entries[owner[key]]!r}; a panel is drawn on one colour scale."
                )
            members = [m for drawable in _nested(drawables[key]) for m in _colour_members(drawable, where)]
            if not members:
                raise ValueError(
                    f"{where}: panel {key!r} draws no heatmap and holds no colour bar, so it has no colour scale to share."
                )
            for member, scale, name, read in members:
                member["colour_group"] = index
                layers += read
                for attr, value in scale.items():
                    if value is None:
                        continue
                    first, by = declared.setdefault(attr, (value, name))
                    if first != value:
                        raise ValueError(
                            f"{where}: {by} declares `{attr}: {first}` and {name} `{attr}: {value}`; the group is drawn on one scale, so declare it once, or alike."
                        )
        if not layers:
            raise ValueError(
                f"{where}: none of its heatmaps and colour bars reads a layer, so there are no values to set its scale from."
            )
        groups.append({"layers": layers, "scale": {attr: value for attr, (value, _) in declared.items()}})
    return groups


def _backdrops(figure) -> list[dict]:
    """Each of *figure*'s ``backdrops`` as the entry :func:`backdrop` prints: its ``bounds``, its tint resolved, ``surface`` when unset, and the edge it fades toward. Refused, naming the backdrop: ``bounds`` that are not four numbers between 0 and 1 with each upper corner past its lower one, and a colour matplotlib does not read."""
    from matplotlib.colors import is_color_like

    out = []
    for n, declared in enumerate(getattr(figure, "backdrops", None) or []):
        bounds = [float(v) for v in declared.bounds or []]
        if (
            len(bounds) != 4
            or not all(0.0 <= v <= 1.0 for v in bounds)
            or not (bounds[0] < bounds[2] and bounds[1] < bounds[3])
        ):
            raise ValueError(
                f"backdrop {n}: `bounds` {bounds} is no rectangle on the page; it is `[x0, y0, x1, y1]` in fractions of the figure, each between 0 and 1 and each upper corner past its lower one."
            )
        color = resolve_color(declared.color or "surface")
        if not is_color_like(color):
            raise ValueError(
                f"backdrop {n}: `color` {declared.color!r} is no colour; it is a palette role, a hue or any colour matplotlib reads."
            )
        out.append({"bounds": bounds, "color": color, "fade": _enum_value(declared.fade)})
    return out


def _connectors(figure, panels, base_dir) -> list[dict]:
    """Each of *figure*'s ``connectors`` as the entry :func:`connector` draws: its ends (:func:`_connector_end`), its ``via`` points as ``[x, y]`` in figure fractions with ``None`` for a coordinate kept from the point before, and its line's colour, weight, head and dot. Refused, naming the connector: a waypoint stating neither coordinate and a head matplotlib does not know."""
    from matplotlib.patches import ArrowStyle

    drawables = {p["key"]: p for p in panels}
    out = []
    for n, declared in enumerate(getattr(figure, "connectors", None) or []):
        where = f"connector {n}"
        via = [[point.x, point.y] for point in declared.via or []]
        empty = next((i for i, (x, y) in enumerate(via) if x is None and y is None), None)
        if empty is not None:
            raise ValueError(
                f"{where}: `via` {empty} states neither `x` nor `y`, so it is the point before it and adds nothing."
            )
        head = declared.head or "-|>"
        try:
            ArrowStyle(head)
        except ValueError as err:
            raise ValueError(f"{where}: `head` {head!r} is no arrow style matplotlib knows ({err}).") from err
        out.append(
            {
                "connector": n,
                "start": _connector_end(declared.start, drawables, base_dir, where),
                "end": _connector_end(declared.end, drawables, base_dir, where),
                "via": via,
                "color": resolve_color(declared.color or "ink"),
                "width": declared.width,
                "head": head,
                "dot": declared.dot,
            }
        )
    return out


def _connector_end(end, drawables, base_dir, where) -> dict:
    """Where a connector's *end* stands, as ``{key, layer, x, y}``: ``key`` the drawable it stands on, a mosaic panel or a grid cell, which is marked ``anchor`` so the emitted script keeps its axes; with a binding, ``layer`` its point, resolved with the ``x`` and ``y`` conversions of the drawable's last layer, ``x`` and ``y`` the coordinates that layer encodes on those channels, ``heatmap`` that layer where it is a heatmap, whose cells place the point (:func:`_drawn_at`), and ``gap`` the panel's ``triangle_gap``; without one, ``layer`` ``None`` and ``x`` and ``y`` the axes fractions. An end on a cell of a grid that is its placeholder as a whole, as a faceted one is while its container is not on disk, stands on the grid's own axes, so the connector is left out with it. Refused, naming the connector *where*: a panel the figure does not have, a ``cell`` on a panel that is no grid or beyond its cells, an end stating a binding beside ``x`` or ``y``, neither, or only one of ``x`` and ``y``, and a binding on a drawable whose last layer encodes no ``x`` or no ``y``."""
    panel = drawables.get(end.panel)
    if panel is None:
        raise ValueError(f"{where}: there is no panel {end.panel!r} in the figure.")
    drawable, name = panel, f"panel {end.panel!r}"
    if end.cell is not None:
        if panel["kind"] != "grid":
            raise ValueError(
                f"{where}: `cell` {end.cell} names a cell of a grid, and {name} is no grid but a {panel['kind']!r} one."
            )
        if panel["placeholder_only"]:
            return {"key": panel["key"], "layer": None, "x": 0.5, "y": 0.5}
        cells = [d for d in panel["insets"] if d["key"].startswith(f"{panel['key']}_cell")]
        if not 0 <= end.cell < len(cells):
            raise ValueError(f"{where}: there is no cell {end.cell} of {name}, which draws {len(cells)} cells.")
        drawable, name = cells[end.cell], f"cell {end.cell} of {name}"
        drawable["anchor"] = True
    if end.used is None:
        if end.x is None and end.y is None:
            raise ValueError(f"{where}: its end on {name} states neither a binding nor `x` and `y`, so it stands nowhere.")
        if end.x is None or end.y is None:
            raise ValueError(f"{where}: an end in axes fractions needs both `x` and `y`, and its end on {name} states one.")
        return {"key": drawable["key"], "layer": None, "x": float(end.x), "y": float(end.y)}
    if end.x is not None or end.y is not None:
        raise ValueError(f"{where}: an end stands at a binding's point or at `x` and `y`, and its end on {name} states both.")
    layer = drawable["layers"][-1] if drawable["layers"] else None
    if layer is None or not (layer["x"] and layer["y"]):
        encodes = "draws no layer" if layer is None else f"has a last layer encoding `x` {layer['x']!r} and `y` {layer['y']!r}"
        raise ValueError(
            f"{where}: a bound end stands at the coordinates the last layer of {name} encodes as `x` and `y`, and {name} {encodes}."
        )
    point = _resolve_layer(_UsedOnly(end.used), "cartesian", base_dir, planned=True)
    point["display"] = {channel: shown for channel, shown in layer["display"].items() if channel in ("x", "y")}
    return {
        "key": drawable["key"],
        "layer": point,
        "x": layer["x"],
        "y": layer["y"],
        "heatmap": layer if layer["mark"] == "heatmap" else None,
        "gap": drawable["triangle_gap"],
    }


def build_context(figure, base_dir, outfile: str) -> dict:
    """Resolve a ``Figure`` into the template context (all IO paths + names resolved), with the figure's palette in force while the panels resolve, so a role a layer names becomes a colour here."""
    from tvbo.plot import axis_rule as _axis_rule
    from tvbo.plot import palette as _palette_mod

    base_dir = Path(base_dir)
    theme = theme_spec(figure, base_dir)
    _palette_mod.use({k: v for k, v in theme.items() if k in _palette_mod.FIELDS})
    animation = _animation(figure)
    keys = _keyed_panels(figure)
    keyed = {source for sources in keys.values() for source in sources}
    panels = [_resolve_drawable(panel, key, base_dir, animation, keyed=key in keyed) for key, panel in _items(figure.panels)]
    _theme_reach(panels, theme)
    _label_units(panels, theme.get("unit_format"), base_dir)
    colour_groups = _colour_groups(figure, panels)
    connectors = _connectors(figure, panels, base_dir)
    backdrops = _backdrops(figure)
    if figure.layout:
        layout = _mosaic(str(figure.layout).replace("/", "\n"))  # bsplot mosaics split rows on newline
    else:
        # One row of the declared keys. A multi-character key has to go out as a token row: concatenated it would read as one cell per character.
        names = [str(p["key"]) for p in panels] or ["a"]
        layout = [names] if any(len(k) > 1 for k in names) else "".join(names)
    fmt = theme.get("panel_number_format") or "{}"
    fig_loc = theme.get("panel_number_loc")  # unset -> keep bsplot's own default placement
    font_size = theme.get("font_size")
    letter_scale = theme.get("panel_number_scale") or _PANEL_NUMBER_SCALE
    number_size = getattr(figure, "panel_number_size", None) or (font_size * letter_scale if font_size else None)
    offset = [float(v) for v in (theme.get("panel_number_offset") or [])]
    reading = {key: n for n, key in enumerate(_panel_layout_order(figure))}
    seen: set[str] = set()
    for p in sorted(panels, key=lambda p: reading.get(p["key"], len(reading))):
        override = p.pop("number", None)  # overrides the mosaic key; "false" drops the letter (many cells, one paper panel)
        ident = _letter_identity(override, p["key"], seen)
        if ident is None:
            p["letter"] = None
            p["number_kwargs"] = {}
            continue
        p["letter"] = fmt.format(letter_case(ident, theme.get("panel_number_case")))
        place = {"option": "numbers"}  # label is given verbatim, no int->letter conversion
        if theme.get("panel_number_weight"):
            place["fontweight"] = theme["panel_number_weight"]
        loc = p["number_loc"] or fig_loc
        if loc:  # only override placement when a corner was asked for
            # loc is a Corner enum whose str() is the corner text in both datamodel flavors.
            place.update(_PANEL_NUM_LOC.get(str(loc), _PANEL_NUM_LOC["upper left"]))
        if number_size:
            place["fontsize"] = number_size
        if offset and not place.get("outside"):  # an outside letter's place is measured from its panel
            place["x_shift"] = place.get("x_shift", 0.0) + offset[0]
            place["y_shift"] = place.get("y_shift", 0.0) + offset[1]
        p["number_kwargs"] = place  # resolved here; the template just splats it

    # bsplot.figure.subplots kwargs, resolved here so the template just splats them.
    themed = any(_stated(getattr(figure, source, None)) for source in ("_study_theme", "theme"))
    style_entries = _style_entries(figure, base_dir, theme.get("style"), themed)
    if not style_entries and (theme.get("spine_offset") or theme.get("spine_trim")):
        theme.setdefault("spines", "open")  # a closed box has no spine to stand off or to trim
    dpi = theme.get("dpi") or _style_dpi(style_entries)
    subplots_kwargs = {"layout": layout, "dpi": dpi}
    width, height = getattr(figure, "width", None), getattr(figure, "height", None)
    if width and height:  # physical size in mm -> inches
        subplots_kwargs["figsize"] = (width / 25.4, height / 25.4)
    for key in ("height_ratios", "width_ratios"):
        ratios = list(getattr(figure, key, None) or [])
        if ratios:
            subplots_kwargs[key] = ratios

    # fig.savefig kwargs, resolved here so the template just splats them. Trimming re-crops to content, so it is what makes a saved figure's aspect drift from the declared w×h.
    savefig_kwargs = {"dpi": dpi}
    rcparams = theme_rcparams(theme)
    if theme.get("trim_margins") is not False:
        savefig_kwargs["bbox_inches"] = "tight"
        if theme.get("pad") is not None:
            savefig_kwargs["pad_inches"] = float(theme["pad"])
    else:
        # matplotlib reads `bbox_inches=None` as "use rcParams['savefig.bbox']", which the stylesheet sets to "tight" — so the declared `trim_margins: false` only takes effect if the rcParam itself is cleared.
        rcparams["savefig.bbox"] = None

    rule = {slot: theme[slot] for slot in _axis_rule.SLOTS if theme.get(slot) is not None}

    shared = {axis: _share_groups(figure, axis) for axis in ("x", "y")}

    return {
        "name": figure.name or "figure",
        "animation": animation,
        "animated_sources": _animated_sources(panels) if animation else [],
        "measured_panels": _measured_panels(panels) if animation else [],
        "still_outfile": str(Path(outfile).with_suffix(".png")) if animation and animation["still"] is not None else None,
        # A movie rebuilds the mosaic per frame, so the emitted script keeps the arguments that made it.
        "mosaic_kwargs": {"mosaic": layout, **{k: v for k, v in subplots_kwargs.items() if k.endswith("_ratios")}},
        "shared_scales": shared,
        "colour_groups": colour_groups,
        "connectors": connectors,
        "backdrops": backdrops,
        "style": style_entries,
        "palette": {k: v for k, v in theme.items() if k in _palette_mod.FIELDS},
        "outfile": outfile,
        "panels": panels,
        "keys": _shared_keys(keys, panels),
        "helpers": _script_helpers(panels) + (["connector"] if connectors else []) + (["backdrop"] if backdrops else []),
        "subplots_kwargs": subplots_kwargs,
        "layout_engine": theme.get("layout_engine"),
        "spine_rcparams": rcparams,
        "dpi": dpi,
        "font_size": font_size,
        "type_scales": type_scales(theme),
        "rule": rule,
        "colorbar_outline": theme.get("colorbar_outline"),
        "exponent_as_power": theme.get("exponent_as_power")
        is not False,  # a panel's `sci` axis is typeset unless the theme says otherwise
        "transparent": bool(theme.get("transparent")),
        "panel_numbers": theme.get("panel_numbers") is not False,
        "savefig_kwargs": savefig_kwargs,
        # study-shipped custom panels/transforms register when plot.py imports these
        "code_modules": [str(m) for m in (getattr(figure, "code_modules", None) or [])],
    }


def render_code(figure, base_dir=".", outfile="figure.png") -> str:
    """Render the ``Figure`` into a self-contained ``plot.py`` string."""
    ctx = build_context(figure, base_dir, outfile)
    return lookup.get_template(_TEMPLATE).render(**ctx)


def render(figure, base_dir=".", outfile="figure.png", script_path=None):
    """Render and run the figure. Writes the script to *script_path* if given.

    The script runs in this process, so the matplotlib settings it makes are undone when it returns: a study's figures render one after another, and each starts from the settings it would find run alone.
    """
    import matplotlib

    namespace: dict = {}
    with matplotlib.rc_context():
        code = render_code(figure, base_dir, outfile)
        if script_path:
            Path(script_path).write_text(code, encoding="utf-8")
        exec(compile(code, script_path or "<figure>", "exec"), namespace)
        return namespace["main"]()


# --------------------------------------------------------------------------- captions


def _group_letter(key):
    """The paper letter a mosaic key belongs to: its leading alphabetic run, so ``f1``, ``f2`` and ``f`` are all panel (f)."""
    text = str(key)
    head = "".join(itertools.takewhile(str.isalpha, text))
    return head or text


def _letter_identity(number, key, seen=None):
    """The letter a panel carries — its ``number`` override, else the paper letter of its mosaic ``key`` — or None when the override suppresses it (``false``/``none``/``""``: many cells under one paper letter).

    Pass *seen* to letter a group once: keys sharing a leading letter (``f1``, ``f2``, ...) are one paper panel, so only the first cell of the group draws it. Without *seen* every key answers for itself.

    Shared by :func:`build_context` (which formats it onto the figure) and the caption composer, so a caption's ``(a)`` can never disagree with the letter drawn on the panel.
    """
    if number is not None and str(number).lower() in ("false", "none", ""):
        return None
    if number is not None:
        if seen is not None:
            seen.add(_group_letter(key))  # an explicit letter still spends the group, or a sibling cell draws a second one
        return number
    ident = _group_letter(key)
    if seen is None:
        return ident
    if ident in seen:
        return None
    seen.add(ident)
    return ident


def _mosaic(layout: str):
    """The mosaic bsplot is handed: the layout string as-is, or a nested list when its rows are whitespace-separated.

    A row of single characters is the compact form and stays a string. Writing a row as tokens (``f1 f1 f2 f2``) is what lets a mosaic name its cells beyond one character, which is how several cells declare themselves parts of one paper panel. The two are told apart by a row holding more than one token, so surrounding whitespace of either kind leaves a compact layout compact.
    """
    rows = [row for row in layout.split("\n") if row.strip()]
    if not any(len(row.split()) > 1 for row in rows):
        return layout
    grid = [row.split() for row in rows]
    if len({len(row) for row in grid}) != 1:
        raise ValueError("every row of a token mosaic must hold the same number of cells")
    return grid


def _panel_layout_order(figure) -> list[str]:
    """Panel keys in reading order — first appearance in the ``layout`` mosaic, then any declared panel the mosaic omits, so a caption walks panels the way a reader meets them."""
    declared = [k for k, _ in _items(figure.panels)]
    layout = getattr(figure, "layout", None)
    if not layout:
        return declared
    grid = _mosaic(str(layout).replace("/", "\n"))
    cells = itertools.chain.from_iterable(grid) if isinstance(grid, list) else str(grid)
    order: list[str] = []
    for cell in cells:
        if cell in declared and cell not in order:
            order.append(cell)
    for k in declared:
        if k not in order:
            order.append(k)
    return order


def _used_source(used) -> tuple:
    """``(source, output)`` for a layer's ``used:`` DataRef — ``("analysis y", "fc")`` — or ``(None, None)`` for a local/unbound layer.

    Split rather than pre-joined so a panel drawing several outputs of ONE analysis (a density with its mean and a reference line on it) names that analysis once. An output that merely repeats its analysis's own name is dropped: it says one thing twice.
    """
    if used is None:
        return None, None
    out = getattr(used, "output", None)
    for attr, word in (("experiment", "experiment"), ("analysis", "analysis")):
        val = getattr(used, attr, None)
        if val:
            return f"{word} {val}", (str(out) if out and str(out) != str(val) else None)
    iri = getattr(used, "iri", None)
    return (Path(str(iri)).name, str(out) if out else None) if iri else (None, None)


def _panel_descriptor(panel) -> str:
    """What a panel draws, read from its spec: the caption clause of a panel whose letter carries no authored description (:func:`compose_caption`).

    From each layer's ``mark`` + ``encoding`` (which quantity is on which axis) and its ``used:`` DataRef (which run/analysis it came from), so the description follows the figure: move a panel or rebind a layer and the sentence changes with it. Units live in the runtime container and are folded in by the renderer, not typed here.

    Clauses are deduplicated. A grid draws one binding per CELL — the same frames laterally and then medially, one analysis per row — so listing them undeduplicated repeated a single source once per cell and buried the authored caption behind eight identical phrases.
    """
    kind = str(getattr(panel, "kind", "") or "")
    if kind == "image":
        src = getattr(panel, "source", None)
        return f"rendered from {Path(str(src)).name}" if src else ""
    if kind == "equation":
        src, _ = _used_source(getattr(getattr(panel, "equation", None), "used", None))
        return f"equations from {src}" if src else kind
    # A grid's cells all draw the same kind, which names them better than "grid" does.
    cell_kind = str(getattr(getattr(panel, "cell", None), "kind", "") or "") if kind == "grid" else ""

    by_source: dict = {}
    for layer in as_list(getattr(panel, "layers", None)):
        enc = getattr(layer, "encoding", None)
        x = getattr(enc, "x", None) if enc else None
        y = getattr(enc, "y", None) if enc else None
        z = getattr(enc, "z", None) if enc else None
        mark = str(getattr(layer, "mark", None) or "")
        shape = mark or ("" if kind == "custom" else "line")  # a custom drawer decides how an unmarked layer looks
        src, out = _used_source(getattr(layer, "used", None))
        if kind == "custom" and not (mark or x or y or z):
            continue  # a layer that only hands its data to the drawer says nothing structural; the authored description says what is drawn
        if kind == "heatmap":
            body = f"{y or x or 'field'} as a matrix"
        elif mark == "rule":
            # A rule's subject is the VALUE it stands at, not the axis it crosses.
            body = f"rule at {out or y or x or 'a value'}"
        elif z:
            body = f"{mark or 'trajectory'} of {y} vs {x} vs {z}"
        elif x and y:
            body = f"{shape} of {y} vs {x}" if shape else f"{y} vs {x}"
        elif y or x:
            body = f"{shape} of {y or x}" if shape else f"{y or x}"
        else:
            body = cell_kind or mark or kind
        if out and mark != "rule" and out not in body:
            body += f" ({out})"
        clauses = by_source.setdefault(src or "", [])
        if body and body not in clauses:
            clauses.append(body)
    return "; ".join(", ".join(c) + (f" from {s}" if s else "") for s, c in by_source.items())


def _sentence(text: str) -> str:
    """Trim and terminate a clause with a single period, for concatenation into a caption."""
    text = (text or "").strip()
    if not text:
        return ""
    return text if text.endswith((".", "!", "?", ":")) else text + "."


def compose_caption(figure, base_dir=None, *, titled: bool = True) -> str:
    """Compose a figure's caption from its spec — the published item it follows, the authored lead, and one clause per panel.

    Each panel contributes ``(letter) label <Panel.description> <caption annotations>`` in the order of the letters, the caption annotations' numbers read from the containers under *base_dir* (:func:`_caption_annotations`), the letter taken from the same identity the panel draws (:func:`_letter_identity`) so caption and figure cannot disagree. Cells sharing a paper letter share its clause, each adding only what the clause does not already say, so a grid does not repeat one descriptor per cell and a sibling's authored prose is not dropped with its letter. A sibling that authors no prose and derives no descriptor contributes nothing at all: its drawn title is a label on the figure, not a sentence in the caption. A lettered panel no part of which says anything gets no clause, so its letter does not stand alone. Only where no cell of a letter has a description does the clause state what the panel's layers draw instead (:func:`_panel_descriptor`), so a caption never says one thing twice. Where the figure has a description and none of its panels has one, that description is the whole account of the panels and only their caption annotations join it. The authored ``Figure.description`` (lead) and ``Panel.description`` (per-panel interpretation) are the only parts a human writes. *titled* opens the caption with the bold ``Figure.label``; a float that a document numbers itself leaves it out.
    """
    spec_by_key = {k: p for k, p in _items(figure.panels)}
    case = theme_spec(figure).get("panel_number_case")  # the drawn letter's case, so `(A)` in the caption is `A` on the panel
    lead: list[str] = []
    label = getattr(figure, "label", None)
    if label and titled:
        lead.append(f"**{str(label).strip()}.**")  # journal convention: a bold figure title
    published = getattr(figure, "published_item", None)
    if published is not None:
        lead.append(f"After {published.item} of @{published.reference}.")
    lead.append(_sentence(getattr(figure, "description", None) or ""))
    clauses: list[list] = []  # [rank of the letter, text]
    seen: set[str] = set()
    described = {_group_letter(key) for key, panel in spec_by_key.items() if getattr(panel, "description", None)}
    told_once = bool(lead[-1]) and not described
    group_clause: dict[str, int] = {}
    # What each group's clause has already said, by the identity of each part (its text, or a bound annotation's template and reference), never by containment in the clause TEXT: a cell called "network" would lose its name to an earlier sentence that merely used the word.
    group_parts: dict[str, set] = {}
    for key in _panel_layout_order(figure):
        panel = spec_by_key.get(key)
        if panel is None:
            continue
        ident = letter_case(_letter_identity(getattr(panel, "number", None), key, seen), case)
        group = _group_letter(key)
        authored = [
            "" if told_once else _sentence(getattr(panel, "label", None) or ""),
            "" if told_once or group in described else _sentence(_panel_descriptor(panel)),
            _sentence(getattr(panel, "description", None) or ""),
        ]
        parts = [(s, s) for s in authored] + _caption_annotations(panel, base_dir)
        said = group_parts.setdefault(group, set())
        if ident is not None:
            group_clause[group] = len(clauses)
            said.update(k for k, s in parts if s)
            text = f"**({ident})** {' '.join(s for _, s in parts if s)}".strip()
            clauses.append([(len(str(ident)), str(ident).lower()), text])
            continue
        # A cell of a paper panel already lettered, or whose letter the author suppressed: it shares that panel's clause.
        index = group_clause.get(group)
        # A sibling joins the clause for what it SAYS, never for its own title: a grid whose cells are titled and whose prose is authored once on the lettered cell would otherwise append a run of bare labels ("... power grid. spiking neurons. mean field.") that reads as debris rather than as caption.
        carried = [s for k, s in parts[1:] if s and k not in said]
        fresh = " ".join([s for k, s in parts[:1] if s and k not in said] + carried) if carried else ""
        if not fresh:
            continue
        said.update(k for k, s in parts if s)
        if index is None:
            group_clause[group] = len(clauses)
            clauses.append([clauses[-1][0] if clauses else (0, ""), fresh])
        else:
            clauses[index][1] = f"{clauses[index][1]} {fresh}".strip()
    said_nothing = re.compile(r"\*\*\([^)]*\)\*\*")
    told = [text for _, text in sorted(clauses, key=lambda clause: clause[0]) if not said_nothing.fullmatch(text)]
    return " ".join(" ".join(lead + told).split())


from tvbo.adapters import bsplot_distributions  # noqa: E402,F401  (registers the histogram and joint_density panels)
