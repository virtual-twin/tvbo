"""Panels on the cortical surface and in the volume: the mesh, its parcels, their values and marks."""

from __future__ import annotations

import functools
from pathlib import Path

from tvbo.report.figures.containers import check_placeable, load_layer, open_ds, region_labels
from tvbo.report.figures.limits import colour_limits, limits_source
from tvbo.report.figures.plain import resolve_path
from tvbo.report.figures.slots import RETIRED_BY_KIND
from tvbo.report.figures.theme import mesh_colour, resolve_color, resolve_colormap
from tvbo.specify.elaboration.axis_labels import matching_labels, same_labels


@functools.cache
def _read_mesh_cached(path: str, kind: str, mesh_format):
    """One parse per distinct mesh, so a grid of surfaces reads its file once."""
    import numpy as _np

    if kind == "network":
        from tvbo.specify.datamodel import Network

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
    from tvbo.specify.sources.mesh_io import read_mesh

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

    from tvbo.specify.sources.result_records import match_output

    ds = open_ds(path)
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
    return v, f.astype(int), region_labels(vertices)


def _derived_mesh(opts):
    """``(vertices, faces)`` of the mesh a surface's ``used`` binding names, each caller getting its own arrays as from :func:`_read_mesh`."""
    others = [f"`{RETIRED_BY_KIND['surface'][k]}:`" for k in ("network", "mesh", "template") if opts.get(k)]
    if others:
        raise ValueError(f"surface panel: `used:` names the mesh, so {' and '.join(others)} cannot name another one.")
    if not opts["mesh_result"]:
        raise ValueError("surface panel: no result holds the mesh its `used:` names; run the analysis that derives it first.")
    vertices, faces, _labels = _result_mesh(str(opts["mesh_result"]))
    return vertices.copy(), faces.copy()


def _surface_mesh(ctx):
    """``(vertices, faces)`` for a ``surface`` panel, from whichever source it declares.

    Five tvbo-native sources: a tvbo ``Network`` whose companion carries a ``mesh`` group (geometry belongs to the network, and ``network_io`` already writes it), the result container of the analysis that derived the mesh, named by ``used:`` as a layer names its data, a surface mesh FILE in any format :mod:`tvbo.specify.sources.mesh_io` reads — the GIFTI/VTK/FreeSurfer that ``Mesh.mesh_file`` has always declared — an ``.npz`` holding ``vertices``/``faces``, or a named ``template:`` surface, fetched rather than committed so a parcellated map needs no mesh checked in beside the page.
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
    """A layer's *values*, one row per label of its DataArray *da* (a number, or a vector of an ``arrow`` layer), on a mesh whose vertices are named, each placed on every vertex of its own name.

    A derived mesh's vertices can be regions, one per region on a parcel mesh and many on a cortical surface that names the region of each vertex, and a layer over those regions may be stored in any order, so position says nothing about which vertices a value belongs to. A vertex the layer holds no value for stays NaN and is drawn as missing, which is how a layer over fewer regions than the mesh is placed; a value whose name is no vertex has nowhere to go and is refused. A layer that names its values as the mesh names its vertices, entry by entry, holds one per vertex and is taken as it lies; any other in which a name repeats is refused, since the name does not say which of its values a vertex takes.

    Raises:
        ValueError: The layer carries no labels, one of them names no vertex, or one repeats.
    """
    import numpy as _np

    names = region_labels(da)
    if names is None:
        raise ValueError(
            "surface panel: the mesh's vertices are named, but the layer carries no region-label coordinate to place its values by."
        )
    if same_labels(names, vertex_labels):
        return values
    unknown = [name for name, vertices in zip(names, matching_labels(vertex_labels, names)[0], strict=True) if not vertices]
    if unknown:
        raise ValueError(
            f"surface panel: {len(unknown)} of the layer's {len(names)} labels name no vertex of the mesh: {unknown[:5]}"
            f"{' …' if len(unknown) > 5 else ''}."
        )
    full = _np.full((len(vertex_labels), *_np.shape(values)[1:]), _np.nan)
    held, row = matching_labels(names, vertex_labels)
    if (held > 1).any():
        raise ValueError(
            f"surface panel: the layer names {sorted({str(name) for name, count in zip(vertex_labels, held, strict=True) if count > 1})[:5]} more than once, so a vertex of that name has several values to take. Give one value per name, or one per vertex in the mesh's own order."
        )
    full[held > 0] = values[row[held > 0]]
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


def surface_panel(fig, ax, ctx):
    """Per-vertex values painted on a mesh — the built-in ``kind: surface``.

    A brain map is the most-drawn panel in a network-neuroscience paper and needs no study code: the mesh is geometry the network already carries, the values are a layer like any other, and everything else is presentation. Registered here rather than shipped per study, so ``kind: surface`` works with no ``code_modules``.

    A spec declares all of this as ``surface:`` — the `Surface` class names and documents every attribute, and ``_KIND_RENAMES`` says where one reaches this callable under a different word. What is only true here:

    ``symmetric`` defaults to TRUE, because a cortical map is usually signed deviations and reading those on an off-centre scale is misleading in a way no axis label catches. ``percentile`` defaults to 100. Geometry comes from whichever of ``connectome`` / ``used`` / ``mesh`` / ``template`` is given (see :func:`_surface_mesh`); on a mesh whose vertices are named, which a ``used`` result can carry, the layer's values are placed on them by label. With no layer the panel draws the bare mesh; with ``geometry: true`` the layer supplies (V, 3) vertex COORDINATES, so what it shows is the surface a reconstruction rebuilt rather than a field living on a fixed one; with ``markers: true`` the layer is a dot at each vertex over the flat mesh (see :func:`_vertex_markers`); with ``shading: smooth`` each face is split into 16 before it is drawn, so a coarse mesh blends its colours and light across faces (see :func:`_smooth_mesh`). A layer with ``mark: arrow`` is not painted but drawn over the rest as one arrow per vertex (see :func:`_vertex_arrows`).
    """
    import bsplot
    import numpy as _np

    from tvbo.report.figures.colormaps import resolve as _resolve_cmap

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
        labels = region_labels(da)
        if labels is None:
            raise ValueError(
                "surface panel: `atlas:` paints per-region values, but the layer carries no region-label "
                "coordinate to place them by. The container must name its regions."
            )
        vertex_parcels, parcel_of = _surface_parcellation(
            str(opts["atlas"]),
            base,
            _atlas_source(opts, base),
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
            from tvbo.specify.sources.array_formats import read_array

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
            _atlas_source(opts, base),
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
        shift = 1 - vertex_parcels.min()  # bsplot leaves the faces of parcel 0 undrawn
        parcels = {
            "parcel": vertex_parcels + shift,
            "parcel_cmap": {p + shift: colours.get(p, _NO_PARCEL) for p in _np.unique(vertex_parcels).tolist()},
            "filled_parcels": True,
        }

    vmin, vmax = colour_limits(limits_source(layers, values), opts, True)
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
    missing = mesh_colour(opts["missing_color"]) if opts.get("missing_color") else None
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
    names = region_labels(da) or []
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
    from tvbo.explore.database import iri_target, resolve_iri

    return Path(resolve_iri(atlas) if iri_target(atlas) else resolve_path(atlas, base_dir))


@functools.cache
def _atlas_crosswalk(atlas: str, base_dir):
    """``{name: entity_key}`` over every name an atlas's regions answer to.

    An entity is reachable by its key, its ``name``, each ``alternateName`` and its hemisphere-qualified ``abbreviation``. One crosswalk serves both brain-map kinds, so a connectome labelled ``L.LOG`` lands on the same region whether it is painted into a volume or onto a surface — two panels of one figure cannot disagree about which region a value belongs to.
    """
    from tvbo.specify.sources import yaml_loader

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


def _atlas_source(opts: dict, base) -> str:
    """What a panel's ``surface_atlas`` names: the path of a GIFTI label file, resolved like the panel's other files, or a templateflow atlas."""
    atlas = str(opts.get("surface_atlas", "Desikan2006"))
    return str(resolve_path(atlas, base)) if atlas.endswith(".gii") else atlas


def _label_file(path: str):
    """``(vertex_labels, names, colours)`` of a GIFTI label file, row *k* of the names and of the RGBA colours for label *k*, as bsplot returns them for a templateflow atlas. A label without a colour, and a key the table skips, is transparent black, and a colour without an alpha is opaque."""
    import nibabel as nib
    import numpy as _np

    def rgba(label):
        *rgb, alpha = label.rgba
        return (0.0, 0.0, 0.0, 0.0) if None in rgb else (*rgb, 1.0 if alpha is None else alpha)

    image = nib.load(path)
    table = {label.key: label for label in image.labeltable.labels}
    keys = range(max(table) + 1)
    names = [table[k].label if k in table else "" for k in keys]
    colours = _np.array([rgba(table[k]) if k in table else (0.0, 0.0, 0.0, 0.0) for k in keys])
    return _np.ravel(image.darrays[0].data).astype(int), names, colours


@functools.cache
def _surface_atlas(surface_atlas: str, template: str, density: str, hemi: str):
    """``(vertex_parcels, {parcel: (side, region)})`` of a surface atlas over one hemisphere or both: a parcel id per vertex and the region each id stands for, numbered as :func:`_sides` states."""
    import bsplot
    import numpy as _np

    from_file = surface_atlas.endswith(".gii")
    if hemi == "both" and from_file:
        raise ValueError(
            f"surface panel: the label file {surface_atlas!r} labels one hemisphere, so it cannot colour `hemi: both`."
        )
    parts, regions = [], {}
    for side, first in _sides(hemi):
        vertex_labels, region_names = (
            _label_file(surface_atlas)[:2]
            if from_file
            else bsplot.load_atlas_labels(atlas=surface_atlas, hemi=side, template=template, density=density)
        )
        parts.append(_np.asarray(vertex_labels) + first)
        regions.update({first + index: (side, str(region)) for index, region in enumerate(region_names)})
    return _np.concatenate(parts), regions


@functools.cache
def _surface_atlas_colours(surface_atlas: str, template: str, density: str, hemi: str) -> dict:
    """``{parcel: rgba}``, the colour the surface atlas's own label table gives each parcel :func:`_surface_atlas` numbers, without the unlabelled vertices' label 0 and the labels the table gives no colour, which are transparent there; read apart from the labels, so placing a value by name needs no colour table."""
    import bsplot

    def table(side):
        if surface_atlas.endswith(".gii"):
            return _label_file(surface_atlas)[2]
        return bsplot.load_atlas_colors(atlas=surface_atlas, hemi=side, template=template, density=density)

    return {
        first + index: tuple(float(c) for c in rgba)
        for side, first in _sides(hemi)
        for index, rgba in enumerate(table(side))
        if index and rgba[3] > 0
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


STRIP_MARKS = ("heatmap", "scatter")
"""The marks whose drawing places both axes' positions, so an ``atlas_strip`` beside either one lines up with the nodes."""


def atlas_strip(ax, da, positions, strip: dict) -> None:
    """Draw a panel's ``atlas_strip``: each node of *da*, at the *positions* its rows are drawn at, in the colour its region wears in the surface atlas, placed by label through the curated atlas (see the ``AtlasStrip`` class)."""
    import bsplot
    import numpy as _np

    labels = region_labels(da)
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

    from tvbo.report.figures.colormaps import resolve as _resolve_cmap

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
    labels = region_labels(da)
    if labels is None:
        raise ValueError(
            "volume panel: the layer carries no region-label coordinate to place its values by. Placing "
            "them positionally would paint each region with its neighbour's value, so the container must name its regions."
        )
    check_placeable(labels, codes, "volume", str(source))

    # One pass over the segmentation, not one per region: a table indexed by label code turns a whole-volume comparison per region into a single gather.
    seg = _np.rint(_np.asarray(img.dataobj)).astype(_np.int64, copy=False)
    lookup = _np.full(max([int(seg.max(initial=0)), *(codes[nm] for nm in labels)], default=0) + 1, _np.nan)
    for nm, value in zip(labels, values, strict=True):
        lookup[codes[nm]] = value
    painted = lookup[_np.where(seg >= 0, seg, 0)]
    painted[seg < 0] = _np.nan

    vmin, vmax = colour_limits(limits_source(layers, values), opts, False)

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
