"""Where a figure's data comes from: the container a layer names, one layer of it, and how it is cut and turned for display."""

from __future__ import annotations

import functools
import re
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

from tvbo.report.figures.plain import as_plain
from tvbo.specify.sources.array_transforms import TRANSFORMS, registered


def open_container(path):
    """Open a result container with xarray — public API, the opener of the emitted plot script and of the adapter's own panels alike.

    A container not on disk is refused by :func:`on_disk`, where xarray would open an empty path as the working directory and fail on a directory.
    """
    import xarray as xr

    return xr.open_dataset(on_disk(path), engine="h5netcdf")


def on_disk(path) -> Path:
    """*path*, the result container a binding reads, refused with :class:`FileNotFoundError` when it is not on disk.

    An empty path means the binding reads an experiment whose container was not on disk when the script was generated. A path that is not a file, such as the one an analysis writes before the analysis has run (:func:`container_path` with ``planned``), is refused naming that path and the command that writes it; the script holds the path, so it reads the container once it is there. A panel declaring a ``placeholder`` catches either and draws the label; one that does not gets the reason.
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


open_ds = functools.cache(open_container)
""":func:`open_container` once per distinct path, for the adapter's custom and built-in panels."""


def placed_by_index(values) -> bool:
    """Whether a heatmap draws the cells of the coordinate *values* at their indices — public API, imported by the emitted plot script: numbers in neither ascending nor descending order, such as units in the order of a clustering, are identities and not positions."""
    import numpy as _np

    values = _np.asarray(values)
    if values.dtype.kind not in "iuf" or len(values) < 2:
        return False
    step = _np.diff(values.astype(float))
    return not (_np.all(step > 0) or _np.all(step < 0))


def refuse_repeated(labels: list, where: str) -> None:
    """Refuse *labels* that hold one label more than once, naming *where*: an entry is placed by its label, so two entries of one label could not be told apart."""
    repeated = [label for label, n in Counter(labels).items() if n > 1]
    if repeated:
        raise ValueError(
            f"{where}: the labels {repeated[:5]} each stand for more than one entry, and an entry is placed by its label."
        )


def labels_along(da, dim) -> list:
    """The labels of *da* along its axis *dim*: its coordinate there, or the positions 0, 1, … where it has none."""
    import numpy as _np

    return _np.asarray(da.coords[dim].values if dim in da.coords else _np.arange(da.sizes[dim])).tolist()


def check_placeable(labels, table, kind: str, atlas: str) -> None:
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


def region_labels(da):
    """The region name of each value in a per-region layer, or ``None`` when it carries none.

    A per-node array is written with its node labels as a coordinate, so the name of each region travels with its value; one row or column of a per-edge matrix keeps that matrix's `node_i` or `node_j` labels and is placed the same way. Reading them off the container is what keeps a brain map a by-label placement; a container that lost them is a defect at the writer, not something to guess around here.
    """
    for dim in ("node", "region", "label", "nodes", "regions", "node_i", "node_j"):
        if dim in da.coords and da.coords[dim].ndim == 1:
            values = da.coords[dim].values
            if values.dtype.kind in "US" or values.dtype == object:
                return [str(v) for v in values]
    return None


def network_layer(path: str, output: str, source_dir: str):
    """The layer *output* of the network whose sidecar is *path*, as the network delivers it — public API, imported by the emitted plot script.

    What a figure layer reads when its ``used:`` names a network (:func:`tvbo.specify.sources.files.names_a_network`): an edge layer with the network's own sources read and its transforms applied, or a per-node quantity, labelled by node, through :func:`tvbo.specify.sources.cohort.read_network`, the reader a study analysis uses. *source_dir* is the study root the network's own references resolve against. The layer's selection is applied afterwards, as on any other layer.
    """
    from tvbo.specify.sources.cohort import read_network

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

    keep = triangle_cells(C.shape, which)
    n, g = C.shape[0], int(gap)
    out = np.full((n + g, n + g), np.nan)
    if which == "upper":
        out[:n, g:] = np.where(keep, C, np.nan)  # slid right, above the band
    else:
        out[g:, :n] = np.where(keep, C, np.nan)  # slid down, below the band
    return out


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


def triangle_cells(shape, which):
    """The cells of a square matrix of *shape* that :func:`triangle` keeps for *which*, the diagonal excluded."""
    import numpy as np

    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError(f"triangle needs a square matrix, got shape {tuple(shape)}")
    ones = np.ones(shape, dtype=bool)
    return np.triu(ones, 1) if which == "upper" else np.tril(ones, -1)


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


def layer_container(ref, base_dir: Path, *, planned: bool = False) -> str:
    """The container a layer reads: the path :func:`reading_containers` binds *ref* to, else :func:`container_path` under the study's results, with its *planned*."""
    return (_CONTAINERS.get() or {}).get(str(ref)) or container_path(ref, base_dir, _RESULTS_DIR.get(), planned=planned)


@functools.cache
def container_path(iri, base_dir: Path, results_dir: Path | None = None, *, planned: bool = False) -> str:
    """Resolve a ``used`` edge's IRI/key to its result container under ``base_dir``, or under *results_dir* when given, which stands in for the study's own results directory (the one :func:`reading_results` names while a figure reads a sample).

    One layout: the study's results directory (:mod:`tvbo.specify.sources.study_layout`, role ``results``) holds every container flat, ``exp-<id>[_<entities>]_result.h5`` for a run and ``ana-<name>_result.h5`` for an analysis, so a figure reads the same directory the run and the analyses wrote. Both are found by :mod:`tvbo.specify.sources.dataref` — :func:`~tvbo.specify.sources.containers.locate_exp_container` for a run, :func:`~tvbo.specify.sources.containers.locate_analysis_container` for an analysis — the lookups every cross-experiment reader shares, so a figure cannot read a different container than a warm start or a report does. A container named by its own ``.h5`` file, such as another tree's run, is read where it lies, under ``base_dir`` before the working directory.

    An IRI that names a study (``tvbo:exp/<study>/exp-N``) is resolved against that study's root rather than ``base_dir``, so a figure owned by a study-of-studies can read a member's run; the name is matched within the tree the referring study belongs to and an unmatched or ambiguous one raises.

    An IRI that names a network (:func:`~tvbo.specify.sources.files.network_file`) names no container and returns ``""``: the layer reads the network where it is declared (:func:`network_layer`), and a render rule has no product of the study to wait for.

    Returns ``""`` when the container is not there, which a panel declaring a ``placeholder`` relies on: the generated script draws the honest label instead of a plot, so a partially-run study still renders. With *planned*, an analysis whose container is not there returns the path the analysis writes instead (:func:`~tvbo.specify.sources.containers.analysis_container_path`, under the results directory the lookup read), so a script generated before the analysis ran reads its container once it is written and a render rule names the file it waits for; an experiment returns ``""`` either way, since its container's name carries its run's entities, which the reference does not give. The drawing of a figure and its rule's inputs pass *planned*; a reader that asks whether the container exists (a caption's number, whether a figure joins a kit's default target, which author path a kit rewrites) does not. A panel without a placeholder gets a named error from :func:`open_container` at render time. Several runs of one experiment raise :class:`~tvbo.specify.sources.containers.AmbiguousContainerError` instead, since drawing whichever sorts first is how a figure comes to show one run's experiments against another run's analyses.
    """
    if not iri:
        return ""
    from tvbo.specify.sources.bids import entity_value
    from tvbo.specify.sources.containers import analysis_container_path, locate_analysis_container, locate_exp_container
    from tvbo.specify.sources.files import network_file
    from tvbo.specify.sources.references import experiment_id as _experiment_id
    from tvbo.specify.sources.references import iri_scope
    from tvbo.specify.sources.study_layout import sibling_study_root, study_path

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


def load_layer(layer: dict):
    """Open a custom panel's resolved layer into a DataArray (public API).

    A registered ``custom`` panel receives ``ctx`` with a ``layers`` list of resolved-layer dicts (container path, output, transform, selector — all resolved by ``build_context``); it calls ``bsplot.load_layer(ctx["layers"][i])`` to open the i-th one as an xarray ``DataArray`` with the declared ``transform``, ``.sel`` and ``encoding.display`` already applied, the selection taken as every ``DataRef`` reader takes it (:func:`~tvbo.specify.sources.selection.select_labeled`). A layer whose ``used`` names a network reads that network's layer instead (:func:`network_layer`). A ``Layer.transform`` runs before the selection and a ``DataRef.transform`` after it, which is the order the two slots are documented in and the only thing that distinguishes them, and a ``Layer.transform`` over a container whose cells were padded onto one grid is refused where the whole array it reads reaches that padding or sets timing records of different machine classes side by side (:func:`~tvbo.specify.sources.cells.refuse_padding`), which a selection made after it cannot narrow; the display conversion runs last (:func:`to_display`), so the selection reads the stored values. The shared container cache means opening the same file across panels is free.

    Under an animation the emitted script binds ``frame_dim``/``frame_pos`` onto each layer before handing the context over, so a drawer that knows nothing about animation still draws the frame the rest of the figure is at.
    """
    name, ref_name = layer.get("transform"), layer.get("ref_transform")
    fn = registered(TRANSFORMS, name, "transform") if name else None  # spec error before any IO
    ref_fn = registered(TRANSFORMS, ref_name, "transform") if ref_name else None
    from tvbo.specify.sources.cells import refuse_padding
    from tvbo.specify.sources.result_records import network_trial, output_array
    from tvbo.specify.sources.selection import select_labeled

    if layer.get("network"):
        ds, sel = None, layer.get("sel")
        da = network_layer(layer["network"], layer["output"], layer["network_root"])
    else:
        ds = open_ds(layer["container"])
        trial, sel = network_trial(layer["output"], layer.get("sel"))
        da = output_array(ds, layer["container"], layer["output"], trial)
    if fn:
        refuse_padding(da, sel)
        da = fn(da)
    da = select_labeled(da, sel)
    if ref_fn:
        da = ref_fn(da)
    return load_frame(to_display(da, layer.get("display"), ds), layer)


def cut_to(arr, coords):
    """*arr* at the plotted array's own place on every axis the two share, so a quantity read beside the plotted one is the one recorded with it — public API, imported by the emitted plot script.

    A scalar coord (its node, its trial, the frame an animation shows) picks its entry, and a 1-D coord picks the entries it holds (the trail of an animation, the same nodes in another order) unless its values are *arr*'s own on that axis, which are already aligned. The ``time`` axis takes the nearest sample within half of *arr*'s widest sampling step, so a frame lands on the sample recorded at it; every other axis takes the exact entry, so a sibling recorded on a subset of nodes, trials or sweep values raises ``KeyError`` rather than pairing with a neighbour. Where the two were gathered from cells of different lengths and one cell is taken, the padding of *arr* is taken off as it was from the plotted array (:func:`~tvbo.specify.sources.cells.trim_to_cell`).
    """
    import numpy as np

    from tvbo.specify.sources.cells import trim_to_cell

    for k, v in coords.items():
        if k not in arr.dims or v.dims not in ((), (k,)) or (v.dims and np.array_equal(v.values, arr[k].values)):
            continue
        steps = np.abs(np.diff(arr[k].values)) if k == "time" else []
        near = {"method": "nearest", "tolerance": steps.max() / 2} if len(steps) else {}
        arr = arr.sel({k: v.values}, **near)
    return trim_to_cell(arr, cells=arr.dims)


def _with_sibling(da, ds, channel, name):
    """*da* with the variable *name* of its container *ds* as a coordinate, at *da*'s own place on the axes they share (:func:`cut_to`) and without the length-1 axes only the variable has; a name *ds* does not settle is refused for ``display.``*channel*."""
    from tvbo.specify.sources.result_records import declared_axes, match_output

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


def load_frame(da, layer: dict):
    """``da`` at the frame bound onto ``layer`` (`at_frame`), or whole for a ``static`` layer."""
    if layer.get("frame") == "static":
        return da
    return at_frame(da, layer.get("frame_dim"), layer.get("frame_pos"), layer.get("frame") == "trail")


def at_frame(da, dim, pos, trail: bool = False):
    """A layer at one frame of an animation, or with *trail* its history up to that frame — public API, imported by the emitted plot script.

    A layer that does not carry the animated dimension *dim*, or a still (*pos* ``None``), is returned whole, which is what makes the common case need no annotation: the moving quantity moves and the backdrop behind it does not. *dim* may be the declared or the stored spelling of the axis (:func:`tvbo.specify.sources.labelled.resolve_dim`).
    """
    from tvbo.specify.sources.labelled import resolve_dim

    dim = resolve_dim(da, str(dim)) if dim is not None else dim
    if pos is None or dim not in da.dims:
        return da
    return da.isel({dim: slice(0, pos + 1) if trail else pos})


def plain_sel(used):
    """Resolve ``DataRef.sel`` (Argument dict) into a plain ``{dim: value}``, or ``None`` when it selects nothing.

    The emitted script and :func:`load_layer` apply it with :func:`~tvbo.specify.sources.selection.select_labeled`, key by key: the nearest coordinate for a number (the sampled K-values on a continuous sweep) and the exact label for a name, so one selection can name a hemisphere and a swept coupling at once.
    """
    from tvbo.specify.sources.selection import sel_dict

    return {dim: as_plain(value) for dim, value in sel_dict(used).items()} or None


def used_ref(used):
    """The container key for a figure layer's ``used`` DataRef.

    An explicit ``iri`` pointer wins; otherwise an in-study ``experiment`` id resolves to its ``exp-<id>`` stem and an in-study ``analysis`` to its ``ana-<name>`` one, both of which ``container_path`` finds in the study's results directory. The short forms are preferred for same-study bindings — they need no hardcoded study key in an IRI string and (via the ``used`` edge) register the dependency, so the source runs first.
    """
    iri = getattr(used, "iri", None)
    if iri:
        return str(iri)
    exp = getattr(used, "experiment", None)
    if exp is not None:
        return f"exp-{exp}"
    ana = getattr(used, "analysis", None)
    return str(ana) if ana is not None else None


def refuse_unread_slots(used) -> None:
    """Refuse a figure binding that declares ``reconcile: by_label`` or a ``coordinate``, naming it.

    A figure draws what a binding reads in its container's order and lays nothing out on another node order, so the directive would pass for an alignment that never happened; and it draws the values a binding reads, so a ``coordinate`` to hand over in their place would be ignored. Every binding a figure opens is checked here before its container is looked up: by :func:`_resolve_layer` a layer of any panel, inset or grid cell, its ``label_used``, and an annotation's ``used``, ``tail_used`` and ``significance``, and by :func:`bound_container` a surface's mesh and an equation panel's experiment. An unset ``reconcile`` reads the container's order where there are no nodes to lay it out on, so only a declared ``by_label`` is refused.
    """
    from tvbo.specify.sources.node_order import reconcile_mode
    from tvbo.specify.sources.references import reference_text

    if reconcile_mode(used) == "by_label":
        raise ValueError(
            f"`reconcile: by_label` on {reference_text(used)} lays it out on a node order by label, and a figure draws what it reads in its container's order, so it would pass for an alignment that never happened. "
            "A `surface`, `volume` or `network` panel places a per-node layer on its nodes by label without it; on a figure's bindings, drop `reconcile`."
        )
    if getattr(used, "coordinate", None) is not None:
        raise ValueError(
            f"`coordinate: {used.coordinate}` on {reference_text(used)} hands over a coordinate in place of the values, and a figure draws the values its binding reads. Draw the coordinate as an axis of those values through the layer's `encoding`, or read it in an analysis and bind that."
        )


def bound_container(ref: dict, base_dir, subject: str) -> str:
    """The result container a kind object's ``used`` binding names, found by the lookup a layer's ``used`` takes, or the path its analysis writes while that analysis has not run (:func:`container_path` with ``planned``).

    A surface's mesh is the container's ``vertices`` and ``faces`` together and an equation panel's experiment is the recipe beside the container, so such a binding says only where the result is: an ``output``, ``sel`` or ``transform`` on it would be accepted and then ignored, and is refused instead, naming *subject*, as ``reconcile: by_label`` and a ``coordinate`` are on every figure binding (:func:`refuse_unread_slots`).
    """
    used = SimpleNamespace(**ref)
    refuse_unread_slots(used)
    stated = sorted(name for name in ("output", "sel", "transform") if ref.get(name))
    if stated:
        raise ValueError(f"{subject}'s `used:` names where its result is and nothing else, but states {', '.join(stated)}.")
    return layer_container(used_ref(used), base_dir, planned=True)


def equation_container(panel, key, opts: dict, base_dir) -> str:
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
    return bound_container(opts["container"], base_dir, f"panel {key}: the experiment")
