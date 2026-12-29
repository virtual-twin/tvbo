"""Run a study's declarative ``analyses:`` and persist each as its own container.

A study reports quantities that no simulation produced — a basis decomposition of empirical maps, a spectrum, a permutation test — and reductions that span several experiments. ``SimulationStudy.analyses`` declares each as the same ``FunctionCall`` a ``Parameter.producer`` uses, and this module is what executes one: resolve its arguments (a literal ``value``, or a ``used:`` DataRef reading an experiment, another analysis, or a dataset), call it, and write the result to ``<results_root>/ana-<name>_result.h5`` beside its one YAML provenance sidecar.

That path is the container convention every consumer already resolves, so a figure layer binds an analysis exactly as it binds a run. Arrays are written through xarray untouched: an invocation that returns labelled ``DataArray``s keeps its dims and coordinates, which is what lets a grammar panel name them in an ``encoding``.

Which backend renders an analysis is declared, not assumed — ``Analysis.execution`` carries the same choice a ``SimulationExperiment`` makes. :data:`RENDERERS` maps a backend name to the renderer that runs it; a backend with no renderer raises rather than being quietly run by another.

The ``used:`` edges also order the work. :func:`schedule` splits the analyses into those that run before the experiments (an experiment may source one through a parameter) and those that run after (they read an experiment's result), each topologically ordered.
"""

from __future__ import annotations

import functools
import logging
from collections import defaultdict
from pathlib import Path

from tvbo.common.files import written_whole
from tvbo.run.analysis.arguments import kwargs_of, reference_context
from tvbo.run.analysis.container import as_dataset, container_path
from tvbo.run.analysis.declared import (
    refuse_beside,
)
from tvbo.run.analysis.digests import (
    environment_location,
    source_digests,
    table_digest,
)
from tvbo.run.analysis.mapping import (
    Overlay,
)
from tvbo.run.analysis.order import used_cohorts
from tvbo.run.analysis.record import provenance
from tvbo.run.analysis.sweeps import evaluate, evaluated_sweep, gathered_cells, swept_axes
from tvbo.run.analysis.table_import import convert_table
from tvbo.specify.elaboration.analyses import (
    analysis_name,
    is_persisted,
)
from tvbo.specify.records import as_list, slot_of
from tvbo.specify.sources.arguments import as_plain
from tvbo.specify.sources.containers import register_transient, transient_root
from tvbo.specify.sources.result_records import sidecar_path

logger = logging.getLogger("tvbo.run")


def run_analysis(
    analysis,
    results_root=None,
    *,
    write_root=None,
    compress: bool = True,
    datasets=None,
    source_dir=None,
    targets=None,
    parts=None,
) -> Path:
    """Execute one declared analysis and persist its result. Returns the container path.

    Its ``used:`` arguments are read from *results_root* and its container is written to *write_root*, which defaults to *results_root*: a workflow rule reads what the rules before it wrote and writes where its own output is expected. A swept analysis (:func:`swept_axes`) evaluates every cell and writes one container laid out by value (:func:`evaluated_sweep`); a ``table`` is converted by its importer (:func:`convert_table`); an analysis whose ``environment`` names an interpreter makes its calls there, located (:func:`environment_location`). *datasets* are the study's (``SimulationStudy.datasets``), needed by an analysis that reads a ``cohort``; *source_dir* is the study root a relative ``bids_root`` resolves against; *targets* are the study's ``targets:``, whose quantities a ``quantity`` reference reads.

    A cell of a fanned sweep (:func:`tvbo.run.study.pins.pin_analysis_cell`) keeps each of its ``_pinned_axes`` as a scalar coordinate named by the axis's parameter, and its sidecar records the provenance and the pins but no digest, since the gather that reads the cell is what a study checks for staleness. Given the *parts* those cells wrote (:func:`tvbo.run.study.analyses.run_named_analyses`), the analysis lays them out into the sweep instead of computing it (:func:`gathered_cells`), reading none of its inputs.

    An analysis declared ``persist: false`` is written to this process's transient root for its study instead (:func:`tvbo.specify.sources.containers.transient_root`, deleted at exit) and registered under that study, so the analyses and experiments that read it in the same run resolve it, a figure, report or kit is refused it, and nothing of it is left under the study. A persisted write drops any such registration, so what reads the analysis next reads the container under the study.
    """
    import xarray as xr
    import yaml

    from tvbo.run.results.io import write_container
    from tvbo.specify.units.declared import analysis_units

    name = analysis_name(analysis)
    refuse_beside(analysis)
    table = slot_of(analysis, "table")
    sha256 = table_digest(table, source_dir) if table is not None else None
    cohorts = used_cohorts(analysis, datasets, source_dir)
    axes = swept_axes(analysis)
    located = environment_location(analysis, source_dir)
    pins = getattr(analysis, "_pinned_axes", None) or {}
    if parts is not None:
        ds = gathered_cells(analysis, axes, parts)
    else:
        refs = reference_context(results_root, datasets, source_dir, targets)
        read = functools.partial(kwargs_of, refs=refs)
        view = analysis if located is None else Overlay(analysis, environment=located)
        with xr.set_options(keep_attrs=False):  # arithmetic on an input drops its unit, which the result need not be in
            if table is not None:
                node_coords = read(analysis)[1]
                ds = as_dataset(
                    name, convert_table(analysis, source_dir, sha256, refs), slot_of(analysis, "dims"), node_coords
                )
            elif axes:
                ds = evaluated_sweep(view, axes, read)
            else:
                ds = evaluate(view, *read(analysis))
        ds = ds.assign_coords(pins)

    persisted = is_persisted(analysis)
    out = results_root if write_root is None else write_root
    path = container_path(name, out if persisted else transient_root(results_root))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_container(ds, path, compress, analysis_units(analysis))
    register_transient(results_root, name, None if persisted else path)
    record = provenance(analysis, (str(v)[len("observation__") :] for v in ds.data_vars), cohorts, axes)
    if pins:
        record["pins"] = {parameter: as_plain(value) for parameter, value in pins.items()}
    else:
        # The declaration's own digest travels in the sidecar, so staleness is per analysis rather than "the spec file was touched" (see manifest.stale_or_missing_analyses) and the container has one companion rather than three.
        from tvbo.run.study.manifest import analysis_fingerprint

        sources = source_digests(analysis, source_dir, sha256, targets)
        record["declaration_digest"] = analysis_fingerprint(analysis, cohorts, sources)
        if sources:
            record["source_digests"] = sources
    if table is not None:
        record["table"] = {"source": str(slot_of(table, "source")), "digest": {"SHA-256": sha256}}
    if located is not None:
        record["environment"] = located
    with written_whole(sidecar_path(path)) as part:
        part.write_text(yaml.safe_dump(record, sort_keys=False))
    return path


def run_analyses(
    analyses,
    results_root=None,
    *,
    write_root=None,
    compress: bool = True,
    on_start=None,
    on_done=None,
    datasets=None,
    source_dir=None,
    targets=None,
    parts=None,
) -> list[Path]:
    """Execute ``analyses`` in the given order, returning the containers written.

    *write_root*, *datasets*, *source_dir* and *targets* are handed to each :func:`run_analysis`, and to an analysis named in *parts*, ``{name: containers}``, the containers its fanned cells wrote, which it gathers.

    ``on_start(name)`` / ``on_done(name, path)`` report progress to a caller's logger without this module choosing an output style.

    Names are checked against each other first: a BIDS entity value keeps only the alphanumeric characters, so ``calcium_c10`` and ``calciumC10`` would write the same container and the second would silently replace the first.
    """
    listed = as_list(analyses)
    _reject_colliding_names([analysis_name(a) for a in listed])
    written: list[Path] = []
    for analysis in listed:
        name = analysis_name(analysis)
        if on_start:
            on_start(name)
        path = run_analysis(
            analysis,
            results_root,
            write_root=write_root,
            compress=compress,
            datasets=datasets,
            source_dir=source_dir,
            targets=targets,
            parts=(parts or {}).get(name),
        )
        written.append(path)
        if on_done:
            on_done(name, path)
    return written


def _reject_colliding_names(names) -> None:
    """Raise when two analysis names reach the same container filename."""
    from tvbo.specify.sources.bids import entity_value

    by_value = defaultdict(list)
    for name in names:
        by_value[entity_value(name)].append(str(name))
    clashes = {value: found for value, found in by_value.items() if len(set(found)) > 1}
    if clashes:
        detail = "; ".join(
            f"{', '.join(sorted(set(found)))} -> ana-{value}_result.h5" for value, found in sorted(clashes.items())
        )
        raise ValueError(
            f"analyses whose names reach the same container: {detail}. A BIDS entity value keeps only the "
            f"alphanumeric characters, so rename one of them."
        )
