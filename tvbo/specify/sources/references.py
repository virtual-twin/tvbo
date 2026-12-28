"""Reads what a reference names: which record, of which study, and which array of it."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from tvbo.specify.sources.labelled import WHOLE_RUN_AXIS


def experiment_id(iri) -> str | None:
    """Experiment id of an ``iri`` whose last segment IS an experiment token, else ``None``.

    ``tvbo:exp/<study>/exp-32`` / ``exp-32`` / ``exp32`` / a bare ``32`` -> ``"32"``. A curated / dataset iri whose last segment merely *contains* digits (``rec-avgMatrix_atlas-HCPMMP1``) returns ``None`` — so it is not misread as an experiment (which would silently bind to ``exp-1``); ``locate_container`` then treats it as a path / curated reference instead.
    """
    if not iri:
        return None
    key = re.split(r"[:/#]", str(iri))[-1]
    m = re.fullmatch(r"(?:exp-?)?(\d+)", key)
    return m.group(1) if m else None


_IRI_KINDS = ("exp", "ana")
"""The container kinds a tvbo result IRI can name: a run, or a declared analysis."""


def iri_scope(iri) -> tuple[str | None, str | None, str | None]:
    """``(kind, study, name)`` of a tvbo result IRI, or three ``None``.

    ``tvbo:exp/<study>/exp-<id>`` and ``tvbo:ana/<study>/<name>`` each name what kind of container they point at, which study owns it, and the container itself. The kind is READ from its own segment, never inferred from the shape of the last one: a curated IRI whose tail happens to look like an analysis name must not be resolved as one.
    """
    if not iri:
        return (None, None, None)
    segments = [s for s in re.split(r"[:/#]", str(iri)) if s]
    for index, segment in enumerate(segments[:-2]):
        if segment in _IRI_KINDS:
            return (segment, segments[index + 1], segments[index + 2])
    return (None, None, None)


def names_a_container(iri) -> bool:
    """Whether *iri* names a result container: by an ``exp/`` or ``ana/`` scope (:func:`iri_scope`), or by the experiment number it ends on (:func:`experiment_id`)."""
    return iri_scope(iri)[0] is not None or experiment_id(iri) is not None


def source_id_int(value) -> int:
    """Numeric experiment id from an Experiment, an ``exp-N``/``N`` string, or an int.

    The integer is what ``locate_exp_container`` globs by. An experiment's label is turned into its id where the study is loaded (:func:`tvbo.specify.sources.yaml_loader._name_experiments_by_id`), so one that arrives here comes from a document that declares no experiments, and is refused.
    """
    eid = experiment_id(getattr(value, "id", value))
    if eid is None:
        raise ValueError(
            f"cross-experiment sourcing: cannot read an experiment id from {value!r} "
            f"(expected an experiment, an 'exp-N'/'N' string, or an integer; a label is read only in the "
            f"document of the study that declares the experiment)."
        )
    return int(eid)


def is_local_ref(ref) -> bool:
    """A ``DataRef`` with no WHERE (no ``experiment``, ``analysis``, ``cohort``, ``quantity`` or ``iri``).

    Such a reference names one of *this* experiment's own outputs (the local end of the reference spectrum, subsuming an ``Argument.value: "observations.x"``); it is resolved by the in-run observation machinery, not by opening a sibling container.
    Consumers test this to route a local reference to the right resolver.
    """
    return all(getattr(ref, w, None) is None for w in ("experiment", "analysis", "cohort", "quantity", "iri"))


def place_named(ref, results_root=None, fallback_experiment=None) -> tuple:
    """A ``DataRef``'s WHERE, before any file is picked: ``("exp", root, id)``, ``("ana", root, name)`` or ``("path", path)``.

    Precedence ladder (matches the design's one rule): an explicit ``experiment`` id, an ``analysis`` name, or an ``iri`` naming an ``ana/<study>/<name>`` scope or carrying a trailing experiment number resolves against ``results_root``; a filesystem ``iri`` that exists is taken as-is (a curated / external container); a reference with no WHERE falls back to ``fallback_experiment`` (the enclosing ``initial_state.source_experiment``, so the warm-start ergonomic of naming the sibling once is preserved). Raises when none applies.
    """
    exp = getattr(ref, "experiment", None)
    if exp is not None:
        return ("exp", results_root, source_id_int(exp))

    ana = getattr(ref, "analysis", None)
    if ana is not None:
        return ("ana", results_root, ana)

    iri = getattr(ref, "iri", None)
    if iri:
        p = Path(str(iri))
        if p.exists():
            return ("path", p)
        kind, owner, name = iri_scope(iri)
        # A reference naming a study names a container in THAT study's results; resolving its experiment number against the referring study's root is how a binding silently reads the wrong run.
        if owner and results_root is not None:
            from tvbo.specify.sources.study_layout import sibling_study_root, study_path

            owned = sibling_study_root(owner, results_root)
            results_root = study_path("results", root=owned) if owned else results_root
        if kind == "ana":
            return ("ana", results_root, name)
        eid = experiment_id(iri)
        if eid is not None:
            return ("exp", results_root, int(eid))
        raise FileNotFoundError(
            f"cross-experiment sourcing: could not resolve DataRef iri {iri!r} to a "
            "container (not an existing path, no `ana/<study>/<name>` scope, and no "
            "trailing experiment number)."
        )

    if fallback_experiment is not None:
        return ("exp", results_root, source_id_int(fallback_experiment))

    raise ValueError(
        "cross-experiment sourcing: DataRef has neither 'experiment' nor 'iri' and no "
        "source_experiment fallback — a local reference must be resolved in-run, not here."
    )


def reference_results_root(results_root=None, source_dir=None):
    """Where an ``analysis`` or ``experiment`` reference finds its container: *results_root* when one is stated, else the results directory the study layout gives the study holding *source_dir*, else ``None``."""
    from tvbo.specify.sources.study_layout import study_path, study_root

    if results_root is not None:
        return results_root
    if not source_dir:
        return None
    try:
        return study_path("results", root=study_root(source_dir))
    except (StopIteration, LookupError, OSError):
        return None


def refuse_whole_run_source(ds, source) -> None:
    """Raise where *ds*, the container of experiment *source* that ``initial_state.from_experiment`` starts from, was gathered from whole-run cells (:data:`WHOLE_RUN_AXIS`): a settle to ``source_point`` picks a cell by position, which reads the gather's padding where the cells ran to different extents."""
    axes = [str(name) for name, coord in ds.coords.items() if coord.attrs.get(WHOLE_RUN_AXIS) == "run"]
    if axes:
        raise ValueError(
            f"initial_state.from_experiment: source experiment {source} holds whole-run cells on {axes} (`each_cell: run`), which a settle to `source_point` would pick by position, reading the gather's padding where the cells ran to different extents. "
            f"Start from one cell: run the source pinned at it (`tvbo run --pin <axis>=<value>`), or read that cell's state through a `used:` reference with `sel` on {', '.join(axes)}."
        )


def reference_source(ref) -> tuple[str, Any] | None:
    """The slot naming what a reference reads from, and its value; ``None`` for a reference that names none."""
    named = ((slot, getattr(ref, slot, None)) for slot in ("experiment", "analysis", "cohort", "iri"))
    return next(((slot, value) for slot, value in named if value is not None), None)


def reference_text(ref) -> str:
    """How an error names a reference: what it reads from and the ``output`` it takes."""
    if (source := reference_source(ref)) is None:
        return "a reference"
    output = getattr(ref, "output", None)
    return f"the reference to {source[0]} {str(source[1])!r}" + (f", output {str(output)!r}" if output else "")
