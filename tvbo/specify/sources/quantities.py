"""The named quantities a study's ``targets:`` declare, and the one number each of their sides states or reads."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from tvbo.specify.elaboration.analyses import analysis_refs
from tvbo.specify.records import as_list

REDUCTIONS = {
    "max": np.nanmax,
    "min": np.nanmin,
    "mean": np.nanmean,
    "median": np.nanmedian,
    "std": lambda a: np.nanstd(a, ddof=1),
    "iqr": lambda a: np.subtract(*np.nanpercentile(a, [75, 25])),
}


def as_text(value) -> str | None:
    """An enum member or a plain value as its string, None for None."""
    return None if value is None else str(getattr(value, "value", value))


def quantities(targets) -> dict[str, tuple[Any, Any]]:
    """Every quantity of *targets*, a study's ``targets:``, by name, as ``(target, quantity)``, in declaration order."""
    return {str(q.name): (t, q) for t in as_list(targets) for q in as_list(t.quantities)}


def scored(targets) -> list:
    """The targets of *targets*, a study's ``targets:``, that are scored: those that declare no ``status``.

    A target with a declared status reads nothing: no reference its quantities hold is resolved, located or taken as an input anywhere, so what reads one of its quantities, a criterion of a scored target or an analysis, reads only its literal published ``value`` (:func:`refused_quantities`).
    """
    return [t for t in as_list(targets) if t.status is None]


def refused_quantities(owners, reproduced=(), published=()) -> list[str]:
    """The quantities a reader names that it may not read, each as a refusal names it: those of a target with a declared status (:func:`scored`) it reads on their reproduced side (*reproduced*) or on a published side that is a reading (*published*). *owners* are the study's quantities by name (:func:`quantities`); a name that is none of them is left to the caller."""
    referenced = {n for n in reproduced if n in owners} | {
        n for n in published if n in owners and getattr(owners[n][1].published, "used", None) is not None
    }
    return [
        f"quantity {n!r} of target {owners[n][0].id}, which declares status {as_text(owners[n][0].status)!r}: a quantity of a target with a declared status is read only by its literal published `value`"
        for n in sorted(referenced)
        if owners[n][0].status is not None
    ]


_QUANTITY_TAKES_NONE = ("experiment", "analysis", "cohort", "iri", "output", "sel", "transform", "coordinate", "query")
"""The slots of a reference that reads a quantity (``DataRef.quantity``) it takes none of: the quantity names its number by itself."""


def quantity_problem(ref, declared) -> str | None:
    """Why the reference *ref*, which reads a target quantity (``DataRef.quantity``), cannot be read among *declared*, the study's quantities by name (:func:`quantities`): it declares a slot such a reference takes none of (:data:`_QUANTITY_TAKES_NONE`, ``reconcile: by_label``), or names no quantity, one with no published side, or one of a target with a declared status whose published side is a reading (:func:`scored`); None where it can."""
    from tvbo.specify.sources.node_order import reconcile_mode

    name = str(ref.quantity)
    extra = [f"`{s}`" for s in _QUANTITY_TAKES_NONE if getattr(ref, s, None)]
    if reconcile_mode(ref) == "by_label":
        extra.append("`reconcile: by_label`")
    if extra:
        return f"reads quantity {name!r} and declares {', '.join(extra)}; a quantity names its one number by itself"
    if name not in declared:
        return f"reads quantity {name!r}, which is no quantity of the study's targets (have {sorted(declared)})"
    if declared[name][1].published is None:
        return f"reads quantity {name!r}, which has no published side"
    unscored = refused_quantities(declared, published=[name])
    return f"reads {unscored[0]}" if unscored else None


def quantity_readings(refs, targets) -> list:
    """*refs*, each reference among them to a quantity of a scored target of *targets* (``DataRef.quantity``, :func:`scored`), a study's ``targets:``, followed by the reference its published side reads, so what reads the quantity reads, for its order and its staleness, what that reading reads; a literal published side reads none, and *targets* None follows none."""
    published = {name: q.published for name, (_, q) in quantities(scored(targets)).items()}
    out = []
    for ref in refs:
        name = getattr(ref, "quantity", None)
        reading = getattr(published.get(str(name)), "used", None) if name is not None else None
        out += [ref] if reading is None else [ref, reading]
    return out


def published_quantity(ref, targets):
    """The quantity the reference *ref* reads (``DataRef.quantity``) among *targets*, a study's ``targets:``, which has a published side.

    Raises:
        ValueError: *targets* is None, the reader not being handed the study's targets, or :func:`quantity_problem` finds a problem with *ref*.
    """
    if targets is None:
        raise ValueError(
            f"a reference reads target quantity {ref.quantity!r}, which only an argument of a study's analysis reads, against the study's `targets:`."
        )
    declared = quantities(targets)
    problem = quantity_problem(ref, declared)
    if problem is not None:
        raise ValueError(f"a reference {problem}.")
    return declared[str(ref.quantity)][1]


def published(ref, targets, results_root=None, source_dir=None):
    """The published side of the quantity the reference *ref* reads among *targets* (:func:`published_quantity`), as a 0-d array in the quantity's ``unit``: its literal ``value``, or the one number its reading reads (:func:`side_value`).

    Raises:
        FileNotFoundError: The container its reading reads has not been produced, naming the quantity and the container.
    """
    import xarray as xr

    quantity = published_quantity(ref, targets)
    value = side_value(quantity.published, results_root, source_dir)
    if value is None:
        raise FileNotFoundError(
            f"quantity {ref.quantity!r} reads its published side from {source_name(quantity.published.used)}, which has not been produced."
        )
    return xr.DataArray(value, attrs={"units": str(quantity.unit)} if quantity.unit else {})


def check_quantity_references(study) -> None:
    """Refuse, naming each, a reference of the study's analyses or targets that reads a target quantity (``DataRef.quantity``) where it cannot be read: one of an analysis's arguments that :func:`quantity_problem` finds a problem with, and one a scored target's reading holds (:func:`references`), which would read the targets themselves. Any other reader is not handed the study's targets and refuses such a reference by name when it reads it (:func:`published_quantity`).

    Raises:
        ValueError: Naming every such reference and what holds it.
    """
    from tvbo.specify.elaboration.analyses import analysis_name, study_analyses

    declared = quantities(study.targets)
    problems = [
        f"analysis {analysis_name(a)!r} {problem}"
        for a in study_analyses(study)
        for ref in analysis_refs(a)
        if getattr(ref, "quantity", None) is not None and (problem := quantity_problem(ref, declared)) is not None
    ]
    problems += [
        f"a target's reading reads quantity {ref.quantity!r}; a reading reads a container"
        for ref in references(study)
        if ref.quantity is not None
    ]
    if problems:
        raise ValueError("A reference to a target quantity cannot be read:\n  - " + "\n  - ".join(problems))


def references(study) -> list:
    """Every DataRef the study's scored targets read (:func:`scored`), published and reproduced sides alike, in declaration order."""
    return [
        side.used
        for _, q in quantities(scored(study.targets)).values()
        for side in (q.published, q.reproduced)
        if side is not None and side.used is not None
    ]


def source_name(ref) -> str:
    """How a reference names its container in a detail line: ``ana-<name>``, ``exp-<id>`` or its ``iri``."""
    from tvbo.specify.sources.references import source_id_int

    if getattr(ref, "analysis", None) is not None:
        return f"ana-{ref.analysis}"
    if getattr(ref, "experiment", None) is not None:
        return f"exp-{source_id_int(ref.experiment)}"
    return str(getattr(ref, "iri", None) or getattr(ref, "cohort", None))


def read(reading, results_root, source_dir=None) -> float | None:
    """The one number *reading* states, or None when the container it reads has not been produced.

    The reference resolves as every kept-result reader resolves it (:func:`tvbo.specify.sources.dataref.resolve_dataref`), and ``reduce`` collapses the array, ignoring NaN, so a reading whose every value is NaN is NaN; without ``reduce`` the array must hold exactly one value.

    Raises:
        ValueError: The container lacks what the reading names, or the reading selects no value, holds text, or holds several values and declares no ``reduce``.
    """
    loaded = loaded_reading(reading, results_root, source_dir)
    if loaded is None:
        return None
    da, where = loaded
    values = np.asarray(getattr(da, "values", da))
    if reading.over is not None:
        return float(np.mean(run_values(da, reading, where)))
    reduce = as_text(reading.reduce)
    if reduce is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(REDUCTIONS[reduce](values.astype(float)))
    if values.size != 1:
        raise ValueError(f"{where} holds {values.size} values; declare a `reduce`, or `over` where they are runs")
    return float(values.reshape(()))


def side_value(side, results_root, source_dir=None) -> float | None:
    """The number a quantity's *side* states: a published side's literal ``value``, else what its reading reads (:func:`read`), None where the container it reads has not been produced."""
    value = getattr(side, "value", None)
    return float(value) if value is not None else read(side, results_root, source_dir)


def loaded_reading(reading, results_root, source_dir=None):
    """``(array, where)`` of what *reading* reads, *where* naming it in a message; None where the container it reads has not been produced.

    Raises:
        ValueError: The container lacks what the reading names, or the reading selects no value or holds text.
    """
    from tvbo.specify.sources.dataref import resolve_dataref

    where = f"{source_name(reading.used)}:{reading.used.output}"
    try:
        da = resolve_dataref(reading.used, results_root=results_root, source_dir=source_dir, transient=False)
    except FileNotFoundError:
        return None
    except LookupError as error:
        raise ValueError(f"{where}: {error}") from None
    values = np.asarray(getattr(da, "values", da))
    if values.size == 0:
        raise ValueError(f"{where} selects no value")
    if values.dtype.kind in "OSUV":
        raise ValueError(f"{where} holds text ({values.dtype}); a target reads numbers")
    return da, where


def run_values(da, reading, where: str) -> np.ndarray:
    """The value of each run in *da*, whose only dimension of more than one entry must be the one *reading* names in ``over``.

    Raises:
        ValueError: *da* has no such dimension, varies along another one too, or a run has no finite value.
    """
    dims = [d for d, n in zip(getattr(da, "dims", ()), da.shape, strict=True) if n > 1]
    if str(reading.over) not in getattr(da, "dims", ()) or set(dims) - {str(reading.over)}:
        raise ValueError(f"{where} varies along {dims}, not along the runs {str(reading.over)!r} alone")
    values = np.asarray(da.values, dtype=float).ravel()
    if not np.isfinite(values).all():
        raise ValueError(f"{where} has a run without a finite value")
    return values
