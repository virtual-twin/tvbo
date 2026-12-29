"""Numbers a report prints, read from the containers and the recipe of the study."""

import math
from pathlib import Path

from tvbo.specify.records import normalize_params, value_of

_MISSING = "—"


def fmt(x, digits: int = 2, missing: str = _MISSING) -> str:
    """A computed number for prose, or *missing* when it could not be computed.

    A report reads containers that may not exist yet, and a half-run study must render rather than crash: an absent number shows as a dash, which is visibly not a result.
    """
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return missing
    return f"{x:.{digits}f}" if digits else f"{int(round(x))}"


def sci(x, digits: int = 2, missing: str = _MISSING) -> str:
    """A computed number in scientific notation, or *missing*."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return missing
    return f"{x:.{digits}e}"


def p_text(p, floor: float = 1e-3) -> str:
    """A p value as its own clause, so a tiny one reads as a bound rather than as `p = 0.000`.

    Written the way a results sentence wants it, operator included, because `p = < .001` is what happens when the operator is fixed in the sentence and the bound arrives from the number.
    """
    p = float(p)
    return f"p < {floor:g}".replace("0.", ".") if p < floor else f"p = {p:.3f}".replace("= 0.", "= .")


_NUMBER_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")


def spelled(n: int) -> str:
    """A small computed count as a word, so a sentence can open with it.

    Reports compute their own counts, and a computed count often lands where prose wants a word rather than a numeral. Anything past twelve stays a numeral, which is where the convention itself gives up.
    """
    n = int(n)
    return _NUMBER_WORDS[n] if 0 <= n < len(_NUMBER_WORDS) else str(n)


def recipe_param(experiment, name, group: str = "dynamics"):
    """A declared parameter's value, read from the recipe rather than typed into prose.

    *group* selects where to look: ``"dynamics"`` for the model's parameters, or the name of a single event/coupling whose parameters to read. Returns None when the name is not declared, so a renamed parameter shows as a dash instead of silently reporting a stale literal.
    """
    holder = getattr(experiment, group, None) if group != "dynamics" else experiment.dynamics
    return value_of(normalize_params(getattr(holder, "parameters", None)).get(name))


def _result_container(out_dir, experiment) -> Path | None:
    """The saved result of ``experiment`` under ``out_dir``, or None when it has not been run.

    Located by :func:`tvbo.specify.sources.containers.locate_exp_container`, the lookup every cross-experiment reader shares, so a report reads the container a figure and a warm start read. Several runs of the experiment under ``out_dir`` raise :class:`tvbo.specify.sources.containers.AmbiguousContainerError` rather than opening whichever sorts first.
    """
    from tvbo.specify.sources.containers import locate_exp_container

    try:
        return locate_exp_container(out_dir, experiment)
    except FileNotFoundError:
        return None


def open_result(out_dir, experiment):
    """The result container of an experiment, or None when it has not been run."""
    import xarray as xr

    path = _result_container(out_dir, experiment)
    return None if path is None else xr.open_dataset(path, engine="h5netcdf")


def result_sidecar(out_dir, experiment) -> dict:
    """The YAML sidecar `tvbo run` wrote beside a result, or an empty dict."""
    from tvbo.specify.sources.result_records import sidecar_path
    from tvbo.specify.sources.yaml_loader import read_recorded

    path = _result_container(out_dir, experiment)
    sidecar = None if path is None else sidecar_path(path)
    return read_recorded(sidecar) if sidecar is not None and sidecar.is_file() else {}


def sidecar_value(meta: dict, *path):
    """A value dug out of a sidecar by key path, unwrapping a ``{value: ...}`` leaf."""
    node = meta
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node.get("value") if isinstance(node, dict) else node


def analysis_dataset(out_dir, name):
    """A declared analysis's own container, or None when the analysis has not been run.

    The report reads the same container the figures do, so a number in the prose and the number in the panel are the same number — never two computations of one quantity.
    """
    import xarray as xr

    from tvbo.specify.sources.containers import locate_analysis_container

    try:  # the resolver that also sees a container left by the pre-record layout
        path = locate_analysis_container(Path(out_dir), name)
    except FileNotFoundError:
        return None
    return xr.open_dataset(path, engine="h5netcdf")


def analysis_output(out_dir, name, variable):
    """One named output of a declared analysis, matched by tvbo's own output resolution."""
    from tvbo.specify.sources.result_records import match_output

    ds = analysis_dataset(out_dir, name)
    if ds is None:
        return None
    try:
        return ds[match_output(ds.data_vars, variable)]
    except KeyError:
        return None


def analysis_scalar(out_dir, name, variable):
    """One scalar out of a declared analysis, or None when it has not been run."""
    da = analysis_output(out_dir, name, variable)
    return None if da is None else float(da.values)


def crossref_div(identifier: str, content: str, caption: str) -> str:
    """Wrap *content* as a Quarto cross-referenceable float with a COMPUTED caption.

    Quarto's `tbl-cap`/`fig-cap` cell options take a literal string, so a caption holding a computed value has to use the cross-reference div instead: the div's last paragraph is the caption, and it is ordinary markdown. This is what gives a printed table a real "Table N" number and a `@tbl-…` target rather than leaving it captionless in the flow.

    Args:
        identifier: Reference id, e.g. ``"tbl-scorecard"``. Must carry a float prefix (``tbl-``, ``fig-``, ``lst-``) or Quarto will not number it.
        content: The table or figure markdown.
        caption: One sentence saying what the reader is looking at.
    """
    return f"::: {{#{identifier}}}\n\n{content.strip()}\n\n{caption.strip()}\n\n:::\n"
