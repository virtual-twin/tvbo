"""The traces of a NeuroML example beside those of tvbo's run of it, in the displays the example declares."""

from __future__ import annotations

import re
from dataclasses import dataclass
from xml.etree import ElementTree

import numpy as np

from tvbo.run.runtimes.lems_examples import lems_examples_dir, parse_lems_output_columns, si_quantities
from tvbo.specify.units import unit_multiplier


@dataclass
class _DisplayLine:
    """One <Line> inside a <Display>."""

    line_id: str
    quantity: str
    color: str
    scale: str


@dataclass
class _Display:
    """One <Display> element from a LEMS Simulation."""

    display_id: str
    title: str
    time_scale: str
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    lines: list[_DisplayLine]


def parse_lems_displays(lems_file: str) -> list[_Display]:
    """Parse Display + Line elements from a LEMS XML file.

    Parameters
    ----------
    lems_file : str
        LEMS filename (e.g. 'LEMS_NML2_Ex9_FN.xml') resolved relative to the LEMSexamples directory.

    Returns:
    -------
    list of _Display objects with their Line children.
    """
    path = lems_examples_dir() / lems_file
    tree = ElementTree.parse(path)
    root = tree.getroot()
    sim = root.find("Simulation")
    if sim is None:
        return []

    displays = []
    for disp in sim.findall("Display"):
        lines = []
        for ln in disp.findall("Line"):
            lines.append(
                _DisplayLine(
                    line_id=ln.attrib.get("id", ""),
                    quantity=ln.attrib.get("quantity", ""),
                    color=ln.attrib.get("color", "#000000"),
                    scale=ln.attrib.get("scale", "1"),
                )
            )
        displays.append(
            _Display(
                display_id=disp.attrib.get("id", ""),
                title=disp.attrib.get("title", ""),
                time_scale=disp.attrib.get("timeScale", "1ms"),
                xmin=float(disp.attrib.get("xmin", "0")),
                xmax=float(disp.attrib.get("xmax", "100")),
                ymin=float(disp.attrib.get("ymin", "-80")),
                ymax=float(disp.attrib.get("ymax", "40")),
                lines=lines,
            )
        )
    return displays


def _match_quantity_to_col(quantity: str, tvbo_cols: list[str]) -> str | None:
    """Best-effort match a LEMS quantity path to a TVBO column name.

    LEMS uses e.g. ``izpopBurst[0]/v`` while TVBO produces ``izBurst_pop[0]/v``.  We try progressively looser matching.
    """
    # Direct match
    if quantity in tvbo_cols:
        return quantity

    # Extract the variable part after last /
    parts = quantity.rsplit("/", 1)
    var_suffix = parts[-1] if len(parts) > 1 else quantity

    # Try matching by suffix
    candidates = [c for c in tvbo_cols if c.endswith("/" + var_suffix)]
    if len(candidates) == 1:
        return candidates[0]

    # Try matching by population index pattern: pop[N]/var
    idx_match = re.search(r"\[(\d+)\]", quantity)
    if idx_match:
        idx = idx_match.group(0)
        candidates = [c for c in tvbo_cols if idx in c and c.endswith("/" + var_suffix)]
        if len(candidates) == 1:
            return candidates[0]

    return None


def _scale_factor(scale: str) -> float:
    """What a value in SI units is multiplied by to be read on a LEMS *scale*, such as ``1mV`` or ``1``."""
    number, unit = re.fullmatch(r"([-+.\deE]*)\s*(\w*)", scale.strip()).groups()
    return 1.0 / (float(number or 1) * float(unit_multiplier(unit) if unit else 1))


def plot_lems_comparison(
    lems_file: str,
    ref_outputs: dict[str, np.ndarray],
    result=None,
    title_prefix: str = "",
):
    """Create publication-quality comparison plots mirroring LEMS Display layout.

    For each Display in the LEMS file, creates one subplot panel with:
    - Reference traces as solid lines (using original colors from LEMS)
    - TVBO traces as dashed lines (same color, slightly transparent)

    Parameters
    ----------
    lems_file : str
        Reference LEMS filename (e.g. 'LEMS_NML2_Ex2_Izh.xml') ref_outputs : dict
        {filename: array} from run_lems_example()
    result : ExperimentResult, optional
        The run of ``exp.run("neuroml")``. If None, only the reference is plotted.
    title_prefix : str, optional
        Prefix for figure titles (e.g. 'Ex2')
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    displays = parse_lems_displays(lems_file)
    output_cols = parse_lems_output_columns(lems_file)
    if not displays:
        return

    # Without an explicit OutputFile, jNeuroML writes Display quantities to auto.dat in order.
    auto_position = {}
    col_counter = 1  # col 0 is time
    for d in displays:
        for ln in d.lines:
            q = ln.quantity
            if q not in auto_position:
                auto_position[q] = col_counter
                col_counter += 1

    # Build ref lookup: quantity → (filename, col_idx)
    ref_lookup: dict[str, tuple[str, int]] = {}
    if output_cols:
        # Only files the run actually produced; a declared OutputFile the backend never wrote must degrade to "no reference trace", not a KeyError below.
        for fname, qs in output_cols.items():
            if fname not in ref_outputs:
                continue
            for i, q in enumerate(qs):
                ref_lookup[q] = (fname, i + 1)
    # For auto.dat fallback, use positional mapping
    if not ref_lookup and "auto.dat" in ref_outputs:
        for q, idx in auto_position.items():
            if idx < ref_outputs["auto.dat"].shape[1]:
                ref_lookup[q] = ("auto.dat", idx)

    tvbo_time, tvbo_lookup = si_quantities(result) if result is not None else (None, {})

    # Positional TVBO matching: for each variable name (e.g. 'v'), track consumption order to handle multiple populations
    _tvbo_by_var: dict[str, list[str]] = {}
    for col_name in tvbo_lookup:
        var = col_name.rsplit("/", 1)[-1] if "/" in col_name else col_name
        _tvbo_by_var.setdefault(var, []).append(col_name)
    _tvbo_consumed: dict[str, int] = {}

    for display in displays:
        if not display.lines:
            continue

        fig, ax = plt.subplots(figsize=(10, 3.5))
        has_ref = False
        has_tvbo = False

        for line in display.lines:
            color = line.color
            if not color.startswith("#"):
                color = f"#{color}"
            scale = _scale_factor(line.scale)
            label = line.line_id or line.quantity.split("/")[-1]

            # Find reference data
            ref_info = ref_lookup.get(line.quantity)
            if ref_info:
                fname, col_idx = ref_info
                ref_arr = ref_outputs[fname]
                t_ref = ref_arr[:, 0] * _scale_factor(display.time_scale)
                y_ref = ref_arr[:, col_idx] * scale
                ax.plot(t_ref, y_ref, color=color, alpha=0.9, linewidth=1.5, label=f"{label} (ref)")
                has_ref = True

            # Find matching TVBO column — try direct match, then positional
            tvbo_col = _match_quantity_to_col(line.quantity, list(tvbo_lookup.keys()))
            if not tvbo_col:
                var = line.quantity.rsplit("/", 1)[-1] if "/" in line.quantity else line.quantity
                candidates = _tvbo_by_var.get(var, [])
                pos = _tvbo_consumed.get(var, 0)
                if pos < len(candidates):
                    tvbo_col = candidates[pos]
                    _tvbo_consumed[var] = pos + 1

            if tvbo_col and tvbo_time is not None:
                t_tvbo = tvbo_time * _scale_factor(display.time_scale)
                y_tvbo = tvbo_lookup[tvbo_col] * scale
                ax.plot(t_tvbo, y_tvbo, color=color, alpha=0.5, linewidth=1.5, linestyle="--", label=f"{label} (TVBO)")
                has_tvbo = True

        title = display.title
        if title_prefix:
            title = f"{title_prefix}: {title}"
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"Time ({display.time_scale})")
        ax.set_ylim(display.ymin, display.ymax)
        ax.set_xlim(display.xmin, display.xmax)
        ax.grid(True, alpha=0.2)

        legend_handles = []
        if has_ref:
            legend_handles.append(Line2D([0], [0], color="gray", linewidth=1.5, label="NeuroML ref (solid)"))
        if has_tvbo:
            legend_handles.append(
                Line2D([0], [0], color="gray", linewidth=1.5, linestyle="--", alpha=0.6, label="TVBO (dashed)")
            )
        if legend_handles:
            ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

        fig.tight_layout()
        plt.show()
