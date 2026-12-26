"""The figure code this study ships beside its specs: one transform and one panel the figure grammar has no words for."""

from tvbo.report.figures.containers import load_layer
from tvbo.report.figures.registry import register_panel, register_transform


@register_transform("zscore")
def zscore(da):
    """Each trace in units of its own standard deviation over time, so traces of different amplitude share one axis."""
    return (da - da.mean("time")) / da.std("time")


@register_panel("ridgeline")
def ridgeline(fig, ax, ctx):
    """One trace per region, each lifted above the last by the panel's ``offset`` option and named at its left end."""
    da = load_layer(ctx["layers"][0]).squeeze()
    offset = float(ctx["opts"].get("offset", 1.0))
    for i, node in enumerate(da["node"].values):
        trace = da.sel(node=node)
        ax.plot(trace["time"], trace + i * offset, color="0.2", linewidth=0.6)
        ax.text(float(trace["time"][0]), i * offset, f"{node} ", ha="right", va="center", fontsize=5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Time (ms)")
