"""The ModelingToolkit.jl backend: one `@component` compiled by `mtkcompile` and solved, without NetworkDynamics.jl."""

from __future__ import annotations

from tvbo.generate.backends.base import BaseAdapter


class ModelingToolkitAdapter(BaseAdapter):
    """Writes an experiment as ModelingToolkit.jl code."""

    TEMPLATE = "tvbo-mtk-experiment.jl.mako"
