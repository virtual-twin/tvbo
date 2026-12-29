"""Declared figures drawn with bsplot, and the workflow that renders them. The names here are what a study's own figure code is written with."""

from tvbo.report.figures.containers import load_layer, load_scalar
from tvbo.report.figures.registry import register_panel, register_transform
from tvbo.report.figures.theme import resolve_color, resolve_colormap

__all__ = ["load_layer", "load_scalar", "register_panel", "register_transform", "resolve_color", "resolve_colormap"]
