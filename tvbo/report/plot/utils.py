# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""Plotting helpers for TVB-O figures.

Provides the entry point that puts TVB-O's look in force, the TVB brand color palette derived from the TVB logo SVG, colormap and color-conversion utilities, and a multi-view brain surface renderer.
"""

from os.path import abspath, dirname, join
from xml.etree import ElementTree as ET

import matplotlib.colors as mcolors
import numpy as np

ROOT = abspath(dirname(__file__))


def use_tvbo_style():
    """Put TVB-O's own look in force: bsplot's registered sheet for the geometry, the curated theme for the colours.

    The same two layers a declared figure gets, in the same order, so a built-in plot and a rendered `Figure` beside it cannot disagree about what TVB-O looks like. There is no sheet of our own any more — one carrying its own colour cycle is exactly what the palette exists to prevent.
    """
    import bsplot

    from tvbo.report.plot import palette

    bsplot.style.use("tvbo")
    palette.use(palette.PATH)


def styled_axes(**figure):
    """The axes of a new figure in TVB-O's own look, *figure* the keywords of ``plt.subplots``. A plot drawn on axes it is given keeps the look of the figure they stand in, since the look is global and would change every other panel of it."""
    import matplotlib.pyplot as plt

    use_tvbo_style()
    return plt.subplots(**figure)[1]


def extract_svg_colors(svg_path):
    """Extracts colors from an SVG file and returns them as a list of hex codes."""
    # Parse the SVG file
    tree = ET.parse(svg_path)
    root = tree.getroot()

    # Define namespaces to search for style attributes within the SVG
    namespaces = {"svg": "http://www.w3.org/2000/svg"}

    # Find all elements with a 'style' attribute or fill/stroke attributes
    style_elems = root.findall(".//*[@style]", namespaces)
    fill_elems = root.findall(".//*[@fill]", namespaces)
    stroke_elems = root.findall(".//*[@stroke]", namespaces)

    # Extract color values
    color_values = set()  # Use a set to avoid duplicates

    # Helper function to extract color values from a style string
    def add_color_from_style(style_str):
        """Parse `fill:` and `stroke:` colors from a CSS style string into `color_values`.

        Args:
            style_str: Value of an SVG element's `style` attribute.
        """
        color_attrs = ["fill:", "stroke:"]
        for attr in color_attrs:
            start = style_str.find(attr)
            if start != -1:
                start += len(attr)
                end = style_str.find(";", start)
                end = end if end != -1 else len(style_str)
                color = style_str[start:end].strip()
                if color not in ["none", "transparent"]:
                    color_values.add(color)

    # Extract colors from style attributes
    for elem in style_elems:
        style_str = elem.get("style")
        add_color_from_style(style_str)

    # Extract colors from fill and stroke attributes
    for elem in fill_elems + stroke_elems:
        color = elem.get("fill") or elem.get("stroke")
        if color and color not in ["none", "transparent"]:
            color_values.add(color)

    return color_values


# Convert hex to RGB, then RGB to HSV, and return a sortable representation
def hex_to_sortable_hsv(hex_color):
    """Convert a hex color to a sortable HSV tuple.

    Args:
        hex_color: Hexadecimal color string (e.g. `"#2E9795"`).

    Returns:
        The `(hue, saturation, value)` components as a tuple, suitable as a sort key for ordering colors by hue.
    """
    # Convert hex color to RGB and then to HSV
    rgb_color = mcolors.hex2color(hex_color)
    hsv_color = mcolors.rgb_to_hsv(np.array([rgb_color]))
    # Flatten the HSV array to get a sortable tuple
    return tuple(hsv_color.flatten())


# TVB-Colors
formatted_hex_colors = ["#" + color.strip("#") for color in extract_svg_colors(join(ROOT, "assets", "tvb_logo.svg"))]

# Sort the colors using the new conversion function
_tvb_colors = sorted(formatted_hex_colors, key=hex_to_sortable_hsv)
tvb_colors = list(np.array(_tvb_colors)[[0, 1, 2, 3, 5, 7, 8, 10, 12, 15, 16, 20, 21, 22, 23, 24, 25, 26]])

# Simple 4-color palette for quick use
tvb_colors_simple = ["#2E9795", "#935495", "#4EA8E5", "#E58221"]


def get_cmap(colors=None):
    """Get a ListedColormap from given colors (defaults to ``tvb_colors_simple``).

    Parameters
    ----------
    colors : list, optional
        List of colors.

    Returns:
    -------
    ListedColormap
    """
    from matplotlib.colors import ListedColormap

    return ListedColormap(colors or tvb_colors_simple)
