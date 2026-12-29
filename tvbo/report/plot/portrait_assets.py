"""Builds the cortex and logo files the portrait is drawn from; run once when the artwork changes."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from tvbo.report.plot.portrait import BASE36, EMPTY, LEVELS, Cortex, Logo


def build_asset(
    *,
    surface: str = "fsaverage",
    hemi: str = "lh",
    view: str = "lateral",
    width: int = 160,
    density: str = "164k",
    shade: float = 0.85,
    out: Path | str | None = None,
) -> Cortex:
    """Re-render the cortex geometry with bsplot and return (or write) the grid.

    Two ``render_surf_ascii`` calls do all the anatomy: one shades the plain surface — that lighting is the 3-D form — and one paints the binarised curvature unshaded, giving the gyrus/sulcus tint. Both need bsplot and the template data, which is why the result is shipped rather than recomputed.
    """
    from bsplot import render_surf_ascii

    common = dict(surface=surface, hemi=hemi, view=view, width=width, glyphs="X", surface_density=density, return_grid=True)
    lit = render_surf_ascii(**common, shade_intensity=shade)
    curv = _curvature(hemi, density)
    tinted = render_surf_ascii(**common, data=(curv > 0).astype(float), cmap="Greys", shade_intensity=0.0)

    cortex = _crop(Cortex(_normalised(lit), _normalised(tinted), _measure_ink_order()))
    if out is not None:
        _write_asset(cortex, Path(out), surface=surface, hemi=hemi, view=view, density=density, shade=shade)
    return cortex


def _crop(cortex: Cortex) -> Cortex:
    """Trim the empty margins, so the shipped grid *is* the cortex bounding box."""
    ys = [y for y, row in enumerate(cortex.light) if any(v is not None for v in row)]
    xs = [x for x in range(len(cortex.light[0])) if any(row[x] is not None for row in cortex.light)]
    box = slice(min(ys), max(ys) + 1), slice(min(xs), max(xs) + 1)
    return cortex._replace(
        light=[row[box[1]] for row in cortex.light[box[0]]],
        curv=[row[box[1]] for row in cortex.curv[box[0]]],
    )


def _measure_ink_order() -> str:
    """Printable ASCII ordered by how much ink each glyph puts on a cell.

    Measured once, at asset-build time, by rasterising the characters in a monospace face — so every character a spec can contain has a place on the ramp, instead of only those in the hand-written :data:`INK_ORDER`.
    """
    import matplotlib.font_manager as fm
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(fm.findfont("DejaVu Sans Mono"), 32)
    chars = [chr(c) for c in range(33, 127)]
    weight = {}
    for ch in chars:
        img = Image.new("L", (40, 48), 0)
        ImageDraw.Draw(img).text((4, 4), ch, fill=255, font=font)
        weight[ch] = sum(img.getdata()) / (255 * 40 * 48)
    return " " + "".join(sorted(chars, key=lambda c: weight[c]))


def _normalised(grid) -> list[list[float | None]]:
    """A render's per-cell luminance, rescaled to 0..1 over the covered cells."""
    covered = grid.chars != ""
    lum = grid.rgb[..., 0] * 0.2126 + grid.rgb[..., 1] * 0.7152 + grid.rgb[..., 2] * 0.0722
    lo, hi = float(lum[covered].min()), float(lum[covered].max())
    span = (hi - lo) or 1.0
    return [
        [float((lum[r, c] - lo) / span) if covered[r, c] else None for c in range(covered.shape[1])]
        for r in range(covered.shape[0])
    ]


def build_logo_asset(*, source: Path | str | None = None, cols: int = 28, out: Path | str | None = None) -> Logo:
    """Rasterise the TVB-O logo into a pixel grid and return (or write) it.

    Two pixel rows per character cell, which is what the half-block glyphs the banner draws with can carry. The mark is supersampled: each target pixel averages its source block for coverage but takes the *dominant* brand colour rather than a blend, so edges stay crisp instead of smearing into intermediate tones. The artwork lives with the docs rather than in the package, so the *asset* is what ships.
    """
    from PIL import Image

    src = Path(source) if source else _logo_source()
    im = Image.open(_rasterise_svg(src, width=cols * 32) if src.suffix.lower() == ".svg" else src).convert("RGBA")
    im = im.crop(im.split()[-1].getbbox())

    rows = max(2, 2 * round(cols * im.height / im.width / 2))
    ss = 8
    big = im.resize((cols * ss, rows * ss), Image.LANCZOS)
    palette = _brand_palette(big)

    alpha, rgb = [], []
    for y in range(rows):
        a_row, c_row = [], []
        for x in range(cols):
            block = [big.getpixel((x * ss + i, y * ss + j)) for j in range(ss) for i in range(ss)]
            a_row.append(sum(px[3] for px in block) / (255 * len(block)))
            weight: dict[tuple[int, int, int], float] = {}
            for r, g, b, a in block:
                if a > 40:
                    key = min(palette, key=lambda c: (c[0] - r) ** 2 + (c[1] - g) ** 2 + (c[2] - b) ** 2)
                    weight[key] = weight.get(key, 0.0) + a
            c_row.append(max(weight, key=weight.get) if weight else palette[0])
        alpha.append(a_row)
        rgb.append(c_row)

    logo = Logo(alpha, rgb)
    if out is not None:
        _write_logo_asset(logo, Path(out), source=src.name, cols=cols)
    return logo


def _brand_palette(im, top: int = 4) -> list[tuple[int, int, int]]:
    """The mark's own flat colours — the few that most of its opaque area uses."""
    from collections import Counter

    counts = Counter(px[:3] for px in im.convert("RGBA").getdata() if px[3] > 220)
    palette = [colour for colour, _ in counts.most_common(top * 12)]
    kept: list[tuple[int, int, int]] = []
    for colour in palette:
        if all(sum((colour[i] - k[i]) ** 2 for i in range(3)) > 900 for k in kept):
            kept.append(colour)
        if len(kept) == top:
            break
    return kept or [(255, 255, 255)]


def _logo_source() -> Path:
    """The TVB-O artwork, preferring the vector version this checkout keeps."""
    root = Path(files("tvbo")).parent
    for candidate in ("docs/_static/tvbo_python_square.svg", "docs/_static/tvbo_logo.png", "imgs/tvbo_logo.png"):
        if (root / candidate).exists():
            return root / candidate
    raise FileNotFoundError("no TVB-O logo artwork found — pass source=<path to the logo svg or png>")


def _rasterise_svg(svg: Path, *, width: int = 1600) -> Path:
    """Render *svg* to a temporary PNG with whatever rasteriser is installed."""
    import subprocess
    import tempfile

    png = Path(tempfile.mkdtemp()) / "logo.png"
    for cmd in (
        ["rsvg-convert", "-w", str(width), str(svg), "-o", str(png)],
        ["inkscape", str(svg), "--export-type=png", f"--export-width={width}", f"--export-filename={png}"],
    ):
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            return png
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    raise RuntimeError("no SVG rasteriser found — install librsvg (rsvg-convert) or inkscape")


def _write_logo_asset(logo: Logo, path: Path, **provenance) -> Path:
    """Write the logo as an alpha block plus a palette-indexed colour block."""
    palette: list[tuple[int, int, int]] = [(0, 0, 0)]
    n = len(LEVELS) - 1
    alpha_rows, colour_rows = [], []
    for y in range(logo.height):
        alpha, colour = [], []
        for x in range(logo.width):
            level = logo.alpha[y][x]
            if level <= 0.01:
                alpha.append(EMPTY)
                colour.append(EMPTY)
                continue
            rgb = logo.rgb[y][x]
            if rgb not in palette:
                palette.append(rgb)
            alpha.append(LEVELS[max(0, min(n, int(round(level * n))))])
            colour.append(BASE36[palette.index(rgb)])
        alpha_rows.append("".join(alpha))
        colour_rows.append("".join(colour))

    meta = " ".join(f"{k}={v}" for k, v in provenance.items())
    text = (
        "# tvbo ascii logo — the TVB-O mark as a pixel grid, two rows per character cell.\n"
        f"# {meta} width={logo.width} height={logo.height}\n"
        f"# '{EMPTY}' = transparent.\n"
        "# Regenerate with: tvbo brain --save-logo <path>\n"
        "# palette: " + " ".join(f"{r:02x}{g:02x}{b:02x}" for r, g, b in palette) + "\n"
        "# channel: alpha — coverage, 0 transparent .. 1 solid.\n" + "\n".join(alpha_rows) + "\n"
        "# channel: colour — index into the palette above (base 36).\n" + "\n".join(colour_rows) + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _curvature(hemi: str, density: str):
    """Per-vertex curvature for the pial mesh, for the gyral colouring."""
    import nibabel as nib
    import numpy as np
    import templateflow.api as tf

    sides = {"lh": ["L"], "rh": ["R"], "both": ["L", "R"]}[hemi]
    parts = []
    for side in sides:
        path = tf.get(template="fsaverage", hemi=side, density=density, suffix="curv", extension=".shape.gii")
        parts.append(np.asarray(nib.load(str(path)).agg_data(), dtype=float))
    return np.concatenate(parts)


def _write_asset(cortex: Cortex, path: Path, **provenance) -> Path:
    """Write both channels as the quantised text asset the CLI reads."""
    n = len(LEVELS) - 1

    def block(rows):
        return "\n".join(
            "".join(EMPTY if v is None else LEVELS[max(0, min(n, int(round(v * n))))] for v in row) for row in rows
        )

    meta = " ".join(f"{k}={v}" for k, v in provenance.items())
    text = (
        "# tvbo ascii cortex — per-cell channels of a bsplot.render_surf_ascii surface.\n"
        f"# {meta} width={len(cortex.light[0])} height={len(cortex.light)}\n"
        f"# '{EMPTY}' = off-surface; else the value 0..1 quantised over '{LEVELS[0]}'..'{LEVELS[-1]}'.\n"
        "# Regenerate with: tvbo brain --render --save-asset <path>\n"
        f"# ink: {cortex.ink_order.strip()}\n"
        "# channel: light — shading intensity, 0 shadow .. 1 lit (picks the glyph).\n"
        f"{block(cortex.light)}\n"
        "# channel: curv — binarised curvature, 0 sulcus .. 1 gyrus (tints it).\n"
        f"{block(cortex.curv)}\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
