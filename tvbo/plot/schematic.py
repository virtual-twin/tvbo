"""Population-schematic diagrams for neural-mass / mean-field / spiking models.

Renders the excitatory/inhibitory **population circuit** of a model: population nodes plus
**typed, signed** connections — synapse type (NMDA / AMPA / GABA / …) sets the line colour, biophysical sign sets the terminal (excitatory ``▶``, inhibitory ``●``) — within a population, between populations, as recurrent self-loops, and across ``n_areas`` coupled areas. It is the standing "what is this model" diagram every recipe wants (Deco 2014 Fig. 1a/2a, Jansen-Rit, …).

**Rendering backend = graphviz layout + matplotlib draw.** graphviz (the ``dot`` engine) solves node placement and edge-spline routing — its strength — and matplotlib draws the result with full styling control: crisp custom arrowheads, endpoints snapped to node edges, small compact self-loops, neuron-dot population glyphs, and publication typography. This beats either alone (graphviz styling is rigid; hand-placed matplotlib arrows don't route cleanly).

Two entry points:

* **Declarative** — build ``Population`` / ``Connection`` objects → ``PopulationSchematic``.
* **Model-derived** — ``PopulationSchematic.from_dynamics(dynamics)`` reads a tvbo ``Dynamics``: populations are its state variables (``S_E`` → ``E``); connections are recovered by expanding the derived variables into each state variable's dfun and classifying every cross-population term by the **sign** of its coefficient and the **synapse** named in the multiplying parameter.

Flexible layout/style, all via ``plot(...)`` keywords:

* ``layout``: ``"stacked"`` (E-row over I-row, the DMF look) · ``"mirror"`` (``[I E]…[E I]``, the paired-area spiking look) · ``"row"`` (single rank) · ``"hub"`` (single rank with the population that has the most links in the middle and the others either side, Jansen-Rit's pyramidal cells between its interneurons).
* ``glyph``: ``"circle"`` · ``"neurons"`` (dotted population = spiking) · a callable.
* ``self_loop``, ``coupling_blob``, ``ellipsis``, ``legend``/``legend_labels``, ``synapse_colors``,
  ``node_size``, ``ranksep``/``nodesep`` — all tunable.

A connection whose ``scope`` is ``"input"`` or ``"output"`` reaches past the circuit: an arrow from outside into its ``target`` population, such as Jansen-Rit's extrinsic input ``p``, or out of its ``source`` population, such as the signal a model records, labelled at its outer end and pointing away from the circuit. They are drawn for one area only. Colours follow the active palette (`tvbo.plot.palette`): rings, labels and most links in its ink, AMPA links in a grey between ink and background (`SYNAPSE_TONES`), inhibitory populations filled in its muted colour. Strokes are fractions of a node's radius on the page (`STROKES`) and arrowheads fractions of its radius in the drawing, so a circuit looks the same at any size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SYNAPSE_TONES = {
    "NMDA": 1.0,
    "GABA": 1.0,
    "AMPA": 0.45,
    "GLUT": 1.0,
    None: 1.0,
}  # synapse type → the share of the palette's ink its links take over the background (Deco 2014 convention: NMDA and GABA black, AMPA grey)
STROKES = {
    "edge": 0.064,
    "ring": 0.076,
    "dot": 0.04,
}  # stroke widths as fractions of a node's radius on the page: links and self-loops, a node's ring, the neuron dots of the "neurons" glyph
REACH = 1.1  # how far an input or output arrow reaches beyond its population, in node radii
ON_ARROW = 0.5  # the most a label on an arrow measures, in node radii


def _synapse_colors(overrides=None) -> dict:
    """Synapse type → link colour: the active palette's ink laid over its background by `SYNAPSE_TONES`, then *overrides*. A transparent background counts as white."""
    from matplotlib.colors import to_rgba

    from tvbo.plot import palette
    from tvbo.plot.lifecycle import _mix

    ground = palette.background() if to_rgba(palette.background())[3] else "white"
    return {synapse: _mix(ground, palette.ink(), tone) for synapse, tone in SYNAPSE_TONES.items()} | (overrides or {})


@dataclass
class Population:
    """One neural population (a node). ``sign`` = ``"excitatory"`` (open node) / ``"inhibitory"`` (filled). ``label`` is the glyph inside the node (defaults to ``name``). ``color`` fills the node, as a palette role, a hue or any colour the backend reads; unset, the sign decides the fill."""

    name: str
    sign: str = "excitatory"
    label: str | None = None
    color: str | None = None

    def __post_init__(self):
        if self.label is None:
            self.label = self.name


@dataclass
class Connection:
    """Directed connection ``source → target``.

    ``synapse`` (NMDA/AMPA/GABA) sets colour; ``sign`` (``excitatory`` ▶ / ``inhibitory`` ●) sets the terminal; ``scope`` is ``"local"`` (within an area), ``"long_range"`` (between adjacent areas), ``"input"`` (into ``target`` from outside the circuit, ``source`` naming the input) or ``"output"`` (out of ``source``, ``target`` naming the signal); ``label`` is the text at an input's or output's outer end (defaults to that name), and on a connection between populations the text set on the middle of its arrow (none by default). ``recurrent`` (self-loop) is inferred from ``source == target`` when omitted.
    """

    source: str
    target: str
    synapse: str | None = None
    sign: str = "excitatory"
    scope: str = "local"
    label: str | None = None
    recurrent: bool | None = None

    def __post_init__(self):
        if self.recurrent is None:
            self.recurrent = self.source == self.target


# Model-derived connection recovery (from a tvbo Dynamics)
def _synapse_from_symbol(name: str) -> str | None:
    up = name.upper()
    for tag in ("NMDA", "AMPA", "GABA", "GLUT"):
        if tag in up:
            return tag
    return None


def _population_of(state_var: str) -> str:
    return state_var.rsplit("_", 1)[-1] if "_" in state_var else state_var


def _pop_sign(pop: str) -> str:
    return "inhibitory" if pop.upper().startswith("I") else "excitatory"


def _coeff_sign(coeff) -> int:
    val = coeff.subs({s: 1 for s in coeff.free_symbols})
    try:
        return 1 if float(val) >= 0 else -1
    except TypeError:
        import sympy as sp

        return 1 if sp.sign(coeff) != -1 else -1


def _edge_synapse(coeff, synapse_map, default_sign):
    names = sorted(str(s) for s in coeff.free_symbols)
    if synapse_map:
        for n in names:
            if n in synapse_map:
                return synapse_map[n]
    for n in names:
        syn = _synapse_from_symbol(n)
        if syn:
            return syn
    return "GABA" if default_sign == "inhibitory" else None


def _derive_from_dynamics(dynamics, coupling_symbols, long_range_synapse, synapse_map):
    """Recover (populations, connections) from a ``Dynamics`` by reading the **input-current** derived variables (affine in state vars + coupling), which capture the connections that the nonlinear transfer function ``r = H(I)`` hides from a plain state-variable coefficient."""
    import sympy as sp

    from tvbo.parse.expression import array_syntax
    from tvbo.parse.text import sympify

    svs = list(dynamics.state_variables.keys())
    derived = dict(getattr(dynamics, "derived_variables", {}) or {})
    coupling_symbols = list(coupling_symbols)
    syms = {n: sp.Symbol(n) for n in set(svs) | set(derived) | set(dynamics.parameters) | set(coupling_symbols)}

    def _rhs(obj):
        eq = getattr(obj, "equation", obj)
        return sympify(array_syntax(str(getattr(eq, "rhs", getattr(obj, "rhs", obj)))), locals=syms)

    dvals = {syms[n]: _rhs(d) for n, d in derived.items()}
    for _ in range(len(derived) + 1):
        dvals = {k: v.subs(dvals) for k, v in dvals.items()}

    drivers = [syms[s] for s in svs] + [syms[c] for c in coupling_symbols]

    def _affine_score(expr):
        deg = 0
        for v in drivers:
            first = sp.diff(expr, v)
            if first == 0:
                continue
            deg += 1
            if first.free_symbols & set(drivers):
                return (False, 0)
        return (deg > 0, deg)

    inputs: dict[str, tuple] = {}
    for n in derived:
        ok, deg = _affine_score(dvals[syms[n]])
        if ok:
            pop = _population_of(n)
            if pop not in inputs or deg > inputs[pop][1]:
                inputs[pop] = (dvals[syms[n]], deg)

    populations: dict[str, Population] = {}
    connections: list[Connection] = []

    def _add_pop(pop):
        populations.setdefault(pop, Population(pop, sign=_pop_sign(pop), label=pop))

    for tgt, (expr, _deg) in inputs.items():
        _add_pop(tgt)
        for src_sv in svs:
            coeff = sp.simplify(sp.diff(expr, syms[src_sv]))
            if coeff == 0:
                continue
            src = _population_of(src_sv)
            _add_pop(src)
            sign = "excitatory" if _coeff_sign(coeff) >= 0 else "inhibitory"
            connections.append(
                Connection(
                    src, tgt, sign=sign, scope="local", synapse=_edge_synapse(coeff, synapse_map, sign), recurrent=src == tgt
                )
            )
        for cs in coupling_symbols:
            coeff = sp.simplify(sp.diff(expr, syms[cs]))
            if coeff == 0:
                continue
            sign = "excitatory" if _coeff_sign(coeff) >= 0 else "inhibitory"
            syn = long_range_synapse or _edge_synapse(coeff, synapse_map, sign)
            connections.append(
                Connection(_population_of(svs[0]), tgt, sign=sign, scope="long_range", synapse=syn, recurrent=False)
            )
    return list(populations.values()), connections


# matplotlib drawing primitives (styling)
def _snap(p, center, r):
    v = np.asarray(p, float) - np.asarray(center[:2], float)
    L = np.hypot(*v) or 1.0
    return tuple(np.asarray(center[:2], float) + v / L * r)


def _head(ax, tip, direction, color, kind, hlen, hw):
    d = np.asarray(direction, float)
    d /= np.hypot(*d) or 1.0
    n = np.array([-d[1], d[0]])
    from matplotlib.patches import Circle, Polygon

    if kind == "dot":
        ax.add_patch(Circle(np.asarray(tip) - d * hw * 0.62, hw * 0.72, fc=color, linewidth=0, zorder=7))
    else:
        b = np.asarray(tip) - d * hlen
        ax.add_patch(Polygon([tip, b + n * hw * 0.5, b - n * hw * 0.5], closed=True, fc=color, linewidth=0, zorder=7))


def _middle(pts) -> np.ndarray:
    """The point halfway along a chain of cubic Bezier segments, counted in segments."""
    half, odd = divmod((len(pts) - 1) // 3, 2)
    if not odd:
        return np.asarray(pts[3 * half], float)
    start, pull, push, stop = np.asarray(pts[3 * half : 3 * half + 4], float)
    return (start + 3 * pull + 3 * push + stop) / 8


def _bspline(ax, pts, color, lw, dashed):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    verts = [pts[0]]
    codes = [Path.MOVETO]
    for i in range(1, len(pts) - 2, 3):
        verts += [pts[i], pts[i + 1], pts[i + 2]]
        codes += [Path.CURVE4] * 3
    ls = (0, (6, 4)) if dashed else "solid"
    ax.add_patch(PathPatch(Path(verts, codes), fill=False, edgecolor=color, lw=lw, linestyle=ls, zorder=3, capstyle="round"))


def _self_loop(ax, x, y, r, up, color, kind, height, width, lw):
    """Small compact self-loop tangent to the node edge (little rope). ``height``/``width`` are the loop's extent beyond the edge in node-radius units."""
    s = 1 if up else -1
    a = np.deg2rad(26)
    p0 = (x - r * np.sin(a), y + s * r * np.cos(a))
    p3 = (x + r * np.sin(a), y + s * r * np.cos(a))
    apex = y + s * r * (1 + height)
    spread = width * r
    _bspline(ax, [p0, (x - spread, apex), (x + spread, apex), p3], color, lw, False)
    _head(ax, p3, (p3[0] - (x + spread), p3[1] - apex), color, kind, 0.4 * r, 0.26 * r)


def _disc(ax, x, y, r, sign, ring, color=None):
    """The ringed circle of a population, filled in `color` or, without one, where it is inhibitory."""
    from matplotlib.patches import Circle

    from tvbo.plot import palette

    fill = palette.as_color(color) if color else palette.background() if sign == "excitatory" else palette.muted()
    ax.add_patch(Circle((x, y), r, fc=fill, ec=palette.ink(), lw=ring, zorder=5))


def _neuron_glyph(ax, x, y, r, sign, label, ring, dot, color=None):
    """A population circle filled with small open 'neuron' dots (spiking-network glyph)."""
    from matplotlib.patches import Circle

    from tvbo.plot import palette

    _disc(ax, x, y, r, sign, ring, color)
    pts = [(0, 0)]
    for rr, k, ph in ((0.5, 6, 0.0), (0.82, 9, 0.35)):
        for j in range(k):
            aa = ph + 2 * np.pi * j / k
            pts.append((rr * np.cos(aa), rr * np.sin(aa)))
    for px, py in pts:
        ax.add_patch(Circle((x + px * r * 0.72, y + py * r * 0.72), r * 0.09, fc="none", ec=palette.ink(), lw=dot, zorder=6))


def _plain_node(ax, x, y, r, sign, label, fontsize, ring, color=None):
    from tvbo.plot import palette

    _disc(ax, x, y, r, sign, ring, color)
    return ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=palette.ink(), zorder=6)


def _line_width(line, **font) -> float:
    """Width of one line of text per point of font size; 0 where it draws nothing, for which matplotlib has no outline."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import text_to_path

    vertices, _ = text_to_path.get_text_path(FontProperties(**font), line, ismath="$" in line)
    return np.ptp(np.asarray(vertices)[:, 0]) / text_to_path.FONT_SCALE if len(vertices) else 0.0


def _fitted(label, fontsize, radius):
    """The font size, at most ``fontsize``, at which ``label`` set bold is at most 1.5 node radii ``radius`` (points) wide and tall, so it stays inside its node."""
    width = _line_width(label, weight="bold")
    return min(fontsize, 1.5 * radius, 1.5 * radius / width if width else np.inf)


def _label_place(outer, d, r, fanned):
    """Where the label of an input or output arrow stands, given the arrow's outer end, its outward unit direction `d`, the node radius `r` and whether other arrows are `fanned` out with it. It stands beyond the outer end, aligned away from the arrow; beside a lone vertical arrow it stands on the right instead and runs from the outer end back, so it adds nothing to the circuit's height. Returns the point and the horizontal and vertical alignment."""
    if abs(d[0]) < 1e-6 and not fanned:
        return outer + np.array([0.25 * r, 0.0]), "left", "bottom" if d[1] < 0 else "top"
    return (
        outer + d * 0.25 * r,
        "center" if abs(d[0]) < 1e-6 else "left" if d[0] > 0 else "right",
        "bottom" if d[1] > 0.35 else "top" if d[1] < -0.35 else "center",
    )


def _text_width(text) -> float:
    """Width of `text` per point of font size, its longest line, a tenth wider than its outlines since a raster renderer rounds every letter."""
    return 1.1 * max(_line_width(line) for line in text.split("\n"))


class _Placement:
    """Fits a drawn circuit to the place its axes have, each time the axes are given one, so that a layout engine that resizes them later leaves nothing cut off or out of proportion.

    An axes locator: it keeps the place the axes' own locator or position gives, and sets the data limits to the content and its labels, padded to the axes' shape or the asked one by `fit`; the strokes in `artists` to their share of a node's radius `r0`; and the font sizes, at most `fontsize`: a population's label within its node (`_fitted`), an input's or output's at most as tall as its arrow is long, and at most two radii wide where it stands between two arrows. A label therefore shrinks with the circuit instead of crowding it out.
    """

    def __init__(self, ax, content, r0, fit, fontsize):
        self.before, self.low, self.high = ax.get_axes_locator(), np.min(content, axis=0), np.max(content, axis=0)
        self.r0, self.fit, self.fontsize = r0, fit, fontsize
        self.artists, self.markers, self.inner, self.outer, self.on_arrow = [], [], [], [], []

    def add_outer(self, text, at, ha, va):
        """Register the label of an input or output that stands at `at`."""
        self.outer.append((text, np.array(at), ha, va, _text_width(text.get_text()), text.get_text().count("\n") + 1))

    def _size(self, radius, ha, width, lines) -> float:
        """The font size of an outer label for a node radius in points."""
        between = 2 * radius / width if ha == "center" and width else np.inf
        return min(self.fontsize, REACH * radius / lines, between)

    def _limits(self, box):
        """The data limits that hold the content and its labels in a `box` of points, and the drawing units per point there. The labels' room grows with the units per point up to a multiple of the node radius, so the search from below settles."""
        unit = max((self.high - self.low) / box)
        for _ in range(100):
            corners = [self.low, self.high]
            for _, at, ha, va, width, lines in self.outer:
                extent = np.array([width, 1.2 * lines]) * self._size(self.r0 / unit, ha, width, lines) * unit
                corner = at - extent * [
                    {"left": 0.0, "center": 0.5, "right": 1.0}[ha],
                    {"bottom": 0.0, "center": 0.5, "top": 1.0}[va],
                ]
                corners += [corner, corner + extent]
            low, high = np.min(corners, axis=0), np.max(corners, axis=0)
            last, unit = unit, max((high - low) / box)
            if unit <= last * (1 + 1e-6):
                break
        return low, high, unit

    def __call__(self, ax, renderer):
        place = self.before(ax, renderer) if self.before else ax.get_position(original=True)
        figure = ax.get_figure(root=False)
        box = np.array([place.width * figure.bbox.width, place.height * figure.bbox.height]) * 72 / figure.dpi
        if min(box) <= 0:
            return place
        shape = self.fit if isinstance(self.fit, (int, float)) and not isinstance(self.fit, bool) else None
        if shape:
            box = np.array([min(box[0], box[1] * shape), min(box[1], box[0] / shape)])
        low, high, unit = self._limits(box)
        if shape or self.fit == "width":
            middle = (low + high) / 2
            low, high = middle - box * unit / 2, middle + box * unit / 2
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        radius = self.r0 / unit
        for artist, share in self.artists:
            artist.set_linewidth(share * radius)
        for marker in self.markers:
            marker.set_markersize(0.4 * radius)
        for text in self.inner:
            text.set_fontsize(_fitted(text.get_text(), self.fontsize, radius))
        for text, _, ha, _, width, lines in self.outer:
            text.set_fontsize(self._size(radius, ha, width, lines))
        for text in self.on_arrow:
            text.set_fontsize(min(self.fontsize, ON_ARROW * radius))
        return place


def _stretch_x(pos, splines, target):
    """Scale x about the centre so the circuit's width:height ≥ ``target`` (nodes keep radius ``r`` and stay round; only inter-node spacing + edge splines stretch). This makes a narrow stacked circuit span the same width as a wide mirror circuit, so panels align edge to edge."""
    if not target or not pos:
        return pos, splines
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    r0 = next(iter(pos.values()))[2]
    Sx, Sy = max(xs) - min(xs), max(ys) - min(ys)
    Wc, Hc = Sx + 5 * r0, Sy + 5 * r0
    if Sx <= 0 or Wc / Hc >= target:
        return pos, splines
    sx = 1 + (Hc * target - Wc) / Sx
    cx = (max(xs) + min(xs)) / 2
    pos = {n: (cx + (x - cx) * sx, y, r) for n, (x, y, r) in pos.items()}
    splines = [(t, h, [(cx + (px - cx) * sx, py) for px, py in pts]) for t, h, pts in splines]
    return pos, splines


# Schematic
class PopulationSchematic:
    """A renderable population circuit: populations + typed/signed connections over N areas."""

    def __init__(self, populations, connections, n_areas: int = 1):
        self.populations = list(populations)
        self.connections = list(connections)
        self.n_areas = int(n_areas)
        self._pop = {p.name: p for p in self.populations}

    @classmethod
    def from_dynamics(
        cls,
        dynamics,
        n_areas: int = 1,
        long_range_synapse: str | None = "AMPA",
        synapse_map: dict | None = None,
        coupling_symbols=("c_glob", "coupling", "gx", "local_coupling"),
    ):
        """Derive the schematic from a :class:`Dynamics`, reading populations off its state variables and connections off its equations.

        *coupling_symbols* names the symbols that mark a long-range input, which becomes a connection carrying *long_range_synapse*; *synapse_map* overrides the synapse inferred for a given connection.
        """
        pops, conns = _derive_from_dynamics(dynamics, coupling_symbols, long_range_synapse, synapse_map)
        return cls(pops, conns, n_areas=n_areas)

    # -- graph structure --------------------------------------------------
    def _ranks(self, layout):
        N = self.n_areas
        exc = [p.name for p in self.populations if p.sign == "excitatory"]
        inh = [p.name for p in self.populations if p.sign == "inhibitory"]
        if layout == "mirror":
            row = [f"{p}0" for p in inh] + [f"{p}0" for p in exc]
            for a in range(1, N):
                row += [f"{p}{a}" for p in exc] + [f"{p}{a}" for p in inh]
            return [row]
        if layout == "row":
            return [[f"{p.name}{a}" for a in range(N) for p in self.populations]]
        if layout == "hub":
            degree = {
                p.name: sum(
                    c.scope == "local" and not c.recurrent and p.name in (c.source, c.target) for c in self.connections
                )
                for p in self.populations
            }
            hub = max(degree, key=degree.get)
            others = [p.name for p in self.populations if p.name != hub]
            order = others[: len(others) // 2] + [hub] + others[len(others) // 2 :]
            return [[f"{name}{a}" for a in range(N) for name in order]]
        return [[f"{p}{a}" for a in range(N) for p in grp] for grp in (exc, inh) if grp]

    def _nodes_edges(self, layout, hide=None):
        hide = hide or (lambda c: False)
        N = self.n_areas
        nodes = [f"{p.name}{a}" for a in range(N) for p in self.populations]
        edges, meta, loops = [], {}, {}
        for a in range(N):
            for c in self.connections:
                if c.scope != "local" or hide(c):
                    continue
                t, h = f"{c.source}{a}", f"{c.target}{a}"
                if c.recurrent:
                    loops[t] = (c.synapse, c.sign)
                else:
                    edges.append((t, h))
                    meta[(t, h)] = (c.synapse, c.sign, False, c.label)
        for a in range(N - 1):
            for c in self.connections:
                if c.scope != "long_range" or hide(c):
                    continue
                dashed = c.target != c.source  # E→I long-range (FFI) drawn dashed
                for lo, hi in ((a, a + 1), (a + 1, a)):
                    t, h = f"{c.source}{lo}", f"{c.target}{hi}"
                    edges.append((t, h))
                    meta[(t, h)] = (c.synapse, c.sign, dashed, c.label)
        return nodes, edges, meta, loops, self._ranks(layout)

    def _layout(self, layout, node_size, ranksep, nodesep, hide=None, ellipsis=False):
        """Run graphviz (dot); return {node:(x,y,r)}, [(t,h,spline_pts)], meta, loops.

        When ``ellipsis``, adds a left/right ``…`` placeholder to every rank as its OWN column (aligned across ranks), so the ellipsis reserves layout space instead of being painted over the edges, and the real areas pack toward the centre.
        """
        import json

        from graphviz import Digraph

        nodes, edges, meta, loops, ranks = self._nodes_edges(layout, hide)
        dots = []
        if ellipsis:
            ranks = [[f"dotL{ri}"] + list(row) + [f"dotR{ri}"] for ri, row in enumerate(ranks)]
            dots = [f"dotL{ri}" for ri in range(len(ranks))] + [f"dotR{ri}" for ri in range(len(ranks))]
        rank_of = {n: i for i, row in enumerate(ranks) for n in row}
        g = Digraph(engine="dot")
        g.attr(rankdir="TB", ranksep=str(ranksep), nodesep=str(nodesep), splines="spline")
        g.attr("node", shape="circle", fixedsize="true", width=str(node_size))
        for n in nodes:
            g.node(n)
        for n in dots:  # narrow ellipsis columns so the real circuit zooms in
            g.node(n, shape="none", label="", width=str(node_size * 0.45), height="0.1")
        for row in ranks:
            with g.subgraph() as s:
                s.attr(rank="same")
                for n in row:
                    s.node(n)
                # heavy invisible chain fixes the left→right order inside the rank
                for a, b in zip(row, row[1:], strict=False):
                    s.edge(a, b, style="invis", weight="50")
        for ri in range(len(ranks) - 1):  # the ranks stand top to bottom in the order they are listed, and the … columns align
            g.edge(ranks[ri][0], ranks[ri + 1][0], style="invis", weight="0")
            if ellipsis:
                g.edge(f"dotR{ri}", f"dotR{ri + 1}", style="invis")
        # Only edges running down the listed ranks may set them: an edge within a rank (all edges in a single-row `mirror` layout, or E→E long-range in `stacked`) would fight the rank=same and scramble the node order, and one running up would reverse the ranks of a circuit whose links go both ways.
        for t, h in edges:
            downward = rank_of.get(t) is not None and rank_of.get(h) is not None and rank_of[t] < rank_of[h]
            g.edge(t, h, constraint="true" if downward else "false")
        data = json.loads(g.pipe(format="json").decode())
        objs = data["objects"]
        pos = {
            o["name"]: (
                float(o["pos"].split(",")[0]),
                float(o["pos"].split(",")[1]),
                float(o.get("width", node_size)) * 72 / 2,
            )
            for o in objs
            if "pos" in o
        }
        splines = []
        for e in data.get("edges", []):
            if e.get("style") == "invis":
                continue
            t, h = objs[e["tail"]]["name"], objs[e["head"]]["name"]
            pts = next(
                (
                    [tuple(p) for p in op["points"]]
                    for op in e.get("_draw_", [])
                    if op.get("op") in ("b", "B") and op.get("points")
                ),
                None,
            )
            if pts:
                splines.append((t, h, pts))
        return pos, splines, meta, loops

    def _loop_up(self, node, layout) -> bool:
        """Whether a population's self-loop stands above it: always, but below an inhibitory one in the stacked layout."""
        return layout != "stacked" or self._pop[node[:-1]].sign == "excitatory"

    def _ends(self, real, connections, looped=None):
        """Where the input and output arrows among `connections` run, given the drawn populations *real* (``{node: (x, y, r)}``) and the side of each self-loop, *looped* (``{node: above}``).

        An arrow runs from the population's edge to `REACH` radii beyond it, away from the circuit's centre. A population between two others of its row, or at the centre itself, has its arrows above or below: away from the other rows, or, in a single row, inputs above and outputs below. An arrow that would cross the population's self-loop goes to the other side in a single row, and elsewhere leans 45 degrees to the right. Arrows that share a direction are fanned out, those beside a self-loop away from it. Returns ``(connection, edge point, outer point, outward unit direction, whether fanned with others)``.
        """
        looped = looped or {}
        centre = np.mean([(x, y) for x, y, _ in real.values()], axis=0)
        single = np.ptp([y for _, y, _ in real.values()]) < 0.1 * min(r for *_, r in real.values())
        placed = []
        for c in connections:
            if c.scope not in ("input", "output"):
                continue
            node = f"{c.target if c.scope == 'input' else c.source}0"
            x, y, r = real[node]
            row = [other for other, level, _ in real.values() if abs(level - y) < 0.1 * r]
            away = np.array([x, y]) - centre
            if min(row) < x < max(row) or np.hypot(*away) < 0.1 * r:
                above = away[1] > 0 if abs(away[1]) > 0.1 * r else c.scope == "input"
                away = np.array([0.0, 1.0 if above else -1.0])
            away = away / np.hypot(*away)
            if node in looped and abs(away[0]) < 0.35 and (away[1] > 0) == looped[node]:
                away = -away if single else np.array([1.0, np.sign(away[1])]) / np.sqrt(2)
            placed.append((c, node, away))
        found = []
        for c, node, away in placed:
            share = [other for other, at, way in placed if at == node and way @ away > 0.99]
            leaning = node in looped and abs(abs(away[0]) - abs(away[1])) < 1e-6
            turn = -np.sign(away[1]) * share.index(c) * 0.5 if leaning else (share.index(c) - (len(share) - 1) / 2) * 0.5
            x, y, r = real[node]
            d = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ away
            found.append((c, np.array([x, y]) + d * r, np.array([x, y]) + d * r * (1 + REACH), d, len(share) > 1))
        return found

    # -- render -----------------------------------------------------------
    def plot(
        self,
        ax=None,
        layout="stacked",
        glyph="circle",
        node_size=0.7,
        self_loop=(0.62, 0.55),
        coupling_blob=False,
        ellipsis=None,
        legend=True,
        legend_labels=None,
        legend_loc="below",
        synapse_colors=None,
        fontsize=None,
        ranksep=1.15,
        nodesep=1.0,
        hide=None,
        long_range_targets=None,
        fill_width=2.6,
        fit="tight",
        figsize=(7.8, 4.0),
    ):
        """Render the schematic onto ``ax`` (created if ``None``). Returns the axis.

        ``layout`` ∈ {stacked, mirror, row, hub}; ``glyph`` ∈ {circle, neurons} or a ``callable(ax, x, y, r, sign, label)``; ``self_loop`` = ``(height, width)`` or ``None``;
        ``coupling_blob`` shades a blob between the inner excitatory nodes (mirror layout);
        ``ellipsis`` draws ``…`` on both ends (defaults to True for stacked with N>1);
        ``legend_labels`` overrides the synapse legend text (e.g. ``{"AMPA": "AMPA, NMDA"}``).

        Hiding connections (declare in the figure caption when you do):
        ``hide`` — a predicate ``callable(Connection) -> bool`` to drop any connection; and ``long_range_targets`` — a convenience restricting long-range projections to those target populations (e.g. ``["E"]`` = E→E only, no FFI, for the spiking Fig 1a view).

        Width control (two independent knobs):
        ``fill_width`` (float, default 2.6) stretches the circuit horizontally to at least this width:height aspect (how wide the circuit spreads; ``None``/0 disables); and ``fit`` controls how the axes box maps to that circuit — ``"tight"`` shrinks the box to the circuit (minimal whitespace, panels may differ in width) · ``"width"`` keeps the box's given width and pads the data limits (panels in a mosaic column stay the SAME width) · a ``float`` forces that exact width:height box aspect. Circles stay round in all.
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse

        from tvbo.plot import palette

        if fontsize is None:  # inherit the figure's metadata font_size
            fontsize = plt.rcParams["font.size"]
        colors = _synapse_colors(synapse_colors)
        ink = palette.ink()
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        user_hide = hide or (lambda c: False)
        if self.n_areas > 1 and any(c.scope in ("input", "output") and not user_hide(c) for c in self.connections):
            raise ValueError(
                "inputs and outputs are drawn for one area only, since across areas they would run into the long-range links; plot n_areas=1 or hide them"
            )

        def _hide(c):
            return bool(user_hide(c)) or (
                long_range_targets is not None and c.scope == "long_range" and c.target not in long_range_targets
            )

        if ellipsis is None:
            ellipsis = layout == "stacked" and self.n_areas > 1
        pos, splines, meta, loops = self._layout(layout, node_size, ranksep, nodesep, _hide, ellipsis)
        pos, splines = _stretch_x(pos, splines, fill_width)
        real = {n: v for n, v in pos.items() if not n.startswith("dot")}
        r0 = next(iter(real.values()))[2]
        ends = self._ends(
            real,
            [c for c in self.connections if not _hide(c)],
            {n: self._loop_up(n, layout) for n in loops} if self_loop else {},
        )
        lift = (
            2.0 * r0 if (self_loop and loops) or callable(glyph) else 1.1 * r0
        )  # room for self-loops or what a custom glyph adds, or for the rings' strokes
        content = (
            [(x + i * 1.1 * r0, y + i * lift) for x, y, _ in pos.values() for i in (-1, 1)]
            + [q for _, _, pts in splines for q in pts]
            + [outer for _, _, outer, *_ in ends]
        )
        placement = _Placement(ax, content, r0, fit, fontsize)
        # "tight" shrinks the box to its content; "width" keeps the box and pads the data limits.
        ax.set_aspect("equal", adjustable="datalim" if fit == "width" else "box")
        ax.axis("off")
        before, foreign = {*ax.lines, *ax.patches}, set()
        stroke = STROKES  # shares of a node's radius, which the placement turns into points
        head = (0.4 * r0, 0.26 * r0)

        # edges (snapped to node edges) — behind nodes
        for t, h, pts in splines:
            syn, sign, dashed, label = meta[(t, h)]
            pts = list(pts)
            pts[0] = _snap(pts[0], pos[t], pos[t][2])
            pts[-1] = _snap(pts[-1], pos[h], pos[h][2])
            _bspline(ax, pts, colors.get(syn, ink), stroke["edge"], dashed)
            _head(
                ax,
                pts[-1],
                (pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]),
                colors.get(syn, ink),
                "dot" if sign == "inhibitory" else "tri",
                *head,
            )
            if label:
                ground = {"boxstyle": "round,pad=0.15", "facecolor": palette.background(), "edgecolor": "none"}
                placement.on_arrow.append(
                    ax.text(
                        *_middle(pts), label, ha="center", va="center", fontsize=fontsize, color=ink, zorder=4, bbox=ground
                    )
                )
        # self-loops (excitatory up, inhibitory down in stacked; all up otherwise)
        if self_loop:
            hgt, wid = self_loop
            for n, (syn, sign) in loops.items():
                x, y, r = pos[n]
                up = self._loop_up(n, layout)
                _self_loop(
                    ax, x, y, r, up, colors.get(syn, ink), "dot" if sign == "inhibitory" else "tri", hgt, wid, stroke["edge"]
                )
        # coupling blob between inner excitatory nodes (paired/mirror areas)
        if coupling_blob and self.n_areas >= 2:
            exc = [p.name for p in self.populations if p.sign == "excitatory"]
            if exc:
                a0, a1 = pos[f"{exc[0]}0"], pos[f"{exc[0]}1"]
                ax.add_patch(
                    Ellipse(
                        ((a0[0] + a1[0]) / 2, (a0[1] + a1[1]) / 2),
                        abs(a1[0] - a0[0]) * 1.15,
                        a0[2] * 2.3,
                        fc="#cfe0f2",
                        ec="none",
                        alpha=0.7,
                        zorder=0,
                    )
                )
        # population nodes (skip the … placeholder columns)
        for n, (x, y, r) in real.items():
            p = self._pop[n[:-1]]
            if callable(glyph):
                own = {*ax.lines, *ax.patches}
                glyph(ax, x, y, r, p.sign, p.label)
                foreign |= {*ax.lines, *ax.patches} - own
            elif glyph == "neurons":
                _neuron_glyph(ax, x, y, r, p.sign, p.label, stroke["ring"], stroke["dot"], p.color)
            else:
                placement.inner.append(_plain_node(ax, x, y, r, p.sign, p.label, fontsize, stroke["ring"], p.color))
        # inputs into and outputs out of the circuit, each labelled at its outer end
        for c, edge, outer, d, fanned in ends:
            at, ha, va = _label_place(outer, d, r0, fanned)
            name = c.label or (c.source if c.scope == "input" else c.target)
            colour = colors.get(c.synapse, ink) if c.scope == "input" else ink
            tail, tip = (outer, edge) if c.scope == "input" else (edge, outer)
            ax.plot(
                [tail[0], tip[0]], [tail[1], tip[1]], color=colour, linewidth=stroke["edge"], solid_capstyle="round", zorder=3
            )
            _head(ax, tip, tip - tail, colour, "dot" if c.sign == "inhibitory" else "tri", *head)
            placement.add_outer(ax.text(*at, name, ha=ha, va=va, fontsize=fontsize, color=ink, zorder=6), at, ha, va)
        # ellipsis: draw … at the centre of its reserved left/right columns
        cy = np.mean([y for _, y, _ in real.values()])
        for side in ("dotL", "dotR"):
            col = [v[0] for n, v in pos.items() if n.startswith(side)]
            if col:  # compact "…", scales with the base font
                ax.text(np.mean(col), cy, "…", fontsize=fontsize * 1.3, ha="center", va="center")

        if legend:
            placement.markers = self._legend(ax, colors, legend_labels, fontsize, legend_loc)
        own = [*({*ax.lines, *ax.patches} - before - foreign)]
        placement.artists = [(artist, artist.get_linewidth()) for artist in own] + [
            (line, STROKES["edge"]) for line in placement.markers
        ]
        ax.set_axes_locator(placement)
        ax.apply_aspect(placement(ax, None))
        return ax

    def _legend(self, ax, colors, legend_labels, fontsize, loc):
        """One entry per synapse type, its terminal the sign of that synapse's first connection. Returns the entries' lines, which the placement sizes as the drawing's links and arrowheads."""
        from matplotlib.lines import Line2D

        seen, items = set(), []
        for c in self.connections:
            if c.synapse and c.synapse not in seen:
                seen.add(c.synapse)
                lbl = (legend_labels or {}).get(c.synapse, c.synapse)
                kind = "o" if c.sign == "inhibitory" else ">"
                items.append((lbl, colors.get(c.synapse, colors[None]), kind, c.synapse))
        handles = [
            Line2D([0], [0], color=col, marker=mk, markerfacecolor=col, markeredgewidth=0, label=lbl)
            for (lbl, col, mk, _s) in items
        ]
        if handles:
            # "below": legend TOP just under the axis (grows down); "top": legend BOTTOM just above the axis (grows up — use when a panel sits directly below the schematic, so the legend does not overlap it). Layout engine reserves the space either way.
            anchor, mloc = ((0.5, 1.02), "lower center") if loc == "top" else ((0.5, -0.02), "upper center")
            leg = ax.legend(
                handles=handles,
                loc=mloc,
                ncol=len(handles),
                frameon=False,
                fontsize=fontsize - 2,
                handlelength=1.8,
                columnspacing=1.6,
                bbox_to_anchor=anchor,
            )
            leg.set_clip_on(False)
            return leg.get_lines()
        return []


def plot_population_schematic(dynamics=None, ax=None, n_areas=1, long_range_synapse="AMPA", synapse_map=None, **plot_kwargs):
    """Convenience: derive a schematic from ``dynamics`` and render it (see ``PopulationSchematic``)."""
    schem = PopulationSchematic.from_dynamics(
        dynamics, n_areas=n_areas, long_range_synapse=long_range_synapse, synapse_map=synapse_map
    )
    return schem.plot(ax=ax, **plot_kwargs)
