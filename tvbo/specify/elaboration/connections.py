"""How a network's connections are named, indexed and delayed, one reader for every tool."""

import numpy as np

from tvbo.specify.records import keyed_items, normalize_params


def network_couplings(network) -> dict:
    """*network*'s couplings, keyed by the role each fills.

    A coupling acts over a connectivity, so this slot is the only place one is declared and every backend reads it through here, in either spelling of the collection. A `GraphRunner` holds its one coupling itself.
    """
    held = getattr(network, "coupling", None)
    if hasattr(held, "post_expression"):
        held = [held]
    return {str(key): coupling for key, coupling in keyed_items(held, "coupling")}


def connections_delayed(network) -> bool:
    """Whether *network*'s connections carry their delays: under a delayed coupling, or where it declares no coupling."""
    couplings = network_couplings(network).values()
    return not couplings or any(coupling.delayed for coupling in couplings)


def coupling_parameters_path(network, coupling) -> str:
    """Where generated code reads *coupling*'s parameters in the experiment's parameter collection: ``coupling`` when *network* declares one coupling, ``coupling.<role>`` when it declares several, as `tvbo.specify.methods.experiment.opening.Opening` keys them."""
    couplings = network_couplings(network)
    if len(couplings) <= 1:
        return "coupling"
    role = next((key for key, value in couplings.items() if value is coupling), str(coupling.name))
    return f"coupling.{role}"


def edge_param(edge, name: str, default=None):
    """A named quantity off an ``Edge``: its ``parameters`` entry, else its own slot.

    ``weight``/``delay``/``distance`` are both first-class ``Edge`` slots and valid entries in the generic ``parameters`` collection, so a recipe may spell either. ``parameters`` wins when both are set. This is the single reader every backend goes through, so one recipe cannot mean different connectomes on different backends. Returns the value verbatim (no coercion), or *default*.
    """
    p = normalize_params(getattr(edge, "parameters", None)).get(name)
    if p is not None:
        val = getattr(p, "value", p)
        if val is not None:
            return val
    scalar = getattr(edge, name, None)
    if isinstance(scalar, bool) or scalar is None:
        return default
    return scalar if isinstance(scalar, (int, float)) else default


LENGTH_TARGETS = ("length", "lengths")
DELAY_TARGETS = ("delay", "delays")

UNDECLARED_NAMES = {
    "weight": ("weights", "sc", "sc_weight", "sc_weights", "streamlinecount", "streamlinedensity"),
    "length": ("sc_length", "sc_lengths", "streamlinelength", "streamline_length", "fiberlength", "fiber_length"),
}
"""Names the weights and the tract lengths are often given that tvbo does not read as them (register WT1): a network that holds an edge of one of them, and neither the layer itself nor a ``primary_weight`` or ``primary_length`` that names it, is refused naming the edge, and so is a transform aimed at one no layer of the network has, since either would otherwise read as an unconnected or an undelayed network."""

LENGTH_MEASURES = {"tractlength", "tractlengths", "length", "lengths", "tract_length", "tract_lengths"}
"""The names BEP017 and its readers give the measure of a tract length."""


def edge_index(target, edges) -> int | None:
    """The position in *edges* that an event's ``target_component`` *target* names, counted from 0, else ``None``.

    A target names an edge by its ``label`` or as ``edge_<n>``, the n-th listed edge counted from 1 in declaration order. The position is not checked against the list, so a caller tells a numbered edge that is not listed from a target that names no edge.
    """
    import re

    labels = {str(edge.label): k for k, edge in enumerate(edges) if getattr(edge, "label", None)}
    numbered = re.fullmatch(r"edge_(\d+)", str(target))
    return labels.get(str(target), int(numbered.group(1)) - 1 if numbered else None)


def labels_offered(unknown, carried, *, up_to: int = 20) -> str:
    """What a refusal of the labels *unknown* offers from the labels *carried*: all of them when there are at most *up_to*, else the nearest to each unknown one by spelling."""
    import difflib

    carried = [str(label) for label in carried]
    if len(carried) <= up_to:
        return ", ".join(carried)
    near = sorted({match for label in unknown for match in difflib.get_close_matches(str(label), carried, n=3)})
    return f"the nearest are {', '.join(near) or 'none'}"


def edge_label(ref):
    """Canonical ``Network.matrix()`` label for a network reference, else ``None``.

    The one resolver for every way a recipe can point at a connectome matrix, so a transform equation, an observation source and an exploration axis cannot mean different matrices by the same name. Accepts the fully-qualified form (``network.weight``, ``network.edges.length``), the explicit ``edges.<label>`` form (any label), and the bare ``weight``, ``length`` and ``lengths`` shortcuts. Returns ``None`` for anything that is not a connectome-matrix reference (state variables, ``network.observations.*``, ...), which callers route through their normal path.
    """
    if not isinstance(ref, str):
        return None
    r = ref[len("network.") :] if ref.startswith("network.") else ref
    if r.startswith("edges."):
        return r.split("edges.", 1)[1] or None
    return "weight" if r == "weight" else "length" if r in LENGTH_TARGETS else None


def transform_target(func):
    """The edge attribute a ``transforms:`` entry rewrites, or ``None``: its ``output``, else its ``name``.

    ``name`` identifies the entry, so two transforms of one attribute cannot both be named after it: the first is (``name: weight``), and each later one names the attribute as its ``output`` (``name: cohortScale``, ``output: weight``). They apply in the order declared. Reading the target through here says which of the two meanings a call site wants.
    """
    return getattr(func, "output", None) or getattr(func, "name", None)


def is_length_name(name) -> bool:
    """Whether *name* spells the tract-length property."""
    low = str(name).lower()
    return low in LENGTH_TARGETS or low in LENGTH_MEASURES


def is_delay_name(name) -> bool:
    """Whether *name* spells the conduction-delay property."""
    return str(name).lower() in DELAY_TARGETS


def alias_group(name) -> tuple:
    """Every spelling of the edge property *name* names, canonical spellings first: the tract length has several, the delay has two, and every other name, ``weight`` among them, is its own.

    The ONE place spellings are grouped. `Network.matrix` resolves a matrix through it and `Network.transforms_for` selects transforms through it, so a lookup and its transform cannot disagree about whether two names mean the same property. Which edge a network's weights or lengths are is the network's own declaration (:meth:`Network.layer_names`).
    Names are lowercase; callers match source keys case-insensitively.
    """
    if is_length_name(name):
        return LENGTH_TARGETS + tuple(sorted(LENGTH_MEASURES.difference(LENGTH_TARGETS)))
    if is_delay_name(name):
        return DELAY_TARGETS
    return (str(name).lower(),)


def has_tract(lengths) -> bool:
    """Whether *lengths* hold a tract: some length above zero. An array that is not NumPy's cannot be looked at here and counts as holding one."""
    return lengths is not None and not (isinstance(lengths, np.ndarray) and not np.any(lengths > 0))


class NoDelays(ValueError):
    """A network holds neither a delay nor a tract length to read delays from; a reader that integrates such a network without delays catches this and no other error."""
