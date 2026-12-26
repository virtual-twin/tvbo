"""The names an edge layer goes by: which spellings mean the weight, a length or a delay."""

LENGTH_TARGETS = ("length", "lengths")


DELAY_TARGETS = ("delay", "delays")


FORMER_WEIGHT_NAMES = ("weights", "sc", "streamlinecount", "streamlinedensity")
"""Names a weight is often given that tvbo does not read as the weights (register WT1): a network that holds an edge of one of them and neither a ``weight`` edge nor a ``primary_weight`` is refused naming it, and so is a transform aimed at one no layer of the network has, since either would otherwise read as an unconnected network."""


def is_weight_name(name) -> bool:
    """Whether *name* is ``weight``, the edge a network's weights are read from unless its ``primary_weight`` names another (:meth:`Network._matrix_names`)."""
    return str(name).lower() == "weight"


def companion_name(store) -> str:
    """The file name of the companion *store* reads, for an error to name."""
    return getattr(getattr(store, "_path", None), "name", "its companion")


def array_key(name: str) -> str:
    """The companion dataset path an array is kept under: ``weight`` is ``edges/weight``, a path is itself."""
    return name if "/" in name else f"edges/{name}"


def is_length_name(name) -> bool:
    """Whether *name* spells the tract-length property."""
    low = str(name).lower()
    return low in LENGTH_TARGETS or low in LENGTH_MEASURES


def is_delay_name(name) -> bool:
    """Whether *name* spells the conduction-delay property."""
    return str(name).lower() in DELAY_TARGETS


def alias_group(name) -> tuple:
    """Every spelling of the edge property *name* names, canonical spellings first: the tract length has several, the delay has two, and every other name, ``weight`` among them, is its own.

    The ONE place spellings are grouped. `Network.matrix` resolves a matrix through it and `Network.transforms_for` selects transforms through it, so a lookup and its transform cannot disagree about whether two names mean the same property. Which edge a network's weights are is the network's own declaration (:meth:`Network._matrix_names`).
    Names are lowercase; callers match source keys case-insensitively.
    """
    if is_length_name(name):
        return LENGTH_TARGETS + tuple(sorted(LENGTH_MEASURES.difference(LENGTH_TARGETS)))
    if is_delay_name(name):
        return DELAY_TARGETS
    return (str(name).lower(),)


# BEP017 measure names of a tract length, for auto-classification
LENGTH_MEASURES = {
    "tractlength",
    "tractlengths",
    "length",
    "lengths",
    "tract_length",
    "tract_lengths",
}
