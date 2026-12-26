"""Where a parameter a sweep or a fit names sits in tvboptim's configuration."""

from typing import Any

from tvbo.specify.elaboration.connections import edge_label
from tvbo.specify.elaboration.exploration import _INITIAL_CONDITIONS_SCOPE, _NETWORK_SCOPE
from tvbo.specify.elaboration.noise import NOISE_SCOPE

# `network.`-scoped exploration axes sweep a live leaf of the backend graph, so every cell sees its own value without a Network or graph rebuild. Each entry below names the graph leaf carrying an attribute; adding a sweepable edge attribute is one entry here plus a graph leaf that holds it.
_NETWORK_EDGE_GRAPH_LEAVES = {"weight": "weights", "length": "lengths", "delay": "delays"}


_NETWORK_SCALAR_GRAPH_LEAVES = {"conduction_speed": "speed"}


_RANDOM_SEED_SCOPE = "execution.random_seed"


# Leaves holding one value per edge. tvboptim rejects a graph shape change after prepare(), so a scalar swept onto one of these is written across the existing edges rather than replacing the matrix.
_NETWORK_MATRIX_GRAPH_LEAVES = frozenset({"weights", "lengths", "delays"})


def network_leaf_is_matrix(leaf: Any) -> bool:
    """Whether a ``network.``-scoped graph leaf holds a per-edge matrix rather than a scalar.

    A scalar leaf (``speed``) takes the swept value as it stands. A matrix leaf (``weights``, ``lengths``, ``delays``) must keep the graph's topology: the swept value is broadcast onto every edge that exists and the rest of the matrix stays zero, so the sweep varies the attribute without moving an edge.
    """
    return leaf in _NETWORK_MATRIX_GRAPH_LEAVES


def network_axis_leaf(ref: Any) -> str | None:
    """Graph leaf swept by a ``network.``-scoped exploration axis, else None.

    Accepts the canonical ``network.edges.<label>`` form and the ``network.weight`` and ``network.length(s)`` shortcuts (both via ``edge_label``, so axes and observations resolve a matrix identically), plus the network's own scalars (``network.conduction_speed``). Returns None for a reference outside the ``network.`` scope, which callers route through the dynamics/coupling path.

    Raises:
        ValueError: the reference is ``network.``-scoped but names an attribute with no live graph leaf to sweep — failing at codegen rather than silently writing the axis into the wrong scope.
    """
    if not isinstance(ref, str) or not ref.startswith(_NETWORK_SCOPE):
        return None
    attr = ref[len(_NETWORK_SCOPE) :]
    label = edge_label(ref)
    if label is not None:
        leaf = _NETWORK_EDGE_GRAPH_LEAVES.get(label)
        if leaf is None:
            raise ValueError(
                f"exploration axis '{ref}': edge attribute '{label}' has no graph "
                f"leaf to sweep (sweepable: "
                f"{', '.join('network.edges.' + k for k in sorted(_NETWORK_EDGE_GRAPH_LEAVES))}). "
                f"An edge attribute without a leaf can be referenced by an "
                f"observation, but cannot be swept."
            )
        return leaf
    leaf = _NETWORK_SCALAR_GRAPH_LEAVES.get(attr)
    if leaf is None:
        raise ValueError(
            f"exploration axis '{ref}': unknown network attribute '{attr}' "
            f"(sweepable: "
            f"{', '.join('network.' + k for k in sorted(_NETWORK_SCALAR_GRAPH_LEAVES))}, "
            f"{', '.join('network.edges.' + k for k in sorted(_NETWORK_EDGE_GRAPH_LEAVES))})."
        )
    return leaf


_NOISE_PARAM_LEAVES = ("sigma",)


def noise_axis_param(ref: Any) -> str | None:
    """Noise parameter swept by a ``noise.``-scoped exploration axis, else None.

    ``noise.sigma`` sweeps the noise AMPLITUDE across grid cells. The amplitude is declared per state variable (``state_variables.<sv>.noise.parameters.sigma``) or once for the integration, and a backend holds it as an ordinary parameter leaf beside the dynamics parameters — so it is swept like any other parameter once the axis can name it. The scope is the experiment's noise as a whole, matching how an amplitude is applied: one diffusion coefficient, scaled per targeted state.

    Returns the bare parameter name; None for a reference outside the ``noise.`` scope, which callers route through the dynamics/coupling path.

    Raises:
        ValueError: the reference is ``noise.``-scoped but names no sweepable noise parameter — failing at codegen rather than silently writing the axis into the dynamics scope, where it would sweep nothing.
    """
    if not isinstance(ref, str) or not ref.startswith(NOISE_SCOPE):
        return None
    attr = ref[len(NOISE_SCOPE) :]
    if attr not in _NOISE_PARAM_LEAVES:
        raise ValueError(
            f"exploration axis '{ref}': unknown noise parameter '{attr}' "
            f"(sweepable: {', '.join(NOISE_SCOPE + p for p in _NOISE_PARAM_LEAVES)})."
        )
    return attr


def axis_keypath(ax: Any) -> str:
    """Grid keypath an exploration axis binds on — ``<sub-object>.<leaf>``.

    ONE definition of WHERE an axis writes, so the grid binding, the warm-start / adiabatic sweep and the branch-analysis restart cannot disagree. A coupling axis lands on its coupling instance, a ``network.`` axis on the delay graph, a ``noise.`` axis on the noise parameters, an ``initial_conditions.`` or seed axis on the dummy dynamics slot its wrapper reads per cell, an ``<event>.`` axis on that external input, and everything else on the dynamics. Disagreement here is silent rather than loud: routing ``noise.sigma`` to ``dynamics.sigma`` sweeps a same-named model parameter, or nothing at all, and the run still completes.

    Reads the scope FLAGS the axis classifier already resolved, never the declared text — :func:`parameter_keypath` is the counterpart that classifies a reference still held as a raw dotted string. The two must answer alike for the same axis.
    """
    name = str(ax.get("name"))
    if ax.get("is_coupling"):
        return f"coupling.{ax.get('coupling_key')}.{name}"
    if ax.get("is_network"):
        return f"graph.{ax.get('graph_leaf')}"
    if ax.get("is_noise"):
        return f"noise.{name}"
    if ax.get("is_ic"):
        return f"dynamics._ic_{name}"
    if ax.get("is_seed"):
        return "dynamics._noise_seed"
    if ax.get("is_external"):
        return f"external.{ax.get('external_key')}.{name}"
    return f"dynamics.{name}"


def initial_conditions_axis_sv(ref: Any) -> str | None:
    """State variable swept by an ``initial_conditions.``-scoped axis, else None.

    ``initial_conditions.<state_var>`` sweeps the *initial value* of one state variable across grid cells — a deterministic initial-condition ensemble (one trajectory per swept value), as opposed to the stochastic ``n_trials`` + ``StateVariable.distribution`` ensemble. Returns the bare ``<state_var>`` name; None for a reference outside the ``initial_conditions.`` scope, which callers route through the dynamics/coupling path. The name is validated against the model's state variables at codegen, where they are known.

    Raises:
        ValueError: the reference is ``initial_conditions.``-scoped but does not name a single state variable (empty, or a further-dotted path) — failing at codegen rather than sweeping nothing.
    """
    if not isinstance(ref, str) or not ref.startswith(_INITIAL_CONDITIONS_SCOPE):
        return None
    sv = ref[len(_INITIAL_CONDITIONS_SCOPE) :]
    if not sv or "." in sv:
        raise ValueError(
            f"exploration axis '{ref}': the initial_conditions scope takes a single "
            f"state-variable name (e.g. 'initial_conditions.E')."
        )
    return sv


_NOISE_SCOPE_ALIASES = ("noise", "AdditiveNoise", "Noise")
"""Prefixes naming the experiment's noise. ``noise`` is the declared spelling; the class-named ones are accepted because curated free-parameter lists were written with them."""


def parameter_keypath(ref: Any, *, couplings: Any = (), coupling_key: Any = None, external: Any = ()) -> str:
    """State keypath a raw dotted parameter reference binds on — ``<sub-object>.<leaf>``.

    ONE resolution of WHERE a declared parameter lives, for every consumer holding the reference as a STRING rather than as a classified axis: the NSGA-II search axes, the fitted free parameters, the marked optimizer parameters, the ``initial_state`` working-point ramp, an analysis ``wrt`` and an inference prior. Each grew its own prefix ladder and they disagreed — the ramp knew no scope at all and hard-prefixed ``dynamics.``, two knew ``noise.`` but not ``network.``, and the ``wrt``/prior grammar knew ``external.`` that none of the others did. Every disagreement is silent: the reference resolves to a same-named model parameter, or to nothing, and the run still completes with a plausible answer. Write paths are where this family hides — the state is a permissive container, so assigning to a mis-resolved keypath INVENTS the leaf instead of raising, and the optimiser then fits a slot no dfun reads; a read path at least fails with an AttributeError unless the wrong scope happens to declare the same name. The ``initial_conditions.`` and ``execution.random_seed`` scopes resolve to the dummy ``dynamics`` slots a wrapper reads per cell, which is where codegen binds them. :func:`axis_keypath` is the counterpart for an exploration axis, whose reference the classifier has already split into scope flags; it must answer alike for the same reference, and a test pins that.

    Args:
        ref: Dotted reference as declared, e.g. ``noise.sigma``, ``network.conduction_speed``, ``ReducedWongWang.w``, or a bare parameter name.
        couplings: Coupling keys this experiment declares; a matching prefix routes to that coupling instance.
        coupling_key: Optional callable mapping a coupling name to its state key (the coupling-input spelling). Identity when omitted.
        external: External-input event names (the keys of the network's ``external_input``); a matching prefix routes to that event's parameters.

    Returns:
        The keypath, e.g. ``noise.sigma``, ``graph.speed``, ``coupling.<key>.a``, ``dynamics.w``.

    Raises:
        ValueError: the reference is in a reserved scope but names nothing bindable there, raised by that scope's own resolver.
    """
    text = str(ref)
    if "." not in text:
        return f"dynamics.{text}"
    prefix, leaf = text.rsplit(".", 1)
    if prefix in (couplings or ()):
        return f"coupling.{(coupling_key or str)(prefix)}.{leaf}"
    if prefix in (external or ()):
        return f"external.{prefix}.{leaf}"
    if prefix in _NOISE_SCOPE_ALIASES:
        return f"noise.{noise_axis_param(f'{NOISE_SCOPE}{leaf}')}"
    if text.startswith(_NETWORK_SCOPE):
        return f"graph.{network_axis_leaf(text)}"
    if text.startswith(_INITIAL_CONDITIONS_SCOPE):
        return f"dynamics._ic_{initial_conditions_axis_sv(text)}"
    if text == _RANDOM_SEED_SCOPE:
        return "dynamics._noise_seed"
    return f"dynamics.{leaf}"
