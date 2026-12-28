"""What a NeuroML base type exposes, requires and holds, which a component type extending it inherits."""

from __future__ import annotations

import difflib
import functools
import json
import warnings

_BUILTIN_BASE_META = {
    "baseCellMembPot": {
        "exposures": {"v": "voltage"},
        "on_start_refs": {"v": "v0"},
        "declares": {
            "Children": {"populations": "baseChannelPopulation"},
            "Attachments": {"synapses": "basePointCurrent"},
        },
    },
    "baseIonChannel": {
        "inherited_params": {"conductance"},
        "exposures": {"g": "conductance"},
        "declares": {"Children": {"gates": "baseGate"}},
    },
    "baseGate": {
        "inherited_params": {"instances"},
        "exposures": {"q": "none", "fcond": "none"},
        "declares": {"Child": {"forwardRate": "baseVoltageDepRate", "reverseRate": "baseVoltageDepRate"}},
        "on_start_refs": {"q": "inf"},
    },
    "baseVoltageDepRate": {"exposures": {"r": "per_time"}, "requirements": {"v": "voltage"}},
}
"""The base types of a cell and its channels, gates and rates. NeuroML declares the parts such a component holds and what it opens on only on concrete descendants, such as `iafCell` and `ionChannelHH`, so a type extending one of these `declares` them itself."""


@functools.lru_cache(maxsize=1)
def _load_neuroml_contracts() -> dict:
    """Load the ingested NeuroML base-type contract index (cached).

    Generated from the NeuroML core types by ``scripts/ontology/gen_neuroml.py`` and shipped at ``tvbo/explore/ontology/data/neuroml_contracts.json``.
    """
    from tvbo.explore.ontology import ONTO_DIR

    return json.loads((ONTO_DIR / "neuroml_contracts.json").read_text(encoding="utf-8"))


def component_references(nml_type: str) -> dict:
    """ComponentReferences a standard NeuroML type declares (name -> target type).

    Reads the concrete type's own contract. An input component *instantiates* a NeuroML type rather than extending one, so a name missing from the ingested index is simply a type tvbo has no contract for — not the "extends a type that does not exist" error :func:`base_type_meta` reports, which would be both alarming and untrue here.
    """
    contract = _load_neuroml_contracts().get(_resolve_base_type_name(nml_type)) or {}
    return contract.get("component_references") or {}


def _resolve_base_type_name(ref: str) -> str:
    """Normalise a base-type reference to a bare NeuroML type name.

    Accepts the ``extends:`` shorthand, the tvbo-scoped IRI (``.../neuroml/<name>``) and the direct NeuroML IRI (``...neuroml2#<name>``), so a Dynamics may point at a base type by any of them interchangeably.
    """
    ref = (ref or "").strip()
    if ref.startswith("extends:"):
        ref = ref.split(":", 1)[1]
    if "#" in ref:
        ref = ref.rsplit("#", 1)[-1]
    if "/" in ref:
        ref = ref.rsplit("/", 1)[-1]
    return ref


def extends_base(iri: str) -> str | None:
    """Bare base-type name if *iri* references a NeuroML base type to extend.

    Recognises the ``extends:`` shorthand, the tvbo-scoped IRI (``.../neuroml/<name>`` or ``tvbo:neuroml/<name>``) and the direct NeuroML IRI (``...neuroml2#<name>``). Returns ``None`` otherwise — in particular for the ``neuroml:<name>`` standard-type reference, which is not an extension.
    """
    iri = (iri or "").strip()
    if iri.startswith("extends:"):
        return iri.split(":", 1)[1]
    if "neuroml.org/schema/neuroml2#" in iri:
        return iri.rsplit("#", 1)[-1]
    if "/tvbo/neuroml/" in iri or iri.startswith("tvbo:neuroml/"):
        return iri.rsplit("/", 1)[-1]
    return None


@functools.cache
def base_type_meta(extends: str) -> dict:
    """Emission contract for a NeuroML base type.

    Returns the exposures, requirements and parameters a custom ComponentType inherits from *extends*, and what a state variable opens on: for the bases of a cell and its parts from `_BUILTIN_BASE_META`, which also says which slots the type declares, and for every other base type from the ingested NeuroML ontology.

    The returned mapping is cached and shared between callers — treat it as read-only.
    """
    name = _resolve_base_type_name(extends)
    if name in _BUILTIN_BASE_META:
        return _BUILTIN_BASE_META[name]
    contracts = _load_neuroml_contracts()
    contract = contracts.get(name)
    if not contract:
        # Emitting against an unknown base type produces a ComponentType that extends something NeuroML has never heard of, and the failure would otherwise only surface much later inside jNeuroML with no pointer back to the reference that was wrong.
        close = difflib.get_close_matches(name, contracts, n=3)
        hint = f" Did you mean {' or '.join(repr(c) for c in close)}?" if close else ""
        warnings.warn(
            f"Unknown NeuroML base type {name!r} — not in the ingested NeuroML ontology. "
            f"The emitted ComponentType will extend a type that does not exist.{hint}",
            stacklevel=2,
        )
        return {}
    return {
        "exposures": contract.get("exposures", {}),
        "requirements": contract.get("requirements", {}),
        "inherited_params": set(contract.get("parameters", {})),
        "on_start_refs": dict(contract.get("on_start", {})),
        "component_references": dict(contract.get("component_references") or {}),
        "chain": list(contract.get("chain") or ()),
    }
