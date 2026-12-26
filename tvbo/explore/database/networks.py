"""The curated networks by the BIDS entities their file names spell, with the refusals of a lookup that finds none, several or an archived one."""

from pathlib import Path

from tvbo.explore.database import (
    carries,
    database_dir,
    iri_for,
    list_entries,
    local_name,
    record_iri,
    refuse_archived,
    stem_entities,
    told_apart,
)

NETWORK_DIR = database_dir("Network")


LEGACY_ATLAS_NAMES = {
    "Schaefer1000": {"atlas": "Schaefer2018", "seg": None, "scale": "1000"},
    "Schaefer100017Networks": {"atlas": "Schaefer2018", "seg": "17Networks", "scale": "1000"},
    "hcpmmp1": {"atlas": "HCPMMP1", "seg": None},
    "hcpmmp1ordered": {"atlas": "HCPMMP1", "seg": "ordered"},
    "DesikanKillianyranked": {"atlas": "DesikanKilliany"},
    "Destrieuxranked": {"atlas": "Destrieux"},
}
"""Atlas spellings older records use, to the BIDS entities of the curated networks each named when the files were renamed to BEP017 (``scripts/rename_networks.py``); ``None`` is an entity those file names do not carry. The ``ranked`` spellings named the ``seg-ranked`` networks, which duplicated the networks without ``seg-`` and were removed. ``Schaefer1000`` and ``hcpmmp1ordered`` name networks the BIDS rename archived, so a lookup by either, ``Network.from_db``, ``Network.from_platform`` and ``Network.list_platform`` included, is refused as a lookup of each archived network's stem is, naming the network that replaced it (:func:`refuse_retired_network`)."""


def older_spelling(entities: dict[str, str]) -> dict[str, str | None] | None:
    """*entities* with an atlas spelled as older records spell it read as the entities that spelling names (:data:`LEGACY_ATLAS_NAMES`), or ``None`` when the atlas is no such spelling or *entities* state one of those entities otherwise."""
    named = LEGACY_ATLAS_NAMES.get(entities.get("atlas"))
    if named is None or any(entities.get(key, value) != value for key, value in named.items() if key != "atlas"):
        return None
    return {**entities, **named}


def find_network_sidecar(entities: dict[str, str]) -> Path | None:
    """The curated sidecar in tvbo/explore/database/networks/ whose BIDS entities include each of *entities* exactly (:func:`networks_with`), so ``atlas-Lobar`` never matches ``atlas-Lobar8`` nor ``scale-100`` ``scale-1000``, and an entity *entities* leave out matches any value or none. *entities* maps short keys (:data:`~tvbo.specify.sources.cohort.BIDS_ENTITY_SHORT_KEYS`) to values. When none matches, an atlas spelled as older records spell it is looked up by the entities that spelling names (:func:`older_spelling`), and refused when those name networks the BIDS rename archived (:func:`refuse_retired_network`); ``None`` is returned when they name none either. When several match, raises ``ValueError`` naming them (:func:`_several_curated_networks_with`)."""
    found = networks_with(entities)
    if len(found) > 1:
        raise ValueError(_several_curated_networks_with(entities, found))
    if found:
        return found[0]
    spelled = older_spelling(entities)
    if spelled is None:
        return None
    return find_network_sidecar(spelled) or refuse_retired_network(spelled)


def refuse_retired_network(entities: dict[str, str | None]) -> None:
    """Refuses a lookup of *entities* that networks the BIDS rename archived carry, since tvbo hands out no archived data (register AR1), with the refusal a lookup of their stems gets, which says of each that it was archived and names the network that replaced it (:func:`~tvbo.explore.database.refuse_archived`). Returns ``None`` when no archived network carries *entities*."""
    refuse_archived("Network", NETWORK_DIR.name, lambda old: carries(old, entities))


def _networks_of(entities: dict[str, str]) -> list[Path]:
    """The curated sidecars of the atlas *entities* name, and of its tractogram (``rec``) when they name one, whatever their other entities, those of the current name of a legacy spelling of the atlas (:data:`LEGACY_ATLAS_NAMES`) included."""
    atlas = entities["atlas"]
    names = dict.fromkeys([atlas, LEGACY_ATLAS_NAMES.get(atlas, {}).get("atlas", atlas)])
    tractogram = {"rec": entities["rec"]} if "rec" in entities else {}
    return [f for name in names for f in networks_with({"atlas": name, **tractogram})]


def no_curated_network_with(entities: dict[str, str]) -> str:
    """The refusal of a lookup of BIDS *entities* that no curated network carries, naming them and what the database holds nearest: the curated networks of the atlas and the tractogram, by their IRIs, else the tractograms the atlas has curated networks with, else the curated atlases closest to its name."""
    import difflib

    atlas, rec = entities["atlas"], entities["rec"]
    if offered := _networks_of(entities):
        held = f"the curated networks of the atlas {atlas!r} and the tractogram {rec!r} are: {_iris(offered)}"
    elif of_atlas := _networks_of({"atlas": atlas}):
        tractograms = sorted({stem_entities(f.stem).get("rec", "") for f in of_atlas} - {""})
        held = f"the atlas {atlas!r} has curated networks of the tractograms {', '.join(tractograms)} only"
    else:
        atlases = sorted({stem_entities(f.stem).get("atlas", "") for f in NETWORK_DIR.glob("*.yaml")} - {""})
        close = difflib.get_close_matches(atlas, atlases, n=3)
        held = f"no curated network is of the atlas {atlas!r}" + (
            f"; the closest curated atlases are: {', '.join(close)}" if close else ""
        )
    return f"No curated network has the BIDS entities {spelled_name(entities)}; {held}."


def _several_curated_networks_with(entities: dict[str, str], found: list[Path]) -> str:
    """The refusal of a lookup of BIDS *entities* that the curated networks *found* all carry, naming each by its IRI and the entities that tell them apart with the values they take, ``none`` for a network whose file name carries no such entity."""
    return (
        f"Several curated networks have the BIDS entities {spelled_name(entities)}, told apart by {told_apart(found)}: "
        f"{_iris(found)}; state a further entity of the one meant, or name it by its `iri`."
    )


def _iris(sidecars: list[Path]) -> str:
    """The IRIs of the curated networks *sidecars* describe, as a refusal lists them."""
    return ", ".join(record_iri(NETWORK_DIR.name, f) for f in sidecars)


def spelled_name(entities: dict[str, str]) -> str:
    """BIDS *entities* as a file name spells them, ``atlas-Lobar, rec-dTOR``, and an entity given as ``None`` as ``no seg-``."""
    return ", ".join(f"no {key}-" if value is None else f"{key}-{value}" for key, value in entities.items())


def no_curated_network_at(iri: str) -> str:
    """The refusal of a network ``iri`` that addresses no curated network, naming the curated networks whose names are closest to the name it ends in."""
    import difflib

    close = [iri_for("Network", name) for name in difflib.get_close_matches(local_name(iri), list_entries("Network"), n=3)]
    return f"No curated network has the IRI {iri!r}" + (f"; the closest are: {', '.join(close)}." if close else ".")


def networks_with(entities: dict[str, str | None]) -> list:
    """Return network YAML paths whose BIDS entities match all given filters (:func:`~tvbo.explore.database.carries`)."""
    return [f for f in sorted(NETWORK_DIR.glob("*.yaml")) if carries(f.stem, entities)]
