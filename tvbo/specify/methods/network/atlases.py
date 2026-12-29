"""The atlas a network's regions come from and the names each region answers to."""

from typing import Any


def parcellation_spec(atlas: str) -> dict:
    """The parcellation an atlas name alone states: labelled by the name, over the atlas of that name."""
    return {"label": atlas, "atlas": {"name": atlas}}


class AtlasRegions:
    """The atlas a network's regions come from and the names each region answers to."""

    def _atlas_terminology_entities(self) -> dict:
        """Parcellation-terminology entities for this network's atlas, or ``{}``.

        Reads the SANDS ``terminology.entities`` of the atlas :meth:`get_atlas` finds, by the name ``parcellation.atlas.name`` gives in any case and the ``seg`` and ``scale`` of the network's ``bids:`` block. Returns ``{}`` when the network declares no atlas or the atlas has no terminology. A network that DOES declare an atlas the database does not hold still returns ``{}`` (a custom parcellation is entitled to have no crosswalk) but warns, because the visible symptom is otherwise a reconciliation that silently matches only the labels that happen to agree verbatim; an atlas name several atlases answer to, with nothing stated to narrow it, raises.
        """
        parc = getattr(self, "parcellation", None)
        atlas = getattr(parc, "atlas", None) if parc is not None else None
        name = getattr(atlas, "name", None) if atlas is not None else None
        if not name:
            return {}
        found = self.get_atlas()
        if found.metadata_file is None:
            import logging

            logging.getLogger(__name__).warning(
                "Network declares atlas %r, which the database does not hold — region aliases unavailable, "
                "so a by_label reconciliation will match only labels that agree verbatim.",
                name,
            )
            return {}
        return getattr(getattr(found, "terminology", None), "entities", None) or {}

    def region_alias_map(self) -> dict[str, str]:
        """Map each node's canonical label AND every known alias -> canonical label.

        Aliases are alternative label strings that denote the SAME region under a different nomenclature. They come from two sources, unioned: each node's own ``alternateName`` (inline on the network) and, when the network declares a parcellation atlas, that atlas terminology's names per region. The atlas join is by NAME, never by position, and matches a region to a node whose label is either the region's canonical name or any of its ``alternateName`` entries — so a network that spells a region divergently (``Left-Thalamus-Proper`` where the atlas says ``L_Thalamus``) still inherits that region's whole crosswalk, keyed on the label the network itself uses. The identity ``label -> label`` is always included so exact matches still resolve.

        Used by ``by_label`` node reconciliation so a dataset-sourced target whose nodes carry a divergent convention (e.g. ``THALAMUS_LEFT`` for ``L_Thalamus``) aligns by name. Raises when one alias would map to two different canonical labels, or when one atlas region's names match several nodes — an ambiguous crosswalk must fail loudly rather than silently mis-assign a region (and, in particular, a hemisphere).
        """
        labels = self.node_labels
        canon_set = set(labels)
        index: dict[str, str] = {}

        def _add(alias: str, canonical: str) -> None:
            prev = index.get(alias)
            if prev is not None and prev != canonical:
                raise ValueError(
                    f"Ambiguous node alias {alias!r}: maps to both {prev!r} and "
                    f"{canonical!r}. A region alias must identify exactly one node."
                )
            index[alias] = canonical

        for lbl in labels:
            _add(str(lbl), str(lbl))
        for node in self.nodes or []:
            canonical = str(getattr(node, "label", "") or "")
            for alias in getattr(node, "alternateName", None) or []:
                _add(str(alias), canonical)
        for key, ent in self._atlas_terminology_entities().items():
            names = {str(getattr(ent, "name", None) or key)}
            names.update(str(alias) for alias in getattr(ent, "alternateName", None) or [])
            hits = sorted(names & canon_set)
            if not hits:
                continue  # atlas region not present in this (sub)network
            if len(hits) > 1:
                raise ValueError(
                    f"Ambiguous atlas region {key!r}: its names {hits} match more than "
                    f"one node of this network. A region must identify exactly one node."
                )
            for alias in sorted(names - {hits[0]}):
                _add(alias, hits[0])
        return index

    @property
    def atlas(self) -> Any:
        """Brain atlas associated with this connectome.

        Returns:
        -------
        Atlas
            Atlas object containing parcellation metadata

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        atlas = sc.atlas
        print(atlas.region_labels)
        ```
        """
        return self.get_atlas()

    def get_atlas(self) -> Any:
        """Retrieve the Atlas object for this connectome: the atlas its ``parcellation`` names, narrowed by the ``seg`` and ``scale`` its ``bids:`` block states, so a Schaefer2018 connectome has its own parcellation among the twenty (:meth:`~tvbo.specify.methods.atlas.BrainAtlasMethods.of`).

        Returns:
        -------
        Atlas
            Atlas instance with parcellation metadata and terminology

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        atlas = sc.get_atlas()
        ```
        """
        from tvbo.specify.datamodel import BrainAtlas as Atlas
        from tvbo.specify.sources.cohort import short_entities

        parc = getattr(self, "parcellation", None)
        atlas_data = parc.atlas if parc and hasattr(parc, "atlas") else None  # type: ignore[attr-defined]
        narrow = {key: value for key, value in short_entities(getattr(self, "bids", None)).items() if key in ("seg", "scale")}
        return Atlas.of(atlas_data, **narrow)

    def set_atlas_name(self, atlas: str | None) -> None:
        """Record *atlas*, the one a BIDS connectome was read with, as this network's parcellation where it states none, once the network holds the nodes read, so centres resolve from the atlas's entities by label; given at construction, a parcellation would resolve that atlas's normative connectome in place of the files read."""
        if atlas and self.parcellation is None:
            self.parcellation = parcellation_spec(atlas)
