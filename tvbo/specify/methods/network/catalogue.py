"""Networks of the curated database and of the platform, looked up by name, IRI or BIDS entities."""

from pathlib import Path
from typing import TYPE_CHECKING, Union

from tvbo.explore.database import record_iri, refuse_archived, renamed_stems, stem_entities
from tvbo.explore.database.networks import (
    NETWORK_DIR,
    find_network_sidecar,
    networks_with,
    no_curated_network_at,
    no_curated_network_with,
    older_spelling,
    refuse_retired_network,
    spelled_name,
)
from tvbo.specify.methods._runtime import PLATFORM_URL
from tvbo.specify.sources.files import curated_network_sidecar

_PLATFORM_ENTITIES = {"atlas": "atlas", "tractogram": "rec"}
"""The platform API's query parameters, to the BIDS entities they name."""


def _listed_stems(entry: dict) -> set[str]:
    """The names a platform's listing gives the network *entry*: its id and the stem of its ``bids_filename``."""
    file_name = entry.get("bids_filename")
    return {str(entry["id"]), *([Path(file_name).stem] if file_name else [])}


def _archived_listed(entry: dict) -> set[str]:
    """The names, in lower case, under which a platform lists the network *entry* that are stems of networks the BIDS rename archived."""
    archived = {old.lower() for old in renamed_stems()["archived"].get(NETWORK_DIR.name, {})}
    return {name.lower() for name in _listed_stems(entry)} & archived


def _no_platform_network(listed: list[dict], query: dict[str, str | None]) -> str:
    """The refusal of a *query* the platform lists no network for, naming each atlas or tractogram the names of the networks it does list, *listed*, spell that matches the one asked for in any case."""
    asked = {key: value for key, value in query.items() if value}
    meant = sorted(
        {
            f"{key}={held}"
            for entry in listed
            for stem in _listed_stems(entry)
            for key, value in asked.items()
            if (held := stem_entities(stem).get(_PLATFORM_ENTITIES.get(key, key)))
            and held != value
            and held.lower() == value.lower()
        }
    )
    return f"No network found for {', '.join(f'{key}={value}' for key, value in asked.items())}" + (
        f"; did you mean {', '.join(meant)}?" if meant else "."
    )


def get_normative_connectome_data(
    atlas: str | None = None,
    tractogram: str | None = None,
    segmentation: str | None = None,
    scale: str | None = None,
    with_nodes: bool = False,
    *,
    iri: str | None = None,
    **bids: str,
):
    """Load normative connectivity matrices from tvbo/explore/database/networks/ HDF5 files.

    The curated network is named by its BIDS entities, as a network names it (:func:`find_network_sidecar`), or by its *iri*. Entities that several curated networks carry are refused, naming each network by its IRI and the entities that tell them apart, so a further entity (*segmentation*, *scale*, or one of *bids*) or the IRI names the one meant; entities none carries are refused, naming the nearest.

    Parameters
    ----------
    atlas : str, optional
        Name of the brain parcellation atlas (e.g., "DesikanKilliany", "Destrieux"); required unless *iri* names the network.
    tractogram : str, optional
        Tractogram/reconstruction pipeline (e.g., "dTOR", "MghUscHcp32", "PPMI85"); ``dTOR`` when not stated.
    segmentation, scale : str, optional
        BIDS ``seg-`` and ``scale-`` entity values used to disambiguate sub-resolutions of the same atlas (e.g. Schaefer2018 7Networks/1000).
    iri : str, optional
        The curated network's IRI (``tvbo:networks/<file stem>``), which names it however many networks share its entities, such as a network without ``seg-`` beside networks with one. No entity is stated beside it.
    **bids
        The network's other BIDS entities, by the names a network's ``bids`` block gives them: ``template``, ``cohort``, ``acquisition``, ``hemi`` and ``desc`` (``desc="SC"`` tells the Lobar connectome from its surface network).

    Returns:
    -------
    weights : np.ndarray or scipy.sparse matrix
        Connection strength matrix (N x N), in the format the database stores it.
    lengths : np.ndarray, scipy.sparse matrix or None
        Tract length matrix (N x N) in its stored format, or None if not available
    nodes : list of Node, optional
        Only when ``with_nodes=True``: the sidecar's labelled + positioned region nodes, so the network is keyed by region (alignment by label, never by position). ``None`` if the sidecar declares no nodes.

    Examples:
    --------
    ```python
    weights, lengths = get_normative_connectome_data("DesikanKilliany", "dTOR")
    weights, lengths = get_normative_connectome_data(
        "Schaefer2018", "dTOR", segmentation="7Networks", scale="1000"
    )
    ```
    """
    from tvbo.specify.sources.cohort import BIDS_ENTITY_SHORT_KEYS, short_entities

    others = set(BIDS_ENTITY_SHORT_KEYS) - {"atlas", "reconstruction", "segmentation", "scale"}
    if unknown := sorted(set(bids) - others):
        raise TypeError(f"get_normative_connectome_data() takes the BIDS entities {sorted(others)} by name, not {unknown}.")
    stated = {"atlas": atlas, "rec": tractogram, "seg": segmentation, "scale": scale}
    entities = {**{key: str(value) for key, value in stated.items() if value is not None}, **short_entities(bids)}
    if iri is None and atlas is None:
        raise TypeError("get_normative_connectome_data() names a curated network by its `atlas` or by its `iri`.")
    if iri is not None:
        if entities:
            raise ValueError(
                f"`iri={iri!r}` names the curated network on its own; drop the BIDS entities beside it: {spelled_name(entities)}."
            )
        sidecar = curated_network_sidecar(iri)
        if sidecar is None:
            raise FileNotFoundError(no_curated_network_at(iri))
        net = _curated_network(Path(sidecar))
    else:
        net = normative_network({**entities, "rec": entities.get("rec", "dTOR")})
    weights, lengths = normative_layers(net)
    if with_nodes:
        return weights, lengths, (getattr(net, "nodes", None) or None)
    return weights, lengths


def normative_network(entities: dict[str, str]):
    """The curated network tvbo/explore/database/networks/ holds with the BIDS *entities* (:func:`find_network_sidecar`), loaded with its companion attached; raises ``FileNotFoundError`` when it holds none, naming what it holds nearest (:func:`no_curated_network_with`), or one with no companion, and ``ValueError`` when it holds several, naming them (:func:`_several_curated_networks_with`)."""
    sidecar = find_network_sidecar(entities)
    if sidecar is None:
        raise FileNotFoundError(no_curated_network_with(entities))
    return _curated_network(sidecar)


def _curated_network(sidecar: Path):
    """The curated network *sidecar* describes, loaded with its companion attached; raises ``FileNotFoundError`` for one with no companion."""
    from tvbo.specify.sources.network_io import load_network

    net = load_network(sidecar)
    if getattr(net, "_store", None) is None:
        raise FileNotFoundError(f"No companion data file for {sidecar.name}")
    return net


def normative_layers(net) -> tuple:
    """The weights and the lengths, ``None`` without them, of a curated network :func:`normative_network` loaded, in their stored format and without its transforms, read as :meth:`Network.matrix` reads them, so the weights are the edge its ``primary_weight`` names, else ``weight``; raises ``ValueError`` when it holds no weights, naming a surface mesh as one and the network whose nodes are its regions."""
    if not net.has_connectome:
        data_file = Path(net._store._path).name
        if net.mesh is None:
            raise ValueError(f"No 'weight' edge found in {data_file}")
        regions = (
            f"; its regions are the nodes of {record_iri(NETWORK_DIR.name, Path(net.parent_network))}"
            if net.parent_network
            else ""
        )
        raise ValueError(f"{data_file} holds a surface mesh of {net.number_of_nodes} vertices and no connectome{regions}.")
    lengths = net.matrix("length", apply_transforms=False) if net.carries("length") else None
    return net.matrix("weight", apply_transforms=False), lengths


if TYPE_CHECKING:
    from tvbo.specify.datamodel import Network


class Catalogue:
    """The lookups of a network in the curated database and on the platform."""

    @classmethod
    def from_platform(
        cls,
        atlas: str,
        tractogram: str = "dTOR",
        base_url: str = PLATFORM_URL,
        cache_dir: str | Path | None = None,
    ) -> "Network":
        """Download a normative connectivity network from the tvbo platform.

        Fetches the sidecar (YAML) and companion (HDF5) from the tvbo API and caches locally for subsequent loads. It hands out the one network the platform lists for *atlas* and *tractogram*, and refuses several, naming them. tvbo hands out no archived data (register AR1), so it reads the platform's listing with the networks the BIDS rename archived left out (:meth:`list_platform`), and refuses an archived network the platform lists alone, by the id or the ``bids_filename`` the listing gives it, or once the name its sidecar's BIDS entities spell (:func:`~tvbo.specify.sources.converters.relmat_entities`) is an archived network's, with the refusal a lookup of its stem gets (:func:`~tvbo.explore.database.refuse_archived`): before anything is written to the cache, and again when the cache holds it from an earlier download. *atlas* is read as :meth:`from_db` reads one, so an older spelling of archived networks (``Schaefer1000``) is refused before the platform is asked, and an atlas the platform lists no network of raises naming the spellings it lists that match in any case (:func:`_no_platform_network`).

        Parameters
        ----------
        atlas : str
            Atlas name (e.g., "DesikanKilliany", "Schaefer2018").
        tractogram : str
            Tractogram name (default: "dTOR").
        base_url : str
            Platform base URL.
        cache_dir : str or Path or None
            Local cache directory (default: ``~/.tvbo/networks``).

        Returns:
        -------
        Network
            Network loaded from platform (cached locally).

        Raises:
        -------
        ValueError
            When no network or several answer to *atlas* and *tractogram*, or only networks the BIDS rename archived do, or the one that answers is such a network.
        """
        import yaml as yaml_module
        from bids.layout.writing import build_path

        from tvbo.specify.sources.converters import relmat_entities
        from tvbo.specify.sources.network_io import RELMAT_PATTERNS, load_network
        from tvbo.specify.sources.yaml_loader import read_recorded

        if cache_dir is None:
            cache_dir = Path.home() / ".tvbo" / "networks"
        cache_dir = Path(cache_dir).expanduser()

        query = {"atlas": atlas, "tractogram": tractogram}
        matches = cls.list_platform(base_url, **query)
        if not matches:
            raise ValueError(_no_platform_network(super().list_platform(base_url), query))
        if len(matches) > 1:
            raise ValueError(
                f"Several networks found for atlas={atlas}, tractogram={tractogram}: "
                f"{', '.join(str(match['id']) for match in matches)}; `from_platform` tells networks apart by atlas and tractogram alone, "
                'so load the one meant by its IRI, `Network(iri="tvbo:networks/<id>")`, from a tvbo installation that holds its data file.'
            )
        net_id = str(matches[0]["id"])

        cached_yaml = cache_dir / f"{net_id}.yaml"
        cached_h5 = cache_dir / f"{net_id}.h5"
        cached = cached_yaml.exists() and cached_h5.exists()
        if cached:
            sidecar = read_recorded(cached_yaml)
        else:
            sidecar = yaml_module.safe_load(cls._requested(f"{net_id}/sidecar", base_url).text)
        if spelled := build_path(relmat_entities(sidecar), RELMAT_PATTERNS):
            refuse_archived("Network", NETWORK_DIR.name, lambda old: old.lower() == Path(spelled).stem.lower())

        if not cached:
            data = cls._requested(f"{net_id}/data", base_url).content
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached_h5.write_bytes(data)
            cached_yaml.write_text(yaml_module.dump({**sidecar, "data_file": cached_h5.name}, sort_keys=False))
        return load_network(cached_yaml)

    @classmethod
    def list_platform(cls, base_url: str = PLATFORM_URL, **filters) -> list[dict]:
        """List the normative networks the tvbo platform holds, those the BIDS rename archived left out, whether the platform lists them by their stems or by their ``bids_filename`` (register AR1-a).

        An atlas filter is read as :meth:`from_db` reads one, so an older spelling of archived networks is refused before the platform is asked, and filters the platform answers with archived networks alone are refused as a lookup of their stems is. Filters it answers with none give an empty list, as :meth:`list_db` gives one for entities no network carries.

        Parameters
        ----------
        base_url : str
            Platform base URL.
        **filters
            Filtering parameters (e.g., atlas="DesikanKilliany").

        Returns:
        -------
        list[dict]
            List of network summaries, empty when the platform lists none for *filters*.

        Raises:
        -------
        ValueError
            When *filters* name an older spelling of archived networks, or the platform answers them with archived networks alone.
        """
        asked = {key: value for key, value in filters.items() if value}
        entities = {_PLATFORM_ENTITIES.get(key, key): value for key, value in asked.items()}
        if (spelled := older_spelling(entities)) is not None:
            refuse_retired_network(spelled)
        listed = super().list_platform(base_url, **asked)
        kept = [entry for entry in listed if not _archived_listed(entry)]
        if asked and not kept:
            archived = set().union(*map(_archived_listed, listed))
            refuse_archived("Network", NETWORK_DIR.name, lambda old: old.lower() in archived)
        return kept

    @classmethod
    def load(cls, source: str | Path | None = None, **entities) -> Union["Network", list["Network"]]:
        """Unified loader: file path, database name, or BIDS entities.

        Accepts any of:

        - **File path** (YAML, JSON, or HDF5): loads from disk.
          For HDF5, automatically finds the companion YAML sidecar.
        - **Short name**: resolves via the tvbo database (e.g. ``"Lobar"``, ``"DesikanKilliany"``).
        - **BIDS entities** as keyword arguments
          (e.g. ``atlas="Schaefer2018", scale="100"``).

        Parameters
        ----------
        source : str or Path, optional
            A file path or database name.  When omitted, BIDS entity kwargs are used to search the database.
        **entities
            BIDS key-value filters (``atlas``, ``rec``, ``scale``,
            ``desc``, ``seg``, ``cohort``, …).

        Returns:
        -------
        Network or list[Network]
            A single Network, or a list when multiple BIDS matches occur.

        Examples:
        --------
        >>> Network.load("Lobar")                               # database name
        >>> Network.load("networks/my_network.yaml")            # YAML file
        >>> Network.load("networks/my_network.h5")              # HDF5 companion
        >>> Network.load(atlas="Schaefer2018", scale="100")     # BIDS entities
        """
        if source is not None:
            p = Path(source)
            ext = p.suffix.lower()
            # HDF5 companion → itself when self-describing, else its YAML/JSON sidecar
            if ext in (".h5", ".hdf5"):
                from tvbo.specify.sources.network_sidecar import read_embedded_metadata

                if read_embedded_metadata(p) is not None:
                    return cls.from_file(str(p))
                sidecar = p.with_suffix(".yaml")
                if not sidecar.exists():
                    sidecar = p.with_suffix(".json")
                if not sidecar.exists():
                    raise FileNotFoundError(f"No YAML/JSON sidecar found for {p}")
                return cls.from_file(str(sidecar))
            # Explicit sidecar path
            if ext in (".yaml", ".yml", ".json") or p.is_file():
                return cls.from_file(str(p))
            # No extension / not a file → treat as database name
            return cls.from_db(str(source), **entities)
        # No source → BIDS entity search
        if entities:
            return cls.from_db(**entities)
        raise ValueError("Provide a file path, database name, or BIDS entities.")

    @classmethod
    def from_db(cls, name: str | None = None, **entities) -> Union["Network", list["Network"]]:
        """Load a Network from the tvbo database by name or BIDS entities.

        Supports two modes:

        1. **By name** (existing): ``Network.from_db("DesikanKilliany")``
        2. **By BIDS key-values**: ``Network.from_db(atlas="DesikanKilliany", rec="dTOR")``

        BIDS entity keys match the ``key-value`` pairs in filenames, e.g. ``atlas``, ``rec``, ``scale``, ``seg``, ``desc``, ``cohort``.

        When entities match a single file, returns a Network. When multiple match, returns a list of Networks. When none matches, an atlas spelled as older records spell it that names networks the BIDS rename archived (``atlas="Schaefer1000"``) is refused as a lookup of their stems is, since tvbo hands out no archived data (register AR1, :func:`refuse_retired_network`); any other query raises ``FileNotFoundError``.

        Parameters
        ----------
        name : str, optional
            Short name or atlas name (legacy mode). Ignored when entities are given.
        **entities
            BIDS key-value filters. All specified entities must match.

        Returns:
        -------
        Network or list[Network]

        Examples:
        --------
        >>> sc = Network.from_db("DesikanKilliany")        # by name
        >>> sc = Network.from_db(atlas="DesikanKilliany", rec="dTOR")
        >>> scs = Network.from_db(atlas="Schaefer2018", scale="100")  # list
        """
        if not entities:
            return super().from_db(name)

        matches = networks_with(entities)
        if len(matches) == 0:
            if (spelled := older_spelling(entities)) is not None:
                refuse_retired_network(spelled)
            available = [f.stem for f in NETWORK_DIR.glob("*.yaml")]
            raise FileNotFoundError(f"No network matching {entities}. Available: {sorted(available)}")
        if len(matches) == 1:
            return cls.from_file(str(matches[0]))
        return [cls.from_file(str(m)) for m in sorted(matches)]

    @classmethod
    def list_db(cls, **entities) -> list[str]:
        """List available networks in the tvbo database, optionally filtered.

        Parameters
        ----------
        **entities
            BIDS key-value filters (e.g. ``atlas="Schaefer2018"``).

        Returns:
        -------
        list[str]
            Sorted list of matching network stems.

        Examples:
        --------
        >>> Network.list_db()                            # all networks
        >>> Network.list_db(atlas="Schaefer2018")        # only Schaefer
        >>> Network.list_db(rec="dTOR", scale="100")     # dTOR at scale 100
        """
        if not entities:
            return super().list_db()
        return sorted(m.stem for m in networks_with(entities))
