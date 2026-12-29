"""A network read from and written to a BIDS relmat folder."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd

from tvbo.specify.elaboration.connections import LENGTH_MEASURES
from tvbo.specify.methods._runtime import datamodel_module


def _discover_bids_measures(bids_dir, primary_weight: str | None = None, primary_length: str | None = None) -> list[str]:
    """The structural measures of a BEP017 folder that states none, from the ``meas-<name>`` of its relmat files: the weights, then the tract length: the measure *primary_length* names, else one of :data:`LENGTH_MEASURES` when the folder holds one.

    The weights are the measure *primary_weight* names, else ``meas-weight``, matched without regard to case and taken in the folder's spelling, so a folder with measures and none of them the weights is refused, naming its measures and the declarations that name the weights, and so is one without the measure *primary_length* names.
    """
    import re

    bids_dir = Path(bids_dir)
    relmat_files = list(bids_dir.glob("*_relmat.dense.tsv")) + list(bids_dir.glob("*_relmat.tsv"))
    # Extract unique measure names
    measures = []
    seen = set()
    for f in relmat_files:
        m = re.search(r"meas-([^_]+)", f.name)
        if m and m.group(1) not in seen:
            seen.add(m.group(1))
            measures.append(m.group(1))

    if not measures:
        return ["weight", "tract_length"]  # default canonical names

    wanted = primary_weight or "weight"
    weights = next((m for m in measures if m.lower() == wanted.lower()), None)
    if weights is None:
        declared = (
            "the measure its `primary_weight` names"
            if primary_weight
            else "and the network states neither `primary_weight` nor `structural_measures`"
        )
        raise ValueError(
            f"{bids_dir} holds the measures {', '.join(sorted(measures))} and no {wanted!r}, {declared}: "
            "tvbo reads a network's weights from 'weight' unless `primary_weight` names the measure that holds them, or `structural_measures` names them, weights first and the tract length second."
        )
    spellings = {primary_length.lower()} if primary_length else LENGTH_MEASURES
    length_names = [m for m in measures if m.lower() in spellings]
    if primary_length and not length_names:
        raise ValueError(
            f"{bids_dir} holds the measures {', '.join(sorted(measures))} and no {primary_length!r}, the measure its `primary_length` names."
        )
    return [weights, *length_names[:1]]


def _bids_measure_units(bids_dir, measures) -> dict:
    """`MeasureUnits` from each measure's BEP017 sidecar, normalised onto `UnitEnum`.

    `to_bids` has always *written* this field from an edge's `unit`; nothing read it back, so a connectome that round-tripped through BIDS came home unitless and fell to the `mm` default no matter what its sidecar said.

    Entries whose spelling does not normalise are kept verbatim rather than dropped: the value is what the dataset claims, and reporting an unrecognised unit is a better answer than reporting none.
    """
    import json

    from tvbo.specify.units.names import normalize_unit

    bids_dir = Path(bids_dir)
    units = {}
    for measure in measures:
        for sidecar in sorted(bids_dir.glob(f"*meas-{measure}_relmat*.json")):
            try:
                declared = json.loads(sidecar.read_text()).get("MeasureUnits")
            except (OSError, ValueError):
                continue
            if declared:
                units[measure] = normalize_unit(declared) or declared
            break
    return units


class _BidsRead(NamedTuple):
    """What a BEP017 directory holds for a network, read once for `Network.from_bids` and `Network.load_from_bids`."""

    atlas: str | None
    labels: list[str] | None
    structural: list[str]
    weights: np.ndarray | None
    lengths: np.ndarray | None
    observations: dict
    measure_units: dict


def _read_bids(
    bids_dir: Path, atlas, structural_measures, observational_measures, primary_weight=None, primary_length=None
) -> _BidsRead:
    """The atlas a BEP017 directory's filenames name, its node labels, the first structural measure as weights and the second as lengths (the folder's own when none are named, the weights being the measure *primary_weight* names and the lengths the one *primary_length* names, :func:`_discover_bids_measures`), and every observational measure, each relmat read through `tvbo.specify.sources.array_formats.read_array`.

    A relmat states no orientation, so each matrix is read undeclared and is accepted only when symmetric.
    """
    from tvbo.specify.sources.array_formats import read_array

    structural = (
        list(structural_measures)
        if structural_measures is not None
        else _discover_bids_measures(bids_dir, primary_weight, primary_length)
    )
    observational = list(observational_measures or [])
    relmat_files = list(bids_dir.glob("*_relmat.dense.tsv")) + list(bids_dir.glob("*_relmat.tsv"))
    if not relmat_files:
        raise ValueError(f"No BEP017 relmat files found in {bids_dir}")
    if atlas is None:
        atlas = next((f.name.split("atlas-")[1].split("_")[0] for f in relmat_files if "atlas-" in f.name), None)

    def measure(name):
        matches = list(bids_dir.glob(f"*meas-{name}_relmat*.tsv"))
        return read_array(matches[0]).values if matches else None

    read = [measure(name) for name in structural]
    labels = None
    nodeindices = list(bids_dir.glob(f"*atlas-{atlas}*_nodeindices.tsv"))
    if nodeindices:
        df = pd.read_csv(nodeindices[0], sep="\t")
        if "label" in df.columns:
            labels = df["label"].tolist()
    observations = {name: data for name in observational if (data := measure(name)) is not None}
    return _BidsRead(
        atlas,
        labels,
        structural,
        read[0] if read else None,
        read[1] if len(read) > 1 else None,
        observations,
        _bids_measure_units(bids_dir, [*structural, *observational]),
    )


def _declared_length_unit(measure_units: dict, length_measure) -> str | None:
    """The length measure's declared unit, if it really is a length.

    A network's `distance_unit` divides its `conduction_speed` to give delays, so accepting a non-length here would produce delays in a unit that means nothing — worse than the `mm` default, which is at least wrong in a known direction.
    `streamlineCount` is declared `arbitrary` in the shipped sidecars and is the second structural measure in datasets that ship no tract lengths, so this is reached in practice rather than defensively.
    """
    from tvbo.specify.units import unit_dimensions

    declared = measure_units.get(length_measure) if length_measure else None
    if declared is None:
        return None
    return declared if unit_dimensions(declared) == {"meter": 1} else None


if TYPE_CHECKING:
    from tvbo.specify.datamodel import Network


class BidsFiles:
    """What a network reads from a BIDS relmat folder and writes to one."""

    @classmethod
    def from_bids(
        cls,
        bids_dir: str | Path,
        atlas: str | None = None,
        structural_measures: list[str] | None = None,
        observational_measures: list[str] | None = None,
        **kwargs: Any,
    ) -> "Network":
        """Create a Network from BEP017-compliant BIDS connectivity data.

        Loads structural connectivity (weights, lengths) and optionally observational targets (FC) from a BIDS derivatives directory using the BEP017 relationship matrix format (`_read_bids`).

        Parameters
        ----------
        bids_dir : str or Path
            Path to BEP017-compliant BIDS directory containing _relmat files.
        atlas : str, optional
            Atlas name to filter files (e.g., "DesikanKilliany").
            If None, uses the first atlas found.
        structural_measures : list of str, optional
            Measures to use for structural network.
            First is used as weights, second (if present) as lengths.
            If None, the weights (the measure ``primary_weight`` names, else ``weight``) and a tract length (the measure ``primary_length`` names, else a spelling of ``tractLength``) from the folder's ``meas-*`` relmat files (:func:`_discover_bids_measures`), which refuses a folder whose measures do not include the weights.
        observational_measures : list of str, optional
            Measures to load as observational targets for optimization (e.g., ["correlation"] for FC). Stored in network._observations.
        **kwargs : Any
            Additional keyword arguments passed to Network constructor.

        Returns:
        -------
        Network
            Network with matrices loaded from BEP017 files.
            Observational data accessible via network.observations dict.

        Examples:
        --------
        ```python
        from tvbo import Network

        # dk_average's weights are its streamline counts, so it names them
        network = Network.from_bids(
            "tvbo/explore/database/networks/bids/dk_average",
            structural_measures=["streamlineCount", "tractLength"],
            observational_measures=["BoldCorrelation"],
        )

        # Access structural connectivity
        print(network.matrix("weight").shape)  # (84, 84)
        ```
        """
        bids_dir = Path(bids_dir)
        read = _read_bids(
            bids_dir,
            atlas,
            structural_measures,
            observational_measures,
            kwargs.get("primary_weight"),
            kwargs.get("primary_length"),
        )
        if read.weights is None:
            raise ValueError(f"Could not load structural weights from {bids_dir}. Looked for measures: {read.structural}")
        n_nodes = read.weights.shape[0]
        labels = read.labels or [f"node_{i}" for i in range(n_nodes)]
        length_measure = read.structural[1] if len(read.structural) > 1 else None
        declared_length_unit = _declared_length_unit(read.measure_units, length_measure)
        if declared_length_unit:
            kwargs.setdefault("distance_unit", declared_length_unit)
        instance = cls(
            nodes=[datamodel_module().Node(id=i, label=labels[i]) for i in range(n_nodes)],
            edges=[],
            number_of_nodes=n_nodes,
            label=read.atlas or bids_dir.name,
            observational_measures=list(read.observations) or None,
            **kwargs,
        )
        instance.set_array("edges/weight", read.weights)
        if read.lengths is not None:
            instance.set_array("edges/length", read.lengths)
        for measure, data in read.observations.items():
            instance.set_array(measure, data)
        object.__setattr__(instance, "_bids_dir", str(bids_dir))
        object.__setattr__(instance, "_bids_measure_units", read.measure_units)
        instance.set_atlas_name(read.atlas)
        return instance

    def load_from_bids(
        self,
        bids_dir: str | Path,
        structural_measures: list[str] | None = None,
        observational_measures: list[str] | None = None,
        atlas: str | None = None,
    ) -> "Network":
        """Load BEP017 data into existing network.

        Allows loading structural connectivity and/or observational targets independently into an already-configured network (preserves coupling). An empty ``structural_measures`` list reads no structural measure; ``None`` discovers them.

        Parameters
        ----------
        bids_dir : str or Path
            Path to BEP017-compliant BIDS directory.
        structural_measures : list of str, optional
            Measures for structural connectivity, weights first and the tract length second.
            If None, the weights (the measure ``primary_weight`` names, else ``weight``) and a tract length (the measure ``primary_length`` names, else a spelling of ``tractLength``) from the folder's ``meas-*`` relmat files (:func:`_discover_bids_measures`), which refuses a folder whose measures do not include the weights.
        observational_measures : list of str, optional
            Measures for observational targets (e.g., ["BoldCorrelation"]).
            If None, does not load observational data.
        atlas : str, optional
            Atlas name to filter files. Auto-detected if not provided.

        Returns:
        -------
        Network
            Self (for method chaining).

        Example:
        -------
        >>> network = Network()
        >>> network.load_from_bids(
        ...     "tvbo/explore/database/networks/bids/dk_average",
        ...     structural_measures=["streamlineCount", "tractLength"],
        ...     observational_measures=["BoldCorrelation"],
        ... )
        """
        bids_dir = Path(bids_dir)
        read = _read_bids(
            bids_dir, atlas, structural_measures, observational_measures, self.primary_weight, self.primary_length
        )
        if read.weights is not None:
            n_nodes = read.weights.shape[0]
            self.set_array("edges/weight", read.weights)
            if read.lengths is not None:
                self.set_array("edges/length", read.lengths)
            self.number_of_nodes = n_nodes
            self.number_of_regions = n_nodes
            if read.labels:
                self.nodes = [datamodel_module().Node(id=i, label=read.labels[i]) for i in range(n_nodes)]
            self.set_atlas_name(read.atlas)
        if read.observations:
            for measure, data in read.observations.items():
                self.set_array(measure, data)
            existing = list(self.observational_measures or [])
            self.observational_measures = existing + [m for m in read.observations if m not in existing]
        object.__setattr__(self, "_bids_dir", str(bids_dir))
        return self

    def to_bep017(self, output_dir: str | Path):
        """Export to BEP017-compatible per-measure files.

        Each template edge becomes a separate TSV + JSON sidecar.

        Parameters
        ----------
        output_dir : str or Path
            Output directory for BEP017 files.
        """
        from tvbo.specify.sources.converters import to_bep017

        to_bep017(self, output_dir)

    @property
    def bids_filename(self) -> str:
        """Generate BIDS-compliant filename using pybids build_path (§6.5).

        Reads entities directly from Network attributes — no YAML serialization round-trip needed.  Sensor networks (descriptor ``"sensors"``) use ``SENSOR_PATTERNS``; all others use ``RELMAT_PATTERNS``.

        Returns:
        -------
        str
            BIDS-compliant filename for this network.

        Examples:
        --------
        >>> net.bids_filename
        'tpl-MNI152NLin2009cAsym_..._desc-SCFC_relmat.h5'
        """
        from bids.layout.writing import build_path

        if getattr(self, "descriptor", None) in ("sensors", "projection"):
            from tvbo.specify.sources.converters import sensor_entities
            from tvbo.specify.sources.network_io import SENSOR_PATTERNS

            return build_path(sensor_entities(self), SENSOR_PATTERNS)

        from tvbo.specify.sources.converters import relmat_entities
        from tvbo.specify.sources.network_io import RELMAT_PATTERNS

        return build_path(relmat_entities(self), RELMAT_PATTERNS)
