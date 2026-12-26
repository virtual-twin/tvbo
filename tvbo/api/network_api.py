"""Network retrieval API — serves normative connectomes from the tvbo database.

Endpoints:
  GET /api/v1/networks              — list available networks (filterable)
  GET /api/v1/networks/{id}/sidecar — LinkML-valid YAML or JSON sidecar
  GET /api/v1/networks/{id}/data    — binary companion file (HDF5 or CSV)

See §12.8 of the tvbo HDF5 format proposal v0.7.
"""

import json

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response

from tvbo.explore.database import carries
from tvbo.explore.database.networks import NETWORK_DIR
from tvbo.specify.records import to_dict, to_yaml

router = APIRouter(prefix="/api/v1/networks", tags=["networks"])

# Networks are loaded from tvbo/explore/database/networks/ YAML files


def _index_networks() -> dict:
    """Build {id: Network} index from tvbo/explore/database/networks/ directory.

    Cached at startup. Metadata only — arrays are lazy.
    """
    from tvbo.specify.sources.network_io import load_network

    networks = {}
    if not NETWORK_DIR.exists():
        return networks
    for yaml_path in sorted(NETWORK_DIR.glob("*.yaml")):
        try:
            net = load_network(yaml_path)
            networks[yaml_path.stem] = net
        except Exception:
            continue  # skip malformed sidecars
    return networks


_NETWORKS: dict | None = None


def _get_networks() -> dict:
    global _NETWORKS
    if _NETWORKS is None:
        _NETWORKS = _index_networks()
    return _NETWORKS


@router.get("")
def list_networks(
    atlas: str | None = Query(None),
    tractogram: str | None = Query(None),
):
    """List the normative connectivity networks whose ids, their file stems, spell ``atlas-<atlas>`` and ``rec-<tractogram>`` exactly, for each filter given (:func:`~tvbo.explore.database.carries`, as :func:`tvbo.explore.database.networks.find_network_sidecar` matches), so a network whose stem spells no atlas answers no atlas filter and ``Lobar`` never matches ``Lobar8``."""
    asked = {key: value for key, value in (("atlas", atlas), ("rec", tractogram)) if value}
    result = []
    for net_id, net in _get_networks().items():
        if not carries(net_id, asked):
            continue
        # Extract atlas name
        parc = getattr(net, "parcellation", None)
        atlas_obj = getattr(parc, "atlas", None) if parc else None
        atlas_name = getattr(atlas_obj, "name", None) if atlas_obj else None

        # Extract tractogram name
        tract = getattr(net, "tractogram", None)
        tract_name = getattr(tract, "name", None) if tract else str(tract) if tract else None

        result.append(
            {
                "id": net_id,
                "label": getattr(net, "label", net_id),
                "atlas": atlas_name,
                "tractogram": tract_name,
                "number_of_nodes": getattr(net, "number_of_nodes", None),
                "descriptor": getattr(net, "descriptor", None),
                "bids_filename": getattr(net, "bids_filename", None),
            }
        )
    return result


@router.get("/{network_id}/sidecar")
def get_sidecar(network_id: str, format: str = Query("yaml")):
    """Download the network sidecar (YAML or JSON)."""
    net = _get_networks().get(network_id)
    if not net:
        raise HTTPException(404, f"Network '{network_id}' not found")

    if format == "json":
        content = json.dumps(to_dict(net), indent=2)
        return Response(content, media_type="application/json")
    else:
        content = to_yaml(net)
        return Response(content, media_type="application/yaml")


@router.get("/{network_id}/data")
def get_data(network_id: str, format: str = Query("h5")):
    """Download binary companion file (HDF5)."""
    net = _get_networks().get(network_id)
    if not net:
        raise HTTPException(404, f"Network '{network_id}' not found")

    # Serve existing HDF5 companion from tvbo/explore/database/networks/
    data_file = getattr(net, "data_file", None)
    if data_file:
        companion = NETWORK_DIR / data_file
        if companion.exists():
            media = "application/x-hdf5"
            return FileResponse(companion, media_type=media, filename=companion.name)

    raise HTTPException(404, f"No binary data for network '{network_id}'")
