"""Reads and writes a parcellated connectivity matrix as CIFTI-2."""

import numpy as np

PCONN_SUFFIX = ".pconn.nii"
"""The suffix of a CIFTI-2 parcellated connectivity file, a matrix with a named parcel for each row and each column."""


def is_pconn(path) -> bool:
    """Whether *path* names a CIFTI-2 parcellated connectivity file."""
    return isinstance(path, str) and path.lower().endswith(PCONN_SUFFIX)


def _cifti():
    """The ``nibabel`` module, which reads and writes CIFTI-2 files."""
    try:
        import nibabel
    except ImportError as exc:
        raise ImportError(
            f"A CIFTI-2 file ({PCONN_SUFFIX}) is read and written with nibabel. Install it with: pip install nibabel"
        ) from exc
    return nibabel


def write_pconn(path, matrix, labels) -> None:
    """Write the dense node-by-node *matrix* to *path* as a CIFTI-2 parcellated connectivity file whose rows and columns are the parcels *labels* name, at the matrix's own dtype.

    A parcel is named and maps to no vertex and no voxel: the file states which node a row is, and the atlas of the network states where that node lies.
    """
    nibabel = _cifti()
    matrix = np.asarray(matrix)
    nowhere = [np.zeros((0, 3), dtype=int)] * len(labels)
    parcels = nibabel.cifti2.ParcelsAxis(list(labels), nowhere, [{}] * len(labels), nvertices={})
    image = nibabel.Cifti2Image(matrix, header=(parcels, parcels))
    image.nifti_header.set_data_dtype(matrix.dtype)
    image.nifti_header.set_intent("ConnParcels")
    nibabel.save(image, str(path))


def _pconn_parcels(image, path) -> list[list[str]]:
    """The parcel names of the rows and of the columns of the CIFTI-2 *image* read from *path*; a file with any other kind of row or column is refused."""
    axes = [image.header.get_axis(index) for index in range(image.ndim)]
    if len(axes) != 2 or not all(isinstance(axis, _cifti().cifti2.ParcelsAxis) for axis in axes):
        kinds = ", ".join(type(axis).__name__ for axis in axes)
        raise ValueError(
            f"{path} is no parcellated connectivity matrix: its axes are {kinds}, and a {PCONN_SUFFIX} file has parcels on both."
        )
    return [[str(name) for name in axis.name] for axis in axes]


def read_pconn(path, labels=None):
    """The matrix of the CIFTI-2 parcellated connectivity file at *path*, at the file's dtype.

    With *labels*, the labels of the nodes of the network that reads it, the matrix comes back with a row and a column for each node in that order: as stored when the file names its parcels so, reordered when it names each label once in another order, and refused otherwise, naming the labels the file lacks and those only it has.
    """
    image = _cifti().load(str(path))
    parcels = _pconn_parcels(image, path)
    matrix = np.asarray(image.dataobj)
    if labels is None:
        return matrix
    labels = [str(label) for label in labels]
    for axis, names in enumerate(parcels):
        if names == labels:
            continue
        if sorted(names) != sorted(labels) or len(set(names)) != len(names):
            lacking, foreign = sorted(set(labels) - set(names)), sorted(set(names) - set(labels))
            raise ValueError(
                f"{path} names {len(names)} parcels that are not the {len(labels)} nodes of the network reading it, each once: it lacks {lacking[:5]} and has {foreign[:5]} beside them."
            )
        position = {name: index for index, name in enumerate(names)}
        matrix = np.take(matrix, [position[label] for label in labels], axis=axis)
    return matrix


def pconn_info(path) -> tuple:
    """The shape and the dtype of the matrix in the CIFTI-2 file at *path*, from its header."""
    image = _cifti().load(str(path))
    return tuple(image.shape), np.dtype(image.get_data_dtype())
