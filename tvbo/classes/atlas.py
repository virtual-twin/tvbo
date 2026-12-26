"""Runtime helpers for brain atlases and parcellation volumes.

Indexes the packaged atlas directory as a BIDS layout, exports the generated `BrainAtlas` class as `Atlas` — what an atlas does lives in :mod:`tvbo.specify.methods.atlas` — and defines helpers to build atlas metadata and to produce ranked (relabelled) parcellation volumes from FreeSurfer segmentations.
"""

try:
    import nibabel as nib
except ImportError:
    nib = None  # nibabel is optional (neuroimaging data support)

from bids.layout import BIDSLayout

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(x, **kwargs):
        """No-op ``tqdm`` fallback used when the package is unavailable."""
        return x  # No-op if tqdm not available


from tvbo.specify import datamodel as tvbo_datamodel
from tvbo.explore.database import DATABASE_ROOT

atlas_data = BIDSLayout(
    DATABASE_ROOT / "atlases",
    validate=False,
    is_derivative=True,
)

aseg_gm_regions = [
    "left-thalamus",
    "left-caudate",
    "left-putamen",
    "left-pallidum",
    "left-hippocampus",
    "left-amygdala",
    "left-accumbens-area",
    "left-cerebellum-cortex",
    "left-ventraldc",
    "right-thalamus",
    "right-caudate",
    "right-putamen",
    "right-pallidum",
    "right-hippocampus",
    "right-amygdala",
    "right-accumbens-area",
    "right-cerebellum-cortex",
    "right-ventraldc",
    "brain-stem",
]

Atlas = tvbo_datamodel.BrainAtlas
"""The generated class itself. What an atlas does lives in :mod:`tvbo.specify.methods.atlas`; ``Atlas.of(name)`` is the constructor that also reads the atlas's own files, which plain construction deliberately does not."""
