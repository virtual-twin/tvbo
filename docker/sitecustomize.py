"""Site-wide start-up of the image's Python, which runs however the container is started: `singularity exec`, `apptainer exec` and `docker run --entrypoint` skip the entrypoint.

Without an NVIDIA card the version check of JAX's CUDA plugin ends in a long error before JAX falls back to the CPU, so it is switched off where neither device file of a card exists. `/dev/dxg` is the card under Windows.
"""

import os

if not any(map(os.path.exists, ("/dev/nvidiactl", "/dev/dxg"))):
    os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")
