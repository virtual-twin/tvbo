"""The public import location for ``Phenotype``.

A cohort's per-subject phenotype scores (cognitive, clinical, behavioral, demographic, physiological, derived) for multi-subject studies that correlate simulated quantities with empirical measurements. What a phenotype does — the companion file beside its YAML descriptor, h5 or BIDS ``.tsv``, one measure or one subject answered for — lives in :mod:`tvbo.specify.methods.phenotype`, attached where the class is generated.
"""

from tvbo.specify.datamodel import pydantic as tvbo_datamodel

Phenotype = tvbo_datamodel.Phenotype
