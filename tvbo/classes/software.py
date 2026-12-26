#
# Module: software.py
#
# Author: Leon Martin
# Copyright © 2024 Charité Universitätsmedizin Berlin.
# Licensed under the EUPL-1.2
#
"""The public import location for ``SimulationTool`` and for ``Backend``, one way TVBO runs or emits an experiment through a tool.

The classes are the generated ones; what they do lives in :mod:`tvbo.specify.methods.software`, attached to the generated classes, so an entry answers the same questions however it was built.

Examples:
    ```python
    from tvbo.classes.software import Backend, SimulationTool

    lems = SimulationTool.for_format("neuroml")  # the LEMS record
    lems.dimension_of("mV"), lems.symbol_of("Hz")  # ("voltage", "per_s")
    Backend.of("nd").key  # "networkdynamics"
    ```
"""

from __future__ import annotations

from tvbo.specify import datamodel as tvbo_datamodel

SimulationTool = tvbo_datamodel.SimulationTool
Backend = tvbo_datamodel.Backend
