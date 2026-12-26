"""Runs a generated Python program in this process.

A program is a module that defines ``run_experiment``, whose parameters say what it is handed (`tvbo.run.inputs`) and whose return value is the recording a result is built from (`tvbo.run.results.build`).
"""

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any

from tvbo.run.inputs import handed
from tvbo.specify.pytree import Bunch


def load(code: str) -> Bunch:
    """The names *code* defines, executed as a module of its own and not as a script. The module is registered while it executes, since a dataclass looks up the module it is defined in."""
    program = ModuleType("tvbo_program")
    sys.modules[program.__name__] = program
    try:
        exec(code, vars(program))
    finally:
        del sys.modules[program.__name__]
    return Bunch(**vars(program))


def run(code: str, experiment, results_root=None, initial_conditions=None, **options) -> dict[str, Any]:
    """What the program *code* records of *experiment*, handed the inputs it names (`tvbo.run.inputs.handed`) and *options*, which win over them."""
    run_experiment = load(code).run_experiment
    return run_experiment(**{**handed(run_experiment, experiment, results_root, initial_conditions, **options), **options})
