"""Runs a generated Julia program in this process, through juliacall (`tvbo.run.runtimes.juliacall`).

A program leaves what it recorded in ``recorded``, a dictionary with string keys (`tvbo.run.results.build`), and its Julia objects stay in ``Main`` for a caller to inspect.
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import Any

import numpy as np

from tvbo.run.runtimes.juliacall import eval_with_auto_install


def run(code: str, experiment, results_root=None, initial_conditions=None) -> dict[str, Any]:
    """What the program *code* records, run in the directory of the file *experiment* was read from, so a data file it names there is found."""
    source = getattr(experiment, "_source_file", None)
    with contextlib.chdir(Path(source).parent) if source else contextlib.nullcontext():
        evaluate(code)
        return _in_python(eval_with_auto_install("recorded"))


def evaluate(code: str) -> Any:
    """The value of the last expression of *code* in Julia's ``Main``, its plots left out and each package it loads installed where it is missing."""
    lines = [line for line in code.splitlines() if not line.lstrip().startswith(("using Plots", "plot("))]
    code = "\n".join(lines)
    for package in dict.fromkeys(re.findall(r"^\s*using (\w+)", code, re.MULTILINE)):
        eval_with_auto_install(f"using {package}")
    return eval_with_auto_install(code)


def _in_python(recorded) -> dict[str, Any]:
    """The Julia dictionary *recorded*, its arrays as NumPy's, its strings as Python's and any other object, such as the solution ``sol``, as it is."""
    from juliacall import ArrayValue, DictValue

    def converted(name, value):
        if name == "sol":
            return value
        if isinstance(value, DictValue):
            return _in_python(value)
        if isinstance(value, ArrayValue):
            array = np.asarray(value)
            return [str(item) for item in value] if array.dtype == object else np.array(array)
        return value

    return {str(name): converted(str(name), value) for name, value in recorded.items()}
