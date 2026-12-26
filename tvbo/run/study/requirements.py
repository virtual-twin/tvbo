"""Checks that the packages a run declares are installed before it starts."""

from __future__ import annotations

import shlex
from contextlib import contextmanager
from contextvars import ContextVar

from tvbo.run.study.errors import StudyRunError
from tvbo.run.workflow.requirements import unmet_requirements


def require_declared(*owners) -> None:
    """Refuse, before anything runs, a run of *owners* whose environments declare a ``pypi`` package this interpreter lacks or holds at a version they exclude, naming each and the command that installs them. Each owner is an experiment run on its own or a study holding only what the run runs (:func:`_running`), so a package of an experiment, analysis or sub-study the run leaves out is not asked for.

    Raises:
        StudyRunError: A declared package is missing or at an excluded version.
    """
    unmet = unmet_requirements(*owners)
    if unmet:
        listed = ", ".join(f"{spec} ({why})" for spec, why in unmet)
        install = " ".join(shlex.quote(spec) for spec, _ in unmet)
        raise StudyRunError(
            f"this environment lacks packages the spec declares: {listed}. Install them with `pip install {install}`, or pass `--container` an image that holds them."
        )


_DECLARED_CHECKED: ContextVar[bool] = ContextVar("tvbo_declared_checked", default=False)


@contextmanager
def declared_checked(*owners):
    """The scope of a run of *owners*, whose declared packages are checked on entry (:func:`require_declared`) unless a run enclosing it checked its own; nothing run inside asks again, since a study's ``workflow`` may replace the packages one of its experiments declares (:func:`tvbo.run.workflow.requirements.required`)."""
    if _DECLARED_CHECKED.get():
        yield
        return
    require_declared(*owners)
    token = _DECLARED_CHECKED.set(True)
    try:
        yield
    finally:
        _DECLARED_CHECKED.reset(token)
