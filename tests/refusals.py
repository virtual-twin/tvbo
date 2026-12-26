"""What a refusal says, whether it is raised as itself or wrapped by a record's validation, and which backends must refuse a capability: those whose records do not list it."""

import re

import pytest
from pydantic import ValidationError


def said(error: BaseException) -> str:
    """The message *error* carries: the one error a record's validation wraps, or *error*'s own."""
    if isinstance(error, ValidationError) and error.error_count() == 1 and "error" in error.errors()[0].get("ctx", {}):
        return str(error.errors()[0]["ctx"]["error"])
    return str(error)


def lacking(capability: str) -> list[str]:
    """The keys of the backends whose records do not list *capability*, in the order `Backend.every` gives."""
    from tvbo.specify.datamodel import Backend

    return [backend.key for backend in Backend.every() if capability not in backend.supports]


def listing(capability: str) -> list[str]:
    """The keys of the backends whose records list *capability*, in the order `Backend.every` gives."""
    from tvbo.specify.datamodel import Backend

    return [backend.key for backend in Backend.every() if capability in backend.supports]


def per_backend(cases: dict, select) -> list[tuple[str, str]]:
    """``(case, backend)`` for each case of *cases*, whose value leads with the capability it needs, and each backend *select* (`lacking` or `listing`) gives for that capability."""
    return [(case, backend) for case, (capability, *_) in cases.items() for backend in select(capability)]


def reach(experiment, backend: str):
    """Render *experiment* on *backend* where a format renders that backend's code, else run it: the first public path on which the backend meets the capability check."""
    from tvbo.generate import formats as registry

    if any(fmt.key == backend and fmt.integrates for fmt in registry.list_formats()):
        return experiment.render_code(backend)
    return experiment.run(backend)


def refuses(build, backend: str, capability: str, needs: str) -> None:
    """The experiment *build* returns is refused on *backend* for *capability*, the refusal naming the backend, what needs the capability (matched by the pattern *needs*) and, as the remedy, the backends whose records list it."""
    with pytest.raises(NotImplementedError) as refused:
        reach(build(), backend)
    message = str(refused.value)
    assert message.startswith(f"the {backend} backend does not support "), message
    clause = re.search(rf"\b{capability}, needed by (.*?) \(backends that support it: ([^)]*)\)", message)
    assert clause, message
    assert re.search(needs, clause[1]), clause[1]
    assert clause[2] == (", ".join(listing(capability)) or "none")
