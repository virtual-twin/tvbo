"""``tvbo doctor`` — check the installed frameworks still provide every name TVBO's generated code reaches."""

from __future__ import annotations

import typer

from tvbo.cli import _common
from tvbo.common.names import known_names


def doctor(
    tool: list[str] = typer.Option([], "--tool", "-t", help=f"Check only this software entry. {_common.SEVERAL}"),
    strict: bool = typer.Option(False, "--strict", help="Fail on a deprecated name too, as the weekly drift job does."),
) -> None:
    """Resolve each software entry's `interfaces:` against the installed package, and exit non-zero on a name it no longer provides.

    A recorded keyword the callee no longer declares counts as missing even when the callee takes `**kwargs`: the call still runs, but the keyword is no longer the parameter it was recorded as. A name the installed version documents as deprecated is reported, with its replacement; it fails the check only under `--strict`, since the generated code still runs. A package that is not installed, or is a Julia package, is reported as unchecked.
    """
    from tvbo.generate.inventory import ABSORBED, CALL, MISSING, UNCHECKED, EmittedSymbol, resolve, software_entries

    failed = False
    checkable = {record["name"]: record for _, record in software_entries() if record.get("interfaces")}
    for name in (
        known_names(tool, checkable.keys(), "software entry with recorded interfaces", typer.BadParameter) or checkable
    ):
        record = checkable[name]
        interfaces = record["interfaces"]
        counts = {"present": 0, "deprecated": 0, "missing": 0, "unchecked": 0}
        lines, versions = [], set()
        modules = record.get("modules") or []
        for interface in interfaces:
            head = interface.split("(")[0].split(".")[0]
            resolution = resolve(EmittedSymbol(head if head in modules else "|".join(modules), interface, CALL))
            versions.add(resolution.version)
            if resolution.status in (MISSING, ABSORBED):
                counts["missing"] += 1
                failed = True
                lines.append(f"  missing     {interface}: {resolution.detail}")
            elif resolution.status == UNCHECKED:
                counts["unchecked"] += 1
            elif resolution.deprecated:
                counts["deprecated"] += 1
                failed = failed or strict
                replacement = f", use `{resolution.replaced_by}`" if resolution.replaced_by else ""
                lines.append(f"  deprecated  {interface}{replacement}")
            else:
                counts["present"] += 1
        checked = {str(recorded.get("checked_version")) for recorded in interfaces.values() if recorded.get("checked_version")}
        installed = ", ".join(sorted(v for v in versions if v))
        summary = ", ".join(f"{n} {status}" for status, n in counts.items() if n)
        against = ", ".join(sorted(checked)) or "none"
        state = f"installed {installed}, recorded against {against}" if installed else "not reachable from Python"
        typer.echo(f"{name} ({state}): {summary}")
        for line in lines:
            typer.echo(line)
    if failed:
        raise typer.Exit(code=1)
