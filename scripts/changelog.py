#!/usr/bin/env python3
"""Assemble ``CHANGELOG.md`` from the fragments in ``changelog.d/``, so that no two pull requests edit the same lines of it.

A change is described by a fragment of its own, ``changelog.d/<topic>.<section>.md``, whose section is one of :data:`SECTIONS` and whose every entry is one line starting ``- ``. ``preview`` prints the next release's section as it would be written, ``check`` refuses a fragment of another name or form, and ``release <version>`` writes that section into ``CHANGELOG.md`` under ``## <version> – <date>``, joining what the file still holds under ``## Unreleased``, and removes the fragments; ``scripts/release.sh`` runs it as part of the version bump.
"""

from __future__ import annotations

import argparse
import datetime
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "CHANGELOG.md"
FRAGMENTS = ROOT / "changelog.d"
SECTIONS = ("highlights", "added", "changed", "deprecated", "removed", "fixed", "security")
"""The sections a fragment files its entries under, in the order a release prints them: what a reader should know first, then those of Keep a Changelog."""
UNRELEASED = "## Unreleased"


def fragments(directory: Path = FRAGMENTS) -> list[Path]:
    """The fragment files of *directory*, every ``*.md`` but its ``README.md``, in name order."""
    return sorted(path for path in directory.glob("*.md") if path.name != "README.md")


def problems(directory: Path = FRAGMENTS) -> list[str]:
    """Why each malformed fragment of *directory* is refused: a name that is not ``<topic>.<section>.md`` with a section of :data:`SECTIONS`, no entry, or a line that does not open an entry with ``- ``."""
    found = []
    for path in fragments(directory):
        topic, _, section = path.stem.rpartition(".")
        if not topic or section not in SECTIONS:
            found.append(f"{path.name}: name it <topic>.<section>.md, the section one of {', '.join(SECTIONS)}")
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            found.append(f"{path.name}: holds no entry")
        found += [
            f"{path.name}: {line[:60]!r} is not an entry; each entry is one line starting '- '"
            for line in lines
            if not line.startswith("- ")
        ]
    return found


def _sections(text: str) -> dict[str, list[str]]:
    """The entries of a release section's *text*, by lower-cased ``### `` heading, in the order written."""
    out: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("### "):
            current = out.setdefault(line[4:].strip().lower(), [])
        elif line.strip() and current is not None:
            current.append(line)
    return out


def assemble(changelog: str, directory: Path = FRAGMENTS) -> dict[str, list[str]]:
    """The entries of the next release by section: those *changelog* holds under ``## Unreleased``, then each fragment's, in fragment name order.

    Raises:
        ValueError: A fragment is malformed (:func:`problems`).
    """
    refused = problems(directory)
    if refused:
        raise ValueError("malformed changelog fragments:\n  " + "\n  ".join(refused))
    match = re.search(rf"^{UNRELEASED}\n(.*?)(?=^## |\Z)", changelog, re.S | re.M)
    entries = _sections(match.group(1)) if match else {}
    for path in fragments(directory):
        section = path.stem.rpartition(".")[2]
        entries.setdefault(section, []).extend(line for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return entries


def render(entries: dict[str, list[str]], heading: str) -> str:
    """The release section *heading* over *entries*: :data:`SECTIONS` first in their order, then any other heading the file used, each with its entries."""
    order = [s for s in SECTIONS if entries.get(s)] + [s for s in entries if s not in SECTIONS and entries[s]]
    return f"{heading}\n\n" + "\n".join(f"### {s.capitalize()}\n" + "\n".join(entries[s]) + "\n" for s in order)


def release(version: str, date: str, changelog_path: Path = CHANGELOG, directory: Path = FRAGMENTS) -> None:
    """Write the next release into *changelog_path* as ``## <version> – <date>`` in place of ``## Unreleased``, above the earlier releases, and remove the fragments it took.

    Raises:
        ValueError: A fragment is malformed, or there is nothing to release.
    """
    text = changelog_path.read_text(encoding="utf-8")
    entries = assemble(text, directory)
    if not any(entries.values()):
        raise ValueError(f"nothing to release: no fragment in {directory} and no entry under {UNRELEASED}")
    rest = re.sub(rf"^{UNRELEASED}\n.*?(?=^## |\Z)", "", text, count=1, flags=re.S | re.M).lstrip("\n")
    changelog_path.write_text(render(entries, f"## {version} – {date}") + ("\n" + rest if rest else ""), encoding="utf-8")
    for path in fragments(directory):
        path.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preview", help="print the next release's section")
    commands.add_parser("check", help="refuse a malformed fragment")
    cut = commands.add_parser("release", help="write the release section and remove the fragments")
    cut.add_argument("version")
    cut.add_argument("--date", default=datetime.date.today().isoformat())
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            refused = problems()
            print("\n".join(refused) or f"{len(fragments())} fragment(s) well formed")
            return 1 if refused else 0
        if args.command == "preview":
            print(render(assemble(CHANGELOG.read_text(encoding="utf-8")), UNRELEASED), end="")
            return 0
        release(args.version, args.date)
        print(f"wrote {args.version} – {args.date} into {CHANGELOG.name}")
        return 0
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
