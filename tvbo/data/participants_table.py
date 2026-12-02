"""The table with one row per subject under ``participant_id``, the BIDS participants and phenotype layout: its suffixes, its missing cells, its rows and a numeric column of it."""

from __future__ import annotations

from pathlib import Path

TABLE_DELIMITERS = {".tsv": "\t", ".csv": ","}
"""File suffixes read as a table with one row per subject under ``participant_id`` (the BIDS participants and phenotype layout), each with the delimiter its cells are split by."""

TABLE_SUFFIXES = tuple(TABLE_DELIMITERS)

MISSING_CELLS = ("", "n/a", "na", "nan")
"""What a table cell without a value reads as, compared case-insensitively; ``n/a`` is the BIDS spelling."""


def read_table(path: Path) -> tuple[list[str], list[tuple[int, str, list[str]]]]:
    """The header of the table at *path* and its rows as ``(row number, participant, cells)``, the participant without its ``sub-`` prefix.

    The delimiter follows the suffix (:data:`TABLE_DELIMITERS`), a leading byte-order mark is dropped, a row whose cells are all empty is skipped, and rows are numbered as the file numbers them, the header being row 1. The table has to carry a ``participant_id`` column, and a row with a value but no participant raises with its number.
    """
    import csv

    with open(path, newline="", encoding="utf-8-sig") as handle:
        numbered = [
            (number, row)
            for number, row in enumerate(csv.reader(handle, delimiter=TABLE_DELIMITERS[path.suffix.lower()]), start=1)
            if any(cell.strip() for cell in row)
        ]
    header = [cell.strip() for cell in numbered[0][1]] if numbered else []
    if "participant_id" not in header:
        raise ValueError(
            f"{path.name} is read as a participants table and has no `participant_id` column (columns: {header or 'none'})."
        )
    column, rows = header.index("participant_id"), []
    for number, row in numbered[1:]:
        participant = row[column].strip() if len(row) > column else ""
        if not participant:
            raise ValueError(f"{path.name}, row {number} names no participant.")
        rows.append((number, participant.removeprefix("sub-"), row))
    return header, rows


def table_column(path: Path, header: list[str], rows: list, measure: str) -> list[float]:
    """The values of column *measure* of the table :func:`read_table` read from *path*, one per row. A cell without a value (:data:`MISSING_CELLS`) is NaN, and no error repeats a row."""
    import math

    if measure not in header:
        raise ValueError(f"{path.name} has no column {measure!r} (columns: {[c for c in header if c != 'participant_id']}).")
    where, values = header.index(measure), []
    for number, _, row in rows:
        cell = row[where].strip() if len(row) > where else ""
        try:
            values.append(math.nan if cell.lower() in MISSING_CELLS else float(cell))
        except ValueError:
            raise ValueError(f"{path.name}, row {number}: column {measure!r} holds a value that is not a number.") from None
    return values
