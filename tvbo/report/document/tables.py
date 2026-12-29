"""Markdown tables that keep their columns readable at any width."""

import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

from tvbo.report.document.values import slug

_EMPTY_MARKERS = {"", "—", "-", "None", "nan"}


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


_RULE_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")


_CELL_SPLIT_RE = re.compile(r"(?<!\\)\|")


_MATHRM_RE = re.compile(r"\\mathrm\{([^}]*)\}")


_CMD_RE = re.compile(r"\\[a-zA-Z]+")


_MARKUP_RE = re.compile(r"[{}\\_^$]")


_WORD_RE = re.compile(r"\$[^$]*\$|[_-]*[^\s_-]+[_-]*|[_-]+")


_BAR_RE = re.compile(r"(\$[^$]*\$|`[^`]*`)|(?<!\\)\|")


_WIDE_RE = re.compile(r"[A-Zmw]")


_LINE, _GAP = 96, 2.4
"""The digits one line of a table and the gap between two of its columns hold, at the size and margins the study templates set."""


_RULE = 3
"""The characters of the shortest rule pandoc reads as one, aligned to both sides."""


_BREAK_RE = re.compile(r"\s*\n\s*")


_LINK_RE = re.compile(r"(?<!!)\[([^\[\]]*)\]\([^()\s]*\)")


def _visual_width(cell: Any) -> int:
    r"""Approximate the *rendered* character width of a markdown/LaTeX cell.

    A cell like ``$\\mathrm{s}$`` renders as a single ``s``, so its raw source length badly over-states how wide it is on the page. This strips the math delimiters, ``\\mathrm`` wrappers and control sequences so column sizing tracks what the reader sees, not the LaTeX source length.
    """
    s = _MATHRM_RE.sub(r"\1", str(cell))
    s = _CMD_RE.sub("x", s)
    s = _MARKUP_RE.sub("", s)
    return max(len(s.strip()), 1)


def _bars_kept(cell: str) -> str:
    """*cell* with its bars escaped, so that none ends it. A formula and a code span keep theirs, since pandoc reads each as one piece."""
    return _BAR_RE.sub(lambda found: found[1] or r"\|", cell)


def _longest_word(cell: Any, cap: int) -> int:
    """The width, in digits, of the longest piece of a cell that a line cannot break, at most *cap*: a formula, or a word, which ends at a space or after an underscore or hyphen. A capital or an m or w is half as wide again as a digit, and a word counts for at most half the *cap*, so that one long name does not take the line from the texts beside it."""
    return max(
        (
            min(_visual_width(word) + math.ceil(len(_WIDE_RE.findall(word)) / 2), cap if word.startswith("$") else cap // 2)
            for word in _WORD_RE.findall(str(cell))
        ),
        default=1,
    )


def _column_widths(columns: Sequence[Sequence[str]], cap: int, floor: int) -> list[int]:
    """The characters of each column's rule, from which pandoc takes its share of the PDF's line, less the gaps between the columns.

    A column asks for its widest cell, clamped to ``[floor, cap]``, and for no less than its longest word, below which its cells run into the next column. Where the columns together ask for more than the line holds, each keeps its longest word, and what is left goes to them in proportion to what they still ask for. A link is as wide as its text.
    """
    columns = [[_LINK_RE.sub(r"\1", str(cell)) for cell in column] for column in columns]
    line = _LINE - math.ceil(_GAP * (len(columns) - 1))
    kept = [max(_RULE, *(_longest_word(cell, cap) for cell in column)) for column in columns]
    asked = [max(floor, keep, min(max(map(_visual_width, column)), cap)) for column, keep in zip(columns, kept, strict=True)]
    if sum(asked) <= line:
        return asked
    wanting = [ask - keep for ask, keep in zip(asked, kept, strict=True)]
    share = max(line - sum(kept), 0) / (sum(wanting) or 1)
    return [keep + round(share * want) for keep, want in zip(kept, wanting, strict=True)]


def _as_prose(headers: Sequence[str], rows: Sequence[Sequence[str]], keep: Sequence[int]) -> str:
    """A grid too small to earn a float, written as a sentence.

    One surviving column is a list of its own values (the caller's heading already says what they are). Otherwise each row reads ``Header value``, fields separated by commas and rows by semicolons, so the sentence carries its own column names and needs no caption to be understood.
    """
    if not keep:
        return ""
    if len(keep) == 1:
        return ", ".join(r[keep[0]] for r in rows if r[keep[0]] not in _EMPTY_MARKERS)

    def _clause(row):
        """``Exp 50 (Duration: 2000 ms)``: the first column names the subject."""
        subject = f"{headers[keep[0]]} {row[keep[0]]}".strip()
        rest = ", ".join(f"{headers[j]}: {row[j]}" for j in keep[1:] if row[j] not in _EMPTY_MARKERS)
        return f"{subject} ({rest})" if rest else subject

    return "; ".join(_clause(r) for r in rows) + "."


def md_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    aligns: Sequence[str] | None = None,
    empty: str = "",
    col_cap: int = 44,
    col_floor: int = 9,
) -> str:
    """Render a GitHub-markdown table, omitting columns with no data.

    A column is dropped when every one of its data cells is empty (blank, ``None``, or one of the placeholder markers). Kept columns render their empty cells as ``empty`` (blank by default — no ``—`` placeholder). This keeps auto-generated report tables narrow: a parameter set with no ``default``/``domain``/``flags`` values shows only the columns that carry information.

    Once the drop leaves fewer than two columns there is no table left to render, and what survives is written as a list of its values: a one-column float spends a number and a caption restating the heading above it. Collapsing a grid that still *has* columns is a different call — it needs the caller's subject and keying to read as a sentence — and is opt-in through [`table_or_prose`](#tvbo.report.document.tables.table_or_prose). [`read_md_tables`](#tvbo.report.document.tables.read_md_tables) is this function's inverse for everything it renders as a table.

    Args:
        headers: Column titles.
        rows: One sequence of cell values per row.
        aligns: Per-column alignment, ``'l'``/``'r'``/``'c'``; defaults to left.
        empty: Placeholder rendered for an empty cell in a kept column.
        col_cap: Width above which a column stops earning more of the page.
        col_floor: Width below which a column stops giving it up, while the columns fit the line; past it, a column keeps the width of its longest word.

    Returns:
        The markdown table — header, rule, and body rows — or the surviving column's values as a list when fewer than two columns carry data.
    """
    n = len(headers)
    norm = [[_bars_kept(_BREAK_RE.sub(" ", "" if c is None else str(c))).strip() for c in row] for row in rows]

    def _blank(cell: str) -> bool:
        return cell in _EMPTY_MARKERS

    keep = [j for j in range(n) if any(not _blank(r[j]) for r in norm)] if norm else list(range(n))
    if len(keep) < 2:
        return _as_prose(headers, norm, keep)

    aligns = list(aligns) if aligns else ["l"] * n

    widths = dict(
        zip(keep, _column_widths([[headers[j], *(r[j] for r in norm)] for j in keep], col_cap, col_floor), strict=True)
    )

    def _sep(j):
        width = widths[j]
        a = aligns[j] if j < len(aligns) else "l"
        if a == "r":
            return "-" * (width - 1) + ":"
        if a == "c":
            return ":" + "-" * (width - 2) + ":"
        return ":" + "-" * (width - 1)

    head = "| " + " | ".join(headers[j] for j in keep) + " |"
    sep = "|" + "|".join(_sep(j) for j in keep) + "|"
    body = "\n".join("| " + " | ".join((r[j] if not _blank(r[j]) else empty) for j in keep) + " |" for r in norm)
    return "\n".join([head, sep] + ([body] if body else []))


def table_or_prose(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    aligns: Sequence[str] | None = None,
    min_cells: int = 3,
    **kwargs,
) -> str:
    """Render a grid as a table, or as a sentence when it is too small to earn a float.

    A numbered, captioned table announces to the reader that something has to be looked up, and journals cap how many a paper may carry; a table holding two numbers spends that budget on nothing. The threshold is `min_cells` values outside the key column, and at least two rows — so a single declared event stops being a one-row float, and two experiments differing only in duration become a clause. Anything larger stays a table.

    Opt-in, because a multi-column sentence reads correctly only where the first column names a subject. A parameter block, a state-variable list or a scorecard has no such subject and stays a table however few rows it has — call `md_table` for those, which still declines to render a grid down to a single column.

    Args:
        headers: Column titles; the first names the subject of each clause.
        rows: One sequence of cell values per row.
        aligns: Per-column alignment; ignored on the prose path.
        min_cells: Values outside the first column below which the grid is prose.
        **kwargs: Forwarded to `md_table` when the grid stays a table.

    Returns:
        A markdown table, or a sentence when the grid falls under the threshold.
    """
    n = len(headers)
    norm = [[("" if c is None else str(c)).strip() for c in row] for row in rows]
    keep = [j for j in range(n) if any(r[j] not in _EMPTY_MARKERS for r in norm)] if norm else list(range(n))
    if norm and (len(norm) < 2 or len(norm) * (len(keep) - 1) < min_cells):
        return _as_prose(headers, norm, keep)
    return md_table(headers, rows, aligns=aligns, **kwargs)


class MarkdownTable(NamedTuple):
    """One parsed markdown table, tagged with the heading it appeared under."""

    section: str
    headers: list[str]
    rows: list[dict]


def row_cells(line: str) -> list[str]:
    r"""A table row's cells, honouring ``\\|`` escapes inside a cell."""
    parts = _CELL_SPLIT_RE.split(line.strip())
    if parts and not parts[0].strip():
        parts = parts[1:]
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    return [p.strip().replace("\\|", "|") for p in parts]


def read_md_tables(source) -> list[MarkdownTable]:
    """Read the GitHub-markdown tables out of a document — the inverse of `md_table`.

    Lets a report *compute* from a hand-maintained analysis file (a replication's `targets.md`, a divergence register) instead of restating its contents in prose, so the two can never disagree.

    Args:
        source: A path to a markdown file, or the markdown text itself.

    Returns:
        One `MarkdownTable` per table found, each row a `{header: cell}` dict and each table tagged with the nearest preceding heading.
    """
    text = source
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() in (".md", ".markdown", ".qmd") and path.exists():
            text = path.read_text(encoding="utf-8")

    lines = str(text).splitlines()
    tables: list[MarkdownTable] = []
    section = ""
    i = 0
    while i < len(lines):
        heading = _HEADING_RE.match(lines[i])
        if heading:
            section = heading.group(2).strip()
            i += 1
            continue
        is_header = lines[i].lstrip().startswith("|") and i + 1 < len(lines) and _RULE_RE.match(lines[i + 1].strip())
        if not is_header:
            i += 1
            continue
        headers = row_cells(lines[i])
        rows = []
        i += 2
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            cells = row_cells(lines[i])
            rows.append({h: (cells[j] if j < len(cells) else "") for j, h in enumerate(headers)})
            i += 1
        tables.append(MarkdownTable(section, headers, rows))
    return tables


def captioned(table, caption, anchor, format="markdown", anchors=None):
    """A table with its caption and cross-reference anchor attached.

    An uncaptioned table is a wall of numbers, and in LaTeX it still steps the table counter — which is why a Methods section that emitted thirty anonymous tables pushed the first captioned table in Results out to "Table 34". Captioning them removes the need for the counter reset rather than working around it.

    Pass ``anchors`` (the report's :class:`Equations`) so tables share the equations' anchor namespace and a repeated model name cannot mint the same ``#tbl-`` twice.

    Input that is not a table — what `table_or_prose` and `md_table` return for a grid with no float left in it — takes the caption as a lead-in sentence instead of a numbered label below, since numbering a float the reader cannot see would announce a table LaTeX never typeset. The caption still has to be *said*: the observations one carries every sampling setting the rows agree on, lifted out of the grid, so dropping it took those settings out of the report entirely.
    """
    text = str(table).strip()
    if not text:
        return ""
    if not text.startswith("|"):
        return f"{caption}\n\n{text}\n"
    if format != "qmd":
        return f"{table}\n\n**Table.** {caption}\n"
    label = f"tbl-{slug(anchor)}"
    label = anchors.unique_anchor(label) if anchors is not None else label
    return f"{table}\n\n: {caption} {{#{label}}}\n"
