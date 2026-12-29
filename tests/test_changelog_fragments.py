"""The changelog is assembled from ``changelog.d/`` fragments at release (``scripts/changelog.py``), and every fragment in the tree is well formed."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("changelog", ROOT / "scripts" / "changelog.py")
changelog = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(changelog)

HISTORY = (
    "## Unreleased\n\n### Fixed\n- **Already under Unreleased.**\n\n## 0.9.2 – 2026-12-03\n\n### Added\n- **Released.**\n"
)


def _write(directory: Path, name: str, text: str) -> None:
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(text, encoding="utf-8")


def test_every_fragment_in_the_tree_is_well_formed():
    assert changelog.problems() == []


def test_a_release_joins_the_unreleased_entries_and_the_fragments_in_section_order(tmp_path):
    path, fragments = tmp_path / "CHANGELOG.md", tmp_path / "changelog.d"
    path.write_text(HISTORY, encoding="utf-8")
    _write(fragments, "b-topic.fixed.md", "- **Second fix.**\n")
    _write(fragments, "a-topic.fixed.md", "- **First fix.**\n")
    _write(fragments, "a-topic.added.md", "- **New.**\n")
    _write(fragments, "z-topic.highlights.md", "- **First to read.**\n")
    _write(fragments, "README.md", "# not a fragment\n")
    changelog.release("0.9.3", "2026-12-10", path, fragments)
    assert path.read_text(encoding="utf-8") == (
        "## 0.9.3 – 2026-12-10\n\n### Highlights\n- **First to read.**\n\n### Added\n- **New.**\n\n### Fixed\n- **Already under Unreleased.**\n- **First fix.**\n- **Second fix.**\n"
        "\n## 0.9.2 – 2026-12-03\n\n### Added\n- **Released.**\n"
    )
    assert [p.name for p in fragments.iterdir()] == ["README.md"]


@pytest.mark.parametrize(
    ("name", "text", "why"),
    [
        ("topic.improved.md", "- **x**\n", "<topic>.<section>.md"),
        ("fixed.md", "- **x**\n", "<topic>.<section>.md"),
        ("topic.fixed.md", "\n", "holds no entry"),
        ("topic.fixed.md", "- **x** wrapped\n  onto a second line\n", "is not an entry"),
    ],
    ids=["unknown-section", "no-topic", "empty", "wrapped"],
)
def test_a_malformed_fragment_is_refused_and_nothing_is_written(tmp_path, name, text, why):
    path, fragments = tmp_path / "CHANGELOG.md", tmp_path / "changelog.d"
    path.write_text(HISTORY, encoding="utf-8")
    _write(fragments, name, text)
    with pytest.raises(ValueError, match="malformed") as refused:
        changelog.release("0.9.3", "2026-12-10", path, fragments)
    assert why in str(refused.value)
    assert path.read_text(encoding="utf-8") == HISTORY and (fragments / name).exists()


def test_a_release_with_nothing_to_release_is_refused(tmp_path):
    path = tmp_path / "CHANGELOG.md"
    path.write_text("## 0.9.2 – 2026-12-03\n\n### Added\n- **Released.**\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nothing to release"):
        changelog.release("0.9.3", "2026-12-10", path, tmp_path / "changelog.d")
