"""The package is six stages in one order, and a stage imports only from those before it.

What a record or a result offers its user, `experiment.run()` or `result.plot()`, calls a later stage from inside a method, which `SHORTCUTS` allows. Every other import against the order is one of `EXCEPTIONS`, with the reason it stands.
"""

import ast
from pathlib import Path

import pytest

import tvbo

ROOT = Path(tvbo.__file__).parent
STAGES = ("common", "explore", "specify", "generate", "run", "report", "share")
BESIDE = {"api", "cli", "skills"}
SHORTCUTS = ("specify/methods/", "run/results/")
EXCEPTIONS = {
    ("explore/platform.py", "specify"): "the platform client returns the records it loads",
    ("generate/formats/builtin.py", "share"): "the registry names every format, and openMINDS is written by its own module",
    ("run/study/run.py", "report"): "a study's run draws its figures last",
    **dict.fromkeys(
        [(f"run/workflow/kit/{part}.py", "report") for part in ("analyses", "frozen", "study", "written")],
        "a study's kit draws its figures last",
    ),
}


def _imports(path: Path):
    """The stage each import of *path* names and whether it is made only when it is needed, inside a function or for the type checker."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    late = [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        or isinstance(n, ast.If)
        and ast.unparse(n.test) == "TYPE_CHECKING"
    ]
    inside = {id(n) for block in late for n in ast.walk(block)}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "tvbo":
            names = [f"{node.module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names if alias.name.startswith("tvbo.")]
        else:
            continue
        for name in names:
            yield (name.split(".") + [""])[1], id(node) in inside, node.lineno


def _against_the_order():
    for path in sorted(ROOT.rglob("*.py")):
        file = path.relative_to(ROOT).as_posix()
        stage = file.split("/")[0]
        if stage in STAGES:
            for target, inside, line in _imports(path):
                if target in STAGES and STAGES.index(target) > STAGES.index(stage):
                    yield file, target, inside, line


FOUND = list(_against_the_order())


def test_a_stage_imports_only_from_the_stages_before_it():
    refused = [
        f"{file}:{line} imports from tvbo.{target}"
        for file, target, inside, line in FOUND
        if not inside or not (file.startswith(SHORTCUTS) or (file, target) in EXCEPTIONS)
    ]
    assert not refused, "\n".join(refused)


def test_no_stage_imports_the_command_line_or_the_service():
    """`tvbo.cli`, `tvbo.api` and `tvbo.skills` call the stages, never the other way round."""
    called = [
        f"{path.relative_to(ROOT)}:{line} imports from tvbo.{target}"
        for stage in STAGES
        for path in sorted((ROOT / stage).rglob("*.py"))
        for target, _, line in _imports(path)
        if target in BESIDE
    ]
    assert not called, "\n".join(called)


@pytest.mark.parametrize(("file", "target"), sorted(EXCEPTIONS))
def test_every_exception_is_still_needed(file, target):
    assert (file, target) in {(f, t) for f, t, _, _ in FOUND}


def test_every_module_is_in_a_stage_or_stands_beside_them():
    found = {p.name for p in ROOT.iterdir() if (p / "__init__.py").is_file()}
    assert found - set(STAGES) == BESIDE & found
