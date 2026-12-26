"""Render every curated recipe on every export format and compare the output of two trees.

`render` writes one file per case into a directory, from whichever tvbo is importable; `compare` reports the cases whose files differ between two such directories. A refactoring commit that claims to change no behaviour is checked by rendering the tree before it and the tree after it and comparing.

A case is a recipe and a format. The recipes are every experiment under `tvbo/explore/database/experiments` and `docs`, every experiment of every study under `tvbo/explore/database/studies`, every curated model alone and wrapped in three synthetic experiments (one node, three nodes, three nodes with tract lengths), and every curated coupling function, integrator and observation model. A render that raises is a case too: its file holds the exception type and message, so a refusal that changes its wording or disappears is reported like any other difference.

`compare --reworded` counts two refusals as identical when they raise the same exception type, so a commit that only rewords refusals proves it turns no refusal into a render and no render into a refusal.

Each case loads its recipe afresh, so no render sees what an earlier one left on the record, and `render` runs under `PYTHONHASHSEED=0`, because a report lists a model's references in the order a set yields them.

```
python scripts/differential_render.py render OUT [--like BASE] [--shard I/N] [--formats a,b] [--only TEXT]
python scripts/differential_render.py compare BASE OTHER [--show N] [--reworded]
```
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import signal
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

ERROR = "!!ERROR "
CASE_TIMEOUT_S = 180
MODEL_FORMATS = ("jax", "numpy", "julia", "tvb", "tvboptim", "neuroml", "python", "pyrates")
COMPONENT_FORMATS = ("tvb", "jax", "tvboptim", "julia", "numpy", "python")
SKIPPED_FORMATS = ("pdf",)
SYNTHETIC_EDGES = (
    (0, 1, 1.0, 10.0),
    (1, 0, 1.0, 10.0),
    (1, 2, 0.5, 20.0),
    (2, 1, 0.5, 20.0),
    (0, 2, 0.25, 30.0),
    (2, 0, 0.25, 30.0),
)


def _tree() -> Path:
    import tvbo

    return Path(tvbo.__file__).resolve().parent.parent


def _network(lengths: bool) -> dict:
    """Three labelled nodes on six directed edges, with tract lengths when *lengths*."""
    edges = []
    for source, target, weight, length in SYNTHETIC_EDGES:
        parameters = {"weight": {"name": "weight", "value": weight}}
        if lengths:
            parameters["length"] = {"name": "length", "value": length}
        edges.append({"source": source, "target": target, "directed": True, "parameters": parameters})
    return {"number_of_nodes": 3, "nodes": [{"id": i, "label": f"n{i}"} for i in range(3)], "edges": edges}


def _experiment_formats() -> list[str]:
    from tvbo.generate import formats as registry

    return sorted(f.key for f in registry.list_formats() if f.renderer is not None and f.key not in SKIPPED_FORMATS)


def _document(path: Path) -> dict:
    from tvbo.specify.sources.yaml_loader import load_as_dict

    return load_as_dict(path)


def _cases() -> Iterator[tuple[str, str, Callable[[], str]]]:
    """Every case as ``(recipe id, format, render)``; *render* loads the recipe and returns the text."""
    from tvbo import Dynamics, SimulationExperiment, SimulationStudy, database_path

    tree = _tree()
    formats = _experiment_formats()

    def experiment_file(path: Path, fmt: str) -> Callable[[], str]:
        return lambda: SimulationExperiment.from_file(str(path)).render_code(format=fmt)

    for root, kind in ((database_path / "experiments", "experiment"), (tree / "docs", "docs")):
        for path in sorted(root.rglob("*.yaml")):
            if "_site" in path.parts or path.name.startswith("_"):
                continue
            recipe = f"{kind}/{'__'.join(path.relative_to(root).with_suffix('').parts)}"
            for fmt in formats:
                yield recipe, fmt, experiment_file(path, fmt)

    def study_experiment(path: Path, experiment_id, fmt: str) -> Callable[[], str]:
        return lambda: SimulationStudy.from_file(str(path)).get_experiment(experiment_id).render_code(format=fmt)

    for path in sorted((database_path / "studies").glob("*.yaml")):
        try:
            ids = [e.get("id") for e in _document(path).get("experiments") or [] if isinstance(e, dict)]
        except Exception as error:
            yield f"study/{path.stem}", "load", _raiser(error)
            continue
        for experiment_id in ids:
            for fmt in formats:
                yield f"study/{path.stem}/{experiment_id}", fmt, study_experiment(path, experiment_id, fmt)

    def model_alone(path: Path, fmt: str) -> Callable[[], str]:
        return lambda: Dynamics.from_file(path).render_code(format=fmt)

    def model_wrapped(path: Path, network: dict | None, fmt: str) -> Callable[[], str]:
        def render() -> str:
            recipe = {"dynamics": _document(path)}
            if network is not None:
                recipe["network"] = network
            return SimulationExperiment.from_dict(recipe).render_code(format=fmt)

        return render

    model_root = database_path / "models"
    wrappers = (("model-node", None), ("model-net", _network(lengths=False)), ("model-netdelay", _network(lengths=True)))
    for path in sorted(model_root.rglob("*.yaml")):
        stem = "__".join(path.relative_to(model_root).with_suffix("").parts)
        for fmt in MODEL_FORMATS:
            yield f"model/{stem}", fmt, model_alone(path, fmt)
        for kind, network in wrappers:
            for fmt in formats:
                yield f"{kind}/{stem}", fmt, model_wrapped(path, network, fmt)

    import tvbo

    def component(cls, path: Path, fmt: str) -> Callable[[], str]:
        return lambda: cls.from_file(path).render_code(format=fmt)

    for folder, class_name in (
        ("coupling_functions", "Coupling"),
        ("integrators", "Integrator"),
        ("observation_models", "Observation"),
    ):
        cls = getattr(tvbo, class_name, None)
        if cls is None:
            continue
        for path in sorted((database_path / folder).rglob("*.yaml")):
            for fmt in COMPONENT_FORMATS:
                yield f"{folder}/{path.stem}", fmt, component(cls, path, fmt)


def _raiser(error: Exception) -> Callable[[], str]:
    def render() -> str:
        raise error

    return render


def _normalised(text: str, tree: Path) -> str:
    """*text* with the tree's own path and object addresses replaced, the two things that differ between trees for no reason of the code's."""
    return re.sub(r"0x[0-9a-f]{6,}", "0x…", text.replace(str(tree), "<TREE>"))


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout(f"no result after {CASE_TIMEOUT_S} s")


def _case_path(out: Path, recipe: str, fmt: str) -> Path:
    return out / recipe / f"{fmt}.out"


def _held(directory: Path) -> list[tuple[str, str]]:
    """The cases *directory* holds, as ``(recipe id, format)``."""
    return sorted((str(path.parent.relative_to(directory)), path.stem) for path in directory.rglob("*.out"))


def render(out: Path, like: Path | None, shard: tuple[int, int], formats: set[str] | None, only: str | None) -> int:
    """Write every selected case under *out*; with *like*, render exactly the cases that directory holds."""
    import warnings

    warnings.filterwarnings("ignore")
    tree = _tree()
    wanted = set(_held(like)) if like else None
    signal.signal(signal.SIGALRM, _alarm)
    index, count = shard
    selected = 0
    for number, (recipe, fmt, load_and_render) in enumerate(_cases()):
        if wanted is not None and (recipe, fmt) not in wanted:
            continue
        if formats is not None and fmt not in formats:
            continue
        if only is not None and only not in recipe:
            continue
        selected += 1
        if number % count != index:
            continue
        signal.alarm(CASE_TIMEOUT_S)
        try:
            text = load_and_render()
            text = text if isinstance(text, str) else repr(text)
        except Exception as error:
            text = f"{ERROR}{type(error).__name__}: {error}"
        finally:
            signal.alarm(0)
        path = _case_path(out, recipe, fmt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_normalised(text, tree), encoding="utf-8")
    print(f"{selected} cases selected, shard {index + 1} of {count} written to {out}")
    return 0


def _comparable(text: str) -> str:
    """*text* as `compare` reads it: a validation error echoes its input, abridged, with the id the loader numbered it by, which counts every record the process built before it, so the echo is masked."""
    return re.sub(r"input_value=.*?, input_type=", "input_value=…, input_type=", text) if text.startswith(ERROR) else text


def _refusal_type(text: str) -> str | None:
    """The exception type a stored refusal names, or None for a render."""
    return text[len(ERROR) :].split(":", 1)[0] if text.startswith(ERROR) else None


def compare(base: Path, other: Path, show: int, reworded: bool = False) -> int:
    """Report every case *other* holds whose file differs from *base*'s or that *base* lacks; with *reworded*, a refusal that raises the same exception type in both counts as identical."""
    cases = _held(other)
    identical, refused, rewordings, differing, missing = 0, 0, 0, [], []
    for recipe, fmt in cases:
        a, b = _case_path(base, recipe, fmt), _case_path(other, recipe, fmt)
        if not a.exists():
            missing.append((recipe, fmt))
            continue
        before, after = _comparable(a.read_text(encoding="utf-8")), _comparable(b.read_text(encoding="utf-8"))
        if before == after:
            identical += 1
            refused += before.startswith(ERROR)
        elif reworded and _refusal_type(before) is not None and _refusal_type(before) == _refusal_type(after):
            rewordings += 1
        else:
            differing.append((recipe, fmt, before, after))
    print(
        f"{len(cases)} cases: {identical} identical ({refused} of them refusals), {rewordings} refusals reworded, {len(differing)} differing, {len(missing)} missing from the base"
    )
    for recipe, fmt in missing:
        print(f"MISSING: {recipe} [{fmt}]")
    for recipe, fmt, *_ in differing:
        print(f"DIFFERS: {recipe} [{fmt}]")
    for recipe, fmt, before, after in differing[:show]:
        print(f"\n--- {recipe} [{fmt}]")
        lines = difflib.unified_diff(before.splitlines(), after.splitlines(), "base", "other", lineterm="", n=1)
        print("\n".join(line[:240] for _, line in zip(range(40), lines, strict=False)))
    return 1 if differing or missing else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("render")
    r.add_argument("out", type=Path)
    r.add_argument("--like", type=Path)
    r.add_argument("--shard", default="1/1")
    r.add_argument("--formats")
    r.add_argument("--only")
    c = commands.add_parser("compare")
    c.add_argument("base", type=Path)
    c.add_argument("other", type=Path)
    c.add_argument("--show", type=int, default=5)
    c.add_argument("--reworded", action="store_true")
    args = parser.parse_args()
    if args.command == "compare":
        return compare(args.base, args.other, args.show, args.reworded)
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
    index, count = (int(part) for part in args.shard.split("/"))
    formats = set(args.formats.split(",")) if args.formats else None
    return render(args.out, args.like, (index - 1, count), formats, args.only)


if __name__ == "__main__":
    sys.exit(main())
