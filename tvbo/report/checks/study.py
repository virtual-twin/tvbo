"""The content checks of ``tvbo validate study``: what a study declares, against what it holds.

The layout half of the command asks whether the tree has the shape the layout record gives it. These ask whether what the study states is whole and current: every fragment under ``spec/`` is part of the recipe, every ``used:`` an analysis binds names something that is there, no container was written from an older declaration, every whole-run cell an experiment declares can be built, every published original a figure names is on disk, the report types no equation and narrates no history of its own drafting, and the replication pairs keep the portfolio contract. :func:`non_native` is the gate ``--native`` adds: the study holds no code of its own and calls no library outside tvbo.

Each check returns the problems it found as lines a person can act on, and an empty list where the study passes, so the command reports every check in one pass.
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from contextlib import suppress
from pathlib import Path
from typing import Any

import yaml

from tvbo.specify.elaboration.references import declared_sources, undeclared_source
from tvbo.specify.records import as_list
from tvbo.specify.sources.code_source import composed_nodes, is_authored, referenced_files
from tvbo.specify.sources.study_layout import study_path

SELF_HISTORY_PATTERNS = (
    r"earlier version",
    r"previously (?:argued|claimed|said)",
    r"we (?:first|initially|originally)",
    r"an earlier claim",
    r"do not re-?introduce",
    r"now corrected",
)
"""Whole phrases (regular expressions, matched as words and case aside) by which a document narrates its own drafting instead of stating what is true; a generic word a scientific statement also uses ("no longer", "previously") is never one alone. A report states the current result; how it got there belongs in the changelog."""

_SELF_HISTORY = [re.compile(rf"\b{pattern}\b", re.IGNORECASE) for pattern in SELF_HISTORY_PATTERNS]


def unreferenced_fragments(recipe: Path, root: Path) -> list[str]:
    """The spec fragments the recipe never reaches (:func:`referenced_files`): dead specification that reads as part of the study but is never run."""
    spec_dir = study_path("spec", root)
    if not spec_dir.is_dir():
        return []
    reached = referenced_files(recipe, root)
    return [
        f"{p.relative_to(root)}: not referenced by {recipe.name}"
        for p in sorted(spec_dir.rglob("*.yaml"))
        if p.resolve() not in reached
    ]


def names_a_run(ref) -> bool:
    """Whether the reference *ref* reads a run or an analysis, whose container the study's results hold, and not an ``iri`` or a cohort."""
    return ref.experiment is not None or ref.analysis is not None


def _not_on_disk(ref, context: dict, not_on_disk) -> bool:
    """Whether a file the reference *ref* reads is located and is not on disk, which its argument waits for: the container of the run it names, located as its read locates it (:func:`tvbo.specify.sources.containers.locate_container`), the files of a member of the cohort it names, which its read reads (:func:`tvbo.specify.sources.cohort.members_read`) once a label its ``sel`` takes from another reference is read as the run reads it (:func:`tvbo.specify.sources.dataref.with_referenced_labels`), the reference first asked of *not_on_disk*, none of them under the dataset that holds the cohort (:func:`tvbo.specify.sources.cohort.subject_sidecars`), and for the network it names (:func:`tvbo.specify.sources.files.names_a_network`) a file one of that network's own references reads, each asked of *not_on_disk*. A reference that names none of these, such as an ``iri`` that names nothing, waits for nothing: its read is tried, and what refuses it is listed, as is a member's file that its query does not find among the member's files on disk.

    *context* is what the study's analyses read against (:func:`tvbo.run.analysis.arguments.reference_context`).
    """
    from tvbo.specify.sources.cohort import dataset_root, find_cohort, members_read, subject_sidecars
    from tvbo.specify.sources.containers import locate_container
    from tvbo.specify.sources.dataref import resolve_dataref, with_referenced_labels
    from tvbo.specify.sources.files import names_a_network
    from tvbo.specify.sources.network_io import load_declared_network
    from tvbo.specify.sources.references import names_a_container
    from tvbo.specify.sources.selection import label_references, with_label_references

    if ref.cohort is not None:
        if any(not_on_disk(label) for label in with_label_references(label_references(ref))):
            return True
        ref = with_referenced_labels(ref, functools.partial(resolve_dataref, **context))
        root = dataset_root(find_cohort(context["datasets"], ref.cohort)[0], context["source_dir"])
        members, _ = members_read(ref, context["datasets"], source_dir=context["source_dir"])
        return not all(subject_sidecars(root, member) for member in members)
    network = names_a_network(ref, context["source_dir"])
    if network is not None:
        return any(not_on_disk(own) for own in load_declared_network(network).declared_references())
    if not (names_a_run(ref) or names_a_container(ref.iri)):
        return False
    try:
        locate_container(ref, results_root=context["results_root"])
    except FileNotFoundError:
        return True
    return False


class _Unread(Exception):
    """The reads of an analysis's arguments that failed, as ``(name, failure)`` pairs, which are none where only an argument held back stopped what needs every argument read (:func:`_read_present`)."""


def _read_present(held: set, readers: dict) -> dict:
    """``{name: value}``: each argument of *readers*, ``{name: reader}``, read by its reader, every one tried but those among *held*, whose reference waits for a file or was listed; :class:`_Unread` raised once all are tried where a read failed or an argument is held, so nothing that needs every argument read is checked without one."""
    values, failed = {}, []
    for key, value_of in readers.items():
        if key in held:
            continue
        try:
            values[key] = value_of()
        except Exception as error:  # noqa: BLE001 — a read that fails is this check's finding for its argument
            failed.append((key, error))
    if failed or held:
        raise _Unread(failed)
    return values


def _reading_context(study, results_root: Path) -> dict:
    """What the references of *study* are read against (:func:`tvbo.run.analysis.arguments.reference_context`), its results held in *results_root*."""
    from tvbo.run.analysis.arguments import reference_context

    source = getattr(study, "_source_file", None)
    return reference_context(
        results_root,
        getattr(study, "datasets", None),
        Path(source).parent if source else None,
        getattr(study, "targets", None),
    )


def _locator(study, context: dict):
    """The function that says of a reference *study* reads against *context* why it cannot be located, None where it can, and whether it waits for a file that is not on disk: ``(problem, waits)``. Each file is looked for once."""
    from tvbo.specify.sources.quantities import quantity_readings
    from tvbo.specify.sources.selection import with_label_references

    declared = declared_sources(study)
    absent: dict[str, bool] = {}

    def not_on_disk(ref) -> bool:
        """Whether a file *ref* reads is located and is not on disk (:func:`_not_on_disk`)."""
        key = ref.model_dump_json()
        if key not in absent:
            absent[key] = _not_on_disk(ref, context, not_on_disk)
        return absent[key]

    def located(used) -> tuple[str | None, bool]:
        refs = with_label_references(quantity_readings([used], context["targets"]))
        undeclared = next(filter(None, (undeclared_source(study, ref, declared) for ref in refs)), None)
        if undeclared is not None:
            return undeclared, False
        try:
            return None, any(not_on_disk(ref) for ref in refs)
        except Exception as error:  # noqa: BLE001 — whatever stops a reference from being located is the check's finding for it
            return str(error), False

    return located


def binding_problems(study, results_root: Path) -> tuple[list[str], int, int]:
    """Every reference an analysis argument reads, located, every argument read as its run reads it, with the transforms the figures' ``code_modules`` register, and the run's calls prepared and none made (:func:`tvbo.run.analysis.sweeps.prepare_calls`, which states what is not checked).

    The references of an argument are its own (:func:`tvbo.specify.elaboration.analyses.argument_refs`), those the published side of a target quantity it reads reads (:func:`tvbo.specify.sources.quantities.quantity_readings`) and those a ``sel`` takes a label from (:func:`tvbo.specify.sources.selection.with_label_references`). One naming an experiment or an analysis the study does not declare is listed (:func:`undeclared_source`), as is whatever stops one from being located; the argument waits where a file one of them reads is not on disk (:func:`_not_on_disk`). Every other argument is read, each failure listed for it whatever the other arguments do, and any later refusal, a study module that calls ``sys.exit`` as it is imported included, is listed for the analysis, or for the module where a figure declares it. Returns ``(problems, checked, waiting)``: *checked* counts the references to a run located on disk, and *waiting* the references whose files are not.
    """
    from tvbo.run.analysis.sweeps import prepare_calls
    from tvbo.run.study.selection import figure_code_modules, import_code_modules
    from tvbo.specify.elaboration.analyses import analysis_name, arg_items, argument_refs, study_analyses

    problems, checked, waiting = [], 0, 0
    for module in figure_code_modules(getattr(study, "figures", None)):
        try:
            import_code_modules([module])
        except SystemExit as error:
            problems.append(f"code module {module}: cannot be imported as its run imports it (SystemExit: {error})")
    context = _reading_context(study, results_root)
    located = _locator(study, context)
    for analysis in study_analyses(study):
        name = analysis_name(analysis)
        held = set()
        for argument, value in arg_items(analysis.arguments):
            label = f"analysis {name}, argument {argument}"
            for used in filter(None, argument_refs(value)):
                problem, waits = located(used)
                if problem is not None:
                    problems.append(f"{label}: {problem}")
                    held.add(argument)
                    continue
                if waits:
                    waiting += 1
                    held.add(argument)
                elif names_a_run(used):
                    checked += 1
        try:
            prepare_calls(analysis, context, functools.partial(_read_present, held))
        except _Unread as unread:
            (failed,) = unread.args
            problems += [
                f"analysis {name}, argument {key}: cannot be read as its run reads it ({type(error).__name__}: {error})"
                for key, error in failed
            ]
        except (Exception, SystemExit) as error:  # noqa: BLE001 — whatever stops the run from preparing its calls, a study module's `sys.exit` included, is this check's finding
            problems.append(f"analysis {name}: cannot be prepared as its run prepares it ({type(error).__name__}: {error})")
    return problems, checked, waiting


def stale_analyses(study, results_root: Path) -> list[str]:
    """The analysis and target containers written from a declaration other than the one the study holds now, by the digest each records."""
    from tvbo.run.study.manifest import stale_or_missing_analyses

    source = getattr(study, "_source_file", None)
    return stale_or_missing_analyses(study, results_root, Path(source) if source else None, missing=False)


def missing_reference_images(study, recipe: Path) -> list[str]:
    """Every figure whose declared ``reference_image:`` is not on disk, so its A/B has no published side; a figure included from another study resolves it against that study's root."""
    from tvbo.report.figures.origins import figure_origins, reference_image_for

    origins = figure_origins(recipe)
    return [
        f"figure {f.name}: reference_image {f.reference_image} does not exist"
        for f in as_list(study.figures)
        if f.reference_image and not reference_image_for(f, origins.get(f.name, recipe.parent)).is_file()
    ]


def published_item_problems(study) -> list[str]:
    """Every figure whose ``published_item`` and name disagree on the item's kind (main, supplementary, extended data) or its number; both are read as a report reads them (:func:`tvbo.report.document.figures.figure_label`, :func:`tvbo.report.document.figures.item_label`)."""
    from tvbo.report.document.figures import figure_label, figure_title, item_label

    return [
        f"figure {figure.name}: published_item names {figure.published_item.item!r}, and the figure's name reads as {figure_title(figure)}"
        for figure in as_list(study.figures)
        if figure.published_item is not None and figure_label(figure) != item_label(str(figure.published_item.item))
    ]


def locus_problems(locus) -> list[str]:
    """What keeps *locus* from standing in a citation, ``[@key, locus]``: a semicolon starts another citation there, and a bracket ends it."""
    return [
        f"the locus {locus!r} holds a {c!r}; a citation takes pages and figures separated by commas"
        for c in ";[]"
        if c in str(locus or "")
    ]


def citation_problems(study, root: Path) -> list[str]:
    """Each publication a claim, a finding or the argument of *study* is cited from without an entry in the bibliography of the study at *root*, where the report would print a question mark."""
    from tvbo.report.document.replication import source_key

    bibliography = study_path("docs", root) / "references.bib"
    entries = re.findall(r"@\w+\s*\{\s*([^,\s]+)", bibliography.read_text(encoding="utf-8")) if bibliography.is_file() else []
    cited = {
        source_key(study, entry) for entry in (*(t.claim for t in as_list(study.targets)), *as_list(study.original_findings))
    }
    argued = study.argument.entries() if study.argument else []
    cited |= {source.citekey for entry in argued for source in as_list(getattr(entry, "cites", None))}
    return [
        f"{bibliography.relative_to(root)}: no entry {key!r}, which a claim, a finding or the argument is cited from"
        for key in sorted(cited - {*entries})
    ]


def claim_problems(study) -> list[str]:
    """What the argument of a replication lacks: a claim without the quote or its place, a place a citation cannot hold, a claim that is not tested without the reason, a test without the reason it decides the claim, a criterion that does not say where its bound comes from, a divergence without its evidence or its outcome, what is malformed in the block itself (:func:`tvbo.run.analysis.targets.problems`), a text the outline of the report has no place for, and a study or an input whose origin is not recorded, but for the network of an experiment that cannot be built here, as where its data are not on disk. Empty for a study that declares no targets."""
    from tvbo.report.document.replication import inputs, texts
    from tvbo.run.analysis.targets import problems as malformed

    targets = as_list(study.targets)
    if not targets:
        return []
    problems = malformed(study)
    for t in targets:
        where = f"target {t.id}"
        problems += [f"{where}: its claim has no {slot}" for slot in ("quote", "locus") if not getattr(t.claim, slot)]
        problems += [f"{where}: {p}" for p in locus_problems(t.claim.locus)]
        if not as_list(t.tests) and not t.reason:
            problems.append(f"{where}: it is not tested and gives no reason")
        for n, test in enumerate(as_list(t.tests), start=1):
            if not test.rationale:
                problems.append(f"{where}, test {n}: no rationale says why it decides the claim")
            problems += [
                f"{where}, test {n}: the criterion {c.bound} has no basis" for c in as_list(test.criteria) if not c.basis
            ]
    problems += [f"finding {f.id}: {p}" for f in as_list(study.original_findings) for p in locus_problems(f.locus)]
    problems += [
        f"divergence {d.id}: no {slot}"
        for d in as_list(study.divergences)
        for slot in ("evidence", "outcome")
        if not getattr(d, slot)
    ]
    problems += [
        f"report_texts: the report has no text {t.name!r}; it has {', '.join(texts())}"
        for t in as_list(study.report_texts)
        if str(t.name) not in texts()
    ]
    if not (study.provenance and study.provenance.derived_from):
        problems.append("the study's provenance does not say what the specification is derived from")
    problems += [
        f"input {name!r}: no provenance says where it comes from"
        for name, provenance in inputs(study, _buildable(study))
        if not (provenance and provenance.derived_from)
    ]
    return problems


def study_argument_problems(study, results_root: Path) -> list[str]:
    """What the study's own argument breaks of its rules (:func:`tvbo.report.checks.argument.argument_problems`), and what its evidence names that the study does not declare or that the container on disk in *results_root* does not give; a container that has not been produced is waited for. Empty for a study that states no argument."""
    from tvbo.report.checks.argument import argument_problems
    from tvbo.specify.sources.dataref import resolve_dataref

    if not study.argument:
        return []
    context = _reading_context(study, results_root)
    located = _locator(study, context)
    targets = {target.id for target in as_list(study.targets)}

    read: dict[str, str | None] = {}

    def unread(ref) -> str | None:
        """Why the reference *ref* gives no array, None where it gives one or waits for a file."""
        problem, waits = located(ref)
        if problem is None and not waits:
            try:
                resolve_dataref(ref, **context)
            except Exception as error:  # noqa: BLE001 — whatever stops the reference from being read is this check's finding for its evidence
                problem = f"cannot be read ({type(error).__name__}: {error})"
        return problem

    problems = argument_problems(study.argument)
    for evidence in as_list(study.argument.evidence_items):
        target = evidence.replication_target
        if target and target not in targets:
            problems.append(f"{evidence.id}: names the replication target {target}, which the study does not declare")
        for ref in as_list(evidence.used):
            key = ref.model_dump_json()
            if key not in read:
                read[key] = unread(ref)
            if read[key] is not None:
                problems.append(f"{evidence.id}: {read[key]}")
    return [f"argument: {problem}" for problem in problems]


def _buildable(study) -> list:
    """The experiments of *study*, built, without those whose build fails, such as one that reads a network a checkout does not hold."""
    built = []
    for i in study.experiment_ids():
        with suppress(OSError, ValueError):
            built.append(study.get_experiment(i))
    return built


def reader_documents(root: Path, recipe: Path) -> list[Path]:
    """The documents a reader of the study is handed: the recipe, its fragments, the READMEs, and the report sources under ``docs/``, except the study's own notes and the generated figures and captions."""
    skipped = [study_path(role, root) for role in ("notes", "figures")]
    reports = [
        p
        for p in sorted(study_path("docs", root).rglob("*"))
        if p.suffix in (".qmd", ".md")
        and not any(p.is_relative_to(s) for s in skipped)
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    ]
    readmes = [root / "README.md", study_path("sourcedata", root) / "README.md"]
    return [p for p in (recipe, *readmes) if p.is_file()] + sorted(study_path("spec", root).rglob("*.yaml")) + reports


def self_history(paths, root: Path) -> list[str]:
    """Every line of *paths* that narrates the study's own drafting (:data:`SELF_HISTORY_PATTERNS`), as ``path:line`` relative to *root* with the phrase it uses."""
    return [
        f"{path.relative_to(root)}:{n}: narrates its own history ({found.group(0)!r})"
        for path in paths
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        for found in filter(None, (pattern.search(line) for pattern in _SELF_HISTORY))
    ]


def typed_equations(paths, root: Path) -> list[str]:
    """Every display equation typed into a report source (``.qmd``) rather than rendered from the recipe (:func:`tvbo.report.document.equations.unrendered_equations`)."""
    from tvbo.report.document.equations import unrendered_equations

    return [
        f"{path.relative_to(root)}:{line}: hand-written display equation $${eq}$$"
        for path in paths
        if path.suffix == ".qmd"
        for line, eq in unrendered_equations(path)
    ]


def pairs_problems(study, results_root: Path) -> list[str]:
    """What the replication-pairs container lacks to keep the portfolio contract (:func:`tvbo.run.analysis.replication.conforms`), where the study declares ``targets:`` or that analysis and the container has been written."""
    import h5py

    from tvbo.run.analysis.container import container_path
    from tvbo.run.analysis.replication import ANALYSIS_NAME, conforms
    from tvbo.specify.elaboration.analyses import analysis_name, study_analyses

    declared = as_list(getattr(study, "targets", None)) or ANALYSIS_NAME in {analysis_name(a) for a in study_analyses(study)}
    if not declared:
        return []
    path = container_path(ANALYSIS_NAME, results_root)
    if not path.is_file():
        return []
    with h5py.File(path, "r") as container:
        missing = conforms(container)
    return [f"{path.name}: lacks the replication-pairs field(s) {missing}"] if missing else []


def cell_problems(study) -> list[str]:
    """Why an experiment's whole-run cells cannot run, as ``tvbo run`` and a kit's plan refuse them: its explorations declare what a whole run cannot (:func:`tvbo.run.cells.refuse_run_cell_slots`), or a cell, built as they build it, cannot be or runs as another does (:func:`tvbo.run.cells.built_cells`)."""
    from tvbo.run.cells import built_cells, refuse_run_cell_slots

    problems = []
    for experiment in as_list(study.experiments):
        try:
            refuse_run_cell_slots(experiment)
            for _ in built_cells(experiment):
                pass
        except ValueError as exc:
            problems.append(f"experiment {experiment.id}: {exc}")
    return problems


def is_native_module(module: str) -> bool:
    """Whether *module* is part of tvbo itself."""
    return module == "tvbo" or module.startswith("tvbo.")


def _label(item: Any, index: int) -> str:
    """How a list entry is named in a location: its ``id`` or ``name``, else its position."""
    for slot in ("id", "name"):
        value = getattr(item, slot, None)
        if value is not None:
            return str(value)
    return str(index)


def _slots(node: yaml.MappingNode) -> dict:
    """The value node of each key of a composed mapping, what its ``<<`` merge keys bring included under the keys it states itself."""
    own, merged = {}, {}
    for key, value in node.value:
        if key.tag == "tag:yaml.org,2002:merge":
            for source in reversed(value.value if isinstance(value, yaml.SequenceNode) else [value]):
                if isinstance(source, yaml.MappingNode):
                    merged.update(_slots(source))
        elif isinstance(key, yaml.ScalarNode):
            own[key.value] = value
    return {**merged, **own}


def declared_statements(recipe: Path, root: Path) -> set[tuple]:
    """What the study's own spec text (the recipe and every YAML file it reaches, :func:`referenced_files`) states of the kinds :func:`non_native` judges: ``("callable", module, name)`` for every mapping with a ``name`` (``module`` ``""`` where it states none), ``("module", m)`` for every ``code_modules`` entry and ``("source_code", body)`` for every ``source_code`` body."""
    found: set[tuple] = set()
    for path in referenced_files(recipe, root):
        if path.suffix not in (".yaml", ".yml"):
            continue
        for node in composed_nodes(path):
            if not isinstance(node, yaml.MappingNode):
                continue
            slots = _slots(node)
            scalar = {key: str(value.value) for key, value in slots.items() if isinstance(value, yaml.ScalarNode)}
            if "name" in scalar:
                found.add(("callable", scalar.get("module", ""), scalar["name"]))
            if "source_code" in scalar:
                found.add(("source_code", scalar["source_code"]))
            if isinstance(slots.get("code_modules"), yaml.SequenceNode):
                found.update(("module", str(item.value)) for item in slots["code_modules"].value)
    return found


def _models(obj: Any, where: str, path: tuple = ()):
    """``(location, model)`` for every datamodel object inside *obj*, depth first, following declared slots only."""
    from pydantic import BaseModel

    if isinstance(obj, BaseModel):
        if id(obj) in path:
            return
        path = (*path, id(obj))
        yield where, obj
        for slot in type(obj).model_fields:
            yield from _models(getattr(obj, slot, None), f"{where}.{slot}", path)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from _models(value, f"{where}[{key}]", path)
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            yield from _models(value, f"{where}[{_label(value, i)}]", path)


def non_native(study, root: Path) -> list[str]:
    """Everything the study itself declares that keeps it from being tvbo-native, one line per distinct finding with its count and first location.

    Four kinds: a declared ``code_source``; every file in the study's code directory (the layout record's ``code_source`` role), its placeholders and caches aside; a ``source_code`` body; and a callable, a class reference or a figure ``code_modules`` entry whose module is not tvbo's, called a study callable when the module is one of the study's code directory and a library callable otherwise. A callable without a module is a library callable unless it names a function the study declares, since the backend calls the bare name as it is written. A callable that declares a ``command`` imports nothing; the command itself is judged instead (:func:`tvbo.run.runtimes.command.study_code`), a study command when it runs inline code, or a program or path inside the study but outside ``sourcedata/``. A call of an analysis that declares an ``environment`` into a module that environment has installed is its comparator's, a released package's, and no library callable, while one into the interpreter's own library is judged as any other; the environment is judged too (:func:`tvbo.run.runtimes.environment.environment_code`), the study's own when its prefix or image, a module a call imports or a file a call step is passed lies inside the study but outside ``sourcedata/``, and a finding when it cannot be judged, being absent, an image, or failing its module lookup.

    The gate judges what the study itself declares. A record the study reaches through a tvbo ``iri`` (a curated model, observation model, graph generator, pipeline step or experiment) is tvbo's implementation of that primitive, so what it states, its library bindings included, is not the study's to answer for. Where the study merges or overrides part of such a record, whatever its own spec text adds is the study's and is judged. Both follow from one test: a finding counts when the study's own text states it (:func:`declared_statements`), and a study built in Python, which has no text, answers for everything it holds.
    """
    from tvbo.run.runtimes.command import study_code
    from tvbo.run.runtimes.environment import environment_code
    from tvbo.specify.datamodel.pydantic import Analysis, Callable, Figure, Function

    code_dir = study_path("code_source", root)
    own = {p.stem for p in code_dir.iterdir()} if code_dir.is_dir() else set()
    source = getattr(study, "_source_file", None)
    stated = declared_statements(Path(source), root) if source else None
    nodes = list(_models(study, "study"))
    functions = {str(node.name) for _, node in nodes if isinstance(node, Function) and node.name}
    judged = {id(node): environment_code(node, root) for _, node in nodes if isinstance(node, Analysis) and node.environment}
    released = {
        id(call)
        for _, node in nodes
        if id(node) in judged
        for _, call in _models(node, "")
        if isinstance(call, Callable) and str(call.module or "") in judged[id(node)][1]
    }
    counts: Counter = Counter()
    first: dict[str, str] = {}

    def record(finding: str, where: str, statement: tuple) -> None:
        if stated is not None and statement not in stated:
            return
        counts[finding] += 1
        first.setdefault(finding, where)

    for where, node in nodes:
        body = getattr(node, "source_code", None) if "source_code" in type(node).model_fields else None
        if body:
            record(f"source_code in {getattr(node, 'name', None) or type(node).__name__}", where, ("source_code", str(body)))
        if isinstance(node, Analysis) and node.callable is not None:
            for finding in study_code(node, root):
                record(f"study command {node.callable.name} {finding}", where, ("callable", "", str(node.callable.name)))
        for finding in judged.get(id(node), ([], set()))[0]:
            record(f"study environment of {node.name} {finding}", where, ("callable", "", str(node.name)))
        targets = []
        if (
            isinstance(node, Callable)
            and node.command is None
            and id(node) not in released
            and (node.module or str(node.name) not in functions)
        ):
            module = str(node.module or "")
            targets = [(f"{module}.{node.name}" if module else str(node.name), ("callable", module, str(node.name)))]
        elif isinstance(node, Figure):
            targets = [(str(m), ("module", str(m))) for m in node.code_modules or []]
        for target, statement in targets:
            if not is_native_module(target):
                kind = "study callable" if target.split(".")[0] in own else "library callable"
                record(f"{kind} {target}", where, statement)
    declared = ["the study declares a code_source"] if getattr(study, "code_source", None) is not None else []
    files = [
        f"{path.relative_to(root)}: a file in the study's code directory"
        for path in sorted(code_dir.rglob("*"))
        if path.is_file() and is_authored(path, code_dir)
    ]
    return declared + files + [f"{finding}: {n} use(s), first at {first[finding]}" for finding, n in sorted(counts.items())]
