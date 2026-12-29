"""``tvbo study`` — scaffold and inspect a study dataset.

Two subcommands read the one layout record (``tvbo/explore/database/study_layouts/study.yaml``, see :mod:`tvbo.specify.sources.study_layout`):

* ``tvbo study init <Name>`` creates a BIDS study dataset: the directories, the two ignore files derived from the record, ``dataset_description.json`` for the study and its derivative, and a seed for every file the record gives a template. ``-t <variant>`` adds the entries that variant declares, and swaps in any seed it names in place of the general one, so a replication gets a report about reproducing a paper and every other study does not.
* ``tvbo study layout`` prints the tree or either ignore file, and ``--sync`` rewrites the layout region of a document in place so no document retypes the tree.

A third, ``tvbo study bep034``, writes finished results as a BIDS dataset in the layout the revised BEP034 proposes (:mod:`tvbo.share.bep034`), and ``tvbo study prov`` prints the runs a study recorded as one W3C PROV-O graph (:func:`tvbo.run.provenance.provenance_rdf`).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import typer

import tvbo
from tvbo.cli import _common
from tvbo.common.names import known_names

app = typer.Typer(name="study", no_args_is_help=True)

TEMPLATE_DIR = Path(__file__).with_name("study_template")
"""Seeds for the files the record gives a ``template``."""

_KEEP = ".gitkeep"

SLIM_ROLES = ("recipe", "gitignore", "dataset_description")
"""What ``--slim`` writes, at the study root only: the one specification a run is given, the rules that keep the run's products out of version control, and the file that makes the directory identifiable as a study.

That last one is not documentation and cannot be dropped: :func:`~tvbo.specify.sources.study_layout.study_root` finds a study by walking up for it, so without it nothing inside can resolve a layout role. What ``--slim`` does leave out is a study of record's documentation — the README, the sourcedata provenance note, the citation file, the report — which a demonstration has no use for. ``tvbo validate study`` reports those as missing, correctly: a slim study is a working recipe, not a complete BIDS dataset."""


def _dataset_description(name: str, dataset_type: str, bids_version: str, sources: list[dict] | None = None) -> dict:
    """The ``dataset_description.json`` body for a dataset of ``dataset_type``."""
    body: dict = {"Name": name, "BIDSVersion": bids_version, "DatasetType": dataset_type}
    if dataset_type == "derivative":
        body["GeneratedBy"] = [{"Name": "tvbo", "Version": tvbo.__version__}]
    if sources:
        body["SourceDatasets"] = sources
    return body


CI_FILES = {"github": ".github/workflows/study.yml", "gitlab": ".gitlab-ci.yml"}
"""Where each CI service reads its configuration, keyed by the ``--ci`` value that writes it from ``ci/<service>.yml.tmpl``."""

LICENSE_TEXTS = TEMPLATE_DIR / "LICENSES"
"""The licence texts a study can be given, one file per SPDX identifier."""


def _seeded(template: str, study: str, license: str = "CC-BY-4.0") -> str:
    """The text of ``template``, with the study's own name, its licence, the tvbo version, the tvbo image its CI runs in (:func:`~tvbo.run.workflow.containers.default_container_image`) and today's date substituted.

    The name has three spellings, because the templates predate the scaffolder and use the angle-bracket placeholders an author filled in by hand: ``{study}`` and ``<Study>`` take the name as given, ``<study>`` its lowercase form (the one that appears inside identifiers and filenames).
    """
    from tvbo.run.workflow.containers import default_container_image

    source = TEMPLATE_DIR / template
    if not source.is_file():
        raise typer.BadParameter(f"The layout names template {template!r}, but {source} does not exist.")
    text = source.read_text(encoding="utf-8")
    today = date.today()
    for placeholder, value in (
        ("{study}", study),
        ("<Study>", study),
        ("<study>", study.lower()),
        ("{license}", license),
        ("{version}", tvbo.__version__),
        ("{image}", default_container_image()),
        ("{year}", str(today.year)),
        ("{date}", today.isoformat()),
    ):
        text = text.replace(placeholder, value)
    return text


def _inside_git(path: Path) -> bool:
    """True when *path* already lies in a git work tree, so a study there needs no repository of its own."""
    probe = subprocess.run(["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True)
    return probe.returncode == 0 and probe.stdout.strip() == "true"


def _version_control(root: Path, git: bool, datalad: bool) -> None:
    """Make *root* a DataLad dataset or a git repository, committing nothing the author has not decided on.

    ``datalad create`` records its own configuration in one commit, which DataLad cannot skip; the scaffold's files are left for the author to save. A dataset is made only where *root* is not one already, and a plain repository only where none encloses *root*.
    """
    if datalad and (root / ".datalad").is_dir():
        typer.echo("  datalad  already a dataset; none made")
    elif datalad:
        from tvbo.run.workflow.kit.launch import datalad_launcher

        subprocess.run([datalad_launcher(), "create", "--force", "-c", "text2git", str(root)], check=True, capture_output=True)
        typer.echo("  datalad  dataset created (its configuration is DataLad's one commit; nothing of the scaffold is saved)")
    elif git:
        if shutil.which("git") is None:
            typer.echo("  git      not found; no repository made")
        elif _inside_git(root.parent):
            typer.echo("  git      inside an existing repository; none made")
        else:
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            typer.echo("  git      repository made; nothing committed")


def checked_templates(template, record) -> tuple[str, ...]:
    """*template* as the record's own kinds, or a usage error naming the ones it declares.

    A name is matched against the record, never registered by being typed, so an undeclared one selects no entry and would otherwise scaffold, render or validate the general study and report success.
    """
    from tvbo.specify.sources.study_layout import template_names

    return tuple(known_names(template, template_names(record), "study template", typer.BadParameter))


@app.command("init")
@_common.fatal()
def init(
    name: str = typer.Argument(..., help="Study name; also the dataset name and the entry recipe's stem."),
    parent: Path = typer.Option(Path(), "--in", "-C", help="Directory to create the study in."),
    template: list[str] = typer.Option(
        [],
        "--template",
        "-t",
        help=f"Study kind to include, one the layout record declares; omit for the general study. {_common.SEVERAL}",
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite files that already exist."),
    git: bool = typer.Option(
        False, "--git", help="Make the study a git repository, unless one already encloses it. Nothing is committed."
    ),
    datalad: bool = typer.Option(
        False,
        "--datalad",
        help="Make the study a DataLad dataset instead (YODA layout): text in git, `sourcedata/` and `derivatives/` in the annex. Needs the `datalad` command.",
    ),
    ci: str | None = typer.Option(
        None, "--ci", help="CI configuration that validates the study on every push: github (the default), gitlab or none."
    ),
    license: str = typer.Option(
        "CC-BY-4.0", "--license", help="SPDX licence for the study's data, documents and results; `code/` is MIT."
    ),
    slim: bool = typer.Option(
        False,
        "--slim/--full",
        help="`--slim` writes the entry recipe, a `.gitignore` and `dataset_description.json`, "
        "and stops. The result is a runnable study, NOT a complete BIDS dataset: `tvbo validate "
        "study` will report the documentation a study of record needs and a demonstration does "
        "not. For a docs page, a notebook, or anything driven from the Python API. `--full` "
        "(default) scaffolds the whole BIDS study dataset.",
    ),
) -> None:
    """Scaffold a BIDS study dataset from the layout record.

    Every directory, both ignore files and every ``dataset_description.json`` are derived from the record, so a study's shape is never typed out a second time. An empty directory gets a ``.gitkeep`` only when it is tracked; an untracked one is left for the run to create.

    ``--template`` selects a study kind the record declares. A kind both adds entries of its own and may supersede the seed of one every study has, since the same file needs different starting text once the kind is known: with no template the study reports its own results, ``-t replication`` adds the scorecard and the copyright-safe figure split a reproduction needs, and ``-t collection`` gives a study that nests other studies the document and the results manifest in place of a single report. A name the record does not declare is rejected rather than quietly selecting nothing.

    ``--slim`` writes only what a human authors (:data:`SLIM_ROLES`), for a study that demonstrates something rather than being archived.
    """
    from tvbo.specify.sources import study_layout as layout_rules

    record = layout_rules.load_layout()
    templates = checked_templates(template, record)
    if slim and (git or datalad or ci is not None):
        raise typer.BadParameter(
            "--slim writes no version control and no CI; leave out --git, --datalad and --ci, or scaffold with --full."
        )
    ci = ci or "github"
    if ci not in (*CI_FILES, "none"):
        raise typer.BadParameter(f"--ci must be one of {[*CI_FILES, 'none']}, not {ci!r}.")
    offered = sorted(p.stem for p in LICENSE_TEXTS.glob("*.txt"))
    if license not in offered:
        raise typer.BadParameter(f"--license {license!r} has no licence text here; choose one of {offered}.")
    root = (parent / name).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not slim:
        _version_control(root, git, datalad)

    written: set[Path] = set()

    def write(rel: str, text: str) -> None:
        target = root / rel
        if target.exists() and not force:
            typer.echo(f"  skip     {rel} (exists; --force to overwrite)")
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
        written.add(target)
        typer.echo(f"  write    {rel}")

    typer.echo(f"{root}")
    if not slim:
        for rel, _ in layout_rules.walk(record, templates):
            (root / rel).mkdir(parents=True, exist_ok=True)
            typer.echo(f"  mkdir    {rel}/")

    from tvbo.report.document.replication import source

    bids_version = str(record.bids_version)
    for rel, entry in layout_rules.iter_files(record, templates):
        rel = layout_rules.interpolate(rel, name)
        role = str(entry.role)
        # Slim writes at the root only: the nested `derivatives/tvbo/dataset_description.json` declares a derivative dataset the run has not produced yet, and writing it would announce one that is not there.
        if slim and (role not in SLIM_ROLES or "/" in rel):
            continue
        if role == "gitignore":
            write(rel, "\n".join(layout_rules.gitignore_lines(record, templates, name, annex=datalad)))
        elif role == "bidsignore":
            write(rel, "\n".join(layout_rules.bidsignore_lines(record, templates, name)))
        elif role == "dataset_description":
            nested = "/" in rel
            body = _dataset_description(
                name,
                "derivative" if nested else str(record.dataset_type),
                bids_version,
                [{"URL": "../.."}] if nested else None,
            )
            write(rel, json.dumps(body, indent=2))
        elif role == "report" and "replication" in templates:
            write(rel, source())
        elif (seed := layout_rules.template_for(entry, templates)) is not None:
            write(rel, _seeded(seed, name, license))

    if not slim:
        for spdx in dict.fromkeys((license, "MIT")):
            write(f"LICENSES/{spdx}.txt", (LICENSE_TEXTS / f"{spdx}.txt").read_text(encoding="utf-8"))
        if ci != "none":
            write(CI_FILES[ci], _seeded(f"ci/{ci}.yml.tmpl", name))
        # Last, so a directory that a seed has just filled is not given a placeholder it does not need.
        for rel, _ in layout_rules.walk(record, templates):
            target = root / rel
            if layout_rules.is_tracked(rel, record, templates) and not any(target.iterdir()):
                (target / _KEEP).touch()
                typer.echo(f"  keep     {rel}/{_KEEP}")

        for doc in (root / layout_rules.file_relpath("readme", name, record), root / "AGENTS.md"):
            if not doc.is_file():
                continue
            if datalad and doc in written:
                with doc.open("a", encoding="utf-8") as fh:
                    fh.write(_seeded("datalad.md.tmpl", name, license))
            layout_rules.sync_layout(doc, record, name, templates)
            typer.echo(f"  layout   {doc.name}")
    typer.echo(f"\nNext: fill in {name}.yaml, then `tvbo run {name}.yaml`.")
    if slim:
        typer.echo(f"Or from Python: SimulationStudy.from_file('{name}.yaml').run()")


@app.command("layout")
def show_layout(
    what: str = typer.Argument("tree", help="tree | gitignore | bidsignore"),
    study: str = typer.Option("<Study>", "--study", "-s", help="Study name to interpolate into the layout."),
    template: list[str] = typer.Option([], "--template", "-t", help=f"Layout variant to include. {_common.SEVERAL}"),
    sync: list[Path] = typer.Option(
        [],
        "--sync",
        help="Rewrite each file's marker-delimited layout region in place instead of printing.",
    ),
) -> None:
    """Print part of the layout record, or splice the tree into a document.

    ``--sync`` is how documentation stops restating the layout: a file carrying the layout markers gets the current tree written into them, so a tree in prose can no longer fall behind the record.
    """
    from tvbo.specify.sources import study_layout as layout_rules

    record = layout_rules.load_layout()
    templates = checked_templates(template, record)
    if sync:
        for dest in sync:
            if not dest.is_file():
                raise typer.BadParameter(f"{dest} does not exist.")
            changed = layout_rules.sync_layout(dest, record, study, templates)
            typer.echo(f"{'updated' if changed else 'unchanged'}  {dest}")
        return
    if what == "tree":
        typer.echo(layout_rules.tree(record, study, templates))
    elif what == "gitignore":
        typer.echo("\n".join(layout_rules.gitignore_lines(record, templates, study)))
    elif what == "bidsignore":
        typer.echo("\n".join(layout_rules.bidsignore_lines(record, templates, study)))
    else:
        raise typer.BadParameter(f"Unknown view {what!r}. Choose tree, gitignore or bidsignore.")


@app.command("bep034")
def bep034(
    source: Path = typer.Argument(..., help="Directory of results as a run left them, such as a study's `derivatives/tvbo`."),
    out: Path = typer.Argument(..., help="Dataset directory to write; absent or empty."),
    connectome: str = typer.Option(
        "h5",
        "--connectome",
        help="How a connectome's arrays are written to `sourcedata/networks/`: `h5`, the container the run wrote, or `pconn`, a CIFTI-2 parcellated connectivity file for each dense node-by-node layer.",
    ),
    code: Path | None = typer.Option(
        None,
        "--code",
        help="The study's own modules, such as its `code/`: each one an experiment names, with the ones it imports, is copied to the dataset's `code/`.",
    ),
) -> None:
    """Write finished results as a BIDS dataset in the layout the revised BEP034 proposes.

    Each result becomes `sim-<id>_result.h5` with a JSON sidecar that describes its arrays, its frozen recipe becomes `spec/sim-<id>_experiment.json`, and its dynamics and its network are described once for the experiments that share them, in `spec/desc-<name>_dynamics.json` and `spec/desc-<label>_network.json`. Nothing in ``source`` is changed.
    """
    from tvbo.share.bep034 import export_results

    try:
        export = export_results(source, out, connectome=connectome, code=code)
    except (FileExistsError, FileNotFoundError, ImportError, SyntaxError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    for path in export.written:
        typer.echo(f"  write    {path.relative_to(out)}")
    for path, reason in export.skipped.items():
        typer.echo(f"  skip     {path.name} ({reason})")
    for path, places in export.references.items():
        typer.echo(
            f"  note     {path.relative_to(out)} reads by reference (`used:`) at {', '.join(places)}, and the dataset does not hold what is named there"
        )


@app.command("report")
def report(
    root: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="The replication study to write the report source of."
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite a report source that exists, with every edit made to it."),
) -> None:
    """Write the `docs/report.qmd` a replication starts from, as the one outline in tvbo gives it.

    The file is then the author's to edit. The texts only the author can write are listed as long as the recipe's `report_texts:` does not hold them; each can be written there or into the file.
    """
    from tvbo import SimulationStudy
    from tvbo.report.document.replication import recipe_path, report_path, source, texts, written_texts

    path = report_path(root)
    if path.exists() and not force:
        raise typer.BadParameter(f"{path.relative_to(root)} exists; --force overwrites it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source(), encoding="utf-8")
    typer.echo(f"  write    {path.relative_to(root)}")
    written = written_texts(SimulationStudy.from_file(str(recipe_path(root))))
    for name, block in texts().items():
        if name not in written:
            typer.echo(f"  todo     {name}: {block.prompt} ({block.length})")


@app.command("prov")
def prov(
    root: Path = typer.Argument(..., exists=True, file_okay=False, help="The study dataset whose recorded runs to print."),
    fmt: str = typer.Option(
        "turtle",
        "--format",
        "-f",
        help="Any RDF serialisation rdflib writes a single graph in, such as `turtle`, `json-ld` or `xml`.",
    ),
) -> None:
    """Print the runs a study recorded as one W3C PROV-O graph, the model NIDM and BIDS-Prov build on.

    Each container a run wrote, the run that wrote it, the packages it ran with, the files it used and the experiment or analysis it carried out, read from the `provenance:` block of every result's sidecar. Nothing in the study is changed.
    """
    from rdflib import Graph

    from tvbo.cli import _common
    from tvbo.run.provenance import provenance_rdf
    from tvbo.specify.sources.study_layout import study_path

    try:
        Graph().serialize(format=fmt)
    except Exception as exc:  # noqa: BLE001 — rdflib raises a different type for each format it cannot write a graph in
        raise typer.BadParameter(f"no RDF serialisation of a single graph is named {fmt!r}", param_hint="--format") from exc
    graph = provenance_rdf(root)
    if not graph:
        _common.warn(f"no recorded run under {study_path('results', root=root)}: name the root of the study dataset")
    typer.echo(graph.serialize(format=fmt))
