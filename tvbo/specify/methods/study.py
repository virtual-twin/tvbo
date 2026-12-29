#
# Module: behaviour/study.py
#
# Author: Leon Martin
# Copyright © 2024 Charité Universitätsmedizin Berlin.
# Licensed under the EUPL-1.2
#
"""What a ``SimulationStudy`` record does: load itself, walk what it nests, run, report and cite.

A study that declares ``studies`` is a study-of-studies — it aggregates other studies and owns whatever experiments, analyses and figures belong to none of them — so every operation here recurses. The nested studies are records of the same class, which is what makes the nesting self-similar to any depth, and is why nothing here has to promote a nested study to a different class before it can run.
"""

from __future__ import annotations

import os
from pathlib import Path

from tvbo.specify.methods._runtime import Catalogued


def _wire_nested(study, raw: dict | None) -> None:
    """Give every study nested under *study* the identity its own recipe gives it, recursively.

    ``!include`` splices a sub-study's content into the parent document and the parent's constructor builds it as a record like any other, which knows neither which file it came from nor which raw experiment dicts are its own. This walks the constructed tree beside the raw document it was built from — the raw mapping is where the loader recorded the origin — and hands each nested study its source file, the code directory that file implies, and its raw experiments. Reloading each recipe would produce the same objects by parsing the whole tree a second time.
    """
    from tvbo.specify.records import as_list
    from tvbo.specify.sources.code_source import register_recipe_code_paths
    from tvbo.specify.sources.yaml_loader import include_source

    raw_nested = (raw or {}).get("studies") or []
    wired = []
    for index, child in enumerate(as_list(getattr(study, "studies", None))):
        nested_raw = raw_nested[index] if index < len(raw_nested) else None
        source = include_source(nested_raw)
        if source:
            child._source_file = str(Path(source).resolve())
            register_recipe_code_paths(child._source_file, getattr(child, "code_source", None))
        elif getattr(child, "_source_file", None) is None:
            child._source_file = getattr(study, "_source_file", None)
        object.__setattr__(
            child,
            "_raw_experiments",
            {e.get("id"): e for e in (nested_raw or {}).get("experiments") or [] if isinstance(e, dict)},
        )
        _wire_nested(child, nested_raw)
        wired.append(child)
    object.__setattr__(study, "_nested", wired)


class SimulationStudyMethods(Catalogued):
    """A collection of related `SimulationExperiment`s with shared provenance.

    Aggregates the experiments behind a published paper or analysis (model, DOI, year, citation, dataset) into one declarative YAML/Pydantic object.
    Load with `from_db(name)` for curated studies, `from_file(path)` for local YAML, or `from_openminds(...)` for JSON-LD provenance graphs.

    A study that declares `studies` is a study-of-studies: it aggregates other studies and owns whatever experiments, analyses and figures belong to none of them. The nested studies are `SimulationStudy` objects like this one, so the nesting is self-similar and recurses to any depth.

    The most-used entry points are [`get_experiment(id)`](#tvbo.specify.datamodel.SimulationStudy.get_experiment) to materialise a single run, [`cite()`](#tvbo.specify.datamodel.SimulationStudy.cite) for the formatted citation, and [`to_openminds(...)`](#tvbo.share.openminds.to_openminds) for JSON-LD export.
    """

    def study_label(self) -> str:
        """The name this study is addressed by — in a `--skip` list, a `count:` binding, or a run's progress line.

        The citekey first, then the recipe's own filename, and only then ``label``: a study's ``label`` is a human-readable title and is frequently a whole sentence, which no one can type into ``--skip`` and which reads as noise in a progress line.
        """
        for attr in ("citekey", "key"):
            value = getattr(self, attr, None)
            if value:
                return str(value)
        source = getattr(self, "_source_file", None)
        if source:
            return Path(source).stem
        return str(self.label) if getattr(self, "label", None) else "study"

    def nested_studies(self) -> list[tuple[str, SimulationStudyMethods]]:
        """This study's immediate sub-studies as ``(label, study)`` pairs.

        A sub-study spliced in by ``!include`` carries the file it came from, so it keeps its own ``_source_file`` and therefore its own results root, code directory and relative references — which is the whole point of nesting by pointer rather than by copy. A sub-study written inline has no file of its own and inherits this study's.

        Wired once when the study is loaded, so the tree is parsed exactly once however often it is walked.
        """
        from tvbo.specify.records import as_list

        wired = getattr(self, "_nested", None)
        if wired is None:
            wired = [self._adopt_inline(nested) for nested in as_list(getattr(self, "studies", None))]
            object.__setattr__(self, "_nested", wired)
        return [(study.study_label(), study) for study in wired]

    def _adopt_inline(self, nested):
        """An inline sub-study, sharing this one's source file when its own recipe named none.

        A nested study is already a study — the class is the same one — so this hands down the source file and nothing else.
        """
        study = nested
        if getattr(study, "_source_file", None) is None:
            study._source_file = getattr(self, "_source_file", None)
        return study

    def walk_studies(self, *, include_self: bool = True) -> list[tuple[str, SimulationStudyMethods]]:
        """Every study in this tree, each sub-study before the study that holds it.

        Depth first with the holder last, because that is the order the content depends in: a study's own analyses and figures may read what its sub-studies produced, never the other way round. *include_self* drops the outermost study, which is how a caller runs the tree without re-running the study it started from.
        """
        out: list[tuple[str, SimulationStudyMethods]] = []
        for label, nested in self.nested_studies():
            out.extend(nested.walk_studies(include_self=False))
            out.append((label, nested))
        if include_self:
            out.append((self.study_label(), self))
        return out

    def __repr__(self) -> str:
        key = self.key or "?"
        title = self.title or "Untitled Study"
        year = getattr(self, "year", "n.d.")
        doi = self.doi or "n/a"
        exps = getattr(self, "experiments", {}) or {}
        n_exp = len(exps)
        model_name = str(self.model) if self.model else "n/a"
        from tvbo.specify.records import as_list

        n_nested = len(as_list(getattr(self, "studies", None)))
        members = f", studies={n_nested}" if n_nested else ""
        return (
            f"SimulationStudy(\n"
            f"  key={key!r},\n"
            f"  title={title!r},\n"
            f"  year={year}, doi={doi!r},\n"
            f"  model={model_name!r}, experiments={n_exp}{members}\n"
            f")"
        )

    @classmethod
    def from_file(cls, filepath):
        """Load a study from a local YAML file.

        The document is read once, through `yaml_loader.load_as_dict`, which resolves anchors and `!include` fragments and normalises exactly as every other load path does, and it serves three readers. The study is constructed from a copy of it. Its raw experiment dicts are kept, so an experiment can be materialised through `SimulationExperiment.from_dict`, the path that iri-sources dynamics and coupling from the registry, which constructing the record does not, and that keeps every mapping in its declared order. And the nested studies are wired from it rather than by reloading each recipe: `!include` has already read every one of them, and a tree of twenty-odd studies parsed twice costs seconds on every command that only wants to know what it contains.

        The resolved absolute path is stored on the returned instance so that experiments materialised later can locate sibling data files, and the recipe's callable code is made importable — an explicit `code_source` when declared, else the `code/` directory beside the YAML — so custom builders and callables resolve by bare module name. A value an experiment of the tree takes through `used:` from its own result, through any chain of analyses and experiments, is refused here (:func:`tvbo.specify.elaboration.references.refuse_circular_bindings`), and so is a reference to a target quantity that cannot be read (:func:`tvbo.specify.sources.quantities.check_quantity_references`).

        Args:
            filepath: Path to the study YAML file.

        Returns:
            A `SimulationStudy` parsed from the file.
        """
        import copy

        from tvbo.specify.elaboration.references import refuse_circular_bindings
        from tvbo.specify.sources import yaml_loader
        from tvbo.specify.sources.code_source import register_recipe_code_paths
        from tvbo.specify.sources.quantities import check_quantity_references

        raw = yaml_loader.load_as_dict(filepath) or {}
        # a copy, so the record shares nothing with the raw dicts kept beside it; built as a document is, so its experiments stay records until one is materialised
        study = yaml_loader.construct(copy.deepcopy(raw), cls)
        study._source_file = str(Path(filepath).resolve())
        register_recipe_code_paths(study._source_file, getattr(study, "code_source", None))
        raw_experiments = {e.get("id"): e for e in (raw.get("experiments") or []) if isinstance(e, dict)}
        object.__setattr__(study, "_raw_experiments", raw_experiments)
        _wire_nested(study, raw)
        study.hand_down_theme()
        for _, member in study.walk_studies():
            check_quantity_references(member)
            refuse_circular_bindings(member)
        return study

    def hand_down_theme(self, inherited=None) -> None:
        """Give every figure of this study, and of the studies nested in it, the theme it is drawn in, *inherited* where the study states none.

        A study states its look once, in ``theme``, and each figure in its ``figures`` list takes it, whichever file the figure record was included from: a figure is drawn in the look of the study that prints it. A nested study that states no theme takes its parent's, so a paper's rule reaches the studies it aggregates, and one that states its own keeps it.
        """
        from tvbo.specify.records import as_list

        theme = self.theme or inherited
        figures = as_list(self.figures)
        if figures:
            from tvbo.report.figures.theme import adopt_theme  # only a study that draws needs the figure adapter loaded

            for figure in figures:
                adopt_theme(figure, theme)
        for child in as_list(getattr(self, "_nested", None) or self.studies):
            child.hand_down_theme(theme)

    def cite(self):
        """Return the formatted citation for this study.

        Returns:
            The citation string resolved from the study's `key`.
        """
        from tvbo.explore.bibliography import get_citation

        return get_citation(self.key)

    def experiment_ids(self) -> list:
        """The declared experiment ids, in recipe order."""
        return [getattr(e, "id", None) for e in (getattr(self, "experiments", None) or [])]

    def run(self, root=None, *, backend: str | None = None, figures: bool = True):
        """Run the whole study in process — every experiment, its analyses, its declared figures — and return what it produced.

        The Python entry point to what ``tvbo run <recipe>.yaml`` does from a shell, through the same function (:func:`tvbo.run.study.run.run_study`), so a notebook and the CLI cannot drift apart: every container the run writes records the run in its sidecar either way. Use it wherever the containers are wanted as objects rather than as files: a docs page, a notebook, an embedding application.

        A study-of-studies runs through the same tree walk the CLI takes: every nested study first, in its own directory, then this study's own content, then the results manifest — and each nested study's own `StudyResult` comes back under `StudyResult.studies`.

        Args:
            root: The study root this run writes into — containers land in its results directory, figures in its figures directory, and every layer's ``used:`` resolves against it. Defaults to the recipe's own directory, which is what the CLI uses; point it elsewhere to keep a run's outputs out of the tree the recipe is committed in.
            backend: Backend for each experiment that does not declare its own.
            figures: Render the study's declared ``figures:`` once the experiments finish.

        Returns:
            A [`StudyResult`](#tvbo.run.results.study.StudyResult) — the experiments' containers by id, the analyses by name, the rendered figures, and any nested studies.

        Raises:
            ValueError: The study was built in memory, so there is no recipe to resolve its relative paths against.
            tvbo.run.study.errors.StudyRunError: The run refused its input or could not finish; the message says why.
        """
        from tvbo.run.study.options import RunOptions
        from tvbo.run.study.run import has_nested, nested_root, run_study, run_tree

        spec = getattr(self, "_source_file", None)
        if not spec:
            raise ValueError(
                "run() needs the recipe this study was loaded from, to resolve its relative paths; "
                "load it with SimulationStudy.from_file(...) or from_db(...) rather than constructing it in memory."
            )
        recipe_dir = Path(spec).resolve().parent
        base = Path(root).resolve() if root is not None else recipe_dir
        base.mkdir(parents=True, exist_ok=True)

        if not has_nested(self):
            run_study(self, str(spec), base=base, options=RunOptions(backend=backend), figures=figures)
            return self._collect(base)

        run_tree(self, str(spec), backend=backend, figures=figures, base=base)

        def collect(study, root):
            """*study*'s result with its sub-studies' at every depth, each read from where `run_tree` ran it."""
            nested = {
                label: collect(
                    sub,
                    nested_root(base, recipe_dir, label) or Path(getattr(sub, "_source_file", None) or spec).resolve().parent,
                )
                for label, sub in study.nested_studies()
            }
            return study._collect(root, studies=nested)

        return collect(self, base)

    def _collect(self, base: Path, studies=None):
        """The `StudyResult` describing what a completed run left under *base*.

        Reading the outcome is separated from causing it so that a nested study, whose run this object did not drive, is described by exactly the same code as the study that owns it.
        """
        from tvbo.report.figures.render import figure_image
        from tvbo.run.results.study import StudyResult
        from tvbo.specify.records import as_list
        from tvbo.specify.sources.study_layout import study_path

        fig_dir = study_path("figures", base)
        drawn = [image for fig in as_list(getattr(self, "figures", None)) if (image := figure_image(fig, fig_dir, base))]
        return StudyResult(
            self,
            base,
            study_path("results", base),
            getattr(self, "experiments", None) or [],
            drawn,
            studies=studies,
        )

    def report(
        self, format: str = "markdown", *, outputfile: str | None = None, result=None, reuse_assets: bool = False, **options
    ) -> str:
        """Render the study's report: its declared ``document`` when it has one, else its Methods.

        Args:
            format: ``markdown`` / ``md``, ``qmd`` or ``pdf``; a study with a ``document`` also takes ``gfm``, which keeps the raw HTML GitHub renders (a light and a dark figure, a folded section).
            outputfile: Write the render here.
            result: The study's run, for the document's figure and tree blocks; :meth:`StudyResult.report` passes its own.
            reuse_assets: Render the document's figure and tree blocks from the files a previous render wrote, without a run.
            **options: The Methods options of :meth:`methods`, for a study without a document.

        Raises:
            ValueError: Methods options were given to a study whose report is its document.
        """
        if getattr(self, "document", None) is None:
            return self.methods(format, outputfile=outputfile, **options)
        if options:
            raise ValueError(
                f"this study's report is its declared document, which takes no Methods options {sorted(options)}; a `methods` block renders the Methods inside it"
            )

        from tvbo.report.document import study_document

        return study_document.render(self, format, outputfile=outputfile, result=result, reuse_assets=reuse_assets)

    def methods(
        self,
        format: str = "markdown",
        part: str = "main",
        level: int = 2,
        equations: str = "semantic",
        orient: str = "auto",
        experiments=None,
        outputfile: str | None = None,
        derivative_notation: str = "dot",
        mul_symbol: str | None = None,
        reorder: bool = False,
        shows: tuple[str, ...] = ("models", "experiments", "comparison"),
        known=(),
        tests: dict[str, str] | None = None,
        prefix: str = "",
    ) -> str:
        r"""Render one Methods section for the whole study.

        Experiments that share a model share its equations and its symbol table; a model that merely varies a sibling contributes only its delta. Everything the experiments hold in common is stated once, and the comparison table carries only what actually differs — so a seven-experiment study stops emitting seven copies of the same six equations and three copies of the same parameter table.

        Args:
            format: ``markdown`` / ``md`` (``\\tag`` numbering), ``qmd`` (Quarto ``{#eq-…}`` / ``{#tbl-…}`` anchors), or ``pdf``.
            part: ``main``, ``supplementary`` or ``all`` — which experiments carry their full paragraph and their row in the comparison tables, read from each experiment's declared ``part``. ``supplementary`` renders in full only the models no main experiment uses and refers to the main section for the others, so a document printing both parts carries each model and anchor once, and it is printed in the document that prints the main part, whose anchors its references name; ``part`` never changes what runs.
            level: Heading depth of the model sections, so the block nests under the section that hosts it; experiments sit one level deeper.
            equations: ``semantic`` anchors on model and variable (stable when an experiment is inserted), ``sequential`` anchors on the number, ``none`` leaves equations unnumbered.
            orient: ``auto`` keeps the experiment table narrow, or pin it with ``rows`` / ``columns`` (where the *experiments* go) so the Methods keeps its shape.
            experiments: The experiments to describe, by id or already built; defaults to all of them.
            outputfile: Write the render here; the extension (``.md`` / ``.qmd`` / ``.pdf``) overrides ``format``.
            derivative_notation: ``dot`` for :math:`\\dot x`, anything else for ``dx/dt``.
            mul_symbol: Passed to the LaTeX printer.
            reorder: Print each equation's terms in SymPy's canonical order rather than as the recipe writes them (:func:`tvbo.report.document.equations.equation_latex`).
            shows: The blocks printed, of ``models``, ``experiments`` and ``comparison``, so a document can place each under a heading of its own.
            known: The experiments, by id or already built, whose models and shared settings the document describes elsewhere: they are not described here, and an experiment states only where it differs from them.
            tests: What each experiment tests, as text, by its id.
            prefix: Put before the anchor of every equation, for a document that prints the section more than once.
        """
        ext_format = {".md": "markdown", ".markdown": "markdown", ".qmd": "qmd", ".pdf": "pdf"}
        if outputfile:
            ext = os.path.splitext(outputfile)[1].lower()
            if ext not in ext_format:
                raise ValueError("outputfile extension must be one of: .md, .qmd, .pdf")
            format = ext_format[ext]
        if format not in ("markdown", "md", "qmd", "pdf"):
            raise ValueError("format must be one of: markdown, md, qmd, pdf")
        if part not in ("main", "supplementary", "all"):
            raise ValueError("part must be one of: main, supplementary, all")

        ids = self.experiment_ids() if experiments is None else [*known, *experiments]
        from tvbo.common import templates
        from tvbo.report import document as report
        from tvbo.report.document.equations import Equations

        render = templates.render(
            "tvbo-report-study.md.mako",
            experiments=[self.get_experiment(e) if isinstance(e, (str, int)) else e for e in ids],
            part=part,
            level=level,
            fmt="qmd" if format == "qmd" else "markdown",
            eqs=Equations(equations, "qmd" if format == "qmd" else "markdown", prefix),
            shows=shows,
            known={str(getattr(e, "id", e)) for e in known},
            tests=tests or {},
            orient=orient,
            derivative_notation=derivative_notation,
            mul_symbol=mul_symbol,
            reorder=reorder,
        )

        if outputfile:
            if format == "pdf":
                report.to_pdf(render, outputfile)
            else:
                with open(outputfile, "w", encoding="utf-8") as fh:
                    fh.write(render)
        return render

    def get_experiment(self, experiment_id):
        """Retrieve a single experiment by its declared id."""
        from tvbo.run.study.recording import study_id
        from tvbo.specify.datamodel import SimulationExperiment
        from tvbo.specify.sources.origin import loading_from

        exps = getattr(self, "experiments", None) or []
        source_file = getattr(self, "_source_file", None)
        raw_experiments = getattr(self, "_raw_experiments", None) or {}
        for exp_dm in exps:
            if getattr(exp_dm, "id", None) == experiment_id:
                with loading_from(source_file):
                    # The document construction path merges iri-sourced dynamics and coupling from the registry, which from_datamodel skips; the raw authored dict goes in as declared, the record only when no raw dict was kept.
                    raw = raw_experiments.get(experiment_id)
                    if isinstance(raw, dict):
                        exp = SimulationExperiment.from_dict(raw)
                    else:
                        from tvbo.specify.records import to_yaml

                        exp = SimulationExperiment.from_string(to_yaml(exp_dm))
                    if source_file:
                        exp._source_file = source_file
                    # Where a `cohort` reference of the experiment's network is declared.
                    exp._study_datasets = getattr(self, "datasets", None)
                    # The study its runs are recorded under, which the experiment cannot tell from its own fields.
                    exp._study_id = study_id(self, source_file or "")
                return exp
        available = [getattr(e, "id", None) for e in exps]
        raise KeyError(f"Experiment {experiment_id!r} not found. Available: {available}")

    # ---- OpenMINDS JSON-LD conversion ----
    def to_openminds(
        self, filepath: str | Path | None = None, results: str | Path | None = None, subject_details: bool = False
    ) -> dict:
        """The openMINDS v5.0 graph of this study's recorded runs, as JSON-LD, also written to *filepath* when given.

        Each recorded run of one of its experiments is a ``Simulation`` and each of an analysis a ``DataAnalysis``, with its environment, the study file it read, the containers of other runs it read and what it wrote; one ``WorkflowExecution`` holds them all (`tvbo.share.openminds.to_openminds`). *results* is the directory the runs wrote into when they were redirected (``tvbo run -o``). Paths are relative to where the graph is written, so it reads back from there. The sex, age and diagnosis of subjects are left out unless *subject_details* asks for them. Needs the ``openminds`` extra.

        Raises:
            ValueError: The study was not loaded from a file or has no recorded run, or the graph does not validate against openMINDS.
        """
        from tvbo.share.openminds import to_openminds

        return to_openminds(self, filepath, results, subject_details)

    @classmethod
    def from_openminds(cls, source: str | Path | dict, root: str | Path | None = None) -> SimulationStudyMethods:
        """The study whose runs an openMINDS graph records: the study file every run read (`tvbo.share.openminds.study_from_openminds`).

        Args:
            source: The graph, as a file path or as JSON-LD.
            root: The directory the graph's paths are relative to; by default the directory of the graph file.
        """
        from tvbo.share.openminds import study_from_openminds

        return study_from_openminds(source, root=root)
