"""What an engine cannot run as a kit, refused before anything is written."""

from __future__ import annotations

from pathlib import Path

from tvbo.run.axes import writes_per_subject
from tvbo.run.study.errors import CELL_ERRORS, StudyRunError
from tvbo.run.workflow.kit.frozen import authoring_results
from tvbo.run.workflow.outputs import gathers
from tvbo.specify.elaboration.references import of_another_study, reference_experiment

_NEXTFLOW_SLOTS = ("executor", "queue", "options", "env")
"""The engine-block slots the Nextflow emitter writes: two into nextflow.config by name, `options` as process directives, `env` as exports in the task script."""


def refuse_unrendered_nextflow_slots(block: dict) -> None:
    """Stop a Nextflow kit whose engine block sets a slot the emitter writes nowhere, naming it and the slot that takes its place."""
    unrendered = sorted(k for k, v in (block or {}).items() if k not in _NEXTFLOW_SLOTS and v not in (None, "", [], {}))
    if unrendered:
        raise StudyRunError(
            f"workflow.nextflow sets {', '.join(unrendered)}, which the Nextflow emitter writes nowhere, so the tasks would run without it. "
            "State it as a process directive through `options`, e.g. `options: [{name: memory, value: '16 GB'}]`, `{name: time, value: '2h'}`, "
            "`{name: clusterOptions, value: '--account=...'}` or `{name: beforeScript, value: 'module load ...'}`."
        )


def refuse_network_references(experiment, parameter_networks) -> None:
    """Stop a kit whose experiment reads an array out of a network file a reference names by ``iri``, other than one of *parameter_networks*, the networks its parameters read (:func:`_networks_parameters_read`).

    A kit carries the files of the experiment's dataset, the containers of the analyses and experiments it reads and the networks its parameters read (:func:`_freeze_referenced_networks`); any other network file named by a reference is none of these, so the run would fail on the node looking for it. A curated network (``tvbo:<id>``) is installed with the package on the node and passes.
    """
    import tvbo
    from tvbo.specify.sources.files import names_a_network

    package = Path(tvbo.__file__).resolve().parent
    source_dir = experiment.reference_context().get("source_dir")
    frozen = {id(used) for used, _ in parameter_networks}
    named = []
    for ref in experiment.declared_references():
        path = names_a_network(ref, source_dir)
        if path is not None and id(ref) not in frozen and package not in Path(path).resolve().parents:
            named.append(ref)
    if named:
        raise StudyRunError(
            f"Experiment {getattr(experiment, 'id', None)!r} reads {getattr(named[0], 'output', None)!r} from the network `{named[0].iri}` through a reference, and a kit does not carry a network file a reference names. "
            "Read it in an analysis and point the experiment at that analysis: its container travels with the kit."
        )


def binds_a_kit_result(experiment, in_kit) -> bool:
    """Whether an argument of *experiment* is bound to the result of an experiment the kit runs (:meth:`SimulationExperiment.bound_arguments`), whose value exists only once that rule has run, so the code is rendered on the node after it and no script is frozen."""
    source_file = getattr(experiment, "_source_file", None)
    return any(reference_experiment(argument.used, source_file) in in_kit for _, argument in experiment.bound_arguments())


def binds_per_subject(experiment) -> list[str]:
    """The sources of the arguments of *experiment* bound to a value of the running subject's own (:meth:`SimulationExperiment.bound_arguments`), as ``cohort '<name>'`` for a cohort reference that follows the run and ``experiment <id>`` for the result of an experiment saved as one shard per subject (:func:`tvbo.specify.sources.containers.saved_per_subject`); empty when there is none. No script frozen before a subject runs holds such a value, so the code is rendered on the node."""
    from tvbo.specify.sources.cohort import follows_run
    from tvbo.specify.sources.containers import saved_per_subject
    from tvbo.specify.sources.references import reference_results_root

    source_file = getattr(experiment, "_source_file", None)
    root = reference_results_root(source_dir=Path(source_file).parent if source_file else None)
    sources = []
    for _, argument in experiment.bound_arguments():
        source = reference_experiment(argument.used, source_file)
        if follows_run(argument.used):
            sources.append(f"cohort {argument.used.cohort!r}")
        elif root is not None and saved_per_subject(root, source):
            sources.append(f"experiment {source}")
    return sources


def refuse_per_subject_values_without_subjects(experiment) -> None:
    """Raise, naming the experiment and its sources, where *experiment* binds a value saved per subject (:func:`binds_per_subject`) but runs for no subject of its own (:func:`tvbo.run.axes.writes_per_subject`), so its rule would find no one value to read on the node."""
    sources = binds_per_subject(experiment)
    if sources and not writes_per_subject(experiment):
        raise ValueError(
            f"Experiment {experiment.id} binds an argument to {', '.join(sources)}, which is saved per subject, but runs for no subject of its own, so no rule of the kit has one value to read. Fan the experiment over its dataset's subjects, or bind a value that is not saved per subject."
        )


def refuse_results_of_another_study(experiment) -> None:
    """Raise, naming them, for the ``used:`` references of *experiment* to another study's results (:func:`tvbo.specify.elaboration.references.of_another_study`): a kit stages only its own study's results, so on the node such a reference would find none, or this study's result of the same name."""
    source_file = getattr(experiment, "_source_file", None)
    foreign = [str(ref.iri) for ref in experiment.declared_references() if of_another_study(ref, source_file)]
    if foreign:
        raise ValueError(
            f"Experiment {experiment.id} reads a result of another study ({', '.join(foreign)}), which a kit does not stage. Copy that result into this study's results and reference it there, or run the experiment outside a kit."
        )


def refuse_clashing_rules(exp_plans, kit_analyses: dict, figures) -> None:
    """Stop the emission where two declarations of a study kit would render as one Snakemake rule: a rule name keeps only the letters and digits of what it is named for (:func:`_rule_key`) and a fanned rule's gather appends ``_gather``, so an experiment or analysis ``a-b`` meets ``a_b``, and the gather of ``x`` meets ``x_gather``."""
    owners = [(ep, f"experiment {ep['key']}") for ep in exp_plans]
    owners += [(r, f"analysis {name!r}") for name, r in kit_analyses.items() if r["rule_name"]]
    rules = [(rule["rule_name"], what) for rule, what in owners]
    rules += [(f"{rule['rule_name']}_gather", f"the gather of {what}") for rule, what in owners if gathers(rule)]
    rules += [(f["rule_name"], f"figure {f['name']!r}") for f in figures]
    seen: dict[str, str] = {}
    for rule, what in rules:
        if rule in seen:
            raise StudyRunError(f"{seen[rule]} and {what} would both be the Snakemake rule {rule}; rename one of them.")
        seen[rule] = what


def refuse_cells_run_otherwise(experiment, frozen: Path, key: str, networks: list) -> None:
    """Stop the emission where a whole-run cell of *experiment* would run otherwise from the spec the kit froze at *frozen* than from the study's own (:func:`tvbo.run.cells.refuse_kit_cells`), *networks* the network each cell built when its plan built it (:attr:`tvbo.run.workflow.planner.WorkflowPlan.cell_networks`), naming the experiment by its *key*. A layer the frozen network reads through `used:` is read from the results of the authoring study, as the kit's frozen script reads it (:func:`tvbo.run.workflow.kit.frozen.authoring_results`)."""
    from tvbo.run.cells import refuse_kit_cells
    from tvbo.specify.datamodel import SimulationExperiment

    try:
        spec = SimulationExperiment.from_file(frozen)
        spec.bind_network_references(authoring_results(experiment))
        refuse_kit_cells(experiment, spec, networks)
    except CELL_ERRORS as exc:
        raise StudyRunError(f"experiment {key}: {exc}") from exc
