"""The `workflow` block of a study, an experiment or a figure as one configuration per engine."""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from typing import Any

from tvbo.run.workflow.engines import ENGINES
from tvbo.specify.records import is_unset


@dataclass(frozen=True)
class Overrides:
    """What a command sets over the `workflow` blocks of a study: the *values*, nested as the block is, and the *records* of each assignment as it was given, which a plan states."""

    values: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)

    def without(self, *keys: str) -> tuple[Overrides, dict[str, Any]]:
        """These without the top-level *keys*, and the values those had."""
        rest = {key: value for key, value in self.values.items() if key not in keys}
        return Overrides(rest, self.records), {key: value for key, value in self.values.items() if key in keys}


def _normalize_env(raw) -> list[dict[str, str]]:
    """Canonicalise an engine block's ``env`` into a shell-ready list.

    Accepts every shape :func:`_pairs_to_map` does — the YAML list form ``[{name, value}]`` and the mapping form ``{NAME: value}`` produced by ``--set slurm.env.NAME=value`` — so a name given twice keeps its last value. Booleans lower to ``true``/``false``; every value is shell-quoted so the template can emit ``export NAME=value`` verbatim without branching on shape or escaping.
    """
    return [{"name": name, "value": shlex.quote(value)} for name, value in _named_values(raw)]


def _pairs_to_map(items) -> dict[str, Any]:
    """Flatten a name-keyed slot (YAML ``[{name, value}]`` list or schema/CLI map) into a plain ``{name: value}`` dict."""
    if isinstance(items, dict):
        return {k: (v.get("value") if isinstance(v, dict) else v) for k, v in items.items()}
    out: dict[str, Any] = {}
    if isinstance(items, (list, tuple)):
        for item in items:
            if isinstance(item, dict) and item.get("name") is not None:
                out[item["name"]] = item.get("value")
    return out


#: Engine-block slots that are name-keyed lists in YAML but must merge by name.
_ENGINE_MAP_SLOTS = ("env", "options")


def canonicalize_engine_maps(block: dict) -> dict:
    """Rewrite each engine block's name-keyed slots (env, options) to maps in place.

    The YAML author writes ``env: [{name, value}]`` (a list) while ``--set slurm.env.X=v`` yields a mapping; representing both as a name-keyed map lets the workflow merge (study < experiment < --set) override single entries by name instead of replacing the whole list. The plan later lowers each map back to a list via :func:`_normalize_env` / :func:`_normalize_directives`.
    """
    for engine in ENGINES:
        eng = block.get(engine)
        if isinstance(eng, dict):
            for slot in _ENGINE_MAP_SLOTS:
                if slot in eng:
                    eng[slot] = _pairs_to_map(eng[slot])
    return block


def _normalize_directives(raw) -> list[dict[str, str]]:
    """Canonicalise an engine block's ``options`` into a ``[{name, value}]`` list.

    Same name-keyed shapes as :func:`_normalize_env`, but the values are scheduler directive tokens (e.g. a Slurm ``#SBATCH --<name>=<value>`` line), not shell words, so they are emitted verbatim rather than shell-quoted.
    """
    return [{"name": name, "value": value} for name, value in _named_values(raw)]


def _named_values(raw) -> list[tuple[str, str]]:
    """``(name, value)`` string pairs of a name-keyed slot, booleans lowered to ``true``/``false`` and nameless entries dropped."""
    return [
        (str(name), str(value).lower() if isinstance(value, bool) else str(value))
        for name, value in _pairs_to_map(raw).items()
        if name is not None
    ]


def _as_lines(raw) -> list[str]:
    """Normalize a shell-line field (``setup``) to a list of strings.

    A string (or any scalar) becomes a single line; a list/tuple is stringified per element. So ``--set slurm.setup="conda activate env"`` yields one line, not one line per character, and a bare scalar does not raise.
    """
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x) for x in raw]
    return [str(raw)]


def requests_gpu(gres) -> bool:
    """Whether a SLURM ``gres`` asks for a GPU: ``gpu``, ``gpu:2`` or ``gpu:a100:1``, alone or as one entry of a comma-separated list."""
    return any(entry.split(":", 1)[0].strip() == "gpu" for entry in str(gres or "").split(","))


def accelerator(owner) -> str:
    """The ``execution.accelerator`` *owner*, an experiment or an analysis, declares, lower-cased; empty when it declares none."""
    return str(getattr(getattr(owner, "execution", None), "accelerator", "") or "").lower()


def holds_gpu(owner, *blocks: dict[str, Any]) -> bool:
    """Whether a job of *owner*, an experiment or an analysis, runs on a GPU: it declares the ``gpu`` accelerator, or one of its engine *blocks* asks for one (``gres``)."""
    return accelerator(owner) == "gpu" or any(requests_gpu(b.get("gres")) for b in blocks)


def engine_resources(spec: dict[str, Any], engine: str, owner) -> dict[str, Any]:
    """The block of *engine* under the merged workflow *spec*: its own, filled with what maps across engines from the Slurm block, ``env``, ``options`` and ``setup`` normalised, and a GPU (``gres``) where *owner*, an experiment or an analysis, declares a ``gpu`` accelerator and the block pins none.

    Resources (``cpus_per_task``, ``mem``, ``time``, ``env``, ``setup``, …) map across engines (``WorkflowEngineConfig``): Snakemake orchestrates Slurm through its executor, so it also takes the Slurm scheduler identity; Nextflow takes only ``env``, the one shared slot its emitter writes, and refuses the rest when its own block states them. The engine's own block wins where it sets a key.
    """
    block = dict(spec.get(engine) or {})
    if engine != "slurm":
        shared = ["cpus_per_task", "mem", "time", "modules", "venv", "env", "setup"]
        if engine == "snakemake":
            shared += ["partition", "account", "gres"]
        elif engine == "nextflow":
            shared = ["env"]
        slurm = spec.get("slurm") or {}
        block.update({k: slurm[k] for k in shared if k not in block and k in slurm})
    if "env" in block:
        block["env"] = _normalize_env(block["env"])
    if "options" in block:
        block["options"] = _normalize_directives(block["options"])
    if "setup" in block:
        block["setup"] = _as_lines(block["setup"])
    if accelerator(owner) == "gpu" and engine in ("slurm", "snakemake"):
        block.setdefault("gres", "gpu:1")
    return block


def workflow_config_from_spec(spec: dict) -> Any:
    """Rebuild a datamodel ``WorkflowConfig`` from the merged workflow spec dict.

    Lets an emitted kit freeze the *effective* configuration (study < experiment < ``--set``) into its spec, so the spec re-emits identically without the flags being re-supplied — full, self-contained provenance. Returns ``None`` when the spec carries no workflow settings.
    """
    from tvbo.specify import datamodel as dm

    if not spec:
        return None
    wc = dm.WorkflowConfig()
    for key in ("out_dir", "container", "container_binds", "container_args", "retries", "rng", "chunk"):
        if spec.get(key) is not None:
            setattr(wc, key, spec[key])
    dist = spec.get("distribute")
    if isinstance(dist, dict):
        dc = dm.DistributionConfig()
        for key in ("by", "chunk"):
            if dist.get(key) is not None:
                setattr(dc, key, dist[key])
        if dist.get("vectorize"):
            dc.vectorize = list(dist["vectorize"])
        if dist.get("workflow"):
            dc.workflow = list(dist["workflow"])
        wc.distribute = dc
    for engine in ENGINES:
        blk = spec.get(engine)
        if isinstance(blk, dict) and blk:
            setattr(wc, engine, _engine_config_from_dict(blk))
    return wc


def _engine_config_from_dict(blk: dict) -> Any:
    """Rebuild a ``WorkflowEngineConfig`` from a merged engine block (env/options as name-keyed maps or lists, values raw so they re-quote cleanly on the next emit)."""
    from tvbo.specify import datamodel as dm

    ec = dm.WorkflowEngineConfig()
    for key in (
        "cpus_per_task",
        "mem",
        "time",
        "gres",
        "partition",
        "account",
        "cores",
        "jobs",
        "executor",
        "queue",
        "venv",
        "mail_type",
        "mail_user",
        "array_chunk",
    ):
        if blk.get(key) is not None:
            setattr(ec, key, blk[key])
    if blk.get("modules"):
        ec.modules = list(blk["modules"])
    if blk.get("setup"):
        ec.setup = _as_lines(blk["setup"])
    env_map = _pairs_to_map(blk.get("env")) if blk.get("env") else {}
    if env_map:
        ec.env = [dm.EnvironmentVariable(name=str(n), value=str(v)) for n, v in env_map.items()]
    opt_map = _pairs_to_map(blk.get("options")) if blk.get("options") else {}
    if opt_map:
        ec.options = [dm.SchedulerDirective(name=str(n), value=str(v)) for n, v in opt_map.items()]
    return ec


def merge_workflow_spec(study, experiment=None) -> dict[str, Any]:
    """Merge the study's ``workflow`` defaults with an experiment's ``workflow``.

    The experiment block refines the study block: only the fields it sets take precedence, the rest are inherited. Pass the experiment object directly — it need not carry a ``key``. With no experiment, only the study block is returned.
    """
    from tvbo.specify.records import deep_merge

    base = canonicalize_engine_maps(as_plain_dict(getattr(study, "workflow", None)))
    override = canonicalize_engine_maps(as_plain_dict(getattr(experiment, "workflow", None)) if experiment is not None else {})
    return deep_merge(base, override)


def as_plain_dict(obj) -> dict[str, Any]:
    """Convert a (possibly nested) LinkML object into a plain dict tree.

    Unset fields are dropped so an experiment's ``workflow`` block overrides only the keys it names when merged onto the study default. LinkML spells an unset scalar ``None`` and an unset multivalued slot ``[]`` — both mean "not declared", and both must be dropped: an experiment that overrides only its walltime still carries ``container_binds: []``, which would otherwise replace the study's binds with nothing and strip the mounts off that experiment's tasks. An empty container is therefore never distinguishable from an absent one here, so a list cannot be *cleared* by an override, only replaced.
    Always returns a dict (an empty one for ``None``).
    """
    plain = _plainify(obj)
    return plain if isinstance(plain, dict) else {}


def _plainify(obj):
    """Recursively turn LinkML objects / containers into plain Python values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _plainify(v) for k, v in obj.items() if not is_unset(v)}
    if isinstance(obj, (list, tuple)):
        return [_plainify(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return {k: _plainify(v) for k, v in vars(obj).items() if not k.startswith("_") and not is_unset(v)}
    return obj
