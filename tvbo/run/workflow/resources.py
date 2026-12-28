"""What a rule asks its scheduler for: memory, time, a device."""

from __future__ import annotations

import json
from typing import Any

#: Slurm's ``--mem`` suffixes as multiples of a mebibyte: Slurm sizes are binary (``--mem=8G`` reserves 8 GiB = 8192 MiB) and Snakemake's ``mem_mb`` is handed back to it as a bare number in the same unit, so a decimal conversion would reserve ~2.4% less than the recipe asked for and OOM-kill a task sized to its own declared limit.
_MEM_UNIT_MIB = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024**2, "P": 1024**3}


def mem_mb(mem) -> int | None:
    """``'8G'``/``'8GB'``/``'512M'``/``'2000'`` -> integer mebibytes.

    Feeds Snakemake's ``mem_mb`` resource, which the SLURM executor renders as ``--mem``. Every suffix ``sbatch --mem`` accepts is understood; an unrecognised one returns ``None`` rather than a wrong number, and the caller omits the resource. A sub-mebibyte request rounds up to 1, since 0 would reserve nothing.
    """
    if not mem:
        return None
    s = str(mem).strip().upper().rstrip("B")
    factor = _MEM_UNIT_MIB.get(s[-1:], None)
    try:
        if factor is not None:
            return max(1, int(float(s[:-1]) * factor))
        return max(1, int(float(s)))
    except ValueError:
        return None


def runtime_minutes(t) -> int | None:
    """A SLURM walltime -> integer minutes, for Snakemake's ``runtime`` resource.

    Accepts every spelling ``sbatch --time`` documents: ``minutes``, ``minutes:seconds``, ``hours:minutes:seconds``, ``days-hours``, ``days-hours:minutes`` and ``days-hours:minutes:seconds``. The day-prefixed forms matter — without them a ``3-00:00:00`` walltime parses as nothing, the ``runtime`` resource is omitted, and jobs silently inherit the partition default instead of the declared limit. Any leftover seconds round up to a whole minute. Returns ``None`` when unset or unparseable.
    """
    if not t:
        return None
    s = str(t).strip()
    day_part, sep, clock = s.partition("-")
    try:
        days = int(day_part) if sep else 0
        parts = [int(x) for x in (clock if sep else s).split(":")]
        if sep:  # days-hours[:minutes[:seconds]]
            hours, minutes, seconds = (parts + [0, 0])[:3]
        elif len(parts) == 3:  # hours:minutes:seconds
            hours, minutes, seconds = parts
        elif len(parts) == 2:  # minutes:seconds
            hours, minutes, seconds = 0, parts[0], parts[1]
        else:  # bare minutes
            hours, minutes, seconds = 0, parts[0], 0
        return days * 1440 + hours * 60 + minutes + (1 if seconds else 0)
    except (ValueError, IndexError):
        return None


def host_block(block: dict[str, Any]) -> dict[str, Any]:
    """*block* without its ``gres`` allocation, for a job that computes on the host: the ``gres`` and the ``options`` declared with it are dropped, and its partition is emptied, which a Snakemake rule renders as ``slurm_partition=""`` so the job runs on the cluster's default partition and not on the profile's, which a GPU study sets to its GPU one."""
    return {**{k: v for k, v in block.items() if k not in ("gres", "options")}, "partition": ""}


def gpu_where_asked(block: dict[str, Any], own: dict[str, Any], profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """The allocation of a rule that holds a GPU only where *own*, the block its own declaration sets, asks for one, out of *block*, the block it inherits merged with *own*: any other runs on the host (:func:`host_block`), on the partition and with the options *own* names, if any. Where only the kit's *profile*, the block its default partition comes from, asks for a GPU, a rule that names no partition, or the profile's, would land on the profile's GPU partition, so its partition alone is emptied and its options are kept. A GPU the study's block or a ``--set`` override asks for is the experiments'."""
    if own.get("gres"):
        return block
    if block.get("gres"):
        return host_block(block) | {k: own[k] for k in ("partition", "options") if k in own}
    profile = profile or {}
    if profile.get("gres") and block.get("partition") in (None, profile.get("partition")):
        return {**block, "partition": own.get("partition", "")}
    return block


_UNASKED = {"gres": '""', "nvmap_max": 0}
"""What the job of a cell takes for a resource its own block asks none of, where another cell's does (:func:`rule_resources`): no ``gres``, and an uncapped batch."""


_ATTEMPT = "lambda wildcards, attempt: "
"""How a resource that rises with each attempt opens (:func:`rule_resources`)."""


def rule_resources(
    block: dict[str, Any],
    retries: int = 0,
    caps_batch: bool = False,
    cells: tuple[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """The Snakemake ``resources:`` of a rule allocated *block*, each ``{key: python literal}`` as the rule renders it.

    The SLURM executor reads ``cpus_per_task``, ``mem_mb`` and ``runtime`` (:func:`mem_mb`, :func:`runtime_minutes`) plus ``slurm_partition`` and ``slurm_account``, which are per rule since an experiment or an analysis declares its own; the profile carries the study-wide default for a rule that declares none, and an empty partition (:func:`host_block`) overrides it with the cluster's default. A ``gres`` is the executor's own resource, since it builds ``--gres`` itself and rejects the flag in ``slurm_extra``. ``options`` pass through verbatim: a number bare, any other value quoted. With *retries*, each attempt raises the rule's time and its memory, except that a rule holding a ``gres`` whose code *caps_batch* (an experiment's, which reads ``TVBO_NVMAP_MAX``) keeps its host memory and caps its on-device batch instead (``nvmap_max``, a resource, since Snakemake hands ``attempt`` to resource callables only).

    With *cells* (:attr:`WorkflowPlan.cell_blocks`), ``(wildcard, {label: block})``, each job takes the resources of its own cell's block in place of *block*'s, those of each cell computed as above: a resource every cell takes alike is that one, and any other is read by the job's wildcard, a cell whose block asks none of it taking :data:`_UNASKED`'s, so a cpu cell's memory rises with each attempt while a gpu cell keeps its memory and caps its batch.
    """
    if cells:
        wildcard, blocks = cells
        each = {label: rule_resources(b, retries, caps_batch) for label, b in blocks.items()}
        out = {}
        for key in dict.fromkeys(k for resources in each.values() for k in resources):
            values = {label: resources.get(key, _UNASKED.get(key)) for label, resources in each.items()}
            if len(set(map(str, values.values()))) == 1:
                out[key] = next(iter(values.values()))
            else:
                taken = ", ".join(f"{label!r}: {str(v).removeprefix(_ATTEMPT)}" for label, v in values.items())
                out[key] = f"{_ATTEMPT}{{{taken}}}[wildcards.{wildcard}]"
        return out
    out: dict[str, Any] = {}
    if block.get("cpus_per_task"):
        out["cpus_per_task"] = int(block["cpus_per_task"])
    for key, value in (("mem_mb", mem_mb(block.get("mem"))), ("runtime", runtime_minutes(block.get("time")))):
        if value is not None:
            out[key] = value
    if block.get("partition") is not None:
        out["slurm_partition"] = json.dumps(str(block["partition"]))
    if block.get("account"):
        out["slurm_account"] = json.dumps(str(block["account"]))
    if block.get("gres"):
        out["gres"] = json.dumps(str(block["gres"]))
    for opt in block.get("options") or []:
        value = str(opt["value"])
        out[opt["name"]] = int(value) if value.lstrip("-").isdigit() else json.dumps(value)
    if retries:
        capped = caps_batch and bool(block.get("gres"))
        for key in [k for k in out if k == "runtime" or (k == "mem_mb" and not capped)]:
            out[key] = f"{_ATTEMPT}{out[key]} * attempt"
        if capped:
            out["nvmap_max"] = f"{_ATTEMPT}0 if attempt <= 1 else max(1, 8 // (attempt - 1))"
    return out


def gather_block(block: dict[str, Any]) -> dict[str, Any]:
    """The allocation of the gather over the cells of a rule allocated *block*: the gather reads the cells back from disk and computes nothing, so the gather of a rule holding a ``gres``, a GPU's or any other, runs on the host (:func:`host_block`) with the rule's time and account and none of its cores, memory or options."""
    if not block.get("gres"):
        return block
    host = host_block(block)
    return {k: host[k] for k in ("time", "account", "partition") if k in host}


def gather_resources(block: dict[str, Any], retries: int = 0) -> dict[str, Any]:
    """The Snakemake resources of a gather allocated *block* (:func:`gather_block`): those of a rule (:func:`rule_resources`), its memory sized by the parts on disk, 2 GB for the interpreter plus 12 x the parts and at least what *block* declares, raised with each retry. A gather peaks at about three times the decompressed grid for an experiment's pinned cells (measured: 451 MB of cells, a 1.44 GB grid, a 4.6 GB peak) and about twice it for an analysis's, both within the budget."""
    floor = mem_mb(block.get("mem")) or 0
    return {
        **rule_resources(block, retries),
        "mem_mb": f"lambda wildcards, input, attempt: max({floor}, 2048 + 12 * int(input.size_mb)) * attempt",
    }
