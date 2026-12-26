## The environment every Slurm job of a kit runs in, shared by its array and its gather job.
<%def name="environment(plan, sb, bundled_code)">\
% for mod in (sb.get("modules") or []):
module load ${mod}
% endfor
% if sb.get("venv"):
source ${sb["venv"]}/bin/activate
% endif
## Verbatim shell lines the typed fields do not cover, run after module and venv activation.
% for _line in (sb.get("setup") or []):
${_line}
% endfor
% if plan.container:
## A container's read-only image compiles Julia's caches into tvbo's cache (`tvbo.run.runtimes.juliacall`), which goes in the kit, on the cluster's scratch, rather than under a small home quota; a value an `env:` entry of the declared environment sets replaces it.
export TVBO_CACHE="$(pwd)/.cache/tvbo"
% endif
## Shell-quoted by the plan builder, so the values are emitted verbatim.
% for _e in (sb.get("env") or []):
export ${_e["name"]}=${_e["value"]}
% endfor
% if bundled_code:
## Puts the kit's bundled ./code on the path; the escaped ${'$'}{PYTHONPATH:-} keeps an unset PYTHONPATH off `set -u`.
export PYTHONPATH="code:${'$'}{PYTHONPATH:-}"
% endif
% if plan.needs_container_layer:
## Absolute, because PYTHONPATH resolves against the container's CWD; the -d check below fails loudly rather than import-crashing mid-run.
TVBO_EXTRAS=$(echo "$(pwd)/${plan.container_extras_venv}"/lib/python*/site-packages)
if [ ! -d "${'$'}{TVBO_EXTRAS}" ]; then
    echo "ERROR: run setup.sh once before submitting — the requirements layer under ${plan.container_extras_venv} is missing or incomplete." >&2
    exit 1
fi
% endif
## What a run reads and does not write (a warm-start source, staged analysis containers) is under the plan's reference root; $TVBO_RESULTS_ROOT points it elsewhere.
RESULTS_ROOT="${'$'}{TVBO_RESULTS_ROOT:-${plan.reference_root}}"
</%def>\
<%def name="container(plan)">\
## The command prefix that runs inside the kit's container, the layered venv's site-packages exposed on its PYTHONPATH.
% if plan.container:
singularity exec ${plan.container_exec_flags + " " if plan.container_exec_flags else ""}${'--env PYTHONPATH="${TVBO_EXTRAS}${PYTHONPATH:+:$PYTHONPATH}" ' if plan.needs_container_layer else ""}${plan.container} \
% endif
</%def>\
