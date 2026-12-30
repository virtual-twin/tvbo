---
name: codegen-templates
description: How TVBO's code generation works — template engines, the backends in tvbo/generate/backends/, and the contract for adding a new backend.
metadata:
  audience: maintainer
  applies_to:
    - "tvbo/generate/**"
  tags: [codegen, templates, backends]
---

# Code Generation

`tvbo.generate` writes a specification as a program of the tool asked for, and `tvbo.run` executes that program in the runtime of its language. The program is the whole run: what `render(format)` returns can be saved, sent and run without TVBO's adapters.

```text
experiment ── tvbo.generate (tool) ──> program ── tvbo.run (runtime) ──> results
```

## Where things are

- `tvbo/generate/backends/<tool>/` — one folder per tool, holding its adapter (`adapter.py`, extending `BaseAdapter` in `backends/base.py`), the modules that resolve what its templates print, and the Mako templates themselves.
- `tvbo/generate/printing/` — the printers that write a SymPy expression as code of a language (`code.py`, `julia.py`, `lems.py`, `fortran.py`), and the partials several tools share.
- `tvbo/generate/formats/` — the registry: each format names the function that writes it, its file extension and its `language`, which picks the runtime.
- `tvbo/common/templates.py` — `lookup`, the one Mako lookup; a template is named by its file name.
- `tvbo/generate/readers/` and `backend_check.py` — read emitted code back as SymPy and compare it with the specification.

Templates render with **Mako**, the only template engine in the package.

## What a program must do

- A Python program defines `run_experiment(**inputs)`, whose parameters say what it can be handed, and returns what it recorded.
- A Julia program leaves what it recorded in `recorded`.
- `tvbo.run.results.build.experiment_result(recorded, experiment)` turns that into the `ExperimentResult`, so no backend labels its own output.

## Adding a backend

1. Add `tvbo/generate/backends/<tool>/` with an adapter extending `BaseAdapter`, and its templates.
2. Register the format in `tvbo/generate/formats/builtin.py` with its `language`.
3. State what the tool can and cannot run in its curated `SimulationTool` record under `tvbo/explore/database/`; what the record does not list is refused by name before any code is written.
4. Register a `backend_<tool>` pytest marker (see the `tests-and-backends` skill).
5. Put the optional dependency in `pyproject.toml` under `[project.optional-dependencies]`.

## Templates only lay out text

A program is written in two steps, and each has one home:

1. **Resolution, in Python.** Everything a program states is worked out before its template is rendered: dotted references become state paths, transforms are decoded, bounds and windows computed, observations looked up, and what cannot be written is refused with the name of what was declared. The result is a set of names: plain values, small mappings and emitted expressions, and a few functions that print one.
2. **Layout, in Mako.** The template writes the module, its classes and functions from those names with `% for`, `% if` and `${...}`. A function body is laid out in the template, never assembled from strings in Python.

A template's `<%! %>` block imports the few functions its expressions call, and a `<% %>` block may give a name to a value it was handed. Neither decides, loops, defines or raises. `tests/test_templates_lay_out_text.py` holds this, with the list of the templates still to be converted, to which none is added. An expression in `${...}` stays short: a value, a join, a choice between two words.

A name a template reads and nobody gives is an error (`strict_undefined`). Mako would otherwise read it as an undefined value, which is false in an `% if`, so a misspelt flag would drop its feature without a word. A name Python itself defines (`format`, `type`, `id`) is found there instead, so none is given. Give a name that has no value as `None`, and do not ask the context whether it holds one.

**The names of a tvboptim program** come from `tvbo/generate/backends/tvboptim/program/`. Each topic of the program (the solver, the couplings, the inputs, the observations, the fits, the tuning algorithms, the sweeps) is one function, listed in `_TOPICS` of `program/__init__.py` after those it reads. It takes by name what earlier topics gave, or all of it as `known`, and returns the names it adds, each given once; the test above also compares the names given with those the templates read. To add a feature, extend the topic it belongs to and lay its names out in the template; to find where a name comes from, search `program/` for it.

**Partials.** A feature that is laid out apart from the rest has a template of its own with `<%def>`s, reached by `<%namespace>` and called where its code belongs:

```mako
<%namespace name="search" file="tvbo-tvboptim-search.py.mako"/>
% if expl['strategy'] == 'nsga2':
${search.nsga2_body(expl)}
% endif
```

`<%include>` hands a template the context alone, so what it reads has to be a name of the context and not a variable of the including template. Imports of the generated module stand at its top, gated by the flag of the feature that needs them.

## Generated code runs at grid scale — count what it does per cell

The emitted module's hot path is not the one you read. A line that costs a millisecond runs once in a bare simulation and 37,500 times in a parameter sweep, so anything the generated code does **per cell, per node or per sample** has to be written as one array operation over the whole grid, not as a Python loop over it.

The failure has a signature: a device array indexed inside a loop. `ParallelExecution` returns its cells already stacked on device as `(n_pmap, per_device, ...)`, and `ParallelResult.__getitem__` slices one cell out of that — an XLA slice plus a device-to-host round trip, per cell, per leaf. `list(execution.run())` is therefore N of them, and the `jnp.stack` that follows builds a single op whose operand count *is* the grid size, which XLA then has to trace and fuse. Both are linear in cells with a constant large enough to dominate: on the Jansen & Rit 4D sweep (37,500 cells, 1250 RK4 steps each) the cells integrated in about a second and the collection took eight and a half minutes. Reshaping the two leading axes into one and trimming the pmap padding is the same value in one op per leaf — `stack_grid_cells` in `tvbo/generate/backends/tvboptim/callbacks.py`. It took that experiment from 518 s to 3 s, and the study's whole report from 31 minutes to 34 seconds.

So, when emitting or reviewing generated code:

- **Collect a grid once.** Never `list()` an execution result, never `for cell in results`, never `results[i]` on device data. Stack first, then index the host array if you need rows.
- **Watch the operand count of a single op too.** `jnp.stack(*cells)` and `jnp.concatenate` over a Python list are O(grid) in the *graph*, which costs compile time even when the data is small.
- **Keep the check in the measurement, not the reasoning.** Time a sweep at two grid sizes. Cell count is the independent variable; anything superlinear is collection or compile, not integration. That is what separated this bug from the plausible suspects — a 64-cell cap on `n_parallel: auto` and the settle being recorded — neither of which changed the number.

## Read the backend's own release notes before assuming its API

The tvboptim adapter targets a library under active development, and its checkout at `~/work_data/toolboxes/tvboptim` carries a `CHANGELOG.md`, a `docs/` tree, and since 0.5.0 a bundled agent skill at `src/tvboptim/skills/tvboptim/`. Consult them when touching the adapter: they record both the documented way to do a thing and the reasons a spelling changed.

Two live examples. tvboptim fixed exactly the collection bug above inside its own `to_dataframe` (commit `bb8e2ca`, "Make to_dataframe faster by removing python loop") and its skill names `to_dataframe()` as the postprocessing path — TVBO kept indexing cells for another year. And `incoming_states=` / `local_states=` on couplings are deprecated in favour of `source=` / `local=`, which is what the `DeprecationWarning` in every tvboptim run of a generated module is saying; the rename cannot be emitted until a tvboptim carrying it is released, since CI installs from PyPI, so the gap is recorded rather than closed.

## Common pitfalls

- **Don't hard-code paths** inside templates; name the template to `lookup`.
- **Don't resolve in a template**: see "Templates only lay out text" above.
- Generated Python is formatted by `tvbo.generate.printing.style`, so a template needs correct indentation, not pretty line lengths.
