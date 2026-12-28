---
name: linkml-schema
description: How to edit the LinkML schema in schema/*.yaml and why tvbo/specify/datamodel/** is generated and must never be hand-edited.
metadata:
  audience: maintainer
  applies_to:
    - "schema/**/*.yaml"
    - "tvbo/specify/datamodel/**"
  tags: [schema, codegen, linkml]
---

# LinkML Schema

The TVBO datamodel is defined in **LinkML** YAML in `schema/` and *generated* into Python types under `tvbo/specify/datamodel/`.

## What is canonical

- `schema/common.yaml`, `schema/SANDS.yaml` — hand-written LinkML definitions.
- `tvbo/specify/datamodel/pydantic.py`, `tvbo/specify/datamodel/dialect_tables.py`, `tvbo/specify/datamodel/tvbo_datamodel.schema.json` — **generated** at build time by `hatch_build.py` and **gitignored**. Do not edit.

`pyproject.toml` makes this explicit:

- `tool.ruff.extend-exclude` includes `tvbo/specify/datamodel/**`
- `tool.ruff.lint.exclude` includes `tvbo/specify/datamodel/**`
- `tool.mypy.exclude` includes `tvbo/specify/datamodel/`

## Editing the schema

1. Edit the appropriate `schema/*.yaml`.
2. Regenerate the Python types via the LinkML pipeline (see `Makefile` / CI). A build regenerates them automatically through the hatch build hook.

The generated types are untracked, so a schema change has nothing to stage alongside it — `schema/*.yaml` is the whole diff. Never patch a generated file directly: it is not in git, and the next build silently overwrites it.

## When in doubt

- LinkML 1.11+ is required. See `dependencies` in `pyproject.toml`.
- The LinkML schema is the source of truth for what fields a `SimulationExperiment`, `Dynamics`, `Network`, etc. accept. Class implementations in `tvbo/specify/methods/` should match.
