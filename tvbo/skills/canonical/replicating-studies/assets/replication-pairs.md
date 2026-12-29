# Phase 4 reference — the replication-pairs contract

Read this when a study must state its published-vs-reproduced numbers, or when an existing study is being migrated onto the contract. The spine states the rule; this file is the schema, the migration recipes by container shape, and the traps that migration hits.

A study states its findings as **pairs**: a number the paper published beside the number this study reproduced. One analysis, one schema, portfolio-wide — so a consumer joins on numbers and never parses prose or per-study naming. Before the contract every study invented its own layout and every consumer carried a per-study adapter; that adapter is the thing this removes.

## Declared in the spec: `targets:`

A study declares its targets in the spec, and tvbo writes the pairs container from them. "The argument of a replication" in the spine says what a target is; this section is about the numbers of its `quantities`. A quantity has a `published` side and a `reproduced` side:

- `published` is either a literal the paper prints, `{value, provenance, locus}`, or a `used:` DataRef into the container of the converted published data, `{used, provenance, locus}`. It is never a spreadsheet read and never a Python literal. `runs` says how many runs the printed number averages, and `uncertainty` how far it may lie from the computed one, for example the reading error of a value read off an axis.
- `reproduced` is a `used:` DataRef into this study's own containers. A reading that holds more than one value declares either a `reduce` (`max`, `min`, `mean`, `median`, `std`, `iqr`) or, where the values are repeated runs that differ in their seeds alone, `over: <their dimension>`. The number is then the mean over the runs, and the runs give the range in which 95 % of further ones would fall, which the report compares the printed value with.

A test is `{label, value, criteria, rationale}`, with `lower` and `upper` where the value has an uncertainty. `value`, `lower`, `upper` and the `bound` of a criterion are a number or an expression over quantity names (any target's). A bare name reads the side under evaluation, and `published(q)` reads q's published side. A test whose names all have a published side and that pins none is evaluated on both sides, which shows whether the paper's own data pass it. A label may name a reading through a format field, `"Exp {g_winner:.0f}"`.

```yaml
targets:
  - id: T22
    label: Speed-up on four devices
    claim:
      statement: Four devices are more than twice as fast as one.
      quote: "<the paper's sentence>"
      locus: Results, p. 9
      central: false
    figures: [6d]
    quantities:
      - name: speedup_4gpu
        unit: x
        published: {value: 3.02, provenance: printed, locus: Fig. 6 caption}
        reproduced:
          used: {analysis: parallel_fig6d, output: gpu4_speedup_geomean_64, sel: {parallel_fig6d_row: ours}}
    tests:
      - label: time on one device over time on four
        value: speedup_4gpu
        criteria:
          - {op: gt, bound: 2, basis: the claim's own number}
        rationale: The ratio is at most 2 if four devices are not more than twice as fast.
```

`tvbo run <spec> --targets` writes `ana-replicationpairs_result.h5` (the pairs, with the quantities still `pending` because their container is not written yet, and the `unsourced` ones without a reproduced side, beside them) and `ana-targetscores_result.h5` (one row per target: `status`, `value`, `n_checks`, `detail`, and `published_status` / `published_detail` for the published side). A whole `tvbo run <spec>` writes both after its analyses. A study that declares `targets:` declares no analysis named `replication_pairs` or `target_scores`.

The recipes below write the pairs from a study's own code through `pairs_payload`; a study that declares `targets:` needs none of them.

## The schema

`pairs_payload` emits one parallel array per field, in row order, and validates as it goes.

| field | required | meaning |
|---|---|---|
| `quantity` | yes | the target's name; unique within the study |
| `published` | yes | the number the paper printed |
| `reproduced` | yes | the number this study produced |
| `kind` | yes | what **our** side is |
| `published_provenance` | yes | where the **paper's** side came from |
| `join_sound` | yes | false where the two sides are not established to denote the same object |
| `deviation`, `abs_deviation` | computed | **relative**, computed here so no two studies compute them differently |
| `units` | should | the unit both sides are in |
| `published_source` | should | where in the paper the value is printed |
| `reproduced_from` | should | which container key ours was read from |
| `spread` | computed where the reading names `over` | standard deviation of ours over repeated runs |
| `varies_with` | computed from the recipe, or as the quantity declares it | what a second run changes: `nothing`, its `draws`, or the `machine` (a computing time); empty where a source is of another study. Declare it where the recipe does not tell: `draws` for a number that a random search left in a table, `nothing` where a seed upstream, such as that of a split into folds, does not reach the number |

`kind` ∈ `measured`, `closed_form`, `configured`, `degenerate`. A `configured` pair is an input we set rather than derived; a `degenerate` pair cannot carry a relative deviation (the paper published zero).

`published_provenance` ∈ `printed`, `axis_read`, `rederived`, `bound`, `released_array`, `not_in_paper`. This bounds how far a deviation may be read: a value taken off a plotted axis cannot be held to more precision than the axis, and a `bound` is not a claimed result at all.

A term outside either vocabulary, or a missing required field, raises rather than serialising something a consumer would silently misread.

## Checking conformance

```python
import h5py
from tvbo.run.analysis.replication import conforms

with h5py.File(container) as f:
    print(conforms(f) or "CONFORMS")  # -> [] when it conforms, else the missing fields
```

`conforms` looks fields up both bare and under the `observation__` prefix the writer adds, so an open `h5py.File` may be passed directly. **A consumer discovers a study's pairs container by conformance, not by filename** — which is stronger than a naming convention, because a study is onboarded by satisfying the contract and no existing container has to be renamed.

## Migration recipes, by the shape you find

Four shapes cover every study met so far. In all four the study already computes canonical rows somewhere; only the serialisation differs. Find that row producer first — grep for `join_sound` — and route it through `pairs_payload` rather than rewriting the study's joins.

**1. Row table already** — parallel `published`/`reproduced` arrays. Usually only the derived and optional fields are missing. Compute them through the helper rather than by hand, so the definition of deviation stays in one place:

```python
payload = pairs_payload([{**r, "reproduced_from": r["reproduced_key"]} for r in records])
for r, dev, adev in zip(records, payload["deviation"], payload["abs_deviation"], strict=True):
    r.update(deviation=float(dev), abs_deviation=float(adev))
```

**2. Per-key scalars** — `published__<key>` / `reproduced__<key>`. Build rows from the key list and spread the payload beside the existing dicts. The per-key scalars may stay: flat dataset naming means `observation__published` and `observation__published__<key>` are distinct names that coexist, so nothing that reads the old form breaks.

```python
rows = [
    {
        "quantity": k,
        "published": paired[k][0],
        "reproduced": paired[k][1],
        "kind": TARGET_KIND[k],
        "published_provenance": PUBLISHED_PROVENANCE[k],
        "join_sound": k not in JOIN_UNSOUND,
    }
    for k in keys
]
save_result(
    "replication_targets",
    {
        "published": {k: paired[k][0] for k in keys},
        "reproduced": {k: paired[k][1] for k in keys},
        **{f: column(v) for f, v in pairs_payload(rows).items()},
    },
)
```

Wrap each array in whatever axis carrier the study already uses — `xr.DataArray(v, dims=["<row axis>"])` — so the flattener keeps the new arrays aligned with the old ones.

**3. Nested per-pair leaves** — `pair__<name>__published`. Same move; the row producer usually returns exactly the right dicts and needs only a field rename:

```python
rows = pairs()
return {
    "pair": {p["name"]: {...} for p in rows},
    **pairs_payload({**r, "quantity": r["name"], "reproduced_from": r["reproduced_key"]} for r in rows),
}
```

**4. No pairs container at all** — the published side lives in a Python module. This is the largest case and the most worth fixing: declare the targets in the spec (`targets:`, above), so tvbo writes the pairs and the paper's numbers leave executable source for a tracked declaration. No recipe of this section is needed then.

## Traps

- **`deviation` is relative, portfolio-wide.** A study that already emits a field of that name meaning an *absolute* difference must rename its own — `difference_mV`, say — and every consumer of it updated. One name with two meanings is easy to introduce here: the report keeps printing the field with a unit label while the number underneath has become a ratio. Grep the study's `report.qmd` for the field before you take the name.
- **Label arrays are usually already per row.** `kind`, `published_provenance` and `join_sound` are per-row arrays in every study met so far, even where a flat key listing makes them look like single values. Check the shape before concluding they need re-deriving.
- **Watch the import indentation.** These row producers are often nested functions with local imports; inserting `from tvbo.run.analysis.replication import pairs_payload` at column 0 next to an indented `import pandas as pd` silently breaks the module. Parse the file after editing: `python -c "import ast;ast.parse(open(F).read())"`.
- **A spec that will not load blocks the re-emit.** Where the analysis is spec-driven and the spec no longer loads against the installed tvbo, the study cannot be re-run at all. Studies whose pairs are written by a module invoked directly are unaffected. Check every spec loads before planning a migration: `tvbo run <spec> --analysis __probe__` prints `No analysis named` when the spec is fine, and the rejected keyword when it is not.

## Runbook — closing the gap on one study

1. `tvbo run <spec> --analysis __probe__` — confirm the spec loads. If it names a rejected keyword, fix that first; nothing else can run.
2. Locate the row producer: `grep -rn join_sound <study>/code/`.
3. Declare the paper's numbers as `targets:` in the spec, each with its provenance and locus. If the published side is in Python literals or a transcription table, move it there first.
4. Point each quantity's `reproduced` at the container key the row producer reads, so the rows come from the spec and the producer can be retired.
5. Check the field-name collisions above, especially `deviation`.
6. Re-run: `tvbo run <spec> --targets`.
7. `conforms(container)` must return `[]`.
8. Prove it lossless: the pairs a consumer reads before and after must be identical in count and in every value. A migration that changes a number is a bug, not an improvement.

## A `configured` row's deviation is a divergence, not a disagreement

The obvious harness check over a pairs container -- every soundly joined row agrees within some tolerance -- fails on the first study that uses `kind: configured` honestly, and it fails for the right reason. A `configured` row states an input this study set. Where the released code and the manuscript disagree about that input and the study follows the code, the row's deviation is large *on purpose*: Deco2018 runs at a 0.1 ms step where the Methods print 1 ms, and a 3 TR window increment where they print 2. Those are 90 and 50 per cent deviations, and each is a divergence rather than a failure.

Split the check in two:

- **Agreement** over the rows whose `kind` is `measured` or `closed_form` and whose join is sound. These are quantities the study reproduces, and a deviation there is the replication's own.
- **Declaration** over the `configured` rows that deviate at all: assert the deviating set equals a named constant in the harness, so a newly deviating input fails the check and has to be either fixed or declared. This is the cheapest available guard against an input drifting silently, and it costs one frozenset.

## `not_in_paper` is the term for a constant that lives only in the released code

The provenance vocabulary has no entry for "printed in the released source, absent from the manuscript", which is the commonest provenance in any study whose paper defines a routine by reference. `released_array` is for the authors' own saved arrays and overstates a constant; `printed` understates it by implying the manuscript says so. Use **`not_in_paper`** and put the file and line in `published_source`. The field exists to bound how far a deviation may be read, and a code constant is exactly as exact as a printed one and exactly as absent from the paper, which is what the term says.
