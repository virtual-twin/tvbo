---
name: replicating-studies
description: >-
  How to replicate a published study in TVBO — turn a paper into ONE declarative, fully tvbo-native `SimulationStudy` (any kind: single-node bifurcation to whole-brain network; forward simulation, parameter sweep, or fit to data) + declarative figures + an honest, fully-computed report. Encodes the hard-won rules so the replication is fast and trustworthy. Composes the atomic skills (writing-models, running-simulations, writing-reports).
metadata:
  audience: user
  applies_to:
    - "**/*.yaml"
    - "**/*.qmd"
    - "**/*.py"
  tags: [replication, workflow, reporting]
  requires_extras: []
---

# Replicating a study in TVBO

You are replicating a published paper as a **single declarative TVBO recipe** — its experiments **and** its figures (a `figures:` block, rendered by codegen) — with a report whose every number is computed from the run, never typed by hand. This skill owns the *replication-specific* layer; for the atomic how-to it defers to **writing-models** (Dynamics YAML), **running-simulations** (sourcing / CLI / backends), and **writing-reports** (the IMRAD report itself).

**It covers any study expressible as a TVBO `SimulationStudy`** — locate yours on three axes (do this in Phase 1.5; it decides which phases and backend features apply):

- **Scale** — single node (bifurcation / phase portrait, *no network or coupling*) · few-node motif · large network (abstract graph or brain connectome).
- **Mode** — forward simulation · parameter **sweep / bifurcation / continuation** · **fit / inference** to data (an optimisation experiment, not just forward runs).
- **Data** — self-contained (all params from the paper's equations/tables, *no external inputs*) · external inputs required (a network, empirical target, stimulus).

The invariants (MUST-rules) hold for every kind; the examples below are illustrations, not requirements. Work the *applicable* phases in order — a self-contained bifurcation study skips the data phase, a fit adds an inference experiment, a single-node study has no network. Each phase you do has a REQUIRED output. The verdicts of the report in Phase 6 come from the claims and tests you write in Phase 1, and Phase 7 verification is what stops you trusting figures that silently integrate the wrong attractor.

**This skill is a spine plus six reference files.** Everything below is the spine: the invariants, and the decision each phase has to make. The mechanics of a phase live in a reference file next to this one, meant to be read when you reach that phase — or handed to a subagent doing that phase alone.

| file | read it when |
|---|---|
| `assets/sweeps.md` | the paper's sweep is a branch / continuation / IC ensemble, not a product grid (Phase 3) |
| `assets/figures.md` | writing the `figures:` block — layout keys, the size/aspect/type-size protocol, panel binding (Phase 5) |
| `assets/verification.md` | building the oracle — identity harness, assumption labelling, free conventions, linear inversion (Phase 7) — and, **where the main result is a prediction, a classification or a test, its last section before you write the targets (Phase 1)** |
| `assets/replication-pairs.md` | stating the study's published-vs-reproduced numbers, or migrating an existing study onto the contract (Phase 4) |
| `assets/published-artifacts.md` | **you are about to implement a derived quantity the authors also compute (Phase 4)**, or a number of yours disagrees with a published one and the authors published their own arrays (Phase 7) |
| `assets/cluster.md` | packing and submitting a cluster kit (Phase 8) |
| `assets/traps.md` | something returns plausible-but-wrong numbers, costs far more than it should, or a setting you declared did not take — indexed by symptom at the end of this file |

## What a published study gives you, named apart

A paper hands you up to **three separable artifacts**, and conflating them is how a report ends up claiming more or less than it can support. Name them apart everywhere: in the report, in the divergences, in the targets, and in the directory layout.

| artifact | what it is | what it can settle |
|---|---|---|
| **the manuscript** | main text + supplement: prose, equations, tables, figures | what the authors *say* the model is, and every number they print |
| **the published code** | the released repository: model source, drivers, analysis notebooks, configuration | what the model *actually was*, and every undocumented choice |
| **the published data** | the authors' own inputs and derived arrays | an exact, per-item oracle for your own outputs |

Two of the three are optional and often absent; the manuscript never is. A study with only a manuscript can still be replicated, and it will show few divergences between paper and code *because they are invisible*, not because there are none. Say that explicitly rather than letting the open paper look like the sloppy one.

**Do not lump the three under one container word** — "the deposit", "the release", "the supplement". Such a word names a container rather than a claim, and in a report it leaves the reader unable to tell whether a number came from prose the authors wrote, code they ran, or an array they saved. Use *the manuscript*, *the published code*, *the published data*, or *the published study* when you genuinely mean all three.

## Reproduction or replication: the method names it, the data qualifies it

An attempt is described by two things, what ran and what it ran on:

| | original data | independently obtained data |
|---|---|---|
| **original code** | reproduction on the original data | reproduction on independent data |
| **TVBO implementation** | replication on the original data | replication on independent data |

**The method gives the noun, and the data qualifies it in words.** The original data are the inputs the authors used or released; independently obtained data are inputs you sourced or derived yourself, a stand-in connectome included. A study can hold several cells (group fits on the released matrices beside person-specific models on connectomes derived for the replication), and the Summary names each cell with the results it covers. The two words are used as in Benureau & Rougier 2018 (doi 10.3389/fninf.2017.00069). Miłkowski, Hensel & Hohol 2018 (doi 10.1007/s10827-018-0702-z) use them the other way round, so a report fixes its usage where the word first names the study, in a clause with the citation ("a replication in the sense of @Benureau2018: a new implementation of the published model, and not a rerun of the authors' code"). It gets no paragraph on terminology and does not tell the reader that other authors use the words differently.

**The TVBO implementation is the goal, and a reproduction serves it.** The verdicts are about the replication cells. Sometimes a reproduction is possible, and then it can be necessary, both to reach the replication and to validate it. Where the authors' code runs, running it is an experiment of the study, and its outputs are the ground truth the replication is validated against (Phase 7).

**What a successful attempt shows has four words of its own, and they belong in the Discussion, which is also where their source is cited.** They are The Turing Way's (doi 10.5281/zenodo.3233853): a reproduction that succeeds on the original data shows the result is *reproducible*, on independent data *replicable*; a replication that succeeds on the original data shows it is *robust*, on independent data *generalisable*. They state what follows from the outcome, so they never name the attempt, and none is claimed for a cell whose targets fall short.

## A report has no autobiography — the reader sees the final result, never the drafting history

**Never write a sentence in a reader-facing document about what an earlier version of that document said.** Not "an earlier version of this report argued", not "previously we claimed", not "this study first used", not "now corrected", not "withdrawn", not "do not re-introduce". A report states what is true now, with the evidence for it. The reader was not present for the drafting and has no way to use the history; all it does is invite them to wonder which of the remaining claims is also about to be retracted.

This is not a style preference and it is not in tension with honesty. The honest artifact is the *current* claim stated with its evidence and its uncertainty. "A 460 s run at a 0.1 ms step materialises the trajectory and costs about 45 GB whatever the record list, and `reduce: streaming` brings it to 43 s at 0.01 GB" is complete, checkable and interesting. Prefixing it with the argument that preceded it adds nothing a reader can act on, and a `callout-warning` that exists only to house a retraction should be deleted along with the retraction.

Three distinctions worth keeping straight, because the rule is about the *audience*, not about suppressing mistakes:

- **A divergence between the paper's prose and the paper's code is a finding.** It belongs in the recipe's `divergences:`, from which the report prints it. That is someone else's history and it is the point of the exercise.
- **A departure of your own that stays is a divergence** `between: ours_and_paper`, with its effect. Write it as *what is true* ("the iteration budget is ours, sized on measurement: the worst case is 163 steps and the probe arrived in 102"), never as *what you used to think*. A fault you repaired leaves no trace in the report.
- **A bound you changed after seeing a result is named in its `basis`.** A reader can check a number against the container, but cannot see that the bar was moved. Say what the bound is, where it comes from and why the earlier one was wrong, and restore the earlier one the moment that reason goes. One study excluded part of the paper's range from an `R^2 > 0.99` criterion because a substituted optimiser failed there; the published routine cleared the whole range.
- **Drafting history belongs nowhere a reader goes.** If you want a "do not re-introduce" note, the durable form is a **harness check that fails if someone does**, not a paragraph asking them not to. An assertion survives a rewrite; a warning in prose is deleted by the next person who tidies the section.

Guard it mechanically, because this reappears every time a study corrects itself under time pressure. A standing check over every reader-facing document, failing on `earlier version`, `previously (argued|claimed|said)`, `we (first|initially|originally)`, `an earlier claim`, `withdrawn`, `do not re-introduce`, `now corrected` is cheap and catches the whole family.

## When an input is unobtainable, a proxy buys you some targets and not others

An input the authors did not release is not automatically the end of the targets that rest on it. Often an *equivalent* input is obtainable — the source scans behind a derived array on a public archive, the primary atlas behind a parcellated vector, a sibling release from the same laboratory. Before writing a target off, look; "not in this paper's repository" is a much weaker statement than "not published", and the difference is usually one search.

But a proxy is not the input, and which targets it can carry is decided by the target's own criterion, not by how close the proxy feels:

- **A criterion about direction, ordering, ranking or sign survives a proxy.** "The fit improves with the receptor map and degrades with a shuffled one", "the optimum is at a higher gain in condition A than B" — these are claims about the model's behaviour, and a comparable input exercises the same mechanism.
- **A criterion that is a distance against the authors' own numbers does not.** "Within 0.045 of the published KS statistic" is a claim about *their* array, and a proxy differing in preprocessing, band, volume count or participant exclusions cannot settle it. Scoring it against a proxy and reporting the number as met is the quiet way a replication overstates itself.

So split the targets before you build the proxy, and say in each target's `description` which ones it is allowed to reach. Then ask whether it is worth building at all: a proxy carries a second study's worth of preprocessing choices, and every one of them becomes a divergence *of yours* that a reader has to discount. If the mechanism claims a proxy would reach are already reached by a model-only experiment with no empirical data, the proxy adds provenance risk and no evidence — decline it, and say why in the report rather than leaving the absence unexplained.

One thing to check while you are there: **an archive's metadata can misdescribe what it holds.** One dataset used here is registered as raw (`dataProcessed: false`) while its own `dataset_description.json` declares `"DatasetType": "derivative"`, and it arrives already band-passed. A proxy inherits whatever the archive actually contains, not what its landing page says.

## The non-negotiables (MUST)

1. **ONE declarative recipe, rooted at `<Study>.yaml`.** All targeted experiments **and** the figures that read them are metadata under a single root `<Study>.yaml` (anchors + `<<:` inheritance, `from_experiment` seeding; a `figures:` block — non-negotiable #8). It need **not** be monolithic: split a large spec with **`!include`** — the root stays a thin entry that `!include`s reusable fragments (a shared Dynamics, an algorithm block, per-experiment files) from sibling spec files at the root (never under `code/`), and references curated components by `iri:`. **No Python drivers.** `tvbo run <Study>.yaml` runs every experiment in dependency order and then renders the declarative figures — one command produces results **and** figures; add `--experiment 2,3` to run a subset (`--no-figures` to skip rendering).
2. **Nothing hardcoded in the report.** Every reported value is computed inline from a result container (`open_result(study_path("results", root=ROOT), …)`) or the recipe metadata — counts, ⟨Δω⟩, decay times, bifurcation thresholds, scaling exponents, spectral peaks, fitted params, correlations, whatever the paper reports. If you typed a number into prose, it is a bug. (Papers are not ground truth; your own asserted numbers are not either.) The rule is **asymmetric**: the *paper's* quoted values stay literals (you can't recompute someone else's number), the bug is a hardcoded *result of yours* — so **audit before shipping**: grep the prose for numeric literals and classify each as yours (compute it into `M`) or the paper's (quote it). A report can read as fully computed and still hide a typed peak or step size (see **writing-reports**). The same rule governs **equations**, and here it is not asymmetric: an equation is in the report because the code runs it, and it gets there by being rendered from the recipe. Never typed — not even the paper's own, which is how Pang2023 came to set a PDF of a PDE above a section explaining that TVBO does not integrate that PDE. Guard it in the harness with `report.unrendered_equations("report.qmd")`.
3. **A panel shows TVBO output or an honest placeholder — NEVER the paper's replotted source data.** Replotting the source arrays is a dev check that plotting *works*; it is never a deliverable panel (it passes off the paper's own numbers as your result). If a panel's TVBO data isn't ready, render a labelled placeholder holding its slot in the paper's layout. This is the integrity line — do not cross it "just to fill the figure". **Never fake data.** Not a hand-drawn curve, not a plausible array, not the paper's own numbers wearing our axis labels, not a "temporary" stand-in that gets forgotten. A placeholder says *absent*; anything that says *present* must have come from a run.

3b. **Every figure is built against the original from the first render: bind `reference_image:`, match the measured size, anchor the caption to the published item.** One rule with three parts, because each alone lets a figure drift and together they make drift visible the moment it starts.

   - **Bind the original.** Declare `reference_image:` on every `Figure`, pointing at the staged scan under `sourcedata/original_study/img/`. The field is nominally optional and its fallback looks for a file named after *our* figure at the study root, which no replication ever has — so an undeclared binding resolves to `None`, the A/B silently renders as our figure alone, and the result is indistinguishable from a study whose comparison was never set up. **Assert it**: a check that every declared figure resolves an existing reference image turns a silent skip into a failure. Both of Herzog2024's figures sat unbound for the whole build and nothing complained.
   - **Stage the A/B from the first render, not at report time.** The composite is worth most while the figure is still being built, which is exactly when the report has not been rendered. Give the study a one-command stager that writes `<Figure>_ab.png` for every declared figure into the restricted figure directory, and run it after every `tvbo figure render`. Waiting for `report_internal.pdf` means discovering at the very end that the shape, the panel order and the axis ranges never matched.
   - **NEVER cut the original.** The `reference_image:` is the whole published figure, exactly as the publisher printed it. Do not crop it to the panel you reproduce, do not trim its legend, do not split it. Cropping makes a derived work of someone else's material, and — the reason that matters here — it hides the thing the A/B exists to show. **Always show the A/B, and show it against the uncut original**, because the asymmetry is the finding: a six-panel original beside your one filled panel tells you the figure needs five more, and a crop tells you nothing. That is how Herzog2024's Figure 3 was caught reproducing one panel of six.
   - **Then lay your figure out the way the paper lays its out, and let the empty slots stand.** Mirror the original's mosaic and give every slot you cannot fill a `placeholder:` naming the input that blocks it (`"K-S over (G, alpha), AAL90 — no empirical FCD (F5)"`). A placeholder is not a defect to drive to zero; it states the extent of the replication in the shape of the figure, where a table of blocked targets states it somewhere a reader has to go looking. What is forbidden is a slot that is *silent* — empty with no stated obstacle, indistinguishable from an oversight. Check it: every placeholder carries text, and every panel either binds data or says why it does not. One departure from the paper's panels is decided by the data and not by you: a panel that shows individual participants' data follows what the study states under "Personal data" in `sourcedata/README.md` (**writing-reports**, "a panel that shows individual participants' data").
   - **Check the type size from the start, in points measured off the rendered figure.** Never from the spec: the theme's scales multiply the declared `font_size`, a drawer passing `fontsize="small"` steps outside it, and a legend or inset carries its own default. Render, walk the text artists, and assert two things — the declared size is the modal drawn size (which catches every silent override), and the smallest visible string is above a floor a reader can follow in print. Do this on the first render, not after the figure is otherwise finished, because the fix for text that is too small is a label budget and a layout change, not a smaller number.
   - **Measure before you declare.** Size and aspect come off the original's pixels (see `assets/figures.md`), never from a guess, and never from what looks reasonable in a mosaic string. Herzog2024's Figure 2 was declared as a two-row portrait at aspect 1.10 against an original that is a single landscape row at 0.55 — one A/B on day one would have caught it, and instead it survived every review until the figures were otherwise finished. Where a study reproduces only part of a display item, measure *that panel's* extent in the original rather than the whole figure's.
   - **Anchor the caption to the published display item.** A figure's `description:` is written against that item, in our own words, and the item itself is named in `Figure.published_item`, never in the description; **writing-reports** states the whole rule once ("Every table and every figure carries a caption"). It is a non-negotiable because a caption drafted from our own figure drifts into describing what we happened to draw, which is how a panel ends up answering a question the paper never asked.

4. **Backend-independent metadata, backend chosen by fit.** The YAML states *intent*, never one backend's mechanism. The execution backend is picked in Phase 1.5 from the targets' feature needs, not defaulted.
5. **A study IS a BIDS study dataset — scaffold it, never hand-build it.** `tvbo study init <Study> --template replication` creates the tree, both ignore files and both `dataset_description.json` files from the one layout record (`schema/study_layout.yaml`). The layout is written down in exactly one place, so nothing below restates it: see **Layout** at the end of this file, and `tvbo study layout` to print it. `tvbo validate study .` checks a tree against the record and is run by `tvbo run` on load.

   The one thing worth repeating here is the split the layout exists to enforce: the recipe `<Study>.yaml` sits at the **study root**, never inside `code/` — the spec is backend-independent metadata, kept separate from code, and that separation is the point. Its callables — model builders, analysis callables, **and the bespoke figure panels/transforms** — live **flat in `code/`**, made importable by the zero-config `code/` convention: loading the study puts `code/` on the path, so every `module:` / `callable:` / `code_modules:` resolves by bare name — no driver, no `PYTHONPATH`, no `code_source`. (Set `code_source` **only** to point the importable code *elsewhere* — a git repo or a shared directory — never at a local `code/` subfolder; a `code/recipe/` split buys nothing and breaks imports if the line is forgotten.) Fragments the recipe `!include`s go in `spec/`, each BIDS-named for what it specifies (the suffix table under **Layout** is generated from the record, so read it there rather than from memory), with its entities present from the start so adding a second one renames nothing. **One fragment specifies one entity**: the suffix names the class the file contains, so a `figures.yaml` holding twelve figures becomes twelve `fig-<id>_desc-<slug>_figure.yaml` files. A file whose name cannot say what is inside it is a file no reader can find by name and no validator can check.

   And **the study's own code asks the record for a path, never spells one**. `study_path(role)`, `study_root(any_path_inside)` and `file_relpath(role)` from `tvbo.utils.study_layout` resolve directories; `analysis_container_path(root, name)` and `locate_exp_container(root, exp_id)` from `tvbo.data.dataref` resolve containers, entity naming included. A verification script or report that hardcodes `output/results/` keeps working until the layout moves, then fails in a way that reads like a missing result rather than a stale path — and the fix has to be found in every study separately.
6. **Nothing large or upstream is vendored, and `.gitignore` is generated, never edited.** Git tracks only what you author: the recipe, `spec/`, `code/`, `sourcedata/README.md`, and the report source under `docs/`. Everything a run reproduces is ignored, and so is the reproduced paper's own material. `tvbo study init` writes the rules from the layout record's `tracked` fields and `tvbo validate study` fails if the file has drifted from them, so the gate cannot be weakened by an edit nobody reviews. A fresh clone is small and reproducible; `sourcedata/README.md` says how to obtain every ignored input.

   Two properties of the generated rules are worth understanding, because both were learned the hard way. **A negation cannot rescue a file under a directory an ancestor `.gitignore` excluded** — git does not descend into an excluded directory. That is why the gate ignores the whole of `sourcedata/` and re-includes only its README (the rules themselves are generated — read them under **Layout**, never retype one), rather than ignoring `original_study/` and trying to carve exceptions under it; three studies wrote the latter and silently kept their targets table, figure map and adherence notes untracked for weeks. And **a derived copy of copyrighted material is only as protected as where it is put**: ignoring the paper's figures where they were downloaded does nothing about an A/B composite made from them somewhere else. That is why the composites are staged *inside* the original-study directory, at `sourcedata/original_study/fig_comparisons/` — one directory holds everything the publisher owns, so the rule that keeps the original unpublished covers every composite too, and `report_figure` puts them there without any `.qmd` naming a directory. Verify rather than assume — `git check-ignore -v <path>` names the file and line that won, and a `!` rule means the path is kept, not ignored.
7. **Name the attempt by its cell, and state its reach honestly.** Say which cell or cells of the method-by-data table the study holds ("Reproduction or replication" above): the method names the attempt and the data qualifies it. A TVBO implementation is never called a reproduction, and an input you derived yourself is never called the original data. An input you could not obtain is a divergence, and the report's limits follow from it.
8. **Figures are declared metadata, not a plotting script.** Each paper figure is a `Figure` in the study's `figures:` block (layout mosaic + panels + PROV `used` bindings); `tvbo figure render <Study>.yaml` — run automatically by `tvbo run <Study>.yaml` — emits a self-contained render script per figure **and** runs it. Grammar panels (`cartesian`/`heatmap`) need **zero** plotting code; only a genuinely bespoke panel interior is a registered `@bsplot.register_panel` callable in a `code_modules` module under `code/`. **No hand-written `main()` plotting driver.**
9. **Verify against an independent reference** (Phase 7) before trusting any figure.
10. **NEVER give a study its own execution machinery, and never add one to tvbo to serve a study.** Parallelism, batching, device placement and scheduling belong to the framework — tvboptim's `vmap`/`pmap` and `n_parallel` for a sweep, `tvbo workflow` for a cluster fan-out. A replication declares WHAT is computed; HOW MANY PROCESSES is not metadata and does not belong in the recipe, in `code/`, or in a new tvbo utility. Concretely forbidden: a process pool, a thread pool, a `joblib` fan-out, a bespoke worker loop, a hand-written `sbatch`. The pull is real, because an `Analysis` is the one place the recipe still permits arbitrary Python (`is_a: FunctionCall` → a `code/` callable), so the framework cannot parallelise it and it is tempting to do it yourself. Do not. When an analysis is too slow, in order: **(a) measure where the time actually goes** — read the cluster's job logs and check the instrument before the code (a phase timer spanning a full-duration post-evaluation reads as a per-iteration anomaly; see `assets/traps.md`), then profile — the bottleneck is usually I/O layout, a step nothing consumes, or redundant algebra, not cores (in Pang2023 the per-subject cost was 52 % sparse ARPACK, 15 % an HDF5 chunking pathology and 24 % a nested sweep recomputing its own Gram; the algebra alone gave 10×); **(b) make it declarative** so the backend can run it, the way a symbolic `Observation` with `reduce: streaming` is lowered into the jitted grid; **(c) accept that it is serial and say so.** A sparse eigensolve, a CIFTI read and a mesh rotation are host-side by nature and no backend will batch them. What a study MAY do is make its own work resumable — cache per unit, skip what is cached — because that is a property of the computation, not a scheduler. The cost of ignoring this is not hypothetical: a five-process pool bolted onto one analysis returned **1.28×** on a loaded machine and drove it into swap exhaustion until the OS killed the job.
11. **Run the paper's algorithm, not a better one — and when the paper does not print it, go and get it.** A replication that substitutes its own optimiser, solver or update rule has stopped measuring the paper. The pull here is strong and feels virtuous, because the substitute usually *is* better: it converges faster, it has no residual, it is the form the rest of your portfolio already runs. It is still a substitution, and it silently converts "the paper's method gives X" into "some method gives X". If you genuinely cannot run the published algorithm, declare the substitution as a divergence `ours_and_paper` in `analysis` or `numerics` and name it in every target that rests on it — never commit it quietly because it worked.

    The harder half is that a paper often names its algorithm without defining it: *"we used the iterative FIC of Deco et al. (2014), implemented in the scripts released with Deco, Cruzat et al. (2018)."* That sentence is a pointer two publications away, and it is not optional reading — it IS the method section for everything that algorithm produces. **Follow the chain: read the cited paper's own data-availability statement, clone the repository it names, and find the routine.** In the case above the routine is `functions/Balance_J9.m` in `github.com/decolab/cb-neuromod`, and it turns out to be a bracketing search with an asymmetric shrinking step and a dead zone — not the gradient step every reader assumes when they see "iterative tuning". No amount of reasoning from the equations would have produced it. Clone into the ignored original-study directory, transcribe the routine into the recipe with its published constants, and record as a divergence that a reader with only the paper in hand cannot reproduce the figure — which is itself a finding, and a sharp one.

    Two corollaries. **The published constants are data, not defaults**: a step size, a tolerance, a dead zone and a decrement are as much part of the method as the equations, so read them off the source rather than choosing round numbers. They can also carry properties the substitute does not. Deco's tuning routine, run twice under two independent noise realisations, returns weights that differ by at most one initial search step — the search lands on the same quantised lattice, one rung apart, because the dead zone and the step floor are fixed published numbers rather than tuned ones. A gradient rule run twice gives you no such guarantee. That is a property of the routine rather than of any study replicating it, and it is the sharpest available argument for this rule: the substitute that converges faster can be strictly worse in a way you will not notice unless you run it twice. And **the algorithm's cost is a result**: when the published rule needs a hundred whole-network simulations per parameter value to reach the weights the paper's own closed form predicts in one multiplication, that number belongs in the report, especially when the paper exists to remove exactly that cost. Measure it rather than estimating it — an estimate taken in the wrong units (an unnormalised node strength where the paper's own runs zero to one) overstated it tenfold here before a single run corrected it.

    **The third corollary is the one that decides whether you catch it: a substituted optimiser does not fail as noise, it fails as a finding.** A search that stops converging produces curvature where the relation was straight, a threshold at the value where it gives out, and a runaway past it -- which is exactly the signature of a saturating approximation, appearing at exactly the parameter value a reader expects one. In the study above, those three symptoms were written into the replication's own pass criterion, its fitting range and its report as properties of the model, and every one of them vanished when the published routine was obtained: the relation drifts smoothly and monotonically with no threshold anywhere in the range. Worse, and this is the part that removes the obvious defence: the substituted rule agreed with the paper's published constants *better* than the paper's own algorithm does, 0.728 and 0.754 against a published 0.725 and 0.75, where the published routine gives 0.692 and 0.701. **Closer agreement with a published number is not evidence that you ran the published procedure**, and treating it as such is how a substitution earns its place in a report. Two defences work. Run the two rules side by side at the values where the substitute fails and record what the comparison showed in the `evidence` of a divergence, so the failure is read rather than remembered; the substitute then leaves the recipe, because a variant of ours stays only as an improvement (Phase 6). And when it is removed, go back through the criteria, the ranges and the divergences it touched -- an artifact that shaped a pass criterion does not stop shaping it when the code changes.

12. **The step size is part of the method: when a source states one, run at that step, never at a larger one for speed, and below it only where the stiffest mode the run visits demands it.** Before any integration, whether of the recipe, of a reference script or of the authors' own code in a harness, find the step the source used: the Methods, the published code's parameter file, its demo script, its driver. Use that value, write where it came from beside it in the recipe, and anchor it so no second copy can drift. When no source states a step, size it from the stiffest thing the run integrates and show it converged (`assets/traps.md`); a round number chosen because the run is long is not a step size. This holds with full force for an explicit scheme someone else wrote, a forward-Euler loop above all, which takes whatever step the caller hands it and reports nothing when that step is too large. The failure does not look like a failure of yours: trials go non-finite at some parameter values and not others, the surviving ones score near zero, and the natural reading is that the authors' code does not reproduce. In Pang2023 the release's Balloon-Windkessel solver is such a loop; a harness called it at 0.01 s where the release's own demo runs at 0.1 ms and the recipe at 0.5 ms, five of six trials failed at the smallest length scale, and the result was first reported as an unusable configuration of the authors' code. **A non-finite or empty result from published code is a statement about your call until you have run it at the published step.**

---

## Phase 1 — Analyze the paper → `targets:` + `figures.md`

Read the version of record (put it in `sourcedata/original_study/`, figures as `img/fig*.png` — the paper's own material, fully git-ignored). Produce your own artifacts (tracked — our work, not the paper's): the targets in the study spec, and the notes under `docs/analysis/`:

- **`targets:`** in the study spec — the claims this study tests, each a `ReplicationTarget`: a `label`, the `claim`, the `tests` that decide it, the `quantities` those tests and the printed numbers are read from, `figures`, the settings the paper prints for it (`key_parameters`, copied verbatim) and the `divergences` that bear on it. "The argument of a replication" below says how each is written. A published number stands with its provenance and its place beside the reading that reproduces it (`assets/replication-pairs.md`).
- **`figures.md`** — per-figure panel map: panels, axes + ranges, colour convention, line styles, any quirks to reproduce as-is (mislabelled axes, unit conventions). It opens with the **figure-to-file map**: for every published figure and result, the released file that produces it (script, notebook cell, data file) or `none`. Fill it by setting the repository's file tree against the figure list before scope is set, because a data availability statement that names a repository says nothing about how much of the paper the repository holds: the one Them2026 names carried a shortened demo for three of nine figures, and neither the fit, the empirical matrix nor the continuation files.
- **`divergences:`** in the study spec — every place where the setup that is run and the one the paper describes differ, or where the described one cannot be settled. Started in Phase 1 and grown through every later phase.
- **`original_findings:`** in the study spec — the flaws of the paper that are no divergence: an invalid method, an error in a figure or a table, a conclusion its evidence does not carry. They never enter a verdict.

### The argument of a replication

For each claim of the paper the report concludes that it is **replicated**, **not replicated**, **inconclusive** (the tests ran and do not settle it) or **not tested** (a run it needs does not exist, always with the reason). The conclusion rests on three premises, and a reader who disagrees can attack each one, so each is written down with what backs it:

| Premise | What it says | Where it stands | An objection to it |
|---|---|---|---|
| Reading | The claim is what the paper asserts. | `claim`: our `statement`, its place as `locus`, written as the pages and figures of a citation (`pp. 280-281, Figs. 7 and 8`) and printed as one, and the paper's sentence as `quote`, which is kept in the recipe and not printed | "The paper does not claim that." |
| Test | If the claim holds in our setup, every test passes; if it does not, at least one fails. | `tests`, each with a `rationale` and criteria whose `basis` says where the bound comes from | "This would also pass if the claim were false." |
| Setup | Our setup is the one the paper describes, or the difference does not matter. | `divergences`, each with its `effect`, `evidence` and `outcome` | "You ran something else." |

**A claim is a sentence that could turn out false.** Go through the title, the abstract and the results and write down each one that a simulation or an analysis could contradict. One that stands in the title or the abstract is `central: true`; the Summary counts only those. A sentence with "and" that could fail in halves is two claims. A setting, a number without a statement about it and a check of our own code are not claims: a setting that differs is a divergence, a printed number is a quantity of the claim it belongs to, and a check of our own code belongs into a test of the code.

**Claims are nested and grouped by theme.** A flat list of thirty claims hides the argument of the paper. Give each main claim a `theme`, three to five for a study, named for what the paper is about and not for its figures. A claim that details or supports a main claim names it in `elaborates` and states no theme. Number them in that order, `T1`, `T1a`, `T1b`, `T2`, before the first text refers to an id. The list of claims, the table of verdicts and the sections of the Results all follow this order.

**A title is understood without the paper.** The `label` of a target and its `theme` stand in the summary, the contents and the table of verdicts, where nothing has explained the paper's terms yet. Write a claim's title as a short sentence that says what happens to what, in words a neuroscientist who has not read the paper knows: "Lowering the target firing rate alone increases the share of slow waves", not "Lower excitability brings the slow waves". Name the mechanism ("inhibitory plasticity", not "the plasticity") and keep out terms the study made up ("working point", "alpha share"). The title claims no more than the `statement`, which holds the exact values and restrictions. A theme names a topic and no result, since its claims may fail.

**Two kinds of comparison, never merged.** The *tests* decide the claim. The *printed values* show how closely our numbers agree with the paper's, and decide nothing unless the claim is about the value itself. A claim of a direction can hold while a printed value lies outside the range of our runs; the report states both, the verdict first. Only a claim gets a verdict word.

**A bound comes from the claim, or it is marked as ours.** "Larger than" gives 0, "a huge effect (|D| > 1.2)" gives 1.2. Where the paper says "comparable" or "similar", the bound is a choice: `basis` says so and why, and the person responsible for the study approves it before the run. Never move a bound after seeing the result, and never take a percentage of the printed value as a tolerance.

**A number with chance in it is tested with its uncertainty.** Give the test `lower` and `upper`, the one-sided 95 % bounds of the measured value, from the spread over runs or by resampling them (the curated Function `BootstrapWeights`; 5th and 95th percentile). A criterion is then met when the whole range lies on the right side, missed when it lies on the wrong side, and not decided between. A printed single value is compared with the range in which 95 % of further runs of ours would fall (`over:` names the dimension of the runs).

**A verdict is derived, never written.** `tvbo run <Study>.yaml --targets` scores the tests from the containers. All pass: replicated. One fails: not replicated. Inconclusive: a range that contains the bound, or a divergence of the claim with `effect: verdict` and `outcome: open`, because then an unrun variant could turn the verdict around. Not tested: no test, or a test without a result. A test that passes by construction, for example because the quantity was set and not simulated, decides nothing and is not declared. A test that an empty or trivial result passes needs a second criterion: "at most half of the cells remain" is also met by none. A claim that is not tested gives its `reason`, and one that is left out on purpose also declares `status`.

**A claim is tested at the scale the paper states it.** A sentence about the network is not settled by one region, and a sentence about two settings that differ in two parameters is not settled by comparing the two. Where the runs cover only a part, the claim is split and each part gets its own verdict. Before a verdict is accepted, look through the stored results of the other experiments for a number that contradicts it.

**An undescribed step is read from the published figure, not chosen to pass.** Where the paper leaves a formula open, compare every reading with the published map or curve, value by value, and take the one that reproduces it. A reading picked because it meets the threshold of the paper makes the test circular.

**A prediction, a classification or a statistical test gets two targets**: the published number under the published procedure, and the claim with nothing shared between training and test. The controls that tell them apart run first (`assets/verification.md`, last section).

### Divergences

Whenever a paper ships code, **assume its prose and its source describe different models until you have checked**. A divergence is one entry in the recipe, and it says between which two descriptions it lies, where, what each of them says, what it changes and how that is known:

| Field | Values |
|---|---|
| `between` | `paper_and_code` · `paper_unclear` (silent, ambiguous or self-contradictory, so a choice was needed) · `ours_and_paper` (our own departure, or a substitute for an input we cannot obtain) |
| `where` | `data` · `equations` · `parameters` · `numerics` · `analysis` |
| `paper`, `code`, `ours` | what each says, with its place; `code` stays empty where none is published |
| `effect` | `none` · `number` (a reported number changes, every verdict stays) · `verdict` · `unknown` |
| `outcome` | `answered` (the premise stands) · `limit` (the verdict holds with a stated restriction) · `open` (only a run that does not exist yet settles it) |
| `evidence` | the run or the comparison that shows the effect; "read in the code" is not evidence of an effect |

The first figure of the Results shows the verdict and the tests of every claim, the printed values beside ours and the wheel of all divergences, all drawn from the study. The table below it gives for each verdict the measured value and the bound behind it. The report explains those that change a number or a verdict, lists the rest in the supplement, and never uses an id without its title.

Where they hide, from 19 replications:

- **A value** differs between a table and a constants file.
- **An operation** differs from the printed equation, for example an "integral" that is a least-squares solve. This one misleads most: whoever implements the equation cannot reproduce the figures.
- **A choice is never stated**: which of several shipped bases, how many modes, which mask. Nothing in the text hints at it.
- **The prose admits several readings**, for example where an average sits relative to a nonlinear step.
- **One name means two things** across files: numbering, time units, initial conditions.
- **A default of a library** was used where the authors' script leaves a parameter unset. Read the default in the library version of the paper's date, and where it differs from the printed value run settled cells at both.
- **A compared model is published nowhere.** Enter the printed parameters into the printed equations and see whether the reported operating point exists; this needs no code. Exclude your own solver and your reading of the symbols first.

**The printed equation or number is not always the one the figure shows.** Taher's Eq. 9 has a normalisation typo and the figures use the plain standard deviation; Them2026 prints a peak dose of 0.45 and cites a panel that peaks at 0.52. Read the cited panel before a number becomes a quantity. Where text and panel differ, that is a finding about the original or a divergence, entered before the first run.

**An entry that a later run overturns is rewritten**, not amended. Its evidence is a dated measurement: one entry of Pang2023 recorded a step as unverifiable because of a voxel order of ours that was wrong, and kept everyone from measuring it again.

## Phase 1.5 — Scope, then backend-fit + gaps → `backend-fit.md`

**Scope.** Pick which targets to replicate: **all** (default) or a **selected subset** (`{T1,T2,T7}`). Only selected targets become experiments in Phase 3. If the scope is contested, settle it with the user before continuing — do not guess.

**Backend-fit + gaps** (`docs/analysis/backend-fit.md`). For the selected targets, build a feature matrix (delays? Lyapunov/Benettin? adiabatic sweep? noise? multi-mode? time-gated events? sparse coupling?) and pick the execution backend that supports them — **with rationale**. tvboptim (JAX) is common because delays, Lyapunov and adiabatic `lax.scan` sweeps are tvboptim-gated today; plain forward sims and operating points run on any backend.

**Pin the model CLASS from the supplement, not the main text — it decides the backend features.** A biophysical paper's main text rarely tabulates the network; the operative parameters *and the model class* live in the SOM / supplementary methods. Get that document, and cross-check a published re-implementation's parameter file (a NEST/Brian2/Auryn repo), flagging where it re-tuned a value. The class is a first-order fork the backend-fit turns on: current-based (`τ_m dV = -V + I`, drives in mV) vs conductance-based (`C dV = g_L(E_L-V) + …`); instantaneous δ-PSC (a v-jump per spike, no synaptic time constant) vs kinetic conductance; Gaussian white-noise vs Poisson external drive; sparse-random vs all-to-all wiring. Reading the class off the main text — or off a template that happens to be conductance-based/Poisson — is how you build a plausible *wrong* model; decide it here, and Phase 7 verifies it.

**Spiking / event-driven targets pick a spiking backend, and the two do different jobs.** A single spike-driven synapse or small event-driven model — a Tsodyks–Markram short-term-plasticity synapse driven by a defined spike train, an EPSP train — runs on the **NeuroML** backend (`run("neuroml")`): the STP synapse is a first-class component, `neuroml:blockingPlasticSynapse` + a `components.plasticityMechanism` of `tsodyksMarkramDepMechanism` (depression) or `tsodyksMarkramDepFacMechanism` (facilitation), mapping `initReleaseProb=U`, `tauRec=τ_D`, `tauFac=τ_F` (template `docs/Interoperability/NeuroML/examples/Ex7_STP.qmd`); the presynaptic drive is a `neuroml:spikeGenerator` (regular) or `spikeArray` (preset times). A **recurrent spiking network** (thousands of LIF neurons, structured populations, population activity) is the **Brian2** path instead. The native Brian2 backend runs: all-to-all conductance synapses (lowered to O(N) population-sum hubs, incl. a multi-gate saturating NMDA), **sparse random / one-to-one connectivity** (`connectivity: random` + a `connection_probability` in the edge's `parameters`, or `one_to_one`), **instantaneous (δ) current-based PSCs** (a spike jumps `v_post` directly, no synaptic time constant — the Amit–Brunel / Mongillo form), **per-synapse short-term facilitation/depression**, **Gaussian white-noise membrane drive** (`StateVariable.noise.intensity` on a current-based cell that declares `tau_m`), and **timed current-pulse stimulation** (`neuroml:pulseGenerator` — item cue / nonspecific readout). What Brian2 still does NOT accept is a *defined spike source* (`spikeGenerator`/`spikeArray`) — that single-synapse-driven-by-a-preset-train case stays on NeuroML. Spike **rasters persist to the container** (`spikes__<pop>__t/i`, `population__firing_rate`, `population__size`, `populations`/`duration_ms` attrs); a spiking figure binds those. A **synapse-internal trace the figure shows (mean u/x) should be MEASURED, not reconstructed**: declare `record: true` on the synapse's state variable and the Brian2 backend attaches a clock-driven, zero-delivery *observation probe* (a sampled copy of the population's synapses, same STP driven by the same spikes), persisting the population-mean as `synapse__<pop>__<var>` — the state the network actually integrated, on a byte-identical run (the probe delivers nothing). Prefer this over replaying the Tsodyks–Markram recurrence on the spikes in a `code/` fn; keep that reconstruction only as the **fallback** where a backend can't expose synapse state (the NeuroML single-synapse path), and cross-check the two agree (they did, to ~0.01). This is a case of the next rule — *measured beats a parallel analytic model of the same quantity*; the gap (record synapse state) was an addable backend primitive, not a permanent "u/x are analytic" limitation. (Event-driven STP records a frozen staircase under a plain StateMonitor, so the clock-driven probe is what makes the continuous "u held through the delay" trace measurable at all.) Different experiments in one recipe can use different backends (a rate reduction on tvboptim beside its spike-level companion on neuroml). A NeuroML cell's nested channels, gates and rates go under `components:`; `modes:` is not a synonym (TVB's mode axis is `number_of_modes`).

**Surface feature gaps now**: a need not yet supported (e.g. the Lyapunov exponent of a *delayed* closed loop under `vmap`) holds up its target — flag it as a framework/schema enhancement before you build, cite the issue in the target's `description`. Until it is there the claim is not tested, and the gap is its `reason`. This early gap-finding is what sets honest expectations instead of surprising you mid-YAML. **But a gap is often an *addable general primitive*, not a permanent blocker** — an instantaneous δ-PSC synapse, a white-noise membrane drive, a timed current pulse, sparse random connectivity are backend features any study of that class wants. A gap that generalizes is built, root-cause and with a regression test, by the team that owns the part of the framework it falls in, so that the target can run. A target declares `status: out` for a framework gap only where no request for it stays open: a capability specific to this study that the framework will not take ("NEVER give a study its own execution machinery"), or one its owner has declined, and `reason` says so. State intent in the metadata either way (the YAML declares a δ-jump or a `noise.intensity`, not a backend mechanism). **A stand-in inside the model for a capability the framework lacks is the same gap, never a divergence.** Them2026 first walked two parameters with one path parameter in the Dynamics, because a branch of limit cycles could not be continued in a second parameter, and joined two-parameter loci from the special points of one-parameter runs; both went when the continuation layer learned to continue cycles and their folds in a second parameter (`assets/sweeps.md`), which is the order to work in.

**Data obtainability — decide BEFORE building (the biggest time-saver).** For every claim ask what its tests need: a sign, a pattern or an ordering survives any reasonable input, a specific number needs the paper's exact one. Then confirm that the exact input is obtainable *now* — papers routinely publish only raw data behind a login, link a repository that is gone, or name the wrong author. If it is not obtainable, choose a **documented substitute**, declare it as a divergence `ours_and_paper` in `data`, and say in its `evidence` which numbers it caps. Do not start a hunt for a file that may not exist. (Koller: the exact HCP-S900 Schaefer-1000 connectome was unobtainable; the dTOR one reproduces the mechanism from in-strength to waves and caps the edge-level FC number.)

A third input class sits between obtainable and unobtainable: one the paper **synthesises from a distribution it gives but a seed it doesn't** (an artificial bimodal-Gaussian net power, a random connectome ensemble). You can match the *distribution* — and hence the mechanism — faithfully, but the *realization*, and any count or threshold read off it (the number of critical/solitary nodes), is realization-dependent by construction and cannot be bit-exact. Such a number is a printed value to compare with and never a test, unless the claim is the number. Reproduce the distribution's construction exactly (its deterministic structure too — e.g. generator/consumer roles from the real grid), and **never tune the synthesis seed to hit the paper's integer** — that is fitting, not replication. (Taher: P^G is a symmetric random bimodal the paper never published → 6 vs the paper's 9 solitary is an honest realization gap; the real-data P^R reproduces its 11 exactly on the same simulator — which is what *proves* the gap is the data, not the code.)

A fourth: **published artifacts routinely carry the OPTIMUM but not the search that found it.** Pang2023 publishes the fitted model's FC/FCD and a 2-element `KS`, and nothing of the 20-point `r_s` landscape those came from — that curve exists only as a published raster (Extended Data Fig 10). So a sweep target's *shape* can be compared only figure-to-figure while its *optimum* compares numerically. A value read off a raster takes `provenance: axis_read` and its reading error as `uncertainty`. (Ours reproduced their descending limb almost exactly under a one-grid-step shift while the ascending limb was far shallower — enough to state as a lead, not enough to claim a mechanism.)

## Phase 2 — Source the data → `sourcedata/README.md` (tracked) + gitignored data dirs

**Skip this phase if your study is self-contained** — a bifurcation / phase-portrait / normal-form study whose every parameter comes from the paper's equations and tables needs no external data; then `sourcedata/README.md` is one line ("no external inputs; all parameters from <paper> §X / Table N"). Otherwise, for studies with a network, empirical target, or stimulus input:

`tvbo study init` seeds `sourcedata/README.md` as the **one tracked pointer** to every input: exact upstream source (author, year, DOI, licence), the sheet/column → paper-quantity map, checksums, **exact download + regenerate steps**, and which quantities are synthesised vs sourced. Name the true upstream source, never a derived intermediate. The seed ends with a section headed "Personal data". Where an input describes individual people, that section states the rule the study holds the data under (the agreement and the terms of use), classifies every input in one table (what it is, its level, per participant or aggregate, where it lives, whether it may be published) and says in one sentence what the report shows of individual participants; a study with no such input says so there in one line. A self-contained study keeps the one line of the paragraph above as its whole file, without this section. It is the place **writing-reports** refers to for a panel that shows individual participants' data.

**Match the MODALITY the Methods name, not the one that is easiest to load.** "The same data" from one release comes in forms that are not interchangeable: a volumetric NIfTI and the grayordinate CIFTI derived from it differ in voxel set, in coverage and — the one that bites — in spatial smoothness. Pang2023's Methods say connectopic mapping was applied to *"the volumetric voxel-wise resting-state fMRI data"*; using the CIFTI subcortical grayordinates instead covered 88 % of the ROI's voxels rather than 100 %, and produced a similarity field whose spatial autocorrelation was several times shorter, which was the whole of a target's shortfall for two sessions. **Record the modality in `sourcedata/README.md` as a decision, with the Methods sentence quoted**, and treat a coverage mismatch against the authors' own published arrays (their matrix is N × N over the full mask, yours is over a subset) as the first evidence that you took a different file.

**Do not vendor sizable or upstream data into git — gitignore it and document how to fetch it.** Place data by provenance:

- the **paper's own published data** (its source-data workbook/arrays, and your extraction of them into `.nc`/etc.) → `sourcedata/original_study/`, with the rest of the paper's material (gitignored — it is the paper's content, regenerable from the raw per `sourcedata/README.md`), *not* `derivatives/`;
- **third-party raw inputs** you feed the model (connectomes, atlases) → `sourcedata/` (gitignored);
- only genuinely small, freely-redistributable open inputs may be carried in git.

`code/`'s prep script reads the raw source and emits the tvbo-ready `Network` (+ small CSV/npz for inspection) into a gitignored location; do NOT hand-edit derived artifacts.

**(Network studies) pin the parcellation AND its order variant up front, then verify the mapping.** An atlas often ships in several orderings of the *same* parcels (Schaefer-1000 `7Networks` vs `17Networks` = identical parcels, different node order); using the wrong one silently scrambles every brain map and correlation without erroring. Fix the paper's exact atlas + order variant, align every array **by parcel label** (never by position — guards hemisphere swaps), and **verify with a self-consistency correlation**: a quantity mapped against itself under your alignment must give +1.000 (e.g. in-strength computed from the SC vs the paper's published in-strength). A silent order bug is among the costliest — it yields plausible, wrong figures.

## Phase 3 — The recipe: one tvbo-native `<Study>.yaml`

See **writing-models** for the Dynamics form and **running-simulations** for sourcing (inline vs YAML vs `iri`) and the CLI. Replication-specific rules:

- **Encode what the study IS; only `Dynamics` is mandatory.** A single-node study carries no `network`/`coupling`; a multi-node study adds them (abstract graph or brain connectome). A parameter sweep / bifurcation diagram is an `Exploration` over the swept parameter with a fixed-point / eigenvalue / peak observation; a **fit to data is an inference / optimisation experiment** (see **running-simulations**) whose target is the recovered parameter + goodness-of-fit, not a trajectory. Match the paper's structure, not a template's shape.
- **An experiment's `id` is an integer.** `id: 7`, never `id: hom`: the container's `exp-<id>`, `--experiment` and `used: {experiment: <id>}` select by it, and a word fails the load with an `int_parsing` error; the word belongs in the `label`.
- **A derived variable is read by its name wherever its expression occurs.** Declare `psp = y1 - y2` once and write `S(psp)`, never `S(y1 - y2)`: an equation that repeats the expression leaves the derived variable unused and the function it enters unconnected in the rendered equation graph, and the two copies can drift apart.
- **A swept *branch* is not a plain grid — read `assets/sweeps.md` first.** If the paper's sweep tracks a hysteresis / partial-sync branch, a continuation, or a per-value analysis (λ₁(K), eigenvalues), that file covers warm-start branch tracking (`sweep_seeding: from_previous` + `bidirectional`), restarting a per-point analysis over the recorded branch (`from_experiment` / `source_point: branch`, shardable), and IC ensembles — deterministic (`initial_conditions.<state_var>`, an evenly-spaced grid over one state variable's initial value, for a paper's linspace IC fan) or stochastic (`distribution.seed` vs `execution.random_seed`). A product grid over independent cells needs none of it.
- **Spec at the root, callables flat in `code/` (zero-config).** Loading the study puts `code/` on the import path, so `callable: {module: <study>_analysis}` and a figure's `code_modules:` resolve by bare name — no driver, no `PYTHONPATH`, no vendored package. Set `code_source` ONLY to point the importable code elsewhere — a `{git, ref, subdir}` repo or a shared directory — never a local `code/` subfolder. This keeps the spec (backend-independent metadata) at the top level and its code under `code/`.
- **Reuse within a file** with shared `&dynamics` / `&params` / `&network` anchors + per-experiment `<<:` overrides; **reuse across files** with `!include path.yaml`, which substitutes the whole included document at that position (a `dynamics:`, an algorithm block, a whole experiment). `!include` resolves through the same load path as a monolithic study (byte-identical materialisation), so a big study can be a thin root that `!include`s per-experiment / shared-component files. (`!include` takes a whole file — there is no `#fragment` selector; to reuse one block, put that block in its own file and include it.) **The included file is the bare VALUE at that position, not a study-shaped document**: a `figures: !include figures.yaml` needs `figures.yaml` to be a bare *list* of Figures (its prose header becomes `#` comments), not a second spec with its own `title:`/`label:`/ `figures:` keys. A sibling `figures.yaml` that the root spec never `!include`s is **invisible to `tvbo run`** — the study renders no figures and the drift is silent, because rendering that file directly still works. If you can't `tvbo run <Study>.yaml` and get the figures, they are not in the recipe. Order experiments so a `from_experiment` source precedes its dependents (operating point before its control runs) — then bare `tvbo run <Study>.yaml` resolves the seeds in one pass. When regime experiments differ only in one value buried inside an otherwise-identical block (a µ_ext inside the cell `Dynamics`), **lift it OUT to a declarative input** — a full-duration `pulseGenerator` drive — so the whole recurrent network is one shared anchor and only the small drive differs per experiment. This both compacts the recipe (a 4-regime spiking study collapses from 4× the network to ~1×) and is the more faithful encoding (an external drive is an input, not a cell property).
- **A package the study needs is declared in the recipe, not in a `requirements.txt`.** Matching a paper's method sometimes means using the paper's tool — a spectral parameterisation, a particular solver — and an `environment` states it on whatever runs that code (the study, an analysis or an experiment), carrying the version the study was reproduced against and why that tool rather than another:
  ```yaml
  environment:
      name: spectral-fit
      requirements:
          - name: fooof
            version_spec: "==1.1.1"
            description: >-
                The paper reads the aperiodic exponent and the in-band peak from a FOOOF fit; a different peak-finder estimates a different quantity.
  ```
  A loose file beside the recipe is metadata the datamodel cannot see, cannot validate and cannot put in the report; a study whose report imports something nothing declares runs only on the machine that happens to have it. The declared `environment`s say what is needed (the workflow kit's `requirements.txt` holds their union), `prov-<label>_soft` records what actually ran, so the two can be compared rather than assumed equal.
- Non-obvious params get a one-line comment tying them to the paper (equation/figure).
- Overriding a param replaces it wholesale (YAML merge is shallow) — restate `unit`/ `description`, or don't override when the anchor default already matches.
- Encode the *intent* declaratively (gates via a Piecewise/`autonomous:false` RHS, adiabatic branch via `Exploration.sweep_seeding: from_previous`, delayed self-terms via the coupling graph) — not a backend mechanism.

**Prose in the recipe IS the report's prose.** Every `description:` and `label:` in the spec is public-facing: `Study.report()` prints an experiment's `description:` as its Methods paragraph, and rendering a figure composes its `Figure.description` and its panels' descriptions into the caption the report prints. Three rules, each of which a whole corpus of studies broke before anyone wrote them down:

- **One line per paragraph; never hard-wrap prose to a column.** Keep `description: >-` and put the whole paragraph on a single continuation line, blank line between paragraphs. Text wrapped at ~95 columns soft-wraps a second time in any editor and turns the block into a ragged staircase, which is the first thing a human reading the recipe sees. A folded block is reflowable only while every line sits at the same indent: a *more-indented* line inside `>-` keeps its literal newline, so a description that built a list that way must be rewritten, not reflowed.
- **ASCII punctuation in every slot, not just figure captions.** No `—`, no `–`, no ` -- `. They reach xelatex through the report, where the LaTeX-not-Unicode rule already applies to captions and panels, and an em-dash every second sentence is the house tell for machine-written prose. Pick the construct the sentence wants: `:` for the definitional appositive it usually is, `,` before `which`/`so`/`and`, `;` between two clauses, parentheses for a real aside.
- **Self-sufficient and short.** A reader of the rendered report never sees the YAML around it, so the description names its own subject. It is a caption or a Methods paragraph, not an essay: what the thing is, what it returns, and the one convention a reader would otherwise get wrong.

Which keys are prose is a fact to look up, never a guess: `description:`/`label:` are prose, a figure's `layout:` block is a mosaic whose line structure IS the figure, and `rhs:` is an expression. A blanket reflow over "every block scalar" destroys the mosaic the first time it runs.

**Bulk-editing a recipe: anchor on content, and prove the value did not change.** Line numbers go stale mid-edit, because the user has the file open and one save shifts every anchor below it, so match a block by its first line of text and not by `L2433`. A reflow is safe only when you show it changed nothing: parse the old block and the new one as standalone scalars and assert the strings are equal. That check is what catches the more-indented block above instead of silently mangling it.

**There is no cheap structural check for a recipe fragment.** `yaml.safe_load` cannot parse a study at all: `<<: *anchor` onto an `!include`-tagged node fails in PyYAML whichever constructor you register, because merge-key flattening runs on the node graph before any constructor does. Use `yaml.compose_all` for syntax and tvbo's own loader for semantics. `tvbo validate schema` covers only files that carry a `tvbo_class` envelope; an `!include`-able `circuit.yaml` or `dynamics_*.yaml` answers `'id' is a required property` and tells you nothing.

**Anchors do not cross an `!include` boundary, so a fragment cannot serve variants that override one nested key.** `dynamics: &dmf !include spec/model-x_dynamics.yaml` composes correctly and `<<: *dmf` merges it, but the merge is shallow and an anchor written *inside* the included file is invisible to the including one. So a second experiment that wants the same Dynamics with a different `receptor` or a different `J_i` must restate the whole `parameters:` block, because `parameters:` is replaced wholesale and there is no `&dmf_params` to merge back in. The workable forms are exactly two: keep the Dynamics **inline in the root** with `&dmf` / `&dmf_params` anchors and override with `parameters: {<<: *dmf_params, J_i: ...}` (the corpus's proven pattern), or `!include` a fragment that genuinely never varies. Choose before you write the fragment -- discovering it afterwards means moving the whole block. And do not leave the fragment behind after inlining: a `spec/` file the root never `!include`s is invisible to `tvbo run` and drifts silently.

**A recipe carries no stacked `#` blocks.** The prose that used to live in a 40-line file header belongs in the object it describes: the study's own `description:` takes what the recipe encodes, where the custom code stops and what the paper's own working points are; an experiment's or an analysis's `description:` takes the reason for its settings, within its limit of three sentences; a parameter's, a state variable's or an observation's takes the one sentence that says what it is and why it has its value; the evidence a banner carried goes to the `evidence` of a divergence. What is left is a single line — `# ── Experiment 4: the r_s landscape (T21) ──` for navigation, or one line of rationale beside the value it explains. Three kinds of comment survive as a block, because none of them is prose: a reference list (the schema has no top-level `references:` slot), commented-out configuration kept as a documented toggle, and a provenance table of `key: value` lines.

Migrate rather than delete, but check what you are migrating first: a stale header is the reason the rule exists. One study's header described a 68-region proxy network while the `network:` block below it declared 66 regions from a different source — two descriptions of one thing, and the comment was the wrong one. When the spec already says it better, the block is redundant, not lost. And a comment that documents a FIGURE's internals (why a mosaic row is empty, why a camera elevation is what it is) does not belong in that figure's `description:`, because that field is the public caption; collapse it to a line instead.

**The length of a description is limited, and the evidence goes to the divergences.** **writing-reports** states the limit for each kind of description and its reason ("Keep the recipe's own text publishable"). For a replication the consequence is where the rest goes: which candidates were tried, what a probe measured and how a divergence was established are evidence, and evidence stands in the `evidence` of a divergence, never in the description. Folding a file header into a description, as above, moves the statement of what the recipe encodes and nothing else.

**When the recipe grows N near-identical experiments to work around an axis that raises, the missing capability is the fix, not the workaround.** Kadak2025 wrote eleven anchored per-condition experiments because `network.edges.delay` was not a sweepable graph leaf; the axis was then added to tvboptim's codegen with four tests, and the eleven collapse to one. A recipe that repeats a block once per value of something is telling you that the something is an axis. Weigh it honestly — a framework change costs a day and every later study inherits it, while eleven hand-anchored experiments cost the same day and have to be kept in step forever — and when the axis genuinely cannot exist, say so in `backend-fit.md` rather than leaving the repetition unexplained.

## Phase 4 — Analyses: declare the non-simulation results too

Study-specific reductions — order parameters, bifurcation / fixed-point detection, spectral peaks, control masks, fit residuals — → pure, backend-agnostic, independently-testable functions in `code/<study>_analysis.py`, referenced from the recipe via `callable: {name, module: <study>_analysis}`. Keep them NumPy; carry data as **labelled xarrays**, never positional reshapes. When aligning a paper's connectome/observable to your node order, match **by label**, never by position (guards silent hemisphere/order swaps). Note the host/grid split: *declared* observations run on the host (plain NumPy is fine); only what you put under `record:` runs inside the jitted/vmapped grid and must be backend-traceable (a non-traceable recording raises).

**When the authors compute the same derived quantity, pin its DEFINITION against their arrays before you write the callable.** A name like "circuit-mean weight change" or "resonance distance" rarely determines a construction, and several constructions can be within a decimal of the printed value on one figure while disagreeing everywhere else. The check is arithmetic on published inputs and costs minutes: recompute the statistic from the paper's own arrays under each candidate, and implement the one that reproduces it. **Reproduce the number the published CODE prints, not the number the prose quotes** — a published Jupyter notebook stores its executed cell outputs, and where the two disagree the prose is a divergence, not a target. In Kadak2025 matching the manuscript's `.196` selected one construction and matching the notebook's own `0.127655` selected a different one; the second reproduces five printed correlations to six decimals and the first reproduces none, and the replication shipped the first for two sessions. See `assets/published-artifacts.md`, "A derived quantity is DEFINED by the analysis code".

**A result the report quotes but no simulation produces is an `Analysis` in the study's `analyses:` block — not a script you ran once.** This is the same rule as non-negotiable #1 applied to the half of a replication that is *analysis* rather than dynamics: a paper's basis solve, a group average, a gradient decomposition, a cohort statistic. An `Analysis` `is_a FunctionCall`, so it names the `code/` callable and its arguments, and each argument is either a literal `{value: …}` or a declared input — `{used: {analysis: <name>, output: <var>}}` for another analysis, `{used: {experiment: <id>, output: <var>}}` for a run.

An `Argument` takes **only** `value:` or `used:`. It does not take `producer:` -- that slot lives on a `Parameter`, and putting it on an analysis argument fails at load with `TypeError: Argument.__init__() got an unexpected keyword argument 'producer'`, from inside linkml's inlined-slot normaliser rather than anywhere that names the analysis. When an analysis needs a quantity a `producer:` builds, promote the producer to an analysis of its own and bind it with `used:`. That is the better encoding anyway: an array used both as a model parameter and as something a later analysis correlates against must provably be ONE array, and routing both through a declared analysis is what makes that structural instead of a coincidence between two calls with the same arguments:

```yaml
analyses:
  - name: fig1_basis_raw
    label: "That basis on the 29,696 cortex vertices"
    description: >-
      The solve returns all 32,492 vertices (zeros in the wall); the analyses run on the cortex vertices only ...
    callable: {name: mask_vertices, module: pang2023_analysis}
    arguments:
      data: {used: {analysis: fig1_basis_solve, output: emodes}}
      mask: {value: "sourcedata/templates/surfaces/fsLR_32k_cortex-lh_mask.txt"}
```

Declaring it buys four things a script cannot: it runs in dependency order alongside the experiments under a bare `tvbo run <Study>.yaml`; its output persists as a container a figure can bind (`used:` is the same PROV edge Phase 5 uses); the `used:` graph is what makes staleness computable at all (the transitive `after` set of the bullet on re-running experiments); and the `description:` is where the *convention* the analysis embodies gets stated as metadata — which of two bases, which mask, which polarity — instead of living as a comment in a function.

Re-derive one with `tvbo run <Study>.yaml --analysis <name>`; it re-runs that analysis only and names the downstream containers it has just made stale. It is local-engine only and refuses to combine with any flag that selects or reshapes simulation work (`--experiment`, `--shard`, `--rendered`, `--limit`, `--smoke`, `--set`, `--pin`, …), because an ignored flag there would exit 0 having simulated nothing — a "success" on a cluster. An `Analysis` is also the one place the recipe still permits arbitrary Python, so non-negotiable #10 lands hardest here: make it resumable if it is slow, never parallel.

Two scale/ensemble traps: (1) a **trial ensemble needs per-cell reseeding** — add an `execution.random_seed` sweep axis so each trial draws a fresh PRNG key; a codegen-constant key makes every "trial" identical (a degenerate ensemble that silently reads as zero variance). (2) **At grid scale, record a reduced/streaming observable, never raw trajectories** — a full θ/voltage trace over a 15k-point grid is terabytes; a streaming reduction (e.g. effective frequency accumulated online) keeps resident memory ~constant (block-size, not trajectory-length), so the whole grid vmaps on one GPU with no sharding.

Two detector traps (both silent, both cost a session here): (3) **an outlier/critical-node detector calibrated on one condition can quietly fail another — verify its count on EACH.** An absolute `|x| > thr` test measures from a fixed zero; a parallel condition that shifts the population baseline breaks it. Taher's solitary detector returned 6 nodes for P^G (locked bulk at ω≈0) but *all 438* for P^R, whose synchronised bulk co-rotates at −0.11 Hz. Make such tests **relative to the population's own baseline** (deviation from the profile median/mode), and check the returned count against the paper *for every condition* (P^G *and* P^R, control *and* patient), never just the first. (4) **When two callables compute the same quantity, they must use the same criterion.** A control *mask* and a solitary *ordering* that both mean "which nodes are solitary" drifted apart (one median-relative, one absolute) — reproducing one condition and breaking the other. Grep for siblings and align them. (5) **A statistic that picks an EXTREMUM over a whole trace needs a physically admissible window.** A latency read as a global `argmax` will happily select numerical ripple that precedes the event: Pang2023's time-to-peak put one region's peak *before* the stimulus could reach it, on a 341× smaller amplitude than the real arrival, because a 200-mode truncation leaves pre-arrival oscillation everywhere. Restrict the search to what the physics allows (`t ≥ t_on + d_min/(γ_s r_s)`) — and before calling the difference a discrepancy, **run the same statistic on the authors' own published arrays**: theirs had the artefact too (7 of 180 regions non-causal, and the correction moves their own published P from 0.034 to 0.093), which turns "our number disagrees" into a documented property of the published definition. The companion instinct to resist: **do not drop the inconvenient unit.** Check the released code for an actual exclusion first; when there is none — as here — the outlier is telling you the statistic is wrong, not that the region is bad. (6) **A cohort reduction must be NaN-aware AND must report the N it actually scored.** In any real cohort some units are incomplete — a subject missing two of the paper's tasks, a parcel outside the mask. A plain `mean` propagates that one gap into the whole column, and, worse, a paired test computed afterwards divides by a denominator counting units it never scored, so the statistic is wrong in a direction no NaN reveals. Aggregate with `nanmean`/`nanstd`, drop non-finite pairs *before* the test, and carry the surviving N into the prose. (`xarray`'s `.mean(dim=)` already skips NaN for float dtypes; the trap is the raw-NumPy path beside it, which is why the two must be checked separately.) Pang2023's T32 lost one subject's EMOTION and RELATIONAL contrasts out of 255, and that alone NaN'd the entire task column.

**A setting that the paper and the code leave open is settled by a declared search, never by the look of a plot.** When a parameter, a threshold or a readout rule that a result depends on is unknown or reported inconsistently, trying values until the panel looks right is tuning to the plot, and another setting may draw a similar figure. Declare the search in the recipe, in three parts. The *target* is every number the paper PRINTS that the setting affects, in every figure that shares the setting. The *loss* is their misfit: each difference is divided by the uncertainty of its number and squared, and the squares are summed. The search declares each uncertainty with its derivation. The *space* is every candidate reading, one exploration axis per unknown (contrast × threshold × readout), the printed setting among them; a noise seed is never a candidate (Phase 1.5). A candidate is *rejected* when its misfit exceeds a bound declared with the search before it runs, derived as the next paragraph says. The printed numbers decide first. Among the candidates they cannot separate, the main result is drawn at the one whose values the paper or the published code gives for this very component, and a value with no source in either is not a candidate for it; every other candidate that passes is listed with its misfit and shown in the supplement, and a printed setting that fails goes there as the other variant (Phase 6). A selection stands only if it repeats across disjoint blocks of trials. A value read off a published image is a check on the selection and never a selector. The recipe carries the selected value as a literal, and the harness asserts that it is the selection the stored misfits give, so the literal cannot outlive the search. Disclose the selection in the Discussion as recovered by matching (Phase 6). Schirner2023 selects its evidence contrast this way, against ten numbers a supplementary panel prints.

**The pass bound is computed by resampling, and chi-square is only a check.** The bound is the 95 % point of the misfit a true candidate shows: draw samples of the paper's printed size from the candidate's own trials and round them to the printed precision, then score each draw with the search's own loss and its own selection, so that a setting the search chooses is chosen again inside every draw. A printed number that carries no trial noise (the two input currents of Schirner2023's Fig. 2d) is a rounding constraint the candidate meets or fails, not a further term of the misfit. Give the chi-square 95 % point for the count of numbers that carry trial noise beside the bound, as an approximation: it misses the correlation between numbers computed from shared noise, and the selection.

### The replication-pairs contract (REQUIRED)

Every study states its findings as **pairs**: a number the paper published beside the number this study reproduced. One schema, portfolio-wide — so a consumer joins on numbers and never parses prose or per-study naming. The study declares them in its spec as **`targets:`**: each `ReplicationTarget` pairs quantities whose published side is a literal the paper prints, with provenance and locus, or a `used:` DataRef into the converted published data, and whose reproduced side is a `used:` DataRef into the study's own containers, and states the tests that decide its claim. Published values are **never typed in code** and never read from a spreadsheet. `tvbo run <spec> --targets` writes the pairs container through `tvbo.analysis.replication.pairs_payload`, which validates the vocabularies and computes the deviations so no two studies compute them differently, and the results of the tests beside it.

Required per row: `quantity`, `published`, `reproduced`, `kind`, `published_provenance`, `join_sound`. `kind` is what **our** side is; `published_provenance` is where the **paper's** side came from and bounds how far a deviation may be read; `join_sound` is false where the two sides are not established to denote the same object. `deviation` is **relative** and portfolio-wide — never emit a field of that name meaning an absolute difference.

`tvbo.analysis.replication.conforms(container)` reports what a written container lacks, so a study is onboarded by satisfying the contract and no consumer needs a per-study adapter.

**Schema, migration recipes by container shape, traps and the per-study runbook: `assets/replication-pairs.md`.**

## Phase 5 — Figures: declare them in the study's `figures:` block

Figures are **metadata**, rendered by codegen — not a hand-written plotting script. Each paper figure is a `Figure` in `<Study>.yaml`'s `figures:` list (schema `schema/figure.yaml`). `tvbo figure render <Study>.yaml` — run automatically by `tvbo run <Study>.yaml` — emits a self-contained, editable `docs/figures/scripts/plot_<name>.py` **and** runs it, producing `<name>.png` beside it. Iterate one figure fast with `tvbo figure render` (the results stay put; only the plot re-runs). Copy `assets/figures.snippet.yaml` for the block and `assets/figures.py.tmpl` for the panel module.

**`docs/figures/` is THE render target — one place, gitignored.** The rendered `<name>.png` sits at its root and its generated `plot_<name>.py` in `docs/figures/scripts/`, so the directory the report and reviewers browse holds IMAGES, not twice as many files. That subdirectory is **not** called `code/`: in a study that name means the authored, tracked, importable code the recipe references by bare module name, and a generated artifact must not borrow it. It sits inside the report's own Quarto project, so a report embeds a figure where it was rendered instead of staging a second copy. Everything downstream resolves it the same way — the report's `FIGS = study_path("figures", root=ROOT)`, and any script that still writes a supplement image — so a figure and the report that embeds it can never point at different copies. Both the `<name>.png` and the generated `scripts/plot_<name>.py` are regenerable, and the record already ignores them; never hand-edit the gate to say so.

**A `Figure` is layout + binding + style; keep compute and plotting code out of it.** The mechanics are in **`assets/figures.md`** — every `layout` key, the size/aspect/type-size measurement protocol, how a grammar panel binds its data through `layers`/`used`/`encoding`, when a bespoke `@bsplot.register_panel` interior is warranted, how to choose *which* point a marker marks, and how the paper's own published data binds by IRI. Read it before writing the block: three of its rules — derive `height` from the original's pixel aspect, set `trim_margins: false`, and VERIFY type size in pixels rather than trusting the declared `font_size` — are the most-repeated defects in this skill's history, and every one of them costs a re-render.

**Compute lives upstream, never in the figure** (the ladder, design decision #4): prefer an **Observation** declared on the experiment (plot-ready, recorded as `observation__<name>`) → else a **declarative reduction** in the tvbo schema → and only last a registered `transform`. The `Figure` stays presentation-only.

**Integrity (#3) is declarative too.** A panel whose TVBO data isn't ready sets `placeholder: "<label>"` — it draws a labelled placeholder in the paper's layout, never the paper's replotted source data. **Guard by data-requirement, not per figure:** a group-level panel often reproduces from group data while its per-subject sibling is blocked — give only the blocked panels a `placeholder`, so the reproducible ones ship.

**Render spatial data in the paper's coordinate/surface convention**, not a convenient substitute — e.g. plot brain-region values at the paper's surface parcel centres (Koller uses the fsaverage5-*inflated* COM), not the raw MNI centroid; the convention changes the figure's look and can misalign, so derive the coordinates from the paper's surface and verify the mapping **by label** (a `custom` surface/heatmap panel's job).

**A/B compose stays a report concern**, not a `Figure`: the study renders only *our* figure; the side-by-side against the paper original is composed in the **report** by `tvbo.utils.report.report_figure` — one implementation, never a per-study `ab()` — gated for copyright by the Phase-6 internal/public split and staged inside the original-study directory. Do **not** bake the © original into any committed or shared image, or into a `Figure`.

**Every figure carries a caption, and `Figure.description` is it.** Write each figure a `description:` in the `figures:` block and each panel its own. The report composes them into the figure's caption with `figure_caption` while it is built (single source of truth, no retyping, no stored copy). What a caption is, when a panel gets a derived clause and how a display selection is declared are stated once, in **writing-reports**, under "Every table and every figure carries a caption". The report prints it from an **`#| output: asis`** cell so the description renders as markdown and may use **LaTeX math** (`$I_0$`, `$\sigma$`), NOT an inline `` `{python}` `` (whose output is verbatim and would print literal `$`/`**`). Keep the description in LaTeX + ASCII, never Unicode.

**Figures are LaTeX-compatible — no Unicode glyphs in a panel.** Circled numbers (①②③), Unicode Greek/subscripts (σ, I₀, λ₁, Γ) and em-dashes are font-fragile (render as tofu, or just look wrong) and are not portable. Mark sampled points with a **numbered colored disc** — a filled circle marker plus a plain white digit centered on it (`ax.plot(x, y, "o", color=…, ms=…)` + `ax.text(x, y, "2", ha="center", va="center", color="white", fontweight="bold")`) — matching the paper's style, not a `①` glyph. Use matplotlib **mathtext** for symbols (`$\sigma$`, `$I_0$`, `$\Gamma$`, `$t/T$`), and a hyphen, not an em-dash, in titles. This is the figure-side of the same LaTeX-not-Unicode rule the report captions follow.

## Phase 6 — Report: `docs/report.qmd`

**The outline is one record, and the report is filled from the recipe.** `tvbo study init <Name> -t replication` writes `docs/report.qmd` from the outline in `schema/replication_report.yaml`, the only place where the order of the sections and their contents is fixed; do not repeat or repair it by hand. Each heading of the file is followed by a cell that either prints a part from the recipe and the results (`R.show("verdicts")`) or holds a place for a text of yours (`R.text("background")`). From then on the file is yours to edit: move a cell, write text between cells, replace a cell by text.

**Four texts are the author's**, and everything else is written from the recipe:

| Text | Question | Length |
|---|---|---|
| `original` (Summary) | What did the original study ask, and how did it go about it? Readable without the paper: every term explained, the earlier work it rests on cited | four or five sentences |
| `conclusion` (Summary) | What does the reader take away: what holds, what does not, and what has to be known to rebuild it? | three or four sentences |
| `background` (Introduction) | What was known before, and why does the question matter? | one or two paragraphs, cited |
| `synthesis` (Discussion) | What does the replication show as a whole: what holds, for what reason, and what does not? | two or three paragraphs |

The Summary is one piece of prose without headings or labels: read it from the first to the last sentence and check that each paragraph follows from the one before, and that "we" and "the paper" are never mixed up. The titles of targets and divergences stand inside its sentences ("that the rhythm pauses after the flash", "the time step in the convolutions"), so word a target's `label` as a clause and a divergence's as a noun phrase with its article.

Write each either into the recipe under `report_texts:` or straight into `report.qmd` in place of its cell. The last cell, `R.close()`, stops the public build while a text is missing or a part of the outline is shown nowhere.

**What the generated parts say is written in the recipe, so that is where it is corrected.** A clumsy sentence about a claim is its `statement` or its target's `description` (what the evidence shows beyond the verdict, one paragraph at most, often empty). A sentence about an experiment is the experiment's `description`: its purpose, in publishable prose, and never what the settings table already says. A caption is the figure's. An experiment that inherits its sibling's `description:` through a YAML anchor prints its sibling's sentence, so give each its own.

**Every part of the argument is complete before the report is read.** `tvbo validate study` names a claim without quote or place, a test without `rationale`, a criterion without `basis`, a divergence without `evidence`, an id that is not declared, a text the outline does not have and an input without `provenance`.

**Provenance is recorded, not narrated.** The study, each network and each empirical dataset carry a `provenance:` with what they are derived from, version or commit, access date and licence; programs come from the records the runs write. The report states them under Sources. Name every tool that took part, a language model included, as a tool and never as an author; write "not recorded" where nobody knows any more.

**A setting the paper reports two ways is run both ways.** When the Methods print one value and the code, a table or the paper's own outputs imply another, do not choose by reading. Declare both as one more exploration axis of the experiment where the setting varies. The main result uses one of them, the divergence names both and gives the comparison as its `evidence`. Until the other variant has run, the divergence is `outcome: open`, with `effect: verdict` where the other value could turn a claim around, which leaves that claim inconclusive, and `effect: unknown` where no verdict rests on it.

**A variant earns its place by the question it answers.** A variant that answers a conflict between paper and code, or a question about substitute data, is evidence for a divergence. A detour of ours, an earlier reading that the code contradicts, leaves the recipe.

**A choice RECOVERED by matching the published material is a divergence that says so.** This is the easiest way for a replication to overclaim, because every number is computed and still a reader cannot tell that part of the pipeline was tuned until it matched. Its `evidence` says that the value was chosen by matching, against which published array, and which alternatives were tried. The claims it touches name it. The agreement is then evidence about the *paper's* pipeline and **not** an independent check of yours, and `synthesis` says this where a main claim rests on it, with what in the chain was *not* fitted. (Pang2023 once reported six numbers within 3.1 points while three choices had been fixed by scoring against the authors' arrays, and the report named none of them.)

**The report states the work, not its history.** No "corrections to earlier claims", no "we first assumed", no remark that a run is missing in this build. Open work goes to the study's task list.

**The original is spoken of in one place.** Flaws of the paper stand under "Findings about the original", from `original_findings:`; the verdicts say only whether the claim held in our setup. State there what is wrong and where, without judging its authors, and say that divergences are visible only because the code is published.

**A number computed in a scratchpad is not a computed number.** Diagnostics done outside the recipe — a sensitivity sweep, a cross-tabulation against the published data — produce exactly the kind of striking figure that ends up typed into prose, where nothing recomputes it and nothing catches it drifting. Promote them before they enter the report, and there are only two homes:

- **A declared analysis**, when the diagnostic runs on your own artifacts: a sensitivity sweep becomes an analysis with its own arguments.
- **The checks against the reference** (Phase 7), when it must read the published data.

**A composite is staged inside the original-study directory whose figure it embeds, and that is now enforced rather than remembered.** A composite is a COPY of the publisher's figure, and a copy is only as protected as where it is put: ignoring the original **where it was downloaded** does nothing about one made under an otherwise-tracked tree. A missing rule left the composites untracked-but-not-ignored, and the next `git add -A` committed the paper's figures to history — every replication shipped before the record existed had that hole, in all eleven studies, because the entry was simply missing from a hand-written skeleton. Putting the stage under the original-study directory means the one rule that keeps the original unpublished covers every composite made from it. It is a `tracked: none` directory in the record, `tvbo study init` writes the rule from it, `tvbo validate study` fails if the file drifts, and a test scaffolds a study and asks git itself. Verify rather than assume all the same: `git check-ignore -v` on the composite must NAME the rule that ignores it. The internal A/B build is a **local check**, not a deliverable: `report_internal.pdf`, the composites, and `sourcedata/original_study/` are all local-only, and the one shareable artifact is `report.pdf`, which opens no © original at all. Take each figure from the recipe's own `figures:` block (`figures_in_paper_order` for the order, `figure_caption` for the caption) rather than from a hand-written list of stems and captions.

Rules for the tests themselves:

- **Run every test on the PUBLISHED data before you let it judge you.** A test is a reading of the paper, written in Phase 1 from prose you may have read wrong. If the paper's own arrays fail it, the test is wrong. In Kadak2025 two thirds of the failed checks were wrong checks: a printed number the published code does not produce, an argmax where the paper reports a Gaussian centre, the sign of an unsigned magnitude, an exact count on a threshold that noise straddles. Correct such a test and say in its `basis` what forced the correction. **Round your value to the precision the paper prints before you compare the two**: a published `p = .001` stands for anything in [.0005, .0015).
- **A quantity defined as a DIFFERENCE has a nonzero zero, and you have to measure it.** Any "post minus pre" built from two finite estimates inherits the offset of its own noise draw, so it is not centred on zero even when nothing happened. Kadak2025's broadband AUC carried −0.03611 of its sweep's seed against an inclusion threshold of 0.061, which is what pushed the responsive count to 174 where the paper has 219; the offset is bit-for-bit reproducible from an unstimulated run of the same condition at the same seed, and subtracting it moved the count to 217 and the median ratio from 0.838 to 0.995 while moving no correlation at all. **Declare an unstimulated control experiment per condition and subtract its measured value** — do not assume the zero, and do not fit it. The tell is a count or threshold that misses in one direction while every correlation the same column feeds reproduces.
- **Score every signed difference against the noise floor of the quantity it is a difference OF — and doubt your own POSITIVE results, not only the discrepancies.** A margin between two stochastic models measured at one seed is not a result; it is one draw. Declare an `execution.random_seed` ensemble (Phase 4) for each model and report the margin in units of the seed spread. Pang2023's wave-vs-mass-model comparison looked like three wins at seed 0; against a ten-seed floor, edge FC (−0.005, 4/10 seeds) and node FC (+0.078, 7/10) are **not established** and only the FCD KS survives (−0.223, 10/10, 6.2 sd). Two claims we would have shipped. The same rule chooses the right floor for a *cohort* claim: a parcel bootstrap answers a within-subject question, so an ordering asserted across subjects needs a paired between-subject comparison (30 subjects, sign test) — which is what finally established the link our bootstrap could not. And when a single realisation *is* what a panel shows, put the ensemble's `mean ± sd` beside it so the reader sees the width.
- **Establish a direction along the whole nuisance axis, not at one point on it — then look for a measure the artefact you fear would break the SAME way.** A comparison almost always sits on an axis nobody is claiming anything about (mode count, window length, parcellation granularity). One p at one point is a choice the reader cannot audit; sweeping the axis and reporting where the direction is *established* is auditable and strictly more informative, because it also shows where the direction reverses. Pang2023's T32 went from "individual beats template" to "the individual basis is ahead at 44 of the 50 mode counts, the template at only 3 — all of them N = 5–12 — and the margin decays to nothing by N = 500": the same data, with its own limits attached. Then the stronger move, when a *positive* result of yours could be explained away by an artefact in your own pipeline: find a second measure that artefact must corrupt in the same direction, and show it goes the other way. A misaligned or badly conditioned per-subject basis loses on every measure — so individual-ahead on task maps *and* template-ahead on resting FC cannot both come from bad alignment. That turns an unfalsifiable "our solves are fine" into an internal control a reader can check. Two measures pointing in opposite directions is evidence; two pointing the same way is also consistent with a bug.
- **Prose that quotes a count or a number takes it from the results.** In a text of the recipe or the report write no number of ours that a run can change; name the claim and let the overview table carry the number. A sentence with a computed list or count is read once at zero ("exceeds it for .").

**Render and read.** `quarto render` in `docs/`, without a file, builds `report.pdf` and, for our own check only, `report_internal.pdf` with the paper's figures beside ours. Look at every page: overlapping cells, a figure without its caption, a symbol that did not render, a sentence printed twice. Then let somebody who does not know the study read the PDF against the paper, and work in what they find. **writing-reports** holds the mechanics of tables, captions, equations and the prose standard.

## Phase 7 — Verify against an independent reference

Before trusting figures, validate the recipe's core dynamics against a **standalone reference integration** of the paper's governing equation in `code/<study>_reference.py` (plain NumPy, or another backend) — recipe output must match it (byte-exact, or within a stated tolerance). **If the paper states a closed form** — a steady-state law, an iterative amplitude recurrence — that closed form IS the oracle: compare the recipe output against it directly. A self-contained study has no external input to cap the number, so the agreement is exact to integration tolerance and not in direction only. Where feasible, also cross-check via `render_code('tvb')` vs `render_code('tvboptim')`. This is what catches modelling bugs a PDF can't: e.g. per-step vs per-stage coupling evaluation converging to a *different attractor*.

**Attribute a residual gap to data vs implementation with a head-to-head.** When a metric misses the paper's number, install the paper's *own* tooling and run it on your *exact* inputs before blaming your code. (Koller: running his native `tvb-library` model on the same substitute SC gave FC r=0.27 — the same as tvboptim's 0.32 — proving the shortfall was the connectome, not the engine; without it we'd have chased an implementation bug that wasn't there.)

**A run of the authors' code is an experiment of the study, and its outputs are ingested.** Where the published code can be run (notebooks, MATLAB, C), running it is the study's reproduction (see "Reproduction or replication"), and its outputs are the ground truth the replication is validated against, closer than any number the paper prints. It counts only if it can be repeated like the rest of the study. Declare the run in the recipe, today as an `Analysis` whose callable runs the unchanged code, or reads the files it wrote, and returns labelled arrays; keep that callable under `code/`; name the file, its version and its inputs in the `description:`. Its outputs land in the study's result format, so the comparison is a `used:` binding between two containers. A number read off a terminal after running someone's notebook is a typed number with a longer story.

**When the authors publish their own derived arrays, verification becomes exact** — run our implementation on their inputs and require machine precision. Write it as a standing harness (`code/verify_identity.py`) that prints one table, because it is what you re-run after every refactor. Classify every check before writing it, because mixing the classes is how a replication overclaims: `identity` (deterministic, same algorithm — RMSE ≲ 1e-12, and **a failure is OUR bug**), `convergent` (solver-tolerance-limited — agreement stated with its floor), `stochastic` (depends on a seed you cannot set — distributional only, since matching an exact number would mean we tuned to it). A seed you can replace is not in that class: where the authors' simulator runs, hand it the recipe's own opening state and noise draws, and the comparison is an `identity` check over a stated horizon, to be run before a difference between two trial ensembles is given any other explanation (`assets/verification.md`).

**Compare the column the report's own analyses use, and show the raw one beside it.** A per-quantity comparison table is built from a name-to-name map, and a study that corrects a column keeps the raw one in the same frame under a neighbouring name. Kadak2025's map pointed at `auc_delta` while every correlation, the inclusion rule and every test ran on `auc_delta_ctrl`: the headline verification table reported the study's primary quantity at a median relative difference of 0.53 and a magnitude ratio of 0.69, where the column actually in use gives 0.10 and 1.01 with a slope of 1.02 and an intercept of 0.0002. The prose above it even claimed the corrected column was what the table compared. List **both** rows and say in the caption which is which — the difference between them is the correction, and hiding it is as dishonest as hiding the correction itself.

**Report the SCALE beside the rank, and define it so it cannot be read two ways.** Rank agreement is the honest headline for two independent simulators, and it says nothing about magnitude: a quantity can rank at ρ = 1.000 while ours is a fifth of theirs. Carry a ratio column, and make it a *total* of magnitudes rather than a ratio of medians — half of these columns are zero for half their protocols, where two medians land on the 0-to-small boundary and their ratio is set by which side each falls on. One connection's potentiation volume read 1.11 as a ratio of medians and 0.80 on every protocol where the published count is not zero, and the report stated both in adjacent paragraphs.

**Prove the figures' provenance mechanically — non-negotiable #3 deserves a check, not a promise.** "Nothing is faked" is a claim about eighty-odd panels and three hundred layers, which is not a claim a reader can audit and not one you can hold in your head across a rebuild. Add a harness check that walks the loaded study's `figures:` and asserts, with counts the report prints:

- every layer's `used:` names an experiment or an analysis, and every one of those **resolves to a container under `derivatives/tvbo/`** — so no panel is drawn from the authors' own data;
- no panel carries a `placeholder:` (or, if some do, they are named — a placeholder is a deliverable, and a report that silently contains one is the failure);
- no generated `docs/figures/scripts/plot_*.py` contains the string `original_study`;
- panels with **no layers at all** are listed with the callable that draws them. Those are the schematics — a pulse train, a set of equations — and naming them is what makes the sentence above exact rather than nearly true.

Run it as an assertion in the report's own setup, so a rebuild that breaks a binding fails the build instead of shipping a figure with no provenance.

Two rules hold whatever the authors published:

- **A check that cannot run must FAIL, not vanish.** A summary reading "50 checks, 0 failing" has to mean fifty were attempted. A check that raises before registering itself reports success for itself forever, and ours guarded the sign vectors of every displayed basis.
- **A convention you cannot verify is an ASSUMPTION — write it down as one**, in the `description` of the target it feeds, with the alternatives you rejected and a sensitivity test. Most published repositories carry no derived outputs at all, so this is the common case, not the exception, and an assumption hardening into an assertion through repetition is the standard way a replication states something it never established.

**`assets/verification.md`** has the instrument itself: the same-draw identity check for a stochastic model whose published code runs, the four identity traps (several versions of "the same" array, where a nonlinear step sits relative to an average, why "improving" the reference algorithm breaks it, NaN poisoning a least-squares solve), harness construction (parse the spec with the loader not a regex, cover every artifact the report *quotes*, compare a quantity against a reference of ITSELF), the assumption-labelling procedure, gauging a free convention on the DISPLAY path and never inside the solver, inverting a linear stage instead of fitting a scale, and verifying a figure's shape rather than only its numbers.

**When a number of ours disagrees with a published one, `assets/published-artifacts.md` is the playbook** — inventory the published files by content rather than by filename, find an order-invariant oracle before trusting any positional comparison, measure the statistic's own stability under a choice the paper never fixes before blaming your implementation, treat the SEED as one of those choices and measure it across independent ensembles rather than by resampling your own, prove a step inert with algebra rather than hunting it with sweeps, compare two derived matrices as a function of a covariate, and keep "their result" and "their printed p" as separate claims. It operates under the default this skill states everywhere: **a claimed discrepancy is our bug until a falsification test says otherwise.**

## Phase 8 — Scale out to a cluster (ONLY when one node genuinely won't do)

**Skip this phase unless the work is irreducibly large** — a per-subject cohort (one independent fit × N subjects) or a fit whose single run is itself heavy. First try NOT to need it: a big *graph* → `graph_representation: sparse` + vectorized coupling; a big *parameter grid* → a streaming reduced observable (Phase 4). Both routinely turn a "needs HPC" run into minutes on one GPU, numerically identical (~1e-16). Assess this before packaging anything.

REQUIRED output: a packed kit + a `docs/analysis/cluster-run.md` (the run route + site facts).

**The kit is the same recipe, one command — no drivers, no bash.** `tvbo workflow snakemake <Study>.yaml -o <out> --pack` emits the whole study as ONE Snakemake DAG (one rule per experiment; dataset experiments fan out per subject; a `from_experiment` dependency becomes the DAG edge), and `tvbo workflow submit <kit>` runs it. Everything stays declarative in the recipe's `workflow:` block. This is invariant #1 extended to the cluster — never hand-write sbatch — and its corollary is that every run-time knob (swap the runtime substrate, retarget the queue, resize a job, go to GPU) is a `--set` on the emit, never a recipe hand-edit.

**`assets/cluster.md` is the operational detail**, and a first cluster run needs all of it: sizing per-rule memory off the COMPILE peak rather than the streaming runtime, benchmarking to measure that peak instead of reasoning about it, the frozen-vs-spec dual-mode kit for a version-skewed node, the float32 divergence that NaNs a stiff fit on the cluster but never locally, the read-only container filesystem, which fixes need an image rebuild vs a re-emit, why a dry run catches no runtime bug (smoke-test one experiment in the container first), and running the orchestrator off the login node.

---

## Symptom index — something is wrong, start here

Every entry below **raises nothing**: plausible numbers, a clean summary, a figure that renders. That is exactly why they are indexed by symptom and not by topic — you cannot go looking for the section whose name you do not yet know. Find the line matching what you are seeing, then read its entry in full in **`assets/traps.md`** (dynamical and numerical traps first, then workflow pitfalls).

**The dynamics are plausible and wrong**

- A band power differs by a few percent between your trials and the authors' although your reduction is identical to theirs on their own series → a spectral line on a band edge and a window of another sample count (`assets/traps.md`, "A band mean of a periodogram").
- An empirical matrix reaches an observation as a literal string, or the observation returns the trajectory → the matrix has to be an edge layer of the network (`assets/traps.md`, "An empirical target reaches an observation").
- Tick labels show boxes where minus signs belong → `unicode_minus` with a text font that has no U+2212 (`assets/figures.md`).
- Published code run in your own harness returns NaN, an empty result or scores near zero → check the step you called it with against the step its own demo or driver uses before reading anything into it (non-negotiable 12).
- Some sweep cells return a growing non-finite fraction while the low-parameter cells look healthy → the step was sized for the paper's *fitted* parameter, not the stiffest thing the grid visits.
- Halving the step does not merely remove NaNs, it *moves the optimum* → same cause; the converged part of the landscape was distorted too.
- The same equation diverges when solved on the mesh instead of in a truncated basis → the full operator is ~360× stiffer than the truncated one; measure the spectral radius, don't inherit the `integration:` anchor.
- A run that decayed over a short probe blows up over the production window → a marginal instability grows per STEP; measure the growth rate at two steps to tell it from a sign/operator error.
- A sweep's per-cell frame count differs from the same experiment run alone → the sweep folded transient + main into one window and the reducer's `skip` was ignored; every FC/FCD statistic is then contaminated.
- Spread climbs with coupling and reads as desynchronization → an explicit scheme at too large a `dt` sustaining numerical librations.
- A `from_experiment` seed spikes or fails to converge → a delayed system needs the τ seconds of HISTORY, not a state snapshot.
- Your trial ensemble and the authors' code disagree at one parameter value (a count of silent trials, a mean rate) → before any hypothesis, hand their simulator your opening state and noise draws and compare trajectories, in the regime under test, at matched precision, over a stated horizon (`assets/verification.md`).
- A chaotic or multistable *network* settles on a different attractor → coupling evaluated once per step; needs `coupling_evaluation: per_stage` (a no-op for a single node — there the knob is `dt`).
- The operating point sits decades away from the paper's K → a weight-normalisation convention, not a bug.
- The paper's exact control value gives the wrong regime → a near-bifurcation operating point is discretisation-specific; re-tune it by a declared search against what the paper prints about the regime, run the paper's value too, and cite the precedent.
- An FC/PLV/order-parameter number well below the paper's → duration, trial count and operating regime, before "structure-limited".
- A published unstable branch that exhaustive continuation and root searches cannot find → replay the paper's own fsolve from random seeds and classify residuals; a near-threshold model leaves merit-function ghosts (singular Jacobian → "not stable") that unfiltered solver output plots as fixed points.
- A bistability onset that moves when the scan is refined, or "the node folds at X yet the network never folds above X" reads as a contradiction → don't scan for fold windows: invert the fixed-point condition into the closed-form drive locus and read the window off its interior extrema; Newton-solve (and residual-check) any inner elimination; and say which AXIS each threshold lives on.
- A native analysis observation inverts a cross-variant ordering the paper claims → recompute it host-side at the same operating point before believing it, and check agreement PER VARIANT — two of three matching does not validate the third when it exercises a different code path.

**It ran out of memory, or took absurdly long**

- A full-length FC evaluation OOMs at hundreds of GB → the observable must stream (`reduce: streaming`), and the *pre-tuning* forward sim of a fit is not a deliverable at all.
- A dense N×N coupling matmul dominates every step → `graph_representation: sparse` before any thought of HPC.
- A stage looks I/O-bound → profile it on a COLD cache; ours was one linear-algebra call at 16.6 s of a 19 s subject while a 438 MB read cost 0.2 s.
- A comment explains why a slow path is necessary → that is a claim; measure the risk it names before accepting *or* removing it.
- A performance "gap" changes by 2× when you re-run the same configuration → one timing includes codegen and XLA compile; take the SLOPE across two or three sizes, never a single point.
- The generated model looks ~10× slower than "the same physics" you wrote by hand → your floor is probably not the same computation (no delays? a matvec instead of a per-edge reduction?); build a like-for-like floor before believing the gap.
- A fit costs far more than the integration it wraps → check the emitted module actually calls its prepared solve under `jax.jit`; `prepare()` hands back an un-jitted callable and nothing warns.
- A whole GPU is barely faster than one CPU core → per-edge delays force an (N, N) gather that is dispatch-bound; measure the per-step rate before sizing any fleet.
- A long run dies with `ImportError` naming a symbol you added minutes ago → codegen re-reads the template per experiment but imported its helper module once; a launched sweep freezes everything importable that it touches.
- A chained step re-derives on half a container → the waiter gated on PIDs exiting, which is evidence that the processes ENDED, not that they succeeded.

**The artifact is stale, or is the wrong file**

- You are reasoning about a new recipe from an old run's output → `tvbo run` without `-o` DISCARDS the container and leaves the previous one on disk.
- Figures show this run's dynamics against the previous run's analyses → re-running an experiment does not invalidate the analyses derived from it; take the dependency set from the study's own transitive `after` stage.
- A direct Python call returns the new value while the run reads the old → a cache keyed on inputs, not code; know which of the three remaining holes you are in.
- A PDF predates the figures it embeds, or a comparison artifact predates both → the framework's staleness detector only sees what a run touched; audit container → figure → compare → PDF at the end of every session.
- An A/B composite shows the wrong paper's figure → an unpinned `rglob("fig_03.png")` across a lineage of sibling studies.
- A documented "we established this is impossible" → a measurement with a date on it; any change that could bear on it invalidates it.

**The edit did not take, or landed somewhere else**

- A script reports success and the intended edit never appears (or the file explodes to megabytes) → `str.replace` on a computed slice that evaluated to the empty string.
- Paths silently resolve into a sibling study's tree → `Path(__file__).parents[N]` after the module moved; grep for the climb.
- A partly-refilled cache mixes two algorithms inside one cohort mean → deleting the cache is part of editing the callable that fills it; key the path on the choice that changed.
- A batch edit lands on the wrong lines partway through a file → the file changed on disk mid-run; anchor bulk edits on content, never on line numbers.
- One file of a multi-file edit is missing its change while the others took → the script asserted before it wrote; write each file as you finish it, and confirm with a grep for the new symbol rather than the exit code.
- `yaml.safe_load` rejects the recipe you just edited → a merge key onto an `!include` node; the file is fine and the loader is not, so check syntax with `yaml.compose_all`.
- A reflowed `description:` renders as several paragraphs, or a figure's panels move → a more-indented line inside `>-` kept its newline, or the pass touched a `layout:` block.

**The figure renders, and shows something other than what was declared**

- A colour bar sits in a ghost frame with its own 0–1 ticks, and the panel's declared tick options shape the ghost → a blanked slot is re-derived by the figure-wide format pass; re-blank after it, and skip `Axes3D`, which reads as blanked by construction.
- Panels of one quantity are labelled only on the left and their limits differ → hidden tick labels are a display change; only `share_y:` makes them honest, and a literal `ylim` clips the next run's data.
- An overlap detector reports collisions that are nowhere in the PNG → an out-of-view tick label still has a bbox; filter by the axis view interval and skip switched-off axes.
- A declared `height:` has gone negative → a size solver corrected against a stale PNG left behind by a failed render; gate the correction on the output's mtime.

- One condition of a sweep inverts its response and reads as a resonance crossing → recompute the derived column from its own container's inputs before believing it; a named argument emitted positionally binds by whatever order the datamodel yields.

**A run completes and then dies at the very end**

- A multi-hour fit finishes tuning and raises `TypeError: … unexpected keyword argument` → the keys under a pipeline `callable:`'s `arguments:` are the CALLEE's parameter names; a mismatch is only discovered after the expensive part has run.

**The claim is wrong even though the numbers are right**

- A metric matches in shape but not magnitude → the definition and the empirical modality it is compared against are part of the claim; read them from the Methods.
- An exact count differs from the paper's integer → realization dependence on an unpublished seed; state it, never tune the seed to hit it.
- A bootstrap over your own ensemble's trials says the gap to their number is systematic (z = +3.7, 0 of 2,000 draws) → it is centred on YOUR draw; only independent ensembles with fresh seeds measure where a fresh run lands, and the honest sd was 50 % larger.
- Neither your run nor the authors' own code reaches the authors' published value → the statistic may have no stable value at their protocol; rebuild their unreleased driver from their released functions and score the published number against the seed spread.
- Wavelengths differ ~1.3× across mesh sources → match the *invariant* of a geometric decomposition, not the magnitudes.
- The whole study ran at an exploration axis's value rather than the model's → a single-value axis still OVERRIDES the parameter it names; express an ensemble with `n_trials` or an `initial_conditions` sweep.
- An 8 GB outer product instead of an elementwise difference → two runs naming the same axis differently; reconcile by NAME, align by COORDINATE.
- A published panel is internally inconsistent with the paper's own workbook → a finding about the original, not a gap of the model; the claim is tested on the consistent side, and is not tested where neither side can be trusted, for that reason.
- A confident reading of a published cell turns out to be the opposite of what it computes → the read was truncated mid-assignment; match the assignment with a regex across every cell instead.
- A generated source file will not compile → a large derived array was inlined instead of declared by `source:`/`producer:`.
- A sentence in the rendered report ends "and exceed it for ." → a computed list went empty and the fixed prose around it still asserts the failure the emptiness just removed.
- A paragraph names the wrong items, or says "0.9x above" → the slot is a `max`/`sorted[:2]` over everything, and its two worst are now inside the bound.
- The prose names another verdict than the overview table → a typed sentence outlived the result; verdicts are printed from the tests and never typed.
- A verification table shows the study's primary quantity far off while every correlation on it reproduces → the name-to-name map points at the RAW column and the analyses run on the corrected one.
- A quantity ranks at ρ = 1.000 with a "median relative difference" of 0.000 and is nowhere near theirs → the ratio of two medians on a zero-inflated column; use a total of magnitudes.
- Two statistics that agree to four decimals score as a significance disagreement → an exact p compared against the paper's printed, rounded one.
- A Quarto render dies on `KeyError` at an unlabelled cell → an inline `{python}` expression inside an HTML comment, usually the seeded template's own `M["..."]` example.
- A figure's type size jumps by a factor on a one-point `font_size` change → the modal glyph cluster moved between tick labels and axis labels; report the lower quartile and the median instead.
- A cross-experiment `used:` raises "recorded by 2 producers" → an algorithm writes both `history__<name>` and `<name>`; qualify which one the binding means.

**A run costs more than it should, or a setting did not take**

- A fit is far slower than the same work elsewhere in the same run → suspect the TIMER before the code; find where its clock starts and what sits between it and the print.
- An algorithm that another one `depends_on` takes hours → its post-tuning evaluation is a full-duration simulation of the whole experiment, and the algorithm after it supersedes the observations; grep `used:` to see whether anything reads them.
- A phase reports an impossibly fast time after you split its timer → JAX dispatch is async; `block_until_ready` before the timestamp or the split is decorative.
- More cores buy nothing → measure `AveCPU / Elapsed` (`sstat -j <id>.0`) for the effective core count before requesting more; the efficient point for a cohort and the point that fits a wall are different decisions.
- A cohort resubmission walls again → read `sacct` and the previous run's job logs first; the recipe's own comment about duration is not evidence.
- A control and a variant produce identical numbers → the variant did not happen; an env var, a dropped `--set`, or a stale cluster runtime overrode the declaration.
- A staged fit will not fit the wall → splitting is free only where the deposit already restarts each stage; otherwise the delay history, monitors and FC ring restart and it is a divergence.

**Also in `assets/traps.md`**: keep generated files out of git at the study root; track `docs/analysis/` from the first commit (it is the only copy of the figure map and the backend comparison); the report must stand alone with no cross-references to a sibling study; hand-written `plot_*.py` and A/B compose drivers are redundant; a *live* vendored dependency is not cruft, so confirm against the actual run paths END-TO-END before deleting it; and framework gaps surface late if you skip Phase 1.5 — find them before the YAML.

## Layout

Everything in this section is generated from `schema/study_layout.yaml` and from the code that builds the filenames — the single ground truth. Regenerate with `tvbo study layout --sync <file> --template replication`; never edit a block by hand, and never restate a path, an ignore rule or a filename grammar anywhere else, here or in a study. A rule that is written down twice is a rule that will be right in one place.

<!-- BEGIN STUDY LAYOUT (generated by `tvbo study layout --sync`; do not edit) -->

```
<Study>/
  dataset_description.json      declares the dataset type, its name, and the BIDS version it was written against
  README.md                     what the study does, and how to run it
  CITATION.cff                  how to cite the study, in the Citation File Format
  CHANGES                       the dataset's version history, in the BIDS `CHANGES` format
  AGENTS.md                     what a coding agent needs before it edits the study: who does what, the commands, the rules, and this layout
  REUSE.toml                    which licence covers which path, in the REUSE format: the study's data, documents and results under the licence `tvbo study init --license` names, `code/` under MIT
  <Study>.yaml                  the entry recipe: the one specification a run is given
  .gitignore
  .bidsignore
  LICENSES/                     the full text of every licence `REUSE.toml` names, one file per SPDX identifier
  spec/                         recipe fragments the entry recipe includes, each named for what it specifies: `model-<name>_dynamics.yaml`, `atlas-<name>_network.yaml`, `exp-<id>_experiment.yaml`, `ana-<name>_analysis.yaml`, `fig-<id>_figure.yaml`, and `desc-<name>_<class>.yaml` for a piece several records share, such as `desc-<name>_parameter.yaml` or `desc-<name>_noise.yaml`
  code/                         callables the recipe references by bare `module:` name: builders, transforms, observation and analysis functions
  sourcedata/                   inputs the study did not compute
    README.md                   where each input comes from and how to obtain it
    original_study/             material published by the work being reproduced: its PDF, figures, released data and code
      fig_comparisons/          A/B composites placing one of the paper's figures beside ours
  docs/                         the report and everything it reads
    report.qmd                  the report, every number computed from the run
    _quarto.yml
    references.bib
    report_internal.qmd         the A/B wrapper that places our figure beside the original
    report.pdf                  rendered from `report.qmd`, so it is a product like any other
    report_internal.pdf         rendered from `report_internal.qmd`, which draws the paper's own figures beside ours
    .quarto/                    quarto's own cache for this project, rewritten on every render
    figures/                    render target for the declarative figures, each named `fig-<id>_desc-<descriptor>` -- the identifier the document prints and a camelCase descriptor -- so a figure's record, the script that draws it, its image and its caption all carry one name
      scripts/                  the plotting script each figure generates, kept beside what it renders
    analysis/                   what the study commits to and how it is checked, written down before the run rather than read off it: a preregistration for a study proposing something of its own, and for a reproduction the figure inventory, the divergence register and the backend comparison the files below carry, its targets and the values the paper publishes being declared in the recipe's `targets:`
      figures.md                the paper's figure inventory, which released file produces each figure, and which of them this study reproduces
      backend-fit.md            why this backend was chosen, from the targets' feature needs rather than by default, and what the alternatives could not do
    notes/                      the gap register and open threads, kept local so a note can be blunt
  derivatives/                  nested derivative datasets
    tvbo/                       one flat derivative dataset holding every container this study computes: `exp-<id>_model-<name>_result.h5` for a run, `ana-<name>_result.h5` for an analysis, each beside one `.yaml` sidecar: the frozen, re-runnable spec that produced it
      dataset_description.json  declares the derivative type, the generating tool, and the source dataset, which is the study root two levels up
      constants/                the arrays that arguments bound with `used:` read, each staged once in a file named by a hash of its content (`bound.<hash>.h5`)
  logs/                         run logs
  .tvbo/                        build root
    kits/                       self-contained runnable kits packaged from the spec, each with its own shards under `<kit>/shards/`, named `split-<index>`
    cache/                      cached intermediate results, keyed on their inputs
```

<!-- END STUDY LAYOUT -->

### Naming a spec fragment

<!-- BEGIN SPEC SUFFIXES (generated by `tvbo study layout --sync`; do not edit) -->

| suffix | declares |
|--------|----------|
| `_dynamics` | one `Dynamics` |
| `_network` | one `Network` |
| `_experiment` | one `SimulationExperiment` |
| `_analysis` | one `Analysis` |
| `_figure` | one `Figure` |
| `_study` | one `SimulationStudy` |
| `_dataset` | one `Dataset` |
| `_dataref` | one `DataRef` |
| `_theme` | one `Theme` |
| `_function` | one `Function` |
| `_target` | one `ReplicationTarget` |
| `_algorithm` | one `Algorithm` |
| `_parameter` | one `Parameter` |
| `_stateVariable` | one `StateVariable` |
| `_noise` | one `Noise` |
| `_coupling` | one `Coupling` |
| `_integrator` | one `Integrator` |
| `_observation` | one `Observation` |

<!-- END SPEC SUFFIXES -->

### Naming a result

<!-- BEGIN RESULT NAMES (generated by `tvbo study layout --sync`; do not edit) -->

```
[sub-{subject}_][ses-{session}_]exp-{experiment}[_model-{model}][_desc-{description}][_split-{split}]_{suffix<result>}{extension<.h5|.yaml>}
ana-{analysis}[_desc-{description}]_{suffix<result>}{extension<.h5|.yaml>}
```

| entity | identifies |
|--------|------------|
| `sub-` | The subject a per-subject shard ran, when a dataset fans out over a cohort. Absent for a single-network run. |
| `ses-` | The session of that subject the shard ran, when the subject's data has several. Never without `sub-`. |
| `exp-` | The experiment id the run came from — the `name` of one entry under the study's `experiments:`. |
| `ana-` | The name of a declared analysis, in place of `exp-`. A file carries one or the other, never both. |
| `model-` | The dynamics the run integrated, so the one fact a reader most wants to filter on is queryable rather than buried in `desc-`. |
| `desc-` | BIDS's free-text discriminator, for two results of the same experiment that differ in nothing a named entity captures. |
| `split-` | The array-task index of one shard of a sweep, zero-padded. Present only until the shards are gathered. |

<!-- END RESULT NAMES -->

### What is tracked

<!-- BEGIN IGNORE FILES (generated by `tvbo study layout --sync`; do not edit) -->

`.gitignore`

```gitignore
# Generated by `tvbo study init` from schema/study_layout.yaml (template: replication). Edit the record, not this file.
sourcedata/*
!sourcedata/README.md
docs/.quarto/
docs/figures/
docs/notes/
derivatives/*
!derivatives/tvbo/
derivatives/tvbo/*
!derivatives/tvbo/dataset_description.json
logs/
.tvbo/
docs/report.pdf
docs/report_internal.pdf
```

`.bidsignore`

```gitignore
# Generated by `tvbo study init` from schema/study_layout.yaml (template: replication). Edit the record, not this file.
LICENSES/
spec/
derivatives/tvbo/constants/
/AGENTS.md
/REUSE.toml
/<Study>.yaml
```

<!-- END IGNORE FILES -->
