"""The stimulus events of an experiment, lowered to the fields code generation reads."""

from __future__ import annotations

import numpy as np

from tvbo.specify.methods._runtime import datamodel_module
from tvbo.specify.records import keyed_items


class Events:
    """The stimulus events of an experiment, lowered to the fields code generation reads."""

    def add_stimulus(self, stimulus):
        """Attach a stimulus to the experiment.

        Args:
            stimulus: Either a `Stimulus` instance, or a name/ontology class (`str` or `owlready2.ThingClass`) resolved to a `Stimulus` via `Stimulus.from_ontology`.
        """
        import owlready2 as owl

        if isinstance(stimulus, datamodel_module().Stimulus):
            self.stimulation = stimulus
        elif isinstance(stimulus, (str, owl.ThingClass)):
            self.stimulation = datamodel_module().Stimulus.from_ontology(stimulus)

    def _propagate_event_names_to_dynamics(self) -> None:
        """Hand experiment-level event names down to the datamodel_module().Dynamics before it parses.

        An event's name is a symbol its dfun references, so the Dynamics needs it in its symbolic scope at parse time or the name falls through to SymPy's global namespace (see `Dynamics.get_symbolic_elements`). Only the names travel; the events themselves are lowered later by `_resolve_events`.
        """
        events = getattr(self, "events", None)
        dynamics = getattr(self, "dynamics", None)
        if not events or dynamics is None:
            return
        names = [key for key, _ in keyed_items(events, "events")]
        is_mapping = isinstance(dynamics, dict)
        existing = dynamics.get("events") if is_mapping else getattr(dynamics, "events", None)
        if existing:
            return
        if is_mapping:
            dynamics["events"] = {str(n): {"name": str(n)} for n in names if n}
            return
        for n in names:
            if n:
                dynamics.events[str(n)] = datamodel_module().Event(name=str(n))

    def _resolve_events(self) -> None:
        """Lower declarative stimulus/stimulation Event fields into the form the (shared) tvboptim codegen already consumes — done in Python at load time, exactly like graph-generator resolution, so no template change is needed and a sampled ``weight_distribution`` goes through the same printer-backed sampler a graph generator's `sample` step does.

        Applies to every event the codegen emits as an external input: the stimulus synonyms and the condition-triggered ``continuous`` / ``discrete`` types. A condition-triggered event needs the same name and region lowering as a stimulus does, because it reaches the dfun through the same ``external_input[name]`` port; skipping it left such an event bound to nothing, computed each step and silently discarded.

        Per event:
        - ``event_type: stimulation`` is normalised to ``stimulus`` (synonym), so the codegen's ``'stimulus' in event_type`` filter matches; a condition-triggered type is normalised to its lower-case spelling, which is what the codegen's own branch dispatches on. Every downstream filter compares case-sensitively, so an ``event_type`` left as written is how a ``Continuous`` event would be lowered here and then dropped by the very filter this lowering exists to satisfy.
        - ``target_variable`` becomes the event's effective ``name`` — the codegen exposes ``external_input[name]`` as the dfun variable.
        - ``target_regions: all`` (or labels/indices) is lowered to integer ``regions``; ``weight_distribution`` is sampled (seeded, reproducible) into the ``weighting`` array via the canonical resolver. Both are the legacy fields the codegen reads.
        - equation-level ``parameters`` are merged onto the event so the stimulus equation's symbols (e.g. ``T_drive``) resolve.
        """
        events = self.events
        if not events:
            return
        from tvbo.specify.methods.network.generators.procedural import draw

        n_nodes = getattr(self.network, "number_of_nodes", None) or getattr(self.network, "number_of_regions", None) or 1
        labels = {}
        try:
            for i, node in enumerate(getattr(self.network, "nodes", None) or []):
                labels[str(getattr(node, "label", getattr(node, "id", i)))] = i
        except Exception:
            labels = {}

        for _key, ev in keyed_items(events, "events"):
            et = str(getattr(ev, "event_type", "stimulus") or "stimulus").lower()
            is_stimulus = "stimul" in et
            if not (is_stimulus or et in ("continuous", "discrete")):
                continue
            ev.event_type = "stimulus" if is_stimulus else et  # the spelling every codegen filter compares against

            tv = getattr(ev, "target_variable", None)
            if tv:
                ev.name = str(tv)

            # A data-driven waveform is named relative to the spec that declares it, exactly as a network `data_file` is, so a study says `sourcedata/<file>.npy` and runs from any working directory. The codegen inlines the path into the generated module, where a relative one would resolve against wherever the run happened to start.
            data_location = getattr(ev, "dataLocation", None)
            if data_location:
                from pathlib import Path as _Path

                path = _Path(str(data_location))
                if not path.is_absolute():
                    src_file = getattr(self, "_source_file", None)
                    base = _Path(src_file).parent if src_file else _Path.cwd()
                    ev.dataLocation = str((base / path).resolve())

            # target_regions ('all' | labels | indices) -> integer regions
            tr = getattr(ev, "target_regions", None) or []
            if isinstance(tr, str):
                tr = [tr]
            tr = [str(x) for x in tr]
            regions = list(getattr(ev, "nodes", None) or getattr(ev, "regions", None) or [])
            if tr and not (len(tr) == 1 and tr[0].lower() == "all"):
                regions = [int(labels.get(x, x)) for x in tr]

            weighting = list(getattr(ev, "weights", None) or getattr(ev, "weighting", None) or [])

            # weight_parameter -> weights array: a derived weighting states WHERE it came from (`source:`/`producer:`) and is read here, never inlined into the spec.
            wp = getattr(ev, "weight_parameter", None)
            if wp is not None and not weighting:
                from pathlib import Path as _Path

                from tvbo.specify.sources import param_io

                src_file = getattr(self, "_source_file", None)
                resolved = param_io.resolve(
                    wp,
                    source_dir=_Path(src_file).parent if src_file else None,
                    context=self,
                )
                if resolved is None:
                    raise ValueError(
                        f"event {_key!r}: `weight_parameter` "
                        f"{str(getattr(wp, 'name', '') or '<unnamed>')!r} declares no "
                        "`value`, `source` or `producer`, so there is no weighting to read."
                    )
                weighting = [float(x) for x in np.asarray(resolved).ravel()]

            # A `subset` distribution stays declarative: the stimulus codegen draws one region mask per trial, so no static weighting is resolved here.
            wd = getattr(ev, "weight_distribution", None)
            is_subset = wd is not None and str(getattr(wd, "name", "") or "").lower() == "subset"

            # weight_distribution -> weights array (canonical, seeded resolver)
            if wd is not None and not is_subset and not weighting:
                n = len(regions) if regions else int(n_nodes)
                try:
                    samples = draw(wd, (n,), seed=getattr(wd, "seed", None))
                except ValueError as exc:
                    # The sampler names a graph-generator step, which says nothing about which stimulus is unresolvable. Fail — dropping the weighting silently is the bug this replaced — but name the event and field.
                    raise ValueError(f"event {_key!r}: `weight_distribution` cannot be sampled: {exc}") from exc
                weighting = [float(x) for x in samples]
            if weighting and not regions:
                regions = list(range(int(n_nodes)))
            if weighting and len(weighting) != len(regions):
                raise ValueError(
                    f"event {_key!r} has {len(weighting)} weights and targets {len(regions)} node(s). A stimulus weighting is aligned with `nodes`, so the two must agree."
                )
            if regions:
                ev.nodes = regions
            if weighting:
                ev.weights = weighting

            # MUTATE the multivalued slot: assigning a dict re-coerces it to the list form and every later `dict(ev.parameters)` fails.
            eq = getattr(ev, "equation", None)
            eq_params = getattr(eq, "parameters", None) if eq is not None else None
            if eq_params:
                target = getattr(ev, "parameters", None)
                if target is None:
                    ev.parameters = {}
                    target = ev.parameters
                for pk, pv in keyed_items(eq_params, "parameters"):
                    if pk not in target:
                        target[pk] = pv
