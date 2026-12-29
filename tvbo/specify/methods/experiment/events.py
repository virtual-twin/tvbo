"""The stimuli of an experiment, and the names of its events its model reads as symbols."""

from __future__ import annotations

from tvbo.specify.methods._runtime import datamodel_module
from tvbo.specify.records import keyed_items


class Events:
    """The stimuli of an experiment, and the names of its events its model reads as symbols."""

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

        An event's name is a symbol its dfun references, so the Dynamics needs it in its symbolic scope at parse time or the name falls through to SymPy's global namespace (see `Dynamics.get_symbolic_elements`). Only the names travel; the events themselves are lowered later, by `tvbo.specify.elaboration.events.resolve_events`.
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
