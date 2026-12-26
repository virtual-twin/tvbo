"""What a `Dynamics` does, on every `Dynamics` however it was built.

`hatch_build` attaches `DynamicsMethods` to the generated class by name, so a model loaded from a file, validated or resolved onto an edge answers the same questions as one built by hand. This module holds what a model is made from and what is done with it as a whole, [`building`](#tvbo.specify.methods.dynamics.building.Building) adds its elements one by one, and [`symbolic`](#tvbo.specify.methods.dynamics.symbolic.SymbolicLayer) answers for its equations.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
from sympy import Symbol

from tvbo.specify.methods._runtime import Copyable, Shared
from tvbo.specify.methods.dynamics.building import Building
from tvbo.specify.methods.dynamics.symbolic import SymbolicLayer

if TYPE_CHECKING:
    import owlready2

    from tvbo.run.results.continuation import BifurcationResult
    from tvbo.run.results.timeseries import TimeSeries


class DynamicsMethods(Building, SymbolicLayer, Shared, Copyable):
    """A model: where it comes from, its checks, its runs and its drawings."""

    COLLECTION = "dynamics"

    @classmethod
    def from_ontology(cls, ontoclass: owlready2.ThingClass | str, **kwargs):
        """The model an ontology class describes.

        Args:
            ontoclass: The class, or its label among the neural mass models.
            **kwargs: Slots of the model that are given and not read from the ontology.
        """
        from tvbo.explore.ontology.query import label_search
        from tvbo.specify.sources.ontology import populate_from_ontology

        if isinstance(ontoclass, str):
            ontoclass = label_search(ontoclass, root_class="NeuralMassModel", exact_match=["label"])[0]
        model = cls(name=ontoclass.name, **kwargs)
        populate_from_ontology(model, ontoclass, **kwargs)
        return model

    @classmethod
    def from_pyrates(cls, path: str, operator_key: str | None = None):
        """The model of one operator template of the PyRates YAML file *path*: the one named *operator_key*, without its ``_op``, else the first. `SimulationExperiment.from_pyrates` reads all of them.

        Example:
            ```python
            Dynamics.from_pyrates("synaptic_plasticity.yaml", operator_key="tsodyks")
            ```
        """
        from tvbo.generate.backends.pyrates.circuit import from_pyrates_yaml

        return cls(**from_pyrates_yaml(path, operator_key=operator_key))

    @classmethod
    def list_db(cls, model_type: str | None = None) -> list[str]:
        """The names of the curated models, those of *model_type* where one is given: ``mean_field``, ``neural_mass``, ``phase_oscillator``, ``phenomenological``, ``spiking``, ``generic`` or ``field``."""
        return super().list_db() if model_type is None else sorted(cls.db_overview(model_type)["name"])

    @classmethod
    def db_overview(cls, model_type: str | None = None):
        """The curated models as a table of ``name``, ``model_type``, ``system_type`` and ``description``, those of *model_type* where one is given."""
        import pandas as pd

        from tvbo.explore.database import list_entries_with_metadata

        columns = ["name", "model_type", "system_type", "description"]
        table = pd.DataFrame(list_entries_with_metadata("Dynamics")).reindex(columns=columns)
        table = table.fillna({"model_type": "", "system_type": "continuous", "description": ""})
        table["description"] = table["description"].str[:80]
        if model_type is not None:
            table = table[table["model_type"] == model_type]
        return table.sort_values(["model_type", "name"]).reset_index(drop=True)

    def _from_ontology(self, key: str) -> bool:
        """Fill what this model leaves open from the neural mass model the ontology labels *key*; whether there is one."""
        from tvbo.specify.sources.ontology import ontology_class, populate_from_ontology

        ontoclass = ontology_class(key)
        if ontoclass is None:
            return False
        populate_from_ontology(self, ontoclass)
        return True

    @property
    def ontology(self):
        """The ontology class of this model's name, `None` where it is not a known neural mass model."""
        from tvbo.specify.sources.ontology import ontology_class

        return ontology_class(getattr(self, "name", None))

    def __repr__(self) -> str:
        return f"{self.name} - {len(self.parameters)} parameters and {len(self.state_variables)} state variables"

    def check_units(self, strictness: str = "dimensional", time_unit: str | None = None):
        """A verdict for each equation on its dimensions: `consistent`, `inconsistent`, or `underdetermined` where a unit it needs is not declared (`tvbo.specify.units.check.check_units`)."""
        from tvbo.specify.units.check import check_units

        return check_units(self, strictness=strictness, time_unit=time_unit)

    def check_backend(self, format: str, code: str | None = None):
        """A verdict for each state variable on whether the code generated in *format* states this model's equation: `equal`, `differs`, or `unread` where the reader does not interpret a construct (`tvbo.generate.backend_check.check_backend`)."""
        from tvbo.generate.backend_check import check_backend

        return check_backend(self, format, code=code)

    def add_stimulus(self, stimulus, as_derived_variable: bool = True):
        """Attach a stimulus, with a warning where no state variable takes one.

        Args:
            stimulus: A `Stimulus`.
            as_derived_variable: Write it as the derived variable `stim_t`, its parameters named with the suffix `_stim`; otherwise it is kept as the model's `stimulus`.
        """
        variables = self.state_variables.values()
        if not any(sv.stimulation_variable or "stim_t" in sv.equation.rhs for sv in variables):
            warnings.warn(
                "No state variable with attribute `stimulation_variable=True` set. Stimulation will have no effect.",
                stacklevel=2,
            )
        if not as_derived_variable:
            self.stimulus = stimulus
        elif stimulus.equation is not None:
            equation, parameters = stimulus.get_expression()
            self.add_derived_variable("stim_t", equation.subs({name: Symbol(f"{name}_stim") for name in parameters}))
            for name, value in parameters.items():
                self.add_parameter(f"{name}_stim", value=value)

    def get_initial_values(self, default: float = 0.1, N: int = 1, seed: int = 0):
        """The opening state, one value for each state variable, or an array of shape ``(state variables, N)`` where any of them declares a `distribution`.

        Args:
            default: The value of a variable that declares none.
            N: How many draws of each variable.
            seed: The run's seed (`run_seed`). A distribution draws from its own `seed` where it declares one, else from this one (`initial_state_distribution`), on a generator keyed also by the variable's position among the variables that declare a distribution, as tvboptim folds that position into its key, so two variables under one seed draw independently. A draw scales and shifts the generator's standard variate in two roundings, which give the same bits on every platform, where numpy's own `uniform` and `normal` fuse them into one on arm64.
        """
        from tvbo.specify.elaboration.distributions import initial_state_distribution
        from tvbo.specify.elaboration.values import initial_value

        variables = list(self.state_variables.values())
        drawn = [sv.name for sv in variables if sv.distribution]
        if not drawn:
            return np.array([initial_value(sv, default) for sv in variables])

        def draws(sv):
            if not sv.distribution:
                return np.repeat(initial_value(sv, default), N)
            spec = initial_state_distribution(sv, seed)
            rng = np.random.default_rng((spec["seed"], drawn.index(sv.name)))
            if spec["family"] == "normal":
                return spec["loc"] + spec["scale"] * rng.standard_normal(N)
            return spec["lo"] + (spec["hi"] - spec["lo"]) * rng.random(N)

        return np.array([draws(sv) for sv in variables])

    def execute(self, format: str = "tvb", **kwargs):
        """The model's code in *format* as an object to call: a configured TVB model, a tvboptim dynamics, or the derivative function of any other format.

        Args:
            format: The backend, e.g. `"tvb"`, `"tvboptim"`.
            **kwargs: Arguments of the object's constructor.

        Raises:
            ValueError: If *format* declares no entry point.
        """
        from tvbo.generate.parts import part_format
        from tvbo.run.runtimes.python import bound

        key, _ = part_format("Dynamics", format)
        if key not in ("tvb", "tvboptim"):
            return bound(self, format, **kwargs)
        built = bound(self, format)(**kwargs)
        if key == "tvb":
            built.title = self.label
            built.configure()
        return built

    def run(self, format: str = "python", **options) -> TimeSeries | BifurcationResult:
        """Run the model by itself on a backend: its course, or its branch where the backend continues equilibria (`tvbo.run.experiment.run_model`).

        Args:
            format: The backend, by its key or an alias. ``"python"`` is tvbo's own integrator.
            **options: ``duration`` and ``dt``, by default the schema's; ``continuation``, the `Continuation` a continuation backend runs; for ``"python"`` also ``integration``, the `Integrator` whose method the run steps by, the times ``t`` in place of ``duration`` and ``dt``, the opening state ``u_0`` and the arguments of the model's derivative function, such as ``stimulus``; and any option of the backend.

        Returns:
            A [`TimeSeries`](#tvbo.run.results.timeseries.TimeSeries), or a `BifurcationResult` from a continuation backend.
        """
        from tvbo.run.experiment import run_model

        return run_model(self, format, **options)

    def plot(self, *dims, layout=None, panels=None, **kwargs):
        """The course of this model in one, two or three dimensions (`tvbo.report.plot.dynamics.plot_dynamics`), or several *panels* in a *layout* (`tvbo.report.plot.dynamics_layout.plot_dynamics_layout`)."""
        if layout is None and panels is None:
            from tvbo.report.plot.dynamics import plot_dynamics

            return plot_dynamics(self, *dims, **kwargs)
        from tvbo.report.plot.dynamics_layout import plot_dynamics_layout

        return plot_dynamics_layout(self, layout=layout, panels=panels, **kwargs)

    def animate(self, parameter, values, *dims, **kwargs):
        """The plot of this model as *parameter* takes each of *values*, a `matplotlib.animation.FuncAnimation` (`tvbo.report.plot.dynamics.animate_dynamics`)."""
        from tvbo.report.plot.dynamics import animate_dynamics

        return animate_dynamics(self, parameter, values, *dims, **kwargs)

    def plot_ontology(self, **kwargs):
        """The neighbourhood of this model in the ontology (`tvbo.report.plot.ontology.plot_model`)."""
        from tvbo.report.plot.ontology import plot_model

        return plot_model(self.ontology, **kwargs)

    def plot_dependency_tree(self, ax=None, style: str = "tree", **kwargs):
        """What the model's equations read, drawn as a graph; the figure, or None where *ax* is given.

        Args:
            ax: The axes to draw into, by default those of a new figure.
            style: ``"tree"`` puts every symbol above the derivatives it enters (`tvbo.report.plot.equation_graph.plot_equation_tree`). ``"graph"`` merges each derivative with its state and draws the variables in boxes with an arrow for every dependency, which shows the feedback between them, the parameters and inputs small beside what they enter (`tvbo.report.plot.equation_graph.plot_equation_graph`).
            **kwargs: What the function of that style takes.

        Raises:
            ValueError: If *style* is neither, or if the axes given are too small for the graph.
        """
        from tvbo.report.plot.equation_graph import plot_equation_graph, plot_equation_tree

        styles = {"tree": plot_equation_tree, "graph": plot_equation_graph}
        if style not in styles:
            raise ValueError(f"style must be 'tree' or 'graph', not {style!r}")
        return styles[style](self, ax=ax, **kwargs)
