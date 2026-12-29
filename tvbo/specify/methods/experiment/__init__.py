"""The behaviour of a `SimulationExperiment`: binding local dynamics, a network, coupling, integration settings, monitors and stimulation into one YAML-round-trippable object, configuring and resolving its coupling and delay metadata, rendering backend code, and running it on any supported backend.

Attached to the generated ``SimulationExperiment`` by ``hatch_build``, so every construction path — a recipe, a study's experiment, a hand-built object — yields the one class. The public import location stays `tvbo.specify.datamodel.SimulationExperiment`.
"""

from __future__ import annotations

import os
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import model_validator

from tvbo import configure_jax_backend as _cfg_jax
from tvbo.common.log import ensure_configured
from tvbo.specify.elaboration.connections import network_couplings
from tvbo.specify.elaboration.names import refuse_written_names, reject_unnamed_members
from tvbo.specify.elaboration.trials import drawing_from, realised_per_trial
from tvbo.specify.elaboration.values import stated_seed
from tvbo.specify.methods._runtime import Copyable, Shared, datamodel_module
from tvbo.specify.methods.experiment.dataset import Dataset
from tvbo.specify.methods.experiment.events import Events
from tvbo.specify.methods.experiment.observations import Observations
from tvbo.specify.methods.experiment.opening import Opening
from tvbo.specify.methods.experiment.references import References
from tvbo.specify.records import shared_copy, strip_private_yaml_keys
from tvbo.specify.sources.origin import constructing_as_written, current_source_file, loading_from
from tvbo.specify.units import DEFAULT_TIME_UNIT, time_unit_of

_cfg_jax()

try:
    from lems.base.util import validate_lems
except ImportError:
    validate_lems = None  # PyLEMS is optional (neuroml extra)

if TYPE_CHECKING:
    from tvbo.specify.datamodel import SimulationExperiment


sessionid = 1


RUN_ONLY_SLOTS = ("step_size", "time_unit", "transient_time", "noise", "noise_draw", "state_wise_sigma", "block_size")
"""The slots of an integration a fit takes from the experiment, whose step its observations, its settling window and its delay history are counted in, and so refuses to state otherwise."""

FIT_INTEGRATION_SLOTS = (
    "method",
    "abs_tol",
    "rel_tol",
    "duration",
    "differentiation",
    "coupling_evaluation",
    *RUN_ONLY_SLOTS,
)
"""The slots a fit's own integration takes from the experiment's where it does not state them."""


class SimulationExperimentMethods(References, Dataset, Observations, Events, Opening, Copyable, Shared):
    """The central runnable object in TVBO: a complete brain-network simulation spec.

    Bundles `dynamics`, `network` (with its `coupling`), `integration`, `observations`, and any analysis layers (stimulation, algorithms, explorations, …) into one declarative specification. The same instance can be:

    - **executed** in any registered backend (`run("jax")`, `run("tvb")`, …)
    - **serialized** to YAML, BIDS, openMINDS, or LEMS
    - **rendered** as code for inspection or external use (`render(...)`)
    - **reported** as Markdown or HTML (`report(...)`)

    Construct via direct kwargs, from a `Dynamics` instance, by name from the curated database (`from_db`), or by loading a YAML / BIDS export.

    Examples:
        ```python from tvbo import Dynamics, SimulationExperiment

        exp = SimulationExperiment(dynamics=Dynamics.from_db("Generic2dOscillator")) result = exp.run("jax", duration=5_000)

        # Or fully declarative exp = SimulationExperiment( dynamics={"iri": "tvbo:ReducedWongWangExcInh"}, network={"parcellation": {"atlas": {"iri": "tvbo:DesikanKilliany"}}, "tractogram":   {"iri": "tvbo:dTOR"}, "coupling":     {"long_range": {"iri": "tvbo:Linear"}}}, integration={"method": "Heun", "duration": 10_000, "noise": None}, )
        ```

    See the [Simulation experiments](/2-specify/SimulationExperiments.qmd) page for the full constructor surface and the `running-simulations` skill for backend choices.
    """

    COLLECTION = "experiments"

    @model_validator(mode="wrap")
    @classmethod
    def _mint_id(cls, data, handler):
        """Mint the ``id`` the schema requires for a record stating none, from the process-wide counter, and leave it out of `model_fields_set`: a minted id is not a written slot, so a save omits it and a reload mints afresh, while an id the author wrote stays written."""
        global sessionid

        minted = isinstance(data, dict) and data.get("id") is None
        if minted:
            data = {**data, "id": sessionid}
            sessionid += 1
        record = handler(data)
        if minted:
            record.__pydantic_fields_set__.discard("id")
        return record

    @model_validator(mode="wrap")
    @classmethod
    def _spellings(cls, data, handler):
        """What an experiment's own constructor reads before the dialect: the ``dynamics`` mapping takes the conveniences every load path applies to a model and the curated record its ``iri`` names. The record is then validated within :func:`drawing_from` its ``execution.random_seed``, so a network built from a mapping, on construction or on assignment (where Pydantic hands this validator the record itself), draws its random subset from that seed."""
        if isinstance(data, dict) and isinstance(data.get("dynamics"), dict):
            from tvbo.specify.datamodel.dialect import expand_iri
            from tvbo.specify.sources.yaml_loader import resolve_dynamics_aliases

            dynamics = dict(data["dynamics"])
            resolve_dynamics_aliases(dynamics)
            expand_iri("Dynamics", dynamics)
            data = {**data, "dynamics": dynamics}
        with drawing_from(stated_seed(data)):
            return handler(data)

    def model_post_init(self, context) -> None:
        """Settle an experiment built in Python. One a document loader builds is settled by the loader once the whole document is in hand, so until then the record reads as written."""
        if not constructing_as_written():
            self.settle()

    def settle(self) -> None:
        """Give this experiment what it runs with, from what it declares; idempotent.

        Every addressed name is held to being a name, no observation or exploration takes a name the result already uses (`refuse_written_names`), each value an exploration axis lists as text that spells a number is read as one where the axis's slot is numeric (`tvbo.specify.elaboration.exploration.numbers_from_text`), and an exploration the backend evaluates in one program lists numbers only (`tvbo.specify.elaboration.exploration.refuse_whole_run_values`). ``model`` and ``dynamics.name`` mirror each other, since the schema field is a string and the object carries the model. The network, which the schema gives an experiment that declares none, as it does the integrator, is settled against the recipe's directory, and each of its couplings is filled from the function it names (`Coupling.fill_function`), whether by ``iri`` or by its key.

        What the record leaves implicit is left to `elaborate`, which states it in a new record that every render and run reads: the helper functions a curated observation model ships, a coupling's incoming states and default post-expression, the default network coupling, the integrator's update step from the ontology, and the checks of an optimization's observations, loss and fit controls.
        """
        from tvbo.specify.elaboration.exploration import numbers_from_text, refuse_whole_run_values

        reject_unnamed_members(self)
        refuse_written_names(self)
        numbers_from_text(self)
        refuse_whole_run_values(self)

        if getattr(self, "model", None) and not getattr(self, "dynamics", None):
            self.dynamics = datamodel_module().Dynamics(name=self.model)

        self._propagate_event_names_to_dynamics()

        if getattr(self, "dynamics", None):
            self.model = self.dynamics.name

        self._source_file = current_source_file()
        with drawing_from(stated_seed(self)):
            self.network.settle(source_dir=Path(self._source_file).parent if self._source_file else None)
        for coupling in network_couplings(self.network).values():
            coupling.fill_function()
        self._settled = True

    def settled(self):
        """This experiment, or a copy given what it runs with (`settle`) where it is still the record a study's document states, as those in `SimulationStudy.experiments` are."""
        if getattr(self, "_settled", False):
            return self
        experiment = shared_copy(self)
        with loading_from(getattr(self, "_source_file", None)):
            experiment.settle()
        return experiment

    @classmethod
    def from_pyrates(cls, filepath: str) -> SimulationExperiment:
        """Load a SimulationExperiment from a PyRates YAML template file.

        Parses all OperatorTemplates in the file and creates a keyed dict of Dynamics objects.

        Parameters
        ----------
        filepath : str
            Path to PyRates YAML file.

        Returns:
        -------
        SimulationExperiment
            New instance with primary dynamics and network.dynamics for multi-operator files.

        Example:
        -------
        >>> exp = SimulationExperiment.from_pyrates("synaptic_plasticity.yaml")
        >>> print(exp.dynamics.name)  # 'tsodyks'
        >>> print(list(exp.network.dynamics.keys()))  # ['tsodyks', 'depression', 'facilitation']
        """
        from tvbo.generate.backends.pyrates.reader import read_operators

        dynamics_dicts = read_operators(filepath)

        # Convert dicts to datamodel_module().Dynamics instances using lightweight construction
        dynamics = {}
        for name, dyn_dict in dynamics_dicts.items():
            dyn = datamodel_module().Dynamics(**dyn_dict)
            dynamics[name] = dyn

        # Use the first dynamics as the primary model
        primary_dyn = None
        if dynamics:
            first_key = next(iter(dynamics))
            primary_dyn = dynamics[first_key]

        # Store all dynamics in network.dynamics for heterogeneous support
        network_kwargs = {}
        if len(dynamics) > 1:
            network_kwargs["dynamics"] = dynamics

        return cls(
            dynamics=primary_dyn,
            network=datamodel_module().Network(**network_kwargs) if network_kwargs else None,
        )

    @classmethod
    def from_pydantic(cls, pyd_obj: Any) -> SimulationExperiment:
        """Create a SimulationExperiment from a Pydantic model instance.

        Args:
            pyd_obj: A Pydantic BaseModel instance (e.g., from tvbo.specify.datamodel)

        Returns:
            SimulationExperiment instance
        """
        return cls.from_datamodel(pyd_obj)

    @classmethod
    def from_tvb_simulator(cls, tvb_simulator):
        """Build a `SimulationExperiment` from a configured TVB `Simulator`.

        Delegates to the [TVB adapter](../../../generate/backends/tvb/adapter.qmd) to capture the simulator's model, connectivity, coupling, integrator, and monitors, then constructs an equivalent experiment from that datamodel.

        Args:
            tvb_simulator: A configured `tvb.simulator.simulator.Simulator`.

        Returns:
            A new `SimulationExperiment` mirroring the TVB simulator.
        """
        from tvbo.generate.backends.tvb.simulator import from_tvb_simulator as _from_tvb_simulator

        return cls.from_datamodel(_from_tvb_simulator(tvb_simulator))

    @classmethod
    def from_file(cls, filepath: str):
        """Load a `SimulationExperiment` from a YAML file on disk.

        The resolved source path is recorded on the instance as `_source_file`, so later serialization can reference its origin. The recipe's `code/` subdirectory goes on the import path first, so a custom builder or callable resolves by bare module name without a `PYTHONPATH` prefix — it has to happen before loading, because construction resolves the network builder eagerly.

        Args:
            filepath: Path to a YAML file defining the experiment.

        Returns:
            A new `SimulationExperiment` populated from the file.
        """
        from tvbo.specify.sources.code_source import register_recipe_code_paths
        from tvbo.specify.sources.origin import loading_from

        with loading_from(filepath) as source_file:
            register_recipe_code_paths(source_file)
            exp = cls._from_document(filepath)
            exp._source_file = source_file
        return exp

    @classmethod
    def from_string(cls, yaml_string: str) -> SimulationExperiment:
        """Create a SimulationExperiment from a YAML string.

        This is useful for defining experiments inline in notebooks or scripts using human-readable YAML syntax.

        Parameters
        ----------
        yaml_string : str
            YAML-formatted string defining the experiment.

        Returns:
        -------
        SimulationExperiment
            New instance populated from the YAML definition.

        Example:
        -------
        >>> exp = SimulationExperiment.from_string('''
        ... id: 1
        ... label: My Experiment
        ... dynamics:
        ...   name: JansenRit
        ...   parameters:
        ...     A: {value: 3.25}
        ... ''')
        """
        return cls._from_document(yaml_string)

    @classmethod
    def from_dict(cls, data: dict) -> SimulationExperiment:
        """Create a SimulationExperiment from a mapping already in hand, such as a raw experiment a study kept from its own parse.

        Normalised as a loaded document is, on a copy, so the caller's mapping is left untouched however construction merges registry entries into what it is handed; nothing is dumped and reparsed, so every mapping keeps its declared order.

        Args:
            data: The experiment as a mapping, in any spelling a YAML recipe may use.

        Returns:
            A new `SimulationExperiment` populated from the mapping.
        """
        return cls._from_document(data)

    @classmethod
    def from_bids(
        cls, dataset: str | Path, simulation: str, subject: str | None = None, session: str | None = None
    ) -> SimulationExperiment:
        """Load the experiment `sim-<simulation>` from a BIDS dataset in the layout of the revised BEP034, as its description states it for *subject* and *session* (`tvbo.specify.sources.bids.read_description`).

        Args:
            dataset: The root of the dataset.
            simulation: The label of the `sim-` entity.
            subject: The label of the `sub-` entity whose values are laid over the description, if any.
            session: The label of the `ses-` entity of that subject whose values are laid over it, if any.

        Returns:
            A new `SimulationExperiment`, each file its description names by BIDS URI read from the dataset, and the modules its callables name importable from the dataset's `code/` where it has one (`tvbo.specify.sources.code_source.register_recipe_code_paths`).

        Raises:
            FileNotFoundError: The dataset has no such subject or session.
            ValueError: A session is named without its subject.
        """
        from tvbo.specify.sources.bids import read_description
        from tvbo.specify.sources.code_source import register_recipe_code_paths

        description = read_description(dataset, simulation, subject, session)
        register_recipe_code_paths(Path(dataset) / "dataset_description.json")
        return cls.from_dict(description)

    @classmethod
    def _from_document(cls, source) -> SimulationExperiment:
        """The one construction path `from_file`, `from_string` and `from_dict` share.

        *source* is parsed at most once and normalised by `yaml_loader.load_as_dict`, which works on a copy; its private keys (`_source_file`, …) are dropped, since they are no schema slots, so a round-tripped `to_yaml()` reloads cleanly. The mapping then goes straight to the constructor, so every mapping keeps the order its author declared it in.
        """
        from tvbo.specify.sources import yaml_loader

        data = yaml_loader.load_as_dict(source) or {}
        if isinstance(data, dict):
            data = {k: v for k, v in data.items() if not str(k).startswith("_")}
        experiment = yaml_loader.construct(data, cls)
        experiment.settle()
        return experiment

    @property
    def coupling(self):
        """The network's default coupling — the first it declares. Read-only.

        A coupling acts over a connectivity, so ``network.coupling`` is where one is declared and an experiment has none of its own; this is a read of the network's, not a second place to put one.

        *Default* is what a backend that expresses a single coupling asks for — JAX, LEMS, RateML and the pure-Python network each render one. A network declaring several is written for a backend that routes per coupling, and reading it through here silently answers with one of them; those backends read ``network.coupling`` directly and should be the ones to say a network they cannot express is one they cannot express.
        """
        return next(iter(network_couplings(self.network).values()), None)

    def couplings_by_input(self) -> dict:
        """Each coupling input of the model a coupling of the network feeds, mapped to that coupling, as `tvbo.specify.elaboration.coupling.wiring` wires them for every backend."""
        from tvbo.specify.elaboration.coupling import wiring

        couplings = network_couplings(self.network)
        return {name: couplings[feed.coupling] for name, feed in wiring(self.dynamics, couplings).items()}

    def symbolic(self, integrate=False, indexed=False, delays=False, evaluate=True):
        """Symbolic representation of the full experiment equations.

        Without flags the dynamics stand apart, each coupling term a free symbol and each coupling under ``'coupling'``, keyed by the input it feeds. *integrate* substitutes each coupling for its input in the dynamics. *indexed* writes the model at a receiving node ``i``: its state and derived variables in the coupling's own form of a state at that node, and each parameter that takes a value per node, by its declared layout or a node of the network setting it, as ``p[i]``, with every derived parameter that reads one. *delays* reads every state at its time, the incoming ones delayed, ``theta_j(t - tau[i, j])`` and ``theta_i(t)`` (:meth:`Coupling._edge_indexing`); it implies *indexed*. All three together are a network's equation as a paper prints it. Without *evaluate* the dynamics are the model's equations as written (:meth:`Dynamics.get_equations`), their terms in the recipe's order and every variable a plain symbol, where by default they are its analysis view (:attr:`Dynamics.symbolic`), each state a function of time.

        Every symbol substituted away, a state ``y0(t)``, a parameter, a coupling term, is taken from the model's own table rather than rebuilt. The table's symbols carry assumptions, `Function("y0") != Function("y0", real=True)`, and `subs` across that mismatch replaces nothing at all instead of raising.

        Parameters
        ----------
        integrate : bool
            Substitute coupling expressions into state equations.
        indexed : bool
            Write the model at a receiving node ``i``.
        delays : bool
            Read every state at its time, the incoming ones delayed. Implies ``indexed=True``.
        evaluate : bool
            Start from the analysis view rather than from the equations as written.

        Returns:
        -------
        dict
            Keys: ``'state'``, ``'coupling'``, ``'functions'``, ``'derived_parameters'``, ``'derived'``, ``'parameters'``.
        """
        import sympy as sp
        from sympy import IndexedBase

        from tvbo.specify.elaboration.coupling import wiring
        from tvbo.specify.equations.symbols import symbol_in

        if delays:
            indexed = True

        dyn_sym = self.dynamics.symbolic if evaluate else self._written_dynamics()

        couplings = network_couplings(self.network)
        coupling_exprs = {
            name: couplings[feed.coupling].symbolic(delays=delays, model=self.dynamics, row=feed.index)
            for name, feed in wiring(self.dynamics, couplings).items()
        }

        # If no coupling to resolve, return dynamics as-is
        if not coupling_exprs:
            dyn_sym["coupling"] = {}
            return dyn_sym

        subs_index = {}
        subs_coupling = {}

        scope = self.dynamics.get_symbolic_elements(time_dependent=evaluate)
        if indexed:
            from tvbo.specify.methods.coupling import CouplingMethods

            i, _, _, _, local = CouplingMethods._edge_indexing(delays)
            indexable = list(self.dynamics.state_variables) + list(self.dynamics.derived_variables)
            subs_index = {scope[str(name)]: local(str(name)) for name in indexable if str(name) in scope}
            per_node = self._node_varying(dyn_sym["derived_parameters"])
            subs_index |= {scope[name]: IndexedBase(name)[i] for name in per_node if name in scope}

        # datamodel_module().Coupling substitution: Symbol(ct_name) → Sum(...)
        if integrate:
            for ct_name, expr in coupling_exprs.items():
                subs_coupling[symbol_in(scope, ct_name)] = expr

        # Apply substitutions to all equation lists
        with sp.evaluate(False):

            def _apply_subs(eq):
                """Apply node indexing + coupling substitution to an Eq."""
                lhs = eq.lhs.subs(subs_index)
                rhs = eq.rhs.subs(subs_index).subs(subs_coupling)
                return sp.Eq(lhs, rhs)

            state_eqs = [_apply_subs(eq) for eq in dyn_sym["state"]]
            dv_eqs = [_apply_subs(eq) for eq in dyn_sym["derived"]]
            dp_eqs = [_apply_subs(eq) for eq in dyn_sym["derived_parameters"]]
            func_eqs = list(dyn_sym["functions"])  # no state vars here

        return {
            "state": state_eqs,
            "coupling": coupling_exprs,
            "functions": func_eqs,
            "derived_parameters": dp_eqs,
            "derived": dv_eqs,
            "parameters": dyn_sym["parameters"],
        }

    def _written_dynamics(self) -> dict:
        """The model's equations as written (:meth:`Dynamics.get_equations` without evaluation), under the keys of its analysis view (:attr:`Dynamics.symbolic`)."""
        form = self.dynamics.get_equations(format="dict", evaluate=False)
        return {
            "state": form["state-equations"],
            "functions": form["functions"],
            "derived_parameters": form["derived-parameters"],
            "derived": form["derived-variables"],
            "parameters": self.dynamics.keyed_parameters,
        }

    def __str__(self):
        """The label, else ``SimulationExperiment<id>``."""
        return str(self.label) if self.label else f"SimulationExperiment{self.id}"

    def __repr__(self):
        return self.__str__()

    def to_yaml(self, filepath: str | None = None) -> str:
        """This experiment as YAML, written to *filepath* where one is given, whose path is then returned. The files its network names are named from there."""
        from tvbo.specify.records import to_yaml as _to_yaml

        network = getattr(self, "network", None)
        folder = Path(filepath).parent if filepath else None
        with network._naming_files_from(folder) if isinstance(network, datamodel_module().Network) else nullcontext():
            text = strip_private_yaml_keys(_to_yaml(self, None))
        if filepath:
            Path(filepath).write_text(text, encoding="utf-8")
            return filepath
        return text

    def fit_integration(self, fit):
        """The integration of *fit*'s own solves: the slots its ``integration`` states, and this experiment's for the others. None where it states no integration, so it runs the experiment's. A slot written as null is not stated, and values are compared as a backend reads them, a method by its canonical name and a clock as the unit it resolves to.

        A record an earlier tvbo saved spells out every slot, a default nobody stated among them. Where the experiment differs, a slot of `RUN_ONLY_SLOTS` held at the schema's default is taken from the experiment, and in a record that holds one, any other slot at its default takes effect; each is named in a warning. A clock is no such sign, since a recipe states its unit whether or not it is the default.

        Raises:
            NotImplementedError: it states a slot of `RUN_ONLY_SLOTS` at a value of its own, which a fit does not read.
        """
        from tvbo.specify.elaboration.integration import canonical_integration_method, declared_integration

        own = fit.integration
        if not own:
            return None

        def resolved(integration, clock) -> dict:
            values = {slot: declared_integration(integration, slot) for slot in FIT_INTEGRATION_SLOTS}
            values |= {slot: value.model_dump() for slot, value in values.items() if hasattr(value, "model_dump")}
            return values | {
                "method": canonical_integration_method(values["method"]),
                "time_unit": time_unit_of(integration, default=clock),
            }

        mine, run = resolved(own, self.clock()), resolved(self.integration, self.clock())
        default = resolved(datamodel_module().Integrator(), DEFAULT_TIME_UNIT)
        stated = {slot for slot in FIT_INTEGRATION_SLOTS if slot in own.model_fields_set and getattr(own, slot) is not None}
        defaults = {slot for slot in stated if mine[slot] == default[slot]}
        differing = [
            slot for slot in FIT_INTEGRATION_SLOTS if mine[slot] != run[slot] and (slot in stated or slot == "time_unit")
        ]
        run_only = [slot for slot in differing if slot in RUN_ONLY_SLOTS]
        unread = [slot for slot in run_only if mine[slot] != default[slot]]
        if unread:
            raise NotImplementedError(
                f"optimization {fit.name!r} states its own {', '.join(unread)}, which a fit takes from the experiment's integration. State it there, or leave it out of the fit."
            )
        if run_only:
            warnings.warn(
                f"optimization {fit.name!r} takes {', '.join(run_only)} from the experiment's integration, and not the schema's default its record holds.",
                stacklevel=2,
            )
        kept = [slot for slot in differing if slot in defaults and slot not in RUN_ONLY_SLOTS]
        if kept and defaults & set(RUN_ONLY_SLOTS) - {"time_unit"}:
            warnings.warn(
                f"optimization {fit.name!r} integrates by the schema's default for {', '.join(kept)}, which its record holds, and not by the experiment's. An earlier tvbo wrote every default into a saved fit: leave out what the fit does not state.",
                stacklevel=2,
            )
        return own.model_copy(
            update={
                slot: declared_integration(self.integration, slot)
                for slot in FIT_INTEGRATION_SLOTS
                if slot not in stated or slot in run_only
            }
            | {"time_unit": run["time_unit"]}
        )

    def elaborate(self):
        """This experiment with what it leaves implicit stated, as a new record; this one is left as it was (`tvbo.specify.elaboration.elaborate`)."""
        from tvbo.specify.elaboration.elaborate import elaborate

        return elaborate(self.settled())

    def execute(self, format="tvb", rendered_code=None, **kwargs):
        """Render and build the executable object for a backend without running it.

        Builds from the elaborated experiment (`elaborate`), whose couplings, events and delay flags are resolved: renders the backend code and executes it to produce a ready-to-run artefact. The return type depends on `format`:

        - `"tvb"`: a configured `tvb` `Simulator`.
        - `"tvboptim"` / `"tvb-optim"`: a `Bunch` namespace of the generated functions.
        - `"autodiff"` / `"jax"`: the JAX `kernel` callable (JIT-compiled unless `jit=False`).
        - `"pde"` / `"pde-fem"` / `"pde-python"`: the generated namespace.

        What it returns computes at the 64-bit setting JAX has in force where it is called, which the tvboptim script sets to the declared `execution.precision` when it is executed.

        Args:
            format: Backend identifier selecting what to build.
            rendered_code: Optional pre-rendered backend script to execute instead of calling `render(format)`. When given, no code is generated: the string is executed as-is, so a kit frozen once (via `render(format)`) runs on a stock tvbo runtime with no codegen step. Must match `format`. When `None` (default) the behaviour is unchanged — the code is rendered on the fly.
            **kwargs: Forwarded to the TVB simulator factory; ``jit`` for JAX.

        Returns:
            The backend-specific executable object described above.

        Raises:
            ValueError: If `format` is not one of the supported backends.
        """
        from tvbo.run.experiment import executable
        from tvbo.specify.datamodel import Backend

        return executable(self.elaborate(), Backend.of(format).key, rendered_code, **kwargs)

    def run(self, format=None, initial_conditions=None, results_root=None, rendered_code=None, **kwargs):
        """Configure, build, and run the experiment on a backend.

        Dispatches on the backend `format` names, by the key or an alias its tool record declares (`tvbo.specify.datamodel.Backend`), executes the simulation, and wraps the output in an [`ExperimentResult`](../../../run/results/experiment.qmd).

        Args:
            format: Backend identifier selecting how to run the experiment. When omitted, it is resolved from the experiment's declared ``execution.backend`` (e.g. a spiking model that sets ``brian2``), falling back to ``tvboptim``.
            initial_conditions: Optional history to seed the simulation (used by the JAX backend); defaults to conditions collected from the experiment.
            results_root: Directory under which sibling experiments' saved results are searched when this experiment's `initial_state.method == from_experiment` (`tvbo.run.inputs.source_endpoint`). Defaults to the results directory of the study the experiment was loaded from; without either, such a source is refused.
            rendered_code: Optional pre-rendered backend script executed instead of generating code at run time (forwarded to `execute`). All orchestration around it — subject/dataset resolution, seeds, network observations, saving — is unchanged, so a frozen script and the from-spec render produce byte-identical results. `None` (default) keeps the render-at-runtime behaviour.
            **kwargs: Backend-specific run options. `enable_x64`, where given, decides whether the run computes in 64 bits in place of `execution.precision`. A `duration` value is applied to the integration settings before running, `active_subject` and `active_session` name the subject the run is of and the session of that subject (`_activate_subject`), and other keys (e.g. `benchmark`, `mode`) are passed through to the backend runner.

        The run computes at the declared `execution.precision` whatever 64-bit setting JAX has where it is called, a caller's `enable_x64` context included, and leaves JAX's process-wide setting and the calling thread's own as it found them (`tvbo.common.precision.computing_at`), so what the process computes after a float32 run is not computed in float32.

        Returns:
            An `ExperimentResult` holding the integrated time series and any observations, with `source` set to the elaborated experiment the run read (`elaborate`).

        Raises:
            StudyRunError: The experiment declares a package this environment lacks or holds at a version it excludes; a run inside one that checked its own packages already, a study's or a sweep's, asks for none (:func:`tvbo.run.requirements.declared_checked`).

        Everything the backend needs but the spec does not carry inline is resolved just before the call: network-sourced observations such as an empirical FC target, this subject's dataset-sourced targets reconciled to the model's node labels, parameters sourced from another experiment's operating point (injected as `seed_params`), exploration-builder arguments sourced from another experiment (injected as `builder_data`), and, against *results_root*, the network's ``used:`` references and the arguments bound to another run's or an analysis's output, which the rendered code carries as literals (`references_bound`). Each is set only when present, so an experiment declaring none is unaffected.

        """
        from tvbo.common.precision import computing_at
        from tvbo.generate.backends.base import require_observations
        from tvbo.run import experiment
        from tvbo.run.requirements import declared_checked

        ensure_configured()  # the switch the CLI uses, so a run logs alike from Python and from the command line
        settled = self.settled()
        if settled is not self:
            return settled.run(format, initial_conditions, results_root, rendered_code, **kwargs)
        if "duration" in kwargs:
            self.integration.duration = kwargs.pop("duration")
        backend = self._backend(format)
        x64 = kwargs.pop("enable_x64", None)
        self._activate_subject(kwargs)
        with (
            declared_checked(self),
            computing_at(self.declares_x64() if x64 is None else bool(x64)),
            self.references_bound(results_root, arguments=rendered_code is None),
        ):
            if self._active_subject is None and self.dataset_on_device():
                self._refuse_per_subject_reads_on_device(results_root)
            result = experiment.run(self, backend, rendered_code, results_root, initial_conditions, **kwargs)
            require_observations(self, result, backend)
        self.restate_references(result.source)
        return result

    def _backend(self, format=None) -> str:
        """The backend a run uses (`tvbo.specify.elaboration.features.effective_backend`), an alias under its key."""
        from tvbo.specify.datamodel import Backend
        from tvbo.specify.elaboration.features import effective_backend

        return Backend.of(effective_backend(self, format)).key

    def declares_x64(self) -> bool:
        """Whether a run computes in 64 bits: its ``execution.precision`` is ``float64`` or unset, the schema's default."""
        return str(getattr(self.execution, "precision", None) or "float64") == "float64"

    def _activate_subject(self, kwargs: dict) -> None:
        """Take the subject a run is of and the session of that subject out of its *kwargs*, so that every reference the run reads follows them and no backend runner receives either.

        The subject is ``active_subject``, which the per-subject fan-out sets, else the dataset's own. The session is ``active_session`` as a result's file name spells it (:func:`tvbo.specify.sources.containers.session_label`), so the name a run writes is the one a later run of the same session looks for.

        Raises:
            ValueError: A session is given and no subject.
        """
        from tvbo.specify.sources.containers import session_label

        active_subject = kwargs.pop("active_subject", None)
        if active_subject is None:
            active_subject = getattr(getattr(self, "dataset", None), "active_subject", None)
        self._active_subject = str(active_subject) if active_subject is not None else None
        self._active_session = session_label(kwargs.pop("active_session", None))
        if self._active_session is not None and self._active_subject is None:
            raise ValueError(
                f"experiment {self.id} is run with the session {self._active_session!r} and no subject; a session is one of a subject's, so name the subject too (`tvbo run --subject <id> --session <label>`)."
            )

    def plot(self, layout=None, panels=None, run_kwargs=None, auto=True, **kwargs):
        """Plot experiment outputs directly or compose multi-panel layouts.

        By default (``auto=True``), this runs the experiment once, infers task-aware panels, and renders a flexible subplot_mosaic layout.
        """
        from tvbo.report.plot.experiment_layout import plot_experiment_layout

        fig = kwargs.pop("fig", None)
        axes = kwargs.pop("axes", None)
        if auto or layout is not None or panels is not None or fig is not None or axes is not None:
            return plot_experiment_layout(
                self,
                layout=layout,
                panels=panels,
                figsize=kwargs.pop("figsize", None),
                subplot_kwargs=kwargs.pop("subplot_kwargs", None),
                run_kwargs=run_kwargs,
                fig=fig,
                axes=axes,
            )

        result = self.run(**(run_kwargs or {}))
        return result.plot(**kwargs)

    def get_experiment_file_prefix(self):
        """Build a BIDS-style filename prefix for this experiment.

        Returns:
            A string of the form `ses-<id>_desc-<label>`, where the description is the dynamics label, else its name, else `"simulation"`, each value reduced to its alphanumeric characters as a BIDS entity value must be (`tvbo.specify.sources.bids.entity_value`).
        """
        from tvbo.specify.sources.bids import entity_value

        desc = self.dynamics.label or self.dynamics.name or "simulation"
        return f"ses-{entity_value(self.id)}_desc-{entity_value(desc)}"

    def freeze_yaml(self, out_dir, network_stem="network", subject_details=False):
        """Render a self-contained spec YAML with the connectome frozen alongside.

        When the experiment has a resolved multi-node network, its matrices are written as an HDF5 companion (``<network_stem>.h5`` + ``.yaml`` sidecar) in *out_dir* and the returned YAML references them via ``network.data_file`` (inline coupling / transforms / parameters preserved). This makes the spec reproducible on reload without the original data sources — the same mechanism the workflow emitter uses. Without such a network the plain metadata YAML already round-trips and is returned unchanged.

        The spec names the subjects of the experiment's dataset and states no sex, age, diagnosis or other detail of a person (`tvbo.specify.sources.cohort.publishable`), since results are shared without their study, unless *subject_details* asks for them.

        On a network realised per trial (``realisation: trial``) the companion holds trial 0's realisation, the network that trial integrates, and its sidecar records it as ``realised_trial``: trial 0 of the experiment's largest ``n_trials`` ensemble. Trial 0 is the same network in every ensemble, since a trial's seeds depend on the declared ones and the trial alone.
        """
        from pathlib import Path as _Path

        import numpy as _np

        from tvbo.specify.sources.cohort import publishable_experiment

        net = getattr(self, "network", None)
        stated = self if subject_details else publishable_experiment(self)

        def _wider_than_one_node() -> bool:
            """Whether the weight matrix spans more than one node — read only when the declared node count has not already answered, so a lazy companion stays unread."""
            weight = net.matrix("weight")
            return weight is not None and int(_np.prod(weight.shape)) > 1

        has_matrices = net is not None and ((getattr(net, "number_of_nodes", None) or 0) > 1 or _wider_than_one_node())
        if not has_matrices:
            return stated.to_yaml()

        out_dir = _Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.bake_real_node_labels()
        sidecar = out_dir / f"{network_stem}.yaml"
        if realised_per_trial(net):
            net.realised_trial = datamodel_module().TrialRealisation(trial=0, n_trials=self._largest_n_trials())
        try:
            net.save(sidecar, binary_format="h5")
        finally:
            net.realised_trial = None  # the sidecar records which draw it holds; the recipe does not
        # The network sidecar goes through a different serializer; strip the same private runtime keys so the frozen connectome round-trips on reload.
        sidecar.write_text(strip_private_yaml_keys(sidecar.read_text()), encoding="utf-8")

        return stated.model_copy(update={"network": net.as_data_file_reference(f"{network_stem}.h5")}).to_yaml()

    def get_result_stem(self):
        """BIDS result basename (no extension), generated with pybids ``build_path``.

        Returns e.g. ``exp-<id>_model-<name>_result`` — the shared stem for this experiment's ``<stem>.h5`` data file and ``<stem>.yaml`` provenance sidecar, identical whether written by a local run or the HPC gather pass. The naming is driven by ``tvbo.specify.sources.bids.RESULT_PATTERNS`` (a pybids rule string), so it stays BIDS-compliant and customizable in one place.
        """
        from tvbo.specify.sources.bids import build_result_path

        path = build_result_path(self, extension=".h5")
        return os.path.splitext(path)[0] if path else "result"

    def get_network_stem(self):
        """BIDS basename for the frozen connectome companion beside a result.

        The result's own stem with ``_network`` in place of ``_result``: one suffix, which is all BIDS allows.
        """
        return f"{self.get_result_stem().rsplit('_', 1)[0]}_network"

    def save(
        self,
        path: str | Path,
        format: str | None = None,
        metadata_only: bool = True,
        **kwargs,
    ) -> str:
        """Render via :meth:`render` and persist to disk.

        Parameters
        ----------
        path : str or Path
            Output file path **or** directory.  When a directory is given the filename is derived from :meth:`get_experiment_file_prefix` and the correct extension for *format* (BIDS-style).
        format : str, optional
            Export format key (e.g. ``'yaml'``, ``'tvb'``, ``'neuroml'``). When omitted, inferred from *path* suffix; a file suffix no format claims is refused rather than written as YAML.
        metadata_only : bool
            When ``True`` (default) only the textual/metadata artefact is written.  When ``False`` and the experiment has a network, the network arrays are also saved as an HDF5 sidecar file next to *path*.
        """
        from tvbo.generate import formats as _export

        path = Path(path)

        if format is None:
            suffix = path.suffix.lower()
            # The format a suffix several formats claim, or none does, stands for; the registry names every other.
            preferred = {"": "yaml", ".yaml": "yaml", ".yml": "yaml", ".py": "tvb", ".jl": "julia"}
            format = preferred.get(suffix) or ("yaml" if path.is_dir() else _export.resolve_by_extension(suffix).key)

        fmt = _export.resolve(format)

        # If path is a directory, auto-generate BIDS-style filename
        if path.is_dir() or not path.suffix:
            path.mkdir(parents=True, exist_ok=True)
            path = path / f"{self.get_experiment_file_prefix()}{fmt.extension}"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)

        _export.write(self, fmt.key, path, **kwargs)  # through render(), so the file carries the formatting render() returns

        if not metadata_only and self.network is not None:
            self.network.save(path.with_stem(path.stem + "_network").with_suffix(".yaml"), binary_format="h5")

        return str(path)

    def to_openminds(
        self, filepath: str | Path | None = None, results: str | Path | None = None, subject_details: bool = False
    ) -> dict:
        """The openMINDS v5.0 graph of this experiment's recorded runs, as JSON-LD, also written to *filepath* when given.

        Each run `tvbo run` recorded beside its result is a ``Simulation`` with its environment, the file it ran and the container and frozen spec it wrote (`tvbo.share.openminds.to_openminds`); loaded from such a frozen spec, the experiment's graph is that run's. *results* is the directory the runs wrote into when they were redirected (``tvbo run -o``). Paths are relative to where the graph is written, so it reads back from there. The sex, age and diagnosis of subjects are left out unless *subject_details* asks for them. Needs the ``openminds`` extra.

        Raises:
            ValueError: The experiment was not loaded from a file or has no recorded run, or the graph does not validate against openMINDS.
        """
        from tvbo.share.openminds import to_openminds

        return to_openminds(self, filepath, results, subject_details)

    @classmethod
    def from_openminds(
        cls, source: str | Path | dict, root: str | Path | None = None, run: str | None = None
    ) -> SimulationExperiment:
        """The experiment an openMINDS graph's simulations ran, as the document they read declares it (`tvbo.share.openminds.experiment_from_openminds`).

        Args:
            source: The graph, as a file path or as JSON-LD.
            root: The directory the graph's paths are relative to; by default the directory of the graph file.
            run: A simulation's lookup label, needed when the graph holds simulations of several experiments.
        """
        from tvbo.share.openminds import experiment_from_openminds

        return experiment_from_openminds(source, root=root, run=run)
