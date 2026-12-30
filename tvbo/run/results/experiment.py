"""The result of one experiment on any tool: its trajectory, observations, sweeps, fits and continuations, saved to one labelled container."""

import copy
import json
import os
from pathlib import Path

import jax
import xarray as xr

from tvbo.run.results.container import ResultContainer
from tvbo.run.results.exploration import ExplorationResult
from tvbo.run.results.grid import is_partial_shard
from tvbo.run.results.io import write_container, write_dataset_description
from tvbo.run.results.optimization import OptimizationResult
from tvbo.run.results.simulation import SimulationResult
from tvbo.run.results.timeseries import trajectory
from tvbo.run.results.tuning import AlgorithmResult
from tvbo.specify.elaboration.outputs import RESULT_SECTIONS
from tvbo.specify.pytree import Bunch
from tvbo.specify.units.declared import experiment_units


class ExperimentResult:
    """Result from a complete experiment run.

    Mirrors the SimulationExperiment schema structure: integration, algorithms, optimizations, explorations, continuations. A run's result is built by `tvbo.run.results.build.experiment_result`, and anything else the run reported is an attribute under its name.

    Attributes:
    ----------
    integration : SimulationResult or None
        Primary simulation output with its observations and transient.
    algorithms : dict
        Algorithm results keyed by name.
    optimizations : dict
        Optimization results keyed by name.
    explorations : dict
        Exploration results keyed by name.
    continuations : dict
        Bifurcation/continuation results keyed by name.
    data_sources : dict
        External/empirical data (not from simulations).
    name : str or None
        Experiment name.
    source : SimulationExperiment or None
        Back-reference to input specification.
    """

    _output_sections = frozenset(RESULT_SECTIONS.values())

    def __init__(
        self,
        integration=None,
        explorations=None,
        algorithms=None,
        optimizations=None,
        continuations=None,
        inferences=None,
        data_sources=None,
        name=None,
        source=None,
        **kwargs,
    ):
        self._extras = kwargs
        self.integration = integration
        self.explorations = explorations or {}
        self.algorithms = algorithms or {}
        self.optimizations = optimizations or {}
        self.continuations = continuations or {}
        self.inferences = inferences or {}
        self.data_sources = data_sources or {}
        self.name = name
        self.source = source
        if integration is not None:
            integration._source = self

    # Singular-to-plural aliases for back-compat with docs/notebooks that access result.exploration.X / result.optimization.X / etc.
    _singular_aliases = {singular: plural for singular, plural in RESULT_SECTIONS.items() if singular != plural}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        # Check extras first
        if name in self._extras:
            return self._extras[name]
        # Singular -> plural alias (e.g. result.exploration -> result.explorations)
        plural = self._singular_aliases.get(name)
        if plural is not None:
            val = self.__dict__.get(plural)
            if val is not None:
                return val
        # Delegate to integration for backward compat (result.data, result.time, etc.)
        integration = self.__dict__.get("integration")
        if integration is not None and hasattr(integration, name):
            return getattr(integration, name)
        # Delegate to single continuation (bifurcation results)
        continuations = self.__dict__.get("continuations", {})
        if continuations and len(continuations) == 1:
            cont = next(iter(continuations.values()))
            if hasattr(cont, name):
                return getattr(cont, name)
        raise AttributeError(f"'ExperimentResult' has no attribute '{name}'")

    def __contains__(self, key):
        if key in self._output_sections:
            val = getattr(self, key, None)
            return val is not None and val != {}
        return key in self._extras

    def _cohort_subject_states(self):
        """Unstack an on-device cohort into per-subject tuned states, or None.

        The on-device cohort driver (``dataset.batch_mode == on_device``) returns ONE batched tuned state per algorithm — a leading subject axis over the whole cohort — instead of a per-subject :class:`AlgorithmResult`, plus the cohort's ``subject_ids``. Every array leaf carries the subject axis at position 0, so slicing it apart yields one per-subject state, saved exactly like the per-subject fan-out (one result per subject). Returns ``(subject_ids, [{algo_name: per_subject_AlgorithmResult}, ...])``, or ``None`` for an ordinary run so the normal single-result save path runs.
        """
        algos = self.algorithms or {}
        batched = [(n, a) for n, a in algos.items() if getattr(a, "cohort_state", None) is not None]
        if not batched:
            return None
        subject_ids = list(getattr(batched[0][1], "subject_ids", None) or [])
        if not subject_ids:
            raise ValueError(
                "On-device cohort result carries a batched cohort_state but no subject_ids "
                "to split it by. Every leaf is a (n_subjects, ...) batch, so without the "
                "cohort's subject ids it cannot be written as per-subject results."
            )
        per_subject = []
        for i in range(len(subject_ids)):
            algos_i = {}
            for name, algo in batched:
                state_i = jax.tree_util.tree_map(
                    lambda x, _i=i: x[_i] if hasattr(x, "ndim") else x,
                    algo.cohort_state,
                )
                algos_i[name] = AlgorithmResult(name=name, state=state_i)
            per_subject.append(algos_i)
        return subject_ids, per_subject

    def _save_per_subject(self, out_dir, cohort, **options):
        """Persist an on-device cohort as one ``sub-<id>_..._result`` per subject.

        Mirrors the per-subject fan-out: each subject file carries only that subject's tuned parameters (``estimate__<param>``) — on-device tuning produces per-subject parameters, not a per-subject trajectory, so the shared base run's observations/integration are not duplicated per subject.
        """
        subject_ids, per_subject = cohort
        src = self.source
        if src is None:
            raise ValueError(
                "Cannot save an on-device cohort without a source experiment: the "
                "per-subject result stem (sub-<id>_...) comes from the source's "
                "_active_subject, so every subject would overwrite the same file."
            )
        _saved_active = getattr(src, "_active_subject", None)
        written = []
        try:
            for sid, algos_i in zip(subject_ids, per_subject, strict=True):
                src._active_subject = str(sid)  # drives the sub-<id>_ result stem
                view = copy.copy(self)
                view.algorithms = algos_i
                view.integration = None
                view.observations = Bunch()
                view.explorations = {}
                view.optimizations = {}
                view.continuations = {}
                written += ExperimentResult.save(view, out_dir, **options)
        finally:
            src._active_subject = _saved_active
        return written

    share: tuple[int, int, int] | None = None
    """The share of its sweep a run took under ``--shard i/N`` and the number of cells of the whole sweep, ``(i, N, cells)``, by which a gather places its cells; None for any other run."""

    @property
    def is_shard(self) -> bool:
        """Whether this is one part of a sweep, which a gather joins with the others."""
        return any(is_partial_shard(exploration) for exploration in (self.explorations or {}).values())

    def save(self, out_dir, compress: bool = True, record_only: bool = True, subject_details: bool = False) -> list[str]:
        """Write the run as one container and the record to run it again, and return the paths written.

        ``<stem>.h5`` is a single labelled dataset of every output (:class:`~tvbo.run.results.container.ResultContainer`): a sweep that ran whole is laid out on its grid, a part of one keeps the flat ``point`` axis a gather joins it by. ``<stem>.yaml`` is the frozen experiment, with its network beside it, so the result loads without its original data sources. ``<stem>`` is the experiment's BIDS name (`SimulationExperiment.get_result_stem`). A local run and the gather of a cluster run write the same files, and a part of a sweep writes its container alone.

        A cohort run on one device is written as one result per subject, as a run per subject writes it.

        Args:
            out_dir: The folder to write to, made where it is missing.
            compress: Whether to compress the arrays.
            record_only: Whether to leave out what the recipe says not to store.
            subject_details: Whether the record keeps the sex, age, diagnosis and other details of the subjects (:meth:`SimulationExperiment.freeze_yaml`).
        """
        cohort = self._cohort_subject_states()
        if cohort is not None:
            return self._save_per_subject(
                out_dir, cohort, compress=compress, record_only=record_only, subject_details=subject_details
            )
        os.makedirs(out_dir, exist_ok=True)
        dataset = ResultContainer(self, record_only).dataset()
        if dataset is None:
            return []
        stem = self.source.get_result_stem() if hasattr(self.source, "get_result_stem") else "result"
        path = os.path.join(out_dir, f"{stem}.h5")
        write_container(dataset.assign_attrs(sidecar_file=f"{stem}.yaml"), path, compress, experiment_units(self.source))
        if self.is_shard or not hasattr(self.source, "freeze_yaml"):
            return [path]
        return [path, *self._write_provenance(out_dir, stem, results=[path], subject_details=subject_details)]

    def _write_provenance(self, out_dir, stem, results, subject_details) -> list:
        """Write the re-run recipe and the BIDS sidecars, reporting whatever failed.

        The results are on disk by the time this runs, so one metadata step failing must not skip the others — and must not pass unremarked either, which is how a result set that lost its recipe came to look like a complete one. Every step is attempted and the failures are raised together, naming the results that were written.
        """

        def _recipe():
            """The spec plus its frozen connectome companion, reproducible on reload with no data sources present."""
            network_stem = (
                self.source.get_network_stem()
                if hasattr(self.source, "get_network_stem")
                else f"{stem.rsplit('_', 1)[0]}_network"
            )
            yaml_text = self.source.freeze_yaml(out_dir, network_stem=network_stem, subject_details=subject_details)
            yaml_path = os.path.join(out_dir, f"{stem}.yaml")
            with open(yaml_path, "w", encoding="utf-8") as fh:
                fh.write(yaml_text)
            return [yaml_path]

        written, failures = [], []
        for label, write in (
            ("re-run recipe", _recipe),
            ("BIDS dataset_description", lambda: write_dataset_description(out_dir, self.source)),
        ):
            try:
                written += write()
            except Exception as exc:
                failures.append(f"  {label}: {type(exc).__name__}: {exc}")
        if failures:
            raise RuntimeError(
                "the results were written but their provenance was not:\n"
                + "\n".join(failures)
                + "\nresults on disk:\n"
                + "\n".join(f"  {path}" for path in results + written)
            )
        return written

    def plot(self, **kwargs):
        """Dispatch plot to the most relevant sub-result."""
        if self.integration is not None:
            return self.integration.plot(**kwargs)
        if self.continuations:
            cont = next(iter(self.continuations.values()))
            if hasattr(cont, "plot"):
                return cont.plot(**kwargs)
        if self.explorations:
            expl = next(iter(self.explorations.values()))
            if hasattr(expl, "plot"):
                return expl.plot(**kwargs)
        raise AttributeError("No plottable sub-result found")

    def __repr__(self):
        label = self.name or "Experiment"
        lines = [label]

        sections = []
        if self.integration is not None:
            sections.append(("integration", self.integration))
        if self.algorithms:
            sections.append(("algorithms", self.algorithms))
        if self.optimizations:
            sections.append(("optimizations", self.optimizations))
        if self.explorations:
            sections.append(("explorations", self.explorations))
        if self.continuations:
            sections.append(("continuations", self.continuations))

        for i, (section, val) in enumerate(sections):
            is_last_section = i == len(sections) - 1
            sec_conn = "└── " if is_last_section else "├── "
            sec_ext = "    " if is_last_section else "│   "

            lines.append(f"{sec_conn}{section}")

            if isinstance(val, (SimulationResult, AlgorithmResult, OptimizationResult, ExplorationResult)):
                detail_lines = self._format_details(val, sec_ext + "    ")
                lines.extend(detail_lines)
            elif hasattr(val, "keys"):
                child_keys = [k for k in val.keys() if not str(k).startswith("_")]
                for j, child_key in enumerate(child_keys):
                    is_last_child = j == len(child_keys) - 1
                    child_conn = "└── " if is_last_child else "├── "
                    child_ext = "    " if is_last_child else "│   "
                    child_val = val[child_key]
                    lines.append(f"{sec_ext}{child_conn}{child_key}")
                    detail_lines = self._format_details(child_val, sec_ext + child_ext)
                    lines.extend(detail_lines)

        return "\n".join(lines)

    def _format_details(self, val, prefix):
        """Format details of a result object."""
        details = []

        if isinstance(val, SimulationResult):
            shape = tuple(val.data.shape) if val.data is not None else None
            if shape:
                details.append(f"{prefix}data: {shape}")
            if val.observations:
                obs_keys = list(val.observations.keys())
                details.append(f"{prefix}observations: {obs_keys}")

        elif isinstance(val, AlgorithmResult):
            details.append(f"{prefix}n_iterations: {val.n_iterations}")
            if val.history:
                hist_keys = [k for k in val.history.keys() if not str(k).startswith("_")]
                details.append(f"{prefix}history: {hist_keys}")

        elif isinstance(val, OptimizationResult):
            details.append(f"{prefix}n_steps: {val.n_steps}")
            if val.final_loss is not None:
                details.append(f"{prefix}final_loss: {val.final_loss:.4f}")
            if val.history:
                hist_keys = [k for k in val.history.keys() if not str(k).startswith("_")]
                details.append(f"{prefix}history: {hist_keys}")
            if val.simulation and val.simulation.observations:
                obs_keys = list(val.simulation.observations.keys())
                details.append(f"{prefix}simulation.observations: {obs_keys}")

        elif isinstance(val, ExplorationResult):
            if val.axes:
                axis_names = [(ax.get("name", ax.name) if hasattr(ax, "get") else getattr(ax, "name", "?")) for ax in val.axes]
                details.append(f"{prefix}axes: {axis_names}")
            if val.shape:
                details.append(f"{prefix}shape: {val.shape}")
            if val.observable:
                details.append(f"{prefix}observable: {val.observable}")

        return details

    def _repr_markdown_(self):
        """Rich display for Jupyter notebooks."""
        return f"```\n{self.__repr__()}\n```"

    # ── Export ─────────────────────────────────────

    def export(self, output_dir, subject="01", session=None, description="tvbsim", subject_details=False):
        """Export results and metadata to a BIDS-compatible directory.

        Writes experiment specification as YAML and simulation data as netCDF/HDF5, following BEP034 directory conventions::

            output_dir/
            ├── dataset_description.json
            ├── sub-{subject}/
            │   ├── sub-{subject}_desc-{desc}_experiment.yaml
            │   └── ts/
            │       ├── sub-{subject}_desc-{desc}_ts-sim_State.nc
            │       ├── sub-{subject}_desc-{desc}_ts-sim_State.json
            │       └── sub-{subject}_desc-{desc}_ts-{obs}_BOLD.nc  (per observation)

        Parameters
        ----------
        output_dir : str or Path
            Root output directory (created if it doesn't exist).
        subject : str
            BIDS subject label (default ``"01"``).
        session : str or None
            BIDS session label (optional).
        description : str
            BIDS ``desc-`` entity (default ``"tvbsim"``).
        subject_details : bool
            Keep the sex, age, diagnosis and other details of subjects in the experiment specification, which leaves them out by default (`tvbo.specify.sources.cohort.publishable`).

        Returns:
        -------
        pathlib.Path
            Path to the output directory.
        """
        from pathlib import Path

        from tvbo.specify.sources.cohort import publishable_experiment

        output_dir = Path(output_dir)
        sub = f"sub-{subject}"
        ses = f"ses-{session}" if session else None
        desc = f"desc-{description}" if description else ""

        sub_dir = output_dir / sub
        if ses:
            sub_dir = sub_dir / ses
        sub_dir.mkdir(parents=True, exist_ok=True)

        prefix = f"{sub}_{desc}" if desc else sub

        # ── 1. Dataset description ────────────────────
        dd_path = output_dir / "dataset_description.json"
        if not dd_path.exists():
            dd = {
                "Name": self.name or "TVBO Simulation Experiment",
                "BIDSVersion": "1.9.0",
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "tvbo", "Description": "The Virtual Brain Ontology"}],
            }
            dd_path.write_text(json.dumps(dd, indent=2))

        # ── 2. Experiment specification YAML ──────────
        if self.source is not None:
            yaml_path = sub_dir / f"{prefix}_experiment.yaml"
            stated = self.source if subject_details else publishable_experiment(self.source)
            stated.to_yaml(str(yaml_path))

        # ── 3. Integration data ───────────────────────
        if self.integration is not None and self.integration.data is not None:
            ts_dir = sub_dir / "ts"
            ts_dir.mkdir(exist_ok=True)
            ts_prefix = f"{prefix}_ts-sim"

            self._write_data(
                self.integration.data,
                ts_dir / f"{ts_prefix}_State",
            )

            # Sidecar
            sidecar = self._build_sidecar(self.integration)
            (ts_dir / f"{ts_prefix}_State.json").write_text(json.dumps(sidecar, indent=2, default=str))

            # Observations
            for obs_name, obs in self.integration.observations.items():
                obs_path = ts_dir / f"{prefix}_ts-{obs_name}"
                if isinstance(obs, xr.DataArray):
                    self._write_data(obs, obs_path)
                elif hasattr(obs, "data"):
                    self._write_data(trajectory(obs.data, getattr(obs, "time", None)), obs_path)

            # Transient
            if self.integration.transient is not None and self.integration.transient.data is not None:
                self._write_data(
                    self.integration.transient.data,
                    ts_dir / f"{prefix}_ts-transient_State",
                )

        # ── 4. Algorithm results ──────────────────────
        for algo_name, algo in self.algorithms.items():
            algo_dir = sub_dir / "ts"
            algo_dir.mkdir(exist_ok=True)
            if isinstance(algo, AlgorithmResult) and algo.post_tuning is not None:
                if algo.post_tuning.data is not None:
                    self._write_data(
                        algo.post_tuning.data,
                        algo_dir / f"{prefix}_ts-{algo_name}_State",
                    )

        # ── 5. Optimization results ───────────────────
        for opt_name, opt in self.optimizations.items():
            opt_dir = sub_dir / "ts"
            opt_dir.mkdir(exist_ok=True)
            if isinstance(opt, OptimizationResult) and opt.simulation is not None:
                if opt.simulation.data is not None:
                    self._write_data(
                        opt.simulation.data,
                        opt_dir / f"{prefix}_ts-{opt_name}_State",
                    )

        return output_dir

    @staticmethod
    def _write_data(da, path_stem):
        """Write an xr.DataArray to netCDF (preferred) or HDF5.

        Tries engines in order: h5netcdf → scipy (netCDF3).
        The file extension is set automatically (.nc).
        """
        path_stem = Path(path_stem)
        ds = da.to_dataset(name="data")
        nc_path = path_stem.with_suffix(".nc")
        for engine in ("h5netcdf", "scipy"):
            try:
                ds.to_netcdf(nc_path, engine=engine)
                return nc_path
            except ImportError:
                continue
        raise ImportError("netCDF export requires scipy or h5netcdf. Install with: pip install h5netcdf")

    @staticmethod
    def _build_sidecar(sim_result):
        """Build a JSON sidecar dict for a SimulationResult."""
        sidecar = {}
        if sim_result.data is not None:
            sidecar["Shape"] = list(sim_result.data.shape)
            sidecar["Dimensions"] = list(sim_result.data.dims)
            if "variable" in sim_result.data.coords:
                sidecar["StateVariables"] = list(sim_result.data.coords["variable"].values)
            if "node" in sim_result.data.coords:
                sidecar["Regions"] = list(sim_result.data.coords["node"].values)
            if sim_result.time is not None and len(sim_result.time) > 1:
                dt = float(sim_result.time[1] - sim_result.time[0])
                sidecar["SamplingPeriod"] = dt
                sidecar["SamplingPeriodUnit"] = "ms"
        if sim_result.observations:
            sidecar["Observations"] = list(sim_result.observations.keys())
        return sidecar

    # ── Class methods ─────────────────────────────

    @classmethod
    def from_tvb(cls, simulator, result=None, transient_time=0.0, start_step=None):
        """The result of a run of a TVB *simulator*, tvbo's or any other, as a run on the ``tvb`` backend reports it (`tvbo.run.results.tvb.tvb_recording`).

        Parameters
        ----------
        simulator : tvb.simulator.simulator.Simulator
            A configured TVB simulator.
        result : list of (time_array, data_array) tuples, optional
            Output of ``simulator.run()``. If *None*, the simulator is run using its ``simulation_length``.
        transient_time : float
            Length of the leading settle inside the run, in the simulator's time unit. TVB integrates it as part of one simulation; it is marked here so the result cuts it at t=0 exactly as every other backend does.
        start_step : int, optional
            The simulator's ``current_step`` before the run that produced *result*. TVB stamps the sample of step k at ``k * dt``, and a configure on an initial history of H rows has already counted H - 1 steps, so the run opens at ``start_step * dt``. Read from the simulator when *result* is *None*; required with *result*.

        Returns:
        -------
        ExperimentResult
        """
        if result is None:
            start_step = simulator.current_step
            result = simulator.run()
        elif start_step is None:
            raise ValueError(
                "ExperimentResult.from_tvb needs `start_step`, the simulator's `current_step` before the run that produced `result`: TVB stamps each sample by its step count, which an initial history advances before the first step, so the result's own time axis does not say where the run opened."
            )
        from tvbo.run.results.build import experiment_result
        from tvbo.run.results.tvb import tvb_recording

        return experiment_result(tvb_recording(simulator, result, float(transient_time), start_step))
