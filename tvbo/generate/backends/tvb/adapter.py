"""TVB (The Virtual Brain) adapter for tvbo.

All TVB ↔ tvbo conversion logic lives here:

**Import (TVB → tvbo)**

- :func:`from_tvb_simulator` — full Simulator → SimulationExperiment
- :func:`from_tvb` — Connectivity → Network
- :func:`from_tvb_zip` — connectivity ZIP file → Network
- :func:`from_tvb_h5` — connectivity HDF5 file → Network
- :func:`from_tvb_surface` — Connectivity + Surface + RegionMapping → Network pair

**Export (tvbo → TVB)**

- :class:`TvbAdapter` — SimulationExperiment → Python program
- :func:`to_tvb` — Network → TVB Connectivity
- :func:`to_tvb_monitor` — Observation → TVB Monitor
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tvbo.generate.backends.base import StepAdapter, edge_needs, refuse_declared_delays, require_edge_attributes
from tvbo.specify import datamodel as tvbo_datamodel
from tvbo.specify.elaboration.connections import connections_delayed, dense_matrix

if TYPE_CHECKING:
    from tvbo.specify.datamodel import Network


class TvbAdapter(StepAdapter):
    """Writes a `SimulationExperiment` as a program that runs it on TVB's simulator."""

    TEMPLATE = "tvbo-tvb-SimulationExperiment.py.mako"

    def refuse_unrenderable(self) -> None:
        """`BaseAdapter.refuse_unrenderable`, and a ``coupling_evaluation: per_stage`` wherever it would integrate another system: TVB computes the coupling once per step and hands it to every stage of its integrator's scheme."""
        super().refuse_unrenderable()
        if self.coupling_evaluation() == "per_stage":
            raise NotImplementedError(
                f"integration.coupling_evaluation: per_stage re-evaluates the coupling at every stage of {self.experiment.integration.method}, and TVB's simulator "
                "computes it once per step and holds it across the stages. Run the network on tvboptim, jax or networkdynamics, which honour "
                "per_stage, or declare per_step."
            )


def _to_scalar(val):
    """Extract a Python scalar from a numpy array or other array-like."""
    if val is None:
        return None
    if hasattr(val, "item"):
        return val.item() if val.ndim == 0 else val.flat[0]
    if hasattr(val, "__len__") and len(val) > 0:
        return float(val[0])
    return float(val)


def _extract_dynamics(sim) -> tvbo_datamodel.Dynamics:
    """Extract Dynamics metadata from a TVB model."""
    model_metadata = tvbo_datamodel.Dynamics(
        name=type(sim.model).__name__,
        number_of_modes=getattr(sim.model, "number_of_modes", 1),
    )

    # Parameters: prefer explicit TVB lists, fallback to summary_info
    p_names = list(getattr(sim.model, "global_parameter_names", []) or []) + list(
        getattr(sim.model, "spatial_parameter_names", []) or []
    )
    if p_names:
        for p in p_names:
            val = getattr(sim.model, p, None)
            if val is not None:
                val = val[0] if hasattr(val, "__len__") and len(val) > 0 else val
            model_metadata.parameters[p] = tvbo_datamodel.Parameter(name=p, value=val)
    else:
        # Fallback to summary_info for models without parameter name lists
        for k in dict(getattr(sim.model, "summary_info", lambda: {})()):
            if k in {
                "Type",
                "title",
                "state_variable_range",
                "state_variable_boundaries",
                "variables_of_interest",
                "gid",
            }:
                continue
            val = getattr(sim.model, k)
            val = val[0] if hasattr(val, "__len__") and len(val) > 0 else val
            model_metadata.parameters[k] = tvbo_datamodel.Parameter(name=k, value=val)

    # State variables
    for i, sv in enumerate(getattr(sim.model, "state_variables", []) or []):
        lo, hi = getattr(sim.model, "state_variable_range", {}).get(sv, (None, None))
        boundaries = None
        sbb = getattr(sim.model, "state_variable_boundaries", None)
        if sbb and sv in sbb:
            blo, bhi = sbb[sv]
            boundaries = tvbo_datamodel.Range(lo=blo, hi=bhi)

        ics = getattr(sim, "initial_conditions", None)

        cvar = getattr(sim.model, "cvar", None)
        if cvar is None:
            cvar = []

        voi = getattr(sim.model, "variables_of_interest", None)
        if voi is None:
            voi = []

        sv_range = tvbo_datamodel.Range(lo=float(lo), hi=float(hi)) if (lo is not None or hi is not None) else None
        # TVB's state_variable_boundaries is a hard clamp → unified domain with enforce='clamp'. The descriptive state_variable_range is the distinct (finite) IC-sampling support, so preserve it as the sampling distribution — but only when it differs from the clamp, else the clamp already conveys it and a redundant slot would break round-trip identity.
        sv_distribution = None
        if boundaries is not None:
            boundaries.enforce = "clamp"
            sv_domain = boundaries
            if sv_range is not None and (sv_range.lo, sv_range.hi) != (boundaries.lo, boundaries.hi):
                sv_distribution = tvbo_datamodel.Distribution(domain=sv_range)
        else:
            sv_domain = sv_range

        model_metadata.state_variables[sv] = tvbo_datamodel.StateVariable(
            name=sv,
            coupling_variable=bool(i in cvar),
            record=bool(sv in voi),
            domain=sv_domain,
            distribution=sv_distribution,
            initial_value=(float(ics[0, i, :, 0].mean()) if ics is not None else None),
        )

    return model_metadata


def _sv_ic_range(sv):
    """Range a state variable's initial conditions are drawn from (TVB ``state_variable_range``).

    The export inverse of the ingestion in :func:`_extract_dynamics`: prefer the explicit sampling ``distribution`` support (set when the IC range differs from a clamp), else the descriptive ``domain``.
    """
    dist = getattr(sv, "distribution", None)
    dom = getattr(dist, "domain", None) if dist is not None else None
    return dom if dom is not None else getattr(sv, "domain", None)


def _sv_clamp(sv):
    """Return a state variable's hard-clamp domain (TVB ``state_variable_boundaries``), or None."""
    from tvbo.specify.elaboration.values import domain_enforcement

    dom = getattr(sv, "domain", None)
    return dom if (dom is not None and domain_enforcement(dom) == "clamp") else None


def tvb_state_variable_ranges(model, default=(-1e9, 1e9)):
    """Build the TVB ``state_variable_range`` mapping ``{name: (lo, hi)}``.

    These are TVB's initial-condition sampling support, drawn with ``rng.uniform`` and so always finite — the IC range (sampling distribution, else descriptive domain) is used here, never a half-open clamp. ``default`` fills a bound only when a state variable has neither a distribution nor a domain.
    """
    ranges = {}
    for sv in model.state_variables.values():
        rng = _sv_ic_range(sv)
        lo = float(rng.lo) if (rng is not None and rng.lo is not None) else default[0]
        hi = float(rng.hi) if (rng is not None and rng.hi is not None) else default[1]
        # IC sampling support must be finite (TVB draws it with rng.uniform). If a half-open clamp domain reached here without a finite sampling distribution, fall back to the default rather than emit inf.
        if not np.isfinite(lo):
            lo = default[0]
        if not np.isfinite(hi):
            hi = default[1]
        ranges[sv.name] = (lo, hi)
    return ranges


def tvb_state_variable_boundaries(model):
    """Build the TVB ``state_variable_boundaries`` mapping ``{name: (lo, hi)}``.

    Only state variables whose domain opts into a hard clamp appear. An unset side becomes the corresponding infinity (a one-sided clamp), matching TVB.
    """
    boundaries = {}
    for sv in model.state_variables.values():
        dom = _sv_clamp(sv)
        if dom is not None:
            lo = float(dom.lo) if dom.lo is not None else -np.inf
            hi = float(dom.hi) if dom.hi is not None else np.inf
            boundaries[sv.name] = (lo, hi)
    return boundaries


def _extract_coupling(sim) -> tvbo_datamodel.Coupling:
    """Extract Coupling metadata from a TVB simulator."""
    from tvbo.explore.database import iri_for

    name = type(sim.coupling).__name__
    try:
        iri = iri_for("Coupling", name)
    except FileNotFoundError:  # a TVB coupling no curated record describes, such as `Kuramoto`
        iri = None
    coupling = tvbo_datamodel.Coupling(name=name, iri=iri)
    for k, v in dict(getattr(sim.coupling, "summary_info", lambda: {})()).items():
        if k in {"Type", "title", "gid"}:
            continue
        coupling.parameters[k] = tvbo_datamodel.Parameter(name=k, value=_to_scalar(v))
    return coupling


def _extract_noise(sim, model_metadata) -> tvbo_datamodel.Noise | None:
    """Extract Noise metadata from a TVB integrator.

    Also sets per-state-variable noise on model_metadata if nsig is state-variable-specific.
    """
    noise_obj = getattr(sim.integrator, "noise", None)
    if noise_obj is None:
        return None

    from tvb.simulator.noise import Additive

    params = {}
    ntau = float(_to_scalar(noise_obj.ntau))
    if ntau:
        params["ntau"] = tvbo_datamodel.Parameter(name="ntau", value=ntau)
    nsig = getattr(noise_obj, "nsig", None)
    nsig_arr = None
    if nsig is not None:
        if hasattr(nsig, "__len__"):
            nsig_arr = [float(x) for x in list(nsig)]
            nsig_val = float(nsig_arr[0]) if nsig_arr else None
        else:
            nsig_val = float(nsig)
        if nsig_val is not None:
            params["nsig"] = tvbo_datamodel.Parameter(name="nsig", value=nsig_val)

        # Per-state-variable noise
        if nsig_arr and len(nsig_arr) > 1:
            for i, sv_name in enumerate(getattr(sim.model, "state_variables", [])):
                if sv_name in model_metadata.state_variables:
                    sigma = float((2.0 * nsig_arr[i]) ** 0.5)
                    model_metadata.state_variables[sv_name].noise = tvbo_datamodel.Noise(
                        parameters={
                            "sigma": tvbo_datamodel.Parameter(
                                name="sigma",
                                value=sigma,
                            )
                        }
                    )

    # noise seed
    nseed = getattr(noise_obj, "noise_seed", None)
    if nseed is None:
        rs = getattr(noise_obj, "random_stream", None)
        nseed = getattr(rs, "seed", None) if rs is not None else None
    if nseed is not None:
        params["noise_seed"] = tvbo_datamodel.Parameter(name="noise_seed", value=int(nseed))

    return tvbo_datamodel.Noise(
        parameters=params, additive=isinstance(noise_obj, Additive), noise_type="ou" if ntau else "gaussian"
    )


def _extract_integration(sim, model_metadata) -> tvbo_datamodel.Integrator:
    """Extract Integrator metadata from a TVB simulator."""
    integrator_info = dict(getattr(sim.integrator, "summary_info", lambda: {})())
    integrator_type = integrator_info.get("Type", "")
    method = integrator_type.replace("Stochastic", "").replace("Deterministic", "").strip()

    noise_meta = _extract_noise(sim, model_metadata)

    integration = tvbo_datamodel.Integrator(method=method, noise=noise_meta)

    # State-wise sigma
    noise_obj = getattr(sim.integrator, "noise", None)
    if noise_obj is not None:
        nsig = getattr(noise_obj, "nsig", None)
        if nsig is not None and hasattr(nsig, "__len__"):
            nsig_arr = [float(x) for x in list(nsig)]
            if nsig_arr:
                integration.state_wise_sigma = [float((2.0 * x) ** 0.5) for x in nsig_arr]

    dt = getattr(sim.integrator, "dt", None)
    if dt is not None:
        integration.step_size = float(dt)

    simlen = getattr(sim, "simulation_length", None)
    if simlen is not None:
        integration.duration = float(simlen)

    return integration


def _extract_stimulus(sim) -> tvbo_datamodel.Stimulus | None:
    """Extract Stimulus metadata from a TVB simulator."""
    if not getattr(sim, "stimulus", None):
        return None

    temporal = getattr(sim.stimulus, "temporal", None)
    return tvbo_datamodel.Stimulus(
        label=type(sim.stimulus).__name__,
        weighting=list(getattr(sim.stimulus, "weight", []) or []),
        equation=tvbo_datamodel.Equation(
            pycode=getattr(temporal, "equation", "") if temporal else "",
        ),
        parameters={
            k: tvbo_datamodel.Parameter(name=k, value=_to_scalar(v))
            for k, v in (getattr(temporal, "parameters", {}) or {}).items()
        },
    )


def _extract_observations(sim) -> dict:
    """Extract monitors as Observations from a TVB simulator.

    Maps each TVB monitor to a tvbo Observation with full metadata including ``class_reference`` for exact TVB class reconstruction.
    """
    from tvb.datatypes import equations as tvb_equations
    from tvb.simulator import monitors as tvb_monitors

    # Map TVB monitor class → (tvbo observation name, TVB class name)
    _MONITOR_MAP = {
        tvb_monitors.Raw: ("Raw", "Raw"),
        tvb_monitors.RawVoi: ("Raw", "Raw"),
        tvb_monitors.SubSample: ("SubSample", "SubSample"),
        tvb_monitors.TemporalAverage: ("TemporalAverage", "TemporalAverage"),
        tvb_monitors.GlobalAverage: ("GlobalAverage", "GlobalAverage"),
        tvb_monitors.SpatialAverage: ("SpatialAverage", "SpatialAverage"),
        tvb_monitors.EEG: ("EEG", "EEG"),
        tvb_monitors.MEG: ("MEG", "MEG"),
        tvb_monitors.iEEG: ("iEEG", "iEEG"),
        tvb_monitors.Bold: ("BOLD_TVB", "Bold"),
        tvb_monitors.BoldRegionROI: ("BOLD_RegionROI", "BoldRegionROI"),
        tvb_monitors.AfferentCoupling: ("AfferentCoupling", "AfferentCoupling"),
        tvb_monitors.AfferentCouplingTemporalAverage: (
            "AfferentCouplingTemporalAverage",
            "AfferentCouplingTemporalAverage",
        ),
    }

    # Map HRF kernel class → (tvbo observation name, HRF class name)
    _HRF_MAP = {
        tvb_equations.FirstOrderVolterra: ("BOLD_TVB", "FirstOrderVolterra"),
        tvb_equations.Gamma: ("BOLD_Gamma", "Gamma"),
        tvb_equations.DoubleExponential: ("BOLD_DoubleExponential", "DoubleExponential"),
        tvb_equations.MixtureOfGammas: ("BOLD_MixtureOfGammas", "MixtureOfGammas"),
    }

    observations = {}
    for mon in getattr(sim, "monitors", []) or []:
        mon_class = type(mon)
        entry = _MONITOR_MAP.get(mon_class)
        if entry is None:
            obs_name = mon_class.__name__
            tvb_class_name = mon_class.__name__
        else:
            obs_name, tvb_class_name = entry

        # For BOLD monitors, select based on HRF kernel type
        hrf_class_name = None
        if isinstance(mon, tvb_monitors.Bold) and hasattr(mon, "hrf_kernel"):
            hrf_entry = _HRF_MAP.get(type(mon.hrf_kernel))
            if hrf_entry:
                obs_name, hrf_class_name = hrf_entry

        period = _to_scalar(getattr(mon, "period", None))
        voi = getattr(mon, "variables_of_interest", None)

        obs_kwargs = dict(name=obs_name, period=period)

        # Imaging modality
        if isinstance(mon, tvb_monitors.Bold):
            obs_kwargs["imaging_modality"] = "BOLD"
        elif isinstance(mon, tvb_monitors.EEG):
            obs_kwargs["imaging_modality"] = "EEG"
        elif isinstance(mon, tvb_monitors.MEG):
            obs_kwargs["imaging_modality"] = "MEG"
        elif isinstance(mon, tvb_monitors.iEEG):
            obs_kwargs["imaging_modality"] = "SEEG"

        # VOI
        if voi is not None and hasattr(voi, "__len__") and len(voi) > 0:
            obs_kwargs["voi"] = int(voi[0])

        # --- Build class_reference for exact TVB class reconstruction ---
        cr_args = []

        # BOLD HRF kernel as constructor arg
        if isinstance(mon, tvb_monitors.Bold):
            if hrf_class_name:
                cr_args.append(
                    tvbo_datamodel.Argument(
                        name="hrf_kernel",
                        value=hrf_class_name,
                        description=f"tvb.datatypes.equations.{hrf_class_name}",
                    )
                )
            hrf_length = _to_scalar(getattr(mon, "hrf_length", 20000.0))
            cr_args.append(
                tvbo_datamodel.Argument(
                    name="hrf_length",
                    value=hrf_length,
                )
            )

            # Store HRF parameters in pipeline
            hrf = mon.hrf_kernel
            hrf_params = hrf.parameters if hasattr(hrf, "parameters") else {}
            hrf_length_s = hrf_length / 1000.0 if hrf_length else 20.0

            hrf_step = tvbo_datamodel.FunctionCall(
                name="hrf_kernel",
                acronym="HRF",
                output="hrf_kernel",
                equation=tvbo_datamodel.Equation(rhs=str(hrf.equation)),
                arguments=[tvbo_datamodel.Argument(name=k, value=float(v)) for k, v in hrf_params.items()],
                time_range=tvbo_datamodel.Range(lo=0.0, hi=hrf_length_s, step=0.004),
            )
            conv_step = tvbo_datamodel.FunctionCall(
                name="fftconvolve",
                input="temporal_average_interim",
                output="convolved",
                callable=tvbo_datamodel.Callable(name="fftconvolve", module="scipy.signal"),
            )
            pipeline = [hrf_step, conv_step]
            if isinstance(hrf, tvb_equations.FirstOrderVolterra):
                k_1 = float(hrf_params.get("k_1", 5.6))
                V_0 = float(hrf_params.get("V_0", 0.02))
                pipeline.append(
                    tvbo_datamodel.FunctionCall(
                        name="volterra_transform",
                        input="convolved",
                        output="Bold",
                        equation=tvbo_datamodel.Equation(rhs=f"(X - 1.0) * {k_1} * {V_0}"),
                    )
                )
            obs_kwargs["pipeline"] = pipeline

        # Projection monitor parameters (EEG, MEG, iEEG)
        if isinstance(mon, tvb_monitors.EEG):
            params = {}
            sigma = getattr(mon, "sigma", 1.0)
            if sigma is not None:
                params["conductivity"] = tvbo_datamodel.Parameter(name="conductivity", value=float(sigma))
                cr_args.append(
                    tvbo_datamodel.Argument(
                        name="sigma",
                        value=float(sigma),
                    )
                )
            ref = getattr(mon, "reference", None)
            if ref:
                params["reference_electrode"] = tvbo_datamodel.Parameter(name="reference_electrode", value=str(ref))
                cr_args.append(
                    tvbo_datamodel.Argument(
                        name="reference",
                        value=str(ref),
                    )
                )
            if params:
                obs_kwargs["parameters"] = params
            # Store sensor network reference
            sensors = getattr(mon, "sensors", None)
            if sensors is not None:
                sensor_name = getattr(sensors, "title", "eeg_sensors")
                obs_kwargs["data_source"] = tvbo_datamodel.DataSource(
                    name="sensor_network",
                    description=f"EEG sensor array: {sensor_name}",
                )

        if isinstance(mon, tvb_monitors.MEG):
            sensors = getattr(mon, "sensors", None)
            if sensors is not None:
                sensor_name = getattr(sensors, "title", "meg_sensors")
                obs_kwargs["data_source"] = tvbo_datamodel.DataSource(
                    name="sensor_network",
                    description=f"MEG sensor array: {sensor_name}",
                )

        if isinstance(mon, tvb_monitors.iEEG):
            sigma = getattr(mon, "sigma", 1.0)
            if sigma is not None:
                obs_kwargs["parameters"] = {"conductivity": tvbo_datamodel.Parameter(name="conductivity", value=float(sigma))}
                cr_args.append(
                    tvbo_datamodel.Argument(
                        name="sigma",
                        value=float(sigma),
                    )
                )
            sensors = getattr(mon, "sensors", None)
            if sensors is not None:
                sensor_name = getattr(sensors, "title", "seeg_sensors")
                obs_kwargs["data_source"] = tvbo_datamodel.DataSource(
                    name="sensor_network",
                    description=f"SEEG sensor array: {sensor_name}",
                )

        obs_kwargs["class_reference"] = tvbo_datamodel.ClassReference(
            name=tvb_class_name,
            module="tvb.simulator.monitors",
            constructor_args=cr_args,
        )

        observations[obs_name] = tvbo_datamodel.Observation(**obs_kwargs)

    return observations


def to_tvb_monitor(observation):
    """Convert a tvbo Observation to a TVB Monitor instance.

    Uses ``class_reference`` to reconstruct the exact TVB Monitor subclass with all constructor arguments including HRF kernel type.

    Parameters
    ----------
    observation : tvbo.specify.datamodel.Observation
        The tvbo observation to convert.

    Returns:
    -------
    tvb.simulator.monitors.Monitor
        Configured TVB monitor instance.
    """
    from tvb.datatypes import equations as tvb_equations
    from tvb.simulator import monitors as tvb_monitors

    cr = getattr(observation, "class_reference", None)
    name = str(observation.name)
    period = observation.period

    # Resolve TVB monitor class from class_reference or name
    _NAME_TO_MONITOR = {
        "Raw": tvb_monitors.Raw,
        "SubSample": tvb_monitors.SubSample,
        "TemporalAverage": tvb_monitors.TemporalAverage,
        "GlobalAverage": tvb_monitors.GlobalAverage,
        "SpatialAverage": tvb_monitors.SpatialAverage,
        "EEG": tvb_monitors.EEG,
        "MEG": tvb_monitors.MEG,
        "iEEG": tvb_monitors.iEEG,
        "Bold": tvb_monitors.Bold,
        "BoldRegionROI": tvb_monitors.BoldRegionROI,
        "AfferentCoupling": tvb_monitors.AfferentCoupling,
        "AfferentCouplingTemporalAverage": tvb_monitors.AfferentCouplingTemporalAverage,
    }

    # Also map tvbo observation names to TVB class names (fallback)
    _OBS_NAME_TO_TVB = {
        "BOLD_TVB": "Bold",
        "BOLD_Gamma": "Bold",
        "BOLD_DoubleExponential": "Bold",
        "BOLD_MixtureOfGammas": "Bold",
        "BOLD_RegionROI": "BoldRegionROI",
    }

    _HRF_CLASSES = {
        "FirstOrderVolterra": tvb_equations.FirstOrderVolterra,
        "Gamma": tvb_equations.Gamma,
        "DoubleExponential": tvb_equations.DoubleExponential,
        "MixtureOfGammas": tvb_equations.MixtureOfGammas,
    }

    if cr is not None:
        tvb_class_name = str(cr.name)
    else:
        tvb_class_name = _OBS_NAME_TO_TVB.get(name, name)

    mon_class = _NAME_TO_MONITOR.get(tvb_class_name)
    if mon_class is None:
        raise ValueError(f"Unknown TVB monitor class: {tvb_class_name}")

    kwargs = {}
    if period is not None and tvb_class_name != "Raw":
        kwargs["period"] = float(period)

    # Process constructor_args from class_reference
    constructor_args = []
    if cr is not None:
        constructor_args = getattr(cr, "constructor_args", None) or []

    for arg in constructor_args:
        arg_name = str(arg.name)
        if arg_name == "hrf_kernel" and arg.value is not None:
            hrf_cls = _HRF_CLASSES.get(str(arg.value))
            if hrf_cls:
                hrf = hrf_cls()
                # Populate HRF parameters from declarative pipeline constants.
                for step in observation.pipeline or []:
                    eq = getattr(step, "equation", None)
                    if not eq:
                        continue
                    eq_params = getattr(eq, "parameters", None) or {}
                    if hasattr(eq_params, "items"):
                        parameter_items = eq_params.items()
                    else:
                        parameter_items = ((getattr(parameter, "name", None), parameter) for parameter in eq_params)
                    for param_key, param in parameter_items:
                        param_name = getattr(param, "name", None) or param_key
                        val = getattr(param, "value", None)
                        if val is not None and str(param_name) in hrf.parameters:
                            hrf.parameters[str(param_name)] = float(val)
                kwargs["hrf_kernel"] = hrf
        elif arg_name == "hrf_length" and arg.value is not None:
            kwargs["hrf_length"] = float(arg.value)
        elif arg_name == "sigma" and arg.value is not None:
            kwargs["sigma"] = float(arg.value)
        elif arg_name == "reference" and arg.value is not None:
            kwargs["reference"] = str(arg.value)

    # Load sensors for projection monitors from data_source
    if tvb_class_name in ("EEG", "MEG", "iEEG"):
        _load_projection_monitor_sensors(observation, tvb_class_name, kwargs)

    return mon_class(**kwargs)


def _load_projection_monitor_sensors(observation, tvb_class_name, kwargs):
    """Load sensors and projection for a projection-type monitor.

    Reads the sensor network referenced by ``observation.data_source`` and populates ``kwargs`` with sensor and projection objects.
    """
    from tvb.datatypes import projections as tvb_projections
    from tvb.datatypes import sensors as tvb_sensors

    _SENSOR_TYPES = {
        "EEG": tvb_sensors.SensorsEEG,
        "MEG": tvb_sensors.SensorsMEG,
        "iEEG": tvb_sensors.SensorsInternal,
    }
    _PROJ_TYPES = {
        "EEG": tvb_projections.ProjectionSurfaceEEG,
        "MEG": tvb_projections.ProjectionSurfaceMEG,
        "iEEG": tvb_projections.ProjectionSurfaceSEEG,
    }

    ds = getattr(observation, "data_source", None)
    if ds is None:
        return

    # Try to load sensor network from path
    sensor_path = getattr(ds, "path", None)
    if not sensor_path:
        return

    try:
        import os

        import numpy as np

        from tvbo import Network
        from tvbo.explore.database import database_dir

        if not os.path.isabs(sensor_path):
            sensor_path = str(database_dir("Network") / sensor_path)

        net = Network.from_file(sensor_path)
        sensor_cls = _SENSOR_TYPES.get(tvb_class_name)
        if sensor_cls is None:
            return

        # Build sensor locations from node positions
        locations = np.array([[n.position.x, n.position.y, n.position.z] for n in net.nodes])
        labels = np.array([n.label for n in net.nodes])

        sensors = sensor_cls(locations=locations, labels=labels)

        # MEG sensors also need orientations
        if tvb_class_name == "MEG":
            orientations = []
            for n in net.nodes:
                params = getattr(n, "parameters", None) or {}
                ox = float(getattr(params.get("orientation_x"), "value", 0))
                oy = float(getattr(params.get("orientation_y"), "value", 0))
                oz = float(getattr(params.get("orientation_z"), "value", 0))
                orientations.append([ox, oy, oz])
            sensors.orientations = np.array(orientations)

        kwargs["sensors"] = sensors

        # Load projection from gain edge parameter
        gain_data = net.matrix("gain", format="dense")
        if gain_data is not None:
            proj_cls = _PROJ_TYPES.get(tvb_class_name)
            if proj_cls is not None:
                kwargs["projection"] = proj_cls(projection_data=gain_data)
    except Exception:
        pass  # Sensors optional — analytic fallback available


def _extract_environment() -> tvbo_datamodel.SoftwareEnvironment | None:
    """Create SoftwareEnvironment metadata for TVB."""
    import platform as _platform

    try:
        import tvb as _tvb

        tvb_version = getattr(_tvb, "__version__", "unknown")
    except ImportError:
        tvb_version = "unknown"

    return tvbo_datamodel.SoftwareEnvironment(
        name="TVB",
        version=str(tvb_version),
        platform=_platform.platform(),
    )


def from_tvb_zip(zip_path):
    """Import a TVB connectivity ZIP into a tvbo Network.

    TVB ZIPs contain: ``weights.txt``, ``tract_lengths.txt``, ``centres.txt``.

    Parameters
    ----------
    zip_path : str or Path
        Path to TVB connectivity ZIP file.

    Returns:
    -------
    Network
        Network instance with loaded arrays ready for ``save()``.
    """
    import zipfile

    from tvbo.specify.sources.array_formats import CANONICAL_EDGE_DIMS, read_array

    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        weights = read_array(zf.open("weights.txt"), format="text", dims=CANONICAL_EDGE_DIMS).values
        lengths = read_array(zf.open("tract_lengths.txt"), format="text", dims=CANONICAL_EDGE_DIMS).values
        centres_raw = zf.read("centres.txt").decode()

    labels, coords = [], []
    for line in centres_raw.strip().split("\n"):
        parts = line.split()
        labels.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])
    return _network_from_arrays(weights, lengths, labels, np.asarray(coords, dtype="float64"), label=zip_path.stem)


def from_tvb_h5(h5_path) -> Network:
    """Import a TVB connectivity HDF5 file into a tvbo Network.

    TVB's file holds ``weights``, ``tract_lengths``, ``centres`` and ``region_labels`` datasets and optionally ``cortical``, ``areas``, ``hemispheres`` and ``orientations``; its matrices are receiver-row like tvbo's, so they are declared `CANONICAL_EDGE_DIMS` as read.
    """
    from tvbo.specify.sources.array_formats import CANONICAL_EDGE_DIMS, declare, open_store

    h5_path = Path(h5_path)
    store = open_store(h5_path)
    with store:
        held = set(store.keys())
        missing = sorted({"weights", "tract_lengths", "centres", "region_labels"} - held)
        if missing:
            raise ValueError(f"{h5_path} is not a TVB connectivity file: it holds no {missing} dataset(s).")
        weights = declare(store.read("weights"), CANONICAL_EDGE_DIMS, f"{h5_path}:weights").values
        lengths = declare(store.read("tract_lengths"), CANONICAL_EDGE_DIMS, f"{h5_path}:tract_lengths").values
        centres = np.asarray(store.read("centres"), dtype="float64")
        labels = [v.decode() if isinstance(v, bytes) else str(v) for v in store.read("region_labels")]
        per_node = {name: store.read(field) for name, (field, _) in TVB_NODE_FIELDS.items() if field in held}
    return _network_from_arrays(weights, lengths, labels, centres, label=h5_path.stem, node_parameters=per_node)


def _network_from_arrays(weights, lengths, labels, centres, *, label: str, node_parameters: dict | None = None) -> Network:
    """A region Network from TVB's arrays (`Network.from_matrix`), each node at its centre with any TVB array that holds one entry per node as a node parameter."""
    from tvbo.specify.datamodel import Network

    net = Network.from_matrix(weights, lengths, labels=[str(name) for name in labels], label=label)
    per_node = {name: values for name, values in (node_parameters or {}).items() if len(values) == len(net.nodes)}
    for i, node in enumerate(net.nodes):
        node.position = tvbo_datamodel.Coordinate(x=float(centres[i, 0]), y=float(centres[i, 1]), z=float(centres[i, 2]))
        for name, values in per_node.items():
            node.parameters[name] = tvbo_datamodel.Parameter(name=name, value=np.asarray(values[i], dtype=float).tolist())
    net.descriptor = "SC"
    return net


TVB_NODE_FIELDS = {
    "cortical": ("cortical", bool),
    "area": ("areas", float),
    "hemisphere": ("hemispheres", bool),
    "orientation": ("orientations", float),
}
"""Per node parameter that `from_tvb` stores and `to_tvb` writes back: the TVB ``Connectivity`` field it holds and that field's dtype. ``orientation`` is a node's unit vector, three numbers, where the others are one."""


def from_tvb(connectivity):
    """Import a live TVB Connectivity object into a tvbo Network.

    Lossless conversion — all TVB fields are preserved as tvbo Node parameters and Network-level metadata.

    Parameters
    ----------
    connectivity : tvb.datatypes.connectivity.Connectivity
        A configured TVB Connectivity instance.

    Returns:
    -------
    Network
        Network instance with arrays loaded, ready for ``save()``.
    """
    conn = connectivity
    weights = np.asarray(conn.weights, dtype="float64")
    lengths = np.asarray(conn.tract_lengths, dtype="float64")
    per_node = {
        name: values for name, (field, _) in TVB_NODE_FIELDS.items() if (values := getattr(conn, field, None)) is not None
    }
    net = _network_from_arrays(
        weights,
        lengths,
        list(conn.region_labels),
        np.asarray(conn.centres, dtype="float64"),
        label=getattr(conn, "title", None) or "TVB Connectivity",
        node_parameters=per_node,
    )

    speed = np.asarray(conn.speed).ravel()
    cs_val = float(speed[0]) if len(speed) > 0 else 3.0
    net.parameters["conduction_speed"] = tvbo_datamodel.Parameter(
        name="conduction_speed",
        label="v",
        value=cs_val,
        unit="mm_per_ms",
    )

    return net


def from_tvb_surface(connectivity, surface, region_mapping):
    """Create a multi-level tvbo Network from TVB surface simulation data.

    Produces two linked networks:

    1. **Region-level** (parent): from TVB Connectivity
    2. **Vertex-level** (child): mesh + region_mapping linking vertices to regions via hierarchical ``node_mapping``

    Parameters
    ----------
    connectivity : tvb.datatypes.connectivity.Connectivity
        Configured TVB Connectivity (region-level).
    surface : tvb.datatypes.surfaces.Surface
        TVB CorticalSurface (or any Surface subclass).
    region_mapping : tvb.datatypes.region_mapping.RegionMapping
        TVB RegionMapping mapping vertices to regions.

    Returns:
    -------
    tuple[Network, Network]
        ``(region_network, surface_network)``
    """
    from tvbo.specify.datamodel import Network

    region_net = from_tvb(connectivity)

    vertices = np.asarray(surface.vertices, dtype="float32")
    triangles = np.asarray(surface.triangles, dtype="int32")
    normals = np.asarray(surface.vertex_normals, dtype="float32")
    mapping = np.asarray(region_mapping.array_data, dtype="int32")
    n_vertices = vertices.shape[0]
    n_elements = triangles.shape[0]

    surface_nodes = [
        tvbo_datamodel.Node(
            id=i,
            label=f"vertex_{i}",
            position=tvbo_datamodel.Coordinate(
                x=float(vertices[i, 0]),
                y=float(vertices[i, 1]),
                z=float(vertices[i, 2]),
            ),
        )
        for i in range(n_vertices)
    ]

    surface_net = Network(
        nodes=surface_nodes,
        edges=[],
        number_of_nodes=n_vertices,
    )
    surface_net.label = f"Surface ({n_vertices} vertices, {n_elements} triangles)"
    surface_net.descriptor = "surface"

    mesh = tvbo_datamodel.Mesh(
        label=getattr(surface, "surface_type", "CorticalSurface"),
        element_type="triangle",
        number_of_vertices=n_vertices,
        number_of_elements=n_elements,
    )
    surface_net.mesh = mesh
    surface_net.set_array("mesh/vertices", vertices)
    surface_net.set_array("mesh/elements", triangles)
    surface_net.set_array("mesh/normals", normals)

    surface_net.set_node_mapping(
        mapping,
        parent_network=region_net,
        dataset_path="/mesh/region_mapping",
    )

    return region_net, surface_net


def tvb_node_fields(network, n_regions: int) -> dict[str, np.ndarray]:
    """The per-region fields of the TVB ``Connectivity`` tvbo builds for *network* of *n_regions* regions, by ``Connectivity`` field name.

    ``centres`` are the node positions and ``region_labels`` the node labels, or the atlas's where the nodes do not label every region. The ``cortical`` flags, ``areas``, ``hemispheres`` and ``orientations`` are the node parameters ``cortical``, ``area``, ``hemisphere`` and ``orientation`` (`TVB_NODE_FIELDS`), as `from_tvb` stores them, where every node carries the parameter; otherwise the field is left out for TVB, which leaves `cortical`, `areas` and `orientations` unset and guesses `hemispheres` from the region labels. `to_tvb` builds a run's connectivity from these, and the exported tvb script embeds them.
    """
    # Region labels for THIS connectome come from its own nodes (they align with the weights matrix). Only fall back to the parcellation atlas for networks with no per-node labels; the atlas may lack terminology (-> nii volume lookup that raises for label-only parcellations like Lobar8) or hold the full parcellation (87 DK entities vs an 84-node connectome subset).
    labels = network.node_labels
    if not labels or len(labels) != n_regions:
        labels = list(network.atlas.region_labels)
    vectors = network.node_parameter_vectors
    return {
        "centres": np.asarray(list(network.get_centers().values()), dtype=float),
        "region_labels": np.asarray(labels),
        **{field: vectors[name].astype(dtype) for name, (field, dtype) in TVB_NODE_FIELDS.items() if name in vectors},
    }


def to_tvb(network, time_unit: str | None = None):
    """Export a tvbo Network to a TVB Connectivity object, its per-region fields from `tvb_node_fields`.

    TVB takes its delays as ``tract_lengths / speed`` and no unit, so the tract lengths are scaled onto *time_unit* (`Network.lengths_on_clock`) and that quotient is a delay on the clock the simulator's ``dt`` is in. Where that scaling is not 1 the connectivity holds no lengths in the network's distance unit, and `from_tvb` cannot read the network back from it. TVB has no switch for a coupling declared ``delayed: false``, so a run of one gets a connectivity without tracts.

    Parameters
    ----------
    network : Network
        tvbo Network instance with weights and lengths matrices.
    time_unit : str, optional
        The clock of the run the connectivity is built for. It is ms, TVB's own, when None, so a connectivity exported on its own holds lengths and a speed whose quotient is in ms, which is what `from_tvb` reads back.

    Returns:
    -------
    tvb.datatypes.connectivity.Connectivity
        Configured TVB Connectivity ready for simulation.
    """
    from tvb.datatypes.connectivity import Connectivity

    refuse_declared_delays(network, "tvb")
    require_edge_attributes(network, "tvb", edge_needs(network))
    _weights = dense_matrix(network, "weight")
    if _weights is None:
        raise ValueError(f"{network} carries no weight matrix, so there is no connectome to build a TVB Connectivity from.")
    _lengths = dense_matrix(network, "length") if time_unit is None or connections_delayed(network) else None
    if _lengths is None:
        _lengths = np.zeros_like(_weights)
    cs_param = getattr(network, "conduction_speed", None)
    cs_value = cs_param.value if cs_param and hasattr(cs_param, "value") else 3.0
    _speed = np.asarray([cs_value], dtype=float)

    tvb_conn = Connectivity(
        weights=_weights,
        tract_lengths=network.lengths_on_clock(_lengths, time_unit or "ms"),
        speed=_speed,
        **tvb_node_fields(network, _weights.shape[0]),
    )
    tvb_conn.configure()
    return tvb_conn


# ── Simulator-level conversion ────────────────────────────────────


def from_tvb_simulator(
    sim: Any,
    experiment_id: int | None = None,
) -> tvbo_datamodel.SimulationExperiment:
    """Convert a TVB Simulator into a tvbo SimulationExperiment datamodel.

    Parameters
    ----------
    sim : tvb.simulator.simulator.Simulator
        A configured TVB Simulator instance.
    experiment_id : int, optional
        Experiment identifier. Defaults to the simulator's GID.

    Returns:
    -------
    tvbo_datamodel.SimulationExperiment
        Schema-valid datamodel instance.
    """
    if not experiment_id:
        try:
            experiment_id = sim.gid.int
        except Exception:
            experiment_id = 1

    dynamics = _extract_dynamics(sim)
    network = from_tvb(sim.connectivity)
    coupling = _extract_coupling(sim)
    network.coupling[str(coupling.name)] = coupling

    exp = tvbo_datamodel.SimulationExperiment(
        id=experiment_id,
        model=dynamics.name,
        dynamics=dynamics,
        integration=_extract_integration(sim, dynamics),
        network=network,
        stimulation=_extract_stimulus(sim),
        environment=_extract_environment(),
        observations=_extract_observations(sim),
    )

    return exp
