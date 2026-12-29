"""Reads a TVB simulator back as an experiment."""

from __future__ import annotations

from typing import Any

from tvbo.generate.backends.tvb.connectivity import from_tvb
from tvbo.specify import datamodel as tvbo_datamodel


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
