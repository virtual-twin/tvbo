"""An observation as a TVB monitor."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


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
