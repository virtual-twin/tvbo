"""The classes of TVB and tvboptim an observation names, given the arguments tvboptim takes."""

from typing import Any

from tvbo.specify.elaboration.observations import pipeline_argument, time_argument_ms
from tvbo.specify.elaboration.pipeline import pipeline_equation_parameters
from tvbo.specify.elaboration.values import parameter_value, to_numeric


def _literal_code(value: Any) -> str:
    """Render a literal constructor value as generated Python code."""
    return repr(value)


def _set_literal_arg(class_info: dict[str, Any], name: str, value: Any) -> None:
    class_info["constructor_args"][name] = value
    class_info["constructor_arg_codes"][name] = _literal_code(value)


def _base_class_info(module: str, name: str, source_info: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "module": module,
        "constructor_args": {},
        "constructor_arg_codes": {},
        "call_args": source_info.get("call_args", {}),
        "accepts_voi": False,
        "extra_imports": [],
        # Carried, not re-derived: `warmup` is DECLARED on the reference because an external class is a black box, and swapping a TVB monitor for its tvboptim equivalent changes which class runs, never how much signal it eats before its first output means anything. Dropping it here silently demoted a kernel-bearing monitor to the memoryless convention, which cuts the settle off the OUTPUT and opens the kernel on zeros.
        "warmup_steps": source_info.get("warmup_steps", 0),
    }


def adapt_class_reference_for_tvboptim(class_info: dict[str, Any], obs: Any, dt: float) -> dict[str, Any] | None:
    """Translate schema class references to native tvboptim monitor classes.

    Database observation metadata may point at TVB monitor classes because the same schema object is used by the TVB backend. The tvboptim backend should consume the equivalent tvboptim monitor API when one exists.
    """
    class_info.setdefault(
        "constructor_arg_codes",
        {name: _literal_code(value) for name, value in class_info.get("constructor_args", {}).items() if value is not None},
    )
    class_info.setdefault("accepts_voi", False)
    class_info.setdefault("extra_imports", [])

    module = str(class_info.get("module") or "")
    class_name = str(class_info.get("name") or "")
    if module != "tvb.simulator.monitors":
        return class_info

    if class_name == "Bold":
        return _adapt_tvb_bold_reference(class_info, obs, dt)
    if class_name in _TVBOPTIM_PERIOD_MONITORS:
        return _adapt_tvb_period_reference(class_info, obs, *_TVBOPTIM_PERIOD_MONITORS[class_name])
    if getattr(obs, "pipeline", None):
        return None
    raise NotImplementedError(
        f"the tvboptim backend has no equivalent of tvb.simulator.monitors.{class_name}, which the observation "
        f"'{getattr(obs, 'name', None) or class_name}' names, and that observation declares no pipeline to compute instead. "
        "A TVB monitor is a stateful NumPy object driven step by step by TVB's own loop, so it cannot be called on a "
        "tvboptim trajectory; curate a pipeline for the observation or run it on the tvb backend."
    )


_TVBOPTIM_PERIOD_MONITORS = {
    "TemporalAverage": ("tvbo.generate.backends.tvboptim.observations", "TVBTemporalAverage"),
}
"""TVB monitors that a tvboptim class reproduces, keyed by TVB class name and valued by the ``(module, name)`` that replaces it. Each takes ``voi`` and a sampling ``period`` and nothing else."""


def _adapt_tvb_period_reference(class_info: dict[str, Any], obs: Any, module: str, tvboptim_class_name: str) -> dict[str, Any]:
    adapted = _base_class_info(
        module,
        tvboptim_class_name,
        class_info,
    )
    period = class_info.get("constructor_args", {}).get("period", getattr(obs, "period", None))
    if period is not None:
        _set_literal_arg(adapted, "period", to_numeric(period))
    adapted["accepts_voi"] = True
    return adapted


def _adapt_tvb_bold_reference(class_info: dict[str, Any], obs: Any, dt: float) -> dict[str, Any] | None:
    constructor_args = class_info.get("constructor_args", {})
    hrf_kernel = constructor_args.get("hrf_kernel", "FirstOrderVolterra")
    if str(hrf_kernel) != "FirstOrderVolterra":
        return None

    adapted = _base_class_info(
        "tvbo.generate.backends.tvboptim.observations",
        "TVBBold",
        class_info,
    )
    adapted["accepts_voi"] = True
    # TVBBold convolves with a kernel of `hrf_length`, so it reads history from before its window whether or not the reference declares the warm-up that lets the wrapper carry it.
    adapted["reads_history"] = True

    equation_parameters = pipeline_equation_parameters(getattr(obs, "pipeline", None))
    period = constructor_args.get("period", getattr(obs, "period", None))
    if period is None:
        period = parameter_value(getattr(obs, "parameters", None), "TR")
    if period is not None:
        _set_literal_arg(adapted, "period", to_numeric(period))
    stock_dt = pipeline_argument(getattr(obs, "pipeline", None), "stock_dt")
    _set_literal_arg(adapted, "downsample_period", time_argument_ms(stock_dt, 4.0))

    for argument_name in ("k_1", "V_0"):
        if argument_name in equation_parameters:
            _set_literal_arg(adapted, argument_name, equation_parameters[argument_name])

    _set_literal_arg(adapted, "hrf_length", to_numeric(constructor_args.get("hrf_length", 20000.0)))
    for argument_name in ("tau_s", "tau_f", "scaling"):
        if argument_name in equation_parameters:
            _set_literal_arg(adapted, argument_name, equation_parameters[argument_name])
    return adapted


def monitor_class_name(name: Any) -> str:
    """The class an observation's monitor is emitted as: its snake_case name in CamelCase, one word per underscore-separated part."""
    return "".join(word.capitalize() for word in str(name).split("_"))
