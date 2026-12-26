#
# Module: behaviour/noise.py
#
# Author: Leon Martin
# Copyright © 2024 Charité Universitätsmedizin Berlin.
# Licensed under the EUPL-1.2
#
"""What a ``Noise`` record does: its two derived dispersions, its symbolic form, its code generation, and its pytree.

A noise process is declared once and read by every backend, so ``sigma`` and ``nsig`` are two spellings of one quantity and each is derived from the other where only one is written. The record carries no cache: everything here is computed from the declared parameters, which is what makes a noise safe to serialize back out unchanged.
"""

from __future__ import annotations

from typing import ClassVar

from tvbo.specify.methods._runtime import _dm
from tvbo.specify.pytree import Pytree, static_record, static_spec


class NoiseMethods(Pytree):
    """Everything a declared noise process does.

    A JAX leaf as well as a record: a runtime per-state ``sigma_vec`` is the one child, so a sweep can `vmap` over it while the declared spec stays static metadata.
    """

    LEAVES: ClassVar[tuple[str, ...]] = ("sigma_vec",)
    """The runtime per-state sigma vector, exposed as the single array child so it can participate in `vmap` batching."""

    @property
    def sigma_vec(self):
        """The per-state sigma a run is using, or ``None`` before one sets it.

        Runtime state, not a slot: a record declares its sigma as a parameter, and this is the vector a solver builds from it and may `vmap` over. Held under a leading underscore so the dumpers hide it by rule — assigned as a plain attribute it is an array in the record, which the YAML dumper cannot represent at all.
        """
        return getattr(self, "_sigma_vec", None)

    @sigma_vec.setter
    def sigma_vec(self, value):
        object.__setattr__(self, "_sigma_vec", value)

    def _pytree_static(self) -> str:
        """The declared spec as canonical JSON, without the runtime leaves."""
        return static_spec(self, held_out=self.LEAVES)

    @classmethod
    def _pytree_build(cls, static, leaves):
        """The record again, with its runtime sigma vector reattached.

        Reattached through the `sigma_vec` property, which holds it as runtime state rather than a slot: the Pydantic form declares no such field and would refuse it, leaving that form flattenable and never unflattenable.
        """
        obj = static_record(cls, static)
        obj.sigma_vec = leaves.get("sigma_vec")
        return obj

    STANDARD_EQUATIONS: ClassVar[dict[str, tuple[str, str]]] = {
        "gaussian": ("N", "sqrt(dt) * sigma * xi"),
        "ou": ("dN/dt", "-N/tau + sigma * xi"),
    }
    """The process each canonical noise type names, as ``(lhs, rhs)``.

    Derived rather than written into the record: a recipe stating ``noise_type: gaussian`` has said which process it means, and filling the slot on its behalf would put content into the published record that its author did not write.
    """

    _CANONICAL_TYPE: ClassVar[dict[str, str]] = {"white": "gaussian", "ornstein-uhlenbeck": "ou"}
    """The other spellings a noise type is written under, each mapped onto the type it means."""

    @property
    def canonical_type(self) -> str | None:
        """The declared noise type under its canonical spelling, ``None`` when none is declared."""
        declared = str(self.noise_type or "").lower()
        return self._CANONICAL_TYPE.get(declared, declared) or None

    @property
    def equation_of_record(self):
        """The equation this noise runs, declared or standard.

        A record that writes its own equation — one with a right-hand side — means that one; a record that only names a type means the standard form of that type. One reader, so a backend cannot integrate a different process from the one the record states.
        """
        if getattr(self.equation, "rhs", None):
            return self.equation
        standard = self.STANDARD_EQUATIONS.get(self.canonical_type)
        if standard is None:
            return None
        lhs, rhs = standard
        return _dm().Equation(lhs=lhs, rhs=rhs)

    @property
    def symbolic(self):
        r"""The right-hand side of the process this noise runs, as a SymPy expression.

        Read from `equation_of_record`, so it cannot disagree with it: $\sqrt{dt}\,\sigma\,\xi$ for gaussian/white noise, $-N/\tau + \sigma\,\xi$ for an Ornstein-Uhlenbeck process, the declared equation when the record writes one, and `None` when it names no process. ``dt`` and ``sigma`` carry their positivity, so a root over them simplifies.
        """
        import sympy as sp

        from tvbo.specify.equations.symbols import BUILTIN_SHADOW

        equation = self.equation_of_record
        if equation is None:
            return None
        dt = sp.symbols("dt", real=True, positive=True)
        sigma_sym = sp.symbols("sigma", real=True, positive=True)
        xi = sp.symbols("xi", real=True)
        return BUILTIN_SHADOW.extend(dt=dt, sigma=sigma_sym, xi=xi).parse(str(equation.rhs))

    @property
    def correlation_time(self) -> float | None:
        """The time over which an Ornstein-Uhlenbeck noise is correlated, its parameter ``ntau`` or ``tau``, or ``None`` for white noise, which declares none or 0.

        Raises:
            ValueError: The noise is declared Ornstein-Uhlenbeck and states no correlation time.
        """
        from tvbo.specify.records import normalize_params

        declared = normalize_params(self.parameters)
        time = next((float(declared[name].value) for name in ("ntau", "tau") if name in declared), 0.0)
        if self.canonical_type == "ou" and not time:
            raise ValueError("an Ornstein-Uhlenbeck noise needs its correlation time: declare the parameter `ntau`")
        return time or None

    @property
    def nsig(self):
        r"""The noise dispersion `nsig`, $0.5\,\sigma^2$ of the amplitude `sigma` reads.

        One rule for both spellings, `tvbo.specify.elaboration.noise.noise_sigma`'s, so a declared `nsig` beside a declared `sigma` cannot mean a second amplitude. Returns `None` when neither is declared.
        """
        sigma = self.sigma
        return None if sigma is None else 0.5 * sigma**2

    @property
    def sigma(self):
        r"""The noise standard deviation `sigma`, read by `tvbo.specify.elaboration.noise.noise_sigma`: a declared `sigma` as written, else $\sqrt{2\,nsig}$.

        Returns `None` when neither is declared.
        """
        from tvbo.specify.elaboration.noise import noise_sigma

        return noise_sigma(self)

    def render_code(self, format="tvb"):
        """Render the noise as source code for the requested backend.

        Args:
            format: Target backend; `"tvb"` selects the TVB template, while `"autodiff"` or `"jax"` selects the JAX template.

        Returns:
            The rendered source code as a string.
        """
        from tvbo.generate import templates
        from tvbo.generate.formats import refuse_code_in_record

        refuse_code_in_record(self, format)
        name = "tvbo-tvb-noise.py.mako" if format == "tvb" else "jax-noise.py.mako"
        return templates.lookup.get_template(name).render(noise=self)

    def execute(self, format="tvb"):
        """Render, execute, and return the backend's noise class.

        Args:
            format: Target backend passed through to code generation.

        Returns:
            The executed backend noise object.
        """
        from tvbo.generate.printing import templater

        local_vars = {}
        exec(self.render_code(format=format), templater.exec_globals, local_vars)
        self._tvb = local_vars["Noise"]
        return self._tvb
