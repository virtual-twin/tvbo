"""Writes the model of an experiment the way RateML does: as TVB model with a Numba kernel, as CUDA kernel, or as the driver of that kernel."""

from __future__ import annotations

from tvbo.generate.backends.base import BaseAdapter
from tvbo.generate.backends.rateml.utils import KERNEL_NAMES
from tvbo.generate.formats.code_in_record import VARIABLES
from tvbo.generate.printing.reserved import CKeywordsMixin, refuse_declared_names
from tvbo.specify.elaboration.nodes import dynamics_library
from tvbo.specify.equations.dependencies import time_dependent_equations


class RateMLDriverAdapter(BaseAdapter):
    """Writes the PyCUDA driver of the kernel `RateMLCudaAdapter` writes."""

    TEMPLATE = "tvbo-rateml-driver.py.mako"
    backend = "rateml-driver"

    def prepare_context(self) -> dict:
        """The experiment and its model."""
        return {"experiment": self.experiment, "model": self.experiment.dynamics}


class RateMLAdapter(RateMLDriverAdapter):
    """Writes the model as a TVB model class with a Numba kernel."""

    TEMPLATE = "tvbo-rateml-python.py.mako"
    backend = "rateml"

    def refuse_unrenderable(self) -> None:
        """`BaseAdapter.refuse_unrenderable`, and a model one of whose equations reads the time, a stimulus written into it among them: the derivatives of RateML are given none."""
        super().refuse_unrenderable()
        model = self.experiment.dynamics
        if reading := time_dependent_equations(model):
            raise NotImplementedError(
                f"the rateml backend evaluates a model without the time, which the equations of {', '.join(reading)} in {model.name!r} read. Render it for tvb."
            )

    def prepare_context(self) -> dict:
        """The experiment, its model and the one coupling the model reads."""
        return {**super().prepare_context(), "couplings": self.get_single_coupling("rateml")}


class RateMLCudaAdapter(RateMLAdapter):
    """Writes the network as a CUDA kernel."""

    TEMPLATE = "tvbo-rateml-cuda.c.mako"
    backend = "rateml-cuda"

    def refuse_unrenderable(self) -> None:
        """`RateMLAdapter.refuse_unrenderable`, and a model that declares a reserved word of C or a name the kernel defines itself."""
        super().refuse_unrenderable()
        model = self.experiment.dynamics
        refuse_declared_names(
            dynamics_library(self.experiment).values(), CKeywordsMixin.reserved_words, "a reserved word of C", VARIABLES
        )
        taken = KERNEL_NAMES | {f"d{state}" for state in model.state_variables}
        refuse_declared_names([model], taken, "a name the CUDA kernel defines itself", VARIABLES)
