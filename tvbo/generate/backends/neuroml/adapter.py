"""An experiment, or a model alone, written as LEMS or NeuroML.

A model that states its equations is written as a LEMS component type of its own (`tvbo.generate.backends.neuroml.component_type`), extending the NeuroML base type its `iri` names as ``extends:base…``, whose contract comes from the ingested NeuroML ontology (`tvbo.generate.backends.neuroml.contracts`). A model whose `iri` names a standard type, as ``neuroml:iafCell`` does, is written as that type (`tvbo.generate.backends.neuroml.cells`). `tvbo.generate.backends.neuroml.document` puts the two together with the network and the simulation. PyLEMS validates the result and pyNeuroML runs it (`tvbo.run.runtimes.lems`).
"""

from __future__ import annotations

import os
from pathlib import Path

from tvbo.generate.backends.base import BaseAdapter
from tvbo.generate.backends.neuroml.document import Document
from tvbo.generate.backends.neuroml.types import ROLES
from tvbo.specify.elaboration.integration import integration_window
from tvbo.specify.elaboration.nodes import declared_node_count, group_nodes_by_dynamics, nodes_stating_values
from tvbo.specify.elaboration.populations import (
    classify_node_role,
    nml_type,
    settle_refusal,
)


def validate_lems_xml(xml_string):
    """Validate a LEMS XML string using PyLEMS.

    Raises if the XML is not valid LEMS.
    """
    import tempfile

    from lems.model.model import Model

    with tempfile.NamedTemporaryFile(suffix=".xml", mode="w", delete=False) as f:
        f.write(xml_string)
        fname = f.name
    try:
        Model().import_from_file(fname)
    finally:
        os.unlink(fname)


class NeuroMLAdapter(BaseAdapter):
    """Writes a `SimulationExperiment`, or a `Dynamics` alone, as LEMS or NeuroML.

    `render` writes one LEMS file that holds everything. `render_neuroml` and `render_lems_wrapper` write the pair of a NeuroML document and the LEMS file that simulates it, and `render_dynamics`, `render_network` and `render_simulation` the three LEMS files of the model, its network and its simulation, each including the one before. `export` writes any of them to a folder.
    """

    TEMPLATE = "tvbo-lems.xml.mako"
    NEUROML_TEMPLATE = "tvbo-neuroml-document.xml.mako"

    DELAY_CARRIERS = ("delay",)
    """Edge attributes a delayed coupling is lowered from: an explicit per-edge ``delay``, emitted on its connection. Nothing here derives a delay from a tract length, so a network carrying lengths alone would integrate instantaneous."""

    def __init__(self, source=None):
        from tvbo.specify.datamodel import Dynamics, SimulationExperiment

        if source is None:
            self.experiment = None
            return
        if isinstance(source, Dynamics):
            source = SimulationExperiment(dynamics=source)
        super().__init__(source)

    def refuse_unrenderable(self) -> None:
        """`BaseAdapter.refuse_unrenderable`, a model with a mode axis, a cell with values of its own, and an input a declared settle cannot be run ahead of.

        A LEMS component type holds one scalar per state variable and its expressions have no array operation, so a model of several modes would be emitted as one mode, with `mode_dot` and `mode_sum` written into the document as calls LEMS does not have.

        A settle is integrated as the head of the LEMS run (`LemsClock`), with every declared onset moved a settle later. An input timed from the start of the run with no onset to move (`settle_refusal`) would instead fire differently in the measured window than without the settle, so it is refused by name.

        Raises:
            ValueError: Where the network lacks an edge attribute this backend reads, or the dynamics have more than one mode.
            NotImplementedError: If a node that is neither an input nor an event source sets parameters or an initial state for itself, since the cells of one dynamics share one component; or if the experiment declares a positive ``transient_time`` and an input `settle_refusal` names.
        """
        super().refuse_unrenderable()
        network = getattr(self.experiment, "network", None)
        stating = nodes_stating_values(self.experiment)
        groups = group_nodes_by_dynamics(network.nodes, getattr(self.experiment.dynamics, "name", None)) if stating else {}
        for name, nodes in groups.items():
            role, _ = classify_node_role(name, (network.dynamics or {}).get(name), ROLES)
            labels = [str(node.label or node.id) for node in nodes]
            cells = [f"{label} sets {', '.join(stating[label])}" for label in labels if label in stating]
            if cells and role not in ("current_input", "event_source"):
                raise NotImplementedError(
                    f"the NeuroML backend writes the cells of one dynamics as one component, and beside {name!r} node {', node '.join(cells)}. Give those nodes a dynamics of their own."
                )
        dynamics = getattr(self.experiment, "dynamics", None)
        modes = int(getattr(dynamics, "number_of_modes", None) or 1)
        if modes > 1:
            raise ValueError(
                f"dynamics {getattr(dynamics, 'name', '?')!r} has {modes} modes, and the NeuroML backend does not lower the mode axis into LEMS's scalar state variables; render a single-mode model"
            )
        settle = integration_window(self.experiment)["transient_time"]
        if not settle:
            return
        pending = [self.experiment.dynamics, *(getattr(network, "dynamics", None) or {}).values()]
        while pending:
            dynamics = pending.pop()
            if dynamics is None:
                continue
            reason = settle_refusal(nml_type(dynamics))
            if reason:
                raise NotImplementedError(
                    f"the NeuroML backend cannot run {getattr(dynamics, 'name', None) or nml_type(dynamics)!r} behind "
                    f"integration.transient_time {settle:g}: {reason}. Declare transient_time: 0, or drive the network "
                    "with an input that declares its onset."
                )
            pending.extend((getattr(dynamics, "components", None) or {}).values())

    def _document(self, standard: bool = False, one_cell: bool = False) -> Document:
        """The parts of the experiment's document, once `refuse_unrenderable` has passed it.

        Raises:
            NotImplementedError: The network declares its nodes by a matrix, a generator or a count, or it has several and the document holds *one_cell*.
        """
        self.refuse_unrenderable()
        document = Document(self.experiment, standard)
        nodes = declared_node_count(getattr(self.experiment, "network", None))
        if nodes > 1 and one_cell:
            raise NotImplementedError(
                f"a NeuroML document and a LEMS network or simulation file of its own hold one cell, and this experiment declares {nodes} nodes. Export the network as one LEMS document (`render`)."
            )
        if nodes > 1 and not document.several:
            raise NotImplementedError(
                f"LEMS holds the populations a network declares node by node, and this experiment declares its {nodes} nodes by a matrix, a generator or a count. List them under `nodes`, or run it on a backend that lowers a connectome (tvb, tvboptim, jax, python, pyrates)."
            )
        return document

    def _lems(self, **parts) -> str:
        """A LEMS file of *parts* (``tvbo-lems.xml.mako``)."""
        from tvbo.generate import templates

        return templates.lookup.get_template(self.TEMPLATE).render(**parts)

    def render(self, use_standard_types: bool = False) -> str:
        """The experiment as one LEMS file.

        With *use_standard_types* a model whose `iri` names a standard NeuroML type is written as that type also where it states equations of its own, which jNeuroML then runs with its own definition of the type.
        """
        document = self._document(use_standard_types)
        blocks = [*document.types, *document.blocks, document.network]
        return self._lems(target=document.id, includes=document.includes, blocks=blocks, simulation=document)

    def render_neuroml(self) -> str:
        """The experiment as a NeuroML v2 document: the model as a component type of its own, not as a native NeuroML cell, its component and a network of one cell. `render_lems_wrapper` writes the simulation that runs it."""
        from tvbo.generate import templates

        document = self._document(one_cell=True)
        blocks = [*document.types, *document.blocks, document.network]
        return templates.lookup.get_template(self.NEUROML_TEMPLATE).render(name=document.name, blocks=blocks)

    def render_lems_wrapper(self, neuroml_file=None) -> str:
        """The LEMS file that simulates the network in the NeuroML document *neuroml_file*, which it includes beside NeuroML's own types."""
        document = self._document(one_cell=True)
        includes = [*document.includes, *([neuroml_file] if neuroml_file else [])]
        return self._lems(target=document.id, includes=includes, simulation=document)

    def render_dynamics(self) -> str:
        """The LEMS file of the model alone, for others to include: the dimensions, the units, its component type and its component."""
        from tvbo.generate import templates

        document = self._document()
        units = templates.lookup.get_template("_lems_dims_units.xml.mako").render()
        return self._lems(includes=["Simulation.xml", "Networks.xml"], blocks=[units, *document.types, *document.blocks])

    def render_network(self, dynamics_file=None) -> str:
        """The LEMS file of the network, which includes *dynamics_file* where one is given."""
        includes = ["Networks.xml", *([dynamics_file] if dynamics_file else [])]
        return self._lems(includes=includes, blocks=[self._document(one_cell=True).network])

    def render_simulation(self, network_file=None) -> str:
        """The LEMS file of the simulation, which includes *network_file* where one is given."""
        document = self._document(one_cell=True)
        includes = ["Simulation.xml", *([network_file] if network_file else [])]
        return self._lems(target=document.id, includes=includes, simulation=document)

    def export(self, dir, format="lems", split=False, validate=True) -> dict:
        """Export LEMS or NeuroML XML to a directory.

        Parameters
        ----------
        dir : str or Path
            Output directory (created if needed).
        format : str
            ``'lems'`` (default) — LEMS output (monolithic or split).
            ``'neuroml'`` — NeuroML ``.nml`` document + LEMS simulation wrapper. split : bool Only used for ``format='lems'``.
            ``False`` (default) — one monolithic ``{prefix}_simulation.xml``.
            ``True`` — three canonical files:

            * ``{prefix}_dynamics.xml``   — ComponentType definitions
            * ``{prefix}_network.xml``    — Network (includes dynamics)
            * ``{prefix}_simulation.xml`` — Simulation (includes network) validate : bool Run PyLEMS validation on every written file (default ``True``).

        Returns:
        -------
        dict
            Mapping of role to absolute file paths.
        """
        out_dir = Path(dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = (
            self.experiment.get_experiment_file_prefix()
            if hasattr(self.experiment, "get_experiment_file_prefix")
            else (self.experiment.dynamics.name or "model")
        )

        if format.lower() in ("neuroml", "nml"):
            nml_name = f"{prefix}.nml"
            lems_name = f"LEMS_{prefix}.xml"
            nml_xml = self.render_neuroml()
            lems_xml = self.render_lems_wrapper(neuroml_file=nml_name)
            (out_dir / nml_name).write_text(nml_xml)
            (out_dir / lems_name).write_text(lems_xml)
            return {
                "neuroml": str(out_dir / nml_name),
                "simulation": str(out_dir / lems_name),
            }

        if split:
            dyn_name = f"{prefix}_dynamics.xml"
            net_name = f"{prefix}_network.xml"
            sim_name = f"{prefix}_simulation.xml"
            files = [
                (dyn_name, self.render_dynamics()),
                (net_name, self.render_network(dynamics_file=dyn_name)),
                (sim_name, self.render_simulation(network_file=net_name)),
            ]
            roles = ("dynamics", "network", "simulation")
            paths = {}
            for (fname, xml), role in zip(files, roles, strict=True):
                fpath = out_dir / fname
                fpath.write_text(xml)
                paths[role] = str(fpath)
            # Individual split files aren't standalone-valid LEMS (they reference external ComponentTypes via <Include>).  Validate only the dynamics file, which IS self-contained.
            if validate:
                validate_lems_xml(files[0][1])
        else:
            sim_name = f"{prefix}_simulation.xml"
            xml = self.render()
            fpath = out_dir / sim_name
            fpath.write_text(xml)
            if validate:
                self.validate(xml)
            paths = {"simulation": str(fpath)}

        return paths

    def validate(self, xml_string=None):
        """Validate rendered LEMS XML with PyLEMS. Returns True or raises.

        Standard NeuroML type outputs (``<Include file="Cells.xml"/>`` etc.) cannot be validated by PyLEMS because the type definition files are bundled with jNeuroML, not PyLEMS.  For those, validation is skipped here (jNeuroML validates them at runtime).
        """
        if xml_string is None:
            xml_string = self.render()
        if '<Include file="Cells.xml"/>' in xml_string:
            return True
        validate_lems_xml(xml_string)
        return True
