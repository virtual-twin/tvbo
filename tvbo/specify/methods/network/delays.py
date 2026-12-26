"""The delay of each connection: declared, or the tract length over the conduction speed, on the clock of the run."""

import warnings

import numpy as np
from jax import Array as JaxArray

from tvbo.specify.elaboration.connections import edge_param
from tvbo.specify.methods._runtime import _dm
from tvbo.specify.methods.network.edges import _holds_tract, _is_route, _is_template_edge
from tvbo.specify.methods.network.names import _DELAY_TARGETS


class NoDelays(ValueError):
    """A network holds neither a delay nor a tract length to read delays from; a reader that integrates such a network without delays catches this and no other error."""


def _default_conduction_speed():
    """The conduction speed a network holds when it states none."""
    return _dm().Parameter(name="conduction_speed", label="v", value=3.0, unit="mm_per_ms")


def _ensure_conduction_speed(network) -> None:
    """Give *network* the default `conduction_speed` parameter where it declares none."""
    if network.parameters is None:
        network.parameters = {}
    if "conduction_speed" not in network.parameters:
        network.parameters["conduction_speed"] = _default_conduction_speed()


class Delays:
    """The delays of a network's connections and the clock they are stated on."""

    # -- Backward-compat properties: conduction_speed, global_coupling_strength --
    @property
    def conduction_speed(self):
        """Access conduction_speed from parameters dict."""
        if self.parameters and "conduction_speed" in self.parameters:
            return self.parameters["conduction_speed"]
        return None

    @conduction_speed.setter
    def conduction_speed(self, val):
        """Store `val` as the `conduction_speed` entry in the parameters dict."""
        self.parameters["conduction_speed"] = val

    @property
    def global_coupling_strength(self):
        """Access global_coupling_strength from parameters dict."""
        if self.parameters and "global_coupling_strength" in self.parameters:
            return self.parameters["global_coupling_strength"]
        return None

    @global_coupling_strength.setter
    def global_coupling_strength(self, val):
        """Store `val` as the `global_coupling_strength` entry in the parameters dict."""
        self.parameters["global_coupling_strength"] = val

    def compute_delays(self, output_unit: str | None = None) -> np.ndarray | JaxArray:
        """Deprecated: use :meth:`calculate_delays` instead.

        Parameters
        ----------
        output_unit : str, optional
            Passed through to ``calculate_delays(output_unit=...)``.
        """
        warnings.warn(
            "compute_delays() is deprecated, use calculate_delays() instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.calculate_delays(output_unit=output_unit)

    def calculate_delays(
        self,
        conduction_speed: float | None = None,
        output_unit: str | None = None,
        dt: float | None = None,
    ) -> np.ndarray | JaxArray:
        """The signal propagation delay of every connection, as the network declares it.

        The delay is read in this order, and the first source that answers is the one used (`delay_source` names it):

        1. **A stored ``delay`` layer**, an edge matrix of that name. It states its unit as ``unit:`` on its entry under ``edges:``, which must be a time; without one it is in the network's time unit.
        2. **Per-edge delays**, explicit edges that carry ``source``, ``target`` and a positive ``delay`` parameter, in the network's time unit.
        3. **Tract length over conduction speed**, ``lengths / conduction_speed``, in the distance unit over the speed's unit (ms for mm and mm/ms).

        The ``transforms:`` entries whose target is ``delay`` are then applied in declaration order. Inside such an equation ``delay`` is the value read above, any other edge layer is readable by name, and ``dt`` is the integration step of the experiment running the network, which the caller passes as *dt*.

        With *output_unit* the delays come back in that unit whatever their source. Each source is converted from the unit it is stated in before the transforms run, so ``delay`` and ``dt`` meet in one unit; the network's time unit is ms unless it declares one, and a conduction speed that states no unit is distance per that unit. Without *output_unit* a stored layer that states a ``unit:`` is brought to the network's time unit and the other two sources are returned as stated. `integrated_delays` is the read a run makes.

        Parameters
        ----------
        conduction_speed : float, optional
            Conduction speed for the third source. If *None*, uses ``self.conduction_speed``. A stored layer and per-edge delays do not depend on it.
        output_unit : str, optional
            The time unit the delays are returned in (e.g. ``"ms"``, ``"s"``), which is also the unit of *dt*.
        dt : float, optional
            The integration step for a transform on ``delay`` that names ``dt``, in *output_unit*, or in the network's time unit where none is asked for.

        Returns:
        -------
        np.ndarray or jax.Array
            Delay matrix (N x N). For edge-based networks, entries without an edge are ``NaN``.

        Raises:
        ------
        ValueError
            If no source answers, if the stored layer's unit is not a time, or if a transform on ``delay`` names ``dt`` and none was passed.

        Examples:
        --------
        ```python
        import matplotlib.pyplot as plt
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        delays = sc.calculate_delays(conduction_speed=3.0)
        plt.imshow(delays, cmap='viridis')
        plt.colorbar(label='Delay (ms)')
        ```
        """
        return self._delays_or_raise(conduction_speed=conduction_speed, dt=dt, unit=output_unit)

    def integrated_delays(self, dt: float | None = None, time_unit: str | None = None) -> np.ndarray | JaxArray:
        """The delay of every connection as a run integrates it, the one read every site that builds or sizes a delayed run makes.

        *dt* is the integration step and *time_unit* the clock it is in, ``None`` standing for the network's own time unit. Every network is read in that clock, as `calculate_delays` reads it with *dt* and *time_unit*, whether its delays are a ``delay`` layer, per-edge values or tract length over conduction speed, so the source, a function that rewrites it and the step that function names meet in one unit, and declaring a delay that changes no value changes no delay. A network that declares no time unit takes the clock for its own, as every scope without a unit takes the one outside it (`time_unit_of`). A backend that divides tract length by conduction speed in its own code scales the lengths by `derived_delay_clock_factor` first, so it divides the same numbers; where it divides in JAX or in single precision, a delay that falls exactly between two steps can round to the other step.
        """
        unit, home = self._clock_and_home(time_unit)
        return self._delays_or_raise(dt=dt, unit=unit, home=home)

    def _clock_and_home(self, time_unit: str | None = None) -> tuple[str, str]:
        """``(clock, home)``: the unit a read is asked in and the network's own time unit. A network that declares no time unit takes *time_unit* for its own, and a read that names no clock is in the network's."""
        from tvbo.specify.units import time_unit_of

        home = time_unit_of(self, {"time_unit": time_unit})
        return time_unit or home, home

    def length_over_speed_factor(self, time_unit: str | None = None) -> float:
        """The factor that brings this network's distance unit over its conduction speed's unit into *time_unit*, the network's own time unit when ``None``: 0.001 for mm over mm/ms on a clock of seconds.

        Decided from the units alone, for a caller whose tract lengths are not this network's to look at: lengths written later, or distances stated on single edges. Units that give no time, or that are not known, raise a ``ValueError`` naming them.
        """
        return self._length_over_speed_factor(*self._clock_and_home(time_unit))

    def derived_delay_clock_factor(self, time_unit: str | None = None) -> float:
        """The factor a reader that divides tract length by conduction speed scales the lengths by, so that the quotient is a delay in *time_unit*: `length_over_speed_factor`, or 1 where the units give no factor and the network holds no tract.

        A network whose lengths are absent, or of which none is above zero, integrates no delay from them, so units that give no time are no error there. The lengths are read only where the units fail, and lengths read through a reference no run has bound are taken to hold a tract.
        """
        return self._length_factor(
            *self._clock_and_home(time_unit), lambda: self.delays_await_binding() or _holds_tract(self.lengths_matrix)
        )

    def _length_factor(self, unit: str, home: str, holds_tract) -> float:
        """`_length_over_speed_factor`, or 1 where the units give no factor and *holds_tract*, called only then, answers no."""
        try:
            return self._length_over_speed_factor(unit, home)
        except ValueError:
            if holds_tract():
                raise
            return 1.0

    def _lengths_in(self, lengths, unit: str, home: str):
        """*lengths* times `_length_factor`, the array itself at a factor of 1."""
        factor = self._length_factor(unit, home, lambda: _holds_tract(lengths))
        return lengths if factor == 1.0 else lengths * factor

    def edge_delay_clock_factor(self, time_unit: str | None = None) -> float:
        """The factor that brings a delay stated on an explicit edge, which is in the network's time unit, into *time_unit*; for a writer that reads the edges one by one where `integrated_delays` returns the whole matrix."""
        return self._delay_unit_factor("edges", *self._clock_and_home(time_unit))

    def lengths_on_clock(self, lengths, time_unit: str | None = None):
        """*lengths*, an array of tract lengths of this network, scaled by the factor `derived_delay_clock_factor` gives for them, so that dividing them by the conduction speed gives delays in *time_unit*; the array itself where the factor is 1.

        `integrated_delays` and the adapters that hand a backend its lengths scale them here before the division, and generated code multiplies by the same factor first, so all of them compute a delay in one order of operations.
        """
        return self._lengths_in(lengths, *self._clock_and_home(time_unit))

    def _delays_or_raise(self, **read) -> np.ndarray | JaxArray:
        """`_delays` for a caller that needs an answer: the delays as an array, a ``delay`` layer stored sparse made dense, or `NoDelays` for a network that holds neither a delay nor a tract length."""
        from scipy import sparse

        delays, _ = self._delays(**read)
        if delays is None:
            raise NoDelays("Lengths matrix is not available")
        return delays.toarray() if sparse.issparse(delays) else delays

    def delay_source(self) -> str | None:
        """The source `calculate_delays` reads, in its order: ``"layer"`` for a ``delay`` layer, stored or declared under ``edges:``, ``"edges"`` for a positive delay on an explicit edge, ``"lengths"`` for tract lengths, ``None`` for a network that carries none of them.

        Decided from the header and the declaration, without reading a matrix. Every reader that has to know where the delays come from asks here, so the order is stated once.
        """
        if self._delay_layer_declared():
            return "layer"
        if any((edge_param(edge, "delay") or 0) > 0 for edge in self._placed_edges()):
            return "edges"
        return "lengths" if self.carries("length") else None

    def declares_delays(self) -> bool:
        """Whether this network states its delays itself instead of leaving them to tract length over conduction speed or to its explicit edges: by a ``delay`` layer, stored or declared under ``edges:``, or by a ``transforms:`` entry on ``delay``.

        What a backend asks before it derives delays from tract lengths in its own code, since a network that answers true here integrates other delays than that derivation gives.
        """
        return self.delay_declaration() is not None

    def delay_declaration(self) -> str | None:
        """How this network declares its delays, in the words a message uses: a ``delay`` layer, a transform on ``delay``, or both; ``None`` where it declares neither."""
        forms = []
        if self._delay_layer_declared():
            forms.append("a `delay` layer")
        if self.transforms_for("delay"):
            forms.append("a transform on `delay`")
        return " and ".join(forms) or None

    def states_delays(self) -> bool:
        """Whether this network states its delays itself, by declaring them (`declares_delays`) or on its explicit edges (`delay_source`), so that a reader has a delay matrix to take from it and not a tract length to divide."""
        return self.declares_delays() or self.delay_source() == "edges"

    def _delay_layer_declared(self) -> bool:
        """Whether a ``delay`` layer exists under either spelling: a matrix in hand or on file, or a layer entry under ``edges:`` of that label."""
        if set(_DELAY_TARGETS) & {str(n).lower() for n in self.matrix_names}:
            return True
        return self._delay_layer_edge() is not None

    def _delay_layer_edge(self):
        """The layer entry under ``edges:`` (no endpoints, no other network) that names the ``delay`` layer, or ``None``."""
        for edge in self.edges or []:
            if (
                _is_template_edge(edge)
                and not _is_route(edge)
                and str(getattr(edge, "label", "") or "").lower() in _DELAY_TARGETS
            ):
                return edge
        return None

    def _delays(
        self,
        conduction_speed: float | None = None,
        dt: float | None = None,
        apply_transforms: bool = True,
        unit: str | None = None,
        home: str | None = None,
    ):
        """``(delays, source)``: every connection's delay and the source that answered (`delay_source`), the one read `matrix`, `calculate_delays` and `integrated_delays` share.

        The delays are brought into *unit* from the unit their source states, *home* being the network's time unit for a source that states none (`_delay_unit_factor`), and the transforms on ``delay`` are applied there, with *dt* in the same unit, unless *apply_transforms* is off. ``(None, None)`` for a network with no delay and no tract length to derive one from. A ``delay`` layer declared without values raises instead of falling through to the next source.
        """
        from scipy import sparse

        source, delays = self.delay_source(), None
        if source == "layer":
            delays = self._stored("delay")[0]
            if delays is None:
                raise ValueError(
                    f"{self} declares a `delay` layer under `edges:` that carries no values. Store the matrix (the companion dataset edges/delay, set_matrix('delay', ...), or a `used:` reference), or drop the entry to derive delays from tract lengths."
                )
        elif source == "edges":
            delays = self._delays_from_edges()
        if delays is None:
            delays, source = self._delays_from_lengths(conduction_speed, unit, home), "lengths"
            if delays is None:
                return None, None
        else:
            factor = self._delay_unit_factor(source, unit, home)
            delays = delays if factor == 1.0 else delays * factor
        if apply_transforms:
            for transform in self.transforms_for("delay"):
                delays = self._apply_transform(
                    delays
                    if isinstance(delays, JaxArray)
                    else delays.toarray()
                    if sparse.issparse(delays)
                    else np.asarray(delays),
                    transform,
                    dt=dt,
                )
        return delays, source

    def _delays_from_lengths(self, conduction_speed: float | None = None, unit: str | None = None, home: str | None = None):
        """Tract length over *conduction_speed* (the network's own, else 3.0, when ``None``), in *unit* (`_lengths_in`, *home* being the network's time unit), or in the distance unit over the speed's unit when *unit* is ``None``; ``None`` for a network without tract lengths."""
        from tvbo.specify.units import time_unit_of

        lengths = self.lengths_matrix
        if lengths is None:
            return None
        if unit is not None:
            lengths = self._lengths_in(lengths, unit, home or time_unit_of(self))
        if conduction_speed is None:
            cs_param = getattr(self, "conduction_speed", None)
            conduction_speed = cs_param.value if cs_param and hasattr(cs_param, "value") else 3.0  # type: ignore[attr-defined]
        return lengths / conduction_speed  # type: ignore[operator]

    def _delay_unit_factor(self, source: str, unit: str | None, home: str | None = None) -> float:
        """The factor that brings the delays a ``delay`` layer or the explicit edges state (*source* ``"layer"`` or ``"edges"``) into *unit*, the network's time unit when ``None``.

        A stored layer is stated in the ``unit:`` of its entry under ``edges:``, else in the network's time unit, as per-edge delays are. *home* is the network's time unit as the caller resolved it, `time_unit_of` this network alone when ``None``.

        Raises:
            ValueError: The layer's unit is not a time.
        """
        from tvbo.specify.units import time_unit_factor, time_unit_of

        home = home or time_unit_of(self)
        edge = self._delay_layer_edge() if source == "layer" else None
        layer_unit = getattr(edge, "unit", None) if edge is not None else None
        try:
            return float(time_unit_factor({"unit": str(layer_unit) if layer_unit else home}, {"unit": unit or home}))
        except ValueError as error:
            if not layer_unit:
                raise
            raise ValueError(
                f"the `delay` layer of {self} declares unit {str(layer_unit)!r}, and a delay is a time: {error}. Give the layer a time unit (ms, s), or name the matrix for what it holds (a tract length is `length`)."
            ) from error

    def _delays_from_edges(self) -> np.ndarray | None:
        """Explicit per-edge delays, or ``None`` when no edge declares a positive one.

        Unconnected entries stay ``NaN`` (consumers such as ``adapters.tvboptim._build_graph`` zero them), which is what distinguishes "no edge" from "an edge with delay 0".
        """
        delays = self._edge_matrix(lambda edge, i, j: edge_param(edge, "delay"), fill=np.nan)
        if delays is None or not np.any(np.nan_to_num(delays) > 0):
            return None
        return delays

    def _length_over_speed_factor(self, unit: str, home: str) -> float:
        """The factor that brings this network's distance unit over its conduction speed's unit into *unit*, read from the unit table every other conversion uses (`tvbo.specify.units.unit_expression`); a conduction speed that states no unit is distance per *home*.

        Raises:
            ValueError: One of the units is not known, or distance over speed is not a time; the message names all three.
        """
        from tvbo.specify.units import unit_expression

        distance = str(getattr(self, "distance_unit", None) or "mm")
        speed = self.conduction_speed
        speed_unit = str(speed.unit) if speed is not None and speed.unit else None
        over = speed_unit or f"{distance} per {home}"
        expressions = [unit_expression(name) for name in (distance, speed_unit or home, unit)]
        unknown = [
            name
            for name, expression in zip((distance, speed_unit or home, unit), expressions, strict=True)
            if expression is None
        ]
        if unknown:
            raise ValueError(
                f"the delays of {self} are tract length over conduction speed, in {distance} over {over}, to be read in {unit}, and {', '.join(unknown)} is not a unit tvbo knows."
            )
        length, per, target = expressions
        factor = length / per / target if speed_unit else per / target
        if not factor.is_number:
            raise ValueError(
                f"the delays of {self} are tract length over conduction speed, in {distance} over {over}, which is not a time and cannot be brought into {unit}. State a distance unit and a conduction speed unit whose quotient is a time."
            )
        return float(factor)

    def delays_read_references(self) -> bool:
        """Whether the tract lengths or the delays of this network read a ``used:`` reference."""
        return self.reads_references("length") or self.reads_references("delay")

    def delays_await_binding(self) -> bool:
        """Whether the tract lengths or the delays of this network read a ``used:`` reference that no run has bound (`bind_references`), so they have no values yet."""
        return self.delays_read_references() and not self._binding()
