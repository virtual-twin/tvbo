"""What every backend that continues equilibria shares: which dynamics a continuation runs on, where it and its branches start, and what no backend runs."""

from __future__ import annotations

import re

from tvbo.generate.backends.base import BaseAdapter
from tvbo.specify.elaboration.continuations import continued_dynamics, special_point_code
from tvbo.specify.elaboration.values import initial_value
from tvbo.specify.records import as_list, keyed_items


class ContinuationAdapter(BaseAdapter):
    """A backend whose program continues the equilibria of a model, every continuation the experiment declares.

    A continuation is a pair, the declaration and the dynamics it runs on. This class resolves each pair, refuses what no backend runs and prepares the start; a backend states what its program needs of one pair in `plan`.
    """

    HOLDS_PARAMETERS = False
    """Whether the backend continues a system in which a continuation's ``held_parameters`` are unknowns held to their targets."""

    CONTINUES_FROM_CYCLES = False
    """Whether the backend runs the branches of a periodic-orbit branch (`cycle_branches`): its folds continued in two parameters, and its cycles continued in a second parameter."""

    BRANCH_COLUMNS = frozenset({"step", "param", "param2", "period", "stable", "specialpoint", "branch_id"})
    """What a result states of each step beside the states and the freed parameters."""

    def prepare(self, model, continuation, name: str | None = None):
        """*model* as *continuation* starts on it, after `refuse_unrunnable` has checked the pair: `start_dynamics`.

        Every backend writes the model this returns, so a spec no backend runs is refused by name before anything is written, and every backend starts from the same parameter values.
        """
        self.refuse_unrunnable(model, continuation, name)
        return self.start_dynamics(model, continuation)

    @classmethod
    def refuse_unrunnable(cls, model, continuation, name: str | None = None) -> None:
        """Refuse a *continuation* of *model* that no continuation backend runs, or runs only by guessing what it asks for, naming it by *name*, else by its own.

        Raises:
            ValueError: If the continuation holds a parameter on a backend that holds none (`HOLDS_PARAMETERS`); if it, or the nested continuation of one of its branches, frees a parameter *model* does not declare; if it starts by an ``initial_state.method`` other than the `START_METHODS`, ``from_branch`` among them; if it frees no parameter, or more than one, since a two-parameter continuation is a branch of a one-parameter one (`is_codim2`); if a parameter it or a branch continues in has a bound neither it nor *model* declares (`parameter_bounds`); if a branch starts from no point a backend can read (`source_point`); if a branch and its nested continuation disagree on `bothside`; if a state or a freed parameter is named like a column of the result (`BRANCH_COLUMNS`); or if *model* has more than one mode, an axis no continuation backend lowers into the continued system.
        """
        modes = int(getattr(model, "number_of_modes", None) or 1)
        if modes > 1:
            raise ValueError(
                f"dynamics {getattr(model, 'name', '?')!r} has {modes} modes, and no continuation backend lowers the mode axis into the continued system; continue a single-mode model"
            )
        if continuation is None:
            return
        label = name or getattr(continuation, "name", None) or "?"
        freed = [str(p.name) for p in as_list(getattr(continuation, "free_parameters", None))]
        if taken := sorted(cls.BRANCH_COLUMNS & {*map(str, model.state_variables), *freed}):
            raise ValueError(
                f"continuation {label!r}: {taken} names a state or a freed parameter of {model.name!r} and a column of every continuation result; rename it in the model."
            )
        held = [str(h.parameter) for h in as_list(getattr(continuation, "held_parameters", None))]
        if held and not cls.HOLDS_PARAMETERS:
            raise ValueError(
                f"continuation {label!r} holds {', '.join(map(repr, held))} to a target, and {cls.__name__} continues no held parameter; continue it on bifurcationkit"
            )
        freed = as_list(getattr(continuation, "free_parameters", None))
        nested = [
            fp
            for branch in cls.declared_branches(continuation)
            for fp in as_list(getattr(getattr(branch, "continuation", None), "free_parameters", None))
        ]
        declared = list(getattr(model, "parameters", None) or {})
        unknown = list(dict.fromkeys(str(fp.name) for fp in (*freed, *nested) if str(fp.name) not in declared))
        if unknown:
            raise ValueError(
                f"continuation {label!r} frees {', '.join(map(repr, unknown))}, which the dynamics "
                f"{getattr(model, 'name', None)!r} does not declare; its parameters are {', '.join(declared) or 'none'}."
            )
        method = str(cls.initial_state(continuation).method)
        if method == "from_branch":
            raise ValueError(
                f"continuation {label!r} declares initial_state.method 'from_branch', which no continuation backend "
                "implements. A continuation from a special point of another is a branch of that continuation: declare it "
                "under its `branches`, with the `source_point` it starts from ('fold:1', 'hopf:all') and a nested "
                "`continuation` freeing the second parameter."
            )
        if method not in cls.START_METHODS:
            raise ValueError(
                f"continuation {label!r} declares initial_state.method {method!r}, which seeds a simulation, and a "
                f"continuation starts by one of {', '.join(cls.START_METHODS)}."
            )
        if not freed:
            raise ValueError(
                f"continuation {label!r} frees no parameter, and a continuation follows its solutions as one parameter "
                "varies: declare it in `free_parameters`, with the domain (lo, hi) it is continued within."
            )
        if len(freed) > 1:
            raise ValueError(
                f"continuation {label!r} frees {len(freed)} parameters ({', '.join(str(fp.name) for fp in freed)}), and a "
                "continuation frees one. A two-parameter continuation is a branch of it, started from one of its special "
                "points: declare the second parameter in the `free_parameters` of a branch's nested `continuation`, with "
                "the `source_point` it starts from."
            )
        cls.parameter_bounds(freed[0], model, f"continuation {label!r}")
        for branch_name, branch in cls.branches_of(continuation).items():
            try:
                cls.source_point(branch, continuation)
                cls.bothside(branch)
                second = cls.codim2_parameter(branch, continuation)
                if second is not None:
                    cls.parameter_bounds(second, model, f"branch {branch_name!r}")
                for below_name, below in cls.cycle_branches(branch, continuation).items():
                    cls.bothside(below)
                    cls.parameter_bounds(cls.codim2_parameter(below, continuation), model, f"branch {below_name!r}")
                    at = cls.source_value(below)
                    lo, hi = cls.parameter_bounds(freed[0], model, f"continuation {label!r}")
                    if at is not None and not lo <= at <= hi:
                        raise ValueError(
                            f"branch {below_name!r} starts at {freed[0].name} = {at:g}, outside the range from {lo:g} to {hi:g} its continuation covers."
                        )
            except ValueError as error:
                raise ValueError(f"continuation {label!r}: {error}") from error

    @staticmethod
    def branches_of(continuation) -> dict:
        """*continuation*'s branches keyed by name, however the declaration holds them; empty where it declares none."""
        branches = getattr(continuation, "branches", None) or {}
        if isinstance(branches, dict):
            return dict(branches)
        return {getattr(branch, "name", None) or f"branch_{i}": branch for i, branch in enumerate(branches)}

    @classmethod
    def declared_branches(cls, continuation) -> list:
        """Every branch *continuation* declares: its own, then those of its branches' nested continuations."""
        own = list(cls.branches_of(continuation).values())
        return own + [below for branch in own for below in cls.branches_of(getattr(branch, "continuation", None)).values()]

    @staticmethod
    def setting(slot: str, continuation, parent=None):
        """*slot* of *continuation*, or of *parent* where *continuation* leaves it unset: how a branch's nested continuation inherits every setting it leaves unset from its parent on every backend (`BranchSwitch.continuation`).

        ``None`` where neither declares it, so the caller names its backend's default for the run.
        """
        value = getattr(continuation, slot, None)
        return getattr(parent, slot, None) if value is None else value

    @staticmethod
    def mesh_setting(discretization, name: str) -> int:
        """The integer *name* (``mesh_intervals`` or ``degree``) of *discretization*: its parameter of that name where declared, the slot ``mesh_adaptation`` also uses, else its attribute, which carries the schema's default."""
        declared = getattr((discretization.parameters or {}).get(name), "value", None)
        return int(getattr(discretization, name) if declared is None else declared)

    @classmethod
    def free_parameter(cls, cont, model) -> tuple[str, float, float]:
        """The name of the primary free parameter of *cont* and its bounds, as `parameter_bounds` resolves them."""
        first = as_list(cont.free_parameters)[0]
        return (str(first.name), *cls.parameter_bounds(first, model, f"continuation {getattr(cont, 'name', None)!r}"))

    @staticmethod
    def parameter_bounds(free_parameter, model, owner: str) -> tuple[float, float]:
        """The ``(lo, hi)`` *free_parameter* is continued within, *owner* naming the continuation or branch that frees it, as ``"continuation 'eq'"``.

        Each bound is the free parameter's own domain's, else the domain of the parameter of that name *model* declares. There is no numeric default: the range decides which part of the diagram is computed, and no fixed interval fits parameters whose scales span orders of magnitude.

        Raises:
            ValueError: If neither declares a bound, naming the parameter and which bound is missing.
        """
        name = str(free_parameter.name)
        declared = getattr(free_parameter, "domain", None)
        parameters = getattr(model, "parameters", None) or {}
        own = getattr(parameters.get(name), "domain", None) if hasattr(parameters, "get") else None
        bounds = {}
        for side in ("lo", "hi"):
            value = getattr(declared, side, None)
            bounds[side] = getattr(own, side, None) if value is None else value
        missing = [side for side, value in bounds.items() if value is None]
        if missing:
            raise ValueError(
                f"{owner} continues {name!r} with no {' or '.join(missing)} bound: neither its domain nor the "
                f"dynamics' parameter {name!r} declares one. Declare the range it is continued within as its "
                f"`domain: {{lo: ..., hi: ...}}`."
            )
        return float(bounds["lo"]), float(bounds["hi"])

    @staticmethod
    def bothside(declaring) -> bool:
        """Whether *declaring*, a continuation or a branch of one, continues in both directions from where it starts.

        Its own ``bothside``, else, for a branch, its nested continuation's, else ``False``. A branch never takes its parent's, which is the direction of the parent's own start.

        Raises:
            ValueError: If a branch and its nested continuation both declare ``bothside`` and disagree.
        """
        own = getattr(declaring, "bothside", None)
        nested = getattr(getattr(declaring, "continuation", None), "bothside", None)
        if own is not None and nested is not None and bool(own) != bool(nested):
            raise ValueError(
                f"branch {getattr(declaring, 'name', '?')!r} declares bothside {bool(own)} and its continuation "
                f"bothside {bool(nested)}; declare it once, on the branch."
            )
        return bool(nested if own is None else own)

    START_METHODS = ("time_integration", "given", "newton")
    """The ``initial_state.method`` values every continuation backend starts by: integrating the model from its declared initial state (``time_integration``), starting at that state (``given``), or starting at the equilibrium Newton's method finds from it (``newton``, `newton_equilibrium`)."""

    @staticmethod
    def initial_state(continuation):
        """The `InitialState` *continuation* declares, else the schema's default one, which integrates for its default duration."""
        from tvbo.specify.datamodel import InitialState

        return getattr(continuation, "initial_state", None) or InitialState()

    @classmethod
    def integrates_to_start(cls, continuation) -> bool:
        """Whether *continuation* starts from the state its model reaches by time integration, rather than from the model's initial state as `start_dynamics` leaves it (``given``, ``newton``)."""
        return str(cls.initial_state(continuation).method) == "time_integration"

    @classmethod
    def start_dynamics(cls, model, continuation):
        """*model* as *continuation* starts on it: each parameter it frees set to the ``value`` it declares there, and, where it starts by ``newton``, each state variable's initial value set to the equilibrium `newton_equilibrium` finds; *model* itself where neither applies.

        The changes go to a copy, so every backend integrates to its starting equilibrium, or starts at it, from the same state and parameters, and the experiment's own dynamics is left as it was.

        Raises:
            ValueError: If *continuation* starts by ``given`` from a state that is not an equilibrium (`refuse_nonequilibrium`).
        """
        start = {
            str(fp.name): fp.value
            for fp in as_list(getattr(continuation, "free_parameters", None))
            if getattr(fp, "value", None) is not None
        }
        method = str(cls.initial_state(continuation).method)
        if start or method == "newton":
            model = model.copy()
        for name, value in start.items():
            model.parameters[name].value = value
        if method == "newton":
            equilibrium = cls.newton_equilibrium(model, continuation)
            for state, value in zip(model.state_variables.values(), equilibrium, strict=True):
                state.initial_value = value
        if method == "given":
            cls.refuse_nonequilibrium(model, continuation)
        return model

    @staticmethod
    def declared_state(model):
        """*model*'s declared initial state, each state variable's `tvbo.specify.elaboration.values.initial_value`, as every continuation backend reads it."""
        import numpy as np

        return np.array([initial_value(variable) for variable in model.state_variables.values()], dtype=float)

    @staticmethod
    def vector_field(model):
        """*model*'s right-hand side as a function of its state at time 0."""
        import numpy as np

        dfun = model.execute(format="python")
        return lambda u: np.asarray(dfun(u, 0.0), dtype=float)

    @classmethod
    def newton_equilibrium(cls, model, continuation) -> list[float]:
        """The equilibrium of *model* that Newton's method converges to from its declared initial state (`declared_state`), to a relative step of *continuation*'s ``initial_state.abs_tol``: SciPy's `root` by MINPACK's ``hybr``, a Newton iteration a trust region safeguards. On a network every node starts from it.

        Raises:
            RuntimeError: If the iteration does not converge, naming the model.
        """
        from scipy.optimize import root

        solution = root(
            cls.vector_field(model),
            cls.declared_state(model),
            method="hybr",
            tol=float(cls.initial_state(continuation).abs_tol),
        )
        if not solution.success:
            raise RuntimeError(
                f"initial_state.method 'newton' found no equilibrium of {getattr(model, 'name', '?')!r} from its initial state: {solution.message}"
            )
        return [float(value) for value in solution.x]

    @classmethod
    def refuse_nonequilibrium(cls, model, continuation) -> None:
        """Refuse a ``given`` start whose right-hand side exceeds *continuation*'s ``initial_state.abs_tol`` in any component.

        ``given`` declares the state an equilibrium. AUTO-07p takes it as the first point of the branch as it is, and BifurcationKit corrects it by Newton's method first, so a state that is not one would give the backends different branches.

        Raises:
            ValueError: If the declared initial state is not an equilibrium, naming the largest component of its right-hand side.
        """
        import numpy as np

        state = cls.declared_state(model)
        residual = float(np.max(np.abs(cls.vector_field(model)(state)))) if state.size else 0.0
        tolerance = float(cls.initial_state(continuation).abs_tol)
        if residual > tolerance:
            raise ValueError(
                f"continuation {getattr(continuation, 'name', None) or '?'!r} starts by initial_state.method 'given' from a state of "
                f"{getattr(model, 'name', '?')!r} that is not an equilibrium: its right-hand side reaches {residual:.3g}, above "
                f"abs_tol {tolerance:.3g}. Declare the equilibrium as the initial state, or start by 'newton', which finds the one near it."
            )

    SOURCE_KINDS = {"HB": "hopf", "LP": "fold", "BP": "bp"}
    """The special points a branch starts from, by canonical code (`special_point_code`), each with the name a result records its source by."""

    PERIODIC_ORBIT_SOURCE = "hopf:all"
    """Where a periodic-orbit branch declaring no `source_point` starts: every Hopf point, the one kind of point a periodic orbit is continued from, so the default decides nothing the branch kind has not."""

    @classmethod
    def source_point(cls, branch, parent) -> tuple[str, int | None]:
        """Where *branch* of the continuation *parent* starts, as ``(kind, index)``: `codim2_source` for a two-parameter branch (`is_codim2`), else ``("HB", periodic_orbit_source)``."""
        if cls.is_codim2(branch, parent):
            return cls.codim2_source(branch)
        return "HB", cls.periodic_orbit_source(branch)

    @classmethod
    def codim2_source(cls, branch) -> tuple[str, int | None]:
        """The special points a two-parameter *branch* continues, as `parse_source_point` reads its `source_point`.

        Raises:
            ValueError: If the branch declares none. Its kind decides what is computed, a fold curve from fold points or a Hopf curve from Hopf points, so there is no default to guess.
        """
        declared = getattr(branch, "source_point", None)
        if declared in (None, ""):
            raise ValueError(
                f"two-parameter branch {getattr(branch, 'name', '?')!r} declares no source_point, and its kind decides "
                "what is continued: from fold points a fold curve, from Hopf points a Hopf curve. Declare it, as "
                "'fold:<n>', 'hopf:<n>' or 'bp:<n>', or '<kind>:all' for every point of the kind."
            )
        return cls.parse_source_point(branch, declared)

    @classmethod
    def codim2_curve_name(cls, branch, point: str) -> str:
        """The name a codim-2 curve of *branch* is kept and stored under, *point* the special point it starts from as its kind's canonical code and 1-based ordinal (``LP2``).

        The branch's own name where its `source_point` selects one point, else that name suffixed ``_<point>``. A source point the backend cannot continue from is warned about and skipped, so a curve is told apart by this name, never by its position among the curves.
        """
        return str(branch.name) if cls.codim2_source(branch)[1] is not None else f"{branch.name}_{point}"

    @classmethod
    def parse_source_point(cls, branch, text) -> tuple[str, int | None]:
        """*text*, the `source_point` of *branch*, as ``(kind, index)``.

        The one reading of ``'<kind>:<index>'`` every continuation backend applies. ``kind`` is the canonical code of a `SOURCE_KINDS` special point, so ``hopf`` and ``HB`` name one kind. ``index`` is ``None`` for every point of that kind, written ``<kind>:all`` or a bare ``<kind>``, and otherwise the 1-based ordinal of one point, negative counting back from the last.

        Raises:
            ValueError: If the kind is none of `SOURCE_KINDS`, or the index is neither ``all`` nor a nonzero integer.
        """
        text = str(text)
        kind_text, _, index_text = text.partition(":")
        kind = special_point_code(kind_text)
        index_text = index_text.strip()
        index = int(index_text) if re.fullmatch(r"[+-]?\d+", index_text) else None
        if kind not in cls.SOURCE_KINDS or index == 0 or (index is None and index_text.lower() not in ("", "all")):
            names = ", ".join(sorted(cls.SOURCE_KINDS.values()))
            raise ValueError(
                f"branch {getattr(branch, 'name', '?')!r} declares source_point {text!r}; the accepted forms are "
                f"'<kind>' or '<kind>:all' for every point of a kind, and '<kind>:<n>' for one, n = 1 the first and "
                f"n = -1 the last, with <kind> one of {names}."
            )
        return kind, index

    @classmethod
    def periodic_orbit_source(cls, branch) -> int | None:
        """The Hopf points a periodic-orbit *branch* starts from, as `parse_source_point`'s index: its `source_point`, else `PERIODIC_ORBIT_SOURCE`.

        A periodic orbit is continued from a Hopf point, so a periodic-orbit branch naming any other kind is refused rather than emitted as a Hopf switch that finds nothing and reports nothing.

        Raises:
            ValueError: If the branch starts from a special point other than a Hopf point.
        """
        declared = getattr(branch, "source_point", None)
        kind, index = cls.parse_source_point(branch, cls.PERIODIC_ORBIT_SOURCE if declared in (None, "") else declared)
        if kind != "HB":
            raise ValueError(
                f"periodic-orbit branch {getattr(branch, 'name', '?')!r} declares source_point {declared!r}, and a "
                "periodic orbit is continued from a Hopf point. No continuation backend emits equilibrium branch "
                "switching at a branch point or a fold; declare `hopf:<n>` or `hopf:all`, or continue the other "
                "equilibrium directly by starting at it (`initial_state: {method: given}`) or near it (`{method: newton}`)."
            )
        return index

    @classmethod
    def source_value(cls, branch) -> float | None:
        """The value of its parent's free parameter that *branch* starts from, where its `source_point` is ``at:<value>``; ``None`` for a branch that starts from special points.

        Raises:
            ValueError: If what follows ``at:`` is not a number.
        """
        kind, _, value = str(getattr(branch, "source_point", None) or "").partition(":")
        if kind.strip().lower() != "at":
            return None
        try:
            return float(value)
        except ValueError:
            raise ValueError(
                f"branch {getattr(branch, 'name', '?')!r} declares source_point {branch.source_point!r}; after 'at:' stands the value of the parent's free parameter the branch starts from, as 'at:0.15'."
            ) from None

    @classmethod
    def cycle_branches(cls, branch, parent) -> dict:
        """The branches of the periodic-orbit *branch* of the continuation *parent*, keyed by name: those its nested continuation declares.

        Each frees a second parameter in its own nested continuation, and its `source_point` says what it continues. From ``at:<value>`` it is the limit cycle found where *parent*'s free parameter takes that value, continued in the second parameter alone with the first held there (`source_value`). From the folds of the periodic-orbit branch (``fold:<n>``, ``fold:all``) it is the fold of limit cycles, continued in both parameters.

        Raises:
            ValueError: If *branch* is itself two-parameter, since no backend continues from a point of a two-parameter curve; if the backend runs no branch of a periodic-orbit branch (`CONTINUES_FROM_CYCLES`); if one of the branches frees no second parameter, starts from a special point other than a fold, or declares branches of its own.
        """
        below = cls.branches_of(getattr(branch, "continuation", None))
        if not below:
            return {}
        owner = f"branch {getattr(branch, 'name', '?')!r}"
        names = ", ".join(map(repr, below))
        if cls.is_codim2(branch, parent):
            raise ValueError(
                f"two-parameter {owner} declares the branches {names}, and no continuation backend continues from a point of a two-parameter curve."
            )
        if not cls.CONTINUES_FROM_CYCLES:
            raise ValueError(
                f"periodic-orbit {owner} declares the branches {names}, and {cls.__name__} runs no branch of a periodic-orbit branch; continue it on auto-07p."
            )
        for name, declared in below.items():
            if cls.codim2_parameter(declared, parent) is None:
                raise ValueError(
                    f"branch {name!r} of periodic-orbit {owner} frees no second parameter, and a branch of a periodic-orbit branch continues its cycles, or their folds, in one: free it in the `free_parameters` of the nested `continuation`."
                )
            if cls.source_value(declared) is None and cls.codim2_source(declared)[0] != "LP":
                raise ValueError(
                    f"branch {name!r} of periodic-orbit {owner} declares source_point {declared.source_point!r}, and a branch of a periodic-orbit branch starts from its folds ('fold:<n>', 'fold:all') or from the cycle at a value of the continuation's free parameter ('at:<value>')."
                )
            if cls.branches_of(declared.continuation):
                raise ValueError(
                    f"branch {name!r} of periodic-orbit {owner} declares branches of its own, which no continuation backend continues."
                )
        return below

    @classmethod
    def is_codim2(cls, branch, parent) -> bool:
        """Whether *branch* of the continuation *parent* is a two-parameter continuation, the one rule every continuation backend sorts its branches by.

        It is when the branch's nested continuation frees a parameter other than *parent*'s first free parameter, which the branch inherits as its primary; the first such parameter is the second (`codim2_parameter`). The nested ``free_parameters`` may therefore list the second parameter alone (``[C]``) or after the inherited primary (``[p, C]``). A branch whose nested continuation frees nothing, or only the primary, continues a periodic orbit in the primary alone.
        """
        return cls.codim2_parameter(branch, parent) is not None

    @staticmethod
    def codim2_parameter(branch, parent):
        """The `FreeParameter` a two-parameter *branch* of *parent* is continued in besides the primary it inherits, by `is_codim2`'s rule, or ``None`` for a one-parameter branch."""
        primary = next((str(fp.name) for fp in as_list(getattr(parent, "free_parameters", None))), None)
        nested = as_list(getattr(getattr(branch, "continuation", None), "free_parameters", None))
        return next((fp for fp in nested if str(fp.name) != primary), None)

    def prepare_context(self) -> dict:
        """The experiment and, by name, the `plan` of every continuation it declares, each of them prepared before the first is planned.

        Raises:
            ValueError: The experiment declares no continuation, or one that no backend runs (`refuse_unrunnable`).
        """
        declared = dict(keyed_items(self.experiment.continuations, "continuations"))
        if not declared:
            raise ValueError(
                f"the {self.backend} backend continues equilibria, and the experiment declares none. Add one under `continuations`."
            )
        models = {name: self.prepare(continued_dynamics(self.experiment, cont), cont, name) for name, cont in declared.items()}
        return {
            "experiment": self.experiment,
            "continuations": {name: self.plan(models[name], cont) for name, cont in declared.items()},
        }

    def plan(self, model, continuation) -> dict:
        """What the program needs of *continuation* on *model*, both resolved and prepared."""
        raise NotImplementedError(f"{type(self).__name__} plans no continuation.")
