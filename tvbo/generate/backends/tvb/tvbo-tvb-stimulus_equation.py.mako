<%doc>
    A stimulus as a TVB Equation subclass.

    An authored `pycode` is the escape hatch for an expression TVBO cannot print, so it is
    consulted BEFORE parsing — parsing first would raise on exactly the equations it exists
    for. TVB binds the stimulus argument as `var`, whatever the metadata calls time, and indexes
    the value by time, so an expression without the time is spread over it.
</%doc>
<%
if 'experiment' in context.keys():
    stimulus = context['experiment'].stimulation
else:
    stimulus = context['stimulus']

from sympy import Symbol
from tvbo.generate.printing.template_helpers import docstring_text
from tvbo.generate.printing.code import get_printer

stimulus_ident = stimulus.identifier
stimulus_label = stimulus.label or stimulus_ident

default_expression = stimulus.equation.pycode
if not default_expression:
    expression, _ = stimulus.get_expression()
    default_expression = get_printer("tvb").doprint(expression.subs(Symbol("t"), Symbol("var")))
    if Symbol("t") not in expression.free_symbols:
        default_expression = f"{default_expression} + 0*var"
%>
################################################################################
from tvb.datatypes.equations import Equation, TemporalApplicableEquation
from tvb.basic.neotraits.api import Attr, Final
from numpy import where

class ${stimulus_ident + 'Equation'}(TemporalApplicableEquation):
    """
    This is a custom Equation class generated from a template.
    ${docstring_text(stimulus.description or '')}
    """
    equation=Final(
        label=${repr(str(stimulus_label))},
        default="${default_expression}",
    )

    parameters=Attr(
        field_type=dict,
        label=${repr(f"Parameters for {stimulus_label}")},
        default=lambda: ${{p.name: p.value for p in stimulus.parameters.values()}}
    )
