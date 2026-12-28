<%!
from tvbo.generate.printing.template_helpers import docstring_text
%>\
"""The continuations of ${docstring_text(experiment.label or experiment.dynamics.name)} in AUTO-07p: the source of each model, the constants of every run and the points the branches start from."""

from tvbo.run.runtimes.auto import ${run}

CONTINUATIONS = {
% for name, plan in continuations.items():
    ${repr(name)}: {
% for key, value in plan.items():
% if key == "source":
        "source": """
${value.strip().replace(chr(92), chr(92) * 2).replace('"""', chr(92) + '"' * 3)}
""",
% else:
        ${repr(key)}: ${repr(value)},
% endif
% endfor
    },
% endfor
}


def run_experiment():
    """The branches of every continuation, each a table of its steps, with those started from it."""
    return {"continuations": {name: ${run}(**plan) for name, plan in CONTINUATIONS.items()}}


if __name__ == "__main__":
    from tvbo.run.results.build import experiment_result

    for name, result in experiment_result(run_experiment()).continuations.items():
        print(name, result.branch)
        result.plot(save=f"{name}.png")
