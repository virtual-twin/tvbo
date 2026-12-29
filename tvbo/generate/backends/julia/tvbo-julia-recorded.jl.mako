## -*- coding: utf-8 -*-
<%doc>
What a run reports, a `recorded` dictionary (`tvbo.run.results.build`): the solution `sol` over (time, variable, node, mode), whose state vector holds the modes of a variable, the variables of a node and the nodes one after another.
</%doc>
<%page args="variables, modes=1, nodes=1"/>

recorded = Dict{String,Any}(
    "time" => collect(sol.t),
    "data" => permutedims(reshape(Array(sol), ${modes}, ${len(variables)}, ${nodes}, :), (4, 2, 3, 1)),
    "variables" => [${", ".join(f'"{name}"' for name in variables)}],
    "sol" => sol,
)
