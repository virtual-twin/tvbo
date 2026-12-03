## pip requirements.txt from the plan's declared requirements (`declared_requirements`). Inputs: plan (WorkflowPlan), now (str).
# pip requirements for the ${plan.backend.name} kit — generated ${now}
% for spec in plan.pip_specs:
${spec}
% endfor
