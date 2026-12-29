## Conda environment.yml from the plan's declared requirements (`declared_requirements`). Inputs: plan (WorkflowPlan), now (str).
<%
    env_name = "-".join(k for k in (plan.study_key, plan.experiment_key) if k).replace(" ", "_")
%>\
# Conda environment for the ${plan.label} kit — generated ${now}
name: ${env_name}
channels:
  - conda-forge
  - defaults
dependencies:
  - python>=3.10
  - pip
  - pip:
% for spec in plan.pip_specs:
      - ${spec}
% endfor
