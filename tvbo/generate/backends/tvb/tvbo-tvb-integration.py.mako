<%!
    import numpy as np

    from tvbo.specify.equations.dependencies import time_dependent_equations
    from tvbo.specify.elaboration.integration import integration_method
%>
<%
integration = experiment.integration
stochastic = integration.noise is not None or np.any(experiment.noise_sigma_array > 0)

# Define the time step variables
# `strict=False`: a backend-supplied solver name is not a spelling mistake, and this only asks whether it is `Identity`.
dt = 1 if integration_method(integration.method, strict=False) == 'Identity' else integration.step_size

# Set noise expressions based on the stochastic parameter
if stochastic:
    noise_expr = "self.noise.generate(X.shape)"
    noise_gfun_expr = "self.noise.gfun(X)"
else:
    noise_expr = "0"
    noise_gfun_expr = "1"

# A model that reads the time is handed the time of each stage, counted from `self.t`, which the simulator sets at the start of every step.
clocked = bool(time_dependent_equations(experiment.dynamics))
stage_times = integration.stage_times() if clocked else {}

# Set the number of integration steps
n_dx = len(integration.intermediate_expressions) + 1
%>
################################################################################
# TVB Integrator
class ${integration.method + ('Stochastic' if stochastic else '')}(${'IntegratorStochastic' if stochastic else 'Integrator'}):
    """
    This is a custom Integrator class generated from a template.
    It supports both deterministic and stochastic schemes with variable intermediate steps.
    """

    n_dx = ${n_dx}

    def scheme(self, X, dfun, coupling, local_coupling=0.0, stimulus=0.0):
        """
        Defines the integration scheme for the custom integrator.
        """

        # Define the key expressions and time steps
        dt = self.dt

        # Calculate the noise based on whether the integrator is stochastic
        noise = ${noise_expr}
        noise_gfun = ${noise_gfun_expr}
        noise *= noise_gfun

        dX0 = dfun(X, coupling, local_coupling${', t=self.t' if clocked else ''})

        % for k, step in integration.intermediate_expressions.items():
        # Calculate intermediate step ${k}
        ${k} = ${step.equation.rhs}
        self.integration_bound_and_clamp(${k})

        # Calculate derivative ${k}
        d${k} = dfun(${k}, coupling, local_coupling${f', t=self.t + {stage_times[k]!r} * dt' if clocked else ''})

        % endfor
        # Calculate the state change dX
        dX = ${integration.update_expression.equation.rhs}

        # Calculate the next state of X, including noise
        X_next = X + dX + noise + stimulus * dt
        self.integration_bound_and_clamp(X_next)

        return X_next
