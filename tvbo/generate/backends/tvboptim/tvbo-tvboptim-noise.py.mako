# -*- coding: utf-8 -*-
<%doc>
TVB-Optim Noise Template
========================

Generates noise configuration for tvboptim.experimental.network_dynamics.

Context Variables:
- experiment: SimulationExperiment instance (optional)
- integration: Integration instance with noise attribute

Output:
- Noise getter function
</%doc>
<%
from tvbo.generate.backends.tvboptim.utils import one_noise_sigma
from tvbo.specify.elaboration.noise import noise_sigma, noise_targets

# Every amplitude is read by tvbo.specify.elaboration.noise.noise_sigma and every target by tvbo.specify.elaboration.noise.noise_targets, through the experiment's `noise_driven` where one is given.
if 'experiment' in context.keys():
    driven = experiment.noise_driven
    sigma_value, apply_to = one_noise_sigma(driven), list(driven)
else:
    model = context.get('model', None)
    noise_config = getattr(context.get('integration', None), 'noise', None)
    sigma_value = noise_sigma(noise_config) or 0.0
    apply_to = noise_targets(noise_config, model.state_variables if model is not None else ()) or None
%>

from tvboptim.experimental.network_dynamics.noise import AdditiveNoise


def get_noise(key=None, sigma=None, apply_to=None, **kwargs):
    """Get configured noise instance."""
    import jax
    if key is None:
        key = jax.random.PRNGKey(0)

% if sigma_value:
    if sigma is None:
        sigma = ${sigma_value}
    if apply_to is None:
        apply_to = ${repr(apply_to)}

    return AdditiveNoise(sigma=sigma, apply_to=apply_to, key=key)
% else:
    return None
% endif


noise = get_noise()
