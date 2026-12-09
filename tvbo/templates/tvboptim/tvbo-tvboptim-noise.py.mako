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
from tvbo.templates.tvboptim.utils import one_noise_sigma
from tvbo.utils import noise_sigma, noise_targets

# Every amplitude is read by tvbo.utils.noise_sigma and every target by tvbo.utils.noise_targets, through the experiment where one is given.
if 'experiment' in context.keys():
    model = experiment.dynamics
    noise_config = experiment.run_noise
    driven = {name: float(s) for name, s in zip(model.state_variables, experiment.noise_sigma_array) if s > 0}
    sigma_value, apply_to = one_noise_sigma(driven), list(driven)
else:
    model = context.get('model', None)
    noise_config = getattr(context.get('integration', None), 'noise', None)
    sigma_value = noise_sigma(noise_config) or 0.0
    apply_to = noise_targets(noise_config, model.state_variables if model is not None else ()) or None

has_noise = noise_config is not None
noise_type = 'additive'

if has_noise:
    noise_type = getattr(noise_config, 'type', 'additive').lower() if hasattr(noise_config, 'type') else 'additive'
%>

from tvboptim.experimental.network_dynamics.noise import AdditiveNoise, MultiplicativeNoise


def get_noise(key=None, sigma=None, apply_to=None, **kwargs):
    """Get configured noise instance."""
    import jax
    if key is None:
        key = jax.random.PRNGKey(0)

% if has_noise and sigma_value:
    if sigma is None:
        sigma = ${sigma_value}
    if apply_to is None:
        apply_to = ${repr(apply_to)}

    % if noise_type == 'multiplicative':
    return MultiplicativeNoise(sigma=sigma, apply_to=apply_to, key=key, **kwargs)
    % else:
    return AdditiveNoise(sigma=sigma, apply_to=apply_to, key=key)
    % endif
% else:
    return None
% endif


noise = get_noise()
