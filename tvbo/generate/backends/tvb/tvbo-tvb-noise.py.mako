<%!
    from tvbo.specify.elaboration.noise import noise_targets
    from tvbo.specify.records import normalize_params
%>
<%
if 'experiment' in context.keys():
    noise = context['experiment'].run_noise
    nsig = 0.5 * context['experiment'].noise_sigma_array**2
else:
    noise = context['noise']
    noise_targets(noise, ())  # a noise rendered alone has no state variable to target
    nsig = [0.0 if noise.nsig is None else noise.nsig]

arguments = [f"nsig=np.array([{', '.join(map(str, nsig)) or '0.0'}])"]
if noise is not None and noise.correlation_time:
    arguments.append(f"ntau={noise.correlation_time}")
seed = normalize_params(getattr(noise, 'parameters', None)).get('noise_seed')
if seed is not None:
    arguments.append(f"noise_seed={int(seed.value)}")
noise_class = "Additive" if noise is not None and noise.additive else "Multiplicative"
%>
################################################################################
# Noise TVB
noise = ${noise_class}(${', '.join(arguments)})



