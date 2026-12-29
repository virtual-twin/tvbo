<%doc>
    Linear-response codegen partials (JAX/tvboptim backend).

    Resolution — the symbolic per-node RHS / Jacobians and the state/coupling/parameter layout — comes from tvbo.specify.elaboration.linear_response.linear_response_context (Python). These <%def>s emit only the code STRUCTURE, rendering each symbolic entry via render_expression, so the same metadata prints to any backend (a Julia partial would emit Julia). No Python string-emit. `ctx` is the linear_response_context dict.
</%doc>\
<%!
from tvbo.generate.backends.tvboptim.analyses import symbol_code, symbol_rows
%>\
<%def name="lr_node_unpack(ctx)">\
<%doc>
    Per-node unpack: state from `s`, coupling from `c`, parameters from the bunch `p_` (a heterogeneous one gathered by the traced node index `_i`, one value given for all nodes as it is).
</%doc>\
% for i, v in enumerate(ctx['svs']):
    ${v} = s[${i}]
% endfor
% for i, cpl in enumerate(ctx['net_cpls']):
    ${cpl} = c[${i}]
% endfor
% for p in ctx['pnames']:
% if p in ctx['pernode']:
    ${p} = jnp.asarray(getattr(p_, '${p}'))
    ${p} = ${p}[_i] if ${p}.ndim else ${p}
% else:
    ${p} = getattr(p_, '${p}')
% endif
% endfor
</%def>\
<%def name="lr_network_inputs(ctx)">\
<%doc>
    The network a per-node function is vmapped over: weights `_W`, state `_X`, node count `_N`, and the long-range coupling `_C`, one row per coupling input. Every coupling input reads the same connectome matvec of the source state, so it is computed once and broadcast to the rows.
</%doc>\
    _W = jnp.asarray(weights); _X = jnp.asarray(x); _N = _W.shape[0]
% if ctx['n_cpl']:
    _C = jnp.broadcast_to(_W @ _X[${ctx['src_k']}], (${ctx['n_cpl']}, _N))
% else:
    _C = jnp.zeros((0, _N))
% endif
</%def>\
<%def name="lr_vf(ctx, name='_lr_vf')">\
<%doc>
    Deterministic network vector field dy/dt = f(y): per-node RHS vmapped over nodes, long-range coupling = connectome matvec. Settling it gives the operating point.
</%doc>\
def ${name}_node(s, c, p_, _i):
${self.lr_node_unpack(ctx)}\
    return jnp.array([${', '.join(symbol_code(ctx, e) for e in ctx['rhs'])}])

def ${name}(x, weights, p):
${self.lr_network_inputs(ctx)}\
    _F = jax.vmap(lambda i: ${name}_node(_X[:, i], _C[:, i], p, i))(jnp.arange(_N))
    return _F.T
</%def>\
<%def name="lr_jacobian(ctx, name='_lr_jacobian')">\
<%doc>
    Network Jacobian A at an operating point x: per-node local block ∂f/∂state (Jloc) on the block-diagonal + coupling block ∂f/∂coupling (Jcpl) scattered by the connectome.
</%doc>\
<%
    n_sv, n_cpl, src_k = ctx['n_sv'], ctx['n_cpl'], ctx['src_k']
%>\
def ${name}_jloc(s, c, p_, _i):
${self.lr_node_unpack(ctx)}\
    return jnp.array([${', '.join(symbol_rows(ctx, ctx['Jloc']))}])
% if n_cpl:

def ${name}_jcpl(s, c, p_, _i):
${self.lr_node_unpack(ctx)}\
    return jnp.array([${', '.join(symbol_rows(ctx, ctx['Jcpl']))}])
% endif

def ${name}(x, weights, p):
${self.lr_network_inputs(ctx)}\
    _Jl = jax.vmap(lambda i: ${name}_jloc(_X[:, i], _C[:, i], p, i))(jnp.arange(_N))
% if n_cpl:
    _Jc = jax.vmap(lambda i: ${name}_jcpl(_X[:, i], _C[:, i], p, i))(jnp.arange(_N))
% endif
    _A = jnp.zeros((${n_sv} * _N, ${n_sv} * _N))
% for k in range(n_sv):
% for l in range(n_sv):
    _A = _A.at[${k}*_N:${k+1}*_N, ${l}*_N:${l+1}*_N].add(jnp.diag(_Jl[:, ${k}, ${l}]))
% endfor
% for cix in range(n_cpl):
    _A = _A.at[${k}*_N:${k+1}*_N, ${src_k}*_N:${src_k+1}*_N].add(_Jc[:, ${k}, ${cix}][:, None] * _W)
% endfor
% endfor
    return _A
</%def>\
<%def name="lr_fixed_point(out, p, vf, jac, dt, n_settle, n_newton, prefix='_lr_', ind='', flow=None)">\
<%doc>
    Settle the noise-free vector field `vf` from `_lr_x0` under the parameters `p` and bind the result to `out`, for `n_settle` steps or until it is at rest, then polish it with `n_newton` Newton steps on the symbolic Jacobian `jac` (none when `n_newton` is 0). At rest means that the distance to the fixed point, as a Newton step measures it, is below 1e-6 of the largest state value; that distance grows where the Jacobian nears singularity, so a state that merely slows down next to a vanished fixed point is not taken for one. The distance must also stay that small under `n_settle` further steps of the linearised model, so a state next to an unstable fixed point settles on until it has left it. Both are measured after 1000 steps and at every doubling of them. The settle reaches the right basin; Newton removes its O(dt) residual, so the fixed point matches an fsolve solve, which matters near a bifurcation and under stimulus, where the covariance and Fisher information are sensitive to sub-percent error in it. `prefix` names the emitted step functions and `ind` is the caller's indentation. Where `vf` and `jac` hold the core alone, `flow` is the vector field of all state variables: the settle takes the driven ones along, so each passes what the core does to it on its way, but only the core decides when it is at rest; where the whole state ends is bound to `_lr_flowed`.
</%doc>\
<% core = '[_lr_core]' if flow else '' %>\
${ind}def ${prefix}settle(_carry):
${ind}    _x, _done, _ = _carry
${ind}    _total = jnp.clip(2 * _done, 1000, ${n_settle})
${ind}    _x = jax.lax.fori_loop(_done, _total, lambda _, _y: _y + ${dt} * ${flow or vf}(_y, _lr_weights, ${p}), _x)
% if flow:
${ind}    _state, _x = _x, _x[_lr_core]
% endif
${ind}    _J = ${jac}(_x, _lr_weights, ${p})
${ind}    _off = jnp.linalg.solve(_J, ${vf}(_x, _lr_weights, ${p}).reshape(-1))
${ind}    _near = lambda _v: jnp.abs(_v).max() <= 1e-6 * jnp.maximum(jnp.abs(_x).max(), jnp.abs(_lr_x0${core}).max())
${ind}    _rest = _near(_off)
${ind}    _ahead = jax.lax.while_loop(lambda _c: _rest & (_c[1] < ${int(n_settle).bit_length()}), lambda _c: (_c[0] @ _c[0], _c[1] + 1), (jnp.eye(_J.shape[0]) + ${dt} * _J, 0))[0]
${ind}    return ${'_state' if flow else '_x'}, _total, _rest & _near(_ahead @ _off)
${ind}${'_lr_flowed' if flow else out} = jax.lax.while_loop(lambda _c: ~_c[2] & (_c[1] < ${n_settle}), ${prefix}settle, (_lr_x0, 0, False))[0]
% if flow:
${ind}${out} = _lr_flowed[_lr_core]
% endif
% if n_newton:
${ind}def ${prefix}newton(_x, _):
${ind}    _f = ${vf}(_x, _lr_weights, ${p})
${ind}    _J = ${jac}(_x, _lr_weights, ${p})
${ind}    return _x - jnp.linalg.solve(_J, _f.reshape(-1)).reshape(_x.shape), None
${ind}${out} = jax.lax.scan(${prefix}newton, ${out}, None, length=${n_newton})[0]
% endif
</%def>\
<%def name="lr_block_rows(states, n_nodes)">(jnp.array(${states})[:, None] * ${n_nodes} + jnp.arange(${n_nodes})).reshape(-1)</%def>\
<%def name="lr_driven_fixed_point(ctx, dt)">\
<%doc>
    Complete `_lr_fp`, which holds the core at its fixed point, with the fixed point of the state variables the core only drives. Each node's own block is stepped implicitly from where the settle left it. The step doubles from the settle step `dt` while the block contracts, so the last steps are Newton steps, and stays within a tenth of the growth time while it does not, so the block leaves an unstable fixed point as the flow does.
</%doc>\
def _lr_relax(_s, _c, _i):
    _d = jnp.array(${ctx['driven']})
    def _step(_carry):
        _y, _h, _n = _carry
        _f, _J = _lr_vf_node(_y, _c, _lr_params, _i)[_d], _lr_jacobian_jloc(_y, _c, _lr_params, _i)[jnp.ix_(_d, _d)]
        _rate = jnp.linalg.eigvals(_J).real.max()
        _h = jnp.where(_rate * _h > 0.1, 0.1 / jnp.where(_rate > 0.0, _rate, 1.0), _h)
        return _y.at[_d].add(jnp.linalg.solve(jnp.eye(${len(ctx['driven'])}) / _h - _J, _f)), 2.0 * _h, _n + 1
    return jax.lax.while_loop(lambda _c: (_c[1] < ${dt} * 2.0 ** 40) & (_c[2] < 2000), _step, (_s, jnp.asarray(${dt}, _s.dtype), 0))[0]

def _lr_with_driven(x, weights):
${self.lr_network_inputs(ctx)}\
    return jax.vmap(_lr_relax, in_axes=(1, 1, 0), out_axes=1)(_X, _C, jnp.arange(_N))
_lr_fp = _lr_with_driven(_lr_fp, _lr_weights)
</%def>\
<%def name="lr_operating_point(ctx, constraint=None, dt=0.1, n_settle=200000, n_newton=8, time_scale=1.0e-3)">\
<%doc>
    Operating point: settle the noise-free vector field to the deterministic fixed point and linearise (Jacobian A), or solve it under `constraint`. Emitted ONCE — the covariance/psd/fisher observables below are all linear-algebra solves on this shared A, so the FP settle and eig assembly run a single time. Binds _lr_fp (fixed point) and _lr_A (Jacobian) using _lr_weights/_lr_params/_lr_x0 (set by the caller). State variables that the others only drive (`ctx['driven']`) move along in the settle and are solved after it, with the core at its own fixed point. The Jacobian carries the model's native rate units (per-ms by convention); rescaling it to per-second HERE (once) makes every downstream quantity — stationary covariance, power spectrum (Hz), Fisher information — physical, rather than each observable re-deriving the unit conversion. `time_scale` is seconds per model time unit (from integration.unit), so this is metadata-driven, not hardcoded.
</%doc>\
<%
    driven = ctx['driven']
    out, vf, jac, held, flow = ('_lr_core_fp', '_lr_core_vf', '_lr_core_jacobian', '_lr_core_constraint', '_lr_vf') if driven else ('_lr_fp', '_lr_vf', '_lr_jacobian', '_lr_constraint', None)
%>\
% if driven:
_lr_core = jnp.array(${ctx['core']})
_lr_rows = ${self.lr_block_rows(ctx['core'], '_lr_weights.shape[0]')}
_lr_core_vf = lambda _x, _w, _p: _lr_vf(_lr_x0.at[_lr_core].set(_x), _w, _p)[_lr_core]
_lr_core_jacobian = lambda _x, _w, _p: _lr_jacobian(_lr_x0.at[_lr_core].set(_x), _w, _p)[jnp.ix_(_lr_rows, _lr_rows)]
% if constraint:
_lr_core_constraint = lambda _x, _w, _p: _lr_constraint(_lr_x0.at[_lr_core].set(_x), _w, _p)
% endif
% endif
% if constraint:
${self.lr_constrained_fixed_point(out, len(ctx['core']), constraint['free_parameter'], held, constraint['target'], vf, jac, flow, dt, n_settle)}\
% else:
${self.lr_fixed_point(out, '_lr_params', vf, jac, dt, n_settle, n_newton, flow=flow)}\
% endif
% if driven:
_lr_fp = _lr_flowed.at[_lr_core].set(_lr_core_fp)
${self.lr_driven_fixed_point(ctx, dt)}\
% endif
_lr_A = _lr_jacobian(_lr_fp, _lr_weights, _lr_params) / ${time_scale}   # per-(model time unit) -> per-second
</%def>\
<%def name="lr_constraint_fn(ctx, name, expr)">\
<%doc>
    A derived-variable expression (e.g. the FIC constraint variable I_E) as a per-node function of (state, network coupling, params) — same structure/symbols as the vector field, but returning the scalar quantity per node. Used to form the constraint residual of a constraint-defined operating point. `expr` is the unfolded sympy expression from linear_response.constraint_expr.
</%doc>\
def ${name}_node(s, c, p_, _i):
${self.lr_node_unpack(ctx)}\
    return ${symbol_code(ctx, expr)}

def ${name}(x, weights, p):
${self.lr_network_inputs(ctx)}\
    return jax.vmap(lambda i: ${name}_node(_X[:, i], _C[:, i], p, i))(jnp.arange(_N))
</%def>\
<%def name="lr_constrained_fixed_point(out, n_sv, free_param, constraint_fn, target, vf, jac, flow, dt, n_settle, n_newton=15)">\
<%doc>
    Constraint-defined operating point (Deco FIC — the paper's fsolve on the steady-state, NOT a stochastic tuning loop). Solve the EXTENDED system for (state, free_param) simultaneously: f(state; theta) = 0                       (n_sv·N deterministic fixed-point equations) constraint(state; theta) - target = 0     (N equations, e.g. I_E = target) by Newton with an autodiff Jacobian (exact, backend-agnostic) — reusing ${vf}/${jac}/${constraint_fn}. Newton starts from a noise-off settle in which the free parameter takes, at every state, the value that meets the constraint there, so the solution lies in the basin the declared initial state flows to, wherever the parameter starts. `flow` is that of all state variables where `vf` holds the core alone, as in lr_fixed_point. Binds `out` (state) and rebinds _lr_params with the solved free_param, so the covariance/psd/fisher below linearise at the tuned operating point with NO change. Vmaps across a parameter sweep (each cell solves in ms).
</%doc>\
_lr_N = _lr_weights.shape[0]
_lr_theta0 = jnp.broadcast_to(jnp.asarray(getattr(_lr_params, '${free_param}')), (_lr_N,))
def _lr_with(_theta):
    return Bunch({**_lr_params, '${free_param}': _theta})
def _lr_held(_st, _theta):
    _off, _slope = jax.jvp(lambda _t: ${constraint_fn}(_st, _lr_weights, _lr_with(_t)) - ${target}, (_theta,), (jnp.ones(_lr_N),))
    return _theta - jnp.where(_slope == 0.0, 0.0, _off / jnp.where(_slope == 0.0, 1.0, _slope))
_lr_held_vf = lambda _x, _w, _p: ${vf}(_x, _w, _lr_with(_lr_held(_x, _lr_theta0)))
% if flow:
_lr_held_flow = lambda _x, _w, _p: ${flow}(_x, _w, _lr_with(_lr_held(_x[_lr_core], _lr_theta0)))
% endif
_lr_held_jacobian = lambda _x, _w, _p: jax.jacobian(lambda _y: _lr_held_vf(_y.reshape(_x.shape), _w, _p).reshape(-1))(_x.reshape(-1))
${self.lr_fixed_point('_lr_s0', '_lr_params', '_lr_held_vf', '_lr_held_jacobian', dt, n_settle, 0, prefix='_lr_c', flow=flow and '_lr_held_flow')}\
def _lr_cresidual(_z):
    _st, _p = _z[:${n_sv} * _lr_N].reshape(${n_sv}, _lr_N), _lr_with(_z[${n_sv} * _lr_N:])
    return jnp.concatenate([${vf}(_st, _lr_weights, _p).reshape(-1), ${constraint_fn}(_st, _lr_weights, _p) - ${target}])
def _lr_cnewton(_carry):
    _z, _, _n = _carry
    _dz = jnp.linalg.solve(jax.jacobian(_lr_cresidual)(_z), _lr_cresidual(_z))
    return _z - _dz, jnp.abs(_dz).max() <= 1e-12 * jnp.abs(_z).max(), _n + 1
_lr_z = jnp.concatenate([_lr_s0.reshape(-1), _lr_held(_lr_s0, _lr_theta0)])
_lr_z = jax.lax.while_loop(lambda _c: ~_c[1] & (_c[2] < ${n_newton}), _lr_cnewton, (_lr_z, False, 0))[0]
${out} = _lr_z[:${n_sv} * _lr_N].reshape(${n_sv}, _lr_N)
_lr_params = _lr_with(_lr_z[${n_sv} * _lr_N:])   # solved free parameter
</%def>\
<%def name="lr_noise_matrix(ctx, sigma)">\
<%doc>
    The noise input matrix Q of the Lyapunov equation. Uniform σ² I when the analysis observation states a σ; otherwise diag(σ_k²) over the state blocks from the noise each state variable DECLARES. The distinction is not cosmetic: a model whose noise enters two of six equations — two gating variables plus a haemodynamic cascade that is driven, not forced — gets noise injected into its haemodynamics under a uniform Q.
</%doc>\
% if sigma is not None or not ctx.get('noise'):
    _Q = (${sigma if sigma is not None else 0.01} ** 2) * jnp.eye(_n)
% else:
    _Q = jnp.diag(jnp.concatenate([jnp.full(_N, _s ** 2) for _s in ${repr(ctx['noise'])}]))
% endif
</%def>\
<%def name="lr_observable(ctx, name, terms)">\
<%doc>
    The observation row H = ∂y/∂x of a declared observable y, per node, scattered into an (N, n_sv·N) matrix the same way the coupling Jacobian is. Lets the linear response be read out through any declared cascade (a BOLD signal, a firing rate) instead of stopping at the state vector — the covariance of y is then H Σ Hᵀ.
</%doc>\
<%
    n_sv, n_cpl, src_k = ctx['n_sv'], ctx['n_cpl'], ctx['src_k']
%>\
def ${name}_hloc(s, c, p_, _i):
${self.lr_node_unpack(ctx)}\
    return jnp.array(${symbol_rows(ctx, terms['Hloc'])[0]})
% if n_cpl:

def ${name}_hcpl(s, c, p_, _i):
${self.lr_node_unpack(ctx)}\
    return jnp.array(${symbol_rows(ctx, terms['Hcpl'])[0]})
% endif

def ${name}(x, weights, p):
${self.lr_network_inputs(ctx)}\
    _Hl = jax.vmap(lambda i: ${name}_hloc(_X[:, i], _C[:, i], p, i))(jnp.arange(_N))
% if n_cpl:
    _Hc = jax.vmap(lambda i: ${name}_hcpl(_X[:, i], _C[:, i], p, i))(jnp.arange(_N))
% endif
    _H = jnp.zeros((_N, ${n_sv} * _N))
% for l in range(n_sv):
    _H = _H.at[:, ${l}*_N:${l+1}*_N].add(jnp.diag(_Hl[:, ${l}]))
% endfor
% for cix in range(n_cpl):
    _H = _H.at[:, ${src_k}*_N:${src_k+1}*_N].add(_Hc[:, ${cix}][:, None] * _W)
% endfor
    return _H
</%def>\
<%def name="lr_lyapunov(ctx, A, Q, ind='    ')">\
<%doc>
    The continuous Lyapunov solve A S + S Aᵀ + Q = 0 by eigendecomposition, S = V M Vᴴ with M = -(V⁻¹QV⁻ᴴ)/(λᵢ+λ̄ⱼ): backend-independent (jnp.linalg.eig/inv), no scipy. Binds the eigenvalues `_lam`, which a caller's Hurwitz guard reads, and the full stationary state covariance `_S`, at the caller's indentation `ind`.

    Where some state variables are only driven, A is block triangular and local to each node in their block R. The core block is then decomposed alone, and the covariances `_X` between the driven part and the core and `_Y` within the driven part follow from the core's, each a Sylvester equation. The eigenvectors of R are not used, since a cascade whose stages decay at one rate has fewer of them than states: `_X` is one small solve per node and eigenvalue of the core, and `_Y` is summed by Smith's doubling, `_Y` = Σ_k Uᵏ C Uᵏᵀ with U the Cayley transform of R, whose terms double at every step.
</%doc>\
<%
    driven = ctx['driven']
    n_d = len(driven)
%>\
% if driven:
${ind}_nodes = ${A}.shape[0] // ${ctx['n_sv']}
${ind}_core = ${self.lr_block_rows(ctx['core'], '_nodes')}
${ind}_driven = ${self.lr_block_rows(driven, '_nodes')}
${ind}_block = lambda _B, _r, _c: _B[jnp.ix_(_r, _c)]
${ind}_lam, _V = jnp.linalg.eig(_block(${A}, _core, _core))
${ind}_Qc = _block(${Q}, _core, _core)
% else:
${ind}_lam, _V = jnp.linalg.eig(${A})
${ind}_Qc = ${Q}
% endif
${ind}_Vi = jnp.linalg.inv(_V)
${ind}_M = -(_Vi @ _Qc.astype(_V.dtype) @ _Vi.conj().T) / (_lam[:, None] + jnp.conj(_lam)[None, :])
${ind}_S = (_V @ _M @ _V.conj().T).real
% if driven:
${ind}_R = jnp.einsum('iaja->aij', _block(${A}, _driven, _driven).reshape(${n_d}, _nodes, ${n_d}, _nodes))
${ind}_mu, _I = jnp.linalg.eigvals(_R), jnp.eye(${n_d})
${ind}_drive = _block(${A}, _driven, _core)
${ind}_X = jnp.einsum('iam->ami', (_drive @ _S).reshape(${n_d}, _nodes, -1) @ _Vi.conj().T)
${ind}_X = -jnp.linalg.solve(_R[:, None] + jnp.conj(_lam)[:, None, None] * _I, _X[..., None])[..., 0]
${ind}_X = (jnp.einsum('ami->iam', _X) @ _V.conj().T).real.reshape(${n_d} * _nodes, -1)
${ind}_Y = _drive @ _X.T
${ind}_Y = (_Y + _Y.T + _block(${Q}, _driven, _driven)).reshape(${n_d}, _nodes, ${n_d}, _nodes)
${ind}_h = 1.0 / jnp.sqrt(jnp.abs(_mu).max() * jnp.abs(_mu.real).min())
${ind}_K = jnp.linalg.inv(_I - _h * _R)
${ind}_through = lambda _B, _C: jnp.einsum('aij,jakb,blk->ialb', _B, _C, _B)
${ind}_Y = jax.lax.while_loop(
${ind}    lambda _c: (jnp.abs(_c[1]).max() > 1e-17) & (_c[2] < 40),
${ind}    lambda _c: (_c[0] + _through(_c[1], _c[0]), _c[1] @ _c[1], _c[2] + 1),
${ind}    (2.0 * _h * _through(_K, _Y), _K @ (_I + _h * _R), 0),
${ind})[0].reshape(${n_d} * _nodes, -1)
${ind}_order = jnp.argsort(jnp.concatenate([_core, _driven]))
${ind}_S = jnp.block([[_S, _X.T], [_X, _Y]])[jnp.ix_(_order, _order)]
${ind}_lam = jnp.concatenate([_lam, _mu.reshape(-1)])
% endif
</%def>\
<%def name="lr_covariance(ctx, name, sigma, return_='covariance', obs_fn=None)">\
<%doc>
    Continuous Lyapunov Σ solve on the shared A (Deco 2014 Fig 5, Eq 24): A Σ + Σ Aᵀ + Q = 0, through lr_lyapunov. Returns the covariance of the DECLARED observable: the first state block by default (Deco's excitatory gating), otherwise H Σ Hᵀ through the observation row. A stationary covariance exists only when A is Hurwitz (all eigenvalues in the left half-plane); past a bifurcation the operating point is unstable, so the result is masked to NaN (jittable guard, survives vmap over a grid) rather than returning a meaningless non-PSD matrix.
</%doc>\
def ${name}(A):
    _n = A.shape[0]; _N = _n // ${ctx['n_sv']}
${self.lr_noise_matrix(ctx, sigma)}\
${self.lr_lyapunov(ctx, 'A', '_Q')}\
% if obs_fn:
    _H = ${obs_fn}(_lr_fp, _lr_weights, _lr_params)
    _P = _H @ _S @ _H.T
% else:
    _P = _S[:_N, :_N]
% endif
    _P = jnp.where(jnp.max(_lam.real) < 0.0, _P, jnp.nan)   # no stationary covariance if A not Hurwitz
% if return_ == 'correlation':
    _d = jnp.sqrt(jnp.diag(_P))          # Pearson correlation of the observable (Deco 'Q')
    return _P / jnp.outer(_d, _d)
% else:
    return _P
% endif
</%def>\
<%def name="lr_psd(ctx, name, sigma, f_lo=0.1, f_hi=50.0, n_freq=128, spacing='log')">\
<%doc>
    Analytic power spectrum on the shared A (Deco 2014 Fig 5, Eq 28). Uniform-Q only: the closed form below is diag(M Q Mᴴ) specialised to Q = σ² I, and it reads the first state block. A per-state Q or a declared observable applies to the covariance, not here. Per excitatory node, Φ_k(ω) = σ² Σ_l |(iωI − A)⁻¹_{kl}|², over a grid of frequencies (Hz) with logarithmic or linear `spacing`. Returns [n_freq, N]. A is already per-second (rescaled at the operating point), so ω = 2πf with f in Hz is consistent.
</%doc>\
def ${name}(A):
    _n = A.shape[0]; _N = _n // ${ctx['n_sv']}
    _freqs = jnp.${'geomspace' if spacing == 'log' else 'linspace'}(${f_lo}, ${f_hi}, ${n_freq})
    _A = A.astype(jnp.complex128)
    _I = jnp.eye(_n, dtype=jnp.complex128)
    def _phi(_f):
        _M = jnp.linalg.inv(1j * (2.0 * jnp.pi * _f) * _I - _A)
        return (${sigma} ** 2) * jnp.sum(jnp.abs(_M[:_N]) ** 2, axis=1)
    _psd = jax.vmap(_phi)(_freqs)
    # Defined only at a stable operating point, so mask past a bifurcation as the covariance guard does.
    return jnp.where(jnp.max(jnp.linalg.eigvals(A).real) < 0.0, _psd, jnp.nan)
</%def>\
<%def name="lr_fisher(ctx, name, stim_var, nodes, sigma, dI_lo, dI_hi, dI_step, vf, jac, time_scale=1.0e-3, dt=0.1, n_settle=200000, n_newton=8, profile_fn=None)">\
<%doc>
    Fisher information vs stimulus intensity (Deco 2014 Fig 6f, Eqs 33-34). Sweeps the stimulus amplitude ΔI on `nodes` (the event's target regions), RE-SETTLING the operating point at each intensity — the one piece the shared covariance/psd do not need, since the stimulus shifts the fixed point. Then FI(ΔI) = μ'ᵀP⁻¹μ' + ½Tr[(P'P⁻¹)²] with μ = the excitatory-mean FP block and P = the excitatory stationary covariance, by finite differences over ΔI. ${vf}/${jac} are the Fisher-specific vector field / Jacobian (the stimulated variable is heterogeneous per-node).
</%doc>\
def ${name}():
    _N = _lr_weights.shape[0]
    _dIs = jnp.arange(${dI_lo}, ${dI_hi} + 0.5 * ${dI_step}, ${dI_step})
    _mask = jnp.zeros(_N).at[jnp.asarray(${nodes})].set(1.0)             # stimulus target nodes
    _base = jnp.broadcast_to(jnp.asarray(getattr(_lr_params, '${stim_var}')), (_N,))
    def _moments(_dI):
        _p = Bunch({**_lr_params, '${stim_var}': _base + _dI * _mask})   # stimulus as per-node input
${self.lr_fixed_point('_fp', '_p', vf, jac, dt, n_settle, n_newton, prefix='_', ind=' ' * 8)}\
        _A = ${jac}(_fp, _lr_weights, _p) / ${time_scale}               # per-second Jacobian at ΔI
        _Qn = (${sigma} ** 2) * jnp.eye(_A.shape[0])
${self.lr_lyapunov(ctx, '_A', '_Qn', ' ' * 8)}\
        _P = _S[:_N, :_N]                                               # excitatory covariance
% if profile_fn:
        return _fp[0], _P, ${profile_fn}(_fp, _lr_weights, _p)          # μ = S_e block, P, evoked profile
% else:
        return _fp[0], _P                                               # μ = S_e block, P
% endif
% if profile_fn:
    _mus, _Ps, _profs = jax.lax.map(_moments, _dIs)                     # each ΔI re-settles (sequential)
% else:
    _mus, _Ps = jax.lax.map(_moments, _dIs)                             # each ΔI re-settles (sequential)
% endif
    _step = _dIs[1] - _dIs[0]
    def _fi(_k):
        _dmu = (_mus[_k + 1] - _mus[_k]) / _step
        _dP = (_Ps[_k + 1] - _Ps[_k]) / _step
        _Pinv = jnp.linalg.pinv(_Ps[_k])
        return _dmu @ _Pinv @ _dmu + 0.5 * jnp.trace((_dP @ _Pinv) @ (_dP @ _Pinv))
% if profile_fn:
    return jax.vmap(_fi)(jnp.arange(_dIs.shape[0] - 1)), _profs
% else:
    return jax.vmap(_fi)(jnp.arange(_dIs.shape[0] - 1))
% endif
</%def>\
<%def name="lr_analysis_block(spec)">\
<%doc>
    Orchestrator: emit the WHOLE linear-response analysis block from a resolved spec. This keeps the code structure AND its orchestration (which partials, in what order, the operating-point choice, the per-observable loop) in the template — Python only RESOLVES the spec (symbols, params, stimulus, constraint) via linear_response._lr_analysis_spec. `spec` fields: ctx, op_constraint, constraint_expr, time_scale, spectrum (whether the eigenvalues or the modes of the Jacobian are read), obs (list of per-observable dicts). Emitted once; every covariance/ psd/fisher observable shares the single operating point (_lr_A / _lr_params).
</%doc>\
<% ctx = spec['ctx'] %>\
_lr_weights = jnp.asarray(state.graph.weights)
_lr_params = state.dynamics
_lr_x0 = jnp.broadcast_to(jnp.reshape(jnp.asarray(state.initial_state.dynamics), (${ctx['n_sv']}, -1)), (${ctx['n_sv']}, _lr_weights.shape[0]))
${self.lr_vf(ctx)}\
${self.lr_jacobian(ctx)}\
% if spec['op_constraint']:
## Deco FIC solves [state, free_param] under the constraint deterministically, rebinding _lr_params with the solved parameter.
${self.lr_constraint_fn(ctx, '_lr_constraint', spec['constraint_expr'])}\
% endif
${self.lr_operating_point(ctx, spec['op_constraint'], dt=spec['settle_dt'], time_scale=spec['time_scale'])}\
% if spec['spectrum'] == 'modes':
_rates, _modes = jnp.linalg.eig(_lr_A)
_leading = jnp.argmax(_rates.real)
% elif spec['spectrum'] == 'rates':
_rates = jnp.linalg.eigvals(_lr_A)
% endif
% for o in spec['obs']:
<% row = '_H_' + o['name'] if o.get('observable_terms') else None %>\
% if row:
${self.lr_observable(ctx, row, o['observable_terms'])}\
% endif
% if o['type'] == 'covariance':
${self.lr_covariance(ctx, '_cov_' + o['name'], o['sigma'], o['return'], obs_fn=row)}\
obs.${o['name']} = _cov_${o['name']}(_lr_A)     # stationary ${o['return']} of ${o.get('observable') or ctx['svs'][0]} (Lyapunov, Eq 24)
% elif o['type'] == 'psd':
${self.lr_psd(ctx, '_psd_' + o['name'], o['sigma'], o['f_lo'], o['f_hi'], o['n_freq'], o['spacing'])}\
obs.${o['name']} = _psd_${o['name']}(_lr_A)     # analytic power spectrum per excitatory node (Eq 28)
% elif o['type'] == 'stability' and o['return'] != 'growth_rate':
% if o['return'] == 'frequency':
obs.${o['name']} = jnp.abs(_rates[_leading].imag) / (2.0 * jnp.pi)     # frequency (Hz) at which the slowest-decaying mode rings
% else:
_row = ${row + '(_lr_fp, _lr_weights, _lr_params)' if row else 'jnp.eye(_lr_weights.shape[0], _modes.shape[0])'}
_mode = _row @ _modes[:, _leading]
_mode = jnp.where(jnp.abs(_mode).max() > jnp.sqrt(jnp.finfo(_row.dtype).eps) * jnp.abs(_row).max(), _mode, 0.0)     # rounding error of an observable that takes no part in the mode
_mode = _mode / jnp.where(jnp.any(_mode != 0.0), _mode[jnp.argmax(jnp.abs(_mode))], 1.0)
obs.${o['name']} = ${'jnp.abs(_mode)' if o['return'] == 'amplitude' else '_mode.real'}     # slowest-decaying mode over the nodes, its largest entry 1
% endif
% elif o['type'] == 'stability':
obs.${o['name']} = jnp.max(_rates.real)     # leading Jacobian eigenvalue at the operating point (<0 = stable branch)
% elif o['type'] == 'fisher':
## Fisher needs the stimulated variable per-node -> its own vector field / Jacobian from fisher_ctx.
${self.lr_vf(o['fisher_ctx'], name='_fvf_' + o['name'])}\
${self.lr_jacobian(o['fisher_ctx'], name='_fjac_' + o['name'])}\
% if o.get('profile_expr') is not None:
${self.lr_constraint_fn(o['fisher_ctx'], '_prof_' + o['name'], o['profile_expr'])}\
${self.lr_fisher(ctx, '_fisher_' + o['name'], o['stim_var'], o['nodes'], o['sigma'], o['dI_lo'], o['dI_hi'], o['dI_step'], '_fvf_' + o['name'], '_fjac_' + o['name'], dt=spec['settle_dt'], time_scale=spec['time_scale'], profile_fn='_prof_' + o['name'])}\
obs.${o['name']}, obs.${o['name']}_profile = _fisher_${o['name']}()     # FI over the ΔI sweep (Eqs 33-34) + settled ${o['profile']} per node at each ΔI
% else:
${self.lr_fisher(ctx, '_fisher_' + o['name'], o['stim_var'], o['nodes'], o['sigma'], o['dI_lo'], o['dI_hi'], o['dI_step'], '_fvf_' + o['name'], '_fjac_' + o['name'], dt=spec['settle_dt'], time_scale=spec['time_scale'])}\
obs.${o['name']} = _fisher_${o['name']}()     # Fisher information over the ΔI sweep (Eqs 33-34)
% endif
% endif
% endfor
</%def>\
