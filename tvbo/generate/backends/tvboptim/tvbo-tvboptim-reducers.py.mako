# -*- coding: utf-8 -*-
<%doc>
The streaming reducers of a tvboptim program, each a factory `_reduction_<observation>` of the triple (init, update, finalize) that folds the blocks of a run, laid out from what `tvbo.generate.backends.tvboptim.program.reducers.reducer` resolves. A reducer never holds the trajectory: `skip` is the number of leading steps, the settle, it advances over without folding.
</%doc>
<%def name="reducer(r)">\
% if r.form == 'convolution':
${convolution(r)}\
% elif r.form == 'stride':
${stride(r)}\
% elif r.form == 'comoment':
${comoment(r)}\
% elif r.form == 'run':
${run(r)}\
% elif r.form == 'wave':
${wave(r)}\
% else:
${observer(r)}\
% endif
</%def>\
<%def name="comoment(r)">\
<%doc>
    Cumulative co-moment FC reducer (a compute_fc pipeline marked reduce: streaming). Folds the whole post-transient window as a Welford co-moment (add-only, NO eviction — cumulative, not a sliding window), then reads the zero-diagonal Pearson correlation at finalize. Matrix-valued state: `comoment` is (n, n), `mean` is (n,), `count` a scalar. The Pearson `emit` is the declarative windowed_fc recipe already lowered to this backend (utils._resolve_fc_stream via resolve_streaming_reducer). A block folds in whole, not sample by sample: its accepted rows' mean and centred co-moment (one matmul) merge into the running state by the pairwise Welford update (Chan, Golub & LeVeque 1979), the batched form of the recipe's per-sample `add`. Per sample that is an O(n^2) outer product plus two O(n^2) selects, which on a 379-node network cost more than the integration step itself; per block it is one BLAS product. Equal to compute_fc(source, skip_t) to f64 rounding; the compute_fc skip_t adds to the transient `skip` so the same leading samples are dropped.
</%doc>\
def _reduction_${r.name}(s_var=${r.column}, dt=${r.dt}, skip=0, progress=False, settle=None, memory=None):
    # progress, settle and memory are accepted and ignored, so every reducer factory shares one call site: only a reducer with memory (a kernel's ring, a monitor observer's states) has history to warm or carry.
    _skip = skip + ${r.dropped}
    def _init(template, n_steps):
        n = template.shape[-1]
        return (${r.initial}, jnp.array(0))
    def _update(acc, block):
        ${r.states}, _gstep = acc
        x = block[:, s_var, :]
        # Only rows past `skip` are folded, since a running correlation must not see the dropped leading samples.
        _accept = (_gstep + jnp.arange(x.shape[0])) >= _skip
        _w = _accept.astype(x.dtype)[:, None]
        _m = jnp.sum(_accept)
        _mf = _m.astype(x.dtype)
        _block_mean = jnp.sum(_w * x, axis=0) / jnp.maximum(_mf, 1.0)
        _xc = (x - _block_mean) * _w
        _n1 = (count + _m).astype(x.dtype)
        _delta = _block_mean - mean
        mean = mean + _delta * _mf / jnp.maximum(_n1, 1.0)
        comoment = comoment + _xc.T @ _xc + jnp.outer(_delta, _delta) * (count.astype(x.dtype) * _mf / jnp.maximum(_n1, 1.0))
        count = count + _m
        return (${r.states}, _gstep + x.shape[0])
    def _finalize(acc):
        ${r.states}, _gstep = acc
        return ${r.output}
    return (_init, _update, _finalize)
</%def>\
<%def name="run(r)">\
<%doc>
    A reducer recipe read out once over the run (`emit_kind: run`), such as the phase locking value. Its `add` folds one sample of the source at a time, every sample from the transient `skip` on, and its `emit` is read out at finalize, so the carry is the recipe's state and never a trajectory. Every state starts at zero in the shape `add` gives it from a zero scalar, which `jax.eval_shape` finds without computing anything, so a node-by-node accumulator needs no declared shape.
</%doc>\
def _reduction_${r.name}(s_var=${r.column}, dt=${r.dt}, skip=0, progress=False, settle=None, memory=None):
    # progress, settle and memory are accepted and ignored, so every reducer factory shares one call site: only a reducer with memory (a kernel's ring, a monitor observer's states) has history to warm or carry.
    def _add(${r.states}, v):
% for _lhs, _rhs in r.add:
        ${_lhs} = ${_rhs}
% endfor
        return (${r.states},)
    def _init(template, n_steps):
        _zero = jnp.zeros((), template.dtype)
        _shapes = jax.eval_shape(_add, *[_zero] * ${r.n_states}, template[s_var])
        return (*[jnp.zeros(_s.shape, _s.dtype) for _s in _shapes], jnp.array(0))
    def _update(carry, block):
        def _step(state, row):
            *_folded, _gstep = state
            _added = _add(*_folded, row[s_var])
            _folded = [jnp.where(_gstep >= skip, _new, _old) for _new, _old in zip(_added, _folded)]
            return (*_folded, _gstep + 1), None
        return jax.lax.scan(_step, carry, block)[0]
    def _finalize(carry):
        ${r.states}, _gstep = carry
        return ${r.output}
    return (_init, _update, _finalize)
</%def>\
<%def name="convolution(r)">\
<%doc>
    Streaming HRF-Volterra BOLD reducer (Observation.reduce == 'streaming'). Recasts the post-scan bold pipeline (HRF kernel -> stride decimation -> prepend downsampled transient -> 'valid' HRF convolution -> Volterra scaling -> subsample at the TR) as a block reducer: a downsampled-history ring buffer folds each integration block, and strided_convolve (a backend-abstracted printer primitive) evaluates the 'valid' convolution ONLY at the TR boundaries, so the full trajectory is never held. The portable array ops (subsample / concatenate / strided_convolve / Volterra scaling) are rendered via render_expression; the ring/buffer scaffolding is the backend template's concern, exactly as the recurrence reducer mixes jax.lax.scan with printed exprs. Byte-identical to the materialised pipeline to f64 rounding (strided_convolve is ~1e-12 vs the FFT fftconvolve). The declared settle is the head of the same window, so the ring warms on real signal and the settle's own BOLD samples are dropped at finalize.

    The TR grid is anchored to MEASUREMENT: sample m covers `(skip + m*_ds*_tr, skip + (m+1)*_ds*_tr]` whatever the settle is, so a recipe never has to move its `transient_time` to suit the reducer. Two static offsets carry that -- the decimation phase, and `_phase` extra ring rows that shift the strided convolution's own grid by the part of a TR the settle leaves over. Both are zero where the settle spans whole BOLD periods, which is the only case codegen used to accept, so nothing already streaming moves.
</%doc>\
_warmup_${r.name} = ${r.warmup_steps}
"""Raw integration steps of history this reducer's 'valid' convolution consumes before its first sample.

Module level, and a literal rather than a shape read off the kernel, because a caller has to know it before anything is built: it is what a settle scan's trajectory is trimmed to, so warming the ring costs the kernel's support rather than the whole settle. Read from the generator's own `time_range` in time, so it is the same span whatever grid the kernel is sampled on.
"""


def _reduction_${r.name}(s_var=${r.column}, dt=${r.dt}, skip=0, progress=False, settle=None, memory=None):
    _kernel = ${r.kernel}   # HRF kernel array [K] (the pipeline's kernel function)
    _K = _kernel.shape[0]
    _ds = ${r.every}          # decimation stride (raw integration steps / downsampled sample)
    _tr = ${r.reported_every}         # TR stride (downsampled samples / BOLD sample)
    _off, _ds_skip = _measured_grid(skip, _ds)
    # The settle the TR grid has to clear, and the leading BOLD samples that lie inside it. `_phase` rows of ring beyond the kernel shift the strided convolution onto the measured grid, so the first reported sample ends one whole TR after t=0.
    _phase = (-_ds_skip) % _tr
    _skip_bold = -(-_ds_skip // _tr)
    if memory is not None and (settle is not None or skip):
        raise ValueError("a reducer was given a carried ring together with a settle or a skip; the ring already holds the history before this window, so either would be folded in twice. Pass one.")
    def _init(template, n_steps):
        n = template.shape[-1]
        _n_ds = len(range(_off, n_steps, _ds))        # downsampled samples over the run
        _n_bold = (_n_ds + _phase) // _tr             # BOLD samples at TR boundaries
        _ring0 = _warm_ring(settle, skip, s_var, _ds, _K + _phase, n) if memory is None else memory
        return (_ring0, jnp.zeros((_n_bold, n)), jnp.array(0))
    def _update(acc, block):
        _ring, _bold, _ds_count = acc
        _block_voi = block[:, s_var, :]                     # source column -> [block_len, n]
        _block_ds = ${r.decimated}      # SubSampling decimation
        _m_b = _block_ds.shape[0]
        _signal = ${r.joined}          # [_K + _phase + m_b, n]
        _conv = ${r.convolved}  # 'valid' conv at TR boundaries
        # The pipeline's own Volterra step over the convolution, emitted as the materialised monitor emits it, where the pipeline declares one.
        _samples = ${r.scaled}
        _start = _ds_count // _tr
        _bold = jax.lax.dynamic_update_slice(_bold, _samples, (_start, 0))
        _ring = _signal[-(_K + _phase):]
        _ds_next = _ds_count + _m_b
        if progress:
            # Fires from inside the compiled scan so a long fold streams live; the plain-bool guard keeps a vmapped grid from flooding.
            _done = _ds_next // _tr
            _ntot = _bold.shape[0]
            _every = jnp.maximum(1, _ntot // 50)
            jax.lax.cond(
                (_done // _every) > ((_ds_count // _tr) // _every),
                lambda: jax.debug.print("  post-eval: streamed {}/{} BOLD samples", _done, _ntot),
                lambda: None,
            )
        return (_ring, _bold, _ds_next)
    def _finalize(acc):
        _ring, _bold, _ds_count = acc
        return _bold[_skip_bold:]
    return (_init, _update, _finalize)
</%def>\
<%def name="stride(r)">\
<%doc>
    Streaming stride reducer (Observation.reduce == 'streaming' over a pure decimation pipeline). Keeps every _ds-th sample of the source column and writes it straight into a preallocated buffer, so a run that reports 1/_ds of its samples never materialises the other (_ds - 1)/_ds. Bit-identical to the materialised SubSampling: the kept samples are the same samples. Block boundaries are multiples of _ds (streaming_post_eval_plan), so a block's local decimation grid is the global one and the write slot is exact.

    The grid is anchored to MEASUREMENT, not to the scan: sample m covers the steps `(skip + m*_ds, skip + (m+1)*_ds]` and is taken at the last of them, so the decimation phase is `(skip - 1) % _ds` rather than `_ds - 1`. Where the settle spans whole periods the two coincide and nothing moves; where it does not, this is what keeps a reported timestamp from carrying a fractional-period offset that changes whenever `transient_time` does.
</%doc>\
def _reduction_${r.name}(s_var=${r.column}, dt=${r.dt}, skip=0, progress=False, settle=None, memory=None):
    # progress, settle and memory are accepted and ignored, so every reducer factory shares one call site: only a reducer with memory (a kernel's ring, a monitor observer's states) has history to warm or carry.
    _ds = ${r.every}           # decimation stride (integration steps per kept sample)
    _off, _skip_n = _measured_grid(skip, _ds)
    def _init(template, n_steps):
        n = template.shape[-1]
        return (jnp.zeros((len(range(_off, n_steps, _ds)), n)), jnp.array(0))
    def _update(acc, block):
        _out, _count = acc
        _block_voi = block[:, s_var, :]
        _samples = ${r.decimated}
        _out = jax.lax.dynamic_update_slice(_out, _samples, (_count // _ds, 0))
        return (_out, _count + block.shape[0])
    def _finalize(acc):
        _out, _count = acc
        return _out[_skip_n:]
    return (_init, _update, _finalize)
</%def>\
<%def name="constants(r)">\
% if r.constants:
    # Bound by name in the closure the init/update/finalize triple shares: a literal inlines, a sourced operator is read once so a large array never enters this source.
% for name, value in r.constants:
    ${name} = ${value}
% endfor
% endif
% for name, arguments, body in r.functions:
    def ${name}(${arguments}):
        return ${body}
% endfor
</%def>\
<%def name="derive(steps, ind)">\
<%doc>
    The variables an observer derives in a step. A permutation surrogate evaluates its statistic again under each row of the permutation table and is the share of permutations at or beyond the observed value: per element, or, reduced over its elements to the largest of each permutation, against the family-wise null of Westfall and Young.
</%doc>\
% for step in steps:
% if step.surrogate:
${ind}def _surrstat_${step.name}(${step.surrogate.permuted}):
${ind}    return ${step.value}
${ind}_obs_${step.name} = ${step.surrogate.observed}
${ind}_null_${step.name} = jax.vmap(_surrstat_${step.name})(${step.surrogate.permuted}[${step.surrogate.permutations}])
% if step.surrogate.over_family:
${ind}_null_${step.name} = jnp.${step.surrogate.over_family}(_null_${step.name}, axis=tuple(range(1, _null_${step.name}.ndim)))
${ind}${step.name} = jnp.mean((_null_${step.name}.reshape((-1,) + (1,) * _obs_${step.name}.ndim) ${step.surrogate.compared} _obs_${step.name}[None]) * 1.0, axis=0)
% else:
${ind}${step.name} = jnp.mean((_null_${step.name} ${step.surrogate.compared} _obs_${step.name}) * 1.0, axis=0)
% endif
% else:
${ind}${step.name} = ${step.value}
% endif
% endfor
</%def>\
<%def name="advance(states, ind)">\
% for state in states:
${ind}_new_${state.name} = ${state.advanced}
% endfor
</%def>\
<%def name="observer(r)">\
<%doc>
    A dynamics observer, in one of three forms: `median` counts its output of every step in the bins of a histogram and reads the middle of it, `monitor` emits its output every period into a series, and `recurrence` folds the run into one value.
</%doc>\
def _reduction_${r.name}(s_var=${r.column}, dt=${r.dt}, skip=0, progress=False, settle=None, memory=None):
    # progress and settle are accepted and ignored; `memory` is the observer state a monitor carries from the window before this one (monitor form only), see the monitor class's `carry_warmup`.
% if r.observer_step is not None:
    dt = ${repr(r.observer_step)}  # the observer's own step, which its equations read as `dt`
% endif
${constants(r)}\
% if r.derived_constants:
    # Bound once rather than per step, as they cannot depend on a state or the observed signal.
% for name, value in r.derived_constants:
    ${name} = ${value}
% endfor
% endif
% if r.form == 'median':
    # A per-node histogram folded into the carry gives the 0.5 quantile at finalize in O(bins) memory, which a running sum cannot.
    _hlo, _hhi, _hbins = ${r.histogram['lo']}, ${r.histogram['hi']}, ${r.histogram['bins']}
    _hbw = (_hhi - _hlo) / _hbins
    def _init(template, n_steps):
        n = template.shape[-1]
        return (${''.join(state.initial + ', ' for state in r.states if not state.accumulates)}jnp.zeros((_hbins, n)), jnp.array(0))
    def _update(acc, block):
        def _step(carry, s_row):
            ${''.join(state.name + ', ' for state in r.states if not state.accumulates)}_counts, _gstep = carry
            ${r.source} = s_row[s_var]
            _accumulate = _gstep ${r.accepted} skip
${derive(r.steps, ' ' * 12)}\
            _q_step = ${r.output}
            _b = jnp.clip(((_q_step - _hlo) / _hbw).astype(jnp.int32), 0, _hbins - 1)
            _counts = _counts.at[_b, jnp.arange(_counts.shape[1])].add(jnp.where(_accumulate, 1.0, 0.0))
${advance([state for state in r.states if not state.accumulates], ' ' * 12)}\
            return (${''.join('_new_' + state.name + ', ' for state in r.states if not state.accumulates)}_counts, _gstep + 1), None
        return jax.lax.scan(_step, acc, block)[0]
    def _finalize(acc):
        ${''.join(state.name + ', ' for state in r.states if not state.accumulates)}_counts, _gstep = acc
        _total = _counts.sum(0)
        _cum = jnp.cumsum(_counts, 0)
        _target = _total * 0.5   # median = 0.5 quantile
        _bi = jnp.clip(jnp.sum(_cum < _target[None, :], axis=0), 0, _hbins - 1)
        _cb = jnp.where(_bi > 0, jnp.take_along_axis(_cum, jnp.maximum(_bi - 1, 0)[None, :], 0)[0], 0.0)
        _frac = (_target - _cb) / jnp.maximum(jnp.take_along_axis(_counts, _bi[None, :], 0)[0], 1.0)
        return _hlo + (_bi + _frac) * _hbw
    return (_init, _update, _finalize)
% elif r.form == 'monitor':
    # Monitor form (Observation.period): emit the observer's output every _period steps into a preallocated series; states advance every step and `skip` drops the leading transient samples at finalize.
    _period = ${r.observer_period}   # observer steps per emitted sample
    _every = ${r.period_steps}   # integration steps per emitted sample
    if memory is not None and skip:
        raise ValueError("a monitor reducer was given carried states together with a skip; the states already hold the history before this window, so the settle would be folded in twice. Pass one.")
    def _step(carry, s_row):
        ${''.join(state.name + ', ' for state in r.states)}${"_emit, " if r.output_per_step else ""}= carry
        ${r.source} = s_row[s_var]
${derive(r.steps, ' ' * 8)}\
${advance(r.states, ' ' * 8)}\
% if r.output_per_step:
        # readout evaluated from the advanced state each step, carried in one slot (per-step values never stacked)
% if r.states:
        ${', '.join(state.name for state in r.states)} = ${', '.join('_new_' + state.name for state in r.states)}
% endif
        return (${''.join(state.name + ', ' for state in r.states)}${r.output},), None
% else:
        return (${', '.join('_new_' + state.name for state in r.states)},), None
% endif
    def _chunk(carry, rows):
% if r.output_per_step and not r.states:
        carry = _step(carry, rows[-1])[0]   # without states a sample depends on its own step alone
% else:
        carry = jax.lax.scan(_step, carry, rows)[0]
% endif
% if r.output_per_step:
        return carry, carry[-1]
% else:
        # readout is a function of the states alone: evaluated once per emitted sample, not per step
        ${', '.join(state.name for state in r.states)}, = carry
        return carry, ${r.output}
% endif
    def _init(template, n_steps):
        if memory is None:
            n = template.shape[-1]
            _st = (${''.join(state.initial + ', ' for state in r.states)})
% if r.output_per_step:
            # one step traced from a scalar placeholder gives the slot the shape and dtype of the output itself
            _slot = jax.eval_shape(_step, (*_st, jnp.zeros(())), template)[0][-1]
            _st = (*_st, jnp.zeros(_slot.shape, _slot.dtype))
% endif
        else:
            _st = tuple(memory)
% if r.output_per_step:
        _sample = _st[-1]   # a sample is the carried output slot
% else:
        _sample = jax.eval_shape(_chunk, _st, template[None])[1]   # one emitted sample, whatever shape the output has
% endif
        return (*_st, jnp.zeros((n_steps // _every, *_sample.shape), _sample.dtype), jnp.array(0))
    def _update(acc, block):
        *_st, _out, _count = acc
% if r.substeps > 1:
        block = jnp.repeat(block, ${r.substeps}, axis=0)   # each integration step's input, once per observer step inside it
% elif r.stride > 1:
        block = block[${r.stride} - 1::${r.stride}]   # one input per observer step, the last of the integration steps it spans, as tvboptim's BalloonWindkesselBold takes it
% endif
        _n_full, _rem = divmod(block.shape[0], _period)
        if _rem and _n_full:
            # a block longer than one period must be a whole number of periods, else its samples shift off the global grid; a sub-period block is the final tail (handled below)
            raise ValueError(
                f"monitor reducer: a {block.shape[0]}-step block is not a whole number of "
                f"{_period}-step emission periods; size blocks from period_in_steps.")
        _chunks = block[:_n_full * _period].reshape(_n_full, _period, *block.shape[1:])
        _st, _samples = jax.lax.scan(_chunk, tuple(_st), _chunks)
        _out = jax.lax.dynamic_update_slice(_out, _samples, (_count, *(0,) * (_out.ndim - 1)))
        if _rem:
            # A short tail block emits nothing; its steps still advance the observer.
            _st = jax.lax.scan(_step, _st, block[_n_full * _period:])[0]
        return (*_st, _out, _count + _n_full)
    def _finalize(acc):
        return acc[-2][skip // _every:]   # the sample buffer, past the transient
    return (_init, _update, _finalize)
% else:
    def _step(carry, s_row):
        ${', '.join(state.name for state in r.states)}, _count, _gstep${', _from' if r.tail else ''} = carry
        ${r.source} = s_row[s_var]
        _accumulate = ${f'(_gstep {r.accepted} skip) & (_gstep >= _from)' if r.tail else f'_gstep {r.accepted} skip'}
${derive(r.steps, ' ' * 8)}\
${advance(r.states, ' ' * 8)}\
% for state in r.states:
% if state.accumulates:
        _new_${state.name} = jnp.where(_accumulate, _new_${state.name}, ${state.name})
% endif
% endfor
        _count = _count + jnp.where(_accumulate, 1, 0)
        return (${', '.join('_new_' + state.name for state in r.states)}, _count, _gstep + 1${', _from' if r.tail else ''}), None
    def _init(template, n_steps):
% if r.output_only:
        # the running sum takes the shape of the output it sums, read from one step traced from a scalar
        _traced = jax.eval_shape(_step, (jnp.zeros(()), jnp.array(0), jnp.array(0)${f', jnp.maximum(jnp.array(n_steps) - {r.tail}, 0)' if r.tail else ''}), template)[0][0]
        return (jnp.zeros(_traced.shape), jnp.array(0), jnp.array(0)${f', jnp.maximum(jnp.array(n_steps) - {r.tail}, 0)' if r.tail else ''})
% else:
        n = template.shape[-1]
        return (${', '.join(state.initial for state in r.states)}, jnp.array(0), jnp.array(0)${f', jnp.maximum(jnp.array(n_steps) - {r.tail}, 0)' if r.tail else ''})
% endif
    def _update(acc, block):
        return jax.lax.scan(_step, acc, block)[0]
    def _finalize(acc):
        ${', '.join(state.name for state in r.states)}, count, _gstep${', _from' if r.tail else ''} = acc
        return ${r.output}
    return (_init, _update, _finalize)
% endif
</%def>\
<%def name="wave(r)">\
<%doc>
    Grouped wave-metrics reducer (Observation whose value collapses BOTH time and the node axis into per-group scalars — the cortical wave detector: proportion_waves, proportion_directed, rho per hemisphere). Unlike the per-node recurrence, the output is keyed by (group, metric), not node, so it cannot come from `template.shape[-1]`. The heavy per-emitted-step math (gradient → angular-similarity → surrogate → HHD → correlation) is the chain of derived variables the other observers use, the permutation surrogate included, and produces one (n_groups,) vector per named output (`corr`, `wave_present`, `sig_corr`). Only the outer carry is bespoke: a monitor-style (n_ds, n_groups) buffer per output (n_ds is the downsampled sample count — small, so buffering is cheap and duration is never materialised at node resolution), reduced at finalize to the three metrics via exact masked statistics (`nanmedian` over wave-present samples is Koller's rho, no binning). One block per grid cell; blocks are period-aligned (streaming_post_eval_plan), matching the stride reducer. PROPAGATION GATE (emitted iff the partition declares `propagation`, resolved into `r.gate`): a standing field passes a per-frame wave test yet does not travel, so the carry also holds a running O(elements) post-transient sum of the declared per-element unit `direction` components, and finalize zeroes a group's proportion_waves when its `mask`-weighted direction dispersion mean(1-|time-mean dir|) falls below `min_dispersion`. A partition without the gate emits the plain reducer.
</%doc>\
def _reduction_${r.name}(s_var=${r.column}, dt=${r.dt}, skip=0, progress=False, settle=None, memory=None):
    # progress, settle and memory are accepted and ignored, so every reducer factory shares one call site: only a reducer with memory (a kernel's ring, a monitor observer's states) has history to warm or carry.
${constants(r)}\
    _period = ${r.period_steps}
% if r.per_group:
    # The per-timestep body is written once for a single group and vmapped over the partition axis, so the surrogate stays a per-vertex max-T inside the vmap.
    def _detect(${', '.join([r.source, *r.per_group['over']])}):
${derive(r.steps, ' ' * 8)}\
        return ${r.outputs}
    def _sample(_theta_all):
        ${r.source}_g = _theta_all[${r.per_group['gather']}]   # (n_groups, nv) per-group vertex gather
        return jax.vmap(_detect, in_axes=(0,) * ${1 + len(r.per_group['over'])})(${r.source}_g, ${', '.join(r.per_group['over'])})
% else:
    def _sample(${r.source}):
        # One downsampled sample gives (n_groups,) per named output, an already group-batched body producing it directly.
${derive(r.steps, ' ' * 8)}\
        return ${r.outputs}
% endif
    def _init(template, n_steps):
        _n_ds = len(range(_period - 1, n_steps, _period))
        _z = jnp.zeros((_n_ds, ${r.n_groups}))
% if r.gate:
        return (_z, _z, _z, jnp.array(0), jnp.zeros((${r.n_groups}, ${r.n_directions}, ${r.gate['mask']}.shape[-1])), jnp.array(0.0))
% else:
        return (_z, _z, _z, jnp.array(0))
% endif
    def _update(acc, block):
% if r.gate:
        _corr_buf, _wave_buf, _sig_buf, _count, _dir, _dcnt = acc
% else:
        _corr_buf, _wave_buf, _sig_buf, _count = acc
% endif
        if block.shape[0] % _period:
            # A partial period shifts the block's samples off the global grid and drifts the write row.
            raise ValueError(
                f"wave reducer: a {block.shape[0]}-step block is not a whole number of "
                f"{_period}-step downsample periods; size streaming blocks from period_in_steps.")
        _theta = block[_period - 1 :: _period, s_var, :]        # downsample to (_m, n)
% if r.gate:
        _c, _w, _s, ${r.directions} = jax.vmap(_sample)(_theta)   # scalars (_m, G); unit direction components (_m, G, n_elements)
% else:
        _c, _w, _s = jax.vmap(_sample)(_theta)                  # batched update over the block's frames; block_size bounds the batch (tvboptim's native per-block fold)
% endif
        _row = _count // _period
        _corr_buf = jax.lax.dynamic_update_slice(_corr_buf, _c, (_row, 0))
        _wave_buf = jax.lax.dynamic_update_slice(_wave_buf, _w, (_row, 0))
        _sig_buf = jax.lax.dynamic_update_slice(_sig_buf, _s, (_row, 0))
% if r.gate:
        # running post-transient sum of the per-element unit direction (O(elements), no per-frame buffer)
        _keepm = (_row + jnp.arange(_theta.shape[0]) >= (skip // _period)).astype(_p0.dtype)
        _dir = _dir + jnp.sum(_keepm[:, None, None, None] * jnp.stack([${r.directions}], axis=2), axis=0)
        _dcnt = _dcnt + jnp.sum(_keepm)
        return (_corr_buf, _wave_buf, _sig_buf, _count + block.shape[0], _dir, _dcnt)
% else:
        return (_corr_buf, _wave_buf, _sig_buf, _count + block.shape[0])
% endif
    def _finalize(acc):
% if r.gate:
        _corr_buf, _wave_buf, _sig_buf, _count, _dir, _dcnt = acc
% else:
        _corr_buf, _wave_buf, _sig_buf, _count = acc
% endif
        _keep = skip // _period                                 # drop the transient samples
        _corr_buf, _wave_buf, _sig_buf = _corr_buf[_keep:], _wave_buf[_keep:], _sig_buf[_keep:]
        _nw = _wave_buf.sum(0)                                   # (n_groups,) wave-present count
% if r.gate:
        # propagation gate: mask-weighted direction dispersion below the declared minimum -> zero wave count
        _Rf = jnp.linalg.norm(_dir / jnp.maximum(_dcnt, 1.0), axis=1)                       # (G, n_elements)
        _dd = jnp.sum(${r.gate['mask']} * (1.0 - _Rf), axis=1) / jnp.sum(${r.gate['mask']}, axis=1)
        _nw = jnp.where(_dd >= ${repr(r.gate['min_dispersion'])}, _nw, 0.0)              # standing -> no traveling waves
% endif
        _pw = _nw / _wave_buf.shape[0]                           # proportion of waves
        _pd = jnp.where(_nw > 0, (_sig_buf * _wave_buf).sum(0) / _nw, jnp.nan)  # proportion directed
% if r.gate:
        _rho = jnp.where(_nw > 0, jnp.nanmedian(jnp.where(_wave_buf > 0, _corr_buf, jnp.nan), axis=0), jnp.nan)
% else:
        _rho = jnp.nanmedian(jnp.where(_wave_buf > 0, _corr_buf, jnp.nan), axis=0)  # exact masked median
% endif
        return jnp.stack([_pw, _pd, _rho], axis=-1)             # (n_groups, metric=3)
    return (_init, _update, _finalize)
</%def>\
<%def name="clock_helpers()">\
def _measured_grid(skip, period):
    """Where an output grid anchored to MEASUREMENT falls on a buffer written from the scan.

    A streaming reducer folds one window whose leading ``skip`` steps are the declared settle, and reports a series over what follows. Sample m of that series covers the steps ``(skip + m*period, skip + (m+1)*period]`` and is stamped at the last of them, so the grid it sits on is the measured one: its phase is ``(skip - 1) % period``, and it coincides with the scan-anchored phase ``period - 1`` exactly when the settle spans whole periods.

    Anchoring here rather than requiring alignment is what lets a recipe declare its own settle: a settle that is not a whole number of output samples used to offset every reported timestamp by a fraction of a period, silently, and had to be refused. Returns the grid's phase in integration steps and the number of its samples that fall inside the settle -- the latter rounded up, because a sample straddling t=0 covers settle as well as measurement and belongs to neither window.
    """
    return (skip - 1) % period, -(-skip // period)


def _warmed(monitor, settle):
    """A monitor warmed on the settle that ran before its window, for a caller that integrated the two as separate scans.

    A kernel observation convolves against its own past, so what it reports over the first support-length of its window is decided by what preceded that window. Where the settle is the head of the same scan the monitor eats it in-band and needs nothing from anyone. Where the settle is a scan of its own, that past exists but is not in the window the monitor is handed, and the convolution opens on zeros instead — the same shape, finite throughout, correctly stamped, and wrong by the whole warm-up. Measured on RWW's HRF: the first 20 TRs, which is exactly the kernel's 20000 ms support, out by up to 29%.

    Continuity here is a fact and not a coincidence: the measured window continues the settle step for step, so the settle's tail IS the signal the kernel would have convolved against had the two been one scan. That is what separates this caller from a tuning loop, which is handed successive short windows it does not continue and must carry its warm-up from the window before it instead — the distinction ``carry_warmup`` exists to keep, and the reason a settle is a legitimate source here where a handed-over ``history=`` was not.

    A monitor whose pipeline has no kernel carries no ``carry_warmup`` and is returned untouched, as is any monitor when there is no settle to warm on.
    """
    if settle is None or not hasattr(monitor, "carry_warmup"):
        return monitor
    return monitor.carry_warmup(settle)


def _kept_variable_names(result, voi, pattern="{name}"):
    """The names of the variables *voi* selects from *result*, each written through *pattern*, which a monitor whose output keeps tvboptim's ``[time, variable, node]`` layout reports as its ``variable_names``; None when *result* names none.

    *voi* is a slice, an index, a sequence or array of indices, or a boolean mask with one entry per variable; one that selects nothing *result* holds, or a mask of another length, raises.
    """
    names = getattr(result, "variable_names", None)
    if names is None:
        return None
    names = tuple(names)
    picked = range(len(names))[voi] if isinstance(voi, slice) else voi.tolist() if hasattr(voi, "tolist") else voi
    picked = [kept.tolist() if hasattr(kept, "tolist") else kept for kept in (picked if isinstance(picked, (list, tuple, range)) else [picked])]
    if picked and all(isinstance(kept, bool) for kept in picked):
        if len(picked) != len(names):
            raise ValueError(f"a mask of {len(picked)} entries cannot select from the {len(names)} variables {names}.")
        picked = [index for index, kept in enumerate(picked) if kept]
    return tuple(pattern.format(name=names[index]) for index in picked)


def _without(monitor, *fields):
    """A copy of *monitor* whose *fields* hold None: the one place a monitor's memory is dropped, which every generated `cold` calls with the fields its class carries."""
    return eqx.tree_at(lambda _m: tuple(getattr(_m, _f) for _f in fields), monitor, (None,) * len(fields), is_leaf=lambda _x: _x is None)


@jax.jit
def _traced_call(monitor, result):
    """``monitor(result)`` traced under ``jax.jit`` with the monitor as an input, as a fit carries it, so a forward value is bit for bit the value the same monitor gives inside a fit and a second run reuses the compiled program."""
    return monitor(result)


def _warm_ring(settle, skip, s_var, ds, rows, n):
    """The decimated tail of a settle that ran before the measured window, as a ring a 'valid' convolution starts full.

    A kernel-bearing reducer reports its first sample only once it holds `rows` decimated samples of history. Started cold that history is zeros, and every sample inside the kernel's support is wrong by the whole of it -- 28.77% on the first 20 s of an RWW BOLD run, which is exactly the kernel's own length. Decimation takes the last raw step of each bin, so row j sits `(rows - 1 - j) * ds` steps before the measured window opens and the last row is the step immediately before it. A settle too short to supply them all leaves the earliest rows zero, which is the cold answer for precisely the span no settle covered.
    """
    if settle is None:
        return jnp.zeros((rows, n))
    if skip:
        # The two ways of supplying the settle are exclusive: `skip` says it is the head of the window being folded, `settle` that it is a scan of its own. Both means the same signal warms the ring and is folded again, so every reported sample carries the settle twice — the same shape, finite, correctly stamped, and wrong.
        raise ValueError(
            f"a reducer was given both skip={skip} and a settle to warm on. skip means the settle is "
            "the head of the window being folded; settle means it ran as a separate scan. Pass one."
        )
    _tail = settle[:, s_var, :]
    _need = (rows - 1) * ds + 1
    _short = _need - _tail.shape[0]
    if _short > 0:
        _tail = jnp.concatenate([jnp.zeros((_short, n), _tail.dtype), _tail])
    return _tail[-_need:][::ds]
</%def>\
