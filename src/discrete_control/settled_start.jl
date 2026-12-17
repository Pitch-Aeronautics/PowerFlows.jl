# ── A settled start: regulate from the positions as they stand, without the ramp ────────────────
# `_control_continuation!` ramps a sigmoid law's steepness over seven stages from wherever the
# devices are. On a network solved once with its controls (a base case), and then changed (a load
# step, a branch out), most banded devices are still inside their bands and are held from the
# first pass; the cost of the ramp is set by the slowest device still moving, so a change that
# pushes one tap out of its band costs as many inner solves as the base did. `settle_controls!`
# does instead what the ramp ends with, from the positions as they stand: latch every banded device
# the change pushed out, walk it to its first position inside (the band settle), and bring the
# continuous devices that hold a setpoint onto it (the exact finish). It then checks the answer
# strictly and reports `:settled` or, where it cannot vouch for the answer, `:needs_ramp`, for the
# caller to restore its start and run the ramp. It never runs the ramp itself.
#
# Nothing here is called by `solve_power_flow!`: the default path is unchanged.

"""Outcome of [`settle_controls!`](@ref).

- `status`: `:settled` (every device regulated, `data` holds the answer), `:needs_ramp` (the
  settled start cannot vouch for an answer here: restore the start and run the continuation), or
  `:failed` (the first solve, with every device held, did not converge, as the continuation's own
  first solve would not).
- `reason`: why it is not `:settled` (empty when it is).
- `inner_solves`: inner solves the call ran (`_ctrl_solve!`), finite-difference probes included."""
struct SettleOutcome
    status::Symbol
    reason::String
    inner_solves::Int
end

# A device that holds a point (an unbanded tap or phase shifter, a FACTS device, a zero-width
# continuous shunt) counts as on it within this (p.u.): the band tolerance, and the consumer's own
# check of a what-if that skipped the continuation.
const SETTLED_START_SETPOINT_TOL = CONTROL_TAP_BAND_TOL

"""
    settle_controls!(data, pf = get_pf(data), ts = 1;
        control_time_limit = nothing, control_solve_limit = nothing, kwargs...) -> SettleOutcome

Regulate the enrolled devices of `data` at time step `ts` from their positions as they stand
(the scratch state of a previous control solve, a base case's settled positions), without the
continuation's steepness ramp. It:

1. solves once with every device held (the continuation's own first solve);
2. latches every banded device whose regulated quantity is outside its band (side and anchor at
   its position), and a continuous banded shunt the same way;
3. measures the plant gain of those devices, of their parallel units and of the continuous
   devices that hold a setpoint, on one sensitivity context (the continuation's freeze rule for an
   unreliable or insensitive one), and brings the continuous devices onto their setpoints
   (`_continuous_finish!`);
4. snaps each latched device that moved to its grid in the direction it moved, with one solve;
5. walks the latched devices to their first positions inside their bands (`_band_settle!`),
   again while that walk pushes a held device out (at most `CONTROL_BAND_SETTLE_SWEEPS` times),
   and finishes the continuous devices again;
6. verifies: every banded device that snaps to a grid inside its band, railed with no level
   toward it, or frozen; every device that holds a point on it or at a limit.

It does not run the continuation. `:needs_ramp` (with its reason) where the answer cannot be
vouched for: areas enrolled, an unbanded tap or phase shifter off its setpoint, a continuous phase
shifter or an unbanded shunt out of its band, a snap or band-settle solve that did not converge, a
device left outside its band, a limit reached. On `:needs_ramp` and `:failed` the devices and
`data` are left at the last converged state of the attempt (or the failed first solve's): the
caller restores its own start before it runs the continuation.

`control_time_limit` (s) and `control_solve_limit` (inner solves) bound the call as they bound
`_ac_power_flow_with_area_relax!`: once either is reached no further inner solve starts, and the
call returns `:needs_ramp`. It neither loads nor saves the per-time-step device store.
"""
function settle_controls!(
    data,
    pf = get_pf(data),
    ts::Int = 1;
    control_time_limit::Union{Nothing, Real} = nothing,
    control_solve_limit::Union{Nothing, Integer} = nothing,
    kwargs...,
)
    set = data.controlled_devices
    (isnothing(set) || isempty(set)) &&
        return SettleOutcome(:needs_ramp, "no device under control", 0)
    isempty(data.area_interchange.pristine_areas) ||
        return SettleOutcome(:needs_ramp, "areas enrolled", 0)
    set.inner_solves[] = 0
    set.symbolic_factors[] = 0
    set.numeric_refactors[] = 0
    set.batched_fallbacks[] = 0
    set.context_rebuilds[] = 0
    # The two limits are armed and disarmed as `_ac_power_flow_with_area_relax!` arms them.
    set.time_limit_reached[] = false
    set.solve_limit_reached[] = false
    set.solves_started[] = 0
    isnothing(control_time_limit) || (set.deadline[] = time() + Float64(control_time_limit))
    isnothing(control_solve_limit) || (set.solve_limit[] = max(Int(control_solve_limit), 0))
    status, reason = try
        _settle_controls!(pf, data, set, ts; kwargs...)
    finally
        set.deadline[] = Inf
        set.solve_limit[] = typemax(Int)
    end
    if _control_stopped(set)
        # Whatever the attempt reached, a limit cut it short.
        status = :needs_ramp
        reason = set.solve_limit_reached[] ?
                 "the inner-solve limit of $(control_solve_limit) was used up" :
                 "the time limit of $(control_time_limit) s passed"
    end
    return SettleOutcome(status, reason, set.inner_solves[])
end

# The continuation's per-call scratch reset (`_control_continuation!`'s own).
function _reset_control_scratch!(set::ControlledDeviceSet)
    for d in set.taps
        d.side = 0
        d.anchor = d.current
        d.aligned = 0
        d.offset = 0.0
    end
    for d in set.shunts
        d.side = 0
        d.anchor = d.current
    end
    for d in set.phase_shifters
        d.side = 0
        d.anchor = d.current
        d.aligned = 0
        d.offset = 0.0
        d.group = ControlledPhaseShifter[]
    end
    return
end

# Whether `y` is outside [lo, hi] by more than the band tolerance: −1 below, +1 above, 0 inside.
@inline function _settled_side(y::Float64, lo::Float64, hi::Float64)
    y < lo - CONTROL_TAP_BAND_TOL && return -1
    y > hi + CONTROL_TAP_BAND_TOL && return 1
    return 0
end

# Devices whose answer the settled start does not give, read after the held solve: a tap or phase
# shifter with a point setpoint off it (the continuation drives it to the point and snaps to the
# nearest level), a continuous phase shifter out of its band, a shunt under the midpoint rule
# (no `band`) out of its range. `nothing` when there is none.
function _settled_unanswerable(set::ControlledDeviceSet, data, ts::Int)
    for d in set.taps
        d.band && continue
        abs(measured_value(d, data, ts) - d.vset) > SETTLED_START_SETPOINT_TOL &&
            return "a tap with no band off its setpoint"
    end
    for d in set.phase_shifters
        if !d.band
            abs(measured_value(d, data, ts) - d.vset) > SETTLED_START_SETPOINT_TOL &&
                return "a phase shifter with no band off its setpoint"
        elseif isempty(d.levels)
            _settled_side(measured_value(d, data, ts), d.v_lo, d.v_hi) != 0 &&
                return "a continuous phase shifter out of its band"
        end
    end
    for d in set.shunts
        (d.band || (d.continuous && d.vset_lo == d.vset_hi)) && continue
        _settled_side(measured_value(d, data, ts), d.vset_lo, d.vset_hi) != 0 &&
            return "a shunt with no band out of its range"
    end
    return nothing
end

# A continuous banded shunt (MODSW 2 with VSWLO < VSWHI) outside its band latches the violated
# edge, as `_update_band_state!` latches it in the continuation, so `_continuous_target` gives that
# edge and the finish brings it there (`_latch_pushed_out!` takes only the devices that snap).
function _latch_continuous_banded!(set::ControlledDeviceSet, data, ts::Int, frozen)
    n_taps = length(set.taps)
    for (j, d) in enumerate(set.shunts)
        (d.band && d.continuous && d.vset_lo < d.vset_hi && d.side == 0) || continue
        frozen[n_taps + j] && continue
        s = _settled_side(measured_value(d, data, ts), d.vset_lo, d.vset_hi)
        s == 0 || (d.side = s; d.anchor = d.current)
    end
    return
end

# Which devices the settled start needs a gain for: the latched ones, every unit of a latched
# unit's parallel group, and the continuous devices that hold a setpoint.
function _settled_wanted!(want::Vector{Bool}, set::ControlledDeviceSet)
    n_taps, n_shunts = length(set.taps), length(set.shunts)
    off_facts = n_taps + n_shunts
    off_pst = off_facts + length(set.facts)
    keys_t = Set(_parallel_key(d) for d in set.taps if d.side != 0)
    for (i, d) in enumerate(set.taps)
        (d.side != 0 || _parallel_key(d) in keys_t) && (want[i] = true)
    end
    for (j, d) in enumerate(set.shunts)
        (_band_latched(d) || !isnothing(_continuous_target(d))) && (want[n_taps + j] = true)
    end
    for j in eachindex(set.facts)
        want[off_facts + j] = true
    end
    keys_p = Set(_parallel_key(d) for d in set.phase_shifters if d.side != 0)
    for (k, d) in enumerate(set.phase_shifters)
        (d.side != 0 || _parallel_key(d) in keys_p) && (want[off_pst + k] = true)
    end
    return
end

# One device's gain, with the continuation's freeze rule (`_probe_device_signs!`): a failed probe
# or one whose full-range effect is below the gain floor freezes it, and a frozen banded device is
# not regulating toward an edge.
function _settled_probe_one!(d, idx::Int, dVdp, frozen, ctx, data, ts::Int, pf, snap; kwargs...)
    s, reliable = _probe_one_sign(d, data, ts, pf, snap, ctx; kwargs...)
    lo, hi = parameter_limits(d)
    if reliable && abs(s) * (hi - lo) >= CONTROL_GAIN_FLOOR
        f = _forced_sign(d)
        dVdp[idx] = iszero(f) ? s : f * abs(s)
    else
        frozen[idx] = true
        _release_band!(d)
        @debug "settled start: froze $(d.name) (unreliable or insensitive gain)"
    end
    return
end

function _settled_probe_group!(devices, offset::Int, want, probed, dVdp, frozen, ctx, data,
    ts::Int, pf, snap; kwargs...)
    for (i, d) in enumerate(devices)
        idx = offset + i
        (want[idx] && !probed[idx] && !frozen[idx]) || continue
        _settled_probe_one!(d, idx, dVdp, frozen, ctx, data, ts, pf, snap; kwargs...)
        probed[idx] = true
    end
    return
end

# Measure the gains the settled start still lacks, at the current converged state, aligning
# parallel units over the measured ones as the continuation does (a phase shifter's group is set
# before its probe, so the probe measures the group's mean flow). Returns the context, refreshed
# to this state (or built, if there was none), or `nothing` without one.
function _settled_probe!(set::ControlledDeviceSet, data, ts::Int, pf, snap, ctx, dVdp, frozen,
    want, probed; kwargs...)
    fill!(want, false)
    _settled_wanted!(want, set)
    any(i -> want[i] && !probed[i] && !frozen[i], eachindex(want)) || return ctx
    if isnothing(ctx)
        ctx = _sensitivity_context(pf, data, ts; kwargs...)
    elseif !_refresh_sensitivity_context!(ctx, data, ts; kwargs...)
        ctx = nothing
    end
    n_taps, n_shunts = length(set.taps), length(set.shunts)
    off_facts = n_taps + n_shunts
    off_pst = off_facts + length(set.facts)
    # Alignment reads only the measured devices: the rest are masked as frozen.
    mask() = [frozen[i] || !want[i] for i in eachindex(frozen)]
    _settled_probe_group!(set.taps, 0, want, probed, dVdp, frozen, ctx, data, ts, pf, snap;
        kwargs...)
    _align_parallel_taps!(set.taps, dVdp, mask())
    _settled_probe_group!(set.shunts, n_taps, want, probed, dVdp, frozen, ctx, data, ts, pf,
        snap; kwargs...)
    _settled_probe_group!(set.facts, off_facts, want, probed, dVdp, frozen, ctx, data, ts, pf,
        snap; kwargs...)
    _align_parallel_taps!(set.phase_shifters, dVdp, mask(), off_pst)
    _settled_probe_group!(set.phase_shifters, off_pst, want, probed, dVdp, frozen, ctx, data,
        ts, pf, snap; kwargs...)
    _align_parallel_taps!(set.phase_shifters, dVdp, mask(), off_pst)
    return ctx
end

# Latch every held, unfrozen banded device now outside its band (one that snaps, or a continuous
# banded shunt). Returns whether any latched.
function _settled_latch!(set::ControlledDeviceSet, data, ts::Int, frozen)
    before = count(d -> d.side != 0, set.taps) + count(d -> d.side != 0, set.shunts) +
             count(d -> d.side != 0, set.phase_shifters)
    _latch_pushed_out!(set, data, ts, frozen)
    _latch_continuous_banded!(set, data, ts, frozen)
    after = count(d -> d.side != 0, set.taps) + count(d -> d.side != 0, set.shunts) +
            count(d -> d.side != 0, set.phase_shifters)
    return after > before
end

# Snap each latched device that has moved off its anchor to its grid, in the direction it moved
# (`snap_to_discrete`, as the continuation's snap), and solve once. A device still at its anchor
# is left there: the band settle steps it. Returns `false` (devices and state rolled back) when
# the solve fails.
function _settled_snap!(pf, data, set::ControlledDeviceSet, ts::Int, snap, dVdp, frozen;
    kwargs...)
    n_taps = length(set.taps)
    off_pst = _gain_pst_offset(set)
    moved = Tuple{Any, Float64}[]
    for (i, d) in enumerate(set.taps)
        (_band_latched(d) && !frozen[i]) || continue
        abs(d.current - d.anchor) < _param_tol(d) && continue
        p = snap_to_discrete(d, d.current, dVdp[i])
        p == d.current && continue
        push!(moved, (d, d.current))
    end
    for (j, d) in enumerate(set.shunts)
        (_band_latched(d) && !frozen[n_taps + j]) || continue
        abs(d.current - d.anchor) < _param_tol(d) && continue
        push!(moved, (d, d.current))
    end
    for (k, d) in enumerate(set.phase_shifters)
        (_band_latched(d) && !frozen[off_pst + k]) || continue
        abs(d.current - d.anchor) < _param_tol(d) && continue
        p = snap_to_discrete(d, d.current, dVdp[off_pst + k])
        p == d.current && continue
        push!(moved, (d, d.current))
    end
    isempty(moved) && return true
    _capture_state!(snap, data, ts)
    blocks = Dict{Any, Vector{Int}}()
    for (d, _) in moved
        if d isa ControlledSwitchedShunt
            blocks[d] = copy(d.block_n)
            apply_parameter!(d, data, snap_to_discrete(d, d.current), ts)
        else
            g = d isa ControlledTap ? dVdp[findfirst(x -> x === d, set.taps)] :
                dVdp[off_pst + findfirst(x -> x === d, set.phase_shifters)]
            apply_parameter!(d, data, snap_to_discrete(d, d.current, g), ts)
        end
    end
    _ctrl_solve!(pf, data, ts; kwargs...) && return true
    for (d, p0) in moved
        apply_parameter!(d, data, p0, ts)
        d isa ControlledSwitchedShunt && (d.block_n .= blocks[d])
    end
    _restore_state!(data, ts, snap)
    return false
end

# `_band_settle!`'s walk (forward, then back-off and forward again while a sweep moves anything),
# step for step, returning whether every round's solve converged: `_band_settle!` leaves the
# devices at the last converged round and says so only in a warning, and a walk cut short there
# can leave a device a level past its first position inside, inside its band.
function _settled_band_settle!(pf, data, set::ControlledDeviceSet, ts::Int, snap, dVdp,
    frozen; kwargs...)::Bool
    _latch_pushed_out!(set, data, ts, frozen)
    (any(_band_latched, set.taps) || any(_band_latched, set.shunts) ||
     any(_band_latched, set.phase_shifters)) || return true
    n = length(set.taps) + length(set.shunts) + length(set.phase_shifters)
    prev = zeros(n)
    moved = fill(false, n)
    rounds = max(
        maximum(d -> length(d.levels), set.taps; init = 0),
        maximum(d -> length(d.levels), set.shunts; init = 0),
        maximum(d -> length(d.levels), set.phase_shifters; init = 0),
    )
    _band_forward!(pf, data, set, ts, snap, prev, moved, rounds, dVdp; kwargs...) ||
        return false
    positions() = vcat(Float64[d.current for d in set.taps],
        Float64[d.current for d in set.shunts],
        Float64[d.current for d in set.phase_shifters])
    for _ in 1:CONTROL_BAND_SETTLE_SWEEPS
        before = positions()
        _band_back_off!(pf, data, set, ts, snap, prev, moved, rounds, dVdp; kwargs...) ||
            return false
        _band_forward!(pf, data, set, ts, snap, prev, moved, rounds, dVdp; kwargs...) ||
            return false
        positions() == before && return true
    end
    return true
end

# Whether a banded device that snaps, outside its band on side `s`, has no level left in the
# direction that would correct it (`_can_correct`'s rule; a branch device needs its gain).
function _settled_railed(d::ControlledSwitchedShunt, s::Int, ::Float64)
    return isnothing(_next_level(d, -s))
end
function _settled_railed(d::BranchDevice, s::Int, g::Float64)
    iszero(g) && return false
    return isnothing(_next_level(d, -s * Int(sign(g))))
end

function _settled_at_limit(d::ControlledSwitchedShunt, data, ts::Int)
    eps = 1e-9 * (d.b_max - d.b_min)
    return d.current <= d.b_min + eps || d.current >= d.b_max - eps
end
function _settled_at_limit(d::ControlledFACTS, data, ts::Int)
    b_lim = _facts_b_limit(d, measured_value(d, data, ts))
    return abs(d.current) >= (1.0 - CONTROL_FACTS_LIMIT_RTOL) * b_lim
end

# The settled answer's check; `nothing` when it holds, else why not.
function _settled_verify(set::ControlledDeviceSet, data, ts::Int, dVdp, frozen)
    n_taps, n_shunts = length(set.taps), length(set.shunts)
    off_facts = n_taps + n_shunts
    off_pst = off_facts + length(set.facts)
    for (i, d) in enumerate(set.taps)
        y = measured_value(d, data, ts)
        if !d.band
            abs(y - d.vset) > SETTLED_START_SETPOINT_TOL &&
                return "a tap with no band off its setpoint"
            continue
        end
        frozen[i] && continue
        s = _settled_side(y, d.v_lo, d.v_hi)
        s == 0 || _settled_railed(d, s, dVdp[i]) || return "a tap left outside its band"
    end
    for (j, d) in enumerate(set.shunts)
        idx = n_taps + j
        frozen[idx] && continue
        y = measured_value(d, data, ts)
        tgt = _continuous_target(d)
        if d.continuous && d.vset_lo == d.vset_hi
            (abs(y - d.vset) <= SETTLED_START_SETPOINT_TOL || _settled_at_limit(d, data, ts)) ||
                return "a continuous shunt off its setpoint"
        elseif d.continuous
            _settled_side(y, d.vset_lo, d.vset_hi) == 0 && continue
            (!isnothing(tgt) && (abs(y - tgt) <= SETTLED_START_SETPOINT_TOL ||
                                 _settled_at_limit(d, data, ts))) ||
                return "a continuous shunt left outside its band"
        elseif d.band
            s = _settled_side(y, d.vset_lo, d.vset_hi)
            s == 0 || _settled_railed(d, s, dVdp[idx]) ||
                return "a switched shunt left outside its band"
        else
            _settled_side(y, d.vset_lo, d.vset_hi) == 0 ||
                return "a shunt with no band out of its range"
        end
    end
    for (j, d) in enumerate(set.facts)
        frozen[off_facts + j] && continue
        y = measured_value(d, data, ts)
        (abs(y - d.vset) <= SETTLED_START_SETPOINT_TOL || _settled_at_limit(d, data, ts)) ||
            return "a FACTS device off its setpoint"
    end
    for (k, d) in enumerate(set.phase_shifters)
        y = measured_value(d, data, ts)
        if !d.band
            abs(y - d.vset) > SETTLED_START_SETPOINT_TOL &&
                return "a phase shifter with no band off its setpoint"
            continue
        end
        frozen[off_pst + k] && continue
        s = _settled_side(y, d.v_lo, d.v_hi)
        s == 0 && continue
        isempty(d.levels) && return "a continuous phase shifter out of its band"
        _settled_railed(d, s, dVdp[off_pst + k]) ||
            return "a phase shifter left outside its band"
    end
    return nothing
end

function _settle_controls!(pf, data, set::ControlledDeviceSet, ts::Int; kwargs...)
    _check_remote_voltage_solver(pf, data)
    _reset_q_limit_flip_flops!(data, ts)
    # 1. The held solve, and the continuation's scratch reset.
    _ctrl_solve!(pf, data, ts; kwargs...) ||
        return :failed, "the solve with every device held did not converge"
    _reset_control_scratch!(set)
    why = _settled_unanswerable(set, data, ts)
    isnothing(why) || return :needs_ramp, why

    n_taps, n_shunts, n_facts = length(set.taps), length(set.shunts), length(set.facts)
    off_pst = n_taps + n_shunts + n_facts
    n_dev = off_pst + length(set.phase_shifters)
    dVdp = zeros(n_dev)
    frozen = fill(false, n_dev)
    want = fill(false, n_dev)
    probed = fill(false, n_dev)
    # Devices sharing a controlled bus split a correction (the finish's secant step reads this).
    n_shared = ones(Int, n_dev)
    counts = Dict{Int, Int}()
    _count_controlled_buses!(counts, set.taps)
    _count_controlled_buses!(counts, set.shunts)
    _count_controlled_buses!(counts, set.facts)
    _fill_shared!(n_shared, 0, counts, set.taps)
    _fill_shared!(n_shared, n_taps, counts, set.shunts)
    _fill_shared!(n_shared, n_taps + n_shunts, counts, set.facts)
    snap = _snapshot_state(data, ts)

    # 2-3. Latch what the change pushed out, measure the gains it needs, and bring the continuous
    # devices onto their setpoints, so the band settle reads the network as the continuation's
    # snap reads it (continuous devices at their fixed point).
    _settled_latch!(set, data, ts, frozen)
    ctx = _settled_probe!(set, data, ts, pf, snap, nothing, dVdp, frozen, want, probed;
        kwargs...)
    _continuous_finish!(pf, data, set, ts, snap, frozen, dVdp, n_shared, n_taps, ctx;
        kwargs...) || return :needs_ramp, "the continuous finish did not converge"

    # 4. The directional snap of the latched devices that moved.
    _settled_snap!(pf, data, set, ts, snap, dVdp, frozen; kwargs...) ||
        return :needs_ramp, "the snap's solve did not converge"

    # 5. The band settle, again while it pushes a held device out, then the finish.
    for sweep in 1:CONTROL_BAND_SETTLE_SWEEPS
        newly = _settled_latch!(set, data, ts, frozen)
        sweep > 1 && !newly && break
        newly && (ctx = _settled_probe!(set, data, ts, pf, snap, ctx, dVdp, frozen, want,
            probed; kwargs...))
        (any(_band_latched, set.taps) || any(_band_latched, set.shunts) ||
         any(_band_latched, set.phase_shifters)) || break
        _settled_band_settle!(pf, data, set, ts, snap, dVdp, frozen; kwargs...) ||
            return :needs_ramp, "a band settle solve did not converge"
    end
    # A device the walk's last round pushed out is latched now for the check below to see it, and
    # a continuous banded shunt so pushed out gets its edge from the finish.
    _settled_latch!(set, data, ts, frozen) &&
        (ctx = _settled_probe!(set, data, ts, pf, snap, ctx, dVdp, frozen, want, probed;
            kwargs...))
    _continuous_finish!(pf, data, set, ts, snap, frozen, dVdp, n_shared, n_taps, ctx;
        kwargs...) || return :needs_ramp, "the continuous finish did not converge"

    # 6. The check.
    why = _settled_verify(set, data, ts, dVdp, frozen)
    isnothing(why) || return :needs_ramp, why
    for d in set.facts
        classify_facts_saturation!(d, measured_value(d, data, ts))
    end
    _sync_arc_admittances!(data, set)
    return :settled, ""
end
