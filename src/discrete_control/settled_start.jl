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
   unreliable or insensitive one); takes, by joint Newton steps on that context (the joint jump,
   one solve a round), every latched tap and discrete shunt to the edge it latched on and every
   continuous device to its setpoint together, the continuous point the continuation converges
   to (without a context, a non-polar formulation or a singular Jacobian, the latched devices
   stay where they stand and step 5 walks them); and brings the continuous devices onto their
   setpoints exactly (`_continuous_finish!`);
4. snaps each latched device the jump moved to its grid in the direction it moved, and puts one
   it moved by less than its settle tolerance back exactly on its anchor, one solve;
5. walks the latched devices to their first positions inside their bands (`_band_settle!`),
   again while that walk pushes a held device out (at most `CONTROL_BAND_SETTLE_SWEEPS` times),
   and finishes the continuous devices again;
6. verifies: every device with a grid on a level (or where it was enrolled); every banded device
   that snaps to a grid inside its band, railed with no level toward it, or frozen; every device
   that holds a point on it, or at the limit its error pushes it into.

It does not run the continuation. `:needs_ramp` (with its reason) where the answer cannot be
vouched for: areas enrolled, an unbanded tap or phase shifter off its setpoint, a continuous phase
shifter or an unbanded shunt out of its band, a finish, snap or band-settle solve that did not
converge, a device left outside its band or off its grid, a limit reached. (A jump round whose
solve does not converge is rolled back, and the band settle walks from the last converged round.)
Where coupled
devices admit more than one set of positions inside every band, the answer can be another such
set than the continuation's; it is still checked as above.

On `:needs_ramp` and `:failed` the devices and `data` are left where the attempt stopped (a
failed first solve leaves its own iterate), and nothing is undone. Before it runs the
continuation the caller restores, from its own copy of the start:

- every device's position (`apply_parameter!`, which also restores the network's admittances
  and shunt withdrawals), and a discrete shunt's `block_n` with it;
- the network state at `ts` (`_capture_state!`/`_restore_state!` hold it: voltages, angles, bus
  types, injections, DC and LCC state, the remote-voltage status), which a Q-limit switch in any
  solve here may have changed; where that restore changes the remote-voltage status it then
  drops the persisted factorization's pivots (`_rv_drop_pivots!`), so the ramp's first solve
  repivots;
- each FACTS device's `b_lim` (refreshed at the voltage of a finish round) and `saturated` (set
  only on `:settled`).

The latch scratch (`side`, `anchor`, `aligned`, `offset`, a phase shifter's `group`) needs no
restoring: the continuation resets it on entry. This call neither loads nor saves the
per-time-step device store: after a `:settled` return `get_controlled_device_results` still shows
the positions stored before the call, until the caller saves the new ones
(`save_device_state!`). For `ts != 1` the caller first loads that step's state into the devices
(`load_device_state!`, then that step's settled positions), as the continuation's caller does.

`control_time_limit` (s) and `control_solve_limit` (inner solves) bound the call as they bound
`_ac_power_flow_with_area_relax!`: once either is reached no further inner solve starts, and the
call returns `:needs_ramp`.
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
    isnothing(set) && return SettleOutcome(:needs_ramp, "no device under control", 0)
    # Every early return below leaves the limit flags of a previous call cleared.
    set.time_limit_reached[] = false
    set.solve_limit_reached[] = false
    set.solves_started[] = 0
    isempty(set) && return SettleOutcome(:needs_ramp, "no device under control", 0)
    isempty(data.area_interchange.pristine_areas) ||
        return SettleOutcome(:needs_ramp, "areas enrolled", 0)
    set.inner_solves[] = 0
    set.symbolic_factors[] = 0
    set.numeric_refactors[] = 0
    set.batched_fallbacks[] = 0
    set.context_rebuilds[] = 0
    # The two limits are armed and disarmed as `_ac_power_flow_with_area_relax!` arms them.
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
# Where `_settled_snap!` puts a latched device: back exactly on its anchor (a level, or the
# position it started from) when it moved less than its settle tolerance from there, as
# `_update_band_state!` reads such a device; else the directional snap from where it stands.
function _settled_snap_target(d::BranchDevice, g::Float64)
    abs(d.current - d.anchor) < _param_tol(d) && return d.anchor
    return snap_to_discrete(d, d.current, g)
end
function _settled_snap_target(d::ControlledSwitchedShunt, ::Float64)
    abs(d.current - d.anchor) < _param_tol(d) && return d.anchor
    blocks = copy(d.block_n)
    b = snap_to_discrete(d, d.current)
    d.block_n .= blocks                 # recorded when the level is applied
    return b
end

# The snap of every latched device to its grid, one solve, rolled back when it does not converge.
function _settled_snap!(pf, data, set::ControlledDeviceSet, ts::Int, snap, dVdp, frozen;
    kwargs...)
    n_taps = length(set.taps)
    off_pst = _gain_pst_offset(set)
    moved = Tuple{Any, Float64, Float64}[]      # (device, from, to)
    for (i, d) in enumerate(set.taps)
        (_band_latched(d) && !frozen[i]) || continue
        p = _settled_snap_target(d, dVdp[i])
        p == d.current || push!(moved, (d, d.current, p))
    end
    for (j, d) in enumerate(set.shunts)
        (_band_latched(d) && !frozen[n_taps + j]) || continue
        p = _settled_snap_target(d, dVdp[n_taps + j])
        p == d.current || push!(moved, (d, d.current, p))
    end
    for (k, d) in enumerate(set.phase_shifters)
        (_band_latched(d) && !frozen[off_pst + k]) || continue
        p = _settled_snap_target(d, dVdp[off_pst + k])
        p == d.current || push!(moved, (d, d.current, p))
    end
    isempty(moved) && return true
    _capture_state!(snap, data, ts)
    blocks = Dict{Any, Vector{Int}}()
    for (d, _, p) in moved
        d isa ControlledSwitchedShunt && (blocks[d] = copy(d.block_n))
        apply_parameter!(d, data, p, ts)
        _sync_blocks!(d)
    end
    _ctrl_solve!(pf, data, ts; kwargs...) && return true
    for (d, p0, _) in moved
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

# Whether a continuous device off its target `tgt` is held at the limit its error pushes it into:
# with gain `g` (dV/db, positive for a shunt or a FACTS device's susceptance; the physical sign
# where none was measured), a voltage below target wants the upper limit and one above the lower.
@inline _settled_wanted_dir(e::Float64, g::Float64) = -Int(sign(e)) * (iszero(g) ? 1 : Int(sign(g)))
function _settled_at_limit(d::ControlledSwitchedShunt, data, ts::Int, e::Float64, g::Float64)
    eps = 1e-9 * (d.b_max - d.b_min)
    dir = _settled_wanted_dir(e, g)
    dir > 0 && return d.current >= d.b_max - eps
    dir < 0 && return d.current <= d.b_min + eps
    return false
end
# A FACTS device's limit is its susceptance limit at the regulated voltage as it stands, met
# within `SETTLED_START_FACTS_LIMIT_TOL` (the continuation's `CONTROL_FACTS_LIMIT_RTOL`, 2 %, is
# its report of saturation, not a check of the answer).
const SETTLED_START_FACTS_LIMIT_TOL = 1e-9
function _settled_at_limit(d::ControlledFACTS, data, ts::Int, e::Float64, g::Float64)
    b_lim = _facts_b_limit(d, measured_value(d, data, ts))
    dir = _settled_wanted_dir(e, g)
    dir == 0 && return false
    return dir * d.current >= b_lim - SETTLED_START_FACTS_LIMIT_TOL
end

# Whether a device with a grid sits on a level, or where it was enrolled (a tap may start off its
# grid); a continuous device has no grid.
_settled_on_grid(d::BranchDevice) = isempty(d.levels) || d.current in d.levels ||
                                    d.current == d.initial
_settled_on_grid(d::ControlledSwitchedShunt) = d.continuous || d.current in d.levels ||
                                               d.current == d.initial

# The settled answer's check; `nothing` when it holds, else why not.
function _settled_verify(set::ControlledDeviceSet, data, ts::Int, dVdp, frozen)
    n_taps, n_shunts = length(set.taps), length(set.shunts)
    off_facts = n_taps + n_shunts
    off_pst = off_facts + length(set.facts)
    all(_settled_on_grid, set.taps) || return "a tap off its grid"
    all(_settled_on_grid, set.shunts) || return "a switched shunt off its grid"
    all(_settled_on_grid, set.phase_shifters) || return "a phase shifter off its grid"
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
            e = y - d.vset
            (abs(e) <= SETTLED_START_SETPOINT_TOL ||
             _settled_at_limit(d, data, ts, e, dVdp[idx])) ||
                return "a continuous shunt off its setpoint"
        elseif d.continuous
            _settled_side(y, d.vset_lo, d.vset_hi) == 0 && continue
            (!isnothing(tgt) && (abs(y - tgt) <= SETTLED_START_SETPOINT_TOL ||
                                 _settled_at_limit(d, data, ts, y - tgt, dVdp[idx]))) ||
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
        e = y - d.vset
        (abs(e) <= SETTLED_START_SETPOINT_TOL ||
         _settled_at_limit(d, data, ts, e, dVdp[off_facts + j])) ||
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

# ── B2: the joint jump ──────────────────────────────────────────────────────────────────────────
# The continuation converges, before its snap, to the continuous point at which every latched
# device's regulated voltage sits on the edge it latched on and every continuous device that holds
# a setpoint sits on it (to the sigmoid law's residue). Walking latched devices one level at a time
# from where they stood (the band settle alone) reaches a set of positions inside every band, but
# where devices are coupled not always the continuation's: a device that steps first takes the
# correction its neighbours would have shared. The jump reaches that continuous point by Newton
# steps on the devices' joint linearisation instead of by the ramp, and the snap then goes on from
# there as the continuation's does.
#
# Each round: M[i, u] = dy_i/dp_u from the sensitivity context at the round's converged state
# (one triangular solve per device), and the steps solve y + M·Δp = y* with the algebra of the
# exact finish (`_finish_joint_step!`): devices regulating one bus share one unknown, split
# equally in voltage, at their mean target; a step that leaves a device's range or passes its band
# anchor (`_band_clamp`) holds it there and the rest are solved again. Parallel taps (one regulated
# bus, one pair of terminals, one orientation) move as one unit by equal steps, as the
# continuation moves them. One solve per round. After it, a held device the jump pushed out of its
# band latches and joins the next round, and a latched device the clamp kept at its anchor with
# its voltage back inside is released, as `_update_band_state!` releases it.

# Rounds of the jump; Newton on these near-linear plants converges in two or three.
const SETTLED_START_JUMP_ROUNDS = 4
# A round with every free unit's regulated voltage this close to its target (p.u.) is the last.
const SETTLED_START_JUMP_VTOL = 1e-7

struct _JumpUnit
    devs::Vector{AbstractControlledDevice}
    idxs::Vector{Int}       # into the [taps; shunts; facts; phase shifters] gains
    bus::Int
end

_jump_target(d::BandedDevice) = control_setpoint(d)
_jump_target(d::ControlledSwitchedShunt) =
    d.continuous ? _continuous_target(d) : control_setpoint(d)
_jump_target(d::ControlledFACTS) = d.vset

# The units of a round: latched taps (by parallel group, one orientation; a mixed group is left to
# the band settle), latched discrete shunts, continuous shunts with a target, FACTS. Frozen
# devices and devices without a gain take no part; phase shifters step by the band settle only.
function _settled_jump_units(set::ControlledDeviceSet, dVdp, frozen)
    units = _JumpUnit[]
    n_taps, n_shunts = length(set.taps), length(set.shunts)
    groups = Dict{NTuple{3, Int}, Vector{Int}}()
    order = NTuple{3, Int}[]
    for (i, d) in enumerate(set.taps)
        (_band_latched(d) && !frozen[i] && !iszero(dVdp[i])) || continue
        k = _parallel_key(d)
        haskey(groups, k) || push!(order, k)
        push!(get!(groups, k, Int[]), i)
    end
    for k in order
        members = groups[k]
        o = [set.taps[i].from_ix < set.taps[i].to_ix for i in members]
        all(==(o[1]), o) || continue
        s = [sign(dVdp[i]) for i in members]
        all(==(s[1]), s) || continue
        push!(units, _JumpUnit(AbstractControlledDevice[set.taps[i] for i in members],
            members, controlled_bus_ix(set.taps[members[1]])))
    end
    for (j, d) in enumerate(set.shunts)
        idx = n_taps + j
        (frozen[idx] || iszero(dVdp[idx])) && continue
        (_band_latched(d) || !isnothing(_continuous_target(d))) || continue
        push!(units, _JumpUnit(AbstractControlledDevice[d], [idx], controlled_bus_ix(d)))
    end
    for (j, d) in enumerate(set.facts)
        idx = n_taps + n_shunts + j
        (frozen[idx] || iszero(dVdp[idx])) && continue
        push!(units, _JumpUnit(AbstractControlledDevice[d], [idx], controlled_bus_ix(d)))
    end
    return units
end

_jump_limits(d::ControlledFACTS, data, ts::Int) = _finish_limits!(d, data, ts)
_jump_limits(d, data, ts::Int) = parameter_limits(d)

# One round's moves: applies them and returns `(devices, previous positions)`, empty when no unit
# moved, or `nothing` when the reduced system is singular.
function _settled_joint_step!(data, units::Vector{_JumpUnit}, ts::Int, ctx::_SensitivityContext)
    k = length(units)
    bus = [u.bus for u in units]
    M = zeros(k, k)
    for (u, U) in enumerate(units), d in U.devs
        _dF_dp!(ctx.rhs, d, data, ts)
        copyto!(ctx.sol, ctx.rhs)
        solve!(ctx.lin_cache, ctx.sol)
        for i in 1:k
            data.bus_type[bus[i], ts] == PSY.ACBusTypes.PQ &&
                (M[i, u] -= ctx.sol[2 * bus[i] - 1])
        end
    end
    e = zeros(k)
    dlo = fill(-Inf, k)
    dhi = fill(Inf, k)
    width = zeros(k)
    for (u, U) in enumerate(units)
        y = measured_value(U.devs[1], data, ts)
        e[u] = y - sum(_jump_target, U.devs) / length(U.devs)
        for d in U.devs
            lo, hi = _jump_limits(d, data, ts)
            dlo[u] = max(dlo[u], lo - d.current)
            dhi[u] = min(dhi[u], hi - d.current)
            width[u] = max(width[u], hi - lo)
        end
    end
    free = [abs(M[u, u]) * width[u] >= CONTROL_GAIN_FLOOR for u in 1:k]
    moves = Tuple{AbstractControlledDevice, Float64}[]
    all(u -> !free[u] || abs(e[u]) <= SETTLED_START_JUMP_VTOL, 1:k) && return moves
    held = fill(NaN, k)
    Δ = zeros(k)
    for _ in 0:k
        fr = findall(free)
        isempty(fr) && break
        buses = unique(bus[fr])
        nb = length(buses)
        col = Dict(b => h for (h, b) in enumerate(buses))
        members = [fr[bus[fr] .== b] for b in buses]
        A = zeros(nb, nb)
        r = zeros(nb)
        for (g, b) in enumerate(buses)
            ig = members[g][1]
            r[g] = -sum(e[members[g]]) / length(members[g])
            for u in 1:k
                isnan(held[u]) || (r[g] -= M[ig, u] * held[u])
            end
            for u in fr
                A[g, col[bus[u]]] += M[ig, u] / (length(members[col[bus[u]]]) * M[u, u])
            end
        end
        F = LinearAlgebra.lu(A; check = false)
        LinearAlgebra.issuccess(F) || return nothing
        w = F \ r
        clamped = false
        for u in fr
            h = col[bus[u]]
            p = w[h] / (length(members[h]) * M[u, u])
            q = clamp(p, dlo[u], dhi[u])
            for d in units[u].devs
                qq = _band_clamp(d, d.current + q, M[u, u]) - d.current
                abs(qq) < abs(q) && (q = qq)
            end
            Δ[u] = q
            if q != p
                held[u] = q
                free[u] = false
                clamped = true
            end
        end
        clamped || break
    end
    for (u, U) in enumerate(units)
        isnan(held[u]) && !free[u] && continue        # no effect of its own: not this round
        abs(Δ[u]) <= 1e-12 * width[u] && continue
        for d in U.devs
            push!(moves, (d, d.current))
            apply_parameter!(d, data, d.current + Δ[u], ts)
        end
    end
    return moves
end

# A latched device that snaps, held by the clamp within its settle tolerance of its anchor, with
# its voltage back inside its band, is released (`_update_band_state!`'s rule) and put back
# exactly on its anchor: a round's step smaller than that tolerance does not leave it off its
# grid. Returns whether one was so put back (its voltage then waits for the next solve).
function _settled_release!(set::ControlledDeviceSet, data, ts::Int)
    placed = false
    for devices in (set.taps, set.shunts, set.phase_shifters), d in devices
        (_band_latched(d) && abs(d.current - d.anchor) < _param_tol(d)) || continue
        lo, hi = band_edges(d)
        lo <= measured_value(d, data, ts) <= hi || continue
        d.side = 0
        d.current == d.anchor && continue
        apply_parameter!(d, data, d.anchor, ts)
        _sync_blocks!(d)
        placed = true
    end
    return placed
end

# The jump's rounds. Returns `(ctx, unsolved)`, `unsolved` when a device was put back on its
# anchor after the last solve. A round whose solve does not converge is rolled back and ends the
# jump where the last converged round left it, as do a singular reduced system and a context that
# cannot be refreshed: the snap and the band settle go on from there (the B1 walk).
function _settled_jump!(pf, data, set::ControlledDeviceSet, ts::Int, snap, ctx, dVdp, frozen,
    want, probed; kwargs...)
    unsolved = false
    for round in 1:SETTLED_START_JUMP_ROUNDS
        isnothing(ctx) && break
        round > 1 && (_refresh_sensitivity_context!(ctx, data, ts; kwargs...) || break)
        units = _settled_jump_units(set, dVdp, frozen)
        isempty(units) && break
        _capture_state!(snap, data, ts)
        moves = _settled_joint_step!(data, units, ts, ctx)
        (isnothing(moves) || isempty(moves)) && break
        if !_ctrl_solve!(pf, data, ts; kwargs...)
            for (d, p0) in Iterators.reverse(moves)
                apply_parameter!(d, data, p0, ts)
            end
            _restore_state!(data, ts, snap)
            break
        end
        unsolved = _settled_release!(set, data, ts)
        _settled_latch!(set, data, ts, frozen) &&
            (ctx = _settled_probe!(set, data, ts, pf, snap, ctx, dVdp, frozen, want, probed;
                kwargs...))
    end
    return ctx, unsolved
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

    # 2-3. Latch what the change pushed out and measure the gains it needs. The joint jump takes
    # the latched devices to their edges and the continuous ones to their setpoints together (the
    # continuation's continuous fixed point); without a sensitivity context the band settle walks
    # the latched devices from where they stand. Either way the continuous devices are finished
    # before the snap, so the band settle reads the network as the continuation's snap reads it.
    _settled_latch!(set, data, ts, frozen)
    ctx = _settled_probe!(set, data, ts, pf, snap, nothing, dVdp, frozen, want, probed;
        kwargs...)
    ctx, unsolved = _settled_jump!(pf, data, set, ts, snap, ctx, dVdp, frozen, want, probed;
        kwargs...)
    # A device the jump's last round put back on its anchor: the network is solved there first.
    unsolved && (_ctrl_solve!(pf, data, ts; kwargs...) ||
                 return :needs_ramp, "the solve after the jump did not converge")
    _continuous_finish!(pf, data, set, ts, snap, frozen, dVdp, n_shared, n_taps, ctx;
        kwargs...) || return :needs_ramp, "the continuous finish did not converge"

    # 4. The directional snap of the latched devices that moved (in the jump).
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
