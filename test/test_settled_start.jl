# The settled start (`settle_controls!`): regulate the enrolled devices from the positions a
# previous control solve left, without the continuation's steepness ramp. Each fixture is solved
# once with its controls (the base), changed (a load step, a branch out), and then regulated both
# ways from that same start: the continuation as a caller runs it on a solved base
# (`_ac_power_flow_with_area_relax!` with the devices as they stand) and `settle_controls!`. The
# continuation's answer is the reference. Synthetic systems only.

# ── Builders ────────────────────────────────────────────────────────────────────────────────────

# REF(1) feeding `n` load buses 10+k through banded taps (VMI1/VMA1 [vmi, vma]), neighbouring
# load buses tied by lines of reactance `tie_x`, so the taps interact through the ties.
function _ss_feeders(n; tie_x = 0.2, vmi = 0.97, vma = 1.03, p = 40.0, q = 20.0)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0, 0.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    for k in 1:n
        bk = _add_simple_bus!(sys, 10 + k, ACBusTypes.PQ, 230, 1.0, 0.0)
        _add_simple_load!(sys, bk, p, q)
        tx = TapTransformer(; name = "t$k", available = true,
            active_power_flow = 0.0, reactive_power_flow = 0.0,
            arc = Arc(; from = b1, to = bk), r = 0.005, x = 0.06 + 0.01k,
            primary_shunt = 0.0 + 0.0im, tap = 1.0, rating = 1.0, base_power = 100.0,
            control_objective = PSY.TransformerControlObjective.VOLTAGE,
            voltage_setpoint = (vmi + vma) / 2,
            ext = Dict{String, Any}("VMI1" => vmi, "VMA1" => vma))
        add_component!(sys, tx)
        k > 1 &&
            _add_simple_line!(sys, get_bus(sys, 10 + k - 1), bk, tie_x / 20, tie_x, 0.0)
    end
    return sys
end

# REF(1) ─tap─ 2 (a 50 MW load), and bus 3 on its own line; the tap regulates bus 2 inside
# [vmi, vma] (|V₂| ≈ 0.968 at tap 1.0), or to a point setpoint without `band`.
function _ss_tap_system(vmi, vma; band::Bool = true, lims = nothing)
    sys = _make_solvable_tap_shunt_system()
    tx = only(get_components(TapTransformer, sys))
    if !isnothing(lims)
        set_tap_limits!(tx, (min = lims[1], max = lims[2]))
        set_number_of_tap_positions!(tx, 13)
    end
    if band
        get_ext(tx)["VMI1"] = vmi
        get_ext(tx)["VMA1"] = vma
    end
    set_voltage_setpoint!(tx, (vmi + vma) / 2)
    for s in get_components(SwitchedAdmittance, sys)
        set_available!(s, false)
    end
    return sys
end

# REF(1) ─line─ 3 (30 MW, 30 MVAr), a banded discrete shunt at 3 (blocks 4 × 0.05 and 2 × 0.1).
function _ss_shunt_system(vlo, vhi)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0, 0.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0, 0.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b3, 0.01, 0.2, 0.0)
    _add_simple_load!(sys, b3, 30.0, 30.0)
    add_component!(sys, SwitchedAdmittance(; name = "sh3", available = true, bus = b3,
        Y = 0.0im, initial_status = [0, 0], number_of_steps = [4, 2],
        Y_increase = [0.05im, 0.1im], admittance_limits = (min = vlo, max = vhi),
        control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
        ext = Dict{String, Any}("MODSW" => 1, "ADJM" => 0)))
    return sys
end

# `n` load buses 10+k, each on its own line from REF(1) and tied to the previous one, each with a
# banded discrete shunt (the shape of `_multi_banded_shunt_system`): the shunts interact.
function _ss_shunts(n; vlo = 0.98, vhi = 1.02)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0, 0.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    prev = b1
    for k in 1:n
        bk = _add_simple_bus!(sys, 10 + k, ACBusTypes.PQ, 230, 1.0, 0.0)
        _add_simple_line!(sys, b1, bk, 0.01, 0.15 + 0.03k, 0.0)
        k > 1 && _add_simple_line!(sys, prev, bk, 0.01, 0.2, 0.0)
        _add_simple_load!(sys, bk, 20.0, 25.0)
        add_component!(sys, SwitchedAdmittance(; name = "sh$k", available = true, bus = bk,
            Y = 0.0im, initial_status = [0, 0], number_of_steps = [4, 2],
            Y_increase = [0.05im, 0.1im], admittance_limits = (min = vlo, max = vhi),
            control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
            ext = Dict{String, Any}("MODSW" => 1, "ADJM" => 0)))
        prev = bk
    end
    return sys
end

# REF(1) feeding bus 2 (60 MW, 30 MVAr) through two equal banded taps in parallel, both
# regulating bus 2, and on through a line to bus 3 (10 MW).
function _ss_parallel_pair(vmi, vma)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0, 0.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0, 0.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0, 0.0)
    _add_simple_load!(sys, b2, 60.0, 30.0)
    _add_simple_load!(sys, b3, 10.0, 5.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.05, 0.0)
    for k in 1:2
        add_component!(sys, TapTransformer(; name = "p$k", available = true,
            active_power_flow = 0.0, reactive_power_flow = 0.0,
            arc = Arc(; from = b1, to = b2), r = 0.01, x = 0.2, primary_shunt = 0.0im,
            tap = 1.0, rating = 1.0, base_power = 100.0,
            control_objective = PSY.TransformerControlObjective.VOLTAGE,
            voltage_setpoint = (vmi + vma) / 2,
            ext = Dict{String, Any}("VMI1" => vmi, "VMA1" => vma)))
    end
    return sys
end

# REF(1) ─tap─ 2 ─line─ 3 ─line─ 4: a banded tap regulating bus 2, a STATCOM holding bus 3 at
# `vf`, and a continuous shunt with a zero-width band (a point setpoint, `vs`) at bus 4.
function _ss_mixed(vmi, vma; vf = 0.99, vs = 0.98)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0, 0.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0, 0.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0, 0.0)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230, 1.0, 0.0)
    _add_simple_load!(sys, b2, 40.0, 20.0)
    _add_simple_load!(sys, b3, 30.0, 15.0)
    _add_simple_load!(sys, b4, 20.0, 10.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.1, 0.0)
    _add_simple_line!(sys, b3, b4, 0.01, 0.1, 0.0)
    add_component!(sys, TapTransformer(; name = "t2", available = true,
        active_power_flow = 0.0, reactive_power_flow = 0.0,
        arc = Arc(; from = b1, to = b2), r = 0.005, x = 0.08, primary_shunt = 0.0im,
        tap = 1.0, rating = 1.0, base_power = 100.0,
        control_objective = PSY.TransformerControlObjective.VOLTAGE,
        voltage_setpoint = (vmi + vma) / 2,
        ext = Dict{String, Any}("VMI1" => vmi, "VMA1" => vma)))
    _add_facts_shunt!(sys, 3; voltage_setpoint = vf, max_shunt_current = 100.0)
    add_component!(sys, SwitchedAdmittance(; name = "c4", available = true, bus = b4,
        Y = 0.0im, initial_status = [0, 0], number_of_steps = [4, 2],
        Y_increase = [-0.05im, 0.1im], admittance_limits = (min = vs, max = vs),
        control_mode = PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE,
        ext = Dict{String, Any}("MODSW" => 2, "ADJM" => 0)))
    return sys
end

# REF(1) ─line─ 2, joined to load bus 3 (200 MW) by a phase shifter (angle steps over
# [−30°, 30°], `ntp` positions; continuous when `ntp` < 2) beside a parallel path 2 ─ 5 ─ 3, and
# a 50 MW unit at 4 beyond 3 (the shape of `_pst_two_area_system`, without areas). The shifter
# holds its MW flow inside [vmi, vma].
function _ss_pst(vmi, vma; ntp = 61)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0, 0.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0, 0.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0, 0.0)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PV, 230, 1.0, 0.0)
    b5 = _add_simple_bus!(sys, 5, ACBusTypes.PQ, 230, 1.0, 0.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.002, 0.02, 0.0)
    _add_simple_line!(sys, b2, b5, 0.002, 0.05, 0.0)
    _add_simple_line!(sys, b5, b3, 0.002, 0.05, 0.0)
    _add_simple_line!(sys, b3, b4, 0.002, 0.03, 0.0)
    _add_simple_load!(sys, b3, 200.0, 40.0)
    _add_simple_thermal_standard!(sys, b4, 0.5, 0.0)
    ctrl = Dict{String, Any}("COD1" => 3, "RMI1" => -30.0, "RMA1" => 30.0, "NTP1" => ntp,
        "VMI1" => vmi, "VMA1" => vma)
    add_component!(sys, PhaseShiftingTransformer(; name = "pst1", available = true,
        active_power_flow = 0.0, reactive_power_flow = 0.0,
        arc = Arc(; from = b2, to = b3), r = 0.002, x = 0.05, primary_shunt = 0.0im,
        tap = 1.0, α = 0.0, rating = 5.0, base_power = 100.0,
        control_objective = PSY.TransformerControlObjective.ACTIVE_POWER_FLOW, ext = ctrl))
    return sys
end

# ── What-ifs and the comparison ───────────────────────────────────────────────────────────────

# Scale the loads at bus numbers `buses` by `f` (only their reactive part with `q_only`).
function _ss_scale!(data, buses, f; q_only::Bool = false)
    bl = PF.get_bus_lookup(data)
    for b in buses
        ix = bl[b]
        q_only || (data.bus_active_power_withdrawals[ix, 1] *= f)
        data.bus_reactive_power_withdrawals[ix, 1] *= f
    end
    return
end

# Take a series branch (r + jx, no charging) between bus numbers `f` and `t` out of the Y-bus.
function _ss_open!(data, f, t, r, x)
    bl = PF.get_bus_lookup(data)
    i, j = bl[f], bl[t]
    A = data.power_network_matrix.data
    y = 1 / (r + im * x)
    A.nzval[PF._nz_index(A, i, i)] -= y
    A.nzval[PF._nz_index(A, j, j)] -= y
    A.nzval[PF._nz_index(A, i, j)] += y
    A.nzval[PF._nz_index(A, j, i)] += y
    return
end

_ss_positions(set) = (taps = [d.current for d in set.taps],
    shunts = [d.current for d in set.shunts], facts = [d.current for d in set.facts],
    psts = [d.current for d in set.phase_shifters])

# From-end complex power of every arc, from the arc admittances (synced to the device positions).
function _ss_flows(data)
    Yft = data.power_network_matrix.arc_admittance_from_to
    bl = PF.get_bus_lookup(data)
    fb = [bl[a[1]] for a in PNM.get_arc_axis(Yft)]
    V = data.bus_magnitude[:, 1] .* cis.(data.bus_angles[:, 1])
    return V[fb] .* conj.(Yft.data * V)
end

# Solve `build()` with its controls, apply `whatif!`, and regulate from there both ways, each on
# its own copy of the same start. Returns the continuation's data, the settled start's, its
# outcome, and the continuation's convergence and inner solves.
function _ss_pair(build, whatif!; pfkw = (;), settle_kw = (;), pftype = ACPolarPowerFlow)
    ds = map(1:2) do _
        data = PowerFlowData(pftype(; control_discrete_devices = true, pfkw...), build())
        @test with_logger(() -> solve_power_flow!(data), NullLogger())
        whatif!(data)
        data
    end
    dr, dset = ds
    pf = PF.get_pf(dr)
    kw = PF._sorted_kwargs(PF.get_solver_kwargs(pf))
    ok_ramp = with_logger(NullLogger()) do
        PF._ac_power_flow_with_area_relax!(dr, pf, 1; kw...)
    end
    n_ramp = PF.get_control_inner_solve_count(dr)
    out = with_logger(NullLogger()) do
        PF.settle_controls!(dset, pf, 1; kw..., settle_kw...)
    end
    return dr, dset, out, ok_ramp, n_ramp
end

# The settled start ended where the continuation did: the same grid positions exactly, the
# continuous devices on the same values to the finish's precision, voltages, angles and flows of
# two converged solves of one network.
function _ss_same_answer(dr, dset)
    pr = _ss_positions(PF.get_controlled_devices(dr))
    ps = _ss_positions(PF.get_controlled_devices(dset))
    @test pr.taps == ps.taps
    @test pr.psts == ps.psts
    sr, ss = PF.get_controlled_devices(dr).shunts, PF.get_controlled_devices(dset).shunts
    for (a, b) in zip(sr, ss)
        if a.continuous
            @test a.current ≈ b.current atol = 1e-6
        else
            @test a.current == b.current
        end
    end
    @test pr.facts ≈ ps.facts atol = 1e-6
    @test maximum(abs.(dr.bus_magnitude[:, 1] .- dset.bus_magnitude[:, 1])) <= 1e-9
    @test maximum(abs.(dr.bus_angles[:, 1] .- dset.bus_angles[:, 1])) <= 1e-9
    @test maximum(abs.(_ss_flows(dr) .- _ss_flows(dset))) <= 1e-6
    return
end

# Every banded device that snaps is on its grid, and inside its band or railed at the limit its
# error pushes it into: one level back from that limit takes the voltage further out (a check
# by one more solve, undone after).
function _ss_railed_right(data, d, s)
    k = findfirst(==(d.current), d.levels)
    isnothing(k) && return false
    kin = k == 1 ? 2 : (k == length(d.levels) ? k - 1 : nothing)
    (isnothing(kin) || length(d.levels) < 2) && return false
    pf = PF.get_pf(data)
    kw = PF._sorted_kwargs(PF.get_solver_kwargs(pf))
    snap = PF._snapshot_state(data, 1)
    p0 = d.current
    y0 = PF.measured_value(d, data, 1)
    blocks = d isa PF.ControlledSwitchedShunt ? copy(d.block_n) : nothing
    PF.apply_parameter!(d, data, d.levels[kin], 1)
    ok = with_logger(() -> PF._ctrl_solve!(pf, data, 1; kw...), NullLogger())
    y1 = PF.measured_value(d, data, 1)
    PF.apply_parameter!(d, data, p0, 1)
    isnothing(blocks) || (d.block_n .= blocks)
    PF._restore_state!(data, 1, snap)
    return ok && s * (y1 - y0) >= 0
end

function _ss_in_bands(data)
    set = PF.get_controlled_devices(data)
    tol = PF.CONTROL_TAP_BAND_TOL
    for d in set.taps
        d.band || continue
        @test d.current in d.levels || d.current == d.initial
        y = PF.measured_value(d, data, 1)
        s = y < d.v_lo - tol ? -1 : (y > d.v_hi + tol ? 1 : 0)
        @test s == 0 || _ss_railed_right(data, d, s)
    end
    for d in set.shunts
        (d.band && !d.continuous) || continue
        @test d.current in d.levels
        y = PF.measured_value(d, data, 1)
        s = y < d.vset_lo - tol ? -1 : (y > d.vset_hi + tol ? 1 : 0)
        @test s == 0 || _ss_railed_right(data, d, s)
    end
    return
end

# ── Single-answer fixtures: the continuation's positions ──────────────────────────────────────

@testset "settled start: nothing out of its band costs one solve" begin
    dr, ds, out, ok, n_ramp = _ss_pair(() -> _ss_feeders(6), d -> _ss_scale!(d, 11:16, 1.1))
    @test ok
    @test out.status === :settled
    @test out.reason == ""
    @test out.inner_solves == 1
    @test n_ramp >= 2
    _ss_same_answer(dr, ds)
    # Nothing changed at all: the same.
    dr, ds, out, ok, _ = _ss_pair(() -> _ss_feeders(6), d -> nothing)
    @test ok && out.status === :settled && out.inner_solves == 1
    _ss_same_answer(dr, ds)
end

@testset "settled start: an isolated tap below and above its band" begin
    # |V₂| ≈ 0.968 at tap 1.0: inside [0.95, 1.0] at the base. Load ×2.2 takes it below, the
    # tap steps down; inside [0.955, 0.975], load ×0.2 takes it above, the tap steps up.
    for (band, f, dir) in (((0.95, 1.0), 2.2, -1), ((0.955, 0.975), 0.2, 1))
        dr, ds, out, ok, n_ramp = _ss_pair(() -> _ss_tap_system(band...),
            d -> _ss_scale!(d, [2], f))
        @test ok
        @test out.status === :settled
        d = only(PF.get_controlled_devices(ds).taps)
        @test sign(d.current - 1.0) == dir
        _ss_same_answer(dr, ds)
        _ss_in_bands(ds)
        @test out.inner_solves <= n_ramp / 3
    end
end

@testset "settled start: a tap with no level left toward its band stays railed" begin
    # Taps over [0.97, 1.03] only: at load ×3.4 even the lowest leaves |V₂| below its band.
    dr, ds, out, ok, _ = _ss_pair(() -> _ss_tap_system(0.95, 1.0; lims = (0.97, 1.03)),
        d -> _ss_scale!(d, [2], 3.4))
    @test ok
    @test out.status === :settled
    d = only(PF.get_controlled_devices(ds).taps)
    @test d.current == d.p_min
    @test PF.measured_value(d, ds, 1) < d.v_lo
    _ss_same_answer(dr, ds)
    _ss_in_bands(ds)
end

@testset "settled start: a banded discrete shunt" begin
    # |V₃| ≈ 0.930 with the shunt off; load Q ×1.6 takes it below [0.92, 0.96].
    dr, ds, out, ok, n_ramp = _ss_pair(() -> _ss_shunt_system(0.92, 0.96),
        d -> _ss_scale!(d, [3], 1.6; q_only = true))
    @test ok
    @test out.status === :settled
    d = only(PF.get_controlled_devices(ds).shunts)
    @test d.current > 0.0
    @test d.block_n == d.level_blocks[findfirst(==(d.current), d.levels), :]
    _ss_same_answer(dr, ds)
    @test out.inner_solves <= n_ramp / 3
end

# Two equal units on one arc regulating one bus. The continuation's band settle can back one unit
# off alone (its solo retry), so the pair may end a level apart: the settled start, which ends in
# the same settle, ends where the continuation does.
@testset "settled start: a parallel tap pair" begin
    v = let data = PowerFlowData(ACPolarPowerFlow(), _ss_parallel_pair(0.5, 1.5))
        solve_power_flow!(data)
        data.bus_magnitude[PF.get_bus_lookup(data)[2], 1]
    end
    band = (v - 0.01, v + 0.02)
    for f in (1.5, 0.4)
        dr, ds, out, ok, _ = _ss_pair(() -> _ss_parallel_pair(band...),
            d -> _ss_scale!(d, [2, 3], f))
        @test ok
        @test out.status === :settled
        a, b = PF.get_controlled_devices(ds).taps
        @test a.current != 1.0 && b.current != 1.0
        @test sign(a.current - 1.0) == sign(b.current - 1.0)
        _ss_same_answer(dr, ds)
        _ss_in_bands(ds)
    end
end

@testset "settled start: a FACTS device and a zero-width shunt beside a tap out of its band" begin
    v = let data = PowerFlowData(ACPolarPowerFlow(), _ss_mixed(0.5, 1.5))
        solve_power_flow!(data)
        data.bus_magnitude[PF.get_bus_lookup(data)[2], 1]
    end
    dr, ds, out, ok, n_ramp = _ss_pair(() -> _ss_mixed(v - 0.01, v + 0.02),
        d -> _ss_scale!(d, [2, 3, 4], 1.6))
    @test ok
    @test out.status === :settled
    set = PF.get_controlled_devices(ds)
    @test only(set.taps).current != 1.0
    f, c = only(set.facts), only(set.shunts)
    @test abs(PF.measured_value(f, ds, 1) - f.vset) <= 1e-8 || f.saturated
    @test abs(PF.measured_value(c, ds, 1) - c.vset) <= 1e-8 || c.current in (c.b_min, c.b_max)
    _ss_same_answer(dr, ds)
    @test out.inner_solves < n_ramp
end

# ── Coupled fixtures: an answer inside every band ─────────────────────────────────────────────

@testset "settled start: interacting devices end inside their bands" begin
    for (build, whatif!) in (
        (() -> _ss_feeders(6), d -> _ss_scale!(d, 11:16, 1.8)),
        (() -> _ss_feeders(12), d -> _ss_scale!(d, 11:2:22, 2.0)),
        (() -> _ss_feeders(12; tie_x = 0.2 / 7), d -> _ss_scale!(d, 11:2:22, 2.0)),
        (() -> _ss_shunts(6), d -> _ss_scale!(d, 11:16, 1.4; q_only = true)),
        (() -> _ss_shunts(6), d -> _ss_scale!(d, [13], 1.8; q_only = true)),
    )
        dr, ds, out, ok, n_ramp = _ss_pair(build, whatif!)
        @test ok
        @test out.status === :settled
        _ss_in_bands(ds)
        @test out.inner_solves < n_ramp
    end
end

# ── The joint jump: coupled devices end where the continuation ends ──────────────────────────

# Coupled devices: the settled start either ends on the continuation's positions or sends the
# what-if to it; never a settled answer with a band broken.
function _ss_equal_or_ramp(build, whatif!)
    dr, ds, out, ok, n_ramp = _ss_pair(build, whatif!)
    @test ok
    @test out.status in (:settled, :needs_ramp)
    if out.status === :settled
        _ss_same_answer(dr, ds)
        _ss_in_bands(ds)
    end
    return out, n_ramp
end

@testset "settled start: coupled taps on tied feeders (the joint jump)" begin
    for (build, whatif!) in (
        (() -> _ss_feeders(6), d -> _ss_scale!(d, 11:16, 1.8)),
        (() -> _ss_feeders(12), d -> _ss_scale!(d, 11:2:22, 2.0)),
        (() -> _ss_feeders(12),
            d -> (_ss_scale!(d, 11:2:22, 2.0); _ss_open!(d, 15, 16, 0.01, 0.2))),
    )
        out, _ = _ss_equal_or_ramp(build, whatif!)
        @test out.status === :settled
    end
end

# Ties 7× stronger. The continuation's walk and the jump can end on different sets of positions,
# each inside every band (here 5 of the 12 taps differ, by up to 3.1e-3 p.u. of voltage). The
# settled start accepts such an answer: whether a what-if may keep it, or must run the
# continuation, is a ruling for the caller. Never a settled answer with a band broken.
@testset "settled start: strongly coupled taps: the same positions, or every band held" begin
    dr, ds, out, ok, n_ramp = _ss_pair(() -> _ss_feeders(12; tie_x = 0.2 / 7),
        d -> _ss_scale!(d, 11:2:22, 2.0))
    @test ok
    @test out.status === :settled
    if out.status === :settled
        _ss_in_bands(ds)
        pr = _ss_positions(PF.get_controlled_devices(dr)).taps
        ps = _ss_positions(PF.get_controlled_devices(ds)).taps
        @info "settled start, strongly coupled taps: $(count(pr .!= ps)) of $(length(pr)) \
            positions differ from the continuation's; $(out.inner_solves) inner solves \
            against $n_ramp"
        @test out.inner_solves <= n_ramp / 3
    end
end

@testset "settled start: coupled discrete shunts (the joint jump)" begin
    for whatif! in (d -> _ss_scale!(d, 11:16, 1.4; q_only = true),
        d -> _ss_scale!(d, [13], 1.8; q_only = true))
        out, _ = _ss_equal_or_ramp(() -> _ss_shunts(6), whatif!)
        @test out.status === :settled
    end
end

@testset "settled start: a phase shifter with levels out of its band" begin
    # ~101 MW on the shifter at the base, inside [80, 120]; load ×1.6 at bus 3 takes it above.
    dr, ds, out, ok, n_ramp = _ss_pair(() -> _ss_pst(80.0, 120.0), d -> _ss_scale!(d, [3], 1.6))
    @test ok
    @test out.status === :settled
    d = only(PF.get_controlled_devices(ds).phase_shifters)
    @test d.current != d.initial && d.current in d.levels
    @test d.v_lo - 1e-6 <= PF.measured_value(d, ds, 1) <= d.v_hi + 1e-6
    _ss_same_answer(dr, ds)
    @test out.inner_solves <= n_ramp / 3
end

@testset "settled start: without a sensitivity context the band settle walks (rectangular)" begin
    # No polar context, so no jump: the latched tap is walked from where it stands.
    for (band, f) in (((0.95, 1.0), 2.2), ((0.955, 0.975), 0.2))
        dr, ds, out, ok, _ = _ss_pair(() -> _ss_tap_system(band...),
            d -> _ss_scale!(d, [2], f);
            pftype = ACRectangularPowerFlow{NewtonRaphsonACPowerFlow})
        @test ok
        @test out.status === :settled
        _ss_same_answer(dr, ds)
    end
end

# ── Where the settled start gives no answer ───────────────────────────────────────────────────

@testset "settled start: the cases it sends to the continuation" begin
    # A tap with a point setpoint: the continuation drives it to the point and snaps it.
    _, ds, out, _, _ = _ss_pair(() -> _ss_tap_system(0.97, 0.97; band = false), d -> nothing)
    @test out.status === :needs_ramp
    @test out.reason == "a tap with no band off its setpoint"
    @test out.inner_solves == 1
    # A continuous phase shifter out of its band.
    _, ds, out, _, _ = _ss_pair(() -> _ss_pst(80.0, 120.0; ntp = 1),
        d -> _ss_scale!(d, [3], 1.6))
    @test out.status === :needs_ramp
    @test out.reason == "a continuous phase shifter out of its band"
    # Areas enrolled.
    data = PowerFlowData(ACPolarPowerFlow(; control_discrete_devices = true),
        _ss_tap_system(0.95, 1.0))
    push!(data.area_interchange.pristine_areas, PF.ControlledArea("A", 1, 0.0, 1))
    out = PF.settle_controls!(data)
    @test out.status === :needs_ramp && out.reason == "areas enrolled"
    @test out.inner_solves == 0
    # No device under control.
    data = PowerFlowData(ACPolarPowerFlow(), _ss_tap_system(0.95, 1.0))
    @test PF.settle_controls!(data).status === :needs_ramp
    # The held solve does not converge: the continuation's first solve would not either.
    _, ds, out, ok, _ = _ss_pair(() -> _ss_tap_system(0.95, 1.0), d -> _ss_scale!(d, [2], 8.0))
    @test !ok
    @test out.status === :failed
    @test out.inner_solves == 1
end

@testset "settled start: the inner-solve and time limits" begin
    build = () -> _ss_tap_system(0.95, 1.0)
    whatif! = d -> _ss_scale!(d, [2], 2.2)
    _, d_free, free, _, _ = _ss_pair(build, whatif!)
    @test free.status === :settled
    n = free.inner_solves
    @test n > 3
    # A limit the attempt does not reach changes nothing, and is disarmed after.
    _, d_lim, lim, _, _ = _ss_pair(build, whatif!; settle_kw = (; control_solve_limit = n))
    @test lim.status === :settled && lim.inner_solves == n
    @test d_lim.bus_magnitude == d_free.bus_magnitude
    @test _ss_positions(PF.get_controlled_devices(d_lim)) ==
          _ss_positions(PF.get_controlled_devices(d_free))
    set = PF.get_controlled_devices(d_lim)
    @test set.solve_limit[] == typemax(Int) && set.deadline[] == Inf
    @test !PF.get_control_solve_limit_reached(d_lim)
    # Inside the attempt: it stops at exactly that count, the same way each time.
    runs = map(1:2) do _
        _, d, o, _, _ = _ss_pair(build, whatif!; settle_kw = (; control_solve_limit = 3))
        @test o.status === :needs_ramp
        @test occursin("inner-solve limit of 3", o.reason)
        @test PF.get_control_solves_started(d) == 3
        @test PF.get_control_solve_limit_reached(d)
        d.bus_magnitude[:, 1]
    end
    @test runs[1] == runs[2]
    # An early return clears the flags a limit left.
    _, d, o, _, _ = _ss_pair(build, whatif!; settle_kw = (; control_solve_limit = 3))
    @test PF.get_control_solve_limit_reached(d)
    push!(d.area_interchange.pristine_areas, PF.ControlledArea("A", 1, 0.0, 1))
    @test PF.settle_controls!(d).reason == "areas enrolled"
    @test !PF.get_control_solve_limit_reached(d) && PF.get_control_solves_started(d) == 0
    # None at all.
    _, d, o, _, _ = _ss_pair(build, whatif!; settle_kw = (; control_solve_limit = 0))
    @test o.status === :needs_ramp && o.inner_solves == 0
    # A time limit already passed.
    _, d, o, _, _ = _ss_pair(build, whatif!; settle_kw = (; control_time_limit = 0.0))
    @test o.status === :needs_ramp && occursin("time limit", o.reason)
    @test PF.get_control_time_limit_reached(d)
end

@testset "settled start: the inner-solve bound on interacting taps" begin
    _, ds, out, ok, n_ramp = _ss_pair(() -> _ss_feeders(12), d -> _ss_scale!(d, 11:2:22, 2.0))
    @test ok
    @info "settled start, 12 feeders: settled $(out.inner_solves), ramp $n_ramp"
    @test out.inner_solves <= n_ramp / 3
end

# ── Off the grid by less than the settle tolerance ───────────────────────────────────────────

# The band's lower edge a hair (`δ`) above the voltage the what-if leaves with every device held:
# the jump's step is then smaller than the device's settle tolerance. The answer is on a level and
# inside the band, or the what-if goes to the continuation.
function _ss_held_v(build, bus, whatif!)
    data = PowerFlowData(ACPolarPowerFlow(; control_discrete_devices = true), build())
    @test with_logger(() -> solve_power_flow!(data), NullLogger())
    whatif!(data)
    pf = PF.get_pf(data)
    kw = PF._sorted_kwargs(PF.get_solver_kwargs(pf))
    @test with_logger(() -> PF._ctrl_solve!(pf, data, 1; kw...), NullLogger())
    return data.bus_magnitude[PF.get_bus_lookup(data)[bus], 1]
end

@testset "settled start: a band edge a hair from the held voltage" begin
    for (build, bus, width, whatif!, devs) in (
        ((lo, hi) -> _ss_tap_system(lo, hi), 2, 0.04, d -> _ss_scale!(d, [2], 1.05),
            set -> set.taps),
        ((lo, hi) -> _ss_shunt_system(lo, hi), 3, 0.03,
            d -> _ss_scale!(d, [3], 1.05; q_only = true), set -> set.shunts),
    )
        v = _ss_held_v(() -> build(0.5, 1.5), bus, whatif!)
        for δ in (2e-6, 5e-6, 2e-5)
            lo = v + δ
            _, ds, out, ok, _ = _ss_pair(() -> build(lo, lo + width), whatif!)
            @test ok
            @test out.status in (:settled, :needs_ramp)
            d = only(devs(PF.get_controlled_devices(ds)))
            if out.status === :settled
                @test d.current in d.levels
                @test PF.band_edges(d)[1] - PF.CONTROL_TAP_BAND_TOL <=
                      PF.measured_value(d, ds, 1) <= PF.band_edges(d)[2] + PF.CONTROL_TAP_BAND_TOL
                _ss_in_bands(ds)
            end
        end
    end
end

# ── The check itself ───────────────────────────────────────────────────────────────────────────

_ss_verify(data, dVdp) = PF._settled_verify(PF.get_controlled_devices(data), data, 1, dVdp,
    fill(false, length(dVdp)))

@testset "settled start: the check rejects what it cannot vouch for" begin
    # A tap on a level inside its band passes; moved off its grid, or its band moved away from
    # its voltage with levels left toward it, it does not.
    data = PowerFlowData(ACPolarPowerFlow(; control_discrete_devices = true),
        _ss_tap_system(0.95, 1.0))
    @test with_logger(() -> solve_power_flow!(data), NullLogger())
    d = only(PF.get_controlled_devices(data).taps)
    @test isnothing(_ss_verify(data, [1.0]))
    p0 = d.current
    d.current = p0 + 1e-7
    @test _ss_verify(data, [1.0]) == "a tap off its grid"
    d.current = p0
    y = PF.measured_value(d, data, 1)
    d.v_lo, d.v_hi = y + 0.01, y + 0.03
    @test _ss_verify(data, [1.0]) == "a tap left outside its band"
    @test _ss_verify(data, [-1.0]) == "a tap left outside its band"

    # A FACTS device off its setpoint, and at its limit: accepted only at the limit its error
    # pushes it into, and only at that limit (not within the continuation's 2 % of it).
    v = let data = PowerFlowData(ACPolarPowerFlow(), _ss_mixed(0.5, 1.5))
        solve_power_flow!(data)
        data.bus_magnitude[PF.get_bus_lookup(data)[2], 1]
    end
    data = PowerFlowData(ACPolarPowerFlow(; control_discrete_devices = true),
        _ss_mixed(v - 0.01, v + 0.02))
    @test with_logger(() -> solve_power_flow!(data), NullLogger())
    set = PF.get_controlled_devices(data)
    f = only(set.facts)
    g = zeros(length(set.taps) + length(set.shunts) + length(set.facts) +
              length(set.phase_shifters))
    g[length(set.taps) + length(set.shunts) + 1] = 1.0
    @test isnothing(_ss_verify(data, g))
    y = PF.measured_value(f, data, 1)
    b_lim = PF._facts_b_limit(f, y)
    f.vset = y + 0.01                     # voltage below its setpoint: wants the upper limit
    @test _ss_verify(data, g) == "a FACTS device off its setpoint"
    for gain in (g, zero(g))              # the measured gain, or the physical sign
        f.current = b_lim
        @test isnothing(_ss_verify(data, gain))
        f.current = -b_lim
        @test _ss_verify(data, gain) == "a FACTS device off its setpoint"
        f.current = 0.99 * b_lim
        @test _ss_verify(data, gain) == "a FACTS device off its setpoint"
    end
    f.vset = y - 0.01                     # above its setpoint: wants the lower limit
    f.current = -b_lim
    @test isnothing(_ss_verify(data, g))
    f.current = b_lim
    @test _ss_verify(data, g) == "a FACTS device off its setpoint"
end
