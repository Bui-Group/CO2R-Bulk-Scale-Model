# Stage 5 results page: the node fields of one cached run at the page's times, the sheet coordinates of every roll
# node, the temperature at the reference's cut point over the whole cycle, and the target ranges T9-T16 (post-
# processing of stored states only; nothing is solved).
#   julia --project=. -t 8 scripts/stage5_page_extract.jl <run> [half|full] [dir=<run directory>] [out=<page directory>]
#         [mix=none|approx] [pmass=lumped|consistent]
# <run> is the run's cache name under output_stage5 (dir= reads another workspace's cache, read only). Writes to out=
# (default <run directory>/page): fields.f32 (times × fields × nodes, Float32, NaN where a field is undefined),
# sheet.f32 (nodes × (s, unit, layer, roll); NaN off the rolls), sheet_mat.f32 (nodes × s in each roll material
# neg, sep, pos, Cu, Al; NaN where the node does not touch it), probe.csv, meta.json.
# The heat source Q_h (and with it T16 and the field q) depends on the run's MIXING_HEAT, so the model is built with the
# run's own setting: from its name (run_stage5.jl names it, `_mixapprox` / `_mixnone`, since the default changed on 14
# October 2026; earlier caches carry no mix token and ran without it), the particle mass likewise (`_pmassconsistent`),
# and the mesh variant from `s5_half_` / `s5_full_`; an explicit argument overrides the name.

using LiIon3D, Printf, LinearAlgebra, SHA
const L3 = LiIon3D
include(joinpath(@__DIR__, "stage_common.jl"))

arg(k, d) = (a = findfirst(s -> startswith(s, k * "="), ARGS); a === nothing ? d : String(split(ARGS[a], "=", limit = 2)[2]))
run = ARGS[1]
dir = arg("dir", joinpath(L3.REPO, "output_stage5", run))
runname = basename(normpath(dir))
variant = "half" in ARGS ? "half" : "full" in ARGS ? "full" : startswith(runname, "s5_half") ? "half" : "full"
mixtok = match(r"_mix(approx|none)(?:_|$)", runname)
MIX = Symbol(arg("mix", mixtok === nothing ? "none" : mixtok[1]))
PMASS = Symbol(arg("pmass", occursin(r"_pmassconsistent(?:_|$)", runname) ? "consistent" : "lumped"))
out = arg("out", joinpath(dir, "page")); mkpath(out)
say(x...) = (println(x...); flush(stdout))

cell = build_cell(PT; MIXING_HEAT = MIX)
d = L3.load_mesh3d(joinpath(L3.REPO, "data", "mesh3d", variant))
m = L3.build_mesh3d(cell, PT, d.X, d.conn, d.role; ground_nodes = d.ground, term_nodes = d.term, conv_faces = d.conv,
                    slaves = d.slaves, Apaired = variant == "half" ? cell.A_pos / 2 : cell.A_pos, Nr_neg = 10, Nr_pos = 10,
                    CORE = :separator, spec = (mesh = "page",))
ctx = L3.make_ctx3d(cell, m; pt = PT, THERMAL = true, SEGREGATED = true, PARTICLE_MASS = PMASS)
ly = ctx.ly; n = ly.n; nn = m.nn
say("== page extraction: ", run, " (", dir, "), ", variant, " cell, ", nn, " nodes, ", n, " unknowns")
say("   run settings: MIXING_HEAT = ", MIX, mixtok === nothing && !any(startswith("mix="), ARGS) ? " (no mix token in the name: an earlier run, without it)" : "",
    ", PARTICLE_MASS = ", PMASS, "; heat-of-mixing term in Q_h: ", ctx.mixing != 0 ? "on" : "off")

# stored states: (t, tag) rows of thermal.csv, state k at offset (k-1)·8n of states.bin
rows = [split(l, ',')[1:2] for l in eachline(joinpath(dir, "thermal.csv"))][2:end]
tk = [(parse(Float64, r[1]), String(r[2])) for r in rows]
function state(k)
    u = zeros(n)
    open(joinpath(dir, "states.bin")) do f
        seek(f, 8 * n * (k - 1)); read!(f, u)
    end
    return u
end
idx(t, tag) = findfirst(r -> abs(r[1] - t) < 1e-3 && r[2] == tag, tk)
"The state at time t: stored (exact) or linear between the stored states either side (same mode)."
function state_at(t, tag)
    k = idx(t, tag)
    k === nothing || return state(k), "stored ($tag)", t
    a = findlast(r -> r[1] < t && r[2] == "step", tk); b = findfirst(r -> r[1] > t && r[2] == "step", tk)
    ta, tb = tk[a][1], tk[b][1]
    w = (t - ta) / (tb - ta)
    return (1 - w) .* state(a) .+ w .* state(b), @sprintf("interpolated %.3f–%.3f s (w %.3f)", ta, tb, w), t
end

# the page's times (the slides': 60 s and 3060 s of discharge, 60 s of charge = 3644.165 s, 6120 s; the switch; ends)
TIMES = [(0.0, "init", "t = 0 (consistent initial state)"), (60.0, "step", "60 s of discharge (F4, F6)"),
         (3060.0, "step", "3060 s of discharge (F4, F6)"), (3079.1651, "pre", "end of CC discharge (switch, before)"),
         (3644.1651, "step", "60 s of charge (F7)"), (6120.0, "step", "6120 s: 2536 s of charge (F2, F3, F7–F13, T9–T16)"),
         (7802.8485, "pre", "end of the cycle")]
FIELDS = ["T", "phis", "phil", "cl", "soc", "iloc", "q"]

# nodal volumes (heat-source density) and the side of each solid node (copper: φ_s vs ground; aluminium: φ_s − E)
Vn = zeros(nn); side = zeros(Int8, nn)
for e in eachindex(m.conn)
    r = m.role[e]
    for (k, i) in enumerate(m.conn[e])
        Vn[i] += m.w[e][k]
        if L3.r3_copper(r) || r == L3.R3_NEG
            side[i] = 1
        elseif L3.r3_aluminium(r) || r == L3.R3_POS
            side[i] = 2
        end
    end
end
function fields(u)
    F = fill(NaN32, length(FIELDS), nn)
    q = zeros(nn); L3.Q_OUT[] = q
    Fr = zeros(ly.nraw); ctx.phase = :full; L3.residual3d_raw!(Fr, u, ctx); L3.Q_OUT[] = nothing
    E = u[ly.E]
    η = fill(NaN, nn)
    for i in 1:nn
        T = L3.temp3(ctx, u, i)
        F[1, i] = T
        if m.has_s[i]
            ϕ = L3.phis3(u, ly, m, i)
            F[2, i] = 1e3 * (side[i] == 2 ? ϕ - E : ϕ)
        end
        if ly.phil[i] > 0
            F[3, i] = 1e3 * u[ly.phil[i]]
            F[4, i] = exp(u[ly.c[i]])
        end
        k = m.elec[i]
        if k > 0
            el = L3.electrode(cell, k)
            th = ly.th[i]
            F[5, i] = 3 * sum(m.Mr[k] .* u[th])
            il, ηi = L3.iloc(cell, el, u[last(th)], exp(u[ly.c[i]]), L3.phis3(u, ly, m, i), u[ly.phil[i]], T)
            F[6, i] = il; η[i] = ηi
        end
        Vn[i] > 0 && (F[7, i] = q[i] / Vn[i])
    end
    return F, η
end

meta = Dict{String,Any}("run" => runname, "variant" => variant, "fields" => FIELDS, "times" => Any[],
                        "mixing_heat" => string(MIX), "particle_mass" => string(PMASS))
roles = [m.role[e] for e in eachindex(m.conn)]
nodes_of(rs) = (sel = falses(nn); for e in eachindex(m.conn); roles[e] in rs && (sel[m.conn[e]] .= true); end; sel)
open(joinpath(out, "fields.f32"), "w") do io
    for (t, tag, label) in TIMES
        u, how, _ = state_at(t, tag)
        F, η = fields(u)
        write(io, F)
        rng(v) = (v = filter(isfinite, v); isempty(v) ? [NaN, NaN] : [minimum(v), maximum(v)])
        push!(meta["times"], Dict("t" => t, "tag" => tag, "label" => label, "source" => how, "E" => u[ly.E],
                                  "I" => u[ly.iapp] * m.Apaired * (variant == "half" ? 2 : 1),
                                  "ranges" => Dict(FIELDS[f] => rng(F[f, :]) for f in eachindex(FIELDS))))
        # the target ranges (verification_targets.md)
        tg = Dict{String,Any}()
        al = nodes_of([L3.R3_AL, L3.R3_PTAB, L3.R3_PCON]); cu = nodes_of([L3.R3_CU, L3.R3_NTAB, L3.R3_NCON])
        tg["T9_al_mV"] = rng(F[2, al]); tg["T10_cu_mV"] = rng(F[2, cu])
        uni3 = nodes_of(collect(1:10)); ext = nodes_of([L3.R3_STEEL, L3.R3_RUBBER, L3.R3_AIR])
        Tu = F[1, :]; iu = findall(uni3)
        imin = iu[argmin(Tu[iu])]; imax = iu[argmax(Tu[iu])]
        tg["T11_uni3_K"] = [Tu[imin], Tu[imax]]; tg["T11_loc_min"] = m.X[:, imin]; tg["T11_loc_max"] = m.X[:, imax]
        Tall = Float64.(Tu); jmin = argmin(Tall); jmax = argmax(Tall)
        tg["T_all_K"] = [Tall[jmin], Tall[jmax]]; tg["T_all_loc_min"] = m.X[:, jmin]; tg["T_all_loc_max"] = m.X[:, jmax]
        tg["T12_ext_K"] = rng(F[1, ext])
        neg = findall(==(1), m.elec); pos = findall(==(2), m.elec)
        tg["T13_soc_neg"] = rng(F[5, neg]); tg["T13_soc_pos"] = rng(F[5, pos])
        tg["T14_eta_neg_mV"] = 1e3 .* rng(η[neg]); tg["T14_eta_pos_mV"] = 1e3 .* rng(η[pos])
        tg["T15_iloc_neg"] = rng(F[6, neg]); tg["T15_absiloc_pos"] = rng(abs.(F[6, pos]))
        qq = filter(x -> isfinite(x) && x > 0, F[7, :]); tg["T16_lnq"] = isempty(qq) ? [NaN, NaN] : [log(minimum(qq)), log(maximum(qq))]
        meta["times"][end]["targets"] = tg
        say(@sprintf("   t = %9.3f s (%s): E %.6f V, T %.3f..%.3f K", t, how, u[ly.E], Tall[jmin], Tall[jmax]))
    end
end

# sheet coordinates of the roll nodes (meshgen2d.jl: s from the outer sheet end). The work plane (data/geometry.csv:
# origin X0, Y0; local x = −X, local y = −Y, as src/meshgen2d.jl, cvfe2d.jl, geometry.jl and stage0_crosssection.py):
# x_wp = X0 − X, y_wp = Y0 − Y for roll 1 (Y < Y0) and Y − Y0 for roll 2, its mirror image about Y = Y0. The decoded
# half-annuli are straight-sided polygons (8 chords left, 6 right): a point on a chord is moved to the exact arc at its
# angle before the lookup. A node is located in a layer of each roll material it touches (an interface node has one
# position per side: across a unit boundary the two differ by a winding), sheet_mat.f32; sheet.f32 keeps one position
# per node (its electrode's coating first, then a foil, then a separator).
_, grows = L3.read_csv_dicts(L3.datapath("geometry.csv"))
const X0, Y0 = parse.(Float64, split(strip(only(r for r in grows if startswith(r["quantity"], "work plane origin"))["value"],
                                           ['(', ')', ' ']), ',')[1:2])
R = build_roll(PT)
nsegs = (8, 6)
const PARTS = Dict(:lower_right => :LR, :lower_left => :LL, :annulus_left => :annL, :upper_left => :UL,
                   :upper_right => :UR, :annulus_right => :annR)
const NU = round(Int, pval(PT, "P.N_units"))
function locate(x, y, mat)
    for p in R.pieces
        p.material === mat || continue
        if p.shape === :rect
            (p.x0 - 1e-9 <= x <= p.x1 + 1e-9 && p.y0 - 1e-9 <= y <= p.y1 + 1e-9) || continue
            xe, ye = x, y
        else
            dx, dy = x - p.x0, y - p.y0
            (p.side < 0 ? dx <= 1e-9 : dx >= -1e-9) || continue
            r = hypot(dx, dy); φ = atan(dy, dx)
            α = p.side < 0 ? mod(φ - π / 2, 2π) : mod(π / 2 - φ, 2π)          # 0 at the top, π at the bottom
            α > π + 1e-9 && continue
            ns = p.side < 0 ? nsegs[1] : nsegs[2]; Δ = π / ns
            mid = (clamp(floor(Int, α / Δ), 0, ns - 1) + 0.5) * Δ
            rx = r * cos(α - mid) / cos(Δ / 2)
            (p.r0 - 1e-9 <= rx <= p.r1 + 1e-9) || continue
            xe, ye = p.x0 + rx * cos(φ), p.y0 + rx * sin(φ)
        end
        part = PARTS[p.part]; u = p.unit == 0 ? NU : p.unit
        return (piece = part, unit = u, layer = p.layer, s = L3.sheet_s(PT, part, u, xe, ye))
    end
    return nothing
end
wp(i) = (X0 - m.X[1, i], abs(m.X[2, i] - Y0))
MATS = (:neg, :sep, :pos, :Cu, :Al)                          # sheet_mat.f32 columns: the page builder's roles 0..4
ROLEMAT = Dict(L3.R3_NEG => 1, L3.R3_SEP => 2, L3.R3_POS => 3, L3.R3_CU => 4, L3.R3_AL => 5)
touch = falses(5, nn)
for e in eachindex(m.conn)
    k = get(ROLEMAT, roles[e], 0)
    k > 0 && (touch[k, m.conn[e]] .= true)
end
rollrole = vec(any(touch; dims = 1))
S = fill(NaN32, 4, nn); SM = fill(NaN32, 5, nn); Q = Vector{Any}(nothing, nn)
Threads.@threads for i in 1:nn
    rollrole[i] || continue
    x, y = wp(i)
    for k in 1:5
        touch[k, i] || continue
        q = locate(x, y, MATS[k])
        q === nothing && continue
        SM[k, i] = q.s
    end
    order = m.elec[i] == 1 ? (1, 4, 5, 2, 3) : m.elec[i] == 2 ? (3, 5, 4, 2, 1) : (4, 5, 2, 1, 3)
    for k in order
        (touch[k, i] && isfinite(SM[k, i])) || continue
        q = locate(x, y, MATS[k]); Q[i] = q
        S[1, i] = q.s; S[2, i] = q.unit; S[3, i] = q.layer; S[4, i] = m.X[2, i] < Y0 ? 1 : 2
        break
    end
end
write(joinpath(out, "sheet.f32"), S)
write(joinpath(out, "sheet_mat.f32"), SM)
nfail = count(i -> rollrole[i] && any(k -> touch[k, i] && isnan(SM[k, i]), 1:5), 1:nn)
meta["sheet_unlocated"] = nfail
say(@sprintf("   sheet coordinates (x_wp = X0 − X, y_wp = |Y − Y0|; X0 %.4f, Y0 %.5f m): %d roll nodes, %d with a material not located",
             X0, Y0, count(rollrole), nfail))

# checks of the sheet coordinates (recorded in meta.json)
chk = Dict{String,Any}()
el = findall(>(0), m.elec)
own = count(i -> Q[i] !== nothing && Q[i].layer > 0 && R.layer_mat[Q[i].layer] === (m.elec[i] == 1 ? :neg : :pos), el)
chk["electrode_nodes"] = length(el); chk["electrode_nodes_in_own_coating"] = own
chk["unlocated_by_material"] = Dict(string(MATS[k]) => count(i -> touch[k, i] && isnan(SM[k, i]), 1:nn) for k in 1:5)
say(@sprintf("   electrode nodes located in a coating of their own electrode: %d of %d; unlocated by material: %s", own,
             length(el), join(["$(MATS[k]) $(chk["unlocated_by_material"][string(MATS[k])])" for k in 1:5], ", ")))
# the sheet length: from the outer end (unit 1 at x_wp = W_straight_short) to the inner end (unit NU's upper left at x_wp = 0)
st, ln = L3.sheet_segments(PT, NU)
Lsheet = st[(:UL, NU)] + ln[(:UL, NU)]
chk["sheet_length_mm"] = 1e3 * Lsheet
for roll in (1, 2), k in 1:5
    v = [SM[k, i] for i in 1:nn if touch[k, i] && isfinite(SM[k, i]) && (m.X[2, i] < Y0) == (roll == 1)]
    isempty(v) && continue
    chk["s_range_mm_roll$(roll)_$(MATS[k])"] = 1e3 .* [minimum(v), maximum(v)]
end
say(@sprintf("   sheet length %.3f mm; s ranges (mm), roll 1 / roll 2: %s", 1e3 * Lsheet,
             join([@sprintf("%s %.3f..%.3f / %.3f..%.3f", MATS[k], chk["s_range_mm_roll1_$(MATS[k])"]..., chk["s_range_mm_roll2_$(MATS[k])"]...) for k in 1:5], "; ")))
# the tabs: the pair's masters under each tab (foil-top nodes) against the tab footprints of data/xsec/roll1_tabs.csv
_, trows = L3.read_csv_dicts(joinpath(L3.datapath("xsec"), "roll1_tabs.csv"))
tabchk = Any[]
for (role, foil, k) in ((L3.R3_PTAB, :Al, 5), (L3.R3_NTAB, :Cu, 4))
    rname = role == L3.R3_PTAB ? "pos_tab" : "neg_tab"
    fp = [(parse(Float64, r["xmin"]), parse(Float64, r["xmax"]), parse(Float64, r["ymin"]), parse(Float64, r["ymax"]))
          for r in trows if r["role"] == rname]
    tabnodes = falses(nn)
    for e in eachindex(m.conn)
        roles[e] == role && (tabnodes[m.conn[e]] .= true)
    end
    for roll in (1, 2)
        ms = Int[]
        for s_ in findall(m.slave)
            (tabnodes[s_] && (m.X[2, s_] < Y0) == (roll == 1)) || continue
            for mm in m.smaster[s_]
                touch[k, mm] && !(mm in ms) && push!(ms, mm)
            end
        end
        isempty(ms) && continue
        xw = [wp(i)[1] for i in ms]
        # each footprint (roll 1; roll 2 mirrored about Y0): the masters inside it, their layer, unit and s range
        for (j, f) in enumerate(fp)
            ylo, yhi = roll == 1 ? (f[3], f[4]) : (2Y0 - f[4], 2Y0 - f[3])
            inside = [i for i in ms if f[1] - 1e-9 <= m.X[1, i] <= f[2] + 1e-9 && ylo - 1e-9 <= m.X[2, i] <= yhi + 1e-9]
            isempty(inside) && (push!(tabchk, Dict("roll" => roll, "tab" => rname, "footprint" => j, "masters" => 0)); continue)
            qf = [locate(wp(i)..., foil) for i in inside]                # each master's place in the foil itself
            us = unique([q === nothing ? -1 : q.unit for q in qf])
            ls = unique([q === nothing ? -1 : q.layer for q in qf])
            ps = unique([q === nothing ? "none" : string(q.piece) for q in qf])
            sv = [SM[k, i] for i in inside]
            push!(tabchk, Dict("roll" => roll, "tab" => rname, "footprint" => j, "masters" => length(inside),
                               "x_wp_mm" => 1e3 .* [X0 - f[2], X0 - f[1]], "x_wp_masters_mm" => 1e3 .* collect(extrema(wp(i)[1] for i in inside)),
                               "units" => us, "layers" => ls, "pieces" => ps, "s_mm" => 1e3 .* [minimum(sv), maximum(sv)]))
        end
        nin = sum(get(t, "masters", 0) for t in tabchk if t["roll"] == roll && t["tab"] == rname)
        say(@sprintf("   %s, roll %d: %d masters under the tabs, x_wp %.3f..%.3f mm (footprints %.1f..%.1f mm), %d inside the %d footprints; units %s, layers %s, pieces %s",
                     rname, roll, length(ms), 1e3 * minimum(xw), 1e3 * maximum(xw), 1e3 * (X0 - maximum(f[2] for f in fp)),
                     1e3 * (X0 - minimum(f[1] for f in fp)), nin, length(fp),
                     join(sort(unique(vcat([t["units"] for t in tabchk if t["roll"] == roll && t["tab"] == rname && t["masters"] > 0]...))), ","),
                     join(sort(unique(vcat([t["layers"] for t in tabchk if t["roll"] == roll && t["tab"] == rname && t["masters"] > 0]...))), ","),
                     join(sort(unique(vcat([t["pieces"] for t in tabchk if t["roll"] == roll && t["tab"] == rname && t["masters"] > 0]...))), ",")))
    end
end
chk["tabs"] = tabchk
# roll 2 mirrors roll 1: every roll-2 node's mirror image (X, 2Y0 − Y, Z) is a roll-1 node with the same positions
key(x, y, z) = (round(Int, x * 1e8), round(Int, y * 1e8), round(Int, z * 1e8))
r1 = Dict{NTuple{3,Int},Int}()
for i in 1:nn
    rollrole[i] && m.X[2, i] < Y0 && (r1[key(m.X[1, i], m.X[2, i], m.X[3, i])] = i)
end
n2 = 0; nmir = 0; nsame = 0; dsmax = 0.0
for i in 1:nn
    (rollrole[i] && m.X[2, i] > Y0) || continue
    global n2 += 1
    j = get(r1, key(m.X[1, i], 2Y0 - m.X[2, i], m.X[3, i]), 0)
    j == 0 && continue
    global nmir += 1
    same = all(k -> touch[k, i] == touch[k, j] && (isnan(SM[k, i]) == isnan(SM[k, j])), 1:5)
    dmx = maximum((touch[k, i] && isfinite(SM[k, i]) && isfinite(SM[k, j])) ? abs(SM[k, i] - SM[k, j]) : 0.0 for k in 1:5)
    global dsmax = max(dsmax, dmx)
    (same && dmx < 1e-6) && (global nsame += 1)
end
chk["mirror"] = Dict("roll2_nodes" => n2, "roll1_nodes" => length(r1), "with_mirror_node" => nmir,
                     "same_positions" => nsame, "max_ds_mm" => 1e3 * dsmax)
say(@sprintf("   mirror: %d roll-2 nodes (roll 1: %d), %d with a roll-1 node at (X, 2Y0 − Y, Z), %d of them with the same materials and s (max |Δs| %.2e mm)",
             n2, length(r1), nmir, nsame, 1e3 * dsmax))
meta["sheet_checks"] = chk

# T at the cut point (0.0875, 0.013812, 0.16485) m over every stored state: the element containing it, its shape
# functions at the point (Newton on the reference coordinates)
P = [0.0875, 0.013812, 0.16485]
function contains(e)
    nodes = m.conn[e]; Xe = m.X[:, nodes]
    all(minimum(Xe; dims = 2)[:] .- 1e-9 .<= P .<= maximum(Xe; dims = 2)[:] .+ 1e-9) || return nothing
    k = length(nodes); ξ = k == 4 ? [0.25, 0.25, 0.25] : k == 6 ? [1 / 3, 1 / 3, 0.0] : [0.0, 0.0, 0.0]
    for _ in 1:30
        k == 4 && (N = [1 - sum(ξ), ξ[1], ξ[2], ξ[3]]; dN = [-1 -1 -1; 1 0 0; 0 1 0; 0 0 1.0])
        k != 4 && ((N, dN) = L3.shape3d(k, ξ...))
        r = Xe * N .- P
        maximum(abs, r) < 1e-13 && break
        ξ .-= (Xe * dN) \ r
    end
    k == 4 && (N = [1 - sum(ξ), ξ[1], ξ[2], ξ[3]])
    k != 4 && ((N, _) = L3.shape3d(k, ξ...))
    return all(N .>= -1e-6) ? (nodes, N) : nothing
end
hit = nothing
for e in eachindex(m.conn)
    global hit
    hit = contains(e); hit === nothing || break
end
open(joinpath(out, "probe.csv"), "w") do f
    println(f, "t,tag,E_V,I_A,T_K")
    for (k, (t, tag)) in enumerate(tk)
        u = state(k)
        T = sum(hit[2][j] * L3.temp3(ctx, u, hit[1][j]) for j in eachindex(hit[1]))
        @printf(f, "%.6f,%s,%.9f,%.6f,%.6f\n", t, tag, u[ly.E], u[ly.iapp] * m.Apaired * (variant == "half" ? 2 : 1), T)
    end
end
say("   cut point: element of ", length(hit[1]), " nodes; ", length(tk), " states")

# mesh and run statistics
cnt = Dict(k => count(e -> length(e) == k, m.conn) for k in (4, 5, 6, 8))
meta["mesh"] = Dict("nodes" => nn, "elements" => length(m.conn), "tet" => cnt[4], "pyramid" => cnt[5], "prism" => cnt[6],
                    "hex" => cnt[8], "slaves" => count(m.slave), "unknowns" => n, "nraw" => ly.nraw,
                    "field_unknowns" => length(L3.condenser(ctx).f), "particle_unknowns" => n - length(L3.condenser(ctx).f),
                    "phil" => count(>(0), ly.phil), "cl" => count(>(0), ly.c), "phis" => count(>(0), ly.phis),
                    "T" => count(>(0), ly.Tn), "electrode_nodes" => count(>(0), m.elec))
open(joinpath(out, "meta.json"), "w") do f
    # a small JSON writer (no package): numbers, strings, vectors, dicts
    js(x::AbstractString) = "\"" * replace(x, "\\" => "\\\\", "\"" => "\\\"") * "\""
    js(x::Real) = isfinite(x) ? repr(Float64(x)) : "null"
    js(x::Integer) = string(x)
    js(x::AbstractVector) = "[" * join(js.(x), ",") * "]"
    js(x::AbstractDict) = "{" * join([js(string(k)) * ":" * js(v) for (k, v) in x], ",") * "}"
    js(x::Symbol) = js(string(x))
    print(f, js(meta))
end
say("== done")
