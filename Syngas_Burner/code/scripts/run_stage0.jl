# Stage 0 driver (guide §14.2): manifest; parameters (hash, status counts, switches); every derived quantity recomputed
# (G0.1); NASA checks (G0.2); the reference's Tables 1–2 (G0.3); Bilger's Z (G0.4); Burke–Schumann (G0.5); every mesh
# (G0.6); expected magnitudes (G0.7); the flame A data read back (G0.8); the CSV exports for P2, P16, P17, P18; the gate
# table and the summary. No solve, nothing to cache but the exports. Exits (never starts Stage 1).
#
#   julia --project -t <threads> scripts/run_stage0.jl runs/stage0_default.toml
#
# Runs on [workstation] only (guide §16.3).

using SyngasJet
using SyngasJet: nasa_checks, comsol_table_checks, bilger_checks, bs_checks, bs_Y, bs_h, bs_T, fuel_inlet_Y, coflow_inlet_Y,
                 cp_species, h_species, D_mix, mass_to_mole, density, kays_crawford, Sc_T, mesh_ids, block, area_z,
                 layout_counts, fmt17, read_derived_csv, exact_fluid_volume, Mesh, I_N2, I_O2, I_H2, NELEMENTS,
                 element_fractions, mesh_id64, matches_shown, print_switches
using Printf, TOML, Dates

const ROOT = normpath(joinpath(@__DIR__, ".."))
const T_START = time()

"One CSV field: floats with 17 significant digits; a field containing a comma or a quote is quoted (RFC 4180)."
function csvfield(x)
    s = x isa AbstractFloat ? fmt17(x) : (x isa Bool ? (x ? "true" : "false") : string(x))
    return (occursin(',', s) || occursin('"', s)) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s
end

function write_csv(path, header::Vector{String}, rows)
    open(path, "w") do io
        println(io, join(csvfield.(header), ","))
        for r in rows
            println(io, join([csvfield(x) for x in r], ","))
        end
    end
end

rangeof(v) = range(Float64(v[1]), Float64(v[2]); length = Int(v[3]))

function main(runfile)
    run = read_run(runfile)
    run.stage == 0 || error("run_stage0.jl needs a stage-0 run file")
    gates = TOML.parsefile(joinpath(ROOT, "test", "gates.toml"))
    P = read_parameters(; overrides = run.numerics)
    outdir = joinpath(ROOT, "output_stage0", run.mesh, run.name)
    mkpath(outdir); mkpath(joinpath(outdir, "exports"))
    ex(name) = joinpath(outdir, "exports", name)

    println("="^100)
    println("Stage 0 — data, properties, mesh, state relations, expected magnitudes (guide §14.2)")
    println("run file: $(runfile)   started $(Dates.now())   host $(gethostname())   julia $(VERSION), $(Threads.nthreads()) threads")
    println("git commit: ", SyngasJet.git_commit())
    print_status_counts(stdout, P)
    print_switches(stdout, run.switches)
    gate_rows = Vector{Vector{Any}}()                         # gate, item, value, criterion, result
    addgate!(g, item, value, crit, res) = push!(gate_rows, Any[g, item, value, crit, res])
    passfail(b::Bool) = b ? "pass" : "FAIL"

    # ------------------------------------------------------------------ provenance: rows waiting on unopened sources
    write_csv(ex("params_status.csv"), ["id", "group", "value", "unit", "status", "source", "source_location"],
              [[r.id, r.group, r.value, r.unit, r.status, r.source, r.source_location]
               for r in P.rows])

    th = Thermo(P; mode = :nasa)
    thc = with_mode(th, :comsol_ratio)
    ch = Chemistry(P, th.nasa)

    # ------------------------------------------------------------------ G0.1 derived quantities
    g1 = gates["G0_1"]
    dchk = derived_check(P; rel_tol = g1["rel_tol"], abs_tol = g1["abs_tol"], abs_below = g1["abs_below"],
                         bs_grid_n = g1["bs_grid_n"])
    write_csv(ex("derived_check.csv"), ["name", "unit", "csv_value", "julia_value", "abs_diff", "rel_diff", "criterion", "pass"],
              [[r.name, r.unit, r.csv, r.julia, r.absdiff, r.reldiff, r.criterion, r.pass] for r in dchk])
    nfail = count(r -> !r.pass, dchk)
    worst = maximum(r.reldiff for r in dchk if startswith(r.criterion, "rel"))
    worstabs = maximum(r.absdiff for r in dchk if startswith(r.criterion, "abs"))
    @printf("G0.1 derived quantities: %d rows, %d fail; worst relative difference %.3e; worst absolute (zero rows) %.3e\n",
            length(dchk), nfail, worst, worstabs)
    addgate!("G0.1", "derived quantities recomputed ($(length(dchk)) rows)",
             @sprintf("%d fail; worst rel %.2e; worst abs (zero rows) %.2e", nfail, worst, worstabs),
             "rel <= $(g1["rel_tol"]) (abs <= $(g1["abs_tol"]) below $(g1["abs_below"]))", passfail(nfail == 0))
    dq = derived_quantities(P; bs_grid_n = g1["bs_grid_n"])
    _, dref = read_derived_csv(P)

    # ------------------------------------------------------------------ G0.2 NASA
    g2 = gates["G0_2"]
    Ts = sort(unique(vcat(Float64.(g2["ad_test_T"]), collect(200.0:25.0:6000.0))))
    nc = nasa_checks(th, Ts)
    write_csv(ex("nasa_ad.csv"), ["species", "T", "dHdT", "Cp", "rel", "rel_mass_based"],
              [[r.species, r.T, r.dHdT, r.Cp, r.rel, r.rel_mass] for r in nc.ad])
    write_csv(ex("nasa_hf.csv"), ["species", "H_Tref_Jmol", "dHf_table_Jmol", "abs_diff", "rel_diff"],
              [[r.species, r.H_Tref, r.dHf_table, r.absdiff, r.reldiff] for r in nc.hf])
    write_csv(ex("nasa_jumps.csv"), ["species", "Tmid", "cp_rel", "h_rel", "h_abs_Jmol", "s_rel"],
              [[r.species, r.Tmid, r.cp_rel, r.h_rel, r.h_abs_Jmol, r.s_rel] for r in nc.jumps])
    adw = maximum(r.rel for r in nc.ad); adwm = maximum(r.rel_mass for r in nc.ad)
    addgate!("G0.2", "AD of H equals C_p ($(length(Ts)) T in [200, 6000] K x 6 species; molar and mass based)",
             @sprintf("worst rel %.2e (mass based %.2e)", adw, adwm), "<= $(g2["ad_rel_tol"])",
             passfail(adw <= g2["ad_rel_tol"] && adwm <= g2["ad_rel_tol"]))
    for r in nc.hf
        if String(r.species) in g2["dHf_rel_species"]
            addgate!("G0.2", "H(298.15) = dHf, $(r.species)", @sprintf("rel %.2e", r.reldiff), "rel <= $(g2["dHf_rel_tol"])",
                     passfail(r.reldiff <= g2["dHf_rel_tol"]))
        else
            addgate!("G0.2", "H(298.15) = dHf = 0, $(r.species)", @sprintf("abs %.2e J/mol", r.absdiff),
                     "abs <= $(g2["dHf_abs_tol_Jmol"]) J/mol", passfail(r.absdiff <= g2["dHf_abs_tol_Jmol"]))
        end
    end
    for r in nc.jumps
        addgate!("G0.2", "jumps at $(r.Tmid) K, $(r.species)",
                 @sprintf("cp %.2e, h %.2e (%.2e J/mol), s %.2e", r.cp_rel, r.h_rel, r.h_abs_Jmol, r.s_rel),
                 "reported (<= $(g2["jump_rel_expected"]) expected)",
                 max(r.cp_rel, r.h_rel, r.s_rel) <= g2["jump_rel_expected"] ? "reported (as expected)" : "reported (ABOVE expectation)")
    end
    println("G0.2 NASA: AD worst rel $(adw); jumps: ", join([@sprintf("%s cp %.1e h %.1e s %.1e", r.species, r.cp_rel, r.h_rel, r.s_rel) for r in nc.jumps], "; "))

    # ------------------------------------------------------------------ G0.3 the reference's Tables 1–2
    cc = comsol_table_checks(P, th)
    write_csv(ex("comsol_cp_compare.csv"),
              ["species", "T1", "cp_nasa_T1", "cp_comsol_T1", "rel_T1", "T2", "cp_nasa_T2", "cp_comsol_T2", "rel_T2",
               "dHf_nasa_Jmol", "dHf_comsol_Jmol", "dHf_comsol_minus_nasa_Jmol"],
              [[r.species, r.T1, r.cp_nasa_T1, r.cp_comsol_T1, r.rel_T1, r.T2, r.cp_nasa_T2, r.cp_comsol_T2, r.rel_T2,
                r.dHf_nasa, r.dHf_comsol, r.dHf_diff] for r in cc.rows])
    addgate!("G0.3", "comsol_cp_table2.csv read back exactly ($(cc.n) species x 3 values)", cc.exact ? "exact" : "MISMATCH",
             "exact", passfail(cc.exact && cc.n == gates["G0_3"]["n_species"]))
    for r in cc.rows
        addgate!("G0.3", "NASA vs reference, $(r.species)",
                 @sprintf("cp %.0f K %+.3f %%, %.0f K %+.3f %%; dHf %+.1f J/mol", r.T1, 100r.rel_T1, r.T2, 100r.rel_T2, r.dHf_diff),
                 "reported", "reported")
    end
    Yf = fuel_inlet_Y(P, ch)
    Yo_ref = coflow_inlet_Y(P; o2 = :reference); Yo_air = coflow_inlet_Y(P; o2 = :air)
    bs_ref = BurkeSchumann(ch, th, Yf, Yo_ref, P.T0); bs_air = BurkeSchumann(ch, th, Yf, Yo_air, P.T0)
    Tad_nasa = bs_T(bs_ref, th, P, bs_ref.Zst)
    Tad_row = dref[gates["G0_3"]["T_ad_row"]].value
    relT = abs(Tad_nasa - Tad_row) / Tad_row
    addgate!("G0.3", "T_ad(Z_st), PROPS_CP = :nasa", @sprintf("%.10f K (row %.10f; rel %.1e)", Tad_nasa, Tad_row, relT),
             "rel <= $(g1["rel_tol"])", passfail(relT <= g1["rel_tol"]))
    bs_ref_c = BurkeSchumann(ch, thc, Yf, Yo_ref, P.T0)
    Tad_c = bs_T(bs_ref_c, thc, P, bs_ref_c.Zst)
    addgate!("G0.3", "T_ad(Z_st), PROPS_CP = :comsol_ratio (diagnostic)",
             @sprintf("%.3f K (%+.3f K from :nasa)", Tad_c, Tad_c - Tad_nasa), "reported", "reported")
    bs_air_c = BurkeSchumann(ch, thc, Yf, Yo_air, P.T0)
    Tad_air_c = bs_T(bs_air_c, thc, P, bs_air_c.Zst)
    @printf("G0.3 T_ad(Z_st): nasa %.6f K, comsol_ratio %.6f K (difference %+.3f K); air: nasa %.6f, comsol_ratio %.6f\n",
            Tad_nasa, Tad_c, Tad_c - Tad_nasa, bs_T(bs_air, th, P, bs_air.Zst), Tad_air_c)

    # ------------------------------------------------------------------ G0.4 Bilger
    g4 = gates["G0_4"]
    bc = bilger_checks(P, ch)
    write_csv(ex("bilger.csv"), ["quantity", "value"], [[k, bc[k]] for k in sort(collect(keys(bc)))])
    for tag in ("ref", "air")
        e1 = abs(bc["Z_fuel_$tag"] - 1); e0 = abs(bc["Z_coflow_$tag"])
        addgate!("G0.4", "Z(fuel) = 1, Z(coflow) = 0 ($tag coflow)", @sprintf("|Z_f - 1| = %.1e, |Z_ox| = %.1e", e1, e0),
                 "<= $(g4["tol"])", passfail(max(e1, e0) <= g4["tol"]))
    end
    for (tag, row, shown) in (("ref", g4["Z_st_ref_row"], g4["Z_st_ref_shown"]), ("air", g4["Z_st_air_row"], g4["Z_st_air_shown"]))
        e = abs(bc["Z_st_$tag"] - dref[row].value)
        ok = e <= g4["tol"] && matches_shown(bc["Z_st_$tag"], shown)
        addgate!("G0.4", "Z_st ($tag coflow)", @sprintf("%.15f (row diff %.1e; shown %s)", bc["Z_st_$tag"], e, shown),
                 "<= $(g4["tol"])", passfail(ok))
    end
    zt = bc["Z_st_TNF_table2"]
    addgate!("G0.4", "Z_st from TNF Table 2 element fractions vs the stated 0.295",
             @sprintf("%.5f (stated %.3f; difference %+.4f)", zt, bc["Z_st_TNF_stated"], zt - bc["Z_st_TNF_stated"]),
             "reported (expected $(g4["TNF_Z_st_table2_shown"]); nothing adjusted)",
             matches_shown(zt, g4["TNF_Z_st_table2_shown"]) ? "reported (as expected)" : "reported (DIFFERS)")

    # ------------------------------------------------------------------ G0.5 Burke–Schumann
    g5 = gates["G0_5"]
    nbs = g1["bs_grid_n"]
    for (tag, bs, shown) in (("ref", bs_ref, g5["T_ad_ref_shown"]), ("air", bs_air, g5["T_ad_air_shown"]))
        r = bs_checks(P, th, ch, bs, nbs)
        addgate!("G0.5", "elements linear in Z, sum Y = 1 ($tag; Z = k/$nbs)", @sprintf("%.1e, %.1e", r.elem_err, r.sum_err),
                 "<= $(g5["tol"])", passfail(max(r.elem_err, r.sum_err) <= g5["tol"]))
        addgate!("G0.5", "O2 = 0 at Z_st ($tag)", @sprintf("%.1e", r.O2_at_Zst), "<= $(g5["tol"])",
                 passfail(abs(r.O2_at_Zst) <= g5["tol"]))
        addgate!("G0.5", "T_BS maximum at Z_st ($tag)",
                 @sprintf("T(Z_st) = %.4f K >= grid max %.4f K; dT/dZ %.0f K left, %.0f K right", r.Tad, r.Tgrid_max,
                          r.dTdZ_left, r.dTdZ_right), "max at Z_st", passfail(r.max_at_Zst && r.dTdZ_left > 0 && r.dTdZ_right < 0))
        addgate!("G0.5", "T_ad ($tag)", @sprintf("%.4f K", r.Tad), "= $(shown) K to the digit shown",
                 passfail(matches_shown(r.Tad, shown)))
        # export for P17
        rows = Vector{Vector{Any}}()
        for k in 0:nbs
            Z = k / nbs
            Y = bs_Y(bs, Z)
            T = bs_T(bs, th, P, Z)
            push!(rows, Any[Z, Y..., bs_h(bs, Z), T])
        end
        write_csv(ex("bs_$tag.csv"), ["Z", "Y_CO", "Y_O2", "Y_CO2", "Y_H2", "Y_H2O", "Y_N2", "h_Jkg", "T_K"], rows)
        open(ex("bs_$tag.meta"), "w") do io
            println(io, "Z_st = ", fmt17(bs.Zst)); println(io, "T_ad = ", fmt17(r.Tad))
        end
    end

    # ------------------------------------------------------------------ G0.6 meshes and layouts
    g6 = gates["G0_6"]
    f = dq["f_Blasius_mu_const"]; utau = dq["u_tau_pipe"]; nu = P.mu_mix / dq["rho_fuel_292K"]
    mrows = Vector{Vector{Any}}(); lrows = Vector{Vector{Any}}()
    meshes = Dict{String,Any}()
    for id in mesh_ids(P)
        m = build_mesh(P, id)
        c = mesh_checks(m)
        meshes[id] = m
        nexp = get(g6["fluid_cells"], id, -1)
        okc = c.nfluid == nexp
        addgate!("G0.6", "$id fluid cells", "$(c.nfluid)", "= $nexp", passfail(okc))
        addgate!("G0.6", "$id sum V vs (W^2 H - ((R+t_w)^2 - R^2) L_p)/2", @sprintf("rel %.1e", c.vol_relerr),
                 "<= $(g6["volume_rel_tol"])", passfail(c.vol_relerr <= g6["volume_rel_tol"]))
        k = c.kinds
        Nj, Nl, Nc, Np = block(m, :jet).N, block(m, :lip).N, block(m, :coflow).N, block(m, :pipe).N
        okf = k[:fuel_inlet] == Nj && k[:coflow_inlet] == Nc && k[:outlet] == m.nr && k[:axis] == m.nz && k[:slip] == m.nz &&
              k[:wall_inner] == Np && k[:wall_outer] == Np && k[:wall_liptop] == Nl
        addgate!("G0.6", "$id boundary faces (fuel/coflow inlet, outlet, axis, slip; walls inner/outer/lip top)",
                 "$(k[:fuel_inlet])/$(k[:coflow_inlet]), $(k[:outlet]), $(k[:axis]), $(k[:slip]); $(k[:wall_inner])/$(k[:wall_outer])/$(k[:wall_liptop])",
                 "= $Nj/$Nc, $(m.nr), $(m.nz), $(m.nz); $Np/$Np/$Nl", passfail(okf))
        okg = c.walls_on_gridlines && c.increasing && c.isolated == 0 && c.max_walls_per_cell <= 1
        addgate!("G0.6", "$id walls whole faces on grid lines; no isolated cell; no cell on two walls",
                 "gridlines $(c.walls_on_gridlines); isolated $(c.isolated); max walls/cell $(c.max_walls_per_cell)",
                 "true; 0; <= 1", passfail(okg))
        jet = block(m, :jet)
        dwi = m.dr[last(m.range[:jet])] / 2; dwo = m.dr[first(m.range[:coflow])] / 2; dwl = m.dz[first(m.range[:downstream])] / 2
        yP = dwi * utau / nu
        if haskey(g6["yplus_shown"], id)
            shown = g6["yplus_shown"][id]
            ok = matches_shown(yP, shown) &&
                 abs(yP - dref["wall_cell_yplus_$id"].value) <= g1["rel_tol"] * dref["wall_cell_yplus_$id"].value
            addgate!("G0.6", "$id wall-cell y_P+ (inner pipe wall)", @sprintf("%.6f", yP), "= $shown (and the derived row)", passfail(ok))
        end
        for b in m.blocks
            w = b.dir === :r ? m.dr[m.range[b.name]] : m.dz[m.range[b.name]]
            push!(mrows, Any[id, b.name, b.dir, b.N, b.spec, b.q, minimum(w), maximum(w), b.fine, b.status])
        end
        ly2 = Layout(m; has_T = false); ly4 = Layout(m; has_T = true)
        c2 = layout_counts(ly2)
        push!(lrows, Any[id, m.nr, m.nz, c.nfluid, c.vol_sum, c.vol_exact, c.vol_relerr, dwi, yP, 2dwi * utau / nu, dwo, dwl,
                         m.rc[1], c2.u, c2.v, ly2.N, ly4.N, m.sha256])
        if id in run.stage_table["mesh_exports"]
            write_csv(ex("mesh_$(id)_rfaces.csv"), ["r_face_m"], [[x] for x in m.rf])
            write_csv(ex("mesh_$(id)_zfaces.csv"), ["z_face_m"], [[x] for x in m.zf])
        end
        @printf("G0.6 %-7s %3d x %4d, fluid %6d, vol rel err %.1e, isolated %d, y_P+ %.4f, N(stage 2) %7d, N(stage 4) %7d\n",
                id, m.nr, m.nz, c.nfluid, c.vol_relerr, c.isolated, yP, ly2.N, ly4.N)
    end
    write_csv(ex("mesh_blocks.csv"), ["mesh", "block", "dir", "N", "spec", "q", "h_min_m", "h_max_m", "fine_end", "status"], mrows)
    write_csv(ex("mesh_table.csv"),
              ["mesh", "nr", "nz", "fluid_cells", "vol_sum_m3", "vol_exact_m3", "vol_relerr", "d_w_inner_m", "yP_plus_inner",
               "node_yplus_inner", "d_w_outer_m", "d_w_liptop_m", "r_axis_cell_m", "u_unknowns", "v_unknowns",
               "N_stage2", "N_stage4", "mesh_sha256"], lrows)
    # local refinement ratios M0 → M0x2 at both ends of every block (§9.1, §15.4)
    rr = Vector{Vector{Any}}()
    m0, m2 = meshes["M0"], meshes["M0x2"]
    for b in m0.blocks
        w0 = b.dir === :r ? m0.dr[m0.range[b.name]] : m0.dz[m0.range[b.name]]
        w2 = b.dir === :r ? m2.dr[m2.range[b.name]] : m2.dz[m2.range[b.name]]
        push!(rr, Any[b.name, minimum(w0) / minimum(w2), maximum(w0) / maximum(w2), w0[1] / w2[1], w0[end] / w2[end]])
    end
    write_csv(ex("refinement_ratios_M0_M0x2.csv"), ["block", "ratio_hmin", "ratio_hmax", "ratio_first", "ratio_last"], rr)
    rmin = minimum(minimum(r[2:end]) for r in rr); rmax = maximum(maximum(r[2:end]) for r in rr)
    addgate!("G0.6", "local refinement ratios M0 -> M0x2 (block ends)", @sprintf("%.4f to %.4f", rmin, rmax),
             "reported (guide §15.4: 1.90 to 1.99; budget uses $(gates["budget"]["richardson_r_min"]))",
             matches_shown(rmin, @sprintf("%.2f", gates["budget"]["richardson_r_min"])) ? "reported (as expected)" : "reported (DIFFERS)")

    # ------------------------------------------------------------------ G0.7 expected magnitudes
    erows = Vector{Vector{Any}}()
    allok = true
    for (label, key, shown) in gates["G0_7"]["shown"]
        v = key == "Q_release_complete_kW" ? dq["Q_release_complete"] / 1000 : dq[key]
        ok = matches_shown(v, shown)
        allok &= ok
        push!(erows, Any[label, key, shown, v, ok])
    end
    write_csv(ex("expected_magnitudes.csv"), ["quantity", "key", "shown", "value", "reproduced"], erows)
    addgate!("G0.7", "expected magnitudes (DOMAIN_BRIEF §8), $(length(erows)) values to the digits shown",
             "$(count(r -> r[5], erows)) of $(length(erows)) reproduced", "all", passfail(allok))
    for r in erows
        addgate!("G0.7", r[1], @sprintf("%.10g (shown %s)", r[4], r[3]), "to the digits shown", passfail(r[5]))
    end

    # ------------------------------------------------------------------ G0.8 flame A data
    files = read_flameA(P)
    want = gates["G0_8"]["rows"]
    mkpath(ex("flameA_readback"))
    okn = Set(f.name for f in files) == Set(keys(want))
    for fl in files
        n = size(fl.data, 1)
        ok = n == get(want, fl.name, -1) && all(isfinite, fl.data)
        okn &= ok
        hdr = vcat(fl.columns, ["z_exp_m", "z_model_m", "r_signed_m"])
        write_csv(ex("flameA_readback/$(fl.name).csv"), hdr, [vcat(fl.data[i, :], fl.z_exp[i], fl.z[i], fl.r[i]) for i in 1:n])
        open(ex("flameA_readback/$(fl.name).meta"), "w") do io
            println(io, "kind = ", fl.kind); println(io, "statistic = ", fl.statistic); println(io, "station_D = ", fl.station_D)
        end
    end
    addgate!("G0.8", "flame A row counts ($(length(files)) files)", join(["$(f.name) $(size(f.data, 1))" for f in files], "; "),
             "= the counts of §14.2", passfail(okn))
    addgate!("G0.8", "flame A values against the TNF originals", "laptop check (plots/check_flameA_originals.py)",
             "exact", "pending (laptop)")
    addgate!("G0.8", "COMSOL copies in the folder root equal the originals", "not checked: outside the session's read scope",
             "literature/README.md records the comparison", "not checked")

    # ------------------------------------------------------------------ exports for P16 (properties)
    st = run.stage_table
    cpT = rangeof(st["cp_T"])
    write_csv(ex("props_cp.csv"), vcat(["T_K"], ["cp_$(s)_nasa_JkgK" for s in SPECIES], ["cp_$(s)_comsolratio_JkgK" for s in SPECIES]),
              [vcat(T, [cp_species(th, s, T) for s in 1:NSPECIES], [cp_species(thc, s, T) for s in 1:NSPECIES]) for T in cpT])
    tr = Transport(P, th.nasa)
    xf = mass_to_mole(ch, Yf); xo = mass_to_mole(ch, Yo_ref)
    dmT = rangeof(st["dm_T"])
    write_csv(ex("props_Dm.csv"), vcat(["T_K"], ["Dm_$(s)_fuel_m2s" for s in SPECIES], ["Dm_$(s)_coflow_m2s" for s in SPECIES]),
              [vcat(T, D_mix(tr, Yf, xf, T), D_mix(tr, Yo_ref, xo, T)) for T in dmT])
    Pe = exp10.(rangeof(st["log10_Pe"]))
    write_csv(ex("props_KC.csv"), ["Pe_t", "PrT_kays_crawford", "ScT_kays_crawford"],
              [[p, kays_crawford(p, P.PrT_inf, P.KC_C), kays_crawford(p, P.ScT_inf, P.KC_C)] for p in Pe])
    rhoF = density(P, ch, Yf, P.T0); rhoO = density(P, ch, Yo_ref, P.T0)
    DmF = D_mix(tr, Yf, xf, P.T0); DmO = D_mix(tr, Yo_ref, xo, P.T0)
    mr = exp10.(rangeof(st["log10_mut_ratio"]))
    write_csv(ex("props_ScT.csv"), vcat(["muT_over_mu"], ["ScT_$(s)_fuel" for s in SPECIES], ["ScT_$(s)_coflow" for s in SPECIES]),
              [vcat(q, [Sc_T(tr, :kays_crawford, q * P.mu_mix, rhoF, DmF[s]) for s in 1:NSPECIES],
                    [Sc_T(tr, :kays_crawford, q * P.mu_mix, rhoO, DmO[s]) for s in 1:NSPECIES]) for q in mr])
    write_csv(ex("props_Sc_molecular_T0.csv"), ["species", "Sc_fuel", "Sc_coflow", "Dm_fuel_m2s", "Dm_coflow_m2s"],
              [[SPECIES[s], P.mu_mix / (rhoF * DmF[s]), P.mu_mix / (rhoO * DmO[s]), DmF[s], DmO[s]] for s in 1:NSPECIES])
    println("Fuller diffusivities evaluated for T in [$(first(dmT)), $(last(dmT))] K (S5 not opened: its stated range unknown)")

    # ------------------------------------------------------------------ manifest, gate table, summary
    write_manifest(outdir; stage = 0, run = run, P = P, sw = run.switches,
                   meshes = Dict{String,String}(String(id) => meshes[id].sha256 for id in keys(meshes)),
                   extra = Dict{String,Any}("layout_N" => Dict{String,Any}(String(r[1]) =>
                                            Dict{String,Any}("stage2" => r[16], "stage4" => r[17]) for r in lrows)))
    write_csv(joinpath(outdir, "gates_stage0.csv"), ["gate", "item", "value", "criterion", "result"], gate_rows)
    nf = count(r -> r[5] == "FAIL", gate_rows)
    wall = time() - T_START
    write_csv(joinpath(outdir, "summary.csv"), ["key", "value"],
              [["stage", 0], ["gate_items", length(gate_rows)], ["gate_items_failed", nf],
               ["derived_rows", length(dchk)], ["derived_worst_rel", worst], ["T_ad_nasa_K", Tad_nasa],
               ["T_ad_comsol_ratio_K", Tad_c], ["params_sha256", P.sha256], ["wall_time_s", wall],
               ["julia_threads", Threads.nthreads()], ["host", gethostname()]])
    println("="^100)
    println("GATE TABLE (Stage 0)")
    for r in gate_rows
        @printf("%-5s %-8s %s | %s | %s\n", r[1], r[5], r[2], r[3], r[4])
    end
    println("="^100)
    @printf("Stage 0 done in %.1f s; %d gate items, %d FAIL. Outputs: %s\n", wall, length(gate_rows), nf, outdir)
    return nf
end

nf = main(length(ARGS) >= 1 ? ARGS[1] : joinpath(ROOT, "runs", "stage0_default.toml"))
exit(nf == 0 ? 0 : 1)
