"""Stage-5b tables: two input variants beside the model of record (the Stage-4 run of record stays the model of record; these
are a separate column). Cases fixed before any result: A "the experiment's inputs" (COFLOW_O2 = :air, register R1; MU_MODEL =
:fuel_value, register R3), A1 and A2 (A's split), B (A plus Sc_T = Pr_T = 0.7, a sensitivity). Model values from the CSV
exports of each run (written on [workstation] from its cached converged states), interpolated at the data's positions as in
Stage 5 (§19.3); data and uncertainties as in Stage 5. Writes docs/stage5b/:

    convergence.csv   every state: status, pseudo-steps, iterations, wall time; G4.2's residual groups and the mass, element and
                      total-enthalpy closures (from each run's gate table)
    validation.csv    the form of docs/stage5/validation.csv, one source per column group: the model of record, A, A1, A2, B
                      (M0, and M0×2 with the M0 band where it exists) and the reference's three states
    peaks.csv         the crossing of Z = 0.295 (flame A's Z_st) for every column; each case's own Z_st crossing; the centreline T
                      peak and its position by a parabola through the three cells around the maximum, with the cell width there
    hypothesis.csv    docs/stage5/hypothesis.csv with rows (1) and (4) filled and A and B added, as tests of hypotheses

    python3 plots/stage5b_tables.py record=<run dir> A=<run dir> B=<run dir> A12=<run dir> [A2x=<run dir>] [B2x=<run dir>]
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read  # noqa: E402
from stage2_plots import rows  # noqa: E402
from stage5_tables import (Ours, Refs, uncertainty, metrics, crossing, D, P, QD, REFS, STATIONS, LDV_STATIONS, DATA,  # noqa: E402
                           FAVRE_NOTE, REYN_NOTE)

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOC = os.path.join(ROOT, "docs", "stage5b")
# (label, run key, mesh, case, coflow): the model of record and the cases, in the order of the tables
SOURCES = [("record M0×2", "record", "M0x2", "default", "reference"), ("record M0", "record", "M0", "default", "reference"),
           ("A M0×2", "A2x", "M0x2", "exp-inputs", "air"), ("A M0", "A", "M0", "exp-inputs", "air"),
           ("A1 M0", "A12", "M0", "coflow-air", "air"), ("A2 M0", "A12", "M0", "mu-fuel", "reference"),
           ("B M0×2", "B2x", "M0x2", "exp-inputs-sct07", "air"), ("B M0", "B", "M0", "exp-inputs-sct07", "air")]
BANDS = {"record M0×2": "record M0", "A M0×2": "A M0", "B M0×2": "B M0"}       # the M0 band of each M0×2 column
CASES = {"record": "the model of record (Stage 4)", "A": "A, the experiment's inputs (R1 + R3)", "A1": "A1 (R1: COFLOW_O2 = :air)",
         "A2": "A2 (R3: MU_MODEL = :fuel_value)", "B": "B (A + Sc_T = Pr_T = 0.7, a sensitivity)"}


def wcsv(name, header, body):
    os.makedirs(DOC, exist_ok=True)
    with open(os.path.join(DOC, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(body)


EXTRA = [("record M0, F_BETA = :off (Stage 4)", "record", "M0", "fbeta-off", "reference")]   # for the peak and hypothesis tables only


def available(runs, sources=SOURCES):
    """The sources whose run exists and whose case converged in it."""
    out = []
    for lab, rk, mesh, case, cof in sources:
        d = runs.get(rk)
        if not d:
            continue
        cs = {r["mesh"] + "/" + r["case"]: r for r in rows(os.path.join(d, "exports", "cases.csv"))}
        c = cs.get(f"{mesh}/{case}")
        if c and c["status"] == "converged":
            out.append((lab, Ours(os.path.join(d, "exports")), mesh, case, cof, c))
    return out


def convergence(runs):
    out = []
    for lab, rk, mesh, case, cof in SOURCES:
        d = runs.get(rk)
        if not d:
            out.append([lab, mesh, case, "not run", "", "", "", "", "", "", "", ""]); continue
        cs = {r["mesh"] + "/" + r["case"]: r for r in rows(os.path.join(d, "exports", "cases.csv"))}
        c = cs.get(f"{mesh}/{case}", {})
        g = [r for r in rows(os.path.join(d, "gates_stage4.csv")) if r["item"].startswith(f"{mesh}/{case} ")]
        def gv(key):
            r = next((r for r in g if key in r["item"]), None)
            return (r["value"], r["result"]) if r else ("", "")
        rr, rres = gv("converged; relative residual"); bal, bres = gv("balances: mass"); en, eres = gv("total enthalpy")
        out.append([lab, mesh, case, c.get("status", "missing"), c.get("pseudo_steps", ""), c.get("rejected", ""), c.get("newton_its", ""),
                    f"{float(c['wall_s']):.0f}" if c.get("wall_s") else "", f"{rr} ({rres})", f"{bal} ({bres})", f"{en} ({eres})",
                    os.path.basename(os.path.normpath(d))])
    wcsv("convergence.csv", ["source", "mesh", "case", "status", "pseudo_steps", "rejected", "newton_its", "wall_s",
                             "relative residual per row group (G4.2)", "mass; elements C, H, O, N", "total enthalpy", "run"], out)
    return out


def validation(srcs, refs, band):
    out = []
    lab = {s[0]: s for s in srcs}
    def evaluate(fun):
        y = {s[0]: fun(s[1], s[2], s[3]) for s in srcs}
        return y
    def add(profile, side, q, xlab, xs, yd, ym, note, uq):
        unc, urow = band(uq)
        for s, y in ym.items():
            b = BANDS.get(s); b0 = ym.get(b) if b else None
            mt = metrics(y, yd, unc, b0 if b0 is not None else None, y if b0 is not None else None)
            if mt is None:
                continue
            out.append([profile, side, q, s, mt["n"], f"{mt['rms_over_range']:.4f}", f"{mt['max_abs']:.4g}", f"{xs[mt['imax']]:.3f}", xlab,
                        f"{mt['bias']:.4g}", "" if unc is None else f"{unc:g}",
                        "" if unc is None else mt["within_unc"], mt.get("within_unc_band", ""),
                        f"{np.nanmax(np.abs(y - b0)):.4g}" if b0 is not None else "", urow["status"] if urow else "", note])
    fc = read(os.path.join(DATA, "favre_centerline.csv")); z = fc["z_mm"] * 1e-3
    for q, dq in QD.items():
        ym = evaluate(lambda o, m, c: o.axis(m, c, q, z))
        for var, _ in REFS:
            ym[var] = refs.at(var, "axis.txt", q, z)
        add("centreline 20–75 D", "axis", q, "z/D", z / D, fc[dq], ym, FAVRE_NOTE, q)
    for n in STATIONS:
        fr = read(os.path.join(DATA, f"favre_radial_d{n}.csv")); r = fr["r_mm"] * 1e-3
        for q, dq in QD.items():
            for side, sel in (("r > 0", r > 0), ("r < 0", r < 0), ("both", np.ones_like(r, bool))):
                rs = r[sel]
                ym = evaluate(lambda o, m, c: o.radial(n, m, c, q, rs))
                for var, _ in REFS:
                    ym[var] = refs.at(var, f"radial_{n}D.txt", q, rs)
                add(f"radial {n} D", side, q, "r/D", rs / D, fr[dq][sel], ym, FAVRE_NOTE, q)
    la = read(os.path.join(DATA, "ldv_axial.csv")); za = la["z"] * 1e-3; ra = la["x"] * 1e-3
    st = [int(round(zz / D)) for zz in za]
    def at_pt(fun):
        return np.array([fun(n, np.array([rr]))[0] for n, rr in zip(st, ra)])
    ym = evaluate(lambda o, m, c: at_pt(lambda n, rr: o.exit_u(m, rr, c) if n == 0 else o.radial(n, m, c, "u", rr)))
    for var, _ in REFS:
        ym[var] = at_pt(lambda n, rr, var=var: refs.at(var, f"radial_{n}D.txt", "u", rr))
    add("centreline 0–60 D (LDV)", "axis", "u", "z/D", za / D, la["uz"], ym, REYN_NOTE + "; the traverse is up to 0.22 D off the axis", "u")
    for n in LDV_STATIONS:
        lr = read(os.path.join(DATA, f"ldv_d{n:02d}.csv")); r = lr["x"] * 1e-3
        for side, s_ in (("r > 0", r > 0), ("r < 0", r < 0), ("both", np.ones_like(r, bool))):
            rs = r[s_]
            ym = evaluate(lambda o, m, c: o.exit_u(m, rs, c) if n == 0 else o.radial(n, m, c, "u", rs))
            for var, _ in REFS:
                ym[var] = refs.at(var, f"radial_{n}D.txt", "u", rs)
            add(f"radial {n} D (LDV)", side, "u", "r/D", rs / D, lr["uz"][s_], ym, REYN_NOTE, "u")
    wcsv("validation.csv", ["profile", "side", "quantity", "source", "points", "rms_over_data_range", "max_abs_diff", "at", "at_unit",
                            "mean_diff", "data_unc_rel", "points_within_unc", "points_within_unc_plus_M0_band", "M0_band_max",
                            "uncertainty_status", "note"], out)
    return out


def peak_parabola(z, T):
    """The centreline T peak by a parabola through the cell of the maximum and its two neighbours (z > 0); with the cell width."""
    s = np.flatnonzero(z > 0); k = s[int(np.argmax(T[s]))]
    z0, z1, z2 = z[k - 1], z[k], z[k + 1]; t0, t1, t2 = T[k - 1], T[k], T[k + 1]
    den = (z0 - z1) * (z0 - z2) * (z1 - z2)
    a = (z2 * (t1 - t0) + z1 * (t0 - t2) + z0 * (t2 - t1)) / den
    b = (z2**2 * (t0 - t1) + z1**2 * (t2 - t0) + z0**2 * (t1 - t2)) / den
    c = (z1 * z2 * (z1 - z2) * t0 + z2 * z0 * (z2 - z0) * t1 + z0 * z1 * (z0 - z1) * t2) / den
    zv = -b / (2 * a); return zv, c - b**2 / (4 * a), z1, t1, (z2 - z0) / 2


def peaks(srcs, refs):
    dq = {list(r.values())[0]: float(r["value"]) for r in rows(os.path.join(ROOT, "data", "derived_quantities.csv"))}
    zst = {"reference": dq["Z_st_ref"], "air": dq["Z_st_air"]}
    out = []
    fc = read(os.path.join(DATA, "favre_centerline.csv")); zd = fc["z_mm"] * 1e-3; k = int(np.argmax(fc["T(K)"]))
    out.append(["flame A (Favre)", "", f"{fc['T(K)'][k]:.1f}", f"{zd[k] / D:.2f}", "", "", "5.00 (data spacing)",
                f"{crossing(zd, fc['Z_bilger'], P['TNF_Zst']) / D:.2f}", f"{P['TNF_Zst']:.4f}", f"{crossing(zd, fc['Z_bilger'], P['TNF_Zst']) / D:.2f}",
                "Z_st 0.295 (SANDchnDoc11 p. 5)"])
    for lab, o, mesh, case, cof, c in srcs:
        a = o._get(f"axis_{mesh}_{case}.csv"); z, T, Z = a["z_exp_m"], a["T"], a["Z"]
        zv, Tv, zc, Tc, dz = peak_parabola(z, T)
        out.append([lab, case, f"{Tv:.1f}", f"{zv / D:.2f}", f"{Tc:.1f}", f"{zc / D:.2f}", f"{dz / D:.2f}", f"{crossing(z, Z, P['TNF_Zst']) / D:.2f}",
                    f"{zst[cof]:.4f}", f"{crossing(z, Z, zst[cof]) / D:.2f}", f"coflow {cof}"])
    for var, labr in REFS:
        x, d = refs.line(var, "axis.txt"); s = x > 0
        zv, Tv, zc, Tc, dz = peak_parabola(x, d["T"])
        out.append([labr, "", f"{Tv:.1f}", f"{zv / D:.2f}", f"{Tc:.1f}", f"{zc / D:.2f}", f"{dz / D:.2f}", f"{crossing(x[s], d['Z'][s], P['TNF_Zst']) / D:.2f}",
                    f"{zst['reference']:.4f}", f"{crossing(x[s], d['Z'][s], zst['reference']) / D:.2f}", "the reference's own nodes (parabola through three nodes)"])
    wcsv("peaks.csv", ["source", "case", "Tc_peak_parabola_K", "z_Tc_peak_parabola_D", "Tc_peak_cell_K", "z_Tc_peak_cell_D", "cell_width_D",
                       "z_at_Z_0.295_D", "own_Z_st", "z_at_own_Z_st_D", "note"], out)
    return out


def hypothesis(pk):
    p = {r[0]: r for r in pk}
    rec = p.get("record M0"); rows5 = rows(os.path.join(ROOT, "docs", "stage5", "hypothesis.csv"))
    hdr = ["hypothesis and switch", "column (mesh)", "z at Z = 0.295 (D): record", "z at Z = 0.295 (D): switched",
           "z of the T peak (D): record", "z of the T peak (D): switched", "T peak (K): record", "T peak (K): switched", "status"]
    out = []
    def line(text, lab, ref_lab, status):
        a = p.get(lab); b = p.get(ref_lab)
        if a is None:
            out.append([text, lab, "", "", "", "", "", "", "unfinished: " + status]); return
        out.append([text, lab, b[7], a[7], b[3], a[3], b[2], a[2], status])
    note = "a test of a hypothesis, not a finding; flame A: Z = 0.295 at 42.84 D, T peak 1919 K at 40 D"
    line("(1) the lean coflow: COFLOW_O2 = :air (register R1)", "A1 M0", "record M0", note)
    line("(4) the constant viscosity: MU_MODEL = :fuel_value (register R3)", "A2 M0", "record M0", note)
    line("(1) + (4) A, the experiment's inputs", "A M0", "record M0", note)
    line("(1) + (4) A, the experiment's inputs", "A M0×2", "record M0×2", note)
    line("turbulent scalar transport: B, A + Sc_T = Pr_T = 0.7 (one value chosen before the run)", "B M0", "A M0", note + " (against A)")
    line("turbulent scalar transport: B, A + Sc_T = Pr_T = 0.7 (one value chosen before the run)", "B M0×2", "A M0×2", note + " (against A)")
    line("(2) the k-ω spreading rate of a round jet: F_BETA = :off (Wilcox's f_β = 1; Stage 4)", "record M0, F_BETA = :off (Stage 4)",
         "record M0", note)
    for r in rows5:
        if r["hypothesis and switch"].startswith(("(3)", "(5)")):
            out.append([r["hypothesis and switch"], "", "", "", "", "", "", "", r["status"]])
    wcsv("hypothesis.csv", hdr, out)
    return out


def main(args):
    runs = dict(a.split("=", 1) for a in args)
    srcs = available(runs)
    conv = convergence(runs)
    val = validation(srcs, Refs(), uncertainty())
    pk = peaks(srcs + available(runs, EXTRA), Refs())
    hy = hypothesis(pk)
    print(f"stage-5b tables in {DOC}: sources {[s[0] for s in srcs]}; validation rows {len(val)}")
    for r in pk:
        print(" | ".join(r[:4] + r[7:10]))


if __name__ == "__main__":
    main(sys.argv[1:])
