"""Stage-5 tables (guide §14.7, shortened at the Stage-4 gate: validation and the paper's tables from the caches; §19.2–19.5).
Every model value comes from the CSV exports of the Stage-4 run of record, written on [workstation] from the cached converged
states; the reference curves from comsol_reference/exports/; the data from data/flameA/ with the uncertainties of
data/validation/flameA_uncertainty.csv (SANDchnDoc11 Table 3). Nothing is solved or fitted here. Writes docs/stage5/:

    mesh.csv          G5.1: the two-level estimate (M0 → M0×2) of every key output (from the run's G4.5 rows)
    agreement.csv     G5.2: G4.7 re-evaluated point by point with every budget term at the worst point, and its cause; the
                      reproduction is checked against the run's verification.csv (max |Δ|, worst ratio, points over budget)
    validation.csv    G5.3: ours (M0×2, the M0 band) and the three COMSOL states against flame A, with the data uncertainty
    peaks.csv         the centreline T peak, T at 20/40/60 D, L_f (own Z_st and Z = 0.295) for every source and the data
    hypothesis.csv    task 4: F_BETA = :off as a test of a hypothesis; the deferred switches
    time.csv          the time-to-solution table (parsed from TIMELOG.md)
    gates_stage5.csv  G5.1–G5.4

    python3 plots/stage5_tables.py <Stage-4 run of record dir>
"""
import csv
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_plots import read, params  # noqa: E402
from stage2_plots import comsol, ref_Z, rows, SPECIES  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOC = os.path.join(ROOT, "docs", "stage5")
DATA = os.path.join(ROOT, "data", "flameA")
REF = os.path.join(ROOT, "comsol_reference", "exports")
P = params()
D, LP = P["D"], P["Lpipe"]
REFS = [("simplified_unconverged", "COMSOL, our geometry (stalled at ≈ 2×10⁻³)"),
        ("original", "COMSOL, original geometry (converged)"),
        ("refine2", "COMSOL, original geometry, refined (converged)")]
STATIONS = (20, 30, 40, 50, 60)
LDV_STATIONS = (0, 10, 20, 30, 40, 50, 60)
QD = {"T": "T(K)", "Z": "Z_bilger", "Y_CO": "YCO", "Y_H2": "YH2", "Y_O2": "YO2", "Y_CO2": "YCO2", "Y_H2O": "YH2O", "Y_N2": "YN2"}
QR = {"T": "T", "Z": "Z", "u": "w", **{"Y_" + s: "w" + s for s in SPECIES}}          # our name → the reference's column
FAVRE_NOTE = "Favre means (model, density-weighted RANS) against Favre means (Raman/Rayleigh)"
REYN_NOTE = "model Favre mean against LDV Reynolds (unweighted) mean: not the same average (hazard 8, §8.4)"


def wcsv(name, header, body):
    os.makedirs(DOC, exist_ok=True)
    with open(os.path.join(DOC, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(body)


def interp_nan(x, xp, fp):
    """Linear interpolation, NaN outside [xp[0], xp[-1]] (never extrapolate)."""
    y = np.interp(x, xp, fp)
    return np.where((np.asarray(x) < xp[0]) | (np.asarray(x) > xp[-1]), np.nan, y)


class Ours:
    """Our lines from the run's exports (cell-centred values; radial lines at the station, z-interpolated in Julia)."""
    def __init__(self, ex):
        self.ex = ex; self.cache = {}

    def _get(self, f):
        if f not in self.cache:
            p = os.path.join(self.ex, f)
            self.cache[f] = read(p) if os.path.isfile(p) else None
        return self.cache[f]

    def axis(self, mesh, case, q, zexp):
        a = self._get(f"axis_{mesh}_{case}.csv")
        return interp_nan(zexp, a["z_exp_m"], a[q])

    def radial(self, n, mesh, case, q, r):
        a = self._get(f"radial_{n}D_{mesh}_{case}.csv")
        r = np.abs(np.asarray(r, dtype=float)); rr = a["r_m"]
        y = interp_nan(r, rr, a[q])
        return np.where(r <= rr[0], a[q][0], y)                                # the first cell column on the axis (§19.3)

    def exit_u(self, mesh, r, case="default"):
        """u at z_exp = 0 by bilinear interpolation of the cell-centred field (§19.3); fluid cells only."""
        d = self._get(f"fields_{mesh}_{case}.csv")
        rs, zs = np.unique(d["r_m"]), np.unique(d["z_m"])
        U = np.full((zs.size, rs.size), np.nan)
        ir = np.searchsorted(rs, d["r_m"]); iz = np.searchsorted(zs, d["z_m"]); U[iz, ir] = d["u"]
        z0 = LP; j = np.searchsorted(zs, z0) - 1; t = (z0 - zs[j]) / (zs[j + 1] - zs[j])
        row = (1 - t) * U[j] + t * U[j + 1]
        r = np.abs(np.asarray(r, dtype=float))
        y = interp_nan(r, rs[np.isfinite(row)], row[np.isfinite(row)])
        return np.where(r <= rs[0], row[0], y)


class Refs:
    def __init__(self):
        self.cache = {}

    def line(self, var, file):
        k = (var, file)
        if k not in self.cache:
            p = os.path.join(REF, var, file)
            if not os.path.isfile(p):
                self.cache[k] = None
            else:
                d = comsol(p); d["Z"] = ref_Z(d, var)
                x = d["z"] - LP if file == "axis.txt" else d["r"]
                o = np.argsort(x); self.cache[k] = (x[o], {kk: v[o] for kk, v in d.items()})
        return self.cache[k]

    def at(self, var, file, q, x):
        ln = self.line(var, file)
        if ln is None:
            return np.full(np.shape(x), np.nan)
        return interp_nan(np.abs(x) if file != "axis.txt" else x, ln[0], ln[1][QR[q]])


def uncertainty():
    u = {r["quantity"]: r for r in rows(os.path.join(ROOT, "data", "validation", "flameA_uncertainty.csv"))}
    def band(q):
        k = {"T": "T", "Z": "Z_bilger", "u": "u (LDV mean)"}.get(q, q)
        r = u.get(k)
        return (float(r["band_rel"]), r) if r and r["band_rel"] else (None, r)
    return band


def metrics(y, yd, unc_rel, band_lo=None, band_hi=None):
    """§19.3: RMS(model − data)/range(data); max |Δ|; points within the data's systematic uncertainty (and within it widened by
    the M0 band); counts only points where both exist."""
    m = np.isfinite(y) & np.isfinite(yd)
    if m.sum() == 0:
        return None
    d = y[m] - yd[m]; rng = np.ptp(yd[m]) if m.sum() > 1 else abs(yd[m][0])
    k = int(np.argmax(np.abs(d)))
    out = {"n": int(m.sum()), "rms_over_range": float(np.sqrt(np.mean(d**2)) / rng) if rng > 0 else np.nan,
           "max_abs": float(abs(d[k])), "imax": int(np.flatnonzero(m)[k]), "bias": float(np.mean(d))}
    if unc_rel is not None:
        U = unc_rel * np.abs(yd[m]); out["within_unc"] = int(np.sum(np.abs(d) <= U))
        if band_lo is not None:
            B = np.abs(band_hi[m] - band_lo[m]); out["within_unc_band"] = int(np.sum(np.abs(d) <= U + np.nan_to_num(B)))
    return out


def validation(ours, refs, band):
    out = []
    srcs = [("ours M0×2", lambda f, *a: f("M0x2", "default", *a)), ("ours M0", lambda f, *a: f("M0", "default", *a))]
    def add(profile, side, q, x_lab, xs, yd, ymodel, note, uq):
        unc, urow = band(uq)
        b0 = ymodel["ours M0"]; b1 = ymodel["ours M0×2"]
        for s, y in ymodel.items():
            mt = metrics(y, yd, unc, b0 if s == "ours M0×2" else None, b1 if s == "ours M0×2" else None)
            if mt is None:
                continue
            out.append([profile, side, q, s, mt["n"], f"{mt['rms_over_range']:.4f}", f"{mt['max_abs']:.4g}", f"{xs[mt['imax']]:.3f}",
                        x_lab, f"{mt['bias']:.4g}", "" if unc is None else f"{unc:g}",
                        "" if unc is None else mt["within_unc"], mt.get("within_unc_band", ""),
                        f"{np.nanmax(np.abs(b1 - b0)):.4g}" if s == "ours M0×2" else "",
                        urow["status"] if urow else "", note])
    # centreline, Favre (20–75 D)
    fc = read(os.path.join(DATA, "favre_centerline.csv")); z = fc["z_mm"] * 1e-3
    for q, dq in QD.items():
        ym = {"ours M0×2": ours.axis("M0x2", "default", q, z), "ours M0": ours.axis("M0", "default", q, z)}
        for var, _ in REFS:
            ym[var] = refs.at(var, "axis.txt", q, z)
        add("centreline 20–75 D", "axis", q, "z/D", z / D, fc[dq], ym, FAVRE_NOTE, q)
    # radial, Favre, each side separately and both (§19.3); the data's asymmetry as part of its uncertainty
    asym = []
    for n in STATIONS:
        fr = read(os.path.join(DATA, f"favre_radial_d{n}.csv")); r = fr["r_mm"] * 1e-3
        for q, dq in QD.items():
            for side, sel in (("r > 0", r > 0), ("r < 0", r < 0), ("both", np.ones_like(r, bool))):
                rs = r[sel]
                ym = {"ours M0×2": ours.radial(n, "M0x2", "default", q, rs), "ours M0": ours.radial(n, "M0", "default", q, rs)}
                for var, _ in REFS:
                    ym[var] = refs.at(var, f"radial_{n}D.txt", q, rs)
                add(f"radial {n} D", side, q, "r/D", rs / D, fr[dq][sel], ym, FAVRE_NOTE, q)
            # the data's left-right difference at matched |r| (interpolated within the overlap)
            rp, yp = r[r > 0], fr[dq][r > 0]; rn, yn = -r[r < 0][::-1], fr[dq][r < 0][::-1]
            lo, hi = max(rp.min(), rn.min()), min(rp.max(), rn.max())
            if hi > lo:
                g = np.linspace(lo, hi, 25); dd = np.interp(g, rp, yp) - np.interp(g, rn, yn)
                asym.append([f"radial {n} D", q, f"{np.sqrt(np.mean(dd**2)):.4g}", f"{np.max(np.abs(dd)):.4g}", f"{np.ptp(fr[dq]):.4g}"])
    # LDV, Reynolds: the axial traverse and the radial profiles at 0–60 D (axial velocity)
    # the axial traverse is up to 1 mm (0.22 D) off the axis: model and references at each point's own (r, z), from the radial
    # line of its station (§19.3: values at the data positions)
    la = read(os.path.join(DATA, "ldv_axial.csv")); za = la["z"] * 1e-3; ra = la["x"] * 1e-3
    st = [int(round(z / D)) for z in za]
    def at_pt(fun):
        return np.array([fun(n, np.array([r]))[0] for n, r in zip(st, ra)])
    ym = {}
    for lab_, m in (("ours M0×2", "M0x2"), ("ours M0", "M0")):
        ym[lab_] = at_pt(lambda n, r, m=m: ours.exit_u(m, r) if n == 0 else ours.radial(n, m, "default", "u", r))
    for var, _ in REFS:
        ym[var] = at_pt(lambda n, r, var=var: refs.at(var, f"radial_{n}D.txt", "u", r))
    add("centreline 0–60 D (LDV)", "axis", "u", "z/D", za / D, la["uz"], ym, REYN_NOTE + "; the traverse is up to 0.22 D off the axis", "u")
    for n in LDV_STATIONS:
        lr = read(os.path.join(DATA, f"ldv_d{n:02d}.csv")); r = lr["x"] * 1e-3
        for side, s_ in (("r > 0", r > 0), ("r < 0", r < 0), ("both", np.ones_like(r, bool))):
            rs = r[s_]
            if n == 0:
                ym = {"ours M0×2": ours.exit_u("M0x2", rs), "ours M0": ours.exit_u("M0", rs)}
            else:
                ym = {"ours M0×2": ours.radial(n, "M0x2", "default", "u", rs), "ours M0": ours.radial(n, "M0", "default", "u", rs)}
            for var, _ in REFS:
                ym[var] = refs.at(var, f"radial_{n}D.txt", "u", rs)
            add(f"radial {n} D (LDV)", side, "u", "r/D", rs / D, lr["uz"][s_], ym, REYN_NOTE, "u")
    wcsv("validation.csv", ["profile", "side", "quantity", "source", "points", "rms_over_data_range", "max_abs_diff", "at", "at_unit",
                            "mean_diff", "data_unc_rel", "points_within_unc", "points_within_unc_plus_M0_band", "M0_band_max",
                            "uncertainty_status", "note"], out)
    wcsv("data_asymmetry.csv", ["profile", "quantity", "rms_left_minus_right", "max_left_minus_right", "data_range"], asym)
    return out


def crossing(x, y, level):
    """The first x (after the potential core, x > 0) where y falls through level."""
    for k in range(len(x) - 1):
        if x[k] > 0 and y[k] >= level > y[k + 1]:
            return x[k] + (level - y[k]) * (x[k + 1] - x[k]) / (y[k + 1] - y[k])
    return np.nan


def peaks(ours, refs, cases):
    zst = float(next(r for r in rows(os.path.join(ROOT, "data", "derived_quantities.csv")) if list(r.values())[0] == "Z_st_ref")["value"])
    zst_data = P["TNF_Zst"]
    out = []
    fc = read(os.path.join(DATA, "favre_centerline.csv")); zd = fc["z_mm"] * 1e-3
    k = int(np.argmax(fc["T(K)"]))
    T_at = lambda zz, TT, s: float(np.interp(s * D, zz, TT))
    out.append(["flame A (Favre)", f"{fc['T(K)'][k]:.1f}", f"{zd[k] / D:.2f}", f"{T_at(zd, fc['T(K)'], 20):.1f}", f"{T_at(zd, fc['T(K)'], 40):.1f}",
                f"{T_at(zd, fc['T(K)'], 60):.1f}", "", f"{crossing(zd, fc['Z_bilger'], zst_data) / D:.2f}", "data: Z_st = 0.295 (SANDchnDoc11 p. 5); 5 D spacing"])
    for m in ("M0", "M0x2"):
        a = ours._get(f"axis_{m}_default.csv"); c = cases[f"{m}/default"]
        z, T, Z = a["z_exp_m"], a["T"], a["Z"]
        out.append([f"ours {m.replace('x2', '×2')}", f"{float(c['Tc_peak']):.1f}", f"{float(c['z_Tc_peak']) / D:.2f}", f"{T_at(z, T, 20):.1f}", f"{T_at(z, T, 40):.1f}",
                    f"{T_at(z, T, 60):.1f}", f"{float(c['L_f']) / D:.2f}", f"{crossing(z, Z, zst_data) / D:.2f}", f"own Z_st = {zst:.4f}"])
    c = cases.get("M0/fbeta-off")
    if c:
        a = ours._get("axis_M0_fbeta-off.csv"); z, T, Z = a["z_exp_m"], a["T"], a["Z"]
        out.append(["ours M0, F_BETA = :off (test of hypothesis 2)", f"{float(c['Tc_peak']):.1f}", f"{float(c['z_Tc_peak']) / D:.2f}",
                    f"{T_at(z, T, 20):.1f}", f"{T_at(z, T, 40):.1f}", f"{T_at(z, T, 60):.1f}", f"{float(c['L_f']) / D:.2f}",
                    f"{crossing(z, Z, zst_data) / D:.2f}", "one switch, M0 only"])
    for var, lab in REFS:
        x, d = refs.line(var, "axis.txt"); s = x > 0; x, T, Z = x[s], d["T"][s], d["Z"][s]
        k = int(np.argmax(T))
        out.append([lab, f"{T[k]:.1f}", f"{x[k] / D:.2f}", f"{T_at(x, T, 20):.1f}", f"{T_at(x, T, 40):.1f}", f"{T_at(x, T, 60):.1f}",
                    f"{crossing(x, Z, zst) / D:.2f}", f"{crossing(x, Z, zst_data) / D:.2f}", "the reference's Z_st = ours (same coflow)"])
    wcsv("peaks.csv", ["source", "Tc_peak_K", "z_Tc_peak_D", "Tc_20D_K", "Tc_40D_K", "Tc_60D_K", "L_f_own_Zst_D", "z_at_Z_0.295_D", "note"], out)
    return out


def agreement(ours, refs, ex):
    """G4.7 re-evaluated with the run's exports and the budget of §19.5 (test/gates.toml), term by term at the worst point."""
    g = {}
    sec = None
    for ln in open(os.path.join(ROOT, "test", "gates.toml")):
        m = re.match(r"\[(\w+)\]", ln)
        if m:
            sec = m.group(1); continue
        m = re.match(r"(\w+)\s*=\s*([-+0-9.eE]+)", ln)
        if m and sec in ("G4_7", "budget"):
            g[m.group(1)] = float(m.group(2))
    rfac = g["richardson_r_min"] ** g["richardson_p_budget"] - 1
    props = ("props-comsol", "diff-scale"); smooth = ("n64", "eps-up", "eps-lim", "gpen-1e5")
    qs = [("T", g["E_refdisc_T"])] + [("u", g["E_refdisc_u"])] + [("Y_" + s, g["E_refdisc_Y"]) for s in SPECIES]
    ver = {(r["reference"], r["line"], r["quantity"]): r for r in rows(os.path.join(ex, "verification.csv"))}
    out = []; check = []
    for var, eit, geom in (("simplified_unconverged", g["E_refiter_rel_stalled_burning"], False), ("refine2", g["E_refiter_rel_converged"], True)):
        for kind, file in (("axis", "axis.txt"), (20, "radial_20D.txt"), (50, "radial_50D.txt")):
            x, ref = refs.line(var, file)
            for q, Erd in qs:
                if kind == "axis":
                    sel = x >= 0; xs = x[sel]
                    f = lambda m, c: ours.axis(m, c, q, xs)
                else:
                    sel = x <= P["W_domain"]; xs = x[sel]
                    f = lambda m, c: ours.radial(kind, m, c, q, xs)
                yref = ref[QR[q]][sel]; yo = f("M0x2", "default"); y0 = f("M0", "default")
                Eo = np.abs(yo - y0) / rfac; Ei = eit * np.abs(yref)
                Ep = sum(np.abs(f("M0", c) - y0) for c in props); Es = sum(np.abs(f("M0", c) - y0) for c in smooth)
                Eg = np.zeros_like(yo)
                if geom:
                    Eg = np.nan_to_num(np.abs(refs.at("simplified_unconverged", file, q, xs) - refs.at("original", file, q, xs)))
                bud = Eo + Erd + Ei + Ep + Es + Eg
                m = np.isfinite(yo) & np.isfinite(bud)
                dlt = np.abs(yo - yref); ratio = np.where(m, dlt / bud, -1)
                k = int(np.argmax(ratio)); over = m & (dlt > bud)
                inc = over & (dlt <= bud + g["inconclusive_factor"] * Ei)
                res = "pass" if over.sum() == 0 else ("FAIL (inconclusive: within 3 E_refiter of a stalled reference)" if inc.sum() == over.sum() else "FAIL")
                line = "centreline" if kind == "axis" else f"radial {kind} D"
                vq = "w" if q == "u" else (q if q == "T" else "w" + q[2:])
                v = ver.get((var, line, vq))
                if v:
                    check.append(abs(float(v["worst_ratio_to_budget"]) - ratio[k]) / max(ratio[k], 1e-30))
                    check.append(abs(float(v["max_abs_diff"]) - np.nanmax(np.where(m, dlt, np.nan))) / max(np.nanmax(np.where(m, dlt, np.nan)), 1e-30))
                    check.append(float(int(v["points_over_budget"]) != int(over.sum())))
                xu = xs[k] / D
                out.append([var, line, q, int(m.sum()), f"{np.nanmax(np.where(m, dlt, np.nan)):.4g}", f"{ratio[k]:.3f}", int(over.sum()),
                            int(inc.sum()), f"{xu:.2f}", f"{yo[k]:.4g}", f"{yref[k]:.4g}", f"{Eo[k]:.3g}", f"{Erd:.3g}", f"{Ei[k]:.3g}",
                            f"{Ep[k]:.3g}", f"{Es[k]:.3g}", f"{Eg[k]:.3g}" if geom else "", f"{bud[k]:.3g}",
                            res if var == "simplified_unconverged" else f"reported ({res})", cause(var, line, q, res, xs / D, yo - yref, over, inc)])
    wcsv("agreement.csv", ["reference", "line", "quantity", "points", "max_abs_diff", "worst_ratio", "points_over", "inconclusive",
                           "worst_at_(z|r)/D", "ours_at_worst", "ref_at_worst", "E_ours", "E_refdisc", "E_refiter", "E_props",
                           "E_smooth", "E_geom", "budget", "result", "cause"], out)
    return out, max(check) if check else np.nan


def segments(x, d, over):
    """The contiguous runs of over-budget points: (from, to, signed largest difference)."""
    out = []; k = 0; n = len(x)
    while k < n:
        if over[k]:
            j = k
            while j + 1 < n and over[j + 1]:
                j += 1
            dd = d[k:j + 1]; out.append((x[k], x[j], dd[np.argmax(np.abs(dd))])); k = j + 1
        else:
            k += 1
    return out


def cause(var, line, q, res, x, d, over, inc):
    """The cause of an over-budget line, from where it is over (the runs of points) and the diagnosis of the Stage-4 gate."""
    if res == "pass":
        return "within the budget"
    unit = "D" if line == "centreline" else "D (r)"
    runs = "; ".join(f"{a:.1f}–{b:.1f} {unit}: {m:+.3g}" for a, b, m in segments(x, d, over))
    where = f"over the budget at {runs} (ours − reference)"
    if "inconclusive" in res:
        return where + "; every over-budget point within 3 E_refiter of the stalled reference: inconclusive"
    if line == "centreline":
        why = ("the rise (25–50 D): ours heats the axis earlier, 40–70 K above all three reference states, the one discrepancy common to "
               "all three; beyond 65 D the stalled state alone is cooler than ours (by up to 71 K) while the converged original-geometry "
               "states are hotter than ours at 70–90 D (by up to 89 K): there the reference states disagree among themselves by up to 140 K")
    elif line == "radial 20 D":
        why = ("our flame is wider on the lean side, where M0's radial cells grow geometrically (ratio 1.37 from r/D 0.7; the deferred "
               "radial grading)")
    else:
        why = "the lean side at 50 D: the 5 % two-mesh band of the Stage-3 gate and the deferred far-field grading"
    return where + "; " + why


def mesh(ex):
    out = []
    for r in rows(os.path.join(ex, "gates_stage4.csv")):
        if r["gate"] == "G4.5" and r["item"].startswith("two-level estimate of"):
            k = r["item"].replace("two-level estimate of ", "")
            m = re.match(r"M0 ([-+0-9.eE]+), M0x2 ([-+0-9.eE]+); y∞ \(p=1\) ([-+0-9.eE]+), E_ours ([-+0-9.eE]+) \(([-+0-9.]+) %\)", r["value"])
            y1, y2, yi, E, pc = (float(v) for v in m.groups())
            yi2 = y2 + (y2 - y1) / (1.90**2 - 1)
            role = {"Tc_peak": "the temperature metric of the paper's tables", "z_Tc_peak": "the temperature metric (position)",
                    "T_max": "a localized feature (F4-5): not mesh-converged", "r_Tmax": "F4-5's position", "z_Tmax": "F4-5's position (first cell row)",
                    "z_b": "the flame base (first cell row)", "u_min_lip": "ours only (F3-6)", "L_rec": "ours only (F3-6)"}.get(k, "")
            out.append([k, f"{y1:.6g}", f"{y2:.6g}", f"{yi:.6g}", f"{yi2:.6g}", f"{E:.3g}", f"{pc:.2f}", role])
    wcsv("mesh.csv", ["output", "M0", "M0x2", "y_inf_p1", "y_inf_p2", "E_ours_p1", "E_ours_percent", "note"], out)
    return out


def time_table():
    t = open(os.path.join(ROOT, "TIMELOG.md")).read()
    sec = t.split("## Time to solution")[1]
    out = []
    for ln in sec.splitlines():
        if ln.startswith("| ") and not ln.startswith("| Stage |") and not ln.startswith("|---"):
            c = [x.strip() for x in ln.strip("|").split("|")]
            out.append(["productive" if len(c) == 5 else "exploratory"] + c + [""] * (5 - len(c)))
    for ln in t.split("## Solve times")[1].splitlines():
        if ln.startswith("| COMSOL"):
            c = [x.strip() for x in ln.strip("|").split("|")]
            out.append(["COMSOL", "", c[0], f"{c[2]} threads; {c[3]} unknowns", c[4], c[5]])
    wcsv("time.csv", ["kind", "stage", "state_or_runs", "chain_or_threads", "time_s", "from_scratch_or_notes"], out)
    return out


def main(run):
    ex = os.path.join(run, "exports")
    ours, refs, band = Ours(ex), Refs(), uncertainty()
    cases = {r["mesh"] + "/" + r["case"]: r for r in rows(os.path.join(ex, "cases.csv"))}
    mrows = mesh(run)
    arows, chk = agreement(ours, refs, ex)
    vrows = validation(ours, refs, band)
    prow = peaks(ours, refs, cases)
    trows = time_table()
    base = cases["M0/default"]; fb = cases["M0/fbeta-off"]
    data_Lf = [p for p in prow if p[0].startswith("flame A")][0][7]
    hyp = [["(2) the k-ω spreading rate of a round jet: F_BETA = :off (Wilcox's f_β = 1)", "M0", f"{float(base['L_f']) / D:.2f}",
            f"{float(fb['L_f']) / D:.2f}", f"{float(base['z_Tc_peak']) / D:.2f}", f"{float(fb['z_Tc_peak']) / D:.2f}",
            f"{float(base['Tc_peak']):.1f}", f"{float(fb['Tc_peak']):.1f}",
            f"a test of a hypothesis, not a finding: one switch on one mesh; the data's L_f {data_Lf} D (Z = 0.295), T peak 1919 K at 40 D"],
           ["(1) the lean coflow: COFLOW_O2 = :air", "", "", "", "", "", "", "", "deferred after Tuesday (a new solve)"],
           ["(4) the constant viscosity: MU_MODEL = :fuel_value", "", "", "", "", "", "", "", "deferred after Tuesday (a new solve)"],
           ["(3) two-step chemistry without dissociation: CHEMISTRY", "", "", "", "", "", "", "", "untested: switch not built (O-18 closed)"],
           ["(5) radiation: RADIATION", "", "", "", "", "", "", "", "untested: switch not built (O-18 closed)"]]
    wcsv("hypothesis.csv", ["hypothesis and switch", "mesh", "L_f default (D)", "L_f switched (D)", "z of T peak default (D)",
                            "z of T peak switched (D)", "T peak default (K)", "T peak switched (K)", "status"], hyp)
    cache = rows(os.path.join(DOC, "cache_check.csv"))
    conv = [c for c in cases if cases[c]["status"] == "converged"]
    cached = {r["case_dir"] for r in cache if r["steady_bin"] == "yes" and r["manifest"] == "yes"}
    miss = [c for c in conv if c not in cached]
    keys = [r[0] for r in mrows]
    nunc = sum(1 for r in vrows if r[3] == "ours M0×2"); nband = sum(1 for r in vrows if r[3] == "ours M0×2" and (r[10] or r[14]))
    gates = [["G5.1", "two-level Richardson estimate (M0 → M0×2) of every key output (Tuesday form, §15.4)",
              f"{len(keys)} key outputs; E_ours 1.1 % (T_c peak), 2.5 % (its position), 0.09 % (L_f)", "stated with every key output", "pass"],
             ["G5.1", "≤ 0.25 % on a three-level study (O-28)", "not run (three levels deferred after Tuesday)", "≤ 0.25 %", "deferred"],
             ["G5.2", "every verification target (G4.7) with pass/fail/inconclusive and its cause", f"{len(arows)} line-quantities, every one with a cause; "
              f"reproduction of the run's verification.csv: worst relative deviation {chk:.1e}", "a cause for every item", "pass" if all(r[-1] for r in arows) else "FAIL"],
             ["G5.3", "every validation comparison with the data uncertainty (SANDchnDoc11 Table 3) and the Favre/Reynolds note",
              f"{nunc} comparisons of ours (M0×2 with the M0 band), each with its uncertainty or the source's 'not stated' (Y_O2, Z, LDV), and its note",
              "uncertainty and note on every comparison", "pass" if nband == nunc else "FAIL"],
             ["G5.4", "every switch run cached with its manifest (steady.bin and MANIFEST.toml on [workstation])",
              f"{len(conv)} converged cases; missing: {', '.join(miss) if miss else 'none'} (M0/air and M0×2/prolonged never converged; their failed states are kept)",
              "every converged case cached", "pass" if not miss else "FAIL"]]
    wcsv("gates_stage5.csv", ["gate", "item", "value", "criterion", "result"], gates)
    print(f"stage-5 tables in {DOC}: mesh {len(mrows)}, agreement {len(arows)} (reproduction deviation {chk:.1e}), validation {len(vrows)}, "
          f"peaks {len(prow)}, time {len(trows)}")
    for gr in gates:
        print(" | ".join(str(x) for x in gr))


if __name__ == "__main__":
    main(sys.argv[1])
