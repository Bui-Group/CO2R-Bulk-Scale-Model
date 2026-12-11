#!/usr/bin/env python3
"""The rest-1 / CC-charge offset against R1 (branch fix1d, 14 October 2026): tables from the caches, no fitting of the
model. Reads the 1D sandbox runs (output_fix1d/fx_*/r1.csv, scripts/dev/fix1d_ablate.jl and fix1d_tpath.jl), the full
3D cell with the consistent particle mass (docs/stage5/offset_fix1d/s5_sp_full_pmass_refsteps_r1.csv, run
s5_sp_full_pmass_refsteps_20261014-0026) and the digitised slide voltage F1; writes docs/stage5/offset_fix1d/:

  ablation.csv        every 1D variant: mean and RMS against R1 per segment, and its change against the baseline
                      (reference particle: 10 cube-root linear elements, consistent mass; lumped T, MIXING_HEAT none)
  decomposition.csv   the 3D model's error against R1 written as a sum of 1D variant signatures (least squares over the
                      R1 times after 60 s, CV excluded): which physical changes reproduce it (a diagnosis, not a fit
                      of the model: nothing is changed with these numbers)
  two_solves.csv      the slide F1 (the reference's earlier solve, COMSOL 6.2) against R1 (the solve of 14 April 2026,
                      COMSOL 6.4) and our 3D model, in time bins of the CC discharge; and the two solves' switch times

  python3 scripts/fix1d_offset_report.py
"""
import csv
import math
import os

REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(REPO, "docs", "stage5", "offset_fix1d")
SEG = ["CC discharge", "rest 1", "CC charge", "CV", "rest 2"]

DESCR = {
    "lumped_N40": "Stage 2 production particle (40 equal-volume shells, lumped mass)",
    "pm_ref": "BASELINE: reference particle (10 cube-root linear elements, consistent mass, PARTICLE_MASS=consistent)",
    "iso": "isothermal at 293.15 K (decomposition only)",
    "spline_natural": "Eeq_neg cubic spline with natural ends (A5; default not-a-knot)",
    "spline_natural_iso": "natural spline, isothermal",
    "eeqpos_akima": "Eeq_pos piecewise cubic with Akima slopes (default Fritsch-Butland PCHIP)",
    "eeqpos_makima": "Eeq_pos with modified-Akima slopes",
    "eeqpos_linear": "Eeq_pos linear interpolation",
    "eeqpos_spline": "Eeq_pos not-a-knot spline",
    "dedt_linear": "dEeq/dT_pos linear interpolation (default PCHIP)",
    "dedt_zero": "no entropic coefficient (OCV and reversible heat)",
    "dedt_x1.4": "entropic coefficient x1.4 (sensitivity)",
    "tocp_29815": "OCV reference temperature 298.15 K (model: 298 K)",
    "current_m1e-3": "1C current x(1 - 1e-3) (sensitivity: inventory signature)",
    "current_m1.65e-3": "1C current x(1 - 1.65e-3) (sensitivity)",
    "rtol_1e-3": "time tolerance 1e-3 (the reference's)",
    "Dl_x0.95": "salt diffusivity x0.95 (sensitivity)",
    "kappa_x0.95": "electrolyte conductivity x0.95 (sensitivity)",
    "k0_x0.9": "both rate constants x0.9 (sensitivity)",
    "k0_neg_x0.9": "negative rate constant x0.9 (sensitivity)",
    "k0_pos_x0.9": "positive rate constant x0.9 (sensitivity)",
    "Ds_x0.95": "both solid diffusivities x0.95 (sensitivity)",
    "Ds_neg_x0.95": "negative solid diffusivity x0.95 (sensitivity)",
    "Ds_pos_x0.95": "positive solid diffusivity x0.95 (sensitivity)",
    "csmax_neg_x1.001": "negative c_s,max (and c_s,0) x1.001 (capacity sensitivity)",
    "csmax_pos_x1.001": "positive c_s,max (and c_s,0) x1.001 (capacity sensitivity)",
    "epss_neg_x1.001": "negative active fraction x1.001 (capacity sensitivity)",
    "epss_pos_x1.001": "positive active fraction x1.001 (capacity sensitivity)",
    "cs0_neg_x1.001": "negative initial c_s x1.001 (inventory sensitivity)",
    "cs0_pos_x0.99": "positive initial c_s x0.99 (inventory sensitivity)",
    "nokinwin": "no first-order kinetic window (A13)",
    "mix_approx": "MIXING_HEAT=approx: the printed approximate heat of mixing (A6, A27)",
    "hA_x0.7": "convective conductance x0.7 (thermal sensitivity)",
    "Cth_x0.8": "heat capacity x0.8 (thermal sensitivity)",
    "tp_none": "T-pathway check: unchanged (must equal the baseline)",
    "tp_kin0.4": "kinetics see T + 0.4 (T - T0) (diagnostic)",
    "tp_ocv0.4": "OCV sees T + 0.4 (T - T0) (diagnostic)",
    "tp_el0.4": "diffusion potential sees T + 0.4 (T - T0) (diagnostic)",
    "tp_all0.4": "all three see T + 0.4 (T - T0) (diagnostic)",
}


def load_r1(path):
    with open(path) as f:
        return [(float(r["t_s"]), float(r["diff_mV"]), int(r["segment"])) for r in csv.DictReader(f)]


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def rms(v):
    return math.sqrt(sum(x * x for x in v) / len(v)) if v else float("nan")


def seg_stats(rows):
    return [(mean([d for t, d, s in rows if s == k]), rms([d for t, d, s in rows if s == k])) for k in range(1, 6)]


def lstsq(cols, b):
    """Least squares by the normal equations (two or three columns)."""
    n = len(cols)
    A = [[sum(ci * cj for ci, cj in zip(cols[i], cols[j])) for j in range(n)] for i in range(n)]
    y = [sum(ci * bi for ci, bi in zip(cols[i], b)) for i in range(n)]
    for i in range(n):                                   # Gauss-Jordan, no pivoting needed (SPD)
        p = A[i][i]
        for j in range(n):
            A[i][j] /= p
        y[i] /= p
        for k in range(n):
            if k != i:
                f = A[k][i]
                for j in range(n):
                    A[k][j] -= f * A[i][j]
                y[k] -= f * y[i]
    r = [bi - sum(x * ci[k] for x, ci in zip(y, cols)) for k, bi in enumerate(b)]
    return y, rms(r)


def main():
    os.makedirs(OUT, exist_ok=True)
    root = os.path.join(REPO, "output_fix1d")
    runs = {d[3:]: load_r1(os.path.join(root, d, "r1.csv")) for d in sorted(os.listdir(root))
            if d.startswith("fx_") and os.path.isfile(os.path.join(root, d, "r1.csv"))}
    base = runs["pm_ref"]
    bstat = seg_stats(base)
    with open(os.path.join(OUT, "ablation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# 1D cell (Stage 2, lumped T, 16/6/16 q 1.25, rtol 1e-4, replay) against R1, mV. delta_*: change of the "
                    "segment mean against the baseline pm_ref; a positive delta raises the voltage. The 1D cell has no foil "
                    "or tab resistance: compare its rests directly, its CC segments only as deltas."])
        w.writerow(["variant", "description"] + [f"mean_{s}" for s in SEG] + [f"rms_{s}" for s in SEG] +
                   [f"delta_{s}" for s in SEG] + ["dE_3097s", "dE_3576s"])
        for name, rows in runs.items():
            st = seg_stats(rows)
            d = {t: e for t, e, s in rows}
            bd = {t: e for t, e, s in base}
            near = lambda tt, dd: dd[min(dd, key=lambda x: abs(x - tt))]
            w.writerow([name, DESCR.get(name, "")] + [f"{m:.3f}" for m, _ in st] + [f"{r:.3f}" for _, r in st] +
                       [f"{m - bm:.3f}" for (m, _), (bm, _) in zip(st, bstat)] +
                       [f"{near(3097.2, d) - near(3097.2, bd):.3f}", f"{near(3576.3, d) - near(3576.3, bd):.3f}"])
    # the 3D error as signatures
    ref = load_r1(os.path.join(OUT, "s5_sp_full_pmass_refsteps_r1.csv"))
    assert len(ref) == len(base) and all(abs(a[0] - b[0]) < 1e-6 for a, b in zip(ref, base))
    keep = [k for k, (t, d, s) in enumerate(ref) if t > 60 and s != 4]
    need = [-ref[k][1] for k in keep]
    sig = {n: [runs[n][k][1] - base[k][1] for k in keep] for n in runs if n != "pm_ref" and len(runs[n]) == len(base)}
    fits = []
    names = [n for n in sig if not n.startswith("tp_none") and n not in ("lumped_N40", "nokinwin", "current_m1.65e-3")]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, r = lstsq([sig[a], sig[b]], need)
            fits.append((r, (a, b), x))
    fits.sort()
    segs = [ref[k][2] for k in keep]

    def predicted(combo):
        e = [-v for v in need]
        for n, c in combo:
            e = [ei + c * si for ei, si in zip(e, sig[n])]
        return [(mean([e[j] for j in range(len(e)) if segs[j] == s]), rms([e[j] for j in range(len(e)) if segs[j] == s]))
                for s in (1, 2, 3, 5)]

    with open(os.path.join(OUT, "decomposition.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# 3D model (s5_sp_full_pmass_refsteps_20261014-0026) error against R1 = -sum c_i x (1D signature_i) "
                    "+ residual; R1 times > 60 s, CV excluded; rms of the 3D error itself %.3f mV" % rms(need)])
        w.writerow(["rank", "signature_1", "c_1", "signature_2", "c_2", "residual_rms_mV"])
        for k, (r, (a, b), x) in enumerate(fits[:15]):
            w.writerow([k + 1, a, f"{x[0]:.3f}", b, f"{x[1]:.3f}", f"{r:.3f}"])
        w.writerow([])
        w.writerow(["# predicted 3D error against R1 after applying signatures (mean / rms, mV)", "", "", "", "", ""])
        w.writerow(["applied", "CC discharge", "rest 1", "CC charge", "rest 2", ""])
        for lab, combo in (("none (the 3D model now)", []), ("MIXING_HEAT=approx", [("mix_approx", 1.0)]),
                           ("inventory -0.154 % only", [("current_m1e-3", 1.54)]),
                           ("MIXING_HEAT=approx + inventory -0.154 %", [("mix_approx", 1.0), ("current_m1e-3", 1.54)])):
            p = predicted(combo)
            w.writerow([lab] + [f"{m:.2f} / {r:.2f}" for m, r in p] + [""])
    # the two solves
    fdig = os.path.join(REPO, "data", "digitized", "F1_voltage_current__E_cell_V.csv")
    lines = [l for l in open(fdig) if not l.startswith("#")]
    hdr = lines[0].strip().split(",")
    F = [dict(zip(hdr, l.strip().split(","))) for l in lines[1:] if l.strip()]
    rv = [l.strip().split(",") for l in open(os.path.join(REPO, "data", "comsol_reference", "comsol_cell_voltage_probe.csv"))
          if not l.startswith("#")][1:]
    tr = [float(a) for a, b in rv]
    Er = [float(b) for a, b in rv]
    to = [r[0] for r in ref]
    Eo = [er + d / 1e3 for (t, d, s), er in zip(ref, Er)]

    def interp(t, ts, es):
        for k in range(1, len(ts)):
            if ts[k] >= t and ts[k] > ts[k - 1]:
                return es[k - 1] + (es[k] - es[k - 1]) * (t - ts[k - 1]) / (ts[k] - ts[k - 1])
        return float("nan")
    cut = next(k for k in range(len(tr)) if tr[k] >= 3079.0)
    sigA = {round(ref[k][0], 3): sig["current_m1e-3"][j] * 1.54 for j, k in enumerate(keep)}
    sigB = {round(ref[k][0], 3): sig["mix_approx"][j] for j, k in enumerate(keep)}
    with open(os.path.join(OUT, "two_solves.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# CC discharge in time bins (mV): the slide F1 (earlier solve) minus R1 and minus our 3D model; "
                    "A = 1.54 x the -0.1 % current signature, B = the MIXING_HEAT=approx signature (1D)"])
        w.writerow(["t_from_s", "t_to_s", "n_F1", "F1_minus_R1", "F1_minus_our3D", "our3D_minus_R1", "A", "minus_B"])
        for a, b in ((60, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 2500), (2500, 2950)):
            pts = [r for r in F if a < float(r["t_s"]) < b and r["steep"] == "0"]
            d1 = [float(r[hdr[1]]) - interp(float(r["t_s"]), tr[:cut], Er[:cut]) for r in pts]
            d2 = [float(r[hdr[1]]) - interp(float(r["t_s"]), to[:cut], Eo[:cut]) for r in pts]
            ts = [t for t in sigA if a < t < b]
            w.writerow([a, b, len(pts), f"{1e3 * mean(d1):.2f}", f"{1e3 * mean(d2):.2f}", f"{1e3 * (mean(d1) - mean(d2)):.2f}",
                        f"{mean([sigA[t] for t in ts]):.2f}", f"{-mean([sigB[t] for t in ts]):.2f}"])
        w.writerow([])
        w.writerow(["# switch times (s): R1 (solve of 14 April 2026, solver log, COMSOL 6.4) and the slides F1/F11 "
                    "(median of the vertical current steps), and the plot group pg44's stored data range end"])
        w.writerow(["switch", "R1", "F1_current", "F11_current", "", "", "", ""])
        swR = [3079.165, 3584.165, 6143.434, 7297.849, 7802.849]
        meds = {}
        for name, fn in (("F1", "F1_voltage_current__I_cell_A.csv"), ("F11", "F11_temperature_current__I_cell_A.csv")):
            ls = [l for l in open(os.path.join(REPO, "data", "digitized", fn)) if not l.startswith("#")]
            h = ls[0].strip().split(",")
            rr = [dict(zip(h, l.strip().split(","))) for l in ls[1:] if l.strip()]
            meds[name] = []
            for s in swR:
                st = sorted(float(r["t_s"]) for r in rr if r["steep"] == "1" and abs(float(r["t_s"]) - s) < 60)
                meds[name].append(st[len(st) // 2] if st else float("nan"))
        for k, lab in enumerate(["end of CC discharge", "end of rest 1", "CC to CV", "end of CV", "end of rest 2"]):
            w.writerow([lab, f"{swR[k]:.3f}", f"{meds['F1'][k]:.1f}", f"{meds['F11'][k]:.1f}", "", "", "", ""])
        w.writerow(["pg44 stored data range end (dmodel.xml p:xmax; study p:t)", "", "7779.909", "", "", "", "", ""])
    # the reference's segregated stepping, emulated on the 1D cell (scripts/dev/fix1d_segregated.jl): each variant
    # minus the converged solution on the same (R1) steps, against the unexplained part A = need - B (mixing heat)
    sdir = os.path.join(root, "segregated")
    if os.path.isdir(sdir):
        def emu(fn):
            with open(os.path.join(sdir, fn)) as f:
                return list(csv.DictReader(f))
        needA = [-ref[k][1] - (runs["mix_approx"][k][1] - base[k][1]) for k in range(len(ref))]
        with open(os.path.join(OUT, "segregated_emulation.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["# 1D emulation of the reference's segregated steps (two sweeps per R1 step, groups [phi, i_app] "
                        "[c_l] [c_s neg] [c_s pos, damping 0.8] [T], frozen particle Jacobians) minus the converged "
                        "solution on the same steps (mV); A_target = the unexplained part (3D error minus the mixing-heat "
                        "signature); coef_on_A: least-squares multiple of the emulated difference that best gives A "
                        "(+1 would explain it)"])
            w.writerow(["variant", "mean_CC_discharge", "mean_rest1", "mean_CC_charge", "mean_rest2", "coef_on_A",
                        "max_total_Li_drift_rel", "neg_inventory_moved_at_3079s_vs_converged_pct"])
            for v in ("seg1", "seg2", "seg3", "seg10", "seg2_jupd", "seg2_nodamp", "seg2_tol", "seg2_aa", "seg2_mix"):
                if not os.path.isfile(os.path.join(sdir, v + ".csv")):
                    continue
                R = emu(v + ".csv"); C = emu("conv_mix.csv" if v.endswith("_mix") else "conv.csv")
                d = [1e3 * (float(a["E_V"]) - float(b["E_V"])) for a, b in zip(R, C)]
                segm = [mean([d[k] for k in range(len(d)) if ref[k][2] == sg and ref[k][0] > 0.5]) for sg in (1, 2, 3, 5)]
                kk = [k for k in keep]
                coef = sum(d[k] * needA[k] for k in kk) / sum(d[k] ** 2 for k in kk)
                li = max(abs(float(r["Li_rel"])) for r in R)
                q = next(float(r["q_neg_C_m2"]) for r in R if abs(float(r["t_s"]) - 3079.165) < 1e-3)
                qc = next(float(r["q_neg_C_m2"]) for r in C if abs(float(r["t_s"]) - 3079.165) < 1e-3)
                w.writerow([v] + [f"{x:.2f}" for x in segm] + [f"{coef:.2f}", f"{li:.1e}", f"{100 * (q - qc) / qc:.3f}"])
            w.writerow(["A_target"] + [f"{mean([needA[k] for k in range(len(ref)) if ref[k][2] == sg and ref[k][0] > 0.5]):.2f}"
                                       for sg in (1, 2, 3, 5)] + ["1", "0", "-0.154 (equivalent)"])
    print("wrote", ", ".join(sorted(os.listdir(OUT))))
    print("best pair:", fits[0][1], ["%.2f" % v for v in fits[0][2]], "residual %.3f mV" % fits[0][0])


if __name__ == "__main__":
    main()
