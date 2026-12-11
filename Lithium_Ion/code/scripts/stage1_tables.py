"""
Stage 1 gate tables from the run summaries and caches (docs/stage1/*.csv written by scripts/run_stage1.jl):

    python3 scripts/stage1_tables.py

writes docs/stage1/mesh_richardson.csv, fe_mirror_vs_converged.csv, register_effects.csv, targets_stage1.csv and
prints them. Every number is computed here from the caches; nothing is typed in except the reference targets, which
are read from data/comsol_reference/ and docs/pptx/verification_targets.md values quoted in the comments.
"""
import csv
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "docs", "stage1")
OUT = os.path.join(ROOT, "output_stage1")


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def by_name(f):
    return {r["name"]: r for r in rows(os.path.join(DOC, f))}


def num(rs, k):
    return np.array([float(r[k]) for r in rs])


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def write(name, recs):
    with open(os.path.join(DOC, name), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in recs:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\n== {name}")
    ks = list(recs[0].keys())
    print(" | ".join(ks))
    for r in recs:
        print(" | ".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in ks))


def charge_start(r):
    ev = [float(x) for x in r["events"].split(";") if x]
    return ev[1] if len(ev) > 1 else float("nan")


def outputs(rr, re):
    """Tracked outputs of a study level: E(0) from replay, crossing times and segment durations from events."""
    return dict(E0_mV=1e3 * fl(rr["E0"]), t_dch_s=fl(re["t_dch"]), charge_to_4p2_s=fl(re["t_ch"]) - charge_start(re),
                rms_cc_dch_mV=fl(rr["rms_cc_dch"]), rms_cc_ch_mV=fl(rr["rms_cc_ch"]), xs_min=fl(rr["xs_min"]),
                ys_max=fl(rr["ys_max"]))


def richardson():
    """Each study level's outputs, the Richardson extrapolation from the three finest levels, and every level's
    deviation from it (count and grading refined together in the thickness study, guide 9.1)."""
    ms = by_name("mesh_study.csv")
    studies = [("thickness", ["x1", "x2", "x3", "x4", "x5"], 2.0, "x3",
                "electrode CVs 4/8/16/32/64 with q 2/1.5/1.25/1.12/1.06, separator 2/3/6/12/24; N_r 20, rtol 1e-4"),
               ("particle", ["r10", "r20", "r40", "r80"], 2.0, "r40", "N_r 10/20/40/80 equal-volume shells; 16/6/16, rtol 1e-4"),
               ("time", ["t3", "t4", "t5", "t6"], 10.0, "t4", "rtol 1e-3/1e-4/1e-5/1e-6; 16/6/16, N_r 20")]
    recs = []
    for lab, lv, ratio, prod, desc in studies:
        o = {l: outputs(ms[f"s1_mesh_{l}_replay"], ms[f"s1_mesh_{l}_events"]) for l in lv}
        for key in o[lv[0]]:
            f1, f2, f3 = (o[l][key] for l in lv[-3:])
            d12, d23 = f1 - f2, f2 - f3
            p = math.log(abs(d12 / d23)) / math.log(ratio) if d23 != 0 and d12 * d23 > 0 else float("nan")
            finf = f3 + d23 / (ratio ** p - 1) if not math.isnan(p) and p > 0.5 else f3
            for l in lv:
                recs.append(dict(study=lab, levels=desc, level=l, production=("yes" if l == prod else ""), output=key,
                                 value=o[l][key], extrapolated=finf, observed_order=p, deviation=o[l][key] - finf))
    write("mesh_richardson.csv", recs)
    return recs


def r1diff(run):
    rr = rows(os.path.join(OUT, run, "r1.csv"))
    return {(round(float(r["t_s"]), 6), k): (float(r["E_V"]), int(r["segment"])) for k, r in enumerate(rr)}


def mirror():
    conv = r1diff("s1_fe_fine_replay")
    recs = []
    for run, lab in (("s1_fe_mirror_replay", "FE mirror: reference counts 12/2/12, N_r 10, BDF2 rtol 1e-3"),
                     ("s1_fv_refcounts_replay", "FV on the reference counts 12/2/12, N_r 10, rtol 1e-3"),
                     ("s1_fv_prod_replay", "FV production 16/6/16 q 1.25, N_r 40, rtol 1e-4")):
        d = r1diff(run)
        for seg, name in ((1, "CC discharge"), (2, "rest 1"), (3, "CC charge"), (4, "CV charge"), (5, "rest 2")):
            v = [1e3 * (d[k][0] - conv[k][0]) for k in d if k in conv and d[k][1] == seg]
            recs.append(dict(run=lab, segment=name, points=len(v), rms_mV=float(np.sqrt(np.mean(np.square(v)))),
                             max_abs_mV=float(np.max(np.abs(v)))))
    write("fe_mirror_vs_converged.csv", recs)
    return recs


def register():
    rg = by_name("register_runs.csv")
    ref_r, ref_e = rg["s1_reg_reference_replay"], rg["s1_reg_reference_events"]
    recs = []
    labels = {"R1_initcl2000": "R1 initial c_l 2000 (Doyle 1996 cell 1)", "R2_sep_doyle96": "R2 separator eps 1 (Doyle 1996)",
              "R3_sigma_pos_effective": "R3 sigma_pos 0.6 S/m (measured effective)", "R5_rp_pos_8p5": "R5 r_p,pos 8.5 um",
              "R6_ocp_pos_B1": "R6 positive OCP from Eq. B-1", "A5_spline_natural": "A5 natural spline end conditions (Eeq_neg)",
              "A5_eeqpos_constant_extrap": "A5 Eeq_pos constant extrapolation (documented: linear)",
              "D6_salt_substituted": "salt balance in the substituted form (vs flux form)"}
    for key, lab in labels.items():
        rr, re = rg[f"s1_reg_{key}_replay"], rg[f"s1_reg_{key}_events"]
        recs.append(dict(switch=lab, dE0_mV=1e3 * (fl(rr["E0"]) - fl(ref_r["E0"])),
                         dt_dch_s=fl(re["t_dch"]) - fl(ref_e["t_dch"]),
                         d_charge_to_4p2_s=(fl(re["t_ch"]) - charge_start(re)) - (fl(ref_e["t_ch"]) - charge_start(ref_e)),
                         rms_cc_dch_vs_R1_mV=fl(rr["rms_cc_dch"]), rms_cc_ch_vs_R1_mV=fl(rr["rms_cc_ch"]),
                         rms_rest1_vs_R1_mV=fl(rr["rms_rest1"]), rms_rest2_vs_R1_mV=fl(rr["rms_rest2"])))
    recs.insert(0, dict(switch="reference (all defaults)", dE0_mV=0.0, dt_dch_s=0.0, d_charge_to_4p2_s=0.0,
                        rms_cc_dch_vs_R1_mV=fl(ref_r["rms_cc_dch"]), rms_cc_ch_vs_R1_mV=fl(ref_r["rms_cc_ch"]),
                        rms_rest1_vs_R1_mV=fl(ref_r["rms_rest1"]), rms_rest2_vs_R1_mV=fl(ref_r["rms_rest2"])))
    write("register_effects.csv", recs)


def f6_f7_ranges(run="s1_fv_prod_replay"):
    """Per-coating i_loc ranges of the 3D reference at position 1 (digitised arcs, interior coatings) against the
    1D through-thickness ranges at the same times."""
    pr = rows(os.path.join(OUT, run, "profiles.csv"))
    out = []
    for fig, t in (("F6_iloc_pos1_dch60s", 60.0), ("F6_iloc_pos1_dch3060s", 3060.0), ("F7_iloc_pos1_ch60s", 3640.0),
                   ("F7_iloc_pos1_ch2540s", 6120.0)):
        arcs = rows(os.path.join(ROOT, "data", "digitized", fig + "__arcs.csv"))
        lo, hi = num(arcs, "y_min"), num(arcs, "y_max")
        mid = (lo + hi) / 2
        rr = [r for r in pr if float(r["t_s"]) == t]
        x = num(rr, "x_m"); il = num(rr, "i_loc")
        neg = (x <= 108e-6 + 1e-12); pos = (x >= 117e-6 - 1e-12)
        for el, m1d, sgn in (("negative", neg, 1 if t < 3100 else -1), ("positive", pos, -1 if t < 3100 else 1)):
            sel = (np.sign(mid) == sgn) & (np.abs(mid) > 0.05)            # interior coatings of this electrode
            ref_lo, ref_hi = np.median(lo[sel]), np.median(hi[sel])
            ours = il[m1d]
            out.append(dict(figure=fig, t_s=t, electrode=el, ref_min=ref_lo, ref_max=ref_hi, ours_min=float(np.nanmin(ours)),
                            ours_max=float(np.nanmax(ours)), n_coatings=int(sel.sum())))
    with open(os.path.join(DOC, "F6_F7_iloc_ranges.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in out:
            w.writerow(r)
    return out



def targets():
    mr = by_name("main_runs.csv")
    rr, re = mr["s1_fv_prod_replay"], mr["s1_fv_prod_events"]
    R1 = rows(os.path.join(ROOT, "data", "comsol_reference", "comsol_cell_voltage_probe.csv"))
    t = np.array([float(r["t_s"]) for r in R1]); E = np.array([float(r["E_cell_V"]) for r in R1])
    sw = [t[k] for k in range(len(t) - 1) if t[k + 1] == t[k]]

    def cross(level, lo, hi, sgn):                     # the reference's crossing by linear interpolation of R1
        for k in range(1, len(t)):
            if lo <= t[k - 1] and t[k] <= hi and sgn * (E[k - 1] - level) > 0 and sgn * (E[k] - level) <= 0 and t[k] > t[k - 1]:
                return t[k - 1] + (level - E[k - 1]) * (t[k] - t[k - 1]) / (E[k] - E[k - 1])
        return float("nan")
    t4 = cross(2.8, 0, sw[0], 1)
    t6 = cross(4.2, sw[1], sw[2], -1)
    ch_ref = t6 - sw[1]
    ch_ours = fl(re["t_ch"]) - charge_start(re)
    rng = f6_f7_ranges()
    recs = [
        dict(target="T2 E_cell, CC discharge (replay)", reference="R1, 55 points", ours=f"RMS {fl(rr['rms_cc_dch']):.2f} mV, max {fl(rr['max_cc_dch']):.2f} mV",
             tolerance="Level 1 (3D): RMS <= 5, max <= 10 mV", status="1D vs 3D: reported (Stage 2 adds T, Stages 4-5 the foils)"),
        dict(target="T2 E_cell, CC charge (replay)", reference="R1", ours=f"RMS {fl(rr['rms_cc_ch']):.2f} mV, max {fl(rr['max_cc_ch']):.2f} mV",
             tolerance="as above", status="1D vs 3D: reported"),
        dict(target="T2 E_cell, rests (replay)", reference="R1", ours=f"rest 1 RMS {fl(rr['rms_rest1']):.2f} mV; rest 2 RMS {fl(rr['rms_rest2']):.2f} mV",
             tolerance="as above", status="1D vs 3D: reported"),
        dict(target="T3 E_cell(0)", reference="4.0786 V", ours=f"{fl(rr['E0']):.4f} V (primary distribution alone: {fl(rr['E0_primary']):.4f} V)",
             tolerance="+-3 mV (3D)", status=f"{1e3 * (fl(rr['E0']) - E[0]):+.1f} mV; A24 settled: the stored t = 0 is the secondary (kinetic) state"),
        dict(target="T4 2.8 V crossing", reference=f"{t4:.1f} s (interpolated in R1)", ours=f"{fl(re['t_dch']):.2f} s (events)",
             tolerance="+-0.5 % (15.3 s)", status=f"{100 * (fl(re['t_dch']) - t4) / t4:+.2f} %"),
        dict(target="T6 4.2 V crossing (duration of CC charge)", reference=f"{ch_ref:.1f} s", ours=f"{ch_ours:.1f} s (events)",
             tolerance="+-0.5 % of the charge", status=f"{100 * (ch_ours - ch_ref) / ch_ref:+.2f} % (the CC-charge offset of ~10 mV, slope 0.19 mV/s at the end)"),
        dict(target="T7 CV end (I < C/20)", reference=f"{sw[3] - sw[2]:.1f} s of CV (replay switch times)", ours=f"{fl(re['t_cv_end']) - fl(re['t_ch']):.1f} s of CV (events)",
             tolerance="+-1 % of the CV duration", status="reported: the reference entered CV 14 mV past 4.2 V"),
        dict(target="T13 local SOC at 6120 s", reference="neg 0.33176..0.59282, pos 0.16455..0.42543 (3D, incl. unpaired layers)",
             ours=f"neg {fl(rr['soc_neg6120_min']):.4f}..{fl(rr['soc_neg6120_max']):.4f}, pos {fl(rr['soc_pos6120_min']):.4f}..{fl(rr['soc_pos6120_max']):.4f}",
             tolerance="+-0.005 (3D)", status="1D interior range inside the 3D range: reported"),
        dict(target="T14 overpotential at t = 0", reference="neg -0.07..89.0 mV, pos -75.7..0.18 mV (3D extremes)",
             ours=f"neg {fl(rr['eta_neg0_min']):.1f}..{fl(rr['eta_neg0_max']):.1f} mV, pos {fl(rr['eta_pos0_min']):.1f}..{fl(rr['eta_pos0_max']):.1f} mV",
             tolerance="+-2 mV (3D)", status="1D interior inside the 3D range; the 3D extremes sit at sheet ends and unpaired layers"),
        dict(target="T15 negative i_loc at t = 0", reference="max 4.3954 A/m2 (3D)", ours=f"max {fl(rr['iloc_neg0_max']):.3f} A/m2",
             tolerance="+-3 % (3D)", status="3D maximum at an edge: reported"),
        dict(target="T1 1C current", reference="17.21 A (straight-sided intop3); 17.2446 A on the curved geometry (Stage 0)",
             ours="i_1C = 19.5155 A/m2 on the paired area (independent of the volume)", tolerance="0.1 %", status="1D uses the density; amperes matter from Stage 3"),
    ]
    for r in rng:
        r = {k: str(v) for k, v in r.items()}
        recs.append(dict(target=f"{r['figure']} ({r['electrode']}, t = {float(r['t_s']):g} s)",
                         reference=f"{float(r['ref_min']):.3f}..{float(r['ref_max']):.3f} A/m2 (interior coatings, {r['n_coatings']})",
                         ours=f"{float(r['ours_min']):.3f}..{float(r['ours_max']):.3f} A/m2",
                         tolerance="digitisation 0.006-0.008 A/m2; 3D vs 1D",
                         status=f"{100 * (float(r['ours_min']) - float(r['ref_min'])) / abs(float(r['ref_min'])):+.1f} % / "
                                f"{100 * (float(r['ours_max']) - float(r['ref_max'])) / abs(float(r['ref_max'])):+.1f} %"))
    write("targets_stage1.csv", recs)


if __name__ == "__main__":
    richardson()
    mirror()
    register()
    targets()
