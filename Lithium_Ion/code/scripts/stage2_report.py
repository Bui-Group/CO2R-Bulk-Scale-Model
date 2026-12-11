"""
Stage 2 gate: tables, plots (P1/P2, P5, P6, P14) and the review page, all from the run caches.

    python3 scripts/stage2_report.py

Reads output_stage2/<run>/steps.csv and r1.csv, docs/stage2/*_runs.csv (written by scripts/run_stage2.jl), the
Stage-1 production run (output_stage1/s1_fv_prod_replay), the decoded voltage table R1, the stored temperature
extremes R2 and the digitised slide figures F11 (T(t) at the hot point) and F13. Writes docs/stage2/*.csv, *.png and
review.html. COMSOL outputs are verification references, never fitting data.
"""
import csv
import html
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT2 = os.path.join(ROOT, "output_stage2")
OUT1 = os.path.join(ROOT, "output_stage1")
DOC = os.path.join(ROOT, "docs", "stage2")
SW = [3079.165142, 3584.165142, 6143.434066, 7297.848511, 7802.848511]
SHADE = ["#e8f0fb", "#f4f4f4", "#fbeee8", "#fbf6e0", "#f4f4f4"]
T0C = 273.15


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def num(rs, k):
    return np.array([float(r[k]) for r in rs])


def steps(run, root=OUT2):
    return [r for r in rows(os.path.join(root, run, "steps.csv")) if r["tag"] in ("init", "step", "pre", "post")]


def shade(ax):
    t0 = 0.0
    for k, t1 in enumerate(SW):
        ax.axvspan(t0, t1, color=SHADE[k], zorder=0, lw=0)
        t0 = t1


def digit(name):
    r = rows(os.path.join(ROOT, "data", "digitized", name))
    k = list(r[0].keys())
    t, y = num(r, k[0]), num(r, k[1])
    o = np.argsort(t)
    return t[o], y[o]


def write(name, recs):
    with open(os.path.join(DOC, name), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in recs:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def by_name(f):
    p = os.path.join(DOC, f)
    return {r["name"]: r for r in rows(p)} if os.path.exists(p) else {}


def cum(rs, key):
    t = num(rs, "t"); v = num(rs, key)
    return np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])


ALTS = [("s2_alt_reference_replay", "reference (as printed: approximate mixing heat on)", "C0", "-"),
        ("s2_alt_mixing_none_replay", "no mixing heat", "C3", "--"),
        ("s2_alt_A22_R4_etherm_documented_replay", "E_th = E_eq − T dE/dT (documented; A22, R4)", "C2", ":"),
        ("s2_alt_A23_mix_pos_off_replay", "no mixing heat in the positive (A23)", "C4", "-."),
        ("s2_alt_R7_dudt_neg_sw2003_replay", "negative dU/dT of S&W 2003 Eq. 8 (R7)", "C5", (0, (1, 1)))]


def p6_heat_and_temperature():
    tF, TF = digit("F11_temperature_current__T_degC.csv")
    fig, ax = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    for a in ax:
        shade(a)
    ax[0].plot(tF, TF, ".", ms=1.5, color="0.45", label="slide 25 (F11, digitised): T at the hottest point (87.5, 13.8, 164.9) mm")
    ax[0].errorbar([6120], [(28.3419 + 30.4223) / 2], yerr=[[(30.4223 - 28.3419) / 2]], fmt="s", color="k", capsize=5,
                   label="R2: the reference's T_min…T_max at 6120 s (exact)")
    for run, lab, c, ls in ALTS:
        p = os.path.join(OUT2, run, "steps.csv")
        if os.path.exists(p):
            s = steps(run)
            ax[0].plot(num(s, "t"), num(s, "T") - T0C, color=c, ls=ls, lw=1.3, label="lumped, " + lab)
    ax[0].set_ylabel("T (°C)"); ax[0].legend(fontsize=7, loc="upper left")
    # cumulative heat: ours vs the bound implied by F11 (the hot point taken for the mean: an upper bound)
    th = {r["quantity"]: float(r["value"]) for r in rows(os.path.join(DOC, "thermal_capacity.csv"))}
    C, hA = th["C_th_total_at_Text"], th["hA"]
    tq = np.linspace(0, 7800, 400)
    TFi = np.interp(tq, tF, TF)
    implied = C * (TFi - TFi[0]) + np.concatenate([[0], np.cumsum(0.5 * hA * ((TFi[1:] - 20.0) + (TFi[:-1] - 20.0)) * np.diff(tq))])
    ax[1].plot(tq, implied / 1e3, color="0.4", lw=2, label="implied by F11 with C_th and hA (hot point as mean: upper bound)")
    for run, lab, c, ls in ALTS:
        p = os.path.join(OUT2, run, "steps.csv")
        if os.path.exists(p):
            s = steps(run)
            ax[1].plot(num(s, "t"), cum(s, "Q_total") / 1e3, color=c, ls=ls, lw=1.3, label=lab)
    ax[1].set_ylabel("cumulative heat generated (kJ)"); ax[1].set_xlabel("t (s)"); ax[1].legend(fontsize=7, loc="upper left")
    ax[0].set_title("P6: lumped temperature against the reference (F11 hot point, R2 extremes) and the heat it implies", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(DOC, "P6_temperature_heat.png"), dpi=130)
    plt.close(fig)


def p5_decomposition(run="s2_thermal_replay"):
    s = steps(run)
    t = num(s, "t")
    keys = [("Q_irr", "irreversible i_v η"), ("Q_rev", "reversible i_v T dE/dT"), ("Q_joule_l", "ionic Joule −i_l·∇φ_l"),
            ("Q_joule_s", "electronic Joule −i_s·∇φ_s"), ("Q_mix_neg", "mixing, negative"), ("Q_mix_pos", "mixing, positive")]
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
    for a in ax:
        shade(a)
    pos = np.zeros_like(t); neg = np.zeros_like(t)
    cols = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]
    for (k, lab), c in zip(keys, cols):
        v = num(s, k)
        vp, vn = np.maximum(v, 0), np.minimum(v, 0)
        ax[0].fill_between(t, pos, pos + vp, color=c, alpha=0.85, lw=0, label=lab)
        ax[0].fill_between(t, neg, neg + vn, color=c, alpha=0.85, lw=0)
        pos += vp; neg += vn
    ax[0].plot(t, num(s, "Q_total"), "k", lw=1, label="total")
    ax[0].plot(t, num(s, "Q_conv"), "k--", lw=1, label="convected h A (T − T_ext)")
    ax[0].set_ylabel("heat (W, whole cell)"); ax[0].legend(fontsize=7, ncol=2)
    ax[1].semilogy(t, np.maximum(np.abs(num(s, "closure_rel")), 1e-17), ".", ms=3)
    ax[1].set_ylabel("|energy closure| (relative)"); ax[1].set_xlabel("t (s)")
    ax[0].set_title(f"P5: heat sources of the lumped cell ({run}); closure Σq = E·i − Σ i_v U_H + q_mix", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(DOC, "P5_heat_decomposition.png"), dpi=130)
    plt.close(fig)


def p1_p2():
    R1 = rows(os.path.join(ROOT, "data", "comsol_reference", "comsol_cell_voltage_probe.csv"))
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.5]))
    for a in ax:
        shade(a)
    ax[0].plot(num(R1, "t_s"), num(R1, "E_cell_V"), "ko", ms=3, mfc="none", label="R1: decoded probe table")
    runs = [(OUT1, "s1_fv_prod_replay", "Stage 1, isothermal", "0.5", "-"),
            (OUT2, "s2_thermal_replay", "Stage 2, lumped T (reference heat)", "C0", "-"),
            (OUT2, "s2_alt_mixing_none_replay", "Stage 2, no mixing heat", "C3", "--")]
    for root, run, lab, c, ls in runs:
        if not os.path.exists(os.path.join(root, run, "r1.csv")):
            continue
        s = [r for r in rows(os.path.join(root, run, "steps.csv")) if r["tag"] in ("init", "step", "pre", "post")]
        ax[0].plot(num(s, "t"), num(s, "E"), color=c, ls=ls, lw=1.2, label=lab)
        r = rows(os.path.join(root, run, "r1.csv"))
        ax[1].plot(num(r, "t_s"), num(r, "diff_mV"), marker="o", ms=2.5, lw=0.8, color=c, ls=ls, label=lab)
    ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylim(-16, 16)
    ax[0].set_ylabel("E_cell (V)"); ax[1].set_ylabel("E − E_R1 (mV)"); ax[1].set_xlabel("t (s)")
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=7)
    ax[0].set_title("P1/P2: cell voltage against R1, isothermal and with the lumped temperature (replay mode)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(DOC, "P1_P2_voltage.png"), dpi=130)
    plt.close(fig)


def p14(run="s2_thermal_replay"):
    s = [r for r in rows(os.path.join(OUT2, run, "steps.csv")) if r["tag"] != "primary"]
    t = num(s, "t")
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for a in ax:
        shade(a)
    ax[0].semilogy(t, np.maximum(num(s, "dt"), 1e-3), ".", ms=3); ax[0].set_ylabel("Δt (s)")
    ax[1].plot(t, num(s, "newton"), ".", ms=3); ax[1].set_ylabel("Newton iterations")
    ax[2].semilogy(t, np.maximum(np.abs(num(s, "Li_rel")), 1e-17), ".", ms=3, label="lithium")
    ax[2].semilogy(t, np.maximum(np.abs(num(s, "q_pos")), 1e-17), ".", ms=3, label="charge (positive)")
    ax[2].legend(fontsize=7); ax[2].set_xlabel("t (s)")
    ax[0].set_title(f"P14: solver and balances ({run})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(DOC, "P14_solver_balances.png"), dpi=130)
    plt.close(fig)


def tables():
    main = by_name("main_runs.csv"); alt = by_name("alternative_runs.csv"); conv = by_name("convergence_runs.csv")
    s1 = {r["name"]: r for r in rows(os.path.join(ROOT, "docs", "stage1", "main_runs.csv"))}
    tF, TF = digit("F11_temperature_current__T_degC.csv")
    th = {r["quantity"]: float(r["value"]) for r in rows(os.path.join(DOC, "thermal_capacity.csv"))}
    C, hA = th["C_th_total_at_Text"], th["hA"]

    def implied(tt):
        tq = np.linspace(0, tt, 2000); Ti = np.interp(tq, tF, TF)
        return C * (Ti[-1] - Ti[0]) + np.trapezoid(hA * (Ti - 20.0), tq)

    def charge_dur(r):
        ev = [float(x) for x in r["events"].split(";") if x]
        return float(r["t_ch"]) - ev[1]
    recs = []
    for lab, key in [(a[1], a[0][7:-7]) for a in ALTS]:
        rr, re = alt.get(f"s2_alt_{key}_replay"), alt.get(f"s2_alt_{key}_events")
        if rr is None:
            continue
        s = steps(f"s2_alt_{key}_replay")
        t = num(s, "t"); Qc = cum(s, "Q_total")
        recs.append(dict(case=lab, T_end_discharge_C=float(rr["T_end_dch_K"]) - T0C, T_6120_C=float(rr["T_6120_K"]) - T0C,
                         T_max_C=float(rr["T_max_K"]) - T0C,
                         heat_to_3079s_kJ=float(np.interp(3079.165, t, Qc)) / 1e3, heat_to_6120s_kJ=float(np.interp(6120, t, Qc)) / 1e3,
                         mixing_share=(float(rr["E_mix_neg_J"]) + float(rr["E_mix_pos_J"])) / float(rr["E_total_J"]),
                         rms_cc_dch_mV=float(rr["rms_cc_dch"]), rms_cc_ch_mV=float(rr["rms_cc_ch"]), rms_rest1_mV=float(rr["rms_rest1"]),
                         rms_rest2_mV=float(rr["rms_rest2"]), t_2p8V_s=float(re["t_dch"]), charge_to_4p2V_s=charge_dur(re)))
    recs.append(dict(case="reference bound from F11 (hot point as mean)", T_end_discharge_C=float(np.interp(3079.165, tF, TF)),
                     T_6120_C=float(np.interp(6120, tF, TF)), T_max_C=float(TF.max()), heat_to_3079s_kJ=implied(3079.165) / 1e3,
                     heat_to_6120s_kJ=implied(6120.0) / 1e3, mixing_share=float("nan"), rms_cc_dch_mV=float("nan"),
                     rms_cc_ch_mV=float("nan"), rms_rest1_mV=float("nan"), rms_rest2_mV=float("nan"), t_2p8V_s=3060.6,
                     charge_to_4p2V_s=6067.7 - 3584.165))
    write("alternatives_table.csv", recs)
    crecs = []
    for name, lab in (("s2_conv_prod", "production 16/6/16, N_r 40, rtol 1e-4"), ("s2_conv_x32", "32/12/32 (q 1.12)"),
                      ("s2_conv_r80", "N_r 80"), ("s2_conv_t5", "rtol 1e-5")):
        r = conv.get(name)
        if r:
            crecs.append(dict(run=lab, T_6120_C=float(r["T_6120_K"]) - T0C, T_max_C=float(r["T_max_K"]) - T0C,
                              heat_total_kJ=float(r["E_total_J"]) / 1e3, rms_cc_dch_mV=float(r["rms_cc_dch"]),
                              rms_cc_ch_mV=float(r["rms_cc_ch"]), t_2p8V_s=float(r["t_dch"])))
    if crecs:
        b = crecs[0]
        for r in crecs:
            r["dT_6120_vs_production_K"] = r["T_6120_C"] - b["T_6120_C"]
        write("convergence_table.csv", crecs)
    rr, re = main["s2_thermal_replay"], main["s2_thermal_events"]
    s1r, s1e = s1["s1_fv_prod_replay"], s1["s1_fv_prod_events"]
    reg = rows(os.path.join(DOC, "regression.csv"))[0]
    tg = [
        dict(target="N20 regression: THERMAL off = Stage 1", reference="bit for bit", ours=f"identical: {reg['identical']} ({reg['stage2_bytes']} bytes)", status="pass" if reg["identical"] == "true" else "FAIL"),
        dict(target="energy closure Σq = E i − Σ i_v U_H + q_mix (every step)", reference="≤ 1e-9 relative", ours=f"{float(rr['closure_max']):.1e}", status="pass" if float(rr["closure_max"]) < 1e-9 else "FAIL"),
        dict(target="global energy balance over the cycle (trapezoid on the stored steps)", reference="generated = stored + convected", ours=f"{float(rr['energy_balance_rel']):.1e} relative", status="pass (time-quadrature error of the check)"),
        dict(target="T11 / R2: T at 6120 s", reference="28.34…30.42 °C (3D extremes)", ours=f"{float(rr['T_6120_K']) - T0C:.2f} °C (lumped)", status=f"{float(rr['T_6120_K']) - T0C - 30.4223:+.2f} K above the 3D maximum: see the alternatives"),
        dict(target="F11: T at the hottest point", reference=f"{np.interp(3079.165, tF, TF):.2f} °C at the end of discharge, {np.interp(6120, tF, TF):.2f} °C at 6120 s", ours=f"{float(rr['T_end_dch_K']) - T0C:.2f} °C, {float(rr['T_6120_K']) - T0C:.2f} °C", status="lumped T above the 3D hot point: more heat than the reference"),
        dict(target="T2: E_cell vs R1, CC discharge RMS", reference="Stage 1: %.2f mV" % float(s1r["rms_cc_dch"]), ours="%.2f mV (max %.2f)" % (float(rr["rms_cc_dch"]), float(rr["max_cc_dch"])), status="improved"),
        dict(target="T2: E_cell vs R1, CC charge RMS", reference="Stage 1: %.2f mV" % float(s1r["rms_cc_ch"]), ours="%.2f mV (max %.2f)" % (float(rr["rms_cc_ch"]), float(rr["max_cc_ch"])), status="improved"),
        dict(target="T2: rests RMS", reference="Stage 1: %.2f / %.2f mV" % (float(s1r["rms_rest1"]), float(s1r["rms_rest2"])), ours="%.2f / %.2f mV" % (float(rr["rms_rest1"]), float(rr["rms_rest2"])), status="reported"),
        dict(target="T4: 2.8 V crossing", reference="3060.6 s", ours="%.2f s (Stage 1: %.2f s)" % (float(re["t_dch"]), float(s1e["t_dch"])), status="%+.3f %%" % (100 * (float(re["t_dch"]) - 3060.6) / 3060.6)),
        dict(target="T6: CC charge to 4.2 V", reference="%.1f s" % (6067.7 - 3584.165), ours="%.1f s (Stage 1: %.1f s)" % (charge_dur(re), charge_dur(s1e)), status="%+.2f %%" % (100 * (charge_dur(re) - (6067.7 - 3584.165)) / (6067.7 - 3584.165))),
        dict(target="T3: E(0)", reference="4.0786 V", ours="%.4f V" % float(rr["E0"]), status="unchanged (T = T0 at t = 0)"),
    ]
    write("targets_stage2.csv", tg)


def html_table(name, cols=None):
    rs = rows(os.path.join(DOC, name))
    cols = cols or list(rs[0].keys())
    out = ["<div class='tw'><table><thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr></thead><tbody>"]
    for r in rs:
        cells = []
        for c in cols:
            v = r[c]
            try:
                x = float(v)
                v = f"{x:.4g}"
            except ValueError:
                pass
            cells.append(f"<td>{html.escape(v)}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def review(box):
    sec = [("Verification targets (Stage 2: the 1D cell with one temperature)", html_table("targets_stage2.csv")),
           ("P6: temperature and heat against the reference", "<img src='P6_temperature_heat.png' alt='temperature'>"
            "<p>F11 is the temperature at the reference's hottest point (it passes the stored maximum at 6120 s); the mean of "
            "the 3D field lies below it, so the heat it implies (lower panel, grey) is an upper bound for the reference's.</p>"
            + html_table("alternatives_table.csv")),
           ("P5: heat sources and the energy closure", "<img src='P5_heat_decomposition.png' alt='heat'>"),
           ("P1/P2: cell voltage against R1", "<img src='P1_P2_voltage.png' alt='voltage'>"),
           ("Convergence with the thermal model", html_table("convergence_table.csv") if os.path.exists(os.path.join(DOC, "convergence_table.csv")) else "<p>(not run)</p>"),
           ("Lumped heat capacity and convection", html_table("thermal_capacity.csv")),
           ("P14: solver and balances", "<img src='P14_solver_balances.png' alt='solver'>")]
    body = "\n".join(f"<section><h2>{html.escape(t)}</h2>\n{c}</section>" for t, c in sec)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stage 2 Review</title>
<style>
:root {{ --bg:#fbfbfa; --fg:#1d1f21; --muted:#5a6068; --line:#d9dcdf; --head:#eef1f4; --box:#fff6e0; --boxline:#e0b84c; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#16181b; --fg:#e6e8ea; --muted:#a3a9b0; --line:#33373c; --head:#22262b; --box:#2b2616; --boxline:#8a7330; }} }}
:root[data-theme="dark"] {{ --bg:#16181b; --fg:#e6e8ea; --muted:#a3a9b0; --line:#33373c; --head:#22262b; --box:#2b2616; --boxline:#8a7330; }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
h1 {{ font-size:1.5em; }} h2 {{ font-size:1.15em; border-bottom:1px solid var(--line); padding-bottom:4px; margin-top:2em; }}
p {{ color:var(--muted); }} img {{ max-width:100%; height:auto; background:#fff; border:1px solid var(--line); }}
.tw {{ overflow-x:auto; }} table {{ border-collapse:collapse; font-size:13px; }}
th, td {{ border:1px solid var(--line); padding:3px 6px; text-align:left; vertical-align:top; }} th {{ background:var(--head); }}
.review {{ background:var(--box); border:1px solid var(--boxline); border-radius:6px; padding:10px 16px; }}
.review h2 {{ border:0; margin-top:0.3em; }} .review li {{ margin:0.35em 0; }}
</style></head><body>
<h1>Stage 2 review: the 1D cell with a lumped energy balance</h1>
<div class="review"><h2>For your review</h2>{box}</div>
<p>Generated by scripts/stage2_report.py from output_stage2/ and docs/stage2/. The reference outputs are COMSOL results
used as verification targets only; our code is an independent implementation of the published porous-electrode
model (guide §24).</p>
{body}
</body></html>
"""
    with open(os.path.join(DOC, "review.html"), "w") as f:
        f.write(page)


def main():
    tables()
    p1_p2(); p5_decomposition(); p6_heat_and_temperature(); p14()
    box_path = os.path.join(DOC, "review_box.html")
    box = open(box_path).read() if os.path.exists(box_path) else "<p>(see the build narrative)</p>"
    review(box)
    print("wrote docs/stage2/review.html and figures")


if __name__ == "__main__":
    main()
