"""Stage-4 review page and gate table (guide §14.6 STOP gate, §15.7), regenerated from the run's returned files:
docs/stage4/review.html, docs/stage4/gates.md. Run after plots/stage4_plots.py.

    python3 plots/stage4_review.py <run dir> [notes.json]

notes.json (optional): a note per gate, "summary", "extra_items" (rows not evaluated by the run, e.g. G4.1 from the tests),
"accepted" and "deferred". The validation table (P13) is computed here from the run's exports and data/flameA/: our M0×2
values (M0 if M0×2 is absent) at the data's own points; the measurement uncertainty is not in our inputs (the data's rms is
the turbulent fluctuation, shown for scale only).
"""
import html
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_review import rows, table, g  # noqa: E402
from stage0_plots import read  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOC = os.path.join(ROOT, "docs", "stage4")
DATA = os.path.join(ROOT, "data", "flameA")
GATE_TITLES = {
    "G4.1": "identity (c) and switch-off regressions", "G4.2": "convergence, balances (mass, elements, total enthalpy)",
    "G4.3/B1": "burning branch: attached", "G4.3/B2": "burning branch: fuel burnt", "G4.3/B4": "plausibility: T_max, L_f",
    "G4.3/B5": "independence of the path (θ_h homotopy)", "G4.3/B6": "the reference's path from air (diagnostic)",
    "G4.4/B3": "heat release: the Q_f identity, Q_f/(ṁ LHV), Q_T", "G4.5": "smoothing ≤ 0.25 %; mesh (two levels, reported)",
    "G4.6": "positivity and range; outlet backflow", "G4.7": "verification against the burning re-solves (§19.5 budget)",
    "G4.8": "ablation table", "drift": "worst rows at the end of the march", "lip": "lip window (ours; the reference by bubble height)",
    "§11.10-5": "sparse AD against central differences"}
ORDER = ["G4.1", "G4.2", "G4.3/B1", "G4.3/B2", "G4.3/B4", "G4.3/B5", "G4.3/B6", "G4.4/B3", "G4.5", "G4.6", "G4.7", "G4.8", "drift",
         "lip", "§11.10-5"]
FIGS = [("P1_convergence", "P1. The march: merit (F3-3's mass-flux scale), CFL (rejected steps ×), Newton iterations, worst relative residual."),
        ("P4_fields", "P4. Field maps of the full model: T, ρ, Y_CO2, Y_H2O, Y_O2, Z and the EDM rate."),
        ("P5_centreline", "P5. Centreline T, u, Z and mass fractions: ours (M0, M0×2), the reference's burning re-solves (dashed: our geometry, "
         "stalled at ≈ 2×10⁻³; dash-dot and dotted: the original geometry, converged) and the flame A data (open markers; Favre means, LDV Reynolds means)."),
        ("P6_radial", "P6. Radial T, u, Y_CO2 and Z at 20 and 50 D (the 50 D curves carry the far field's 5 % two-mesh band), with the references and the data."),
        ("P7_lip", "P7. The lip window: axial velocity with u = 0, T, Y_CO2 and the rate; the reference compared by its bubble height only (F3-6)."),
        ("P8_balances", "P8. Balances at every converged state: mass, the four elements, total enthalpy, outlet backflow."),
        ("P9_mesh", "P9. Key outputs on M0 and M0×2 with the two-level Richardson extrapolation."),
        ("P10_smoothing", "P10. Smoothing and property-budget runs on M0: change of the key outputs."),
        ("P11_flame", "P11. R′(z), the flame base and L_f; T against Z in every cell with T_ad(Z_st).")]


def interp(x, xp, fp):
    o = np.argsort(xp)
    return np.interp(x, np.asarray(xp)[o], np.asarray(fp)[o], left=np.nan, right=np.nan)


def validation(ex):
    """P13: ours at the flame A points (centreline Favre T, Z, Y; radial T and Z at 20–60 D; LDV u on the axis)."""
    m = "M0x2" if os.path.isfile(os.path.join(ex, "axis_M0x2_default.csv")) else "M0"
    if not os.path.isfile(os.path.join(ex, f"axis_{m}_default.csv")):
        return m, []
    a = read(os.path.join(ex, f"axis_{m}_default.csv"))
    out = []
    fc = read(os.path.join(DATA, "favre_centerline.csv"))
    for q, dq in (("T", "T(K)"), ("Z", "Z_bilger"), ("Y_CO", "YCO"), ("Y_CO2", "YCO2"), ("Y_H2O", "YH2O"), ("Y_O2", "YO2"), ("Y_H2", "YH2")):
        yo = interp(fc["z_over_D"], a["z_over_D"], a[q]); d = yo - fc[dq]; k = int(np.nanargmax(np.abs(d)))
        rms = fc.get(dq.replace("(K)", "") + "rms") if dq != "T(K)" else fc.get("Trms")
        out.append(["W1/W2 centreline (Favre)", q, f"{len(d)} (20–75 D)", g(np.nanmean(np.abs(d)), 3), g(d[k], 3), g(fc["z_over_D"][k], 3),
                    g(rms[k], 3) if rms is not None else ""])
    for n in (20, 30, 40, 50, 60):
        f = os.path.join(DATA, f"favre_radial_d{n}.csv"); fo = os.path.join(ex, f"radial_{n}D_{m}_default.csv")
        if not (os.path.isfile(f) and os.path.isfile(fo)):
            continue
        fr = read(f); r = read(fo)
        for q, dq in (("T", "T(K)"), ("Z", "Z_bilger")):
            yo = interp(np.abs(fr["r_over_D"]), r["r_over_D"], r[q]); d = yo - fr[dq]; k = int(np.nanargmax(np.abs(d)))
            rms = fr.get("Trms") if q == "T" else fr.get("Z_bilger_rms")
            out.append([f"W3 radial {n} D (Favre, |r|)" + (" (± 5 % two-mesh band)" if n == 50 else ""), q, str(len(d)),
                        g(np.nanmean(np.abs(d)), 3), g(d[k], 3), g(fr["r_over_D"][k], 3), g(rms[k], 3) if rms is not None else ""])
    la = read(os.path.join(DATA, "ldv_axial.csv"))
    sel = np.abs(la["r_over_D"]) < 0.1
    yo = interp(la["z_over_D"][sel], a["z_over_D"], a["u"]); d = yo - la["uz"][sel]; k = int(np.nanargmax(np.abs(d)))
    out.append(["W4 centreline LDV (Reynolds)", "u", str(int(sel.sum())), g(np.nanmean(np.abs(d)), 3), g(d[k], 3), g(la["z_over_D"][sel][k], 3),
                g(la["rmsuz"][sel][k], 3)])
    # W5: the flame length from the data's centreline Z (Z_st = 0.295, humid laboratory air) and ours with both Z_st values
    zc = fc["z_over_D"]; Zc = fc["Z_bilger"]
    def cross(z, Z, zst):
        for i in range(len(z) - 1):
            if z[i] > 0 and Z[i] >= zst > Z[i + 1]:
                return z[i] + (zst - Z[i]) * (z[i + 1] - z[i]) / (Z[i + 1] - Z[i])
        return float("nan")
    out.append(["W5 flame length (centreline Z = Z_st)", "L_f/D", "", "", f"data {cross(zc, Zc, 0.295):.2f} D (Z_st 0.295); ours {cross(a['z_over_D'], a['Z'], 0.295):.2f} D "
                f"at 0.295, {cross(a['z_over_D'], a['Z'], 0.27476):.2f} D at the model's Z_st 0.27476", "", ""])
    return m, out


def main(run, notes_path=None):
    os.makedirs(DOC, exist_ok=True)
    notes = json.load(open(notes_path)) if notes_path and os.path.isfile(notes_path) else {}
    runname = os.path.basename(os.path.normpath(run))
    ex = os.path.join(run, "exports")
    man = open(os.path.join(run, "MANIFEST.toml")).read()
    commit = re.search(r'git_commit = "([^"]+)"', man).group(1)
    created = re.search(r'created = "([^"]+)"', man).group(1)
    summ = dict(rows(os.path.join(run, "summary.csv"))[1])
    gh, gb = rows(os.path.join(run, "gates_stage4.csv"))
    gb = gb + notes.get("extra_items", [])
    verdict = {}
    for r in gb:
        gate, res = r[0], r[4]
        if res.startswith("FAIL"):
            verdict[gate] = "FAIL"
        elif res == "pass" and verdict.get(gate) != "FAIL":
            verdict[gate] = "pass"
        elif res.startswith("not available") and gate not in verdict:
            verdict[gate] = "not available"
        elif res.startswith("deferred") and gate not in verdict:
            verdict[gate] = "deferred"
        verdict.setdefault(gate, "reported")
    acc = notes.get("accepted", {})
    gsum = [[k, GATE_TITLES.get(k, ""), verdict[k] + (" (accepted as diagnosed)" if k in acc and verdict[k] == "FAIL" else ""),
             notes.get(k, "") + ((" " + acc[k]) if k in acc else "")] for k in ORDER if k in verdict]
    vm, vtab = validation(ex)
    with open(os.path.join(DOC, "gates.md"), "w") as f:
        f.write(f"# Stage 4 gate table\n\nRun `{runname}` (commit `{commit[:7]}`, [workstation], {created}). Generated by "
                f"`plots/stage4_review.py`.\n\n| Gate | Check | Result | Note |\n|---|---|---|---|\n")
        for r in gsum:
            f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |\n")
        f.write("\n## Every item\n\n| Gate | Item | Value | Criterion | Result |\n|---|---|---|---|---|\n")
        for r in gb:
            f.write("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |\n")
        if notes.get("deferred"):
            f.write("\n## Deferred\n\n" + "\n".join(f"- {d}" for d in notes["deferred"]) + "\n")
    ch, cb = rows(os.path.join(ex, "cases.csv"))
    idx = {h: i for i, h in enumerate(ch)}
    D = 4.58e-3
    def cv(r, k, n=5, sc=1.0):
        return g(float(r[idx[k]]) * sc, n) if idx.get(k) is not None and idx[k] < len(r) and r[idx[k]] not in ("", "NaN") else ""
    ctab = [[r[idx["mesh"]], r[idx["case"]], r[idx["status"]]] + [cv(r, k, 4) for k in ("pseudo_steps", "rejected", "newton_its", "wall_s")] +
            [cv(r, "T_max", 5), cv(r, "z_Tmax", 4, 1 / D), cv(r, "Tc_20D", 4), cv(r, "Tc_40D", 4), cv(r, "Tc_60D", 4), cv(r, "z_Tc_peak", 4, 1 / D),
             cv(r, "L_f", 4, 1 / D), cv(r, "z_b", 3, 1 / D), cv(r, "Q_f", 5), cv(r, "Q_T", 5), cv(r, "u_axis_20D", 4), cv(r, "h_rec", 4, 1e3),
             cv(r, "u_min_lip", 4), cv(r, "energy_rel", 2)] for r in cb]
    nfail = sum(1 for r in gb if r[4].startswith("FAIL"))
    css = open(os.path.join(ROOT, "plots", "stage0_review.py")).read().split('css = """')[1].split('"""')[0]
    def colorize(t):
        t = t.replace("<td>pass</td>", '<td class="pass">pass</td>').replace("<td>FAIL</td>", '<td class="fail">FAIL</td>')
        return re.sub(r"<td>(FAIL[^<]*)</td>", r'<td class="fail">\1</td>', t)
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Stage 4 Review</title><style>{css}</style></head><body>",
             "<h1>Stage 4 review: heat release and variable density (the full model)</h1>",
             f"<p class='meta'>guide-v1.0 §14.6. Run <code>{runname}</code>, commit <code>{commit[:7]}</code>, [workstation], "
             f"{summ['julia_threads']} threads, {float(summ['wall_time_s']) / 60:.1f} min for {summ['cases']} cases. Generated by "
             f"<code>plots/stage4_review.py</code> from the run's exports.</p>",
             f"<div class='card'>{notes.get('summary', '')} ({len(gb)} gate items, {nfail} failed.)</div>",
             "<h2>Gates</h2>", colorize(table(["Gate", "Check", "Result", "Note"], gsum)),
             "<details><summary>Every gate item</summary>", colorize(table(gh, gb)), "</details>"]
    if notes.get("deferred"):
        parts += ["<h2>Deferred</h2><ul>" + "".join(f"<li>{html.escape(d)}</li>" for d in notes["deferred"]) + "</ul>"]
    parts.append("<h2>Figures</h2>")
    for name, cap in FIGS:
        if os.path.isfile(os.path.join(DOC, "figures", name + ".png")):
            parts.append(f"<figure><img src='figures/{name}.png' alt='{name}'><figcaption>{html.escape(cap)} "
                         f"(<a href='figures/{name}.svg'>SVG</a>)</figcaption></figure>")
    vp = os.path.join(ex, "verification.csv")
    if os.path.isfile(vp):
        vh, vr = rows(vp)
        vt = [[r[0], r[1], r[2], r[4], g(r[5], 4), g(r[6], 4), g(r[7], 3), r[8], r[10]] for r in vr]
        parts += ["<h2>Verification table (P12)</h2><p>Pointwise on the reference's nodes: |y_ours − y_ref| against E_ours + E_refdisc + E_refiter + "
                  "E_props + E_smooth (+ E_geom for the original geometry). Against <code>simplified_unconverged</code>: an approximate reference, "
                  "stalled at a turbulence error estimate of 2×10⁻³ (E_refiter = 2×10⁻³ |y_ref|); against <code>refine2</code> (converged, original "
                  "geometry): E_refiter = 10⁻³ |y_ref| and E_geom = |simplified_unconverged − original|. The 50 D lines include the far field's "
                  "5 % two-mesh band through E_ours.</p>",
                  colorize(table(["reference", "line", "quantity", "points", "max |Δ|", "max budget", "worst |Δ|/budget", "over", "result"], vt))]
    if vtab:
        parts += [f"<h2>Validation table (P13): ours ({vm}) at the flame A points</h2><p>Differences ours − data (Favre means for T, Z, Y; "
                  "Reynolds means for the LDV velocity). The measurement uncertainty is not in our inputs; the last column is the data's rms "
                  "(the turbulent fluctuation), for scale only. Nothing is fitted.</p>",
                  table(["data", "quantity", "points", "mean |Δ|", "largest Δ", "where (z/D or r/D)", "data rms there"], vtab)]
    ap = os.path.join(ex, "ablation.csv")
    if os.path.isfile(ap):
        ah, ar = rows(ap)
        at = [[r[0], g(r[1], 5), g(float(r[3]) / D, 4), g(float(r[4]) / D, 4), g(r[5], 5), g(r[6], 4), g(r[7], 4), g(r[8], 4)] +
              [g(100 * float(x), 3) for x in r[9:]] for r in ar]
        parts += ["<h2>Ablation table (P14, G4.8): one switch at a time on M0</h2>",
                  table(["case", "T_max (K)", "z_Tmax/D", "L_f/D", "Q_f (W)", "T_c 20D", "T_c 40D", "T_c 60D", "ΔT_max %", "Δz_Tmax %",
                         "ΔL_f %", "ΔQ_f %", "ΔT_c 20D %", "ΔT_c 40D %", "ΔT_c 60D %"], at)]
    parts += ["<h2>Cases</h2>",
              table(["mesh", "case", "status", "pseudo-steps", "rejected", "Newton it", "wall (s)", "T_max (K)", "z_Tmax/D", "T_c 20D",
                     "T_c 40D", "T_c 60D", "z_Tc,peak/D", "L_f/D", "z_b/D", "Q_f (W)", "Q_T (W)", "u_c 20D", "h_rec (mm)", "u_min,lip",
                     "energy bal."], ctab)]
    parts.append("</body></html>")
    with open(os.path.join(DOC, "review.html"), "w") as f:
        f.write("\n".join(parts))
    print(f"review page: {os.path.join(DOC, 'review.html')} ({len(gb)} items, {nfail} FAIL)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
