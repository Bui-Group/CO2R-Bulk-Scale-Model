"""Stage-5 review page and gate table (guide §14.7 STOP gate, shortened at the Stage-4 gate): docs/stage5/review.html and
docs/stage5/gates.md, from the tables of plots/stage5_tables.py and the figures of plots/stage5_plots.py (run those first).

    python3 plots/stage5_review.py <Stage-4 run of record dir> [notes.json]

notes.json maps a gate to its note, plus "summary" (the result card, HTML), "correction" (HTML), "findings" (a list of HTML
items) and "deferred" (a list).
"""
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_review import rows, table, g  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOC = os.path.join(ROOT, "docs", "stage5")
TITLES = {"G5.1": "mesh: the two-level estimate of every key output (Tuesday form)", "G5.2": "verification: every target with its cause",
          "G5.3": "validation: every comparison with the data uncertainty and the Favre/Reynolds note",
          "G5.4": "every switch run cached with its manifest"}
FIGS = [("V1_centreline", "V1. Centreline T, Z, u and the six mass fractions against flame A (Favre; the velocity: LDV Reynolds means). "
         "Ours on M0×2 (solid), the band between M0 and M0×2 shaded; the reference's three states beside ours; the data with the "
         "systematic uncertainty of SANDchnDoc11 Table 3 (none stated for Y_O2, Z, the LDV means)."),
        ("V2_radial_TZ", "V2. Radial T and Z at 20–60 D: ours and the references mirrored to negative r, the data at their signed r."),
        ("V3a_radial_CO_H2_CO2", "V3a. Radial Y_CO, Y_H2, Y_CO2 at 20–60 D (as V2)."),
        ("V3b_radial_H2O_O2_N2", "V3b. Radial Y_H2O, Y_O2, Y_N2 at 20–60 D (as V2)."),
        ("V4_ldv", "V4. Axial velocity against the LDV (Reynolds means; ours Favre): the exit (bilinear from the cell-centred field at "
         "z_exp = 0), 10–60 D, and the axial traverse (up to 0.22 D off the axis, compared at each point's own position)."),
        ("V5_flame_length", "V5. The centreline T peak, its position, and where the centreline Z falls to 0.295 (the data's Z_st): every "
         "source, with F_BETA = :off on M0 as a test of hypothesis (2).")]
S4FIGS = [("P5_centreline", "Stage 4, P5: centreline against the reference's burning re-solves (verification)."),
          ("P6_radial", "Stage 4, P6: radial profiles at 20 and 50 D against the re-solves."),
          ("P9_mesh", "Stage 4, P9: the two-level estimate (p = 1 for the budget, p = 2 reported)."),
          ("P4_fields", "Stage 4, P4: the fields of the full model on M0×2 (lab ramp)."),
          ("P7_lip", "Stage 4, P7: the lip window (F4-5's hot spot; the bubble height compared).")]


def main(run, notes_path=None):
    notes = json.load(open(notes_path)) if notes_path else {}
    man = open(os.path.join(run, "MANIFEST.toml")).read()
    commit = re.search(r'git_commit = "([^"]+)"', man).group(1)
    runname = os.path.basename(os.path.normpath(run))
    gh, gb = rows(os.path.join(DOC, "gates_stage5.csv"))
    verdict = {}
    for r in gb:
        v = r[4]
        if v.startswith("FAIL"):
            verdict[r[0]] = "FAIL"
        elif v == "pass" and verdict.get(r[0]) != "FAIL":
            verdict[r[0]] = "pass"
        else:
            verdict.setdefault(r[0], v)
    gsum = [[k, TITLES[k], verdict[k], notes.get(k, "")] for k in ("G5.1", "G5.2", "G5.3", "G5.4")]
    mh, mb = rows(os.path.join(DOC, "mesh.csv"))
    ah, ab = rows(os.path.join(DOC, "agreement.csv"))
    vh, vb = rows(os.path.join(DOC, "validation.csv"))
    ph, pb = rows(os.path.join(DOC, "peaks.csv"))
    hh, hb = rows(os.path.join(DOC, "hypothesis.csv"))
    th, tb = rows(os.path.join(DOC, "time.csv"))
    sh, sb = rows(os.path.join(DOC, "data_asymmetry.csv"))
    ix = {h: i for i, h in enumerate(vh)}
    # the validation summary: one row per profile and quantity (axis, or both sides), ours beside the reference's states
    summ = {}
    for r in vb:
        if r[ix["side"]] not in ("axis", "both"):
            continue
        k = (r[ix["profile"]], r[ix["quantity"]])
        summ.setdefault(k, {})[r[ix["source"]]] = r
    vsum = []
    for (prof, q), d in summ.items():
        o = d.get("ours M0×2")
        if o is None:
            continue
        unc = o[ix["data_unc_rel"]]
        vsum.append([prof, q, o[ix["points"]], o[ix["rms_over_data_range"]], d.get("ours M0", o)[ix["rms_over_data_range"]],
                     *(d[s][ix["rms_over_data_range"]] if s in d else "" for s in ("simplified_unconverged", "original", "refine2")),
                     o[ix["max_abs_diff"]], f"{o[ix['at']]} ({o[ix['at_unit']]})", o[ix["M0_band_max"]],
                     (f"± {float(unc) * 100:g} %" if unc else o[ix["uncertainty_status"]]),
                     (f"{o[ix['points_within_unc']]} / {o[ix['points_within_unc_plus_M0_band']]}" if unc else "—"),
                     "Reynolds (LDV) vs Favre" if "LDV" in prof else "Favre vs Favre"])
    nfail = sum(1 for r in gb if r[4].startswith("FAIL"))
    with open(os.path.join(DOC, "gates.md"), "w") as f:
        f.write(f"# Stage 5 gate table (shortened)\n\nFrom the Stage-4 run of record `{runname}` (commit `{commit[:7]}`, [workstation]) "
                f"and the flame A data; generated by `plots/stage5_tables.py` and `plots/stage5_review.py`.\n\n"
                "| Gate | Check | Result | Note |\n|---|---|---|---|\n")
        for r in gsum:
            f.write("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |\n")
        f.write("\n## Every item\n\n| Gate | Item | Value | Criterion | Result |\n|---|---|---|---|---|\n")
        for r in gb:
            f.write("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |\n")
        if notes.get("deferred"):
            f.write("\n## Deferred after Tuesday\n\n" + "\n".join(f"- {d}" for d in notes["deferred"]) + "\n")
    css = open(os.path.join(ROOT, "plots", "stage0_review.py")).read().split('css = """')[1].split('"""')[0]
    def colorize(t):
        t = t.replace("<td>pass</td>", '<td class="pass">pass</td>').replace("<td>FAIL</td>", '<td class="fail">FAIL</td>')
        return re.sub(r"<td>(FAIL[^<]*)</td>", r'<td class="fail">\1</td>', t)
    agcols = ["reference", "line", "quantity", "points", "max_abs_diff", "worst_ratio", "points_over", "worst_at_(z|r)/D", "E_ours",
              "E_refdisc", "E_refiter", "E_props", "E_smooth", "E_geom", "budget", "result", "cause"]
    aix = {h: i for i, h in enumerate(ah)}
    agtab = [[r[aix[c]] for c in agcols] for r in ab]
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Stage 5 Review</title><style>{css}</style></head><body>",
             "<h1>Stage 5 review: validation and the paper's tables (shortened)</h1>",
             f"<p class='meta'>guide-v1.0 §14.7, shortened at the Stage-4 gate (validation and the tables from the caches; no new solve). "
             f"Model values from the exports of the Stage-4 run of record <code>{runname}</code> (commit <code>{commit[:7]}</code>, "
             f"[workstation]); data from <code>data/flameA/</code> with the uncertainties of <code>data/validation/flameA_uncertainty.csv</code> "
             f"(SANDchnDoc11 Table 3, p. 4). Generated by <code>plots/stage5_tables.py</code>, <code>stage5_plots.py</code>, "
             f"<code>stage5_review.py</code>.</p>"]
    if notes.get("correction"):
        parts.append(f"<div class='card'><b>Correction of the Stage-4 gate report.</b> {notes['correction']}</div>")
    parts += [f"<div class='card'>{notes.get('summary', '')} ({len(gb)} gate items, {nfail} failed.)</div>",
              "<h2>Gates</h2>", colorize(table(["Gate", "Check", "Result", "Note"], gsum)),
              "<details><summary>Every gate item</summary>", colorize(table(gh, gb)), "</details>"]
    if notes.get("findings"):
        parts.append("<h2>What the comparisons show</h2><ul>" + "".join(f"<li>{x}</li>" for x in notes["findings"]) + "</ul>")
    parts += ["<h2>Validation against flame A (G5.3)</h2>",
              "<p>RMS(model − data) over the data's points, divided by the data's range on that profile (§19.3); the axis or both "
              "sides of a radial profile (each side separately in <code>docs/stage5/validation.csv</code>). For CO and H₂ beyond 40 D the "
              "data's range is a few 10⁻³, so the ratio is large where the model's flame still holds fuel. The last two columns: "
              "points within the data's systematic uncertainty, then within it widened by the M0 band.</p>",
              table(["profile", "quantity", "points", "ours M0×2", "ours M0", "COMSOL stalled", "COMSOL original", "COMSOL refine2",
                     "max |Δ| (ours)", "at", "M0 band max", "data uncertainty", "within unc. / + band", "averages"], vsum),
              "<h3>Peaks and flame length</h3>", table(ph, pb),
              "<h3>Hypotheses for the downstream shift (task 4; §19.2): tests, not findings</h3>", table(hh, hb),
              "<details><summary>The data's left–right asymmetry (part of its uncertainty, §19.3)</summary>", table(sh, sb), "</details>",
              "<h2>Verification against the reference (G5.2): the agreement table</h2>",
              "<p>G4.7 re-evaluated from the exports with the budget of §19.5, term by term at each line's worst point; the reproduction "
              "reproduces the run's <code>verification.csv</code> to round-off. Against <code>simplified_unconverged</code> the gate "
              "(stalled at ≈ 2×10⁻³: E_refiter = 2×10⁻³ |y_ref|); against <code>refine2</code> reported (converged, the original "
              "geometry; E_refiter = 10⁻³ |y_ref|, E_geom = |simplified − original| added).</p>",
              colorize(table(agcols, agtab)),
              "<h2>Mesh (G5.1): the two-level estimate, M0 → M0×2</h2>",
              "<p>E_ours = |y(M0×2) − y(M0)|/(r^p − 1), r = 1.90, p = 1 (the budget's form); y∞ for p = 1 and p = 2. The temperature "
              "metric of the paper's tables is the centreline T peak and its position; T_max is F4-5's localized hot spot and is not "
              "mesh-converged.</p>", table(mh, mb),
              "<h2>Time to solution</h2>",
              "<p>[workstation] (Xeon w7-3565X, 32 cores). Productive: the chain of runs to each converged state, with original solve times; "
              "exploratory: failed, stopped and diagnostic runs, totalled apart. COMSOL's timings used 16 threads with three runs sharing "
              "the machine.</p>", table(th, tb)]
    if notes.get("deferred"):
        parts += ["<h2>Deferred after Tuesday</h2><ul>" + "".join(f"<li>{html.escape(d)}</li>" for d in notes["deferred"]) + "</ul>"]
    parts.append("<h2>Figures</h2>")
    for name, cap in FIGS:
        if os.path.isfile(os.path.join(DOC, "figures", name + ".png")):
            parts.append(f"<figure><img src='figures/{name}.png' alt='{name}'><figcaption>{html.escape(cap)} "
                         f"(<a href='figures/{name}.svg'>SVG</a>)</figcaption></figure>")
    for name, cap in S4FIGS:
        parts.append(f"<figure><img src='../stage4/figures/{name}.png' alt='{name}'><figcaption>{html.escape(cap)} "
                     f"(<a href='../stage4/figures/{name}.svg'>SVG</a>)</figcaption></figure>")
    parts.append("</body></html>")
    with open(os.path.join(DOC, "review.html"), "w") as f:
        f.write("\n".join(parts))
    print(f"review page: {os.path.join(DOC, 'review.html')} ({len(gb)} items, {nfail} FAIL)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
