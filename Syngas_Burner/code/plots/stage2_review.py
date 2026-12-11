"""Stage-2 review page and gate table (guide §14.4 STOP gate, §15.7), regenerated from the run's returned files:
docs/stage2/review.html, docs/stage2/gates.md. Run after plots/stage2_plots.py.

    python3 plots/stage2_review.py <run dir> [notes.json]

notes.json (optional) maps a gate name to the note shown in the summary table, plus "summary" for the result card.
"""
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage0_review import rows, table, g  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DOC = os.path.join(ROOT, "docs", "stage2")
GATE_TITLES = {
    "G2.1": "exact identities (a), (b), (d) of §9.8 on M0", "G2.2": "manufactured solutions (2D)",
    "G2.3": "colored sparse AD equals dense AD (T12x16, three states)", "G2.4": "convergence (REL_RES_TOL) and balances at every state",
    "G2.5": "the pipe reproduces Stage 1 at z = L_p/2", "G2.6": "mesh: two-level Richardson estimate (reported)",
    "G2.7": "smoothing and wall gates: ≤ 0.25 % change of the key outputs", "G2.8": "outlet backflow ≤ 10⁻⁶ of the outflow",
    "G2.9": "positivity; Jacobian columns; ln Y above ell_stop", "G2.10": "verification against the cold re-solves (§19.5 budget)",
    "G2.11": "round-jet benchmarks (reported)", "G2.12": "lip recirculation in ours and in the reference",
    "§11.10-5": "sparse AD against central differences", "O-27": "wall-function regime per wall (reported)",
    "SHEAR_FACE_MEAN": "harmonic face mean sensitivity (Stage-1 gate item 1; reported)", "linear": "Jacobian and UMFPACK timing (reported)"}
ORDER = ["G2.1", "G2.2", "G2.3", "G2.4", "G2.5", "G2.6", "G2.7", "G2.8", "G2.9", "G2.10", "G2.11", "G2.12", "§11.10-5", "O-27",
         "SHEAR_FACE_MEAN", "linear"]
FIGS = [("P1_convergence", "P1. The march: merit, CFL (rejected steps ×), Newton iterations per pseudo-step, worst relative residual."),
        ("P2_mesh", "P2. Meshes M0 and M0×2 with the lip windows (the Stage-0 figure; the meshes are unchanged)."),
        ("P4_fields", "P4. Field maps of the cold jet (r ≤ 8 D): u, v, p, k, ω, μ_T/μ, Z."),
        ("P5_centreline", "P5. Centreline u, k and Z against the reference's cold re-solves (the near field z_exp < 20 D, grey, is "
         "not gated: the COMSOL cold states stalled there and differ from each other by up to 4.4 m/s)."),
        ("P6_radial", "P6. Radial u, k and Z at 20 D and 50 D against the reference's cold re-solves."),
        ("P7_lip", "P7. The lip window: axial velocity with the u = 0 contour (red), ours on M0 and M0×2 and the stalled reference "
         "(simplified_cold_refine2_unconverged, field nodes); the G2.12 values."),
        ("P8_balances", "P8. Balances at every converged state: mass, the four elements, axial momentum, outlet backflow."),
        ("P9_mesh", "P9. Key outputs on M0 and M0×2 with the two-level Richardson extrapolation (p = 1 used for E_ours, p = 2 shown)."),
        ("P10_smoothing", "P10. The smoothing and wall gates: change of each key output for ε_up, ε_lim, ε_χ, Γ_pen and the "
         "diff_scale budget run."),
        ("P15_selfsimilarity", "P15. Jet self-similarity: U_b/(u_c − U_cf), 1/Z_c and the half-width against z_exp.")]


def main(run, notes_path=None):
    os.makedirs(DOC, exist_ok=True)
    notes = json.load(open(notes_path)) if notes_path else {}
    runname = os.path.basename(os.path.normpath(run))
    ex = os.path.join(run, "exports")
    man = open(os.path.join(run, "MANIFEST.toml")).read()
    commit = re.search(r'git_commit = "([^"]+)"', man).group(1)
    created = re.search(r'created = "([^"]+)"', man).group(1)
    summ = dict(rows(os.path.join(run, "summary.csv"))[1])
    gh, gb = rows(os.path.join(run, "gates_stage2.csv"))
    extra = notes.get("extra_items", [])                     # gates not evaluated by the run (G2.2, G2.3), stated here
    gb = gb + extra
    # F3-6 (corrected at the Stage-3 gate): the reference's nodal u_min,lip and L_rec are not flow values; the run records' lip
    # rows are shown with our values only (the bubble-height comparison is in the note)
    gb = [[r[0], r[1], r[2].split("; reference")[0] + "; reference: bubble height only (F3-6)", r[3], r[4]]
          if r[0] == "G2.12" and "; reference" in r[2] else r for r in gb]
    verdict = {}
    for r in gb:
        gate, res = r[0], r[4]
        if res.startswith("FAIL"):
            verdict[gate] = "FAIL"
        elif res == "pass" and verdict.get(gate) != "FAIL":
            verdict[gate] = "pass"
        elif res.startswith("not available") and gate not in verdict:
            verdict[gate] = "not available"
        verdict.setdefault(gate, "reported")
    acc = notes.get("accepted", {})                          # gates Researcher B accepted as diagnosed at the gate (verdict kept)
    gsum = [[k, GATE_TITLES.get(k, ""), verdict[k] + (" (accepted as diagnosed)" if k in acc and verdict[k] == "FAIL" else ""),
             notes.get(k, "") + ((" " + acc[k]) if k in acc else "")] for k in ORDER if k in verdict]
    with open(os.path.join(DOC, "gates.md"), "w") as f:
        f.write(f"# Stage 2 gate table\n\nRun `{runname}` (commit `{commit[:7]}`, [workstation], {created}). Generated by "
                f"`plots/stage2_review.py`.\n\n| Gate | Check | Result | Note |\n|---|---|---|---|\n")
        for r in gsum:
            f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |\n")
        f.write("\n## Every item\n\n| Gate | Item | Value | Criterion | Result |\n|---|---|---|---|---|\n")
        for r in gb:
            f.write("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |\n")
    ch, cb = rows(os.path.join(ex, "cases.csv"))
    idx = {h: i for i, h in enumerate(ch)}
    def cv(r, k, n=5):
        return g(r[idx[k]], n) if idx.get(k) is not None and idx[k] < len(r) and r[idx[k]] not in ("",) else ""
    ctab = [[r[idx["mesh"]], r[idx["case"]], r[idx["status"]]] + [cv(r, k, 4) for k in ("pseudo_steps", "rejected", "newton_its", "final_its")] +
            [cv(r, "wall_s", 4)] + [cv(r, k) for k in ("u_axis_20D", "u_axis_50D", "Z_axis_20D", "Z_axis_50D")] +
            [g(1e3 * float(r[idx["half_width_50D_m"]]), 4) if len(r) > idx["half_width_50D_m"] and r[idx["half_width_50D_m"]] else "",
             cv(r, "entrained_50D_kgs", 4),
             g(1e3 * float(r[idx["L_rec_m"]]), 4) if len(r) > idx["L_rec_m"] and r[idx["L_rec_m"]] not in ("", "NaN") else r[idx["L_rec_m"]] if len(r) > idx["L_rec_m"] else "",
             cv(r, "u_min_lip", 4)] for r in cb]
    ab = rows(os.path.join(ex, "ablation.csv")) if os.path.isfile(os.path.join(ex, "ablation.csv")) else (None, [])
    atab = [[r[0]] + [g(100 * float(x), 3) if x not in ("", "NaN") else x for x in r[9:]] for r in ab[1]] if ab[0] else []
    vr = rows(os.path.join(ex, "verification.csv")) if os.path.isfile(os.path.join(ex, "verification.csv")) else (None, [])
    vtab = [[r[0], r[1], r[2], r[4], g(r[5], 4), g(r[6], 4), g(r[7], 3), r[8], r[10]] for r in vr[1]] if vr[0] else []
    nfail = sum(1 for r in gb if r[4].startswith("FAIL"))
    css = open(os.path.join(ROOT, "plots", "stage0_review.py")).read().split('css = """')[1].split('"""')[0]
    def colorize(t):
        t = t.replace("<td>pass</td>", '<td class="pass">pass</td>').replace("<td>FAIL</td>", '<td class="fail">FAIL</td>')
        t = t.replace("<td>FAIL (accepted as diagnosed)</td>", '<td class="fail">FAIL (accepted as diagnosed)</td>')
        return re.sub(r"<td>(FAIL[^<]*)</td>", r'<td class="fail">\1</td>', t)
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Stage 2 Review</title><style>{css}</style></head><body>",
             "<h1>Stage 2 review: the cold jet (2D; flow, k-ω with wall functions, mixing; no reaction)</h1>",
             f"<p class='meta'>guide-v1.0 §14.4. Run <code>{runname}</code>, commit <code>{commit[:7]}</code>, [workstation], "
             f"{summ['julia_threads']} threads, {float(summ['wall_time_s']) / 60:.1f} min for {summ['cases']} cases. Generated by "
             f"<code>plots/stage2_review.py</code> from the run's exports.</p>",
             f"<div class='card'>{notes.get('summary', '')} ({len(gb)} gate items, {nfail} failed.)</div>",
             "<h2>Gates</h2>", colorize(table(["Gate", "Check", "Result", "Note"], gsum)),
             "<details><summary>Every gate item</summary>", colorize(table(gh, gb)), "</details>", "<h2>Figures</h2>"]
    for name, cap in FIGS:
        if os.path.isfile(os.path.join(DOC, "figures", name + ".png")):
            parts.append(f"<figure><img src='figures/{name}.png' alt='{name}'><figcaption>{html.escape(cap)} "
                         f"(<a href='figures/{name}.svg'>SVG</a>)</figcaption></figure>")
    parts += ["<h2>Cases</h2>",
              table(["mesh", "case", "status", "pseudo-steps", "rejected", "Newton it", "final it", "wall (s)", "u_c 20D", "u_c 50D",
                     "Z_c 20D", "Z_c 50D", "r_½ 50D (mm)", "ṁ_e 50D (kg/s)", "L_rec (mm)", "u_min,lip"], ctab)]
    if atab:
        parts += ["<h2>Ablation and smoothing table (P14): change of each key output against M0/default (%)</h2>",
                  table([ab[0][0]] + [h.replace("rel_", "") for h in ab[0][9:]], atab)]
    if vtab:
        parts += ["<h2>Verification table (P12)</h2><p>Pointwise on the reference's nodes, |y_ours − y_ref| against E_ours + E_refdisc + "
                  "E_refiter + E_props + E_smooth (+ E_geom for the original geometry). E_refiter = 7×10⁻³ |y_ref| against "
                  "<code>simplified_cold_refine2_unconverged</code> (approximate reference: stalled at a turbulence error estimate of "
                  "7×10⁻³), 6×10⁻³ against <code>simplified_cold_unconverged</code> (stalled, reported), 10⁻³ against <code>cold</code> "
                  "(converged, original geometry, reported). k and Z have no E_refdisc and are reported.</p>",
                  colorize(table(["reference", "line", "quantity", "points", "max |Δ|", "max budget", "worst |Δ|/budget", "over", "result"], vtab))]
    parts.append("</body></html>")
    with open(os.path.join(DOC, "review.html"), "w") as f:
        f.write("\n".join(parts))
    print(f"review page: {os.path.join(DOC, 'review.html')} ({len(gb)} items, {nfail} FAIL)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
