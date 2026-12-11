"""
Stage 3 gate: tables, plots and the review page from the run caches (output_stage3/<run>/).

    python3 scripts/stage3_report.py

* P1/P2: E_cell of the 2D cross-section (the reference's own top-layer mesh of roll 1) against R1, with the 1D cell and
  the reduced model (transport only through the thickness, the core left out);
* the in-plane bound for Stage 4: E_full - E_reduced over the cycle, and the local-current differences near the sheet
  ends and elsewhere;
* P7: maps of i_loc and the particle-average state of charge at the slide times (rainbow, smooth shading);
* per-coating i_loc ranges along positions 1 and 3 and across the curved part against the digitised F6-F9;
* the solver benchmark (docs/stage3/solver_benchmark.csv) with the fits time ~ N^a, memory ~ N^b, and the direct
  solvers on the swept 3D graph (docs/stage3/solver_benchmark_swept.csv).
"""
import csv
import html
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output_stage3")
DOC = os.path.join(ROOT, "docs", "stage3")
os.makedirs(DOC, exist_ok=True)
SW = [3079.165142, 3584.165142, 6143.434066, 7297.848511, 7802.848511]
SHADE = ["#e8f0fb", "#f4f4f4", "#fbeee8", "#fbf6e0", "#f4f4f4"]
X0, Y0 = 0.0875, 0.01325                       # work-plane origin (global, m)


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def num(rs, k):
    return np.array([float(r[k]) for r in rs])


def have(run, f="steps.csv"):
    return os.path.exists(os.path.join(OUT, run, f))


def shade(ax):
    t0 = 0.0
    for k, t1 in enumerate(SW):
        ax.axvspan(t0, t1, color=SHADE[k], zorder=0, lw=0)
        t0 = t1


def write(name, recs):
    if not recs:
        return
    with open(os.path.join(DOC, name), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in recs:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def fields(run):
    rs = rows(os.path.join(OUT, run, "fields.csv"))
    out = {}
    for r in rs:
        out.setdefault(float(r["t_s"]), []).append(r)
    return out


def p1_p2():
    R1 = rows(os.path.join(ROOT, "data", "comsol_reference", "comsol_cell_voltage_probe.csv"))
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.6]))
    for a in ax:
        shade(a)
    ax[0].plot(num(R1, "t_s"), num(R1, "E_cell_V"), "ko", ms=3, mfc="none", label="R1: decoded probe table")
    runs = [(os.path.join(ROOT, "output_stage1"), "s1_fv_prod_replay", "Stage 1: 1D cell", "0.5", "-"),
            (OUT, "s3_xsec_full_replay", "Stage 3: 2D cross-section (reference's mesh)", "C0", "-"),
            (OUT, "s3_xsec_reduced_replay", "Stage 3: reduced (through-thickness transport only)", "C3", "--")]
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
    ax[0].set_title("P1/P2: the 2D cross-section of roll 1 (isothermal) against R1 (replay mode)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(DOC, "P1_P2_voltage.png"), dpi=130); plt.close(fig)


def xsec_vs_1d():
    """E_2D − E_1D at the R1 times, per segment: what the cross-section adds to the 1D cell (both isothermal)."""
    out = []
    names = ["CC discharge", "rest 1", "CC charge", "CV charge", "rest 2"]
    for run, lab in (("s3_xsec_full_replay", "2D cross-section"), ("s3_xsec_reduced_replay", "reduced 2D")):
        if not have(run, "r1.csv"):
            continue
        a = rows(os.path.join(OUT, run, "r1.csv"))
        b = rows(os.path.join(ROOT, "output_stage1", "s1_fv_prod_replay", "r1.csv"))
        for s in range(1, 6):
            d = [1e3 * (float(x["E_V"]) - float(y["E_V"])) for x, y in zip(a, b) if int(x["segment"]) == s]
            if d and s != 4:
                out.append(dict(quantity=f"{lab} − 1D cell, {names[s - 1]}", mean=float(np.mean(d)),
                                rms=float(np.sqrt(np.mean(np.square(d)))), max_abs=float(np.max(np.abs(d))), unit="mV"))
    write("xsec_vs_1d.csv", out)
    return out


def inplane_bound():
    if not (have("s3_xsec_full_replay", "r1.csv") and have("s3_xsec_reduced_replay", "r1.csv")):
        return []
    a = rows(os.path.join(OUT, "s3_xsec_full_replay", "r1.csv"))
    b = rows(os.path.join(OUT, "s3_xsec_reduced_replay", "r1.csv"))
    out = []
    names = ["CC discharge", "rest 1", "CC charge", "CV charge", "rest 2"]
    for s in range(1, 6):
        d = [1e3 * (float(x["E_V"]) - float(y["E_V"])) for x, y in zip(a, b) if int(x["segment"]) == s]
        if d:
            out.append(dict(quantity=f"E_full − E_reduced, {names[s - 1]}", rms=float(np.sqrt(np.mean(np.square(d)))),
                            max_abs=float(np.max(np.abs(d))), unit="mV"))
    fa, fb = fields("s3_xsec_full_replay"), fields("s3_xsec_reduced_replay")
    # node classes: the core-facing coatings (A3: within 0.144 mm of the core, i.e. the closing separator and the
    # unpaired positive coating, 9 + 130 µm, but not the next coating beyond the 9 µm Al foil), the sheet ends (within
    # 3 mm of the inner end, x_wp = 0 above the roll axis, or of the outer end, x_wp = 62 mm below it), the interior
    from scipy.spatial import cKDTree
    P = rows(os.path.join(ROOT, "data", "xsec", "roll1_nodes.csv"))
    xy = {int(r["node"]): (float(r["x"]), float(r["y"])) for r in P}
    C = rows(os.path.join(ROOT, "data", "xsec", "roll1_cells.csv"))
    pts = []
    for r in C:                                     # the core elements' edges, sampled every 5 µm
        if r["role"] != "roll_core_sep":
            continue
        ids = [int(r[k]) for k in ("n1", "n2", "n3", "n4") if int(r[k]) > 0]
        for a, b in zip(ids, ids[1:] + ids[:1]):
            pa, pb = np.array(xy[a]), np.array(xy[b])
            n = max(2, int(np.ceil(np.linalg.norm(pb - pa) / 5e-6)) + 1)
            pts.extend(pa + (pb - pa) * s for s in np.linspace(0, 1, n))
    tree = cKDTree(np.array(pts))
    yp = 5.75e-3

    def node_class(k):
        x, y = xy[k]
        if tree.query((x, y))[0] < 1.44e-4:
            return "core-facing coatings (A3)"
        xw, yw = X0 - x, Y0 - y
        if (abs(xw) < 3e-3 and yw > yp) or (abs(xw - 62e-3) < 3e-3 and yw < yp):
            return "within 3 mm of the sheet ends"
        return "interior (> 3 mm from the sheet ends, not core-facing)"
    cls = {k: node_class(k) for k in xy}
    for t in sorted(set(fa) & set(fb)):
        if t == 0.0:
            continue
        A = {int(r["node"]): r for r in fa[t]}; B = {int(r["node"]): r for r in fb[t]}
        groups, ref = {}, []
        for k, r in A.items():
            if int(r["electrode"]) == 0 or k not in B:
                continue
            ia, ib = float(r["i_loc"]), float(B[k]["i_loc"])
            if not (np.isfinite(ia) and np.isfinite(ib)):
                continue
            groups.setdefault(cls[k], []).append(abs(ia - ib)); ref.append(abs(ia))
        scale = np.percentile(ref, 95)
        for g in ("interior (> 3 mm from the sheet ends, not core-facing)", "within 3 mm of the sheet ends",
                  "core-facing coatings (A3)"):
            if g in groups:
                out.append(dict(quantity=f"|Δi_loc| / (95th pct |i_loc|) at t = {t:g} s, {g}: 95th pct (rms column) and max",
                                rms=float(np.percentile(groups[g], 95) / scale), max_abs=float(np.max(groups[g]) / scale),
                                unit="1"))
    write("inplane_bound.csv", out)
    return out


def p7_maps(run="s3_xsec_full_replay"):
    """i_loc and the particle-average θ on the electrode elements of the reference's mesh (its own connectivity: the
    straight parts have elements up to 14 mm long), rainbow, smooth shading; left the whole roll, right a zoom on
    three winding units of the lower straight part at x = 25-35 mm."""
    if not have(run, "fields.csv"):
        return
    fs = fields(run)
    times = [t for t in sorted(fs) if t > 0]
    C = rows(os.path.join(ROOT, "data", "xsec", "roll1_cells.csv"))
    tris = []
    for r in C:
        if r["role"] not in ("neg", "pos"):
            continue
        ids = [int(r[k]) - 1 for k in ("n1", "n2", "n3", "n4") if int(r[k]) > 0]
        tris.append(ids[:3])
        if len(ids) == 4:
            tris.append([ids[0], ids[2], ids[3]])
    tris = np.array(tris)
    fig, axs = plt.subplots(len(times), 3, figsize=(17, 2.9 * len(times)),
                            gridspec_kw=dict(width_ratios=[2.6, 2.6, 1.2]))
    for k, t in enumerate(times):
        rs = sorted(fs[t], key=lambda r: int(r["node"]))
        x = num(rs, "x") * 1e3; y = num(rs, "y") * 1e3
        for j, (key, lab) in enumerate((("i_loc", "i_loc (A m⁻²)"), ("theta_avg", "particle-average θ"))):
            v = np.nan_to_num(num(rs, key))
            ax = axs[k, j]
            tri = mtri.Triangulation(x, y, tris)
            im = ax.tripcolor(tri, v, shading="gouraud", cmap="jet")
            ax.set_aspect(3); ax.set_title(f"{lab} at t = {t:g} s", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.02)
            ax.tick_params(labelsize=6)
        ax = axs[k, 2]
        tri = mtri.Triangulation(x, y, tris)
        im = ax.tripcolor(tri, np.nan_to_num(num(rs, "i_loc")), shading="gouraud", cmap="jet")
        ax.set_xlim(25, 35); ax.set_ylim(Y0 * 1e3 - 4.4, Y0 * 1e3 - 4.4 + 1.6)
        ax.set_title(f"i_loc, zoom (x 25–35 mm, 3 units)", fontsize=8); ax.tick_params(labelsize=6)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle("P7: the 2D cross-section of roll 1 on the reference's top-layer mesh (global x, y in mm; y stretched 3×)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(DOC, "P7_maps.png"), dpi=110); plt.close(fig)


def line_ranges(run="s3_xsec_full_replay"):
    """Per-coating i_loc extremes along the slide's lines, against the digitised arcs (median over interior coatings)."""
    if not have(run, "fields.csv"):
        return []
    fs = fields(run)
    cases = [("F6_iloc_pos1_dch60s", 60.0, "x", 0.0295), ("F6_iloc_pos1_dch3060s", 3060.0, "x", 0.0295),
             ("F7_iloc_pos1_ch60s", 3640.0, "x", 0.0295), ("F7_iloc_pos1_ch2540s", 6120.0, "x", 0.0295),
             ("F8_iloc_pos3_dch60s", 60.0, "x", 0.1295), ("F9_iloc_curve_ch2540s", 6120.0, "y", 0.0265 - 0.019)]
    out = []
    for fig, t, axis, val in cases:
        if t not in fs:
            continue
        rs = [r for r in fs[t] if int(r["electrode"]) > 0 and abs(float(r[axis]) - val) < 2e-7]
        if axis == "y":
            rs = [r for r in rs if float(r["x"]) > 0.1625]            # the curved part of the right roll end
        other = "y" if axis == "x" else "x"
        rs.sort(key=lambda r: float(r[other]))
        # group consecutive nodes of the same electrode into coatings
        groups, cur = [], []
        for r in rs:
            if cur and (int(r["electrode"]) != int(cur[-1]["electrode"]) or abs(float(r[other]) - float(cur[-1][other])) > 3.5e-5):
                groups.append(cur); cur = []
            cur.append(r)
        cur and groups.append(cur)
        arcs = rows(os.path.join(ROOT, "data", "digitized", fig + "__arcs.csv"))
        lo, hi = num(arcs, "y_min"), num(arcs, "y_max"); mid = (lo + hi) / 2
        for el, sgnd, sgnc in ((1, 1, -1), (2, -1, 1)):
            sgn = sgnd if t < 3100 else sgnc
            ours = [(min(float(r["i_loc"]) for r in g), max(float(r["i_loc"]) for r in g)) for g in groups
                    if int(g[0]["electrode"]) == el and abs(np.mean([float(r["i_loc"]) for r in g])) > 0.05]
            sel = (np.sign(mid) == sgn) & (np.abs(mid) > 0.05)
            if not ours or not sel.any():
                continue
            out.append(dict(figure=fig, t_s=t, electrode="negative" if el == 1 else "positive",
                            ref_min=float(np.median(lo[sel])), ref_max=float(np.median(hi[sel])),
                            ours_min=float(np.median([o[0] for o in ours])), ours_max=float(np.median([o[1] for o in ours])),
                            coatings_ref=int(sel.sum()), coatings_ours=len(ours)))
    write("line_ranges.csv", out)
    return out


def bench_table():
    p = os.path.join(DOC, "solver_benchmark.csv")
    if not os.path.exists(p):
        return []
    rs = rows(p)
    solvers = sorted(set(r["solver"] for r in rs))
    fits = []
    for s in solvers:
        sel = [r for r in rs if r["solver"] == s and float(r["field_error"]) < 1e-5]
        if len(sel) < 2:
            continue
        N = num(sel, "N"); t = num(sel, "setup_s") + num(sel, "solve_s")
        a, c = np.polyfit(np.log(N), np.log(t), 1)
        rec = dict(solver=s, levels=len(sel), time_exponent=a, time_at_0p97M_s=float(np.exp(c) * 0.97e6 ** a))
        mem = num(sel, "memory_MB")
        if np.all(np.isfinite(mem)) and np.all(mem > 0):
            b, d = np.polyfit(np.log(N), np.log(mem), 1)
            rec.update(memory_exponent=b, memory_at_0p97M_GB=float(np.exp(d) * 0.97e6 ** b / 1e3))
        else:
            rec.update(memory_exponent=float("nan"), memory_at_0p97M_GB=float("nan"))
        fits.append(rec)
    write("solver_benchmark_fits.csv", fits)
    return fits


def html_table(name):
    p = os.path.join(DOC, name)
    if not os.path.exists(p):
        return "<p>(not available)</p>"
    rs = rows(p)
    cols = list(rs[0].keys())
    out = ["<div class='tw'><table><thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr></thead><tbody>"]
    for r in rs:
        cells = []
        for c in cols:
            v = r[c]
            try:
                v = f"{float(v):.4g}"
            except ValueError:
                pass
            cells.append(f"<td>{html.escape(v)}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(out) + "</tbody></table></div>"


def review():
    box_path = os.path.join(DOC, "review_box.html")
    box = open(box_path).read() if os.path.exists(box_path) else "<p>(in progress)</p>"
    sec = [("Solver benchmark (decides the solver of Stages 4–5)",
            "<p>2D refinements of the reference's top-layer mesh (each level splits every element into four):</p>" +
            html_table("solver_benchmark.csv") + "<p>Fits time ∝ N^a, memory ∝ N^b over the levels where the solver "
            "converged (field error below 1e-5), extrapolated to 0.97 × 10⁶ unknowns as a 2D graph:</p>" +
            html_table("solver_benchmark_fits.csv") + "<p>Direct solvers on the graph of the swept 3D roll (nz node "
            "layers of the level-0 system; the decoded mesh has 8 element layers, 9 node layers, in the roll):</p>" +
            html_table("solver_benchmark_swept.csv")),
           ("In-plane bound for Stage 4", html_table("inplane_bound.csv")),
           ("N20 anchor: the flat strip against Stage 1", html_table("anchor.csv")),
           ("P1/P2: cell voltage", "<img src='P1_P2_voltage.png' alt='voltage'>" + html_table("xsec_runs.csv") + html_table("reduced_runs.csv") +
            "<p>What the cross-section adds to the 1D cell (E_2D − E_1D at the R1 times; both isothermal):</p>" +
            html_table("xsec_vs_1d.csv")),
           ("Through-thickness current along the slide lines (F6–F9)", html_table("line_ranges.csv")),
           ("The outer sheet end and the local SOC at 6120 s (T13)",
            "<p>Unit 1's positive coating along the last 12 mm before the outer sheet end (x_wp = 62 mm), full and reduced "
            "model (scripts/stage3_edge.py):</p>" + html_table("outer_end.csv") +
            "<p>Particle-average stoichiometry ranges at 6120 s against T13 (±0.005):</p>" + html_table("t13_local_soc.csv")),
           ("P7: maps", "<img src='P7_maps.png' alt='maps'>")]
    body = "\n".join(f"<section><h2>{html.escape(t)}</h2>\n{c}</section>" for t, c in sec)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stage 3 Review</title>
<style>
:root {{ --bg:#fbfbfa; --fg:#1d1f21; --muted:#5a6068; --line:#d9dcdf; --head:#eef1f4; --box:#fff6e0; --boxline:#e0b84c; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#16181b; --fg:#e6e8ea; --muted:#a3a9b0; --line:#33373c; --head:#22262b; --box:#2b2616; --boxline:#8a7330; }} }}
:root[data-theme="dark"] {{ --bg:#16181b; --fg:#e6e8ea; --muted:#a3a9b0; --line:#33373c; --head:#22262b; --box:#2b2616; --boxline:#8a7330; }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto; max-width:1200px; padding:16px; }}
h1 {{ font-size:1.5em; }} h2 {{ font-size:1.15em; border-bottom:1px solid var(--line); padding-bottom:4px; margin-top:2em; }}
p {{ color:var(--muted); }} img {{ max-width:100%; height:auto; background:#fff; border:1px solid var(--line); }}
.tw {{ overflow-x:auto; }} table {{ border-collapse:collapse; font-size:13px; margin-bottom:8px; }}
th, td {{ border:1px solid var(--line); padding:3px 6px; text-align:left; vertical-align:top; }} th {{ background:var(--head); }}
.review {{ background:var(--box); border:1px solid var(--boxline); border-radius:6px; padding:10px 16px; }}
.review h2 {{ border:0; margin-top:0.3em; }} .review li {{ margin:0.35em 0; }}
</style></head><body>
<h1>Stage 3 review: the cross-section of one roll in 2D</h1>
<div class="review"><h2>For your review</h2>{box}</div>
<p>Generated by scripts/stage3_report.py from output_stage3/ and docs/stage3/. COMSOL outputs are verification
references only; our code is an independent implementation of the published porous-electrode model.</p>
{body}
</body></html>
"""
    with open(os.path.join(DOC, "review.html"), "w") as f:
        f.write(page)


def main():
    p1_p2()
    for r in xsec_vs_1d():
        print(r)
    ib = inplane_bound()
    lr = line_ranges()
    p7_maps()
    fits = bench_table()
    review()
    for r in ib:
        print(r)
    for r in lr:
        print(r)
    for r in fits:
        print(r)


if __name__ == "__main__":
    main()
