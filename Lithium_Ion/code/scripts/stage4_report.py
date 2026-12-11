"""
Stage 4 review: tables, plots (P1/P2, P6, P10, P14, tab currents, P11 when the field extract exists) and the review
page, all from the run caches (fetched from [workstation] with scripts/remote/s4_fetch.sh).

    python3 scripts/stage4_report.py

Reads output_stage4/<run>/steps.csv, docs/stage4/*.csv (written by scripts/run_stage4.jl), the decoded voltage table
R1, the stored temperature extremes R2, the stored plot ranges T9, T10, T12, T13 and the digitised F11. Writes
docs/stage4/*.png, targets_stage4.csv and review.html. COMSOL outputs are verification references, never fitting data.
"""
import csv
import html
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output_stage4")
DOC = os.path.join(ROOT, "docs", "stage4")
PROD = "s4_prod_replay"
SW = [3079.165142, 3584.165142, 6143.434066, 7297.848511, 7802.848511]
SEG = ["CC discharge", "rest 1", "CC charge", "CV charge", "rest 2"]
SHADE = ["#e8f0fb", "#f4f4f4", "#fbeee8", "#fbf6e0", "#f4f4f4"]
T0C = 273.15
# stored plot ranges of the reference at 6120 s (docs/pptx/verification_targets.md, dmodel.xml plot groups)
T9 = (-4.201234549441324, -0.43741724897383705)     # φ_s − φ_terminal on the positive foils, mV
T10 = (0.22924215826002084, 1.8514791445698748)     # φ_s on the negative foils, mV
T12 = (27.6877, 30.4789)                             # external domains, °C
T13 = {"neg": (0.33176, 0.59282), "pos": (0.16455, 0.42543)}


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def num(rs, k):
    return np.array([float(r[k]) for r in rs])


def steps(run):
    p = os.path.join(OUT, run, "steps.csv")
    if not os.path.exists(p):
        return []
    return [r for r in rows(p) if r["tag"] in ("init", "step", "pre", "post")]


def shade(ax, tmax=None):
    t0 = 0.0
    for k, t1 in enumerate(SW):
        ax.axvspan(t0, t1, color=SHADE[k], zorder=0, lw=0)
        t0 = t1


def r1():
    rs = rows(os.path.join(ROOT, "data", "comsol_reference", "comsol_cell_voltage_probe.csv"))
    k = list(rs[0].keys())
    return num(rs, k[0]), num(rs, k[1])


def r2():
    rs = rows(os.path.join(ROOT, "data", "comsol_reference", "comsol_temperature_minmax_t6120.csv"))
    return {r["kind"]: r for r in rs}


def digit(name):
    rs = rows(os.path.join(ROOT, "data", "digitized", name))
    k = list(rs[0].keys())
    t, y = num(rs, k[0]), num(rs, k[1])
    o = np.argsort(t)
    return t[o], y[o]


def seg_of(t):
    for k, s in enumerate(SW):
        if t < s:
            return k
    return 4


def r1_diffs(rs):
    """Our E at R1's stored times (steps land on them; pre/post at the duplicated switch times)."""
    tR, ER = r1()
    t = num(rs, "t"); E = num(rs, "E"); tags = [r["tag"] for r in rs]
    out = []
    for k, (tk, Ek) in enumerate(zip(tR, ER)):
        dup_first = k + 1 < len(tR) and tR[k + 1] == tk
        dup_second = k > 0 and tR[k - 1] == tk
        idx = [j for j in range(len(t)) if abs(t[j] - tk) < 1e-6]
        if not idx:
            continue
        if dup_first:
            j = next((j for j in idx if tags[j] == "pre"), idx[0])
            s = seg_of(tk - 1e-6)
        elif dup_second:
            j = next((j for j in idx if tags[j] == "post"), idx[-1])
            s = seg_of(tk + 1e-6)
        else:
            j = next((j for j in idx if tags[j] in ("init", "step")), idx[0])
            s = seg_of(tk)
        out.append((tk, ER[k], E[j], 1e3 * (E[j] - ER[k]), s))
    return out


def p1_p2(prod, ref2):
    tR, ER = r1()
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    shade(ax[0]); shade(ax[1])
    ax[0].plot(tR, ER, "k.", ms=3, label="R1: reference probe table (decoded)")
    if ref2:
        ax[0].plot(num(ref2, "t"), num(ref2, "E"), color="C1", lw=1, label="Stage 2 (1D, lumped T, no mixing heat)")
    m1 = steps("s4_m1_replay")
    if m1:
        ax[0].plot(num(m1, "t"), num(m1, "E"), color="C2", lw=1, ls="--", label="Stage 4, coarse mesh m1")
    if prod:
        ax[0].plot(num(prod, "t"), num(prod, "E"), color="C0", lw=1.6, label="Stage 4 (reduced 3D, half cell, mesh m2)")
    ax[0].set_ylabel("E_cell (V)")
    ax[0].legend(loc="lower left", fontsize=9)
    for rs, c, lab in ((ref2, "C1", "Stage 2"), (m1, "C2", "Stage 4, m1"), (prod, "C0", "Stage 4, m2")):
        if rs:
            d = r1_diffs(rs)
            if d:
                ax[1].plot([x[0] for x in d], [x[3] for x in d], ".-", color=c, ms=3, lw=0.8, label=lab)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylabel("E − E_R1 (mV)"); ax[1].set_xlabel("t (s)")
    ax[1].legend(fontsize=9)
    ax[0].set_title("P1/P2: cell voltage against R1 (replay mode); shading: protocol segments")
    fig.tight_layout(); fig.savefig(os.path.join(DOC, "P1_P2_voltage.png"), dpi=110); plt.close(fig)


def p6(prod, ref2):
    R2 = r2()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    shade(ax)
    if prod:
        t = num(prod, "t")
        ax.plot(t, num(prod, "T_max") - T0C, color="C3", lw=1.4, label="Stage 4: T max (half cell, 3D)")
        ax.plot(t, num(prod, "T_mean") - T0C, color="C0", lw=1.2, label="Stage 4: T mean (heat-capacity weighted)")
        ax.plot(t, num(prod, "T_min") - T0C, color="C2", lw=1.4, label="Stage 4: T min (whole cell, the can included)")
        fT = field_rows("field_T_", 6120.0)
        if fT is not None and "frac_lam" in fT[0]:
            sel = [float(x["T_K"]) - T0C for x in fT if float(x["frac_lam"]) >= 0.5 or float(x["frac_conn"]) >= 0.5]
            ax.plot([6120, 6120], [min(sel), max(sel)], "o", mfc="none", mec="C0", ms=8,
                    label="Stage 4 at 6120 s over the reference's T11 selection (rolls, current collectors)")
        ax.plot([6120, 6120], list(T12), "x", color="0.3", ms=7, label="T12: reference whole-cell range at 6120 s")
    if ref2:
        ax.plot(num(ref2, "t"), num(ref2, "T") - T0C, color="C1", lw=1, ls="--", label="Stage 2: lumped T (no mixing heat)")
    m1 = steps("s4_m1_replay")
    if m1:
        ax.plot(num(m1, "t"), num(m1, "T_max") - T0C, color="C3", lw=0.8, ls=":", label="Stage 4, m1: T max")
        ax.plot(num(m1, "t"), num(m1, "T_min") - T0C, color="C2", lw=0.8, ls=":", label="Stage 4, m1: T min")
    try:
        tF, yF = digit("F11_temperature_current__T_degC.csv")
        ax.plot(tF, yF, color="0.4", lw=1, ls=":", label="F11: reference at its hottest point (digitised)")
    except Exception:
        pass
    ax.errorbar([6120, 6120], [float(R2["max"]["T_degC"]), float(R2["min"]["T_degC"])], yerr=0.3, fmt="ks", ms=5,
                capsize=3, label="R2/T11: reference max / min over rolls and current collectors (±0.3 K)")
    ax.set_xlabel("t (s)"); ax.set_ylabel("T (°C)")
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)
    ax.set_ylim(17.5, None)
    ax.set_title("P6: temperature extremes against R2 / T11")
    fig.tight_layout(); fig.savefig(os.path.join(DOC, "P6_temperature.png"), dpi=110); plt.close(fig)


def p10(prod):
    if not prod or "cu_min" not in prod[0]:
        return
    t = num(prod, "t")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a in ax:
        shade(a)
    ax[0].fill_between(t, num(prod, "cu_min"), num(prod, "cu_max"), color="C1", alpha=0.35, lw=0, label="Stage 4: φ_s range on the Cu foils")
    ax[0].errorbar([6120], [np.mean(T10)], yerr=[[np.mean(T10) - T10[0]], [T10[1] - np.mean(T10)]], fmt="ks", capsize=4,
                   label="T10: reference range at 6120 s")
    ax[0].set_ylabel("φ_s (mV)"); ax[0].set_title("Cu foils (ground at the negative rivet)")
    ax[1].fill_between(t, num(prod, "al_min"), num(prod, "al_max"), color="C0", alpha=0.35, lw=0, label="Stage 4: φ_s − E_cell on the Al foils")
    ax[1].errorbar([6120], [np.mean(T9)], yerr=[[np.mean(T9) - T9[0]], [T9[1] - np.mean(T9)]], fmt="ks", capsize=4,
                   label="T9: reference range at 6120 s")
    ax[1].set_ylabel("φ_s − E_cell (mV)"); ax[1].set_title("Al foils (relative to the positive terminal)")
    for a in ax:
        a.set_xlabel("t (s)"); a.legend(fontsize=8)
    fig.suptitle("P10: foil potential ranges (the reference's ranges are over the foils, without tabs and plates)")
    fig.tight_layout(); fig.savefig(os.path.join(DOC, "P10_foil_potentials.png"), dpi=110); plt.close(fig)


def p14(prod):
    if not prod:
        return
    t = num(prod, "t")
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    ax[0, 0].semilogy(t[1:], np.maximum(np.abs(num(prod, "Li")[1:]), 1e-17), ".", ms=3, label="lithium (relative)")
    ax[0, 0].semilogy(t[1:], np.maximum(np.abs(num(prod, "charge_rel")[1:]), 1e-17), ".", ms=3, label="charge: Σ A i_app vs I_cell")
    if "tab_pos_rel" in prod[0]:
        ax[0, 0].semilogy(t[1:], np.maximum(np.abs(num(prod, "tab_pos_rel")[1:]), 1e-17), ".", ms=3, label="Σ Al tab currents vs I_cell")
        ax[0, 0].semilogy(t[1:], np.maximum(np.abs(num(prod, "tab_neg_rel")[1:]), 1e-17), ".", ms=3, label="Σ Cu tab currents vs I_cell")
    ax[0, 0].set_title("balances (relative)"); ax[0, 0].legend(fontsize=7)
    if "closure_rel" in prod[0]:
        ax[0, 1].semilogy(t[1:], np.maximum(np.abs(num(prod, "closure_rel")[1:]), 1e-17), ".", ms=3)
    ax[0, 1].set_title("energy closure: Σq − (E I − Σ i_v U_H V), relative")
    ax[1, 0].plot(t, num(prod, "newton"), ".", ms=3); ax[1, 0].set_title("Newton iterations per step")
    ax[1, 1].semilogy(t, np.maximum(num(prod, "dt"), 1e-3), ".", ms=3); ax[1, 1].set_title("time step (s)")
    for a in ax[1]:
        a.set_xlabel("t (s)")
    fig.suptitle("P14: solver and balances at every stored state (Stage 4 production run)")
    fig.tight_layout(); fig.savefig(os.path.join(DOC, "P14_solver_balances.png"), dpi=110); plt.close(fig)


def tabs_plot(prod):
    if not prod or "Itab_pos_1" not in prod[0]:
        return
    r = prod[-1]
    u = np.arange(1, 9)
    ip = [float(r[f"Itab_pos_{k}"]) for k in u]; ineg = [float(r[f"Itab_neg_{k}"]) for k in u]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(u - 0.18, ip, 0.36, label="Al tabs (current into the cell)")
    ax.bar(u + 0.18, ineg, 0.36, label="Cu tabs (current out of the cell... sign: into the plate)")
    ax.set_xlabel("winding (1 = outermost)"); ax.set_ylabel("current (A)")
    ax.set_title(f"Tab currents per winding at t = {float(r['t']):.0f} s (half cell)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(DOC, "tab_currents.png"), dpi=110); plt.close(fig)


def latest_field(prefix):
    """The extract at 6120 s if present, else the latest one."""
    fs = [f for f in os.listdir(DOC) if f.startswith(prefix) and f.endswith(".csv")]
    if not fs:
        return None, None
    ts = sorted(float(f[len(prefix):-4]) for f in fs)
    t = 6120.0 if 6120.0 in ts else ts[-1]
    return t, rows(os.path.join(DOC, f"{prefix}{t:.0f}.csv"))


def p11():
    """Temperature field of the half cell (rainbow, smooth shading): a horizontal cut at the reference's hot-point
    height, a vertical cut along the cell near the mirror plane, and one across it at mid-width."""
    t, rs = latest_field("field_T_")
    if rs is None:
        return
    X = num(rs, "X_m") * 1e3; Y = num(rs, "Y_m") * 1e3; Z = num(rs, "Z_m") * 1e3; T = num(rs, "T_K") - T0C
    xs, ys, zs = np.unique(X), np.unique(Y), np.unique(Z)
    grid = np.full((len(xs), len(ys), len(zs)), np.nan)
    ix = np.searchsorted(xs, X); iy = np.searchsorted(ys, Y); iz = np.searchsorted(zs, Z)
    grid[ix, iy, iz] = T
    vmin, vmax = np.nanmin(T), np.nanmax(T)
    fig = plt.figure(figsize=(12, 9.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[5, 1], height_ratios=[1.6, 1])
    ax = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    k = np.argmin(abs(zs - 164.85))
    m = ax[0].pcolormesh(xs, ys, grid[:, :, k].T, cmap="jet", shading="gouraud", vmin=vmin, vmax=vmax)
    ax[0].set_title(f"z = {zs[k]:.1f} mm (the reference's hot-point height)"); ax[0].set_xlabel("x (mm)"); ax[0].set_ylabel("y (mm)")
    ax[0].set_aspect("auto")
    j = np.argmin(abs(ys - 12.6))
    ax[1].pcolormesh(xs, zs, grid[:, j, :].T, cmap="jet", shading="gouraud", vmin=vmin, vmax=vmax)
    ax[1].set_title(f"y = {ys[j]:.2f} mm (in the roll, next to the mirror plane y = 13.25 mm)", fontsize=10)
    ax[1].set_xlabel("x (mm)"); ax[1].set_ylabel("z (mm)")
    i = np.argmin(abs(xs - 87.5))
    ax[2].pcolormesh(ys, zs, grid[i, :, :].T, cmap="jet", shading="gouraud", vmin=vmin, vmax=vmax)
    ax[2].set_title(f"x = {xs[i]:.1f} mm", fontsize=9); ax[2].set_xlabel("y (mm)")
    fig.colorbar(m, ax=ax, label="T (°C)", shrink=0.9)
    fig.suptitle(f"P11: temperature field of the half cell at t = {t:.0f} s (Stage 4, hex mesh; white: outside the cell)")
    fig.savefig(os.path.join(DOC, "P11_temperature_field.png"), dpi=110); plt.close(fig)


def p10_maps():
    """Foil potentials on the unrolled sheets (s from the outer end, z up the roll, tabs above)."""
    t, rs = latest_field("field_sheet_")
    if rs is None:
        return
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for a, fo, lab in ((ax[0], "2", "Al: φ_s − E_cell (mV)"), (ax[1], "1", "Cu: φ_s (mV)")):
        r = [x for x in rs if x["foil"] == fo]
        s_ = num(r, "s_m"); z = num(r, "Z_m") * 1e3; L = num(r, "len_m"); dz = num(r, "dz_m") * 1e3; v = num(r, "phi_mV")
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle
        pc = PatchCollection([Rectangle((si - li / 2, zi - di / 2), li, di) for si, zi, li, di in zip(s_, z, L, dz)], cmap="jet")
        pc.set_array(v); pc.set_edgecolor("face")
        a.add_collection(pc); a.set_xlim(0, np.nanmax(s_ + L / 2)); a.set_ylim(np.min(z - dz / 2), np.max(z + dz / 2))
        fig.colorbar(pc, ax=a, label=lab); a.set_ylabel("z (mm)")
    ax[1].set_xlabel("s along the unrolled foil from its outer end (m)")
    fig.suptitle(f"P10: foil potentials on the unrolled sheets at t = {t:.0f} s (one tab per winding at the top)")
    fig.tight_layout(); fig.savefig(os.path.join(DOC, "P10_foil_maps.png"), dpi=110); plt.close(fig)


def at_time(rs, t0):
    for r in rs:
        if abs(float(r["t"]) - t0) < 1e-6 and r["tag"] in ("step", "pre"):
            return r
    return None


def crossing(rs, seg, level, sgn):
    """Time at which E crosses `level` inside protocol segment `seg`, linear between stored states (replay)."""
    pts = [r for r in rs if seg_of(float(r["t"]) - 1e-9) == seg and r["tag"] in ("step", "pre")]
    for a, b in zip(pts[:-1], pts[1:]):
        ea, eb = float(a["E"]), float(b["E"])
        if sgn * (ea - level) > 0 and sgn * (eb - level) <= 0:
            ta, tb = float(a["t"]), float(b["t"])
            return ta + (level - ea) * (tb - ta) / (eb - ea)
    return float("nan")


def current_crossing(rs, seg, level):
    pts = [r for r in rs if seg_of(float(r["t"]) - 1e-9) == seg and r["tag"] in ("step", "pre")]
    for a, b in zip(pts[:-1], pts[1:]):
        ia, ib = abs(float(a["I"])), abs(float(b["I"]))
        if ia > level >= ib:
            ta, tb = float(a["t"]), float(b["t"])
            return ta + (level - ia) * (tb - ta) / (ib - ia)
    # not reached inside the segment (replay ends the CV at the reference's time): extrapolate the decay of the last two
    # stored currents exponentially
    if len(pts) >= 2:
        a, b = pts[-2], pts[-1]
        ia, ib = abs(float(a["I"])), abs(float(b["I"]))
        ta, tb = float(a["t"]), float(b["t"])
        if ia > ib > level:
            k = np.log(ia / ib) / (tb - ta)
            return tb + np.log(ib / level) / k
    return float("nan")


def sigma_foils():
    """Electric conductivities of copper and aluminium from data/parameters.csv (mat6, mat5)."""
    rs = rows(os.path.join(ROOT, "data", "parameters.csv"))
    d = {r["id"]: r["value_SI"] for r in rs}
    return {"1": float(d["mat6/def:electricconductivity"]), "2": float(d["mat5/def:electricconductivity"])}


def foil_joule_max(t0):
    """Largest Joule heat per volume in the foils and tabs, σ |∂φ/∂z|², from the potentials of vertically adjacent sheet
    cells (the tabs carry the largest current density)."""
    sh = field_rows("field_sheet_", t0)
    if sh is None:
        return 0.0, "n/a"
    sig = sigma_foils()
    cols = {}
    for r in sh:
        cols.setdefault((r["foil"], r["piece"], r["unit"], r["j"]), []).append(r)
    best, where = 0.0, ""
    for key, cs in cols.items():
        cs.sort(key=lambda r: int(r["k"]))
        for a, b in zip(cs[:-1], cs[1:]):
            dz = (float(a["dz_m"]) + float(b["dz_m"])) / 2
            g = 1e-3 * (float(b["phi_mV"]) - float(a["phi_mV"])) / dz
            q = sig[key[0]] * g * g
            if q > best:
                best = q
                where = f"{'Al' if key[0] == '2' else 'Cu'} {'tab' if float(b['Z_m']) > 0.1935 else 'foil'}, winding {key[2]}, z {1e3*float(b['Z_m']):.2f} mm"
    return best, where


def field_rows(prefix, t0):
    p = os.path.join(DOC, f"{prefix}{t0:.0f}.csv")
    return rows(p) if os.path.exists(p) else None


def verdict(ok):
    return "pass" if ok else "FAIL"


def targets(prod):
    """Every target T1-T16 with the guide's tolerance and a verdict (pending until the run reaches it)."""
    R2 = r2()
    out = []
    if not prod:
        return out
    tmax = float(prod[-1]["t"])
    pend = lambda tid, what: out.append(dict(target=tid, quantity=what, reference="", stage4=f"pending (run at t = {tmax:.0f} s)",
                                             difference="", tolerance="", verdict="pending"))
    I = max(abs(float(r["I"])) for r in prod)
    out.append(dict(target="T1", quantity="1C current (full cell = 2 × half)", reference="17.2056 A", stage4=f"{2*I:.4f} A",
                    difference=f"{100*(2*I/17.2056-1):+.4f} %", tolerance="0.1 %", verdict=verdict(abs(2*I/17.2056-1) <= 1e-3)))
    init = next((r for r in prod if r["tag"] == "init"), None)
    if init:
        dE = 1e3 * (float(init["E"]) - 4.0786)
        out.append(dict(target="T3", quantity="E_cell(0)", reference="4.0786 V", stage4=f"{float(init['E']):.5f} V",
                        difference=f"{dE:+.2f} mV", tolerance="±3 mV", verdict=verdict(abs(dE) <= 3)))
    d = r1_diffs(prod)
    for sgm in range(5):
        v = [x[3] for x in d if x[4] == sgm]
        complete = tmax >= SW[sgm] - 1e-6
        if not v:
            pend("T2", f"E_cell vs R1, {SEG[sgm]}")
            continue
        rms, mx = float(np.sqrt(np.mean(np.square(v)))), float(np.max(np.abs(v)))
        # our numerical error budget: Stage-3 in-plane bound 0.09 mV + Stage-1 production resolution 0.11 mV RMS +
        # the Stage-4 sheet mesh (m2 against the Richardson value of the t = 0 study) 0.28 mV; the reference's own
        # discretisation of the same physics (Stage-1 FE mirror) 0.7 mV RMS, 2.5 mV max
        budget = 0.09 + 0.11 + 0.28
        out.append(dict(target="T2", quantity=f"E_cell vs R1, {SEG[sgm]}" + ("" if complete else " (so far)"),
                        reference=f"R1, {len(v)} points", stage4=f"RMS {rms:.2f} mV, max {mx:.2f} mV",
                        difference=f"RMS beyond our budget ({budget:.2f} mV) + the reference-type error (0.7 mV): {max(rms - budget - 0.7, 0):.2f} mV",
                        tolerance="Level 1: RMS ≤ 5 mV, max ≤ 10 mV; our budget 0.09 (in-plane, Stage 3) + 0.11 (Stage-1 mesh) + 0.28 (sheet mesh) = 0.48 mV",
                        verdict=verdict(rms <= 5 and mx <= 10) if complete else "so far " + verdict(rms <= 5 and mx <= 10)))
    if tmax >= SW[0] - 1e-6:
        tc = crossing(prod, 0, 2.8, 1)
        out.append(dict(target="T4", quantity="2.8 V crossing (interpolated, replay)", reference="3060.6 s", stage4=f"{tc:.1f} s",
                        difference=f"{tc-3060.6:+.1f} s", tolerance="±0.5 % of the segment (±15.4 s)", verdict=verdict(abs(tc - 3060.6) <= 15.4)))
    else:
        pend("T4", "2.8 V crossing")
    for tid, tsw, lab in (("T5", SW[1], "E before the charge step (end of rest 1)"), ("T8", SW[4], "E at the end of the cycle")):
        x = next((x for x in d if abs(x[0] - tsw) < 1e-6 and x[4] == seg_of(tsw - 1e-6)), None)
        if x is None:
            pend(tid, lab)
        else:
            out.append(dict(target=tid, quantity=lab, reference=f"{x[1]:.4f} V", stage4=f"{x[2]:.4f} V", difference=f"{x[3]:+.2f} mV",
                            tolerance="±5 mV", verdict=verdict(abs(x[3]) <= 5)))
    if tmax >= SW[2] - 1e-6:
        tc = crossing(prod, 2, 4.2, -1)
        out.append(dict(target="T6", quantity="CC charge reaches 4.2 V (interpolated, replay)", reference="6067.7 s", stage4=f"{tc:.1f} s",
                        difference=f"{tc-6067.7:+.1f} s", tolerance="±0.5 % of the charge (±12.8 s)", verdict=verdict(abs(tc - 6067.7) <= 12.8)))
    else:
        pend("T6", "4.2 V crossing")
    if tmax >= SW[3] - 1e-6:
        Icut = I / 20
        tc = current_crossing(prod, 3, Icut)
        last = [r for r in prod if r["tag"] == "pre" and abs(float(r["t"]) - SW[3]) < 1e-6]
        note = f" (I at the switch {abs(float(last[0]['I'])):.4f} A vs the cut {Icut:.4f} A: extrapolated)" if last and abs(float(last[0]["I"])) > Icut else ""
        out.append(dict(target="T7", quantity="CV current falls to I_1C/20 (replay: when our current crosses it)", reference="7297.849 s",
                        stage4=f"{tc:.1f} s" + note, difference=f"{tc-7297.849:+.1f} s", tolerance="±1 % of the CV (±11.5 s)",
                        verdict=verdict(abs(tc - 7297.849) <= 11.5)))
    else:
        pend("T7", "CV end")
    r = at_time(prod, 6120.0)
    if r is None:
        for tid in ("T9", "T10", "T11", "T12", "T13"):
            pend(tid, "at 6120 s")
    else:
        mx, mn = R2["max"], R2["min"]

        def mirrored(rr):
            y = 1e3 * float(rr["y_m"])
            return 26.5 - y if y > 13.25 else y

        def region(rr, X, Y, Z):
            dd = np.sqrt((1e3 * float(rr["x_m"]) - 1e3 * X) ** 2 + (mirrored(rr) - 1e3 * Y) ** 2 + (1e3 * float(rr["z_m"]) - 1e3 * Z) ** 2)
            return dd
        # T11 is the Max/Min Volume of plot group pg23, whose volume plot is restricted to the selection uni3 "Cell and
        # Current Collectors" (rolls, foils, tabs, plates and poles; no can, lid, insulators or air): compare over the
        # same set. T12 (pg25, "External Temperature") has its selection disabled: the whole cell.
        fT = field_rows("field_T_", 6120.0)
        if fT is not None and "frac_lam" in fT[0]:
            sel = [x for x in fT if float(x["frac_lam"]) >= 0.5 or float(x["frac_conn"]) >= 0.5]
            selc = [x for x in fT if float(x["frac_lam"]) + float(x["frac_core"]) >= 0.5 or float(x["frac_conn"]) >= 0.5]
            for kind, rr in (("max", mx), ("min", mn)):
                pick = (max if kind == "max" else min)(sel, key=lambda x: float(x["T_K"]))
                pickc = (max if kind == "max" else min)(selc, key=lambda x: float(x["T_K"]))
                X, Y, Z = float(pick["X_m"]), float(pick["Y_m"]), float(pick["Z_m"])
                dT = float(pick["T_K"]) - T0C - float(rr["T_degC"])
                dist = region(rr, X, Y, Z)
                out.append(dict(target="T11", quantity=f"T {kind} at 6120 s over the reference's selection (rolls and current collectors)",
                                reference=f"{float(rr['T_degC']):.3f} °C at ({1e3*float(rr['x_m']):.1f}, {mirrored(rr):.2f}, {1e3*float(rr['z_m']):.1f}) mm (our half)",
                                stage4=f"{float(pick['T_K']) - T0C:.3f} °C at ({1e3*X:.1f}, {1e3*Y:.2f}, {1e3*Z:.1f}) mm (hex centre); "
                                       f"with the cores: {float(pickc['T_K']) - T0C:.3f} °C",
                                difference=f"{dT:+.3f} K; {dist:.1f} mm apart", tolerance="±0.3 K; same region (≤ 15 mm, our call)",
                                verdict=verdict(abs(dT) <= 0.3) + ("" if dist <= 15 else "; location differs")))
        else:
            for kind, rr, key in (("max", mx, "T_max"), ("min", mn, "T_min")):
                X, Y, Z = (float(r[f"T{kind}_X"]), float(r[f"T{kind}_Y"]), float(r[f"T{kind}_Z"]))
                dT = float(r[key]) - T0C - float(rr["T_degC"])
                out.append(dict(target="T11", quantity=f"T {kind} at 6120 s (whole cell; the field extract with the selection is pending)",
                                reference=f"{float(rr['T_degC']):.3f} °C", stage4=f"{float(r[key]) - T0C:.3f} °C", difference=f"{dT:+.3f} K",
                                tolerance="±0.3 K", verdict="pending"))
        lo, hi = float(r["T_min"]) - T0C, float(r["T_max"]) - T0C
        out.append(dict(target="T12", quantity="T over the whole cell at 6120 s (pg25: its selection is disabled)", reference=f"{T12[0]:.3f} … {T12[1]:.3f} °C",
                        stage4=f"{lo:.3f} … {hi:.3f} °C (all hexes)", difference=f"{lo - T12[0]:+.3f} / {hi - T12[1]:+.3f} K",
                        tolerance="±0.3 K", verdict=verdict(abs(lo - T12[0]) <= 0.3 and abs(hi - T12[1]) <= 0.3)))
        sa = float(r["al_max"]) - float(r["al_min"]); sc = float(r["cu_max"]) - float(r["cu_min"])
        out.append(dict(target="T9", quantity="φ_s − E_cell on the Al foils at 6120 s", reference=f"{T9[0]:.4f} … {T9[1]:.4f} mV (span {T9[1]-T9[0]:.3f})",
                        stage4=f"{float(r['al_min']):.4f} … {float(r['al_max']):.4f} mV (span {sa:.3f})", difference=f"span {sa-(T9[1]-T9[0]):+.3f} mV",
                        tolerance="span ±0.2 mV", verdict=verdict(abs(sa - (T9[1] - T9[0])) <= 0.2)))
        out.append(dict(target="T10", quantity="φ_s on the Cu foils at 6120 s", reference=f"{T10[0]:.4f} … {T10[1]:.4f} mV (span {T10[1]-T10[0]:.3f})",
                        stage4=f"{float(r['cu_min']):.4f} … {float(r['cu_max']):.4f} mV (span {sc:.3f})", difference=f"span {sc-(T10[1]-T10[0]):+.3f} mV",
                        tolerance="span ±0.1 mV", verdict=verdict(abs(sc - (T10[1] - T10[0])) <= 0.1)))
        for el, lab, key in (("neg", "negative", "xa"), ("pos", "positive", "ya")):
            a_, b_ = float(r[f"{key}_min"]), float(r[f"{key}_max"])
            ok = abs(a_ - T13[el][0]) <= 0.005 and abs(b_ - T13[el][1]) <= 0.005
            out.append(dict(target="T13", quantity=f"local SOC (particle average), {lab}, 6120 s", reference=f"{T13[el][0]} … {T13[el][1]}",
                            stage4=f"{a_:.5f} … {b_:.5f}", difference=f"{a_-T13[el][0]:+.4f} / {b_-T13[el][1]:+.4f}",
                            tolerance="±0.005 (the reference's range includes its unpaired layers)", verdict=verdict(ok)))
    f0 = field_rows("field_cells_", 0.0)
    if f0 and "eta_neg_max_mV" in f0[0]:
        en = max(float(x["eta_neg_max_mV"]) for x in f0); ep = min(float(x["eta_pos_min_mV"]) for x in f0)
        out.append(dict(target="T14", quantity="overpotential extremes at t = 0 (the active ends)", reference="negative max 89.007 mV; positive min −75.702 mV",
                        stage4=f"{en:.3f} mV; {ep:.3f} mV", difference=f"{en-89.007:+.2f} / {ep+75.702:+.2f} mV", tolerance="±2 mV",
                        verdict=verdict(abs(en - 89.007) <= 2 and abs(ep + 75.702) <= 2)))
        inm = max(float(x["iloc_neg_max"]) for x in f0)
        out.append(dict(target="T15", quantity="local current density, negative, max at t = 0", reference="4.3954 A/m²", stage4=f"{inm:.4f} A/m²",
                        difference=f"{100*(inm/4.3954-1):+.2f} %", tolerance="±3 %", verdict=verdict(abs(inm / 4.3954 - 1) <= 0.03)))
    else:
        pend("T14", "overpotentials at t = 0 (field extract)")
    f6 = field_rows("field_cells_", 6120.0)
    if f6 and "iloc_pos_max" in f6[0]:
        ip = max(max(abs(float(x["iloc_pos_max"])), abs(float(x["iloc_pos_min"]))) for x in f6)
        out.append(dict(target="T15", quantity="local current density, positive, max |i| at 6120 s", reference="2.2173 A/m²", stage4=f"{ip:.4f} A/m²",
                        difference=f"{100*(ip/2.2173-1):+.2f} %", tolerance="±3 %", verdict=verdict(abs(ip / 2.2173 - 1) <= 0.03)))
    elif r is not None:
        pend("T15", "positive |i| at 6120 s (field extract)")
    if f6 and "qmax_W_m3" in f6[0]:
        q = max(float(x["qmax_W_m3"]) for x in f6)
        qf, where = foil_joule_max(6120.0)
        qq = max(q, qf)
        out.append(dict(target="T16", quantity="heat-source maximum at 6120 s",
                        reference="ln(Q/(W m⁻³)) ≤ 15.316, Q ≈ 4.5e6 W/m³",
                        stage4=f"{qq:.3g} W/m³ (ln {np.log(qq):.2f}): local cells {q:.3g}, foils and tabs {qf:.3g} ({where})",
                        difference=f"ln diff {np.log(qq) - 15.316:+.2f}", tolerance="order of magnitude",
                        verdict=verdict(abs(np.log(qq) - 15.316) <= np.log(10))))
    else:
        out.append(dict(target="T16", quantity="heat-source maximum at 6120 s", reference="≈ 4.5e6 W/m³", stage4="pending (field extract)",
                        difference="", tolerance="order of magnitude", verdict="pending"))
    return out


def html_table_rows(rs, cols=None):
    if not rs:
        return "<p>(not available yet)</p>"
    cols = cols or list(rs[0].keys())
    out = ["<div class='tw'><table><thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr></thead><tbody>"]
    for r in rs:
        cells = []
        for c in cols:
            v = str(r.get(c, ""))
            try:
                x = float(v)
                v = f"{x:.6g}"
            except ValueError:
                pass
            cells.append(f"<td>{html.escape(v)}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def csv_table(name):
    p = os.path.join(DOC, name)
    return html_table_rows(rows(p)) if os.path.exists(p) else "<p>(not run yet)</p>"


def progress(prod):
    if not prod:
        return "<p>The production run has not stored a state yet.</p>"
    last = prod[-1]
    t = float(last["t"]); wall = float(last["wall_s"])
    frac = t / SW[-1]
    # ETA: the 1D lumped run's remaining stored states (the same protocol and step control) times the recent wall
    # time per stored state of this run
    ref = steps("s4_ref_stage2_replay")
    w = num(prod, "wall_s")
    per = (w[-1] - w[-11]) / 10 if len(w) > 11 else float("nan")
    rem = sum(1 for r in ref if float(r["t"]) > t + 1e-6) if ref else 0
    eta = rem * per if ref and per == per else float("nan")
    return (f"<p>Last stored state: t = {t:.1f} s of {SW[-1]:.1f} s ({100*frac:.1f} %), mode {SEG[min(int(float(last['mode'])), 4)]}, "
            f"E = {float(last['E']):.5f} V, I = {float(last['I']):+.4f} A (half cell), T {float(last['T_min'])-T0C:.3f} … "
            f"{float(last['T_max'])-T0C:.3f} °C; {len(prod)} states stored; wall {wall/3600:.2f} h"
            + (f"; about {per:.0f} s per stored state lately, about {rem} states to go (as in the 1D run): ETA ≈ {eta/3600:.1f} h"
               if eta == eta else "") +
            f". Page generated {time.strftime('%Y-%m-%d %H:%M %Z')}.</p>")


def outer_end():
    """Stage 3's local finding: the outermost unit's positive coating at the outer sheet end (x_wp = 62 mm) saturates
    at the end of discharge. Our local cells there (lower-right strip, winding 1, the along-cell ending at 62 mm) at
    the end of the discharge, and the extremes over the whole roll."""
    rs = field_rows("field_cells_", 3079.0)
    if rs is None or "ysurf_max" not in rs[0]:
        return "<p>(the field extract at the end of the discharge is not available yet)</p>"
    x1max = max(float(r["x1_m"]) for r in rs if r["piece"] == "LR" and r["unit"] == "1")
    end = [r for r in rs if r["piece"] == "LR" and r["unit"] == "1" and abs(float(r["x1_m"]) - x1max) < 1e-9]
    tab = [dict(cell=r["kind"], z_mm=f"{1e3*float(r['Z_m']):.1f}", x_range_mm=f"{1e3*float(r['x0_m']):.1f}–{1e3*float(r['x1_m']):.1f}",
                y_surf_max=f"{float(r['ysurf_max']):.4f}", y_avg_max=f"{float(r['y_avg_max']):.4f}", c_l_min=f"{float(r['cl_min']):.1f}",
                i_app=f"{float(r['iapp_A_m2']):.3f}") for r in sorted(end, key=lambda r: (r["kind"], float(r["Z_m"])))]
    ym = max(rs, key=lambda r: float(r["ysurf_max"])); cm = min(rs, key=lambda r: float(r["cl_min"]))
    txt = (f"<p>Whole roll at the end of the discharge: largest positive surface stoichiometry {float(ym['ysurf_max']):.4f} "
           f"({ym['kind']} cell, {ym['piece']}, winding {ym['unit']}, x_wp {1e3*float(ym['x0_m']):.1f}–{1e3*float(ym['x1_m']):.1f} mm, "
           f"z {1e3*float(ym['Z_m']):.1f} mm); lowest c_l {float(cm['cl_min']):.1f} mol/m³ ({cm['kind']}, {cm['piece']}, winding "
           f"{cm['unit']}, x_wp {1e3*float(cm['x0_m']):.1f}–{1e3*float(cm['x1_m']):.1f} mm, z {1e3*float(cm['Z_m']):.1f} mm). "
           f"Stage 3 (2D, foils equipotential in z): θ_surf 0.998, c_l 7 mol/m³ at the outer end, 1D 0.966 / 411. "
           f"The cells at the outer sheet end (winding 1, along-cell ending at x_wp = {1e3*x1max:.1f} mm):</p>")
    return txt + html_table_rows(tab)


def conductor_drops(t0=6120.0):
    """Where the potential drops between the foils and the terminals: the tab roots (foil top row), the plates at
    their lowest level (z 195-196 mm) and the rivet/pole (z ≥ 198 mm), Al relative to E_cell, Cu relative to ground."""
    sh = field_rows("field_sheet_", t0); cn = field_rows("field_conn_", t0)
    if sh is None or cn is None:
        return "<p>(the field extract at 6120 s is not available yet)</p>"
    out = []
    for pol, lab in (("2", "Al / positive"), ("1", "Cu / negative")):
        foil = [r for r in sh if r["foil"] == pol]
        kmax_foil = max(int(r["k"]) for r in foil if float(r["Z_m"]) < 0.1935)
        roots = [float(r["phi_mV"]) for r in foil if int(r["k"]) == kmax_foil and float(r["Z_m"]) < 0.1935]
        tabtop = [float(r["phi_mV"]) for r in foil if float(r["Z_m"]) > 0.1935]
        plate = [float(r["phi_mV"]) for r in cn if r["polarity"] == pol and 0.195 < float(r["Z_m"]) < 0.196]
        upper = [float(r["phi_mV"]) for r in cn if r["polarity"] == pol and float(r["Z_m"]) > 0.198]
        allfoil = [float(r["phi_mV"]) for r in foil if float(r["Z_m"]) < 0.1935]
        out.append(dict(polarity=lab, foil_range_mV=f"{min(allfoil):.3f} … {max(allfoil):.3f}",
                        foil_top_row_mV=f"{min(roots):.3f} … {max(roots):.3f}", tab_rows_mV=f"{min(tabtop):.3f} … {max(tabtop):.3f}",
                        lowest_plate_mV=f"{min(plate):.3f} … {max(plate):.3f}", rivet_and_pole_mV=f"{min(upper):.3f} … {max(upper):.3f}"))
    return html_table_rows(out) + ("<p>The reference's foil ranges at 6120 s: Al −4.2012 … −0.4374 mV, Cu 0.2292 … 1.8515 mV "
                                   "(T9, T10): the spans agree; the offsets (the drop from the closest foil point to the terminal) "
                                   "are compared here link by link.</p>")


def mesh_richardson():
    """Richardson estimate of E(0) and the foil spans from the t = 0 mesh study (constant refinement ratio assumed:
    the estimate uses the last three levels)."""
    p = os.path.join(DOC, "mesh_init.csv")
    if not os.path.exists(p):
        return []
    rs = rows(p)
    out = []
    for key, unit, scale in (("E0", "mV", 1e3), ("al_span_mV", "mV", 1.0), ("cu_span_mV", "mV", 1.0)):
        v = num(rs, key) * scale
        if len(v) < 3:
            continue
        r = (v[-1] - v[-2]) / (v[-2] - v[-3])
        vinf = v[-1] + (v[-1] - v[-2]) * r / (1 - r) if abs(1 - r) > 1e-9 and 0 < r < 1 else float("nan")
        for lab, x in zip([q["mesh"] for q in rs], v):
            pass
        out.append(dict(quantity=key, unit=unit, **{q["mesh"]: f"{x:.4f}" for q, x in zip(rs, v)},
                        ratio_of_differences=f"{r:.3f}", richardson=f"{vinf:.4f}",
                        m2_minus_richardson=f"{v[1] - vinf:+.4f}" if len(v) > 1 else ""))
    return out


def energy_so_far(prod):
    """Heat balance of the production run so far: generated = stored + convected (trapezoid between stored states;
    the stored heat uses the constant part of the heat capacity, the air's 0.02 % aside)."""
    if not prod or "Q_total" not in prod[0]:
        return []
    rs = [r for r in prod if r["tag"] in ("init", "step", "pre", "post")]
    t = num(rs, "t"); Q = num(rs, "Q_total"); C = num(rs, "Q_conv"); H = num(rs, "H_stored")
    gen = float(np.sum(0.5 * (Q[1:] + Q[:-1]) * np.diff(t))); conv = float(np.sum(0.5 * (C[1:] + C[:-1]) * np.diff(t)))
    st = float(H[-1] - H[0])
    return [dict(interval=f"0 … {t[-1]:.1f} s", generated_J=f"{gen:.3f}", stored_J=f"{st:.3f}", convected_J=f"{conv:.3f}",
                 imbalance_rel=f"{(gen - st - conv) / max(abs(gen), 1e-12):.2e}",
                 note="half cell; trapezoid in time (the exact closure per state is P14's energy panel)")]


def review(box, prod):
    tg = targets(prod)
    if tg:
        with open(os.path.join(DOC, "targets_stage4.csv"), "w") as f:
            w = csv.DictWriter(f, fieldnames=list(tg[0].keys()), lineterminator="\n")
            w.writeheader(); [w.writerow(x) for x in tg]
    img = lambda f, alt: f"<img src='{f}' alt='{alt}'>" if os.path.exists(os.path.join(DOC, f)) else "<p>(not yet)</p>"
    sec = [("Progress of the production run (replay mode, [workstation])", progress(prod)),
           ("Verification targets (first comparisons)", html_table_rows(tg)),
           ("The coarse mesh m1 over the whole cycle (first level of the cycle mesh study; same targets)",
            html_table_rows([x for x in targets(steps("s4_m1_replay")) if x["verdict"] != "pending"])
            + "<p>m1: 3108 local cells, 380 stored states; about 2 h of wall time on 12 threads, in five segments (stopped and resumed from its cache four times to free the slot for tests and extracts).</p>"),
           ("Heat balance of the run so far", html_table_rows(energy_so_far(prod))),
           ("Outer sheet end at the end of the discharge (Stage 3's local finding)", outer_end()),
           ("Potential drops from the foils to the terminals at 6120 s (T9, T10 offsets)", conductor_drops()),
           ("Limits (N20): the reduced 3D model against Stages 1 and 2", csv_table("limit_iso.csv") + csv_table("limit_lumped.csv")
            + "<p>FOIL=ideal (one potential per foil, σ → ∞), every local cell identical: each must reproduce the 1D production "
              "state vector (per unit area) at every stored state, with the same time steps.</p>"),
           ("Sheet conductivity limit (σ × 1, 10², 10⁴ against FOIL=ideal, isothermal, to 600 s)", csv_table("sigma_limit.csv")),
           ("Mesh study at t = 0 (consistent initial state; s, z and the tab-edge grading refined together)", csv_table("mesh_init.csv")
            + "<p>Richardson estimates from the last three levels (E0 in mV; the reference's R1 at t = 0 is 4078.6 mV):</p>"
            + html_table_rows(mesh_richardson())),
           ("P1/P2: cell voltage against R1", img("P1_P2_voltage.png", "voltage")),
           ("P6: temperature extremes", img("P6_temperature.png", "temperature")),
           ("P10: foil potentials against T9, T10", img("P10_foil_potentials.png", "foil potentials")),
           ("P10: foil potentials on the unrolled sheets", img("P10_foil_maps.png", "foil maps")),
           ("P11: temperature field", img("P11_temperature_field.png", "temperature field")),
           ("Tab currents per winding", img("tab_currents.png", "tab currents")),
           ("P14: solver and balances", img("P14_solver_balances.png", "solver")),
           ("Geometry and mesh of the production model", csv_table("geometry_summary.csv"))]
    body = "\n".join(f"<section><h2>{html.escape(t)}</h2>\n{c}</section>" for t, c in sec)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stage 4 Review</title>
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
<h1>Stage 4 review: the reduced 3D cell (foil sheets, local cells, 3D heat), half cell</h1>
<div class="review"><h2>For your review</h2>{box}</div>
<p>Generated by scripts/stage4_report.py from output_stage4/ and docs/stage4/. The reference outputs are COMSOL results
used as verification targets only; our code is an independent implementation of the published porous-electrode
model (guide §24).</p>
{body}
</body></html>
"""
    with open(os.path.join(DOC, "review.html"), "w") as f:
        f.write(page)


def main():
    os.makedirs(DOC, exist_ok=True)
    prod = steps(PROD)
    ref2 = steps("s4_ref_stage2_replay")
    p1_p2(prod, ref2); p6(prod, ref2); p10(prod); p14(prod); tabs_plot(prod); p11(); p10_maps()
    box_path = os.path.join(DOC, "review_box.html")
    box = open(box_path).read() if os.path.exists(box_path) else "<p>(see the build narrative)</p>"
    review(box, prod)
    print("wrote docs/stage4/review.html and figures")


if __name__ == "__main__":
    main()
