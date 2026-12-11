"""Flame A diagnosis, item 2: dissociation as a bound (no model run).

Adiabatic temperature across the mixture fraction Z for
  (a) complete combustion as the model has it (the Burke-Schumann state of guide sec. 4.6: CO -> CO2, H2 -> H2O), and
  (b) chemical equilibrium at the adiabatic-mixing enthalpy and p = 1 atm, with two species sets:
      six  = the model's species (CO, O2, CO2, H2, H2O, N2), from data/tables/nasa9_coefficients.csv alone;
      nine = the six plus the radicals OH, H, O (docs/flameA_diagnosis/nasa9_radicals.csv, the same NASA source, checked here).
Three oxidizer streams: the reference coflow (Y_O2 = 0.21 by mass, the seeds of 1e-5), COFLOW_O2 = :air (0.233, the seeds),
and the experiment's coflow as the TNF data reduction specified it (SANDchnDoc11 Table 2 p. 2: Y_H = 7.7e-4 as H2O,
Y_O = 0.2356, balance N2, at 290 K, p. 2), which defines the data's Z (Z_st = 0.295, p. 5). Fuel: 40/30/30 CO/H2/N2 by mole
at 292 K (data/parameters.csv). Nothing is fitted; nothing here is read by the model.

Checks before anything is reported: each NASA record continuous at 1000 K (cp, H, S) and H(298.15 K) equal to its heat of
formation; the complete-combustion T_ad at Z_st reproduces data/derived_quantities.csv (the model's own Stage-0 values);
each equilibrium state closes its element balances and its enthalpy.

    python3 -I plots/flameA_equilibrium.py          (writes docs/flameA_diagnosis/equilibrium.csv, equilibrium_summary.csv)
"""
import csv
import os

import numpy as np
from scipy.optimize import brentq

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "docs", "flameA_diagnosis")
R = 8.314510                  # J/(mol K): R_NASA, the gas constant of the NASA fits (data/parameters.csv row R_NASA; read and checked in main)
P = 101325.0                  # Pa, data/parameters.csv p_ref
P0 = 1.0e5                    # Pa, NASA standard-state pressure (data/tables/nasa9_coefficients.csv header)
ELEMS = ["C", "H", "O", "N"]
COMP = {"CO": (1, 0, 1, 0), "O2": (0, 0, 2, 0), "CO2": (1, 0, 2, 0), "H2": (0, 2, 0, 0), "H2O": (0, 2, 1, 0),
        "N2": (0, 0, 0, 2), "OH": (0, 1, 1, 0), "H": (0, 1, 0, 0), "O": (0, 0, 1, 0)}
SIX = ["CO", "O2", "CO2", "H2", "H2O", "N2"]
NINE = SIX + ["OH", "H", "O"]


def read_rows(path):
    with open(path) as f:
        rows = list(csv.reader(ln for ln in f if not ln.startswith("#") and ln.strip()))
    hdr = rows[0]
    return [dict(zip(hdr, r)) for r in rows[1:]]


def params():
    p = {}
    for r in read_rows(os.path.join(ROOT, "data", "parameters.csv")):
        try:
            p[r["id"]] = float(r["value"])
        except (KeyError, ValueError):
            pass
    return p


class Thermo:
    def __init__(self):
        self.rec = {}
        for path in (os.path.join(ROOT, "data", "tables", "nasa9_coefficients.csv"), os.path.join(OUT, "nasa9_radicals.csv")):
            for r in read_rows(path):
                s = r["species"]
                a = np.array([float(r[k]) for k in ("a1", "a2", "a3", "a4", "a5", "a6", "a7", "b1", "b2")])
                self.rec.setdefault(s, {"M": float(r["M_g_mol"]) * 1e-3, "hf": float(r["dHf298_J_mol"]), "iv": []})
                self.rec[s]["iv"].append((float(r["Tlo_K"]), float(r["Thi_K"]), a))

    def _a(self, s, T, side=None):
        iv = self.rec[s]["iv"]
        if side == "lo":
            return iv[0][2]
        if side == "hi":
            return iv[1][2]
        return iv[0][2] if T < 1000.0 else iv[1][2]

    def cp_R(self, s, T, side=None):
        a = self._a(s, T, side)
        return a[0] / T**2 + a[1] / T + a[2] + a[3] * T + a[4] * T**2 + a[5] * T**3 + a[6] * T**4

    def h_RT(self, s, T, side=None):
        a = self._a(s, T, side)
        return (-a[0] / T**2 + a[1] * np.log(T) / T + a[2] + a[3] * T / 2 + a[4] * T**2 / 3 + a[5] * T**3 / 4
                + a[6] * T**4 / 5 + a[7] / T)

    def s_R(self, s, T, side=None):
        a = self._a(s, T, side)
        return (-a[0] / T**2 / 2 - a[1] / T + a[2] * np.log(T) + a[3] * T + a[4] * T**2 / 2 + a[5] * T**3 / 3
                + a[6] * T**4 / 4 + a[8])

    def H(self, s, T):                     # J/mol
        return self.h_RT(s, T) * R * T

    def g_RT(self, s, T):                  # standard-state Gibbs energy / RT
        return self.h_RT(s, T) - self.s_R(s, T)

    def M(self, s):
        return self.rec[s]["M"]

    def check(self):
        rows = []
        for s in self.rec:
            jc = abs(self.cp_R(s, 1000.0, "lo") - self.cp_R(s, 1000.0, "hi")) / self.cp_R(s, 1000.0, "hi")
            jh = abs(self.h_RT(s, 1000.0, "lo") - self.h_RT(s, 1000.0, "hi")) * R * 1000.0          # J/mol
            js = abs(self.s_R(s, 1000.0, "lo") - self.s_R(s, 1000.0, "hi")) * R                    # J/(mol K)
            dh = abs(self.h_RT(s, 298.15) * R * 298.15 - self.rec[s]["hf"])                       # J/mol
            ok = jc < 1e-4 and jh < 1.0 and js < 1e-2 and dh < 1.0
            rows.append((s, jc, jh, js, dh, ok))
        return rows


TH = Thermo()


def mass_to_moles(Y):                      # mol/kg of each species
    return {s: Y.get(s, 0.0) / TH.M(s) for s in Y}


def h_mass(Y, T):                          # J/kg
    return sum(Y[s] / TH.M(s) * TH.H(s, T) for s in Y if Y[s] != 0.0)


def elem_moles(Y):                         # mol of atoms per kg, order C H O N
    b = np.zeros(4)
    for s, y in Y.items():
        b += np.array(COMP[s]) * y / TH.M(s)
    return b


def mix(Yf, Yo, Z):
    keys = set(Yf) | set(Yo)
    return {s: Z * Yf.get(s, 0.0) + (1 - Z) * Yo.get(s, 0.0) for s in keys}


def bilger_beta(Y):
    WC = TH.M("CO2") - TH.M("O2")
    WH = TH.M("H2") / 2
    WO = TH.M("O2") / 2
    b = elem_moles(Y)                      # mol/kg; element mass fractions Y_e = b_e W_e
    return 2 * b[0] * WC / WC + b[1] * WH / (2 * WH) - b[2] * WO / WO


def streams(P):
    xf = {"CO": P["x_fuel_CO"], "H2": P["x_fuel_H2"], "N2": P["x_fuel_N2"]}
    Mf = sum(x * TH.M(s) for s, x in xf.items())
    Yf = {s: x * TH.M(s) / Mf for s, x in xf.items()}
    seed = P["Y_seed_cf"]

    def seeded(yo2):
        Y = {"CO": seed, "CO2": seed, "H2": seed, "H2O": seed, "O2": yo2}
        Y["N2"] = 1.0 - sum(Y.values())
        return Y

    # the experiment's coflow as the data reduction specified it (SANDchnDoc11 Table 2): Y_H as H2O, the rest of Y_O as O2
    YH, YO = P["TNF_YH_cf"], P["TNF_YO_cf"]
    yh2o = YH * TH.M("H2O") / TH.M("H2")
    yo_in_h2o = yh2o - YH
    Ytnf = {"H2O": yh2o, "O2": YO - yo_in_h2o}
    Ytnf["N2"] = 1.0 - Ytnf["H2O"] - Ytnf["O2"]
    T0 = P["T0"]
    return Yf, {
        "reference": (seeded(P["Y_O2_cf"]), T0, "coflow Y_O2 = 0.21 (the model, seeds 1e-5), 292 K"),
        "air": (seeded(P["Y_O2_air"]), T0, "COFLOW_O2 = :air, Y_O2 = 0.233 (seeds 1e-5), 292 K"),
        "tnf": (Ytnf, P["TNF_Tcf"], "the experiment's coflow (SANDchnDoc11 Table 2: humid, Y_O = 0.2356), 290 K"),
    }


def z_st(Yf, Yo):
    bf, bo = bilger_beta(Yf), bilger_beta(Yo)
    return -bo / (bf - bo)


def complete_state(Yf, Yo, Z, Zst):
    """The model's Burke-Schumann state (guide sec. 4.6): linear in Z on each side of Z_st."""
    Ym = mix(Yf, Yo, Zst)
    n = mass_to_moles(Ym)
    st = dict(Ym)
    for s in ("CO2", "H2O", "CO", "H2", "O2"):
        st.setdefault(s, 0.0)
    # all CO -> CO2, all H2 -> H2O, O2 to zero by the definition of Z_st
    st["CO2"] = (n.get("CO2", 0) + n.get("CO", 0)) * TH.M("CO2")
    st["H2O"] = (n.get("H2O", 0) + n.get("H2", 0)) * TH.M("H2O")
    st["O2"] = (n.get("O2", 0) - 0.5 * n.get("CO", 0) - 0.5 * n.get("H2", 0)) * TH.M("O2")
    st["CO"] = 0.0
    st["H2"] = 0.0
    keys = set(Yf) | set(Yo) | set(st)
    if Z <= Zst:
        return {s: Yo.get(s, 0.0) + Z / Zst * (st.get(s, 0.0) - Yo.get(s, 0.0)) for s in keys}, st["O2"]
    return {s: st.get(s, 0.0) + (Z - Zst) / (1 - Zst) * (Yf.get(s, 0.0) - st.get(s, 0.0)) for s in keys}, st["O2"]


def T_from_h(Y, h, Tg=1500.0):
    f = lambda T: h_mass(Y, T) - h
    return brentq(f, 200.0, 5000.0, xtol=1e-10, rtol=1e-14)


def equilibrium_TP(b, T, species, guess=None):
    """Equilibrium at (T, p) for the element totals b (mol/kg): moles per kg.

    Minimum of G subject to A n = b. For a fixed total N the element potentials pi minimise the strictly convex dual
    f(pi) = sum_j exp(-g_j + ln N + a_j . pi) - pi . b, whose minimiser gives n_j = exp(-g_j + ln N + a_j . pi) with A n = b
    (g_j = g_j^0/RT + ln(p/p0)); Newton with an Armijo line search, started from the basis species of a guess composition.
    N is then the root of ln(sum_j n_j) - ln N, monotone in ln N and bracketed by the totals of atoms (Brent). The root makes
    ln(n_j/N) the ideal-gas term, so n is the equilibrium. Species containing an element absent from b are dropped.
    """
    A = np.array([COMP[s] for s in species], dtype=float).T          # 4 x ns
    act = b > 0
    keep = np.all(A[~act] == 0, axis=0)
    sp = [s for s, k in zip(species, keep) if k]
    A_ = A[act][:, keep]
    b_ = b[act]
    m = A_.shape[0]
    gj = np.array([TH.g_RT(s, T) for s in sp]) + np.log(P / P0)
    n0 = np.array([(guess or {}).get(s, 0.0) for s in sp])
    n0 = np.maximum(n0, 1e-8 * n0.sum())                 # every species present in the start (a floor, not a bound)
    basis = []
    for j in np.argsort(-n0):
        if np.linalg.matrix_rank(A_[:, basis + [j]]) == len(basis) + 1:
            basis.append(j)
        if len(basis) == m:
            break
    pi0 = np.linalg.solve(A_[:, basis].T, np.log(n0[basis] / n0.sum()) + gj[basis])
    state = {"pi": pi0}

    def inner(lnN):
        try:
            return inner_from(lnN, state["pi"])
        except RuntimeError:
            return inner_from(lnN, pi0 + (np.log(n0.sum()) - lnN) * 0.0)

    def inner_from(lnN, pi):
        # damped Newton (Boyd and Vandenberghe, sec. 9.5): backtracking on f while the Newton decrement is large,
        # full steps once it is small; stop at an element residual of 1e-12 or a decrement at round-off
        c = -gj + lnN
        f = lambda q: np.sum(np.exp(np.minimum(c + A_.T @ q, 700.0))) - q @ b_
        for it in range(500):
            n = np.exp(np.minimum(c + A_.T @ pi, 700.0))
            grad = A_ @ n - b_
            if np.max(np.abs(grad) / b_) < 1e-12:
                break
            d = -np.linalg.lstsq((A_ * n) @ A_.T, grad, rcond=1e-15)[0]
            dec = -(grad @ d)
            if dec < 1e-26 and np.max(np.abs(grad) / b_) < 1e-9:
                break
            lam = 1.0
            if dec > 1e-2:
                f0 = f(pi)
                while f(pi + lam * d) > f0 - 0.25 * lam * dec and lam > 1e-10:
                    lam *= 0.5
            pi = pi + lam * d
        else:
            raise RuntimeError(f"equilibrium (element potentials) not converged at T = {T}")
        state["pi"] = pi
        return n

    natoms = A_.sum(axis=0)
    lo, hi = np.log(b_.sum() / natoms.max()) - 1e-3, np.log(b_.sum() / natoms.min()) + 1e-3
    lnN = brentq(lambda q: np.log(inner(q).sum()) - q, lo, hi, xtol=1e-14, rtol=1e-15)
    n = inner(lnN)
    res = np.max(np.abs(A_ @ n - b_) / b_)
    if res > 1e-10 or abs(np.log(n.sum()) - lnN) > 1e-10:
        raise RuntimeError(f"equilibrium not converged at T = {T}: residual {res:.1e}")
    out = {s: 0.0 for s in species}
    out.update(dict(zip(sp, n)))
    return out, None, res


def h_moles(nm, T):
    return sum(n * TH.H(s, T) for s, n in nm.items())


def equilibrium_adiabatic(Ymix, h, species, Tg, Ystart):
    b = elem_moles(Ymix)
    n0 = {s: Ystart.get(s, 0.0) / TH.M(s) for s in species}
    state = {"guess": n0}

    def f(T):
        try:
            nm, _, _ = equilibrium_TP(b, T, species, state["guess"])     # warm start: the last composition
        except RuntimeError:
            nm, _, _ = equilibrium_TP(b, T, species, n0)
        state["guess"] = nm
        return h_moles(nm, T) - h

    lo, hi = max(280.0, Tg - 300.0), Tg + 100.0
    while f(hi) < 0:
        hi += 100.0
    while f(lo) > 0:
        lo = max(220.0, lo - 200.0)
    T = brentq(f, lo, hi, xtol=1e-9, rtol=1e-14)
    nm, _, res = equilibrium_TP(b, T, species, state["guess"])
    # closure checks: elements and enthalpy
    bel = np.array(sum(np.array(COMP[s], dtype=float) * n for s, n in nm.items()))
    eclose = np.max(np.abs(bel - b) / np.maximum(b, 1e-300) * (b > 0))
    hclose = abs(h_moles(nm, T) - h) / abs(h) if h != 0 else abs(h_moles(nm, T))
    Y = {s: n * TH.M(s) for s, n in nm.items()}
    return T, Y, eclose, hclose


def main():
    os.makedirs(OUT, exist_ok=True)
    P = params()
    chk = TH.check()
    print("NASA records (jump cp rel, H J/mol, S J/mol/K at 1000 K; |H(298.15) - dHf| J/mol):")
    for s, jc, jh, js, dh, ok in chk:
        print(f"  {s:4s} {jc:.1e} {jh:.2e} {js:.1e} {dh:.2e} {'ok' if ok else 'FAIL'}")
    assert all(c[-1] for c in chk), "a NASA record failed its check"

    Yf, cfs = streams(P)
    hf = lambda Tf: h_mass(Yf, Tf)
    # reproduce the model's own T_ad at Z_st (data/derived_quantities.csv) before reporting anything
    dq = {r["name"]: float(r["value"]) for r in read_rows(os.path.join(ROOT, "data", "derived_quantities.csv"))}
    assert R == P["R_NASA"], "R of this script is not the NASA fits' R of data/parameters.csv"
    Tf = P["T0"]
    rows, summ = [], []
    Zgrid = np.unique(np.concatenate([np.linspace(0.0, 1.0, 201), np.linspace(0.20, 0.45, 251)]))
    for tag, (Yo, Tcf, label) in cfs.items():
        Zst = z_st(Yf, Yo)
        hZ = lambda Z: Z * hf(Tf) + (1 - Z) * h_mass(Yo, Tcf)
        Yst, o2chk = complete_state(Yf, Yo, Zst, Zst)
        Tad = T_from_h(Yst, hZ(Zst))
        ref = {"reference": "T_ad_Zst_ref", "air": "T_ad_Zst_air"}.get(tag)
        if ref:
            v = dq[ref]
            print(f"{tag}: Z_st {Zst:.8f}, complete T_ad {Tad:.6f} K; derived_quantities {v:.6f} K (diff {Tad - v:.2e} K)")
            assert abs(Tad - v) < 1e-6, "complete-combustion T_ad does not reproduce the model's Stage-0 value"
        else:
            print(f"{tag}: Z_st {Zst:.6f} (SANDchnDoc11 p. 5 gives 0.295), complete T_ad {Tad:.2f} K")
        Tg6 = Tg9 = 1500.0
        best = {"complete": (0, 0), "eq6": (0, 0), "eq9": (0, 0)}
        for Z in np.concatenate([Zgrid, [Zst]]):
            Yc, _ = complete_state(Yf, Yo, Z, Zst)
            h = hZ(Z)
            Tc = T_from_h(Yc, h)
            Ym = mix(Yf, Yo, Z)
            if 0.0 < Z < 1.0:
                T6, Y6, e6, h6 = equilibrium_adiabatic(Ym, h, SIX, Tc, Yc)
                T9, Y9, e9, h9 = equilibrium_adiabatic(Ym, h, NINE, Tc, Yc)
                assert max(e6, e9) < 1e-9 and max(h6, h9) < 1e-9, (Z, e6, e9, h6, h9)
            else:
                T6 = T9 = Tc
                Y6 = Y9 = {s: Ym.get(s, 0.0) for s in NINE}
            rows.append([tag, f"{Z:.6f}", f"{Tc:.3f}", f"{T6:.3f}", f"{T9:.3f}"]
                        + [f"{Y9.get(s, 0.0):.6e}" for s in NINE] + [f"{Y6.get(s, 0.0):.6e}" for s in SIX])
            for k, T in (("complete", Tc), ("eq6", T6), ("eq9", T9)):
                if T > best[k][1]:
                    best[k] = (Z, T)
            if abs(Z - Zst) < 1e-12:
                atst = (Tc, T6, T9, Y9)
        Tc, T6, T9, Y9 = atst
        print(f"   at Z_st: complete {Tc:.1f} K, equilibrium 6 species {T6:.1f} K, 9 species {T9:.1f} K;"
              f" peaks: complete {best['complete'][1]:.1f} at {best['complete'][0]:.3f}, eq6 {best['eq6'][1]:.1f} at"
              f" {best['eq6'][0]:.3f}, eq9 {best['eq9'][1]:.1f} at {best['eq9'][0]:.3f}")
        print("   equilibrium (9) at Z_st: " + ", ".join(f"{s} {Y9.get(s, 0):.2e}" for s in NINE))
        summ.append([tag, label, f"{Zst:.5f}", f"{Tc:.1f}", f"{T6:.1f}", f"{T9:.1f}", f"{Tc - T6:.1f}", f"{Tc - T9:.1f}",
                     f"{best['complete'][1]:.1f}", f"{best['complete'][0]:.3f}", f"{best['eq6'][1]:.1f}", f"{best['eq6'][0]:.3f}",
                     f"{best['eq9'][1]:.1f}", f"{best['eq9'][0]:.3f}"]
                    + [f"{Y9.get(s, 0.0):.3e}" for s in ("CO", "H2", "O2", "OH", "H", "O")])
    with open(os.path.join(OUT, "equilibrium.csv"), "w", newline="") as f:
        f.write("# Flame A diagnosis, item 2 (plots/flameA_equilibrium.py). Adiabatic mixing of fuel (292 K) and coflow; p = 1 atm.\n"
                "# T_complete: the model's Burke-Schumann state (guide sec. 4.6); T_eq6: equilibrium of the model's six species;\n"
                "# T_eq9: equilibrium with OH, H, O added. Y9_*: the nine-species equilibrium composition; Y6_*: the six-species one.\n")
        w = csv.writer(f)
        w.writerow(["coflow", "Z", "T_complete_K", "T_eq6_K", "T_eq9_K"] + [f"Y9_{s}" for s in NINE] + [f"Y6_{s}" for s in SIX])
        w.writerows(rows)
    with open(os.path.join(OUT, "equilibrium_summary.csv"), "w", newline="") as f:
        f.write("# Flame A diagnosis, item 2. Temperatures at the stream pair's own Z_st, and the peak of each T(Z) with its Z.\n")
        w = csv.writer(f)
        w.writerow(["coflow", "label", "Z_st", "T_complete_at_Zst_K", "T_eq6_at_Zst_K", "T_eq9_at_Zst_K",
                    "dissociation_drop_6_K", "dissociation_drop_9_K", "T_complete_peak_K", "Z_complete_peak",
                    "T_eq6_peak_K", "Z_eq6_peak", "T_eq9_peak_K", "Z_eq9_peak",
                    "Y9_CO_at_Zst", "Y9_H2_at_Zst", "Y9_O2_at_Zst", "Y9_OH_at_Zst", "Y9_H_at_Zst", "Y9_O_at_Zst"])
        w.writerows(summ)
    print("written", os.path.join("docs", "flameA_diagnosis", "equilibrium.csv"), "and equilibrium_summary.csv")


def plot():
    """F2: T(Z) complete against equilibrium for the three oxidizer streams; the measured conditional peaks (item 1) beside them."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from stage0_plots import read, grid, save
    eq = read(os.path.join(OUT, "equilibrium.csv"))
    fig, axs = grid(1, 2, (7.2, 2.8), gridspec_kw={"wspace": 0.3})
    cols = {"reference": "#002855", "air": "#69B3E7", "tnf": "#00857C"}
    labs = {"reference": "coflow 0.21 (model)", "air": "air 0.233", "tnf": "experiment's coflow"}
    for c in ("reference", "air", "tnf"):
        k = np.flatnonzero([x == c for x in eq["coflow"]]); k = k[np.argsort(eq["Z"][k], kind="stable")]
        for ax in axs[0]:
            ax.plot(eq["Z"][k], eq["T_complete_K"][k], color=cols[c], lw=1.0, ls="--")
            ax.plot(eq["Z"][k], eq["T_eq6_K"][k], color=cols[c], lw=1.0, ls=":")
            ax.plot(eq["Z"][k], eq["T_eq9_K"][k], color=cols[c], lw=1.4, label=labs[c])
    cf = os.path.join(OUT, "conditional.csv")
    if os.path.isfile(cf):
        cd = read(cf)
        for ax in axs[0]:
            ax.plot(cd["Z_cond_peak"], cd["T_cond_peak_K"], color="#231F20", marker="o", mfc="white", lw=0, ms=4,
                    label="flame A: peak of <T|Z> at 20, 30, 40, 50 D")
    axs[0, 0].set_xlim(0, 1); axs[0, 0].set_ylim(250, 2500)
    axs[0, 1].set_xlim(0.2, 0.42); axs[0, 1].set_ylim(1800, 2420)
    for ax in axs[0]:
        ax.set_xlabel("Z (mixture fraction of the stream pair)"); ax.set_ylabel("T (K)")
    axs[0, 0].set_title("Complete (dashed), equilibrium 6 (dotted), 9 species (solid)", fontsize=6.5)
    axs[0, 1].set_title("Near Z_st", fontsize=7)
    axs[0, 1].legend(frameon=True, fontsize=5.5, loc="lower center")
    fig.text(0.5, -0.06, "p = 1 atm; fuel 40/30/30 CO/H₂/N₂ at 292 K. NASA/TP-2002-211556 (the six species of data/tables; OH, H, O from "
             "Appendix D pp. 126, 164, 165).", ha="center", fontsize=6, style="italic", color="#37474F")
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    save(fig, "F2_equilibrium", os.path.join(OUT, "figures"))


if __name__ == "__main__":
    import sys
    if "--plot-only" not in sys.argv:
        main()
    plot()
