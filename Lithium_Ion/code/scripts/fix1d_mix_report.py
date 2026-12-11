#!/usr/bin/env python3
"""A Stage-5 run with the approximate heat of mixing (MIXING_HEAT=approx, A27 decided ON 14 October 2026) against R1,
the same run without it, and the 1D prediction; its temperatures against the earlier solve's targets (R2, T12, F11).
Reads a run's r1.csv and thermal.csv (fetched by scripts/remote/fx_fetch_mix.sh into docs/stage5/offset_fix1d/<label>/)
and writes docs/stage5/offset_fix1d/<label>/summary.csv (R1 points after t = 0.5 s) and points.csv (every R1 point up to
the run's end: the run, the no-mixing run and the 1D prediction, for the results page).

  python3 scripts/fix1d_mix_report.py <label>          e.g. half_mix (s5_fx_half_mix), full_mix (s5_fx_full_mix)

Baseline without the heat of mixing: s5_sp_full_pmass_refsteps_20261014-0026 (docs/stage5/offset_fix1d/
s5_sp_full_pmass_refsteps_r1.csv). The 1D prediction: that baseline plus the 1D signature of MIXING_HEAT=approx
(output_fix1d/fx_mix_approx minus fx_pm_ref), as in decomposition.csv. The temperature targets come from an earlier
COMSOL solve without the heat of mixing (guide §29.5): the run is expected to sit above them.
"""
import csv
import math
import os
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
BASE = os.path.join(REPO, "docs", "stage5", "offset_fix1d")
SEG = ["CC discharge", "rest 1", "CC charge", "CV", "rest 2"]


def r1(path):
    with open(path) as f:
        return [(float(r["t_s"]), float(r["diff_mV"]), int(r["segment"])) for r in csv.DictReader(f)]


def stats(v):
    if not v:
        return float("nan"), float("nan"), 0
    return sum(v) / len(v), math.sqrt(sum(x * x for x in v) / len(v)), len(v)


def main(label):
    d = os.path.join(BASE, label)
    run = r1(os.path.join(d, "r1.csv"))
    base = r1(os.path.join(BASE, "s5_sp_full_pmass_refsteps_r1.csv"))
    pm = r1(os.path.join(REPO, "output_fix1d", "fx_pm_ref", "r1.csv"))
    mx = r1(os.path.join(REPO, "output_fix1d", "fx_mix_approx", "r1.csv"))
    pred = [(t, e + (a[1] - b[1]), s) for (t, e, s), a, b in zip(base, mx, pm)]
    tmax = max(t for t, e, s in run)
    out = []
    for name, rows in (("run", run), ("no mixing (s5_sp_full_pmass_refsteps)", base), ("1D prediction", pred)):
        sel = [(t, e, s) for t, e, s in rows if t <= tmax + 1e-6 and t > 0.5]
        for k, sg in enumerate(SEG, start=1):
            m, r, n = stats([e for t, e, s in sel if s == k])
            if n:
                out.append((name, sg, n, m, r))
    th = []
    with open(os.path.join(d, "thermal.csv")) as f:
        th = [r for r in csv.DictReader(f)]
    at6120 = [r for r in th if abs(float(r["t"]) - 6120.0) < 1e-6]
    with open(os.path.join(d, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"# {label}: against R1 (mV) up to t = {tmax:.1f} s, the run beside the no-mixing run and the 1D prediction"])
        w.writerow(["series", "segment", "points", "mean_mV", "rms_mV"])
        for row in out:
            w.writerow([row[0], row[1], row[2], f"{row[3]:.3f}", f"{row[4]:.3f}"])
        w.writerow([])
        w.writerow(["# temperatures (degC); targets R2/T12 are from an earlier COMSOL solve without the heat of mixing"])
        w.writerow(["quantity", "run", "target", "", ""])
        if at6120:
            r = at6120[-1]
            w.writerow(["T_min at 6120 s", f"{float(r['T_min']) - 273.15:.3f}", "28.342 (R2), 27.688 (T12 surface)", "", ""])
            w.writerow(["T_max at 6120 s", f"{float(r['T_max']) - 273.15:.3f}", "30.422 (R2), 30.479 (T12)", "", ""])
        last = th[-1] if th else None
        if last:
            w.writerow([f"T_max at the last state (t = {float(last['t']):.1f} s)", f"{float(last['T_max']) - 273.15:.3f}", "", "", ""])
    # every R1 point (t = 0 included, as run_stage5.jl's own R1 line), for the results page
    with open(os.path.join(d, "points.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "segment", "run_mV", "no_mixing_mV", "pred_1d_mV"])
        for (t, e, s), (tb, eb, sb), (tp, ep, sp) in zip(run, base, pred):
            if abs(t - tb) > 1e-6 or abs(t - tp) > 1e-6 or s != sb:
                raise SystemExit(f"R1 rows differ at t = {t} / {tb} / {tp}")
            w.writerow([f"{t:.6f}", s, f"{e:.6f}", f"{eb:.6f}", f"{ep:.6f}"])
    for row in out:
        print(f"{row[0]:40s} {row[1]:13s} n={row[2]:3d} mean {row[3]:7.3f} rms {row[4]:6.3f}")
    if at6120:
        r = at6120[-1]
        print(f"T at 6120 s: {float(r['T_min']) - 273.15:.3f} .. {float(r['T_max']) - 273.15:.3f} degC (R2 28.342 .. 30.422)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full_mix")
