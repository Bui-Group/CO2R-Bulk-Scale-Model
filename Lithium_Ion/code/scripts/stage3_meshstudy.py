"""
Stage 3 mesh study (guide 14.5 task 7, N17; sub-stage 3M gates G3M-2 and G3M-3 in 2D), from the runs of
`scripts/run_stage3.jl study:<key>` (N_r = 10):

    python3 scripts/stage3_meshstudy.py      # writes docs/stage3/mesh_study.csv and docs/stage3/mesh_study_gates.csv

Outputs per mesh: unknowns; E_cell RMS against R1 in the CC segments; E(0); local SOC extremes at 6120 s; the outer
sheet end at 3060 s (θ_surf maximum, c_l minimum of unit 1's positive coating). The reference value of each output is
Richardson-extrapolated from our three structured meshes (st1, st2, st3: count, grading, along-sheet size, chord
parts and core cells refined together); each mesh's error is its distance from it.
G3M-2: our st2 and the decoded mesh (dec0) agree within dec0's own discretisation error (|st2 − dec0| ≤ |dec0 − ref|).
G3M-3: (a) one of our meshes reaches dec0's error with at most half its unknowns, or (b) has an error at least 2×
smaller with unknowns within ±10 % of dec0's.
"""
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output_stage3")
DOC = os.path.join(ROOT, "docs", "stage3")
X0, Y0 = 0.0875, 0.01325
KEYS = ["dec0", "dec1", "st1", "st2", "st3"]


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def outputs(key):
    d = os.path.join(OUT, f"s3_study_{key}_Nr10")
    if not os.path.exists(os.path.join(d, "r1.csv")):
        return None
    r1 = rows(os.path.join(d, "r1.csv"))
    out = {}
    for s, name in ((1, "rms_cc_dch_mV"), (3, "rms_cc_ch_mV")):
        dd = [float(r["diff_mV"]) for r in r1 if int(r["segment"]) == s]
        out[name] = float(np.sqrt(np.mean(np.square(dd))))
    st = [r for r in rows(os.path.join(d, "steps.csv")) if r["tag"] == "init"]
    out["E0_mV"] = 1e3 * float(st[0]["E"])
    man = open(os.path.join(d, "manifest.toml")).read()
    out["unknowns"] = int(man.split("unknowns = ")[1].split()[0])
    fs = rows(os.path.join(d, "fields.csv"))
    at = {}
    for r in fs:
        at.setdefault(float(r["t_s"]), []).append(r)
    for k, name in ((1, "neg"), (2, "pos")):
        ta = np.array([float(r["theta_avg"]) for r in at[6120.0] if int(r["electrode"]) == k])
        out[f"soc_{name}_min_6120"] = float(ta.min()); out[f"soc_{name}_max_6120"] = float(ta.max())
    e = [r for r in at[3060.0] if int(r["electrode"]) == 2 and (Y0 - float(r["y"])) * 1e3 < 0.8
         and 50 < (X0 - float(r["x"])) * 1e3 < 62.0001]
    out["end_theta_surf_max_3060"] = max(float(r["theta_surf"]) for r in e)
    out["end_c_l_min_3060"] = min(float(r["c_l"]) for r in e)
    return out


def richardson(f1, f2, f3, r=2.0):
    """Three levels refined by r: the extrapolated value and the observed order (None if not monotone)."""
    d1, d2 = f2 - f1, f3 - f2
    if d1 == 0 or d2 == 0 or d1 * d2 < 0:
        return f3, None
    p = np.log(abs(d1 / d2)) / np.log(r)
    return f3 + d2 / (r ** p - 1), p


def main():
    res = {k: outputs(k) for k in KEYS}
    have = [k for k in KEYS if res[k] is not None]
    if not have:
        print("no study runs yet"); return
    names = [n for n in res[have[0]] if n != "unknowns"]
    table = []
    for k in have:
        table.append(dict(mesh=k, **res[k]))
    gates = []
    if all(res[k] is not None for k in ("st1", "st2", "st3")):
        for n in names:
            ref, p = richardson(res["st1"][n], res["st2"][n], res["st3"][n])
            row = dict(output=n, reference=ref, order=p if p is not None else float("nan"))
            for k in have:
                row[f"err_{k}"] = abs(res[k][n] - ref)
            if res.get("dec0") is not None:
                row["G3M2_st2_vs_dec0"] = abs(res["st2"][n] - res["dec0"][n])
                row["G3M2_pass"] = row["G3M2_st2_vs_dec0"] <= row["err_dec0"]
                ndec = res["dec0"]["unknowns"]
                a = any(row[f"err_{k}"] <= row["err_dec0"] and res[k]["unknowns"] <= 0.5 * ndec for k in ("st1", "st2", "st3"))
                b = any(row[f"err_{k}"] <= 0.5 * row["err_dec0"] and abs(res[k]["unknowns"] / ndec - 1) <= 0.1
                        for k in ("st1", "st2", "st3"))
                row["G3M3_a"] = a; row["G3M3_b"] = b
            gates.append(row)
    for name, recs in (("mesh_study.csv", table), ("mesh_study_gates.csv", gates)):
        if not recs:
            continue
        keys = list(dict.fromkeys(k for r in recs for k in r))
        with open(os.path.join(DOC, name), "w", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            w.writeheader()
            for r in recs:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in table + gates:
        print(r)


if __name__ == "__main__":
    main()
