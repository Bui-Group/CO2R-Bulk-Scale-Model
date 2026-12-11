"""
Stage 3: the outer sheet end of roll 1 (x_wp = 62 mm) and the local SOC ranges at 6120 s against T13.

    python3 scripts/stage3_edge.py      # writes docs/stage3/outer_end.csv and docs/stage3/t13_local_soc.csv

At the outer sheet end, unit 1's layers stop while unit 2's negative coating continues to x_wp = 75 mm with no positive
coating under it. In the full cross-section that unpaired negative coating discharges through the electrolyte into
the last millimetres of unit 1's positive coating (in-plane transport); in the reduced model (transport only through
the thickness) the same imbalance falls on the end node alone, because the end node's control volume is half an
interior one while the negative node above it is a full one. The profile along unit 1's positive coating shows both.
"""
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output_stage3")
DOC = os.path.join(ROOT, "docs", "stage3")
X0, Y0 = 0.0875, 0.01325
T13 = {"negative": (0.33176, 0.59282), "positive": (0.16455, 0.42543)}      # docs/pptx/verification_targets.md


def fields(run, t):
    with open(os.path.join(OUT, run, "fields.csv")) as f:
        return [r for r in csv.DictReader(f) if float(r["t_s"]) == t]


def main():
    rows = []
    for run, lab in (("s3_xsec_full_replay", "full"), ("s3_xsec_reduced_replay", "reduced")):
        for t in (3060.0, 6120.0):
            rs = fields(run, t)
            xw = np.array([(X0 - float(r["x"])) * 1e3 for r in rs]); yw = np.array([(Y0 - float(r["y"])) * 1e3 for r in rs])
            el = np.array([int(r["electrode"]) for r in rs])
            ta = np.array([float(r["theta_avg"]) for r in rs]); ts = np.array([float(r["theta_surf"]) for r in rs])
            cl = np.array([float(r["c_l"]) for r in rs])
            sel = (el == 2) & (yw < 0.80) & (xw > 50) & (xw < 62.0001)          # unit 1's positive coatings, lower right
            for x in sorted(set(np.round(xw[sel], 2))):
                s = sel & (np.abs(xw - x) < 0.006)
                rows.append(dict(model=lab, t_s=t, x_wp_mm=x, theta_avg=float(np.mean(ta[s])), theta_surf_max=float(np.max(ts[s])),
                                 c_l_min=float(np.min(cl[s]))))
    with open(os.path.join(DOC, "outer_end.csv"), "w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    out = []
    for run, lab in (("s3_xsec_full_replay", "full"), ("s3_xsec_reduced_replay", "reduced")):
        rs = fields(run, 6120.0)
        for k, name in ((1, "negative"), (2, "positive")):
            sel = [r for r in rs if int(r["electrode"]) == k]
            ta = np.array([float(r["theta_avg"]) for r in sel])
            xw = np.array([(X0 - float(r["x"])) * 1e3 for r in sel]); yw = np.array([(Y0 - float(r["y"])) * 1e3 for r in sel])
            i0, i1 = int(np.argmin(ta)), int(np.argmax(ta))
            p1, p99 = np.percentile(ta, [1, 99])
            out.append(dict(model=lab, electrode=name, min=float(ta[i0]), min_at=f"({xw[i0]:.2f}, {yw[i0]:.3f}) mm",
                            max=float(ta[i1]), max_at=f"({xw[i1]:.2f}, {yw[i1]:.3f}) mm", p1=float(p1), p99=float(p99),
                            T13_min=T13[name][0], T13_max=T13[name][1]))
    with open(os.path.join(DOC, "t13_local_soc.csv"), "w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
