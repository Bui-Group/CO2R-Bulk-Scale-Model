#!/usr/bin/env python3
"""Cross-check the numbers printed in the COMSOL model report against what we decoded from the .mph.

Three independent routes give the same reference numbers; this script asserts that they agree:

  1. Probe Table 1 (cell voltage vs time): report section 4.3.1, printed to 5 significant figures
     (data/comsol_reference/report_probe_table1.csv) vs the full-precision table decoded from
     tabledata1.mphbin (data/comsol_reference/comsol_cell_voltage_probe.csv).
  2. Maximum and Minimum Values (T at 6120 s): report 4.3.2 vs tabledata2.mphbin.
  3. Mesh statistics: report 2.7 (element counts, vertices, mesh volume 4.841E-4 m^3) vs the decoded mesh
     (data/comsol_mesh_stats.csv, data/geometry_domains.csv).

Exit status 0 and a one-line summary per check when everything agrees; an AssertionError otherwise.

Usage:
    python3 scripts/check_report_tables.py
"""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "data", "comsol_reference")


def rows(path):
    with open(path) as f:
        return list(csv.reader(line for line in f if not line.startswith("#")))[1:]


def sig5_tol(x):
    """Half a unit in the 5th significant figure of x (the report's print precision)."""
    from math import floor, log10
    if x == 0:
        return 0.5e-5
    return 0.5 * 10 ** (floor(log10(abs(x))) - 4)


def main():
    rep = [(float(a), float(b)) for a, b in rows(os.path.join(REF, "report_probe_table1.csv"))]
    dec = [(float(a), float(b)) for a, b in rows(os.path.join(REF, "comsol_cell_voltage_probe.csv"))]
    assert len(rep) == len(dec) == 179, (len(rep), len(dec))
    worst_v = worst_t = 0.0
    for (tr, vr), (td, vd) in zip(rep, dec):
        assert abs(vr - vd) <= sig5_tol(vd) * 1.0001, (tr, vr, vd)
        assert abs(tr - td) <= max(sig5_tol(td), 1e-9) * 1.0001, (tr, td)
        worst_v = max(worst_v, abs(vr - vd))
        worst_t = max(worst_t, abs(tr - td))
    print(f"probe table: 179 rows agree to the report's 5 significant figures "
          f"(max |dE| {worst_v * 1e3:.3f} mV, max |dt| {worst_t:.4f} s)")

    rep_mm = {r[0]: [float(x) for x in r[1:]] for r in rows(os.path.join(REF, "report_maxmin_temperature.csv"))}
    dec_mm = {r[0]: [float(x) for x in r[1:]] for r in rows(os.path.join(REF, "comsol_temperature_minmax_t6120.csv"))}
    for k in ("min", "max"):
        for a, b in zip(rep_mm[k], dec_mm[k]):
            assert abs(a - b) <= sig5_tol(b) * 1.0001, (k, a, b)
    print(f"max/min T at 6120 s: report and decoded agree (min {dec_mm['min'][3]:.4f} degC, "
          f"max {dec_mm['max'][3]:.4f} degC)")

    stats = {r[0]: r[1] for r in rows(os.path.join(ROOT, "data", "comsol_mesh_stats.csv")) if len(r) >= 2}
    report_counts = {"hex": 506880, "tet": 67984, "prism": 37952, "pyr": 3552, "quad": 321556, "tri": 34226,
                     "vertices": 607456}
    for k, v in report_counts.items():
        assert int(stats[k]) == v, (k, stats[k], v)
    with open(os.path.join(ROOT, "data", "geometry_domains.csv")) as f:
        dom = list(csv.DictReader(line for line in f if not line.startswith("#")))
    vol = sum(float(r["volume_m3"]) for r in dom)
    assert len(dom) == 1659
    assert abs(vol - 4.841e-4) <= 0.5e-7, vol          # report prints 4.841E-4 m^3 (4 significant figures)
    print(f"mesh: element and vertex counts equal the report's; decoded volume {vol:.6e} m^3 "
          f"vs report 4.841E-4 m^3; 1659 domains")


if __name__ == "__main__":
    main()
