#!/usr/bin/env python3
"""Decode the small result tables stored in the .mph (tabledata*.mphbin), read-only.

These are NOT solution fields. They are the Results > Tables that COMSOL
saved with the model:

  tabledata1.mphbin  "Probe Table 1" (tbl1): boundary probe bnd1 = average of
                     liion2.phis over boundary 6527 (the cdc1 terminal face),
                     i.e. the cell voltage, at every stored time step.
  tabledata2.mphbin  "Maximum and Minimum Values" (mm1): Max/Min Volume of T
                     (degC) from plot group pg23 at t = 6120 s.

The binary layout was inferred by inspection (COMSOL serialisation: int32
header words, UTF-32-like 4-byte characters, then float64 column blocks each
preceded by small int32 headers). The decoder checks itself: the time column
must be monotone and end at the last event time in the solver log
(7802.8 s), and every voltage must lie in [2.7, 4.3] V. If a check fails the
script stops instead of writing doubtful numbers.

Usage:
    python3 scripts/decode_comsol_tables.py 3D_prismatic_cell_compact.mph data/comsol_reference
"""
import array
import csv
import os
import struct
import sys
import zipfile


def find_double_block(b, start, n, lo, hi, search=64):
    """Find the offset >= start where n float64 values all lie in [lo, hi]."""
    for k in range(0, search, 4):
        a = array.array("d")
        a.frombytes(b[start + k:start + k + 8 * n])
        if len(a) == n and all(lo <= v <= hi for v in a):
            return start + k, a
    raise ValueError(f"no float64 block of {n} values in [{lo},{hi}] near offset {start}")


def decode_probe_table(b):
    # header: ... 'TableData' then int32 [4, nrow, ncol, 1, nrow, nrow, ...]
    i = b.find(struct.pack("<9i", *[ord(c) for c in "TableData"]))
    if i < 0:
        raise ValueError("TableData marker not found")
    hdr = struct.unpack("<6i", b[i + 36:i + 60])
    nrow, ncol = hdr[1], hdr[2]
    t_off, t = find_double_block(b, i + 60, nrow, 0.0, 1e6)
    _, v = find_double_block(b, t_off + 8 * nrow, nrow, 2.0, 5.0)
    return nrow, ncol, list(t), list(v)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    mph, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(mph) as zf:
        b1 = zf.read("tabledata1.mphbin")
        b2 = zf.read("tabledata2.mphbin")

    nrow, ncol, t, v = decode_probe_table(b1)
    assert all(t[k + 1] >= t[k] for k in range(nrow - 1)), "time not monotone"
    assert abs(t[-1] - 7802.8) < 0.1, f"last time {t[-1]} != 7802.8 s (solver log)"
    assert all(2.7 <= x <= 4.3 for x in v), "voltage out of range"
    path = os.path.join(out, "comsol_cell_voltage_probe.csv")
    with open(path, "w", newline="") as f:
        f.write("# COMSOL Probe Table 1 (tbl1), decoded from tabledata1.mphbin in 3D_prismatic_cell_compact.mph\n")
        f.write("# expression: boundary probe bnd1 = average of liion2.phis on boundary 6527 (cdc1 terminal)\n")
        f.write("# = cell voltage; the negative terminal (boundary 6786) is grounded (egnd1)\n")
        f.write("# study: std2 (Current Distribution Initialization + Time Dependent, 1C discharge-rest-charge-CV-rest)\n")
        f.write("# status: COMSOL model output (verification reference, not measured data); layout decoded by inspection\n")
        f.write("# solver stored steps only (BDF, rtol 1e-3); duplicate times mark event re-initialisations\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t_s", "E_cell_V"])
        for a, c in zip(t, v):
            w.writerow([f"{a:.6f}", f"{c:.9f}"])
    print(f"tbl1: {nrow} rows x {ncol} cols -> {path}")

    # mm1: four (min, max) float64 pairs at fixed offsets: x, y, z, value
    pairs = []
    for off in (0x78, 0xC8, 0x118, 0x168):
        pairs.append(struct.unpack("<2d", b2[off:off + 16]))
    (xmin, xmax), (ymin, ymax), (zmin, zmax), (tmin, tmax) = pairs
    assert 20 < tmin < tmax < 60, "temperature pair implausible"
    path2 = os.path.join(out, "comsol_temperature_minmax_t6120.csv")
    with open(path2, "w", newline="") as f:
        f.write("# COMSOL 'Maximum and Minimum Values' table (mm1), decoded from tabledata2.mphbin\n")
        f.write("# Max/Min Volume of T in plot group pg23 (Temperature), evaluated at t = 6120 s\n")
        f.write("# cross-check: pg23/vol1 rangedatamin/max in dmodel.xml = 28.341895 / 30.422274 degC\n")
        f.write("# status: COMSOL model output (verification reference, not measured data)\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kind", "x_m", "y_m", "z_m", "T_degC"])
        w.writerow(["min", xmin, ymin, zmin, tmin])
        w.writerow(["max", xmax, ymax, zmax, tmax])
    print(f"mm1: Tmin {tmin:.4f} degC at ({xmin},{ymin},{zmin}); Tmax {tmax:.4f} degC at ({xmax},{ymax},{zmax}) -> {path2}")


if __name__ == "__main__":
    main()
