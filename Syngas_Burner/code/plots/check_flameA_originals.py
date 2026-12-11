"""G0.8 (guide §14.2), the value check: the flame A values returned by the Julia readers (exported by the [workstation] run,
exports/flameA_readback/*.csv) against the TNF original files in literature/tnf_sandchn/archive_*/ (git-ignored, so the
check runs on the laptop). Every value must be the same IEEE double as the original text; the model coordinates must be
the original mm values times 1e-3 (plus L_p for z).

    python3 -I plots/check_flameA_originals.py <run dir>      (writes docs/stage0/flameA_vs_originals.csv)
"""
import csv
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
AY = os.path.join(ROOT, "literature", "tnf_sandchn", "archive_AY", "SANDchnAY", "chnAstatY")
AV = os.path.join(ROOT, "literature", "tnf_sandchn", "archive_AV", "SANDchnAV")


def read_fav(path):
    """TNF .fav: three title lines, a header line, whitespace-separated data."""
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f]
    header = lines[3].split()
    rows = [ln.split() for ln in lines[4:] if ln.strip()]
    return header, rows


def read_dat(path):
    """ETH LDV .dat: '#' comment lines, a '#i ...' header, tab/space-separated data."""
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f]
    header = next(ln for ln in lines if ln.startswith("#i")).lstrip("#").split()
    rows = [ln.split() for ln in lines if ln.strip() and not ln.startswith("#")]
    return header, rows


def read_readback(path):
    with open(path) as f:
        r = list(csv.reader(f))
    return r[0], r[1:]


def params_value(pid):
    with open(os.path.join(ROOT, "data", "parameters.csv")) as f:
        for row in csv.reader(ln for ln in f if not ln.startswith("#")):
            if row and row[0] == pid:
                return float(row[3])
    raise KeyError(pid)


def main(rundir):
    rb = os.path.join(rundir, "exports", "flameA_readback")
    Lp = params_value("Lpipe")
    pairs = [("favre_centerline", os.path.join(AY, "chnAclY.fav"), "fav")]
    for d in (20, 30, 40, 50, 60):
        pairs.append((f"favre_radial_d{d}", os.path.join(AY, f"chnAd{d}Y.fav"), "fav"))
    for d in (0, 10, 20, 30, 40, 50, 60):
        pairs.append((f"ldv_d{d:02d}", os.path.join(AV, f"seq14{d // 10}0.dat"), "dat"))
    pairs.append(("ldv_axial", os.path.join(AV, "seq14ax.dat"), "dat"))
    out = []
    allok = True
    for name, orig, kind in pairs:
        oh, orows = read_fav(orig) if kind == "fav" else read_dat(orig)
        bh, brows = read_readback(os.path.join(rb, name + ".csv"))
        # column map original -> readback
        if kind == "fav":
            first = "z_mm" if name == "favre_centerline" else "r_mm"
            cmap = {oh[0]: first, "Fblgr": "Z_bilger", "Frms": "Z_bilger_rms"}
        else:
            cmap = {}
        nval = 0
        nbad = 0
        ok_rows = len(orows) == len(brows)
        for orow, brow in zip(orows, brows):
            if len(orow) != len(oh):
                nbad += 1
                continue
            for k, col in enumerate(oh):
                bcol = cmap.get(col, col)
                j = bh.index(bcol)
                nval += 1
                if float(orow[k]) != float(brow[j]):
                    nbad += 1
            # coordinates: z_exp, z_model, r_signed (m)
            zexp = float(brow[bh.index("z_exp_m")]); zmod = float(brow[bh.index("z_model_m")])
            rr = float(brow[bh.index("r_signed_m")])
            if kind == "fav" and name == "favre_centerline":
                ok_c = zexp == float(orow[0]) * 1e-3 and rr == 0.0
            elif kind == "fav":
                ok_c = rr == float(orow[0]) * 1e-3
            else:
                ok_c = zexp == float(orow[oh.index("z")]) * 1e-3 and rr == float(orow[oh.index("x")]) * 1e-3
            ok_c = ok_c and zmod == Lp + zexp
            nval += 1
            nbad += 0 if ok_c else 1
        ok = ok_rows and nbad == 0
        allok &= ok
        out.append([name, os.path.relpath(orig, ROOT), len(orows), len(brows), nval, nbad, "pass" if ok else "FAIL"])
        print(f"{name:18s} {os.path.basename(orig):14s} rows {len(orows):3d}/{len(brows):3d}  values {nval:5d}  mismatches {nbad}"
              f"  {'pass' if ok else 'FAIL'}")
    dst = os.path.join(ROOT, "docs", "stage0", "flameA_vs_originals.csv")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "original", "rows_original", "rows_readback", "values_compared", "mismatches", "result"])
        w.writerows(out)
    print("G0.8 values against the TNF originals:", "pass" if allok else "FAIL", f"({sum(r[4] for r in out)} values)")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
