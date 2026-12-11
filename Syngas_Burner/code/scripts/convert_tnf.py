"""Convert the TNF Sandia/ETH CO/H2/N2 flame A archives (SANDchnAY, SANDchnAV) to CSV with provenance headers.

Usage: python3 -I scripts/convert_tnf.py <archive_AY/SANDchnAY/chnAstatY> <archive_AV/SANDchnAV> <out_dir>
Written by the guide writer, 2026-10-31. The values are copied verbatim (no unit conversion except the added z/D, r/D columns).
"""
import sys, os

D_MM = 4.58          # nozzle inner diameter, SANDchnDoc11 Table 1
AY, AV, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
SRC = ("# Source: TNF workshop archive SANDchnAY.zip / SANDchnAV.zip (https://tnfworkshop.org/data-archives/simplejet/sandchn/),\n"
       "# documented in SANDchnDoc11.pdf (Barlow, Fiechtner, Carter, Flury, Release 1.1, 2002). Downloaded 2026-10-31.\n")

def fav(fn, out, axial):
    lines = [l.rstrip("\n\r") for l in open(fn)]
    hdr = [l for l in lines if not l.strip()[:1].isdigit() and not l.strip()[:1] == "-"]
    data = [l.split() for l in lines if l.strip() and (l.strip()[0].isdigit() or l.strip()[0] == "-")]
    cols = hdr[-1].split()
    assert cols[0] == "r(mm)", cols
    pos = "z_mm" if axial else "r_mm"
    names = [pos, ("z_over_D" if axial else "r_over_D")] + ["Z_bilger", "Z_bilger_rms"] + cols[3:]
    with open(out, "w") as f:
        f.write(SRC)
        f.write("# File %s: Favre mean and rms (Raman/Rayleigh/LIF, Sandia). Z_bilger = column Fblgr (Bilger mixture fraction,\n"
                "# SANDchnDoc11 p. 5, Z_st = 0.295). T in K; Y = mass fractions; XNO in ppm.\n" % os.path.basename(fn))
        if axial:
            f.write("# The original first column is labelled r(mm) but holds the axial distance from the nozzle exit (91.6-343.5 mm = 20-75 D).\n")
        else:
            f.write("# r_mm is the signed radial position of the traverse (negative values: the other side of the axis).\n")
        f.write(",".join(names) + "\n")
        for d in data:
            x = float(d[0])
            f.write(",".join([d[0], "%.4f" % (x / D_MM)] + d[1:]) + "\n")

def ldv(fn, out):
    lines = [l.rstrip("\n\r") for l in open(fn)]
    meta = [l for l in lines if l.startswith("#")]
    data = [l.split() for l in lines if l.strip() and not l.startswith("#")]
    cols = meta[-1].lstrip("#").split()
    assert cols[:4] == ["i", "x", "y", "z"], cols
    with open(out, "w") as f:
        f.write(SRC)
        f.write("# File %s: ETH Zurich 3-component LDV (Flury 1998), Reynolds (unweighted) means, rms (m/s) and Reynolds stresses (m2/s2).\n"
                "# Coordinates in mm: z axial from the nozzle exit, x the radial traverse direction (signed). Original header:\n" % os.path.basename(fn))
        for m in meta[:-1]:
            f.write("#   " + m.lstrip("#").strip() + "\n")
        f.write(",".join(cols + ["r_over_D", "z_over_D"]) + "\n")
        for d in data:
            f.write(",".join(d + ["%.4f" % (float(d[1]) / D_MM), "%.4f" % (float(d[3]) / D_MM)]) + "\n")

fav(os.path.join(AY, "chnAclY.fav"), os.path.join(OUT, "favre_centerline.csv"), True)
for s in ("20", "30", "40", "50", "60"):
    fav(os.path.join(AY, "chnAd%sY.fav" % s), os.path.join(OUT, "favre_radial_d%s.csv" % s), False)
for s in ("00", "10", "20", "30", "40", "50", "60", "ax"):
    ldv(os.path.join(AV, "seq14%s.dat" % s), os.path.join(OUT, "ldv_%s.csv" % ("axial" if s == "ax" else "d" + s)))
print("written to", OUT)
