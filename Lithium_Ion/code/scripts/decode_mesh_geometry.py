#!/usr/bin/env python3
"""Per-domain geometry from the COMSOL mesh stored in the .mph (mesh1.mphbin), read-only.

Purpose: the can, lid, poles, connector plates and insulators come from two
CAD imports (can_geometry.mphbin, collector_geometry.mphbin) whose solids are
Parasolid transmit data that this repo cannot parse. Their dimensions are not
in dmodel.xml. The finite-element mesh, however, stores vertex coordinates and
element-to-domain indices in plain arrays, so per-domain bounding boxes and
volumes can be recovered. These are GEOMETRY facts for planning and for the
viewer. They are not model inputs and not results.

Layout (inferred by inspection; COMSOL serialisation): int32 header words,
type names as int32 characters, a vertex block stored as three float64 arrays
(x, y, z) each preceded by an int32 length, then per element type: name,
nodes-per-element, then the node-index matrix column by column (each column an
int32 length = element count followed by that many int32 vertex indices),
optional parameter values, then the element count again and one int32
geometric-entity index per element (1-based domain number for 3D elements).

Self-checks (the script stops if any fails):
  * element counts per type equal the mesh build output stored in dmodel.xml
    (Hexahedra 506880, Tetrahedra 67984, Prisms 37952, Pyramids 3552,
    Quads 321556, Triangles 34226);
  * every 3D domain index lies in 1..1659 (the geometry has 1659 domains);
  * the vertex bounding box is finite.

Usage:
    python3 scripts/decode_mesh_geometry.py 3D_prismatic_cell_compact.mph data
Writes data/geometry_domains.csv and data/comsol_mesh_stats.csv.
Needs numpy.
"""
import csv
import os
import re
import struct
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

EXPECTED = {"hex": 506880, "tet": 67984, "prism": 37952, "pyr": 3552,
            "quad": 321556, "tri": 34226}
NDOM = 1659
NBND = 6812  # boundaries after Collapse Faces 1 (model report 2.2); 6818 before it. Not used as a check.


def i32(b, o):
    return struct.unpack_from("<i", b, o)[0]


def find_type(b, name):
    pat = struct.pack("<%di" % (len(name) + 1), len(name), *[ord(c) for c in name])
    o = b.find(pat)
    if o < 0:
        raise ValueError(f"element type {name} not found")
    o2 = o + len(pat)
    npe, ne = struct.unpack_from("<ii", b, o2)
    return o2 + 8, npe, ne


def read_vertices(b):
    # header ends with ... 'Mesh' version sdim ...; first float64 block is preceded by int N
    def ok(a):
        return np.all(np.isfinite(a)) and np.abs(a).max() < 10

    n = None
    for o in range(0x40, 0x100, 2):
        cand = i32(b, o)
        if not 1000 < cand < 10_000_000:
            continue
        ox = o + 4
        oy = ox + 8 * cand + 4
        oz = oy + 8 * cand + 4
        if oz + 8 * cand > len(b):
            continue
        if i32(b, oy - 4) != cand or i32(b, oz - 4) != cand:
            continue
        xs = np.frombuffer(b, dtype="<f8", count=cand, offset=ox)
        ys = np.frombuffer(b, dtype="<f8", count=cand, offset=oy)
        zs = np.frombuffer(b, dtype="<f8", count=cand, offset=oz)
        if ok(xs) and ok(ys) and ok(zs):
            n = cand
            break
    if n is None:
        raise ValueError("vertex block not found")
    p = np.stack([xs, ys, zs], axis=1)
    if not np.all(np.isfinite(p)):
        raise ValueError("non-finite vertex coordinates; layout assumption wrong")
    return p


def element_block(b, name, max_index):
    """Node indices are stored column by column: for each of the npe local nodes an
    int32 length (= ne) followed by ne int32 vertex indices. The first length is the
    `ne` read by find_type. The element's domain indices follow after a few header
    words, again prefixed by ne."""
    start, npe, ne = find_type(b, name)
    cols = []
    o = start
    for j in range(npe):
        if j > 0:
            if i32(b, o) != ne:
                raise ValueError(f"{name}: column {j} length prefix {i32(b, o)} != {ne}")
            o += 4
        cols.append(np.frombuffer(b, dtype="<i4", count=ne, offset=o))
        o += 4 * ne
    nodes = np.stack(cols, axis=1)
    end = o
    for p in range(end, end + 8 * 3 * ne + 4096, 4):
        if i32(b, p) == ne:
            g = np.frombuffer(b, dtype="<i4", count=ne, offset=p + 4)
            if g.min() >= 1 and g.max() <= max_index:
                return nodes, g
    raise ValueError(f"geometric entity indices for {name} not found")


def tet_vol(p0, p1, p2, p3):
    return np.abs(np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0)) / 6.0


def volumes(P, name, nodes):
    q = [P[nodes[:, k]] for k in range(nodes.shape[1])]
    if name == "tet":
        return tet_vol(q[0], q[1], q[2], q[3])
    if name == "pyr":  # base 0,1,2,3 lexicographic, apex 4
        return tet_vol(q[0], q[1], q[3], q[4]) + tet_vol(q[0], q[3], q[2], q[4])
    if name == "prism":  # triangle 0,1,2 bottom, 3,4,5 top
        return tet_vol(q[0], q[1], q[2], q[3]) + tet_vol(q[1], q[2], q[3], q[4]) + tet_vol(q[2], q[3], q[4], q[5])
    if name == "hex":  # lexicographic: 0 000, 1 100, 2 010, 3 110, 4 001, 5 101, 6 011, 7 111
        # six tetrahedra sharing the 0-7 diagonal: exact for any planar-faced hex
        t = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]
        return sum(tet_vol(q[a], q[b_], q[c], q[d]) for a, b_, c, d in t)
    raise ValueError(name)


def domain_roles(dmodel):
    """Map domain index -> role from the explicit selections in dmodel.xml."""
    root = ET.fromstring(dmodel)
    sels = {}
    for el in root.iter("SelectionFeature"):
        ex = el.find(".//explicit")
        if ex is not None and ex.get("dim") == "3" and ex.get("entities"):
            toks = [int(t) for t in ex.get("entities").split(",")]
            sels[el.get("tag")] = (el.get("name"), set(toks[1:]))  # first token is a header (n+1)
    mats = {}
    for el in root.iter("Material"):
        sel = el.find("selection")
        ex = sel.find("explicit") if sel is not None else None
        if ex is not None and ex.get("entities"):
            toks = [int(t) for t in ex.get("entities").split(",")]
            mats[el.get("name")] = set(toks[1:])
    order = [("sel1", "pos"), ("sel2", "neg"), ("sel3", "neg_cc_foil"), ("sel4", "pos_cc_foil"),
             ("sel5", "neg_tab"), ("sel7", "pos_tab"), ("sel10", "pos_connector"),
             ("sel11", "neg_connector")]
    role = {}
    for tag, r in order:
        if tag in sels:
            for d in sels[tag][1]:
                role.setdefault(d, r)
    air = mats.get("Air", set())
    if "dif1" in sels:  # separator = cell minus electrodes and foils; listed explicitly in the XML
        for d in sels["dif1"][1]:
            # the two jelly-roll cores are in the separator selection AND carry the Air
            # material; the separator physics features (liion2 sep1, ht solid2) override it
            role.setdefault(d, "roll_core_sep" if d in air else "sep")
    for mname, ds in mats.items():
        short = {"Structural steel": "steel", "Air": "air", "Rubber": "rubber"}.get(mname)
        if short:
            for d in ds:
                role.setdefault(d, short)
    return role


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    mph, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(mph) as zf:
        b = zf.read("mesh1.mphbin")
        dmodel = zf.read("dmodel.xml")
    P = read_vertices(b)
    role = domain_roles(dmodel)
    stats = []
    dom = {}
    for name in ("hex", "tet", "prism", "pyr", "quad", "tri"):
        if name in ("quad", "tri"):  # boundary elements: only the count is checked
            _, npe, ne = find_type(b, name)
            if ne != EXPECTED[name]:
                raise SystemExit(f"{name}: {ne} elements, expected {EXPECTED[name]}")
            stats.append((name, ne, npe))
            continue
        nodes, g = element_block(b, name, NDOM)
        if nodes.shape[0] != EXPECTED[name]:
            raise SystemExit(f"{name}: {nodes.shape[0]} elements, expected {EXPECTED[name]}")
        stats.append((name, nodes.shape[0], nodes.shape[1]))
        if g.min() < 1 or g.max() > NDOM:
            raise SystemExit(f"{name}: domain index out of range {g.min()}..{g.max()}")
        v = volumes(P, name, nodes)
        for d in np.unique(g):
            m = g == d
            pts = P[nodes[m].ravel()]
            rec = dom.setdefault(int(d), {"n": 0, "vol": 0.0, "lo": pts.min(0), "hi": pts.max(0), "types": set()})
            rec["n"] += int(m.sum())
            rec["vol"] += float(v[m].sum())
            rec["lo"] = np.minimum(rec["lo"], pts.min(0))
            rec["hi"] = np.maximum(rec["hi"], pts.max(0))
            rec["types"].add(name)
    with open(os.path.join(out, "geometry_domains.csv"), "w", newline="") as f:
        f.write("# Per-domain geometry decoded from mesh1.mphbin in 3D_prismatic_cell_compact.mph (read-only)\n")
        f.write("# role from explicit selections / material assignments in dmodel.xml; volume = sum of element volumes [m^3]\n")
        f.write("# coordinates in the COMSOL global frame [m]; status: geometry fact for planning and viewing, not a model input\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["domain", "role", "n_elements", "element_types", "volume_m3",
                    "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"])
        for d in sorted(dom):
            r = dom[d]
            w.writerow([d, role.get(d, "unassigned"), r["n"], "+".join(sorted(r["types"])), f"{r['vol']:.6e}",
                        *[f"{x:.6f}" for pair in zip(r["lo"], r["hi"]) for x in pair]])
    tot = {}
    for d, r in dom.items():
        k = role.get(d, "unassigned")
        tot[k] = tot.get(k, 0.0) + r["vol"]
    with open(os.path.join(out, "comsol_mesh_stats.csv"), "w", newline="") as f:
        f.write("# COMSOL mesh mesh2 statistics: element counts from mesh1.mphbin (match dmodel.xml buildOutput)\n")
        f.write("# element quality (min, average) per type is in docs/comsol_model_summary.md (dmodel.xml buildOutput)\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["element_type", "count", "nodes_per_element"])
        for s in stats:
            w.writerow(s)
        w.writerow(["vertices", P.shape[0], ""])
        w.writerow(["domains_meshed", len(dom), ""])
        f.write("# volume by role [m^3]\n")
        for k in sorted(tot):
            w.writerow([f"volume_{k}", f"{tot[k]:.6e}", ""])
        lo, hi = P.min(0), P.max(0)
        f.write(f"# vertex bounding box [m]: x {lo[0]:.6f}..{hi[0]:.6f}, y {lo[1]:.6f}..{hi[1]:.6f}, z {lo[2]:.6f}..{hi[2]:.6f}\n")
    print(f"{P.shape[0]} vertices; {len(dom)} meshed domains")
    for k in sorted(tot):
        print(f"  {k:15s} {tot[k]*1e6:12.3f} cm^3")
    lo, hi = P.min(0), P.max(0)
    print(f"bbox x {lo[0]:.4f}..{hi[0]:.4f}  y {lo[1]:.4f}..{hi[1]:.4f}  z {lo[2]:.4f}..{hi[2]:.4f}")


if __name__ == "__main__":
    main()
