#!/usr/bin/env python3
"""Stage 5 results page (docs/stage5/stage5_results.html): the full-cell run on the decoded reference mesh beside the
reference's own slide figures. Inputs: the page extraction of a cached run (scripts/stage5_page_extract.jl:
output_stage5/<run>/page/), the run's r1.csv and probe states, the decoded mesh (data/mesh3d/full), the digitised slide
curves (data/digitized) and the slide images (docs/pptx/media). Runs where the cache is ([workstation], numpy + pillow):
    python3 scripts/stage5_page_build.py <run> <media dir> <out.html> [rdir=<run directory>] [pdir=<page directory>]
        [log=<run log, path without .log>] [mixlabel=<docs/stage5/offset_fix1d label>] [t13dir=<docs/stage5 subdirectory>]
        [nomix_pdir=<page directory of the run without the heat of mixing>]
rdir defaults to output_stage5/<run>, pdir to <rdir>/page, log to logs/<the run's log name> (its _r<k> resumptions are
read too; the integrator totals are the checkpointed counters of the last segment), mixlabel to full_mix (points.csv of
scripts/fix1d_mix_report.py: the 1D prediction), t13dir to t13_production (scripts/stage5_t13_locate.jl on this run's
extraction; the location study itself is docs/stage5/t13_*.csv); nomix_pdir gives T1-T16 of the run without the heat of
mixing beside this run's. Every other number on the page comes from a committed table in docs/stage5 (the offset
section from offset_fix1d/, the fast solver against the first full-cell run's from compare_*.csv). Production build
(14-16 October 2026, [workstation] <workspace>/liion3d_wrap, through scripts/remote/wrap_run.sh):
    wrap_run.sh <run name> py scripts/stage5_page_build.py s5_full_replay_Nr10_rtol0.001_mn_pir0_theta0.5_gamma4_pmassconsistent_mixapprox_refsteps
        <workspace>/liion3d_wrap/docs/pptx/media <workspace>/liion3d_wrap/out/stage5_results.html rdir=<workspace>/liion3d_fix1d/output_stage5/<run>
        pdir=<workspace>/liion3d_wrap/output_stage5/<run>/page log=<workspace>/liion3d_fix1d/logs/s5_fx_full_mix_20261014-1054
        mixlabel=full_mix t13dir=t13_production nomix_pdir=<workspace>/liion3d_wrap/output_stage5/<the no-mixing run>/page
Our code is an independent implementation checked against the COMSOL reference outputs; the slides are the reference's
outputs (verification targets), not measured data."""
import sys, os, json, base64, gzip, io, csv, math
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN, MEDIA, OUT_HTML = sys.argv[1], sys.argv[2], sys.argv[3]
OPT = dict(a.split("=", 1) for a in sys.argv[4:] if "=" in a)
RDIR = OPT.get("rdir", os.path.join(ROOT, "output_stage5", RUN))
PDIR = OPT.get("pdir", os.path.join(RDIR, "page"))
RUNLOG = OPT.get("log", os.path.join(ROOT, "logs", "s5_sp_full_pmass_refsteps_20261014-0026"))
MESH = os.path.join(ROOT, "data", "mesh3d", "full")
DIG = os.path.join(ROOT, "data", "digitized")
say = lambda *a: print(*a, flush=True)

# ------------------------------------------------------------------------------------------------ mesh
man = json.load(open(os.path.join(MESH, "manifest.json")))
nn = man["nodes"]
X = np.fromfile(os.path.join(MESH, "nodes.f64"), dtype=np.float64).reshape(nn, 3)
role_of_dom = {}
for r in csv.DictReader(open(os.path.join(MESH, "domains.csv"))):
    role_of_dom[int(r["domain"])] = r["role"]
ROLES = ["neg", "sep", "pos", "neg_cc_foil", "pos_cc_foil", "neg_tab", "pos_tab", "neg_connector", "pos_connector",
         "roll_core_sep", "steel", "rubber", "air"]
RNAME = ["negative coating", "separator", "positive coating", "Cu foil", "Al foil", "Cu tab", "Al tab",
         "Cu plate/rivet/pole", "Al plate/rivet/pole", "roll core (separator)", "steel can and lid", "insulator",
         "air"]
GROUP_OF_ROLE = [0, 0, 0, 1, 2, 3, 3, 4, 4, 8, 5, 6, 7]
GROUPS = ["rolls (coatings, separators)", "Cu foils", "Al foils", "tabs", "plates, rivets, poles", "can and lid",
          "insulators", "air", "roll cores"]
HEX = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
PRI = [[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5], [0, 1, 2, -1], [3, 4, 5, -1]]
PYR = [[0, 1, 3, 2], [0, 1, 4, -1], [1, 3, 4, -1], [3, 2, 4, -1], [2, 0, 4, -1]]
TET = [[0, 1, 2, -1], [0, 1, 3, -1], [0, 2, 3, -1], [1, 2, 3, -1]]
conn, erole = [], []
faces, fown = [], []
e0 = 0
for name, loc in (("hex", HEX), ("prism", PRI), ("pyr", PYR), ("tet", TET)):
    r, c = man["arrays"][name]
    A = np.fromfile(os.path.join(MESH, name + ".i32"), dtype=np.int32).reshape(r, c).astype(np.int64)
    dom = np.fromfile(os.path.join(MESH, name + "_dom.i32"), dtype=np.int32)
    ro = np.array([ROLES.index(role_of_dom[int(d)]) for d in dom], dtype=np.int64)
    conn.append(A); erole.append(ro)
    for lf in loc:
        f = np.full((r, 4), -1, dtype=np.int64)
        for k, j in enumerate(lf):
            if j >= 0:
                f[:, k] = A[:, j]
        faces.append(f); fown.append(np.arange(e0, e0 + r))
    e0 += r
erole = np.concatenate(erole); ne = len(erole)
F = np.concatenate(faces); FO = np.concatenate(fown)
key = np.sort(F, axis=1)
_, finv, fcnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
finv = finv.ravel()
say(f"mesh: {nn} nodes, {ne} elements, {len(F)} element faces, {len(fcnt)} distinct")
egroup = np.array(GROUP_OF_ROLE)[erole]


def exterior(sel):
    """Faces of the selected elements that no other selected element shares (face indices into F)."""
    m = sel[FO]
    ids = finv[m]
    c = np.bincount(ids, minlength=len(fcnt))
    return np.nonzero(m)[0][c[ids] == 1]


rollgrp = np.isin(egroup, [0, 1, 2, 8])
outer = np.nonzero(fcnt[finv] == 1)[0]                       # the cell's outer boundary
env = exterior(rollgrp)                                      # the roll envelope, partitioned by the owners' groups
zf = X[np.maximum(F[env], 0), 2]
flat = (np.ptp(np.where(F[env] >= 0, zf, zf[:, :1]), axis=1) < 1e-9) & np.isin(np.round(zf[:, 0], 6), [0.098, 0.1935])
disp = [env[~flat]]                                          # top and bottom faces: drawn from the sections below
for g in (3, 4, 6, 7):
    disp.append(exterior(egroup == g))
disp.append(outer[egroup[FO[outer]] == 5])                   # can and lid: their outer surface only (budget)
disp = np.concatenate(disp)
# the mid-height section of the rolls (z of the F5 positions 2, 4, 6), one face per position (the element below)
rollnodes = np.zeros(nn, bool)
rollnodes[conn[0][rollgrp[:len(conn[0])]].ravel()] = True
zlay = np.unique(np.round(X[rollnodes, 2], 6))
say("roll node z layers (mm):", np.round(1e3 * zlay, 3).tolist())
zmid = zlay[np.argmin(np.abs(zlay - 0.098))]
hexf = np.nonzero((FO < len(conn[0])) & rollgrp[FO] & (F[:, 3] >= 0))[0]
onmid = np.all(np.abs(X[F[hexf], 2] - zmid) < 1e-9, axis=1)
mf = hexf[onmid]
below = X[conn[0][FO[mf]]][:, :, 2].mean(axis=1) < zmid
mid = mf[below]
say(f"display faces {len(disp)}, mid section {len(mid)} (z = {1e3 * zmid:.3f} mm)")

# ------------------------------------------------------------------------------------------------ run data
meta = json.load(open(os.path.join(PDIR, "meta.json")))
FIELDS = meta["fields"]; NT = len(meta["times"]); NF = len(FIELDS)
FV = np.fromfile(os.path.join(PDIR, "fields.f32"), dtype=np.float32).reshape(NT, nn, NF)
SH = np.fromfile(os.path.join(PDIR, "sheet.f32"), dtype=np.float32).reshape(nn, 4)
# s in each roll material (neg, sep, pos, Cu, Al = the roles 0..4): an interface node has one position per side
SMAT = np.fromfile(os.path.join(PDIR, "sheet_mat.f32"), dtype=np.float32).reshape(nn, 5) \
    if os.path.exists(os.path.join(PDIR, "sheet_mat.f32")) else np.repeat(SH[:, :1], 5, axis=1)
FV[:, :, 0] -= 273.15                                        # T in degC, as the slides
qk = FIELDS.index("q")
with np.errstate(divide="ignore", invalid="ignore"):
    FV[:, :, qk] = np.where(FV[:, :, qk] > 0, np.log(FV[:, :, qk]), np.nan)     # ln Q_h (W m^-3), as the reference's pg20
say(f"fields: {NT} times x {NF} fields")


def b64gz(a):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 9, mtime=0)).decode()


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def quant8(v):
    """uint8 codes 0..254 between the finite min and max, 255 = undefined; delta-coded along the array (mod 256)."""
    ok = np.isfinite(v)
    if not ok.any():
        return None, [None, None]
    lo, hi = float(np.min(v[ok])), float(np.max(v[ok]))
    q = np.full(v.shape, 255, np.uint8)
    q[ok] = np.round((v[ok] - lo) / (hi - lo if hi > lo else 1.0) * 254).astype(np.uint8)
    return q, [lo, hi]


def delta8(q):
    d = q.copy()
    d[1:] = (q[1:].astype(np.int16) - q[:-1].astype(np.int16)) % 256
    return d


# ------------------------------------------------------------------------------------------------ 3D viewer data
fg = egroup[FO[disp]]; fr = erole[FO[disp]]
FD = F[disp]
vid = np.unique(FD[FD >= 0])
remap = np.full(nn, -1, np.int64); remap[vid] = np.arange(len(vid))
FDl = np.where(FD >= 0, remap[np.maximum(FD, 0)], -1)
order = np.lexsort((FDl[:, 0], fg))                         # faces grouped by group, then by first vertex
FDl, fg, fr = FDl[order], fg[order], fr[order]
isq = FDl[:, 3] >= 0
P = X[vid].astype(np.float32)
vrole = np.full(len(vid), 255, np.uint8)
vrole[FDl[:, 0]] = fr; vrole[FDl[:, 1]] = fr; vrole[FDl[:, 2]] = fr
quads = FDl[isq].astype(np.uint32); tris = FDl[~isq][:, :3].astype(np.uint32)
qg = fg[isq].astype(np.uint8); tg = fg[~isq].astype(np.uint8)


def dindex(a):
    """Index arrays delta-coded (int32 differences of the flattened array) for compression."""
    f = a.astype(np.int64).ravel()
    d = np.empty_like(f); d[0] = f[0]; d[1:] = f[1:] - f[:-1]
    return d.astype(np.int32)


vfields = {}
for k, name in enumerate(FIELDS):
    per = []
    for t in range(NT):
        q, rng = quant8(FV[t, vid, k].astype(np.float64))
        per.append(None if q is None else {"r": rng, "d": b64gz(delta8(q))})
    vfields[name] = per
viewer = {"n": int(len(vid)), "pos": b64gz(P), "quads": b64gz(dindex(quads)), "tris": b64gz(dindex(tris)),
          "qg": b64gz(qg), "tg": b64gz(tg), "vrole": b64gz(vrole), "fields": vfields,
          "bbox": [float(v) for v in np.concatenate([P.min(0), P.max(0)])]}
sz = lambda o: len(json.dumps(o))
say(f"viewer: {len(vid)} vertices, {len(quads)} quads, {len(tris)} triangles; "
    f"geometry {sum(sz(viewer[k]) for k in ('pos', 'quads', 'tris', 'qg', 'tg', 'vrole')) / 1e6:.2f} MB, "
    f"fields {sz(vfields) / 1e6:.2f} MB (base64 of gzip)")

# the roll cross-sections at the node layers (exact nodal values): the mesh is swept, so one layer mesh (the top
# layer's quads, nodes ordered by (x, y)) serves every layer; each layer ships only its fields. The roll's top and
# bottom faces are the top and bottom layers; the others are the clip-plane caps (budget: 5 of the 7 layers).
hexq = np.nonzero((FO < len(conn[0])) & rollgrp[FO] & (F[:, 3] >= 0))[0]
def layer_faces(z, above):
    on = np.all(np.abs(X[F[hexq], 2] - z) < 1e-6, axis=1)
    ff = hexq[on]
    zc = X[conn[0][FO[ff]]][:, :, 2].mean(axis=1)
    return ff[(zc > z) if above else (zc < z)]
SECZ = list(zlay)
ztop = zlay[-1]
ft = layer_faces(ztop, False)
tn = np.unique(F[ft])
okey = np.lexsort((np.round(X[tn, 1], 9), np.round(X[tn, 0], 9)))
tn = tn[okey]
xykey = lambda ids: np.round(X[ids, 0], 9) * 1e6 + np.round(X[ids, 1], 9)
rank = np.full(nn, -1, np.int64); rank[tn] = np.arange(len(tn))
LQ = rank[F[ft]]
o = np.argsort(LQ[:, 0], kind="stable"); LQ = LQ[o].astype(np.uint32); LR = erole[FO[ft]][o].astype(np.uint8)
layer = {"n": int(len(tn)), "xy": b64gz(X[tn, :2].astype(np.float32)), "quads": b64gz(dindex(LQ)), "role": b64gz(LR),
         "layers": []}
tkey = xykey(tn)
for z in SECZ:
    ln = np.nonzero(rollnodes & (np.abs(X[:, 2] - z) < 1e-6))[0]
    k2 = xykey(ln); srt = np.argsort(k2)
    pos = np.searchsorted(k2[srt], tkey)
    pos = np.minimum(pos, len(ln) - 1)
    ids = ln[srt][pos]
    assert len(ln) == len(tn) and np.all(np.abs(xykey(ids) - tkey) < 1e-6), f"layer z = {z} is not a copy of the top layer"
    fl = {}
    for k, name in enumerate(FIELDS):
        fl[name] = []
        for t in range(NT):
            q, rng = quant8(FV[t, ids, k].astype(np.float64))
            fl[name].append(None if q is None else {"r": rng, "d": b64gz(delta8(q))})
    layer["layers"].append({"z": float(z), "fields": fl})
    say(f"layer z = {1e3 * z:.3f} mm: fields {sz(fl) / 1e6:.2f} MB")
say(f"layer mesh: {len(tn)} vertices, {len(LQ)} quads, geometry {sz({k: layer[k] for k in ('xy', 'quads', 'role')}) / 1e6:.2f} MB")

# ------------------------------------------------------------------------------------------------ unrolled sheet
# every roll node with sheet coordinates (meshgen2d.jl sheet_position, decoded half-annuli corrected to the exact arcs)
# by layer kind: at each of the 7 node layers, the node columns along s (the mean over the nodes through the layer's
# thickness) interpolated linearly onto 1 mm bins (no interpolation across gaps of more than 20 mm without nodes)
DS = 1e-3
LK = [("Cu foil", 3), ("Al foil", 4), ("negative coating", 0), ("separator", 1), ("positive coating", 2)]
zi = np.full(nn, -1, np.int64)
for k, z in enumerate(zlay):
    zi[np.abs(X[:, 2] - z) < 1e-6] = k
unroll = {"ds": DS, "z": [float(z) for z in zlay], "rolls": []}
hexrole = erole[:len(conn[0])]
nodes_of_role = {}
for name, r in LK:
    sel = np.zeros(nn, bool); sel[conn[0][hexrole == r].ravel()] = True
    nodes_of_role[r] = sel
GAP = 0.02                                                   # no interpolation across more than 20 mm without nodes
rollof = SH[:, 3]                                            # the extractor's roll (1: Y < Y0 of data/geometry.csv)
for roll in (1, 2):
    rr = {"roll": roll, "layers": []}
    for name, r in LK:
        sl = SMAT[:, r]
        ids = np.nonzero(nodes_of_role[r] & np.isfinite(sl) & (rollof == roll) & (zi >= 0))[0]
        b0 = int(np.floor(sl[ids].min() / DS)); nb = int(np.floor(sl[ids].max() / DS)) - b0 + 1
        sc = (b0 + np.arange(nb) + 0.5) * DS                 # bin centres
        cols = []                                            # per node layer: the node columns (s) and their nodes
        for k in range(len(zlay)):
            ik = ids[zi[ids] == k]
            key = np.round(sl[ik] / 2e-5).astype(np.int64)
            uk, inv = np.unique(key, return_inverse=True)
            cols.append((ik, inv, len(uk), np.bincount(inv, sl[ik]) / np.bincount(inv)))
        keep = {3: ("T", "phis", "q"), 4: ("T", "phis", "q"), 1: ("T", "phil", "cl", "q")}.get(r, tuple(FIELDS))
        fl = {}
        for kf, fname in enumerate(FIELDS):
            if fname not in keep or not np.isfinite(FV[:, ids, kf]).any():
                continue
            fl[fname] = []
            for t in range(NT):
                grid = np.full((nb, len(zlay)), np.nan)
                for k, (ik, inv, nu, su) in enumerate(cols):
                    v = FV[t, ik, kf].astype(np.float64); ok = np.isfinite(v)
                    if not ok.any():
                        continue
                    cnt = np.bincount(inv[ok], minlength=nu); sm = np.bincount(inv[ok], v[ok], minlength=nu)
                    good = cnt > 0
                    xs, ys = su[good], sm[good] / cnt[good]
                    o = np.argsort(xs); xs, ys = xs[o], ys[o]
                    val = np.interp(sc, xs, ys)
                    pos = np.searchsorted(xs, sc)
                    dl = np.abs(sc - xs[np.maximum(pos - 1, 0)]); dr = np.abs(xs[np.minimum(pos, len(xs) - 1)] - sc)
                    val[(np.minimum(dl, dr) > GAP) | (sc < xs[0] - DS) | (sc > xs[-1] + DS)] = np.nan
                    grid[:, k] = val
                q, rng = quant8(grid.ravel())
                fl[fname].append(None if q is None else {"r": rng, "d": b64gz(delta8(q))})
        es = np.unique(np.round(sl[ids] * 1e4)) / 1e4
        rr["layers"].append({"name": name, "s0": float(b0 * DS), "nb": int(nb), "fields": fl,
                             "edges": b64gz(np.diff(np.concatenate([[0.0], es])).astype(np.float32)),
                             "smin": float(sl[ids].min()), "smax": float(sl[ids].max())})
    unroll["rolls"].append(rr)
# the tabs on the sheet: the extractor's check places the pair's masters under each tab footprint of
# data/xsec/roll1_tabs.csv (roll 2 mirrored) in the foil (s range per footprint); older extractions without it: the
# masters of the pair's slave nodes, clustered along s
sl_ = np.fromfile(os.path.join(MESH, "slave.i32"), dtype=np.int32)
tabs = [{"roll": int(t["roll"]), "foil": "Al" if t["tab"] == "pos_tab" else "Cu", "s0": float(t["s_mm"][0]) / 1e3,
         "s1": float(t["s_mm"][1]) / 1e3} for t in meta.get("sheet_checks", {}).get("tabs", []) if t.get("masters", 0) > 0]
if not tabs:
    sp_ = np.fromfile(os.path.join(MESH, "slave_ptr.i32"), dtype=np.int32)
    sm_ = np.fromfile(os.path.join(MESH, "slave_master.i32"), dtype=np.int32)
    for roll in (1, 2):
        for pol, rname in ((3, "Cu"), (4, "Al")):
            ss = []
            for k in range(len(sl_)):
                ms = sm_[sp_[k]:sp_[k + 1]]
                ok = [m for m in ms if nodes_of_role[pol][m] and np.isfinite(SMAT[m, pol]) and rollof[m] == roll]
                if ok:
                    ss.append(float(np.mean(SMAT[ok, pol])))
            ss = np.sort(np.array(ss))
            if len(ss):
                cuts = np.nonzero(np.diff(ss) > 5e-3)[0]
                for a_, bnd in zip(np.concatenate([[0], cuts + 1]), np.concatenate([cuts, [len(ss) - 1]])):
                    tabs.append({"roll": roll, "foil": rname, "s0": float(ss[a_]), "s1": float(ss[bnd])})
unroll["tabs"] = tabs
unroll["unlocated"] = int(meta.get("sheet_unlocated", 0))
say(f"unrolled sheet: {sz(unroll) / 1e6:.2f} MB, {len(tabs)} tab footprints")

# ------------------------------------------------------------------------------------------------ line plots
def rd(path):
    rows = [l for l in open(path) if not l.startswith("#")]
    return list(csv.DictReader(rows))


def thin(xs, ys, n=600):
    if len(xs) <= n:
        return [round(float(x), 9) for x in xs], [round(float(y), 6) for y in ys]
    k = np.linspace(0, len(xs) - 1, n).astype(int)
    return [round(float(xs[i]), 9) for i in k], [round(float(ys[i]), 6) for i in k]


TI = {round(t["t"], 3): k for k, t in enumerate(meta["times"])}
pos5 = {r["position"]: r for r in rd(os.path.join(DIG, "F5_positions.csv"))}
zt = np.round(X[:, 2], 6)


def line_profile(pname, tkey, field, roles):
    """The field along an F5 line at time tkey: each roll quad of the line's plane that the line crosses gives a
    segment (values linear along the quad's edges at the crossings); NaN between non-adjacent segments."""
    r = pos5[pname]
    p0 = np.array([float(r["x_min_m"]), float(r["y_min_m"])]); p1 = np.array([float(r["x_max_m"]), float(r["y_max_m"])])
    z = float(r["z_min_m"])
    ff = layer_faces(z, z < 0.15)
    ff = ff[np.isin(erole[FO[ff]], roles)]
    Q = F[ff]; d = p1 - p0; L = np.linalg.norm(d); u = d / L; nrm = np.array([-u[1], u[0]])
    xy = X[:, :2]
    sd = (xy[Q] - p0) @ nrm                                   # signed distances of the quad corners
    hit = (sd.min(axis=1) <= 0) & (sd.max(axis=1) >= 0)
    t = TI[tkey]; v = FV[t, :, FIELDS.index(field)]
    segs = []
    for q, sdq in zip(Q[hit], sd[hit]):
        pts = []
        for a in range(4):
            i, j = q[a], q[(a + 1) % 4]
            si, sj = sdq[a], sdq[(a + 1) % 4]
            if (si <= 0 <= sj or sj <= 0 <= si) and si != sj:
                w = si / (si - sj)
                pxy = xy[i] + w * (xy[j] - xy[i]); val = v[i] + w * (v[j] - v[i])
                pts.append(((pxy - p0) @ u, val))
        if len(pts) >= 2:
            pts.sort()
            if 0 <= pts[0][0] <= L or 0 <= pts[-1][0] <= L:
                segs.append((pts[0], pts[-1]))
    segs.sort()
    xs, ys = [], []
    last = None
    for a, b in segs:
        if last is not None and a[0] - last > 1e-7:
            xs.append(None); ys.append(None)
        xs += [a[0], b[0]]; ys += [a[1], b[1]]; last = b[0]
    coord = 1 if abs(d[1]) > abs(d[0]) else 0
    off = p0[coord]
    return [None if x is None else round(off + x, 9) for x in xs], [None if y is None or not np.isfinite(y) else round(float(y), 6) for y in ys]


def dig(name):
    rows = rd(os.path.join(DIG, name))
    k = [c for c in rows[0].keys() if c not in ("sigma_y", "sigma_x", "steep", "px", "py")]
    xs = np.array([float(r[k[0]]) for r in rows]); ys = np.array([float(r[k[1]]) for r in rows])
    o = np.argsort(xs)
    return thin(xs[o], ys[o], 900)


ELEC = [ROLES.index("neg"), ROLES.index("pos")]
ROLLR = [0, 1, 2, 3, 4, 9]
lines = []
for fid, pname, tkey, tag, fn in (("F6", "position 1", 60.0, "60 s of discharge", "F6_iloc_pos1_dch60s__iloc_A_m2.csv"),
                                   ("F6", "position 1", 3060.0, "3060 s of discharge", "F6_iloc_pos1_dch3060s__iloc_A_m2.csv"),
                                   ("F7", "position 1", 3644.165, "60 s of charge", "F7_iloc_pos1_ch60s__iloc_A_m2.csv"),
                                   ("F7", "position 1", 6120.0, "2540 s of charge (6120 s)", "F7_iloc_pos1_ch2540s__iloc_A_m2.csv"),
                                   ("F8", "position 2", 6120.0, "2540 s of charge (6120 s)", "F8_iloc_pos2_ch2540s__iloc_A_m2.csv"),
                                   ("F8", "position 3", 60.0, "60 s of discharge", "F8_iloc_pos3_dch60s__iloc_A_m2.csv"),
                                   ("F8", "position 6", 6120.0, "2540 s of charge (6120 s)", "F8_iloc_pos6_ch2540s__iloc_A_m2.csv"),
                                   ("F9", "curve", 6120.0, "2540 s of charge (6120 s)", "F9_iloc_curve_ch2540s__iloc_A_m2.csv")):
    ox, oy = line_profile(pname, tkey, "iloc", ELEC)
    dx, dy = dig(fn)
    lines.append({"fig": fid, "title": f"{fid}: i_loc across the roll at {pname}, {tag}", "xl": "coordinate along the line (mm)",
                  "yl": "i_loc (A/m²)", "ours": [ox, oy], "ref": [dx, dy], "t": tkey})
for fn, pn in (("F12_T_pos1_pos2_ch2540s__T_pos1_degC.csv", "position 1"), ("F12_T_pos1_pos2_ch2540s__T_pos2_degC.csv", "position 2"),
               ("F12_T_pos3_pos4_ch2540s__T_pos3_degC.csv", "position 3"), ("F12_T_pos3_pos4_ch2540s__T_pos4_degC.csv", "position 4")):
    ox, oy = line_profile(pn, 6120.0, "T", ROLLR)
    dx, dy = dig(fn)
    lines.append({"fig": "F12", "title": f"F12: T across the roll at {pn}, 2540 s of charge (6120 s)", "xl": "y (mm)",
                  "yl": "T (°C)", "ours": [ox, oy], "ref": [dx, dy], "t": 6120.0})
# whole cycle: E, I (ours: every stored state; R1: the decoded probe table; F1 and F11: digitised)
pr = list(csv.DictReader(open(os.path.join(PDIR, "probe.csv"))))
tt = [float(r["t"]) for r in pr]
r1 = [l.strip().split(",") for l in open(os.path.join(ROOT, "data", "comsol_reference", "comsol_cell_voltage_probe.csv"))
      if l[:1].isdigit()]
f1e, f1i, f11t, f11i = (dig("F1_voltage_current__E_cell_V.csv"), dig("F1_voltage_current__I_cell_A.csv"),
                        dig("F11_temperature_current__T_degC.csv"), dig("F11_temperature_current__I_cell_A.csv"))
cycle = {"t": [round(t, 4) for t in tt], "E": [round(float(r["E_V"]), 7) for r in pr],
         "I": [round(float(r["I_A"]), 5) for r in pr], "Tcut": [round(float(r["T_K"]) - 273.15, 5) for r in pr],
         "r1t": [float(a) for a, b in r1], "r1E": [float(b) for a, b in r1], "f1E": f1e, "f1I": f1i, "f11T": f11t,
         "f11I": f11i, "r1diff": [[float(r["t_s"]), float(r["diff_mV"])] for r in csv.DictReader(open(os.path.join(RDIR, "r1.csv")))]}
say(f"lines: {len(lines)} profiles, {sz(lines) / 1e6:.2f} MB; cycle {sz(cycle) / 1e6:.2f} MB")

# ------------------------------------------------------------------------------------------------ targets T1-T16
K = 273.15
fmt = lambda a, d=4: f"{a[0]:.{d}f} … {a[1]:.{d}f}"


def targets_of(meta_, FV_, pr_, r1rows_):
    """T1-T16 of one page extraction (meta.json, fields with T in degC and ln Q_h, probe.csv rows, r1.csv rows):
    (list of (id, quantity, reference, ours, pass, tolerance), RMS by R1 segment, the 6120 s targets)."""
    TI_ = {round(t["t"], 3): k for k, t in enumerate(meta_["times"])}
    at = lambda tkey: meta_["times"][TI_[tkey]]["targets"]
    seg = {}
    for r in r1rows_:
        seg.setdefault(int(r["segment"]), []).append(float(r["diff_mV"]))
    rms = {k: math.sqrt(sum(x * x for x in v) / len(v)) for k, v in seg.items()}
    E = np.array([float(r["E_V"]) for r in pr_]); T_ = np.array([float(r["t"]) for r in pr_])
    Icyc = [float(r["I_A"]) for r in pr_]

    def crossing(level, t0, t1):
        k = np.nonzero((T_ > t0) & (T_ < t1))[0]
        for a_, b_ in zip(k[:-1], k[1:]):
            if (E[a_] - level) * (E[b_] - level) <= 0 and E[a_] != E[b_]:
                return T_[a_] + (level - E[a_]) / (E[b_] - E[a_]) * (T_[b_] - T_[a_])
        return float("nan")

    g6, g0 = at(6120.0), at(0.0)

    def foil_range(r, tkey):
        sel = np.zeros(nn, bool); sel[conn[0][erole[:len(conn[0])] == r].ravel()] = True
        v = FV_[TI_[tkey], sel, FIELDS.index("phis")]; v = v[np.isfinite(v)]
        return [float(v.min()), float(v.max())]
    g6["T9_al_mV"] = foil_range(4, 6120.0); g6["T10_cu_mV"] = foil_range(3, 6120.0)
    tc1 = crossing(2.8, 1000, 3079.1); tc2 = crossing(4.2, 3600, 6143.4)
    i60 = abs(Icyc[int(np.argmin(np.abs(T_ - 60.0)))])
    e0 = float(pr_[1]["E_V"]); e5 = [float(r["E_V"]) for r in pr_ if abs(float(r["t"]) - 3584.1651) < 1e-3 and r["tag"] == "pre"][0]
    TG = [
        ("T1", "1C current", "17.2056 A", f"{i60:.4f} A", abs(i60 / 17.2056 - 1) <= 1e-3, "0.1 %"),
        ("T2", "E(t) against R1, RMS by CC segment", "≤ 5 mV", f"discharge {rms[1]:.3f} mV, charge {rms[3]:.3f} mV",
         rms[1] <= 5 and rms[3] <= 5, "RMS ≤ 5 mV"),
        ("T3", "E at t = 0", "4.0786 V", f"{e0:.5f} V ({1e3 * (e0 - 4.0786):+.2f} mV)", abs(e0 - 4.0786) <= 3e-3, "±3 mV"),
        ("T4", "end of CC discharge: 2.8 V crossing", "3060.6 s (switch 3079.165 s)", f"{tc1:.1f} s (switch 3079.165 s, replay)",
         abs(tc1 - 3060.6) <= 0.005 * 3079.165, "±0.5 %"),
        ("T5", "E at the end of rest 1 (3584.165 s)", "3.1339 V", f"{e5:.5f} V ({1e3 * (e5 - 3.1339):+.2f} mV)",
         abs(e5 - 3.1339) <= 5e-3, "±5 mV"),
        ("T6", "CC charge reaches 4.2 V", "6067.7 s", f"{tc2:.1f} s", abs(tc2 - 6067.7) <= 0.005 * (6143.434 - 3584.165), "±0.5 %"),
        ("T7", "CV charge ends", "7297.849 s", "7297.849 s (replay)", True, "replay"),
        ("T8", "end of the cycle", "7802.849 s", "7802.849 s (replay)", True, "replay"),
        ("T9", "Al foils φ_s − E_cell at 6120 s (span)", "−4.2012 … −0.4374 mV (3.76)",
         f"{fmt(g6['T9_al_mV'], 4)} mV ({g6['T9_al_mV'][1] - g6['T9_al_mV'][0]:.3f})",
         abs(g6['T9_al_mV'][1] - g6['T9_al_mV'][0] - 3.7638) <= 0.2, "span ±0.2 mV"),
        ("T10", "Cu foils φ_s at 6120 s (span)", "0.2292 … 1.8515 mV (1.62)",
         f"{fmt(g6['T10_cu_mV'], 4)} mV ({g6['T10_cu_mV'][1] - g6['T10_cu_mV'][0]:.3f})",
         abs(g6['T10_cu_mV'][1] - g6['T10_cu_mV'][0] - 1.6223) <= 0.1, "span ±0.1 mV"),
        ("T11", "T extremes at 6120 s (rolls and collectors)", "28.3419 … 30.4223 °C",
         f"{g6['T11_uni3_K'][0] - K:.4f} … {g6['T11_uni3_K'][1] - K:.4f} °C",
         abs(g6['T11_uni3_K'][0] - K - 28.3419) <= 0.3 and abs(g6['T11_uni3_K'][1] - K - 30.4223) <= 0.3, "±0.3 K"),
        ("T12", "T on the external domains at 6120 s", "27.6877 … 30.4789 °C",
         f"{g6['T12_ext_K'][0] - K:.4f} … {g6['T12_ext_K'][1] - K:.4f} °C",
         abs(g6['T12_ext_K'][0] - K - 27.6877) <= 0.3 and abs(g6['T12_ext_K'][1] - K - 30.4789) <= 0.3, "±0.3 K"),
        ("T13", "local SOC at 6120 s", "neg 0.33176 … 0.59282; pos 0.16455 … 0.42543",
         f"neg {fmt(g6['T13_soc_neg'], 5)}; pos {fmt(g6['T13_soc_pos'], 5)}",
         max(abs(g6['T13_soc_neg'][0] - 0.33176), abs(g6['T13_soc_neg'][1] - 0.59282), abs(g6['T13_soc_pos'][0] - 0.16455),
             abs(g6['T13_soc_pos'][1] - 0.42543)) <= 0.005, "±0.005"),
        ("T14", "overpotential at t = 0", "neg −0.0736 … 89.007 mV; pos −75.702 … 0.176 mV",
         f"neg {fmt(g0['T14_eta_neg_mV'], 3)} mV; pos {fmt(g0['T14_eta_pos_mV'], 3)} mV",
         max(abs(g0['T14_eta_neg_mV'][1] - 89.007), abs(g0['T14_eta_pos_mV'][0] + 75.702)) <= 2, "±2 mV on the extremes"),
        ("T15", "i_loc: negative at t = 0, |positive| at 6120 s", "neg max 4.3954; pos max 2.2173 A/m²",
         f"neg {fmt(g0['T15_iloc_neg'], 4)}; pos {fmt(g6['T15_absiloc_pos'], 4)} A/m²",
         abs(g0['T15_iloc_neg'][1] / 4.3954 - 1) <= 0.03 and abs(g6['T15_absiloc_pos'][1] / 2.2173 - 1) <= 0.03, "±3 % on the maxima"),
        ("T16", "heat source at 6120 s, ln(Q/(W m⁻³))", "−15.867 … 15.316", f"{fmt(g6['T16_lnq'], 3)}",
         abs(g6['T16_lnq'][1] - 15.316) <= math.log(10), "order of magnitude (max)"),
    ]
    return TG, rms, g6


r1run = list(csv.DictReader(open(os.path.join(RDIR, "r1.csv"))))
TG, rms, g6 = targets_of(meta, FV, pr, r1run)
# the same targets of the run without the heat of mixing (its page extraction, nomix_pdir=, and its R1 table in
# docs/stage5/offset_fix1d), for the rows that compare with the earlier COMSOL solve
TG0 = None
if "nomix_pdir" in OPT:
    m0 = json.load(open(os.path.join(OPT["nomix_pdir"], "meta.json")))
    F0 = np.fromfile(os.path.join(OPT["nomix_pdir"], "fields.f32"), dtype=np.float32).reshape(len(m0["times"]), nn, NF)
    F0[:, :, 0] -= 273.15
    with np.errstate(divide="ignore", invalid="ignore"):
        F0[:, :, qk] = np.where(F0[:, :, qk] > 0, np.log(F0[:, :, qk]), np.nan)
    p0 = list(csv.DictReader(open(os.path.join(OPT["nomix_pdir"], "probe.csv"))))
    TG0, _, _ = targets_of(m0, F0, p0, list(csv.DictReader(open(os.path.join(ROOT, "docs", "stage5", "offset_fix1d",
                                                                              "s5_sp_full_pmass_refsteps_r1.csv")))))
    del F0
# which COMSOL solve each target comes from (guide 29.5): R1 and its switch times are the COMSOL 6.4 solve of 14 April
# 2026, with the approximate heat of mixing; R2 (T11), the stored plot ranges (T9, T10, T12-T16) and the slides come from
# an earlier solve without it; T1 is the model's own 1C current
SOLVE = {"T1": "model input", **{f"T{k}": "R1 solve (6.4, with mixing)" for k in range(2, 9)},
         **{f"T{k}": "earlier solve (without mixing)" for k in range(9, 17)}}
locs = {"min": g6["T11_loc_min"], "max": g6["T11_loc_max"]}
for k, t in enumerate(TG):
    say(f"  {t[0]:4s} {'pass' if t[4] else 'FAIL'}  ours {t[3]}  |  ref {t[2]}" +
        (f"  |  without mixing {TG0[k][3]} ({'pass' if TG0[k][4] else 'FAIL'})" if TG0 else ""))

memmax, newton, wall = 0.0, 0, 0.0
LDIR, LPRE = os.path.dirname(RUNLOG), os.path.basename(RUNLOG)
segs = sorted((f for f in os.listdir(LDIR) if f == LPRE + ".log" or (f.startswith(LPRE + "_r") and f.endswith(".log"))),
              key=lambda f: (len(f), f))                    # the run, then its resumptions _r1, _r2, ...
for f in segs:
    for l in open(os.path.join(LDIR, f)):
        if " t = " in l and "memory" in l:
            memmax = max(memmax, float(l.rsplit("memory", 1)[1].split()[0]))
        if "stored states" in l and "Newton iterations" in l and 0 <= l.find("rejected") < l.find("Newton"):
            parts = l.split(",")                             # cumulative over the resumptions (checkpointed counters)
            newton = int(parts[2].split()[0]); wall = float(parts[3].split()[0])
say(f"run log: {', '.join(segs)}: {newton} Newton iterations, integrator wall {wall:.0f} s, memory peak {memmax:.1f} GB")

# ------------------------------------------------------------------------------------------------ side sections
# (the remaining offset, T13, the fast solver against the first full-cell run's): every number from a committed table in docs/stage5
D5 = os.path.join(ROOT, "docs", "stage5")
OFF = os.path.join(D5, "offset_fix1d")
SEGN = {1: "CC discharge", 2: "rest 1", 3: "CC charge", 4: "CV", 5: "rest 2"}


def sections(path):
    """A table file of several sections, each a comment line ("# ..."), a header and rows: [(comment, [dict rows])]"""
    out, com, hdr = [], "", None
    for r in csv.reader(open(path)):
        if not r or not any(x.strip() for x in r):
            hdr = None; continue
        if r[0].startswith("#"):
            com, hdr = r[0].lstrip("# ").strip(), None; continue
        if hdr is None:
            hdr = [h for h in r]; out.append((com, [])); continue
        out[-1][1].append(dict(zip(hdr, r)))
    return out


def segstats(pairs):
    """pairs: (segment, diff mV) -> {segment: (n, mean, rms, max |.|)}"""
    out = {}
    for k in SEGN:
        v = [x for s_, x in pairs if s_ == k]
        if v:
            out[k] = (len(v), sum(v) / len(v), math.sqrt(sum(x * x for x in v) / len(v)), max(abs(x) for x in v))
    return out


side = {}
# R1 by segment: this run (its own r1.csv: every R1 point, t = 0 included, as run_stage5.jl), the run without the heat
# of mixing, and the 1D prediction (scripts/fix1d_mix_report.py <label>: points.csv)
pts_path = os.path.join(OFF, OPT.get("mixlabel", "full_mix"), "points.csv")
r1seg = {"this run": segstats([(int(r["segment"]), float(r["diff_mV"])) for r in r1run])}
base = list(csv.DictReader(open(os.path.join(OFF, "s5_sp_full_pmass_refsteps_r1.csv"))))
r1seg["without the heat of mixing (s5_sp_full_pmass_refsteps)"] = segstats([(int(r["segment"]), float(r["diff_mV"])) for r in base])
if os.path.exists(pts_path):
    pts = list(csv.DictReader(open(pts_path)))
    if len(pts) == len(r1run) and all(abs(float(a["t_s"]) - float(b["t_s"])) < 1e-6 and abs(float(a["run_mV"]) - float(b["diff_mV"])) < 1e-5
                                      for a, b in zip(pts, r1run)):
        r1seg["1D prediction (the no-mixing run + the 1D heat-of-mixing signature)"] = segstats([(int(r["segment"]), float(r["pred_1d_mV"])) for r in pts])
    else:
        say(f"warning: {pts_path} is not this run's R1 comparison; the 1D prediction is left out")
side["r1seg"] = [{"series": k, "seg": {str(s_): list(v) for s_, v in d.items()}} for k, d in r1seg.items()]
for k, d in r1seg.items():
    say(f"  R1 {k[:40]:40s} " + " | ".join(f"{SEGN[s_]} {v[1]:+.2f}/{v[2]:.2f}" for s_, v in d.items()))
# the two COMSOL solves: the CC-discharge bins (F1 - R1, F1 - our 3D against (A) and -(B)) and the switch times
two = sections(os.path.join(OFF, "two_solves.csv"))
side["bins"] = two[0][1]
side["switches"] = [r for r in two[1][1] if r.get("switch")]
# the decomposition of the no-mixing run's error, the predicted errors, the segregated emulation, the ablation count
dec = sections(os.path.join(OFF, "decomposition.csv"))
side["decomp"] = {"rms3d": dec[0][0].split("rms of the 3D error itself")[1].strip(), "best": dec[0][1][0],
                  "mix": next(r for r in dec[0][1] if r["signature_2"] == "mix_approx"), "pred": dec[1][1]}
side["emulation"] = [r for r in sections(os.path.join(OFF, "segregated_emulation.csv"))[0][1]
                     if r["variant"] in ("seg1", "seg2", "seg3", "seg10", "A_target")]
side["ablations"] = len([r for r in sections(os.path.join(OFF, "ablation.csv"))[0][1] if r["variant"] != "pm_ref"])  # less the baseline
# T13: the location study (branch t13, on the no-mixing run) and, when present, the same study on this run
def t13(dirn):
    d = os.path.join(D5, dirn) if dirn else D5
    if not os.path.exists(os.path.join(d, "t13_check.csv")):
        return None
    chk = list(csv.DictReader(open(os.path.join(d, "t13_check.csv"))))
    loc = [r for r in csv.DictReader(open(os.path.join(d, "t13_locations.csv"))) if r["rank"] == "1"]
    inte = [r for r in csv.DictReader(open(os.path.join(d, "t13_interior.csv"))) if r["rule"] == "ends+unpaired"]   # sheet ends cut at d, unpaired coatings excluded
    return {"check": chk, "loc": loc, "interior": inte}
side["t13"] = t13("")
side["t13run"] = t13(OPT.get("t13dir", "t13_production"))
img = os.path.join(D5, "t13_slide24.png")
if os.path.exists(img):
    from PIL import Image as _Im
    im = _Im.open(img).convert("RGB")
    w = min(1100, im.width); im = im.resize((w, round(im.height * w / im.width)), _Im.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=72, optimize=True)
    side["t13img"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
# the fast solver against the first full-cell run's (the exact comparison run, lumped particle, default steps, to 4700 s)
cmpf = os.path.join(D5, "compare_s5_full_replay_Nr10_rtol0.001__s5_full_replay_Nr10_rtol0.001_mn_pir0_theta0.5_gamma4_tend4700.csv")
if os.path.exists(cmpf):
    cr = list(csv.DictReader(open(cmpf)))
    col = lambda k: [abs(float(r[k])) for r in cr]
    side["cmp"] = {"n": len(cr), "tmax": max(float(r["t"]) for r in cr), "dE": max(col("dE_V")),
                   "dT": max(max(col("dTmin_K")), max(col("dTmax_K"))), "diapp": max(col("diapp_rel")),
                   "blocks": {k: max(col(k)) for k in ("dw_lnc", "dw_phil", "dw_phis_E", "dw_theta", "dw_iapp", "dw_T")},
                   "t": [round(float(r["t"]), 3) for r in cr], "lgdE": [round(math.log10(max(abs(float(r["dE_V"])), 1e-16)), 3) for r in cr]}
    say(f"fast solver vs the first full-cell run: {len(cr)} common states, max |dE| {side['cmp']['dE']:.2e} V, max |dT| {side['cmp']['dT']:.2e} K")
# the run's settings and solver threads (the run log's header line)
hdrl = ""
for f in segs:
    for l in open(os.path.join(LDIR, f)):
        if l.startswith("== Stage 5:"):
            hdrl = l.strip(); break
    if hdrl:
        break
side["settings"] = {"mixing_heat": meta.get("mixing_heat", "none"), "particle_mass": meta.get("particle_mass", "consistent"),
                    "header": hdrl, "log": LPRE, "segments": segs}
side["sheet_checks"] = meta.get("sheet_checks", {})

# ------------------------------------------------------------------------------------------------ slide images
from PIL import Image
IMGS = {}
import re
USED = set(re.findall(r'"(slide\d+_image\d+\.png)"', open(os.path.join(ROOT, "scripts", "stage5_page_template.html")).read()))
for f in sorted(os.listdir(MEDIA)):
    if f not in USED:
        continue
    if not f.endswith(".png") or f.startswith(("._", "slide01", "slide02", "slide03", "slide28", "slide29")) or "image3." in f:
        continue
    im = Image.open(os.path.join(MEDIA, f)).convert("RGB")
    w = 1000 if im.width > 1000 else im.width
    im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=68, optimize=True)
    IMGS[f] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
say(f"images: {len(IMGS)}, {sum(len(v) for v in IMGS.values()) / 1e6:.2f} MB")

# ------------------------------------------------------------------------------------------------ assemble
sl_xyz = X[sl_].astype(np.float32)
f5 = [{"name": r["position"], "p0": [float(r["x_min_m"]), float(r["y_min_m"]), float(r["z_min_m"])],
       "p1": [float(r["x_max_m"]), float(r["y_max_m"]), float(r["z_max_m"])]} for r in pos5.values()]
steps = list(csv.DictReader(open(os.path.join(RDIR, "steps.csv"))))
FDEF = {"T": ["T", "°C"], "phis": ["φ_s drop (Cu side: φ_s; Al side: φ_s − E_cell)", "mV"], "phil": ["φ_l", "mV"],
        "cl": ["c_l", "mol/m³"], "soc": ["local SOC (particle average, c_s/c_s,max)", "–"], "iloc": ["i_loc", "A/m²"],
        "q": ["ln Q_h (W/m³)", "–"]}
DATA = {
    "run": RUN, "times": [{"t": t["t"], "label": t["label"], "source": t["source"], "E": t["E"], "I": t["I"]} for t in meta["times"]],
    "fields": [{"key": k, "name": FDEF[k][0], "unit": FDEF[k][1]} for k in FIELDS],
    "roles": RNAME, "roleGroup": GROUP_OF_ROLE, "groups": GROUPS,
    "viewer": viewer, "layer": layer, "unroll": unroll, "lines": lines, "cycle": cycle,
    "slaves": b64gz(sl_xyz), "nslaves": int(len(sl_)), "f5": f5,
    "targets": [{"id": t[0], "what": t[1], "ref": t[2], "ours": t[3], "pass": bool(t[4]), "tol": t[5], "solve": SOLVE[t[0]],
                 "nomix": TG0[k][3] if TG0 else None, "pass_nomix": bool(TG0[k][4]) if TG0 else None}
                for k, t in enumerate(TG)],
    "T11loc": {k: [float(x) for x in v] for k, v in locs.items()},
    "mesh": dict(meta["mesh"], domains=len(role_of_dom), zlayers=[float(z) for z in zlay], conv_tri=man["arrays"]["conv_tri"][0],
                 conv_quad=man["arrays"]["conv_quad"][0]),
    "stats": {"stored": len(steps), "newton": newton, "wall": wall, "memGB": memmax,
              "rms": {str(k): v for k, v in rms.items()}},
    "images": IMGS,
    "side": side,
}
tpl = open(os.path.join(ROOT, "scripts", "stage5_page_template.html")).read()
html = tpl.replace("/*DATA*/null", json.dumps(DATA, separators=(",", ":"), allow_nan=False))
open(OUT_HTML, "w").write(html)
say(f"written {OUT_HTML}: {len(html) / 1e6:.2f} MB")
