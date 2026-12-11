#!/usr/bin/env python3
"""Extract the model definition from a COMSOL .mph file, read-only.

An .mph is a zip archive. The full model definition is plain XML in
`dmodel.xml` (or in the newest `savepoint*/model.zip` -> `dmodel.xml` when the
file carries save points). `smodel.json` holds the model-builder tree with the
settings COMSOL shows in the GUI. Meshes, geometry and solutions are COMSOL
binary formats and are NOT parsed here.

This script never writes to the .mph. It streams the members it needs through
`zipfile` and writes plain-text outputs:

    <out>/dmodel_feature_dump.txt   every feature node: path, op, name,
                                    selection, params, property values
    <out>/smodel_tree.txt           model-builder tree (labels, types)
    <out>/smodel_settings.txt       every GUI setting of every node
    <out>/modelinfo.xml             COMSOL version, title, physics list
    <out>/interp_tables/*.csv       every interpolation table found

Usage:
    python3 scripts/extract_mph.py 3D_prismatic_cell_compact.mph docs/extracted

Standard library only (Python >= 3.8).
"""
import csv
import json
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

FEATURE_TAGS = {
    "Physics", "PhysicsFeature", "MultiphysicsCoupling", "Material",
    "MaterialModel", "FunctionFeature", "Expr", "ModelParam", "GeomFeature",
    "GeomSequence", "MeshSequence", "MeshFeature", "Study", "StudyFeature",
    "SolverSequence", "SolverFeature", "SelectionFeature", "Cpl", "Pair",
    "ProbeFeature", "Coordsys", "CommonFeature", "ModelNode",
    "ComponentProbeFeature", "ResultFeature", "DatasetFeature",
    "NumericalFeature", "TableFeature",
}


def pick_dmodel(zf):
    """Return the member name of the newest dmodel.xml in the archive."""
    names = zf.namelist()
    saves = sorted(n for n in names if re.match(r"savepoint\d+/model\.zip$", n))
    if saves:
        # newest save point wins; caller handles the nested zip
        return saves[-1]
    if "dmodel.xml" in names:
        return "dmodel.xml"
    raise SystemExit("no dmodel.xml or savepoint*/model.zip in archive")


def read_dmodel(path):
    with zipfile.ZipFile(path) as zf:
        member = pick_dmodel(zf)
        data = zf.read(member)
        if member.endswith("model.zip"):
            import io
            with zipfile.ZipFile(io.BytesIO(data)) as inner:
                data = inner.read("dmodel.xml")
        extras = {}
        for n in ("smodel.json", "modelinfo.xml",
                  "fileversion"):
            if n in zf.namelist():
                extras[n] = zf.read(n)
    return member, data, extras


def decode_matrix(v):
    """Decode COMSOL's 'n|1,'a'|1,'b'' and 'r|c,'a','b'' matrix strings.

    Returns a list of rows (lists of strings). Falls back to [v].
    """
    if v is None:
        return []
    if "|" not in v:
        return [[v]]
    parts = v.split("|")
    rows = []
    for p in parts[1:]:
        # each row: count,'a','b',...
        items = re.findall(r"'((?:[^']|'')*)'", p)
        rows.append([s.replace("''", "'") for s in items])
    return rows


def flat(v):
    rows = decode_matrix(v)
    if len(rows) == 1 and len(rows[0]) == 1:
        return rows[0][0]
    if all(len(r) == 1 for r in rows):
        return "[" + ", ".join(r[0] for r in rows) + "]"
    return "[" + "; ".join(", ".join(r) for r in rows) + "]"


def selection_text(el):
    sel = el.find("selection")
    if sel is None:
        return ""
    named = sel.find("named")
    if named is not None and named.text:
        return "named " + named.text.strip()
    ex = sel.find("explicit")
    if ex is not None:
        ents = ex.get("entities", "")
        n = len(ents.split(",")) if ents else 0
        return f"explicit dim={ex.get('dim')} entity-tokens={n}" + (
            f" [{ents[:80]}...]" if len(ents) > 80 else (f" [{ents}]" if ents else " (all / default)"))
    return "selection (other)"


def node_label(el):
    return f"{el.tag} tag={el.get('tag')} op={el.get('op') or ''} name={el.get('name') or ''}"


def dump_features(root, out):
    """Depth-first dump of every feature-like node with its parameters."""
    lines = []

    def walk(el, path):
        is_feat = el.tag in FEATURE_TAGS and el.get("tag") is not None
        p = path
        if is_feat:
            p = path + "/" + el.get("tag")
            lines.append("")
            flags = el.find("entityFlags")
            disabled = flags is not None and "DISABLED" in (flags.text or "")
            lines.append(f"### {p}  [{el.tag}] op={el.get('op') or ''} name={el.get('name') or ''}"
                         + ("   <<DISABLED>>" if disabled else ""))
            s = selection_text(el)
            if s:
                lines.append(f"    selection: {s}")
            # T=33 physics params
            for prm in el.findall("param"):
                lines.append(f"    param {prm.get('param')} = {flat(prm.get('value'))}")
            # T=30 property values; keep the preceding XML comment as label
            last_comment = None
            for ch in list(el):
                if ch.tag is ET.Comment:
                    last_comment = (ch.text or "").strip()
                    continue
                if ch.tag == "propertyValue":
                    val = ch.get("value")
                    vm = ch.get("valueMatrix")
                    shown = val if val is not None else (flat(vm) if vm else "")
                    if vm and val is not None and flat(vm) != val:
                        shown = f"{val}  (matrix {flat(vm)})"
                    if ch.find("Selection") is not None and not shown:
                        last_comment = None
                        continue
                    lines.append(f"    prop {ch.get('name')} = {shown}" + (f"   # {last_comment}" if last_comment else ""))
                elif ch.tag == "expressions":
                    lines.append(f"    expr {ch.get('name')} = {ch.get('expr')}   # {ch.get('descr') or ''}")
                elif ch.tag in ("key",):
                    pass
                last_comment = None
        for ch in list(el):
            if ch.tag is ET.Comment:
                continue
            walk(ch, p)

    walk(root, "")
    text = "\n".join(lines) + "\n"
    # solver logs name the machine COMSOL ran on; that is not model information, so drop it
    text = re.sub(r"(cores in total on )[^\s.]+", r"\1<host>", text)
    with open(os.path.join(out, "dmodel_feature_dump.txt"), "w") as f:
        f.write(text)
    return len(lines)


def dump_interp_tables(root, out):
    """Write every Interpolation function's table to CSV.

    COMSOL stores local tables as a propertyValue named p:table (a matrix).
    The parent Material (if any) is used in the filename.
    """
    tdir = os.path.join(out, "interp_tables")
    os.makedirs(tdir, exist_ok=True)
    written = []
    parent_of = {}
    for par in root.iter():
        for ch in list(par):
            parent_of[ch] = par

    def owner(el):
        chain = []
        cur = el
        while cur in parent_of:
            cur = parent_of[cur]
            if cur.tag in ("Material", "MaterialModel", "Physics", "PhysicsFeature") and cur.get("tag"):
                chain.append(cur.get("tag"))
        return "_".join(reversed(chain)) or "global"

    for el in root.iter("FunctionFeature"):
        if el.get("op") != "Interpolation":
            continue
        props = {}
        for ch in el.findall("propertyValue"):
            props[ch.get("name")] = ch.get("value") if ch.get("value") is not None else ch.get("valueMatrix")
        table = props.get("p:table")
        fname = props.get("p:funcname") or props.get("p:funcs") or el.get("tag")
        funcs = decode_matrix(props.get("p:funcs")) if props.get("p:funcs") else []
        if not table:
            continue
        rows = decode_matrix(table)
        base = f"{owner(el)}_{el.get('tag')}"
        path = os.path.join(tdir, base + ".csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            f.write(f"# COMSOL interpolation function {el.get('tag')} owned by {owner(el)}\n")
            f.write(f"# funcs: {funcs}\n")
            for k in ("p:interp", "p:extrap", "p:argunit", "p:fununit"):
                if k in props:
                    f.write(f"# {k[2:]}: {flat(props[k])}\n")
            for r in rows:
                w.writerow(r)
        written.append((path, len(rows), funcs))
    return written


def dump_smodel(blob, out):
    d = json.loads(blob)
    tree, sett = [], []

    def walk(x, depth=0, path=""):
        if not isinstance(x, dict):
            return
        p = path + "/" + str(x.get("tag", ""))
        tree.append("  " * depth + f"[{x.get('apiClass','')}] {x.get('label','')} | tag={x.get('tag','')} type={x.get('type','')}")
        sett.append(f"\n### {p} :: {x.get('label','')} [{x.get('type','')}]")
        for s in x.get("settings", []):
            sett.append("    " + json.dumps(s, ensure_ascii=False))
        for n in x.get("nodes", []):
            walk(n, depth + 1, p)

    walk(d)
    with open(os.path.join(out, "smodel_tree.txt"), "w") as f:
        f.write("\n".join(tree) + "\n")
    with open(os.path.join(out, "smodel_settings.txt"), "w") as f:
        f.write("\n".join(sett) + "\n")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    mph, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    member, data, extras = read_dmodel(mph)
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    parser.feed(data)
    root = parser.close()
    n = dump_features(root, out)
    tabs = dump_interp_tables(root, out)
    if "smodel.json" in extras:
        dump_smodel(extras["smodel.json"], out)
    for k, name in (("modelinfo.xml", "modelinfo.xml"),
                    ("fileversion", "fileversion.txt")):
        if k in extras:
            data_k = extras[k]
            if k == "modelinfo.xml":  # drop identifying metadata; it is not model information
                data_k = re.sub(rb"<batchLicInfo[^>]*/>", b"", data_k)
            data_k = data_k.replace(b"\r\n", b"\n")
            with open(os.path.join(out, name), "wb") as f:
                f.write(data_k)
    print(f"read {member}: {len(data)/1e6:.2f} MB; feature dump {n} lines; "
          f"{len(tabs)} interpolation tables")
    for p, nrow, funcs in tabs:
        print(f"  {os.path.relpath(p, out)}: {nrow} rows, funcs={funcs}")


if __name__ == "__main__":
    main()
