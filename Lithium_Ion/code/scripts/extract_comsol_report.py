#!/usr/bin/env python3
"""Extract the COMSOL model report (HTML export) into plain, greppable files, read-only.

The report "Jelly Roll.html" (with its folder "Jelly Roll_files/") was exported by the user from the
open model 3D_prismatic_cell_compact.mph in COMSOL 6.4 (Build 429). It lists, for every node, the
settings COMSOL evaluated (including defaults the .mph leaves implicit), the variables each physics
feature defines (name, expression, unit, selection), the weak expressions and constraints it adds,
the shape functions, the equations (as images), the solver log, and the result tables.

Writes into <out>/:
    report_outline.md      every heading, settings table, image and log line in document order;
                           cells longer than 300 characters (entity lists) are shortened
    variables.csv          every row of every "Name | Expression | Unit | Description | Selection" table
    weak_expressions.csv   every weak-form contribution the features add
    constraints.csv        every constraint row
    shape_functions.csv    every shape-function row (dependent variable, element family and order)
    settings.csv           every "Description | Value (| Unit)" row, with its section and table caption
    images.csv             every image: section, file, kind (equation, plot group, view, ...), size
    solver_log.txt         the compile and solver logs (machine name redacted)
and into <ref>/ (data/comsol_reference/):
    report_probe_table1.csv        Probe Table 1 as printed in the report (5 significant figures)
    report_maxmin_temperature.csv  "Maximum and Minimum Values" as printed

Usage:
    python3 scripts/extract_comsol_report.py "docs/comsol_report/Jelly Roll.html" \
        docs/comsol_report/extracted data/comsol_reference

Standard library only.
"""
import csv
import os
import re
import struct
import sys
from html.parser import HTMLParser

LONG = 300


class Report(HTMLParser):
    """Flatten the report into blocks: heading, table, image, para, code."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.stack = []
        self.text = []
        self.table = None
        self.row = None
        self.cell = None
        self.caption = None
        self.in_caption = False
        self.heading = None
        self.div_class = None
        self.para = None
        self.sup = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.heading = [int(tag[1]), ""]
        elif tag == "table":
            self.table = dict(caption="", rows=[])
        elif tag == "caption":
            self.in_caption = True
            self.caption = ""
        elif tag == "tr" and self.table is not None:
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = dict(th=(tag == "th"), text="")
        elif tag == "img":
            self.blocks.append(dict(kind="img", src=a.get("src", ""), alt=a.get("alt", ""),
                                    w=a.get("width", ""), h=a.get("height", "")))
        elif tag == "div":
            self.div_class = a.get("class")
            if self.div_class in ("Code", "CodeLast", "TableHeading", "ReportTitle"):
                self.para = ""
        elif tag == "p" and self.table is None:
            self.para = ""
        elif tag == "span" and a.get("class") == "SuperscriptBodyText":
            self.sup = True

    def handle_endtag(self, tag):
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6") and self.heading:
            self.blocks.append(dict(kind="heading", level=self.heading[0], text=self.heading[1].strip()))
            self.heading = None
        elif tag == "caption":
            self.in_caption = False
            self.table["caption"] = re.sub(r"\s+", " ", self.caption).strip()
        elif tag in ("td", "th") and self.cell is not None:
            self.cell["text"] = re.sub(r"\s+", " ", self.cell["text"]).strip()
            self.row.append(self.cell)
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.table["rows"].append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            self.blocks.append(dict(kind="table", **self.table))
            self.table = None
        elif tag == "div" and self.para is not None and self.div_class:
            kind = {"Code": "code", "CodeLast": "code", "TableHeading": "tablehead", "ReportTitle": "title"}[self.div_class]
            self.blocks.append(dict(kind=kind, text=self.para.rstrip()))
            self.para = None
            self.div_class = None
        elif tag == "p" and self.para is not None and self.table is None:
            t = re.sub(r"\s+", " ", self.para).strip()
            if t:
                self.blocks.append(dict(kind="para", text=t))
            self.para = None
        elif tag == "span":
            self.sup = False

    def handle_data(self, data):
        if self.sup:
            data = {"2": "²", "3": "³", "-1": "⁻¹"}.get(data, "^" + data)
        if self.heading is not None:
            self.heading[1] += data
        elif self.in_caption:
            self.caption += data
        elif self.cell is not None:
            self.cell["text"] += data
        elif self.para is not None:
            self.para += data


def shorten(s, n=LONG):
    if len(s) <= n:
        return s
    tokens = len(re.findall(r"\d+(?:–\d+)?", s))
    return s[:n - 60].rstrip(", ") + f" … [{len(s)} characters, {tokens} entity tokens; full list in the HTML]"


def redact(s):
    """Machine and user names are not model information. The report separates words with non-breaking
    spaces, so match any whitespace (Python's \\s includes U+00A0)."""
    s = re.sub(r"(in\s+total\s+on\s+)[^\s.]+", r"\1<host>", s)
    s = re.sub(r"(on\s+host\s+|Host:\s*)[^\s.]+", r"\1<host>", s)
    return re.sub(r"([A-Za-z]:\\+Users\\+)[^\\\s]+", r"\1<user>", s)


def kind_of(fname):
    for pre, k in (("equ_", "equation"), ("pg_", "plot group"), ("phys_", "physics selection view"),
                   ("mesh_", "mesh view"), ("sel_", "selection view"), ("mat_", "material view/function plot"),
                   ("geom_", "geometry view"), ("func_", "function plot"), ("cpl_", "coupling selection view"),
                   ("mph_", "multiphysics selection view"), ("pair_", "pair selection view"),
                   ("prb_", "probe selection view")):
        if fname.startswith(pre):
            return k
    return "other"


def png_size(path):
    try:
        with open(path, "rb") as f:
            h = f.read(24)
        if h[:8] == b"\x89PNG\r\n\x1a\n":
            return struct.unpack(">II", h[16:24])
    except OSError:
        pass
    return ("", "")


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)
    html, out, ref = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    os.makedirs(ref, exist_ok=True)
    p = Report()
    p.feed(open(html, encoding="utf-8").read())
    files_dir = os.path.dirname(html)

    # section path for every block
    path = []
    sections = []
    for b in p.blocks:
        if b["kind"] == "heading":
            lvl = b["level"]
            path = [x for x in path if x[0] < lvl] + [(lvl, b["text"])]
        sections.append(" > ".join(t for _, t in path))

    def w(name, header):
        f = open(os.path.join(out, name), "w", newline="")
        cw = csv.writer(f, lineterminator="\n")
        cw.writerow(header)
        return f, cw

    fv, cv = w("variables.csv", ["section", "name", "expression", "unit", "description", "selection", "details"])
    fw, cwk = w("weak_expressions.csv", ["section", "weak_expression", "integration_order", "integration_frame", "selection"])
    fc, cc = w("constraints.csv", ["section", "constraint", "constraint_force", "shape_function", "selection", "details"])
    fs, cs = w("shape_functions.csv", ["section", "name", "shape_function", "unit", "description", "shape_frame", "selection"])
    ft, ct = w("settings.csv", ["section", "table", "description", "value", "unit"])
    fi, ci = w("images.csv", ["section", "file", "kind", "display_w", "display_h", "pixel_w", "pixel_h"])
    md = ["# COMSOL model report, outline", "",
          "Generated by `scripts/extract_comsol_report.py` from `docs/comsol_report/Jelly Roll.html` (COMSOL 6.4,",
          "Build 429, report date 12 Oct 2026; model file 3D_prismatic_cell_compact.mph). Cells longer than",
          f"{LONG} characters (entity lists) are shortened; variables, weak expressions, constraints and shape",
          "functions are in the CSV files next to this one, not repeated here. Images: `../Jelly Roll_files/`.", ""]
    log = []
    probe, maxmin = None, None
    n_counts = dict(variables=0, weak=0, constraints=0, shapes=0, settings=0, images=0)
    for b, sec in zip(p.blocks, sections):
        k = b["kind"]
        if k == "heading":
            md += ["", "#" * min(b["level"] + 1, 6) + " " + b["text"], ""]
        elif k == "tablehead":
            md += [f"**{b['text'].strip()}**", ""]
        elif k == "title":
            md += [f"**{b['text'].strip()}**", ""]
        elif k == "para":
            md += [redact(b["text"]), ""]
        elif k == "code":
            log.append(redact(b["text"]))
            if not md[-1].startswith("    ") and md[-1] != "*(log lines: solver_log.txt)*":
                md += ["*(log lines: solver_log.txt)*", ""]
        elif k == "img":
            fn = os.path.basename(b["src"])
            pw, ph = png_size(os.path.join(files_dir, b["src"]))
            ci.writerow([sec, fn, kind_of(fn), b["w"], b["h"], pw, ph])
            n_counts["images"] += 1
            md += [f"![{fn}](../{b['src'].replace(' ', '%20')}) `{fn}`", ""]
        elif k == "table":
            rows = b["rows"]
            if not rows:
                continue
            hdr = [c["text"] for c in rows[0]] if all(c["th"] for c in rows[0]) else None
            body = rows[1:] if hdr else rows
            vals = [[c["text"] for c in r] for r in body]
            H = tuple(hdr or ())
            if H[:5] == ("Name", "Expression", "Unit", "Description", "Selection"):
                for r in vals:
                    r = r + [""] * (6 - len(r))
                    cv.writerow([sec, r[0], r[1], r[2], r[3], shorten(r[4]), r[5]])
                    n_counts["variables"] += 1
                md += [f"*({len(vals)} variables: variables.csv)*", ""]
                continue
            if H == ("Weak expression", "Integration order", "Integration frame", "Selection"):
                for r in vals:
                    cwk.writerow([sec, r[0], r[1], r[2], shorten(r[3])])
                    n_counts["weak"] += 1
                md += [f"*({len(vals)} weak expressions: weak_expressions.csv)*", ""]
                continue
            if H[:2] == ("Constraint", "Constraint force"):
                for r in vals:
                    r = r + [""] * (5 - len(r))
                    cc.writerow([sec, r[0], r[1], r[2], shorten(r[3]), r[4]])
                    n_counts["constraints"] += 1
                md += [f"*({len(vals)} constraints: constraints.csv)*", ""]
                continue
            if H[:2] == ("Name", "Shape function"):
                for r in vals:
                    r = r + [""] * (6 - len(r))
                    cs.writerow([sec, r[0], r[1], r[2], r[3], r[4], shorten(r[5])])
                    n_counts["shapes"] += 1
                md += [f"*({len(vals)} shape functions: shape_functions.csv)*", ""]
                continue
            if H[:2] == ("Time (s)",) or (H and H[0] == "Time (s)"):
                flat = [r[0] for r in vals] if all(len(r) == 1 for r in vals) else None
                pairs = [(r[0], r[1]) for r in vals if len(r) >= 2]
                probe = (H, pairs)
                md += [f"*(Probe Table 1: {len(pairs)} rows, data/comsol_reference/report_probe_table1.csv)*", ""]
                continue
            if H == ("X", "Y", "Z", "Temperature (degC)"):
                maxmin = (H, vals)
            if H in (("Description", "Value"), ("Description", "Value", "Unit")):
                for r in vals:
                    r = r + [""] * (3 - len(r))
                    ct.writerow([sec, b["caption"], r[0], shorten(r[1]), r[2]])
                    n_counts["settings"] += 1
            # every other table (and the settings tables) as Markdown
            cap = b["caption"]
            if cap:
                md += [f"*{cap}*", ""]
            ncol = max(len(r) for r in ([hdr] if hdr else []) + vals) if (hdr or vals) else 1
            head = hdr if hdr else [""] * ncol
            md.append("| " + " | ".join(shorten(x).replace("|", "\\|") for x in head + [""] * (ncol - len(head))) + " |")
            md.append("|" + "---|" * ncol)
            for r in vals:
                md.append("| " + " | ".join(shorten(redact(x)).replace("|", "\\|") for x in r + [""] * (ncol - len(r))) + " |")
            md.append("")
    for f in (fv, fw, fc, fs, ft, fi):
        f.close()
    with open(os.path.join(out, "report_outline.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "solver_log.txt"), "w") as f:
        f.write("# Compile and solver logs as printed in the COMSOL report (machine name redacted)\n")
        f.write("\n".join(log) + "\n")

    # Probe table: the report prints it as one column of alternating time/value cells or as pairs
    if probe is None:
        raise SystemExit("Probe Table 1 not found")
    H, pairs = probe
    if not pairs:
        raise SystemExit("Probe Table 1 has no rows")
    t = [float(a) for a, _ in pairs]
    v = [float(c) for _, c in pairs]
    assert all(t[i + 1] >= t[i] for i in range(len(t) - 1)), "probe time not monotone"
    assert abs(t[-1] - 7802.8) < 0.1 and all(2.7 <= x <= 4.3 for x in v), "probe table implausible"
    with open(os.path.join(ref, "report_probe_table1.csv"), "w", newline="") as f:
        f.write("# COMSOL Probe Table 1 as printed in the model report (docs/comsol_report/Jelly Roll.html, section 4.3.1)\n")
        f.write("# column: 'Electric potential (V), Average: Boundary Probe 1 {avh1}'; boundary probe bnd1 = average of\n")
        f.write("# liion2.phis over boundary 6527 (report 4.1.6: integration method, order 4) = cell voltage (boundary 6786 grounded)\n")
        f.write("# printed to 5 significant figures; the full-precision table is comsol_cell_voltage_probe.csv (decoded from\n")
        f.write("# tabledata1.mphbin); scripts/check_report_tables.py asserts the two agree to the printed precision\n")
        f.write("# status: COMSOL model output (verification reference, not measured data)\n")
        cw = csv.writer(f, lineterminator="\n")
        cw.writerow(["t_s", "E_cell_V"])
        for a, c in pairs:
            cw.writerow([a, c])
    if maxmin is not None:
        with open(os.path.join(ref, "report_maxmin_temperature.csv"), "w", newline="") as f:
            f.write("# COMSOL 'Maximum and Minimum Values' table as printed in the model report (section 4.3.2)\n")
            f.write("# Max/min volume of T in plot group pg23 (Temperature) at t = 6120 s; first row = min, second = max\n")
            f.write("# the max location equals report 4.1.7 'Cut Point 3D 1' (0.0875, 0.013812, 0.16485) m\n")
            f.write("# status: COMSOL model output (verification reference, not measured data)\n")
            cw = csv.writer(f, lineterminator="\n")
            cw.writerow(["kind", "x_m", "y_m", "z_m", "T_degC"])
            for kind, r in zip(("min", "max"), maxmin[1]):
                cw.writerow([kind] + r)
    print(f"{len(p.blocks)} blocks; " + ", ".join(f"{k} {v}" for k, v in n_counts.items())
          + f"; probe rows {len(pairs)}; log lines {len(log)}")


if __name__ == "__main__":
    main()
