# What it took to build the 3D prismatic Li-ion reimplementation

Hand-maintained. The generated records sit next to it: `setup_session.md` (how the repository was set up, from the
coordinator session and the setup agent), `dialog.md` and `battery_build_log.md` (every later session in this
repository), `../logs/` (every remote run in full). This file is the reading of those records: what went in, what came
out, what was decided by whom, what failed and how it was fixed, and where each stage stands.

**Rule for every session:** when a stage lands (or fails), add to section 7 what it took, what failed and the fix, and
update sections 3–6. Commit this file with the code (CLAUDE.md, "Testing and commits").

---

## 1. Inputs and what each yielded

| Input | Where | How it was read | What it yielded |
|---|---|---|---|
| `3D_prismatic_cell_compact.mph` (627 MB, COMSOL 6.4.0.343) | repository root (untracked) | it is a zip: `dmodel.xml` with `scripts/extract_mph.py`; `smodel.json` (GUI tree with evaluated SI values) | every feature, parameter, material function and table, selection, study and solver setting, and the stored solver logs (`docs/extracted/`, `data/parameters.csv`, `data/tables/`, `data/protocol.csv`, `data/solver_settings.csv`) |
| `mesh1.mphbin` inside the .mph | (archive member) | `scripts/decode_mesh_geometry.py`: layout inferred by inspection, self-checked against the element counts | the reference mesh: 607,456 vertices, every element with its domain; per-domain boxes and volumes (`data/geometry_domains.csv`), the resolution through and along the layers, the can and collector shapes |
| `tabledata1.mphbin`, `tabledata2.mphbin` | (archive members) | `scripts/decode_comsol_tables.py` | Probe Table 1 (cell voltage, 179 rows, full precision) and the T extremes at 6120 s (`data/comsol_reference/`) |
| `can_geometry.mphbin`, `collector_geometry.mphbin` | repository root | inspected only: Parasolid transmit data | nothing directly; their shapes come from the decoded mesh |
| `prismatic_li_battery_3D.pptx` (29 slides) | repository root (untracked) | `scripts/extract_pptx.py` | slide text, 50+ figures, the verification targets T1–T16 and F1–F13 (`docs/pptx/`) |
| COMSOL model report `Jelly Roll.html` (COMSOL 6.4 Build 429, 12 Oct 2026) | the lab's shared storage; copy in `docs/comsol_report/` (HTML local only) | `scripts/extract_comsol_report.py`; equation images read one by one | the compiled equations of every node (69 images transcribed), 1656 variables, 23 weak expressions, 3 constraints, all settings; the printed tables; mesh and geometry statistics (`docs/comsol_report/`, guide §28) |
| BDM User's Guide 6.4 and two application notes | doc.comsol.com; `literature/comsol_docs/` (git-ignored) | read page by page | the interface's documented equations and defaults (guide §24.2–24.3) |
| Crossref | api.crossref.org | `scripts/crossref_lookup.py` | DOIs for the primary sources (`docs/crossref_results.txt`, `docs/sources_to_fetch.md`); pointers only |
| V7 CO₂R guide; N₂ plasma guide; guides of the group's other CO₂R models; [the CO₂R project's agent memory notes] | the user's other projects (read-only) | read; an Explore agent digested the post-V7 numerics | the solver stack, numerics rules N1–N24 and the lessons (guide §9–§13, §10, §21) |

## 2. How the extraction can be repeated

All extractions are scripts, re-runnable from the source files, and were checked by regenerating into a scratch
directory and diffing (identical). Commands: `docs/comsol_model_summary.md` (top) and `README.md`. Three scripts check
the decoders against independent numbers: `check_report_tables.py` (report tables and mesh statistics),
`report_dof_count.py` (883,557 DOFs of the initialisation, from the decoded mesh, equal to the log), and the
self-checks inside `decode_mesh_geometry.py` and `decode_comsol_tables.py`.

## 3. Decisions and who made them

| Decision | By | When | Where it shows |
|---|---|---|---|
| Build a staged guide and a ready folder for a new session; model it on the plasma and CO₂R guides | user | 12 Oct 21:31 | the whole repository |
| The V7 CO₂R guide is the baseline; everything learned since must be in the guide and used in the stages | user | 21:33 | guide §10 (N1–N24) and the stage plans |
| A 3D viewer page like the viewer of one of our models, after the main deliverables | user | 21:35 | `docs/viewer/` (Stage-3/4 mesh plan shown) |
| Track the build history in the repository | user | 21:36 | `build_history/`, CLAUDE.md rule |
| The goal is an **exact reimplementation of the model in Julia**; nobody runs COMSOL | user | 22:20 | guide §24–§27, identity checklist §25, deviation register |
| The model report is input; the user can open the 6.4 model | user (by providing it) | 22:34 | guide §28, `docs/comsol_report/`, `docs/comsol_exports_needed.md` |
| Finite volumes for production, with a 1D FE mirror in Stage 1; a 3D FE mirror decided at the Stage-4 gate | setup agent (recommendation) | 22:25 (approx.) | guide §26; superseded by the route decision (§29.2) |
| Every reference choice is the default, every alternative a labelled switch | setup agent, from the exact-reimplementation goal | — | guide §22, switches in §13.5 |
| Two protocol modes: `replay` (the reference's switch times) and `events` (exact crossings) | setup agent, from the decoded event lag | — | guide §7.4 |
| The report outranks the public documentation where they differ | setup agent | 23:00 | guide §24.2, §28 |
| Approximate mixing heat on by default (`MIXING_HEAT=approx`) | setup agent, from the report (it is the reference's setting) | 23:00 | guide §4.7, A6 |
| D1–D7 approved | user | 12 Oct (evening) | guide §25.3, §29.1 |
| Route: "whatever is going to run the fastest and be the most scalable" → vertex-centred FV (CVFE) on the decoded mesh and our meshes, exact particle condensation, Newton–Krylov with a physics-block AMG preconditioner, direct LU as half-cell fallback, benchmark at Stage 3 | user (criterion), agent (choice, with the quantitative case) | 12 Oct | guide §29.2 |
| Use the decoded COMSOL mesh; also build our own wound/prismatic mesh generator that beats it | user | 12 Oct | guide §29.3, sub-stage 3M |
| Half cell by symmetry, after one full-cell check | user | 12 Oct | guide §29.4 |
| No COMSOL exports: "build with what you've got" | user | 12 Oct | guide §29.5; `docs/comsol_exports_needed.md` marked not available |
| Thermal properties, h, 21190 mol m⁻³ cited to the model report | user | 12 Oct | `data/parameters.csv` status "sourced to the reference model" |
| Initial c_l: the model's 1000 mol m⁻³; keep every model value that differs from its source | user | 12 Oct | register R1–R7 (guide §29.6) |
| Digitise F1–F13 in Stage 0; then start the build (Stages 0–1) and stop at the Stage-1 gate | user (via coordinator) | 12 Oct | guide §14.2 task 6; §7 below |
| Production resolution of Stage 1: CVFE 16/6/16 (q 1.25), N_r = 40, rtol 10⁻⁴ (from the studies) | agent | 13 Oct | guide §30, `docs/stage1/mesh_richardson.csv` |
| Stage 1 accepted; offsets left for Stages 2 and 4–5, no tuning; production resolution accepted | user | 13 Oct | guide §30 |
| A25: "do whatever they did in the COMSOL model", settled from the reference now | user | 13 Oct | guide §22 A25: straight-sided, 17.2056 A, from the compile log |
| Stage 2 accepted; A27: "Agree, turn it off and confirm at the 3D stage": `MIXING_HEAT=none` the default | user | 13 Oct | guide §22 A27, §30 |
| A22, A23, R7: "do whatever is in the model itself": printed E_th form, no negative entropic coefficient | user | 13 Oct | guide §22, §29.6 |
| Overnight autonomy: the coordinator reviews gates; goal "a 3D jelly roll running on [workstation]"; Stage 4 by a second agent in a parallel worktree (branch stage4, [workstation] <workspace>/liion3d_s4) | user, coordinator | 13 Oct | — |

| Stage 3 essentials first (anchor, the 2D cross-section, the solver benchmark, the in-plane bound), hand back as soon as they pass, solver decision and in-plane bound up front; mesh study and 3M after | coordinator | 13 Oct (night) | section 7, Stage 3 |
| Linear solver for Stages 4–5: MKL Pardiso, direct (the §29.2.6 rule's outcome; to be confirmed by the user) | agent, from the benchmark | 13 Oct (night) | guide §29.2.6 |
| Launch nothing new on [workstation] while its load is above about 45; the Stage-4 production run has priority | coordinator | 13 Oct 03:55 | section 7, Stage 3 |
| Stage 3 essentials approved; Pardiso adopted; the in-plane bound accepted; the outer sheet end to be examined | coordinator (user's behalf) | 13 Oct (night) | guide §30 |
| Stage 5 reference-resolution runs on the full cell (the decoded mesh cannot be cut exactly at the mirror plane); half cell only after the §29.4 check, with a cleaner cut | coordinator (user's behalf), from the agent's evidence | 13 Oct (night) | guide §29.4 |
| Thread the 3D residual and Jacobian, bit-reproducible across thread counts; first Stage-5 run = the run at the reference's resolution (full cell, N_r 10, rtol 10⁻³); memory estimate before launching | coordinator (user's behalf) | 13 Oct (night) | section 7, Stage 5 |
| The ~2 mV rest/charge offset is diagnosed in the 1D sandbox (branch `fix1d`); no new 3D run unless it finds a clear input mismatch. T13's extremes are located from the stored 6120 s fields (branch `t13`), no new solve | user | 14 Oct | Stage 5 |
| GitHub remote: private `[owner]/3D-Li-Ion-Jelly-Roll`; `main` fast-forwarded to `speed` (the Stage 5 results page) and pushed with `speed`, `stage4` and `fix1d` | user | 14 Oct | README, CLAUDE.md |
| A27 decided ON: `MIXING_HEAT=approx` is the default again (the reference's own setting; the COMSOL 6.4 solve behind R1 has it); the T targets R2, T9–T16 and the slides are comparisons against an earlier COMSOL solve without it; the inventory-like residual (A, about 1 mV, both COMSOL solves, segregated stepping ruled out) accepted, no further search; `s5_fx_full_mix_20261014-1054` is the Stage-5 production run | user (via coordinator) | 14 Oct | guide §22 A27, §29.5, §30; `docs/stage5/offset_fix1d/` |

**Pending:** the user's review of the Stage-3 essentials; then the mesh study (N17), `CORE=inert` (A3), the run on our
structured mesh and sub-stage 3M.

## 4. Assumptions and ambiguities

Guide §22 holds the full table (A1–A24). Status at the end of setup:

- **Resolved:** A4 (separator Bruggeman ε^1.5: UG and the report's `equ_liion2_sep1_5`), A6 (approximate mixing heat on:
  report), A7 (kinetic form: report), A13 (kinetic regularisation form: report), A16 (work-plane orientation: tab
  positions), A17 (tabledata2 = min/max), A21 (initialisation is a primary distribution: report and UG p. 64).
- **Reproduced as the reference, alternative as a switch:** A1 (c_l,0 = 1000), A2 (local T, not 298 K), A3 (cores are
  separator), A5 (interpolants), A8 (Cu σ constant), A10 (no contact resistance), A14 (air as a solid), A18, A19 (505 s
  rests), A20 (event lag).
- **Settled by the decisions of 12 October:** A1 (1000, kept), A9 (cited to the report), A11 (the decoded mesh carries
  the can and collectors; decision 3).
- **Settled in Stages 0–1 (13 October):** A5 (COMSOL's interpolation page: piecewise cubic = shape-preserving
  Hermite, Linear extrapolation is C¹; only the spline end condition remains, worth 1.4 s on the discharge end), A12
  (N_r = 40), A15 (1D part: 0.4–0.7 mV RMS, 2 mV max), A24 (the stored t = 0 is the kinetic consistent state), A26
  (no outer separator, from the decoded mesh).
- **Open:** A15 along the sheet and in z (Stage 4), A22 (sign of E_th: the primary sources support the documented
  sign, the reference keeps the other; no export can settle it), A23 (mixing heat in the positive; bracketed in
  Stage 2). A25 was settled on 13 October from the reference's compile log (straight-sided elements, 17.2056 A).

## 5. Primary sources (opened 12 October 2026)

The user provided S1–S4 and S6–S8 (and the 2018 erratum to S3) in `literature/primary/`; all were opened, tables and
equations read from the page images. Result (`docs/primary_source_verification.md`): 40 values verified, 6 differ from
their source and are kept (R1 initial c_l 1000 vs 2000; R2 separator ε 0.4 follows Fuller 1994, not Doyle 1996; R3
positive σ without porosity correction; R4 the sign of E_th; R5 positive particle radius 8 vs 8.5 µm; R6 the positive
OCP table up to 3.2 mV from Doyle's Eq. B-1), 23 are sourced to the reference model only. Two finds worth remembering:
the model's "electrolyte fraction" is the plasticized-electrolyte fraction (liquid + polymer, Doyle Table II), and the
κ and negative-OCP tables are Doyle's Eq. 2 and Eq. B-2 sampled exactly. The sources were:

| ID | Source | DOI |
|---|---|---|
| S1 | Doyle, Newman, Gozdz, Schmutz, Tarascon, J. Electrochem. Soc. 143, 1890 (1996) | 10.1149/1.1836921 |
| S2 | Srinivasan, Wang, J. Electrochem. Soc. 150, A98 (2003) | 10.1149/1.1526512 |
| S3 | Doyle, Fuller, Newman, J. Electrochem. Soc. 140, 1526 (1993), with its erratum | 10.1149/1.2221597; 10.1149/2.1181811jes |
| S4 | Fuller, Doyle, Newman, J. Electrochem. Soc. 141, 1 (1994) | 10.1149/1.2054684 |
| S5 | Newman, Thomas-Alyea, *Electrochemical Systems*, 3rd ed. (2004) | book |
| S6–S8 | Bernardi et al. 1985; Rao & Newman 1997; Thomas & Newman 2003 (heat, incl. the mixing heat) | 10.1149/1.2113792; 10.1149/1.1837884; 10.1149/1.1531194 |

## 6. Verification data in hand

Primary gates (guide §19.1): R1 Probe Table 1 (cell voltage, decoded and printed by the report, in agreement), R2 the T
extremes at 6120 s (same), R3 mesh statistics and DOF counts. Then the stored plot ranges T9–T16 and the slides'
figures F1–F13, digitised in Stage 0 (`data/digitized/`). The report's field plots are blank (the file stores no
solution). No COMSOL exports will come.

## 7. Status per stage, and what each took

### Setup (12–13 October 2026): done

What it took: one coordinator session and one setup agent (about 2 h). The steps, the failures and their fixes, in
order (details in `setup_session.md`):

1. Model extraction from `dmodel.xml` and `smodel.json`: straightforward once the XML's param encoding
   (`n|1,'v'`) and property values were mapped. The model tree output was too large for one read: written to files and
   read in parts.
2. Result tables: the two `tabledata*.mphbin` files were decoded by inspection (int32 headers, UTF-32 names, float64
   columns); self-checks (monotone time ending at the logged 7802.8 s; voltages in range) guard the decoder.
3. Mesh decoding took five attempts: the first vertex search found a wrong offset (fix: require three blocks of equal
   length prefix); domain indices were picked from the wrong block (fix: bound the index range); node indices are
   stored column by column with a length prefix per column (found after the first volumes came out absurd). Then the
   roll cores, first labelled separator, were identified as `roll_core_sep`.
4. The pptx: slide order from `presentation.xml`; unreferenced slide-master images separated.
5. Crossref: the shell `curl` loop hit rate limits and JSON errors; replaced by a Python script with retries.
6. The guide was written in ten parts and assembled. Corrections made on review: the sign of the energy identity; the
   molal-to-molar diffusivity conversion; "quadratic elements" (wrong: the log's quadratic is the geometry map; the
   fields are linear, from the XML and later the report); "one element per layer" (wrong: 12/2/1 decoded); the
   constants claim replaced by the measured agreement of k with CODATA F (3.4×10⁻¹¹).
7. Hygiene: CSVs written with LF endings; identifying metadata removed from the extracts.
8. The model report (late in setup) changed the guide: exact kinetics and regularisation, mixing heat on, primary
   initialisation, salt balance in substituted form, Nitsche continuity on the assembly pair, primary gates. Two
   puzzles on the way: the equation images rendered black (transparent PNGs; fix: composite on white), and the
   positive electrode's report showed `iv_per1 = 0` (cause: every node is printed in one study step's context, the
   positive in the initialisation step; `StudyStep` in the XML). The DOF count first came out wrong by a parse
   artifact (the extra-dimension suffix of the particle selections); after the fix it equals the log exactly.
9. Build history: the exporter adapted from the CO₂R one, with a seed mode that keeps only this project's turns of
   the coordinator session (list items about other projects filtered out; coordinator instructions redacted line by
   line, not dropped).

10. The 3D viewer (`docs/viewer/prismatic_cell_viewer.html`, `scripts/make_viewer.py` with
    `scripts/viewer_template.html`): the rolls are the exact top cross-section of the decoded reference mesh (64,258
    cells, 63,852 vertices), extruded with the reference's 7 z-levels; the other parts are drawn from the decoded
    bounding boxes; fields are model inputs only; the slides' COMSOL results sit in a gallery. three.js r128 from
    cdnjs has no OrbitControls, so the page carries its own orbit, pan and pinch control. Fixed on the way: the parts
    above the rolls hid the roll-end view (the views now clear them); the see-through can caught the pointer (excluded
    from picking); picking used a stale camera matrix after a view change (updated in place); a phone-width check in
    headless Chrome looked clipped because the browser enforces a minimum window width (checked instead in a 390 px
    iframe: no horizontal scroll). The guide's list of straight-part breakpoints was corrected from the report's
    geometry sequence (no feature at −62 mm; the strip joint at 0).

### Stage 0: data, geometry, verification targets: done (gate passed 13 October 2026)

Data extraction, targets and the reference mesh: done (above). The Julia part (13 October, on [workstation]: the laptop was
swapping, 19.5 of 20 GB, load 139, with the user's own Python and Julia jobs; runs `s0_stage0_*`, `s0_tests_*` in
`../logs/`):

1. `src/params.jl`, `tables.jl`: the parameters and tables read from `data/` (CSV with quoted fields parsed by hand);
   the interpolants follow COMSOL's documented rules, which a web search found on the Reference Manual's
   "Interpolation" page (COMSOL 6.2): Linear extrapolation is C¹ with the end slope, Piecewise cubic is the
   shape-preserving Hermite form. The first OCV estimate (4.211 V, `derived_quantities.py`) had used the secant slope
   and a linear dE/dT; corrected to 4.2159 V.
2. `src/geometry.jl`: the work-plane sequence rebuilt piece by piece (368 layer pieces per roll). First result: the
   electrode and foil volumes 0.22–0.24 % above the decoded mesh, the separator +7 %. Decoding the reference's top
   cross-section region by region (`scripts/stage0_crosssection.py`) explained both: the decoded mesh has straight-sided
   elements on the arcs (8 per left half-annulus, 6 per right), and **the reference has no separator on the roll's
   outer surface** (one 9 µm layer missing in every straight part and annulus, consistent with the deletions del1 and
   del2). With the same polygons and without the outer separator, every material's area equals the decoded mesh to
   10⁻¹¹. On the exact arcs (what the reference integrates with its quadratic geometry) Q_cell/3600 = 17.2446 A,
   0.23 % above the straight-sided 17.2056 A (new ambiguity A25). Settled after the Stage-1 review: every compile
   log of the reference prints "Linear, Quadratic, Quadratic" geometry shape functions in the order of its
   component-geometry map (geom2, then the two identical particle dimensions), so the 3D geometry is linear and the
   reference integrates exactly the straight-sided volume: 17.2056 A. T1's 17.21 A was our own number, not evidence.
3. Tests (`test/runtests.jl`): the first Jacobian test failed everywhere (AD columns zero where differences were
   not): the pattern probe used `break` inside a two-variable `for` loop, which leaves both loops in Julia, so the last
   chunk of columns was never probed. Fixed; AD = central differences to 10⁻⁹.

**Digitisation of F1–F13 (13 October 2026): done.** `scripts/digitize_slides.py` (Python, numpy and Pillow; no
manual clicking) reads the slide images, finds each frame and its light-grey gridlines, fits pixel-to-data maps on the
tick values (residuals 0.0–0.3 px), and extracts curves by colour (12 line figures, 18 curves) and colour maps by their
bar (11 maps). Outputs: `data/digitized/` (CSV per curve with a 1σ error per point; `colour_maps.csv`;
`F5_positions.csv`; README), overlays in `docs/digitized/` (one per figure). What it took and what failed:

**Digitisation of F1–F13 (13 October 2026): done.** `scripts/digitize_slides.py` (Python, numpy and Pillow; no
manual clicking) reads the slide images, finds each frame and its light-grey gridlines, fits pixel-to-data maps on the
tick values (residuals 0.0–0.3 px), and extracts curves by colour (12 line figures, 18 curves) and colour maps by their
bar (11 maps). Outputs: `data/digitized/` (CSV per curve with a 1σ error per point; `colour_maps.csv`;
`F5_positions.csv`; README), overlays in `docs/digitized/` (one per figure). What it took and what failed:

1. The gridline finder picked up anti-aliased vertical curve segments in F1 (12 lines for 8 ticks): fixed by keeping
   the subset that forms an arithmetic progression. (Found later, in Stage 1: on F1's current axis the frame's top
   corner sits exactly one tick above the 16 A tick, so the progression could shift by a whole tick; it did, and the
   current read 2.1 A low. Overlays cannot show such an error, since they redraw through the same calibration; the
   rest current, which must be 0, did. The axis is now anchored on the labelled bottom edge.)
2. The i_loc figures carry an unlabelled gridline at 0.013 m; the right-hand current axes draw their ticks inward:
   tick lists extended, both sides searched.
3. Colour-bar detection failed three ways (dark red and blue counted as black; ticks interrupting the band; the
   cross-section maps fill the image): replaced by locating the bar's black frame (two long vertical lines 22–40 px
   apart) and the ticks inside its left border.
4. The first F1 error estimate was inflated by near-vertical stretches: row-sampled points are now flagged `steep`
   and the error is measured on the flat parts only. Legends were digitised as data in F11 and F12: masks widened.
5. Automatic locations of the extremes in 3D renderings were unreliable: replaced by stated locations (exact where
   R2 gives them).

Measured errors: F1 against the decoded voltage table R1, 2.42 mV RMS (max 11.7 mV) on the flat parts, as estimated
(2.43 mV). Colour bars against the six stored plot ranges: 0.2–0.5 % of each range. **Finding:** the slide's F1 puts
the second and third switches 9.7 s and 22.2 s earlier than R1 (the slide text quotes 3075, 3580, 6144 s), so the
slide may come from an earlier run than the stored table; R1 stays the gate. F11's T(t) is at the cut point
(87.5, 13.812, 164.85) mm (it passes the stored 30.42 °C maximum at 6120 s); the plot group's own point selection is
empty in the file.

### Stage 1: the 1D cell, isothermal: accepted (13 October 2026)

What it took: one session, about 2 hours of building and debugging; every run on [workstation] (one Julia process at a
time; runs `s1_*` in `../logs/`, about 60 runs in total, the whole batch in about 4 minutes plus 2 minutes for the fine
FE run). Code: `src/cell1d.jl`, `p2d_fv.jl`, `p2d_fe.jl`, `jacobian.jl`, `newton.jl`, `timeint.jl`;
`scripts/run_stage1.jl`; tables, plots and the review page from Python scripts reading the caches.

Failures and fixes, in order:

1. A run of the fine FE mirror seemed to hang with an empty log: Julia buffers stdout into a file, and OpenBLAS ran
   multithreaded inside UMFPACK beside other users' jobs. Fixed with flushes and `OPENBLAS_NUM_THREADS=1`; the FE
   particle products made tridiagonal (they had looped over full rows).
2. Re-initialising from an already consistent state failed with "damping stalled": the monotonicity test compares
   corrections at the round-off floor. Fixed: a first correction already below the tolerance ends the iteration
   (NLEQ-ERR's own rule).
3. The first comparison with R1 showed 190 mV errors at every switch: the switch times came from `protocol.csv`
   (printed to the millisecond), 0.14 ms before R1's duplicated times, so our post-switch state was compared with R1's
   pre-switch value. Now read at full precision from the probe table (and checked against `protocol.csv`). The
   reference also stores a state after its last event (the next discharge, re-initialised); ours does the same.
4. Lithium drifted by 2 × 10⁻¹⁰ in replay mode only, at one CV step. Two causes: Newton's tolerance (fixed by
   polishing with the live factorisation until the corrections reach round-off) and a near-zero step (2 × 10⁻⁸ s)
   before a stop time, which gives BDF2 a step ratio of 10¹¹ and amplifies round-off. Stops closer than 1 ms are merged
   and a step never leaves a sliver before a stop. Lithium now 2–3 × 10⁻¹⁴, charge 2 × 10⁻¹⁴.
5. The single-particle cross-check first differed by 3.5 mV: the independent SPM stepped past the output times (0.25 s
   steps at arbitrary times), and its surface extrapolation applied the flux already at t = 0. Fixed in both the
   Julia and the Python SPM; 0.012 mV.
6. The particle study showed the production N_r = 20 within 0.4 mV RMS but 1.9 mV in the first second after a current
   step: production raised to N_r = 40 (0.8 mV there).

Results (guide §30; `docs/stage1/`): against R1 in replay mode, CC discharge 4.9 mV RMS (ours higher), CC charge
10.1 mV RMS (ours lower), rests 1.5 and 3.4 mV; E(0) 4.0840 V against 4.0786 V, while the primary distribution alone
gives 4.2128 V (A24 settled). The through-thickness current ranges match the 3D reference's interior coatings at
position 1 (F6, F7) to within 2.1 %. Converged FV and FE agree to 0.06 mV; the FE mirror at the reference's resolution
differs from the converged result by 0.4–0.7 mV RMS and 2 mV at most (the new Level-1 basis). Register runs: R1
(c_l,0 = 2000) is the largest (+5 mV at t = 0, the discharge 17.6 s longer, the charge 120 s longer). The voltage
offsets are 1D-vs-3D physics (temperature, foils, unpaired layers, sheet ends); they are left for Stages 2 and 4–5.

**Review (13 October 2026):** accepted; offsets left for Stages 2 and 4–5 with no tuning; production resolution
accepted. A25 to be settled from the reference itself ("do whatever they did"): done the same day from the compile log
(straight-sided elements, 17.2056 A; section 7, Stage 0, item 2).

### Stage 2: the 1D cell with a lumped energy balance: accepted (13 October 2026)

What it took: one session, about an hour; runs on [workstation] (`s2_*` in `../logs/`; 17 cycles, about 10 minutes in all).
Code: `ThermalLumped` and `build_thermal` (`src/cell1d.jl`), `heat_components` and the energy row (`src/p2d_fv.jl`),
the temperature in the kinetics, the diffusion potential and the positive OCP; `scripts/run_stage2.jl` (shared
`scripts/stage_common.jl`), `scripts/stage2_thermal_data.py`, `scripts/stage2_report.py`.

Data first. The heat capacity needs every domain's volume (decoded) and properties. Air, the convective pressure
input and the molar mass were added to `data/parameters.csv` from the model. The convective area needs the boundary
elements, which the mesh decoder had not read. Their index block sits behind per-element parameter values, so the
search window was widened. The indices are 0-based, checked on the two pole tops (boundaries 6527 and 6786, z = 205
mm). Heat Flux 1 lists 43 exterior boundaries. Two of them, 7 and 6472, belong to the identity pair and coincide, so
they are in contact and carry no flux. That leaves 518.24 cm².

Failures and fixes:

1. The energy row couples every unknown. A colouring that includes it gives every column its own colour, so it is
   now left out of the colouring and filled by unit seeds.
2. The Jacobian test with temperature failed at 3–6 × 10⁻⁵ against central differences. The differences were
   round-off: the energy row carries terms of 10⁵ W, so a step of 10⁻⁷ drowns. With 10⁻⁵ they agree to 4 × 10⁻⁷.
3. A duplicated docstring stopped precompilation after the A25 edit.

Results (guide §30): bit-for-bit regression with the thermal model off; energy closure 3 × 10⁻¹¹; T(6120 s) 32.3 °C as
printed against the reference's 28.34–30.42 °C. The main finding is A27: the reference's temperatures bound its heat
below what the printed heat sources generate. Without the approximate heat of mixing the lumped cell falls inside the
reference's range. Proposal to the user: default `MIXING_HEAT=none`. The voltage improves with the temperature:
CC discharge 3.6 mV RMS, CC charge 6.3 mV, both crossings inside T4 and T6.

**Review (13 October 2026):** accepted. A27 decided by the user (mixing heat off by default, confirm in Stage 4). Two
cheap checks were done before the decision arrived. The literal evaluation of the printed term on our states
(`scripts/check_mixing_literal.jl`) is nonzero, and our implementation matches it to 3 × 10⁻¹⁵. The audit of C_th and
h·A found no slip. Both are recorded in A27.

### Stage 3: the cross-section of one roll in 2D: essentials at the STOP gate (13 October 2026)

What it took: one overnight session under the coordinator's review (the user asleep); every run on [workstation], at most two
of this agent's Julia processes, while a second agent built Stage 4 in its own worktree. Runs `s3_*` in `../logs/`: the
flat-strip anchor and the timing runs (minutes), the solver benchmark (`s3_bench_*`, `s3_bench2_*`, about 20 minutes),
the protocol on the reference's top-layer mesh of roll 1 (`s3_xsec_*`, 1 h 51 min) and the reduced model for the
in-plane bound (`s3_reduced_*`, 1 h 30 min). Code: `src/cvfe2d.jl` (the 2D CVFE engine: mesh structure, residual,
structural Jacobian, particle condensation, the condensed solve), `src/meshgen2d.jl` (our structured mesh of the
cross-section), `scripts/stage3_export_xsec.py` (the reference's top-layer mesh of roll 1, read-only on the .mph),
`scripts/run_stage3.jl`, `scripts/run_stage3_bench.jl`, `scripts/stage3_report.py`. The
integrator, the Newton kernel and the residual helpers were generalised so the same code drives the 1D and 2D contexts.

The coordinator ordered the essentials first (the flat-sheet anchor, the 2D cross-section, the solver benchmark, the
in-plane bound), the hand-back as soon as they passed, with the solver decision and the in-plane bound up front because
Stage 4 needs them; the mesh study, `CORE=inert` and sub-stage 3M follow. During the night the coordinator asked to
launch nothing new while [workstation]'s load stayed above about 45 (the Stage-4 production run has priority).

Failures and fixes, in order:

1. The integrator's plan cache was typed to the 1D Jacobian plan, and `storage`/`bdf_rate` to the 1D context: both made
   generic (plan dispatch `plan_jac`, `plan_factorize`, `E_index`).
2. `@elapsed (up, u, ir = ...)` parses as a named tuple; wrapped in `begin ... end`.
3. The primary initialisation on the reference's mesh stalled ("damping stalled"). The foil rows carry σ ≈ 6 × 10⁷ S/m:
   the flux Σ_b K_ab u_b of 4 V potentials cancels to the round-off of 10¹⁰-sized terms, so φ_s carried 3 × 10⁻¹⁰ V
   of noise and the monotonicity test failed. Fixed with pair-difference fluxes Σ_b K_ab (u_b − u_a) on exactly
   symmetric element matrices and two steps of iterative refinement in the condensed solve; the initialisation now
   converges in 2 + 5 iterations. The same fix took the anchor from 1.5 × 10⁻¹⁰ charge error to bit identity.
4. The first benchmark measured unscaled residuals: the foil rows dominate them, and every direct solve looked like
   10⁻⁶. With rows and columns equilibrated they reach 10⁻¹³, and each solve is also judged by its field error against
   a refined reference. AMG on the whole system (P0) ran 2000 iterations without converging; P0 and the physics-block
   P2 then broke down outright on the scaled system, because Ruge–Stüben coarsening assumes positive diagonals and the
   balances' sign conventions differ. The fix (rows signed to positive diagonals) is written; its re-run waits for
   [workstation]'s load, and the auto-mode classifier stopped one attempt at load 45.8, so it was left for later.
5. Polling [workstation] through `wsl -e bash -c "..."` with nested quotes ran parts of the command in cmd ([a project-memory note]
   warned of exactly this): replaced by small status scripts copied to [workstation].

Results (guide §30; `docs/stage3/`, review page `docs/stage3/review.html`):

- **N20 anchor:** the flat strip (the Stage-1 cell as three columns of quadrilaterals) reproduces the Stage-1
  production run: the same 376 stored states at the same times, E equal to 10⁻¹¹ V (the 12 digits stored), lithium
  9.8 × 10⁻¹⁵.
- **Solver decision (for Stage 4):** MKL Pardiso, direct (§29.2.6). In 2D it is the fastest at every level (0.43 s and
  2.1 s for 94 k and 370 k unknowns; UMFPACK 2.3 s and 7.2 s); FGMRES with ILU doubles its iterations per refinement
  (386, 771), so it fails the rule. On the graph of the swept 3D roll, 848 k unknowns factorise in 19 s with 11.9 GB:
  the half cell's roll in about 12 s and 8 GB. The condensed solve takes its factorisation from the hook
  `LiIon3D.SCHUR_FACTORIZE`, so **Stage 4 can plug Pardiso in**; the Pardiso wrapper is written but stays out of the
  commit until it has run (the rule: scripts run end to end before they are committed).
- **In-plane bound (for Stage 4):** the reduced model (transport in the coatings and separator only through the thickness,
  foils in-plane, the core left out) stays within 0.09 mV of the full cross-section over the whole cycle. Local
  currents agree to ≤ 0.3 % (95th percentile) in the interior coatings. Single nodes at the sheet ends differ by up to
  200 %, and the core-facing coatings by 29–84 %, because the reduced model has no core current (A3).
- **The cross-section on the reference's mesh:** CC discharge 4.2 mV RMS and CC charge 9.1 mV RMS against R1 (1D: 4.9 and 10.1), both
  isothermal; the cross-section lowers the discharge by 0.8 mV and raises the charge by 1.0 mV. The current ranges
  along the slide lines match F6–F8 within 2 %. The positive coating at the outer sheet end saturates at the end of
  discharge (θ_surf 0.998, c_l 7 mol m⁻³), a local feature for the mesh study.
- **The user's question on the voltage residual:** mostly not meshing. The reference's own discretisation through the thickness, in the
  particles and in time costs 0.4–0.5 mV RMS (the 1D FE mirror at its counts), a tenth of the residual. The
  cross-section closes 0.8 / 1.0 mV, and the foils along z and the tabs about 0.9 mV more (estimate). About 2 mV
  (discharge) and 4.5–5.5 mV (charge) remain for the 3D distribution and the reference's coarse in-plane and z mesh,
  which Stages 4–5 can measure on the reference's mesh and on refined ones.

**Review (13 October 2026, the coordinator on the user's behalf):** the essentials approved (97ae195). MKL Pardiso
adopted for Stages 4–5; the in-plane bound accepted, with the core-path point relayed to the Stage-4 agent; the
saturating outer sheet end to be examined in the mesh study against T13 and the slide maps. Next, when [workstation]'s load
allows (below 45, at least 30 GB free, after the Stage-4 production run): the run on our structured mesh, the s/θ mesh
study, `CORE=inert`, sub-stage 3M and the s(x, y)/P(s) helpers; meanwhile the Stage-5 code, unit-tested at small size.

After the review: the Pardiso wrapper (`scripts/pardiso_lu.jl`) ran for the first time and the condensed solve with it
equals UMFPACK's to 6 × 10⁻⁷; the benchmark with the rows signed to positive diagonals left P0 and P2 broken (so that
was not the cause; it stays open, and Pardiso makes it moot for now). One mistake: that 1.5-minute benchmark started
at load 47.3, although the check a minute earlier read 39.9; every launch now goes through
`scripts/remote/gate_[workstation].sh`, which checks load and memory in the same call. The stage4 branch was merged into main
(82c1f3e, no conflicts, tests pass) so that Stage 5 builds on its heat sources and air conductivity.

**For Stage 4 (the second agent):** the Stage-3 commit carries the solver decision (guide §29.2.6), the hook for it,
the 2D engine (`CondensedLU`, `condense_fast`, `SCHUR_FACTORIZE`) and the in-plane bound (guide §30). There are no
s(x, y) or P(s) helpers yet: the structured mesh of `src/meshgen2d.jl` carries the along-sheet breakpoints per part,
the natural place for them in sub-stage 3M.

### Stage 4: the reduced 3D cell, half cell: built overnight 13 October 2026, in parallel with Stage 3

Started at the user's request ("I'd love to wake up to a 3D jelly roll running on [workstation]"; overnight autonomy) while
another agent finished Stage 3, so it was built on branch `stage4` in its own worktree and its own [workstation] workspace
(`<workspace>/liion3d_s4`; `<workspace>/liion3d` belongs to Stage 3). Every run on [workstation] (the laptop was swapping); runs
`s4_*` in `../logs/`. Decisions taken from the user's earlier rulings: MIXING_HEAT=none (A27), I_1C straight-sided
(A25), half cell with the mirror plane, reference values as defaults. Stage 3's in-plane bound and solver benchmark
were not available; the provisional choices are listed below and on the review page.

What was built (`src/sheet3d.jl`, `src/reduced3d.jl`, `src/schur3d.jl`, `src/timeint3d.jl`, `scripts/run_stage4.jl`,
`scripts/stage4_report.py`, remote helpers `scripts/remote/s4_*.sh`):

1. **The unrolled sheet.** The roll's pieces (two straight strips on each side, two half-annuli) keep one along-grid
   each, shared by all eight windings, so the wound topology becomes local: cell B of winding u couples the Al foil of
   u with the Cu foil of u+1 in the same piece and along-cell (that cell lies one winding further along the sheet,
   s + P(s)). The foil is followed from its outer end (lower-right strip, x = W_straight_short) to its inner end
   (upper-left strip at the joint). Areas are the straight-sided positive-coating areas (A25): the paired cells sum
   to A_pos/2 to 1.5 × 10⁻⁹ (the decoded intop3 volume sums 374 domain volumes printed with 7 digits). Unpaired
   coatings (the outermost negative, the innermost positive) carry no current: in-plane electrolyte transport is
   what the reduction leaves out. Tabs are sheet rows above the roll, 3 cells across and 2 up.
2. **Local cells.** Each A and B cell is the Stage-1 column itself (`residual_fv!`, one new keyword: the temperature
   from outside, `nothing` = Stages 1–2 unchanged) in relative potentials: its mode row becomes the coupling constraint
   φ_s(Al node) − φ_s(Cu node) = φ_Al − φ_Cu and its i_app unknown is the current density from the Al foil into the
   cell, leaving it into the Cu foil, so charge is conserved by construction. A per-node heat decomposition
   (`node_heat!`, tested to sum to Stage 2's `heat_components`) keeps every Jacobian row local.
3. **3D heat.** A structured hex mesh of the half cell from the decoded domain boxes (can, lid, insulators, air,
   plates, rivets as squares of the decoded cross-section, D1), the roll as the laminate (k_in-plane 15.46 along the
   sheet and in z, k_through 1.194 across, checked against `derived_quantities.csv`), cut cells by volume fractions.
   Every role's heat capacity is matched to its decoded volume and the convective area to the decoded boundaries:
   C = 484.179142 J/K and h A = 0.129560 W/K, both equal to Stage 2's halves to 10⁻¹⁵. The tabs conduct heat from the
   roll top to the plates as links. Air conductivity k(T) added to `data/parameters.csv` from the model (mat8).
4. **Solver.** Exact Newton with every local cell condensed onto its interface (φ_Cu, φ_Al, T) by a Schur complement
   (the guide's nested option): coloured AD of each cell (the Stage-1 residual), UMFPACK per cell, coloured AD of the
   global rows, UMFPACK on the condensed global system (sheets, plates, temperatures, E, I). The NLEQ-ERR kernel of
   Stage 1 runs unchanged on top, so the iterates are those of the monolithic system. Threads over the cells.
5. **Integrator.** Stage 1's BDF2 with the reference's switch times (replay), the error norm area- and
   volume-weighted so that identical cells reproduce Stages 1 and 2 exactly; every accepted state appended to
   `states.bin`, a resume file rewritten at every step (a crashed run continues from its cache).

Failures and fixes, in order:

1. `:3d` is not a Julia symbol (it starts with a digit); the thermal switch is `THERMAL = :hex`.
2. Per-thread buffers sized by `nthreads()` overflowed: Julia 1.12 numbers the interactive thread too
   (`maxthreadid()`).
3. The first 3D run with the hex heat had an 18 K hot spot within a minute: each tab's Joule heat was deposited in
   the air hexes the tab crosses (they barely conduct). Fixed: a tab's heat and capacity go to its metal path (the
   roll-top hex below, the plate hex above).
4. The coarsest sheet (one cell up the roll, 75 mm along it) put E(0) 15 mV below Stage 1: all current funnelled
   through a 6 mm-wide strip from the cell centre to the tab. Not a bug but a resolution effect, hence the mesh study
   at t = 0 with the sheet graded toward the tab edges.
5. The consistent re-initialisation at the first rest stalled ("damping stalled"), in 3D only. In a rest every local
   cell's current density is zero only to round-off (10⁻¹⁶), not exactly zero as Stage 1's mode row makes it, and the
   kernel's purely relative weight floor then weighted round-off by 10¹⁶. Fixed with absolute floors per block
   (10⁻³ i_1C for current densities, 1 µV for potentials): 5 iterations, E = 2.976771 V, as Stage 1.
6. The first production launch sat for minutes on its first time step with the worker threads idle: the global
   rows read the conductivity scale and the air polynomial from a `Dict{Symbol,Any}`, so the hex-conduction loop ran
   type-unstable, which is fatal in the one-time sparsity probe over 29,000 global unknowns (and had made the smoke
   runs' "global" time large). Fixed with typed locals; the two launches before the fix were stopped (their caches
   held only the t = 0 states and were replaced by the relaunch).

Results so far (review page `docs/stage4/review.html`):

- **N20 limits, both passed.** FOIL=ideal, THERMAL=off (389 identical local cells on the coarse sheet) against the
  Stage-1 production run: 376 stored states each, the same time steps and the same 793 Newton iterations, every local
  cell's state vector equal to Stage 1's to 2.2 × 10⁻¹³ relative (run `s4_limits_20261013-0320`). FOIL=ideal,
  THERMAL=lumped against Stage 2 with MIXING_HEAT=none: 378 states, 799 iterations each, states to 1.1 × 10⁻¹⁰ (the
  Newton tolerance), T to 1.4 × 10⁻⁸ K. (The first comparison flagged "same times false": Stage 1 prints t to 12
  significant digits, ours to 10⁻⁹ s; the times differ by 5 × 10⁻⁹ s, the print precision.)
- **First comparisons (production m2, CC discharge to 2473 s):** E against R1 RMS 1.85 mV, max 2.87 mV (Stage 2:
  3.9 / 5.6 mV; Stage 1: 4.9 / 6.9 mV); T_max against the digitised F11 hot-point curve +0.03 to +0.06 K from 1000 s
  on (m1: +0.18 K at 3079 s), with MIXING_HEAT=none (A27). The first switch (discharge → rest) passed on m1 with
  sheets and 3D heat: re-initialisation in 5 iterations, E = 2.97503 V.
- **Full cell (symmetry check), built after the hand-back at the coordinator's request:** `FULL_CELL = true` adds the
  second roll as the first one's mirror image (its own sheets and local cells; both rolls' tabs on the same plates;
  the hex mesh over the whole thickness, no mirror plane). On a coarse mesh every count, I_1C, the heat capacity and
  h A are exactly twice the half cell's, and the consistent state at t = 0 is the same to the printed 10⁻⁹ V
  (E(0) = 4.077506500 V both; identical foil ranges). The transient check (`symmetry` task, replay to 3700 s) waits for
  a free slot.
- **Production run complete** (07:18 [workstation] clock): 380 stored states, 815 Newton iterations, 13 rejected steps,
  3.84 h (cells 3.15 h, global 0.25 h). Whole-cycle results against R1 and the final target table: guide §30 and
  `docs/stage4/targets_stage4.csv`. The symmetry run (`s4_symmetry_20261013-0719`) was launched in the freed slot
  (load 19, 59 GB free); the m1 events run continues in the other.
- **At 6120 s (production m2):** T11 compared over the reference's own selection: pg23's volume plot, the source of
  R2, is restricted to uni3, "Cell and Current Collectors"; pg25 ("External Temperature", T12) has its selection
  disabled, i.e. the whole cell. That explains why T12's maximum lies above T11's. Results: T max 30.529 against
  30.422 °C (+0.11 K, 12 mm from the reference's point); T min over the selection 28.439 against 28.342 °C (+0.10 K,
  on the positive terminal assembly; at the reference's point 28.37–28.45 °C); whole cell 27.733 … 30.529 against
  27.688 … 30.479 °C. All within 0.3 K with MIXING_HEAT=none: A27 confirmed in 3D. Foil spans 3.780 / 1.659 mV
  against 3.764 / 1.622 mV; the foils sit 0.45 (Al) and 0.2 mV (Cu) further from the terminals than the reference's,
  in the tabs and plates. T13–T15 (local extremes) are not reproduced: they sit at the sheet ends and on the
  core-facing coatings, which the reduced model cannot carry (Stage 3's bound). T16 passes with the tab Joule heat:
  2.4 × 10⁶ against 4.5 × 10⁶ W m⁻³, at an Al tab root. Stage 3's outer-end saturation does not appear: θ_surf 0.966,
  c_l 412 mol m⁻³ at the outer end, as in 1D.
- **Stage 3 merged** (main 97ae195, merge fc9bf8d): the condensed global system now goes through the
  `SCHUR_FACTORIZE` hook (UMFPACK by default; Pardiso once Stage 3's wrapper lands); Stage 3's in-plane bound
  (0.09 mV) replaces the provisional statement on the unpaired coatings and enters the voltage error budget.
- **Mesh error in time:** the m1 full-cycle replay (running) differs from production m2 by +0.388 mV at every common
  stored time of the first 6 minutes of discharge, the same as at t = 0: at constant current the sheet-resolution
  error does not drift, so the t = 0 study bounds it for the CC segments.
- **Sheet limit (σ study, coarse sheet, isothermal, to 600 s):** |E − E_ideal| at most 14.69, 0.147, 0.0015 mV for
  σ × 1, 10², 10⁴, exactly 1/σ, and the foil spans scale the same way (`docs/stage4/sigma_limit.csv`).
- **Restart:** the m1 replay run was stopped after 9 states and relaunched: it resumed at t = 0.4172 s and continued
  on the same step sequence (runs `s4_chain_20261013-0344`, `s4_chain2_20261013-0357`, `s4_chain3_20261013-0400`;
  the second stop was to free the slot for the tests).
- Balances on the 3D runs at every stored state: lithium ≤ 10⁻¹⁴, charge (Σ cell currents and each polarity's tab
  currents against I_cell) ≤ 10⁻¹⁴, energy closure ≤ 3 × 10⁻¹³.
- Tests: `test/runtests.jl` with a new Stage-4 set (external-temperature hook bit-identical to the Stage-2 rows; the
  per-node heat sums to `heat_components` for every heat option; sheet areas, topology and grading): 174 pass.
- Production run `s4_prod_20261013-0326` (replay, mesh m2, 20 threads) launched at 03:26 ([workstation] clock); about 36 s
  per step (≈ 30 s in the 7528 local cells, 2.5 s in the condensed global system), so about 4 h for the cycle.

- Geometry and mesh: production mesh m2: 7528 local cells (4024 A, 3504 B), 8240 sheet cells, 1558 conductor hexes,
  19,350 hexes; 11.37 × 10⁶ unknowns (1506 per local cell, particles included), condensed to about 3 × 10⁴ global.
- Mesh study at t = 0 (s, z and the tab-edge grading refined together, 3108 → 29,280 cells): E(0) 4.077979,
  4.078367, 4.078528, 4.078595 V; differences shrinking by 0.41 per level, Richardson value ≈ 4.07864 V against the
  reference's 4.0786 V (Stage 1: 4.0840 V). m2 is 0.27 mV from the extrapolated value (≤ 0.5 mV, guide §15.4).
  The foil spans at t = 0 (discharge): Al 3.76–3.85 mV (T9 at 6120 s: 3.76 mV), Cu 1.65–1.68 mV (T10: 1.62 mV).

### Stage 5: the fully resolved 3D cell: code written and unit-tested (13 October 2026, in progress)

What it took so far: about an hour of code while [workstation] was held for the Stage-4 production run; one test run
(`s5_tests_*`). The coordinator asked for the code now (no big runs) and a hand-back when it is unit-tested or at the
3M gate.

Findings on the way: the decoded mesh is two conforming parts joined at z = 193.5 mm by the identity pair ap1, with
non-matching nodes, so the tabs reach the foils only through the pair (continuity in both physics); the slaves
implement it as strong continuity (D7). The half cell needs a cut: 4859 elements of the upper part straddle the mirror
plane. A first cut left slivers (volume/edge³ down to 3 × 10⁻¹⁹); moving the vertices that would leave them onto the
plane (≤ 0.42 mm) lifted the worst to 1.5 × 10⁻⁷, with volumes still exactly half. The full cell needs no cut and is
the reference's mesh unchanged.

Failures and fixes: one sign. The conductive heat outflow entered the energy row with the wrong sign in the first
draft; caught by reading the code against the electrolyte rows' convention before any test ran. The tests then passed
at the first run, including both N20 limits (Stage 1 to 10⁻¹¹ V, Stage 2 to 10⁻⁸ V and 10⁻⁶ K).

After the hand-back (coordinator, on the user's behalf): the full cell for the reference-resolution runs (guide §29.4), the 3D
assembly threaded with bit-reproducible results, the first run at the reference's own resolution (N_r 10, rtol 10⁻³),
and a memory estimate before the protocol starts. Threading: the elements are coloured (no two of a colour share a
node) and assembled colour by colour, so every node receives its contributions in the same order whatever the thread
count; node rows and Jacobian columns are independent. Test: with 4 threads the residual and Jacobian equal the serial
ones bit for bit. Memory: the Jacobian is now assembled straight into its final storage (no copy of the pattern, no
product with the terminal-row combination), and the particle condensation gathers the particle rows in one pass and
forms S in place on A_ff (no transpose of J, one copy fewer). The table interpolants' out-of-range counter became
atomic (the only shared write in the threaded residual). The pattern for the full cell (2 × 10⁸ nonzeros) is now
built column by column from the node adjacency instead of element-pair lists (which would have needed about 10 GB of
index vectors); a test checks it equals the element-by-element pattern. The particle condensation runs its 426,608
blocks on threads, its entries concatenated in block order (threads equal serial, bit for bit).

The first run on the full decoded mesh (meshcheck, 07:22) was a mistake in sizing: its volumes, areas and heat capacity
matched the decoded mesh (968.358 J/K against Stage 2's 968.36), but the monolithic factorisation grew past 64 GB
and [workstation] reached 3 GB free; it was killed within a minute of being noticed, and the other tenants' jobs survived.
The coordinator then set two rules: a hard memory cap on every Stage-5 launch (`systemd-run --scope -p MemoryMax`,
verified to kill a test job under WSL; at least 25 GB left free), and the option order (a) temperature segregated,
(b) out-of-core Pardiso, (c) half cell. Two fixes before (a) could fit: (1) the pair's slave rows had been folded into
their masters inside the residual, which gave a few roll-top nodes under coarse core faces rows of 900 columns and the
colouring 904 colours (71 s per Jacobian); the slaves now have raw rows of their own, combined afterwards by the same
matrix as the terminal rows, and the colouring needs 150; (2) Pardiso's analysis-only prediction (phase 11) before any
factorisation. Option (a) measured 35 GB peak and was launched as the reference-resolution run (full cell, N_r 10, rtol 10⁻³).
Its initialisation (9 Newton iterations, 9 min) reached E(0) = 4.07921 V (R1: 4.0786 V; the 1D cell 4.0840 V, the
2D cross-section 4.08306 V) but peaked at 38.7 GB, because the plans were cached per mode, kinetics and pinning
(2 GB each, up to five by the CV phase): it was restarted with one plan per phase (the structure is a superset of
all of them), which keeps the peak near 36 GB. Two slips while stopping it: `pkill -f` with the run's name killed its
own ssh shell instead of the job, and for about two minutes the first launch, the study chain and a test run were
three processes of mine at once; the first launch was then stopped by its PID.

**Solver speed (13 October 2026, branch `speed`, [workstation] `<workspace>/liion3d_speed`, beside the running reference-resolution run).** The
user's goal: one cycle faster than the reference's 11.7 h; the first full-cell solver was on course for about 25–30 h on the
full cell. What it took: one baseline window and four modified-Newton runs on the half cell (memory: the reference-resolution run's 37 GB
left room for one 20–24 GB job at a time), one half-cell cycle, four comparisons, six test runs (all passing).

- *Profile* (`prof`, half cell, the first full-cell solver, 0–120 s, 19 steps, `s5_sp_half_base_20261013-1225`): 138 s per
  step; Pardiso solves 47 % (the kernel's `\` refines on the full J, so one solve is up to three condensed solves,
  each with Pardiso's own two refinement steps), numeric factorisation 31 % (condensation 9 %, Pardiso 22 %), the
  Jacobian 12 %, the temperature phase 9 %, residuals 2 %, I/O 0.1 %.
- *What changed*: the modified Newton `solve_segregated_mn!` (switch `MNEWTON`, flag `mn`; block Gauss–Seidel sweeps
  over A and B, each phase's condensed factorisation held across sweeps and steps, refreshed by a stated rule:
  first use, mode/kinetics change, a0/Δt moved more than `gamma`, contraction worse than `theta`; termination as the
  kernel, rtol 10⁻¹⁰, plus two polishing sweeps; the kernel keeps the initialisation, re-initialisations and retries,
  and takes back any step the sweeps do not converge); Pardiso refinement off in those solves (`pir=0`); the
  particle-block back-substitution threaded; a profiler (`PROF`, flag `prof`), a time window (`tend=`), a state-by-state
  comparison task (`compare`), run names carrying every non-default option, Pardiso threads (`pth=`); opt-in options
  `aa=` (Anderson acceleration, as the reference's se1), `mnstepB` (T Jacobian once per step, the reference's ht
  setting), `stops=ref` (land only on the reference's own 173 steps: our replay lands on them *and* on the 60 s output
  grid, which halves our steps in the CC segments; it changes the answers within the time tolerance, so it waits for
  the user). Assembly threading was already in place (colour by colour, bit-identical; the test passes).
- *Validation* (half cell, 0–120 s, 21 stored states, identical steps; `docs/stage5/compare_*.csv`): mn (defaults)
  |ΔE| 3.5 × 10⁻¹² V, T extremes 2.2 × 10⁻¹² K; mn2 (`pir=0 theta=0.5 gamma=4`) 6.8 × 10⁻¹¹ V, 7.2 × 10⁻¹¹ K, block
  maxima ≤ 2.6 × 10⁻¹⁰; mn3 (+`aa=3`) 3.0 × 10⁻¹¹ V, 4.6 × 10⁻¹¹ K, block maxima ≤ 1.1 × 10⁻⁹.
- *Speed* (half cell, s per step over the same 19 steps): 138 (first full-cell solver) → 34 (mn) → 25 (mn2); mn3 16 % less
  than mn2 over 0–600 s. The whole cycle with mn2 (`s5_sp_half_mn2cycle_20261013-1350`): 2.41 h, 303 steps, 0
  rejected, 0 hand-backs to the kernel, 239 A and 204 B refactorisations; R1 RMS 1.19 / 3.28 mV (CC discharge / CC
  charge); T at 6120 s 300.82–303.62 K (R2: 301.49–303.57 K). Where the time goes now: A refactorisations 50 %, chord
  solves 29 %, B refactorisations 12 %, residuals 8 %. Projection to the full cell (each component scaled by its
  measured full/half cost: refresh ×2.7, solves and residuals ×2.2, temperature refresh ×3.2): about 6.2 h against
  11.7 h.
- *Failures and fixes*: a tuple-destructuring one-liner did not parse (fixed before any run); the second mn2 launch
  reused the first mn run's cache directory name and was stopped by its PID within a minute (run names now carry every
  non-default option; `s5_sp_half_mn2_20261013-1334` is that stopped run); a wait loop with nested quotes polled the
  wrong thing; the API connection dropped once for about three hours (the cycle finished meanwhile).
- *Full cell*: memory estimate 44 GB with mn2 (the reference-resolution run's 36.8 GB plus the held temperature factorisation, scaled
  from the half cell's 20.1 → 24.0 GB). With the reference-resolution run's ~37 GB it would leave under 15 GB free, so it is queued on
  [workstation] to start when the reference-resolution run exits (`scripts/remote/sp_queue_full.sh`: cap 49 GB, 24 threads as the reference's
  24 cores, then the state-by-state comparison against the reference-resolution run).
- *14 October 2026, the user's decisions*: (1) `stops=ref` approved as a second run. Half-cell cycle
  (`s5_sp_half_refsteps_20261013-2115`): 1.33 h against 2.41 h (1.82×), 174 steps, 88 A refactorisations against 239
  (smoother steps keep the held Jacobian useful), 0 hand-backs; against the default stepping at the R1 times E moves
  0.07 / 0.12 / 0.17 / 0 / 0.56 mV RMS by segment, T extremes ≤ 0.026 K (at 6120 s +0.009 / +0.012 K); R1 RMS 1.17 /
  3.12 mV (CC discharge / charge). The full-cell `stops=ref` run is chained after the queued exact-comparison run
  (`s5_sp_full_mn2cycle_refsteps_20261013-2116`, same cap, then its comparison against the reference-resolution run at the common
  states); `compare` now matches states by (t, tag), so runs with different step sequences compare at their common
  times. Projected full cell with `stops=ref`: about 3.4 h. (2) Remeshing only if it pays: decided from the Stage-3
  mesh study and Stage 1 (guide §30): a structured mesh would need 0.7–1.6× the decoded mesh's nodes for its accuracy
  (central about 1×), under the 1.5× bar, so sub-stage 3M is not built for speed; the decoded mesh stays.

**Overnight 13–14 October 2026 (autonomy granted): the rest and charge offsets, the particle-mass fix, restarts.**

- *Localisation.* Stage 5 sits 2.3–3.3 mV below R1 in rest 1 and 2.8–3.6 mV below in CC charge. It is not a resolved
  3D region: Stage 4 (reduced, N_r 40) and Stage 5 agree at the end of rest 1 (3.13103 / 3.13105 V at 3576 s), and the
  1D cell with the lumped energy balance (Stage 2) is already −2.24 mV there. The extreme local states (negative
  surface θ 0.0009 at the end of discharge; the positive outer end at 0.998) are the reference geometry's in-plane
  physics and do not move the rest voltage. OCV slopes double to triple at the end of discharge (−3.16 V negative,
  −2.27 V positive per unit θ), which is why the rest and charge show the offset most.
- *Cause found in the model itself (D5):* the reference's particle has linear elements (consistent mass, report
  2.4.11.14.5); ours lumps the mass. Same vertices, stiffness and surface vertex. 1D cell through the 3D code
  (`strip`, N_r 10): lumped → consistent moves the R1 means −0.23 / +0.84 / +0.74 mV (CC discharge / rest 1 / CC
  charge), within 0.25 mV of N_r 40. Switch `PARTICLE_MASS=:consistent` (`pmass=consistent`), default unchanged.
- *Half-cell check* (`s5_sp_half_pmass_20261014-0111`, stops=ref, stopped at 3126 s to give the full run the
  machine): CC discharge RMS 1.171 mV against 1.172 (mean −0.85 against −0.63, as the 1D predicts); the first 18
  rest-1 points mean −2.82 mV against −3.99 (RMS 2.84 against 4.06).
- *Restarts.* [workstation] was restarted by Windows Update at 02:06 (every job killed, the reference-resolution run at t = 4690 s; not
  relaunched, by decision), and the WSL distribution was then shut down twice more (03:08, 04:10; systemd stopped
  every scope, the VM stayed up). Since then every Stage-5 run checkpoints after each stored state (`resume`,
  `scripts/remote/sp_relaunch.sh`), and a detached `wsl.exe -e sleep infinity` keeps the distribution alive (started
  through WMI; the user's own sessions had done that before the reboot). The full-cell run
  `s5_sp_full_pmass_refsteps_20261014-0026` resumed twice from its checkpoint (238.8 s, 3060 s).
- *Full cell with the fix* (`pmass=consistent`, `stops=ref`; finished 07:51): 191 stored states, 0 rejected, 0
  hand-backs; R1 RMS 1.171 (max 2.31) / 2.531 / 2.217 (max 3.19) / 0.582 mV (CC discharge / rest 1 / CC charge /
  rest 2) against the lumped particle's 1.172 / 3.475 / 3.119 / 0.546 mV on the same steps (the half cell, which the
  full cell matches to 0.15 mV); means −0.85 / −2.49 / −2.15 mV. T at 6120 s 300.824–303.621 K (R2 301.49–303.57 K).
  Integrator wall time 18,642 s (5.2 h, summed over the three segments; the first 1.7 h shared [workstation] with the
  half-cell check and another tenant's 16-thread job) against the reference's 11.7 h. Against the reference-resolution run's cache
  (lumped, default steps, 133 common states to 4690 s): |ΔE| ≤ 3.0 mV, T extremes ≤ 0.014 K, the physics change.
- *Queued behind it and running*: the exact comparison (`s5_sp_full_exact_20261014-0220`: lumped, default steps, to
  4700 s, the reference-resolution run's extent) and its state-by-state comparison with the reference-resolution run, to show the fast solver
  reproduces the reference-resolution run on the full mesh as it did on the half cell.


**Results page (14 October 2026): `docs/stage5/stage5_results.html`** (8.2 MB, self-contained; three.js r128 from
cdnjs). Built from the fixed full-cell run by `scripts/stage5_page_extract.jl` ([workstation], ≤ 12 GB: node fields T, φ_s
drop, φ_l, c_l, SOC, i_loc, ln Q_h at 0, 60, 3060, 3079.165, 3644.165 (interpolated), 6120 and 7802.849 s; sheet
coordinates of every roll node; T at the cut point over all stored states; the target ranges) and
`scripts/stage5_page_build.py` with `scripts/stage5_page_template.html` (geometry, line profiles, quantisation,
assembly). Contents: T1–T16 (all pass except T13, the local SOC extremes: negative minimum 0.342 against 0.332,
positive maximum 0.431 against 0.425, the sheet-end effect Stage 3 already showed); one 3D viewer with field, time,
edge, clip-plane and domain-group controls and a button per COMSOL slide (F2–F5, F10, F11, F13); the unrolled sheet
(layer, roll, window, offset); F1, F11, F6–F9 and F12 against the digitised slides; the mesh (statistics, top
cross-section with edges, through-thickness zoom, the ap1 joint with its 2,411 slave nodes, the 7 node layers).
Decimated for size: the can and lid by their outer surface only; fields quantised to 255 levels; the unrolled sheet
interpolated onto 1 mm bins; 25 slide images as JPEG. A post-processing hook `Q_OUT` (cvfe3d.jl) returns the nodal
heat sources; it does not touch the residual.

#### The remaining rest-1 / CC-charge offset (branch `fix1d`, 14 October 2026)

- *Sandbox.* Worktree `../3D Li Ion Battery-fix1d` (branch `fix1d` from `speed`), [workstation] `<workspace>/liion3d_fix1d`
  (`RD=<workspace>/liion3d_fix1d` on `sp_push.sh`, `sp_launch.sh`, `sp_relaunch.sh`). The 1D cell got the reference
  particle (`make_ctx(...; PARTICLE_MASS = :consistent)`, as `make_ctx3d`; tested: AD = central differences, the
  3D strip step for step to 1e-11 V, lithium to 1e-12). Every 1D run takes 10-20 s (`scripts/dev/fix1d_ablate.jl`).
- *Baseline.* 1D with the reference particle (10 cube-root linear elements, consistent mass), lumped T, no mixing
  heat: rest 1 −2.89 mV mean against R1 (the 3D full cell −2.49; the 1D has no foil IR, so CC segments compare as
  changes only).
- *Ablations (one setting at a time, 38 runs, `docs/stage5/offset_fix1d/ablation.csv`).* Nothing in the
  interpolants moves rest 1 the right way: natural spline ends −0.8 mV; Akima/makima/spline Eeq_pos ≤ 0.1 mV;
  dE/dT linear 0; OCV reference 298.15 K 0.02 mV; time tolerance 1e-3 +0.08 mV; kinetic window 0. Every
  equilibrium, inventory and temperature setting of the model file was read again (dmodel.xml, report variables,
  weak expressions, shape functions, solver log) and matches ours: c_s,max (pos = material cEeqref), c_s,0, ε_s,
  the volumes (intop3 = 374 paired positive domains, straight-sided, I_1C 17.2056 A), the OCV and dE/dT tables and
  their interpolation, T only through F/RT, 2RT/F and (T − 298 K) dE/dT, no Arrhenius anywhere, no film, no double
  layer, the probe (phis on 6527, phis0 constrained).
- *Decomposition* (`decomposition.csv`): the 3D model's error against R1 (1.93 mV RMS) is the sum of two 1D
  signatures to 0.22 mV RMS: (A) an inventory-like term, the 1C current × (1 − 0.154 %) (or the negative capacity
  +0.17 %), and (B) a thermal term, 0.91-1.0 × the printed approximate heat of mixing (`MIXING_HEAT=approx`), or
  equally the electrochemistry seeing T + 0.4 (T − T0) in all three temperature paths at once (kinetics, OCV,
  diffusion potential; no single path does, `scripts/dev/fix1d_tpath.jl`).
- *Cause of (B), from the model file: R1 and the temperature targets come from two different solves.* The study's
  last computation is COMSOL 6.4.0.343 (`lastComputationVersion`), solved 14 April 2026 (report solver log; events
  at 6143.4, 7297.8, 7802.8 s = R1's switches). The slides (F1, F11) and the stored plot ranges are from an earlier
  solve: plot group pg44 (T and Icell at the hot point) stores data to t = 7779.909 s (also the study's stored
  `p:t`), and the slides' current steps sit at 3071, 3574, 6137, 7276, 7780 s (`two_solves.csv`), not R1's
  3079.2, 3584.2, 6143.4, 7297.8, 7802.8 s; its current range is 17.205574 A (= ours). Both porous electrodes carry
  `UseApproximateHeatOfMixing = 1`, and the report prints the term in Q_h. Bin by bin through the CC discharge,
  F1 − R1 (old minus new solve) = −0.15, 0.01, 0.52, 0.66, 0.64, 1.28 mV against −(B) = 0.04, 0.18, 0.40, 0.61,
  0.72, 1.44 mV: the 6.4 solve that produced R1 includes the approximate heat of mixing; the earlier solve (whose
  temperatures F11, R2, T11, T12 we match to ≤ 0.1 K without it, and on which A27 rested) did not.
- *(A) is not explained.* F1 − our 3D = 0.11, 0.41, 1.23, 1.75, 2.03, 2.79 mV against (A) = 0.35, 0.53, 0.91,
  1.51, 1.92, 2.82 mV: it is in both COMSOL solves. No model setting produces it; the reference's segregated
  time stepping (exactly two sweeps per step, the particle groups' Jacobians frozen, the positive particles damped
  0.8, termination on the update size; solver log and sol3/t1/se1) is the remaining suspect, not testable without
  emulating COMSOL's internals.
- *Switch in 3D.* `MIXING_HEAT=:approx` now works in `cvfe3d.jl` (`mix=approx` in `run_stage5.jl`): the node term
  i_v [E_th(θ_surf) − E_th(θ_avg)], E_th = E_eq + T dE/dT (A22 reference, `ETHERM_SIGN`), both electrodes (A23,
  `MIX_POS`); segregated solve only (the term's θ_avg is outside the monolithic pattern; in phase B it is exact).
  Tests: refused monolithic, default off, phase-B Jacobian = central differences, and the 3D strip with the lumped
  cell's capacity and convection = the Stage-2 cell with the same term (E 1e-8 V, T 1e-6 K).
- *User's decisions (14 October 2026, via the coordinator):* A27 ON, `MIXING_HEAT=approx` the default again in
  `build_cell`, `build_thermal`, `build_model3d` and `run_stage5.jl` (`mix=none` the switch; the run name always
  carries the setting, so new default runs never reuse the earlier no-mixing cache names); the monolithic 3D thermal
  solve refuses it with a message pointing to `segregated` or `mix=none`; isothermal runs ignore it (no heat
  equation). Earlier gate results stand as recorded, run with it off; the Stage-2 and Stage-4 drivers keep naming
  their settings. R2, T9–T16 and the slides are comparisons against the earlier solve (guide §29.5). (A) accepted as a
  known residual, about 1 mV. `s5_fx_full_mix_20261014-1054` is the Stage-5 production run; `scripts/remote/
  fx_fetch_mix.sh full_mix` fetches and tabulates it (`scripts/fix1d_mix_report.py`). Tests (all 19 sets pass,
  `s5_fx_tests_*` in a separate workspace `<workspace>/liion3d_fix1d_tests`, so the queued run's code is untouched): the
  monolithic thermal tests name `MIXING_HEAT=:none`; the default, the refusal and the isothermal case are tested.
- *Predicted 3D effect* (signatures): MIXING_HEAT alone: CC discharge 1.15 → 2.0, rest 1 2.53 → 3.13, CC charge
  2.22 → 1.26, rest 2 0.58 → 0.21 mV RMS; with (A) as well all four ≤ 0.45 mV.
- *Is (A) the reference's segregated stepping? No* (`scripts/dev/fix1d_segregated.jl`, dev only;
  `segregated_emulation.csv`). The 1D cell stepped on the R1 times, BDF1 then BDF2, each step solved as the log and
  sol3/t1/se1 describe: groups [φ_l, φ_s, i_app] (Jacobian every sweep, two solves), [c_l] (once per step),
  [c_s neg], [c_s pos, damping 0.8] (Jacobians frozen, rebuilt on a step-size change), [T]; two sweeps. The salt
  equation had to be in the report's substituted form: with our flux form every block Gauss-Seidel variant (even ten
  sweeps, Jacobians updated) diverges at the 63 s steps. Against the converged solution on the same steps the
  two-sweep run is −1.14 / −1.32 / +0.45 / +5.42 mV (CC discharge / rest 1 / CC charge / rest 2), total lithium
  drifts 0.6 %, and the negative gives up 0.05 % MORE lithium by 3079 s: the opposite sign to (A) (+1.42 / +3.08 /
  +0.97 / +0.03 mV; −0.154 % moved). The least-squares multiple of the emulated difference that gives (A) is −0.39
  (one sweep −0.09, three −0.88, ten ≈ converged); updating the particle Jacobians changes nothing, dropping the 0.8
  damping halves the error, a tolerance-based stop removes the rest-2 error, Anderson (depth 1) does not help; the
  mixing heat changes nothing. A segregated error of this kind would also leave several mV in rest 2, where R1 and our
  3D agree to 0.4 mV, so the reference's own sweeps must have converged far better than the two-sweep emulation.
  (A) is not a reference-side segregation artefact of this kind; it stays unexplained.
- *Validation runs ([workstation] <workspace>/liion3d_fix1d):* half cell to 3700 s with `mix=approx`
  (`s5_fx_half_mix_20261014-1054`, running at hand-back, ~1 h) and the full cell queued behind it
  (`s5_fx_full_mix_20261014-1054`: `run full pardiso segregated Nr=10 mn pir=0 theta=0.5 gamma=4 pth=24 stops=ref
  pmass=consistent mix=approx`, WAIT_PID/NEED=60, checkpointed, ~5.5 h). Tests: all pass (`s5_fx_tests_20261014-0852`).

**T13 located (14 October 2026, branch `t13`; post-processing only, no new solve).** The user's decision: locate
T13's extremes from the stored 6120 s fields. What it took: `scripts/stage5_t13_locate.jl` ([workstation], ≤ 10 GB, about 3
min per run) on the results page's extraction, and `scripts/stage5_t13_slide.py` (slide 24 read through its own
colour bar), launched by `scripts/remote/t13_run.sh` in `<workspace>/liion3d_t13`; final runs `s5_t13_locate_20261014-0922`
and `s5_t13_slide_20261014-0927`; result `docs/stage5/t13_locations.md` with its CSVs and `t13_slide24.png`.

- T13 reproduced exactly from `fields.f32`. The reference's pg37/pg38 node set was reproduced too: the boundary of
  each electrode selection on the decoded mesh is 169,632 triangles, the reference's stored count, and our ranges over
  it are unchanged.
- All four extremes sit at sheet ends, each a single (x_wp, y_wp) node column carried through all 7 z layers. Negative
  minimum: unit 2's layer-2 negative, Cu-foil face, 0.58 mm from unit 1's end, where the unpaired outer negative
  turns paired; it is one node along the sheet, 0.034–0.038 below its neighbours, in a depleted pocket (c_l 27 mol
  m⁻³). Positive maximum: unit 1's layer-8 positive, Al face, 0.35 mm from its end (a lens of 6 columns per roll
  within 0.005). The passing two: the negative's separator face 0.21 mm from the outer end, and the positive at the
  inner end. These are Stage 3's 2D node columns exactly.
- Interior (beyond 2 mm from both ends, unpaired coatings excluded): negative 0.4235–0.5701, positive 0.2092–0.3475,
  as Stage 4 (0.4237–0.5706, 0.2107–0.3447). Slide 24 puts the reference's lens and streak at the same node columns
  with the same extent (red-end pixels 688 against our 694; centroids equal to 0.01 mm). The lens body agrees
  (median −0.0003) and ours runs higher at its peak. The slide's lit colours lie 10–29 RGB units off the legend, so
  interior values cannot be read from it.
- Discretisation tests that need no solve: the local scale h²|f″|/8 at the negative minimum is 0.015 (> the 0.0105
  miss); Stage 3's 2D runs show the end extremes move by far more than 0.005 with the along-sheet resolution (no dip
  at all on st1/st2), not with N_r (< 10⁻⁴); T4 (−3.3 s, negative-limited) rules out an inventory offset. Verdict: an
  end feature resolved by one to three nodes, most likely a scheme difference (CVFE against FE on the same mesh), not
  physics. To settle it: the 2D decoded mesh refined at the outer end (a solve, not run; Stage 3's `study:dec1` was
  killed at its 11 GB cap on 13 October).
- Side finding: `stage5_page_extract.jl` locates the sheet with x_wp = X − X0, mirrored (the work plane is x_wp = X0 −
  X). With it, 17,556 electrode nodes are unlocated and only 11,648 get the right s and unit, so the page's unrolled
  sheet is mirrored. Not fixed here (the fix needs a re-extraction and a page rebuild).
- Failures and fixes on the way: the first neighbour test crossed the foils (fixed: neighbours within the coating
  only). The first drawn-face count kept faces between two selected domains (283,680 triangles; fixed: 169,632). The
  first colour bar included the tick marks, which pulled lit pixels onto the tick values (fixed: central columns
  only). Mid-scale slide pixels are too far off the legend to read (reported, not forced). One local image test on the
  laptop ran too long and was stopped. Thirteen [workstation] runs: 4 of the locate script, 9 of the slide script (logs
  `s5_t13_*`).

### Stage 5 wrap-up (branch `stage5-wrap`, 14 October 2026): merges, the extractor's frame, the checks

Worktree `../3D Li Ion Battery-wrap`, branch `stage5-wrap` from `main` (c75e377); [workstation] workspace `<workspace>/liion3d_wrap`
(pushed with `RD=<workspace>/liion3d_wrap bash scripts/remote/sp_push.sh`; never the production run's `<workspace>/liion3d_fix1d`);
post-processing runs through the new `scripts/remote/wrap_run.sh` (holds the session, hard memory cap, full log,
outputs copied back; it is not started unless the cap plus 25 GB are available, since the production run grows after
its start).

- *Merges.* `fix1d` then `t13`, with `--no-ff`. Conflicts: the narrative (both sides kept, in order: the results-page
  entry, the offset sandbox, T13; the A27 decision row moved after the other 14 October rows); `logs/
  s5_sp_full_exact_20261014-0220.log` (a log copied while its run was still writing: the longer, finished copy kept);
  `build_history/sync_logs.sh` (each branch had added its own workspace block: now one `sync_[workstation]` function called
  for every workspace, `liion3d`, `liion3d_s4`, `liion3d_speed`, `liion3d_fix1d`, `liion3d_t13` and `liion3d_wrap`);
  `logs/README.md` (the union of both indexes, 182 logs). Then a docs-only branch (62bcddc), merged without
  conflict; its logs were byte-identical to the copies `fix1d` and `t13` had already brought.
- *The index's stamps.* A checkout or a merge gives every log file the checkout time, so the sync rewrote "Last
  written" for every log. Fixed in `sync_logs.sh`: a log whose size is unchanged keeps the stamp the index already
  holds; a new or grown log takes its file time (copied with `cp -p` from the machine that wrote it), written in US
  Eastern whatever the syncing machine's clock (the laptop's clock ran two hours behind EDT today; one run name,
  `s5_wrap_tests_20261014-0951`, took that clock: it ran at 11:51 EDT).
- *The page extractor's work-plane sign* (`scripts/stage5_page_extract.jl`; found by the T13 agent). It located the
  sheet with x_wp = X − 0.0875 m, the mirror image of the frame used everywhere else (`src/meshgen2d.jl`: X = 87.5 mm −
  x_wp, Y = 13.25 mm − y_wp). Now x_wp = X0 − X and y_wp = |Y − Y0| with X0, Y0 read from `data/geometry.csv` (the
  y handling was already right: roll 1 at Y < Y0, roll 2 its mirror image). Each roll node is located in a layer of
  every roll material it touches (`sheet_mat.f32`): a node on an interface has one position per side, and across a
  unit boundary (a positive coating's outer face against the next winding's separator) the two differ by a winding,
  which a single position per node would put one lap off on one of the two layers. `sheet.f32` keeps one position per
  node (the electrode's own coating first). The page builder uses the material's own position for each layer, and the
  tab footprints from the extractor's check instead of clustering the pair's masters along s (the pair gives each
  18 mm tab only six masters on the foil, so the clustering had split the tabs and added stray points: 127 bars
  before, 32 now, 8 per foil per roll).
- *The run's own MIXING_HEAT.* The extractor builds the model with the run's setting, from its name (`_mixapprox`,
  `_mixnone`; no token = an earlier run, without it), the particle mass likewise, the mesh from `s5_half_`/`s5_full_`;
  arguments `dir=` (another workspace's cache, read only), `out=`, `mix=`, `pmass=` override. Recorded in `meta.json`.
- *Validation* (`s5_wrap_extract_20261014-1206`, `-1209`, the fixed extractor on the earlier no-mixing run
  `s5_full_replay_..._pmassconsistent_refsteps` in `<workspace>/liion3d_speed`, read only): all 444,094 roll nodes located in
  every material they touch (before: 18,536 unlocated); all 426,608 electrode nodes in a coating of their own
  electrode; s spans 0 … 2473.918 mm, the sheet length, for every material in both rolls; the pair's masters under the
  positive tabs lie at x_wp 40.000 … 58.000 mm, inside the 8 footprints of `data/xsec/roll1_tabs.csv` (48 of 48 per
  roll; units 1–8, layer 7, the lower-right strip, s 4–22 mm for unit 1 up to 2260.8–2278.8 mm for unit 8), the
  negative tabs at −60 … −42 mm (units 1–8, layer 3, lower left); every one of the 222,047 roll-2 nodes has a roll-1
  node at (X, 2Y0 − Y, Z) with the same materials and the same positions (max |Δs| 0). `fields.f32` and `probe.csv`
  are bit-identical to the extraction the page was built from (the run has no mix token, so Q_h is built without the
  term although the package default is now `approx`). Independently, `scripts/stage5_t13_locate.jl` on the new
  extraction (`s5_wrap_t13check_20261014-1211`): "extractor locates 426,608, this script 426,608; same s and unit for
  426,608" (before 409,052 and 11,648), and its ten T13 tables reproduce the committed ones byte for byte. The page
  template had no other dependence on the frame (the line plots and the viewer use global coordinates). Test page
  (`s5_wrap_pagetest_*`, the earlier run, the new builder) checked in headless Chrome: no errors besides a
  ResizeObserver loop notice from the unrolled sheet's resize handler (now deferred to the next frame); the viewer,
  the unrolled sheet (unit 1's unpaired outer negative at s 0–333 mm, both rolls alike) and 17 plots render.
- *Fetched:* the fast-against-first-run comparison (`docs/stage5/compare_s5_full_replay_Nr10_rtol0.001__s5_full_replay_
  Nr10_rtol0.001_mn_pir0_theta0.5_gamma4_tend4700.csv`, log `s5_sp_cmp_full_exact_20261014-0220`: 210 common states,
  max |ΔE| 1.3 × 10⁻¹⁰ V, T extremes 3.6 × 10⁻⁸ K) and the half-cell heat-of-mixing run (`s5_fx_half_mix_20261014-
  1054`, 115 stored states to 3716.8 s, 4262 s of integrator wall time; `docs/stage5/offset_fix1d/half_mix/`): against
  R1 (points after 0.5 s) CC discharge mean −1.46 / RMS 1.92 mV, rest 1 −3.13 / 3.18 mV, the first 22 CC-charge points
  −1.71 / 1.73 mV; the 1D prediction −1.42 / 1.85, −3.08 / 3.13, −1.78 / 1.80 mV; without the term −0.95 / 1.16,
  −2.49 / 2.53, −2.52 / 2.53 mV. The 1D signature predicts the 3D change to 0.05–0.07 mV. `scripts/fix1d_mix_report.py`
  also writes every R1 point (`points.csv`) for the results page.
- *Tests* (`s5_wrap_tests_20261014-0951`, `<workspace>/liion3d_wrap`, 4 threads, 8 GB cap): all 19 sets pass (682 tests).
- *Production run* `s5_fx_full_mix_20261014-1054` (`<workspace>/liion3d_fix1d`) started at 12:06 EDT when the half-cell
  run exited (cap 67 GB, 92 GB available).
- *Results-page builder prepared for the production run* (`scripts/stage5_page_build.py`, the template): arguments
  `rdir=`, `pdir=`, `log=` (the run log and its resumptions; the integrator totals are the checkpointed counters of
  the last segment), `mixlabel=`; R1 by segment beside the no-mixing run and the 1D prediction; a "Solve" column (R1
  and its switch times from the COMSOL 6.4 solve with the heat of mixing; R2, T9–T16 and the slides from the earlier
  solve without it) with the switch-time evidence; the remaining offset ((B) on, (A) accepted, with the evidence from
  `docs/stage5/offset_fix1d/`); T13 with the locations, the interior range, the verdict and the slide-24 figure; the
  fast-against-first-run check.
**Production run and results page (15–16 October 2026, `stage5-wrap`).** The wait was split by the coordinator's
pause (token limit) and resumed on 16 October; nothing on [workstation] needed restarting.

- *Production run* `s5_fx_full_mix_20261014-1054` (`<workspace>/liion3d_fix1d`; full cell, `stops=ref`, `pmass=consistent`,
  `mix=approx`, segregated, modified Newton, 16 Julia threads, Pardiso 24): finished 14 October 16:48 EDT without a
  restart; 191 stored states, 0 rejected, 5267 Newton iterations, integrator wall time 16,921 s (4.7 h) against the
  reference's 11.7 h; peak 47.3 GB under a 67 GB cap. Against R1 (all R1 points, as the run's log): RMS 1.890 (max
  4.605) / 3.182 / 1.208 (max 2.388) / 0.213 mV (CC discharge / rest 1 / CC charge / rest 2), means −1.33 / −3.13 /
  −0.85 / −0.11 mV; without the term 1.171 / 2.531 / 2.217 / 0.582 mV; the 1D prediction 1.83 / 3.13 / 1.26 / 0.21 mV.
  The heat of mixing moved every segment as the 1D signature said (to 0.06 mV RMS); the rest is (A). T at 6120 s
  30.681–34.418 °C (303.831–307.568 K) against R2 28.342–30.422 °C: 3–4 K warmer, the term itself (Stage 2 had shown
  27 % of the heat in it); the earlier solve has no such term, and the run without it matched R2 within 0.05 K.
  `docs/stage5/offset_fix1d/full_mix/` (`fx_fetch_mix.sh full_mix`).
- *Extraction* (`s5_wrap_extract_20261016-0111`, ≤ 12 GB, the fixed extractor reading `<workspace>/liion3d_fix1d` read only,
  writing to `<workspace>/liion3d_wrap`): MIXING_HEAT = approx taken from the run's name (Q_h with the term); the sheet checks
  as on the earlier run (all 444,094 roll nodes, tabs, mirror). T13 located on this run (`s5_wrap_t13prod_20261016-0113`,
  `docs/stage5/t13_production/`): negative 0.34248 … 0.59111, positive 0.16378 … 0.42937; the four extremes at the same
  four nodes as in the location study; only the negative minimum misses now (+0.0107; the positive maximum +0.0039
  passes); interior (beyond 3 mm, unpaired coatings excluded) 0.4232–0.5709 and 0.2097–0.3465.
- *Results page* (`s5_wrap_page_20261016-0122`, the final of five builds that night: the interior-range rule, a
  "without the heat of mixing" column, neutral badges for the earlier-solve comparisons, the ablation count without
  its baseline, wording): `docs/stage5/stage5_results.html`, 8.42 MB. T1–T10 and T14–T16 pass or lie within;
  T11 and T12 lie outside the earlier solve's ranges by the heat of mixing (the no-mixing column lies within); T13
  misses at the negative minimum. The fast solver's check is labelled against "the first full-cell run" rather than
  against the run's working name, so the page cannot be read as copying COMSOL. Checked in headless Chrome at 1280 and 390 px: no
  console errors; the viewer, the unrolled sheet (32 tab bars), 17 plots, 25 slide cards and the T13 figure render.
- *Tests* before the commit (`s5_wrap_tests_20261016-0123`): all 19 sets pass (682 tests).
- *Log sync, one more fix.* The first sync of the night left the production log at its 12:19 partial copy: [workstation]'s
  ssh server resets some of many quick connections, the archive fetch for that workspace failed silently, and two
  workspaces handed back archives from 14 October. `sync_logs.sh` now removes the remote archives before writing
  them, tries each step three times and names any archive it could not fetch; the next sync brought the full log
  (25.6 kB).

### Stage 6: not started

For each stage, record here: what it took (runs, time, machines, run names in `../logs/`), what failed and the fix,
the gate results against R1/R2/T-targets, and the user's review.
