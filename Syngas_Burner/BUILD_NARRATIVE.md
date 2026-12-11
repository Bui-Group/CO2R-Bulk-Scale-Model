# Build narrative

What was done and decided, with dates. Newest entries at the end of each section. Times are EDT.

## Stage −1: the implementation guide (31 October 2026)

Agent: Claude Code (Opus 5.5, `claude-opus-5-5`), headless, on Researcher B's laptop; launch record in
`build_history/STAGE_MINUS1_RUN.md`. Procedure: `GUIDE_BRIEF.md`; domain: `DOMAIN_BRIEF.md`.

### Inputs read (12:40–12:50)

- `GUIDE_BRIEF.md`, `DOMAIN_BRIEF.md` in full; `templates/STAGED_GUIDE_TEMPLATE.md`; the Li-ion jelly-roll guide
  (`templates/LI_ION_3D_IMPLEMENTATION_GUIDE.md`, 3677 lines) and the CO₂R guide v7.2 (2903 lines), both read in full by the
  guide writer itself.
- The reference documentation `models.cfd.round_jet_burner.pdf` (text extracted; pages 3 and 13 viewed as images to read the
  Greek letters: the turbulence model is k-ω, p. 13; the EDM rate is Eq. 2, p. 3).
- The model file `round_jet_burner.mph`, read-only (unzipped to a scratch folder; `dmodel.xml` searched), because several
  settings were unclear from the documentation: the k-ω constants, the wall treatment, Kays–Crawford for heat and mass, the
  EDM regularisation limit, the inlet turbulence settings, the outlet's backflow suppression, the gravity flag (disabled),
  viscous dissipation (on), the mesh distributions, and the stored solver log (112 segregated iterations, 688 s on 12 cores,
  final error estimates near 10⁻³). Recorded in `docs/reference_model_settings.md`.
- The data files in the folder root.
- Not read: `SPEC_PLAN.md`, `templates/GUIDE_BRIEF.md`, `templates/README.md`, `comsol_reference/` (added by a parallel
  session at 12:59; only its commit message was seen, which names the variants original, cold and refine2), any other folder.

### Sources (12:45–13:00)

- DOIs of 32 sources found on Crossref (`docs/sources_to_fetch.md`).
- Fetched and opened: NASA/TP-2002-211556 (NTRS; coefficients of CO, O₂, CO₂, H₂, H₂O, N₂ read from Appendix D with page
  numbers; the form of eqs. 1–3, p. 2); the TNF document SANDchnDoc11.pdf (pp. 1–6 in full); the TNF flame A archives
  SANDchnAY.zip and SANDchnAV.zip (`literature/README.md`).
- The COMSOL copies of the five data files match the TNF originals row for row; only the header comment character differs.
- Converted the flame A statistics (Favre scalars at the centerline and at 20–60 D; LDV at 0–60 D and the axis) to
  `data/flameA/*.csv` (`scripts/convert_tnf.py`).

### Findings while writing (13:00–13:35)

- **The reference's pipe wall is probably on wall functions.** Its fuel-inlet distribution (20 elements, ratio 4 across the
  pipe radius) gives a first element of about 52 µm if graded toward the wall: y⁺ ≈ 18 at the model's Reynolds number
  (derived). Decision 5's condition for switching is then likely met; the guide plans both treatments (O-2).
- **"NASA 7-coefficient" vs the cited report.** NASA/TP-2002-211556 publishes the 9-coefficient form; the guide uses it and
  asks Researcher B to confirm (O-15).
- **TNF Z_st.** From the TNF Table 2 element fractions, Bilger's Z_st is 0.2929 with the NASA atomic weights; the document
  states 0.295 (O-23; reported, not adjusted).
- **The measured exit profile** integrates to a bulk velocity of 79–80 m s⁻¹ (stated 76 ± 1.5) with U_c/U_b ≈ 1.32: a Stage-1
  validation target and a caution that the exit flow is not exactly fully developed.
- **Derived magnitudes** (`data/derived_quantities.csv`): T_ad(Z_st) = 2242.0 K for the reference coflow, 2365.1 K for real
  air; Q = 9.706 kW for complete combustion; Re = 29,363 (μ = 10⁻⁵) and 16,711 (TNF ν); coflow 0.1384 kg s⁻¹.
- **The reference's heat capacities** differ from NASA by up to 1.2 % at 2000 K (its Table 2); entered as an
  agreement-budget item.
- **Pardiso settings.** The Li-ion lesson (matching off) is not transferred blindly: this Jacobian is a saddle point with zero
  pressure diagonals; the guide asks for a benchmark (O-24).
- **The smooth van Albada form.** The published van Albada slope is not zero at extrema; the guide adds a smooth positive part
  so the scheme is TVD to O(ε²) and C^∞.

### Decisions recorded

The decisions of 31 October 2026 (DOMAIN_BRIEF §4) are in guide §29 with their consequences. Open decisions with
recommendations: guide §22 (O-1 … O-25); three are marked "before Stage 0" (O-2, O-15, O-18).

### Cold-read audits

**Round 1 (13:34–14:02).** A fresh sub-agent (Opus 5.5, effort xhigh) given only a copy of the guide and `data/` listed
what it would have to guess for Stages 0–4, every contradiction and every formula it believed wrong
(`build_history/audit1_report.md`): 22 guess-points, 16 contradictions, 17 formula findings; 2 blockers, 10 major, 43 minor. All were
fixed (commit a8f7090, 14:03–14:10). The two blockers and the most consequential fixes:

- **The Newton kernel copied from the templates rejects guarded steps.** The CO₂R and Li-ion kernels scale the Newton step
  by the guard factor s before the monotonicity test, which then compares the simplified correction (1 − αs)‖Δu‖ with
  (1 − α/2)·s‖Δu‖: every step with s < 1/(1 + α/2) is rejected in the linear regime, and halving α makes it worse. The guard
  now caps the damping factor (α ≤ s) and Δu stays the full correction. This is a flaw in the template code itself; it may
  have been masked in the earlier builds because their guards rarely fired.
- **ln 0 in the initial states.** The fuel's O₂, CO₂ and H₂O (and the Burke–Schumann state's zeros) have no logarithm. Every
  inlet zero is replaced by Y_trace = 10⁻²⁰ (deviation D13) and every constructed initial state is floored at it; Z is
  clamped to [0, 1] before the Burke–Schumann state. This also keeps the species logarithms far from the exp clamp.
- The lip-edge corners (the flame anchor) now have their own rule; the Stage-1 operator is pinned to the 2D radial operator;
  the wall-function option is complete and history-free, with Reichardt's constant set so the log law has the reference's
  B = 5.2; wall flux signs fixed; the exact identities restated so that they hold exactly (uniform scalar against the
  continuity row, uniform temperature against the species rows, element telescoping); B2–B3 account for the coflow seeds
  (which can add 180 W, 1.9 %, of heat release); the Jacobian pattern widened to 5 × 5 blocks.
- The NASA fits use R = 8.314510 J mol⁻¹ K⁻¹ (their p. 7); with CODATA R the tabulated enthalpies of formation were missed
  by 5.7×10⁻⁶. `scripts/derived_quantities.py` now uses R_NASA for the thermodynamic functions; the derived numbers moved in
  the sixth digit only.
- 24 numerical settings that were typed only in the guide are now rows of `data/parameters.csv` (96 rows); gate thresholds
  go to `test/gates.toml` in Stage 0.

**Round 2 (14:10–14:39).** A new sub-agent on a fresh copy of the revised guide and `data/`
(`build_history/audit2_report.md`): 0 blockers, 8 major, 37 minor. All fixed (commit f76e82c, 14:40–14:42):

- the outlet half u-CV now has its radial convective fluxes and a defined lower face, chosen so its continuity is exactly
  half of the last cell's;
- wall functions on the staggered momentum CVs (each straddles two wall cells) and the ω production in wall cells;
- molecular coefficients on wall faces (an inconsistency between §6.3 and §9.3);
- the Fuller prefactor is now stored in SI (1.0×10⁻⁷ m² s⁻¹); read as written, the old row gave diffusivities 10⁴× too large;
- G0.1 now asks 10⁻⁹ and the derived quantities are printed with 17 digits (10-digit printing failed a correct build);
- the final Newton correction is guarded (an RMS bound allows one component to move by √N·rtol of its scale) and is off
  inside pseudo-steps;
- trace species have a floor in the step guard (ℓ ≥ −600), so no Jacobian column can vanish at the exp clamp;
- identity (a) uses the coflow composition (the outlet's smooth-upwind density otherwise differs by 10⁻⁷);
- the Burke–Schumann product bound is restricted to the lean side: on the rich side the EDM splits O₂ 1:1 between the two
  reactions, so Y_H2O above the Burke–Schumann value is correct there;
- 21 more numerical constants moved into `data/parameters.csv` (117 rows), and the reference's own c_p table into
  `data/tables/comsol_cp_table2.csv`.

The fixes after round 2 were not cold-read again (GUIDE_BRIEF allows two rounds before review): open decision O-26.

### Inputs that arrived during the run (not read)

At 14:20 a parallel session committed `build_history/REVIEW_INPUTS.md` and decisions in `SPEC_PLAN.md` ("square lip,
stalled state as Tuesday's approximate reference, wall functions by D5"), and COMSOL re-solve results in
`comsol_reference/`. Per the isolation rule of GUIDE_BRIEF they were not read; they enter at Researcher B's review as a dated
decisions section of the guide.

## Review pass: the review decisions incorporated (31 October 2026, from 15:11)

Agent: Claude Code (Opus 5.5), continuing the Stage −1 session at Researcher B's request. Inputs, as allowed for this pass:
`build_history/REVIEW_INPUTS.md`, `build_history/REVIEW_DECISIONS_2026-10-31.md` and `comsol_reference/README.md`; nothing
else outside the guide's own files.

### What changed (commit f8e235f)

- **Guide §29.3** records every item of both files (R1–R16) with its consequence and overrides all earlier text. The
  operational sections were brought into line so that the building agent never has to reconcile the two.
- **Wall functions are the model** (§6.3 rewritten; integration kept as a switch for after Tuesday). The convex lip edges
  now have explicit rules: the two wall cells beside each edge carry their own single-face wall terms, the diagonal cell is
  interior, half-wall momentum faces use the convex-edge corner value, nothing is averaged across the edge.
- **Mesh family M0 and M0×2** (§9.1; new `data/tables/meshes.csv`, so no mesh number is typed into `src/`). M0×2 has
  51,200 cells, the same as COMSOL's `refine2`. Mesh gates for Tuesday are the two-level Richardson estimate (E_ours with
  p = 1, the p = 2 value reported); ≤ 0.25 % becomes the pre-paper gate (O-28).
- **Stage 1–5 tasks and gates:** wall-function gate G1.5w; G1.5 (y⁺ ≤ 1, C_w) only for `:integrate`; V0 against the
  reference's fuel-inlet lines; Stage 2 against the stalled doubled-mesh cold state with the far field weighted; a new lip
  recirculation gate G2.12 (L_rec, u_min,lip, ω_max,lip in a defined lip window); G3.7 "not available" (no
  frozen-temperature re-solve exists); Stage 4 against `simplified_unconverged` (stalled, 2×10⁻³) and `refine2` with the
  geometry term.
- **§19.5:** the measured targets (40 K, 2 m s⁻¹, 0.01, 2 D) are the reference's discretisation error; E_refiter is the
  stalled estimate (2×10⁻³ burning, 7×10⁻³ cold); E_geom added for cross-geometry comparisons; one explicit pass rule; a
  fail within 3 × E_refiter of a stalled reference is annotated "inconclusive" (it stays a fail).
- **Every Julia run on [workstation]:** §16.3 and `CLAUDE.md` now give the recipe (tests from a tarball of the working tree;
  runs from a git bundle into one worktree per commit; caches stay on the machine with their manifests committed; the
  keep-alive; thread limits while COMSOL shares the machine).
- **Hazards from the COMSOL runs:** the lip watch with an ordered response (identities, local k-ω elimination, a lip-window
  CFL cap, then stop) in §12.4; "never skip the march"; `REACTIONS = :off` is the rate × 0 on the reacting code path.
- **§22:** O-2, O-15, O-18, O-25 and O-26 closed; new O-27, O-28, O-29. **§25:** D6 and D9–D13 approved; D8 rewritten for
  wall functions; register R10 (the reference's chamfers).
- **Data:** wall-cell y⁺ rows in `data/derived_quantities.csv` (script extended; the other rows unchanged); the Reichardt
  constants relabelled "primary source NOT yet opened" (S34, DOI 10.1002/zamm.19510310704) because they are now on the
  model's main path; a `cfl_lip` row; `docs/sources_to_fetch.md` puts S2 and S1 first and adds S34. `CLAUDE.md` also no
  longer forbids the coarse-to-fine prolongation that §7.3 prescribes (its "case, mesh or branch" rule contradicted the guide).

### Findings while incorporating the review

- **Our wall cells sit at half the decision's y⁺.** The decision's y⁺ ≈ 18 (M0) and ≈ 9 (M0×2) are at COMSOL's first node.
  Our cell-centred unknowns are at half the first cell: y_P⁺ = 9.2 and 4.6 (derived). Reichardt's τ_w is valid there; the
  log-layer ω target and wall-cell production are not, below y⁺ ≈ 11. Kept as reviewed for Tuesday, measured at Stage 1
  (G1.5w), with a y⁺-insensitive form proposed as O-27 (decided at the Stage-1 STOP).
- **The reference's mesh is not a tensor product above the pipe** (outlet distributions 4:1, 4:1, 8:1 against the inlet
  plane's 4, 8, 400). M0 matches the counts and the near-field gradings only; the rest is our discretisation.
- **No COMSOL frozen-temperature variant**, so Stage 3 has no external verification target.
- **`refine2`'s 10.14 kW includes the slanted second coflow inlet;** on our geometry ≈ 9.89 kW is expected.
- **COMSOL's u is radial and w axial** in the exports (ours: u axial).

### Third cold read (O-26) and its fixes (16:45–17:11)

- Two background launches of the audit sub-agent (15:35, 16:28) were stopped by the headless runner (a background sub-agent
  still running 10 minutes after the turn ends is killed, and scheduled wakeups do not fire in `-p` mode); neither wrote a
  report. The third launch ran in the foreground on the same frozen copy (guide at f8e235f and `data/`), 16:45–17:02.
- Result: 0 blockers, 10 major, 19 minor (`build_history/audit3_report.md`, with the disposition). 28 fixed; finding 25
  (make M0×2 a bisection of M0) not adopted, because COMSOL's `refine2` itself doubles the counts at the same ratio; its
  consequences (the refinement ratio in the two-level estimate, prolongation between non-nested meshes) fixed instead.
- The most consequential fixes: the corrected smooth van Albada numerator (the first form was first order where slopes are
  below ε); the half-wall faces at the lip edges split for the shear; `REACTIONS` and `ENERGY` required in every run file;
  the lip gate reduced to the existence of the recirculation; deterministic conditions for the bit-for-bit regressions.
- **Decision taken in the fixes, for Researcher B to confirm (O-27):** the default wall-function form is now the y⁺-insensitive
  `:blended` form; the reviewed log-layer form is the `:log` sensitivity. Reasons: our wall cells sit at y_P⁺ ≈ 4.6–9.2 on the
  inner wall and ≈ 0.1 on the laminar outer wall, where the log-layer ω target and production are wrong and would generate
  turbulence upstream of the flame anchor (findings 2, 14, 23).
- Data: rows `limiter_delta`, `wf_abs_eps`, `diff_scale`; `ell_stop` −650 → −550 (it lay below the guard's floor and could
  never fire); `wf_CR` to all digits (121 rows).

## Stage 0: data, properties, meshes, state relations (31 October 2026, 17:30–18:15)

Agent: Claude Code, Opus 5.5 (`claude-opus-5-5`), effort xhigh, headless, on the laptop; every Julia run on [workstation]
(Julia 1.12.6 in WSL). The living log with Researcher B's message, every error and every finding is
`build_history/BUILD_DIALOGUE.md`; the gate table `docs/stage0/gates.md`; the review page `docs/stage0/review.html`.

### What was built

- The package (`Project.toml`, `Manifest.toml` resolved on [workstation]) and `src/`: the parameter reader (every row by id in a
  typed struct, status counts at start-up, the switch registry with REACTIONS and ENERGY required from Stage 2, numerics-only
  overrides), NASA 9-coefficient thermodynamics with the `:comsol_ratio` diagnostic, Fuller and mixture-averaged
  diffusivities, Kays–Crawford, atomic weights and compositions, Bilger's Z and the Burke–Schumann state, the graded-block mesh
  from `data/tables/meshes.csv` with face kinds and checks, the unknown layout with `decode`, the flame A readers, the binary
  cache format and the manifest.
- `test/runtests.jl` (540 tests) and `test/gates.toml` (every gate threshold of the guide, transcribed once, §8.1).
- `scripts/run_stage0.jl` and the remote recipe `scripts/remote/` (tests from a tarball of the working tree; runs from a git
  bundle into one worktree per commit; collect; status; machine check), tried end to end.
- Laptop scripts: the G0.8 value check against the TNF originals, the four Stage-0 figures and the review page.

### Results

All eight gates pass (77 items, 0 failures). The derived quantities of the guide writer's Python agree with the Julia
recomputation to 8×10⁻¹⁴ (69 rows), so the guide's numbers are reproduced by an independent code path. T_ad(Z_st) is 2242.03 K
with NASA and 8.7 K lower with the reference's own heat capacities (`:comsol_ratio`), the first measured E_props item. The
meshes have exactly the counts and volumes required; the smallest M0 → M0×2 ratio is 1.8986, which the two-level estimate uses
(1.90). The flame A data come back as the same doubles as the TNF originals (5,650 values).

### What failed and the fixes

- The NASA fits of the two intervals agree at 1000 K only to their printed digits (h jumps by up to 1.6×10⁻⁹ relative), so the
  T(h) inversion oscillated across 1000 K forever for a target inside the gap. The inversion now returns 1000 K there, with
  exact AD by one implicit-function step (F0-7; a consequence for the Stage-4 energy rows is recorded, not acted on).
- A CSV writer that did not quote a comma; a thread-cap check defeated by `pipefail`; a type error in the CSV reader; a test
  tolerance tighter than the round-off of face differences. All fixed, each in the dialogue.

### Findings against the guide (12; details in the dialogue)

Data `data/` lacked (four items: the 298.15 K reference, Y_O2 = 0.233 for real air, element counts, reaction stoichiometry),
added as rows and tables (F0-3; the source of 0.233 is wanted); the §30 update conflicts with this session's "do not edit the
guide" (F0-2; entry written in `docs/stage0/section30_entry.md`); h(T) is not C¹ at 1000 K to better than 10⁻⁹ (F0-7); the
`:comsol_ratio` quadrature split at its kinks (F0-5); Julia 1.12.6 not 1.12.5 (F0-1); and smaller points of interpretation
(F0-4, F0-6, F0-8–F0-12).

### Stage 0 gate (31 October 2026, 18:44)

Researcher B approved Stage 0 and the data additions provided their provenance is recorded; `Y_O2_air` became a derived row
(O₂/N₂ = 21/79 by mole without argon; the formula gives 0.232918, 0.233 is its rounding), the folder-root COMSOL copies were
checked by the operator, and §30 of the guide may be updated at each stop (only §30). Stage 0 was re-run on the relabelled data
(`s0_all_default_20261031-1848`) and its entry pasted into §30.

## Stage 1: fully developed turbulent pipe flow (31 October 2026, 18:45–19:20)

Same agent and machine. Log: `build_history/BUILD_DIALOGUE.md` (findings F1-1 … F1-7, errors, runs); gate table
`docs/stage1/gates.md`; review page `docs/stage1/review.html`; inlet profiles `data/inlet_profiles/M0.csv`, `M0x2.csv`.

### What was built

The solver stack every later stage uses: the k-ω closures and the wall functions (`:blended`, `:log`), the persistent LU with
equilibration and symbolic reuse, the affine-covariant damped Newton kernel (guard caps α, a-posteriori retry, guarded final
correction), the pseudo-transient driver (local Δτ, SER, rejection by halving, stagnation stop, every accepted step cached),
dense AD with a column-by-column check, and the COMSOL-export reader and Richardson tools. On top: the 1D pipe residual on the
jet blocks of the 2D meshes, its manufactured solution, and a driver running 17 cases (meshes, the `:log` form, Γ_pen, f_β*
off, the fuel viscosity, path checks, a diagnostic).

### Results

Every case converges (11–66 pseudo-steps, one steady Newton iteration) with the momentum budget and the bulk flow at ≤ 10⁻¹⁴;
the manufactured solutions are second order (1.94 uniform, 2.01 graded); the AD Jacobian matches central differences to
8×10⁻¹⁰; the converged state does not depend on the march. V0 passes: our M0×2 centreline 92.69 m s⁻¹ against `refine2`'s
90.81 m s⁻¹, inside the budget of 2.45 m s⁻¹. U_c/U_b = 1.215–1.220 (the reference 1.196 at the exit).

### What failed, and why

- **The friction factor (G1.6):** +15 % (M0) and +11 % (M0×2) above Blasius, B = 3.7 and 4.2. Diagnosed as the guide's
  arithmetic face viscosity in the momentum flux across the buffer layer (a harmonic-mean diagnostic gives +0.9 % on M0×2).
  Nothing tuned; a decision for Researcher B before Stage 2 (F1-4).
- **The wall penalty (G1.5w):** Γ_pen = 10³ μ is 0.15–0.25 % short of converged in f; 10⁴ μ would pass (F1-5).
- **The wall-function family does not converge** in f as the wall cell moves into the sublayer (M0×4: −7.7 %), as O-28
  anticipates (F1-6).
- **The 80-cell march from the guide's settings stagnates** (F1-3); it converges with two path overrides, which do not change
  the converged state.

### Stage 1 gate (31 October 2026, 19:4x) and the re-run

Researcher B approved the operator's five items ("approve 1–5"): the arithmetic face mean stays the model and the harmonic mean
becomes a switch (`SHEAR_FACE_MEAN`), run at Stage 2 as a sensitivity; Γ_pen = 10⁴ μ becomes the default with its provenance
in `data/parameters.csv`; the Stage-1 failures (G1.6, G1.4, the M0×4 march) are accepted as diagnosed; Stage 2 is approved;
and a 1D wall-resolved check (`WALL_TREATMENT = :integrate`, reports only) is added. The re-run of record
(`s1_all_default_20261031-2011`) regenerated `data/inlet_profiles/`; G1.5w and V0 pass. The wall-resolved family lands within
a few per cent of Blasius (−4.1 %, −1.5 %, +0.2 % on W48–W192; extrapolated ≈ +4 %), so the friction excess of the M0 and M0×2
wall functions (+10 to +15 %) belongs to the wall treatment, not to the k-ω model (F2-3).

## Stage 2: the cold jet (31 October 2026, from 19:48; at the 00:30 checkpoint)

### What was built

The 2D axisymmetric residual on the MAC grid (continuity, two momentum components with the outlet traction, k-ω with wall
functions and the convex-lip rules, five species with mixture-averaged and turbulent diffusion), colored sparse AD on a
probed pattern (84 colours on M0, 5.6 M nonzeros, probed in 18 s), the exact identities, the Stage-2 driver (cases from the
initial state, from another case or prolonged; REL_RES_TOL per §11.7; the gates G2.1, G2.4–G2.12; the verification against
the cold re-solves with every budget term; the ablation; the harmonic face-mean sensitivity), the post-processing, the plot
and review-page generators, and a launcher that survives its session (systemd units on [workstation]).

### The march: what failed, and what each device fixed

The guide's path (§7.3 column, CFL₀ = 1, §12) did not take a first pseudo-step on M0. Two causes were separated:

- **The log-mass-fraction unknowns** (F2-4, F2-5): traces at 10⁻²⁰ beside sharp fronts get Newton corrections ΔY/Y ~ 10¹⁷,
  and the guide's outlet blend removes ambient material through outflow faces. Researcher B decided (22:1x) to solve Stage 2's
  species in Y (F2-8, `SPECIES_VAR = :y`; ℓ from Stage 3 on). F2-5's flux split stays, as a fix of the outlet flux.
- **The k-ω source stiffness of the §7.3 column** (independent of the species variable): where ω = ω_cf = 34 s⁻¹ sits beside
  shear, k grows at λ = S²/ω up to ~10¹¹ s⁻¹ and the pseudo-time Jacobian is singular where Δτ λ ≈ 1 (some cell at every
  CFL); the wall cells' ω must climb e⁶–e⁸ to the penalty target under the |Δℓ_ω| ≤ 2 guard; and the jet then develops about
  one cell per step at CFL ~1. Devices, added one at a time on the Y form: 1, per-cell Δτ factors from the Newton correction
  (F2-6); 2, the cap Δτ_c ≤ τ/λ_c (F2-6b); 3, `max_iter_ptc` 40 and 4, CFL₀ = 100 (both F1-3's devices from Stage 1).

With the four devices M0 `:upwind1` converged before the 00:30 checkpoint (probe `s2_M0_probe_20261031-2308`, finished
00:18): 46 accepted pseudo-steps (15 rejected; 446 Newton iterations; 68 min), the CFL rising from 100 to 10⁶ (μ 0.20 → 2×10⁻⁵;
the last 20 steps took 1–2 iterations each, the first 13 steps up to three retries each), and the steady solve converged in 2
iterations (error estimate 7×10⁻¹²). Mass, the four elements and axial momentum close to ≤ 8×10⁻¹⁷; no outlet backflow; the
smallest mass fractions are the inlet traces (no negative Y); a recirculation sits above the lip (u_min,lip = −1.19 m s⁻¹,
L_rec = 0.53 mm). The first-order centreline already lies close to the COMSOL cold states (P5).

Two launcher faults were found on the way: a `nohup`/`setsid` child of `wsl -e` dies with its session (jobs are now systemd
units), and tracked run records under `output_stage2/` made `git worktree add` create a real directory that hid the cache
link (the production run re-solved `:upwind1` in its worktree until stopped; `run.sh` now folds the records into `out/`).

The jump to `:vanalbada` first looked like a hard failure (damping stalls at every CFL, and again on the θ_lim ladder of §7.4
step 3, which was built for it). The cause was a driver bug: the Jacobian pattern probed for `:upwind1` was reused for
`:vanalbada`, whose reconstruction reaches two cells further. With each case probing its own pattern the direct jump marches
normally. The re-solved `:upwind1` state of the production run is bit-identical to the probe's.

### Results (run of record `s2_all_default_20261101-0743`; the converged states reused from runs 0141–0612)

- **M0/default** (`:vanalbada`, from `:upwind1`): the march stagnated at μ 8.7×10⁻³ (step 50; the capped Δτ of device 2
  keeps it short of the §12.4 thresholds) and the steady solve converged in 5 iterations (device 5). **M0×2/default** (prolonged
  from M0): 26 pseudo-steps, stagnation at μ 2.2×10⁻³, steady solve in 5 iterations; 96 min, about 90 s per Newton iteration
  (Jacobian 15 s, UMFPACK factorisation 73 s, 1.3×10⁹ factor nonzeros).
- Balances ≤ 4×10⁻¹⁶ in every converged state; no outlet backflow; the pipe at L_p/2 reproduces Stage 1 to 6×10⁻¹⁰ (M0) and
  7×10⁻¹⁴ (M0×2); identities (a), (b), (d) at 10⁻¹⁶–10⁻¹⁹ on M0.
- **Verification** against the stalled cold re-solve on our geometry (E_refiter 7×10⁻³ |y_ref| in every budget, stated): all 21
  gated line-quantities beyond 20 D within the §19.5 budget (centreline u max |Δ| 1.81 m s⁻¹; Y_CO 0.0115, ratio 0.997, the
  tightest; radial u 1.82 m s⁻¹ at 20 D, 0.21 at 50 D); the coarse-mesh stalled re-solve and the original geometry (with E_geom)
  agree likewise (reported). Near field (not gated): 5.0 m s⁻¹ at 10 D, where the two COMSOL cold states differ by 4.4 m s⁻¹.
- **Mesh** (two levels, p = 1): u_c(20 D) 0.9 %, u_c(50 D) 2.0 %, Z_c(50 D) 4.7 %, r_½ 1.3 %, ṁ_e 12 %, u_min,lip 20 %; the
  pre-paper 0.25 % is far off (O-28).
- **Lip:** a recirculation in ours (u_min,lip −1.71 m s⁻¹ on M0, −1.45 on M0×2) and in the reference; ω_max,lip 1.5×10⁶ and
  2.6×10⁶ s⁻¹.
- **Smoothing:** ε_up, ε_χ, Γ_pen within 0.25 %; ε_lim not (ṁ_e 0.41 %), and the `:vanalbada` states hold negative mass fractions
  of up to 2×10⁻⁴ at the outer jet edge (F2-9).
- **Ablation** (M0, one switch at a time): χ_ω with Ŝ moves u_c(20 D) −3.1 % and u_min,lip +7 %; the log wall function −2.1 %;
  the harmonic face mean (converged via `:upwind1`) +0.6 % on u_c(20 D) but r_½ +4.6 % and ṁ_e −20 % (it acts at every corner);
  constant Sc_T, air coflow, no 2/3 ρk, the diffusivity budget run ≤ 0.4 %. F_BETA = :off did not converge by either continuation:
  a mode behind the outer lip corner drifts in pseudo-time (F2-10).

### What needs Researcher B

The negative mass fractions of the `:vanalbada` states (F2-9: accept, or a sharper ε_lim, or a species scale for the limiter's
ε), the F_BETA = :off ablation (F2-10), and the path devices recorded for Stages 3–4 (they will be needed again from §7.3-type
starts).

## Stage 3 (from 1 November 2026, 09:30 EST): eddy-dissipation reactions at frozen temperature

### The answers at the Stage-2 gate

Researcher B accepted F2-9 (G2.9, G2.7 on ε_lim) as diagnosed for Tuesday and F_BETA = :off as not converged, approved path devices
1–5 for Stages 3 and 4 (with the condition that a stagnated march first gets a k-growth cap that relaxes as it converges),
approved Stage 3, asked for the lip metric to be fixed (done from the cached states: L_rec 0.595 mm, bubble height 0.680 mm on
M0), and set the scope: M0 to the gate first, M0×2 only for each stage's final production state, the ungated ablations deferred.

### Building it

The EDM block lives on the Stage-2 code path (rate × θ_r, × 0 with REACTIONS = :off, §29.3 R15); G3.1 holds bit for bit.

### The start from the Burke–Schumann state

The guide's start (§7.3: the converged Stage-2 flow, Burke–Schumann composition, PTC, second order at once) failed its
first pseudo-step at every CFL. The diagnosis, recorded in the dialogue, found two separate causes:
- in the species block, the second-order reconstruction of ln Y across the sheet's 40-decade trace jump couples each trace to
  its neighbours' fluxes, and pseudo-time cannot regularise that coupling;
- in the coupled system, the 14–20 % density rise of the Burke–Schumann products at frozen T leaves continuity far from
  satisfied.

At CFL ≤ 0.01 the first step passes, but SER then cannot grow the CFL, for two reasons:
- the RMS of the row-relative residuals is carried by the rows of species at 10⁻²⁰–10⁻⁵ (F3-3 fixes this by putting the
  species rows of the merit on the mass-flux scale);
- at CFL ~10⁻² the merit falls only by ~CFL per step. The relaxing k-growth cap (F3-4, Researcher B's condition) was built and
  run first: it binds in no cell at that CFL and leaves the stagnation unchanged. F3-5 (the CFL doubles on easy pseudo-steps)
  ends the stagnation.

With F3-2 to F3-5, the first-order march from the Burke–Schumann state converged on M0 in 46 pseudo-steps and a 7-iteration
steady solve (run `s3_all_upwind1_20261101-1123`):
- attached: z_b 0.007 D, the Y_CO2 maximum at r = 2.38 mm;
- burning: 3.3×10⁻⁸ kg s⁻¹ of fuel leaves;
- balances ≤ 2.4×10⁻¹².

Second order is then reached by §7.4's path (the jump at CFL₀ 10, the θ_lim ladder if it fails), as in Stages 1 and 2.

The jump worked directly on both meshes (CFL₀ 10, 2–5 iterations per step). A second finding shaped the convergence test: with
F3-1's Y-equivalent norm, species at 10⁻³⁰ are invisible to Newton's error estimate, so every converged state is polished in the
guide's own weights before §11.7's REL_RES_TOL is measured (one to four iterations; the key outputs do not move).

### Results (run of record `s3_all_default_20261101-1431`, 61 gate items, 0 FAIL)

- **Attached and burning** on M0 and M0×2:
  - the flame base is the first cell above the lip on both meshes;
  - the Y_CO2 maximum sits at the lip;
  - 4×10⁻⁸ kg s⁻¹ of fuel leaves;
  - L_f is 22.5–22.6 D, where the cold centreline Z reaches Z_st.
- **Numerics:**
  - balances ≤ 4×10⁻¹⁶;
  - identity (d) with reactions 5×10⁻¹⁹;
  - positivity holds (Y_N2 ≥ 0.416, rates ≥ 0);
  - the smoothing gate holds to 1.8×10⁻⁵;
  - the switch-off regressions are bit for bit.
- **Mesh (two levels):** 0.1–0.8 % near the flame (20 D, L_f, the bubble height), 5 % at 50 D (the far field's coarse radial
  cells), 19 % on u_min,lip.
- **No frozen-T reference** exists (G3.7).
- **The lip, F3-6 (corrected at the Stage-3 gate):** the reference's nodal u_min,lip (−5.05 cold, −5.14 m s⁻¹ burning) is a
  sign-alternating oscillation of the normal velocity at the lip-top nodes beside the corners, not a flow value (the "slip
  velocity" reading of the stop was wrong; the operator read the nodes). u_min,lip and L_rec are therefore not compared with
  the reference; the bubble height is: ours 0.69 mm against 0.87 mm (cold) and 0.98 mm (burning), 20–30 % lower.

### What needs Researcher B

1. The path devices F3-2 … F3-5 and the first-order start, before Stage 4. Stage 4's §7.3 start drops the density 7× and will
   need them.
2. The polish in the guide's weights.
3. The revised lip comparison (F3-6).

## Stage 4 (from 1 November 2026, 17:01 EST): heat release and variable density, the full model

### The answers at the Stage-3 gate

Researcher B approved F3-2 to F3-5 and the polish in the guide's weights for Stage 4. He accepted the 5 % two-mesh estimate at
50 D for Tuesday, as an error band on every 50 D comparison. The lip comparison became the bubble height only: the operator
showed that the reference's −5 m s⁻¹ is a corner oscillation of the normal velocity (F3-6 corrected). He approved Stage 4, with
a checkpoint at 23:00 EST for the M0 burning state, the provenance of four sources, and a time-to-solution summary.

### Building it

The energy equation follows §4.6 and §9.3 term by term (T is the unknown, the rows are in total-enthalpy form):
- convection ṁ h(T_f, Y_f) with the species' face values;
- conduction with Kays–Crawford λ_eff;
- the species' enthalpy diffusion Σ h_k j_k with the species rows' own fluxes;
- viscous dissipation from P_k's gradients;
- T₀ at the inlets and a split flux at the outlet;
- the heat-release homotopy θ_h, bit for bit at θ_h = 1.

Identity (c) holds to 7×10⁻¹⁶. Every non-energy row at T ≡ T₀ equals the frozen problem's row exactly.

The first marches ran out of memory, not out of physics (F4-4): UMFPACK's automatic choice took its symmetric strategy for the
Stage-4 matrix and the fill exploded. With the unsymmetric strategy forced, which Stages 2 and 3 had used anyway, a
factorization takes 14 s. Every job now runs under a 30 GB memory ceiling.

F3-5 then needed one adjustment: steps of 4–5 iterations that are nearly linear (θ ≤ 0.02) now count as easy.

The guide's direct second-order march from the adiabatic-enthalpy state stalled near CFL 13. The approved first-order path
converged (21 steps), and the jump to second order took 14 more steps. M0 converged at 19:42, before the 23:00 checkpoint.

### What the full model gives on M0

- **Matches the reference:** the centreline follows the COMSOL burning re-solves closely; T peak 2140 K at 58.9 D against
  2143 K at 59.7 D; L_f 60.8 D against 60.7 D. The lip bubble height is 0.99 mm against 0.98 mm.
- **Exact identities:** balances, B1–B3 and the heat-release identity hold to round-off; Q_f/(ṁ LHV) = 1.018, the seeds
  burning.
- **F4-5, one failure that needs Researcher B:** a super-adiabatic hot spot (T_max 2840 K) in the laminar lip recirculation. There
  μ_T ≈ 0, and H₂ diffuses in far faster than heat leaves (Le_H2 ≈ 0.14 with the reference's λ = 0.1 W m⁻¹ K⁻¹), carrying
  1–1.5 MJ/kg of excess enthalpy. The reference is laminar there too but shows no hot spot. The candidates: its diffusivity
  package (S5 not opened), O-9 (the enthalpy-diffusion term) and its stabilization. Nothing has been changed.

### Path independence, regressions and sensitivities on M0

- **B5, a second path to the same state.** From the Stage-3 M0 state at T₀ (no heat release), the heat-release homotopy θ_h
  climbed 0 → 1 in nine rungs (141 pseudo-steps, none rejected, 2.5 h on 6 threads). Every key output agrees with the direct
  path's to the printed digits (T_max 2840.5 K, L_f 60.760 D, bubble height 0.986 mm): the attached state does not depend on
  how it was reached.
- **G4.1.** With `ENERGY = :frozen` the Stage-4 code reproduces the Stage-3 code's residual and Jacobian bit for bit at the
  cached Stage-3 states. With `ENERGY = :solve` at T ≡ T₀ (reactions and dissipation off), every non-energy row equals the
  frozen problem's row exactly, and each energy row is the exact combination of its cell's species and continuity rows
  (identity (c), 7.8×10⁻¹⁵).
- **Smoothing** (n 32 → 64, ε_up, ε_lim, Γ_pen) moves every key output by less than 10⁻⁴.
- **F4-5 is molecular, not numerical.** The hot spot follows the molecular diffusivities: all binary diffusivities × 1.1 raise
  T_max from 2840 K to 3005 K, with the centreline peak moving by +0.9 K. Turning off the species' enthalpy diffusion
  (O-9) lowers T_max to 2650 K, still 400 K above T_ad. The NASA-against-COMSOL heat capacity leaves T_max unchanged.
- **The wall-function form.** The log-law wall function (`wf-log`, the G4.8 ablation) converges too (27 pseudo-steps and a
  3-iteration steady solve).

### Provenance (the Stage-3 gate's item 4)

S2 (Magnussen & Hjertager 1977), S11 (van Albada et al. 1982), S19 (Pope 1978) and S34 (Reichardt 1951) were opened; the
rows citing them were checked. EDM_A, EDM_B and wf_c1 are now verified. Three findings:
- F4-1: Reichardt's second constant is 1/0.33, not 3.0 (0.1–0.2 % in u⁺ at our wall cells; kept for Tuesday, a decision).
- F4-2: the limiter's ε is a guide choice in slope units; the paper's ε scales with the mesh.
- F4-3: S2's product term counts all products; ours counts each reaction's own product. This matters only where the product
  limit is the smallest (seed ignition, the flame base).
Seventeen rows still cite primary sources that have not been opened: Wilcox (nine k-ω constants), Menter (ω_wall), Kays
(Pr_T∞, the Kays–Crawford constant), Sc_T∞ (no primary source named), Fuller (two constants) and Blasius (two constants for
the initial profile).

### M0×2

M0×2 was the night's work. Its first-order march from its own Stage-3 state ran cleanly for 10 pseudo-steps (2.3 h, 12–15
kernel iterations each at ≈ 100 s). It then hit a ceiling at CFL 254. Three things were found on the way, each with a saved
state and a diagnostic:

- **The prolonged start does not work at second order** (as at Stage 3). The converged M0 state, prolonged to M0×2, carries
  M0's lip-top wall-cell ω into cells half as tall, where the blended wall function wants ω 4× larger. In a laminar
  recirculation with k ≈ 10⁻¹⁰ m² s⁻² (ln k ≈ −22) the Newton model fails. Three rejected first steps (2 h) were the cost;
  stopping the own-path march for this hedge was my mistake.
- **F3-5 forced the CFL up while the merit rose.** Its θ rule called a step of 8 iterations easy and doubled the CFL from 127
  to 254 although μ had risen. It now requires the merit not to have risen.
- **F2-6 looked in the wrong place.** It took its per-cell factors from the Newton correction at the step's start, but the
  stall develops within the step. At the rejected iterate the correction asked Δ ln k of −5 … −18 in the outer shear layer
  just above the lip: Newton's model heads for a laminar root there. With the factors also taken at the rejected iterate,
  the march passed CFL 254 on the next try.

After that, the merit plateaued once more, at μ ≈ 0.013 near CFL 2,500. The largest rows were ln k in a thin column at the
lip's outer edge, decaying toward a near-laminar balance at ≤ 2 units of ln k per iteration (not the k-growth cap, so F3-4
was not touched). It cleared on its own: the CFL went from 8,600 to 2×10⁵ in seven steps, and the steady solve converged in 2
iterations (05:22). Neither adjustment changes a converged state; both are path devices.
M0×2/default then took the jump to second order in 21 pseudo-steps without a rejection (06:50).

### Results (run of record `s4_all_final_20261102-0654`, 22 cases, 346 gate items, 52 FAIL)

- **The centreline flame agrees with the reference.** T peak 2140.2 K at 58.9 D (M0) and 2161.9 K at 60.3 D (M0×2), two-level
  E_ours 24 K (1.1 %), against 2143.4 K at 59.7 D (simplified_unconverged, stalled at ≈ 2×10⁻³) and 2163.7 K at 62.4 D (refine2,
  converged, original geometry). L_f 60.76 / 60.81 D against 60.71 D. Every velocity line passes G4.7.
- **Where it does not:** the centreline T decays more slowly beyond 70 D than the stalled state (60–75 K hotter at 80–120 D;
  M0 and M0×2 agree there to ≈ 6 K). *Corrected at Stage 5:* I first wrote "against both references"; against the converged
  original-geometry states ours lies within −89 … +15 K there, and the discrepancy common to all three is the rise, 25–50 D. At 20 D our flame is wider on the lean
  side (3.1× the budget in T against the stalled reference, 1.06× against refine2), where M0's radial cells grow
  geometrically (ratio 1.37 from r/D 0.7; the grading deferred at the Stage-3 gate).
- **F4-5 grows with refinement:** T_max 2840 → 2882 K, so it is not mesh-converged. Its mechanism (laminar differential
  diffusion in the lip recirculation) is set by the ablations; its value is not settled by M0 and M0×2.
- **Exact identities hold:** balances ≤ 4×10⁻¹⁶; Q_f identity to round-off; B5's path lands on the same state (6.5×10⁻¹¹).

### What needs Researcher B

1. **F4-5** (B4, G4.6): accept as diagnosed for Tuesday, or decide the lip's wall-function form (O-27 chose the blended form;
   the log form makes the recirculation weakly turbulent and removes most of the hot spot), or open S5 and O-9 first. The
   centreline T peak moves by ≤ 3 K with either change.
2. **G4.7's T failures** against the stalled reference: accept as reported (the far-field decay and the 20 D lean side), or
   make the far-field radial grading the first task before the paper.
3. **The path-device adjustments made for M0×2** (F3-5's merit rule, F2-6 at the rejected iterate) and the reuse exemption of
   `src/ptc.jl`: approve or revert.
4. **F4-1** (Reichardt's 0.33) and **B6** (our march does not start from the reference's rest state).

## Stage 5 (2 November 2026, from 12:52 EST): validation and the paper's tables, shortened

### The answers at the Stage-4 gate

Researcher B approved the operator's four recommendations:
- F4-5 accepted as diagnosed for Tuesday, with T_max reported only as a localized, unconverged feature.
- G4.7 accepted as reported.
- The overnight path changes approved and recorded as findings for v1.1 (F4-6 … F4-9).
- Stage 5 shortened to validation and the tables from the caches, with no new solve.

### What was done

No solve was needed. Every model value comes from the exports of the Stage-4 run of record, made on [workstation] from the cached
states. The new scripts (`plots/stage5_tables.py`, `stage5_plots.py`, `stage5_review.py`) interpolate them at the data's
positions (§19.3). The data's uncertainties were taken from SANDchnDoc11 Table 3 (p. 4), opened for this stage, into
`data/validation/flameA_uncertainty.csv`. Table 3 states nothing for Y_O2, Z or the LDV means, so those comparisons carry no
band, and the table says so.

The agreement table re-evaluates G4.7 term by term. It reproduced the Julia run's numbers to 2×10⁻¹⁵ before any of it was used.

### A correction found on the way

The term-by-term table showed that my Stage-4 report misplaced the centreline discrepancy:
- **The far field (beyond 70 D):** ours is hotter than the *stalled* state only. The converged original-geometry states are
  hotter than ours there, by up to 89 K. The reference states themselves differ by up to 140 K at 70–90 D.
- **The rise (25–50 D):** this is what is common to all three. Ours heats the axis 40–70 K earlier than every reference state.
Researcher B's acceptance at the Stage-4 gate rested on the wrong placement; the agreement table now states the rise.

### What the validation shows

- **The flame is about 40 % too long, in our model and in the reference alike.** The measured centreline T peaks at 1919 K at
  40 D, and the measured centreline Z falls to 0.295 at 42.8 D. Ours: 2162 K at 60.3 D, with Z = 0.295 at 58.5 D. The reference:
  2143–2164 K at 59.7–62.4 D, with Z = 0.295 at 58.7–61.1 D.
- **We are at least as close as the reference.** Ours is at least as close to the data as every reference state on 34 of 56
  profile comparisons, and further than all three on 8.
- **Velocity agrees within 4–8 %** of the data's range at 10–60 D. At the exit ours peaks 12 m s⁻¹ low (U_c/U_b 1.22 against
  1.31), the constant viscosity's higher Reynolds number (hypothesis 4).
- **F_BETA = :off moves the flame almost onto the data** (Z = 0.295 at 40.5 D, T peak at 40.9 D, on M0). It is reported as a
  test of hypothesis (2), not a finding: one switch on one mesh, the peak still 204 K too hot, and f_β is the reference's own
  model.

## Stage 5b (2 November 2026, from 18:28 EST): two input variants beside the model of record

### Why these runs, and what was fixed before them

Guide v1.0 recorded, on 31 October 2026, the differences between the reference's setup and flame A in its register §25.4
(tag `guide-v1.0`, commit 7be88c4, 17:30 EDT, before the build's first model run): R1, the coflow Y_O2 = 0.21 by mass against
air's 0.233; R3, the constant μ = 10⁻⁵ Pa s (Re 29,363) against the experiment's ν = 2.083×10⁻⁵ m² s⁻¹ (Re 16,710). Stage 5b runs
the model with those two inputs set to the experiment's values: case A, "the experiment's inputs". A1 and A2 split A into its two
changes. B adds one sensitivity of turbulent scalar transport: Sc_T = Pr_T = 0.7 together, a common free-shear-flow value chosen
before the run and not fitted. The cases were fixed before any result. The model of record (Stage 4) is unchanged; these are a
separate column.

### What had to be built

Three things, all behind switches:
- `SCT_MODEL = PRT_MODEL = :sensitivity` read two new rows, `ScT_sens` and `PrT_sens` = 0.7, whose sources (S35, S36) are not
  yet opened.
- `MU_MODEL = :fuel_value` now reads its own fully developed pipe profile, computed by the Stage-1 solver at the fuel
  viscosity. Before, the 2D problem imposed the Re-29,400 profile at the pipe inlet whatever μ was. The new profile barely
  differs: U_c/U_b 1.23 against 1.22, while the data's exit traverse gives 1.31.
- The reuse check could no longer use "src and data unchanged" as its test, since this stage changes both (F5b-1). It now asks
  the question directly: a cached state is reused if it solves the current equations, every row group within 10⁻¹⁰.
A bit-for-bit regression shows the defaults untouched: the Stage-4 code and the Stage-5b code give identical residuals and
Jacobians at the cached M0 and M0×2 states.

### The runs

All four M0 cases converged within 15–31 min each, from the Stage-4 M0 state, between 18:50 and 20:08:
- A, A2 and B marched smoothly.
- A1 crawled (F5b-3). Changing only the coflow makes a tiny initial merit that rises as the oxygen front sweeps downstream,
  and F4-7 then withholds CFL growth. The stagnation rule and the steady solve (device 5) finished it.
- B converged but fails G4.2 on oxygen traces at Y ≈ 10⁻⁸⁶ in the fuel core (F5b-2), a measure artefact with no effect above
  trace level.
The network connection dropped for 11 minutes at 19:01; the runs survived.

On M0×2, A converged from the Stage-4 M0×2 state in 16 pseudo-steps (6,218 s). B's first attempt shared a process with an
unplanned re-solve of M0×2/default (F5b-5), which reproduced the model of record to the printed digits. That re-solve is the
record's path-independence check on M0×2. B was then OOM-killed at the 50 GB ceiling: the dead factorizations of 21 steps were
still in memory. Relaunched alone with a 75 GB ceiling, B on M0×2 converged at 02:07 in 23 pseudo-steps (7,420 s; the unit held 25–44 GB under its 75 GB ceiling). It crawled through one sweep at CFL ≈ 6,600, the pattern of F5b-3, before the CFL grew again.

### What the cases show (Z = 0.295 is flame A's Z_st; every column crossed at it)

- **A, the experiment's inputs,** barely moves the flame. Where Z = 0.295 on the axis: 58.5 D on M0 (the record 58.4 D) and
  59.4 D on M0×2 (the record 58.5 D). The T peak rises by 110 K (2256 K on M0, 2276 K on M0×2, against 2144 and 2162 K) and moves
  1–2 D upstream. The rise is the air coflow's: T_ad(Z_st) is 2365 K against 2242 K. The flame length at A's own Z_st (0.296)
  is 58.4 D on M0 against the record's 60.8 D at its own Z_st (0.275). The difference comes from Z_st, not from the mixing field.
- **A1** (air coflow alone) lengthens the Z = 0.295 crossing by 0.7 D and heats the peak by 112 K. **A2** (fuel viscosity alone)
  shortens it by 0.55 D and leaves the peak unchanged (2143 K). It also brings the exit velocity profile closer to the data
  (RMS/range at 0 D: 0.100 against 0.122 on M0), though the computed U_c/U_b stays 1.23 against the data's 1.31.
- **B** (A plus Sc_T = Pr_T = 0.7) shortens the flame by 10 %: Z = 0.295 at 52.7 D on M0, against A's 58.5 D. The T peak moves
  to 51.8 D at 2254 K. On M0×2: Z = 0.295 at 53.5 D (A 59.4 D), the T peak 2271 K at 53.0 D. The crossing moves by about
  0.85 D from M0 to M0×2 in A and B, against 0.14 D for the record, so the variants carry a wider mesh band.
- **Velocity** stays within 3–9 % of the data's range at 10–60 D in every case. **The lip hot spot (F4-5)** grows with the coflow's
  O₂: 3140–3150 K in A, A1 and B, against 2840 K for the record. It is not mesh-converged, as before.
- Every case is reported as run: no case is ranked by agreement with the data or promoted.

### What remains

The measured centreline Z falls to 0.295 at 42.8 D. The model of record does so at 58.4 D (M0), 37 % downstream, while the
velocity already agrees within 4–8 % at 10–60 D. Of that 15.5 D gap (M0), A closes none: its crossing is 0.15 D further downstream. A1 adds 0.7 D, A2 closes 0.55 D (4 %), and B closes 5.7 D (36 %), leaving 9.9 D: B's crossing is still 23 % downstream of flame A. On M0×2 the gap is 15.7 D; A lengthens it by 0.9 D, and B closes 5.0 D (32 %), leaving 10.7 D (25 % downstream). F_BETA = :off, the Stage-4 test of hypothesis (2), puts it at 40.5 D. A shortened flame is not the same as a correct one: B's peak is still 335 K above the data. The rest of the gap is in physics the model does not have: the
presumed-PDF turbulence–chemistry interaction (the EDM burns at the mean), dissociation (complete oxidation keeps the flame
hotter and lighter), and radiation.

## After the build: the linear solver (9–11 November 2026, the operator)

Researcher B asked for a faster solve. The time went into the linear algebra: on M0×2 one UMFPACK factorisation took 92 of the
≈ 171 s of a Newton iteration, and UMFPACK factors essentially serially. The benchmark (`scripts/diag/solver_bench.jl`, on
Jacobians rebuilt from the cached pseudo-steps of the second-order jump; logs in `build_history/solver_bench/`) answered O-24:

- MKL Pardiso factorises 10–15× faster, but with its default weighted matching the factors were useless (linear residual
  10¹³ and worse), and with matching off it perturbed one pivot per cell: the continuity rows, whose diagonal is zero. On M0
  GMRES repaired that in 8 iterations, on M0×2 not within 100.
- An a priori row swap (each continuity row with the momentum row of its cell's own face velocity) put the pressure-gradient
  and mass-flux entries on the diagonal: no perturbed pivot, 10⁻¹⁴ accuracy, 8–10 s per M0×2 factorisation.
- Reusing a factorisation across pseudo-steps as a GMRES preconditioner did not pay (one CFL doubling: 50 iterations).

The backend went into `src/linsolve.jl` behind the same two functions, chosen per run, with UMFPACK as its fallback (guide
§11.2; tests 1312/1312). The second-order jump then ran 1.7× faster on M0 and 3.0× on M0×2 (1,735 s against 5,142 s), on the
record's path to the record's state within 10⁻¹¹. What now costs the time: the colored AD Jacobian (≈ 40 s on M0×2) and the
residual evaluations (≈ 4 s each). Narrower AD chunks, to put all 20 threads to work, made the Jacobian slower (45–49 s against
40–41 s; every chunk is a full sweep of the mesh, so more concurrent sweeps add work and contend for memory bandwidth); the
width stays 12. The next lever is the cost of one residual sweep itself (≈ 78 µs per cell on M0×2), which needs profiling.

## After the build: type stability (19 November 2026, the operator)

Researcher B asked how our solve time compares with COMSOL's and to close the gap. The profile answered the open lever above: one
residual call on M0×2 allocated 2.7 GB and the AD Jacobian 74 GB, 26 of its 36 s garbage collection. The residual was not
slow arithmetic but dynamic code: the problem struct held the parameters, the switches and the EDM constants under abstract
types, so every access to them, and everything computed from them, was dispatched at run time (JET: 163 sites). Three rounds
removed the causes (guide §11.2: the struct's type parameters, `Params`' property access, a `Vector{Any}`, a boxed local
function, an `Any` array in `h_species` that made every energy term dynamic, vararg closures in the van Albada reconstruction,
and a function barrier in the Jacobian), each round checked bit for bit against the old code's residual and Jacobian at cached
states and by the test suite. On M0×2 the residual became 11× faster and the Jacobian 8×; the second-order jump took 539 s
instead of 1,735 s (M0: 91 s instead of 366 s), on the record's path to the record's state. A Newton iteration on M0×2 is now
≈ 18 s, and the Pardiso factorisation is its largest part.

The comparison with COMSOL is still not like for like (`TIMELOG.md`): COMSOL's 2,608 s on `refine2` is one run from rest on
the chamfered lip to an error estimate of 10⁻³; ours is the last step of a chain of converged states on the square lip to a
relative residual of 10⁻¹⁰, and our march cannot start from rest (O-35).

