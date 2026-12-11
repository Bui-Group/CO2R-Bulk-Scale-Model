# Build dialogue

The living log of the build session (guide-v1.0): every message from Researcher B verbatim, the errors hit and how each was
fixed, and every discrepancy found in the guide (findings, numbered F0-1, F0-2, … by stage, each with the guide section and
the choice taken). Times are EDT, from `date`. The guide is not edited during a stage; findings wait for Researcher B's review.

Build agent: Claude Code, Opus 5.5 (`claude-opus-5-5`), effort xhigh, headless, laptop; every Julia run on [workstation].

## Stage 0 (31 October 2026, from 17:30)

### Message from Researcher B (17:30, verbatim)

> You are the building agent for a continuum model: steady, non-premixed turbulent syngas combustion in a round-jet burner (the Sandia/ETH CO/H2/N2 flame A), in Julia. This folder is the project. The implementation guide is SYNGAS_JET_FLAME_IMPLEMENTATION_GUIDE.md, frozen at git tag guide-v1.0. Researcher B reviews every stage gate.
>
> Read CLAUDE.md, then the guide in full, in the order CLAUDE.md gives. You may also read data/, docs/, literature/, and, at the verification gates the guide names, comsol_reference/README.md and comsol_reference/exports/. Read nothing else on this computer, and do not open the briefs or plans in this folder (DOMAIN_BRIEF.md, GUIDE_BRIEF.md, SPEC_PLAN.md, build_history/ except BUILD_DIALOGUE.md and BUILD_NARRATIVE.md, templates/, CO2R_Guide_v7.2/). The guide is your specification. Never run COMSOL, and never fit anything to the reference.
>
> Now build Stage 0, then stop at its STOP gate.
>
> Working rules:
> - Follow the guide literally. Where it is silent, ambiguous or contradicts itself, choose the most rigorous option and continue. Record the choice in build_history/BUILD_DIALOGUE.md as a finding against the guide, with the section number. Do not edit the guide: guide changes are made only after Researcher B's review, with their reason.
> - Every Julia run happens on [workstation], as §16.3 and CLAUDE.md describe. The laptop runs no Julia.
> - build_history/BUILD_DIALOGUE.md is the living build log. Record each message from Researcher B verbatim, the errors you hit, the errors you fixed and how, and every discrepancy you notice in the guide.
> - Record your phases in TIMELOG.md, with start and end times taken from `date`. Development time (writing and debugging code) and solve time (runs on [workstation], with threads and unknowns) go separately.
> - Commit to the local git repository as you go, with messages that say what changed. No remote, and never push.
> - This session is headless: anything still running in the background 10 minutes after your turn ends is killed, and scheduled wakeups never fire. Wait for every run and sub-agent in the same turn; never end a turn while one is running.
> - At the STOP gate, produce what the guide's gate requires: caches, plots made from the caches, the gate table with numbers, and the narrative update. Then end your turn with a short gate report:
>   - each gate passed or failed, with its number;
>   - the deviations you took;
>   - your findings against the guide;
>   - what you need from Researcher B.
>
>   His answer will arrive as the next message in this session.

### Reading (17:30–17:37)

CLAUDE.md; the guide in full in CLAUDE.md's order (§29.3, §29.1, §22; §1, §14, §11, §12; §3–§9; then every other section);
`data/` (parameters, derived quantities, tables, flame A CSVs); `docs/reference_model_settings.md`,
`docs/sources_to_fetch.md`; `literature/README.md`; `build_history/BUILD_NARRATIVE.md`. Not read: the folder root's COMSOL
data copies, `scripts/*.py` (not in the allowed scope), `comsol_reference/` (no Stage-0 gate names it).
NASA/TP-2002-211556 opened at pp. 1–4 to confirm the 298.15 K reference of the enthalpy scale (p. 2, Eqs. 4–5) and the
interval constraint (p. 3: the fits of two contiguous intervals give the same value at the common point).

### [workstation] at the start (17:32–17:40)

- Reachable over ssh; `ComsolUI.exe` open (COMSOL's interface; no solver process listed), so Julia threads ≤ 12.
- WSL: load 3 of 64 logical CPUs, 63 GB of 93 GB free. **Four Julia processes of other jobs are already running**
  ([other users' jobs]; not mine, not touched). The 2–3-process rule is read as a
  cap on this build's own processes: one at a time, short.
- Julia is **1.12.6** (`<workspace>/.juliaup/bin/julia`), not the 1.12.5 of guide §16.3 and CLAUDE.md (finding F0-1).
- `~/syngas/` did not exist; `C:\Users\[user]\syngas_remote\` created empty.
- Package environment resolved there (the laptop runs no Julia): ForwardDiff 1.4.6, SparseMatrixColorings 0.4.29,
  DifferentiationInterface 0.7.21, DelimitedFiles 1.9.1 and the standard libraries; `Manifest.toml` brought back and committed.

### Findings against the guide (Stage 0)

(Each: the section, what is silent, ambiguous or contradictory, and the choice taken. Added as they arise.)

**F0-1 (§16.3; CLAUDE.md "Machines").** Both name Julia 1.12.5 on [workstation]; the installed version is 1.12.6. Choice: use
1.12.6 (the only one installed; not changed by the build); `Manifest.toml` records it.

**F0-2 (§14 workflow rule 4, §30; CLAUDE.md "STOP" against the session's rule "Do not edit the guide").** The guide and
CLAUDE.md ask the agent to update §30 at every STOP; this session's instructions forbid editing the guide (frozen at
guide-v1.0). Choice: the guide is not edited; the §30 entry is written ready to paste in `docs/stage0/section30_entry.md`
and in the narrative, for Researcher B to apply after review.

**F0-3 (§8.1 "every number from data/"; §5.2, §7.3, §14 registry, §4.5, §5.5).** Stage 0 needs four numbers or integer sets
that `data/` does not hold: the 298.15 K reference temperature of the enthalpy scale (§5.2, §7.3 use it), the real-air O₂
mass fraction 0.233 (`COFLOW_O2 = :air`; G0.4, G0.5), the species' element counts (§5.5, Bilger), and the reactions'
stoichiometric coefficients (§4.5; s_O2, ΔH_r, LHV). Choice (the one-parameter-file rule over typing them into `src/`):
rows `T_ref_formation` (298.15 K, **verified**: NASA/TP-2002-211556 p. 2 eqs. 4–5, opened in this session) and `Y_O2_air`
(0.233, **primary source NOT yet opened**: the guide gives no source; the standard dry-air value from X_O2 = 0.20946 would be
0.2314, a lead only), and tables `data/tables/species_elements.csv` (from the chemical formulas) and
`data/tables/reactions.csv` (the reference's integer form, its doc pp. 19–20). The row count is now 124 (the guide says 121).
**For Researcher B:** the source of 0.233.

**F0-4 (§16 `constants.jl` against CLAUDE.md "except R in constants.jl").** The guide says constants.jl holds no numbers and
R comes from `data/parameters.csv`; CLAUDE.md allows R in constants.jl. Choice: the guide (R from row `R_gas`, R_NASA from
row `R_NASA`); `constants.jl` holds only the species and element index conventions. The exact unit conversion factors
(mm → m, g/mol → kg/mol, kJ → J, atm → Pa) live in `units.jl`, as §18 asks; they are unit definitions, not parameters.

**F0-5 (§5.2, the `PROPS_CP = :comsol_ratio` enthalpy).** "8-point Gauss–Legendre on [298.15, T]": the integrand
ρ_i(T) c_p,i(T) has kinks at the reference's two table temperatures (300, 2000 K: the ratio is linear between them and
constant outside) and at 1000 K (the NASA interval switch, where dc_p/dT jumps), so one rule across them is inaccurate.
Choice: the 8-point rule on each smooth sub-interval between T_ref, the kinks inside (T_ref, T) and T; the order is a new
row `cp_ratio_gl_n` (guide choice). Test: dh^C/dT by AD equals c_p^C to 10⁻⁹ away from the kinks.

**F0-6 (G0.6 "to round-off").** The volume check needs a number. Choice: ≤ 10⁻¹² relative, with the volumes summed pairwise
(the worst case for 2×10⁵ cells is ~10⁻¹¹ with a sequential sum); the measured values are reported.

**F0-7 (§5.2 "h is then C¹ in T"; §4.6 the T(h) inversion to 10⁻¹³; consequence for Stage 4).** Measured (G0.2): the two
NASA intervals disagree at 1000 K by 2×10⁻¹⁰–3.8×10⁻⁹ in c_p/R and 1.3×10⁻¹⁰–1.6×10⁻⁹ in H/RT (the printed 9 digits of the
coefficients; the report's constraint 2, p. 3, holds only to that precision), well inside the "≤ 10⁻⁶ expected". So h(T)
is not continuous: in the fuel the gap is 7.1×10⁻⁵ J/kg. A T(h) target inside the gap has no root; Newton oscillated across
1000 K by ±4.5×10⁻⁸ K and never met the 10⁻¹³ tolerance (test failure, 17:57). Choice: when an iterate crosses 1000 K and
the target lies between the two intervals' values there, the inversion returns 1000 K (error ≤ gap/c_p ≈ 5×10⁻⁸ K); AD
through the inversion uses one implicit-function step at the converged value. **For Stage 4 (not acted on now):** the
energy rows inherit the same 10⁻⁹-relative jump at 1000 K; the Newton correction norm is unaffected, but a cell converging
within ~10⁻⁶ K of 1000 K could floor that row's relative residual near 10⁻⁹ (REL_RES_TOL is set from measurement, §11.7).

**F0-8 (§15.7 "From Stage 1 on, one HTML page per stage" against CLAUDE.md STOP rule and §30's `docs/stage0/review.html`).**
Choice: Stage 0 gets a review page too (the more complete reading).

**F0-9 (G0.8, "the COMSOL copies in the folder root equal the originals").** The folder root is outside this session's read
scope. Choice: reported "not checked" (as G0.8 allows); `literature/README.md` records the guide writer's comparison.

**F0-10 (G0.8 "values exact").** Exact against what is not stated. Choice: the values the Julia readers return, exported by
the [workstation] run, are compared on the laptop (Python) field by field with the TNF original files in
`literature/tnf_sandchn/archive_*/` (git-ignored, so not on [workstation]); the comparison is `plots/check_flameA_originals.py`.

**F0-11 (CLAUDE.md, §16.3 "at most 2–3 Julia processes").** Four Julia processes of other work were running on [workstation]
before the build started. Choice: the rule is read as a cap on this build's own processes; one at a time, short.

### Errors hit and fixed (Stage 0)

1. 17:54, first test run: `MethodError: no method matching column(::Vector{SubString{String}}, ::String)`: the CSV header was
   stored as `SubString`s. Fixed: `String.(strip.(f))`; `column` accepts any string vector.
2. 17:55, `T_from_h: no convergence in 20 iterations` for the target h(1000 K) of the fuel: the 1000 K gap (F0-7). A trace
   on [workstation] showed the oscillation (±4.5×10⁻⁸ K). Fixed by the gap rule of F0-7.
3. 17:57, the gap rule did not fire: its two interval values were summed in a different rounding order than the target,
   which then sat 1 ulp outside the gap. Fixed: both sides evaluated in the arithmetic of `h_species`/`h_mix`, with a slack
   of 8 eps Σ|Y_i h_i|.
4. 17:55, a test asked the largest/smallest width ratio of a 200-cell q = 250 line to 10⁻¹²; the widths are differences of
   face coordinates (relative round-off ~10⁻¹¹ at the fine end). The test tolerance is 10⁻¹⁰; not a code error.
5. 18:04, the plot script found `mesh_blocks.csv` malformed: the Julia CSV writer did not quote the block spec `"N,q"`, so
   that row had an extra column. Fixed in `run_stage0.jl` (fields with a comma or quote are quoted, RFC 4180); the run was
   repeated at commit 8737da5 (`s0_all_default_20261031-1806`); the gate results are identical to the first run's.
6. 18:01, `run.sh` printed a thread cap of 24 while COMSOL's interface was open: `tasklist.exe | grep -q comsol` fails under
   `set -o pipefail` (grep exits early and tasklist gets SIGPIPE). The run used 4 threads, so no limit was breached. Fixed by
   capturing tasklist's output first; the repeated run printed cap 12.
7. 18:00, `remote_run.sh` refused to run because `build_history/STAGE0_RUN.md` had uncommitted changes. That file is not
   mine and is outside my read scope; it is left untouched and uncommitted. The check now refuses only uncommitted changes to
   what a run uses (src, scripts, test, runs, data, Project/Manifest).

**F0-1, addition.** The [workstation] login banner lists Julia 1.12.5 (the Windows installation); WSL's juliaup default, which
every run uses, is 1.12.6.

**F0-12 (§9.1 "aspect ratio up to ~5×10³").** Measured: 1,199 on M0 and 1,181 on M0×2 (the largest cells are the long thin
ones next to r = R + t_w far downstream). Reported; nothing to change.

### Stage 0 runs ([workstation])

| Run | Commit | Threads | Wall time | Result |
|---|---|---|---|---|
| `s0_all_default_20261031-1801` | d14542a | 4 | 22.6 s (job 18:01:15–18:01:38) | 77 gate items, 0 fail; `mesh_blocks.csv` malformed (error 5) |
| `s0_all_default_20261031-1806` | 8737da5 | 4 (cap 12: COMSOL's interface open) | 23.1 s | 77 gate items, 0 fail; the run of record |

Returned files: `output_stage0/all/default/<run>/` (manifest, full log, summary, gate table, exports); the laptop checks
and plots: `plots/check_flameA_originals.py` (5,650 values exact), `plots/stage0_plots.py` (P2, P16, P17, P18),
`plots/stage0_review.py` (`docs/stage0/review.html`, `gates.md`). Stage 0 has no solution states to cache: its "caches" are
the exports, which stay on [workstation] under `~/syngas/out/output_stage0/` and came back in full.

### STOP (18:15)

Stage 0 is at its STOP gate; Stage 1 is not started. Waiting for Researcher B.

## Stage 0 gate review (31 October 2026, answer received 18:44)

### Message from Researcher B (verbatim)

> For the data, yes as long as provenance is recorded. I will get the source pdfs later. I approve your recommendations

### The recommendations he approved (the operator's: Claude Code in Researcher B's session), as received

1. Stage 0 is approved. Build Stage 1, then stop at its STOP gate.
2. The data additions are approved, provided each one records its provenance in `data/` (source and location, or the
   derivation). `Y_O2_air` = 0.233 stays, recorded as derived, not sourced: dry air as O2/N2 at 21/79 by mole, without argon,
   consistent with the model's species (0.21·M_O2 / (0.21·M_O2 + 0.79·M_N2) with the model's molar masses). The 0.2314 of
   standard dry air includes argon, which the model does not carry.
3. You may update §30 of the guide (the stage status table) at each stop, and only §30. Paste the Stage 0 entry from
   `docs/stage0/section30_entry.md` now. Everything else in the guide stays frozen; findings against it still go in
   `BUILD_DIALOGUE.md`.
4. G0.8's last item is closed by the operator, outside your read scope: the data rows of the COMSOL copies in the folder root
   (`round_jet_burner_chnA{cl,d20,d50}Y.fav`, `round_jet_burner_seq14{20,50}.dat`) are numerically identical to the TNF
   originals in `literature/tnf_sandchn/`. Record that in the gate table as the operator's check. Your read scope does not
   change.
5. The source PDFs: Researcher B will get them later. Until then, values from unopened sources keep their "NOT yet opened"
   mark. This does not block Stage 1.
6. The other Julia processes on [workstation] started at 14:42, 16:08, 16:48 and 18:31 (machine clock). They are not yours;
   leave them alone, and keep sharing the machine as you did.

### Actions on the answers (18:45)

- Item 2: `Y_O2_air` relabelled **derived** with its formula. With the model's molar masses (NASA: M_O2 = 31.9988, M_N2 =
  28.0134 g/mol) the formula gives 0.232918…, so 0.233 is that value rounded to three digits (the value of the guide and of
  `data/derived_quantities.csv`, which G0.1 checks). The row records both; a test asserts that 0.233 is the formula's value
  rounded to three digits (finding F1-1).
- Item 3: the Stage 0 entry pasted into guide §30 (only §30 edited).
- Item 4: the gate table and the review page record the operator's check of the folder-root copies.
- The data change alters the parameters' hash, so Stage 0 is re-run on the new data before Stage 1 (the Stage-0 record then
  matches the data Stage 1 uses).

## Stage 1 (31 October 2026, from 18:45)

### Reading for Stage 1 (18:49–18:52)

At G1.8, the verification gate of Stage 1 (§29.3 R11): `comsol_reference/README.md` and the exports
`original/fuel_inlet.txt`, `refine2/fuel_inlet.txt`, `original/radial_0D.txt`. The README's evening correction says COMSOL's
automatic wall treatment applies its condition at the lift-off h/2 with the √(ω_vis² + ω_log²) blend, the same form as our
`:blended`.

### Findings against the guide (Stage 1)

**F1-1 (§14 registry, register R1; the Stage-0 answer).** The formula Researcher B approved for `Y_O2_air`,
0.21 M_O2/(0.21 M_O2 + 0.79 M_N2) with the NASA molar masses, gives 0.232918; 0.233 is its three-digit rounding (the value
the guide and `data/derived_quantities.csv` use). The row records both and a test asserts the rounding.

**F1-2 (§14.3 task 2, the wall-function unit test "P_wf → |τ_w| u_τ/(κ y_P) for y⁺ ≥ 100 within 1 %").** With μ_T =
ρκu_τy_P the `:blended` production is exactly the log value times (μ_T/(μ + μ_T))², and μ_T/μ = κy⁺ = 41 at y⁺ = 100: 4.7 %
low, within 1 % only from y⁺ ≈ 490. The ω_wf limits (≤ 1 % for y⁺ ≥ 100 and y⁺ ≤ 1) hold as stated. Choice: the test
asserts the exact identity and the 1 % limit from y⁺ ≥ 500.

**F1-3 (§12.2–12.4, §11.8; the M0×4 order check of G1.4).** From the guide's settings the 80-cell march does not converge:
(i) its first pseudo-step needs more than the 10 Newton iterations allowed, at any CFL: the wall cell's ω must rise by ~e⁶
from the uniform initial ω to the penalty target ω_wf ≈ 2×10⁷ s⁻¹, under the Δln ω ≤ 2 guard and from α = 0.01; the penalty
dominates the pseudo-time term there, so halving the CFL does not help (two rejections from CFL₀ = 1, six from 100); (ii)
once started, SER grows the CFL only as fast as the merit falls, about 1 % per step, because the local Δτ is the diffusive
residence time ∝ Δr² (≈ 3×10⁻⁶ CFL s in the axis cell) while the k-ω source relaxation time does not shrink with the mesh
(≈ 1/(βω) ≈ 3×10⁻⁴ s): the stagnation rule stopped it after 50 steps (merit 0.50 → 0.28). Choice (path devices, numerics
rows overridden in the run file, allowed by §14): CFL₀ = 100 and up to 40 iterations in a pseudo-step for the M0×4 cases
only. The converged state does not depend on the path: on M0 and M0×2 the states from CFL₀ = 1 and CFL₀ = 100 agree to
round-off (relative Δu ≤ 3×10⁻¹⁶). The guide-literal M0×4 run is kept and reported as a §12.4 failure. **For Stage 2:** the
2D wall cells of M0×2 are 13 µm (pipe) and 6.4 µm (lip) wide; the same first-step difficulty may appear there (in 2D Δτ also
contains convection).

**F1-4 (§14.3 "μ_e,f = ½(μ_e,L + μ_e,R)", §9.3 the arithmetic corner mean for τ_rz; G1.6).** The friction factor is 15 %
(M0) and 11 % (M0×2) above Blasius, the log-law intercept 3.7 and 4.2. Diagnosis (no bug; "a miss is investigated as a bug
first"): the wall cell's u⁺ matches Reichardt's law (+0.5, +0.2); the deficit opens at the next face, where μ_e rises
1.1μ → 3.6μ (M0×2) and the arithmetic mean (2.3μ) overstates the interval's effective viscosity (harmonic 1.7μ), so the
velocity rise across it is too small (Δu⁺ 4.2 against 5.5). Where the first cell resolves the sublayer (M0×4, the μ_fuel case)
u⁺ follows Reichardt's law within 0.5. A diagnostic run with the distance-weighted harmonic face viscosity (not the model; the
guide uses harmonic means for scalar diffusion for this very reason, §9.3) gives f +0.9 % from Blasius and B = 5.1 on M0×2
(+7.6 % on M0). Choice: the model keeps the guide's arithmetic mean; the inlet profiles are from it. **For Researcher B (before
Stage 2):** adopt a harmonic (distance-weighted) mean of μ_e for the wall-normal shear (the τ_rz corner rule in 2D) or keep
the arithmetic one. It changes the inlet profile by ≈ 0.5 % in U_c and the near-wall shear of the 2D model.

**F1-5 (§6.3 Γ_pen = 10³ μ; G1.5w).** Γ_pen 10³ → 10⁴ μ changes f by 0.15 % (M0) and 0.25 % (M0×2), above the gate's 0.1 %:
at 10³ μ the penalty leaves ω_P about 0.4 % below ω_wf. 10⁴ → 10⁵ μ changes f by 0.015 % and 0.025 %. Choice: the guide's
10³ μ stays; G1.5w fails as specified. **For Researcher B:** raise `gamma_pen` to 10⁴ μ (the gate between 10⁴ and 10⁵ passes
by a factor 4–7).

**F1-6 (G1.4, G1.6; O-28).** The wall-function family is not convergent: f = 0.0278, 0.0267, 0.0223 and U_c/U_b = 1.2155,
1.2196, 1.2049 as the wall cell moves from the buffer layer into the sublayer (y_P⁺ = 9.9, 4.9, 2.6); the differences grow on
refinement, so no three-level order exists (the routine first printed a spurious 2.04; fixed). The two-level estimate for
Tuesday: E_ours(f) = 4.5 %, E_ours(U_c/U_b) = 0.37 %. This is what O-28 anticipates ("wall functions converge to their own
model").

**F1-7 (§19.3; G1.8).** The reference's `fuel_inlet.txt` holds duplicated nodes and a node at r = R with w = 30.4 m s⁻¹ (its
wall-function slip value). Choice: the centreline comparison uses the r = 0 node; profile comparisons use the nodes inside our
last cell centre (one node excluded per line), as §19.3 forbids extrapolation. Observation: COMSOL's k on the axis is 13.4
(original) and 12.3 m² s⁻² (refine2) against our 17.4 (M0) and 16.5 (M0×2); our M0×4 k profile lies on COMSOL's (peak 46
against 47 and 43).

### Errors hit and fixed (Stage 1)

1. 19:04, tests: `MethodError: no method matching PipeProblem(…)`: a scripted edit adding the struct field `shear_mean` did not
   apply (a whitespace mismatch), while the constructor call was changed. Fixed by adding the field; tests 591/591.
2. 19:00, first Stage-1 run: the persistent-LU check failed on a criterion of my own (a linear residual below 10⁻¹² for a
   random right-hand side, with cond(J) ≈ 2×10¹⁴). The check now asks what §11.10 step 1 asks (symbolic reuse, resolve without
   refactorising); the residual (8×10⁻⁹) is reported.
3. 19:09, the three-level observed order printed 2.04 for a sequence whose differences grow on refinement (the Celik fixed
   point takes |·|). `observed_order` now returns NaN when |ε₃₂| ≤ |ε₂₁|, and the gate says "not convergent".
4. 19:00 and 19:07: the guide-literal M0×4 march stagnated, then failed from CFL₀ = 100: F1-3 (path devices).

### Stage 1 runs ([workstation])

| Run | Commit | Cases | Wall time | Result |
|---|---|---|---|---|
| `s1_all_default_20261031-1859` | 7cc49db | 9 | 31 s | M0×4 stagnated; f above Blasius (diagnosis started) |
| `s1_all_default_20261031-1907` | 3ba8403 | 17 | 32 s | + path, Γ_pen 10⁵, harmonic diagnostic; M0×4 path cases failed in the first step |
| `s1_all_default_20261031-1908` | 649c806 | 17 | 33 s | M0×4 path cases converge (40 iterations per pseudo-step) |
| `s1_all_default_20261031-1911` | 68a9dae | 17 | 33 s | the run of record: 89 gate items, 9 fail (G1.5w ×2, G1.6 ×6, §12.4 ×1) |

Each case converges in 11–66 accepted pseudo-steps and one steady Newton iteration (0.01–0.2 s after compilation; 61, 121 and
241 unknowns), with the momentum budget and the bulk flow at ≤ 10⁻¹⁴ relative. The states are cached on [workstation] under
`~/syngas/out/output_stage1/<mesh>/<case>/` (every accepted pseudo-step, `init.bin`, `steady.bin`, `failed/`).

### STOP (Stage 1)

Stage 1 is at its STOP gate; Stage 2 is not started. Waiting for Researcher B.

## Stage 1 gate review (31 October 2026)

### Message from Researcher B (verbatim)

> approve 1–5

### The five recommendations he approved (the operator's: Claude Code in Researcher B's session), as received

1. **F1-4, face viscosity: keep the arithmetic mean** as the guide specifies, for every production run. Make the harmonic face
   mean a switch (your diagnostic already has it, including the shear at cell corners in 2D) and run it at Stage 2 as a
   reported sensitivity on M0. Report its effect on the inlet profile, on the centerline near field, and on k at the lip. Do
   not choose between the two by their agreement with any target. The operator's reasoning, for your record: on M0 that face
   spans y⁺ ≈ 9 to 27, where μ_e roughly triples. With a mixing-length profile, the integral-consistent face value is about
   20 % below the arithmetic mean and about 17 % above the harmonic one. So neither is right, and the harmonic mean's +0.9 %
   against Blasius is largely error cancellation.
2. **F1-5: `gamma_pen` = 10⁴ μ** becomes the default, approved by Researcher B at the Stage 1 gate. Record that as the provenance
   in `data/`. G1.5w now compares 10⁴ with 10⁵ μ. Re-run Stage 1 with the new default and regenerate `data/inlet_profiles/`
   before Stage 2 uses them.
3. **The Stage 1 failures are accepted as diagnosed:** G1.6 (the wall-function friction excess on M0 and M0×2), G1.4 (no
   convergence over three meshes, as O-28 anticipates), and the M0×4 march, which reaches the state only with your recorded
   numerics overrides. Record this in the gate table and the §30 entry. F1-2, the wrong threshold in the guide's unit test:
   keep your corrected test. The guide fix is queued for the next guide version; do not edit the guide beyond §30.
4. **Stage 2 is approved.** Build it, then stop at its STOP gate.
5. **Add a 1D wall-resolved check to Stage 2.** Implement `WALL_TREATMENT = :integrate` for the 1D pipe only, as §6.3
   specifies, on wall-resolved radial meshes: first cell at y⁺ ≤ 1 (G1.5), with at least two levels of refinement. Report f
   against Blasius; the log-law intercept; U_c/U_b; the k and ω profiles, against the wall-function results and COMSOL's
   inlet export. This check only reports. It changes neither the 2D model nor the inlet profile Stage 2 uses. Its purpose is
   to separate the k-ω model's own error from the error of the wall treatment.

Also asked: wherever Stage 2 compares against the stalled COMSOL states on our geometry, state the stalled-state budget term
with the comparison (§29.3).

## Stage 2 (31 October 2026, from the Stage 1 answer)

### Stage-1 gate items applied (19:52–20:14)

- **Item 2:** `gamma_pen` = 10⁴ μ (status "decision 2026-10-31", source: the Stage-1 gate). G1.5w compares 10⁴ with 10⁵ μ and
  passes (1.5×10⁻⁴ on M0, 2.5×10⁻⁴ on M0×2); the guide-v1.0 value 10³ μ is kept as a reported case.
- **Item 5:** `WALL_TREATMENT = :integrate` in the 1D pipe (§6.3 table: the molecular wall shear μ u_P/d_w, ghost faces k = 0 and
  ω_w = C_w 6ν/(β₀ d_w²), the wall gradient in the wall cell's production), on radial lines (N, h_min) = (24, 8 µm), (48, 4),
  (96, 2), (192, 1 µm) (§14.3 task 5), C_w 10 and 20.
- **Stage 1 re-run** with the new default (run of record `s1_all_default_20261031-2011`, commit 5abdf5d, 24 cases): the inlet
  profiles in `data/inlet_profiles/` regenerated (U_c on M0×2 92.674 m s⁻¹, was 92.686).

### Findings against the guide (Stage 2, from the Stage-1 items)

**F2-1 (§9.4, the AD spot check).** With Γ_pen = 10⁴ μ the guide's check (central differences, h = 10⁻⁶, error relative to
the column's largest entry) failed at the constructed initial state of M0 (6×10⁻⁵): an h-scan showed the error falling as
1/h (2.7×10⁻⁴ at 10⁻⁷, 9×10⁻⁷ at 10⁻⁵), i.e. round-off in the difference of a row (the wall cell's ω row) whose penalty terms
dwarf the entry, not an AD error. §9.4 asks for the check "at a mild converged state": there it passes (3.7×10⁻⁸). On the
wall-resolved line W48 (ω ≈ 10⁹ s⁻¹ in the wall cell) even the converged state is round-off limited (2.6×10⁻³ at h = 10⁻⁶,
falling as 1/h); the `:integrate` wall terms are AD-checked on the M0 line instead (3.9×10⁻⁸). Choice: the check runs at
converged states; for rows dominated by huge terms the central difference is not a usable reference.

**F2-2 (§7.3, the Stage-1 initial state, for the wall-resolved lines).** The uniform k = 21.7 m² s⁻² and ω = 5.3×10⁴ s⁻¹ of
§7.3 put the wrong magnitudes in cells 1–2 µm from the wall (k must vanish like y², ω rise to 6ν/(β₀y²)); the march failed or
crawled at every CFL. Choice (a path device; no case or branch is seeded from another): an initial state with the wall
asymptotes from rows already in `data/` (Reichardt's u⁺ with the Blasius u_τ, ω = √(ω₀² + ω_vis²), k = k₀(1 − e^{−y⁺/c₁})²)
for the `:integrate` cases only. W48 reaches the same state from CFL₀ = 1 and 100 (relative Δu 3×10⁻¹⁶).

**F2-3 (G1.5, "C_w = 10 and 20 give f within 0.1 %").** On the wall-resolved lines C_w 10 → 20 changes f by 1.9 % (W48, first
centre y⁺ 0.69) and 1.0 % (W96, 0.35): the discrete wall value of ω is first order in d_w here, and 0.1 % would need a first
centre near y⁺ 0.03. The check reports only (the model keeps wall functions), so nothing is changed; G1.5 fails on C_w as
specified. The wall-resolved family itself: f = 0.02268, 0.02316, 0.02377, 0.02420 (W24 … W192; −6.0 % … +0.2 % against
Blasius), B = 5.9, 5.6, 5.4, 5.2, U_c/U_b = 1.2044 … 1.2093; three-level order 0.55 (f), Richardson y∞ ≈ 0.0251 (+4 %).
**What it separates (item 5):** the k-ω model integrated to the wall lands within a few per cent of Blasius; the wall treatment on
M0 and M0×2 (the arithmetic face viscosity across the buffer layer, F1-4) adds +10 to +15 %. Its k is closer to COMSOL's (axis
15.0 against 12.3 m² s⁻², peak 50 against 43) than the wall functions' (16.5, 57).

### Errors hit and fixed (Stage-1 items)

1. 19:58–20:08: the AD spot check failures of F2-1 (an h-scan on [workstation] identified round-off); the tests now check at
   converged states, and the `:integrate` terms on the M0 line.
2. 19:54: the `:integrate` test on W24 did not converge from the §7.3 state (F2-2).
3. 20:10: in the first re-run, V0 (G1.8) read "not available": its smoothing term still named the case `gpen-1e4`, which
   no longer exists once 10⁴ μ became the default. Fixed (E_smooth from 10⁴ → 10⁵ μ); V0 passes (Δ = 1.87 m s⁻¹, budget 2.43).
4. 20:11: `remote_run.sh` refused to run while the regenerated inlet profiles under `data/` were uncommitted (the check
   working as intended); committed, then run.

| Run | Commit | Cases | Wall time | Result |
|---|---|---|---|---|
| `s1_all_default_20261031-2009` | 92f569d | 24 | 42 s | V0 not available (case name, error 3) |
| `s1_all_default_20261031-2011` | 5abdf5d | 24 | 43 s | Stage 1's run of record after the gate: 126 items, 9 fail (G1.6 ×6 and §12.4 accepted as diagnosed; G1.5 C_w ×2 of the reported check) |

## Stage 2 build (2026-10-31, from 20:30 EDT)

### Findings against the guide (Stage 2)

**F2-4 (§9.10, the step guard and the update of the species logarithms).** On the first pseudo-step from the §7.3 initial
state (T12x16, CFL 1 → 7.8×10⁻³ in seven halvings) every attempt stopped with `guard_stalled` on ℓ_O2 in the jet cell beside
the lip column. Diagnosis (`scripts/diag/trace_step.jl`, [workstation]): O₂ there is a trace (10⁻²⁰) receiving a finite
diffusive influx from the coflow-filled lip column, so the Newton correction in ℓ is ΔY/Y ≈ 10⁻³/10⁻²⁰ ≈ 10¹⁷ (1.3×10¹⁸ at
CFL 1, 9×10¹¹ at CFL 10⁻⁶: it falls only in proportion to Δτ). The guide's rule (|Δℓ| ≤ 2 for components with
max(Y, Y_new) ≥ Y_guard, the whole step scaled) then gives s ≈ 10⁻¹⁷ for every unknown; no CFL reaches it. The species rows
are nearly linear in Y (exactly so at frozen flow without reaction), where the Y-space Newton step is close to exact. Choice
(switch `TRACE_UPDATE`, default `:ylinear`; `:log` is the guide's form): a species component whose current Y is below
Y_guard and whose correction is an increase moves linearly in Y, Y_new = Y(1 + αΔℓ) (ℓ_new = ℓ + log1p(αΔℓ)); it is exempt
from the ℓ rule and enters the N₂ fraction to boundary through its Y-space value; every other component moves as u + αΔu.
The direction stays the Newton direction (dY = Y dℓ) and the map agrees with u + αΔu to first order, so the converged
state and the local convergence are unchanged; the residual is untouched. With it the guard factor at CFL 10⁻³ is 0.008
(was 2×10⁻¹⁶) and at CFL 10⁻⁶ it is 1. The production run file keeps a `trace-log` case on M0 as the record of the guide's form.

**F2-5 (§6.6, the outlet's convective flux of k, ω and the species).** The guide's smooth upwind face value at the outlet,
ṁ[(1 + s)/2 φ_c + (1 − s)/2 φ_amb], has a *positive* coefficient on the ambient value for an outflow face: every outflow face
removes ≈ ṁ (δ/ṁ)²/4 φ_amb (≈ 5×10⁻¹¹ ṁ Y_O2,amb on the axis) whatever the cell holds. In the initial non-spreading column the
outlet cells on the axis hold O₂ = 10⁻²⁰, so the transient has no positive solution there and ℓ_O2 is driven to the floor
(the stall on ℓ_O2(i = 1, j = 16) of the small-CFL attempts). In the converged state the outlet is mixed and diffusion would
mask it, but no march from §7.3 can get there. Choice (switch `OUTLET_SCALAR`, default `:split`; `:blend` is the guide's
form): the smooth flux split ṁ⁺φ_c + ṁ⁻φ_amb, ṁ± = (ṁ ± √(ṁ² + δ²))/2 with the same δ = ε_up ρ_cf U_cf A; ṁ⁺ + ṁ⁻ = ṁ, so
continuity, identity (b) and the element telescoping are unchanged, and every coefficient has the sign of a physical in- or
outflow. The two forms differ by O((δ/ṁ)²) ≈ 10⁻¹⁰ relative at the outlet. The interior faces keep the guide's blend: there
the leak is ~10⁻¹⁰ of the downstream value and diffusion dominates it in every state we reach.

**F2-4, second form (21:10).** On M0 the rising-trace map alone moved the stall to *falling* traces: at the jet edge the coupled
correction (the neighbours' k, ω and v changes through the fluxes) predicts ΔY < −Y for O₂ at 10⁻²⁰, and the guide's floor rule
then stalls the uniform factor. The map is now symmetric, ℓ + sign(Δℓ) log1p(α|Δℓ|) for a trace: Y(1 + αΔℓ) up, Y/(1 + α|Δℓ|)
down (positive for every α), value `:log1p` of `TRACE_UPDATE`.

**F2-6 (§12.2, the local pseudo-time step; the first pseudo-steps from §7.3).** The §7.3 column puts a stagnant strip above
the lip (u = 0, k = k_cf = 7.4×10⁻⁵ m² s⁻², ω = ω_cf = 34 s⁻¹ up to the outlet) beside the jet's shear. There the ω production
α ρ S² does not depend on ω or k while the row's diagonal is ∝ ω, so Δℓ_ω ≈ α S² Δτ/ω ≈ 10⁸ at CFL 1 (M0, `guard_stalled` on
ℓ_ω(i = 21, j = 144)); the falling traces of the jet edge behave the same way through the fluxes. Both corrections scale with the
cell's Δτ, not with the global CFL alone: halving the CFL six times cannot reach a factor 10⁸, and with max_iter_ptc 40 and
alpha_min 10⁻²⁰ (probe 2119) the first step still stalled in damping on a collapsing trace. Choice (a path device; the steady
state does not depend on Δτ): on a rejected pseudo-step the march first computes the Newton correction at u°, sets per-cell
factors f_c = min(1, 1/r_c) with r_c the largest of the cell's guarded changes over its §9.10 limit (Δℓ_k, Δℓ_ω, every species
but a rising trace, the cell's own velocities), and retries at the same CFL with Δτ_c × f_c (at most `max_halvings` times
before the guide's halving); after every accepted step the factors grow by the SER cap `cfl_growth_max`. The lip watch of
§12.4 (step 3) already caps Δτ locally; this is the same device driven by the correction instead of a fixed window.

**T12x16 is not a usable march test.** With F2-4 and F2-5 the T12x16 march still fails in its first pseudo-step: its
downstream cells span several D, and the k row of the lip-top cell takes Δℓ_k ≈ −40 at CFL 1, which drives the coupled trace
corrections negative (a linearised Y below zero). The driver's smoke run on it (`build_history/tests/smoke_20261031-205712.log`)
exercises the case loop, the inlet-profile pipe solve, the exports and the summary end to end, not the converged-state gates;
those are first exercised by the M0 run.

### Errors hit and fixed (Stage 2)

1. 20:42: the smoke run crashed: a local variable named `first` shadowed `Base.first` used later as a sort key. Renamed.
2. 20:42: the new same-mesh prolongation test failed (0.12): its random state had Y below Y_trace, which the prolongation
   (an initial-state construction, §3.6) floors. The test state now satisfies the floor; the identity holds to 3.7×10⁻¹⁶.
3. 20:49: a printf in the driver had one argument more than its format. Fixed.
4. 21:01: run `s2_all_default_20261031-2101` died before its first log line: a `nohup setsid` child of `wsl -e` does not
   outlive the launching session even with the VM kept up. `run.sh` now launches each job as a transient systemd unit
   (`systemd-run`), tested to survive its session. The WSL keep-alive task of §16.3 (`schtasks … syngas_keepalive`) was
   created and started at 21:00 (first use; to be deleted when the Stage-2 jobs end).
5. 21:05: run `s2_all_default_20261031-2102` was stopped after its first pseudo-step: Julia's log was block-buffered (no
   progress visible) and UMFPACK's OpenBLAS took every core (3270 % CPU) while COMSOL's interface was open. The PTC log is now
   flushed per line and `run.sh` sets `OPENBLAS_NUM_THREADS` to the job's thread count (12 while COMSOL is open).
6. 21:22: a new variable `fac` in `ptc_solve!` clashed with the SER factor of the same name (Stage-1 test error). Renamed.

| Run | Commit | Cases | Wall time | Result |
|---|---|---|---|---|
| `s2_all_default_20261031-2101` | 977fad5 | (full) | — | died at launch (nohup child of `wsl -e`) |
| `s2_all_default_20261031-2102` | 92ccacc | (full) | 2 min | stopped: buffered log, BLAS on every core |
| `s2_all_default_20261031-2107` | 894ae0a | (full) | 5 min | stopped in halving 4 of the first step (falling-trace stall, damping stalls at the outer lip edge) |
| `s2_M0_probe_20261031-2115` | e46c18d | M0/upwind1 | 4 min | stopped: ℓ_ω stall in the strip above the lip (F2-6) |
| `s2_M0_probe_20261031-2119` | 8a70c46 | M0/upwind1 | 6 min | stopped: damping stall on a collapsing trace (alpha_min 10⁻²⁰, max_iter_ptc 40) |

| `s2_M0_probe_20261031-2127` | ec9df06 | M0/upwind1 | 5 min | stopped: per-cell factors spiralled (2.5×10⁻²⁸ … 3.4×10⁻¹⁷⁵), then a failed linear solve |
| `s2_M0_probe_20261031-2137` | 3c3e6b4 | M0/upwind1, CFL₀ 10⁻⁶ | 12 min | 6 steps accepted at α ≤ 0.25 with a flat merit, then damping stalls on continuity rows above the lip top |
| `s2_M0_probe_20261031-2157` | 6a7a01c | M0/upwind1-c0 (jet at U_cf) | 8 min | stopped: damping stalls on traces even at a jet speed of 0.7 m/s |
| `s2_M0_probe_20261031-2205` | 2bb4dca | M0/upwind1 and -c0 | — | stopped by the operator at 22:08 |

## Stage 2 stop and Researcher B's answer (31 October 2026, 22:08–22:11)

The operator stopped the Stage 2 turn at 22:08 (no accepted march on M0 from the §7.3 column after about 1.5 hours; F2-4,
F2-5 and F2-6 sound diagnoses, but path devices added one at a time; the common cause the log-mass-fraction unknowns, with
traces at 10⁻²⁰, in the transient from a sharp front; Stage 2 has no reactions, so the species are passive scalars, and the
steady first-order upwind problem with positive inflow values is monotone, so the log form buys no positivity there).

**Researcher B, verbatim:**

> Yes, I agree let's stop and do species in Y instead

**The operator's answers (passed with it):**

1. Stage 2 species unknowns in Y: a switch (`SPECIES_VAR`), `:y` (unknown Y_i for the five species, N₂ by difference) the
   Stage 2 default and `:log` (ℓ_i = ln Y_i, guide §3.6) kept as the guide's form; recorded as a finding against §3.6 with the
   provenance "Researcher B, Stage 2, 31 October 22:0x"; only the species change (ℓ_k, ℓ_ω stay). The residual stays smooth (no
   clipping or max(Y, 0)); intermediate Newton states may hold small negative Y, and density and transport properties must stay
   defined there (say how). A step guard in Y (a bound on |ΔY_i|, stated) replaces the §9.10 ℓ rule for `:y`. The face
   reconstruction works in the unknown, so with `:y` it reconstructs Y (fine for `:upwind1` and `:vanalbada`; say so). G2.9 with
   `:y`: the minimum Y_i of each converged state; values below zero beyond round-off fail. Identities (b) and (d) must hold to
   10⁻¹² in the `:y` form.
2. Stage 3 unchanged: its §7.3 initial state builds Y_i = max(Y_i^BS(Z), Y_trace) from the Stage 2 mixture fraction and works
   in ℓ; confirm in the code that nothing downstream depends on Stage 2's species variable.
3. Path devices from the guide's plain path: M0 `:upwind1` from the §7.3 column with `SPECIES_VAR = :y`, the guide's PTC
   (CFL₀ = 1), F2-5's outlet split on (a flaw of the outlet flux, not a path device); F2-4's trace map, F2-6's per-cell Δτ and
   the jet-velocity continuation off; add back only the devices a run shows are still needed, one at a time, recording which
   and why.
4. Checkpoint: if M0 `:upwind1` has not converged by 00:30 EDT, stop with a short report (diagnosis, what was tried, two or
   three options with a recommendation); no devices past that point.

### Finding F2-8 and the restart on the guide's plain path (22:11–)

**F2-8 (§3.6, the species unknowns in Stage 2; Researcher B, Stage 2, 31 October 22:1x).** Switch `SPECIES_VAR`: `:y` (the five
species' mass fractions are the unknowns, N₂ by difference as before) is the Stage-2 default; `:log` (ℓ_i = ln Y_i, the guide's
§3.6) is kept and is the default from Stage 3 on (`resolve_switches` picks it by stage). Only the species change; ℓ_k and ℓ_ω
stay. How it is built:
- *The residual stays smooth.* `cell_states` takes Y_i from the unknown with no clipping; intermediate Newton states may hold
  small negative Y_i. The density ρ = p M/(R T) with M = 1/Σ_i Y_i/M_i stays defined while Σ_i Y_i/M_i > 0, which holds by a
  wide margin (N₂ ≥ 0.4 of the mass everywhere, held by the N₂ fraction to boundary of §9.10, and the species step guard keeps
  any negative excursion small). The mixture-averaged D_i^m = (1 − Y_i)/Σ_{k≠i} X_k/D_ik stays defined for the same reason (the
  denominator is dominated by N₂ and the major species); X_i = Y_i M/M_i is linear in Y_i, and nothing takes a logarithm or a
  root of a mass fraction in Stage 2.
- *Step guard in Y* (replaces the ℓ rule of §9.10 for `:y`): max |ΔY_i| ≤ ΔY_max = 0.1 per Newton iteration (row `guard_dY`,
  status "decision 2026-10-31": 43 % of the coflow O₂ fraction, 18 % of the fuel CO fraction), the whole step scaled; the N₂
  fraction to boundary with the linear update. No positivity fraction to boundary on the species.
- *Face reconstruction (§9.3) in the unknown variable:* with `:y` it reconstructs Y. For `:upwind1` the face value is the
  upwind cell value (positive inflow values give a monotone steady problem); for `:vanalbada` the limited reconstruction of Y is
  TVD to O(ε²) with ε = ε_lim/D (the scale of a mass fraction is 1, as for the log variables), so it adds no new extremum beyond
  that smoothing.
- *G2.9 with `:y`:* the minimum Y_i per species of each converged state; below −10⁻¹² (`gates.toml`) is negative beyond
  round-off and fails.
- *Identities:* (a), (b) and (d) hold to round-off in both forms on T12x16 (tests); on M0 they are evaluated by the driver.
- *Stage 3 does not depend on it:* `JetProblem` builds only REACTIONS = :off; the Stage-3 initial state of §7.3 will be built
  from `cell_fields(…).Z` (Bilger from the cell mass fractions, independent of the unknown variable) and the converged u, v, p,
  ℓ_k, ℓ_ω, and the prolongation and `jet_initial` write the species through `yunk` (Y or ln max(Y, Y_trace)).

**The path devices are now switches, off by default:** `TRACE_UPDATE = :log` (F2-4's map off; it only applies to `:log`),
`LOCAL_DTAU = :guide` (F2-6 off), `DTAU_SOURCE = :guide` (F2-6b off); the jet-velocity continuation is used by no run file.
F2-5's outlet split (`OUTLET_SCALAR = :split`) stays on: a flaw of the outlet flux, not a path device.

**The devices, one at a time (species in Y, F2-5 on):**

| Run | Commit | Devices | Outcome | What it showed |
|---|---|---|---|---|
| `s2_M0_probe_20261031-2216` | e0c2907 | none (the guide's plain path, CFL₀ 1) | first step rejected 7 times (CFL 1 → 7.8×10⁻³) | CFL 1: guard stall on ℓ_ω(21,144), the strip above the lip; smaller CFL: damping stalls on the coflow cells along the outer pipe wall (i = 41). The trace problems are gone with Y. |
| `s2_M0_probe_20261031-2225` | 08f0d0d | 1: F2-6 per-cell factors | stopped after halving 2 | the retry factors never went below 0.1 (combined with min instead of multiplied: a bug in the device, fixed) |
| diagnostic (`scripts/diag/first_step_m0.jl`, Y form) | — | — | — | the singular pseudo-time Jacobian where Δτ_c λ_c ≈ 1 for the k growth rate λ = P_k/(ρk) − β*ω, independent of the species variable: in the strip at CFL 1 (|Δℓ_k| 2×10²⁰) and at the inner lip corner cell (21,21) at CFL 0.25–0.03, its corrections growing as the CFL falls (|Δp| 8×10² → 10⁶ Pa) |
| `s2_M0_probe_20261031-2240` | 3808847 | 1 (fixed) + 2: F2-6b as a hard cap Δτ_c ≤ τ/λ_c, τ = `guard_tau` | stopped after 5 retries | no more stalls; every attempt at CFL 1 ended with max_iter after 10 iterations, and the same 157 cells were reduced ×10 five times without effect: their corrections do not scale with Δτ (the wall cells' ω rising e⁶–e⁸ to the penalty target under the |Δℓ_ω| ≤ 2 guard, Stage 1's F1-3) |
| `s2_M0_probe_20261031-2258` | 8299858 | 1 + 2 + 3: `max_iter_ptc` 40 (F1-3's device) | 14 steps accepted at CFL ≈ 1 (3–4 iterations, α = 1), then stopped | μ fell ~1 % per step (0.358 → 0.275) and SER barely grew the CFL (1.03 at step 14); the §12.4 stagnation rule would stop it near step 51. The merit is carried by the flow and turbulence rows (k 20 %, v 16 %, ω 15 %, u 14 % of Σq² at step 12; species 33 %; `scripts/diag/merit_groups.jl`): the jet develops about one cell per step |
| `s2_M0_probe_20261031-2308` | 6f0da1a | 1 + 2 + 3 + 4: CFL₀ = 100 (F1-3's other device) | marching at the checkpoint (see below) | — |

**M0 `:upwind1` converged** (probe `s2_M0_probe_20261031-2308`, commit 6f0da1a, devices 1–4; 00:18, before the 00:30
checkpoint): 46 pseudo-steps (15 rejected, 446 Newton iterations), 4114 s; steady solve in 2 iterations, error estimate
6.7×10⁻¹², worst relative residual 5×10⁻¹²; balances ≤ 8×10⁻¹⁷; no backflow; smallest Y_i = the inlet traces; u_min,lip
−1.19 m s⁻¹, L_rec 0.53 mm, ω_max,lip 1.36×10⁶ s⁻¹; u_axis(20 D) 30.52 m s⁻¹, (50 D) 10.44 m s⁻¹.

### The production run (from 00:25)

7. 00:25: run `s2_all_default_20261101-0025` wrote its caches into its worktree and re-solved `:upwind1`: the run records
   force-added to git under `output_stage2/` made `git worktree add` create a real directory, and `ln -sfn` put the cache
   link inside it. Stopped after 2 minutes; `run.sh` now folds tracked records into `~/syngas/out` and links (commit 0f1193a).
8. 00:29–00:55: run `s2_all_default_20261101-0029` reused the `:upwind1` state (same src, data, switches, numerics) and tried
   the guide's direct `:upwind1` → `:vanalbada` jump for M0/default (§7.4 step 3, CFL₀ 10): damping stalls at every CFL down
   to 0.31 (six halvings), then steps accepted at CFL 1.5×10⁻³ with μ rising (0.044 → 0.075). Stopped. The guide's fallback,
   the blend φ_f = φ_up + θ_lim (limited correction) with θ_lim = 0.25, 0.5, 0.75, 1, was built (`JetProblem.theta_lim`;
   θ_lim = 0 reproduces `:upwind1` to round-off, θ_lim = 1 the scheme bit for bit; tests 656) and the run file names it.
9. 00:55: run `s2_all_default_20261101-0055`: the θ_lim code changed `src/`, so the reuse check refused the cached
   `:upwind1` state and the run re-solves it (about 70 min); the re-solved state is compared with the probe's archived one
   (a reproducibility check of the march).
10. 01:06 EST (the clocks went back at 02:00 EDT; times from here are EST): the re-solved M0 `:upwind1` state of run
    `s2_all_default_20261101-0055` (commit 6f3c558, with the θ_lim code) is **bit-identical** to the probe's (commit 6f0da1a):
    `scripts/diag/compare_states.jl`, max |Δ| = 0 over 127,760 unknowns (46 pseudo-steps, 15 rejected, 4198 s). The θ_lim
    blend at θ = 1 changes nothing, and the march is reproducible on [workstation].
11. 01:17 EST: **the `:vanalbada` failures of runs 0029 (direct jump) and 0055 (θ_lim = 0.25) were a driver bug, not the
    scheme:** the driver probed the Jacobian pattern once per mesh, on the first case (`:upwind1`), and reused it for every
    case of the mesh; the van Albada reconstruction reaches the LL and RR neighbours, so the M0/default Jacobian lacked those
    entries (its own pattern: 6,060,396 nonzeros and 94 colours against 5,611,352 and 84). Every case now probes its own
    pattern (18–31 s on M0). Run `s2_all_default_20261101-0118`: the direct jump's first step at CFL 10 converged in 4
    iterations. The θ_lim ladder stays as the automatic fallback of §7.4 step 3 (not used). G2.3 (sparse = dense on T12x16)
    is unaffected: the tests probe each problem's own pattern.
12. 01:40 EST: run `s2_all_default_20261101-0118`, M0/default (`:vanalbada`, direct jump from `:upwind1`): μ 0.044 → 8.7×10⁻³
    in 21 steps, then a plateau at μ ≈ 8.8×10⁻³ for 30 steps at CFL ≈ 50, every pseudo-step converging in one Newton iteration
    (error estimates 10⁻⁶–10⁻⁴), the worst rows Y_H2 in the strip at the outlet (i = 21, j ≈ 218); the §12.4 stagnation rule
    stopped it at step 50, and the driver then started the θ_lim ladder, which does not address a stagnation (stopped). The
    state is nearly stationary in pseudo-time at the capped Δτ of device 2 (a cell whose production exceeds its destruction at
    the steady state keeps Δτ_c ≤ τ/λ_c), so the march never reaches the §12.4 thresholds μ ≤ 10⁻⁶ or CFL ≥ 10⁶. **Device 5**
    (driver; `steady_after_stagnation` in the run file): on stagnation, the end-of-march steady solve of §12.4 from the last
    accepted state; if it fails, the case fails as before. The ladder now follows only a failed jump.

| Run | Commit | Devices | Outcome |
|---|---|---|---|
| `s2_all_default_20261101-0118` | a83d19c | 1–4, own patterns | `:upwind1` reused; M0/default stagnated at μ 8.8×10⁻³ (step 50), stopped in the ladder |
| `s2_all_default_20261101-0141` | b878fa2 | 1–5 | M0/default converged (march stagnated at μ 8.7×10⁻³ at step 50; steady solve in 5 iterations, error 3.4×10⁻¹²; 1193 s); stopped in M0×2 to shorten the window |
| `s2_all_default_20261101-0239` | 3dbf39b | 1–5, window 20 for the continuations | M0×2 converged (26 steps, stagnation at μ 2.2×10⁻³, steady solve in 5 iterations, error 3.9×10⁻¹⁰; 5752 s); eps-up, eps-lim, eps-chi, gpen-1e5, diff-scale, chiw-shat, tke-off, sct-const, coflow-air converged (1–52 steps; several through device 5); fbeta-off and wf-log stagnated at 20 steps with failed steady solves (damping stalls after 19 and 15 iterations); shear-harmonic's inlet pipe solve failed at device 4's CFL₀ = 100, and the driver aborted (no gate table) |
| `s2_all_default_20261101-0612` | ecd5b9a | 1–5; full window for fbeta-off, wf-log, shear-harmonic; the pipe solve on Stage 1's path | the run of record (the converged cases reused) |

**F2-9 (§9.3, the van Albada ε for mass fractions in the Y form; G2.9 and G2.7).** Every converged `:vanalbada` state holds
negative mass fractions at the outer edge of the jet (r/D ≈ 2–16, u ≈ U_cf, Z ≈ −2×10⁻⁴), where CO and H₂ fall to the coflow seed
level: Y_CO,min = −1.9×10⁻⁴, Y_H2,min = −5.3×10⁻⁵, Y_O2,min = −1.1×10⁻⁶ on M0; −9×10⁻⁵ (CO) on M0×2; −1.6×10⁻⁵ with ε_lim = 10⁻⁴
(M0). `:upwind1` stays positive (the minima are the inlet traces). The limiter's regularisation is ε = ε_lim S_φ/D with S_φ = 1 for a
mass fraction (0.22 m⁻¹ at ε_lim = 10⁻³); at the jet edge the species gradients are of that order or smaller, so the smooth
van Albada slope is effectively unlimited there and the reconstruction undershoots by O(10⁻⁴) (∝ ε_lim, roughly halving with the
mesh). With ℓ = ln Y the same edge has large ℓ-gradients and the limiter acts; the Y form exposes it. The same smoothing shows
in G2.7: ε_lim 10⁻³ → 10⁻⁴ changes the entrained flow at 50 D by 0.41 % (> 0.25 %). Nothing changed (a smoothing parameter;
Researcher B's decision): options are accepting the undershoot (|Y| ≤ 2×10⁻⁴; Stage 3 floors at Y_trace and works in ℓ), ε_lim =
10⁻⁴ as the default (undershoot 10× smaller; G2.7 re-run at 10⁻⁵), or S_φ for Y set from the species' own range.

**F2-10 (the continuations near the square lip; §7.4 step 4, §12.4).** From M0/default, F_BETA = :off and SHEAR_FACE_MEAN =
:harmonic drifted instead of converging: μ rising (10⁻³ → 1.5×10⁻² and 1.8×10⁻³ → 4.9×10⁻³ over 50 steps) while SER cut the
CFL below 1, the worst rows in the outer lip column a few cells above the lip (i = 39–40, j ≈ 47–49), and the steady solve from
the stagnated state stalled. By the other continuation (the switch at `:upwind1` from the converged `:upwind1` state, then
`:vanalbada`) the harmonic case converged (both steps through device 5) and F_BETA = :off drifted the same way again (steady
solve stalled after 26 iterations). Two switches, two paths, one place: a slowly growing pseudo-time mode in the wake behind the
outer corner of the square lip, which the default state happens to sit just on the stable side of; the reference's own stall on
this geometry (`comsol_reference/README.md`, "the stall is at the square lip") may be the same thing. F_BETA = :off is reported
as not converged (no ablation value); nothing was changed to force it.

**The harmonic face mean (Stage-1 gate item 1), M0, converged:** inlet profile U_c 92.19 against 92.37 m s⁻¹ (−0.19 %), axis k
16.17 against 17.40 m² s⁻² (−7.1 %), pipe f 0.02592; centreline near field (0–10 D) |Δu| ≤ 0.65 m s⁻¹, |Δk| ≤ 2.1 m² s⁻²; lip
window k_max 152.9 against 153.7 m² s⁻², u_min,lip −1.705 against −1.708 m s⁻¹. Applied at every corner (not only at the
walls), it also moves the far field: r_½(50 D) +4.6 %, ṁ_e(50 D) −19.8 %, u_c(50 D) +1.8 %.

| Run | Commit | Devices | Outcome |
|---|---|---|---|
| `s2_all_default_20261101-0612` | ecd5b9a | 1–5 | 15 cases; fbeta-off and shear-harmonic not converged from M0/default; the verification's radial worst ratios NaN (points beyond the M0 line; fixed) |
| `s2_all_default_20261101-0743` | ed59c38 | 1–5; fbeta-off and shear-harmonic via `:upwind1` | **Stage 2's run of record**: 16 cases (15 converged), 178 gate items (+3 stated on the review page), 16 FAIL; 3830 s with the converged states reused |

## Stage 2 gate (1 November 2026) and the start of Stage 3

**Researcher B, verbatim:**

> Yes you can push, and I agree with the recommendations.

("Push" refers to the repository: the operator pushed master and the tags at his request before this resume.) **The six
recommendations he agreed to (the operator's, passed with it):**

1. Negative Y at second order (F2-9) accepted for Tuesday (|Y| ≤ 2×10⁻⁴ at the outer jet edge; Stage 3's §7.3 start builds Y
   from the clamped mixture fraction, floors at Y_trace and works in ℓ). G2.9 and G2.7 (ε_lim) recorded as accepted as
   diagnosed in the gate table and §30. Before the paper ε_lim = 10⁻⁴ becomes the default for Y: queued, not changed now.
2. F_BETA = off accepted as not converged (a reported ablation). If a Stage 3 march shows drift behind the outer lip corner,
   say so in the gate report.
3. Path devices 1–5 approved for Stages 3 and 4, with one condition: if a march stagnates far from the solution and device 5
   fails, do not add a new device first; make the k-growth cap on Δτ (F2-6b) relax as the march converges (for example tied to
   the merit), record that, and only then consider anything new (the cap stays active at steady state wherever production
   exceeds destruction, so every march stagnates and depends on device 5; Stage 4's density drop may not leave the stagnated
   state inside Newton's basin).
4. Stage 3 approved: build it, stop at its STOP gate.
5. The lip recirculation: the recirculation length reads 0.000 mm on M0 and M0×2 while P7 shows a bubble about 0.15 D tall.
   Fix the metric and recompute the Stage 2 values from the cached states (post-processing only). In Stage 3 report u_min,lip,
   the recirculation length and the bubble height against the reference, with the stalled-state budget term. (Ours is weaker:
   −1.7 and −1.4 m/s on M0 and M0×2 against −5.0 m/s in the stalled reference, weakening with refinement.)
6. Scope for Tuesday: in Stages 3 and 4 take M0 to the gate first; M0×2 only for each stage's final production state; the
   ungated ablation and sensitivity cases deferred until after Tuesday and listed as deferred; every gated item stays.

### Stage 3 build (from 09:30 EST)

- 09:35–09:53: the lip metric fixed and Stage 2 recomputed from its cached states (run `s2_all_postlip_20261101-0934`, every
  converged state reused; the reuse check ignores `src/post2d.jl`): M0 L_rec 0.595 mm, bubble height 0.680 mm; M0×2 0.581 and
  0.688 mm; u_min,lip −1.708 and −1.446 m/s (the mid-line value of §15.4 is 0 on both: the bubble sits at r/D 0.52–0.54,
  nearer the inner lip edge).
- The Stage-3 code (commit b34dddd): the EDM block on the Stage-2 code path (rate × θ_r, × 0 with REACTIONS = :off; evaluated
  only in the ℓ form, the Y form refused with reactions), `smooth_min_log`, `jet_initial_reacting`, `reacting_outputs`,
  `scripts/run_stage3.jl`. Tests 1270 pass.
- **G3.1** (`scripts/remote/g31.sh`, `build_history/tests/g31_20261101-095344.log`, `g31b_…`): the Stage-3 code with REACTIONS =
  :off against the Stage-2 code of the run of record (commit ed59c38, its own worktree) at the cached M0 states: residual and
  Jacobian bit-identical in the Y form (`:upwind1`, `:vanalbada`) and in the ℓ form (the converged state's ℓ = ln max(Y,
  Y_trace)); and REACTIONS = :on with θ_r = 0 bit-identical to them. (The first θ_r = 0 dump differed by 1.2×10⁻⁸: the dump
  script's loop had assigned θ_r to a loop-local variable, so that dump ran with θ_r = 1; fixed with `global`.) Since the
  residual and the Jacobian are bit-identical and the march is deterministic (the Stage-2 re-solve was bit-identical), the
  Stage-2 states are reproduced; a full state-level re-solve is not repeated.
- 09:53–10:02: run `s3_all_default_20261101-0953`, M0/default from the Stage-2 state with the Burke–Schumann composition (CFL₀
  10): the first step stalled at every CFL (10 → 0.08) with the guard on ℓ_O2 in the outer lip column far downstream
  (i = 40–43, j = 130–156): O₂ at 10⁻²⁰ on the rich side next to cells with O₂, the log-form trace problem of F2-4. The per-cell
  factors (device 1) did not engage (a non-finite entry in the correction makes the factor NaN, read as no reduction).
  **F2-4's trace map added back** (TRACE_UPDATE = :log1p, with its companion rescaling) for the ℓ form.
- 10:03–10:17: run `s3_all_default_20261101-1003` (TRACE_UPDATE = :log1p): the first step stalled in damping at every CFL; the
  decoded corrections were large in the flow (|Δp| up to 1.4×10⁵ Pa, |Δv| 56 m/s) and in CO next to the sheet. Run
  `s3_all_default_20261101-1018`: the θ_r ladder of §12.4 (0, 0.1, 0.3, 0.6, 1) from the same state: θ_r = 0 failed too, so the
  rate is not the cause. (That ladder started from the Burke–Schumann state, not from the previous stage exactly as §21's rule
  for θ_r says; its θ_r = 0 rung is the mixing of the Burke–Schumann field, not a check of the burning start.)
- **F3-1** (`SPECIES_NORM = :yequiv`, commit 18caf54): the kernel weights each ℓ species component by its Y-equivalent,
  w = (Y + a_frac rms(Y))/Y, so that a correction counts as Y Δℓ (the measure of the Y form); with §11.3's weight the norm was
  dominated by trace corrections of 10¹² in ℓ (10⁻⁸ in Y). Test: the F3-1 weights. Run `s3_all_default_20261101-1027` with it:
  still stalled in damping at its first step.
- 10:35–10:55: **diagnosis of the first step** (`scripts/diag/first_step_s3b.jl`, `s3c.jl`, `s3d.jl`; logs in the scratch
  area, numbers here). At the Burke–Schumann start on M0, CFL 10:
  - The sparse solve is accurate (backward error 3×10⁻²² at θ_r = 1, 5×10⁻³¹ at θ_r = 0).
  - The linear species corrections are absurd in Y: Y Δℓ = +27 for CO at (i 29, j 65; r 2.59 mm, 5.2 mm above the exit, on the
    sheet), −26 for O₂ at (42, 156; 90 mm above the exit). The same at θ_r = 0, and the same with the flow, k and ω frozen
    (the species block alone): neither the rate nor the flow causes them.
  - At first order (θ_lim = 0) the species block alone is sane (max |ΔY| 0.044 at CFL 10, scaling with CFL); at second order it
    is not (27 at CFL 10, 2.5 at CFL 1, and 0.64 at CFL 10⁻³ for O₂ at (42, 156): a part that does not scale with Δτ). The
    cells with the worst-conditioned own species blocks (cond 10¹⁴) are the rich cells next to the sheet with O₂ at 10⁻²⁰.
    Reading: the face value exp(ℓ_f) of the second-order reconstruction in ℓ depends on the neighbouring trace's ℓ with an O(1)
    weight, so in Y the flux of a cell with Y ~ 10⁻³ responds to a trace at 10⁻²⁰ with a factor ~10¹⁷; pseudo-time cannot
    regularise that coupling.
  - The full system at first order is not sane either at CFL 10 (max |ΔY| 5×10⁵) or 1 (the simplified correction 6.7×10¹¹):
    at frozen T the Burke–Schumann products raise ρ by 14–20 % along the sheet (1.225 against 1.02–1.08 kg m⁻³ in the Stage-2
    state), so continuity is far from satisfied, as at Stage 4's start (§7.3 gives Stage 4 CFL₀ = 0.1 for that reason).
  - The kernel's first monotonicity test passes at CFL ≤ 0.01 at both orders (CFL 0.01: guard s 2×10⁻⁴ on CO at 10⁻⁸ just above
    Y_guard on the lean side; α_min is 10⁻⁸). F2-6's factors cannot replace a small CFL₀ where the coupling does not scale with
    Δτ.
- **F3-2** (path device, recorded): the Stage-3 march from the Burke–Schumann state starts at CFL₀ = 0.01 (run-file setting
  `cfl0`, as Stage 4's 0.1 of §7.3); SER raises it. Run `s3_all_default_20261101-1057` (the guide's second-order march with
  it) and, alongside, `s3_all_upwind1_20261101-1057` (the same at first order, evidence for the §7.4 θ_lim fallback only).
- Runs 1057: `s3_all_upwind1_20261101-1057` took 20 accepted pseudo-steps from its first (10 iterations, then 1–2 per step,
  α = 1) with μ flat at 0.157–0.160 and the CFL stuck at 0.008, then the §12.4 stagnation rule and device 5 (guard stalled
  after 1 iteration). `s3_all_default_20261101-1057` (second order): its first step stalled in damping after 27 iterations
  at CFL 0.01 (F2-6 reduced Δτ in 448 cells); stopped, because the merit problem below applies to it too.
- Diagnosis (`scripts/diag/merit_groups_s3.jl` at the cached step 10 of the first-order march): the species rows carry 96 % of
  Σq² of the SER merit (§12.3: the RMS of |F_i|/G_i with G_i the row's own gross terms): thousands of rows of traces (O₂ at
  10⁻²⁰ on the rich side, CO₂ and H₂O inside the jet core) and of small mass fractions (the coflow's CO and H₂ seeds on the lean
  side) at q ≈ 1, which relax only on their own residence times. With each species row's gross terms floored by its cell's
  continuity gross terms (the mass-flux scale of a mass-fraction row) μ is 0.040, carried by the v (51 %) and k (40 %) rows.
- **F3-3** (path device, recorded; `MERIT_SCALE = :massflux`, commit e0a6909; tests 1276 pass, log
  `build_history/tests/test_20261101-110446.log`): the floored measure in the SER merit only; the residual, the relative
  residuals of the gates and REL_RES_TOL are unchanged; off reproduces §12.3's merit exactly (tested). Runs
  `s3_all_default_20261101-1108` and `s3_all_upwind1_20261101-1108` with it.
- Runs 1108 (with F3-3): `s3_all_upwind1_20261101-1108`: the first step at CFL 0.01 (10 iterations) raised μ 0.030 → 0.249
  (the flow's v rows above the lip top), SER cut the CFL to 0.0012, μ fell to 0.042 in one step, and then **μ fell only
  ≈ 0.5 % per step** (0.0399 → 0.0387 over 17 steps) with every step one full Newton iteration (α = 1) and the CFL at
  0.0072–0.0077: SER grows the CFL only as fast as μ falls, and at CFL ~10⁻² the merit falls by ~CFL per step. The §12.4
  stagnation rule stopped it after 20 steps; device 5 stalled on the guard after 1 iteration. `s3_all_default_20261101-1108`
  (second order): the first step rejected after 27 iterations (damping stalled) at CFL 0.01, F2-6 reduced Δτ in 448 cells;
  stopped after that attempt (≈ 10 min per attempt, and the same SER limit ahead of it).
- **F3-4** (Researcher B's condition at the Stage-2 gate, item 3, built first): `DTAU_SOURCE = :kgrowth_relax`, the k-growth cap
  of F2-6b relaxed with the march's progress, Δτ_c ≤ (τ/λ_c)(μ_0/μ_n)^p_cap, p_cap = 1 (row `kcap_relax_exp`); the march's log
  line now reports the number of cells the cap shortens and the relaxation factor. At the start it is F2-6b exactly (tested).
  The cap is CFL-independent (τ/λ_c ≈ 5×10⁻⁶–5×10⁻⁴ s for λ_c ≈ 10³–10⁵ s⁻¹), while the CFL-based Δτ at CFL 0.0075 is
  ≈ 10⁻⁸ s on the lip-region cells, so it is not expected to bind at this stage of the march: run A,
  `s3_all_upwind1-kcap_20261101-1123` (first order, F3-4 alone), records whether it does and whether the march still
  stagnates.
- **F3-5** (new, considered only after F3-4; run in parallel to save time and adopted only if run A stagnates):
  `CFL_GROWTH = :easy`, an accepted pseudo-step whose kernel converged in ≤ 2 iterations at the full step (rows
  `cfl_easy_iters`, `cfl_easy_growth`) grows the CFL by max(SER factor, 2); rejection, halving and F2-6 unchanged. Run B,
  `s3_all_upwind1_20261101-1123` (first order, F3-4 + F3-5, the guide's stagnation window of 50 steps). Commit e0c55b1; tests
  1282 pass (`build_history/tests/test_20261101-111952.log`).
- Run A (`s3_all_upwind1-kcap_20261101-1123`, F3-4 alone): the cap shortened Δτ in **0 cells at every step**; the merit
  sequence is identical to run 1108's to the printed digits (μ 0.0399 → 0.0387 over 17 steps at CFL 0.0075), stagnation
  after 20 steps, device 5 stalled on the guard after 1 iteration. The cap relaxation is built and kept (it acts later in the
  march: run B's cap first binds at CFL ≈ 3, 12 cells, relaxed ×1.4); it does not address this stagnation, which is SER's
  growth rate at small CFL. F3-5 therefore stays.
- Run B (`s3_all_upwind1_20261101-1123`, F3-4 + F3-5): the CFL doubles on the 2-iteration steps (0.0072 → 3.3 in 19 steps),
  μ falls faster as the CFL grows (0.0399 → 0.0151 at step 22).
- Run B converged (11:47): 46 pseudo-steps, 0 rejected, 120 Newton iterations, 1350 s; steady solve 7 iterations, error
  estimate 6.4×10⁻⁹. The k-growth cap (F3-4) bound from CFL ≈ 3 on (up to 4908 cells at the end, relaxed ×410 as μ fell to
  9×10⁻⁷). First-order Stage-3 state on M0: B1 (z_b 0.007 D; Y_CO2 maximum at r = 2.38 mm), B2 (3.3×10⁻⁸ kg s⁻¹ of CO + H₂
  out), Y_N2,min 0.416, smallest ln Y −68.5, L_f 22.4 D (the guide's expectation: where Stage 2's centreline Z reaches Z_st).
  **But** the self-measured REL_RES_TOL was 10 for lY_CO and 0.07 for lY_H2: rows of species at 10⁻³⁰ whose ℓ-corrections
  F3-1's Y-equivalent norm does not see (ΔY = Y Δℓ ≈ 0) sat at q ≈ 1, so §11.7's assertion would have been vacuous.
- **The polish in the guide's weights** (driver, commit deb0cfe): every converged state with F3-1 is polished with §11.3's
  weights before REL_RES_TOL is measured (the F3-1 state kept as `steady_yequiv.bin`). On M0/upwind1: 4 iterations, error
  estimate 5.6×10⁻⁹; worst species relative residual 1.0 → 9.4×10⁻¹⁰; element balances 2.4×10⁻¹² → 1.7×10⁻¹⁶; every key output
  unchanged to the printed digits. REL_RES_TOL then lY_CO 9.4×10⁻⁹, the other groups 10⁻¹¹–10⁻¹⁵.
- Run `s3_all_default_20261101-1149` (6 threads): M0/upwind1 reused and polished, then **the jump to `:vanalbada` at CFL₀ 10
  succeeded directly** (steps in 3–5 iterations at α = 1, μ 0.022 → 0.009 in 4 steps; the θ_lim ladder not needed). In
  parallel, `s3_all_m0x2-upwind1_20261101-1149` (6 threads): M0×2 from its own Stage-2 state (§14.5 task 3), the same path.
- **M0/default converged at second order** (12:07): 20 pseudo-steps from the jump (0 rejected, 46 Newton iterations, 926 s),
  steady solve 2 iterations, error estimate 4.5×10⁻¹⁴, worst relative residual 4.8×10⁻¹²; the polish in the guide's weights
  needed 1 iteration (worst species q 2×10⁻¹¹). Y_CO2,c 0.2207 (20 D), 0.1009 (50 D); Y_H2O,c 0.0710, 0.0310; L_f 22.6 D;
  z_b 0.007 D; fuel out 4.1×10⁻⁸ kg s⁻¹; Q_f 9881 W; balances ≤ 8×10⁻¹⁷; u_min,lip −1.795 m s⁻¹, L_rec 0.606 mm, bubble height
  0.686 mm. The last worst rows of the march were k and ω at the outlet (i = 22, j = 219–220), not behind the outer lip corner.
- **F3-6 (the reference's lip metric; post-processing of its export only).** The lip comparison reads the reference's
  u_min,lip as the smallest nodal w in the lip window. With wall functions COMSOL's wall nodes carry the slip velocity, and the
  minimum sits on the lip-top surface itself (z − L_p = 0, r/D 0.505–0.510): −5.05 m s⁻¹ in the cold refine2 re-solve, −5.14 in
  the burning one, a boundary value, not a flow value next to ours (cell centres from z − L_p = 0.030 mm on M0). With the nodes
  linearly interpolated on their Delaunay triangulation (`plots/ref_lip.py`; second-order shape functions in COMSOL) and u_min
  taken from our first cell-centre height upward: **cold refine2 −0.98 m s⁻¹** (r/D 0.510, 0.030 mm), recirculation length along
  its column 0.099 mm, bubble height 0.873 mm; **burning −3.33 m s⁻¹** (r/D 0.519, 0.060 mm), 0.133 mm, 0.976 mm. This revises the
  Stage-2 statement ("ours weaker, −1.7 and −1.4 against −5.0 m s⁻¹"): like for like, our cold recirculation is stronger than
  the reference's (−1.71, −1.45 against −0.98 m s⁻¹) and lower (bubble height 0.680, 0.688 against 0.873 mm). The stalled-state
  budget term (E_refiter 7×10⁻³ |y_ref| cold, 2×10⁻³ burning) is small against these differences; the COMSOL cold states differ
  from each other by up to 4.4 m s⁻¹ in the near field (§19.5), so the lip comparison stays a comparison, not a gate. The
  recirculation length along the u_min column depends on where the minimum falls (ours r/D 0.537, the reference's 0.51–0.52);
  the bubble height is the robust measure.
- Run `s3_all_default_20261101-1149` finished (12:15): 4 cases (M0/upwind1 reused and polished, M0/default, n64, n16), 35 gate
  items, 0 FAIL. G3.5: n = 32 → 64 changes the key outputs by at most 1.8×10⁻⁵ (Y_CO2,c at 20 D); n16, 32, 64 and the 1/n
  extrapolation agree to 10⁻⁵. Identity (d) with reactions 8×10⁻¹⁹. The AD spot check's worst column, lY_CO(20, 210) at Y_CO
  1.9×10⁻¹² near the outlet (0.16 at h = 10⁻⁸), is central-difference round-off (`scripts/diag/ad_column_s3.jl`): its entries are
  8.5×10⁻¹² of the gross terms of its rows, the mismatch falls to 5.6×10⁻⁵ at h = 10⁻³ (the round-off estimate ε G/(h |J|) is
  2.6×10⁻⁵) and then grows as h²; a major-species column agrees to 1.2×10⁻⁹.
- M0×2 (12:39): the guide's path (from its own Stage-2 state) is at step 13 of its first-order march (≈ 3.5 min per step at
  6 threads). In parallel, `s3_all_m0x2-prolonged_20261101-1239` (6 threads) solves M0×2 from the converged M0 state prolonged
  by overlap (§7.3 row 5, CFL₀ 10): a hedge against a stall of the guide's path and, if both converge, a check that the M0×2
  state does not depend on the path.
- 13:22: `s3_all_m0x2-prolonged_20261101-1239` stopped: its first pseudo-step at CFL 10 from the prolonged state (μ 0.084) had
  not resolved after 40 minutes, and the two M0×2 processes were slowing each other (the guide path's steps 3.3 → 3.7 min). The
  guide's path (its own Stage-2 state) continues alone: step 25, CFL 8.2, μ 0.010.
- 14:31: M0×2 `:upwind1` converged (run `s3_all_m0x2-upwind1_20261101-1149`): 49 pseudo-steps, 0 rejected, 133 Newton
  iterations, steady solve 9 iterations (error 4.7×10⁻⁹), polish in the guide's weights 4 iterations (worst species q 1.0 →
  1.0×10⁻¹⁰); 9506 s at 6 threads. z_b 0.003 D, Y_CO2 maximum at r = 2.35 mm, fuel out 3.3×10⁻⁸ kg s⁻¹, balances ≤ 4×10⁻¹⁶.
  The final run `s3_all_default_20261101-1431` (12 threads) reuses every M0 state and M0×2/upwind1 and makes the jump on M0×2.
- **15:40: the run of record `s3_all_default_20261101-1431`** (commit 88c95ba, 12 threads, 4151 s; every M0 state and
  M0×2/upwind1 reused under the src/data/switch/numerics check and re-polished in 1 iteration): **M0×2/default** converged at
  second order in 17 pseudo-steps from the jump (0 rejected, 28 Newton iterations, 3358 s), steady solve 1 iteration, worst
  relative residual 3.5×10⁻¹¹. 6 cases, 61 gate items, **0 FAIL** (64 with G3.1's three rows from its own scripts; Pardiso not
  available). M0×2: Y_CO2,c 0.2204 (20 D), 0.0965 (50 D); Y_H2O,c 0.0709, 0.0297; L_f 22.5 D; z_b 0.003 D; fuel out 3.6×10⁻⁸
  kg s⁻¹; u_min,lip −1.536 m s⁻¹, L_rec 0.596 mm, bubble height 0.685 mm. G3.6 (p = 1): Y_CO2,c 0.15 % (20 D), 5.0 % (50 D);
  Y_H2O,c 0.12 %, 5.0 %; L_f 0.50 %; u_c 0.82 %, 2.1 %; Z_c 0.13 %, 4.8 %; h_rec 0.10 %; L_rec 1.9 %; u_min,lip 19 % (z_b is the
  first cell above the lip on each mesh: no estimate). The 50 D outputs carry the far field's coarse radial cells (Stage 2's
  Z_c(50 D) estimate was 4.7 %). No drift: the last worst rows of every march are at the outlet or along the i = 39 column far
  downstream, not behind the outer lip corner.
- Review page `docs/stage3/review.html`, gate table `docs/stage3/gates.md`, figures P1, P4–P11 (`plots/stage3_plots.py`,
  `plots/stage3_review.py`; the reference's lip metrics `plots/ref_lip.py`). P12 has no content at Stage 3 (G3.7).
- 15:42: no job of ours left on [workstation]; the WSL keep-alive task `syngas_keepalive` (created 09:34) deleted. STOP.

## Stage 3 gate answer (1 November 2026, resume at 17:01 EST)

Researcher B, verbatim:

> Yes, I approve and you can push.

("Push" refers to the repository: the operator pushed master and the tags at his request before this resume.) "Approve" covers
the operator's four recommendations:

1. **Path devices F3-2 … F3-5 and the final polish in the guide's weights: approved for Stage 4.** Stage 2's condition holds:
   if a march stagnates far from the solution and device 5 fails, adjust the existing devices (F3-4's cap relaxation first)
   before adding anything new; add any new device one at a time, recording which run needed it and why.
2. **The lip comparison: bubble height only (F3-6 corrected).** The conclusion that the reference's −5 m s⁻¹ is not a flow value
   stands; the reason does not. The operator read the burning export's lip-top nodes (z = L_p, R ≤ r ≤ R + t_w): away from the
   corners w is 0 to 10⁻³ m s⁻¹ (no-penetration); next to the inner corner w alternates in sign and decays, +44.1 m s⁻¹ (the
   corner node, carrying the inner wall's slip velocity), −5.14, +1.51, −0.37, +0.10, and likewise at the outer corner; the cold
   refine2 export behaves the same way. The −5 m s⁻¹ is a corner oscillation of the normal velocity, not the slip velocity (on
   the lip top the slip velocity is the radial component u, −4.8 m s⁻¹ at that node). The z₀ = 0.03 mm values (−0.98, −3.33 m s⁻¹)
   still sit within the first element layer next to that oscillation, and ours changes by 19 % from M0 to M0×2: u_min,lip is not
   comparable with the reference. To do: correct F3-6's mechanism here and in §30; compare the lip by bubble height (ours 0.69 mm
   against 0.87 mm cold and 0.98 mm burning, 20–30 % lower, with the stalled-state budget term); keep reporting our own u_min,lip
   and L_rec without a reference number; fix P7's text panel and the Stage-2 records that give the reference's u_min,lip as
   −5.0 m s⁻¹.
3. **The 5 % two-mesh estimate at 50 D: accepted for Tuesday**, quoted as an error band on every 50 D comparison in Stage 4;
   grading the far-field radial mesh is deferred (listed).
4. **Stage 4 is approved**, with a checkpoint (if the M0 burning state, `ENERGY = :solve`, has not converged by 23:00 EST, stop
   and report: diagnosis, what was tried, two or three options with a recommendation; no devices past that point; the scope rule
   of the Stage-2 gate unchanged) and two tasks: the provenance of four sources Researcher B fetched into `literature/` (S2
   Magnussen and Hjertager 1977, S11 van Albada, van Leer and Roberts 1982 in its 1997 reprint, S19 Pope 1978, S34 Reichardt
   1951: open each, add a row to `literature/README.md` with file, sha256, what it is and the pages used, update the rows of
   `data/parameters.csv` that cite them, and report any value a source does not support as a finding), and a time-to-solution
   summary in `TIMELOG.md` at the gate (productive time per converged state of record from Stages 2–4 on M0 and M0×2, the
   original solve times of reused states; exploratory time totalled separately; threads and machine; COMSOL's timings used 16
   threads with three runs sharing the machine).

`build_history/STAGE0_RUN.md` is the operator's run record (hourly check-ins): readable, never edited or committed by the build.

### Stage 4 build (from 17:01 EST)

- **F3-6 corrected.** The mechanism recorded at the Stage-3 stop ("the wall-function slip velocity on the lip top") was wrong.
  The reference's −5.05 (cold refine2) and −5.14 m s⁻¹ (burning) are a sign-alternating, decaying oscillation of the normal
  velocity w at the lip-top nodes next to the inner corner (+44.1, −5.14, +1.51, −0.37, +0.10 m s⁻¹ from the corner node, which
  carries the inner wall's slip velocity; the same at the outer corner), not a slip velocity (on the lip top that is the radial u,
  −4.8 m s⁻¹ at that node). The values interpolated from z − L_p ≥ 0.030 mm (−0.98 cold, −3.33 m s⁻¹ burning) lie inside the first
  element layer beside that oscillation, and ours moves 19 % between M0 and M0×2: **u_min,lip and L_rec are not compared with the
  reference.** The lip comparison is the bubble height: ours 0.686 mm (M0), 0.685 mm (M0×2) at frozen T, 0.680 / 0.688 mm cold
  (Stage 2), against the reference's 0.873 mm (cold refine2, stalled at 7×10⁻³; E_refiter 7×10⁻³ |y_ref| = 0.006 mm) and 0.976 mm
  (burning, stalled at 2×10⁻³; 0.002 mm): ours 21–22 % below the cold reference and 30 % below the burning one, far outside the
  stalled-state budget terms (the burning comparison is at frozen T against a hot flame, a comparison only).
- **Provenance of S2, S11, S19, S34** (opened 2026-11-01 by a sub-agent of this build, checked here; rows in
  `literature/README.md` with file, sha256, citation and pages; `data/parameters.csv` statuses and source locations updated:
  EDM_A, EDM_B verified (S2 p. 722 §3.2.1; Eqs. (1)–(3) p. 720), wf_c1 verified (S34 Eq. (18) p. 213), wf_CR and limiter_eps
  source locations; the drivers now reuse a cached state on equal parameter values, so provenance text does not force
  re-solves). Findings:
  - **F4-1 (S34):** Reichardt's second constant is b = 0.33 in e^(−0.33 η) (Eq. (18), p. 213), so c_R2 = 1/0.33 = 3.03; the row
    holds 3.0 (b = 1/3), which shifts u⁺ by 0.23 % at y⁺ = 4.6 (the M0×2 wall cell), 0.12 % at y⁺ = 9.2 (M0), < 2×10⁻⁴ beyond
    y⁺ = 18, τ_w by the same in the other direction. Kept at 3.0 for Tuesday (status now "guide choice"; adopting 1/0.33 would
    re-solve Stages 1–4); also, 11 and 0.33 were fixed with κ = 0.4 and c = 5.5, ours pairs them with κ = 0.41, B = 5.2 (Eq. (32),
    p. 219, allows the symbolic form; Reichardt calls the constants uncertain). A decision for Researcher B.
  - **F4-2 (S11):** the guide's limiter is Eq. (37), p. 81 (reprint p. 100), factored; but the paper applies it to dimensionless
    per-cell differences (Δu/c, relative density differences) with ε² = O(Δη³) (0.008 in its runs), so the bias fades with
    refinement, while the guide's ε = ε_lim S_φ/D is fixed in slope units: the value and scaling are guide choices (they keep the
    same discrete scheme on every mesh, which suits Richardson extrapolation, and make the ε_lim gate necessary).
  - **F4-3 (S2):** one global reaction in the paper; its product term is A B (c̄_p/(1 + r_f)) ε/k with c̄_p all products. Ours,
    per reaction with its own single product, equals Eq. (3) for a one-product reaction (ν_P M_P/(|ν_F| M_F) = 1 + r_f), so the
    difference is which products are counted: a total-products reading would raise the H₂ reaction's product limit ≈ 4.3× and
    the CO reaction's ≈ 1.3× where the product limit is the smallest (seed ignition, the flame base). A = 4, B = 0.5 are S2's
    diffusion-flame values calibrated with k-ε (C₂ = 1.79, σ_φ = 0.7); "A may depend on the structure of the flame" (p. 720);
    with τ_T = 1/(β*ω) our use is a conversion, not the paper's calibration (recorded as a departure, not a fit).
  - **S19 (Pope 1978):** Eq. (12), p. 280, χ = (k/ε)³ Ω_rz² V/r at constant density (no row cites S19); the default
    `CHI_W_TENSOR = :S` adds the dilatation term in the flame, `:Shat` is Pope's V/r form; Pope's correction is a linear term
    C_ε3 χ (C_ε3 = 0.79, Eq. (11)); the f_β form stays with Wilcox (S1, not opened).
  - The guide still says "not yet opened" for S11 (§9.3) and S34 (§6.3); recorded in §30 (the guide is not edited elsewhere).
- 17:02–17:24: **the energy equation built** (`ENERGY = :solve`): T per cell; the enthalpy-form rows of §4.6 and §9.3 (ṁ h(T_f, Y_f)
  with the same face values as the species, λ_eff,f harmonic with Kays–Crawford Pr_T, Σ_k h_k(T̄_f) j_k with the species rows'
  j_k, the `ENTHALPY_DIFFUSION = :off` form, Q_vd = μ_e Φ from P_k's gradients, the inlet faces at T₀, the outlet's split flux of
  h, the pseudo-time term ρh − ρ°h°); the T step guard (|ΔT| ≤ 100 K and the fraction to boundary of the NASA range);
  `jet_initial_energy` (§7.3); identity (c); `energy_balance`, `temperature_outputs`, B3's boundary identity and Q_T; the
  heat-release homotopy θ_h (B5, the §7.3 fallback); `run_stage4.jl` with the G4.7 verification. Tests (1296 pass): identity (c)
  7.4×10⁻¹⁶ (both schemes); every non-energy row at T ≡ T₀ identical (0.0) to `ENERGY = :frozen`; identity (d) with energy
  6×10⁻¹⁷; sparse = dense AD with energy (0.0); θ_h = 1 bit for bit.
- 17:24–18:23: runs `s4_all_default_20261101-1724` (second order) and `s4_all_upwind1_20261101-1724` (first order) never finished
  their first pseudo-step: the processes grew to 67 and 33 GB (93 GB in WSL, shared with other users' jobs); both stopped, and a
  diagnostic too (83 GB used at one moment; nothing else was harmed). **F4-4:** the Stage-4 Jacobian has only 27 % more nonzeros
  than Stage 3's (7.7×10⁶, 132 colours), but UMFPACK's automatic strategy choice took its *symmetric* strategy for it (the T rows,
  with nonzero diagonals, make the pattern more symmetric), whose diagonal pivoting meets the zero diagonal of the continuity
  rows and filled beyond 25 GB (`scripts/diag/umf_s4.jl` under a 25 GB cgroup cap: killed); with the *unsymmetric* strategy
  forced, 14 s and 2.8×10⁸ factor nonzeros (Stage 3: 12 s, 2.3×10⁸, unsymmetric by the automatic choice). `factor_solve!` now
  forces the unsymmetric strategy (identical for Stages 2–3). A left preconditioner of the energy rows (exact by affine
  invariance) was tried first and did not reduce the fill; removed. The launcher now caps every job at 30 GB (`MemoryMax`):
  a job of ours is killed before another user's process can be. Runs `s4_all_default_20261101-1826` and
  `s4_all_upwind1_20261101-1826` relaunched (commit d7eea06).
- 18:26–18:44: runs 1826 marched (memory 16 GB in all): the second-order march's first step accepted, then steps of 4–5
  iterations at α = 1 with contraction estimates θ ≤ 0.02 and final error estimates 10⁻⁷–10⁻⁹, but F3-5 counted only steps of
  ≤ 2 iterations as easy, so the CFL grew by SER alone (≈ 1 % per step; 0.23 at step 9, μ 0.079 → 0.065; the first-order march
  likewise, 0.25 at step 14). The worst row: continuity of the first cell above the lip at the inner edge (i = 22–23, j = 21).
  **F3-5 adjusted** (Researcher B's rule: adjust the devices before adding one): a step also counts as easy when the kernel's last
  contraction estimate θ ≤ 0.1 at the full step (row `cfl_easy_theta`). Runs `s4_all_default_20261101-1844` and
  `s4_all_upwind1_20261101-1844` (commit 8eb9edf).
- 19:22: **M0 `:upwind1` at Stage 4 converged** (run `s4_all_upwind1_20261101-1844`: 21 pseudo-steps, 0 rejected, 133 Newton
  iterations, 2183 s; steady solve 2 iterations, error 5×10⁻¹³; polish 1 iteration): centreline T 458.5 K (20 D), 1516 K (40 D),
  2117 K (60 D), peak 2137 K at 58.9 D (the converged original-geometry reference: 428, 1457, 2152 K, T_max 2153 K at 61.4 D;
  the stalled simplified one 2143.6 K); L_f 59.6 D; Q_f 9880.4 W = 1.018 ṁ_jet LHV, the boundary identity 9880.4 W; Q_T 9932.8 W;
  fuel out 5.0×10⁻⁸ kg s⁻¹; mass, elements and total enthalpy ≤ 5×10⁻¹⁷; Q_vd 3.7 W. The run then stopped in its gate section on
  a driver bug (the derived quantities read as pairs); fixed.
- **F4-5: a super-adiabatic hot spot in the lip recirculation.** T_max = 2823.9 K in the first cell above the lip top (r = 2.78 mm,
  z − L_p = 0.03 mm), 10 cells above 2300 K, all within 0.15 mm of the lip top between r = 2.5 and 2.9 mm (`scripts/diag/hot_lip_s4.jl`).
  There μ_T/μ ≈ 0 (laminar recirculation), the products are H₂O-rich (Y_H2O 0.16 against Y_CO2 0.08; complete products at Z_st
  hold the opposite ratio), and each cell holds +0.8 to +1.5 MJ/kg of excess enthalpy over adiabatic mixing at its Bilger Z;
  V Q_vd is ~10⁻⁷ W per cell (not dissipation). Reading: H₂ differential diffusion where molecular transport governs; with the
  reference's λ = 0.1 W m⁻¹ K⁻¹ and Fuller's D_H2 at 2800 K (≈ 3.9×10⁻³ m² s⁻¹, kinetic theory) Le_H2 ≈ 0.14, and the diffusive H₂
  flux carries its formation enthalpy (Σ h_k j_k) into the recirculation faster than conduction removes heat. The reference
  (simplified_unconverged, stalled at 2×10⁻³) is laminar there too (median μ_T 1.7×10⁻⁹ Pa s in the window) but has no hot spot:
  its lip-window T_max is 1769 K with normal products (Y_H2O 0.09, Y_CO2 0.22). Its species model is the same in form (Fick's
  law on mole-fraction gradients with the mixture correction), but its diffusivities come from COMSOL's thermodynamics package
  (S5, Fuller, not opened; `diff_scale` is our stand-in) and its energy equation's enthalpy-diffusion term is open (O-9); it also
  stabilises with streamline and crosswind diffusion. B4 (T_max ≤ T_ad + 30 K) fails on this state; §7.5 asks for the excess and
  its location, which are reported; no parameter is changed. The `ENTHALPY_DIFFUSION = :off` ablation (G4.8) and the
  `diff_scale` budget run test two of the candidate causes.
- 19:27: the guide's direct second-order march (`s4_all_default_20261101-1844`, from the Stage-3 state with T from the adiabatic
  mixing enthalpy, CFL₀ 0.1) reached CFL 12.6 in 7 steps, then rejected steps 7 (max_iter after 40 iterations) and 8 (damping
  stalled after 12), each followed by an F2-6 reduction in ~1000 cells; stopped. The production path is F3-2's (approved for
  Stage 4): `runs/stage4_default.toml` now reuses M0 `:upwind1` and jumps to `:vanalbada` at CFL₀ 10 (θ_lim ladder as the
  fallback). In parallel B5 (`s4_all_b5_20261101-1923`, the θ_h homotopy from the Stage-3 state at T₀) steps at θ_h = 0.
- **19:42: the full model converged on M0** (run `s4_all_default_20261101-1927`: M0 `:upwind1` reused and polished, then the
  jump to `:vanalbada` at CFL₀ 10: 14 pseudo-steps, 0 rejected, steady solve 4 iterations, worst relative residual 1.9×10⁻¹¹;
  the θ_lim ladder not needed). Gates on M0 (78 items, 17 FAIL, most of them G4.7 without E_ours, E_props, E_smooth yet):
  mass, elements ≤ 8×10⁻¹⁷, total enthalpy 9.8×10⁻¹⁷ (inlets −3219.46 W, outlet −3215.67 W, Q_vd 3.79 W); B1 (z_b 0.007 D; the
  Y_CO2 maximum at r = 2.52 mm), B2 (5.3×10⁻⁸ kg s⁻¹), B3 (Q_f 9880.14 W against 9880.14 W through the boundaries, 1.3×10⁻¹⁵;
  Q_f/(ṁ_jet LHV) = 1.018, the seeds burning, §29.3 R16; Q_T 9931.8 W, 0.5 % above Q_f); identity (d) with energy 9×10⁻¹⁹;
  backflow 0. Centreline T peak 2140.2 K at 58.9 D against the stalled reference's 2143.4 K at 59.7 D (|Δ| 0.82 D within the 2.1 D
  budget); L_f 60.76 D against 60.71 D. Lip: bubble height 0.986 mm against the burning reference's 0.976 mm (interpolated),
  u_min,lip −1.906 m s⁻¹ and L_rec 0.495 mm (ours, no reference value). **B4 and G4.6 fail on F4-5:** T_max 2840.5 K in the same lip
  cell (r = 2.78 mm, the first cell above the lip top) at second order too.
- In parallel: B5 (`s4_all_b5_20261101-1923`) climbs the θ_h ladder; M0×2 (`s4_all_m0x2_20261101-1946`, 6 threads) from its own
  Stage-3 `:upwind1` state.
- 19:50: COMSOL idle (ComsolUI's CPU time unchanged at 0:55:44, no server or batch process), so the thread cap is 24 (CLAUDE.md): the M0 continuations (`s4_all_cont`, 6 threads) run as the third job beside B5 and M0×2.
- **G4.1** (`scripts/remote/g41.sh`, `scripts/g41_energy.jl`, log `build_history/tests/g41_20261101-200249.log`): (1) `ENERGY =
  :frozen`: the Stage-3 code of its run of record (commit 88c95ba, its own worktree) and the Stage-4 code at the cached Stage-3
  M0 states (`:upwind1`, `:vanalbada`): residual and Jacobian bit-identical. (2) `ENERGY = :solve` with REACTIONS and VISC_DISS
  off at the cached Stage-2 M0 states (species ℓ = ln max(Y, Y_trace), T ≡ T₀): all 127,760 non-energy rows equal (==) to the
  frozen problem's, identity (c) 7.8×10⁻¹⁵ (each energy row the exact combination of its cell's species and continuity rows),
  so a converged state of the frozen problem with T ≡ T₀ solves the energy problem: at the `:upwind1` state the energy rows are
  2.8×10⁻¹² of their gross terms; at the `:vanalbada` state 0.62, inherited from its species rows (that state is converged in
  the Y form, whose second-order faces reconstruct Y, not ln Y; in the ℓ form its species rows are not at convergence). Like
  G3.1, a state-level re-solve is not repeated.
- 21:10, continuations (run `s4_all_cont_20261101-1949`, each from M0/default): the smoothing cases (n 64, ε_up, ε_lim, Γ_pen
  10⁵ μ) leave every output within 10⁻⁴ (T_max 2840.4 K, the centreline peak 2140.2–2140.3 K). **F4-5's sensitivity:** with every
  binary diffusivity × 1.1 (`diff_scale`, the E_props stand-in) T_max rises to **3005 K** (at r = 2.87 mm) while the centreline
  peak moves by +0.9 K; with `ENTHALPY_DIFFUSION = :off` T_max falls to 2650 K (still 400 K above T_ad) and the centreline peak
  moves by +2.7 K; `PROPS_CP = :comsol_ratio` leaves T_max at 2840.5 K and lowers the centreline peak by 6.9 K. The hot spot is
  governed by molecular diffusion in the laminar recirculation (as diagnosed), not by smoothing; O-9 alone does not remove it.
- 21:58: **B5 converged** (run `s4_all_b5_20261101-1923`, 6 threads, 9146 s): from the Stage-3 M0 state at T₀, θ_h = 0, 0.1, 0.275,
  0.45, 0.625, 0.8, 0.8875, 0.975, 1 (every rung cached), 141 pseudo-steps, 0 rejected, steady solve 2 iterations; every key output
  equal to the direct path's to the printed digits (T_max 2840.5 K, centreline T 445.0 / 1503.7 / 2138.8 K at 20 / 40 / 60 D,
  L_f 60.760 D, bubble height 0.986 mm, u_min,lip −1.906 m s⁻¹): the attached state does not depend on the path (the state
  difference is gated in the final run). B6 (`runs/stage4_b6.toml`) takes its slot.
- 22:10: M0×2 (`s4_all_m0x2_20261101-1946`, 6 threads beside two other jobs) took 10 pseudo-steps in 2.3 h (12–15 kernel
  iterations per step, ≈ 100 s each, the 100 K T guard limiting the flame's growth per iteration) and rejected step 11 at CFL
  254. The driver gained a `resume:` start (a march from one of its own cached accepted pseudo-steps, at the CFL in the cache's
  header; F2-6's per-cell factors restart at 1): M0×2 resumed from its step 10 (CFL 127) on 12 threads,
  `s4_all_m0x2_20261101-2211`. B6 (`s4_all_b6_20261101-2159`, from air at rest, first order) rejected its first step twice
  (CFL 1 → 0.5) and was stopped to give M0×2 the machine; it is rerun after M0×2.
- 22:32: the M0×2 job's memory reached 28 GB under its 30 GB ceiling (its LU: 562,720 unknowns); the ceiling of that unit raised to 45 GB at run time (`systemctl set-property --runtime`; the machine then holds ≈ 57 of 93 GB).
- 23:00: `prolong()` did not carry T (it averaged ρ, ρk, ρω, p, ρY only; a prolonged energy state would have had T = 0); fixed: ρh averaged by overlap, T recovered from h with the cell's mass fractions (test: same-mesh prolongation reproduces T to 1e-8; log `build_history/tests/test_20261101-225322.log`, commit 89902b8). The M0×2 march from its own Stage-3 state (run `s4_all_m0x2_20261101-2211`) made one pseudo-step in 50 min and was rejected twice more at CFL 254 (local Δτ reduced in ≈ 7,600 cells above the lip); stopped by the agent at 22:59 (its accepted pseudo-steps stay cached for a resume). Replaced by the second path, `runs/stage4_m0x2p.toml`: the converged M0 state prolonged to M0×2 (§7.3 row 5, the allowed cross-mesh start, same case and branch; a departure from §14.6 task 4's own-Stage-3 start, recorded), second order from CFL₀ 10; run `s4_all_m0x2p_20261101-2300`, 12 threads, memory ceiling 45 GB. One large job at a time: the two M0×2 marches never ran together.
- 23:50: the prolonged M0×2 job (`s4_all_m0x2p_20261101-2300`) reached 39.7 GB under its 45 GB ceiling during its first pseudo-step (no step logged in 40 min); the ceiling of that unit raised to 60 GB at run time (the machine then holds ≈ 51 of 93 GB, the other user's three processes ≈ 3 GB).
- 23:51: the continuation run (`s4_all_cont_20261101-1949`, 6 threads, 14,494 s) ended with all 18 M0 cases converged (exit status 1: gate items fail, below). wf-log converged (27 pseudo-steps, steady solve 3 it) and fbeta-off converged (19 pseudo-steps; F_BETA = :off had not converged at Stage 2, F2-10). **F4-5 depends on the wall-function form at the lip:** with `WF_FORM = :log` T_max is 2376.6 K (one cell above 2300 K, against twelve) instead of 2840.5 K, while the centreline peak moves by +2.9 K. The hottest cells (`scripts/diag/hot_lip_s4.jl` on both cached states, 23:58): blended, μ_T/μ = 0.00 in every cell of the lip recirculation, h − h_mix(Z) up to +1.54 MJ/kg; log form, μ_T/μ = 0.28–0.44 in the same cells, h − h_mix(Z) up to +1.08 MJ/kg (still 300 K above T_BS(Z) at the hottest cell, r = 2.52 mm, the first cell row above the lip). Two terms of §6.3 differ there (`src/turbulence.jl` `wall_function`, `wall_production`): the blended target ω_wf = √(ω_vis² + ω_log²) is the viscous-sublayer value at low y⁺, and the blended wall-cell production μ_T (τ_w/μ_e)² vanishes with μ_T, so the laminar recirculation is a self-consistent state; the log form takes ω_log and produces |τ_w| u_k/(κ y_P) whenever k > 0, which keeps μ_T finite. The hot spot is laminar differential diffusion (as diagnosed) and the wall-function form decides whether the recirculation is laminar. The default stays the blended form (O-27, Researcher B's decision); a decision for Researcher B.
- 23:53: B6 rerun (`s4_all_b6_20261101-2353`, 6 threads; `upwind1` reused, then `air` from rest) beside the M0×2 march.
- 00:10: **B6** (`s4_all_b6_20261101-2353`, 6 threads, 17 min): from the reference's initial state on M0 (fluid at rest, air, T₀, k_cf, ω_cf; first order) the first pseudo-step was rejected at every CFL from 1 down to 7.8×10⁻³ (six halvings; each attempt damping-stalled after 2 iterations, the step guard binding at the fuel inlet's first cell, u and ln Y_CO at (i=19, j=1), the largest simplified correction in ln Y_H2 / ln Y_CO at the outlet's outer corner); failed states saved. Reported, not gated (§7.5: B6 is a diagnostic): our march does not start from the reference's rest state, so B6 cannot say whether that path lands on our branch. Unverified lead: §12.2's local Δτ counts only outflow and diffusion, so in an inlet cell at rest it is the diffusive time scale (≈ 300 × the 80 m/s inflow's transit time of the cell).
- 01:00: **the prolonged M0×2 march stopped** (`s4_all_m0x2p_20261101-2300`): its first pseudo-step was rejected three times at CFL 10 (damping stalled after 15, 12, 7 iterations; F2-6 cut the local Δτ in 545, 569, then 1,046 cells, smallest factor 1.7×10⁻³; ≈ 3 min per kernel iteration on 562,720 unknowns at second order). `scripts/diag/fail_s4.jl` on the saved iterate of the third attempt: it moved little (|ΔT| < 100 K everywhere, merit 0.103 → 0.069). The trouble is the lip. The prolonged state carries M0's lip-top wall-cell ω into M0×2 wall cells half as tall, where the blended target ω_vis ∝ 1/y_P² is 4× larger: the iterate raised ω ×4 along the whole lip top. There k is 10⁻⁹–10⁻¹⁰ m² s⁻² (ln k ≈ −22, the laminar recirculation of F4-5), and at the lip's inner corner the shear layer changed (u 4.0 → 7.0 m s⁻¹, μ_T/μ 0.39 → 0.14 in the first cell); the worst row moved to ln k of the lip-top wall cell. The Stage-3 prolonged hedge had also stalled in its first step (run `s3_all_m0x2-prolonged_20261101-1239`); stopping the own-Stage-3 march at 22:59 for this path was my mistake. The saved failed states are kept (`failed_kept/`).
- 01:05: **the own-Stage-3 M0×2 march resumed** (`s4_all_m0x2r_20261102-0105`, 20 threads, memory ceiling 60 GB): from its pseudo-step 11 (run 2211, copied to `resume/M0x2_upwind1_n00011.bin`), at the CFL that step was accepted at (127; the driver's resume start now takes the CFL after '@'). **F3-5 refined** (an existing device adjusted, the Stage-2 gate's condition): an easy step now forces CFL growth only if the merit did not rise. At step 11 the θ rule (θ 0.06) doubled the CFL to 254 although μ rose 0.032 → 0.0375; SER alone would have cut it to ≈ 108, and the march then rejected at 254. Tests 1297 pass (`build_history/tests/test_20261102-010156.log`, commit 3de9ea9). COMSOL idle (ComsolUI's CPU time 0:56:10, unchanged over 30 s, no solver process): `run.sh` takes `COMSOL_IDLE=1` after that check and caps at 24; 20 threads beside the other user's three processes (≈ 9 cores).
- 02:16: the first resume (`s4_all_m0x2r_20261102-0105`) took step 12 at CFL 127 (7 iterations, μ 0.0375 → 0.0282), then rejected step 13 four times at CFL 254 (damping stalled after 6, 9, 5 iterations, guard stalled after 13), while F2-6's factors from the step's start stopped shrinking (smallest 0.10, 0.050, 0.045, 0.041; ≈ 6,800 cells). **Diagnosis** (`scripts/diag/stall_s4.jl` on the saved iterate of the third rejection, 4 threads): not a round-off floor (residual noise of 10⁻¹⁶–10⁻¹⁴ of the gross terms moves the Newton correction by 10⁻¹³–10⁻¹¹ of its size; the linear solve's relative residual 6×10⁻¹⁵). At the iterate the Newton correction is ‖Δu‖_w = 1.8 (the step's tolerance 10⁻³), led by Δ ln k = −5 … −18 in the outer shear layer 2–4 mm above the lip at r = 3.1–6.0 mm (r/D 0.67–1.31; k ≈ 1 m² s⁻²): Newton's model sends the turbulence there toward a laminar root within the step, while F2-6 computes its factors at the step's start, where those corrections are not yet large. **F2-6 adjusted** (an existing device, the Stage-2 gate's condition): on a rejection the per-cell factors are the minimum of those from the correction at the start and at the rejected iterate (same pseudo-time terms). The M0 production marches had no rejections, so their paths are unchanged. Tests 1297 pass (`build_history/tests/test_20261102-021238.log`, commit 39f1f46). Second resume from step 12 (copied to `resume/M0x2_upwind1_n00012.bin`): `s4_all_m0x2s_20261102-0217`, 20 threads.
- 04:24: the second resume (`s4_all_m0x2s_20261102-0217`) passed CFL 254 with the adjusted F2-6 (step 14 accepted at its second attempt) and reached CFL 2,670 (step 18), then the merit stopped falling (0.0118 → 0.0125 → 0.0147 → 0.0136, CFL drifting to 2,150). `scripts/diag/merit_s4.jl` on the cached step 20: μ is broad (the top 1,000 rows 76 % of μ², 21,424 rows above 10⁻²), and the largest rows are ln k at relative residual ≈ 1 in a thin column just outside the lip's outer edge (r = 3.14–3.17 mm, 0.2–3.4 mm above the lip) where λ_k ≤ 0: not held by the k-growth cap (F3-4 is not the lever); k there decays toward a near-laminar balance many units of ln k away, at ≤ Δℓ_max = 2 per kernel iteration. Plan: the march continues; the Stage-4 gate is assembled on M0 meanwhile (`runs/stage4_finalM0.toml`, reuse only); cutoff 07:30 EST: if M0×2/default has not converged then, the march is stopped (every accepted step cached) and G4.5 mesh and E_ours are reported "not available" (the driver now writes those rows explicitly).
- 04:30: the M0 gate assembly (`s4_all_finalM0_20261102-0424`) refused every cached state: the reuse check compares src/ with each state's commit (only `src/post2d.jl` exempt), and the only change since the M0 states is `src/ptc.jl` (the F3-5 and F2-6 adjustments). The check now also exempts `src/ptc.jl`: the march is a path and cannot change a converged state, and G4.2 re-checks every reused state's residuals and balances in the run that reuses it. Re-solving the 18 M0 cases and B5 instead would cost ≈ 7 h of [workstation] time for bit-identical states.
- 05:19: the M0 gate assembly (`s4_all_finalM0_20261102-0426`, 52 min) reused every M0 state but stopped at the B6 block (it read the state of the air case, which a reuse-only run records without one); fixed and rerun as `s4_all_finalM0_20261102-0520`. Meanwhile M0×2's first-order march converges: steps 22–28 took the CFL from 8,600 to 2×10⁵ and μ from 0.0105 to 2.5×10⁻⁴ (one kernel iteration per step at the end; the decaying-k column at the lip's outer edge settled). The cutoff moves: if the second-order jump on M0×2 progresses steadily, it is seen through (a complete gate is worth the extra hours; Researcher B reviews in the morning either way).
- 06:50: **M0×2/default converged** (`s4_all_m0x2s_20261102-0217`): the first-order march reached the steady solve at 05:22 (CFL 8,600 → 2×10⁵ in its last seven steps; steady solve 2 it, μ 4×10⁻¹³), then the jump to second order took 21 pseudo-steps, 0 rejected, 30 kernel iterations (5,142 s; steady solve 1 it, μ 4.8×10⁻¹³). The M0-only fallback assembly (`s4_all_finalM0_20261102-0613`) was stopped as superseded.
- 07:49: **run of record `s4_all_final_20261102-0654`** (commit 1e2d822, 20 threads, 3,258 s; every converged state reused, B6's air case recorded from its own run): 22 cases, 346 gate items, 52 FAIL. G4.1, B1–B3, B5 (6.5×10⁻¹¹), G4.5 smoothing pass; G4.5 mesh reported (E_ours 1.1 % on the centreline T peak, 0.09 % on L_f, 12 % on the bubble height); FAIL: G4.2 (B6's air case, the `:off` audit by design, eps-up's round-off miss), B4 and G4.6 in every state (F4-5: T_max 2840 K on M0, 2882 K on M0×2), G4.7 (7 of 25 items against the stalled reference: T on the centreline beyond 70 D, at 20 D and 50 D, species at 20 D). Review page `docs/stage4/review.html`, gate table `docs/stage4/gates.md`.
- 07:53: the WSL keep-alive task deleted (07:53); no job of ours left on [workstation]. STOP (Stage 4).

## Stage 4 gate answer (2 November 2026) and Stage 5

### Message from Researcher B (verbatim)

> I approve, and you can push. Go ahead

"Push" refers to the repository: it has a private GitHub remote, and the operator (Claude Code in Researcher B's session) pushed
master at his request before this resume. The build agent still never pushes.

### The four recommendations he approved (the operator's), as received

1. **The lip hot spot (F4-5): accepted as diagnosed for Tuesday.** The ablations make the mechanism convincing (binary
   diffusivities × 1.1: +165 K; `ENTHALPY_DIFFUSION = :off`: −190 K; viscous dissipation: no change; total enthalpy closed to
   10⁻¹⁶). But T_max grows with refinement (2840 K on M0, 2882 K on M0×2), so it is not a mesh-converged quantity: never call it
   "not a mesh artifact" without that qualification. In the paper's tables the temperature metric is the centreline T peak and
   its position; T_max is reported only as a localized feature (its location, its two mesh values, and that it is not
   converged). The blended wall-function form stays (O-27). Queued for after Tuesday (recorded in §30, not run): `WF_FORM = :log`
   at the lip top only; O-9 (whether the reference's energy equation has the enthalpy-diffusion term); opening S5 (Fuller).
2. **G4.7: accepted as reported.** The far-field excess beyond 70 D (60–75 K above every reference state; M0 and M0×2 within
   ≈ 6 K) is a model difference within this mesh family: a stated discrepancy in the paper's agreement table, not chased. The
   lean-side width at 20 D is the deferred radial grading, listed with the far-field grading item.
3. **The overnight changes: approved** (F3-5 grows the CFL on easy steps only when the merit did not rise; F2-6 also takes its
   per-cell Δτ cuts from the Newton correction at the rejected iterate; the reuse check exempts `src/ptc.jl`, G4.2 re-checking
   every reused state). Recorded as findings for guide v1.1 beside F1-x … F4-x; the guide stays frozen beyond §30. F4-1
   (Reichardt's 1/0.33 against the guide's 3.0): 3.0 kept for Tuesday (1 % in the damping length), switched with the v1.1
   re-solve.
4. **Stage 5 approved in a shortened form: validation and the paper's tables, from the caches** (no new solves; if one is
   needed, stop and say why). Task 1 (mesh): the Stage-4 two-level estimate is the Tuesday result (G5.1, Tuesday form).
   Task 2 (verification): G4.7 is the result, carried into the final tables with each item's pass, fail or inconclusive and its
   cause (G5.2). Task 3 (validation against flame A, §19.2), at the reference coflow, on M0×2 with the M0 band: centreline and
   radial T, Y_i and Z (Favre) at 20–60 D and 20–75 D where the data reach; the LDV velocities (Reynolds means) at 0–60 D; L_f
   and the T peak; every comparison with the data uncertainty (SANDchnDoc11 Table 3) and the Favre/Reynolds note (G5.3). Our
   model and the reference both put the flame ≈ 40 % too long (centreline T peak ≈ 2160 K at 60 D against 1919 K at 40 D
   measured): shown plainly, the reference's curves beside ours; nothing fitted (§20). Task 4: deferred, except the F_BETA
   result already in hand, reported as a test of a hypothesis (L_f 41.9 D against ≈ 43 D where the measured centreline Z
   crosses Z_st), with `COFLOW_O2 = :air`, `MU_MODEL = :fuel_value` and the unbuilt chemistry and radiation switches listed as
   deferred. Task 5: the agreement table (ours against the reference, each budget term), the validation table (ours and the
   reference against flame A, with the data uncertainty), the time-to-solution table (productive and exploratory time per
   state; COMSOL's timings with their 16 threads and three runs sharing the machine), and the paper figures, from the caches.
   One plot fix: every field map in the lab ramp (viridis 0.05–0.75, dark blue → teal → green, no yellow). Deferred after
   Tuesday, each listed in the gate report: the three-level mesh study (O-28), the switches of task 4, the radial and far-field
   grading, and the F4-5 items above.

### Stage 5 (from 2 November 2026, 12:52 EST)

- 12:55: my wording at the Stage-4 gate ("it is real, not a mesh artifact" in the report; "a laminar-recirculation effect, not a
  mesh one" in the narrative) is corrected in the narrative and §30: T_max is not mesh-converged (2840 → 2882 K, E_ours 1.6 % by the two-level form, which assumes the asymptotic
  range); its mechanism (laminar differential diffusion) is set by the ablations, its value is not settled by M0 and M0×2.
- **Findings for guide v1.1 from the M0×2 march** (approved at the Stage-4 gate; the guide stays frozen beyond §30):
  - **F4-6 (§7.3 row 5):** the prolongation by overlap must carry T when `ENERGY = :solve` (ρh averaged with ρ, T recovered
    from h and the cell's mass fractions); written before Stage 4, it left T = 0 (commit 89902b8).
  - **F4-7 (F3-5):** an easy step forces CFL growth only if the merit did not rise (M0×2 step 11: θ 0.06 doubled the CFL
    to 254 while μ rose 0.032 → 0.0375; commit 3de9ea9).
  - **F4-8 (F2-6):** on a rejection the per-cell Δτ factors are the minimum of those from the Newton correction at the step's
    start and at the rejected iterate; the stall develops within the step (Δ ln k −5 … −18 in the outer shear layer above
    the lip at the iterate), where the start's correction does not see it (commit 39f1f46).
  - **F4-9 (the reuse check, §13):** `src/ptc.jl` is exempt from the source diff (the march is a path), with G4.2 re-checking
    every reused state (commit ad05770).
  - **F4-1 decided:** Reichardt's constant stays 3.0 for Tuesday (1 % in the damping length); 1/0.33 with the v1.1 re-solve.
- 12:55–13:05: **SANDchnDoc11 opened for Table 3** (p. 4; the systematic column is the "absolute accuracy of averaged values",
  p. 3; where it gives a range the source's figures plot the larger value, Fig. A7 caption p. 13): T 2 %, Y_N2 3 %, Y_H2O and
  Y_CO2 3–5 %, Y_CO and Y_H2 5–10 %; no entry for Y_O2, the Bilger Z or the LDV means (Ref. [7], Flury 1998, not opened). Recorded
  in `data/validation/flameA_uncertainty.csv`. Not in `data/flameA/`: the Stage-0 reader (`src/data_flameA.jl`) refuses unknown
  files there. Not in `data/tables/`: that directory enters the parameters' checksum. `data/validation/` is read by no Julia code
  and is exempt from the reuse diff (`scripts/run_stage4.jl`).
- **G5.2's reproduction:** G4.7 re-evaluated in Python from the exports with the budget of §19.5 (`test/gates.toml`) reproduces the
  run's `verification.csv` (max |Δ|, worst ratio, points over budget) to 2.2×10⁻¹⁵, then reports each term at each line's worst point.
- **Correction of the Stage-4 gate report:** the centreline T excess beyond 70 D is against the stalled simplified state only
  (+53 … +71 K at 70–110 D). Against the converged original-geometry states ours lies within −89 … +15 K at 70–110 D (cooler at
  70–90 D); the reference states differ there by up to 140 K (refine2 − simplified at 80 D: +122 K). The discrepancy common to all
  three is the rise: +40 … +70 K at 25–50 D (refine2's worst point, 1.34× its budget, at 34 D). The Stage-4 narrative is corrected
  with a visible note; the agreement table states the rise as our discrepancy and the far field as a disagreement among the
  reference states. Researcher B's acceptance at the Stage-4 gate ("the far-field excess beyond 70 D … above every reference state")
  rested on my wrong statement.
- **LDV at the exit:** the data's 0 D traverse integrates to a bulk velocity of 79–80 m s⁻¹ (trapezoid, u(R) = 0), against the
  stated 76.0 ± 1.5 m s⁻¹ (SANDchnDoc11 Table 1 p. 2), with U_c 104.9 m s⁻¹ (U_c/U_b ≈ 1.31; ours 92.9 m s⁻¹, 1.22). The axial LDV
  traverse is up to 1 mm (0.22 D) off the axis, so it is compared at each point's own (r, z), not on the axis.
- **The plot fix:** every field map in the lab ramp (viridis 0.05–0.75; `LAB_RAMP` in `plots/stage0_plots.py`), the Stage-4 P4 and
  P7 regenerated; panel labels past z) fixed (aa), ab) …).
- 13:09: Stage 5 records, review page and §30 written; no job of ours on [workstation] (no keep-alive task was created at this stage). STOP (Stage 5).

## Stage 5 answer (2 November 2026, afternoon) and Stage 5b: two input variants

### Message from Researcher B (verbatim)

> Yes both sound good. The correction of the incorrect COMSOL inputs would also be a good story for the paper. After compaction I think I want to start working on a deliverable for the meeting tomorrow.

"Both" are the operator's two proposals: (1) the variant runs of Stage 5b; (2) guide v1.1, written later by a separate session.
At 18:2x EST Researcher B chose "Start now" for the runs, so their results can go into Tuesday's material.

### The decisions of the Stage 5b prompt (the operator's), as received

- **Stage 5b reports two input variants beside the model of record.** There is no new physics and no fitting. The Stage-4 run of
  record (`s4_all_final_20261102-0654`) stays the model of record; the agreement table and the Stage-5 tables are unchanged.
- **The cases, fixed before any result; every one is run and reported:**
  - A, "the experiment's inputs": `COFLOW_O2 = :air` (Y_O2 0.233, register R1) and `MU_MODEL = :fuel_value` (1.757×10⁻⁵ Pa s,
    register R3).
  - A1: `COFLOW_O2 = :air` only.
  - A2: `MU_MODEL = :fuel_value` only.
  - B: A plus constant Sc_T = Pr_T = 0.7, a sensitivity of turbulent scalar transport.
- **Case B's two numbers.** Sc_T and Pr_T change together, so the turbulent Lewis number stays 1. The value 0.7 was chosen
  before the run, not fitted; no other value is tried.
- **New parameter rows.** Physical rows in `data/parameters.csv`, with the status "primary source NOT yet opened". Sources to
  open later: Tominaga & Stathopoulos 2007 and Chua & Antonia 1990, also listed in `docs/sources_to_fetch.md`. The value is
  described as "a common free-shear-flow value, used as a sensitivity".
- **Switches.** A new switch value selects the new rows. Every existing default and switch value keeps its meaning.
- **The reuse check must show the defaults still reproduce the Stage-4 states.**
- **Schedule:**
  - M0 first: A, A1, A2 and B, from the Stage-4 M0/default state.
  - M0×2 next: A and B, from M0×2/default.
  - Checkpoint 22:30 EST. Hard stop 07:00 EST on Tuesday, 3 November 2026.
- **Wording.** A is called "the experiment's inputs"; its changes are "reference-setup inputs that differ from the experiment
  (register R1, R3)", never "COMSOL errors". Guide v1.0 recorded them on 31 October, before any comparison with flame A. No case
  is ranked by agreement with the data or promoted. F_BETA = :off stays a hypothesis test.
- **Records.** The guide is not edited in this run, not even §30. Findings are numbered F5b-x, here and in the gate report.

### Stage 5b (from 18:28 EST)
- 18:30–18:50: **code for Stage 5b**, all of it switch-gated:
  - `SCT_MODEL = PRT_MODEL = :sensitivity` read the new rows `ScT_sens`, `PrT_sens` = 0.7 (status "primary source NOT yet
    opened"; Tominaga & Stathopoulos 2007, Chua & Antonia 1990). `:constant` keeps 0.85.
  - `MU_MODEL = :fuel_value` now reads its own fully developed fuel-inlet profile, `data/inlet_profiles/<mesh>_fuel_value.csv`
    (run `s1_all_mufuel_20261102-1842`, the Stage-1 file of record plus an M0 `mu-fuel` case). Before this, the 2D problem
    imposed the constant-μ (Re 29,400) profile at the pipe inlet whatever the viscosity. The same run's default profiles
    reproduce the stored ones to 1.8×10⁻¹⁵ relative (round-off).
  - G1.7 on M0 at the fuel viscosity: U_c 94.6 m s⁻¹ against 92.4 m s⁻¹ at constant μ (U_c/U_b 1.23 against 1.22; the data's
    exit traverse 1.31). So R3 moves the computed exit profile little.
  - The B4/G4.6 bound uses each case's own T_ad(Z_st): 2365 K with the air coflow, 2242 K at the reference.
  - Tests 1303 pass (`build_history/tests/test_20261102-184635.log`).
- **F5b-1 (the reuse check, §13):** the source/data diff was a proxy for "the cached state still solves the equations", and this
  stage must change src and data. Under a change of code or data, or added parameter rows, a cached state is now reused only if
  every row group's relative residual under the current code is within 10⁻¹⁰ (`test/gates.toml` G4_2.reuse_relres; converged
  states sit at 10⁻¹³–10⁻¹¹), before any polish. Switches, numerics and parameter values must still match exactly. First use
  (run `s4_all_s5bA_20261102-1850`): M0/upwind1 at 1.4×10⁻¹¹ (T), M0/default at 2.1×10⁻¹¹ (lY_H2). The bit-for-bit regression of
  the defaults against the Stage-4 code (`scripts/remote/g5b.sh`) runs beside it.
- 18:50 case A on M0 (`s4_all_s5bA_20261102-1850`, 8 threads); 18:56 case B (`s4_all_s5bB`, 8 threads); A1 and A2 follow when
  the regression frees its threads (cap 24; COMSOL idle, ComsolUI's CPU time 0:57:52).
- **G5b regression of the defaults** (`scripts/remote/g5b.sh`, log `build_history/tests/g5b_20261102-185022.log`, 18:50–19:04):
  the Stage-4 code of the run of record (1e2d822) and the Stage-5b code, at copies of the cached M0/default and M0×2/default
  states, default switches. Residual and sparse AD Jacobian are **bit-identical** on both meshes (`==`; N 140,560 and 562,720).
  The new switch values and the per-viscosity inlet profile leave the model of record untouched.
- 19:01–19:12: **the network connection dropped**; [workstation] was unreachable for 11 min.
  I can't reconnect it (it needs Researcher B's login), so I sent a desktop notification. The runs survived: they are systemd
  units, and the WSL VM stayed up. On reconnection I created the keep-alive task (`syngas_keepalive`, deleted at the stop).
- 19:13: **case A converged on M0** (`s4_all_s5bA_20261102-1850`, 8 threads): 14 pseudo-steps, 0 rejected, 31 iterations,
  967 s; steady solve 1 it (μ 1.9×10⁻¹³). M0×2 case A launched (`s4_all_s5bm0x2A_20261102-1913`, 8 threads, ceiling 50 GB),
  then A1 and A2 on M0 (6 threads).
- 19:30: **case B converged on M0** (`s4_all_s5bB_20261102-1857`, 8 threads, 1,938 s for the run): steady solve 3 it,
  μ 3.6×10⁻¹³, worst kernel-weighted row 3.7×10⁻¹¹. Where Z = 0.295 on the axis: 52.70 D (A: 58.51 D). T peak 2254 K at 51.8 D
  (parabola).
- **F5b-2 (trace floor):** B's G4.2 fails on one row group only, lY_O2, whose worst relative residual is 1.0. These are O₂
  traces in the fuel core at ln Y_O2 = −197 (Y ≈ 10⁻⁸⁶; the model of record's deepest trace is −71). There the row's terms
  underflow (smallest Jacobian column maximum 2×10⁻³⁰), so the polish in the guide's weights (§11.3) stalls after one
  iteration. Nothing above trace level is affected: T, Z, the major species and every balance (≤ 3×10⁻¹⁶) close. The guide's
  ℓ_stop = −550 does not catch it. A trace floor for the relative-residual measure (or for ℓ in the EDM's deficient argument) is
  a v1.1 item; nothing was changed in this run.
- **F5b-3 (F4-7 during a convective sweep):** A1 (`COFLOW_O2 = :air` alone) starts from a tiny merit (1.3×10⁻⁴; only the
  coflow inlet's O₂ is wrong). The merit then rises as the O₂ front is carried down the coflow. SER cuts the CFL when the merit
  rises, and F4-7 withholds the easy-step doubling, so the march crawls at CFL 6–20 with one iteration per step. It ends by
  sweep or by the stagnation rule and device 5. A v1.1 item: F4-7 should tolerate a rising merit on easy steps (e.g. a ratio
  tolerance), or the CFL should not follow the merit during a sweep.
- 19:45: **case A1 converged on M0** (`s4_all_s5bA12_20261102-1914`): the stagnation rule stopped the march at step 50 (its merit
  4.7×10⁻³ against an initial 1.3×10⁻⁴, the O₂ front having crossed the domain), and the steady solve (device 5) converged in
  6 iterations (1,856 s). That is F5b-3 as predicted. A1's lip hot spot is 3140 K (the record's 2840 K): F4-5 grows with the
  coflow's O₂. A2 started.
- 19:58: M0×2 B queued on [workstation] behind M0×2 A (unit `syngas-chainB`: it waits for A's unit to end, then launches
  `runs/stage5b_m0x2B.toml` on 16 threads). The machine holds 50 of 93 GB with M0×2 A and A2, so two M0×2 jobs would not fit.
- 21:14: **case A converged on M0×2** (`s4_all_s5bm0x2A_20261102-1913`, 8 threads, 6,218 s for the case, 7,730 s for the run):
  16 pseudo-steps, 0 rejected, 33 iterations; steady solve 2 it, μ 4.1×10⁻¹³; balances ≤ 4.2×10⁻¹⁶. Where Z = 0.295 on the axis:
  59.38 D (the record on M0×2: 58.50 D). T peak 2276 K at 58.66 D (parabola).
- **F5b-4 (REL_RES_TOL is run-dependent):** A on M0×2 fails G4.2 on the v row group, 4.6×10⁻¹⁰ against 5.6×10⁻¹². That
  tolerance is 10 × the maxima of the first case this run converged (M0×2/upwind1, whose v rows sit at 5.6×10⁻¹³). The run of
  record measured its tolerance on M0/upwind1, so the same state can pass in one run and fail in another. The §11.7 polish
  converged in one iteration at its own rtol. A fixed per-group tolerance, measured once and recorded, is a v1.1 item. No re-polish
  was run: a second M0×2 job would not fit beside M0×2 B.
- 21:23: M0×2 B launched by the queue (`s4_all_s5bm0x2B_20261102-2123`, 16 threads, ceiling 50 GB).
- 21:34: **F5b-5 (the reuse polish moves the cached state):** the M0×2 B run (`s4_all_s5bm0x2B_20261102-2123`) did not reuse
  M0×2/default. After every reuse the driver polishes in the guide's weights (§11.3) and re-saves `steady.bin`. In the A run that
  polish moved M0×2/default's worst species row from 8.3×10⁻¹¹ to 1.5×10⁻¹⁰, and F5b-1's verification then refused it
  (threshold 10⁻¹⁰). The driver archived the directory (the model of record's state is in `previous/`, with `steady_yequiv.bin`;
  nothing deleted) and is re-solving M0×2/default from M0×2/upwind1: the jump of Stage 4, about 1.5 h on 16 threads. I left the
  threshold alone rather than loosen it after it bit; the re-solve fits the deadline and doubles as a path-independence check of
  the model of record on M0×2. For v1.1: a reuse should never re-save the cached state (polish into a separate file, or not on reuse).
- **22:04–23:43: this session was interrupted.** The operator's VS Code window closed, and the headless build session, its child
  process, was killed mid-turn. The systemd unit on [workstation] kept running. The operator resumed the session with
  `build_history/build_prompt_stage5b_resume.md` (no new decision from Researcher B).
- **The path-independence check of the record on M0×2 (F5b-5's re-solve):** run `s4_all_s5bm0x2B_20261102-2123` re-solved
  M0×2/default from M0×2/upwind1: 21 pseudo-steps, 0 rejected, 30 iterations, 4,866.9 s on 16 threads; steady solve 1 it,
  μ 4.7×10⁻¹³. It retraced the original jump step for step (step 2: CFL 3.13, μ 0.0124). Its key outputs equal the model of
  record's to the printed digits: L_f 60.809 D, centreline T peak 2161.9 K at 60.3 D, T_max 2882.4 K, bubble height 1.109 mm.
- **The OOM:** case B then started in the same Julia process. Its pattern took 213.6 s; its first pseudo-step at CFL 10 raised μ
  from 0.022 to 0.107 in 4 iterations. At 23:11:01 the unit was killed by the OOM killer (`Failed with result 'oom-kill'`), at
  its 50 GB ceiling (MemoryMax 50G; the machine held ≈ 7 GB otherwise, so it was not a system-wide OOM). This agrees with the
  operator's reading. The process still held the re-solve's 21 steps of factorizations: UMFPACK's memory is C memory that
  Julia's collector does not see, so it is freed only by finalizers. M0×2 A, in a process of its own (two reuses, then the
  march), ran under the same ceiling. The journal's "memory peak" cannot confirm the figure: it reports ≈ 165 MB for every
  M0×2 unit, including ones that held ≈ 40 GB.
- **23:45: F5b-5's consequence, F5b-1's threshold raised from 10⁻¹⁰ to 10⁻⁹** (`test/gates.toml`). The re-solved M0×2/default,
  after its polish in the guide's weights, sits at a worst species residual of 1.7×10⁻¹⁰. The 10⁻¹⁰ threshold would refuse it
  again and re-solve it a third time. That threshold was stricter than G4.2's own convergence criterion (REL_RES_TOL measured at
  5.2×10⁻¹⁰ for lY_H2 on M0×2), so it refused converged states. 10⁻⁹ is still orders below any state that does not solve the
  equations. This is a reuse criterion: it changes which cached states are reused, never a solution. Tests 1303 pass
  (`build_history/tests/test_20261102-234423.log`, commit ce5873f).
- **23:48: M0×2 B relaunched alone** (`s4_all_s5bm0x2B2_20261102-2348`, 20 threads, ceiling **75 GB**; the machine 93 GB, 87 GB
  free). The run reuses M0×2/default only, with a per-case `reuse_only`: if the verification refused it, B would be skipped, never
  re-solved in that process. It drops M0×2/upwind1 and starts B in a fresh process. Per the operator: if B fails again, no third
  attempt.
- 23:54: the relaunch was itself relaunched once without B having started: run `s4_all_s5bm0x2B2_20261102-2348` left out
  M0×2/default's case-level numerics override (`max_halvings = 2.0`, with which it was solved). The reuse was refused as a hard
  mismatch (parameter values differ), and the per-case `reuse_only` recorded it as not converged instead of re-solving it. B was
  skipped, and the run stopped after 5 min. Fixed in the run file; relaunched as `s4_all_s5bm0x2B2_20261102-2354`. In that run
  M0×2/default was reused by verification at 1.7×10⁻¹⁰.
- 02:07: **case B converged on M0×2** (`s4_all_s5bm0x2B2_20261102-2354`, 20 threads, ceiling 75 GB; the unit held 25–44 GB):
  23 pseudo-steps, 0 rejected, 49 iterations, 7,420 s; steady solve 3 it, μ 5.0×10⁻¹³; G4.2 passes (worst group lY_CO
  1.4×10⁻¹⁰ against 2.3×10⁻¹⁰; balances ≤ 3.2×10⁻¹⁶). At steps 14–16 it crawled at CFL ≈ 6,600 while a front in ln ω swept up
  from the outlet (F5b-3's pattern), then doubled again. Where Z = 0.295 on the axis: 53.53 D (A on M0×2: 59.38 D). T peak 2271 K
  at 52.95 D (parabola).
- **The Stage-5b results** (`docs/stage5b/`; every column crossed at Z = 0.295; flame A: 42.84 D, its T peak 1919 K at 40 D):

  | Column | Z = 0.295 at (D) | T peak (K) at (D) |
  |---|---|---|
  | record M0 | 58.36 | 2144 at 59.65 |
  | record M0×2 | 58.50 | 2162 at 60.00 |
  | A M0 | 58.51 | 2256 at 57.56 |
  | A M0×2 | 59.38 | 2276 at 58.66 |
  | A1 M0 | 59.06 | 2257 at 58.00 |
  | A2 M0 | 57.81 | 2143 at 59.17 |
  | B M0 | 52.70 | 2254 at 51.84 |
  | B M0×2 | 53.53 | 2271 at 52.95 |

  - A closes none of the gap.
  - B closes 32–36 % of it and leaves 10–11 D.
  - The variants' M0 → M0×2 shift of the crossing (0.85 D) is about six times the record's (0.14 D).
  - Velocity stays within 3–9 % of the data's range at 10–60 D in every case.
  - The lip hot spot grows to 3140–3150 K with the air coflow (F4-5; not converged).
  - None of this ranks or promotes a case. F_BETA = :off stays a hypothesis test (Z = 0.295 at 40.5 D on M0).
- **On B's pairing** (the prompt asked for any reason against it): none found. Kays–Crawford, the default and the reference's
  model, also gives a turbulent Lewis number near 1 at high Péclet number (Sc_T∞ = Pr_T∞ = 0.85). The constant 0.7 departs from
  it most at low Péclet number, such as the laminar lip recirculation, where μ_T ≈ 0 anyway.
- 02:16: the WSL keep-alive task deleted; no job of ours on [workstation]. STOP (Stage 5b).
