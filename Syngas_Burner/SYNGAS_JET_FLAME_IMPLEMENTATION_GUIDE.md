# Syngas Round-Jet Burner (Sandia/ETH Flame A): Implementation Guide

**Version v1.2, 29 November 2026** (v1.1: 2 November 2026; v1.0: tag `guide-v1.0`, 31 October 2026). v1.2 adds the solver
work done after the build: MKL Pardiso with an a priori row swap as the linear solver of Stages 2–4 and type-stable residual
code (§11.2, O-24), the start from the reference's initial state by block sweeps (O-35), and a switch for Wilcox's 2006 k–ω
model (`TURB_MODEL`, off by default; O-1). v1.1 folds in what the build of 31 October –
2 November 2026 found against v1.0 (Stages 0–5, run of record `s4_all_final_20261102-0654`), so that a new build meets none of
it again as a guess, a contradiction or a stall. What changed: the path that converged is now the specified path (species in Y
for Stage 2; Stages 3 and 4 begun at first order from small CFL₀; the per-cell pseudo-time factors, the k-growth cap and its
relaxation, the trace update map, the Y-equivalent species weights with a final polish, the mass-flux SER merit, the CFL growth
on easy steps, the steady solve after a stagnated march; §7.3, §7.4, §11, §12, §14); the outlet's scalar flux is a smooth
flux split (§6.6); Γ_pen = 10⁴ μ and Reichardt's c_R2 = 1/0.33 (§6.3; the second needs a re-solve, the model of record used
3.0); the lip is compared with the reference by its bubble height, because the reference's nodal u_min,lip is a corner
oscillation (§15.4, §19.1); gates whose tolerance proved unattainable or wrong state what was measured and what they now ask
(G0.6, G1.4, G1.5, G1.6, G2.12, G3.1, G4.1, G4.2, G4.7); the machines' recipe is as built (§16.3); the measured results are in
§19.6; the known limitations (the lip hot spot, negative Y at second order in Stage 2, the three-level study, the radial
grading, B6) are open items with evidence (§22, O-28 and O-30 … O-37). The decisions taken at the build gates are §29.4; the one order of
precedence (§7.6 and §29.4 first) is stated below. Every change, with its class and its effect on the converged state, is in
`build_history/GUIDE_V1_1_CHANGES.md`.

**Scope.** Steady, non-premixed, turbulent combustion of syngas (CO/H₂/N₂ = 40/30/30 by volume) issuing from a straight
pipe (inner diameter D = 4.58 mm, wall 0.88 mm) into a slow coflow of air at 1 atm: the Sandia/ETH-Zürich CO/H₂/N₂ jet
flame A of the TNF workshop. The flow is 2D axisymmetric and Reynolds-averaged (Favre-averaged for the variable-density
fields): continuity and momentum at low Mach number with the density from the ideal-gas law at a fixed thermodynamic
pressure; the Wilcox (1998) k-ω model; six species (CO, O₂, CO₂, H₂, H₂O, N₂) with Fickian molecular diffusion
(mixture-averaged, mole-fraction gradient, mixture-diffusion correction) and gradient turbulent transport; two global
irreversible reactions (CO + ½O₂ → CO₂, H₂ + ½O₂ → H₂O) at the eddy-dissipation rate of Magnussen and Hjertager; an energy
equation for the mixture enthalpy with NASA thermodynamics. The build runs in six stages: data and properties (Stage 0),
fully developed turbulent pipe flow in 1D (Stage 1), the cold jet in 2D (Stage 2), eddy-dissipation reactions at frozen
temperature (Stage 3), heat release and variable density, the full model (Stage 4), and mesh convergence, verification and
validation (Stage 5).

**Goal.** An independent Julia implementation of the published physics of the COMSOL Application Library model "Syngas
Combustion in a Round-Jet Burner" (`round_jet_burner`, COMSOL 6.3): the same equations, parameters, boundary conditions and
modelling choices, on a simplified geometry that the reference is re-solved on as well (decision 2, §29), verified against
the reference's re-solves and validated against the flame A data. Every modelling choice of the reference that departs from
flame A is kept by default and is a named switch whose default gives the reference (decision 1, §29). Sections 24–28 define
what "the same model" means here, give the model-identity checklist and the deviation register, compare the discretisation
options, and record what the reference's own file fixes. **Section 29 records the decisions of 31 October – 2 November 2026,
and §7.6 states the solution path they decided, stage by stage. One order of precedence holds for the whole guide: §7.6
(normative) for every value of the path, and §29.4 (the decisions taken at the build gates, 31 October – 2 November) for
everything else; then §29.3 (the decisions of Researcher B's review of 31 October); then §29.1–29.2; then every other section.**
The operational sections agree with all of them. Where a record in §29.3–29.4 reads as a procedure of the first build (a restart, a checkpoint, an
approval "for Stage 4"), it is the record of a permission; the values each stage uses are §7.6's. Read §29 before Stage 0.

**Reference.** COMSOL Multiphysics 6.3 Application Library, "Syngas Combustion in a Round-Jet Burner"
(`models.cfd.round_jet_burner.pdf` in this folder, 50 pages; the model file `round_jet_burner.mph`, read-only). Its
settings, as read from its documentation and its file, are in `docs/reference_model_settings.md` and in §28. Its
re-solves by Researcher B on the original and the simplified geometry, per stage, go in `comsol_reference/` (variants named in
`comsol_reference/README.md`: the original model, a cold variant with reactions off, a refined-mesh variant, and the
simplified-geometry variants of DOMAIN_BRIEF §5). The reference is for verification only: nothing is fitted to it, and
its outputs are never data. Describe this code as an independent implementation of the published physics, verified
against the reference. Never describe it as copying or imitating COMSOL.

**How to use this guide.** It is written so that a person or a coding agent can build the model from scratch. Equations,
unknown layouts, boundary conditions, numerical methods, the solver stack, verification gates and debugging checks are
all specified, with every number traced to a source page, the reference's settings, or a derivation in
`scripts/derived_quantities.py` (`data/derived_quantities.csv`). Section 10 says what changed in our numerical practice
since the V7 guide of the CO₂-reduction model and where each practice is used here; section 21 collects the transferable
lessons of the CO₂R, plasma and Li-ion projects. Section 22 lists the open decisions with a recommendation each.
`CLAUDE.md` carries the working rules; this guide carries the model.

**Provenance convention.** A number in this guide is one of: *verified* (read in an opened primary source, with page,
table or equation; `literature/README.md`), *reference setting* (read from the reference's documentation or model file,
with the page or node; used for the setting it fixes, never as the physics source), *derived* (computed from those by
`scripts/derived_quantities.py`, formula in `data/derived_quantities.csv`; Stage 0 recomputes it in Julia), *primary
source NOT yet opened* (the value is a lead from the reference's settings, another guide, or the guide writer's memory;
`docs/sources_to_fetch.md` names the source to open), *guide choice* (a numerical setting chosen here, with the reason), or
an *estimate* (labelled as such, to be replaced by a measurement). On 31 October 2026 two primary sources were open (the
NASA thermodynamic report and the TNF flame documentation with its data archives); by 2 November also Magnussen and Hjertager
1977 (S2), van Albada, van Leer and Roberts 1982 (S11), Pope 1978 (S19) and Reichardt 1951 (S34), and SANDchnDoc11's Table 3
was read again for the validation (`literature/README.md`). Of the 129 rows of `data/parameters.csv` at the end of the build (commit 9de4a06), 31 are verified,
13 are reference settings, 58 are guide choices, 3 are derived, 7 are decisions of the gates (§29.3, §29.4), and 17 wait on
unopened sources (S1 Wilcox, S3 Kays, S5 Fuller, S6 Menter, Blasius; the row of Sc_T∞ names none; `data/parameters.csv`,
status column). (The 7 decisions: `W_domain`, decision 2 of §29.1; `gamma_pen` and `guard_dY`, 31 October; `kcap_relax_exp`
and the three `cfl_easy_*` rows, 1 November. With v1.1's `wf_c2` from S34 one row moves from guide choice to verified.)

---

## Table of Contents

1. [Design rationale: what the reference solves and what we must reproduce](#1-design-rationale-what-the-reference-solves-and-what-we-must-reproduce)
2. [Physical domains by stage](#2-physical-domains-by-stage)
3. [Unknowns and layout](#3-unknowns-and-layout)
4. [Governing equations](#4-governing-equations)
5. [Material properties and tables](#5-material-properties-and-tables)
6. [Boundary conditions](#6-boundary-conditions)
7. [The solution path: initial states, pseudo-time and the burning branch](#7-the-solution-path-initial-states-pseudo-time-and-the-burning-branch)
8. [Parameters and data sources](#8-parameters-and-data-sources)
9. [Numerical methods](#9-numerical-methods)
10. [Numerical methods: what changed since the V7 guide](#10-numerical-methods-what-changed-since-the-v7-guide)
11. [Production solver stack](#11-production-solver-stack)
12. [Pseudo-transient continuation](#12-pseudo-transient-continuation)
13. [Solution caching](#13-solution-caching)
14. [Implementation stages](#14-implementation-stages)
15. [Physicality checks and debug plots](#15-physicality-checks-and-debug-plots)
16. [Module structure](#16-module-structure)
17. [Common pitfalls and solutions](#17-common-pitfalls-and-solutions)
18. [Units and conversions](#18-units-and-conversions)
19. [Verification and validation targets](#19-verification-and-validation-targets)
20. [Calibration policy](#20-calibration-policy)
21. [Lessons carried over from the CO₂R, plasma and Li-ion work](#21-lessons-carried-over-from-the-cor-plasma-and-li-ion-work)
22. [Ambiguities and open decisions](#22-ambiguities-and-open-decisions)
23. [Nomenclature](#23-nomenclature)
24. [The same model: what "reproduce the reference" means](#24-the-same-model-what-reproduce-the-reference-means)
25. [Model identity checklist and deviation register](#25-model-identity-checklist-and-deviation-register)
26. [Discretisation: finite volumes or finite elements](#26-discretisation-finite-volumes-or-finite-elements)
27. [Verifying with the COMSOL re-solves, and without them](#27-verifying-with-the-comsol-re-solves-and-without-them)
28. [What the reference's documentation and file fix](#28-what-the-references-documentation-and-file-fix)
29. [Decisions of 31 October – 2 November 2026](#29-decisions-of-31-october--2-november-2026)
30. [Stage status and gate results](#30-stage-status-and-gate-results)

**Conventions used throughout.** SI units internally (m, s, kg, mol, K, Pa, J, W). Cylindrical coordinates (r, z): r
radial from the axis, z axial from the inlet plane of the domain (the pipe's upstream end, 10 D below the pipe exit). The
nozzle exit is at z = L_p = 10 D = 45.8 mm; the experimental coordinate (distance from the nozzle exit, "x/d" in the TNF
files, "z" in the LDV files) is **z_exp = z − L_p**. Velocity components: **u is axial (z), v is radial (r)**; no swirl.
All mean fields are Favre (density-weighted) means except p and ρ, which are Reynolds means; tildes are dropped. Mass
fractions Y_i, mole fractions x_i, species index order **CO, O₂, CO₂, H₂, H₂O, N₂** (indices 1–6; N₂ is the closure
species). Reaction 1 is CO oxidation, reaction 2 is H₂ oxidation. Volumes, areas and fluxes are **per radian** of the
axisymmetric geometry (multiply by 2π for the physical value; every reported integral, flow rate or heat release states
which). Temperatures in K; plots may use T/T₀ as the reference documentation does. §18 lists every conversion.

---

## 1. Design rationale: what the reference solves and what we must reproduce

### 1.1 The reference model in one paragraph

The reference (documentation pp. 1–12; settings in §28) solves a 2D axisymmetric, weakly compressible, Reynolds-averaged
reacting flow: COMSOL's "Turbulent Flow, k-ω" interface (`spf`, default constants of Wilcox's model, automatic wall
treatment), "Transport of Concentrated Species" (`tcs`, six mass fractions, Fick's law with the mixture-diffusion
correction on the mole-fraction gradient, N₂ from the mass constraint), "Chemistry" (`chem`, two irreversible reactions
written 2CO + O₂ ⇒ 2CO₂ and 2H₂ + O₂ ⇒ 2H₂O, eddy-dissipation model with A = 4, B = 0.5, "infinitely fast", reaction-rate
regularization with damping limit 10⁻⁶, thermodynamic and transport properties from COMSOL's gas package except a
constant viscosity 10⁻⁵ Pa s and conductivity 0.1 W m⁻¹ K⁻¹) and "Heat Transfer in Fluids" (`ht`), joined by the
Nonisothermal Reacting Flow coupling (Kays–Crawford turbulent Prandtl and Schmidt numbers, viscous dissipation on). The
geometry is the pipe (4.58 mm ID, 0.88 mm wall, chamfered lip) running 10 D into a domain 50 D wide at the inlet plane,
widening to 75 D at the top (a slanted outer side), 130 D tall. The mesh is mapped, 12,800 linear quadrilaterals (147,834
degrees of freedom; measured by Researcher B's re-solve, §24.4), and the solve is segregated (four groups, damping 0.35–0.5, pseudo-time stepping with CFL control,
direct PARDISO solves): the stored log of the 2024 library solve shows 112 segregated iterations, 688 s on 12 cores, and
termination at error estimates near 10⁻³. It reports a peak temperature near 2150 K, a flame attached at the lip, and a
centerline temperature and species field shifted downstream of the data (documentation Figs. 6–8).

### 1.2 What "reproduce" means

Our model reproduces the reference when, with the same parameters and settings and on the same (simplified) geometry, it
matches the reference's re-solve within the agreement budget of §19.5: the sum of our discretisation error, the
reference's discretisation error (measured: `original` against `refine2`), its iteration error (10⁻³ for its converged runs;
2×10⁻³ and 7×10⁻³ for its stalled states on our geometry, §29.3 R5), and the measured effect
of the property differences we chose (NASA thermodynamics and Fuller diffusivities instead of COMSOL's package; decision
6). The targets, in decreasing order of information:

1. **The centerline profiles** (T, u, Y_i, mixture fraction Z) from the pipe exit to the outlet, and the **radial profiles
   at 20 D and 50 D** (the stations of the data); the peak temperature, its location, the flame length (§19.1).
2. **Integral quantities**: the total heat release (9.71 kW for complete combustion; derived), the entrained mass flow,
   the momentum flux, the outlet composition.
3. **The structure near the lip**: the recirculation behind the 0.88 mm lip, the flame base at the lip, the reaction zone
   in the outer shear layer (documentation Figs. 3–5).

Three features of the reference set the method and recur through the guide:

- **It is not data.** Its departures from flame A (coflow O₂ 0.21 by mass instead of 0.233, constant μ and λ, seeds of
  10⁻⁵ in the coflow, no radiation, complete oxidation) are kept by default and carried as switches (decision 1); flame A
  validation is a separate step (§19.2).
- **Its own numerics carry errors we must not chase.** It ran on 12,800 linear elements with a first pipe-wall
  element of 52 µm (y⁺ ≈ 18 at the model's Reynolds number; measured by the re-solve, §6.3), so its near-wall flow is on
  wall functions; it terminated at error estimates near 10⁻³. We compare against its refined variant as well and report
  differences with their cause instead of tuning anything.
- **The burning branch is not its only steady state.** With no products the eddy-dissipation rate is zero, so the cold
  mixing field is also a solution (hazard 1, §7.2). The reference ignites from the 10⁻⁵ product seeds in its coflow; we
  start every reacting stage on the burning branch by construction and gate on it.

### 1.3 Why a staged build

Every piece of physics in this model has a failure mode of its own: the near-wall k-ω solution (the ω singularity at the
wall), the pressure–velocity coupling with a 1.4:1 density ratio in the cold jet and 7:1 in the flame, the round-jet
spreading rate of k-ω (the vortex-stretching term f_β), the non-differentiable minimum in the eddy-dissipation rate, the
multiplicity of steady states, and the energy equation with a heat release of 9.7 kW in a cubic centimetre of shear layer.
A monolithic solve of everything at once from a cold start fails for reasons that cannot be separated. The stages add one
of these at a time, each with a gate that isolates it: Stage 1 tests the k-ω model and its wall treatment on a 1D problem
with known answers (friction law, log law, the measured exit profile); Stage 2 tests the 2D flow and mixing without
reaction; Stage 3 tests the rate law, its smoothing and the burning branch without heat release; Stage 4 adds the
energy equation. Bugs compound across stages: in our CO₂R and Li-ion builds every stage ended at a hard stop for review,
and most errors were caught at the stage that introduced them (§14).

### 1.4 Three ways to represent the flame, ranked

1. **Elliptic 2D axisymmetric RANS with the eddy-dissipation model (the reference's formulation; Stages 2–5).** Exact for
   the stated physics, including the lip recirculation that anchors the flame and the entrainment through the slow
   coflow. The production formulation.
2. **Parabolised (boundary-layer) jet equations, marched downstream from the exit.** Neglects axial diffusion and the
   radial pressure gradient; cannot represent the recirculation behind the lip, so it says nothing about attachment. It
   is a cheap, independent check of the far-field spreading rate and centerline decay of k-ω in Stage 2 (optional
   cross-check, §14.4) and of the Stage-4 flame length to within the boundary-layer error.
3. **Conserved-scalar (Burke–Schumann) reduction.** One mixture-fraction equation and the state relation of complete,
   infinitely fast chemistry. The EDM tends toward it only where mixing is complete at the molecular level, which the EDM
   does not assume; it overpredicts temperature near Z_st (2242 K at Z_st against the reference's 2150 K peak). It is used
   here for the initial burning state (§7.3) and as a bound (§15.2), never as the model.

### 1.5 Settle before Stage 0

- **Reference physics first.** Every item of the identity checklist (§25) is reproduced, including the reference's
  departures from flame A (decision 1); "corrections" go behind switches and are compared afterwards (Stage 5); every
  deviation needs Researcher B's approval (§25.3).
- **Geometry: decided** (decision 2): the rectangle [0, 50 D] × [0, 130 D], the pipe wall as blocked cells without
  chamfers, the coflow inlet on z = 0 outside the pipe wall, a slip wall at r = 50 D. COMSOL is re-solved on the same
  geometry, so the simplification is measured inside COMSOL, not in our comparison.
- **Discretisation: decided** (decision 4): cell-centred finite volumes in integrated form, a staggered (MAC) velocity
  grid, r-weighted volumes and faces; first-order upwind for bring-up, second-order upwind with the smooth van Albada
  limiter in production (§9.3).
- **Solver: decided** (decision 3): one monolithic residual, exact sparse AD Jacobian with coloring, sparse direct LU,
  the affine-covariant damped Newton kernel, pseudo-transient continuation with switched evolution relaxation (§11, §12).
- **Near-wall treatment: wall functions** (decision 5's condition, met by measurement: the reference's first pipe-wall node
  is at y⁺ ≈ 18; review decision §29.3 R2), on the mesh family M0 and M0×2 (§9.1); integration to the wall is a switch for
  after Tuesday. Our wall cells sit at y_P⁺ ≈ 9 and 4.6 (§6.3; O-27).
- **Properties: decided** (decision 6): NASA polynomials (the 9-coefficient fits of NASA/TP-2002-211556, open decision
  O-15), Fuller–Schettler–Giddings binary diffusivities with a mixture-averaged closure, constant μ and λ.
- **Language.** Julia, for the reasons of §16.1.
- **Compute.** Every Julia run on [workstation], Stage 0 and the tests included (§16.3, §29.3 R10); the laptop runs no Julia.
- **The solution path: as built** (v1.1, §29.4): the path that converged every stage of the first build is the specified path
  (§7.3, §7.4, §12, the registry of §14). Its devices change the path, never the converged state.
- **Settled at the review** (§29.3): every decision that §22 listed for before Stage 0. Still wanted: the Priority-1 PDFs of
  `docs/sources_to_fetch.md`, S1 (the k-ω constants) first (S2, S11, S19 and S34 were opened on 1 November, §8.3). The COMSOL exports of `comsol_reference/` are
  readable by the build at the verification gates named in §19.1 (§29.3 R11).

---

## 2. Physical domains by stage

All coordinates are in the frame of the conventions above: the axis r = 0, the inlet plane z = 0, the pipe exit z = L_p.

### 2.1 Stage 0: no domain

Data, properties, the mesh generator and the state relations are built and tested without a flow solve (§14.2).

### 2.2 Stage 1: fully developed turbulent pipe flow, 1D in r

The pipe interior 0 ≤ r ≤ R = D/2 = 2.29 mm, fully developed (∂/∂z = 0 for everything except the pressure, whose axial
gradient is a global unknown), fuel at T₀ = 292 K, uniform density 0.8436 kg m⁻³ (derived). Unknowns u(r), k(r), ω(r) and
the pressure gradient. Its solution is the fuel-inlet profile of Stages 2–5 (the reference's "fully developed flow" inlet,
§6.2) and the test of the k-ω equations and the near-wall treatment in isolation.

### 2.3 Stage 2: the cold jet, 2D axisymmetric

The rectangle [0, W] × [0, H] with W = 50 D = 0.229 m and H = 130 D = 0.5954 m, minus the pipe wall (blocked cells,
r ∈ [D/2, D/2 + t_w], z ∈ [0, L_p], t_w = 0.88 mm). Fluid regions: the pipe interior (r < D/2, z < L_p), the coflow
annulus beside the pipe (r > D/2 + t_w, z < L_p), and the open region above the pipe exit (z > L_p, all r). Flow, k-ω and
species mixing; no reaction; T = T₀ everywhere; the density from the composition (ρ_fuel/ρ_coflow = 0.703, derived).

### 2.4 Stage 3: reactions at frozen temperature

The Stage-2 domain and equations plus the two eddy-dissipation reactions; T = T₀ still, so the density changes only
through the mean molar mass. The rate law, its smoothing, positivity, element conservation and the burning branch are
tested without the 7:1 density change of the flame.

### 2.5 Stage 4: the full model

Stage 3 plus the energy equation (§4.6): heat release, temperature, and the density from both T and composition. This is
the reference's model on the simplified geometry.

### 2.6 Stage 5: convergence, verification, validation, variants

The Stage-4 model on a mesh sequence, compared with the reference's re-solves (verification) and with the flame A data
(validation), and run with the switches of decision 1 one at a time (the real-air coflow first). No new domain.

---

## 3. Unknowns and layout

### 3.1 Fields per control volume

| Location | Unknowns (Stage 4) | Count | Stages |
|---|---|---|---|
| scalar cell centre (every fluid cell) | p, T, ℓ_k = ln k, ℓ_ω = ln ω, ℓ_i = ln Y_i for i ∈ {CO, O₂, CO₂, H₂, H₂O} | 9 | p, ℓ_k, ℓ_ω from Stage 2; the species as Y_i in Stage 2 and as ℓ_i from Stage 3 (`SPECIES_VAR`, §3.6); T from Stage 4 |
| axial face between two fluid cells, or a fluid cell and the outlet | u (axial velocity) | 1 | 2–5 |
| radial face between two fluid cells | v (radial velocity) | 1 | 2–5 |
| global (Stage 1 only) | G = −dp/dz (pressure gradient driving the pipe flow) | 1 | 1 |

Stage 1 carries u, ℓ_k, ℓ_ω per radial cell and G. In Stages 2–3 T is a parameter field (T ≡ T₀), not an unknown.

**Not unknowns** (recovered or prescribed):

- Y_N₂ = 1 − Σ_{i=1}^{5} Y_i (the closure species; never small: it is 0.416 in the fuel and 0.790 in the coflow, so the
  closure is never a small difference of large numbers, rule N22).
- ρ, μ_T = ρk/ω, c_p, h, D_i^m, Pr_T, Sc_T,i: functions of the unknowns, evaluated where needed (§4.7).
- Velocities on walls, the axis, the inlets and the lateral slip wall: prescribed (§6).

### 3.2 The staggered grid

Pressure and every scalar sit at cell centres; u sits on the axial faces (z = const), v on the radial faces (r = const)
(Harlow and Welch 1965, S24; the MAC arrangement). The staggering couples each velocity to the two pressures it lies
between, so the discrete pressure has no checkerboard mode and no interpolation (Rhie–Chow) is needed. The cost is three
families of control volumes (scalar, u, v) with their own geometry (§9.1).

### 3.3 Why no condensed or eliminated unknowns

Unlike the Li-ion particle shells, nothing here is local to a cell and stiff enough to condense: every unknown is coupled
to its neighbours by convection and diffusion. Static condensation (N10) does not apply. The only algebraic closure is
N₂ (§3.1). If a stiff local block ever appears (it could: the eddy-dissipation rate in a cell is fast compared with its
convective time near the lip), the nonlinear-elimination hook of the kernel (§11.3, `trial_hook!`) is where it goes.

### 3.4 Global layout and index functions

Number the fluid cells in **r-fastest** order (i = 1…N_r inside j = 1…N_z), skipping blocked cells. Each fluid cell
**owns** the unknowns at its centre, the u on its **north** face (if that face is an unknown) and the v on its **east**
face (if that face is an unknown). Within a cell the order is

```
p, u_N, v_E, T, ℓ_k, ℓ_ω, ℓ_CO, ℓ_O2, ℓ_CO2, ℓ_H2, ℓ_H2O        (absent entries skipped)
```

so the unknowns that couple most strongly (p with its two velocities; the species with each other and T) are adjacent and
the bandwidth is set by one row of cells (≈ 11 N_r). Stage 1 orders [u, ℓ_k, ℓ_ω] per cell from the axis to the wall, then G.
In Stage 2 the five species slots hold Y_i instead of ℓ_i (`SPECIES_VAR = :y`, §3.6); the layout and the index functions are
the same.

```julia
struct Layout
    nr::Int; nz::Int                       # cells in r and z (including blocked cells)
    fluid::BitMatrix                       # fluid[i, j]
    cell_id::Matrix{Int}                   # 0 for blocked cells, else 1..ncell (r-fastest numbering)
    off::Vector{Int}                       # off[c] + k = global index of the k-th unknown of cell c
    has_uN::BitVector; has_vE::BitVector   # does cell c own an unknown u (north face), v (east face)?
    has_T::Bool                            # Stage 4 and later
    nspec::Int                             # 5 solved species
    ncell::Int                             # number of fluid cells
    N::Int                                 # total unknowns
end

@inline p_idx(ly, c)  = ly.off[c] + 1
@inline uN_idx(ly, c) = ly.has_uN[c] ? ly.off[c] + 2 : 0                     # 0 = not an unknown
@inline vE_idx(ly, c) = ly.has_vE[c] ? ly.off[c] + 2 + ly.has_uN[c] : 0
@inline base(ly, c)   = ly.off[c] + 1 + ly.has_uN[c] + ly.has_vE[c]          # last velocity slot
@inline T_idx(ly, c)  = ly.has_T ? base(ly, c) + 1 : 0
@inline lk_idx(ly, c) = base(ly, c) + ly.has_T + 1
@inline lw_idx(ly, c) = base(ly, c) + ly.has_T + 2
@inline lY_idx(ly, c, s) = base(ly, c) + ly.has_T + 2 + s                   # s = 1..5 (CO, O2, CO2, H2, H2O)
```

Stage 1 has its own small layout (`Layout1D`: u_idx(i) = 3(i − 1) + 1, lk_idx(i) = 3(i − 1) + 2, lw_idx(i) = 3(i − 1) + 3,
G_idx = 3N + 1) and uses the same guard rules for its unknowns (Δln k, Δln ω ≤ 2; |Δu| ≤ 15 m s⁻¹; no guard on G).

Write `decode(ly, k) -> (i, j, field::Symbol)` on day one and use it in every log line that names a row or an unknown
(§9.9). Every stall diagnosis starts by decoding the worst row.

**Which faces carry unknowns.** u on the axial face between cells (i, j) and (i, j+1) is an unknown when both cells are
fluid; u on the top boundary (z = H) is an unknown (outlet, §6.6); u on z = 0 is prescribed (inlets); u on the lip top
(z = L_p, r ∈ [D/2, D/2 + t_w]) is zero (wall). v on the radial face between (i, j) and (i+1, j) is an unknown when both
cells are fluid; v on r = 0 (axis), r = W (slip wall) and on the pipe walls is zero.

### 3.5 Unknown counts by stage (estimates; recompute after each mesh study)

| Stage | Cells (fluid) | Unknowns per cell | Global unknowns | Jacobian (expected) | Linear solver |
|---|---|---|---|---|---|
| 1 | 20–192 radial cells (the jet block of the 2D meshes, and the Stage-1 study) | 3 + 1 global | 60–600 | dense AD → sparse | UMFPACK |
| 2, 3 | M0 = 12,800 (the reference's counts, §9.1); M0×2 = 51,200 (the Tuesday family); later M1 = 41,856, M2 ≈ 8.4×10⁴ | 10 | 1.3×10⁵ (M0), 5.1×10⁵ (M0×2); 4.2×10⁵ (M1), 8.4×10⁵ (M2) | colored sparse AD | UMFPACK (M0); Pardiso or UMFPACK by the benchmark (M0×2) |
| 4 | as Stage 2 | 11 | 1.4×10⁵ (M0), 5.6×10⁵ (M0×2); 4.6×10⁵ (M1), 9.2×10⁵ (M2) | colored sparse AD | as Stage 2 |
| 5 | M0, M0×2 for Tuesday; after it the pre-paper family (O-28), up to M3 ≈ 1.7×10⁵ | 11 | up to ≈ 1.8×10⁶ | colored sparse AD | UMFPACK to M0×2 (measured, §9.6); Pardiso beyond, if installed ([workstation]) |

The reference has 12,800 quadrilaterals with linear elements for u, v, p, k, ω, T and five mass fractions: 147,834 degrees
of freedom (the re-solve, §24.4). The family after Tuesday (M1–M3) is set by O-28; its count above assumes the refinement ratio √2 per direction per level (cells × 2) from M1 on; M0 → M1 is not a refinement
level (M1 resolves the walls, M0 copies the reference's counts). M0 → M0×2 is a refinement level (ratio 2 per direction,
cells × 4).

### 3.6 Transformed and scaled unknowns

| Field | Unknown stored | Why |
|---|---|---|
| k, ω | ℓ_k = ln(k / 1 m² s⁻²), ℓ_ω = ln(ω / 1 s⁻¹) | positivity under any Newton step (hazard 4); k spans 7×10⁻⁵ (coflow inlet) to ~10² m² s⁻² and ω spans ~1 to ~10⁹ s⁻¹ near walls; μ_T = ρ e^{ℓ_k − ℓ_ω} is smooth in the unknowns |
| Y_i (5 species), Stages 3–5 | ℓ_i = ln Y_i (`SPECIES_VAR = :log`) | positivity; the eddy-dissipation rate is computed in log form (§4.5) and vanishes smoothly as a reactant goes to zero; trace species (O₂ inside the pipe, fuel far into the coflow) reach Y ~ 10⁻¹⁰⁰ without underflow |
| Y_i (5 species), Stage 2 | Y_i itself (`SPECIES_VAR = :y`; §29.4) | without reactions the species are passive scalars and the steady first-order upwind problem with positive inflow values is monotone, so the log form buys no positivity; in the transient from the §7.3 column it gives traces at 10⁻²⁰ beside sharp fronts Newton corrections ΔY/Y ~ 10¹⁷, and no march from §7.3 got started in it (F2-4, F2-8) |
| T | T in K | order 300–2300; guarded per step (§9.10) |
| u, v | m s⁻¹ | order 0–100 |
| p | Pa (gauge, relative to p_ref = 101325 Pa) | order ±3 kPa; the outlet fixes its level |
| G (Stage 1) | Pa m⁻¹ | order 10⁴ |

**Every flux and every pseudo-time term uses the physical quantity**, never the transformed unknown: the diffusive flux of
k is −Γ (k_R − k_L)/d with k = e^{ℓ_k}, and the pseudo-time term of species i is V (ρY_i − ρ°Y_i°)/Δτ, never
V ρ Y_i (ℓ_i − ℓ_i°)/Δτ. A Dirichlet value of zero (k = 0 at a wall, Y_O₂ = 0 at the fuel inlet) enters a ghost-face flux as
the physical value 0 and needs no logarithm (plasma guide §12.2, Li-ion §3.6, same rule).

**Evaluating exp safely.** Use `exp(clamp(ℓ, -700.0, 5.0))` for species and `exp(clamp(ℓ, -50.0, 50.0))` for k and ω: the
clamp guards only the floating-point range of exp, never the unknown. A Newton iterate with ln Y > 0 is rejected by the N₂
guard of §9.10 before it is evaluated. At the lower bound the clamp would zero a Jacobian column, so no species may get
there: **no species is exactly zero at an inlet** (§6.2: the inlet trace Y_trace = 10⁻²⁰ replaces every inlet zero), so
convection from the inlets keeps every species above about 10⁻²⁰ times its dilution, and ℓ stays above about −300 (estimate;
the Stage-3 and Stage-4 gates report the minimum ℓ per species and stop if any ℓ < −550, row `ell_stop`, 50 above the step
guard's floor, §9.10).

**Initial states never contain a zero mass fraction.** Every constructed initial state (§7.3) replaces Y_i < Y_trace by
Y_trace = 10⁻²⁰ (row `Y_trace` of `data/parameters.csv`) and renormalises N₂; the mixture fraction used to build a
Burke–Schumann state is clamped to [0, 1] first (it can leave that range by round-off and by differential diffusion). This
is a rule for building initial states and boundary values, not a floor in the residual.

**The species in Y (Stage 2, `SPECIES_VAR = :y`).** The residual takes Y_i from the unknown with no clipping and stays smooth;
intermediate Newton iterates may hold small negative Y_i. The density ρ = p_ref M/(R T) with M = 1/Σ Y_i/M_i and the
mixture-averaged D_i^m stay defined while Σ Y_i/M_i > 0, which holds by a wide margin (N₂ is at least 0.4 of the mass
everywhere, held by the N₂ fraction to boundary of §9.10); x_i = Y_i M/M_i is linear in Y_i, and nothing in Stage 2 takes a
logarithm or a root of a mass fraction. The step guard in Y replaces the ℓ rule (§9.10). The face reconstruction works in the
unknown, so at second order it reconstructs Y (§9.3; F2-9 for its consequence). `REACTIONS = :on` and `ENERGY = :solve`
require `SPECIES_VAR = :log` (the driver refuses the combination); Stage 3's initial state (§7.3) is built from the Stage-2
mixture fraction, so nothing downstream depends on Stage 2's species variable.

The weighted norm of the Newton kernel (§11.3) uses these natural blocks: {u, v}, {p}, {T}, {ℓ_k}, {ℓ_ω}, {ℓ_i} (or {Y_i})
per species (five blocks), {G}. The block floor protects p, which passes through zero at the outlet. From Stage 3 on the ℓ_i
blocks are weighted by their Y-equivalent inside the march (F3-1, §11.3).

---

## 4. Governing equations

The equations are the Favre-averaged low-Mach-number equations of a reacting ideal-gas mixture with gradient-transport
closures (Pope 2000, S18, ch. 4 and 10; Kee et al. 2003, S31, ch. 3 and 12; neither opened yet), the Wilcox (1998) k-ω
model (S1, not yet opened), and the eddy-dissipation model (Magnussen and Hjertager 1977, S2, opened 1 November 2026: §4.5).
Open S1, S3 and S7 and confirm every equation and constant below against them before Stage 1 is called verified; record the
equation numbers in the code comments and change the status column of `data/parameters.csv`.

### 4.1 Averaging, low-Mach assumptions and notation

- **Steady state.** ∂/∂t = 0 for the model. A pseudo-time derivative is added for the solver only (§12) and vanishes at
  convergence.
- **Low Mach number ("weakly compressible").** The pressure splits into a constant thermodynamic part p_ref = 101325 Pa
  and a dynamic part p (gauge). The density depends on T and composition at p_ref only, never on p (the reference's
  `WeaklyCompressible` setting, §28): ρ = p_ref M/(R T) with M = (Σ_i Y_i/M_i)⁻¹. The jet Mach number is 76/410 ≈ 0.19 in
  the fuel (sound speed ≈ 410 m s⁻¹ at M = 20.2 g mol⁻¹, 292 K) and lower everywhere else; the dynamic pressure ρU²/2 ≈ 2.4 kPa is 2.4 % of p_ref. Acoustic waves, pressure
  work and the pressure dependence of ρ are absent.
- **Favre averages.** u, v, k, ω, T, Y_i, h are density-weighted means; ρ and p are Reynolds means. The model's density
  is the Reynolds mean of the instantaneous density; the ideal-gas law applied to Favre means (ρ̄ = p_ref/(R Σ Ỹ_i T̃/M_i))
  is the standard closure of mean-field RANS with no temperature–composition correlation model, and it is what the
  reference does.
- **No gravity, no swirl, no radiation** (reference settings, §28; radiation is a switch, §22 O-18).
- **Axisymmetry.** ∂/∂θ = 0, w_θ = 0.

Operators in cylindrical coordinates (axisymmetric, no swirl), for a scalar φ and a vector a = (a_r, a_z):

```
∇φ   = (∂φ/∂r, ∂φ/∂z)
∇·a  = (1/r) ∂(r a_r)/∂r + ∂a_z/∂z
```

### 4.2 Continuity and momentum

```
continuity      ∇·(ρ u) = 0                                                                    (kg m⁻³ s⁻¹)

axial (z)       (1/r) ∂(r ρ v u)/∂r + ∂(ρ u u)/∂z = −∂p/∂z + (1/r) ∂(r τ_rz)/∂r + ∂τ_zz/∂z          (N m⁻³)
radial (r)      (1/r) ∂(r ρ v v)/∂r + ∂(ρ u v)/∂z = −∂p/∂r + (1/r) ∂(r τ_rr)/∂r + ∂τ_rz/∂z − τ_θθ/r
```

with the effective (molecular + turbulent, Boussinesq) stress, μ_e = μ + μ_T:

```
τ_rr = μ_e [ 2 ∂v/∂r − (2/3) ∇·u ] − (2/3) ρ k
τ_θθ = μ_e [ 2 v/r   − (2/3) ∇·u ] − (2/3) ρ k
τ_zz = μ_e [ 2 ∂u/∂z − (2/3) ∇·u ] − (2/3) ρ k
τ_rz = μ_e [ ∂v/∂z + ∂u/∂r ]
∇·u  = (1/r) ∂(r v)/∂r + ∂u/∂z
```

- **Pressure in gradient form, stress in divergence form with the hoop term.** The radial equation is written with −∂p/∂r
  (the hoop part of the pressure, p/r, is already inside it: −∂p/∂r = −(1/r)∂(rp)/∂r + p/r). The viscous and turbulent
  stress keeps its hoop term −τ_θθ/r. Section 9.3 gives the discrete forms; the hoop terms on the axis are treated in §6.4.
- **The isotropic part −(2/3)ρk** of the Reynolds stress is part of the Boussinesq closure and is kept (switch
  `TKE_IN_STRESS = :on`, default; `:off` absorbs it into a modified pressure, which then differs from p at the outlet
  condition). Whether the reference keeps it is open decision O-13; its size is (2/3)ρk ≲ 80 Pa against
  ρU²/2 ≈ 2.4 kPa.
- **The dilatation term −(2/3)μ_e∇·u** matters: in the flame ∇·u is large (thermal expansion), and dropping it changes the
  normal stresses where the flow accelerates.

### 4.3 Turbulence: the Wilcox (1998) k-ω model

The reference uses COMSOL's k-ω interface with its default constants (read from the model file, §28): α = 13/25,
β₀ = 9/125, β₀* = 9/100, σ = σ* = 1/2. These are the constants of Wilcox's 1998 model (S1; not yet opened). The equations
(S1, to be confirmed against the book's §4.3, Eqs. 4.36–4.38 in the guide writer's recollection):

```
k:   ∇·(ρ u k) = ∇·[(μ + σ* μ_T) ∇k] + P_k − β* ρ k ω                                              (W m⁻³ = kg m⁻¹ s⁻³)
ω:   ∇·(ρ u ω) = ∇·[(μ + σ μ_T) ∇ω] + α (ω/k) P_k − β ρ ω²                                        (kg m⁻³ s⁻²)
μ_T = ρ k / ω
β   = β₀ f_β,           f_β  = (1 + 70 χ_ω)/(1 + 80 χ_ω),     χ_ω = | Ω_ij Ω_jk S_ki / (β₀* ω)³ |
β*  = β₀* f_β*,         f_β* = 1                            for χ_k ≤ 0
                        f_β* = (1 + 680 χ_k²)/(1 + 400 χ_k²) for χ_k > 0,        χ_k = (1/ω³) ∇k·∇ω
```

with the mean strain and rotation tensors S_ij = ½(∂u_i/∂x_j + ∂u_j/∂x_i), Ω_ij = ½(∂u_i/∂x_j − ∂u_j/∂x_i), and the
production

```
P_k = τ^T : ∇u = μ_T [ 2 S:S − (2/3)(∇·u)² ] − (2/3) ρ k ∇·u
2 S:S = 2 (∂v/∂r)² + 2 (v/r)² + 2 (∂u/∂z)² + (∂v/∂z + ∂u/∂r)²
```

P_k uses exactly the turbulent part τ^T = μ_T(2S − (2/3)(∇·u)I) − (2/3)ρkI of the stress that enters the momentum
equations (§4.10: one Boussinesq stress, used everywhere). With `TKE_IN_STRESS = :off` the last term of P_k goes too.

**The vortex-stretching function in axisymmetric flow (why f_β matters here).** The only non-zero rotation component is
Ω_rz = −Ω_zr = ½(∂v/∂z − ∂u/∂r). Summing Ω_ij Ω_jk S_ki over (r, θ, z) gives

```
Ω_ij Ω_jk S_ki = −Ω_rz² (S_rr + S_zz) = −Ω_rz² (∂v/∂r + ∂u/∂z) = −Ω_rz² (∇·u − v/r)
χ_ω = Ω_rz² |∂v/∂r + ∂u/∂z| / (β₀* ω)³
```

In planar flow this invariant is zero; in a round jet it is not (for incompressible flow it equals Ω_rz² v/r: vortex
stretching by the radial outflow; Pope 1978, S19, opened: its Eq. (12), p. 280, χ = (k/ε)³ Ω_rz² V/r at constant density, used
there in a linear correction C_ε3 χ of the ε equation with C_ε3 = 0.79, Eq. (11); `CHI_W_TENSOR = :Shat` below is Pope's V/r
form; the f_β form stays with Wilcox, S1, not yet opened). Without f_β, two-equation models overpredict the round-jet spreading
rate by tens of per cent (the round-jet/plane-jet anomaly). Our 2D jet depends on it, so f_β is on by default and is a switch
(`F_BETA = :on | :off`). Whether COMSOL's implementation includes f_β and f_β* is open decision O-1 (it is documented by
COMSOL's CFD Module User's Guide, not an input of this guide): the Stage-2 verification against the cold re-solve measures
it (a missing f_β shows up as a 10–20 % different centerline decay rate, an estimate).

**S or Ŝ in χ_ω.** Wilcox 1998 uses S_ki; Wilcox's 2006 model (S20) uses Ŝ_ki = S_ki − ½(∇·u)δ_ki, which removes the
dilatation in variable-density flow; then Ŝ_rr + Ŝ_zz = −v/r and χ_ω = Ω_rz² |v/r|_ε/(β₀* ω)³ with the cell value (v/r)_ij
of §9.3. Default: S (the 1998 model that the reference's constants define). Switch
`CHI_W_TENSOR = :S | :Shat`; open decision O-5. In the cold jet the two differ only through the 1.4:1 density ratio; in the
flame they differ where ∇·u is large.

**Smoothness.** f_β depends on |χ_ω|, which has a kink at χ_ω = 0 (the derivative of f_β with respect to |χ| at 0 is −10).
χ_ω = 0 on the axis and wherever Ω_rz = 0 or ∂v/∂r + ∂u/∂z changes sign, so the kink is visited. Replace |x| by
|x|_ε = √(x² + ε_χ²) − ε_χ with ε_χ = 10⁻⁶ (`fbeta_eps`; χ_ω is dimensionless, values of interest 10⁻³–10). f_β* is C¹ at
χ_k = 0 (value 1, derivative 0 from both sides) and needs no smoothing; its second derivative jumps, which Newton
tolerates.

**No limiters.** The 1998 model has no production limiter, no stress limiter and no cross-diffusion term; do not add any
(they are other models). COMSOL may apply a "mixing length limit" (setting `MixingLengthLimit = Automatic`, §28); its form
is not documented in our inputs; it is not implemented (open decision O-3).

**Values at the boundaries and the free stream** are in §6. The model uses wall functions (§6.3, §29.3 R2); integration to
the wall is a switch for after Tuesday.

### 4.4 Species transport

For the five solved species i ∈ {CO, O₂, CO₂, H₂, H₂O}:

```
∇·(ρ u Y_i) + ∇·j_i = ω̇_i            (kg m⁻³ s⁻¹)          and Y_N2 = 1 − Σ_{i≤5} Y_i
```

The diffusive mass flux j_i is the reference's "Fick's law" with the mixture-diffusion correction on the mole-fraction
gradient (`tcs` settings, §28), plus gradient turbulent transport, corrected so that the six fluxes sum to zero:

```
j_i*  = − ρ D_i^m (M_i / M) ∇x_i  −  ρ D_T,i ∇Y_i                    for all six species (N₂ included)
j_i   = j_i* − Y_i Σ_{k=1}^{6} j_k*                                    (mixture-diffusion correction; Σ_i j_i = 0 exactly)
D_i^m = (1 − Y_i) / Σ_{k≠i} (x_k / D_ik)                               (mixture-averaged; Curtiss–Hirschfelder, S7)
D_T,i = μ_T / (ρ Sc_T,i)
```

- **Molecular part.** −ρ D_i^m (M_i/M)∇x_i = −ρ D_i^m (∇Y_i + Y_i ∇M/M): the mole-fraction-gradient form. The binary
  diffusivities D_ik(T) come from the Fuller–Schettler–Giddings correlation at p_ref (§5.3; decision 6). The reference
  takes them from its thermodynamic package; the difference is measured and enters the agreement budget (§19.5). The
  form (1 − Y_i) is the one consistent with mole-fraction-gradient fluxes (Kee et al. 2003, S31); open S7 and S31 to
  confirm.
- **Turbulent part.** −ρ D_T,i ∇Y_i, the gradient-diffusion hypothesis for the Favre flux ρ̄ \widetilde{u″Y″_i}.
- **Turbulent Schmidt number.** The reference's coupling uses the Kays–Crawford model for mass transfer
  (`MassTurbType = KaysCrawford`, §28). We implement the Kays (1994) correlation (S3; not yet opened) with the species'
  molecular Schmidt number:

```
Sc_T,i = [ 1/(2 Sc_T∞) + C Pe_t,i/√Sc_T∞ − (C Pe_t,i)² (1 − exp(−1/(C Pe_t,i √Sc_T∞))) ]⁻¹
         (code the bracket's last factor as −expm1(−x): 1 − exp(−x) loses all digits for large Pe_t)
Pe_t,i = (μ_T/μ) Sc_i,     Sc_i = μ/(ρ D_i^m),     Sc_T∞ = 0.85,  C = 0.3
```

  Sc_T,i → Sc_T∞ = 0.85 for Pe_t → ∞ and → 2 Sc_T∞ = 1.7 for Pe_t → 0. Because Sc_T,i depends on the species, the turbulent
  fluxes alone do not sum to zero; the correction above is therefore applied to the **total** flux j_i*. Whether COMSOL's
  mass-transfer Kays–Crawford uses the species Schmidt number, which Sc_T∞, and the Weigand (1997, S4) extension is open
  decision O-6. Switch `SCT_MODEL = :kays_crawford | :constant` (constant Sc_T = 0.85 for every species).
- **N₂.** Its flux j_N2 is computed like the others (from ∇x_N2 and ∇Y_N2), corrected, and used in the energy equation
  (§4.6); its transport equation is implied by the five solved species and continuity.
- **The correction uses face values** Y_i,f (§9.3); with it, Σ_i j_i,f = 0 to round-off at every face, so the solved
  species and continuity imply N₂ conservation exactly and mass is never created at a face (the CO₂R gas-closure bug, §21.2).

### 4.5 Reactions: the eddy-dissipation model

The two global reactions, with the reference's stoichiometry (§28):

```
reaction 1:   2 CO + O₂ → 2 CO₂          ν_CO = −2,  ν_O2 = −1,  ν_CO2 = +2
reaction 2:   2 H₂ + O₂ → 2 H₂O          ν_H2 = −2,  ν_O2 = −1,  ν_H2O = +2
```

(The coefficients are read from `data/tables/reactions.csv`, the reference's integer form; the species' element counts a_ei
from `data/tables/species_elements.csv`, written from the chemical formulas. The Stage-0 build added both, F0-3.)

The reference's rate (documentation p. 3, Eq. 2; "infinitely fast", so the mean-value-closure rate never limits and the
rate is the eddy-dissipation rate):

```
r_j = (A ρ / τ_T) · min[ min_{r ∈ reactants of j} ( Y_r / (|ν_rj| M_r) ),  B Σ_{p ∈ products of j} ( Y_p / (ν_pj M_p) ) ]      (mol m⁻³ s⁻¹)
ω̇_i = M_i Σ_j ν_ij r_j                                                                                                        (kg m⁻³ s⁻¹)
A = 4, B = 0.5                        (Magnussen and Hjertager 1977, S2; reference alphaED, betaED)
```

- **The rate does not depend on how the stoichiometry is scaled.** Writing the reactions with ½O₂ halves every ν and
  doubles r_j; ω̇_i = M_i ν_ij r_j is unchanged, and so is the product term. Use the reference's integer form above.
- **Each reaction has one product** (CO₂ for reaction 1, H₂O for reaction 2), so the product sum has one term. This is the
  reference's form (product of the same reaction). S2, opened (Magnussen and Hjertager 1977, Eqs. (1)–(3), p. 720), writes one
  global reaction whose product term is A B (c̄_p/(1 + r_f)) ε/k with c̄_p the mass fraction of **all** products; for a
  one-product reaction (ν_P M_P/(|ν_F| M_F) = 1 + r_f) it equals ours, so the difference is which products are counted. A
  total-products reading would raise the H₂ reaction's product limit about 4.3× and the CO reaction's about 1.3× where the
  product limit is the smallest argument (seed ignition, the flame base). We keep the reference's form (decision 1); do not
  substitute S2's (F4-3).
- **A and B as S2 states them.** A = 4 and B = 0.5 are S2's diffusion-flame values (p. 722, §3.2.1), calibrated with the k-ε
  model (C₂ = 1.79, σ_φ = 0.7) on city-gas flames; "A may depend on the structure of the flame" (p. 720). With τ_T = 1/(β*ω)
  below, our use of A is a conversion to k-ω, not S2's calibration: a stated departure of the reference (and ours) from S2's
  context, never a reason to fit A (§20).
- **The turbulent mixing time τ_T = k/ε** with ε the dissipation rate of k. In the k-ω model the dissipation term of the
  k equation is β* ρ k ω, so ε = β* k ω and τ_T = 1/(β* ω) with β* = β₀* f_β* (default, `TAU_T = :beta_star`). The
  alternative τ_T = 1/(β₀* ω) (`TAU_T = :beta0_star`) is the conversion with the constant C_μ = 0.09; which one COMSOL uses
  is open decision O-7. They differ only where f_β* > 1 (χ_k > 0: the outer edge of the jet).
- **Non-differentiable minimum (hazard 2): replace it by a smooth minimum with stated sharpness.** Write the three
  arguments of reaction j as a₁ (fuel: Y_CO/(2M_CO) or Y_H2/(2M_H2)), a₂ (oxidiser: Y_O2/M_O2) and a₃ (product term:
  B Y_CO2/(2 M_CO2) or B Y_H2O/(2 M_H2O)). Use the negative power mean, evaluated in log form from the unknowns ℓ_i = ln Y_i:

```
m_n(a₁, a₂, a₃) = ( a₁^(−n) + a₂^(−n) + a₃^(−n) )^(−1/n)
ln m_n          = −(1/n) · logsumexp( −n ln a₁, −n ln a₂, −n ln a₃ ),     ln a_k = ℓ_k − ln(|ν| M) (+ ln B for a₃)
r_j             = (A ρ / τ_T) · exp(ln m_n)
```

  Properties (each one is a gate in Stage 3): m_n ≤ min(a_k) always; m_n → min as n → ∞; m_n/min ≥ 3^(−1/n) (at three
  equal arguments; 2^(−1/n) at two); m_n → 0 smoothly when any argument → 0, so a reaction stops when a reactant or the
  product vanishes, as the EDM requires; it is C^∞ for positive arguments; the log-sum-exp form never overflows
  (`logsumexp(x) = xmax + log(Σ exp(x_k − xmax))`; the max inside is a floating-point device: the value and every
  derivative are the same on either side of a switch of the maximising index, so it introduces no kink). Default
  n = 32 (`SMOOTHMIN_N`): the rate is 2.1 % low where two arguments are equal (the stoichiometric surface), 3.4 % where all
  three are, and
  exact to (a_min/a_next)^32 elsewhere. Gate (Stage 3 and Stage 4): n = 16, 32, 64; every key output changes by ≤ 0.25 %
  between 32 and 64, and the extrapolation in 1/n is reported.
- **The reaction-rate regularization of the reference** (damping limit 10⁻⁶ on each species of each reaction, §28) is a
  COMSOL device whose form is not documented in our inputs. It is not reproduced by default (our unknowns cannot go
  negative and the smooth minimum vanishes with its arguments). Switch `RATE_REG = :off | :damp` multiplies each fuel and
  oxidiser argument a_k by Y_k/(Y_k + 10⁻⁶) as a sensitivity (open decision O-8): it changes the rate only where a species
  is below about 10⁻⁵.
- **"Reactions off" is a zero rate on this code path** (§29.3 R15): `REACTIONS = :off` multiplies r_j by zero (A × 0, as the
  reference's cold run sets A = 0); there is no separate code path. Every residual entry then equals the Stage-2 entry plus an
  exact zero, and every Jacobian entry likewise (the structural pattern of §9.5 is the same with and without reactions), so
  G3.1's bit-identical regression tests the path the reacting runs use. **The one allowed branch:** with species in Y
  (`SPECIES_VAR = :y`, Stage 2) the reaction block is not evaluated at all, because the rate is computed from ℓ = ln Y and an
  iterate may hold a small negative Y (ln Y undefined, and NaN × 0 is NaN); the driver refuses `REACTIONS = :on` with species in
  Y. So "rate × 0" is the ℓ form's `:off`, and the Y form's `:off` skips the block; G3.1 tests both (§14.5 task 2).
- **Element conservation is exact by construction**: Σ_i a_ei ω̇_i/M_i = Σ_j r_j Σ_i a_ei ν_ij = 0 for each element e
  (C, H, O, N) because each reaction is element-balanced. In floating point it is round-off (§15.6).
- **Heat of reaction** is not a separate source in our energy equation: it is contained in the species enthalpies (§4.6).
  Adding an explicit source on top would count it twice (§4.10).
- **The seeds.** The coflow carries Y = 10⁻⁵ of CO, CO₂, H₂ and H₂O (the reference's ignition device). Through the product
  term they make the cold mixing state unstable where turbulence is strong; they are kept (decision 1; switch
  `COFLOW_SEEDS`).

### 4.6 Energy

The reference solves for T with the heat of reaction as a source (§28; hazard 5). We keep T as the unknown and write the
**residual in conservative total-enthalpy form**, which conserves energy exactly in the integrated FV form:

```
∇·(ρ u h) = ∇·(λ_eff ∇T) − ∇·( Σ_{i=1}^{6} h_i j_i ) + Q_vd                                     (W m⁻³)
h  = Σ_i Y_i h_i(T),       h_i(T) = H_i(T)/M_i  (NASA, includes the enthalpy of formation; §5.2)
λ_eff = λ + c_p μ_T / Pr_T
Pr_T  = [ 1/(2 Pr_T∞) + C Pe_t/√Pr_T∞ − (C Pe_t)² (−expm1(−1/(C Pe_t √Pr_T∞))) ]⁻¹,   Pe_t = (μ_T/μ) Pr,  Pr = μ c_p/λ,  Pr_T∞ = 0.85, C = 0.3
Q_vd  = μ_e [ 2 S:S − (2/3)(∇·u)² ]                                                             (viscous dissipation)
```

**Equivalence with the reference's temperature form.** With continuity and the species equations, ∇·(ρuh) = ρu·∇h =
ρ c_p u·∇T + Σ_i h_i ρu·∇Y_i = ρ c_p u·∇T + Σ_i h_i (ω̇_i − ∇·j_i), and ∇·(Σ h_i j_i) = Σ h_i ∇·j_i + Σ c_p,i j_i·∇T.
Substituting:

```
ρ c_p u·∇T = ∇·(λ_eff ∇T) − Σ_i h_i ω̇_i − (Σ_i c_p,i j_i)·∇T + Q_vd
```

which is the temperature equation with the heat of reaction Q_r = −Σ h_i ω̇_i and the enthalpy-diffusion term
−(Σ c_p,i j_i)·∇T. The two forms are the same continuum equation if and only if the reference includes the
enthalpy-diffusion term. Whether it does is open decision O-9 (its energy equation is documented in COMSOL's Nonisothermal
Reacting Flow theory, not an input here). Our default keeps it, because the conservative form requires it and because it
is not small: H₂ has c_p,i ≈ 14.5 kJ kg⁻¹ K⁻¹ against ≈ 1.1–1.3 for the other species, and its diffusive flux is large on the
fuel side of the flame. Switch `ENTHALPY_DIFFUSION = :on | :off`; with `:off` the species enthalpies in the diffusive term
are evaluated at the temperature of the receiving cell (§9.3), which reproduces the temperature form without the term and
is deliberately non-conservative; the energy audit then reports the defect.

- **Viscous dissipation** is on in the reference (`includeViscousDissipation = 1`, §28). Its size is bounded by the jet's
  kinetic-energy flux, ½ ṁ U² ≈ 3 W against 9.7 kW of heat release (3×10⁻⁴). We include Q_vd with μ_e = μ + μ_T (the mean
  dissipation including the work of the turbulent stress; under local equilibrium, P_k = ρε, and globally up to the k
  fluxes through the boundaries, this is the turbulent dissipation that becomes heat); the turbulent dissipation ρε is
  therefore **not** added separately (§4.10). Switch `VISC_DISS`; open
  decision O-10 (and what COMSOL's `includeIrreversibleLosses` adds).
- **No pressure work** (low Mach), **no radiation** (switch `RADIATION`, Stage 5 only, §22 O-18), **no Dufour or Soret**.
- **Kays–Crawford Pr_T** (reference `ThermalTurbType = KaysCrawford`, §28; Kays 1994, S3). Note that with the reference's
  constants μ = 10⁻⁵ Pa s and λ = 0.1 W m⁻¹ K⁻¹ the molecular Prandtl number is Pr = μc_p/λ ≈ 0.10 (coflow at 292 K) to 0.17 (hot products), about a fifth of a
  real gas's; Pe_t = (μ_T/μ)Pr is correspondingly small and Pr_T sits between 0.85 and 1.7 over much of the jet. This is a
  consequence of the reference's choices (register R3, R4), kept by default.
- **Recovering T from h** is never needed in the residual (T is the unknown). It is needed for initial states (§7.3) and
  diagnostics: Newton on h(T, Y) − h_target with c_p as the derivative, from T = 1500 K, ≤ 20 iterations to 10⁻¹³ relative
  (rows `Th_T0`, `Th_maxit`, `Th_tol`). **The 1000 K gap** (F0-7, §5.2): the two NASA intervals give h values at 1000 K that
  differ by up to 1.6×10⁻⁹ relative (7×10⁻⁵ J kg⁻¹ in the fuel), so a target inside the gap has no root and Newton oscillates
  across 1000 K (by ±4.5×10⁻⁸ K, never meeting 10⁻¹³). When an iterate crosses 1000 K and the target lies between the two
  intervals' values there (both evaluated in the arithmetic of the mixture enthalpy, with a slack of 8 eps Σ|Y_i h_i|), return
  1000 K (error ≤ gap/c_p ≈ 5×10⁻⁸ K); AD through the inversion uses one implicit-function step at the converged value. The
  energy rows inherit the same 10⁻⁹-relative jump: a cell that converges within ~10⁻⁶ K of 1000 K can floor its row's relative
  residual near 10⁻⁹, which REL_RES_TOL (measured, §11.7) must allow.
- **Stages 2–3: the energy equation is not solved**; T ≡ T₀ (`ENERGY = :frozen`). Stage 4: `ENERGY = :solve`.

**Mixture fraction (diagnostic; also the initial state).** Bilger's definition (S23; the TNF data use it, SANDchnDoc11
p. 5), from the element mass fractions Y_e = Σ_i a_ei W_e Y_i/M_i (W_e the atomic weight):

```
β(Y)  = 2 Y_C/W_C + Y_H/(2 W_H) − Y_O/W_O
Z     = (β − β_ox) / (β_fuel − β_ox)
```

with β_fuel and β_ox from the model's own inlet compositions (open decision O-21). The stoichiometric value with the
reference's coflow is Z_st = 0.27476 (0.27484 without the seeds), with real air 0.29595 (derived); the TNF documentation
gives 0.295 for the humid laboratory air. Z is conserved by the reactions; with differential molecular diffusion it is not
exactly a passive scalar. It is computed from the solution, never solved for.

**Burke–Schumann state (complete, infinitely fast chemistry; initial states and bounds only).** With Y_i^ox, Y_i^fuel the
stream compositions and Y_i^st the complete-combustion products at Z_st (all CO → CO₂, all H₂ → H₂O, O₂ = 0 exactly by the
definition of Z_st; the coflow's seed CO and H₂ are part of the oxidiser stream, so on the lean side Y^BS keeps a fraction
(1 − Z/Z_st) of them, which is harmless for an initial state):

```
Y_i^BS(Z) = Y_i^ox + (Z/Z_st) (Y_i^st − Y_i^ox)                     for Z ≤ Z_st
Y_i^BS(Z) = Y_i^st + ((Z − Z_st)/(1 − Z_st)) (Y_i^fuel − Y_i^st)     for Z > Z_st
h^BS(Z)   = Z h_fuel(T₀) + (1 − Z) h_ox(T₀),        T^BS(Z) from h(T, Y^BS(Z)) = h^BS(Z)
```

The rich side is the linear mixture of products and fuel (CO and H₂ burn in proportion to their supply; open decision
O-17). The adiabatic flame temperature at Z_st is 2242.0 K for the reference's coflow and 2365.1 K for real air (derived),
the maximum of T^BS(Z) (2241.3 K at Z = 0.275 on a grid of 2000 points) sits at Z_st.

### 4.7 Equation of state and closures

One function per closure, used by every term that needs it (§4.10, §21.2):

```
M     = 1 / Σ_{i=1}^{6} (Y_i / M_i)                     mixture molar mass                    kg mol⁻¹
x_i   = Y_i M / M_i                                     mole fraction
ρ     = p_ref M / (R T)                                 p_ref = 101325 Pa, R = 8.314462618    kg m⁻³
c_p   = Σ Y_i c_p,i(T),  c_p,i = C_p,i(T)/M_i           (NASA eq. 1, §5.2)                    J kg⁻¹ K⁻¹
h     = Σ Y_i h_i(T)                                    (NASA eq. 2)                           J kg⁻¹
μ     = 1.0×10⁻⁵ Pa s (constant; `MU_MODEL = :constant`)
λ     = 0.1 W m⁻¹ K⁻¹ (constant; `LAMBDA_MODEL = :constant`)
μ_T   = ρ k / ω = ρ exp(ℓ_k − ℓ_ω)
D_ik  = Fuller (§5.3) at (T, p_ref);   D_i^m as §4.4
```

### 4.8 Integrated finite-volume residuals (critical)

Write every balance in **integrated** form over its control volume, never divided by the volume (Li-ion §4.9, CO₂R §6.4):
the divided form puts 1/V into the Jacobian, which here spans the factor 10⁸ between a 2.5 µm wall cell and a 10 mm coflow
cell, and slows or breaks Newton. With fluxes computed once per face and added to the two neighbours with opposite signs,
every balance closes to round-off up to the row residuals. The residual rows and their units (per radian):

| Row | Residual F (= 0 at convergence) | Unit |
|---|---|---|
| continuity, scalar cell c | Σ_faces ṁ_f,out + V_c (ρ_c − ρ_c°)/Δτ_c | kg s⁻¹ |
| axial momentum, u-face | Σ_faces (ṁ u)_f,out − Σ_faces (τ·n A)_f,z + (p_N − p_S) A_z − (hoop: none) + V_u ((ρu) − (ρu)°)/Δτ_u | N |
| radial momentum, v-face | Σ_faces (ṁ v)_f,out − Σ_faces (τ·n A)_f,r + (p_E − p_W) V_v/(r_E − r_W) + τ_θθ (r_E − r_W) Δz + V_v ((ρv) − (ρv)°)/Δτ_v | N |
| k, scalar cell | Σ_faces (ṁ k − Γ_k A ∂k/∂n)_f,out − V_c (P_k − β* ρ k ω) + V_c (ρk − (ρk)°)/Δτ_c | W |
| ω, scalar cell | Σ_faces (ṁ ω − Γ_ω A ∂ω/∂n)_f,out − V_c (α ω P_k/k − β ρ ω²) + V_c (ρω − (ρω)°)/Δτ_c | kg s⁻² |
| species i, scalar cell | Σ_faces (ṁ Y_i + j_i·n A)_f,out − V_c ω̇_i + V_c (ρY_i − (ρY_i)°)/Δτ_c | kg s⁻¹ |
| energy, scalar cell | Σ_faces (ṁ h − λ_eff A ∂T/∂n + Σ_k h_k j_k·n A)_f,out − V_c Q_vd + V_c (ρh − (ρh)°)/Δτ_c | W |
| pressure gradient G (Stage 1) | Σ_cells ρ u A_z − ṁ_jet/(2π) | kg s⁻¹ |

(Signs: residual = net outflow − source; °: the previous pseudo-time level; the pseudo-time terms vanish at convergence and
are absent when CFL → ∞, §12.) The exact discrete forms of every flux, including the r-weighting and the hoop terms, are in
§9.3; the boundary faces are in §6. The τ_θθ term of the radial row is the hoop source integrated with the r-weight:
∫∫(τ_θθ/r) r dr dz = τ_θθ (r_E − r_W) Δz over the v-volume between the cell centres r_W and r_E (§9.3).

### 4.9 Equations by stage

| Stage | Continuity, momentum (4.2) | k-ω (4.3) | Species (4.4) | Reactions (4.5) | Energy (4.6) | ρ from |
|---|---|---|---|---|---|---|
| 1 | 1D fully developed: axial momentum with G; no continuity row | 1D | — | — | — (T₀) | fuel at T₀ (constant) |
| 2 | 2D | 2D | 2D, mixing only | off (`REACTIONS = :off`) | frozen T₀ | composition (T₀) |
| 3 | 2D | 2D | 2D | on | frozen T₀ | composition (T₀) |
| 4 | 2D | 2D | 2D | on | solved | composition and T |
| 5 | as 4, on a mesh sequence, with switches | | | | | |

### 4.10 Double-counting and consistency audit

Every physical effect, every equation it enters, and the rule that keeps it single (rule N21; our CO₂R audit found ten
defects of this kind):

| Effect | Enters | Rule |
|---|---|---|
| Boussinesq turbulent stress τ^T (with −(2/3)ρk) | momentum (§4.2); P_k (§4.3); Q_vd (§4.6) | one function `reynolds_stress` returns τ^T; P_k = τ^T:∇u from it; Q_vd uses μ_e·Φ and **not** ρε in addition |
| μ_T = ρk/ω | momentum, k, ω, species (D_T), energy (λ_T) | one function; never a separately limited μ_T in one equation only |
| turbulent species flux −ρD_T,i∇Y_i | species; energy via Σ h_i j_i | the energy equation's λ_T∇T is conduction only; never add a turbulent enthalpy flux −(μ_T/Pr_T)∇h on top (with Pr_T = Sc_T the two together already are that flux) |
| mixture-diffusion correction | species (all six) | applied once, to the total (molecular + turbulent) flux, at the face |
| heat of reaction | energy, through h_i(T) including ΔfH | never also an explicit source Q_r in the h-form (only in the T-form diagnostic) |
| enthalpy of the diffusing species | energy | Σ_k h_k(T_f) j_k,f once per face with the same j_k,f as the species rows |
| density | every row | one function ρ(T, Y) at p_ref; at faces, one interpolation rule (§9.3) used by continuity, momentum and scalars alike |
| ε (for τ_T) | k destruction; EDM time scale | τ_T = k/ε with the same ε = β* k ω that the k equation destroys (`TAU_T = :beta_star`) |
| c_p | λ_T = c_p μ_T/Pr_T; T(h) inversion; Pr | NASA mixture c_p, one function |
| N₂ | closure | Y_N2 = 1 − ΣY_i in cells; at faces, the convected value is 1 − ΣY_i,f (§9.3), so Σ species convective fluxes = ṁ exactly |
| the seeds (10⁻⁵ in the coflow) | inlet values of 4 species | only at the coflow inlet; never as a floor anywhere else |
| the inlet trace Y_trace = 10⁻²⁰ | inlet values of O₂, CO₂, H₂O in the fuel; the minimum of constructed initial states | a boundary and initial value only (§3.6, §6.2), never a floor in the residual |

---

## 5. Material properties and tables

Every value is in `data/parameters.csv` or `data/tables/*.csv` with its source, page and status, and is read by the code
from there (one source of truth, §8.1). The tables below are reading aids.

### 5.1 What is constant, what is a function, and the validity ranges

| Property | Model (reference default) | Source | Validity range | Range visited (estimate) |
|---|---|---|---|---|
| c_p,i(T), h_i(T) | NASA 9-coefficient polynomials, two intervals | NASA/TP-2002-211556 (opened), §5.2 | 200–6000 K | 292–2300 K |
| ρ | ideal gas at p_ref = 101325 Pa | §4.7 | — | 0.15–1.21 kg m⁻³ |
| μ | 1.0×10⁻⁵ Pa s, constant | reference parameter `mu_mix` | — | — |
| λ | 0.1 W m⁻¹ K⁻¹, constant | reference parameter `k_mix` | — | — |
| D_ik(T) | Fuller–Schettler–Giddings at p_ref | Fuller et al. 1966 (S5, not yet opened), §5.3 | to be read in S5 | 292–2300 K |
| M_i | NASA molecular weights | NASA/TP-2002-211556 (opened) | — | — |

**Never extrapolate a property beyond its stated range.** The NASA fits end at 200 K and 6000 K; an evaluation outside
[200, 6000] K is an error (raise, with the decoded cell), not an extrapolation. A Newton trial point outside the range is
rejected by the step guard before evaluation (§9.10). Fuller's range is to be read in S5; until then, log the maximum T
at which D_ik is evaluated and report it at every gate.

### 5.2 Thermodynamics: NASA polynomials

From NASA/TP-2002-211556 (McBride, Zehe and Gordon 2002; opened 2026-10-31), p. 2, Eqs. (1)–(3), with T in K:

```
C_p°(T)/R = a1 T⁻² + a2 T⁻¹ + a3 + a4 T + a5 T² + a6 T³ + a7 T⁴                                   (1)
H°(T)/(RT) = −a1 T⁻² + a2 ln(T)/T + a3 + a4 T/2 + a5 T²/3 + a6 T³/4 + a7 T⁴/5 + b1/T               (2)
S°(T)/R   = −a1 T⁻²/2 − a2 T⁻¹ + a3 ln T + a4 T + a5 T²/2 + a6 T³/3 + a7 T⁴/4 + b2                 (3)
```

H° is on the NASA scale, H°(298.15 K) = Δ_fH°(298.15 K), so h_i contains the enthalpy of formation and the heat of
reaction follows from it (§4.6). Coefficients for the two intervals 200–1000 K and 1000–6000 K of the six species are in
`data/tables/nasa9_coefficients.csv` (Appendix D: CO p. 84, CO₂ p. 85, H₂ p. 130, H₂O p. 131, N₂ p. 156, O₂ p. 166). The
brief names "NASA 7-coefficient polynomials" and this report together; the report publishes the 9-coefficient form above,
and the 7-coefficient form is not in it. We use the 9-coefficient fits of the cited report (open decision O-15).

**Interval switch at 1000 K.** The fits are constrained to match at 1000 K (NASA/TP-2002-211556 p. 3), but only to the
precision of the printed coefficients. Stage 0 measures the jumps of C_p, H and S at 1000 K between the two intervals
(expect ≤ 10⁻⁶ relative; measured 2×10⁻¹⁰–3.8×10⁻⁹ in c_p/R and 1.3×10⁻¹⁰–1.6×10⁻⁹ in H/RT, F0-7). So h and c_p are
continuous to about 10⁻⁹ relative, not exactly: the Jacobian is continuous to that precision, dc_p/dT jumps, and the T(h)
inversion needs the gap rule of §4.6. Select the interval from the Float64 value of T (`ForwardDiff.value(T) <
1000.0`), then evaluate the polynomial on the Dual, as the Li-ion guide does for tables (§5 there).

**Comparison with the reference's thermodynamics** (documentation Tables 1–2, p. 7; our values derived from the NASA
coefficients by `scripts/derived_quantities.py`):

| Species | Δ_fH° 298 K, kJ mol⁻¹: NASA / COMSOL / its Ref. 6 | C_p 300 K, J mol⁻¹ K⁻¹: NASA / COMSOL / Ref. | C_p 2000 K: NASA / COMSOL / Ref. |
|---|---|---|---|
| N₂ | 0 / 0 / 0 | 29.125 / 29.142 / 29.075 | 35.970 / 36.368 / 35.987 |
| H₂ | 0 / 0 / 0 | 28.849 / 28.857 / 28.878 | 34.276 / 34.528 / 34.238 |
| O₂ | 0 / 0 / 0 | 29.387 / 29.395 / 29.330 | 37.784 / 37.882 / 37.790 |
| H₂O | −241.826 / −241.82 / −241.84 | 33.596 / 33.602 / 33.468 | 51.755 / 51.193 / 51.145 |
| CO | −110.535 / −110.53 / −110.54 | 29.143 / 29.136 / 29.035 | 36.242 / 36.591 / 33.254 |
| CO₂ | −393.510 / −393.98 / −393.55 | 37.220 / 37.225 / 37.101 | 60.334 / 61.078 / 54.363 |

The reference's own heat capacities differ from NASA by up to 1.2 % at 2000 K (CO₂, N₂); its literature column for CO and
CO₂ at 2000 K is far below both (it is Ref. 6/7 of the reference, not our concern). A 1 % difference in mixture c_p
changes a temperature rise of 1950 K by about 20 K. Stage 0 measures it: the adiabatic flame temperature at Z_st with the
NASA c_p and with the `PROPS_CP = :comsol_ratio` variant (a diagnostic only): for each species the ratio
ρ_i(T) = C_p,i^COMSOL/C_p,i^NASA is taken at 300 K and 2000 K (COMSOL values from `data/tables/comsol_cp_table2.csv`), interpolated linearly in T between
them and held constant outside [300, 2000] K; c_p,i^C = ρ_i(T) c_p,i^NASA and h_i^C(T) = h_i^NASA(298.15 K) +
∫_{298.15}^{T} c_p,i^C dT′ (Gauss–Legendre, AD-safe; the enthalpy of formation is unchanged). The integrand has kinks at 300 K
and 2000 K (the ratio's ends) and at 1000 K (the NASA interval switch), so one rule across them is inaccurate: apply the
8-point rule (row `cp_ratio_gl_n`) on each smooth sub-interval between 298.15 K, the kinks that lie inside (298.15 K, T), and T
(F0-5; test: dh^C/dT by AD equals c_p^C to 10⁻⁹ away from the kinks). T_ad(Z_st) with this variant: 2233.32 K, −8.7 K from
NASA (Stage 0). The difference enters the agreement budget (§19.5).

### 5.3 Binary diffusivities: Fuller–Schettler–Giddings

```
D_ik = 1.00×10⁻⁷ · T^1.75 · √(1/M_i + 1/M_k) / ( (p/1 atm) · (v_i^{1/3} + v_k^{1/3})² )        m² s⁻¹
       (T in K, M in g mol⁻¹, v in cm³ mol⁻¹; the published form is 1.00×10⁻³ in cm² s⁻¹)
```

Prefactor and exponent as in the CO₂R guide v7.2 §6.3 (which cites Perry's 9th edition); the primary source S5 is not yet
opened. The equivalent SI form with p in Pa has the prefactor 1.013×10⁻² (= 10⁻⁷ × 101325); combining that prefactor with p
in atm gives values 10⁵ times too large. The code uses the form above with p_ref/101325 Pa. Diffusion volumes
(`data/tables/fuller_diffusion_volumes.csv`; status "primary source NOT yet opened"):

| Species | CO | O₂ | CO₂ | H₂ | H₂O | N₂ |
|---|---|---|---|---|---|---|
| v (cm³ mol⁻¹) | 18.9 | 16.6 | 26.9 | 7.07 | 12.7 | 17.9 |

The 1969 revision (Fuller, Ensley and Giddings, S30) changes several of these; which table to use is open decision O-4
(recommendation: the 1966 table, the one decision 6 names). Magnitudes at 1 atm (derived with these values): D(H₂–N₂) =
7.3×10⁻⁵ m² s⁻¹ at 292 K and 2.1×10⁻³ at 2000 K; D(O₂–N₂) = 2.0×10⁻⁵ at 292 K and 5.8×10⁻⁴ at 2000 K. In the fuel at
292 K the mixture-averaged D_H2^m = 1.0×10⁻⁴ m² s⁻¹, so Sc_H2 = μ/(ρD) = 0.12 with the reference's μ: hydrogen diffuses
molecularly almost ten times faster than momentum. Where μ_T/μ ≫ 10 this is irrelevant; in the pipe's viscous sublayer,
behind the lip and in the slow coflow it is not.

### 5.4 Viscosity and conductivity

Constant (the reference's `mu_mix`, `k_mix`; register R3, R4). The jet Reynolds number with μ = 10⁻⁵ Pa s is 29,363,
against the experiment's 16,711 (ν = 2.083×10⁻⁵ m² s⁻¹, SANDchnDoc11 Table 1; derived). The physical alternatives
(`MU_MODEL = :mixture`, `LAMBDA_MODEL = :mixture`: Chapman–Enskog species viscosities and conductivities with Wilke's
mixing rule, S27–S29) are Stage-5 switches, built only if Researcher B decides so (O-18); their sources are Priority 3.
`MU_MODEL = :fuel_value` (μ = 1.757×10⁻⁵ Pa s everywhere, the experiment's fuel viscosity; derived) is the cheap variant
used in Stage 1 to compare with the measured exit profile at the experiment's Reynolds number (§14.3).

### 5.5 Molar masses and atomic weights

From the NASA records (opened): M_CO = 28.0101, M_O2 = 31.9988, M_CO2 = 44.0095, M_H2 = 2.01588, M_H2O = 18.01528,
M_N2 = 28.0134 g mol⁻¹. The atomic weights used for element mass fractions and Bilger's Z are the ones these imply:
W_O = M_O2/2 = 15.9994, W_H = M_H2/2 = 1.00794, W_N = M_N2/2 = 14.0067, W_C = M_CO2 − M_O2 = 12.0107 g mol⁻¹. Using these
(and not a separate atomic-weight table) makes every element balance close to round-off (§15.6). The element counts a_ei
are read from `data/tables/species_elements.csv` (F0-3); the 298.15 K reference of the enthalpy scale from row
`T_ref_formation` (verified: NASA/TP-2002-211556 p. 2, Eqs. 4–5).

### 5.6 AD-safe evaluation

```julia
"Molar cp/R and H/(RT) of species s at T; AD-safe: interval from the Float64 value, polynomial on the Dual."
function nasa_cp_h(tab::NASA9, s::Int, T::Real)
    Tv = ForwardDiff.value(T)
    (200.0 <= Tv <= 6000.0) || throw(DomainError(Tv, "NASA fit range exceeded (species $s)"))
    a = Tv < 1000.0 ? tab.lo[s] : tab.hi[s]            # NTuple{9,Float64}: a1..a7, b1, b2
    iT = inv(T); lT = log(T)
    cpR = a[1]*iT^2 + a[2]*iT + a[3] + a[4]*T + a[5]*T^2 + a[6]*T^3 + a[7]*T^4
    hRT = -a[1]*iT^2 + a[2]*lT*iT + a[3] + a[4]*T/2 + a[5]*T^2/3 + a[6]*T^3/4 + a[7]*T^4/5 + a[8]*iT
    return cpR, hRT
end
```

**Gas constant of the fits.** The report's fits are of C_p/R, H/(RT), S/R with R = 8.314510 J mol⁻¹ K⁻¹ (its notation list,
p. 7; opened), so convert them with that R (row `R_NASA`): with CODATA 2018's 8.314462618 the tabulated Δ_fH°(298.15) are
missed by 5.7×10⁻⁶ relative. The ideal-gas law uses CODATA R (row `R_gas`); the 5.7×10⁻⁶ difference in ρ is immaterial.

Test (Stage 0): `ForwardDiff.derivative(T -> R*T*hRT(T), T)` equals R·cpR(T) to 10⁻¹⁰ relative at 300, 999.9, 1000.1 and
2500 K (the polynomials are exact antiderivatives), and H°(298.15) of each record equals its Δ_fH° to the tolerances of
gate G0.2.

---

## 6. Boundary conditions

### 6.1 The rule for Dirichlet values (lesson from our builds)

**Impose a boundary value through the boundary face flux, never by overriding a control volume's residual row.** The
boundary value acts as a ghost neighbour at the distance from the first cell centre to the face. In our CO₂R model,
overriding the first cell's row with φ_s = V decoupled the boundary current and broke charge conservation (|Δi|/i ≈ 2);
the ghost-face flux keeps the row's balance intact and makes the boundary flux part of every audit (§15.6). Here: inlet
values of T, Y, k, ω; wall values of k (0) and ω (§6.3); the no-slip and no-penetration velocities enter as face values
in the momentum fluxes. A prescribed **face velocity** (inlet u, wall u and v, axis v) is not an unknown at all (§3.4); the
mass flux through that face is then data, not a row.

```julia
# example: diffusive flux of a scalar through a boundary face with value φ_b, first cell c at distance d_b
flux_out = -Γ_c * (φ_b - φ[c]) / d_b * A_f        # positive out of cell c; added to row c like any face flux
```

### 6.2 Inlets (z = 0)

| Quantity | Fuel inlet, 0 ≤ r < D/2 | Coflow inlet, D/2 + t_w < r < W |
|---|---|---|
| u (axial face velocity, prescribed) | u_in(r) of the Stage-1 solution (fully developed pipe flow, bulk velocity U_b = 76.0 m s⁻¹ exactly) | U_cf = 0.7 m s⁻¹ |
| v | 0 | 0 |
| k | k_in(r) of Stage 1 | k_cf = (3/2)(I_T U_cf)² = 7.35×10⁻⁵ m² s⁻², I_T = 0.01 |
| ω | ω_in(r) of Stage 1 | ω_cf = k_cf^{1/2}/((β₀*)^{1/4} L_T) = 34.18 s⁻¹, L_T = 0.1 D |
| Y_i | from x = 0.4/0.3/0.3 CO/H₂/N₂: Y_CO = 0.554304, Y_H2 = 0.029920, Y_N2 = 0.415777; O₂, CO₂, H₂O = Y_trace = 10⁻²⁰ (N₂ reduced by 3×10⁻²⁰) | Y_O2 = 0.21, Y_CO = Y_CO2 = Y_H2 = Y_H2O = 10⁻⁵, Y_N2 = 0.78996 |
| T | T₀ = 292 K | T₀ = 292 K |

(Values derived; `data/derived_quantities.csv`.) The inlet trace Y_trace = 10⁻²⁰ replaces the reference's exact zeros (O₂,
CO₂, H₂O in the fuel) so that no logarithmic unknown is driven toward −∞ (§3.6); its effect on any output is below
round-off (deviation D13). How they enter:

- **Mass and convective fluxes.** The inlet face mass flux is ṁ_f = ρ_in u_in A_f with ρ_in from the inlet T and Y. The
  convective flux of a scalar is ṁ_f φ_in (the inflow carries the inlet value; no upwinding question arises because the
  flow enters).
- **Diffusive fluxes** through the inlet face use the ghost value φ_in at the half-cell distance (§6.1). For k and ω the
  physical values are used (k_in and ω_in are Stage-1 cell values, so they are positive; no logarithm is taken of an
  inlet value).
- **Fuel inlet profile on the same grid.** Solve Stage 1 on exactly the cells of the 2D mesh's jet block (r ∈ [0, D/2]),
  so u_in, k_in and ω_in are cell values and the discrete mass flow Σ ρ_F u_in,i r_i Δr_i equals ṁ_jet/(2π) =
  1.0562×10⁻³/(2π) kg s⁻¹ rad⁻¹ to round-off (the Stage-1 constraint row, §4.8). Re-solve Stage 1 on each mesh of a mesh
  study (seconds). This replaces COMSOL's "fully developed flow" inlet feature, which solves its own auxiliary problem
  with its own wall treatment (open decision O-12; deviation D9).
- **The coflow inlet conversion** k = (3/2)(I U)², ω = k^{1/2}/(β₀*^{1/4} L_T) is the standard one; that COMSOL uses
  exactly it (with U the inlet speed) is open decision O-11. ν_T/ν at the coflow inlet is 0.26 (derived): the coflow is
  nearly laminar.
- **The inlet corner** between the fuel inlet and the pipe wall: the wall cell's inlet face carries u_in of that cell
  (non-zero, the Stage-1 cell value) and the wall face carries u = 0; no special treatment.

### 6.3 Walls: the pipe's inner and outer surfaces and the lip top

The pipe wall occupies the blocked cells r ∈ [D/2, D/2 + t_w], z ∈ [0, L_p]. Its fluid-facing faces are the inner wall
(r = D/2, 0 < z < L_p), the outer wall (r = D/2 + t_w, 0 < z < L_p) and the lip top (z = L_p, D/2 < r < D/2 + t_w).
d_w is the distance from the wall to the adjacent cell centre (half the cell width normal to the wall); the cell is the
**wall cell** P of that face. Species: zero flux; energy: adiabatic; in both treatments.

**Two treatments; the model uses wall functions** (`WALL_TREATMENT = :wallfunction`, the default since the review, §29.3
R2). The reference's first node off the pipe's inner wall is 0.0525 mm away, y⁺ ≈ 18 with the Blasius friction velocity
(measured from its exported nodes, `comsol_reference/README.md`), so its automatic wall treatment runs as wall functions, and
decision 5's own rule (follow the reference's effective regime) makes wall functions our model. Integration to the wall
(`:integrate`) is kept at the end of this section as a switch for after Tuesday, with its own mesh family (M1+, §9.1) and
gate (G1.5).

**Where our wall cells sit, and the form that follows.** The decision's y⁺ values (18 on M0, 9 on M0×2) are at COMSOL's first
node, one element from the wall. Our first unknowns sit at the cell centre, half a cell from the wall: y_P⁺ = d_w u_τ/ν ≈ 9.2
on M0 and ≈ 4.6 on M0×2 on the pipe's inner wall (u_τ = 4.17 m s⁻¹, ν = 1.185×10⁻⁵ m² s⁻¹; rows `wall_cell_yplus_*` of
`data/derived_quantities.csv`). On the outer (coflow-side) wall, in a nearly laminar 0.7 m s⁻¹ boundary layer, y_P⁺ is of
order 0.1 (estimate), and on the lip top, under the recirculation, a few. Reichardt's law is valid through the viscous
sublayer, the buffer layer and the log layer, so τ_w is right on every wall. Log-layer forms of the ω target and of the
wall-cell production are not: below y⁺ ≈ 11 they put ω too low (by a factor ≈ 2 at y⁺ = 4.6), and on the laminar outer wall
they would produce turbulence (|τ_w| u_k/(κ y_P) exceeds the coflow's own dissipation by a factor of order 10³; estimate) in
the boundary layer that feeds the lip's outer shear layer, where the flame anchors. **The default form is therefore
y⁺-insensitive** (`WF_FORM = :blended`): the ω target blends the viscous-sublayer asymptote with the log value, and the
production is the constant-stress-layer value μ_T (τ_w/μ_e)², which equals ρ u_τ³/(κ y) in the log layer (μ_T = ρκu_τy ≫ μ)
and the resolved μ_T (u_∥/y_P)² in the sublayer; it contains no |·|. The reference's automatic wall treatment is likewise
described as a blend of a low-Reynolds and a wall-function formulation (COMSOL's documentation, not an input here: a lead).
The log-layer-only form of the review is kept as `WF_FORM = :log` and run as a sensitivity (G1.5w; Stage 2 and 4 ablations).
This default was set in the review pass after the third cold read (findings 2, 14 and 23 of `build_history/audit3_report.md`);
Researcher B confirmed it on 31 October 2026, before the freeze (O-27, closed).

**Wall functions (`WALL_TREATMENT = :wallfunction`, the default).** A k-based velocity scale (the Launder–Spalding form, S33,
not yet opened) keeps every quantity an explicit, smooth function of the current unknowns (no inner iteration, no history).
On each wall face, with P the wall cell, y_P = d_w, u_∥ the wall-parallel velocity at P (u for the pipe walls: the mean of
the cell's two axial face velocities; v for the lip top: the mean of the cell's two radial face velocities), κ = 0.41 and
C_R = B − ln(κ)/κ = 7.374630 (computed in code from rows `kappa_vk` and `B_log`; row `wf_CR` is the check):

```
u_k   = (β₀*)^{1/4} k_P^{1/2}                                       (velocity scale from k; positive, smooth)
y⁺    = ρ_P u_k y_P / μ
u⁺    = (1/κ) ln(1 + κ y⁺) + C_R [1 − exp(−y⁺/c_R1) − (y⁺/c_R1) exp(−y⁺/c_R2)],   c_R1 = 11, c_R2 = 1/0.33 = 3.0303
        (Reichardt's smooth law, S34 Eq. (18), p. 213; C_R = B − ln(κ)/κ so that the log limit has the reference's B = 5.2,
        §28; rows `wf_c1`, `wf_c2`; v1.0 had c_R2 = 3.0, F4-1)
τ_w   = ρ_P u_k u_∥ / u⁺                                           (signed: opposes u_∥; linear in u_∥, smooth through u_∥ = 0)
momentum: the wall-adjacent momentum CV straddles two wall cells (a u-CV along a pipe wall spans rows j and j+1; a v-CV
       on the lip top spans columns i and i+1); its wall face carries the shear force τ_w A (replacing μ u_P/d_w) with τ_w
       evaluated from that CV's own velocity unknown as u_∥ and the mean of the two wall cells' k, ρ (y_P = d_w); on a
       wall row that is uniform along the wall this reduces exactly to Stage 1
γ_c:   at a straight-wall corner of a wall-function wall, γ_c = mean of τ_w/μ_e,P over the wall cells that touch the corner
       (two; one at the inlet-plane corners (R, 0) and (R + t_w, 0)), and the corner rotation is Ω_c = ½ γ_c in magnitude
       (pure shear at a wall; only Ω² is used): the one exception to the rule of §9.3 that γ_c and Ω_c come from velocity
       differences
k:     zero flux through the wall (the wall-face gradient of k used by χ_k is zero). In the wall cell the shear part μ_T γ²
       of P_k (§4.3, §9.3) is replaced by P_wf, in the k equation and in the production α(ω/k)P_k of the ω equation; the
       normal-strain, hoop and dilatation parts of P_k stay; the destruction β* ρ k ω is unchanged
         WF_FORM = :blended (default):  P_wf = μ_T,P (τ_w/μ_e,P)²,   μ_e,P = μ + μ_T,P
         WF_FORM = :log (sensitivity):  P_wf = |τ_w|_ε u_k/(κ y_P),   |τ_w|_ε = √(τ_w² + τ_ε²) − τ_ε,
                                        τ_ε = ρ_P u_k ε_wf U_cf/u⁺,  ε_wf = 10⁻³ (`wf_abs_eps`; a smooth |·| with its gate,
                                        ε_wf 10⁻³ → 10⁻⁴ ≤ 0.25 %, when the form is run)
ω:     the wall face carries the outward flux F_out = −Γ_pen (ω_wf − ω_P)/d_w · A, Γ_pen = 10⁴ μ (`gamma_pen`; 10³ μ in
       v1.0, F1-5), a penalty that pulls ω_P to the target ω_wf without overriding the row, with
         ω_log = u_k/(√β₀* κ y_P),   ω_vis = 6 ν_P/(β₀ y_P²),   ν_P = μ/ρ_P
         WF_FORM = :blended (default):  ω_wf = √(ω_vis² + ω_log²)
         WF_FORM = :log (sensitivity):  ω_wf = ω_log
       gate: Γ_pen = 10⁴ and 10⁵ μ change f by ≤ 0.1 % (Stage 1) and the key outputs by ≤ 0.25 % (Stages 2–4); the wall-face
       gradient of ω used by χ_k is (ω_wf − ω_P)/d_w. (At 10³ μ the penalty left ω_P about 0.4 % below ω_wf, and 10³ → 10⁴ μ
       changed f by 0.15 % on M0 and 0.25 % on M0×2; 10⁴ → 10⁵ μ changes it by 0.015 % and 0.025 %; Stage 1, F1-5.)
```

The blend of ω_vis and ω_log is the usual one of y⁺-insensitive wall treatments (Menter et al. 2003, IGTC2003-FR-301; not in
our sources, not opened: a lead); it is within 6 % of ω_log at y⁺ ≥ 30 and within 5 % of ω_vis at y⁺ ≤ 3 (with u_k = u_τ), and 1.5 times ω_log
at y⁺ = 9.2 (it over-predicts near the crossover, as every such blend does). Neither form introduces a number that is not
already a row.

No fluid cell touches two walls (the pipe wall is a convex block). On the coflow-side outer wall u_k stays positive because
k > 0. On a wall-function wall the viscous coefficient of the wall face is replaced by these terms: there is no μ (u_P − 0)/d_w
shear, no k ghost value and no C_w. The penalty form is a guide choice; the reference's automatic wall treatment is documented
by COMSOL (not an input here), and its difference from ours shows first in the fuel-inlet profile (V0, G1.8).

**Reichardt's constants** (S34, opened 1 November 2026; F4-1). Reichardt's Eq. (18), p. 213, has the damping terms
e^{−η/11} and (η/11) e^{−0.33 η}: c_R1 = 11 (row `wf_c1`, verified) and c_R2 = 1/0.33 = 3.0303 (row `wf_c2`). v1.0 used 3.0
(b = 1/3); the difference shifts u⁺ by 0.23 % at y⁺ = 4.6 (the M0×2 wall cell), 0.12 % at y⁺ = 9.2 (M0) and less than 2×10⁻⁴
beyond y⁺ = 18, and τ_w by the same in the other direction. The model of record of 2 November 2026 was built with 3.0;
Researcher B decided at the Stage-4 gate that v1.1 uses 1/0.33, with a re-solve (§29.4). **What a builder does with the row:**
`data/parameters.csv` row `wf_c2` holds 3.0 until the data change proposed with v1.1 (3.0303030303030303, status verified,
source S34 p. 213 Eq. (18)) is made at Researcher B's instruction; do not change it yourself. A build that reads 3.0 reproduces the
model of record; one that reads 1/0.33 is the v1.1 model, and then Stage 1 regenerates `data/inlet_profiles/` (the shipped
profiles were computed with 3.0 and Γ_pen = 10⁴ μ, Stage-1 run `s1_all_default_20261031-2011`) and every later stage is
re-solved. Expected effect: the wall cells' u⁺ moves by at most 0.23 %, so the inlet profile and the results of §19.6 should move
by less than their two-level mesh estimates; the re-solve measures it. Caveat, stated and not acted on:
Reichardt fixed 11 and 0.33 together with κ = 0.4 and c = 5.5 and calls them uncertain; ours pairs them with κ = 0.41 and
B = 5.2 (the reference's), which his Eq. (32), p. 219, allows in symbolic form (C_R = B − ln(κ)/κ, p. 213 after Eq. (14a)).

**The blended form at the lip top** (F4-5, O-31). Under the lip's recirculation the blended form is self-consistent with a
laminar state: its target ω_wf ≈ ω_vis at low y⁺ and its wall-cell production μ_T (τ_w/μ_e)² vanishes with μ_T, so μ_T/μ
= 0.00 in every cell of the recirculation in the model of record. The log form produces |τ_w| u_k/(κ y_P) whenever k > 0 and
keeps μ_T/μ at 0.3–0.4 there. Which of the two the lip top should carry decides whether the recirculation is laminar, and
with it the hot spot of §7.5 B4; the blended form stays the model (O-27, confirmed again at the Stage-4 gate).

**Convex lip edges (the hardest spot of the square lip, §29.3 R13).** The lip's two edges, (R, L_p) and (R + t_w, L_p), are
convex 90° corners of the blocked pipe wall. Three fluid cells meet at each edge, and each is treated as follows (both
wall treatments):

- the **pipe-wall cell** below the edge (the last jet column, or the first coflow column, in the last row below L_p; its one
  wall face is the pipe wall) and the **lip-top cell** beside the edge (the first, or the last, lip column in the first row
  above L_p; its one wall face is the lip top) are ordinary wall cells of their single wall face: τ_w, the ω penalty and
  P_wf with their own y_P and u_∥, exactly as above. Nothing is averaged across the edge;
- the **diagonal cell** (the jet column, or the first coflow column, in the first row above L_p) touches the wall only at the
  edge point and is an interior cell: no wall-function term and no wall flux; its ω comes from its own equation. The
  separating shear layer passes through it, and its production uses the convex-edge corner γ_c of §9.3 (velocity differences
  with the wall velocities 0 at their staggered positions), the largest shear rate of the domain. Expect the ω maximum
  here: the stalled reference has 1.5×10⁷ s⁻¹ within 2 D above the square lip, against 5.1×10⁶ s⁻¹ with the chamfers;
- the **momentum-CV faces that are half wall and half fluid** (the radial face of the last jet-column u-CV at z = L_p, the
  first coflow column's likewise at R + t_w, and the axial face of the first v-CVs above the lip at r = R and R + t_w) are
  split for the shear only (their mass fluxes are not split). The part of the face that lies on the wall, between the edge
  and the centre line of the wall cell the CV straddles, carries that wall cell's wall shear on its own area: τ_w of §6.3
  with the CV's own velocity unknown as u_∥ and the wall cell's k, ρ, y_P (with `:integrate`, the straight-wall rule with
  molecular μ). The part that lies in the fluid, between the edge and the centre line of the other cell, carries the
  convex-edge corner value of §9.3 on its own area. A no-slip gradient times μ_e,c (which contains μ_T) is thus never
  applied on a wall: over a wall-function wall it would overstate the shear 5–50 times, and more on every refinement (third
  cold read, finding 3). The lip watch (§12.4) logs the shear force of each part and its M0 → M0×2 change;
- the edge point carries no flux of anything (zero area).

A corner-specific ω or production would be a model of the corner flow that neither the reference's documentation nor our
sources define. With these rules every wall-function term belongs to a whole wall face, the corner adds no constant, and the
balances of §15.6 are unchanged. The result is gated by G2.12 (the lip recirculation against the reference) and watched by
the lip watch of §12.4.

**Integration to the wall (`WALL_TREATMENT = :integrate`; a switch for after Tuesday, M1+ only).** On each wall face:

| Quantity | Condition | How it enters |
|---|---|---|
| velocity | no slip: u = v = 0 on the wall | wall-normal velocity: the face velocity is zero and not an unknown; wall-parallel velocity: wall shear τ_w = μ (u_P − 0)/d_w in the momentum CV adjacent to the wall (molecular μ, because μ_T = 0 at the wall) |
| k | k = 0 | ghost face, outward flux (§6.1 convention): F_out = −μ (0 − k_P)/d_w · A = μ k_P A/d_w (k leaves the cell toward the wall; σ* μ_T = 0 at the wall) |
| ω | ω_w = C_w · 6ν_P/(β₀ d_w²), C_w = 10 | ghost face, outward flux F_out = −μ (ω_w − ω_P)/d_w · A (negative: ω enters the cell from the wall, where it is large) |

Near a smooth wall ω → 6ν/(β₀y²) (Wilcox 1998, S1: the viscous-sublayer solution of the ω equation). A cell-centred scheme
cannot carry the singular value at the wall; the standard discrete form sets the wall-face value to C_w times the asymptotic
value at the first cell centre, with C_w = 10 (Menter 1994, S6; not yet opened), so that ω at the first cell lands close to
its asymptote. ν_P = μ/ρ_P. Requirements: the first cell centre at y⁺ = d_w u_τ/ν ≤ 1 on the inner wall (ν/u_τ = 2.84 µm in
the pipe at the reference's viscosity, derived), so d_w ≤ 2.8 µm and the first cell ≤ 5.7 µm wide (M1, §9.1); gate G1.5
(§14.3): y⁺ ≤ 1, and the C_w 10 → 20 change of f reported with its order (`OMEGA_WALL_FACTOR`). The discrete wall value is
first order in d_w: on the 1D lines of the build C_w 10 → 20 changed f by 1.9 % (first centre at y⁺ 0.69) and 1.0 % (y⁺ 0.35),
so v1.0's "within 0.1 %" would need a first centre near y⁺ 0.03 (F2-3). The convex lip edges follow the rules above, with the
wall cells carrying these ghost-face terms.

*History.* Decision 5 (§29.1) made integration the default, with the condition to switch if the reference's near-wall cells
were not resolved; the guide's first draft estimated y⁺ ≈ 18 from the reference's mesh distribution and proposed both
treatments (O-2); the review (§29.3 R2) found the condition met by measurement and made wall functions the model.
Integration remains the continuum limit of the k-ω model and is the candidate basis of the pre-paper mesh convergence (O-28).

### 6.4 The axis (r = 0)

- Radial faces at r = 0 have zero area (A = r Δz = 0): no flux of anything crosses them, automatically.
- v = 0 on the axis faces (not an unknown).
- Corners on the axis: τ_rz = 0 (∂u/∂r = 0 by symmetry and v = 0 on the axis); the shear rate and Ω_rz there are 0.
- Hoop terms: the first radial-velocity unknown is at r_{3/2} = Δr₁ > 0, so v/r is finite in its momentum row. In
  cell-centred quantities of the first cell (P_k, Q_vd, χ_ω, ∇·u), v/r at r₁ = Δr₁/2 uses v₁ = (0 + v_{3/2})/2, so
  v₁/r₁ = v_{3/2}/Δr₁ = ∂v/∂r: the correct limit (L'Hôpital), with no special code. Check it in the axis test of §9.3.
- The axis is where the centerline comparisons live: report centerline values as the first cell's value **and** say so;
  never extrapolate to r = 0 (the axis cell's centre is at r_ax = 105 µm on M0, 53 µm on M0×2 and 91 µm on M1, well below
  the measurement resolution of 0.75 mm).

### 6.5 The lateral boundary (r = W = 50 D): slip wall (decision 2)

No penetration (v = 0 on the faces at r = W, not unknowns), no shear (τ_rz = 0 on those faces: the u-CVs of the last
column have no shear flux on their outer face), zero diffusive flux of k, ω, Y_i and h. The coflow carries 0.1384 kg s⁻¹
through the inlet at z = 0 (derived) against a jet entrainment of order 0.04 kg s⁻¹ at 120 D (DOMAIN_BRIEF §4), so the
outer boundary should matter little; COMSOL measures the effect of this simplification (decision 2), and Stage 5 reports
the pressure and the inward radial velocity near r = W as a check (§15.5).

### 6.6 The outlet (z = H)

The reference's outlet is a pressure condition p₀ = 0 (gauge) with "normal flow" and backflow suppression, and outflow
for species and heat (§28). Ours:

- **Axial momentum.** The outlet face velocity u_H (at z = H, one per column) is an unknown, with a half control volume
  from the last cell centre z_N to z = H. Its balance uses the traction condition σ_zz = −p + τ_zz = −p_out = 0 on the
  outlet face:

```
F_uH = ṁ_H u_H − (ṁ u)_{z_N} + [(ṁ u)_{r_{i+½}} − (ṁ u)_{r_{i−½}}] − [ 0 − (−p_N + τ_zz,N) ] A_z
       − (r_{i+½} τ_rz,(i+½,H) − r_{i−½} τ_rz,(i−½,H)) (H − z_N) + PTC term
```

  with the mass fluxes of the half CV chosen so that its continuity is exactly half of cell N's: lower face (at z_N)
  ṁ = ½(ṁ^z_{i,N−½} + ṁ_H), convected u the smooth-upwind value between u_{i,N−½} and u_H (reconstruction from below
  allowed, first order on the outlet side); radial faces ṁ = ½ ṁ^r_{i±½,N}, convected u the smooth-upwind value between the
  outlet velocities u_H of the two columns (reconstructed along r in that row); τ_rz on the radial faces at the outlet
  corners (§9.3 corner table: outlet row). Volume V^u = r_i Δr_i (H − z_N); pseudo-time term with the outlet face density
  ρ_f of §9.3 and Δτ of cell N.

  This is the natural (traction) form of COMSOL's pressure condition; the pressure level of the whole problem is fixed by
  it (there is no gauge row and no pressure anchor elsewhere).
- **Radial velocity.** "Normal flow": v = 0 on the outlet (the north face of the last v-CV row carries v = 0, so its
  convected v is 0 and no radial momentum leaves through the outlet; its shear uses ∂v/∂z = (0 − v_P)/(Δz_N/2)).
- **Scalars (k, ω, Y_i, h).** Zero diffusive flux. Convective flux by the **smooth flux split** (`OUTLET_SCALAR = :split`,
  the default since v1.1, F2-5): F = ṁ⁺ φ_c + ṁ⁻ φ_amb with ṁ± = (ṁ_H ± √(ṁ_H² + δ²))/2, δ = ε_up ρ_cf U_cf A (the δ of §9.3),
  φ_c the interior cell value and φ_amb the ambient value (the coflow inlet values, T₀; for h, h(T₀, Y_amb)), so that backflow,
  if it happens, brings in coflow air. ṁ⁺ + ṁ⁻ = ṁ_H, so continuity, identity (b) and the element telescoping are unchanged, and
  every coefficient has the sign of a physical in- or outflow. v1.0's form, ṁ_H [(1 + s)/2 φ_c + (1 − s)/2 φ_amb] (`:blend`),
  has a positive coefficient on φ_amb for an outflow face: every outflow face removes ≈ ṁ (δ/ṁ)²/4 φ_amb whatever the cell
  holds (5×10⁻¹¹ ṁ Y_O2,amb on the axis), so in the non-spreading column of §7.3, whose outlet cells on the axis hold O₂ at
  10⁻²⁰, the transient had no positive solution there. The two forms differ by O((δ/ṁ)²) ≈ 10⁻¹⁰ relative at a converged
  outlet. Interior faces keep the blend of §9.3 (there the leak is ~10⁻¹⁰ of the downstream value and diffusion dominates it).
  COMSOL's backflow suppression adjusts the outlet pressure locally instead; we do not reproduce it (open decision O-14). Gate (G2.8, G4.6): report ∫ min(ṁ_H, 0) over the outlet (expected 0; the re-solves have none); if it
  exceeds 10⁻⁶ of the outflow, lengthen nothing and stop for review.
- **Continuity** of the last cell row includes the outlet face mass flux ṁ_H = ρ_f u_H A with ρ_f the smooth-upwind
  density (interior for outflow).

### 6.7 What the reference has that we do not reproduce, and what neither includes

Not reproduced (each listed with its bound in §25.3): COMSOL's streamline and crosswind stabilisation (a property of its
FE discretisation; our FV scheme converges to the same continuum), the lower limits on k, ω and T of its segregated solver
(our unknowns cannot leave their range, §3.6), the reaction-rate regularisation (O-8), the mixing-length limit (O-3),
backflow suppression (O-14), the chamfers and the slanted outer side (decision 2; measured in COMSOL), its wall-temperature
and wall-mass-fraction variables of the thermal wall functions (inactive on adiabatic, no-flux walls). Neither model
includes: radiation, gravity, swirl, dissociation, intermediate species, Soret and Dufour effects, compressibility of the
mean flow, turbulence–chemistry interaction beyond the EDM, or temperature–composition correlations in the mean density.

---

## 7. The solution path: initial states, pseudo-time and the burning branch

### 7.1 The reference's path

The reference starts from air (u = 0, p = 0, COMSOL's default k and ω, Y_O2 = 0.21 with no products, T = T₀) and runs a
segregated solver with pseudo-time stepping (§28). Ignition comes from the 10⁻⁵ product seeds of the coflow through the
product term of the EDM rate: once fuel and oxidiser meet in the shear layer near the lip, the product term grows
autocatalytically where the turbulent rate A B/τ_T exceeds the convective wash-out. It converged in 112 segregated
iterations to error estimates near 10⁻³. It is a path, not a statement about which steady states exist.

### 7.2 More than one steady state (hazard 1)

- **Without seeds,** the cold mixing field (Y_CO2 = Y_H2O = 0 everywhere) is an exact steady solution of the EDM model:
  the product term is zero, so the rate is zero. With the seeds it is not exact, but a weakly reacting, lifted state can be
  steady (estimate; no source).
- **A lifted flame** is a possible steady state if the lip recirculation does not hold products: the reaction then starts
  where the products convected from downstream and the seeds suffice, far above the lip.
- **The attached flame** (the experiment's: "the flames are attached and do not exhibit localized extinction," SANDchnDoc11
  p. 1; the reference's: CO₂ formation starts just outside the pipe, documentation p. 8) is the branch we want.

A Newton or pseudo-time solve from a cold start can land on any of them. Therefore every reacting stage **starts on the
burning branch by construction** (§7.3) and **gates on the branch** (§7.5).

### 7.3 Initial states by stage

| Stage | Initial state | Why |
|---|---|---|
| 1 | u_i = c (1 − r_i/R)^{1/7} with c chosen so that Σ ρ_F u_i r_i Δr_i = ṁ_jet/(2π) exactly (c ≈ 1.22 U_b); k = 1.5 (0.05 U_b)² = 21.7 m² s⁻² in every cell; ω = k^{1/2}/(β₀*^{1/4} · 0.07 R) = 5.3×10⁴ s⁻¹ in every cell; G = f ρ_F U_b²/(2D) with the Blasius f = 0.0241 (derived); then PTC (§12) with CFL₀ = 1 on M0 and M0×2, **CFL₀ = 100 and `max_iter_ptc` = 40 on M0×4** (F1-3). With `WALL_TREATMENT = :integrate` (the 1D wall-resolved check, §14.3 task 5) the cells near the wall start from the wall asymptotes instead: u from Reichardt's u⁺ (§6.3) with the Blasius u_τ, ω = √(ω₀² + ω_vis²) with ω_vis = 6ν/(β₀ y²), k = k₀ (1 − e^{−y⁺/c_R1})², then PTC with CFL₀ = 100 and `max_iter_ptc` = 40 (F2-2) | a smooth, positive, near-solution guess; PTC removes the need for a better one. On M0×4 the guide's settings stall (§14.3, F1-3); on a wall-resolved line the uniform k and ω put the wrong magnitudes 1–2 µm from the wall and the march fails or crawls at every CFL (F2-2). M0 and M0×2 reach the same state from CFL₀ 1 and 100 (relative Δu ≤ 3×10⁻¹⁶), and so does the W48 line |
| 2 | a non-spreading column: for r < D/2 at every z (pipe and above the exit) u = u_in(r), k = k_in(r), ω = ω_in(r), Y = fuel (with the inlet traces); for r ≥ D/2 + t_w at every z, u = U_cf, k = k_cf, ω = ω_cf, Y = coflow; above the lip (z > L_p, D/2 ≤ r < D/2 + t_w) u = 0 (the lip top is a wall), k = k_cf, ω = ω_cf, Y = coflow; v = 0; p = 0; T = T₀; species in Y (`SPECIES_VAR = :y`); then PTC at `:upwind1` with **CFL₀ = 100 and `max_iter_ptc` = 40** and the pseudo-time devices of §12.2 (per-cell factors, the k-growth cap) | u depends on r only and is zero above the lip, so ∂(ρu)/∂z = 0 and v = 0 satisfy every continuity row up to the outlet's smooth-upwind density blend (≤ 10⁻⁹ relative): the guess is mass-consistent; PTC then spreads the jet. From CFL₀ = 1 and 10 iterations the march does not start: the stagnant strip above the lip and the shear beside it make the k row's pseudo-time Jacobian singular where Δτ_c λ_c = 1 (λ up to ~10¹¹ s⁻¹), the wall cells' ω must climb e⁶–e⁸ to the penalty target under the Δℓ_ω ≤ 2 guard, and SER then grows the CFL about 1 % per step while the jet develops one cell per step (F2-6, devices 1–4 of §29.4) |
| 3 | the converged second-order Stage-2 state (u, v, p, k, ω), with Y_i = max(Y_i^BS(Z), Y_trace) (N₂ renormalised) from the Stage-2 mixture fraction Z clamped to [0, 1] (§4.6; Bilger from the Stage-2 element fractions, which does not depend on the Stage-2 species variable), the species written as ℓ_i, T = T₀; then PTC **at `:upwind1` with CFL₀ = 0.01** (F3-2), then the jump to `:vanalbada` (§7.4) | products everywhere a flame should be, so the product term is active from the first iteration; the lip recirculation is filled with products, which anchors the flame at the lip. The direct second-order march from this state failed its first step at every CFL: the second-order ln Y faces across the sheet's 40-decade trace jump make each trace's flux respond to its neighbours' traces with a factor ~10¹⁷, a coupling that pseudo-time does not regularise (it does not scale with Δτ), and the Burke–Schumann products raise ρ by 14–20 % along the sheet at frozen T, so continuity is far from satisfied (F3-2). At first order the steps take 1–2 iterations |
| 4 | the converged **first-order** Stage-3 state (`:upwind1`), with T from the adiabatic mixing enthalpy: h(Z) = Z h_F(T₀) + (1 − Z) h_ox(T₀), T solved from h(T, Y) = h(Z) with the Stage-3 Y_i (§4.6); then PTC at `:upwind1` with CFL₀ = 0.1, then the jump to `:vanalbada` (§7.4) | the density drops by up to 7×: continuity is far from satisfied, and a small first pseudo-time step lets the flow accelerate smoothly. The direct second-order march from the second-order Stage-3 state (CFL₀ 0.1) reached CFL 12.6 and then rejected two steps (max_iter after 40 iterations; damping stalled); the first-order path converged (F3-2 at Stage 4) |
| 4, fallback | the converged second-order Stage-3 state with T = T₀ everywhere, then the heat-release homotopy θ_h ∈ [0, 1]: h_i(T; θ_h) = (H_i(T) − Δ_fH_i)/M_i + θ_h Δ_fH_i/M_i, with Δ_fH_i = H_i(298.15 K) of the NASA record; adaptive steps starting at Δθ = 0.1, doubled after a pseudo-time march that converges in ≤ 30 accepted steps, halved on failure, capped at 0.175 (0.0875 for θ_h > 0.8); PTC at each at `:vanalbada` from CFL₀ = 10; every θ_h cached. The ladder that B5 took on M0: θ_h = 0, 0.1, 0.275, 0.45, 0.625, 0.8, 0.8875, 0.975, 1 (141 pseudo-steps, 9146 s) | each intermediate state is a physical flame with reduced heat release; used only if the direct path fails, and once for B5 (§7.5), where it reached the direct path's state to 6.5×10⁻¹¹ |
| finer mesh (Stage 2; Stage 5) | the converged coarser-mesh state prolonged conservatively, then PTC with CFL₀ = 10. M0 and M0×2 are not nested (both are graded at the same q, §9.1), so prolong by overlap: each fine cell's conserved quantities (ρ, ρY_i, ρk, ρω, ρh) are the volume-weighted averages over the coarse cells it overlaps (products of 1D overlaps in r and z, exact on tensor grids), and each fine face's mass flux the area-weighted average of the coarse face mass fluxes it overlaps along its line; then recover the unknowns, **T from h** with the cell's mass fractions when `ENERGY = :solve` (F4-6: a prolongation that averages only ρ, ρk, ρω, ρY leaves T = 0); the prolongation is an initial-state construction, so Y_i below Y_trace (the small negatives of a second-order Stage-2 state, F2-9) are floored at Y_trace and N₂ renormalised (§3.6) before §7.4 step 1's positivity assertion. **Use it at Stage 2 only** (M0×2 from the prolonged M0 state converged in 26 pseudo-steps). At Stages 3 and 4 M0×2 starts from its own converged state of the previous stage by the M0 path (X5) | warm start; still a full solve. At Stages 3 and 4 the prolonged start stalled in its first pseudo-step (three rejections at CFL 10 at Stage 4, 2 h): it carries M0's lip-top wall-cell ω into M0×2 wall cells half as tall, where the blended target ω_vis ∝ 1/y_P² is 4× larger, in a laminar recirculation with k ≈ 10⁻¹⁰ m² s⁻² (ln k ≈ −22) |
| 5 (switch) | the converged reference state; continuation in the switched parameter where it is continuous (Y_O2^cf: 0.21 → 0.233 in steps of ≤ 0.005; μ: 1.0 → 1.757 ×10⁻⁵ in ≤ 10 % steps), PTC at each step. The fuel-inlet profile depends on μ: at every μ step re-solve Stage 1 on the same cells (seconds) and use that profile; a switch that changes the profile (`MU_MODEL`, `WF_FORM`, `SHEAR_FACE_MEAN`, `gamma_pen`) always runs with its own Stage-1 profile, as the Stage-2 ablations did | stays on the branch |

### 7.4 The continuation sequence inside a stage

1. Build the initial state (§7.3) with every Y_i ≥ Y_trace (§3.6); assert every unknown finite and every Y_i, k, ω
   positive; cache it as `init.bin`.
2. First-order upwind (`CONVECTION = :upwind1`): PTC (§12) from the CFL₀ of §7.3 to steady state; final Newton solve at
   CFL = ∞ to rtol = 10⁻⁸; if the march stagnates (§12.4), the same steady solve from the last accepted state (device 5,
   `steady_after_stagnation`; with the fixed k-growth cap of §12.2 a Stage-2 march can stall short of the thresholds); from Stage 3
   on the polish in
   §11.3's own weights (F3-1); residual assertion (§11.7); cache. (In the first build the Stage-2 `:vanalbada` marches and most
   Stage-2 continuations ended by device 5; the Stage-2 M0 `:upwind1` march and the Stage-3 and Stage-4 marches, with the cap
   relaxed, reached the thresholds.)
3. Second order (`CONVECTION = :vanalbada`): from the converged first-order state, PTC with CFL₀ = 10 and at most 2 halvings
   (`max_halvings` 2 for the jump only, so that a failing jump hands over within about 30 minutes); final solve (or device 5);
   polish; assertion; cache. If the jump fails, blend the face reconstruction, φ_f = φ_up + θ_lim·(limited correction), with
   θ_lim = 0.25, 0.5, 0.75, 1, each a march from the previous rung, cached (θ_lim = 0 reproduces `:upwind1` to round-off,
   θ_lim = 1 the scheme bit for bit). The build never needed the ladder: the jump succeeded directly at every stage once each
   case probed its own Jacobian pattern (§9.5; X2).
4. Stage-specific continuations (the smoothing gates: n solved at 32 first, then 32 → 64 and, separately, 32 → 16; the
   wall penalty Γ_pen 10⁴ → 10⁵ μ (C_w with `:integrate`); switches), each from the converged second-order production state,
   each cached. A switch continuation that drifts near the square lip (μ rising while SER cuts the CFL below 1, the worst rows
   in the outer lip column a few cells above the lip; F2-10) is redone by the other continuation: the switch applied at
   `:upwind1` from the converged `:upwind1` state, then step 3.

**Every stage that marches begins with `:upwind1`** (steps 1–4), Stages 3 and 4 included (from the previous stage's state, §7.3;
F3-2). Stages 3 and 4 take M0 to their converged states first; M0×2 follows its own path (§7.3 row 5).

### 7.5 Branch gates (Stages 3 and 4)

| Gate | Criterion | Why |
|---|---|---|
| B1 attached | the flame base z_b (§15.4: the lowest z_exp at which the molar reaction rate per unit length, R′(z) = Σ_i (r₁ + r₂)_ij V_ij/Δz_j, exceeds 1 % of its maximum) lies within 0.5 D of the pipe exit; the Y_CO2 maximum on the line z = L_p + 0.25 D lies in r ∈ [R − t_w, R + 2 t_w] = [1.41, 4.05] mm (around the lip) | the experiment and the reference are attached (§7.2) |
| B2 burning | the CO + H₂ leaving through the outlet (convective, ×2π) is at most 0.1 % of the jet's CO + H₂ supply (6.17×10⁻⁴ kg s⁻¹; derived) plus all of the seeds' CO + H₂ (0.1384 × 2×10⁻⁵ = 2.8×10⁻⁶ kg s⁻¹): ≤ 3.4×10⁻⁶ kg s⁻¹ | all the jet fuel burns well before z = 130 D; the seeds may or may not burn in the coflow |
| B3 heat release | the formation-enthalpy release Q_f = −Σ_cells V Σ_i Δ_fh_i ω̇_i (×2π) equals Σ_i Δ_fh_i × (inflow − outflow of species i through all boundaries, convective and diffusive) to 10⁻¹⁰ relative (an identity of the species balances; a failure is a bug); report Q_f/(ṁ_jet LHV) (expected between 0.99 and 1.02: CO and H₂ need not burn in their supply ratio, and the burning seeds can add up to 180 W, 1.9 %; derived) and the release at the local temperature Q_T = −Σ V Σ_i h_i(T) ω̇_i (≈ 1–2 % below Q_f, estimate) | heat release equals complete combustion of the fuel that is burnt |
| B4 plausibility | Stage 4: 1900 K ≤ T_max ≤ T_ad(Z_st) + 30 K = 2272 K (the allowance covers non-unity molecular and turbulent Lewis numbers, which can lift T slightly above the Burke–Schumann bound; report any excess with its location); the flame length L_f (centerline Z = Z_st) between 30 D and 100 D. **Known failure** (F4-5, O-31): the model of record fails the T_max bound in the lip recirculation: T_max = 2840 K (M0), 2882 K (M0×2) in the first cell row above the lip top (r = 2.78 mm, z_exp = 0.01 D), 10–12 cells above 2300 K within 0.15 mm of the lip top. Report it as a localized feature (location, both mesh values, "not mesh-converged") and continue; it was accepted as diagnosed at the Stage-4 gate (§29.4). **The region:** the lip window of §15.4 (the lip columns R ≤ r ≤ R + t_w, L_p < z ≤ L_p + 2 D) together with its two diagonal cells; report the number of cells above T_ad + 30 K inside it, the hottest cell (r, z_exp, T) and T_max on each mesh. An excess outside that region is a bug until shown otherwise | the reference reports ≈ 2150 K and a centerline peak near 60 D (§19.1); its stalled state on our geometry has no hot spot (lip-window T_max 1769 K) |
| B5 independence of the path | Stage 4, once: the attached solution is reached also from the fallback homotopy path (θ_h), and the two agree to the Newton tolerance | the branch is not an artefact of the initial state |
| B6 the reference's path (diagnostic, once) | Stage 4: PTC from the reference's initial state on mesh M0: u = v = p = 0, Y = air without products (Y_O2 = 0.21, CO, CO₂, H₂, H₂O at Y_trace, N₂ the balance; the seeds enter only through the coflow inlet), T = T₀, and k = k_cf, ω = ω_cf everywhere (our stand-in for COMSOL's default k and ω, which are not given in our inputs), at `:upwind1` from CFL₀ = 1; report whether it ignites, how many pseudo-steps it takes, and whether it lands on the same branch. Reported, never gated. **The model of record's result:** the first pseudo-step was rejected at every CFL from 1 down to 7.8×10⁻³ (six halvings; each attempt damping-stalled after 2 iterations, the step guard binding at the fuel inlet's first cell); failed states saved; so B6 could not say whether that path reaches our branch (O-35). **Answered 2026-11-24 by another march** (`PTC_STEP = :segregated` with the four settings of that date, then the coupled march; O-35): from this initial state the march ignites (the air in the pipe burns off as the fuel displaces it; the flame then stands at the lip), takes 109 sweeps and 28 coupled pseudo-steps at `:upwind1` with nothing rejected, and lands on the record's state (M0 `:upwind1` within 1.0×10⁻¹¹; after the jump M0 default within 1.3×10⁻¹¹; M0×2 directly within 2.0×10⁻¹¹): the same branch. The path is ours, not the reference's solver's | it tells whether our branch is the reference's |

If B1 fails (lifted), do not change any parameter: check the lip-region resolution (§9.1), the wall treatment at the lip
top, the initial products in the recirculation, and the smoothing parameters; report.

### 7.6 The specified path, stage by stage (normative, v1.1)

**This table is the path.** §7.3–7.5, §11.5, §11.8, §12 and the §14 registry explain and justify it; where any of them, or a
record in §29.3–29.4, reads differently, this table wins. Every case is a pseudo-time march (§12) ended by the steady solve
(or, on stagnation, device 5), cached, polished where the table says, asserted (§11.7) and balanced (§15.6). The columns give
the values the first build used (its run files, commit 9de4a06). Where a value differs from its row in `data/parameters.csv`, the
run file overrides the row by its id, as §14 allows, and the manifest records it; the rows that would remove the overrides are
proposed in the v1.1 report.

| Stage, case | Start state | Scheme | CFL₀ | `max_iter_ptc` | α_init of the first step | Path switches | Stagnation window | After convergence |
|---|---|---|---|---|---|---|---|---|
| 1, M0 and M0×2 | §7.3 Stage-1 construction | 1D | 1 (row `cfl0`) | 10 (row) | 10⁻² | — | 50 | inlet profiles (task 9) |
| 1, M0×4 (order check) | same | 1D | 100 (override) | 40 (override) | 10⁻² | — | 50 | reported; the guide-literal run (CFL₀ 1, 10) kept and reported |
| 1, `:integrate` lines (task 5) | wall asymptotes (§7.3) | 1D | 100 (override) | 40 (override) | 10⁻² | `WALL_TREATMENT = :integrate` | 50 | reported only |
| 2, M0 `:upwind1` | §7.3 Stage-2 column | `:upwind1` | 100 (override `cfl0`) | 40 (override) | 10⁻² | `SPECIES_VAR = :y`, `OUTLET_SCALAR = :split`, `LOCAL_DTAU = :factors`, `DTAU_SOURCE = :kgrowth` | 50 | — |
| 2, M0 `:vanalbada` | the converged M0 `:upwind1` state | `:vanalbada` | 10 (row `cfl0_continuation`) | 40 | 1 | as above | 50 | θ_lim ladder only if the jump fails |
| 2, M0×2 | M0 `:vanalbada` prolonged (§7.3 row "finer mesh"; Y floored at Y_trace, N₂ renormalised) | `:vanalbada` | 10 | 40 | 1 | as above | 20 | — |
| 2, continuations (smoothing, ablation) | M0 `:vanalbada`; a case that drifts: the switch at `:upwind1` from M0 `:upwind1`, then `:vanalbada` (§7.4 step 4) | `:vanalbada` | 10 | 40 | 1 | as above + the switch; a wall or face-mean switch with its own Stage-1 inlet profile | 20 (50 for a drift-prone case) | — |
| 3, M0 and M0×2 `:upwind1` | each mesh's own converged Stage-2 `:vanalbada` state with the Burke–Schumann composition in ℓ | `:upwind1` | **0.01** (case `cfl0`) | 40 | 10⁻² | `SPECIES_VAR = :log`, `OUTLET_SCALAR = :split`, `LOCAL_DTAU = :factors`, `DTAU_SOURCE = :kgrowth_relax`, `TRACE_UPDATE = :log1p`, `SPECIES_NORM = :yequiv`, `MERIT_SCALE = :massflux`, `CFL_GROWTH = :easy` | 50 | the polish (§11.3) |
| 3, `:vanalbada` (the jump) | the converged `:upwind1` state of the same mesh | `:vanalbada` | 10 | 40; `max_halvings` 2 (override) | 1 | as above | 50 | the polish; θ_lim ladder only if the jump fails |
| 3, continuations (n 64, n 16, …) | the converged M0 `:vanalbada` state | `:vanalbada` | 10 | 40 | 1 | as above + the switch | 50 | the polish |
| 4, M0 and M0×2 `:upwind1` | each mesh's own converged Stage-3 `:upwind1` state with the adiabatic-mixing T | `:upwind1` | **0.1** (row `cfl0_stage4`) | 40 | 10⁻² | as Stage 3 | 50 | the polish |
| 4, `:vanalbada` (the jump) | the converged `:upwind1` state of the same mesh | `:vanalbada` | 10 | 40; `max_halvings` 2 | 1 | as Stage 3 | 50 | the polish; θ_lim ladder only if the jump fails |
| 4, continuations and the budget runs | the converged M0 `:vanalbada` state | `:vanalbada` | 10 | 40 | 1 | as Stage 3 + the switch | 50 | the polish |
| 4, B5 (θ_h ladder) | the converged Stage-3 M0 `:vanalbada` state at T₀ | `:vanalbada` (each rung starts from a converged state, so the "begin at first order" rule does not apply) | 10 at every rung | 40 | 10⁻² at the first rung, 1 after | as Stage 3 | 50 | the polish; compare with the direct path |
| 4, B6 | the reference's rest state (§7.5) | `:upwind1` | 1 (row `cfl0`) | 40 | 10⁻² | as Stage 3 | 50 | reported only |
| 5, a finer mesh beyond M0×2, a parameter ramp | the converged state of the same case (prolonged, or the previous ramp value) | `:vanalbada` | 10 | 40 | 1 | as Stage 3 | 50 | the polish |

Further rules of the path:

- **α_init of the first step** is 10⁻² (`alpha_init_first`) for a march from a constructed or transformed state (the §7.3
  constructions; the Burke–Schumann, adiabatic-mixing and T₀ starts; B6's rest state) and 1 for a march from a converged,
  prolonged or resumed state.
- **The inlet-profile pipe solve inside a Stage-2 run** (a switch that changes the profile) keeps Stage 1's path (CFL₀ 1, or 100
  with 40 iterations where Stage 1 needs it); the Stage-2 CFL₀ of 100 applies to the 2D march only.
- **The θ_lim ladder** (after a failed jump): rungs θ_lim = 0.25, 0.5, 0.75, 1, each a march at CFL₀ 10 from the previous rung's
  converged state, device 5 on stagnation, every rung cached; a ladder short of θ_lim = 1 is not the model.
- **The θ_h ladder** (B5, and the Stage-4 fallback): the build's fixed ladder 0, 0.1, 0.275, 0.45, 0.625, 0.8, 0.8875, 0.975, 1 is
  what §7.3's adaptive rule gives when every rung converges within 30 accepted steps (Δθ 0.1, then 0.175 capped, 0.0875 above 0.8,
  the last step to 1); if a rung fails, halve the step as §7.3 says.
- **The θ_r ladder** is not part of the path (§12.4): it starts at θ_r = 0 on the mixing solution, which the seeds alone may not
  ignite (§7.2, §11.6), so a ladder that reaches θ_r = 1 must pass B1 and B2 like any state; the build never needed it.
- **Which state is "the same case"** (§13.6): a case is fixed by its physics switches, its parameter values and its branch. The
  jump to second order, the polish, a continuation in one switch or parameter from a converged state (§7.4 step 4), a resume and
  the prolongation of the same case to a finer mesh are allowed starts; a start from another case's state that is not such a
  continuation is not.

---

## 8. Parameters and data sources

### 8.1 Where the numbers live

| File | Content |
|---|---|
| `data/parameters.csv` | every scalar the model uses: id, group, symbol, SI value, unit, description, source, page/table/equation, status, switch, notes (121 rows after the review pass of 31 October 2026; 129 at the end of the build, 2 November: the Stage-0 rows `T_ref_formation`, `Y_O2_air`, `cp_ratio_gl_n`, the path rows `guard_dY`, `kcap_relax_exp`, `cfl_easy_growth`, `cfl_easy_iters`, `cfl_easy_theta`, and `gamma_pen` changed to 10⁴; v1.1 specifies 1/0.33 for `wf_c2`, a data change made at Researcher B's instruction with the re-solve, §6.3) |
| `data/tables/meshes.csv` | the mesh levels M0, M0x2, M0x4, M1 and the test mesh T12x16, block by block (count, ratio, fine end; §9.1) |
| `data/tables/species_elements.csv` | the element counts a_ei (C, H, O, N) of the six species, from their formulas (F0-3) |
| `data/tables/reactions.csv` | the stoichiometric coefficients of the two reactions in the reference's integer form (its doc pp. 19–20; F0-3) |
| `data/inlet_profiles/` | the Stage-1 fuel-inlet profiles on the jet blocks of M0 and M0×2 (r, u, k, ω cell by cell), written by Stage 1 and read by Stages 2–5 |
| `data/validation/` | the flame A data uncertainties (SANDchnDoc11 Table 3, p. 4; Stage 5), read by the Python tables only: no Julia code reads it, it is outside the parameters' checksum and exempt from the reuse check (§13.5) |
| `data/tables/nasa9_coefficients.csv` | NASA 9-coefficient fits, 6 species × 2 intervals, with pages |
| `data/tables/fuller_diffusion_volumes.csv` | diffusion volumes, status per row |
| `data/tables/comsol_cp_table2.csv` | the reference's own C_p (300, 2000 K) and Δ_fH° (its Tables 1–2, p. 7): reference settings, used only by the `PROPS_CP = :comsol_ratio` diagnostic |
| `data/derived_quantities.csv` | every derived number quoted in this guide, with its formula (`scripts/derived_quantities.py`) |
| `data/flameA/` | the TNF flame A data converted to CSV with provenance headers (`scripts/convert_tnf.py`): Favre centerline and radial profiles at 20, 30, 40, 50, 60 D; LDV radial profiles at 0, 10, 20, 30, 40, 50, 60 D and the axial profile |
| `docs/reference_model_settings.md` | the reference's settings read from its documentation and model file |
| `comsol_reference/` | the re-solves and their exports (Researcher B); `README.md` and `exports/` readable by the build at the verification gates (§19.1, §29.3 R11) |

The code reads parameters from `data/parameters.csv` and tables from `data/tables/`, never from numbers typed into source
files. A parameter whose provenance changes is changed in one place. Numerical settings (tolerances, guards, CFL, smoothing
parameters) are rows too (group `numerics`), so a run's manifest records them (§13.5). The gates' acceptance thresholds
(§7.5, §14) are not model inputs; Stage 0 transcribes them from the guide into `test/gates.toml`, which the drivers and the
tests read, so they too are typed in one place.

### 8.2 Provenance status vocabulary

| Status | Meaning |
|---|---|
| verified | read in an opened primary source; the source_location column gives the page, table or equation |
| reference setting | a setting of the reference (documentation page or model-file node); defines the case, is not a physics source |
| derived | computed from verified values or reference settings (`scripts/derived_quantities.py`) |
| primary source NOT yet opened | a lead (the reference's stored default, another guide, memory); the source to open is named |
| guide choice | a numerical setting chosen here, with its reason and its gate |
| decision 2026-10-31, decision 2026-11-01, … | fixed by a decision of §29 (the review, §29.3) or of a build gate (§29.4), dated; the row's source column names the decision and the finding (e.g. `gamma_pen`, `guard_dY`, `kcap_relax_exp`, `cfl_easy_*`) |

**Rule (from our CO₂R work):** a value is verified only by opening the primary PDF and finding it. Databases, citing papers,
agent summaries and memory are leads, not sources. When a source is paywalled, give Researcher B its DOI and what is needed
from it (`docs/sources_to_fetch.md`), and keep the status until the PDF is opened.

### 8.3 The primary sources the physics needs

`docs/sources_to_fetch.md` lists 34 sources with DOIs and priorities (S1–S34) and the values waiting on each. Opened on
31 October 2026 (`literature/README.md`): NASA/TP-2002-211556 (thermodynamics) and the TNF Release 1.1 documentation with
the flame A data archives. Priority 1 (needed to call Stages 1–4 verified), the result-setting ones first (§29.3 R1):
Magnussen and Hjertager 1977 (S2: A, B), Wilcox 1998 (S1: the k-ω constants), then Launder and Spalding 1974 (S33) and
Reichardt 1951 (S34) for the wall functions, Kays 1994 (S3), Weigand et al. 1997 (S4), Fuller et al. 1966 (S5), Menter 1994
(S6), Curtiss and Hirschfelder 1949 (S7), Wilcox 1988 (S8), and the numerical-method sources S9–S12. Until they are opened, the affected rows keep the status
"primary source NOT yet opened" and the stage gates say so.

**Opened during the build** (1–2 November 2026; `literature/README.md` has file, sha256 and pages): S2 (Magnussen and
Hjertager 1977: A, B and the rate, §4.5; rows `EDM_A`, `EDM_B` verified; F4-3), S11 (van Albada, van Leer and Roberts 1982, in
its 1997 reprint: the limiter, §9.3; F4-2), S19 (Pope 1978: the vortex-stretching invariant, §4.3), S34 (Reichardt 1951: the
wall law, §6.3; `wf_c1` verified, `wf_c2` corrected, F4-1); SANDchnDoc11's Table 3 was read again for the validation (§8.4). Still
not opened at the end of the build: S1 (the k-ω constants and f_β), S3 (Kays–Crawford), S5 (Fuller), S6 (Menter's C_w) and the
Blasius source; 17 rows (`data/parameters.csv`).

### 8.4 The flame A data

From the TNF archives (`data/flameA/`; SANDchnDoc11 pp. 1–6; S13, S14):

| Data | Method | Statistic | Stations | Uncertainty (SANDchnDoc11 Table 3, systematic) |
|---|---|---|---|---|
| T, Y_O2, Y_N2, Y_H2, Y_H2O, Y_CO, Y_CO2, Y_OH, Y_NO, Z (Bilger, "Fblgr") | Raman/Rayleigh/LIF (Sandia), spatial resolution ≈ 0.75 mm, 800–1000 shots per point | **Favre** mean and rms (`.fav`) | centerline 20–75 D in steps of 5 D; radial at 20, 30, 40, 50, 60 D | T 2 %; Y_N2 3 %; Y_H2O, Y_CO2 3–5 %; Y_CO, Y_H2 5–10 %; Y_OH 10 % |
| u_z, u_x, u_y, rms, Reynolds stresses | 3-component LDV (ETH Zürich), seeded fuel and coflow, Shannon reconstruction | **Reynolds** (unweighted) mean and rms | radial at 0, 10, 20, 30, 40, 50, 60 D; axial (constructed from the radial centerline points, which lie up to 1 mm = 0.22 D off the axis) | not tabulated (Table 3 has no entry for the LDV means; its Ref. [7], Flury 1998, not opened); U_jet ± 1.5 m s⁻¹ (Table 1) |

- **Table 3 as read** (SANDchnDoc11 p. 4, part of the TNF documentation opened on 31 October and read again at Stage 5; the
  systematic column is the "absolute accuracy of averaged values", p. 3; the rows `TNF_sigma_*` of `data/parameters.csv` hold its
  upper values since 31 October, and the Stage-5 copy in `data/validation/` duplicates them outside the checksum): T 2 %, Y_N2 3 %, Y_H2O and Y_CO2 3–5 %, Y_CO and Y_H2 5–10 %; where it gives a range the source's own figures
  plot the larger value (Fig. A7 caption, p. 13), so the comparisons use the larger value. It has no entry for Y_O2, the Bilger
  Z or the LDV means: those comparisons carry no band and say "not stated". The values are in
  `data/validation/flameA_uncertainty.csv` (not in `data/flameA/`, whose Stage-0 reader refuses unknown files, and not in
  `data/tables/`, which enters the parameters' checksum).
- **Favre and Reynolds (hazard 8).** The model's T, Y_i and Z are Favre means, as are the `.fav` data: compare directly.
  The model's u is also a Favre mean; the LDV data are Reynolds means (both streams seeded, so the LDV mean is close to an
  unweighted time average). The difference ū − ũ = \overline{ρ′u′}/ρ̄ is not modelled; it is largest in the shear layer of
  the flame. State this on every velocity comparison; do not "correct" either side.
- **Coordinates.** The `.fav` centerline file's first column is labelled `r(mm)` but holds the axial distance from the
  nozzle exit (91.6–343.5 mm = 20–75 D); the radial files give signed r (both sides of the axis); the LDV files give signed x
  (radial) and z (axial from the exit). Model z = L_p + z_exp. Compare both sides of the axis separately and report their
  asymmetry as part of the data uncertainty. The axial LDV profile is built from the radial traverses' centerline points,
  which lie up to 1 mm off the axis: compare each point at its own (r, z), not on the axis.
- **Measured magnitudes to keep in mind:** centerline T peaks at 1919 K at 40 D (183.2 mm); the centerline Z crosses
  0.295 at 196 mm = 42.8 D (linear interpolation between 183.2 and 206.1 mm; derived); the exit profile integrates to a
  bulk velocity of 79–80 m s⁻¹ (both sides; derived) with a centreline value of 104.9 m s⁻¹ (U_c/U_b ≈ 1.32).
- **The COMSOL copies** of five of these files (`round_jet_burner_*.fav`, `*.dat` in the folder root) match the originals
  row for row (`literature/README.md`). Cite the originals.

---

## 9. Numerical methods

### 9.1 Finite-volume mesh (decision 4)

**Geometry and blocks.** A tensor-product grid in (r, z) whose lines pass through every corner of the geometry, so that
the pipe wall is a set of whole blocked cells and every wall is a set of whole cell faces:

```
r breakpoints:  0  |  R = D/2 = 2.29 mm  |  R + t_w = 3.17 mm  |  W = 50 D = 229 mm        blocks: jet, lip, coflow
z breakpoints:  0  |  L_p = 10 D = 45.8 mm  |  H = 130 D = 595.4 mm                           blocks: pipe, downstream
blocked cells:  lip block × pipe block (the pipe wall, no unknowns)
```

Each block is a graded line. Reuse the graded-line function of the Li-ion and plasma guides; q is the ratio of the
largest to the smallest cell (not a per-cell growth factor); the two-sided version is symmetric about the block centre:

```julia
"""graded(N, L; q, fine=:right|:left|:both) -> faces (length N+1, from 0 to L). q = largest/smallest width."""
function graded(N::Int, L::Float64; q::Float64 = 1.0, fine::Symbol = :right)
    if fine === :both
        @assert iseven(N)
        hL = graded(N ÷ 2, L / 2; q = q, fine = :left)              # 0 … L/2, fine at 0
        return vcat(hL, (L .- reverse(hL))[2:end])                    # mirrored: fine at L as well
    end
    r = N > 1 ? q^(1 / (N - 1)) : 1.0
    w = [r^(k - 1) for k in 1:N]                                      # increasing: fine at the left
    fine === :right && reverse!(w)
    w .*= L / sum(w)
    return [0.0; cumsum(w)]
end
```

(Unit test: the smallest cells sit at the ends named by `fine`, the faces increase strictly, the last face equals L to
round-off, and the ratio of the largest to the smallest width equals q.) **Specify a block by its count N and its smallest cell h_min**, and compute q from
them (bisection on the growth ratio), so that refinement controls the finest cell directly (rule N17).

**Mesh levels.** The block definitions are rows of `data/tables/meshes.csv` (no mesh number is typed into `src/`):

| Block | Fine end | M0 (the reference's counts and ratios): N, q → h_min, h_max | M0×2 (counts doubled, same q) | M1 (wall-resolved; `:integrate` only, deferred): N, h_min → q, h_max |
|---|---|---|---|---|
| r: jet [0, R] | at r = R (wall) | 20, q = 4 → 52 µm, 0.21 mm | 40, q = 4 → 26 µm, 0.105 mm | 48, 4 µm → q = 45.6, 0.18 mm (growth 1.085) |
| r: lip [R, R + t_w] | both ends | 20, q = 8 → 13 µm, 0.10 mm | 40, q = 8 → 6.4 µm, 0.051 mm | 40, 4 µm → q = 15.7, 0.063 mm |
| r: coflow [R + t_w, W] | at r = R + t_w | 20, q = 400 → 153 µm, 61 mm | 40, q = 400 → 81 µm, 32 mm | 64, 4 µm → q = 7.5×10³, 30 mm (growth 1.152) |
| z: pipe [0, L_p] | at z = L_p | 20, q = 200 → 56 µm, 11 mm | 40, q = 200 → 29 µm, 5.8 mm | 48, 4 µm → q ≈ 2×10³ (growth ≤ 1.2) |
| z: downstream [L_p, H] | at z = L_p | 200, q = 250 → 60 µm, 15 mm | 400, q = 250 → 30 µm, 7.6 mm | 240, 4 µm → q = 4.8×10³, 19 mm (growth 1.036) |
| fluid cells | | 60 × 220 − 400 = 12,800 | 120 × 440 − 1,600 = 51,200 | 152 × 288 − 1,920 = 41,856 |
| pipe wall cell | | d_w = 26 µm, y_P⁺ ≈ 9.2 (COMSOL's first node: 52 µm, y⁺ ≈ 18) | d_w = 13 µm, y_P⁺ ≈ 4.6 (node: 26 µm, y⁺ ≈ 9) | d_w = 2 µm, y_P⁺ ≈ 0.7 |

(Derived with the formula above, u_τ = 4.17 m s⁻¹; recompute in Stage 0 and record in `docs/stage0/mesh_table.csv`.)

**The Tuesday family is M0 and M0×2** (§29.3 R2). M0 has the reference's element counts and ratios: 12,800 elements, as
the re-solve's exported nodes confirm (`comsol_reference/README.md`). M0×2 doubles every count at the same ratio, as COMSOL's
`refine2` does (51,200 elements in both); its cells are 0.50–0.53 of M0's at both ends of every block, a
refinement ratio of 2 to within 6 %. Every production and identity run of Stages 1–5 uses these two meshes with
`WALL_TREATMENT = :wallfunction`. Two differences from the reference's meshes remain. They are our discretisation, measured
by M0 → M0×2, not deviations of the model: (1) the reference's mapped mesh is not a tensor product above the pipe: at the
outlet it has 20 elements over the core (4:1 toward the axis), 20 over the wake (4:1) and 20 outside (8:1), blended by the
mapping from the inlet-plane distributions, while M0 keeps the inlet-plane gradings at every z; (2) the reference's lip
carries about 20 elements across a flat top and two chamfers, M0 20 across the square top. M0×4 (204,800 cells,
y_P⁺ ≈ 2.3) is used only for the 1D Stage-1 order check (G1.4).

**The wall-resolved family** (`:integrate`, after Tuesday; O-28). M1 resolves the walls (first cell centre at 2 µm,
y⁺ ≈ 0.7 in the pipe). Higher levels: M_ℓ multiplies every block's N by 2^{(ℓ−1)/2} (rounded to even) and divides every
h_min by the same factor, so count and finest cell refine together (N17): M2 ≈ 8.4×10⁴ cells, M3 ≈ 1.7×10⁵ cells
(≈ 1.8×10⁶ unknowns).

**Why these places are fine.** The pipe's inner wall (u_τ = 4.2 m s⁻¹; with wall functions the wall cells sit at y_P⁺ ≈ 5–9,
and integration would need a 2.8 µm first centre for y⁺ ≤ 1), the lip's two
corners and top (the recirculation behind the 0.88 mm lip anchors the flame; hazard 6: the reference uses about 20 cells
across it), the exit plane z = L_p (the shear layers start there), and the coflow next to the pipe. The coarse far field
(cells up to 30 mm at r = 229 mm) carries a uniform coflow. The tensor product makes the cells next to r = R and R + t_w
long and thin far downstream (aspect ratio measured: 1,199 on M0, 1,181 on M0×2, the largest at r = R + t_w far downstream;
F0-12); that is harmless on an orthogonal grid for two-point fluxes, and it is what the reference's mapped mesh does too.
**The radial far field is coarse** (M0's coflow block grows by 1.37 per cell from r/D ≈ 0.7): it carries the 5 % two-level
estimate of the 50 D outputs and, at 20 D, our wider lean side against the reference (G4.7); a graded far-field radial block
is open item O-34.

**Geometric quantities** (per radian), with cell (i, j) spanning [r_{i−½}, r_{i+½}] × [z_{j−½}, z_{j+½}]:

```
centres            r_i = (r_{i−½} + r_{i+½})/2,   z_j = (z_{j−½} + z_{j+½})/2,   Δr_i = r_{i+½} − r_{i−½},  Δz_j likewise
centre distances   δr_{i+½} = r_{i+1} − r_i,      δz_{j+½} = z_{j+1} − z_j;   at a boundary face: d_b = half the cell width
scalar CV          V_ij = r_i Δr_i Δz_j            (= (r_{i+½}² − r_{i−½}²)/2 · Δz_j exactly, because r_i is the midpoint)
axial face         A^z_i = r_i Δr_i                 (face at z_{j±½} of cell (i, j))
radial face        A^r_{i+½,j} = r_{i+½} Δz_j       (zero at r = 0)
u-CV (i, j+½)      V^u = r_i Δr_i δz_{j+½};   axial faces at z_j, z_{j+1} (area r_i Δr_i); radial faces at r_{i±½} (area r_{i±½} δz_{j+½})
v-CV (i+½, j)      V^v = (r_{i+1}² − r_i²)/2 · Δz_j;   radial faces at r_i, r_{i+1} (areas r_i Δz_j, r_{i+1} Δz_j); axial faces at z_{j±½} (area (r_{i+1}² − r_i²)/2)
outlet u-CV        V^u = r_i Δr_i (H − z_N)       (half CV, §6.6)
```

The scalar volumes sum to the domain volume minus the pipe wall exactly: Σ V = (W² H − ((R + t_w)² − R²) L_p)/2 per radian
(Stage-0 gate, to round-off).

### 9.2 Transformed unknowns

Section 3.6 lists them. Every residual function starts by computing the physical fields once per call:

```julia
k  = exp(clamp(u[lk_idx(ly, c)], -50.0, 50.0))          # m² s⁻²; the clamp only guards exp
Yi = exp(clamp(u[lY_idx(ly, c, s)], -700.0, 5.0))       # species s = 1..5
YN2 = 1 - (Y1 + Y2 + Y3 + Y4 + Y5)
```

Clamp only the argument of `exp` and the table interval choice; never clamp an unknown, a flux or a rate (rule N22). The
N₂ closure is evaluated in every cell, never floored: a trial point with Y_N2 ≤ 0 is rejected by the step guard (§9.10)
before the residual is evaluated.

### 9.3 Fluxes

**Mass fluxes** (kg s⁻¹ rad⁻¹), from the face velocities and the face density, positive in +z and +r:

```
ṁ^z_{i,j+½} = ρ^z_{i,j+½} u_{i,j+½} A^z_i,      ρ^z_{i,j+½} = (Δz_{j+1} ρ_ij + Δz_j ρ_{i,j+1}) / (Δz_j + Δz_{j+1})
ṁ^r_{i+½,j} = ρ^r_{i+½,j} v_{i+½,j} A^r_{i+½,j}, ρ^r likewise in r
```

Inlet faces use the inlet density and the prescribed velocity; wall, axis and slip faces carry zero; the outlet face uses
ρ_f = ½(1 + s)ρ_int + ½(1 − s)ρ_amb with s = s_ε(ρ_int u_H A_z) (the switch is evaluated with the interior density, so the
definition is not circular; ρ_amb is the coflow-inlet density); the outlet half CV's pseudo-time term uses this ρ_f. **The same ṁ is used by continuity, by every scalar convective flux
and (averaged, below) by the momentum fluxes.** Then a uniform scalar is an exact discrete solution of its equation when
continuity holds: the test of §9.8 (b).

**Smooth upwinding (hazard 2).** First-order upwinding switches at ṁ = 0, a kink in the residual at every stagnation line
(the recirculation behind the lip has several). Replace the sign by a smooth one:

```
s_ε(ṁ_f) = ṁ_f / √(ṁ_f² + δ_f²),      δ_f = ε_up · ρ_cf · U_cf · A_f,      ε_up = 10⁻³  (`upwind_eps`)
          ρ_cf = 1.2003759 kg m⁻³ (row `rho_cf_ref`: the reference coflow density, a fixed constant even when `COFLOW_O2` or
          its continuation changes the coflow); A_f the area of the face the flux crosses (for momentum CVs, their own face)
φ_f = ½ (1 + s_ε) φ_f^L + ½ (1 − s_ε) φ_f^R
```

where φ_f^L and φ_f^R are the reconstructions from the left (−) and right (+) sides of the face. The scale δ_f uses the
smallest physical velocity of the problem (the coflow, 0.7 m s⁻¹), so the switch is smooth only where |u| ≲ 10⁻³ m s⁻¹ and
exact to O((δ/ṁ)²) elsewhere; δ_f is a constant of the mesh, not a function of the unknowns. Gate: ε_up = 10⁻³ and 10⁻⁴
give the same outputs within 0.25 % (Stage 2) (`UPWIND_EPS`).

**Reconstruction.** `CONVECTION = :upwind1`: φ_f^L = φ_L, φ_f^R = φ_R. `CONVECTION = :vanalbada` (production): a limited
linear reconstruction in the **unknown variable** (ℓ_i = ln Y_i, ℓ_k, ℓ_ω, T, u, v), then mapped to the physical value,
so that reconstructed Y, k and ω are positive by construction. In Stage 2 the species unknown is Y (`SPECIES_VAR = :y`, §3.6),
so the reconstruction is of Y: with `:upwind1` the face value is the upwind cell value and the steady problem with positive
inflow values is monotone; with `:vanalbada` it is TVD only to O(ε²) with ε = ε_lim/D (S_φ = 1 for a mass fraction as for the
log variables), and at the outer edge of the jet, where the species gradients are of the order of ε or smaller, the smooth
slope is effectively unlimited and undershoots: every Stage-2 `:vanalbada` state of the build holds negative mass fractions
there (Y_CO down to −1.9×10⁻⁴ on M0 and −9×10⁻⁵ on M0×2; −1.6×10⁻⁵ with ε_lim = 10⁻⁴), accepted for Tuesday and open as O-32
(F2-9). In ℓ the same edge has large ℓ gradients and the limiter acts. **The smooth-upwind blend acts on the physical values after
the mapping** (Y_f = ½(1+s)Y_f^L + ½(1−s)Y_f^R, likewise k, ω, T), and the convected enthalpy is h(T_f, Y_f) built from
those same face values (identity (c) of §9.8 depends on it):

```
slopes, on the line through LL, L, R (positions x):   s₋ = (φ_L − φ_LL)/(x_L − x_LL),   s₊ = (φ_R − φ_L)/(x_R − x_L)
sharp smooth positive part:  P_δ(x) = ½ ( x + √(x² + δ⁴) ),   δ = 10⁻² ε  (`limiter_delta`)
van Albada (smooth):  s_L = ( P_δ(s₋ s₊) + ε² ) (s₋ + s₊) / (s₋² + s₊² + 2 ε²)
φ_f^L = φ_L + s_L (x_f − x_L)            and symmetrically φ_f^R = φ_R − s_R (x_R − x_f) from R, RR
ε = ε_lim · S_φ / D,   ε_lim = 10⁻³,   S_φ = U_b (u, v), 1000 K (T), 1 (log variables);
    in the manufactured-solution tests of §14.4 the MMS's own scales instead: ε = ε_lim · 0.2 / (1 m) for every variable
```

(van Albada, van Leer and Roberts 1982, S11, opened 1 November 2026 in its 1997 reprint, give the regularised limiter
(s₋s₊ + ε²)(s₋ + s₊)/(s₋² + s₊² + 2ε²): their Eq. (37), p. 81 (reprint p. 100), factored. They apply it to dimensionless
per-cell differences (Δu/c, relative density differences) with ε² = O(Δη³) (0.008 in their runs), so its bias fades with
refinement; our ε = ε_lim S_φ/D is fixed in slope units, a guide choice that keeps the same discrete scheme on every mesh, which
suits Richardson extrapolation and makes the ε_lim gate necessary; F4-2.) With equal slopes s it returns s exactly, but at an extremum (s₋s₊ < −ε²)
its numerator is negative and the slope takes the wrong sign, up to about −0.2 of the larger slope. Here s₋s₊ in the
numerator is replaced by a sharp smooth positive part P_δ, a guide choice.) For s₋s₊ ≫ δ² the slope is the regularised van
Albada slope, between 0 and 2 min(|s₋|, |s₊|) up to O(ε²), and equal slopes are reproduced to O(δ⁴/s⁴); at an extremum
(s₋s₊ ≪ −δ²) it is ε²(s₋ + s₊)/(s₋² + s₊² + 2ε²) = O(ε²/|s|). The scheme is C^∞ and TVD to O(ε²). (The first form of this
guide put P(s₋s₊) with sharpness ε in the numerator and dropped the ε²; it biases every slope by s²/(s² + ε²) and is first
order wherever |s| ≲ ε: the third cold read measured an L2 order of 1.0 on the §14.4 manufactured solution, against 1.85–1.98
for this form.) Where LL or RR does not exist (the first cell next to a
boundary or a blocked cell), the reconstruction on that side is first order. Gate: ε_lim = 10⁻³ and 10⁻⁴ change the outputs by ≤ 0.25 % (`LIMITER_EPS`, row `limiter_eps`).

**Scalar face fluxes** (out of the cell on the left, L → R):

```
k, ω:     F = ṁ_f φ_f  −  Γ_f A_f (φ_R − φ_L)/δ,          Γ = μ + σ* μ_T (k), μ + σ μ_T (ω); φ physical
species:  F_i = ṁ_f Y_i,f  +  j_i,f A_f                    (j from §4.4 with the face values below)
energy:   F_h = ṁ_f h(T_f, Y_f)  −  λ_eff,f A_f (T_R − T_L)/δ  +  Σ_{k=1}^{6} h_k(T̄_f) j_k,f A_f
```

- Γ_f, λ_eff,f, D_i,f^m and D_T,i,f are **harmonic** distance-weighted means of the two cell values,
  Γ_f = δ / ((x_f − x_L)/Γ_L + (x_R − x_f)/Γ_R): exact for 1D diffusion across a jump and safe where μ_T changes by orders
  of magnitude across the edge of the jet. Evaluate every property at a cell centre from that cell's state, then average;
  never evaluate a property at an averaged state (Li-ion §9.3).
- **Diffusive face values**: Y_i,f (all six; used in the correction), ρ_f and T̄_f are distance-weighted linear
  interpolations of the two cell values; M_f = (Σ_k Y_k,f/M_k)⁻¹ from those Y_k,f; the mole-fraction difference
  x_i,R − x_i,L uses the two cells' own mole fractions. The **convective** face values (Y_i,f, T_f in the convective terms)
  are the smooth-upwind reconstructions above.
- **Boundary faces**: at **walls** there is no species or heat flux; with `:wallfunction` (default) the momentum, k and ω
  wall terms are those of §6.3 (τ_w, zero k flux, the ω penalty Γ_pen); with `:integrate` the viscous coefficients are
  molecular (μ for momentum, μ for the k and ω fluxes, since μ_T = 0 at the wall; §6.3); at **inlets** every face property (ρ, μ_e, Γ, D^m, D_T,
  λ_eff, M) is the adjacent cell's value; the
  boundary state enters only through the difference (φ_b − φ_P)/d_b and, at an inlet, through Y_i,f = Y_i,b in the
  correction and h_k(T_b) in the enthalpy diffusion.
  N₂ at the face: Y_N2,f = 1 − Σ_{i≤5} Y_i,f (convective) and likewise for the diffusive values, so the six convective
  species fluxes sum to ṁ_f exactly.
- j_k,f for all six species: molecular part −ρ_f D_k,f^m (M_k/M_f)(x_k,R − x_k,L)/δ, turbulent part
  −ρ_f D_T,k,f (Y_k,R − Y_k,L)/δ, then the correction j_k = j_k* − Y_k,f Σ_m j_m* (§4.4). Assert |Σ_k j_k,f| ≤ 10⁻¹⁴ ×
  Σ_k |j_k,f| in the face-flux unit test.
- `ENTHALPY_DIFFUSION = :off`: the last energy term uses h_k(T_c) of each receiving cell c instead of h_k(T̄_f) (two
  different values on the two sides; non-conservative by design, §4.6).

**Momentum fluxes on the staggered CVs.** The mass flux through a face of a u-CV or v-CV is the average of the two
scalar-cell mass fluxes it straddles, so that each momentum CV's discrete continuity is the average of its two scalar
cells' continuity rows (Morinishi et al. 1998 and 2004, S32). On uniform grids this makes the convection kinetic-energy
consistent; on graded cylindrical grids the averaged fluxes correspond to areas that differ from the momentum CV's own face
areas by ¼(r_{i+1} − r_i)(Δr_{i+1} − Δr_i), so the consistency is second-order rather than exact (harmless at convergence):

```
u-CV (i, j+½):  axial face at z_j:        ṁ = ½ (ṁ^z_{i,j−½} + ṁ^z_{i,j+½})
                radial face at r_{i+½}:   ṁ = ½ (ṁ^r_{i+½,j} + ṁ^r_{i+½,j+1})
v-CV (i+½, j):  radial face at r_i:       ṁ = ½ (ṁ^r_{i−½,j} + ṁ^r_{i+½,j})
                axial face at z_{j+½}:    ṁ = ½ (ṁ^z_{i,j+½} + ṁ^z_{i+1,j+½})
```

The convected velocity at each momentum-CV face is the smooth-upwind reconstruction of u (or v) along the line normal to
that face, from the velocity unknowns and the prescribed boundary velocities (inlet profile, zero at walls and axis).

**Stresses** (μ_e = μ + μ_T at cell centres; D_ij the discrete divergence of cell (i, j)):

```
D_ij      = [ r_{i+½} v_{i+½,j} − r_{i−½} v_{i−½,j} ] / (r_i Δr_i) + (u_{i,j+½} − u_{i,j−½}) / Δz_j
τ_zz,ij   = μ_e,ij [ 2 (u_{i,j+½} − u_{i,j−½})/Δz_j − (2/3) D_ij ] − (2/3) ρ_ij k_ij
τ_rr,ij   = μ_e,ij [ 2 (v_{i+½,j} − v_{i−½,j})/Δr_i − (2/3) D_ij ] − (2/3) ρ_ij k_ij
τ_rz at the corner (i+½, j+½):  μ_e,c [ (v_{i+½,j+1} − v_{i+½,j})/δz_{j+½} + (u_{i+1,j+½} − u_{i,j+½})/δr_{i+½} ]
          μ_e,c = arithmetic mean of μ_e over the fluid cells among the four around the corner (`SHEAR_FACE_MEAN =
          :arithmetic`, the model; `:harmonic`, the harmonic mean over the same cells, is a reported sensitivity, F1-4, O-30)
τ_θθ at the v-face (i+½, j):  μ_e,f [ 2 v_{i+½,j}/r_{i+½} − (2/3) D_f ] − (2/3)(ρk)_f,   μ_e,f, D_f, (ρk)_f linear between cells i, i+1
```

**Corner rules for τ_rz and the shear rate γ_c.** Classify each corner by the four cells around it (blocked cells and
positions outside the domain count as "solid"):

| Corner | Rule |
|---|---|
| interior (4 fluid cells) | the formula above |
| convex wall edge (3 fluid, 1 solid: the lip edges (R, L_p) and (R + t_w, L_p)); **both wall treatments** (§6.3, convex lip edges) | the formula above; the two velocities that lie on wall faces (v on the pipe wall face below L_p, u on the lip-top face) take the value 0 **at their own staggered positions** (the face centres), so the same δr, δz apply; μ_e,c = mean of μ_e over the 3 fluid cells |
| straight wall (2 fluid cells on one side, 2 solid: the inner and outer pipe walls, the lip top; also the inlet-plane corners (R, 0) and (R + t_w, 0), which count 1 fluid and 3 solid but are classified here explicitly) | `:wallfunction` (default): the wall shear is τ_w of §6.3; γ_c = mean of τ_w/μ_e,P over the wall cells touching the corner, Ω_c = ½ γ_c in magnitude (§6.3). `:integrate`: the wall-normal velocity is 0 on the wall; the wall-parallel gradient uses the wall value 0 at distance d_w: inner pipe wall ∂u/∂r = (0 − u_P)/d_w, outer pipe wall ∂u/∂r = (u_P − 0)/d_w, lip top ∂v/∂z = (v_P − 0)/d_w; μ_c = **molecular μ** (μ_T = 0 at the wall) |
| axis | τ_rz = 0, γ_c = 0 |
| slip wall (r = W) | τ_rz = 0, γ_c = 0 |
| inlet plane (z = 0), fluid above | ∂v/∂z = (v_P − 0)/(Δz₁/2); ∂u/∂r from the prescribed inlet face velocities; μ_e,c = mean of the 2 cells above |
| outlet (z = H) | ∂v/∂z = (0 − v_P)/(Δz_N/2); ∂u/∂r from the outlet face velocities; μ_e,c = mean of the 2 cells below |

Where a momentum-CV face is half wall and half fluid (the radial faces of the last jet-column u-CV at z = L_p and of the
first coflow column's u-CV at z = L_p, and the axial faces of the first v-CVs above the lip at r = R and r = R + t_w), the
face is split for the shear only (§6.3, convex lip edges): its wall part carries the wall shear of the wall cell it borders,
its fluid part the convex-edge corner value of the table above, each on its own area; the mass fluxes are not split. **γ_c is defined from the velocity differences
themselves** (the bracket of the τ_rz formula with the rule of the table), never as τ_rz/μ_e,c.

**The momentum balances**, integrated (residual = net outflow − forces; §4.8):

```
u-CV (i, j+½):
  F = [ṁ u]_{z_{j+1}} − [ṁ u]_{z_j} + [ṁ u]_{r_{i+½}} − [ṁ u]_{r_{i−½}}
      − (τ_zz,i,j+1 − τ_zz,ij) r_i Δr_i − (r_{i+½} τ_rz,(i+½,j+½) − r_{i−½} τ_rz,(i−½,j+½)) δz_{j+½}
      + (p_{i,j+1} − p_ij) r_i Δr_i  +  V^u (ρ^z u − (ρ^z u)°)/Δτ_u
v-CV (i+½, j):
  F = [ṁ v]_{r_{i+1}} − [ṁ v]_{r_i} + [ṁ v]_{z_{j+½}} − [ṁ v]_{z_{j−½}}
      − (r_{i+1} τ_rr,i+1,j − r_i τ_rr,ij) Δz_j − (τ_rz,(i+½,j+½) − τ_rz,(i+½,j−½)) (r_{i+1}² − r_i²)/2
      + τ_θθ,(i+½,j) (r_{i+1} − r_i) Δz_j
      + (p_{i+1,j} − p_ij) V^v/δr_{i+½}  +  V^v (ρ^r v − (ρ^r v)°)/Δτ_v
```

Check (unit test): with τ_rr = τ_θθ = τ₀ uniform and nothing else, the v-row is zero to round-off (the isotropic stress
exerts no net radial force); with uniform p, both rows are zero.

**Cell-centred velocity gradients** (for P_k, Q_vd, χ_ω, f_β):

```
∂u/∂z|_ij = (u_{i,j+½} − u_{i,j−½})/Δz_j,   ∂v/∂r|_ij = (v_{i+½,j} − v_{i−½,j})/Δr_i,   (v/r)_ij = ½ (v_{i−½,j} + v_{i+½,j}) / r_i
γ²_ij  = ¼ Σ_{4 corners} γ_c²,   γ_c = (∂v/∂z + ∂u/∂r)_c by the corner rules above (not τ_rz/μ_e,c)
Ω²_ij  = ¼ Σ_{4 corners} (½ (∂v/∂z − ∂u/∂r)_c)²      (at a wall-function straight-wall corner Ω_c = ½ γ_c, §6.3)
2 S:S  = 2 (∂v/∂r)² + 2 (v/r)² + 2 (∂u/∂z)² + γ²
χ_ω,ij = |x|_ε,  x = Ω²_ij (∂v/∂r + ∂u/∂z)_ij / (β₀* ω_ij)³
∇φ at a cell centre (φ = k, ω, physical values), each direction separately: the mean of the two face gradients,
       (∂φ/∂r)_i = ½ [ (φ_i − φ_{i−1})/δr_{i−½} + (φ_{i+1} − φ_i)/δr_{i+½} ];  a boundary face's gradient uses the
       boundary value at d_b (inlet values; at walls with `:wallfunction` zero for k and (ω_wf − ω_P)/d_w for ω, §6.3;
       with `:integrate` k = 0 and ω_w), and is zero at the axis, the slip wall, the outlet and walls for which the
       variable has a zero-flux condition
```

The same gradient function is used by Stage 1 (§14.3) and Stages 2–5, so that the 1D pipe is exactly the radial operator of
the 2D code.

Averaging the squares of the corner shear rates (not squaring an averaged shear) keeps P_k ≥ 0 in pure shear and keeps the
production of the near-wall cell consistent with the wall shear.

### 9.4 Exact Jacobians: automatic differentiation

> **One rule:** every production solve uses an exact Jacobian from forward-mode automatic differentiation. Finite
> differences are acceptable only to spot-check the AD Jacobian.

**Why finite differences fail here.** The rows span momentum (N), mass (kg s⁻¹), energy (W) and the ω equation near a wall,
where ω ~ 10⁹ s⁻¹ and the destruction term β ρ ω² ~ 10¹⁷ per unit volume; the eddy-dissipation rate is fast (A/τ_T ~
10⁴–10⁵ s⁻¹ in the shear layer) compared with convection in the slow coflow. A forward-difference step leaves truncation
errors in the large diagonal entries that bury the weak couplings, exactly as in our CO₂R model (a kinetic entry near 40
beside a diagonal near 4×10⁷; Newton stalled at ‖F‖∞ ~ 10⁻³ until ForwardDiff replaced FD; ours; Brady et al. 2021 for
porous electrodes).

**Type-generalisation checklist** (every function the residual calls):

1. Scalar arguments `::Real`, vectors `AbstractVector{<:Real}`; never `::Float64`.
2. Work arrays `zeros(eltype(u), n)` (or `similar(u)`), never `zeros(n)`.
3. Accumulators seeded with `zero(ElT)`.
4. No `Float64(x)`, `convert(Float64, x)`, `round` or `floor` on anything that carries a derivative. Table and interval
   choices use `ForwardDiff.value(x)` and evaluate the polynomial on `x` (§5.6).
5. Constant data (mesh, parameters, tables) stay `Float64`.
6. **Never name a type parameter `T`.** T is the temperature here, the exact clash of our CO₂R build, where a
   `where {T<:Real}` silently shadowed the global temperature. Use `ElT`.
7. Branches on values (the NASA interval, the max inside log-sum-exp, the outlet's inflow/outflow density) are allowed only
   where both sides give the same value and the same derivative at the switch, or where the switch is outside the range
   the solution visits (the NASA interval: continuous with a continuous c_p at 1000 K to the ~10⁻⁹ precision of the printed
   coefficients, §5.2, F0-7). Every other branch is a bug (§9.7 item 5).
8. `logsumexp`, `exp(clamp(...))` and the smooth sign must be written so their Dual parts are finite at every value
   reachable by a guarded Newton step (test: AD at Y = 10⁻³⁰⁰ and at a reaction zone with three equal arguments).

**Spot check** after every change to the residual: the AD Jacobian against central differences on 50 random columns at a
mild converged state: for each column j, d = (F(u + h e_j) − F(u − h e_j))/(2h) with h = 10⁻⁶ max(|u_j|, 1) (logarithmic
unknowns: h = 10⁻⁶), compared with J[:, j] by max_i |J_ij − d_i| / max(max_i |J_ij|, 10⁻³⁰⁰) ≤ 10⁻⁵. **Converged, not
constructed** (F2-1): at a constructed initial state the check fails by round-off in rows whose large terms dwarf the entry
(with Γ_pen = 10⁴ μ, the wall cell's ω row at M0's initial state: 6×10⁻⁵, falling as 1/h in an h-scan: 2.7×10⁻⁴ at 10⁻⁷,
9×10⁻⁷ at 10⁻⁵). The build checks the converged state (Stage 1: the converged M0 state perturbed by 10⁻³ relative; 3.7×10⁻⁸).
A column that still fails at a converged state is diagnosed by an h-scan: a mismatch that falls as 1/h and then grows as h²
is central-difference round-off, not an AD error (examples: the ω rows of a wall-resolved line, where ω ≈ 10⁹ s⁻¹; a Stage-3
trace column at Y = 1.9×10⁻¹² whose entries are 8.5×10⁻¹² of its rows' gross terms). Check such rows' terms on a milder state
instead (the `:integrate` wall terms on the M0 line: 3.9×10⁻⁸). **Unit seeds, not random directions**, for the sparse-versus-dense
check: in a larger CO₂R model of ours it compared column by column with unit seeds and found zero difference; random directional
derivatives carry round-off noise from functions like x/expm1(x) (ours).

**Hand-derived Jacobians go stale.** Our analytic Jacobian was 8.7–48.6× faster than AD and exact, until an audit changed
the physics and it no longer matched (2026-10-05, ours). Use AD. If profiling ever demands an analytic block, keep a
row-by-row comparison with AD in the test suite and run it on every change (rule N4).

### 9.5 Jacobian assembly at scale (decision 3: sparse AD with coloring)

| Stage | Unknowns | Assembly |
|---|---|---|
| 1 | ≤ 1.2×10³ | dense `ForwardDiff.jacobian!` with a `JacobianConfig` built once (chunk 12), converted to sparse |
| 2–5 | 10⁵–2×10⁶ | colored sparse forward-mode AD with a structural pattern (below) |

**The pattern is structural, built from the stencil, not probed.** Every row depends only on the unknowns of the cells
(and their owned faces) in the 5 × 5 block of cells centred on the cell the row belongs to; a face row (u or v) belongs to
both cells it separates, so its block is the union of the two 5 × 5 blocks (5 × 6). This covers the limiter reconstructions
along and across each line (± 2 cells, including the momentum CVs' radial and axial faces), the corner shear and viscosities
(± 1 diagonally), the cell gradients of k and ω, and the outlet half CVs. Write `jacobian_pattern(ly, mesh)` that marks this
superset.
Stored zeros inside the superset are harmless; a missing entry is not (Newton then stalls at a non-solution). Verify the
pattern once (rule N3, adapted): on a 12 × 16 mesh with the pipe, at three states (the Stage-2 initial state and two random
perturbations of it with a fixed seed), every nonzero of the dense ForwardDiff Jacobian lies inside the structural pattern.
Do not probe the pattern at a single physical state: symmetric or uniform states give exact zeros (CO₂R: a pattern probed at
an extreme anchor came out dense, 2551 colours against 92, because dual parts were NaN; ours).

**As built** (a tighter pattern inside the superset). The superset is never formed: the colouring by (i mod 6, j mod 6, slot of
the unknown in its cell) is a valid column colouring of it (36 × 11 = 396 colours). Compressed AD evaluations with that
colouring at two random perturbations of the initial state (f_β* forced onto its χ_k > 0 branch so its dependencies appear;
the pseudo-time terms on) keep the nonzero entries inside each column's candidate rows: the "tight" pattern, verified against
dense AD on T12x16 (G2.3). The production Jacobian is coloured greedily on it (SparseMatrixColorings) and evaluated in chunks
of 12 directions, threaded over chunks. **A tight pattern belongs to its scheme and switches: probe it per case** (18–31 s on
M0). The build reused the `:upwind1` pattern for `:vanalbada` (5,611,352 against 6,060,396 nonzeros on M0: the LL and RR
entries missing), and every jump to second order then stalled, on the θ_lim ladder too, until each case probed its own (X2).
Measured colours: 84 (`:upwind1`) and 94 (`:vanalbada`) at Stage 2 on M0, 132 at Stage 4 (7.7×10⁶ nonzeros), against the
estimate of ≈ 330 below. **Normative:** the structural superset above is the pattern; a tight pattern is an optimisation that is
valid only if it is probed per case with every multiplicative coupling at a nonzero value (θ_r, θ_h, θ_lim at 1, and the
reaction block evaluated even when the run has `REACTIONS = :off` or a ladder starts at θ = 0), because a factor that is zero
at the probe removes its entries and the later rungs then stall as the reused `:upwind1` pattern did. When in doubt, use the
superset (more colours, the same Jacobian).

**Coloring and compression.** Column-color the pattern (greedy, distance-2 in the column intersection graph;
SparseMatrixColorings.jl, S25) and evaluate one directional derivative per color with ForwardDiff duals of chunk width 12;
DifferentiationInterface with `AutoSparse(AutoForwardDiff(); sparsity_detector = KnownJacobianSparsityDetector(pattern),
coloring_algorithm = GreedyColoringAlgorithm())` does both. Expected color count: two columns conflict when some row's block contains both of their cells, i.e. when the cells are
within ± 4 cells (± 5 in the direction in which face rows' 5 × 6 blocks extend) in both directions; about 5 × 6 cells × 11
unknowns ≈ 330 colours (estimate; record the measured number at the Stage-2 gate). Cost ≈ colors/12 dual residual evaluations per Jacobian.

**Keep dense rows out of the coloring** (rule N2). There are none in Stages 2–5 by design: no global unknowns, no row that
sums over all cells. Two tempting designs would create them and must be avoided: a global mass-flow constraint on the fuel
inlet (the inlet velocity is prescribed instead, §6.2), and a global pressure anchor (the outlet traction fixes the level,
§6.6). Stage 1's constraint row on G is dense across the pipe radius; Stage 1 uses dense AD, so it does not matter there.

**Residual and Jacobian from the same functions.** The residual is a loop over faces (calling `scalar_face_flux`,
`momentum_face_flux`) and cells (calling `cell_source`); the Jacobian is the AD of exactly that residual. There is no
second code path.

### 9.6 Linear algebra by problem size

| Unknowns | Linear solver | Where |
|---|---|---|
| ≤ 2×10³ | sparse LU (UMFPACK), symbolic analysis reused | Stage 1 |
| 10⁵ – 5×10⁵ | UMFPACK with persistent symbolic analysis (§11.2), **unsymmetric strategy forced** | Stages 2–4 on M0 (1.3–1.4×10⁵), [workstation] |
| 5×10⁵ – 2×10⁶ | UMFPACK as above (the first build's solver on M0×2); since 10 November MKL Pardiso with the a priori row swap and matching off (§11.2, O-24), ≈ 10× faster per factorisation on M0×2, with UMFPACK as its fallback | Stages 2–4 on M0×2 (5.1–5.6×10⁵), [workstation]; the wall-resolved family (O-28) |

**As measured** (X8, F4-4). Pardiso was not installed in the [workstation] Julia environment, so the benchmark was not available
and UMFPACK solved every M0×2 problem: at Stage 2 one factorisation of the M0×2 Jacobian took 73 s with 1.3×10⁹ factor
nonzeros (M0: 11 s, 2.1×10⁸); at Stage 4 an M0×2 job held 28–40 GB. **Force UMFPACK's unsymmetric strategy**
(`UMFPACK_STRATEGY = UMFPACK_STRATEGY_UNSYMMETRIC` in the control vector of every factorisation): its automatic choice took the
*symmetric* strategy for the Stage-4 matrix (the T rows, with nonzero diagonals, make the pattern more symmetric), whose
diagonal pivoting meets the zero diagonals of the continuity rows; it filled beyond 25 GB on M0 and drove two jobs to 67 and
33 GB. Forced unsymmetric: 14 s and 2.8×10⁸ factor nonzeros on M0 (Stage 3: 12 s, 2.3×10⁸, unsymmetric by the automatic
choice). A left preconditioner of the energy rows did not reduce the fill.

**This system is a saddle-point system.** The continuity rows have no diagonal entry in p (the density depends on T and Y,
not on p), so the Jacobian has zero diagonal entries in its pressure rows. A direct solver must pivot. UMFPACK does (partial
pivoting with a threshold). For Pardiso, our Li-ion lesson (weighted matching off, `iparm(13) = 0`, fixed a block structure
where each potential block was singular on its own) **does not transfer blindly**: Pardiso's documentation recommends
matching (`iparm(13) = 1`) for nonsymmetric saddle-point matrices with zero diagonals. Benchmark both on the Stage-2 Jacobian
(M0×2) and choose by the recomputed true residual ‖Jx − b‖∞/‖b‖∞, not by Pardiso's own report. Record the outcome in §30.

**Lessons from our large solves** (a larger CO₂R model of ours, Li-ion; each cost days to find):

- **Memory, not time, limits direct solvers.** UMFPACK held more than 57 GB at 6.2×10⁵ unknowns (a larger model of ours); in this 2D model the fill is far
  smaller (nested dissection fill ~ N log N). Measure the factor size on M0 and M0×2 and extrapolate before any finer mesh.
- **One factorisation per Newton iteration**, with the symbolic analysis reused (`lu!`); our CO₂R code had once factorised
  twice per iteration.
- **Equilibrate rows (and columns) before a direct solve** (divide each row and its right-hand side by its largest entry,
  then each column). Here rows span the ω equation near walls (entries ~10¹⁰) and the coflow scalar rows (~10⁻⁶). This is a
  linear-solve detail only; the Newton kernel never measures a scaled residual.
- **Recompute the linear residual yourself** after every solve and keep an iterative-refinement sweep only if it lowers it
  by at least 10 %; if the solve misses 10⁻⁹, report it (and for Pardiso try the other matching setting).
- **Order the unknowns cell by cell** (§3.4) and let the solver's fill-reducing ordering (AMD in UMFPACK, nested dissection
  in Pardiso, `iparm(2) = 3`) do the rest.

### 9.7 Why naive Newton fails on this system

A textbook damped Newton (finite-difference Jacobian, residual-norm line search, start from a uniform field) fails here in
several independent ways. Implement every treatment from the start.

1. **Saddle-point coupling of pressure and velocity.** A segregated scheme (the reference's) needs damping 0.35–0.5 and
   ~10² outer iterations; one monolithic residual, one Jacobian and one pivoting direct solve remove the outer loop. The
   price is a Jacobian that needs pivoting (§9.6).
2. **Exact Jacobian** (§9.4).
3. **More than one steady state.** The cold branch and lifted branches exist (§7.2); Newton converges to whichever basin it
   starts in. Start on the burning branch and gate on it (§7.3, §7.5).
4. **Positivity.** k, ω and Y_i must stay positive under any step: logarithmic unknowns (§3.6) and the N₂ guard (§9.10).
   Never clamp an unknown in the residual: in a larger CO₂R model of ours a minor species clamped at zero stalled every sweep at
   2.73–2.79 V until the formulation was fixed; Newton cycling at a fixed residual with full steps is the signature (ours).
5. **Non-smooth terms.** The upwind switch at ṁ = 0, the limiter, the minimum of the EDM, |χ_ω| in f_β, the outlet's
   inflow/outflow switch: each is replaced by a smooth form with a stated sharpness (§9.3, §4.3, §4.5, §6.6), and each has
   a gate on the results not depending on it (§15.4). The f_β* branch is C¹ and the NASA interval switch is continuous in h and c_p to ~10⁻⁹ relative (§5.2); they
   stay.
6. **Scale disparity.** ω ranges over 10⁹ (wall to coflow), the rows have incommensurate units, the cells span 10⁸ in
   volume. Integrated FV rows (§4.8), logarithmic unknowns, correction-norm damping with iterate-derived weights (§11.3)
   and row equilibration only inside the linear solve (§9.6). Never scale rows inside the Newton kernel: in our CO₂R model
   row scaling crushed a kinetic feedback of ~40 against a conduction diagonal of ~4×10⁷ and Newton ignored it (ours).
7. **Strong expansion.** The density falls 7× across the flame; from a cold-flow initial state the first Newton step of
   the steady equations wants velocity changes of tens of m s⁻¹ everywhere. Pseudo-transient continuation (§12) makes the
   early iterations implicit-Euler steps of a physical-like transient that the kernel can follow.
8. **Trace species in logarithmic variables.** O₂ in the pipe sits near the inlet trace (10⁻²⁰) and decays further where it
   is consumed; the fuel species far into the coflow fall well below the seeds where they burn. Their logarithms move by
   tens per Newton step while carrying no physics. A uniform guard on Δℓ would freeze the whole step on them. The guard
   therefore ignores components below Y_guard = 10⁻¹⁰ (§9.10). Their columns are small but nonzero; the column
   equilibration of §9.6 restores them to O(1) for the LU. Check at the Stage-3 and Stage-4 gates that min ℓ > −550 (`ell_stop`) for
   every species (the exp clamp is at −700) and that no equilibrated column is zero. **That is not enough** (F2-4): a trace at
   10⁻²⁰ next to a cell with the species receives a finite flux, so its Newton correction in ℓ is ΔY/Y ≈ 10¹⁷, and the coupled
   corrections of its neighbours' traces can be as large, of either sign; the exemption then leaves the falling ones to the floor
   rule, which stalls the uniform factor. In ℓ (Stages 3–5) traces therefore move by the update map `TRACE_UPDATE = :log1p` of
   §9.10, and the kernel measures species by their Y-equivalent (F3-1, §11.3). Stage 2 avoids the problem by solving the species
   in Y (§3.6).

### 9.8 Exact discrete states (the analogue of "solve the equilibrium exactly")

In our CO₂R and Li-ion models the most useful single test was a state known to be an exact solution, at which every
residual must vanish to round-off. This model has no closed-form solution of the full equations, but it has exact
**discrete identities** that catch most residual bugs. Assert each one, with the residual measured relative to the gross
size of each row's terms (§11.7), before running any solve:

| Test | State | Rows that must vanish (≤ 10⁻¹² relative) | What it catches |
|---|---|---|---|
| (a) uniform flow | geometry without the pipe (`TEST_NO_PIPE = true`); u = U_cf at every axial face and at the inlet, v = 0, p = 0, the coflow-inlet composition everywhere (so ρ is uniform and equal to the outlet's ambient density), k and ω uniform, `TKE_IN_STRESS = :off`, μ_T frozen at a uniform value | continuity, both momentum rows (outlet traction, slip wall, axis, inlet included) | MAC metrics, r-weighting, hoop terms, outlet traction, boundary bookkeeping |
| (b) uniform scalar | **any** velocity field (it need not satisfy continuity); every cell, every inlet and the outlet's ambient value set to one composition Y* (so ρ is uniform at T₀); `REACTIONS = :off` | each species row i equals Y*_i × the continuity row of the same cell (pseudo-time terms off) | inconsistent mass fluxes between continuity and scalar convection; a correction that does not sum to zero; an N₂ face value that is not 1 − ΣY_f; the CO₂R "non-summing fluxes" bug |
| (c) uniform temperature | any velocity field; arbitrary composition fields; T = T₀ everywhere and at the inlets; `REACTIONS = :off`, `VISC_DISS = :off`, `ENTHALPY_DIFFUSION = :on`, `ENERGY = :solve` | each energy row equals Σ_{k≤5} (h_k(T₀) − h_N2(T₀)) × (species row k) + h_N2(T₀) × (continuity row), cell by cell (pseudo-time terms off) | an enthalpy flux not equal to Σ h_k × the species fluxes; convective T_f, Y_f inconsistent with the species face values; a missing N₂ enthalpy term |
| (d) element telescoping | any state; `REACTIONS = :on` from Stage 3 (at Stage 2 the reaction code does not exist yet: `:off`, so the sources are zero and only the fluxes telescope); pseudo-time terms off | for each element e (C, H, O, N): Σ_cells Σ_{i=1}^{6} a_ei (W_e/M_i) (species row i, N₂ row = continuity row − Σ_{i≤5} species rows) equals the sum of the element fluxes through the boundary faces computed independently | element-unbalanced reaction stoichiometry; boundary fluxes missing from the rows; molar masses inconsistent with the atomic weights |
| (e) the Stage-1 pipe | the 1D pipe residual applied to the Stage-2 pipe interior far from the exit, after Stage 2 converges | Stage 2's pipe cells reproduce Stage 1's profile within the discretisation error of the axial direction (a gate, not an identity) | inlet coupling, the fully developed condition |

### 9.9 Diagnosing near-singular Jacobians and stalled rows

Write these tools at the start, not when a run stalls.

- **Decode any unknown or row** into (i, j, field) (§3.4). The largest relative residual at a stall names the culprit.
- **Find the near-null direction** by inverse iteration with the live factorisation (start from a random vector, apply
  x ← J⁻¹x/‖J⁻¹x‖ five to ten times, decode the largest entries). In our CO₂R model this found σ_min ~ 4×10⁻¹¹ on one
  liquid's carbonate (ours).
- **Usual causes of singularity in this model:**
  - no pressure level: the outlet traction row missing or overridden (the null vector is a constant p);
  - a face of a blocked cell or a boundary carrying an unknown it should not (§3.4): an empty row or column;
  - v on an axis face included as an unknown;
  - a fluid cell enclosed by walls (a mesh-generation bug at the lip corners);
  - a species column that underflowed (Y < 10⁻³⁰⁰): check the minimum |column| at the Stage-2 gate;
  - k or ω at the clamp of exp (ℓ beyond ±50): the column becomes zero; a step guard failure.
- **Condition estimate.** For Stage 1 (N ≤ ~10³) compute `svdvals(Matrix(J))` once at the converged state and record the
  extremes. A large condition number alone is not a bug: our CO₂R Stage-5 system had cond(J) ~ 10²⁰ and was solved
  robustly by the stack of §11.

### 9.10 Homotopy, nonlinear elimination and step guards

**Step guards (all combined into one factor s that caps the kernel's damping factor, α ≤ s, so the whole step is scaled
uniformly; rule N7; §11.3):**

| Guard | Limit per Newton iteration | Why |
|---|---|---|
| species logs (ℓ form, Stages 3–5) | max \|Δℓ_i\| ≤ 2 over the components with max(Y_i, Y_i,new) ≥ Y_guard = 10⁻¹⁰; for the exempt (trace) components only a floor: ℓ_i + sΔℓ_i ≥ ℓ_floor = −600 (`ell_floor`). With `TRACE_UPDATE = :log1p` (the path, F2-4) a component whose **current** Y is below Y_guard is exempt from the Δℓ rule whatever its correction: a rising trace enters only the N₂ fraction to boundary, through its Y-space value; a falling one the floor rule through its mapped value, ℓ − log1p(s\|Δℓ\|) ≥ ℓ − τ(ℓ − ℓ_floor) | a factor e² per iteration in the species that carry physics; traces move freely but never reach the exp clamp at −700, where their Jacobian column would vanish (§3.6, §9.7 item 8) |
| species in Y (Stage 2, `SPECIES_VAR = :y`) | max \|ΔY_i\| ≤ ΔY_max = 0.1 (row `guard_dY`) over all five species; no positivity fraction to boundary on the species | replaces the ℓ rule (F2-8): 0.1 is 43 % of the coflow O₂ fraction and 18 % of the fuel CO fraction, so a step still crosses most of a mixing layer in a few iterations |
| N₂ closure | fraction to boundary: Y_N2,new ≥ (1 − τ) Y_N2 with τ = 0.5, in every cell (solved for s by bisection on the exact closure) | Y_N2 > 0 and Σ Y_i < 1 at every trial point |
| k, ω logs | max |Δℓ_k|, |Δℓ_ω| ≤ 2 | μ_T = ρ e^{ℓ_k−ℓ_ω} changes by at most e⁴ per iteration |
| temperature | max |ΔT| ≤ 100 K; and T − τ(T − 200 K) ≤ T_new ≤ T + τ(6000 K − T) | NASA range (a trial outside it would throw); strong but smooth coupling to ρ |
| velocity | max |Δu|, |Δv| ≤ 15 m s⁻¹ (0.2 U_b) | keeps the upwind switch and the limiter inside their smooth regime |
| p, G | none | linear in the residual |

**Scale the whole step, never clip components.** In our larger CO₂R runs component-wise clipping rotated the Newton direction
(‖F‖∞ grew from 1.7×10³ to 1.8×10¹⁰), and clipping one unknown while its tightly coupled partner stayed free
made every damping factor raise the residual (ours, 2026-10-03). One factor keeps the direction.

```julia
"Uniform step guard: the factor s ≤ 1 for the whole step du (§9.10)."
function step_factor(du, u, ly, P)
    s = 1.0
    for c in 1:ly.ncell
        for sp in 1:ly.nspec
            k = lY_idx(ly, c, sp); Y = exp(u[k]); Yn = exp(u[k] + du[k])
            if max(Y, Yn) >= P.Y_guard
                s = min(s, P.dlnY / max(abs(du[k]), eps()))
            elseif du[k] < 0                                            # trace: floor only
                s = min(s, P.tau * max(u[k] - P.ell_floor, 0.0) / -du[k])   # fraction to the floor
            end
        end
        s = min(s, P.dlnk / max(abs(du[lk_idx(ly, c)]), eps()), P.dlnk / max(abs(du[lw_idx(ly, c)]), eps()))
        if ly.has_T
            dT = du[T_idx(ly, c)]; T = u[T_idx(ly, c)]
            s = min(s, P.dT / max(abs(dT), eps()))
            dT < 0 && (s = min(s, P.tau * (T - P.T_lo) / -dT))          # P.T_lo = 200 K, P.T_hi = 6000 K (parameters.csv)
            dT > 0 && (s = min(s, P.tau * (P.T_hi - T) / dT))
        end
        for k in (uN_idx(ly, c), vE_idx(ly, c))
            k > 0 && (s = min(s, P.du / max(abs(du[k]), eps())))
        end
    end
    return n2_fraction_to_boundary(s, du, u, ly, P)    # 40 bisections on [0, s] keeping the feasible end, until
                                                         # Y_N2(u + s du) ≥ (1 − τ) Y_N2(u) in every cell (Y_N2 is concave in s)
end
```

The returned s is the cap on α in the kernel (§11.3), never a rescaling of du. `step_factor` also returns the index of the
component that set s; the kernel passes it out with `:guard_stalled`, and the log decodes it (§9.9). The trace floor is a
fraction to the boundary (τ = 0.5, like T): a trace approaches ℓ_floor = −600 geometrically and never reaches it, and a converged
state with any ℓ below `ell_stop` = −550 stops the gate (a trace held near the floor is a symptom, not a solution). The code
above is v1.0's rule (`TRACE_UPDATE = :log`); the path's rule for traces is the one in the table, with the update map below.
In code, the two branches that change (the build's `step_guard`):

```julia
if yform                                                  # SPECIES_VAR = :y: |ΔY_i| ≤ ΔY_max
    s = min(s, P.guard_dY / max(abs(du[k]), eps()))
elseif traceupdate && u[k] < log(P.Y_guard)               # TRACE_UPDATE = :log1p and a trace
    du[k] < 0 && (s = min(s, expm1(P.tau * max(u[k] - P.ell_floor, 0.0)) / -du[k]))   # falling: floor of the mapped value
else                                                      # v1.0's rule as above
    …
end
# the N₂ bisection then evaluates Y at the trial point by the same map (Y + sΔY; or exp(ℓ + sign(Δℓ) log1p(s|Δℓ|)) for a
# trace; exp(ℓ + sΔℓ) otherwise)
```

**The trace update map** (`TRACE_UPDATE = :log1p`, Stages 3–5; F2-4). The kernel's trial point is u + αΔu for every component
except an ℓ species whose current Y is below Y_guard, which moves as

```
ℓ_new = ℓ + sign(Δℓ) log1p(α |Δℓ|)          i.e.  Y_new = Y (1 + αΔℓ) when it rises (linear in Y),
                                                   Y_new = Y / (1 + α|Δℓ|) when it falls (positive for every α)
```

The direction stays the Newton direction (dY = Y dℓ) and the map agrees with u + αΔu to first order in αΔu, so the converged
state and the local convergence are unchanged, and the residual is untouched. Its companion: the simplified correction, computed
with the Jacobian at u, whose trace rows scale with Y(u), is expressed at the trial point, Δū_j ← Δū_j Y_j(u)/Y_j(u_trial) for
those components (without it a trace lifted from 10⁻²⁰ to 10⁻³ turns any leftover residual of its row into a simplified
correction of 10⁸, and the monotonicity test fails on it). The kernel takes the map and its companion as hooks
(`retract!`, `rescale!`; §11.3); the final correction of the steady solve uses them too. Measured: in the first Stage-2 attempt
in ℓ the guard factor at CFL 10⁻³ rose from 2×10⁻¹⁶ to 0.008 with the map; at Stage 3 the first step from the Burke–Schumann
state stalled at every CFL (10 → 0.08) on O₂ traces at 10⁻²⁰ on the rich side until the map was added back.

**Never accept a step that raises the merit** (rule N9). The affine-covariant kernel enforces this through its
monotonicity test on correction norms (§11.3). An averaged merit hides single rows: check the decoded worst row, not only
the average.

**Nonlinear elimination** (rule N10). No local block is eliminated by default. If the damping factor collapses to ~10⁻² for
many iterations in Stages 3–4 and the decoded worst rows are species rows in reaction-zone cells, the local stiffness of
the EDM source is the likely cause; implement `trial_hook!` that, at every trial point, re-solves each cell's five species
rows in full (its face fluxes re-evaluated with its own new ℓ_i, the neighbours' unknowns frozen; a 5×5 local Newton)
before the global residual is evaluated (in a larger CO₂R model of ours, the same device turned 31 iterations stuck at α = 0.01 into convergence in 11; 2026-10-03). It changes the path, not the solution.

**Coupling homotopies** (rule N15), used only as fallbacks: the limiter blend θ_lim (§7.4), the heat-release homotopy θ_h
(§7.3), a reaction homotopy θ_r scaling the EDM rate (θ_r = 0 is exactly Stage 2's residual; a diagnostic, not part of the path,
§7.6: its θ_r = 0 rung is a mixing solution, from which the seeds alone may not ignite; started from the Burke–Schumann state,
its failure at θ_r = 0 says only that the rate is not the cause, as at Stage 3, X14). Their rungs and CFL₀ are in §7.6. Rules measured on a larger CO₂R model of ours: steps Δθ ≤ 0.175, ≤ 0.0875 near θ = 1; one Jacobian pattern holds all θ; cache every converged θ and resume from the
last; save failed states too.

---

## 10. Numerical methods: what changed since the V7 guide

The V7 guide of our CO₂R bulk model (v7.2 is in `CO2R_Guide_v7.2/`) defined the solver this project starts from: a
monolithic Newton system with log concentrations, an exact dense ForwardDiff Jacobian converted to sparse, UMFPACK with a
persistent symbolic analysis, the affine-covariant error-oriented damped Newton kernel (Deuflhard's NLEQ-ERR), a tangent
predictor over a voltage grid, an absolute residual assertion, an exact-equilibrium initial guess, and per-stage binary
caches. It solved 400–1480 unknowns in 2–11 s per sweep at 2.0 Newton iterations per step (CO₂R guide §9.5.10).

Everything after V7 was learned by taking that solver to larger and stiffer models (larger CO₂R models, the plasma model, the Li-ion jelly roll). The Li-ion guide's §10 lists the changes as N1–N24; this section
carries them over and says where each is used here. The stage plans of §14 call them by these numbers.

### 10.1 The map

| # | V7 practice | Current practice | Evidence (ours) | Used here |
|---|---|---|---|---|
| N1 | dense ForwardDiff Jacobian, `sparse(J)` each iteration | dense AD only below ~5×10³ unknowns; sparse AD above (element/face-local or colored); residual and Jacobian from the same functions | a larger CO₂R model at 6.2×10⁵ unknowns: dense impossible; element AD matched dense AD to round-off | §9.5: dense in Stage 1, colored sparse AD (decision 3) in Stages 2–5 |
| N2 | no guidance on dense rows | keep dense rows and columns out of the coloring | one global-sum row: 927–960 colours instead of 87–92; sweeps 8.5× slower | §9.5: no global unknowns in 2D; prescribed inlet velocity; outlet traction instead of a pressure anchor |
| N3 | pattern from the dense Jacobian | probe at a physical state plus two random perturbations | symmetric states gave exact zeros; an extreme anchor gave NaN duals and a dense pattern | §9.5: a structural pattern from the stencil, verified once against dense AD at three perturbed states |
| N4 | (analytic Jacobian developed after V7) | AD by default; analytic blocks only with a row-by-row AD test | the analytic Jacobian went stale after a physics audit | §9.4 |
| N5 | UMFPACK only | Pardiso above ~2×10⁵ (3D); settings measured; true residual recomputed; FGMRES fallback | UMFPACK > 57 GB at 6.2×10⁵ unknowns; Pardiso matching on: residual 2×10¹⁰ in the Li-ion block structure | §9.6: UMFPACK to ~5×10⁵ in 2D; Pardiso on [workstation] for M0×2 and finer, with **matching benchmarked, not assumed off** (saddle point); the first build used UMFPACK on M0×2 (Pardiso not installed; §9.6) |
| N6 | affine-covariant kernel, correction norms | kept as the kernel, with N7–N10 | decisions invariant under row scaling | §11.3, every stage |
| N7 | log-step clamp on one block | one uniform factor from all guards | component clipping rotated the direction (‖F‖ 1.7×10³ → 1.8×10¹⁰) | §9.10 `step_factor` |
| N8 | log variables guarantee positivity | fraction-to-boundary for bounded non-log unknowns; floors never exactly zero | a floor of exactly 0 left an empty Jacobian column | §9.10: the N₂ closure and T ≥ 200 K by fraction to boundary; trace species exempt from the log guard |
| N9 | monotonicity test | descent only; check the decoded worst row | a 10× growth allowance let ‖F‖∞ climb 6.7×10⁵ → 10⁷ | §11.3, §15.3 |
| N10 | — | nonlinear elimination of stiff local unknowns (trial hook); static condensation | stiff local unknowns: α stuck at 0.01 for 31 iterations, then 11 iterations | §9.10: hook available for the EDM source in reaction-zone cells, off by default; no condensation (nothing local) |
| N11 | tangent predictor | tangent primary; secant fallback; never polynomial extrapolation | shift-only predictor: α ~ 10⁻⁵ for 300 iterations; secant: 25 → 1.3 min | §11.4: parameter continuations of Stage 5 and the homotopies; PTC steps use the previous state |
| N12 | halve once on failure | recursive halving (≤ 6 levels), then arclength to diagnose; save every failed state | a stall partway through a sweep was a real fold, others were bugs | §11.5, §12.4: CFL halving and parameter-step halving |
| N13 | no folds expected | Keller arclength with a tight bordered update (≤ 10⁻⁶) | a loose corrector drifted along near-null modes | §11.6: ignition/extinction turning points in a homotopy parameter are possible here (S-curve); diagnostic |
| N14 | anchor at the mildest voltage from the exact equilibrium | anchor converged as a real solve; away from thresholds; homotopy for stiff couplings | an anchor on a switching threshold was near-singular | §7.3, §9.8: initial states on the burning branch; exact discrete identities in place of an exact equilibrium |
| N15 | — | residual-blended coupling homotopy, Δλ ≤ 0.175 (≤ 0.0875 near 1), cache every λ | direct Newton failed on a larger model of ours; homotopy converged in 2.6 h | §9.10: θ_lim, θ_h, θ_r fallbacks |
| N16 | absolute ‖F‖∞ ≤ 10⁻⁶ | relative residual per row against the gross size of the row's own terms; tolerances per row group set from measurement | rows of incommensurate size: an absolute tolerance always or never passes | §11.7; also the SER merit (§12.3) |
| N17 | N = 80, q = 1.3 "within 0.2 %" | refine count and grading together; fit y = y∞ + a h_min + b h_max²; accept ≤ 0.25 % | at fixed q, more cells moved the error too slowly; a fixed-concentration term looked like mesh dependence | §9.1 mesh levels, §15.4 |
| N18 | steady state only | time integration on the same kernel (BDF2, events) | the battery needed a DAE integrator | §12: only pseudo-time (implicit Euler with local steps); no physical transient in this model |
| N19 | cache every converged state | plus manifests, hashes, atomic writes, never delete, save failed states | stale caches looked converged; deleted caches cost 20–30 min each | §13 |
| N20 | physics added stage by stage | every addition a switch; "off" bit-identical to the previous model; new couplings through θ with θ = 0 exactly the old model | the θ = 0 check exposed a +1.7 K false-heat bug | §14 (every stage), §21.1 |
| N21 | mass-balance check | conservation and double-counting audits at every cached state | ten double-counting defects in one audit; non-summing fluxes created mass | §4.10, §15.6 |
| N22 | — | no max/min/abs/clamp of unknowns in the residual; no unknown as a small difference of large ones | a clamped species stalled the sweeps of a larger model; Cs⁺ from electroneutrality flipped sign | §9.7 items 4–5; smooth forms everywhere; N₂ is never small |
| N23 | single process | ≤ 2–3 Julia processes per machine; check swap and load; detached runs with full logs; keep-alive for WSL | 221 processes crashed the laptop; a swapping laptop ran 17× slower | §16.3 |
| N24 | Nelder–Mead on kinetic parameters | CMA-ES with bounds; measured data only; held-out sets; refit after every physics change | a child run "lost" to its parent by search failure alone | §20: nothing is fitted in this project |

### 10.2 Burner translations of the stiffness lessons

The CO₂R stiffness came from fast buffer reactions and stiff local unknowns; the battery's from algebraic potentials
coupled to exponential kinetics. The burner's is different in kind; the same tools apply.

- **Pressure–velocity saddle point** (no CO₂R analogue except the gas-phase Darcy pressure; the closest is the Li-ion
  potential block with no diagonal of its own). Tools: monolithic Newton (N6), pivoting direct LU (N5, matching measured),
  correction-norm damping that never needs a pressure-row weight (N6, N16).
- **Near-wall ω** (a boundary layer of thickness ~10 µm in which ω varies by 10³): the analogue of the CO₂R reacting face,
  where the error was set by the finest cell. Tools: ln ω (§3.6), the wall-function penalty or, with `:integrate`, the
  ghost-face wall value (§6.3), mesh studies that refine the finest cell with the count (N17).
- **The eddy-dissipation source**: a fast, positive-feedback source (the product term) with a minimum in it; the analogue of
  the CO₂R buffer reactions (fast and stiff) combined with the battery's Butler–Volmer exponentials (strong feedback). Tools:
  smooth minimum in log form (§4.5), start on the burning branch (N14), nonlinear elimination available (N10).
- **Thermal expansion** (density ratio 7): no analogue in our earlier models at this strength. Tools: pseudo-transient
  continuation (§12) with local time steps, the heat-release homotopy as a fallback (N15).
- **Multiplicity** (cold, lifted and attached branches): the analogue of the CO₂R Stage-5 low-CO and high-CO roots, which
  passed every residual and conservation check and differed only in the physics diagnostics. Tools: anchor on the right
  branch by construction and gate on physics (attachment, burnt fraction, heat release; §7.5), never seed a solve from a
  cache of a different case (CO₂R §9.5.5, gotcha #0).

### 10.3 What did not change

- One monolithic residual, one exact Jacobian, one linear solve per Newton iteration.
- Integrated finite-volume residuals, fluxes computed once per face (§4.8).
- Correction norms with iterate-derived weights; error-estimate termination at rtol = 10⁻⁸; the final simplified
  correction applied for free (§11.3).
- Every converged state cached before anything else is done with it (§13).
- Every stage ends at a hard stop for review (§14).

---

## 11. Production solver stack

> **If you read one section of the numerics, read this one.** This is the nonlinear solver of every stage. It is the
> V7/plasma/Li-ion kernel with the post-V7 practices of §10 wired in, wrapped in pseudo-transient continuation (§12) instead
> of the CO₂R voltage continuation or the Li-ion time integration (decision 3).
>
> It is an **error-oriented, affine-covariant damped Newton method** (Deuflhard 2011, S12, §3.3, NLEQ-ERR). No residual
> norm is taken inside the kernel; termination is an estimate of the remaining solution error. Pseudo-time plays the role
> that voltage continuation plays in the CO₂R guide: it moves the iterate from a state the kernel can solve to the one we
> want, through a sequence of solvable problems.

### 11.1 Components, in dependency order

```
residual (integrated FV)            §4.8, §9.3      residual!(F, u, p, ctx; gross = nothing)   (p: continuation parameter)
pseudo-time terms                   §12.1            added inside residual! when ctx.ptc.active
exact Jacobian (AD)                 §9.4–9.5         jac!(J, u, ctx)  -> SparseMatrixCSC (pattern fixed per mesh)
persistent sparse LU / Pardiso      §11.2, §9.6      factor_solve!, resolve
affine-covariant Newton             §11.3            newton_affine!
step guard and trial hook           §9.10            step_factor, trial_hook!
pseudo-transient driver (SER)       §12              ptc_solve!
parameter continuation              §11.4–11.5       ramp!  (tangent / secant predictor, recursive halving)
pseudo-arclength (diagnostic)       §11.6            arclength!
post-solve residual assertion       §11.7            assert_residual!
balances                            §15.6            balances(u, ctx)
cache                               §13              save_state!, manifests
```

### 11.2 Persistent sparse LU workspace

Across pseudo-steps and continuation steps on one mesh the sparsity pattern is fixed, so the symbolic analysis runs once
and `lu!` refreshes only the numbers. The factorisation stays **live** after each solve, so the kernel's simplified
correction and the tangent predictor back-substitute against it without refactorising (the CO₂R guide's §9.5.2 code, with
the equilibration of §9.6 and the true-residual check added):

```julia
mutable struct AffineLU
    F::Union{Nothing, SparseArrays.UMFPACK.UmfpackLU{Float64, Int}}
    pattern_nnz::Int
    dr::Vector{Float64}; dc::Vector{Float64}       # row and column scalings of the last factorisation
    J::SparseMatrixCSC{Float64, Int}               # the unscaled matrix (for the true residual)
end
AffineLU() = AffineLU(nothing, -1, Float64[], Float64[], spzeros(0, 0))

"Equilibrate (rows by their max |entry|, then columns), factorise reusing the symbolic analysis, solve J x = b."
function factor_solve!(plu::AffineLU, J::SparseMatrixCSC{Float64, Int}, b::Vector{Float64})
    dr = 1 ./ max.(vec(maximum(abs, J; dims = 2)), floatmin())
    Js = Diagonal(dr) * J
    dc = 1 ./ max.(vec(maximum(abs, Js; dims = 1)), floatmin())
    Js = Js * Diagonal(dc)
    try
        if plu.F === nothing || plu.pattern_nnz != nnz(Js)
            plu.F = lu(Js); plu.pattern_nnz = nnz(Js)
        else
            lu!(plu.F, Js)                              # numeric refresh, symbolic analysis reused
        end
    catch
        try plu.F = lu(Js); plu.pattern_nnz = nnz(Js) catch; return (zeros(length(b)), false) end
    end
    plu.dr = dr; plu.dc = dc; plu.J = J
    x = resolve(plu, b)
    return (x, all(isfinite, x))
end

"Back-substitute against the live factorisation; one refinement step kept only if it lowers the true residual by ≥ 10 %."
function resolve(plu::AffineLU, b::Vector{Float64})
    x = plu.dc .* (plu.F \ (plu.dr .* b))
    r = b - plu.J * x
    x2 = x + plu.dc .* (plu.F \ (plu.dr .* r))
    r2 = b - plu.J * x2
    return maximum(abs, r2) <= 0.9 * maximum(abs, r) ? x2 : x
end
```

The kernel's `S.factor_solve!(J, -F)` and `S.resolve(-Ftr)` are these two functions bound to one `AffineLU`. Log
‖Jx − b‖∞/‖b‖∞ of every solve. For Pardiso, wrap the handle in an object with the same two functions. **Pass a control vector
with the unsymmetric strategy to every `lu` call** (F4-4, §9.6):

```julia
function umfpack_control()
    ctrl = copy(SparseArrays.UMFPACK.get_umfpack_control(Float64, Int))
    ctrl[SparseArrays.LibSuiteSparse.UMFPACK_STRATEGY + 1] = SparseArrays.LibSuiteSparse.UMFPACK_STRATEGY_UNSYMMETRIC
    return ctrl
end
# in factor_solve!:  plu.F = lu(Js; control = umfpack_control())
```

With it Stages 2–3 are unchanged (their automatic choice was already unsymmetric) and the Stage-4 matrix factorises in 14 s on
M0 instead of filling beyond 25 GB.

**The Pardiso backend (added 9–10 November 2026 by the operator, after the first build; O-24).** `src/linsolve.jl` has a
second backend behind the same two functions, chosen per run (`[solver] linear = "pardiso"` in the run file) or per case
(`linear = "pardiso"`) and recorded in the manifest's solver table. Since 19 November 2026 (Researcher B) `:pardiso` is the
default of the Stage 2–4 drivers; Stage 1 (1D, ≤ 2×10³ unknowns, no continuity row) keeps UMFPACK, and the model of record's
states were solved with UMFPACK (their manifests say so). The
linear solver is not a switch: it cannot move a converged state beyond the Newton tolerance, and the reuse check exempts
`src/linsolve.jl` as it exempts the march (`src/ptc.jl`).

- **Pardiso settings** (MKL Pardiso through `Pardiso.jl`, real nonsymmetric, `iparm` 1-based): nested dissection (METIS,
  `iparm[2] = 2`); static pivoting with perturbation 10⁻¹³ (`iparm[10] = 13`); **weighted matching off** (`iparm[13] = 0`) and
  Pardiso's scaling off (`iparm[11] = 0`), because the matrix arrives equilibrated; `iparm[12] = 2`, because a CSC matrix is
  the CSR array of its transpose; the analysis reused while the pattern is unchanged; threads = the run's Julia threads.
- **The a priori row swap** (`static_pivot_rows`): Pardiso pivots on the diagonal without row exchanges, and every continuity
  row has a zero diagonal (∂/∂p = 0 in the low-Mach form). Each cell's continuity row is swapped with the momentum row of its
  own north-face u (else its east-face v), which puts the pressure-gradient and the mass-flux entries on the diagonal; every
  cell of M0 and M0×2 has one of the two. Pardiso factorises the row-permuted matrix and solves with the permuted right-hand side.
- **Every solve is GMRES(40)** on the equilibrated matrix with the Pardiso factors as right preconditioner, to a relative
  2-norm of 10⁻¹² (at most 20 iterations); with the swap it takes 1–2. A solve whose GMRES ends above 10⁻¹⁰ (its own relative
  residual on the equilibrated system) is redone with UMFPACK on the same matrix and counted (`fallbacks` on the march's log
  line, with the GMRES iterations); ‖Jx − b‖∞/‖b‖∞ stays the logged accuracy of both backends. The fallback is not
  hypothetical: on a random Stage-2 state of the test mesh in the ln Y form (not the production form of Stage 2) GMRES did
  not converge with Pardiso's factors and UMFPACK answered; no production run on M0 or M0×2 has fallen back.

As measured on the cached Stage-4 states of the second-order jump (`scripts/diag/solver_bench.jl`, runs m0b–m0e and
m0x2a–m0x2b; [workstation] shared with other jobs, load 8–13):

| | UMFPACK (v1.0) | Pardiso, MKL defaults (matching on) | Pardiso, matching off, no swap | Pardiso, matching off, row swap |
|---|---|---|---|---|
| M0 numeric factorisation | 12.4 s | 1.4 s | 0.9 s | 1.0 s (20 threads) |
| M0 perturbed pivots; accuracy | — ; 5×10⁻¹⁵ after one refinement | 3; 10¹³ (GMRES stuck) | 12,348; GMRES 8 iterations to 10⁻¹² | 0; 6×10⁻¹⁵ direct, GMRES 1–2 |
| M0×2 numeric factorisation | 92 s (1.6×10⁹ factor nonzeros, 12.4 GB) | 8.6 s | 6.0 s | 8–10 s at 20 threads, 11.5 s at 12, 15.6 s at 8 (1.07×10⁹, 9.7 GB) |
| M0×2 perturbed pivots; accuracy | — ; 2×10⁻⁹ → 2×10⁻¹⁴ | 164; 10⁹⁹ | 49,388; GMRES 74 – >100 iterations, misses 10⁻¹⁰ | 0; 10⁻¹⁴ – 10⁻¹⁶ direct, GMRES 1–2 |
| M0×2 analysis | (symbolic, once) | 84 s | 8.5 s | 8.5 s, once; reused across the jump's steps with no loss |

The perturbed pivots of the unswapped matrix number one per cell (12,348 of 12,800 on M0, 49,388 of 51,200 on M0×2): they are
the continuity rows. MKL's default weighted matching should have paired them and instead made the factors useless. Not
pursued: a factorisation kept across pseudo-steps as a GMRES preconditioner (UMFPACK's, on M0: one CFL doubling took 50
iterations to 10⁻¹⁰, slower than refactorising; two or more did not converge in 120), Pardiso's two-level factorisation
(`iparm[24] = 10`) and its OpenMP nested dissection (`iparm[2] = 3`), both of which segfaulted, and UMFPACK with the METIS
ordering (same fill, same time). With the linear algebra at ≈ 10 s per Newton iteration on M0×2, the colored AD Jacobian
(≈ 40 s: 139 colours in 12 chunks of 12) and the residual evaluations (≈ 4 s each) are the cost. Narrower chunks, to occupy
all 20 threads, were slower (width 7: 45–49 s; each chunk is a full sweep of the mesh, and concurrent sweeps contend for memory
bandwidth), so the width stays 12.

End to end, on the second-order jump of the model of record (20 threads; runs `s4_all_solverM0_20261111-1031`,
`s4_all_solverM0x2_20261111-1105`): on M0, UMFPACK 611 s and Pardiso 366 s; on M0×2, Pardiso 1,735 s against the record's
5,142 s (58 s per Newton iteration against 171 s). Each followed the record's path step for step (the same pseudo-steps,
Newton iterations, merits and error estimates to the printed digits, no fallback, GMRES ≤ 2 iterations) to the record's state
within 1×10⁻¹¹ relative, the agreement of a UMFPACK re-solve with the record.

**Type stability (19 November 2026, the operator).** A profile (`scripts/diag/prof_residual.jl`) put one residual call on M0×2
at 2.8 s with 2.7 GB allocated, and the AD Jacobian at 36 s with 74 GB allocated, 26 s of it garbage collection: the residual
was compiled with runtime dispatch at 163 sites (JET's optimization analysis, `scripts/diag/jet_residual.jl`). The causes, all
removed without changing an operation:
- `JetProblem`'s fields `P`, `sw` and `edm` were declared `Params` and `NamedTuple`, abstract types; they are now type
  parameters of `JetProblem`. `Params`' `getproperty` tested `s in fields`, which did not fold for a constant name; it now
  compares with `===`.
- the wall-function cache was a `Vector{Any}`; it is a comprehension of the wall function's NamedTuple.
- the scalar faces' local function `rec` had keyword arguments, and a local function with several methods is boxed when a
  closure captures it; its arguments are positional.
- `h_species` built `Any[T_ref; brk; T]` on its `:comsol_ratio` branch, which made its return type `Any` in every mode and every
  energy term a dispatch; it loops over the sub-intervals without the array.
- the van Albada closures `recl`, `recr` took `a...`, a tuple heap-allocated at every face (`--track-allocation`); their nine
  arguments are explicit.
- the AD Jacobian scattered the partials of a chunk, whose type is known only at run time, in the threaded loop; the scatter
  (and the pattern probe's) is behind a function barrier.

JET then reports no dispatch, and the residual and the Jacobian (values and pattern) are bit for bit those of the old code at
six cached states: Stages 2, 3 and 4 on M0, the `props-comsol` ablation (the `:comsol_ratio` branch), and M0×2 with and without
the pseudo-time terms (`scripts/diag/typestab_check.jl`, `compare_dumps.jl`; logs in `build_history/typestab/`; tests 1317).
On M0×2 a residual takes 0.26 s (16 MB allocated) and the Jacobian 4.6 s (8 GB), and the pattern probe 39 s instead of 220 s.
The second-order jump took 91 s on M0 (366 s before) and 539 s on M0×2 (1,735 s before; 18 s per Newton iteration, of which the
Pardiso factorisation is now the largest part), on the same paths to the same states within 1.6×10⁻¹¹ (runs
`s4_all_typestabM0_20261119-1534`, `s4_all_typestabM0x2_20261119-1537`). After a change of the residual, `jet_residual.jl`
should still report no dispatch.

### 11.3 The affine-covariant damped Newton kernel

**The residual carries its parameters.** One callable object, mutated by the drivers, serves a whole pseudo-time march or a
continuation (one ForwardDiff tag):

```julia
mutable struct ResFun{C}
    ctx::C            # mesh, layout, parameters, tables, switches, previous pseudo-time level, Δτ field, flags
    p::Float64        # continuation parameter (Y_O2 of the coflow, μ, θ_h, θ_r, θ_lim, n, …) or unused
end
(rf::ResFun)(F, u) = residual!(F, u, rf.p, rf.ctx)
```

**Weights.** w_j = |u_j| + afrac · rms(|u| over j's block), with the blocks of §3.6; a block that is identically zero gets
unit weights. ‖d‖_w = √(Σ (d_j/w_j)²/N).

**The Y-equivalent species weights** (`SPECIES_NORM = :yequiv`, the path for the ℓ species, Stages 3–5; F3-1). Inside the
march and in the steady solve each ℓ species component's weight is replaced by w_j = (Y_j + afrac · rms(Y over the species'
block))/Y_j, so that a correction Δℓ counts as the change of mass fraction Y Δℓ relative to the species' own scale (the measure
of the Y form). With the weights above a trace at 10⁻²⁰ (|ℓ| ≈ 46) whose correction is 10¹² in ℓ (10⁻⁸ in Y) dominates the norm,
and the damping test fails on it: from the Burke–Schumann start of Stage 3 every first step stalled in damping this way. The
cost: species far below Y_guard, whose ℓ corrections the Y-equivalent norm does not see (Y Δℓ ≈ 0), can sit at a relative
residual q ≈ 1 when the error estimate says converged (the self-measured REL_RES_TOL read 10 for lY_CO on M0). **So every
state converged with these weights is polished once in the weights above** ("the final polish": a steady solve from it with
the rows `rtol_newton` and `max_iter_final`, 10⁻⁸ and 40 iterations, the trace map on, `reweight!` off), before the residual
assertion and before REL_RES_TOL is measured (§11.7); the unpolished state is kept as `steady_yequiv.bin`. If the final polish
does not converge, its iterate is saved (`failed/polish_guide_weights.bin`), the state converged with the Y-equivalent weights
is kept, and the residual assertion of §11.7 decides (with its own polish, rows `polish_rtol`, `polish_iter`). On M0 at Stage 3 the polish took 4 iterations (worst species relative residual 1.0 → 9.4×10⁻¹⁰,
element balances 2.4×10⁻¹² → 1.7×10⁻¹⁶, every key output unchanged to the printed digits); at second order 1 iteration. It
changes the convergence measure, not the solution.

**One iteration** (iterate u_k):

1. Weights from the current iterate.
2. Ordinary Newton correction: build the exact Jacobian, factorise, solve J_k Δu = −F(u_k). Compute the guard factor
   s = `step_factor(Δu, u)` (§9.10). **The guard caps the damping factor (α ≤ s); Δu stays the full Newton correction**, so
   the whole step is scaled uniformly and every correction norm below is that of the full correction.
3. A-priori damping from the previous iteration (Kantorovich-type estimate), clamped to [α_min, min(1, s)];
   α = min(`alpha_init`, s) at the first iteration.
4. Trial point u_k + αΔu; call the trial hook if any; evaluate F; back-substitute against the **still-live** factorisation:
   J_k Δū = −F(u_k + αΔu). Δū is the simplified correction.
5. Monotonicity test: accept iff ‖Δū‖_w ≤ (1 − α/2)‖Δu‖_w; on rejection halve α and repeat 4. After an acceptance with
   α < min(1, s), form the a-posteriori estimate h = 2‖Δū − (1 − α)Δu‖_w/(α²‖Δu‖_w) and α_post = min(1, s, 1/h); if
   α_post ≥ 4α, retry the trial once with α_post (and keep it only if it also passes the test).
6. Terminate when ‖Δū‖_w ≤ rtol; add the last Δū to the iterate (free extra order of convergence).

```julia
function newton_affine!(u::Vector{Float64}, rf, S;
                        rtol = 1e-8, max_iter = 40, alpha_init = 1.0, afrac = 1e-3,
                        alpha_min = 1e-8, final_correction = true,
                        guard = (du, u) -> 1.0, trial_hook! = nothing)
    N = length(u); w = ones(N)
    F = zeros(N); Ftr = zeros(N); utr = zeros(N); scr = zeros(N)
    du = zeros(N); dub = zeros(N); dub_prev = zeros(N)
    trial_hook! === nothing || trial_hook!(u)
    rf(F, u); all(isfinite, F) || return (converged = false, reason = :nonfinite_initial_residual, iterations = 0)
    alpha = alpha_init; alpha_prev = alpha_init; du_prev_n = NaN; dub_n = NaN
    for it in 1:max_iter
        J = S.jac!(u)
        d, ok = S.factor_solve!(J, -F)
        ok || return (converged = false, reason = :linear_solve_failed, iterations = it)
        copyto!(du, d)
        s = guard(du, u)                                                  # caps α (§9.10); du stays the full correction
        build_weights!(w, u, S.blocks, afrac)
        du_n = wnorm(du, w)
        du_n == 0.0 && return (converged = true, reason = :exact_step, iterations = it, err_est = 0.0)
        if it > 1 && isfinite(du_prev_n) && isfinite(dub_n)               # a-priori damping
            @inbounds for j in 1:N; scr[j] = dub_prev[j] - du[j]; end
            den = wnorm(scr, w) * du_n
            den > 0 && (alpha = min(1.0, du_prev_n * dub_n / den * alpha_prev))
        end
        s < alpha_min && return (converged = false, reason = :guard_stalled, iterations = it)
        alpha = clamp(it == 1 ? min(alpha_init, s) : alpha, alpha_min, min(1.0, s))
        accepted = false
        while alpha >= alpha_min
            @inbounds for j in 1:N; utr[j] = u[j] + alpha * du[j]; end
            trial_hook! === nothing || trial_hook!(utr)
            ok_eval = try rf(Ftr, utr); true catch e; e isa DomainError || rethrow(); false end   # out-of-range T: reject
            if ok_eval && all(isfinite, Ftr)
                db = S.resolve(-Ftr)                                     # back-substitution only
                if all(isfinite, db) && wnorm(db, w) <= (1 - alpha / 2) * du_n
                    copyto!(dub, db); accepted = true; break
                end
            end
            alpha /= 2
        end
        accepted || return (converged = false, reason = :damping_stalled, iterations = it)
        copyto!(u, utr); copyto!(F, Ftr); dub_n = wnorm(dub, w)
        if dub_n <= rtol
            if final_correction                                      # guarded like any step (§9.10)
                sf = guard(dub, u)
                @inbounds for j in 1:N; utr[j] = u[j] + min(1.0, sf) * dub[j]; end
                trial_hook! === nothing || trial_hook!(utr)
                ok_f = try rf(Ftr, utr); true catch e; e isa DomainError || rethrow(); false end
                ok_f && all(isfinite, Ftr) && (copyto!(u, utr); copyto!(F, Ftr))
            end
            return (converged = true, reason = :converged, iterations = it, err_est = dub_n,
                    theta = dub_n / du_n, alpha_final = alpha, residual = maximum(abs, F))
        end
        copyto!(dub_prev, dub); du_prev_n = du_n; alpha_prev = alpha
    end
    return (converged = false, reason = :max_iter, iterations = max_iter)
end
```

The a-posteriori retry of step 5 is not shown in the code; add it after `accepted = true` as described. Three hooks are not
shown either; the build's kernel takes them as keyword arguments: `retract!(utr, u, du, α)`, the update map that forms the
trial point (default u + αΔu; the trace map of §9.10 from Stage 3 on); `rescale!(Δū, u, utr)`, its companion on the simplified
correction; and `reweight!(w, u)`, applied to the weights after `build_weights!` (the Y-equivalent species weights above). The
kernel also returns the index of the component that set the guard factor and the one with the largest simplified correction,
for the log (§9.9). **The final
correction is guarded too**: ‖Δū‖_w ≤ rtol is an RMS bound, which allows a single component of size √N · rtol · w_j (with
N ≈ 5.6×10⁵ on M0×2 and the pseudo-step tolerance 10⁻³ that would be 0.75 w_j, hundreds of kelvin in one cell; at the final
rtol = 10⁻⁸ it is 7.5×10⁻⁶ w_j, harmless, and guarded all the same). It is therefore applied with the guard factor
of §9.10 and inside the same exception handling as a trial point, and **inside pseudo-steps `final_correction = false`**
(rtol_τ = 10⁻³ needs no extra order); only the final steady solve (rtol = 10⁻⁸) applies it.

**Correction to the template kernel (audit round 1, 31 October 2026).** The CO₂R and Li-ion kernels scale Δu by the guard
factor s before the monotonicity test. In the linear regime the simplified correction is then Δū = (1 − αs)Δu_N while the
test compares it with (1 − α/2)‖sΔu_N‖, so every step with s < 1/(1 + α/2) is rejected, and halving α makes the test harder.
The guards are most active exactly at the first pseudo-steps from constructed states here. Capping α by s instead keeps the
test affine-covariant and the step uniform. Do not copy the template's `du .*= s`.

**Why correction norms and not residual norms here.** The rows span momentum near the jet exit (N per radian, ~10⁻²),
species in the far coflow (kg s⁻¹, ~10⁻¹²), the ω equation at the wall (~10⁶) and energy (W, ~10). Any residual-norm merit
needs a weight per row, and one wrong weight hides a row: in our CO₂R model a pressure-continuity row of ~10⁻⁵ divided by a
10⁵ Pa scale became invisible and a sweep stalled at 66 of 89 voltages (V7 guide). The kernel's decisions are invariant
under row scaling, so the problem does not arise.

### 11.4 Predictors for parameter continuation

Pseudo-time steps use the previous pseudo-state as the starting point (the pseudo-time term makes it a good one). Parameter
continuations (the Stage-5 switches of §7.3, the homotopies θ of §9.10, the smoothing parameter n) use the **tangent**: at a
converged state with the factorisation live, du/dp = −J⁻¹ ∂F/∂p is one back-substitution:

```julia
"du/dp at a converged state; the factorisation of J(u) must be live in plu."
function tangent!(dudp, plu, rf, u; h = 1e-6 * max(abs(rf.p), 1.0))
    Fp = similar(u); Fm = similar(u); p0 = rf.p
    rf.p = p0 + h; rf(Fp, u); rf.p = p0 - h; rf(Fm, u); rf.p = p0
    d = resolve(plu, -(Fp .- Fm) ./ (2h))
    all(isfinite, d) || return false
    dudp .= d; return true
end
```

Structure of ∂F/∂p, a cheap correctness probe:

| Continuation parameter | Rows with nonzero ∂F/∂p |
|---|---|
| coflow O₂ mass fraction | continuity, k, ω, species and energy rows of the cells adjacent to the coflow inlet (inlet density and fluxes), the u-momentum rows of the first row above the coflow inlet (averaged inlet mass flux), and the rows of the outlet cells (ambient values in the smooth upwind) |
| μ (`MU_MODEL` ramp) | momentum, k, ω, species and energy rows (μ enters μ_e, the k-ω diffusion, Sc, Pr and Q_vd); with the inlet profile re-solved at each step (§7.3), also the continuity, scalar and momentum rows of the cells next to the fuel inlet (the inlet face velocities change) |
| θ_r (reaction homotopy) | species rows of cells with a nonzero rate (the energy rows have no reaction source in the enthalpy form) |
| θ_h (heat-release homotopy) | energy rows only |

Count the nonzeros once at the first converged state; a different structure means the parameter enters somewhere it should
not. Fallback when the tangent is unavailable: the **secant** through the last two converged states, step ratio capped at 2;
on failure retry once from the plain previous state before splitting the step (N11). Never extrapolate quadratically
through past states (CO₂R: that walked across a bend onto a wrong branch).

### 11.5 Continuation driver

```
stage start:   initial state (§7.3)  →  ptc_solve! (§12; inner kernel with alpha_init = 1e-2 in the first pseudo-step of the
               stage and 1 afterwards, rtol_τ = 1e-3; the path devices of §12.2–12.3)
               →  final steady solve: newton_affine!(rtol = 1e-8, alpha_init = 1, max_iter = 40) with the PTC term off
                  (on stagnation, the same solve from the last accepted state: device 5, §12.4)
               →  the polish in §11.3's own weights (ℓ species with the Y-equivalent weights, F3-1)
               →  assert residual (§11.7)  →  balances (§15.6)  →  cache (first thing after acceptance)
ramp (Stage 5 switches, homotopies):
               for each next parameter value:
                   predictor  u .+= Δp .* dudp           (tangent; secant fallback)
                   ptc_solve! with CFL₀ = 10 (often converges in the first pseudo-steps), then the final steady solve
                   assert residual → balances → cache → tangent
recovery:      on failure roll back to the last converged state, refresh the factorisation there,
               halve Δp recursively (≤ 6 levels) with CFL₀ = 1 on the half steps;
               if all halvings fail, continue in pseudo-arclength from the last state and write the path (§11.6)
```

**Branch check (once per build; §7.5 B5).** Reach the Stage-4 solution by two routes (the direct PTC from the
adiabatic-enthalpy state and the θ_h homotopy) and confirm they agree to the Newton tolerance. A wrong branch is off by a
flame length, not by 10⁻⁶.

### 11.6 Pseudo-arclength continuation (diagnostic)

Make the parameter an unknown, add the arclength equation in scaled coordinates and solve the bordered system with the same
kernel: unknowns (u, p); equations F(u, p) = 0 and N(u, p) = t_uᵀ S (u − u₀) + t_p (p − p₀)/p_s − Δs = 0, where
S = diag(1/scale) per unknown block, p_s is the parameter's scale, and (t_u, t_p) is the tangent in the scaled coordinates
(ũ = S u, p̃ = p/p_s) normalised to ‖t_u‖² + t_p² = 1 at the last converged point (u₀, p₀); Δs is the arclength step; the
bordered Jacobian is [J ∂F/∂p; t_uᵀS t_p/p_s], factorised directly
(one extra row and column; it does not enter the coloring because ∂F/∂p is computed by the central difference above).
The new tangent solves [J ∂F/∂p; old tangent row] t = [0; 1], normalised. Fixed physical scales for the tangent: velocities 1 m s⁻¹, T 10 K, ln k, ln ω, ln Y 1,
p 10 Pa, the parameter's natural unit. Accept a corrector point only when the full bordered update is ≤ 10⁻⁶ in those units
(N13). Use it when a parameter step fails after all halvings, to tell a turning point from a solver failure, and report
every fold. Here folds are physically possible: steady turbulent flames have ignition and extinction turning points (an
S-curve) in parameters that scale the reaction rate against mixing (A, θ_r) or the heat release (θ_h). Before interpreting a
fold as physics, check the balances (§15.6) and the switch-off regressions (§14): our false folds came from a
double-counted term and an inconsistent bath (N12, N20).

### 11.7 Post-solve residual assertion

`rtol` bounds the estimated solution error, not the residual. Enforce a residual guarantee separately, relative to the gross
size of each row's own terms (N16):

```julia
function relative_residual(u, rf)
    F = zeros(length(u)); G = zeros(length(u))
    residual!(F, u, rf.p, rf.ctx; gross = G)       # G[i] += abs(term) for every term added to row i
    r, iw = 0.0, 0
    for i in eachindex(F)
        q = G[i] > 0 ? abs(F[i]) / G[i] : abs(F[i])
        q > r && (r = q; iw = i)
    end
    return r, iw
end
```

Row groups: continuity, u-momentum, v-momentum, k, ω, each species, energy, G. Set `REL_RES_TOL` per group from the
distribution over the first clean converged state at rtol = 10⁻⁸, about ten times above its maximum (expect 10⁻¹²–10⁻⁹),
**after the polish in §11.3's own weights** (F3-1; measured on the first-order M0 state of each stage: at Stage 3 lY_CO
9.4×10⁻⁹, the other groups 10⁻¹¹–10⁻¹⁵). The model of record recorded a few continuations above it by round-off (Stage 2:
eps-chi's v group 2.3×10⁻¹² against 1.9×10⁻¹²; Stage 4: eps-up's v group 2.1×10⁻¹¹ against 1.3×10⁻¹²) as G2.4 and G4.2 fails.
Write the measured tolerances to the run's gate configuration and record their source state in the manifest of every state
checked against them. On failure, polish once ("the assertion polish": rtol 10⁻¹⁰, 3 iterations; rows `polish_rtol`,
`polish_iter`), re-check, and if it still fails: for a production state (a stage's `:upwind1` or `:vanalbada` state on M0 or
M0×2) stop with the decoded row; for a continuation, record the item as FAIL with its decoded row and continue, as the first
build did. The residual
is evaluated **without** the pseudo-time terms (they are off in the final steady solve). Folding a residual threshold into
the termination test costs iterations everywhere for nothing (+37–47 % in our builds that did it).

### 11.8 Production settings (starting values; measure before changing)

| Setting | Value | Why |
|---|---|---|
| `rtol` (final steady solve) | **1e-8** | the accuracy dial; in CO₂R 1e-3 → 1.03 iterations per step, 1e-8 → 2.0 |
| `rtol_τ` (inside a pseudo-step) | **1e-3** | a pseudo-step only needs to be solved well enough to be a good next state; tighter wastes iterations |
| `REL_RES_TOL` | measured per row group | §11.7 |
| `alpha_init` | **1.0** in pseudo-steps and continuation steps; **1e-2** for the first pseudo-step of a march from a constructed or transformed state (§7.6) | the pseudo-time term keeps the start in the basin; the very first step starts from a constructed state |
| `alpha_min` | **1e-8** | below this the damping has stalled: recover by halving the CFL or the parameter step |
| `max_iter` | **10** (pseudo-step, v1.0; the row) → **40** in every 2D march of the path and on M0×4 (`max_iter_ptc` 40, device 3, a run-file override of the row; §7.6) / **40** (final solve) | a pseudo-step that needs more than ~5 iterations usually had too large a CFL; but the wall cells' ω must climb e⁶–e⁸ to the penalty target under the Δln ω ≤ 2 guard, which takes more than 10 iterations at any CFL (F1-3) |
| step guards | Δln Y ≤ 2 (Y ≥ 10⁻¹⁰; traces by the map of §9.10), \|ΔY\| ≤ 0.1 with species in Y (Stage 2), Δln k, Δln ω ≤ 2, ΔT ≤ 100 K, Δu ≤ 15 m s⁻¹, N₂ fraction to boundary τ = 0.5; one uniform factor | §9.10 |
| `afrac` | **1e-3** | weight floor per block; insensitive |
| CFL₀ by start (§7.6 is normative) | Stage 1 M0, M0×2: 1; Stage 1 M0×4 and the `:integrate` lines: 100; Stage 2 from §7.3: 100 (device 4); Stage 3 from the Burke–Schumann state: 0.01; Stage 4 from the adiabatic-mixing state: 0.1; any march from a converged state (the jump to second order, continuations, θ_h rungs, the finer mesh): 10; B6 and the guide's plain starts: 1 | §7.3; the run file's `cfl0` per case overrides `cfl0`, `cfl0_stage4`, `cfl0_continuation` |
| CFL growth | SER exponent 1, growth per step ≤ 10×, cut ≥ 0.1×; on an easy step ×max(SER, 2) if the merit did not rise (`CFL_GROWTH = :easy`: ≤ 2 iterations or last θ ≤ 0.1, at α = 1; rows `cfl_easy_*`) | §12.3 |
| local Δτ | per-cell factors on a rejection (`LOCAL_DTAU = :factors`), the k-growth cap Δτ_c ≤ (τ/λ_c)(μ₀/μ_n)^p_cap with τ = 0.5, p_cap = 1 (`DTAU_SOURCE = :kgrowth_relax`; fixed cap `:kgrowth` in Stage 2) | §12.2 |
| SER merit | species rows' gross terms floored by the cell's continuity gross terms (`MERIT_SCALE = :massflux`, Stages 3–5) | §12.3 |
| CFL to drop the pseudo-time term | 10⁶ (`cfl_drop`; or μ_n ≤ 10⁻⁶, `mu_drop`); on stagnation the steady solve from the last accepted state (device 5) | §12.4 |
| homotopy Δθ | ≤ 0.175, ≤ 0.0875 near θ = 1 | measured on a larger CO₂R model of ours |
| recovery | per-cell Δτ retries, then ≤ 6 halvings (2 for the jump to second order), then the stage's fallback, then arclength | safety net |
| smoothing and wall | n = 32, ε_up = 10⁻³, ε_lim = 10⁻³ (δ = 10⁻² ε), ε_χ = 10⁻⁶, Γ_pen = 10⁴ μ (wall functions; 10³ μ in v1.0, F1-5; ε_wf = 10⁻³ only with `WF_FORM = :log`; C_w = 10 only with `:integrate`) | §4.3, §4.5, §6.3, §9.3; each with its gate |
| lip-window CFL cap | CFL_lip = 10³ (`cfl_lip`), used only by the lip watch's step 3 (not used by the build: the per-cell factors cover it, §12.4) | §12.4 |

### 11.9 Reproducibility checklist

- [ ] `Project.toml` complete: ForwardDiff, SparseArrays, LinearAlgebra, SparseMatrixColorings, DifferentiationInterface,
      Printf, TOML, DelimitedFiles; Pardiso on [workstation] (an optional extension, §16).
- [ ] Residual chain fully type-generic (§9.4); AD spot-checked against central differences; colored sparse AD equals dense
      AD column by column (unit seeds) on a small mesh; the structural pattern contains every dense nonzero at three states.
- [ ] Residual and Jacobian built from the same face and cell functions.
- [ ] Persistent LU: the second factorisation reuses the symbolic analysis; the factorisation stays live; equilibration
      inside; true residual recomputed.
- [ ] Kernel: correction-norm damping and monotonicity, error-estimate termination, final correction, uniform step factor.
      **No residual norm anywhere in the kernel.**
- [ ] Exact discrete identities (§9.8): (a), (b), (d) from Stage 2, (c) from Stage 4, at ≤ 10⁻¹² relative.
- [ ] PTC: conservative pseudo-time terms in physical variables; local Δτ frozen per pseudo-step; SER on the relative
      residual; the final solve without the pseudo-time term.
- [ ] The path (§7.3–7.4, §12.2–12.4): the formulation and path switches of the §14 registry stated in every run file; the
      steady solve after a stagnated march; the polish in the guide's weights; a Jacobian pattern probed per case.
- [ ] Relative residual assertion and the balances (§15.6) at every cached state.
- [ ] Every converged state cached before anything else (§13); failed states saved.
- [ ] Branch gates B1–B4 at every Stage-3/4 state; B5 and B6 once.

### 11.10 First-build sanity tests (in order; fix each failure before continuing)

| Step | Test | Pass criterion |
|---|---|---|
| 1 | Persistent LU: factorise and solve the same Jacobian twice | the second call skips the symbolic phase; `resolve` works without refactorising |
| 2 | NASA and Fuller evaluation (§5) | the tolerances of gate G0.2 (cp = dh/dT by AD to 10⁻¹⁰; Δ_fH° to 10⁻⁸ relative or 10⁻³ J mol⁻¹ absolute); the 1000 K jumps reported (≤ 10⁻⁶ relative expected) |
| 3 | Mesh (§9.1) | volumes sum to the analytic domain volume minus the pipe wall to round-off; walls are whole faces; no fluid cell enclosed |
| 4 | Exact discrete identities (§9.8 a, b, d; c once the energy rows exist in Stage 4), on T12x16 and M0, in both species forms (Y and ℓ) | ≤ 10⁻¹² relative in every row group |
| 5 | AD spot check at a mildly perturbed converged state (§9.4: not at a constructed state, where large-term rows are round-off limited) | worst relative difference to central differences ≤ 10⁻⁵ on 50 columns, or a failing column shown to be round-off by an h-scan (§9.4) |
| 6 | Sparse colored AD vs dense AD (12 × 16 mesh with the pipe) | identical to round-off, column by column |
| 7 | Stage 1 (pipe) converges with PTC, then the steady solve | ~2–4 iterations in the final solve; relative residual ≤ 10⁻¹⁰ |
| 8 | Method of manufactured solutions (§14.3, §14.4) | observed orders within 0.1 of the design order |
| 9 | Balances at every cached state (§15.6) | ≤ 10⁻¹⁰ relative to the sum of the magnitudes of the balance's terms (round-off up to the row residuals; a larger error is a bug) |
| 10 | Stage-specific gates | §14 |

**If step 4 fails:** the residual is wrong, not the solver: check the face areas and volumes (r-weighting), the averaging of
mass fluxes for momentum CVs, the outlet traction sign, the N₂ face closure and the mixture correction.

**T12x16 is not a march test** (X4). Its downstream cells span several D, and its first pseudo-step fails even with the path's
devices (the k row of the lip-top cell takes Δℓ_k ≈ −40 at CFL 1). Use it for the identities, the AD and pattern checks and a
smoke run of the driver (the case loop, the inlet-profile pipe solve, the exports, the summary); the converged-state gates are
first exercised on M0.

### 11.11 Scaling the stack

- **2D direct solves suffice** up to ~2×10⁶ unknowns on [workstation] (estimate; measure the factor size on M0 and M0×2 and
  extrapolate before any finer mesh). Newton–Krylov (Li-ion §11.11) is not planned; it is the fallback if M3 does not fit.
- **Factorisation reuse across pseudo-steps** (a chord iteration with a held factorisation, refreshed when the contraction
  θ exceeds 0.5 or the CFL changed by more than 4× since the factorisation; Li-ion Stage 5 "modified Newton", 5.5× faster
  there). It changes the path, not the converged state, because the final steady solve uses exact Newton. Measure at Stage 2
  on M0×2 before relying on it; off by default.
- **Threads.** Residual and Jacobian evaluation threaded over cell colours (no write conflicts); BLAS threads 1 during
  assembly; Pardiso threads = `Threads.nthreads()`. Every run is on [workstation] (§16.3): ≤ 12 threads while COMSOL runs
  there (it takes 16 of the 32 cores), ≤ 24 otherwise. The laptop runs no Julia.

---

## 12. Pseudo-transient continuation

### 12.1 The pseudo-time problem

Pseudo-transient continuation (ΨTC; Kelley and Keyes 1998, S9) adds to each conservation row the implicit-Euler term of a
pseudo-time derivative and marches the resulting sequence of nonlinear problems toward the steady state. At step n, with
the previous accepted state u°:

```
F_τ(u) = F(u) + V_c ( q_c(u) − q_c(u°) ) / Δτ_c          for every conservation row
q = ρ (continuity), ρ^z u (u-CV), ρ^r v (v-CV), ρ k, ρ ω, ρ Y_i, ρ h (energy)         (physical quantities, §3.6)
```

The pseudo-time term uses the **physical conserved quantity**, never the transformed unknown, so a pseudo-step conserves
mass, species and enthalpy like a real implicit-Euler step (plasma guide §12.2 and Li-ion §3.6, same rule). The Stage-1
constraint row on G has no pseudo-time term. The continuity row's term contains ρ(T, Y), not p: pressure stays the Lagrange
multiplier of continuity, as in a low-Mach transient. Each pseudo-step's problem F_τ(u) = 0 is solved by the kernel of
§11.3 to `rtol_τ` = 10⁻³.

### 12.2 Local pseudo-time steps

The cells span a factor 10⁸ in volume and the velocities a factor 10² (jet against coflow), so one global Δτ is either too
small for the far field or too large near the lip. Use a local step from a CFL number:

```
Δτ_c = CFL_n · ρ_c V_c / ( Σ_{faces of c} max(ṁ_f,out, 0) + Σ_{faces of c} Γ_f A_f/δ_f )
       Γ_f = max( μ_e,f, ρ_f max_i D_i,f^m + μ_T,f / min_i Sc_T,i,f, λ_eff,f/c_p,f )   (the face values of §9.3; boundary
       faces use the cell values and δ_f = d_b; ṁ_f,out is the outward mass flux)
Δτ_u, Δτ_v = arithmetic mean of the two scalar cells' Δτ that the momentum CV straddles; the outlet half CV uses Δτ of its cell
```

Δτ_c is computed **once per pseudo-step** from the previous accepted state u° (Float64, outside the AD), so the max(·) in it
is not a kink in the residual. The denominator is the cell's outflow plus diffusive conductance: Δτ_c/CFL is the shortest
residence time of the cell. (The build computes the conductance from cell values, below; use that form, so that runs are reproducible against its
records.) Inflow is not
counted, so an inlet cell at rest gets the diffusive time scale (≈ 300 × the transit time of the 80 m s⁻¹ inflow): an
unverified lead for B6 (O-35).

Two devices modify Δτ_c; both are path devices (the steady state does not depend on Δτ), both are part of the specified path,
and both are switches (§14 registry).

**Per-cell factors on a rejection** (`LOCAL_DTAU = :factors`; F2-6, adjusted at Stage 4, F4-8). On a rejected pseudo-step, before
the CFL is halved, the march computes the Newton correction of the pseudo-step's problem at u° and, if the rejected iterate
u_fail is finite, at u_fail (same pseudo-time terms), and for each correction the per-cell factor

```
f_c = min(1, 1/r_c),   r_c = max over the cell's guarded components of |Δ|/limit (§9.10): Δℓ_k, Δℓ_ω, ΔT, Δu and Δv of
      its own velocity unknowns, and every species (ΔY/ΔY_max with species in Y; Δℓ/Δℓ_max in ℓ, except a rising trace, which
      the map of §9.10 moves exactly enough in Y)
```

It takes the smaller of the two factors, floors it at 0.1 (`cfl_cut_min`) per retry, multiplies it into the cell's current
factor, and retries at the same CFL with Δτ_c × factor_c, at most `max_halvings` times per step before the halving of §12.4.
After every accepted step the factors relax: factor_c ← min(1, 10 factor_c) (`cfl_growth_max`). A component driven by a source
that does not vanish with it (ω in the stagnant strip above the lip of the §7.3 column, where the production α ρ S² does not
depend on ω or k while the row's diagonal is ∝ ω: Δℓ_ω ≈ α S² Δτ/ω ≈ 10⁸ at CFL 1 on M0) has a correction ∝ Δτ_c, so the reduced
Δτ_c brings it to the limit; halving the global CFL six times cannot reach a factor 10⁸. **Why the rejected iterate too:** on
M0×2 at Stage 4 the stall developed within the step (the correction at the rejected iterate asked Δ ln k of −5 … −18 in the
outer shear layer 2–4 mm above the lip, Newton's model heading for a laminar root), where the correction at u° was not yet large;
the factors from u° stopped shrinking (0.10, 0.050, 0.045, 0.041 over four rejections at CFL 254), and with the iterate's the
march passed CFL 254 at the next try. Combine the factors by multiplication, not by min with the old factor (a bug of the first
build left them at 0.1).

**The k-growth cap** (`DTAU_SOURCE = :kgrowth`, Stage 2; `:kgrowth_relax`, Stages 3–5; F2-6b, F3-4). Where production exceeds
destruction, k grows at λ_c = P_k/(ρk) − β*ω > 0 (ω small beside shear), and the pseudo-time Jacobian of the k row is singular
where Δτ_c λ_c = 1; the §7.3 column spans λ up to ~10¹¹ s⁻¹, so at any CFL some cell sits near it (a diagnostic of the build
found exactly this singularity, with corrections |Δℓ_k| ≈ 2×10²⁰ in the strip and |Δp| growing 8×10² → 10⁶ Pa as the CFL fell
at the inner lip corner). The cap keeps every cell at most the fraction τ of the way to its singular step, whatever the CFL:

```
Δτ_c ≤ (τ/λ_c) · (μ₀/μ_n)^p_cap        for λ_c > 0 (computed at u° in Float64 from the cell's P_k, ρ, k, ω),
       τ = 0.5 (row `guard_tau`), p_cap = 1 (row `kcap_relax_exp`), μ₀ the merit of the march's initial state, μ_n the merit
       of the last accepted state (factor max(1, μ₀/μ_n)); with `:kgrowth` the factor is 1
```

The fixed cap (Stage 2) stays active at the steady state wherever production exceeds destruction, so it can hold a march short
of the §12.4 thresholds: the Stage-2 `:vanalbada` marches (M0, M0×2) and most Stage-2 continuations stagnated and ended by
device 5 (§12.4), while the M0 `:upwind1` march reached CFL 10⁶. The relaxation is Researcher B's
condition at the Stage-2 gate (one decade of merit, one decade of cap); at small CFL it binds nowhere (Stage 3: 0 cells at CFL
0.0075), later it does (Stage 3 M0: from CFL ≈ 3 on, up to 4,908 cells, relaxed ×410 as μ fell to 9×10⁻⁷). Log the number of
capped cells and the relaxation factor on each step's line.

**Together, as built** (one form; the build's `ptc_on!` and `ptc_solve!`):

```
at the start of every pseudo-step (and of every retry), from u° in Float64:
    den_c  = Σ_faces max(ṁ_f,out, 0) + Σ_interior faces max(Γ_c, Γ_n) A_f/δ_f + Σ_boundary faces Γ_c A_f/d_b
             Γ = max(μ_e, ρ (max_i D_i^m + max_i D_T,i), λ_eff/c_p)   (the last term with ENERGY = :solve)
    Δτ_c   = CFL · f_c · ρ_c V_c / den_c                     f_c the cell's current per-cell factor (1 if none)
    λ_c    = max(0, P_k/(ρk) − β*ω)_c                         P_k as the cell's k row uses it (P_wf replaces the shear part
                                                             in a wall cell); β* with f_β*
    Δτ_c   = min(Δτ_c, cap · τ/λ_c)  where λ_c > 0            cap = max(1, μ₀/μ_n)^p_cap (:kgrowth_relax) or 1 (:kgrowth)
    Δτ_u, Δτ_v = mean of the two cells' final Δτ_c (factored and capped); the outlet half CV takes its cell's
on a rejection (LOCAL_DTAU = :factors), at most max_halvings times per step, before the CFL is halved:
    g_c = min over {u°, u_fail} of min(1, 1/r_c),  r_c = max(|Δℓ_k|, |Δℓ_ω|)/Δℓ_max, |ΔY_i|/ΔY_max (Y form) or |Δℓ_i|/Δℓ_max
          (ℓ form, every species but a rising trace), |Δu|, |Δv| of the cell's own velocity unknowns /Δu_max, |ΔT|/ΔT_max;
          the N₂ fraction to boundary is not part of r_c
    g_c = max(g_c, cfl_cut_min);  f_c ← f_c · g_c;  retry at the same CFL; log "local Δτ reduced in N cells (smallest factor)"
on a CFL halving: the factors are kept (they are not reset)
after every accepted step: f_c ← min(1, cfl_growth_max · f_c); all 1 → no factors
μ₀ = the merit (§12.3, with the floor of MERIT_SCALE) of the march's initial state; on a resume, of the resumed state
```

The factors reuse the rows `max_halvings`, `cfl_cut_min` and `cfl_growth_max`, as built; the conductance form is the build's
(v1.0's face-value form of the formula above it gives a different but equally valid path).

### 12.3 Switched evolution relaxation

The CFL number follows the progress of the steady residual (Mulder and van Leer 1985, S10; the SER rule of Kelley and Keyes
1998, S9):

```
μ_n   = RMS over all rows i of |F_i(u_n)| / G_i(u_n)       (the steady residual, relative to each row's gross terms, §11.7)
CFL_{n+1} = CFL_n · clamp( (μ_{n−1}/μ_n)^p , 0.1, 10 ),    p = 1
start:       CFL_1 = CFL_0 (no update until two merits exist: μ_0 from the initial state, μ_1 from the first accepted step)
rejection:   a rejected pseudo-step first retries at the same CFL with the per-cell factors of §12.2, then halves CFL_n and
             retries (§12.4); SER then continues from the CFL of the accepted step with μ_{n−1} the merit of the last accepted
             state
end:         when CFL_n ≥ 10⁶ (`cfl_drop`) or μ_n ≤ 10⁻⁶ the march ends (§12.4); the only caps are `cfl_wait_cap` after a
             failed steady solve and, if the lip watch's step 3 is ever used, `cfl_lip` on the lip-window cells
```

The merit μ is outside the kernel: it is a progress measure for the step size, not a damping or termination test, so the
"no residual norm in the kernel" rule is intact. Using the relative residual makes μ independent of row units (N16); an
absolute residual norm would be dominated by the ω rows at the wall.

Two refinements are part of the specified path (switches in §14; both change the path, never the converged state, and leave
the residual, the gates and REL_RES_TOL untouched):

- **The species rows on the mass-flux scale** (`MERIT_SCALE = :massflux`, Stages 3–5; F3-3). In the merit only, each species
  row's gross terms are floored by its cell's continuity gross terms, G_i ← max(G_i, G_continuity,c), so that a species
  imbalance counts as a fraction of the cell's mass throughput (with ℓ unknowns a row's own gross terms scale with Y). From the
  Burke–Schumann start the rows of traces (O₂ at 10⁻²⁰ on the rich side, CO₂ and H₂O in the jet core) and of the coflow's seeds
  sat at q ≈ 1 until they relaxed on their own residence times, carried 96 % of Σq², and held μ at 0.157–0.160 with the CFL stuck
  at 0.008; with the floor μ was 0.040, carried by the v and k rows.
- **CFL growth on easy steps** (`CFL_GROWTH = :easy`; F3-5, adjusted twice at Stage 4, F4-7). After an accepted step whose kernel's
  last accepted damping factor was α = 1 and which converged in ≤ 2 iterations (`cfl_easy_iters`) **or** with its last contraction estimate θ ≤ 0.1
  (`cfl_easy_theta`), **and whose merit did not rise** (μ_n ≤ μ_{n−1}), the factor is max(SER factor, 2) (`cfl_easy_growth`);
  rejection, halving and the per-cell factors are unchanged. Why: at CFL ~10⁻² the merit falls by ~CFL per step while every
  step is one full Newton iteration, so SER (factor ≈ 1.005) needs ~10³ steps per decade of CFL (Stage 3: μ 0.0399 → 0.0387 in
  17 steps at CFL 0.0075); with the rule the CFL went 0.0072 → 3.3 in 19 steps and the march converged in 46. The θ rule: at
  Stage 4 steps of 4–5 iterations at θ ≤ 0.02 left the CFL at 0.23 after 9 steps. The merit rule: on M0×2 at Stage 4 an easy
  step (θ 0.06) doubled the CFL 127 → 254 while μ rose 0.032 → 0.0375 (SER alone would have cut it to ≈ 108), and the march
  then rejected twice at 254.

### 12.4 Inner solves, failure, and the end of the march

- **Accept** a pseudo-step when the kernel converges (to `rtol_τ`, ≤ `max_iter_ptc` iterations: 40 on the path, §11.8) and
  every unknown is finite; cache it (§13); compute μ_n; update the CFL (§12.3).
- **Reject** on kernel failure (damping stalled, guard stalled, max_iter, linear-solve failure): restore u°, save the failing
  state and the last accepted one (`failed/`); first retry at the same CFL with the per-cell factors of §12.2 (at most
  `max_halvings` such retries per step, only while some factor is below 1), then halve the CFL and retry (≤ 6 halvings, 2 for
  the jump to second order, §7.4). After the halvings, switch to the stage's fallback path if it has one (the θ_lim ladder after a
  failed jump, §7.4, §7.6; Stage 4: the θ_h ladder, §7.3, §7.6) and otherwise stop the run with the failed states saved and the
  decoded worst rows printed. Stage 3 has no fallback on the path: v1.0's θ_r homotopy starts at θ_r = 0 on the mixing
  solution, which the seeds alone may not ignite, so it is a diagnostic (§9.10, §7.6), not a path to the burning branch.
- **End of the march**: when CFL ≥ 10⁶ or μ_n ≤ 10⁻⁶, switch the pseudo-time term off and solve the steady problem with the
  kernel to rtol = 10⁻⁸ (`alpha_init = 1`, ≤ 40 iterations). If that solve fails, return to the march with CFL/10, cap the
  CFL at 10⁵ until μ has fallen a further decade, then try again (the loop is bounded by the stagnation rule below).
- **Stagnation**: if μ_n has not fallen by 10× over the last N accepted pseudo-steps (a sliding window: stagnation when
  μ_n > μ_{n−N}/10, checked after every accepted step once n > N; N = `stagnation_steps`, 50 by default, 20 where §7.6 says),
  cache, decode the worst rows (§9.9), check the branch gates (a flame
  oscillating between two states shows up as a non-decreasing μ with alternating attachment), and then **solve the steady
  problem from the last accepted state** (device 5, `steady_after_stagnation`; X1); if that solve fails, the case fails, its state
  is saved (`failed/steady_after_stagnation.bin`) and it is diagnosed; a case still falling slowly may be resumed from its last
  cached step with a longer window (§13.5). Why: a march held by the fixed k-growth cap (§12.2) is nearly stationary in pseudo-time at the capped Δτ, every
  pseudo-step converging in one iteration, and never reaches the thresholds above (Stage 2 M0/default: a plateau at μ ≈
  8.8×10⁻³ for 30 steps at CFL ≈ 50; the steady solve from it converged in 5 iterations, error estimate 3.4×10⁻¹²). If a march
  stagnates **far from the solution** and device 5 fails, adjust the existing devices first (the cap's relaxation first), then
  consider anything new, one device at a time, recording the run that needed it (Researcher B's condition, Stage-2 and Stage-3
  gates, §29.4).
- **What the theory requires** (S9, to confirm on opening): the steady state must be stable in pseudo-time, and the
  pseudo-time Jacobian must stay non-singular along the path. The cold branch of §7.2 may be stable; that is why the march
  starts on the burning branch.
- **Never skip the march** (§29.3 R14). Every solve starts with a pseudo-time march at the CFL₀ of §7.3, also from a cached,
  prolonged or converged state (of another mesh or switch value); the steady solve without the pseudo-time term only ends a
  march. COMSOL's fully coupled Newton finish of the stalled simplified state diverged within 7 steps (error estimate 0.2 →
  2×10⁴², then negative pressure; `comsol_reference/README.md`). Our kernel is damped and error-oriented, which COMSOL's
  finish was not, but the evidence is that this system leaves the basin of Newton's method without pseudo-time even near
  convergence.
- **The lip watch** (§29.3 R13). Log at every accepted pseudo-step, besides the line of §15.3: u_min,lip and ω_max,lip
  (§15.4), the smallest local Δτ and its decoded cell, and the worst relative residual inside the lip window with its
  decoded row, and the shear forces of the two parts of each split half-wall face at the lip edges (§6.3). (The model of record
  logged the decoded worst row of every step and gated "drift": whether the last worst rows of each march lie behind the outer
  lip corner; the other lip-watch fields were not built.) If the march stagnates with the worst rows in the lip window **after
  the path's devices and device 5** (§12.2–12.4), respond in this order, caching and reporting each step: (1) rerun the
  identities (a)–(d) of §9.8 on T12x16 and the corner-rule unit tests (a corner bug looks like a stall); (2) nonlinear
  elimination of (ℓ_k, ℓ_ω) in the lip-window cells through `trial_hook!` (a 2 × 2 local Newton per cell with the neighbours
  frozen, §9.10; it changes the path, not the solution); (3) a CFL cap in the lip window: Δτ_c of the lip-window cells
  computed with min(CFL_n, CFL_lip), CFL_lip = 10³ (`cfl_lip`), lifted once μ_n has fallen a further decade (a path device; the
  per-cell factors of §12.2 already cut Δτ wherever the correction exceeds the guards, the lip included, so this step was never
  needed, X13); (4) if it still stagnates, stop with the states saved and the decoded rows printed, for Researcher B. Never
  change a physical parameter, the geometry (no chamfer) or a smoothing parameter to get past the corner. Where the build met
  the lip: the drift of two switch continuations behind the outer lip corner (F2-10, §7.4 step 4), the M0×2 stalls of
  §12.2 (the outer shear layer above the lip) and a plateau at μ ≈ 0.013 near CFL 2,500 on M0×2 at Stage 4 (ln k decaying toward
  a near-laminar balance in a thin column just outside the lip's outer edge, at ≤ 2 units of ln k per iteration, not held by
  the k-growth cap), which cleared on its own (the CFL then went 8,600 → 2×10⁵ in seven steps).

### 12.5 Cost estimates

| Stage | Unknowns | Pseudo-steps (estimate) | Newton iterations per step | Cost per iteration (estimate) | Stage solve |
|---|---|---|---|---|---|
| 1 | 10²–10³ | 20–60 | 2–4 | milliseconds | seconds |
| 2 | 1.3×10⁵ (M0) – 5.1×10⁵ (M0×2) | 50–200 | 2–4 | Jacobian 0.5–2 s; UMFPACK 3–20 s (M0); Pardiso 5–30 s (M0×2) | 20 min – 3 h per mesh |
| 3 | as 2 | 30–100 | 2–4 | as 2 | 10 min – 1 h |
| 4 | 1.4×10⁵ (M0) – 5.6×10⁵ (M0×2) | 100–300 | 2–5 | as 2 | 1–4 h per mesh |
| 5 | Tuesday: as 4; after it to 1.8×10⁶ | 30–100 from prolonged states | 2–4 | Pardiso 10–60 s | hours per level |

All on [workstation] (§16.3). The reference took 688 s on 12 cores for its full solve (§28), and the re-solves on [workstation] 726 s
(`original`, 16 cores) and 2,608 s (`refine2`, machine shared). Measure the Stage-2 costs on M0 and M0×2 and re-estimate
before committing machine time to Stages 4–5 (the schedule is in §14.1).

**As measured** (the build's productive time per state of record on the path above, from the previous stage's converged state;
`TIMELOG.md` has the chains and the exploratory time): Stage 2 M0 5,307 s (`:upwind1` 46 pseudo-steps, 4,114 s at 12 threads;
the jump 1,193 s), M0×2 5,752 s (prolonged); Stage 3 M0 2,324 s (6 threads), M0×2 12,930 s (6–12 threads); Stage 4 M0
2,972 s (6 threads; B5 by θ_h 9,146 s), M0×2 31,622 s (6–20 threads, four runs: 10–15 kernel iterations per step at ≈ 100 s each
early on, the 100 K T guard limiting the flame's growth per iteration). An M0×2 Newton iteration costs ≈ 90 s (Jacobian 15 s,
UMFPACK 73 s). From scratch, M0×2 of Stage 4 is ≈ 15.4 h of machine time on this path.

---

## 13. Solution caching

### 13.1 Why caching is non-negotiable

**Rule: never compute a solution and discard it.** Save every converged state to disk before doing anything else with it.
Warm starts, restarts after a crash, plots for review, and provenance all depend on it. In our CO₂R work a script that
computed eleven Stefan–Maxwell solutions without saving them wasted 30 minutes, and a cache deleted for a minor parameter
change cost 20–30 minutes to rebuild that a warm start would have done in 1–2 iterations (ours). **Never delete a cache
directory unless Researcher B asks**; a cache from slightly different parameters is still a good warm start.

### 13.2 Directory layout

```
output_stage1/<mesh>/<run>/ptc/          n00000.bin …        every accepted pseudo-step
                         init.bin                            the initial state of the march (§7.4 step 1)
                         steady.bin                          the converged steady state (rtol 1e-8; after the final polish)
                         steady_yequiv.bin                   (Stages 3–5) the state before the final polish (§11.3)
                         steady_prepolish.bin                the state before the §11.7 polish, if one was needed
                         theta_lim_0.25.bin …                the θ_lim rungs, if the ladder ran (θ_h rungs likewise)
                         failed/                             fail_n00037.bin, last_accepted_n00036.bin, steady_fail_1.bin,
                                                             steady_after_stagnation.bin, polish_guide_weights.bin
                         MANIFEST.toml, run.log, summary.csv
output_stage2/<mesh>/<run>/…              (same layout)
output_stage3/<mesh>/<run>/…
output_stage4/<mesh>/<run>/…    ramp/  p+2.300000e-01.bin …  parameter continuations; homotopy/ th0.4000.bin …
output_stage5/<mesh>/<run>/…
```

`<mesh>` is M0, M0x2, … (with the mesh hash in the manifest); `<run>` encodes the switches that differ from the defaults
(e.g. `wall-int_cflx-va`), so two physics options never share a directory. A remote run's console log and launch script carry
the name `s<stage>_<mesh>_<run>_<YYYYMMDD-HHMM>`. The tree lives on [workstation] (`~/syngas/out/`, §16.3); the laptop's copy of
each run directory holds what comes back (manifest, full log, summary, gate table, CSV exports, figures), and the manifest
records where the `.bin` caches are (`cache_host`).

### 13.3 Binary format

Raw binary, no serialisation library (CO₂R §10.3, extended): an Int64 count N, a small header, the Float64 vector.

```julia
function save_state!(dir, name::String, u::Vector{Float64}; stage, mesh_id::UInt64, ptc_step = -1, cfl = NaN, mu = NaN)
    mkpath(dir)
    fn = joinpath(dir, name); tmp = fn * ".tmp"
    open(tmp, "w") do f
        write(f, Int64(length(u))); write(f, Int64(stage)); write(f, mesh_id)
        write(f, Int64(ptc_step)); write(f, Float64(cfl)); write(f, Float64(mu)); write(f, u)
    end
    mv(tmp, fn; force = true)                       # atomic: a crash never leaves a half-written file
end
```

From Python: `n = np.fromfile(fn, '<i8', 1)[0]`; the vector starts at byte 48. A Stage-4 state of M0×2 is about 4.5 MB
(5.6×10⁵ unknowns × 8 bytes); 200 pseudo-steps are 0.9 GB per run, and they stay on [workstation] (§16.3).

### 13.4 Cache on every step

Inside the pseudo-time march, the final steady solve, the ramps and the homotopies, save immediately after acceptance and
the residual assertion, before printing or plotting. Save failures (§12.4).

### 13.5 Manifest and stale-cache detection

```toml
stage        = 4
created      = "2026-11-02T14:02:00"
git_commit   = "…"
params_sha256 = "…"          # hash of data/parameters.csv and data/tables/*
mesh         = "M0x2"; mesh_sha256 = "…"
cache_host   = "[workstation]:<workspace>/syngas/out/output_stage4/M0x2/default"     # where the .bin caches stay (§16.3)
switches     = { COFLOW_O2 = "reference", COFLOW_SEEDS = "on", MU_MODEL = "constant", LAMBDA_MODEL = "constant",
                 WALL_TREATMENT = "wallfunction", F_BETA = "on", F_BETA_STAR = "on", CHI_W_TENSOR = "S", TAU_T = "beta_star",
                 TKE_IN_STRESS = "on", SCT_MODEL = "kays_crawford", PRT_MODEL = "kays_crawford", ENTHALPY_DIFFUSION = "on",
                 VISC_DISS = "on", RATE_REG = "off", CONVECTION = "vanalbada", REACTIONS = "on", ENERGY = "solve",
                 RADIATION = "off", CHEMISTRY = "complete", PROPS_CP = "nasa", WF_FORM = "blended",
                 SHEAR_FACE_MEAN = "arithmetic", OUTLET_SCALAR = "split", SPECIES_VAR = "log", TRACE_UPDATE = "log1p",
                 SPECIES_NORM = "yequiv", LOCAL_DTAU = "factors", DTAU_SOURCE = "kgrowth_relax", MERIT_SCALE = "massflux",
                 CFL_GROWTH = "easy" }
solver       = { linear = "umfpack", umfpack_strategy = "unsymmetric", julia_threads = 20, blas_threads = 20 }
numerics     = { SMOOTHMIN_N = 32, UPWIND_EPS = 1e-3, LIMITER_EPS = 1e-3, FBETA_EPS = 1e-6, GAMMA_PEN = 1e4,
                 OMEGA_WALL_FACTOR = 10.0, max_iter_ptc = 40 }
layout_N     = 562720
```

Every driver recomputes the hashes at start-up and refuses a cache whose manifest does not match, saying why. A bit-for-bit
regression (G3.1, G4.1) compares two runs only if their `solver` entries are identical (§14.5). Every run also
writes its parameters and switches as plain text next to its results, and the post-processing refuses a mismatch (our CO₂R
models did this with `kinetics.txt`).

**The reuse check** (`reuse_steady = true` in the run file; F4-9). A case's cached `steady.bin` is reused instead of re-solved
when its manifest's switches and numerics equal the case's, its parameter **values** equal the current ones (provenance text,
status or source, does not force a re-solve), and `git diff --quiet <its commit> HEAD -- src data Project.toml Manifest.toml`
is empty **except** `src/post2d.jl` (post-processing), `src/ptc.jl` (the march: a path, which cannot change a converged state)
and `data/validation/` (read by no Julia code). Every reused state is re-checked in the run that reuses it (relative residual
per row group against REL_RES_TOL and the balances: G2.4, G3.2, G4.2), and re-polished if it was converged with the
Y-equivalent weights. The `src/ptc.jl` exemption was added at Stage 4, when F3-5 and F2-6 were adjusted for M0×2 after the M0
states had converged (re-solving the 18 M0 cases and B5 for bit-identical states would have cost ≈ 7 h). The path's hooks that
live in `src/residual_2d.jl` (§16) are not exempt: a change there forces a re-solve, which is conservative. A gate-assembly run
(`reuse_only = true`) reuses every state and records a case that cannot be reused as not converged, from its own run's record;
it never re-solves.

**Resume** (`start = "resume:<file>@<CFL>"`). A march may resume from one of its own cached accepted pseudo-steps (same mesh and
layout, checked from the header), at the CFL that step was accepted at (or the one given after `@`); the per-cell factors restart
at 1. The M0×2 march of Stage 4 was resumed twice this way.

### 13.6 Warm starts across stages and meshes

- Stage 2 uses the Stage-1 profile as its inlet (not as a warm start of its unknowns).
- Stage 3 starts from the converged second-order Stage-2 state with the Burke–Schumann composition, at first order (§7.3).
- Stage 4 starts from the converged first-order Stage-3 state with the adiabatic-enthalpy temperature, at first order (§7.3).
- A finer mesh starts from the coarser converged state prolonged conservatively at Stage 2; at Stages 3 and 4 M0×2 starts from
  its own converged state of the previous stage (§7.3 row 5).
- Resume a march from the last cached pseudo-step (state, CFL, μ; §13.5).

Warm starts serve initial states; they never replace the march or the final solve. **Never seed a solve from a cache of a
different case or branch** (what counts as the same case: §7.6) (the CO₂R Stage-5 lesson: independent cache-seeded solves landed on a wrong root that passed every
residual and conservation check).

---

## 14. Implementation stages

> **Workflow rule: every stage ends at a hard STOP gate.** After completing a stage:
> 1. **Cache** every converged state (§13).
> 2. **Make every required plot** for the stage (§15.7), from the caches, and **regenerate the stage's review page** (one
>    HTML page per stage showing the model against every target and data set the stage can address, §15.7).
> 3. **Print a summary:** states computed, pseudo-steps and Newton iterations, worst relative residual per row group, worst
>    balance error, mesh-study result, every gate with its value and pass/fail.
> 4. **Update `build_history/BUILD_NARRATIVE.md`** (what the stage took, what failed, the fix) and §30 of this guide. The build
>    edits §30 only: a discrepancy found in the rest of the guide is recorded in `build_history/BUILD_DIALOGUE.md` as a finding
>    (section, what is silent or contradictory, the choice taken) and enters the guide only through a revision after Researcher B's
>    review, as v1.1 did (Stage-0 gate, §29.4; F0-2).
> 5. **Stop and wait for Researcher B's review.** Do not start the next stage until he confirms the plots and the gates.
>
> Bugs compound across stages and are far harder to find two stages later. In our CO₂R and Li-ion builds this rule caught
> most errors at the stage that introduced them.

**Add physics behind switches (N20).** Every option that departs from the reference, and every piece of physics added by a
stage, is a switch whose default reproduces the previous model. With the new physics off, the run reproduces the cached
states of the previous stage **bit for bit** before the new physics is trusted. A new coupling enters through a blend θ with
θ = 0 exactly the old model (θ_r for reactions). The heat-release homotopy θ_h is a fallback path, not a regression: at
θ_h = 0 the model has T solved with sensible enthalpies only, which is close to but not bit-identical with Stage 3 (T₀ =
292 K ≠ 298.15 K); the bit-identical regression for the energy equation is `ENERGY = :frozen` (G4.1).

**Switch registry** (defaults first; every switch is read from the run configuration and written to the manifest, §13.5).
Every default of a physics switch is the reference's choice (decision 1); the formulation and path switches below the table
default to the specified path. `REACTIONS` and `ENERGY` have no default: every run file from Stage 2 on
states both, and the driver refuses one that does not (a Stage-2 run states `:off` and `:frozen`, a Stage-3 run `:on` and
`:frozen`, a Stage-4 or Stage-5 run `:on` and `:solve`). The bit-identical regressions of N20 use the explicit `:off` and
`:frozen` values, not defaults.

| Switch | Values (default first) | Stage | Meaning |
|---|---|---|---|
| `REACTIONS` | `:off` (Stage 2), `:on` (Stage 3+); required, no default | 2–3 | the EDM source; `:off` is the reacting code path with the rate multiplied by zero (A × 0, as the reference's cold run), not a separate path (§29.3 R15) |
| `ENERGY` | `:frozen` (T ≡ T₀, Stages 2–3), `:solve` (Stage 4+); required, no default | 2–4 | the energy equation |
| `CONVECTION` | `:vanalbada`, `:upwind1` | 2+ | reconstruction (§9.3) |
| `WALL_TREATMENT` | `:wallfunction` (the model, §29.3 R2), `:integrate` (after Tuesday; M1+ only) | 1+ | §6.3 |
| `WF_FORM` | `:blended` (y⁺-insensitive; set after the third cold read, confirmed by Researcher B, O-27), `:log` (the reviewed log-layer form; sensitivity) | 1+ | §6.3 |
| `F_BETA`, `F_BETA_STAR` | `:on`, `:off` | 1+ | §4.3, O-1 |
| `CHI_W_TENSOR` | `:S`, `:Shat` | 2+ | §4.3, O-5 |
| `TURB_MODEL` | `:wilcox1998`, `:wilcox2006` | 1+ | §4.3, O-1 (2026-11-29: Wilcox's 2006 k-ω, S20 Eqs. (4)–(13); rows `kw06_*`) |
| `TAU_T` | `:beta_star`, `:beta0_star` | 3+ | §4.5, O-7 |
| `TKE_IN_STRESS` | `:on`, `:off` | 2+ | §4.2, O-13 |
| `SCT_MODEL`, `PRT_MODEL` | `:kays_crawford`, `:constant` | 2+ / 4+ | §4.4, §4.6, O-6 |
| `ENTHALPY_DIFFUSION` | `:on`, `:off` | 4+ | §4.6, O-9 |
| `VISC_DISS` | `:on`, `:off` | 4+ | §4.6, O-10 |
| `RATE_REG` | `:off`, `:damp` | 3+ | §4.5, O-8 |
| `COFLOW_O2` | `:reference` (0.21 by mass), `:air` (0.233 = 0.232918 rounded: O₂/N₂ = 21/79 by mole without argon, with the NASA molar masses, row `Y_O2_air`, derived; built in Stage 2, where it is an ablation; the Stage-5 validation variant) | 2+ | register R1 |
| `COFLOW_SEEDS` | `:on` (10⁻⁵), `:off` | 2+ | register R2 |
| `MU_MODEL` | `:constant` (10⁻⁵ Pa s), `:fuel_value` (ν_TNF ρ_F = 1.757×10⁻⁵ Pa s from rows `TNF_nu` and the fuel's composition; derived row `mu_fuel_TNF`; built in Stage 1 for G1.7, used again in Stage 5); `:mixture` deferred, not built (O-18 closed) | 1+ | register R3 |
| `LAMBDA_MODEL` | `:constant` (0.1 W m⁻¹ K⁻¹) only; `:mixture` deferred, not built (O-18 closed) | 4+ | register R4 |
| `RADIATION` | `:off` only; `:optically_thin` deferred, not built (O-18 closed) | 5 | register R6 |
| `CHEMISTRY` | `:complete` only; alternatives deferred, not built (O-18 closed) | 5 | register R7 |
| `PROPS_CP` | `:nasa`, `:comsol_ratio` (diagnostic, §5.2) | 0, 4 | agreement budget |
| `SHEAR_FACE_MEAN` | `:arithmetic` (the model), `:harmonic` (sensitivity: the momentum face viscosity in 1D and the corner viscosity at every 2D corner) | 1+ | §9.3, §14.3; F1-4, O-30 |
| `OUTLET_SCALAR` | `:split` (the smooth flux split, v1.1), `:blend` (v1.0's smooth-upwind blend) | 2+ | §6.6; F2-5 |
| numerics | `SMOOTHMIN_N` 32, `UPWIND_EPS` 10⁻³, `LIMITER_EPS` 10⁻³, `FBETA_EPS` 10⁻⁶, `GAMMA_PEN` 10⁴ (wall functions; 10³ in v1.0), `OMEGA_WALL_FACTOR` 10 (`:integrate` only) | 1+ | smoothing and wall parameters with gates |

**Formulation and path switches** (v1.1, §29.4). They select the unknown variable of the species and the devices of the
pseudo-time path. None changes the continuum model; only `SPECIES_VAR` changes a discrete state (the Stage-2 second-order state
reconstructs Y, §9.3). The first value is the specified path; the second is v1.0's form, kept for the record and for regression.
**Every run file states them** (as the build's run files do), so a run does not depend on the code's built-in default.

| Switch | Values (path first) | Stage | Meaning |
|---|---|---|---|
| `SPECIES_VAR` | `:y` in Stage 2, `:log` from Stage 3 on (picked by stage); `:log` in Stage 2 is v1.0's form | 2+ | the species unknowns (§3.6; F2-8); `:y` with `REACTIONS = :on` or `ENERGY = :solve` is refused |
| `TRACE_UPDATE` | `:log1p` (Stages 3–5), `:log` (v1.0: u + αΔu for every component) | 3+ (ℓ form only) | the trace update map and its companion rescaling (§9.10; F2-4) |
| `SPECIES_NORM` | `:yequiv` (Stages 3–5), `:guide` | 3+ (ℓ form only) | the kernel's species weights (§11.3; F3-1), with the polish in the guide's weights at every converged state |
| `LOCAL_DTAU` | `:factors`, `:guide` (rejection halves the CFL only) | 2+ | per-cell Δτ factors on a rejection, from u° and the rejected iterate (§12.2; F2-6, F4-8) |
| `DTAU_SOURCE` | `:kgrowth` (Stage 2), `:kgrowth_relax` (Stages 3–5), `:guide` (no cap) | 2+ | the k-growth cap on Δτ, fixed or relaxed with the merit (§12.2; F2-6b, F3-4) |
| `MERIT_SCALE` | `:massflux` (Stages 3–5), `:row` (§12.3's merit) | 3+ | the species rows of the SER merit on the mass-flux scale (§12.3; F3-3) |
| `CFL_GROWTH` | `:easy` (Stages 3–5), `:ser` | 3+ | CFL growth on easy steps when the merit did not rise (§12.3; F3-5, F4-7) |
| `DTAU_INFLOW` | `:off` (every run of record), `:on` | 2+ | the convective part of Δτ_c's denominator max(Σ outflow, Σ inflow) instead of Σ outflow (§12.2; O-35, 2026-11-20): Δτ_c unchanged where in = out; at rest, behind an inlet, the inflow's time scale |
| `INLET_RAMP` | `:off` (every run of record), `:on` | 2+ | the inlet velocities ramped over the first ⌈max u_in/(Δu_max/2)⌉ pseudo-steps (13 on M0) of a march from rest; no steady solve before the ramp ends (§12.2; O-35, 2026-11-20) |
| `PTC_STEP` | `:converged` (every run of record), `:linear_clip`, `:segregated` | 2+ | the pseudo-step: the guide's (implicit Euler solved by the kernel under the uniform guard, rejected if it does not converge), or one linearised step from the step's start state, accepted whenever its linear system is solved (residual ≤ 1e-6) and the residual can be evaluated: the velocities and the pressure scaled by one factor (Δu_max), each cell's scalars by the cell's own factor (the limits of §9.10), a trace under F2-4's map clipped on its own; no CFL growth while anything is clipped. The steady solve that ends the march is the kernel's in both. A path device tried for O-35 on 2026-11-21 (six runs, none reached a state; O-35). `:segregated` (2026-11-21 to 23, O-35): block sweeps over four groups in turn (flow u, v, p; species; temperature; turbulence), each with its diagonal block of the coupled Jacobian and the others frozen, damping 0.5, iterations 1/2/1/2; the scalar rows in non-conservative form (row − φ × the cell's continuity row), the energy row in temperature form, no positive source feedback on a block's diagonal, √k/ω ≤ W/10 after the turbulence group, the CFL × 1.3 per sweep while the merit falls and × 0.7 after a rise, at most 50; below a merit threshold the march continues as `:converged`, whose steady solve ends it, so a converged state is a state of the model whatever the sweeps did. A starter only: the first route from rest to the record's state (O-35). Since 2026-11-23 the hand-over is inside the march: at a merit of at most `seg_handover` the coupled march starts at CFL `seg_handover_cfl` with the case's own switches (during the sweeps Δτ is as with `DTAU_SOURCE = :kgrowth` and `DTAU_INFLOW = :on`, whatever the two switches say), and a coupled march with `seg_return_rejects` rejections since the hand-over returns to the sweeps for `seg_return_sweeps` (at most `seg_returns` times). The sweeps' settings are not parameter rows: a run file's `[ptc]` table and a case's `ptc` table set them (`seg_settings!` in `src/ptc.jl` lists them and their defaults; the run file is kept in the manifest). Four of them correct faults of the sweeps found on 2026-11-24 from the reference's initial composition (O-35) and are off by default only so that the runs of 21 to 24 November reproduce; a new from-rest run should set all four: `seg_diag = "transport"` (the least diagonal of a scalar row is its pseudo-time part plus its transport part, not the pseudo-time part alone), `seg_chord = "scaled"` (a group's second iteration, which reuses the first's factors, takes its correction to the current state's logarithms), `seg_scale = "columns"` (the scalar blocks are solved with their columns in φ instead of ln φ), `seg_bounds = "dtau"` (a cell whose species the block's solution takes outside [0, 1] gets a pseudo-time step ten times smaller in the block, which is solved again, up to three times) |

Stage 2 ran with species in Y, the outlet split, `LOCAL_DTAU = :factors`, `DTAU_SOURCE = :kgrowth`, `max_iter_ptc` 40 and
CFL₀ 100 (devices 1–4) and device 5; its species are not in ℓ, so `TRACE_UPDATE`, `SPECIES_NORM`, `MERIT_SCALE` do not apply,
and it did not use `CFL_GROWTH` (that device came at Stage 3; it is harmless in Stage 2). Stages 3–5 ran with all of them.

**Run configuration.** Every driver reads one TOML file (`runs/<stage>_<name>.toml`) and nothing else besides `data/`; the
manifest (§13.5) copies it. Unlisted switches take the defaults of the registry (except `REACTIONS` and `ENERGY`, which every
run file states); numerical settings not listed take their
rows of `data/parameters.csv`; a run file may override a numerics row by its id.

One run file per stage and study (`mesh = "all"`), as the first build used: the switches common to every case, the path's
switches (§14 registry), the numerics overrides of §7.6 (`max_iter_ptc = 40.0`), and a list of cases, each with its mesh
(M0, M0x2; M0x4 for Stage 1 only; M1 … M3 after Tuesday, §9.1), its start, its own switches and numerics overrides, and `cfl0`
where it differs from the row. (v1.0's single-case example, a second-order march from the second-order Stage-3 state at
CFL₀ 0.1, is the path that failed at Stage 4; it is removed.) The Stage-4 file, abbreviated:

```toml
stage = 4
mesh  = "all"
name  = "default"
[switches]
REACTIONS = "on"
ENERGY = "solve"
WALL_TREATMENT = "wallfunction"
WF_FORM = "blended"
SPECIES_VAR = "log"
OUTLET_SCALAR = "split"
LOCAL_DTAU = "factors"
DTAU_SOURCE = "kgrowth_relax"
TRACE_UPDATE = "log1p"
SPECIES_NORM = "yequiv"
MERIT_SCALE = "massflux"
CFL_GROWTH = "easy"
[numerics]
max_iter_ptc = 40.0
[stage4]
coarse = "M0"
fine = "M0x2"
reuse_steady = true                 # §13.5
steady_after_stagnation = true      # device 5, §12.4
cases = [
  { name = "upwind1", mesh = "M0", start = "stage3:M0/upwind1", switches = { CONVECTION = "upwind1" } },     # CFL₀ 0.1
  { name = "default", mesh = "M0", start = "case:M0/upwind1", export_fields = true, numerics = { max_halvings = 2.0 } },
  { name = "upwind1", mesh = "M0x2", start = "stage3:M0x2/upwind1", switches = { CONVECTION = "upwind1" } },
  { name = "default", mesh = "M0x2", start = "case:M0x2/upwind1", export_fields = true, numerics = { max_halvings = 2.0 } },
  { name = "thetah", mesh = "M0", start = "stage3T0:M0/default", theta_h_ladder = [0.0, 0.1, 0.275, 0.45, 0.625, 0.8, 0.8875, 0.975, 1.0] },
  { name = "air", mesh = "M0", start = "air", switches = { CONVECTION = "upwind1" } },                      # B6
]
```

The start forms: `stage2:<mesh>/<case>` (Stage 3: that Stage-2 state with the Burke–Schumann composition; its case sets
`cfl0 = 0.01`, §7.3), `stage3:` (Stage 4:
that Stage-3 state with the adiabatic-mixing T, CFL₀ `cfl0_stage4`), `stage3T0:` (the θ_h ladder's start: that Stage-3 state at
T₀), `case:<mesh>/<case>` (another converged case of the same run: CFL₀ `cfl0_continuation`), `prolong:<mesh>/<case>` (§7.3
row 5), `resume:<file>[@CFL]` (§13.5), `air` (B6) and, at Stages 1–2, the §7.3 construction (no start key).

### 14.1 Stage progression and schedule

| Stage | Adds | Unknowns (estimate) | Continuation | Linear algebra | Machine | Practices (§10) |
|---|---|---|---|---|---|---|
| 0 | data, properties, mesh, state relations, expected magnitudes | — | — | — | [workstation] | N19, N21 |
| 1 | 1D pipe flow, k-ω, wall functions | 10²–10³ | PTC | dense AD, UMFPACK | [workstation] | N6–N9, N12, N16, N17 |
| 2 | 2D cold jet: flow, k-ω, mixing | 1.3×10⁵ (M0) – 5.1×10⁵ (M0×2) | PTC; upwind1 → van Albada | colored AD; UMFPACK (M0); Pardiso benchmark (M0×2) | [workstation] | + N1, N2, N3, N5, N17, N21, N22 |
| 3 | EDM reactions at frozen T | as 2 | from the Burke–Schumann composition; PTC at first order from CFL₀ 0.01, then the jump to second order (§7.3) | as 2 | [workstation] | + N10 (available), N14, N15 (θ_r fallback), N20 |
| 4 | energy, heat release | 1.4×10⁵ (M0) – 5.6×10⁵ (M0×2) | from the adiabatic-enthalpy state of the first-order Stage-3 state; PTC at first order from CFL₀ 0.1, then the jump; θ_h fallback (§7.3) | as 2 | [workstation] | + N13 (diagnostic), N20 |
| 5 | verification, validation, switches (mesh convergence to 0.25 % after Tuesday) | as 4 (Tuesday) | prolongation; parameter ramps | UMFPACK to M0×2; Pardiso beyond, if installed | [workstation] | N11, N12, N17, N23 |

**Schedule (DOMAIN_BRIEF §10; §29.3).** Guide review on 31 October 2026 (afternoon). Build 1–2 November with Researcher B at
every gate, every Julia run on [workstation] (§16.3); comparisons due Tuesday morning, 3 November. The Tuesday mesh family is M0
and M0×2 (§9.1) and the mesh result is the two-level Richardson estimate (§15.4). If time runs short, Stage 5 is cut to:
verification on the simplified geometry with the Stage-4 results on M0 and M0×2, validation at the reference coflow and real
air, flagged as shortened in §30.

### 14.2 Stage 0: data, properties, mesh and expected magnitudes

**Goal.** Every number the model needs read from files with provenance; every property function, the mesh and the state
relations tested; every expected magnitude of DOMAIN_BRIEF §8 recomputed in Julia.

**Tasks.**

1. Project skeleton (§16): `Project.toml`, `src/SyngasJet.jl`, `test/runtests.jl`, `scripts/run_stage0.jl`; the remote
   scripts of §16.3 (`scripts/remote/`), tried end to end on [workstation] with the first tests (every Julia run of every stage is
   there, §29.3 R10).
2. `params.jl`: read `data/parameters.csv` into a typed, immutable struct (every row by id); print the status counts
   (verified / reference setting / derived / NOT yet opened / guide choice / decision) at every start-up; switches from a TOML
   run file, with the stage-dependent defaults of the registry (`resolve_switches(stage, …)`: e.g. `SPECIES_VAR`). The tables
   `data/tables/species_elements.csv` and `reactions.csv` and the rows `T_ref_formation` and `Y_O2_air` are inputs of Stage 0
   (F0-3).
3. `thermo.jl`: NASA 9-coefficient evaluation (§5.2, §5.6); species and mixture c_p, h; T(h, Y) inversion; molar masses and
   atomic weights (§5.5).
4. `transport.jl`: Fuller D_ik (§5.3), mixture-averaged D_i^m (§4.4), Kays–Crawford Pr_T and Sc_T (§4.4, §4.6), constant
   μ and λ, μ_T.
5. `mixture.jl`: mole/mass conversions; the inlet compositions; Bilger β and Z (§4.6); the Burke–Schumann state Y^BS(Z),
   h^BS(Z), T^BS(Z); the adiabatic flame temperature at Z_st.
6. `mesh.jl`: the graded lines, blocks and blocked cells (§9.1), every mesh read from `data/tables/meshes.csv` (M0, M0x2,
   M0x4, M1, T12x16); geometric quantities; `layout.jl` with the index functions and `decode` (§3.4).
7. `data_flameA.jl`: readers for `data/flameA/*.csv` (z_exp → model z, signed r, Favre/Reynolds labels).
8. `run_stage0.jl`: recompute every row of `data/derived_quantities.csv` in Julia and compare; write
   `docs/stage0/derived_check.csv`, `docs/stage0/mesh_table.csv`, the plots of §15.7 for Stage 0.

**Checks (gate).**

| Gate | Check | Pass |
|---|---|---|
| G0.1 | every derived quantity of `data/derived_quantities.csv` (printed with 17 significant digits) recomputed in Julia (the Burke–Schumann maximum on the grid Z_k = k/2000, k = 1…1999) | ≤ 10⁻⁹ relative, or ≤ 10⁻¹⁰ absolute in the row's unit for rows whose value is below 10⁻⁶ (the checks that are zero by construction) |
| G0.2 | NASA (with R_NASA = 8.314510 J mol⁻¹ K⁻¹, §5.2): AD of h equals c_p; H°(298.15) of each record equals its Δ_fH°; the jumps of C_p, H, S at 1000 K | AD ≤ 10⁻¹⁰ relative; Δ_fH° ≤ 10⁻⁸ relative for CO, CO₂, H₂O and ≤ 10⁻³ J mol⁻¹ absolute for O₂, H₂, N₂ (zero by definition); report the jumps |
| G0.3 | the reference's Tables 1–2 against NASA (§5.2) | `data/tables/comsol_cp_table2.csv` read back exactly; the NASA-versus-table differences reported, not gated; T_ad(Z_st) with `PROPS_CP = :nasa` (2242.0 K, to 10⁻⁹ relative as G0.1) and `:comsol_ratio` reported |
| G0.4 | Bilger Z: Z(fuel) = 1, Z(coflow) = 0, Z_st = 0.27476 (reference coflow), 0.29595 (real air); from the TNF Table 2 element fractions Z_st = 0.2929 (derived with our atomic weights) against the stated 0.295 | the model's four values to 10⁻¹² (against `data/derived_quantities.csv`); the TNF value reported with its difference from 0.295 (0.002; measured 0.29295), not gated, and nothing adjusted |
| G0.5 | Burke–Schumann: Y^BS(Z) element-conserving (element fractions linear in Z) and with O₂ = 0 at Z_st; T^BS(Z) maximum at Z_st | to 10⁻¹²; T_ad = 2242.0 K (reference), 2365.1 K (air) |
| G0.6 | mesh: Σ V = (W²H − ((R + t_w)² − R²) L_p)/2 per radian; every wall a whole face; walls, inlets, outlet and axis faces counted; no isolated fluid cell; M0 has 12,800 fluid cells, M0×2 51,200, M1 41,856; the wall-cell y_P⁺ of the §9.1 table (9.2, 4.6) recomputed | volumes ≤ 10⁻¹² relative with the volumes summed pairwise (a sequential sum of 2×10⁵ cells can reach ~10⁻¹¹; F0-6; measured 2×10⁻¹⁶); counts exact |
| G0.7 | expected magnitudes of DOMAIN_BRIEF §8: fuel M 20.21 g mol⁻¹, ρ 0.8436 kg m⁻³, Y 0.554/0.030/0.416, coflow ρ 1.2004 kg m⁻³, s = 0.554, Q_jet 1.2521×10⁻³ m³ s⁻¹, ṁ 1.0562×10⁻³ kg s⁻¹, Re 29,363 / 16,711, LHV × ṁ = 9.706 kW, coflow 0.1384 kg s⁻¹, Blasius f 0.0241 | each reproduced to the digits shown (derived) |
| G0.8 | the flame A data read back: Favre centerline 12 points; radial 17 (20 D), 23 (30 D), 19 (40 D), 14 (50 D), 11 (60 D); LDV 22 (0 D), 34 (10 D), 21 (20 D), 31 (30 D), 35 (40 D), 42 (50 D), 47 (60 D), 7 (axial); z_exp = z − L_p; the COMSOL copies in the folder root equal the originals (if the build has the folder root; otherwise report "not checked": `literature/README.md` records the comparison, and the operator checked them on 31 October 2026: numerically identical; F0-9) | row counts exact; values exact against the TNF originals: the values the Julia readers return, exported by the run, compared field by field on the laptop (Python, `plots/check_flameA_originals.py`) with the files in `literature/tnf_sandchn/archive_*/`, which are git-ignored and so not on [workstation] (F0-10; 5,650 values exact) |

**STOP gate.** Plots P2 (meshes M0, M0×2 with the lip zoomed), P16 (properties: c_p,i(T), D_i^m(T) in fuel and air, Pr_T and
Sc_T against Pe_t), P17 (Burke–Schumann Y_i(Z), T(Z) for both coflows), P18 (the flame A data overview); the
derived-quantities check; the provenance status count; the list of PDFs still missing; the review page `docs/stage0/review.html`
(F0-8).

### 14.3 Stage 1: fully developed turbulent pipe flow (1D, k-ω, near-wall)

**Goal.** The fuel-inlet profile u(r), k(r), ω(r) at U_b = 76 m s⁻¹, and the k-ω equations and the wall treatment verified
in isolation.

**Unknowns.** Per radial cell i = 1…N (axis to wall): u_i, ℓ_k,i, ℓ_ω,i; one global G = −dp/dz. Layout [u, ℓ_k, ℓ_ω]
per cell, then G. Density ρ_F = 0.84358 kg m⁻³ (fuel at T₀), uniform.

**Equations** (§4.2–4.3 with ∂/∂z = 0, v = 0; per radian and per unit length; integrated over cell i):

```
momentum:  F_u,i = q_{i+½} − q_{i−½} − G r_i Δr_i                       q_f = −μ_e,f r_f (u_R − u_L)/δ_f  (radial momentum flux, outward)
           μ_e,f = ½ (μ_e,L + μ_e,R)  (the 2D corner mean of §9.3 reduced to 1D; the model; `SHEAR_FACE_MEAN = :harmonic`, the
           distance-weighted harmonic mean, is the reported sensitivity, F1-4, O-30); wall face: with `:wallfunction` (default)
           q_wall = τ_w r_wall of §6.3; with `:integrate` μ (molecular), d_w, u_w = 0
           Γ_k,f, Γ_ω,f harmonic (as §9.3); every operator here is the radial part of the 2D code, called from the same functions
k:         F_k,i = Q^k_{i+½} − Q^k_{i−½} − r_i Δr_i (P_k − β* ρ k ω)     Q^k_f = −(μ + σ* μ_T)_f r_f (k_R − k_L)/δ_f
ω:         F_ω,i = Q^ω_{i+½} − Q^ω_{i−½} − r_i Δr_i (α ω P_k/k − β₀ ρ ω²)   (f_β ≡ 1: χ_ω = 0 in fully developed pipe flow)
G row:     F_G = Σ_i ρ_F u_i r_i Δr_i − ṁ_jet/(2π)
P_k,i  = μ_T,i · ½ [ (∂u/∂r)²_{i−½} + (∂u/∂r)²_{i+½} ]     (the 2D corner average of §9.3 reduced to 1D; (∂u/∂r) = 0 on the axis face;
         with `:wallfunction` the wall cell's shear production is P_wf of §6.3 instead)
χ_k,i  = (1/ω_i³) (∂k/∂r)_i (∂ω/∂r)_i   (the cell-gradient function of §9.3; zero gradient on the axis; at the wall face zero for k
         and (ω_wf − ω_P)/d_w for ω with `:wallfunction`, k = 0 and ω_w with `:integrate`)
boundaries: axis face r = 0 has zero area; wall face with `:wallfunction` (default): τ_w of §6.3 replaces the wall-face
           momentum flux, zero k flux and P_wf in the wall cell, the ω penalty toward ω_wf; with `:integrate`: u_w = 0,
           k_w = 0, ω_w = C_w 6ν/(β₀ d_w²) (§6.3)
PTC terms (§12): r_i Δr_i ρ (u − u°)/Δτ_i, likewise ρk, ρω; none on the G row
```

**Tasks.**

1. Residual, dense AD Jacobian, the kernel, the PTC driver; the initial state of §7.3.
2. First-build sanity tests (§11.10) steps 1, 5 (AD check, at the converged M0 state perturbed by 10⁻³ relative, §9.4), 7;
   and the wall-function unit tests (§6.3), for both `WF_FORM` values: on a uniform wall row with prescribed k and u_∥ at the
   cell centre, τ_w reproduces Reichardt's u⁺(y⁺) to round-off; the momentum CV's τ_w equals the cell's on a uniform row; τ_w,
   P_wf and ω_wf and their AD derivatives are finite at u_∥ = 0 and at k = 10⁻¹⁰ m² s⁻²; `:blended` tends to the log-layer
   values: ω_wf → ω_log within 1 % for y⁺ ≥ 100 and ω_wf → ω_vis within 1 % for y⁺ ≤ 1; for the production, with
   μ_T = ρκu_τy_P the blended P_wf is **exactly** the log value |τ_w| u_τ/(κ y_P) times (μ_T/(μ + μ_T))², so assert that identity
   to round-off, and the 1 % limit from y⁺ ≥ 500 (μ_T/μ = κy⁺: 4.7 % low at y⁺ = 100; v1.0's "y⁺ ≥ 100 within 1 %" was wrong,
   F1-2).
3. **Method of manufactured solutions** (laminar operator, μ_e(r) prescribed, k-ω frozen): u_m(r) = U(1 − (r/R)²)(1 +
   0.3 cos(π r/R)), μ_e,m(r) = μ (1 + 50 (r/R)²(1 − r/R)); source from the continuous operator (ForwardDiff of the exact
   flux); meshes N = 16, 32, 64, 128 (uniform and graded); observed order of the L∞ error.
4. **Wall functions (the model, §29.3 R2):** converge on the jet block of M0 (20 cells, q = 4) and of M0×2 (40 cells,
   q = 4) from CFL₀ = 1, then of M0×4 (80 cells; from CFL₀ = 100 with `max_iter_ptc` = 40, §7.3, F1-3) for the observed order
   in 1D; also M0 and M0×2 from CFL₀ = 100, to show that the converged state does not depend on the path; keep the guide-literal
   M0×4 run (CFL₀ 1, 10 iterations) and report it (it stagnates: its first step needs more than 10 iterations at any CFL, and SER
   then grows the CFL about 1 % per step because the axis cell's Δτ ∝ Δr² ≈ 3×10⁻⁶ CFL s while the k-ω source time ≈ 1/(βω)
   ≈ 3×10⁻⁴ s does not shrink with the mesh). Outputs: Darcy friction factor f = 8 τ_w/(ρ_F U_b²) with
   τ_w the wall-function shear of §6.3, U_c/U_b (the first cell's u over U_b), max k/u_τ², u⁺ = u/u_τ at y⁺ = 30 and 100
   (interpolated), and in the wall cell y_P⁺, ω_P/ω_log and ω_P/ω_vis with ω_vis = 6ν/(β₀ y_P²) (G1.5w, O-27); the same
   with `WF_FORM = :log` on M0 and M0×2 (seconds; the sensitivity of O-27).
5. **The 1D wall-resolved check** (Stage-1 gate, item 5, §29.4; X9): `WALL_TREATMENT = :integrate` for the 1D pipe only, on
   radial lines (N, h_min) = (24, 8 µm), (48, 4 µm), (96, 2 µm), (192, 1 µm) (the first has its first centre near y⁺ 1.4,
   reported; the others at y⁺ ≤ 1), C_w = 10 and 20 on the 48- and 96-cell lines, with τ_w = μ u_N/d_w and the initial state and
   path of §7.3 (wall asymptotes, CFL₀ 100, `max_iter_ptc` 40; the 48-cell line also from CFL₀ 1). Report f against Blasius,
   the log-law intercept, U_c/U_b and the k and ω profiles against the wall-function results and the reference's inlet export.
   It only reports: it changes neither the 2D model nor the inlet profile. Its purpose is to separate the k-ω model's own error
   from the wall treatment's. The lines are defined in the run file by (N, h_min), not in `data/tables/meshes.csv` (an exception
   to §9.1's rule, as built; adding them to the table is proposed in the v1.1 report). (The build's result: f = 0.02268, 0.02316, 0.02377, 0.02420, −6.0 % … +0.2 % against Blasius,
   three-level order 0.55, Richardson ≈ +4 %; B 5.9 … 5.2; U_c/U_b 1.2044 … 1.2093; so the k-ω model integrated to the wall
   lands within a few per cent of Blasius and the wall treatment on M0 and M0×2 adds +10 … +15 %, F2-3.) The 2D `:integrate`
   family (M1+) remains after Tuesday (§29.3 R2).
6. `MU_MODEL = :fuel_value` (Re = 16,711) on M0×2: the profile shape against the measured exit profile
   `data/flameA/ldv_d00.csv`.
7. Sensitivities: `gamma_pen` 10⁴ → 10⁵ μ (G1.5w) and v1.0's 10³ μ, reported; `F_BETA_STAR = :off`; `SHEAR_FACE_MEAN =
   :harmonic` (F1-4; reported, never chosen by agreement with a target).
8. Verification V0 (G1.8): the M0 and M0×2 profiles against the reference's fuel-inlet lines
   (`comsol_reference/exports/original/fuel_inlet.txt` and `exports/refine2/fuel_inlet.txt`; COMSOL's **w** is the axial
   velocity) and against its pipe-exit line (`radial_0D.txt`; centerline 90.9 m s⁻¹ = 1.196 U_b on `original`).
9. Write `data/inlet_profiles/M0.csv` and `M0x2.csv` (r, u, k, ω, cell by cell) for Stage 2: the run writes them on
   [workstation], `collect.sh` returns them, they are copied into `data/inlet_profiles/` on the laptop and committed before any
   Stage-2 run (`remote_run.sh` refuses uncommitted changes to `data/`). Record in each file's header the run, the commit and
   the wall-function constants (Γ_pen, c_R1, c_R2). They are covered by the reuse check's diff of `data/` (§13.5), not by
   `params_sha256` (which hashes `parameters.csv` and `tables/`): a re-generated profile forces every later state to re-solve.

**Checks.**

| Gate | Check | Pass |
|---|---|---|
| G1.1 | momentum budget: G R²/2 = R τ_w (sum of the momentum rows telescopes) | ≤ 10⁻¹⁰ relative (the sum of the row residuals; at least as tight as the measured REL_RES_TOL of the momentum rows) |
| G1.2 | bulk flow: Σ ρ_F u_i r_i Δr_i = ṁ_jet/(2π) | ≤ 10⁻¹⁰ relative (the G row's residual) |
| G1.3 | MMS | observed order 2 ± 0.1 on uniform and graded meshes |
| G1.4 | mesh (§29.3 R1) | Tuesday: the two-level Richardson estimate of f and U_c/U_b from M0 and M0×2 (E_ours with p = 1, the p = 2 value and y∞ reported, §15.4); the observed order from M0, M0×2, M0×4 reported, or "not convergent" when the differences grow on refinement (the observed-order routine returns NaN when \|ε₃₂\| ≤ \|ε₂₁\|; the Celik fixed point takes \|·\| and otherwise prints a spurious order). Reported, no pass threshold; ≤ 0.25 % between the last two levels is the pre-paper gate (O-28). **As measured** (F1-6): the wall-function family has no three-level order: f = 0.0278, 0.0267, 0.0223 and U_c/U_b = 1.2155, 1.2196, 1.2049 as the wall cell moves from the buffer layer into the sublayer (y_P⁺ 9.9, 4.9, 2.6); two-level E_ours(f) 4.5 %, E_ours(U_c/U_b) 0.37 %. Wall functions converge to their own model, not to the k-ω continuum (O-28) |
| G1.5w | wall functions (§6.3) | Γ_pen = 10⁴ and 10⁵ μ give f within 0.1 % (pass/fail; measured 0.015 % on M0, 0.025 % on M0×2; v1.0 compared 10³ with 10⁴ μ, which failed at 0.15 and 0.25 %, F1-5); reported for O-27, for `WF_FORM = :blended` and `:log`: y_P⁺ of the wall cell (expected 9.2 on M0, 4.6 on M0×2), ω_P/ω_log, ω_P/ω_vis, f, U_c/U_b and their M0 → M0×2 change |
| G1.5 | `:integrate` only: the 1D wall-resolved check (task 5) | pass/fail: y⁺ of the first cell centre ≤ 1 on the lines with N ≥ 48. Reported: the C_w 10 → 20 change of f on two lines and its order (first order in d_w expected). v1.0 asked "within 0.1 %", which needs a first centre near y⁺ 0.03; measured 1.9 % (y⁺ 0.69) and 1.0 % (y⁺ 0.35) (F2-3; the build's G1.5 stays FAIL in §30) |
| G1.6 | expected magnitudes (not tuning; a miss is investigated as a bug first) | f within ±7 % of Blasius 0.0241 (Re 29,363); U_c/U_b in 1.15–1.30 (the reference: 1.196 at the exit); u⁺ = (1/0.41) ln y⁺ + B with B ∈ [4.5, 6.0] for 30 ≤ y⁺ ≤ 0.2 R⁺ (R⁺ = R u_τ/ν ≈ 806). **Expect it to fail on M0 and M0×2** (F1-4, accepted as diagnosed at the Stage-1 gate): f +14.9 % (M0), +10.4 % (M0×2), −7.8 % (M0×4); B 3.7, 4.2, 6.1. The wall cell's u⁺ follows Reichardt's law (+0.5, +0.2); the deficit opens at the next face, where μ_e rises 1.1 μ → 3.6 μ (M0×2) and the arithmetic mean (2.3 μ) overstates the interval's effective viscosity, so the velocity rise across it is too small (Δu⁺ 4.2 against 5.5). Where the first cell resolves the sublayer the profile follows Reichardt's law within 0.5; the harmonic mean gives f +0.9 % on M0×2, largely by error cancellation (O-30). The criterion is unchanged: the gate records the failure and its diagnosis; it is not loosened |
| G1.7 | validation (report): `MU_MODEL = :fuel_value` profile u/U_c against r/R of `ldv_d00.csv` (both sides, normalised by the data's own centreline value) | RMS difference reported; the data's own bulk is 79–80 m s⁻¹, U_c/U_b ≈ 1.32 |
| G1.8 | verification V0: our inlet profile against the reference's fuel-inlet line and its exit centerline velocity | pass/fail: our M0×2 centerline u against `refine2/fuel_inlet.txt` within the budget of §19.5 (E_refdisc = 2 m s⁻¹, the decision's velocity target; E_refiter = 10⁻³ \|y\|; E_ours from G1.4; E_smooth from Γ_pen 10⁴ → 10⁵ μ; E_props = 0, as Stage 1 has no species); reported: M0 against `original` (exit centerline 90.9 m s⁻¹), the u-profile RMS difference over r/R, k and ω (no target). Read the export as §19.3 says (F1-7): de-duplicate its nodes; the centerline value is its r = 0 node; profiles use the nodes inside our last cell centre (its node at r = R carries the wall-function slip velocity, 30.4 m s⁻¹). Measured: 92.67 against 90.81 m s⁻¹, budget 2.43 m s⁻¹, pass; COMSOL's axis k 13.4 (`original`) and 12.3 m² s⁻² (`refine2`) against our 17.4 (M0) and 16.5 (M0×2) |
| G1.9 | positivity and smoothness | k > 0, ω > 0 everywhere; Newton converges in ≤ 4 iterations in the final solve |

**Expected differences (to report, not to remove).** At μ = 10⁻⁵ Pa s (Re 29,363) the profile is blunter than the measured
one at Re 16,711; the k-ω model's friction factor in pipe flow is within a few per cent of the correlations (estimate; S1
says how close); the measured exit profile is not exactly fully developed (U_c/U_b ≈ 1.32, against ≈ 1.22 for a 1/7-power
law).

**STOP gate.** Plot P3 (u/U_b, k, ω, μ_T/μ against r/R; u⁺ against y⁺ with the log law; the LDV exit profile; the reference's
inlet lines); the mesh table; the gate table; `data/inlet_profiles/`.

### 14.4 Stage 2: the cold jet (2D; flow, k-ω, mixing; no reaction; T = T₀)

**Goal.** The 2D flow, turbulence and mixing field of the burner without reaction, mesh-converged and verified against the
reference's cold re-solve; the discretisation verified by manufactured solutions and exact identities.

**Unknowns.** Per fluid cell: p, u_N, v_E (where they are unknowns), ℓ_k, ℓ_ω, and the five species as **Y_CO, Y_O2, Y_CO2,
Y_H2, Y_H2O** (`SPECIES_VAR = :y`, §3.6; Researcher B's decision of 31 October, §29.4; ℓ_i is v1.0's form, kept as `:log`).
T ≡ T₀ (parameter). `REACTIONS = :off`, `ENERGY = :frozen`.

**Residual sketch** (one function for every face and cell, called by the residual and differentiated by AD):

```julia
function residual!(F, u, p, ctx; gross = nothing)
    (; ly, mesh, P, sw, ptc) = ctx
    ElT = eltype(u); fill!(F, zero(ElT)); G = gross
    st = cell_states(u, ly, mesh, P, sw)                 # per cell: ρ, Y (6), x (6), M, k, ω, μ_T, μ_e, D^m (6), Sc_T (6), T, h
    # 1. scalar faces: mass flux, scalar convective and diffusive fluxes (k, ω, species; energy in Stage 4)
    for f in mesh.scalar_faces
        mdot = mass_flux(u, st, ly, mesh, f, P)                         # §9.3; prescribed at inlets, 0 at walls/axis/slip
        acc_flux!(F, G, ly, f, :continuity, mdot)
        scalar_face_fluxes!(F, G, u, st, ly, mesh, f, mdot, P, sw)     # k, ω, 5 species (+ energy), §9.3
    end
    # 2. momentum CVs: convective (averaged mass fluxes), viscous (τ_zz, τ_rr, τ_rz, τ_θθ), pressure
    momentum_rows!(F, G, u, st, ly, mesh, P, sw)                         # §9.3, §6
    # 3. cell sources: k-ω production and destruction; species (Stage 3+); viscous dissipation (Stage 4)
    for c in 1:ly.ncell
        cell_sources!(F, G, u, st, ly, mesh, c, P, sw)
    end
    # 4. pseudo-time terms (physical conserved quantities), if the march is active
    ptc.active && ptc_terms!(F, G, u, st, ly, mesh, ptc)
    return F
end
```

**Tasks.**

1. Layout, mesh faces (§3.4, §9.1), the residual (§4.2–4.4, §6, §9.3).
2. **Exact discrete identities** §9.8 (a), (b), (d) on M0 and on the 12 × 16 test mesh with the pipe (T12x16: r blocks
   jet 4 cells q = 2 fine at R, lip 2 uniform, coflow 6 cells q = 8 fine at R + t_w; z blocks pipe 6 cells q = 4 fine at
   L_p, downstream 10 cells q = 8 fine at L_p; the real dimensions), in both species forms (Y and ℓ). T12x16 is for the
   identities, the AD and pattern checks and the driver's smoke run, not for march tests (§11.10, X4).
3. **Method of manufactured solutions** in 2D, on the unit box [0, 1] × [0, 1] m (axis at r = 0), without and with a
   blocked block at r ∈ [0.3, 0.35], z ∈ [0, 0.4] (the "pipe"), on four meshes (uniform 16², 32², 64², 128², and the same
   graded with q = 4):
   - manufactured fields (even in r except v, which is odd): ρ_m = 1 + 0.3 sin(π r²) cos(π z), μ_m = 10⁻² (1 + 0.5 cos(π r²)
     sin(π z)), u_m = 1 + 0.2 cos(π r²) sin(π z), v_m = 0.1 r sin(2π z) cos(π r²/2), p_m = 0.05 cos(π r²) cos(π z), and a
     scalar φ_m = 0.5 + 0.2 cos(π r²) cos(π z) with Γ_m = μ_m;
   - (i) the scalar operator with the velocity field fixed at (u_m, v_m) and ρ = ρ_m: source = the continuous operator applied
     to φ_m (ForwardDiff of the exact fluxes); boundaries: Dirichlet φ_m on z = 0, z = 1, r = 1 and on the block's faces
     (ghost faces), symmetry on the axis; observed order of the L2 error 1 (`:upwind1`) and ≥ 1.8 (`:vanalbada`);
   - (ii) continuity and momentum with ρ = ρ_m and μ_e = μ_m prescribed (no k-ω; `TKE_IN_STRESS = :off`): sources = the
     continuous operators applied to the manufactured fields (continuity gets a mass source); boundaries: inlet z = 0 with
     u = u_m prescribed; r = 1 as a "moving wall" carrying the manufactured tangential velocity (v_m = 0 there); outlet z = 1
     with the traction set to the manufactured σ_zz = −p_m + τ_zz,m instead of 0; observed order of the L2 error ≥ 1.8 for u
     and v and ≥ 1 for p (report the L∞ order too);
   - **the block's faces** carry the manufactured flow (u_m ≈ 1.17–1.19 on its top, v_m ≠ 0 on its sides), so in (i) and (ii)
     they are prescribed-velocity faces like an inlet: the normal velocity u_m·n is prescribed (not an unknown), the mass
     flux is ρ_m u_m·n A, the convected values are the manufactured ones (φ_m, u_m, v_m), and the tangential velocity
     enters through the moving-wall shear rule of `:integrate`. This tests the face bookkeeping and the wall shear rule with
     non-zero values, not the zero-flux wall. The MMS has no k-ω, so it runs with the `:integrate` wall rules; the
     wall-function path is tested by the unit tests of §14.3 task 2. The limiter's ε uses the MMS scales (§9.3).
4. Colored sparse AD (§9.5): pattern, coloring, the dense-AD check on the 12 × 16 mesh; record the number of colors; every
   case probes its own pattern (X2).
5. Initial state (§7.3), PTC with `:upwind1` on M0 by the path of §7.3–7.4 (species in Y, CFL₀ 100, `max_iter_ptc` 40, the
   per-cell factors, the fixed k-growth cap, device 5, the outlet split), then `:vanalbada` (CFL₀ 10); then M0×2 from the
   prolonged M0 state (§7.3); all on [workstation]. The build: M0 `:upwind1` in 46 pseudo-steps (15 rejected, 446 Newton
   iterations, 68 min at 12 threads; steady solve 2 iterations); M0 `:vanalbada` stagnated at μ 8.7×10⁻³ and device 5 converged
   it in 5 iterations; M0×2 in 26 pseudo-steps and device 5 (96 min). The re-solved M0 `:upwind1` state of a later run was
   bit-identical to the first (127,760 unknowns): the march is reproducible on [workstation].
6. **Linear-solver benchmark** on the M0×2 Jacobian: UMFPACK, Pardiso with matching on and off; time, memory, true residual.
   (Pardiso was not installed: the build reports UMFPACK alone, "not available" for Pardiso; X8.)
7. **Mesh estimate** (§29.3 R1): M0 and M0×2, the two-level Richardson estimate of every key output (§15.4). The three-level
   study at ≤ 0.25 % is pre-paper (O-28).
8. **Smoothing and wall gates** (on M0): ε_up 10⁻³ → 10⁻⁴, ε_lim 10⁻³ → 10⁻⁴, ε_χ 10⁻⁶ → 10⁻⁸, Γ_pen 10⁴ → 10⁵ μ; the
   budget run `diff_scale` 1.0 → 1.1 (E_props at Stage 2 is this term only: at T ≡ T₀ the heat capacities do not enter);
   per wall (inner, outer, lip top) the range of y_P⁺, ω_P/ω_log and ω_P/ω_vis, reported (O-27).
9. Sensitivities (ablation, one at a time, on M0): `F_BETA = :off`, `CHI_W_TENSOR = :Shat`, `TKE_IN_STRESS = :off`,
   `SCT_MODEL = :constant`, `COFLOW_O2 = :air`, `WF_FORM = :log` (with its own Stage-1 inlet profile), `SHEAR_FACE_MEAN =
   :harmonic` (with its own Stage-1 inlet profile; report its effect on the inlet profile, the centerline near field and k at
   the lip, and never choose between the two means by agreement with a target; F1-4). `F_BETA = :off` and `:harmonic` by the
   other continuation of §7.4 step 4 (the switch at `:upwind1`, then `:vanalbada`): from M0/default both drifted (F2-10).
   (`WALL_TREATMENT = :integrate` needs M1: after Tuesday.)
10. Verification (G2.10) against `comsol_reference/exports/simplified_cold_refine2_unconverged` (our geometry, the doubled
    mesh; stalled at a turbulence error estimate of about 7×10⁻³, an approximate reference, say so) and, if its README
    status then reads converged, `exports/simplified_cold` (our geometry, original counts; E_refiter = 10⁻³);
    beside them `exports/cold` (the original geometry, A = 0) with E_geom (§19.5). Weight the far field (z_exp ≥ 20 D): the
    near field carries the geometry and mesh effects and an unknown share of the stalled error (`comsol_reference/README.md`:
    the two COMSOL cold states differ by up to 4.4 m s⁻¹ at 10 D and 0.2 m s⁻¹ at 50 D).
11. Round-jet benchmarks (expected magnitudes, §19.1): centerline velocity decay, spreading rate, mixture-fraction decay.
12. **Lip recirculation** (G2.12, §29.3 R13): L_rec, h_rec (the bubble height), u_min,lip and ω_max,lip (§15.4) on M0 and
    M0×2, and the reference's h_rec from `comsol_reference/exports/simplified_cold_refine2_unconverged/field_nodes.txt` with
    the same window, interpolated as §19.3 says (the README gives no cold lip values). The reference's nodal u_min,lip is a
    corner oscillation, not a flow value (F3-6, §15.4): u_min,lip and L_rec are ours only.

**Checks.**

| Gate | Check | Pass |
|---|---|---|
| G2.1 | exact identities (a), (b), (d) of §9.8 ((d) with `REACTIONS = :off`: the reaction code does not exist yet), in the Y form (the model) and the ℓ form | ≤ 10⁻¹² relative per row group (relative to the gross terms of the rows, §11.7) |
| G2.2 | MMS | the observed L2 orders of task 3: scalar 1 ± 0.1 (`:upwind1`) and ≥ 1.8 (`:vanalbada`); u, v ≥ 1.8; p ≥ 1. (The first build did not build the 2D MMS: "not available" in its gate table; still owed) |
| G2.3 | colored sparse AD equals dense AD (12 × 16 mesh) | identical to round-off column by column; the structural pattern contains every dense nonzero at three states |
| G2.4 | convergence and balances at every cached state | relative residual ≤ REL_RES_TOL; mass and each element (C, H, O, N) ≤ 10⁻¹⁰ relative (§15.6); axial momentum budget over the union of the u-CVs (§15.6) ≤ 10⁻¹⁰. (The build: balances ≤ 4×10⁻¹⁶ in every converged state; FAIL on `F_BETA = :off`, which converged by neither continuation, F2-10, accepted as not converged, and on one round-off REL_RES_TOL miss, §11.7). A case that does not converge is a FAIL item of this gate (and of G4.2) with its status and its saved state, and is listed as not converged in the ablation table |
| G2.5 | the pipe reproduces Stage 1 (§9.8 e) | u, k, ω at z = L_p/2 within 0.1 % of the Stage-1 profile on the same r-cells |
| G2.6 | mesh (§29.3 R1) | Tuesday: the two-level Richardson estimate of every key output (§15.4) from M0 and M0×2, reported and entered as E_ours; ≤ 0.25 % is the pre-paper gate (O-28) |
| G2.7 | smoothing and wall gates (task 8) | ≤ 0.25 % change in the key outputs. **Expect ε_lim to fail with species in Y** (F2-9, accepted as diagnosed at the Stage-2 gate, O-32): ε_lim 10⁻³ → 10⁻⁴ changed ṁ_e(50 D) by 0.41 %; ε_up 1.4×10⁻⁵, ε_χ 3.3×10⁻⁶, Γ_pen 2.3×10⁻⁴ pass |
| G2.8 | outlet | backflow ∫ min(ṁ_H, 0) ≤ 10⁻⁶ of the outflow |
| G2.9 | positivity and trace species | k, ω > 0; with `SPECIES_VAR = :y` the smallest Y_i per species of each converged state, a value below −10⁻¹² (negative beyond round-off) fails; with `:log` Y_i > 0 by construction and min ℓ > −550; no Jacobian column with max \|entry\| < 10⁻³⁰⁰. **Expect a fail in every `:vanalbada` state** (F2-9, accepted as diagnosed, O-32): Y_CO down to −1.9×10⁻⁴, Y_H2 −5.3×10⁻⁵, Y_O2 −1.1×10⁻⁶ on M0 at the outer jet edge (r/D ≈ 2–16, u ≈ U_cf); `:upwind1` stays positive (its minima are the inlet traces). Stage 3 does not inherit the negatives (its start floors at Y_trace and works in ℓ) |
| G2.10 | verification V4, V5, V9–V11 (cold; task 10) | for z_exp ≥ 20 D: centerline u and the radial u at 20 D and 50 D within the budget of §19.5 with E_refdisc = 2 m s⁻¹; centerline and radial mass fractions with E_refdisc = 0.01; E_refiter = 7×10⁻³ \|y_ref\| against the stalled reference, stated; k and Z reported. For z_exp < 20 D: reported as approximate, no pass/fail |
| G2.11 | round-jet benchmarks (report) | §19.1 V9–V10 |
| G2.12 | lip recirculation (task 12; §29.3 R13) | pass/fail: a recirculation above the lip in ours (M0 and M0×2) and in the reference (a negative axial velocity in the lip window in all three; for the reference, a negative w interpolated as §19.3 says, never a node on the lip top, whose corner oscillation is not a flow value, §15.4). Reported, with the stall stated: ours u_min,lip, L_rec, h_rec and ω_max,lip and their M0 → M0×2 change; against the reference **the bubble height h_rec only**, with its stalled-state budget term (E_refiter = 7×10⁻³ \|y_ref\|). The near field is where the cold reference stalled and where the two COMSOL cold states differ by up to 4.4 m s⁻¹ (§19.4), so no value is gated there, as in G2.10. The build: h_rec 0.680 (M0) and 0.688 mm (M0×2) against 0.873 mm (cold refine2, stalled), 21–22 % lower; u_min,lip −1.708 and −1.446 m s⁻¹, L_rec 0.595 and 0.581 mm (ours only; F3-6, X7) |

**Expected behaviour.** The jet's potential core ends near 4–6 D (estimate); the centerline velocity then decays roughly as
1/(z − z₀); the mixture fraction on the axis falls below 0.5 by ~15–20 D (estimate; the reacting flame A has Z = 0.75 at 20 D
because the flame's lower density slows the decay); the coflow is entrained toward the jet and its velocity near r = W stays
close to 0.7 m s⁻¹.

**STOP gate.** Plots P1, P2, P4 (u, v, p, k, ω, μ_T/μ, Z), P5 and P6 (cold: u, k, Z), P7 (the lip window against the
reference), P8, P9, P10, P12, P15; the solver benchmark table; the mesh table; the ablation table; the review page.

### 14.5 Stage 3: eddy-dissipation reactions at frozen temperature

**Goal.** The rate law, its smoothing, positivity, element conservation and the burning branch, without heat release.

**Unknowns.** As Stage 2. `REACTIONS = :on`, `ENERGY = :frozen` (T ≡ T₀; ρ changes only through M).

**Tasks.**

1. `reactions.jl`: the EDM rate in log form (§4.5), τ_T, ω̇_i. Unit tests: m_n ≤ min; m_n → min as n grows; m_n → 0 as any
   argument → 0; the integer and the ½-stoichiometry forms give identical ω̇_i to round-off; Σ_i a_ei ω̇_i/M_i = 0 per cell to
   round-off for C, H, O, N; AD finite at Y = 10⁻³⁰⁰ and at three equal arguments.
2. **Switch-off regressions (N20)**: `REACTIONS = :off` (the reacting code path with the rate multiplied by zero, §29.3 R15)
   reproduces the cached Stage-2 states bit for bit; the reaction homotopy at θ_r = 0 reproduces them bit for bit. Because the
   Stage-2 states are in Y and Stage 3 works in ℓ (F2-8), test it as the build did (X11): at the cached Stage-2 M0 states
   (`:upwind1` and `:vanalbada`), the Stage-3 code with `REACTIONS = :off` and the Stage-2 code of the Stage-2 run of record
   (its own worktree) give bit-identical residuals and Jacobians in the Y form, and in the ℓ form at ℓ = ln max(Y, Y_trace);
   `REACTIONS = :on` with θ_r = 0 is bit-identical to them. Since the march is deterministic (the Stage-2 re-solve was
   bit-identical), this reproduces the states; a state-level re-solve is optional. (A loop-local θ_r in the dump script once
   ran the θ_r = 0 dump at θ_r = 1: check that the value really reaches the residual.)
3. Initial state and path (§7.3, §7.4): the converged second-order Stage-2 state with the Burke–Schumann composition, PTC at
   `:upwind1` from CFL₀ = 0.01 with the path's devices (§12; `TRACE_UPDATE`, `SPECIES_NORM`, `MERIT_SCALE`, `CFL_GROWTH`,
   `LOCAL_DTAU`, `DTAU_SOURCE = :kgrowth_relax`, `max_iter_ptc` 40, device 5), the polish, then the jump to `:vanalbada` at
   CFL₀ 10; on M0, then M0×2 (from its own Stage-2 state, by the same path; §7.3 row 5). The build: M0 `:upwind1` in 46
   pseudo-steps, 0 rejected, 120 Newton iterations, 1350 s at 6 threads, the k-growth cap binding from CFL ≈ 3 on; the jump in
   20 pseudo-steps (926 s); M0×2 `:upwind1` in 49 pseudo-steps (9506 s at 6 threads), the jump in 17 (3358 s at 12).
4. Gates below; then n = 16 → 32 → 64; `RATE_REG = :damp`; `TAU_T = :beta0_star`; `COFLOW_SEEDS = :off` (on M0). (The first
   build deferred the three sensitivities, G3.8, under the Tuesday scope rule, §29.4.)
5. No external verification: no COMSOL variant at frozen temperature exists (§29.3, findings); G3.7 reads "not available".

**Checks.**

| Gate | Check | Pass |
|---|---|---|
| G3.1 | switch-off regressions | bit for bit (`==`), on M0 with UMFPACK (deterministic) and with the `solver` entry of the cached Stage-2 run's manifest (the same threads; §13.5): the residual and the Jacobian at the cached Stage-2 states, in the Y form and in the ℓ form (task 2; X11), or the re-solved states themselves; on M0×2 with Pardiso, agreement to the Newton tolerance, stated as such ("not available" without Pardiso) |
| G3.2 | balances at every cached state | mass and each element ≤ 10⁻¹⁰ relative; identity (d); formation-enthalpy release computed (for information: at frozen T it is not a heat source) |
| G3.3 | burning branch | B1 (attached) and B2 (≥ 99.9 % of the fuel burnt) of §7.5 |
| G3.4 | positivity | every Y_i > 0, the rates ≥ 0 |
| G3.5 | smoothing | n = 32 → 64 changes the key outputs (centerline Y_CO2, Y_H2O at 20 D and 50 D; L_f) ≤ 0.25 %; 1/n extrapolation reported |
| G3.6 | mesh (§29.3 R1) | the two-level Richardson estimate from M0 and M0×2, reported; ≤ 0.25 % pre-paper (O-28) |
| G3.7 | verification | not available: no frozen-temperature re-solve exists (§29.3); reported as such, never as passed |
| G3.8 | sensitivities (report) | `RATE_REG`, `TAU_T`, `COFLOW_SEEDS` effects on L_f and the profiles |

**Expected behaviour.** Products form in the outer shear layer from the lip on; at frozen T the flame is "cold" (no expansion),
so the mixing field is close to Stage 2's and the stoichiometric surface closes on the axis where Stage 2's centerline Z falls
to Z_st = 0.275. The EDM burns slower than Burke–Schumann: the product mass fractions near Z_st are below Y^BS (estimate).
Measured (M0, M0×2): L_f 22.6 and 22.5 D; z_b at the first cell above the lip (0.007, 0.003 D); the Y_CO2 maximum at r = 2.38
and 2.35 mm on the line z = L_p + 0.25 D; fuel out 3.6–4.2×10⁻⁸ kg s⁻¹; Q_f 9881 W; Y_CO2,c 0.2207 / 0.2204 at 20 D; bubble
height 0.686 / 0.685 mm; n = 32 → 64 changes every key output by ≤ 1.8×10⁻⁵; no drift behind the outer lip corner. Stage 3
passed every gate it could evaluate (G3.7 not available).

**STOP gate.** Plots P4 (Y_i, r₁, r₂), P5, P6 (species), P7 (lip region: streamlines, Y_CO2, rates), P8, P10, P11 (q′(z),
flame base, L_f), P12; the gate table; the review page.

### 14.6 Stage 4: heat release and variable density (the full model)

**Goal.** The reference's model on the simplified geometry: the attached flame, mesh-converged, energy-conserving, verified
against the reference's full re-solve.

**Unknowns.** Stage 3 plus T per fluid cell (§3.4). `ENERGY = :solve`.

**Tasks.**

1. `energy.jl`: the enthalpy-form residual with T as the unknown (§4.6, §9.3): convective h(T_f, Y_f), conduction with
   λ_eff, Σ_k h_k j_k, Q_vd; Kays–Crawford Pr_T; the switches `ENTHALPY_DIFFUSION`, `VISC_DISS`, `PRT_MODEL`.
2. **Exact identity (c)** of §9.8 (uniform T, reactions off, viscous dissipation off).
3. **Switch-off regressions (N20)**: `ENERGY = :frozen` reproduces Stage 3 bit for bit; `ENERGY = :solve` with
   `REACTIONS = :off` and `VISC_DISS = :off` reproduces Stage 2. As built (X11): (1) at the cached Stage-3 M0 states, the
   Stage-4 code with `ENERGY = :frozen` and the Stage-3 code of the Stage-3 run of record give bit-identical residuals and
   Jacobians; (2) at the cached Stage-2 M0 states (species in ℓ = ln max(Y, Y_trace), T ≡ T₀) every non-energy row of
   `ENERGY = :solve` with reactions and dissipation off equals (`==`) the frozen problem's, and each energy row is the exact
   combination of identity (c) of its cell's species and continuity rows (7.8×10⁻¹⁵), so a converged frozen state with T ≡ T₀
   solves the energy problem. At the second-order Stage-2 state the energy rows inherit 0.62 from its species rows: that state
   is converged in the Y form (its faces reconstruct Y), not in ℓ; this is expected, not a fail.
4. Initial state and path (§7.3, §7.4): the converged first-order Stage-3 state with the adiabatic-mixing T, PTC at
   `:upwind1` from CFL₀ = 0.1 with the path's devices, the polish, then the jump to `:vanalbada` at CFL₀ 10; on M0, then M0×2
   (from its own first-order Stage-3 state, by the same path; §7.3 row 5). The build: M0 `:upwind1` in 21 pseudo-steps
   (2183 s, 6 threads), the jump in 14 (765 s); M0×2 `:upwind1` in 28 pseudo-steps over four runs (8.8 h; the adjustments F4-7
   and F4-8 were found there), the jump in 21 (5142 s, 20 threads).
5. Branch gates B1–B4 at every converged state; B5 (the θ_h homotopy path) and B6 (the reference's cold path on M0) once.
6. The two-level mesh estimate (M0, M0×2); smoothing gates (n 32 → 64, ε_up, ε_lim) and Γ_pen 10⁴ → 10⁵ μ, on M0.
7. Ablation (one at a time, on M0; each a cached run): `ENTHALPY_DIFFUSION = :off`, `VISC_DISS = :off`,
   `TAU_T = :beta0_star`, `F_BETA = :off`, `CHI_W_TENSOR = :Shat`, `PRT_MODEL = :constant`, `SCT_MODEL = :constant`,
   `RATE_REG = :damp`, `TKE_IN_STRESS = :off`, `WF_FORM = :log`.
8. Verification (G4.7; our M0×2 solution, the pass rule of §19.5): against
   `comsol_reference/exports/simplified_unconverged` (our geometry, the reference's mesh counts; stalled at a turbulence
   error estimate of 2×10⁻³, an approximate reference, say so), and against `exports/refine2` (the original geometry, converged) with E_geom (§19.5); the lip
   window (V8) by the bubble height against the stalled reference's (0.976 mm, interpolated as §19.3 says; its nodal
   u_min,lip of −5.14 m s⁻¹ is a corner oscillation, F3-6, and its 1.48×10⁷ s⁻¹ a check that the window is the same); the
   property-difference budget runs on M0: `PROPS_CP = :comsol_ratio` and `diff_scale` 1.0 → 1.1 (E_props, §19.5).
9. First look at the flame A data (plots only; the analysis is Stage 5).

**Checks.**

| Gate | Check | Pass |
|---|---|---|
| G4.1 | identity (c) and switch-off regressions | ≤ 10⁻¹² relative; bit for bit under the conditions of G3.1, in the form of task 3 (residuals and Jacobians at the cached states; X11) |
| G4.2 | balances at every cached state | mass, elements ≤ 10⁻¹⁰ relative; total enthalpy: Σ_inlets (ṁ h + diffusive) − Σ_outlet ṁ h + Σ V Q_vd = 0 to ≤ 10⁻¹⁰ relative to the sum of the magnitudes of the boundary enthalpy fluxes, **except** for `ENTHALPY_DIFFUSION = :off`, which is non-conservative by design (§4.6): its enthalpy defect is reported (5.0×10⁻² in the build), not gated; relative residual ≤ REL_RES_TOL for every converged and every reused state (§13.5). B6's case is judged under B6, not here. (The model of record counted the `:off` audit and B6's unconverged case as G4.2 FAIL, with one round-off REL_RES_TOL miss; they stay so in §30; X12) |
| G4.3 | burning branch | B1–B4 of §7.5; B5, B6 once. B4's T_max bound is known to fail at the lip (F4-5; §7.5) |
| G4.4 | heat release | B3 (the Q_f identity to 10⁻¹⁰; Q_f/(ṁ_jet LHV) in [0.99, 1.02] and reported with the jet and seed parts; ≈ 9.89 kW = 1.019 expected if the seeds burn, §29.3 R16); Q_T reported |
| G4.5 | smoothing and mesh | smoothing ≤ 0.25 % in the key outputs; mesh: the two-level Richardson estimate from M0 and M0×2, reported and entered as E_ours (≤ 0.25 % pre-paper, O-28) |
| G4.6 | positivity and range | T ∈ [T₀ − 0.1 K, T_ad + 30 K] (B4; the minimum reported: a limited scheme may undershoot by O(ε)), k, ω, Y_i > 0, min ℓ > −550 (`ell_stop`); NASA range never left; outlet backflow ≤ 10⁻⁶ of the outflow (as G2.8). The upper T bound is known to fail at the lip in every state of the model of record (F4-5, §7.5 B4; T 292.007–2840.5 K on M0); every other item passed in every state |
| G4.7 | verification | V1–V7 of §19.1 against `simplified_unconverged` within the budget of §19.5; V8 as G2.12 (a recirculation in ours and in the reference; against the reference the bubble height only, reported) (E_refdisc = 40 K, 2 m s⁻¹, 0.01, 2 D; E_refiter = 2×10⁻³ \|y_ref\|, stated: an approximate reference; E_ours, E_props, E_smooth in every budget); against `refine2` with E_geom added (reported); every miss with its most likely cause, no tuning. **As measured** (§19.6; with the Stage-5 correction of the far-field statement): 18 of 25 gated items passed, every velocity line and the z of the centerline T peak among them (60.26 against 59.74 D, budget 3.6 D); FAIL: the centerline T (71 K at 91 D, 1.33×; against the stalled state only: against the converged original-geometry states ours lies within −89 … +15 K at 70–110 D, and the reference states differ there by up to 140 K, so the far field is a disagreement among the references, while **the discrepancy common to all three is the rise, +40 … +70 K at 25–50 D**, O-37), the radial T at 20 D (3.1×, our flame wider on the lean side at r/D 1.5–2.5, where M0's radial cells grow by 1.37 per cell, O-34) with CO, O₂, CO₂ there (1.2–1.4×), and the radial T at 50 D (1.36×); the centerline CO at 1.002× is "inconclusive" (within 3 E_refiter). Against `refine2`: the centerline T (1.34×), the centerline CO (1.28×) and the 20 D T (1.06×) exceed. The fails stay fails; the criterion is unchanged |
| G4.8 | ablation table | every switch's effect on T_max, its location, L_f, Q, and the centerline T at 20/40/60 D |

**Expected behaviour.** The centerline T peak near 2144 K (the stalled reference on our geometry; 2153 K on the original
geometry and mesh, 2164 K on `refine2`; below T_ad = 2242 K because the EDM burns at a finite mixing rate and the peak is
smeared), attached at the lip, the centerline T peak near 61–62 D (the reference), downstream of the measured 40 D, Q ≈ 9.89 kW
(the fuel's 9.706 kW plus the seeds, if they burn). The domain's T_max is **not** this peak: it sits in the lip recirculation
(F4-5, §7.5 B4) and is reported only as a localized feature. Measured (M0 / M0×2): centerline T peak 2140.2 K at 58.9 D /
2161.9 K at 60.3 D; L_f 60.76 / 60.81 D; Q_f 9880 W = 1.018 ṁ_jet LHV (the seeds burn), Q_T 0.5 % above Q_f; bubble height
0.986 mm (M0; the burning reference 0.976 mm); T_max 2840 / 2882 K at the lip; mass, elements, total enthalpy ≤ 10⁻¹⁵. In the
paper's tables the temperature metric is the centerline T peak and its position (Researcher B, Stage-4 gate).

**STOP gate.** Plots P1–P14 for Stage 4; the gate table; the ablation table; the verification table with every target
pass/fail and the reason for every fail; the review page with the model against every reference target and every flame A data
set.

### 14.7 Stage 5: convergence, verification, validation and variants (shortened if time runs short; flag it)

**Goal.** The numbers for the paper's comparisons.

**Tasks.**

1. Mesh: for Tuesday, the two-level estimate of Stage 4 (M0, M0×2) is the result (§29.3 R1). Before the paper (O-28): a
   three-level study, Richardson extrapolation of every key output at ≤ 0.25 % (§15.4), the production mesh chosen from the
   fit (N17).
2. Verification: the converged model against the reference's re-solves on the simplified geometry (all variants), with the
   agreement budget of §19.5; the reference's original-versus-simplified difference (COMSOL only) reported beside ours. The
   G4.7 evaluation re-done term by term from the exports (in Python, reproducing the run's numbers first: the build matched
   them to 2.2×10⁻¹⁵), every item with pass, fail or inconclusive and its cause, and each term at each line's worst point.
3. Validation against flame A (§19.2): centerline and radial T, Y_i, Z (Favre) at 20–60 D and 20–75 D where the data reach;
   velocity (Reynolds LDV) at 0–60 D, each point at its own (r, z) (§8.4); L_f and the T peak; on M0×2 with the M0 values as a
   band; the reference's three states beside ours; every comparison with the data uncertainty of Table 3 (or "not stated") and
   the Favre/Reynolds note; at the reference coflow and with `COFLOW_O2 = :air`.
4. Hypotheses for the downstream shift (hazard 7; §19.2): one switch at a time, each reported as the shift of L_f and of the
   T peak location, stated as a test of a hypothesis, not a finding: `COFLOW_O2 = :air`; `MU_MODEL = :fuel_value`; `F_BETA`
   sensitivity. Hypotheses (3) chemistry and (5) radiation are not tested: their switches are not built (O-18 closed); say so.
5. Final tables and the paper figures from the caches: the agreement table (ours against the reference, each budget term),
   the validation table (ours and the reference against flame A, with the data uncertainty), the time-to-solution table
   (productive and exploratory time per state of record; COMSOL's timings with their 16 threads and three runs sharing the
   machine), the paper figures.

**The first build's Stage 5 was shortened** (Researcher B, Stage-4 gate, §29.4): validation and the tables from the caches of the
Stage-4 run of record, no new solve, at the reference coflow only; task 4 reported only the `F_BETA = :off` case already in hand
(M0: Z = 0.295 at 40.5 D, the T peak 2123 K at 40.9 D, against ≈ 43 D where the measured centerline Z crosses Z_st); `COFLOW_O2 =
:air`, `MU_MODEL = :fuel_value` and the three-level study deferred. A full Stage 5 runs every task.

**Gates.** G5.1 mesh: the two-level Richardson estimate stated with every key output (Tuesday); ≤ 0.25 % before the paper
(O-28); G5.2
every verification target pass/fail with its cause; G5.3 every validation comparison reported with the data uncertainty
(SANDchnDoc11 Table 3, the larger value of a range; "not stated" for Y_O2, Z and the LDV means) and the Favre/Reynolds note;
G5.4 every switch run cached with its manifest. (The first build: G5.1 in its Tuesday form, G5.2, G5.3 with 150 comparisons,
G5.4 with 21 converged cases: all pass; the three-level form deferred.)

**STOP gate.** The final review page (every target, every data set, every switch); §30 updated; the build narrative.

---

## 15. Physicality checks and debug plots

### 15.1 Data checks (before any solve)

The Stage-0 gate (§14.2): derived quantities recomputed, NASA and Fuller evaluated AD-safely, Z and the Burke–Schumann state
correct, the mesh volumes and counts exact, the flame A data read back.

### 15.2 Limits and bounds

- **Exact discrete identities** (§9.8): uniform flow, uniform scalar, uniform temperature, element telescoping.
- **Bounds**: 0 < Y_i < 1 and Σ Y_i = 1 (in Stage 2's Y form, second order, small negatives at the outer jet edge, F2-9);
  T₀ ≤ T ≤ T_ad(Z_st) + 30 K = 2272 K in Stage 4 (B4: with adiabatic walls and complete combustion no cell exceeds the
  Burke–Schumann maximum except through non-unity molecular and turbulent Lewis numbers; report any excess over 2242 K with its
  location; more than 30 K is a bug until shown otherwise, **except the known lip hot spot** of §7.5 B4, F4-5, shown otherwise by
  its diagnosis: laminar recirculation, H₂-rich products, +0.8 to +1.5 MJ/kg of excess enthalpy over adiabatic mixing at the
  cell's Bilger Z, total enthalpy closed to 10⁻¹⁶, viscous dissipation ~10⁻⁷ W per cell, and the ablations of O-31); 0 ≤ Z ≤ 1;
  Z_c(z) non-increasing downstream of the potential core.
- **Limits**: θ_r = 0 is Stage 2; `ENERGY = :frozen` is Stage 3; the pipe interior is Stage 1 (§9.8 e).
- **Burke–Schumann bound**: in Stage 4, T ≤ T^BS(Z) + 30 K at every cell (report the maximum excess). The product mass
  fractions are bounded only on the lean side (Z ≤ Z_st: Y_CO2 ≤ Y_CO2^BS, Y_H2O ≤ Y_H2O^BS within the differential-diffusion
  error). On the rich side the EDM splits the deficient O₂ 1:1 between the two reactions (r₁ = r₂ where O₂ is the smallest
  argument of both), not 4:3 by supply as the Burke–Schumann rich side does (§4.6, O-17), so Y_H2O > Y_H2O^BS there is
  correct behaviour.

### 15.3 Convergence monitoring

Print one line per accepted pseudo-step and per final-solve iteration, and keep the full log (never a tail):

```julia
@printf("s%d %s n %4d  CFL %.2e  mu %.2e  it %2d  err %.1e  θ %.2f  α %.2f  Tmax %7.1f  Lf/D %6.2f  rel.res %.1e (%s)\n",
        stage, mesh, n, cfl, mu, info.iterations, info.err_est, info.theta, info.alpha_final, Tmax, Lf / D, r, decode(ly, iw))
```

| Symptom | Likely cause | Action |
|---|---|---|
| More than ~5 Newton iterations per pseudo-step | CFL too large; inexact Jacobian | let SER cut the CFL; run the AD spot check (§9.4) |
| θ near 1 for several iterations | inexact Jacobian, or a non-smooth term | AD spot check; search the residual for max/min/abs/clamp of unknowns |
| `damping_stalled` at the first pseudo-step | a residual bug or an inconsistent initial state | the identities of §9.8; positivity of the initial state |
| μ stagnates, the flame base moves back and forth | two branches competing; or a lip under-resolved | branch gates; lip resolution (§9.1); smoothing parameters |
| α collapses to 10⁻² in reaction-zone species rows | stiff local EDM source | `trial_hook!` (§9.10) |
| small error estimate, large relative residual | a weight block hides a row group | inspect the decoded worst row; check the blocks |
| linear-solve residual above 10⁻⁹ | pivoting or scaling | equilibration; the other Pardiso matching setting; UMFPACK |
| Newton cycles at a fixed residual with α = 1 | non-smooth term or inconsistent Jacobian | §9.7 item 5 |
| T exceeds T_ad by tens of K | enthalpy flux inconsistent with species fluxes; double-counted heat of reaction | identity (c); the audit of §4.10 |
| mass created at faces (balance ≫ 10⁻¹²) | mixture correction not summing to zero; N₂ face value not 1 − ΣY_f | §9.3; identity (b) |

**Every failed step saves its evidence**: the failing state, the last accepted state, the decoded rows whose residuals cycle
(`failed/`, §13.2). A failure without a saved state cannot be diagnosed later.

### 15.4 Mesh independence

Refine count and finest cell together (N17; §9.1 levels). Key outputs (Stage 2 cold; Stage 3–4 reacting):

```
centerline u at z_exp = 20, 50 D;  centerline Z at 20, 50 D;  jet half-width (u) at 50 D;  entrained mass flow at 50 D;
Stage 3–4: L_f (centerline Z = Z_st), z and value of the centerline T peak, T_c at 20/40/60 D, Y_CO2,c and Y_H2O,c at 20/50 D,
           Q, the flame base z_b; T_max is reported with its location but is not a converged key output (F4-5)
all stages from 2: the lip window's h_rec, L_rec and u_min,lip (ω_max,lip is reported, not a key output of the ≤ 0.25 % gates)
```

The build's two-level E_ours (p = 1): Stage 2 u_c(20 D) 0.9 %, u_c(50 D) 2.0 %, Z_c(50 D) 4.7 %, r_½ 1.3 %, ṁ_e 12 %, u_min,lip
20 %; Stage 3 Y_CO2,c 0.15 % (20 D), 5.0 % (50 D), L_f 0.50 %, h_rec 0.10 %, u_min,lip 19 %; Stage 4 the centerline T peak 1.1 %
(2140.2 → 2161.9 K), its position 2.5 %, L_f 0.09 %, u_c 0.8–1.6 %, Y_CO2,c(20 D) 7 %, h_rec 12 %, T_max 1.6 % (2840 → 2882 K, not
in the asymptotic range). The 50 D values carry the far field's coarse radial cells (O-34): the 5 % at 50 D is an error band on
every 50 D comparison (Researcher B, Stage-3 gate).

**Definitions of the key outputs** (computed from cell-centred values by linear interpolation along the line named; the
axis line is the first cell column, r = r_ax):

| Output | Definition |
|---|---|
| L_f | the smallest z_exp > 0 at which the axis Z falls through Z_st (the model's own Z_st, §4.6), linear interpolation between the two cell centres that bracket it |
| z(T_max,c), T_max,c | the maximum of T along the axis line and its z_exp (parabolic interpolation through the maximum cell and its two neighbours) |
| T_max | the maximum of T over all cells (no interpolation) and its cell centre; in the model of record it sits in the lip recirculation (F4-5): report its location and both mesh values and say it is not mesh-converged |
| r_½(z) | the jet half-width: the r at which u − U_cf = ½ (u_axis − U_cf) on the line z = const, linear interpolation |
| ṁ_e(z) | entrained mass flow: 2π ∫₀^{r_e} ρ u r dr − ṁ_jet, with r_e the r at which u − U_cf = 0.01 (u_axis − U_cf) (cell-wise sum of ρ u A^z over the cells with r_i ≤ r_e, the last one weighted by its fraction) |
| z_b | the flame base: the smallest z_exp > 0 at which R′(z) = Σ_i (r₁ + r₂)_ij V_ij/Δz_j ≥ 0.01 max_z R′ (r₁, r₂: the two reaction rates) |
| L_rec | the recirculation length behind the lip: along the lip column that holds u_min,lip, the z_exp of the first sign change of the axial-face velocity from negative to positive above the u_min face, linear interpolation between faces (X7). v1.0 took it on the mid-line r = R + t_w/2 (0 if positive at the first face) and read 0.000 mm on M0 and M0×2: the bubble sits nearer the inner lip edge (r/D 0.52–0.54); report that value too, as `L_rec_mid`. Ours only: never compared with the reference |
| h_rec | the **bubble height**: over all lip columns, the highest negative-to-positive crossing of the axial-face velocity above the lip top (linear interpolation between faces; 0 if no face is negative). For the reference: the highest z − L_p in the window at which w < 0, with w interpolated linearly on the Delaunay triangulation of the de-duplicated nodes of `field_nodes.txt` (our interpolation; COMSOL's shape functions are second order; `plots/ref_lip.py`). **The lip's comparison with the reference** (F3-6): the reference's 0.873 mm (cold, `simplified_cold_refine2_unconverged`) and 0.976 mm (burning, `simplified_unconverged`) |
| lip window | the lip columns R ≤ r ≤ R + t_w above the lip, L_p < z ≤ L_p + 2 D (§29.3 R13); for the reference, its exported nodes (`field_nodes.txt`) in the same window |
| u_min,lip | the most negative axial velocity in the lip window: the minimum over the axial-face velocities u of the lip columns with L_p < z ≤ L_p + 2 D. **Ours only** (F3-6, corrected at the Stage-3 gate): the reference's nodal minimum (−5.05 m s⁻¹ cold refine2, −5.14 m s⁻¹ burning, on the lip-top surface itself at r/D 0.505–0.510) is a sign-alternating, decaying oscillation of the normal velocity w at the lip-top nodes next to the inner corner (+44.1, −5.14, +1.51, −0.37, +0.10 m s⁻¹ from the corner node, which carries the inner wall's slip velocity; the same at the outer corner; away from the corners w is 0 to 10⁻³ m s⁻¹), not a flow value and not the slip velocity (on the lip top that is the radial u, −4.8 m s⁻¹ at that node). Values interpolated from our first cell-centre height (−0.98 cold, −3.33 m s⁻¹ burning) still lie in the first element layer beside it, and ours moves 19 % between M0 and M0×2: u_min,lip is not comparable. (The −5.1 m s⁻¹ of §29.3 R13 is this nodal value; the −1.93 m s⁻¹ of the chamfered original likewise a nodal minimum) |
| ω_max,lip | the maximum cell ω over the lip-window cells that are not wall cells: the first row above L_p (the lip-top wall cells, whose ω the wall function pins near ω_wf ∝ 1/y_P) is excluded and its maximum reported separately; for the reference, its nodal ω in the window without the nodes on the lip top and the first node row above it. 1.48×10⁷ s⁻¹ in the stalled reference against 5.1×10⁶ s⁻¹ in the original (window definitions may differ: a check, not a target). The diagonal cells of §6.3 lie just outside the lip columns (r < R and r > R + t_w): report the maximum over them separately. Reported only: the corner flow is singular and its ω peak grows with refinement |
| Q_f, Q_T | §15.6 |

**For Tuesday: two levels** (§29.3 R1). M0 and M0×2 are both graded at the same q, so they are not nested, and their cell
sizes differ by local ratios r between 1.90 and 1.99 (§9.1). With two levels the order cannot be observed: report
y∞ = y₂ + (y₂ − y₁)/(r^p − 1) for p = 1 and p = 2 with r = 1.90, and use the p = 1 value in the budget,
E_ours = |y_M0×2 − y_M0|/0.90 = 1.11 |y_M0×2 − y_M0| (conservative: the van Albada scheme is first order at extrema, the smallest
local ratio gives the largest estimate, and with wall functions the wall cell's y_P⁺ halves between the two meshes, so part of
the difference is the wall model moving, §6.3). There is no
0.25 % pass threshold for Tuesday; the estimate is stated with every key output.

**Before the paper: three levels.** Report the change between the last two meshes and a Richardson estimate: fit
y = y∞ + a h^p over three levels (observed order p; Roache 1994, S21; Celik et al. 2008, S22, for the grid convergence index
with unequal ratios); accept ≤ 0.25 % (O-28). In our CO₂R model both variants converged to ≤ 0.25 % on the production mesh,
verified against a mesh more than ten times finer (ours).

### 15.5 Domain independence

- **Lateral slip wall** (decision 2): report the radial velocity at r = W − Δr/2 and the pressure there; COMSOL measures the
  original-versus-simplified difference.
- **Outlet**: report the backflow (G2.8) and the gradients of T and Y at z = H (they should be small: the flame ends near
  60–70 D, the outlet is at 120 D from the exit).
- **Pipe length**: the pipe interior reproduces Stage 1 (G2.5), so the 10 D pipe delivers a fully developed profile.

### 15.6 Conservation balances

The integrated FV form makes every balance exact up to the row residuals. Compute them with one function at every cached
state and treat a failure as a bug:

```
mass:        Σ_inlet ṁ − Σ_outlet ṁ = 0
element e:   Σ_inlet Σ_i a_ei W_e ṁ Y_i/M_i (+ diffusive inlet fluxes) − Σ_outlet (...) = 0        e = C, H, O, N
species i:   Σ_boundaries (convective + diffusive) = Σ_cells V ω̇_i                                (report per species)
enthalpy:    Σ_inlet (ṁ h + diffusive) − Σ_outlet ṁ h + Σ_cells V Q_vd = 0                          (Stage 4)
axial momentum:  over the union of all u-CVs: Σ of the u-rows = the momentum fluxes and stresses through its outer faces, i.e.
                 the south faces of the lowest u-CV of every column (at the first cell centre z₁ in the pipe and coflow
                 columns, at the first cell centre above the lip in the lip columns: ṁ u and σ_zz = −p + τ_zz there), the
                 outlet (ṁ_H u_H and zero traction), the radial walls (pipe inner and outer wall shear, including the wall
                 parts of the split half-wall faces at L_p, §9.3), and the fluid
                 upper halves of the radial faces at r = R and r = R + t_w between L_p and the first cell centre above
                 the lip (the jet-column and first-coflow-column u-CVs at L_p have no u-CV across them: ½ ṁ^r u_f
                 convection and the convex-edge τ_rz there); axis and slip
                 wall carry nothing. Computed independently from the boundary terms; exact by telescoping (no hoop term in z)
heat release:    Q_f = −Σ_cells V Σ_i Δ_fh_i ω̇_i = Σ_i Δ_fh_i (inflow − outflow of species i)        (identity, to round-off)
                 Q_T = −Σ_cells V Σ_i h_i(T) ω̇_i                    (release at the local T; reported, ≈ Q_f within 1–2 %)
ranges:          min/max of Y_i, T, k, ω (and ℓ_k, ℓ_ω against the exp clamp at ±50: the model of record reached k ≈ 10⁻¹¹ m² s⁻²,
                 ℓ_k ≈ −25, in the laminar lip recirculation), μ_T/μ, y⁺ of the wall cells, Pe_t, the NASA and Fuller evaluation
                 ranges
```

```julia
"Relative errors of every balance at state u: |imbalance| / (sum of |terms| in that balance)."
function balances(u, ctx)
    return (mass = mass_balance(u, ctx), elements = element_balances(u, ctx), species = species_balances(u, ctx),
            enthalpy = enthalpy_balance(u, ctx), momentum_z = axial_momentum_balance(u, ctx), ranges = ranges(u, ctx))
end
```

> **The bugs these checks caught in our builds.** A gas closure that took one species from the others but left the diffusive
> fluxes not summing to zero created mass at every face; every result looked plausible and every sweep before the fix was
> discarded (2026-10-02). Two different equilibrium constants for one exchange created 2–61 % spurious carbon (2026-10-01).
> A Dirichlet condition supplied 9–45 % of an uptake without debiting the source. Run the balances from the first day.

### 15.7 Debug plot checklist and review pages

**Every stage makes all its required plots, every time, from the caches.** Families of curves (pseudo-steps, mesh levels,
switch values) are drawn as thin lines in one light-to-dark colour ramp with a shared colourbar; **check that the colourbar runs
the same way as the lines** (a reversed colormap on the bar alone misread silently in our build). Field maps: the mirrored
half-plane (−r and +r, as the reference's figures), smooth shading, a labelled colourbar, the pipe outlined, and a zoom of the
lip region (|r − R − t_w/2| ≤ 2 D, L_p − D ≤ z ≤ L_p + 4 D). Describe the style, never say a figure reproduces COMSOL. Data
markers: open symbols, both sides of the axis distinguished; model: lines; the reference: dashed lines. **Every field map in
the lab ramp**: viridis restricted to 0.05–0.75 (dark blue → teal → green, no yellow; Researcher B, Stage-4 gate; X15). Panel
labels run a) … z), then aa), ab), ….

| Plot | Content | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|
| **P1** convergence | μ_n, CFL_n, Newton iterations per pseudo-step, α, worst relative residual vs pseudo-step | | ✓ | ✓ | ✓ | ✓ | ✓ |
| **P2** mesh | blocks, M0/M0×2, lip zoom; cell-size and aspect-ratio maps | ✓ | | ✓ | | | ✓ |
| **P3** pipe flow | u/U_b, k, ω, μ_T/μ vs r/R; u⁺ vs y⁺ with the log law; LDV exit profile; the reference inlet line | | ✓ | | | | |
| **P4** field maps | u, v, p, k, ω, μ_T/μ, Z (and Y_i, r₁, r₂, T, ρ, q̇ from Stages 3/4) | | | ✓ | ✓ | ✓ | ✓ |
| **P5** centerline | u, k, Z, T, Y_i vs z_exp/D: ours, the reference (dashed), flame A data (markers, Favre/Reynolds labelled) | | | ✓ | ✓ | ✓ | ✓ |
| **P6** radial profiles | at 20 and 50 D (and 30, 40, 60 D for the data): T, Y_i, Z, u vs r/D, both sides | | | ✓ | ✓ | ✓ | ✓ |
| **P7** lip region | streamlines (recirculation), u, ω, Y_CO2, rates, T in the zoom window; h_rec on M0 and M0×2 against the reference's (with its stalled-state term); our L_rec, u_min,lip, ω_max,lip (no reference value, §15.4) | | | ✓ | ✓ | ✓ | ✓ |
| **P8** balances | every balance of §15.6 vs pseudo-step and at the final state | | ✓ | ✓ | ✓ | ✓ | ✓ |
| **P9** mesh study | each key output vs h_min with the Richardson fit | | ✓ | ✓ | ✓ | ✓ | ✓ |
| **P10** smoothing study | key outputs vs n, ε_up, ε_lim, Γ_pen (C_w with `:integrate`) | | ✓ | ✓ | ✓ | ✓ | |
| **P11** flame structure | R′(z) and q′(z), the flame base z_b, L_f; T and Y_i vs Z scatter against the Burke–Schumann lines | | | | ✓ | ✓ | ✓ |
| **P12** verification table | every target: ours, the reference, difference, budget, pass/fail | | ✓ | ✓ | ✓ | ✓ | ✓ |
| **P13** validation table | every data comparison with the data uncertainty | | | | | ✓ | ✓ |
| **P14** ablation table | every switch's effect on the key outputs | | | ✓ | ✓ | ✓ | ✓ |
| **P15** jet self-similarity | U_c⁻¹ and Z_c⁻¹ vs z, half-widths vs z (cold jet) | | | ✓ | | | ✓ |
| **P16** properties | c_p,i(T), D_i^m(T), Pr_T and Sc_T vs Pe_t | ✓ | | | | | |
| **P17** state relations | Burke–Schumann Y_i(Z), T(Z) for both coflows | ✓ | | | ✓ | ✓ | |
| **P18** data overview | the flame A data, all stations, both sides | ✓ | | | | | ✓ |

**A review page per stage.** From Stage 0 on (F0-8), one HTML page per stage (`docs/stageN/review.html`), regenerated from the caches
by a script, shows the model against **every** verification target and **every** flame A data set the stage can address at
once, each panel labelled with its source and its tolerance or uncertainty. In our CO₂R work Researcher B repeatedly found panels
missing or stale on the review page and asked that every update show the model against all the data (2026-10-12).

---

## 16. Module structure

```
(this folder)/
├── Project.toml                # ForwardDiff, SparseArrays, LinearAlgebra, SparseMatrixColorings, DifferentiationInterface,
│                               # Printf, TOML, DelimitedFiles, Random; Pardiso as an optional package extension ([workstation])
├── src/
│   ├── SyngasJet.jl            # module: includes, exports
│   ├── constants.jl            # no numbers: the species and element index conventions only; R, R_NASA and every other
│   │                           # constant come from data/parameters.csv (F0-4: the build kept this rule; CLAUDE.md's
│   │                           # "except R in constants.jl" is the one place that disagrees)
│   ├── units.jl                # conversions (§18), applied on reading, never inside the residual; the exact unit factors
│   │                           # (mm → m, g/mol → kg/mol, kJ → J, atm → Pa) are unit definitions, not parameters
│   ├── params.jl               # reads data/parameters.csv; status counts; switches from the run TOML; Ref-backed sensitivity values
│   ├── thermo.jl               # NASA 9-coefficient c_p, h; mixture c_p, h; T(h, Y); molar masses, atomic weights (§5)
│   ├── transport.jl            # Fuller D_ik; mixture-averaged D_i^m; Kays–Crawford Pr_T, Sc_T; μ, λ models (§4.4, §5.3)
│   ├── mixture.jl              # x ↔ Y; inlet compositions; Bilger Z; Burke–Schumann state; T_ad (§4.6)
│   ├── mesh.jl                 # graded lines, blocks, blocked cells, geometric quantities, face lists; meshes from data/tables/meshes.csv (§9.1)
│   ├── layout.jl               # Layout, index functions, blocks for the kernel weights, decode (§3.4)
│   ├── fluxes.jl               # mass fluxes, smooth upwinding, van Albada, scalar and species face fluxes (§9.3)
│   ├── momentum.jl             # MAC momentum rows: convection, stresses, hoop term, pressure, walls, outlet (§9.3, §6)
│   ├── turbulence.jl           # k-ω sources, f_β, f_β*, μ_T, wall ω, wall functions (§4.3, §6.3)
│   ├── reactions.jl            # EDM rate in log form, τ_T, ω̇_i (§4.5)
│   ├── energy.jl               # enthalpy-form energy rows, Q_vd (§4.6)
│   ├── residual_pipe.jl        # Stage 1 (1D)
│   ├── residual_2d.jl          # Stages 2–5 (one residual; switches select the physics)
│   ├── jacobian.jl             # dense AD (Stage 1); structural pattern, coloring, sparse AD; check_jacobian (§9.4–9.5)
│   ├── linsolve.jl             # AffineLU (UMFPACK) with equilibration and true-residual check; Pardiso wrapper (§11.2, §9.6)
│   ├── newton_affine.jl        # the kernel, weights, step guard hook — ONE copy for all stages (§11.3)
│   ├── ptc.jl                  # pseudo-time terms, local Δτ, SER, the march, failure handling (§12)
│   ├── continuation.jl         # parameter ramps, tangent/secant, recursive halving, arclength, residual assertion (§11.4–11.7)
│   ├── initial.jl              # initial states of §7.3; prolongation between meshes
│   ├── balances.jl             # §15.6
│   ├── branch.jl               # branch gates B1–B6 (§7.5); flame length, flame base, q′(z)
│   ├── cache.jl                # save/load, manifests, hashes, resume (§13)
│   └── data_flameA.jl          # readers for data/flameA/*.csv
├── scripts/
│   ├── run_stage0.jl … run_stage5.jl     # each: manifest, solve, cache, balances, plots, summary, EXIT
│   ├── derived_quantities.py   # the guide writer's derivations (Python cross-check of Stage 0)
│   ├── convert_tnf.py          # TNF archives → data/flameA/*.csv
│   └── remote/                 # §16.3: remote_test.sh, remote_run.sh (laptop); test.sh, run.sh, collect.sh, status.sh ([workstation])
├── plots/                      # Python (matplotlib) plot scripts; every one reads the caches and CSV exports
├── test/                       # runtests.jl: unit tests, identities, MMS, regressions (§16.2)
├── data/                       # parameters, tables, flameA, derived quantities, inlet_profiles/ (Stage 1 output)
├── docs/                       # stageN/ (gate tables, review pages), reference settings, sources to fetch
├── comsol_reference/           # Researcher B's re-solves and exports (read-only for the build)
└── output_stageN/              # caches, logs, figures (git-ignored except summaries)
```

**Every `run_stageN.jl`:** writes or checks its manifest; prints the parameters' hash, the status counts and the switches;
caches every accepted state immediately; computes the balances; writes the CSV exports every required plot needs (the plots
and the review page are made on the laptop in Python from them, §16.3); prints the summary; **exits** (it never starts the next
stage).

**The layout as built** (commit 9de4a06; a guide, not a rule). The first build kept the reactions, the energy rows and the
momentum rows inside `residual_2d.jl` (one residual, the switches selecting the physics) and added: `jacobian_sparse.jl` (the
superset colouring, the tight pattern probed per case, the compressed AD; §9.5), `post2d.jl` (the key outputs, the lip window,
the exports; exempt from the reuse check, §13.5), `verification.jl` (the §19.5 budget and the G-tables), `derived.jl` and
`stage0_checks.jl` (Stage 0), `csvio.jl` (an RFC 4180 CSV writer: fields with a comma or a quote are quoted, or a block spec
`"N,q"` breaks the table), `scripts/diag/` (one diagnostic per stall, each kept with its log) and `plots/` in Python (the
figures, the review pages, `ref_lip.py` for the reference's lip metrics, `stage5_tables.py`). The path devices live in `ptc.jl`
(the march, the per-cell factors' retries, SER, the easy-step growth, the stagnation stop) and in the problem's hooks in
`residual_2d.jl` (the local Δτ with the k-growth cap, the factors, the trace map and its companion, the Y-equivalent weights,
the merit's floor), so that the kernel stays one copy for all stages.

**Parameters that a sensitivity run changes** live in `Ref`s (or in the immutable parameter struct rebuilt from the run TOML),
so a driver can change them without restarting Julia:

```julia
const _smoothmin_n = Ref(32.0)            # data/parameters.csv row smoothmin_n
smoothmin_n() = _smoothmin_n[]
set_smoothmin_n!(v) = (_smoothmin_n[] = v)
```

### 16.1 Why Julia

One language with the CO₂R, plasma and Li-ion models, so the solver stack (`newton_affine.jl`, the persistent LU, the caches,
the balance and gate machinery) is reused, not rewritten. ForwardDiff gives exact Jacobians of type-generic code with no hand
derivation (N1, N4), and SparseMatrixColorings with DifferentiationInterface gives the colored sparse Jacobian of decision 3.
The model stays a single-process program; it runs on [workstation] (§16.3).

### 16.2 Tests

`test/` runs in minutes on [workstation] and is run there before every commit that changes code (§16.3, step 1): the NASA and Fuller checks, the graded-line and mesh
checks, the identities of §9.8 on a 12 × 16 mesh, AD against central differences, colored sparse against dense AD column by
column, the EDM unit tests (§14.5), the switch-off regressions (bit-identical, on cached short runs), the balances on a short
Stage-2 run, the parameter reader against `data/parameters.csv`, and the MMS orders on small meshes. **A script is run end to
end before it is committed; a result in the REPL does not count** (a committed script once carried a clamp of ±0.05 on
unknowns of order 10⁵ that the REPL session had not had, and it cost weeks; ours).

### 16.3 Running Julia, and the machines

**Every Julia run is on [workstation]** (§29.3 R10), Stage 0 and the tests included. The laptop runs no Julia (it was swapping,
8 of 9 GB of swap in use on 31 October; a swapping laptop ran a 5-minute test in 24 minutes, ours). The laptop holds the
repository, where code is written and committed, and makes the plots and review pages with Python from what the runs send
back.

- **[workstation]** (`ssh [workstation]`): Xeon w7-3565X, 32 cores, 191 GB RAM (WSL sees 93 GB unless `.wslconfig`
  raises it); Julia 1.12.6 in WSL (juliaup's default, `<workspace>/.juliaup/bin/julia`; the login banner's 1.12.5 is the Windows
  installation, which no run uses; check `which julia` first and let `Manifest.toml` record the version; F0-1). The login
  shell is Windows cmd: never nest quotes in `ssh [workstation] 'wsl -e bash -lc "..."'`. Write a script, `scp` it (it lands in
  `C:\Users\[user]\`, which WSL sees as `/mnt/c/Users/[user]/`), strip its CRs (`sed -i 's/\r$//' x.sh`), and run it as
  `ssh [workstation] "wsl -e bash /mnt/c/Users/[user]/syngas_remote/x.sh <args>"`. Make `Project.toml` and `Manifest.toml`
  complete (do not rely on a global environment).
- **Sharing the machine.** COMSOL runs there too, on 16 of the 32 cores while it runs. Before a launch check `uptime`,
  `free -g` and `ps aux --sort=-%cpu | head` in WSL and `tasklist | findstr /i comsol` in cmd. At most 2–3 Julia processes
  **of this build** (each takes ~350 MB of JIT memory before any model; 221 at once crashed a laptop, ours), one large job at a
  time; other users' Julia jobs run there too and are left alone (F0-11). `JULIA_NUM_THREADS` and the BLAS and Pardiso threads
  ≤ 12 while COMSOL runs, ≤ 24 otherwise; COMSOL's interface open but idle (its CPU time unchanged over 30 s, no solver or batch
  process) counts as not running, after that check: the agent then passes the environment variable `COMSOL_IDLE=1` to `run.sh`,
  which otherwise caps the threads at 12 whenever a COMSOL process is listed. **Set `OPENBLAS_NUM_THREADS` to the job's thread
  count** in `job_<run name>.sh`: UMFPACK's BLAS otherwise takes every core (3270 % CPU in one Stage-2 run). **Give every job a memory ceiling** (the build:
  `MemoryMax` 30 GB per job, raised for the M0×2 Stage-4 march to 45 and then 60 GB at run time with `systemctl set-property
  --runtime`), so that a job of ours is killed before another user's process can be (F4-4). Never kill a process that is not
  yours.
- **Layout on [workstation].** Work in WSL's own filesystem, not under `/mnt/c` (slow for package loading and for caches):

```
~/syngas/repo.git/                      bare clone, updated only from the bundles sent by the laptop
~/syngas/runs/<sha7>/                   one git worktree per commit that runs; never changed while a job runs
~/syngas/out/output_stageN/             every cache and log (each worktree's output_stageN is a symlink to it)
~/syngas/test/                          scratch tree for testing an uncommitted working tree
/mnt/c/Users/[user]/syngas_remote/      the scripts, bundles and tarballs sent from the laptop
/mnt/c/Users/[user]/syngas_remote/return/   what comes back: logs, manifests, summaries, gate tables, CSV exports, figures
```

- **The recipe.** The scripts live in `scripts/remote/`, are committed, and are written and tried end to end in Stage 0.
  1. **Tests before every commit that changes code** (`remote_test.sh`, laptop): pack the working tree without outputs,
     `git ls-files -z --cached --others --exclude-standard | tar --null -T - -czf tree.tgz`; `scp tree.tgz
     [workstation]:syngas_remote/`; `ssh [workstation] "wsl -e bash /mnt/c/Users/[user]/syngas_remote/test.sh"`. `test.sh` empties
     `~/syngas/test/`, unpacks the tarball there and runs `julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'`
     with the full log in `return/test_<YYYYMMDD-HHMM>.log`. `scp` the log back to `build_history/tests/`, and commit only if
     it passed, naming the log in the commit message. The tests take minutes, so the ssh session simply stays open.
  2. **Runs from a commit** (`remote_run.sh <runs/xxx.toml>`, laptop): commit; `git bundle create syngas.bundle master`;
     `scp` it to `[workstation]:syngas_remote/`; `ssh [workstation] "wsl -e bash /mnt/c/Users/[user]/syngas_remote/run.sh <sha> <run
     file>"`. `run.sh` fetches the bundle into `~/syngas/repo.git` (`git clone --bare` the first time, then `git fetch
     <bundle> '+master:master'`), adds the worktree `~/syngas/runs/<sha7>` if it is missing (with the `output_stageN`
     symlinks and `Pkg.instantiate()`), writes `job_<run name>.sh` next to the run's log (the line `julia --project
     -t <threads> scripts/run_stageN.jl runs/xxx.toml > <run dir>/run.log 2>&1`, then `collect.sh <run name>`), launches it
     **as a transient systemd unit** (WSL with systemd enabled, `[boot] systemd=true` in `/etc/wsl.conf`, as on [workstation]),
     `systemd-run --unit=syngas-<run name> --collect -p MemoryMax=<ceiling> -p
     MemorySwapMax=0 --setenv=HOME=<workspace> --working-directory=<worktree> bash job_<run name>.sh`, and prints its PID (from
     `systemctl show -p MainPID`). v1.0's `nohup setsid … &` does not work here: a `nohup`/`setsid` child of `wsl -e` dies with
     the launching session even with the VM kept up (run `s2_all_default_20261031-2101` died before its first log line); the
     systemd unit survives it (X3). Further details that cost the first build a run each: tracked run records (manifests, logs
     committed under `output_stageN/`) check out as a real directory in a new worktree, and `ln -sfn` then puts the link inside
     it, so the run writes its caches into the worktree: fold the tracked records into `~/syngas/out/output_stageN/` (never
     overwriting) and replace the directory by the link; capture `tasklist.exe`'s output before grepping it (`tasklist | grep
     -q comsol` fails under `set -o pipefail`, because grep exits early and tasklist gets SIGPIPE); flush Julia's log per line
     (a block-buffered log shows no progress); and let `remote_run.sh` refuse to launch while what a run uses (src, scripts,
     test, runs, data, Project/Manifest) has uncommitted changes, and only then.
  3. **Keep WSL alive.** The WSL VM stops about 60 s after its last session ends, and a detached job (even a systemd unit) dies
     with it. For a run of minutes, keep the launching session open (`run.sh … wait`). For longer runs, start a keep-alive that
     does not depend on the laptop, from
     cmd over ssh: `schtasks /create /tn syngas_keepalive /tr "wsl -e sleep 86400" /sc once /st 00:00 /f`, then
     `schtasks /run /tn syngas_keepalive`; delete it with `schtasks /delete /tn syngas_keepalive /f` when the jobs end. The
     first time, tell Researcher B, and check from a new session two minutes after the launching session ended that the job
     still runs before trusting it overnight.
  4. **Bring results back** (`collect.sh`, run by the job at its end and on demand): copy the run's `MANIFEST.toml`, the full
     `run.log`, `summary.csv`, the gate table, the CSV exports (centerline, the radial lines, the lip window, the fields the
     plots need) and any figures to `return/<run name>/`; on the laptop, `scp -r [workstation]:syngas_remote/return/<run name>
     output_stageN/<mesh>/<run>/`. The `.bin` caches stay on [workstation]; the manifest records where (`cache_host`, §13.5) and
     is committed with the summary and the log. Plots and review pages are made on the laptop from the returned CSV exports,
     which each run writes from its own caches.
  5. **Watch** with `ssh [workstation] "wsl -e bash /mnt/c/Users/[user]/syngas_remote/status.sh <run name>"` (the process, the
     latest pseudo-step lines; a tail for watching only, the kept log is the full one).
- **Log every remote run in full** (`> run.log 2>&1`, never `| tail`), keep the launch script next to the log, name runs as in
  §13.2.

---

## 17. Common pitfalls and solutions

| Pitfall | Symptom | Fix |
|---|---|---|
| Starting a reacting stage from the cold mixing field | converges to a non-burning or lifted state that passes every residual check | start on the burning branch (§7.3); gate on B1–B4 (§7.5) |
| Overriding a cell's row for a boundary value | the boundary flux disappears from the balances (|Δi|/i ≈ 2 in our CO₂R build) | ghost faces (§6.1) |
| Divided FV form | Jacobian entries spanning 10⁸; slow or divergent Newton | integrated form (§4.8) |
| Pseudo-time term written with ln Y, ln k, ln ω | species and mass not conserved during the march | V (q(u) − q(u°))/Δτ with physical q (§12.1) |
| max(ṁ, 0) upwinding, min() in the EDM, |χ| in f_β | Newton cycles at a fixed residual with α = 1 near stagnation lines and the stoichiometric surface | smooth forms with stated sharpness and their gates (§9.3, §4.5, §4.3) |
| Clamping Y, k or ω in the residual | an empty Jacobian column; a stall | logarithmic unknowns; clamp only the argument of exp (§9.2) |
| A guard on Δ ln Y applied to trace species | the step factor collapses to 10⁻² for no physical reason | exempt Y < 10⁻¹⁰ (§9.10) |
| Different mass fluxes in continuity and in the scalar equations | a uniform scalar is not preserved; mass of a species created | one ṁ per face (§9.3); identity (b) |
| Momentum-CV mass fluxes not averaged from the scalar faces | kinetic-energy inconsistency; spurious oscillation near the lip | the averaging of §9.3 |
| Mixture correction applied only to the molecular flux while Sc_T,i differs by species | Σ j_i ≠ 0: mass created at every face | correct the total flux (§4.4) |
| N₂ face value not 1 − ΣY_i,f | species convective fluxes do not sum to ṁ | §9.3 |
| An explicit heat-of-reaction source in the enthalpy form | T above T_ad by hundreds of K | the heat of reaction is in h_i (§4.6, §4.10) |
| Turbulent enthalpy flux −(μ_T/Pr_T)∇h on top of λ_T∇T and Σ h_i j_i | turbulent heat transport counted twice | §4.10 |
| τ_T from a different ε than the k equation's | rate inconsistent with the turbulence it claims to follow | one ε = β* k ω (§4.5) |
| Hoop term omitted or applied at the wrong radius | the radial momentum balance fails identity (a); the jet spreads wrongly | §9.3; identity (a) |
| v treated as an unknown on the axis | a zero row or a singular Jacobian | §3.4 |
| Pressure fixed by an extra anchor in addition to the outlet traction | an overdetermined system or a pressure jump at the outlet | traction only (§6.6) |
| Wall shear computed with μ + μ_T at the wall | wrong wall friction | molecular μ at the wall face (§6.3) |
| First cell at y⁺ > 1 with the integrated wall treatment | friction factor and near-wall k depend on the mesh and on C_w | M1 resolution (§9.1); G1.5 |
| Inlet velocity interpolated from a different grid | inlet mass flow off by the interpolation error | solve Stage 1 on the jet block of each mesh (§6.2) |
| Pardiso settings copied from the Li-ion build | wrong solutions of the saddle-point system | benchmark matching on/off; recompute the true residual (§9.6) |
| Probing the Jacobian pattern at one physical state | missing entries; Newton stalls later | the structural pattern (§9.5) |
| A dense row in the coloring (global constraint, pressure anchor) | colours explode; Jacobian time × 10 | none in 2D by design (§9.5) |
| Comparing the model's Favre u with the LDV Reynolds mean as if identical | apparent errors in the shear layer | label it; do not correct either side (§8.4) |
| Using the TNF Z_st (0.295) for the model's flame length | the model's L_f biased by the coflow difference | the model's own Z_st (0.2748 reference; 0.2960 air), O-21, O-22 |
| Reading the `.fav` centerline first column as a radius | the centerline data plotted at the wrong place | it is the axial distance from the exit (§8.4) |
| Model z vs experimental z | everything shifted by 10 D | z_exp = z − L_p (conventions) |
| Tuning a parameter to close a gap to the reference or to the data | a model that matches for the wrong reason | nothing is fitted (§20); diagnose |
| Stale cache after a parameter change | wrong results that look converged | manifest hashes; refuse mismatched caches (§13.5) |
| Deleting caches | 20–30 min to rebuild each | never delete; warm-start from them (§13.1) |
| Several large Julia processes at once | swapping or a crash | one large job per machine (§16.3) |
| Running Julia on the laptop | swapping (8 of 9 GB of swap in use on 31 October); a 5-minute test takes 24 | every Julia run on [workstation] (§16.3, §29.3 R10) |
| Reading COMSOL's u as the axial velocity | the reference's jet appears to move sideways; every velocity comparison is wrong | COMSOL's exports have u radial and w axial; ours u axial, v radial (§29.3 R11) |
| Treating `simplified_unconverged` or `simplified_cold_refine2_unconverged` as converged | a false pass or a false fail near the lip | they are stalled, approximate references: E_refiter = 2×10⁻³ or 7×10⁻³ \|y\|, stated with every comparison (§19.5) |
| Comparing our wall-cell y_P⁺ with COMSOL's first-node y⁺ | a factor 2 in the near-wall regime | our unknowns sit at half a cell (y_P⁺ ≈ 9.2 on M0, 4.6 on M0×2; §6.3) |
| A Newton solve without pseudo-time "because the state is nearly converged" | divergence within a few steps (COMSOL's fully coupled finish: 0.2 → 2×10⁴²) | every solve starts with a march (§12.4, §29.3 R14) |
| "Reactions off" as a separate code path | the Stage-3 regression tests a path that the reacting runs never use | `REACTIONS = :off` is the rate × 0 on the reacting path (§14 registry, §29.3 R15) |
| Chamfering the lip, or changing a parameter, to get past the corner stall | a different model | the lip watch's ordered response (§12.4); the square lip is the geometry (§29.3 R3) |
| Logging only a tail of a remote run | the failure that matters is gone | full logs, launch scripts kept (§16.3) |
| A type parameter named `T` | shadows the temperature; cryptic type errors | `ElT` (§9.4) |
| *Found by the first build (v1.1):* | | |
| Species in ln Y in the Stage-2 transient from the §7.3 column | traces at 10⁻²⁰ get corrections ΔY/Y ~ 10¹⁷; `guard_stalled` at every CFL; 1.5 h without an accepted step | species in Y for Stage 2 (§3.6, F2-8) |
| v1.0's outlet blend for an outflow face | ambient material removed through every outflow face; O₂ at 10⁻²⁰ driven to the floor at the outlet | the smooth flux split (§6.6, F2-5) |
| The guide's plain Stage-2 PTC (CFL₀ 1, 10 iterations) from §7.3 | first step rejected 7 times; the ω strip above the lip; the wall cells' ω climb | the path of §7.3: CFL₀ 100, 40 iterations, per-cell factors, k-growth cap, device 5 (§12.2–12.4) |
| A direct second-order march from the Burke–Schumann or the adiabatic-mixing state | Stage 3: damping stalls at every CFL (10-min failed steps); Stage 4: rejections at CFL 12.6 | first order first, from CFL₀ 0.01 (Stage 3) or 0.1 (Stage 4), then the jump (§7.3, F3-2) |
| One Jacobian pattern probed for `:upwind1` and reused for `:vanalbada` | every jump to second order stalls, on the θ_lim ladder too | probe the tight pattern per case (§9.5, X2) |
| UMFPACK's automatic strategy on the Stage-4 matrix | the symmetric strategy; fill beyond 25 GB; jobs at 67 and 33 GB | force the unsymmetric strategy; a memory ceiling per job (§9.6, §11.2, F4-4) |
| Kernel weights \|ℓ\| + a_frac rms ℓ for trace species | the norm dominated by trace corrections of 10¹² in ℓ; damping stalls | the Y-equivalent weights, then the polish in the guide's weights (§11.3, F3-1) |
| REL_RES_TOL measured on a state converged with the Y-equivalent weights | a self-measured tolerance of 10 for lY_CO: a vacuous assertion | polish first, then measure (§11.7) |
| SER alone at CFL ~10⁻² | μ falls ~0.5 % per step; stagnation after 20–50 steps | the CFL growth on easy steps, only when the merit did not rise (§12.3, F3-5, F4-7) |
| A fixed k-growth cap on Δτ | the march can stagnate short of the thresholds | Stage 2 keeps it (as built) and ends a stagnated march by the steady solve; Stages 3–5 relax it with the merit (§12.2, §12.4, §7.6) |
| Per-cell Δτ factors from the step's start only | the factors stop shrinking while the step keeps failing (M0×2, CFL 254) | also from the rejected iterate (§12.2, F4-8) |
| Prolonging M0 → M0×2 at Stages 3–4 | the first pseudo-step stalls at the lip top (ω 4× below the finer wall cells' target) | M0×2 from its own previous-stage state (§7.3 row 5, X5) |
| A prolongation that does not carry T | T = 0 in the prolonged state | ρh averaged, T from h (§7.3 row 5, F4-6) |
| The AD spot check at a constructed state | a 10⁻⁵ "failure" that falls as 1/h | check at a converged state; diagnose by an h-scan (§9.4, F2-1) |
| Comparing our u_min,lip with the reference's nodal minimum | a factor 3–5 "difference" that is a corner oscillation of COMSOL's normal velocity | compare the bubble height h_rec (§15.4, F3-6) |
| Calling the lip hot spot converged, or chasing it with a parameter | a T_max that grows with refinement (2840 → 2882 K) | report it as a localized, unconverged feature; the centerline T peak is the metric (§7.5 B4, O-31) |
| `nohup setsid` under `wsl -e` | the job dies with its session before its first log line | a transient systemd unit (§16.3, X3) |
| UMFPACK's BLAS threads unset | every core taken on a shared machine | `OPENBLAS_NUM_THREADS` = the job's threads (§16.3) |

---

## 18. Units and conversions

Convert on reading, in one place (`units.jl`), never inside the residual.

| Quantity | Common unit | To SI |
|---|---|---|
| length (data files, geometry) | mm | × 10⁻³ → m (D = 4.58 mm = 4.58×10⁻³ m) |
| axial position | z_exp/D (data), z (model) | z = L_p + z_exp; L_p = 10 D = 45.8 mm |
| pressure | atm | × 101325 → Pa; p in the model is gauge (relative to p_ref) |
| molar mass | g mol⁻¹ | × 10⁻³ → kg mol⁻¹ |
| NASA enthalpy | H°/(RT) dimensionless, H° in J mol⁻¹ | h_i = H°_i/M_i (J kg⁻¹, M in kg mol⁻¹) |
| enthalpy of formation | kJ mol⁻¹ (documentation Table 1) | × 10³ → J mol⁻¹ |
| heat capacity | J mol⁻¹ K⁻¹ (documentation Table 2) | / M → J kg⁻¹ K⁻¹ |
| diffusivity | cm² s⁻¹ (Fuller's form) | × 10⁻⁴ → m² s⁻¹ |
| reaction rate | r_j in mol m⁻³ s⁻¹; ω̇_i in kg m⁻³ s⁻¹ | ω̇_i = M_i Σ_j ν_ij r_j |
| composition | mole fractions (fuel inlet), mass fractions (coflow, model) | Y_i = x_i M_i / M |
| integrals over the axisymmetric domain | per radian (model) | × 2π → physical (kg s⁻¹, W) |
| heat release | W per radian | × 2π → W (complete combustion 9.706 kW) |
| temperature | T/T₀ (documentation figures) | × 292 K |
| velocity in the documentation | u/U_jet | × 76 m s⁻¹ |
| mixture fraction | Bilger Z (dimensionless) | — |
| turbulence inlet | I_T (fraction), L_T (m) | k = 1.5 (I_T U)², ω = k^{1/2}/(β₀*^{1/4} L_T) |

Constants: R = 8.314 462 618 J mol⁻¹ K⁻¹ (CODATA 2018, exact since 2019) for the ideal-gas law; R_NASA = 8.314510
J mol⁻¹ K⁻¹ for converting the NASA fits (NASA/TP-2002-211556 p. 7, §5.2). p_ref = 101325 Pa (1 atm).

---

## 19. Verification and validation targets

### 19.1 Verification targets (against the reference's re-solves; nothing is fitted)

Our model runs on the simplified geometry with the switches at the reference's settings. The exports are in
`comsol_reference/exports/<variant>/` (§29.3 R11: readable by the build at these gates; each file holds r, z, u, w, p, k, ω,
T, the six Y_i, ρ, μ_T and the two rates, with **COMSOL's u radial and w axial**; lines `axis.txt`, `radial_<n>D.txt` for
n = 0, 5, 10, 20, 30, 40, 50, 60, 75, 100, the boundary lines, and `field_nodes.txt`). Read each variant's status in the
README at the time of the gate. "Stage" is where the target is first addressed.

| Export | Geometry, mesh | State | Use |
|---|---|---|---|
| `simplified_unconverged` | ours (square lip, slip wall), the reference's counts (≈ M0) | burning; **stalled** at a turbulence error estimate of 2×10⁻³ | the primary Stage-4 reference (approximate; say so) |
| `simplified_cold_refine2_unconverged` | ours, doubled counts (≈ M0×2) | cold (A = 0); **stalled**, turbulence error estimate ≈ 7×10⁻³ (oscillating 0.005–0.01) | the Stage-2 reference (approximate; say so) |
| `simplified_cold` | ours, the reference's counts | cold; running at the review | the Stage-2 reference on M0 if its status reads converged |
| `original`, `refine2` | the original (chamfered lip, slanted second coflow inlet); 12,800 and 51,200 elements | burning, converged | the reference's mesh error (`original` − `refine2`); `refine2` is the original geometry's converged target |
| `cold` | original, the reference's counts | cold (A = 0), converged | E_geom of the cold comparisons |

| ID | Target | Reference value | Stage |
|---|---|---|---|
| V0 | the fuel-inlet profile u, k, ω at z = 0, and the exit centerline velocity | `original`/`refine2` `fuel_inlet.txt`; exit centerline 90.9 m s⁻¹ = 1.196 U_b (`original`, `radial_0D.txt`) | 1 |
| V1 | centerline T(z), z_exp = 0–120 D | `simplified_unconverged/axis.txt`; `original`: 428 K at 20 D, 1457 K at 40 D, 2152 K at 60 D, 1167 K at 100 D | 4 |
| V2 | the centerline T peak and its location (T_max over the domain is reported apart: in ours it is the lip hot spot, §7.5 B4) | `simplified_unconverged`: 2143.6 K (the README's peak; its axis line peaks at 2143.4 K at 59.74 D); `original`: 2153.1 K at 61.4 D; `refine2`: 2163.7 K at 62.4 D | 4 |
| V3 | centerline Y_i(z), i = CO, H₂, O₂, CO₂, H₂O, N₂ | `simplified_unconverged/axis.txt`; `original`: Y_CO 0.516, 0.214, 0.025 and Y_CO2 0.016, 0.144, 0.226 at 20, 40, 60 D | 4 (no frozen-T reference for Stage 3) |
| V4 | centerline u(z) | cold: `simplified_cold_refine2_unconverged` 91.5 (exit), 75.3 (10 D), 32.6 (20 D), 13.9 (40 D), 10.8 m s⁻¹ (50 D); `cold`: 31.2 (20 D), 10.4 (50 D). Burning: `original` 90.89, 78.5, 47.6, 25.8, 10.2 m s⁻¹ at 0, 20, 40, 60, 100 D | 2 (cold), 4 |
| V5 | radial T, u, Y_i at z_exp = 20 D and 50 D | `radial_20D.txt`, `radial_50D.txt` of the same exports | 2 (u, Y), 4 |
| V6 | flame length L_f (centerline Z = Z_st) | from the export's centerline species with our Bilger function | 4 |
| V7 | total heat release (×2π): Q_f and Q_T (§15.6) | on our geometry ≈ 9.89 kW if the seeds burn (the fuel's 9.706 kW, derived, plus ≤ 0.18 kW of seeds); `refine2`'s 10.14 kW includes a second coflow inlet and is not comparable | 4 |
| V8 | the lip window: the bubble height h_rec (the comparison); our L_rec, u_min,lip, ω_max,lip (reported, no reference value: the reference's nodal u_min,lip is a corner oscillation, F3-6, §15.4); the flame base z_b | `field_nodes.txt` of the stage's reference, interpolated as §19.3 says: h_rec 0.873 mm (cold refine2, stalled at ≈ 7×10⁻³) and 0.976 mm (burning, stalled at ≈ 2×10⁻³); ω_max,lip = 1.48×10⁷ s⁻¹ (burning; a check that the window is the same) | 2 (G2.12), 4 |
| V9 | cold jet: centerline velocity decay constant B and virtual origin z₀, from the least-squares line U_b/(u_axis − U_cf) = (z_exp − z₀)/(B D) over 30 D ≤ z_exp ≤ 100 D | the cold reference's `axis.txt`, same fit | 2 |
| V10 | cold jet: velocity half-width spreading rate S = dr_½/dz_exp (least-squares slope of r_½(z), §15.4, over 30 D ≤ z_exp ≤ 100 D) | the cold reference's radial lines at 30, 40, 50, 60, 75, 100 D, same fit; expected magnitude ≈ 0.09–0.10 for a free round jet (Hussein et al. 1994, S17, not yet opened; lead) | 2 |
| V11 | entrained mass flow at z_exp = 50 D and 100 D | the reference's radial lines at 50 D and 100 D (its last line; 120 D has no export) | 2, 4 |

### 19.2 Validation targets (against flame A; nothing is fitted)

| ID | Data | Values to keep in mind | Stage |
|---|---|---|---|
| W1 | centerline Favre T, 20–75 D (`favre_centerline.csv`) | peak 1919 K at 40 D; 945 K at 20 D; 1155 K at 75 D | 4, 5 |
| W2 | centerline Favre Y_i and Z | Z = 0.748 at 20 D; Z crosses 0.295 at 42.8 D (derived) | 4, 5 |
| W3 | radial Favre T, Y_i, Z at 20, 30, 40, 50, 60 D | e.g. at 20 D T peaks at 1612 K near r = 5.3 mm | 4, 5 |
| W4 | LDV u (Reynolds) at 0, 10, 20, 30, 40, 50, 60 D and the axial profile | centerline 104.9 m s⁻¹ at the exit, 75.7 at 20 D, 30.5 at 50 D | 1 (exit), 2–5 |
| W5 | flame length from the data's centerline Z | 42.8 D with Z_st = 0.295 | 4, 5 |
| W6 | rms quantities (velocity rms; T and Y rms) | not modelled; √(2k/3) compared with the LDV rms only as a qualitative check | 5 |

**Hypotheses for the reference sitting downstream of the data (hazard 7).** Stated as hypotheses, tested in Stage 5 one switch
at a time, never as findings: (1) the lean coflow (Y_O2 = 0.21 instead of 0.233: Z_st 0.275 instead of 0.296; a flame closes
where the centerline Z falls to Z_st, so a lower Z_st lengthens it); (2) the k-ω spreading rate of a round jet (f_β, χ_ω with
S or Ŝ, O-1, O-5); (3) global two-step chemistry with complete oxidation (no dissociation: higher T, lower density, slower
decay); (4) the constant viscosity (Re 29,363 against 16,711: the pipe profile and the near field differ); (5) radiation,
which is weak in a sootless CO/H₂/N₂ flame and is the documentation's explanation, which we do not adopt (DOMAIN_BRIEF §3.4).
Report each switch's shift of L_f and of the T-peak location; let Researcher B draw the conclusion. Hypotheses (3) and (5) have no
switch (O-18 closed: not built) and are reported as untested.

### 19.3 How to compare

- **Coordinates.** z_exp = z − L_p; signed r in the data: compare each side separately and report the asymmetry as part of the
  data's uncertainty.
- **Model values at data positions** by bilinear interpolation of cell-centred values in (r, z); on the axis use the first cell
  (r_ax ≈ 0.1 mm; the data's spatial resolution is 0.75 mm, SANDchnDoc11 p. 2). Never extrapolate to r = 0.
- **Favre and Reynolds** (hazard 8, §8.4): scalars Favre against Favre; velocity Favre (model) against Reynolds (LDV), labelled.
- **Metrics.** For each profile: the RMS difference over the data points normalised by the data's range on that profile; the
  peak value and its location; for the centerline T: T_max, its z_exp/D, and T at 20, 40, 60 D. For verification against the
  re-solves, the same metrics plus the pointwise maximum difference on the reference's own output grid.
- **Uncertainty bands** for the data: SANDchnDoc11 Table 3 (systematic: T 2 %, Y_N2 3 %, Y_H2O and Y_CO2 3–5 %, Y_CO and Y_H2
  5–10 %; the larger value of a range; none stated for Y_O2, Z or the LDV means, §8.4); U_jet ± 1.5 m s⁻¹; coflow velocity
  0.65–0.75 m s⁻¹ across the two laboratories.
- **Reading the reference's exports** (F1-7, F3-6). The exports repeat nodes (element-wise output): de-duplicate before any
  interpolation. A node on a wall-function wall carries COMSOL's slip velocity (the fuel inlet's node at r = R: 30.4 m s⁻¹), and
  the lip-top nodes next to its corners carry a sign-alternating oscillation of the normal velocity: use the r = 0 node for
  centerline values, compare profiles only at nodes inside our last cell centre, and take lip quantities from the linear
  interpolation of the de-duplicated nodes on their Delaunay triangulation (our interpolation; COMSOL's shape functions are
  second order), never from a node on the lip top.
- **Reproduce before reporting.** A table recomputed outside the run (the Stage-5 agreement table, in Python from the exports)
  first reproduces the run's own numbers (the build: 2.2×10⁻¹⁵), then adds its columns.

### 19.4 The reference's own error

The reference uses linear elements on 12,800 mapped quadrilaterals (147,834 degrees of freedom; the re-solve on [workstation],
COMSOL 6.4) with its automatic wall treatment at a first pipe-wall node 52 µm from the wall (y⁺ ≈ 18: wall functions). Its
own error, measured (`comsol_reference/README.md`, `original` against `refine2`, §29.3 R16):

| Quantity | `original` → `refine2` |
|---|---|
| peak T | 2153.1 → 2163.7 K (+10.6 K); its position 61.4 → 62.4 D |
| centerline T | max 33 K at 68 D (1.7 % of 1975 K); RMS 20 K over 0–120 D |
| centerline axial velocity | max 2.0 m s⁻¹ at 60 D (7 % of 28 m s⁻¹); RMS 0.9 m s⁻¹ |
| centerline mass fractions | max 0.006 (CO at 28 D; CO₂ and O₂ at 68 D) |
| radial T at 20 D / 50 D | max 35 K / 17 K |
| radial axial velocity at 20 D / 50 D | max 1.5 / 0.9 m s⁻¹ |

So the published reference is mesh-dependent at the 2 % level in temperature and several per cent in velocity near the flame
tip; with second-order convergence `refine2` is within about a third of these differences of the continuum, with first order
within the full difference (a third level would settle it; not before Tuesday). On our geometry COMSOL did not converge: the
burning state stalled at a turbulence error estimate of 2×10⁻³ (the square lip's corner flow; the slip wall is not the cause),
the doubled-mesh burning run failed in its startup transient, and the cold state on the doubled mesh stalled at about
7×10⁻³. The geometry effect, COMSOL against COMSOL, is about 10 K at the peak (2143.6 K stalled against 2153.1 K original; the README's first
report of the same run gives 2153.3 K) and
up to 4.4 m s⁻¹ in the cold centerline velocity at 10 D (0.2 m s⁻¹ at 50 D). If our model differs from the reference by more
than the budget below, look for a formulation difference (the open decisions of §22: f_β, τ_T, enthalpy diffusion, the wall
function's form, the Kays–Crawford variant) before anything else; if it differs by less, the agreement is as good as the
reference allows. Never tune a parameter to close the gap.

### 19.5 The agreement budget

The method is accepted (§29.3 R5): for each verification output y, the budget is the linear sum of

```
E_ours    = 1.11 |y_M0×2 − y_M0|   (Tuesday: two levels, p = 1, smallest local ratio 1.90; the p = 2 value and y∞
                                    reported beside it, §15.4; before the paper |y_finest − y_Richardson| from three levels)
E_refdisc = the reference's measured mesh error (§19.4; §29.3 R4): on the centerline, the targets
                centerline T 40 K,  axial velocity 2 m s⁻¹,  each mass fraction 0.01,  z of the centerline T peak 2 D;
            on the radial lines the same targets (the measured radial differences, 35 K and 1.5 m s⁻¹ at most, lie within them)
E_refiter = ε_it · |y_ref| pointwise: ε_it = 2×10⁻³ against `simplified_unconverged`, 7×10⁻³ against
            `simplified_cold_refine2_unconverged` (the stalled turbulence error estimates), 10⁻³ against a converged export
E_props   = |y(PROPS_CP = :comsol_ratio) − y(:nasa)| + |y(diff_scale = 1.1) − y(diff_scale = 1.0)|   (thermodynamics;
            diffusivities: row `diff_scale` multiplies every binary diffusivity, a ±10 % stand-in for the difference from the
            reference's package until S5 is opened; both runs on M0, Stage 2 task 8 and Stage 4 task 8; at Stage 2 only the
            diffusivity term; at Stage 1, 0)
E_smooth  = Σ over smoothing parameters of the change between the default and the sharper value (n 32 → 64, ε_up, ε_lim, Γ_pen
            10⁴ → 10⁵ μ; ε_χ where it was run: at Stage 2)
E_wall    = 0: both use wall functions (§29.3 R2). Their forms differ in detail (Reichardt at the cell centre against COMSOL's
            automatic treatment, which is not in our inputs); the difference shows first in V0 (G1.8)
E_geom    = |y(`simplified_unconverged`) − y(`original`)| (burning) or |y(`simplified_cold_refine2_unconverged`) − y(`cold`)|
            (cold): COMSOL against COMSOL, added only when our model (our geometry) is compared with an original-geometry export
```

**Pass rule.** |y_ours − y_ref| ≤ E_ours + E_refdisc + E_refiter + E_props + E_smooth + E_wall (+ E_geom), pointwise on the
reference's own output points (its nodes along the line; our values interpolated to them, §19.3), for the centerline T, the
centerline axial velocity, each centerline mass fraction and the radial lines at 20 D and 50 D (Stage 4, G4.7: every
centerline node from the pipe exit to the outlet, z_exp ≥ 0, the nodes inside the pipe excluded; every radial node with
0 ≤ r ≤ W; Stage 2, G2.10: z_exp ≥ 20 D only, the near field reported), and as a single number for
the z of the centerline T peak. Our value is always the M0×2 solution, whatever the reference's mesh; the M0 values are
reported beside it.
The verification table (P12) prints every term, names the export, and for a stalled reference says "approximate reference:
stalled at a turbulence error estimate of 2×10⁻³ (or 7×10⁻³)". A stalled estimate is the size of the last segregated update,
not a bound on the distance to the converged state, so a fail with |y_ours − y_ref| ≤ budget + 2 E_refiter is annotated
"within 3 × E_refiter of a stalled reference: inconclusive"; it stays a fail in the gate table. The primary comparison is
against the reference on our geometry (the gate); the comparison with `refine2` adds E_geom and is reported beside it.

The proposed starting values of the first draft (centerline T within 3 % of T_max − T₀, T_max ± 30 K, its location ± 3 D,
L_f ± 3 %, Q ± 0.5 %, radial profiles within 3 % of their peak, centerline u within 3 % of U_b) are superseded by the measured
targets above; T_max, L_f, Q and the radial profiles of T are still reported with their differences.

### 19.6 Results of the first build, as measured (v1.1)

The model of record of 2 November 2026 (Stage-4 run `s4_all_final_20261102-0654`, commit 1e2d822; Stage-5 tables
`docs/stage5/*.csv`), built from v1.0 with the path of v1.1 and Reichardt's c_R2 = 3.0 (§6.3: v1.1's 1/0.33 needs a re-solve).
These are the numbers a v1.1 build should land near; they are not targets, and nothing was fitted to them.

| Target | Ours (M0×2; M0) | Reference | Budget, result |
|---|---|---|---|
| V0 exit centerline u | 92.67 m s⁻¹ (U_c/U_b 1.22) | `refine2` 90.81 m s⁻¹ (inlet line) | 2.43 m s⁻¹: pass (G1.8) |
| V4, V5, V11 cold jet beyond 20 D | centerline u max \|Δ\| 1.81 m s⁻¹; radial u 1.82 (20 D), 0.21 m s⁻¹ (50 D); Y_CO 0.0115 | `simplified_cold_refine2_unconverged` (stalled ≈ 7×10⁻³) | all 21 gated line-quantities within budget (tightest Y_CO, ratio 0.997): pass (G2.10); near field 5.0 m s⁻¹ at 10 D, not gated |
| V9, V10 cold jet | B 5.63, z₀ 6.7 D, S 0.074 | 5.47, 8.3 D, 0.074 | reported (G2.11) |
| V8 lip (cold) | h_rec 0.688 mm (0.680) | 0.873 mm (cold refine2, stalled) | 21–22 % lower; reported (G2.12) |
| V1, V2 centerline T peak | 2161.9 K at 60.26 D (2140.2 K at 58.9 D); E_ours 24 K | 2143.4 K at 59.74 D (stalled ≈ 2×10⁻³); `refine2` 2163.7 K at 62.4 D | position within 3.6 D: pass |
| V1 centerline T | the rise 40–70 K early at 25–50 D (against all three reference states); beyond 70 D +53 … +71 K against the stalled state, −89 … +15 K against the converged original-geometry states | the reference states differ by up to 140 K at 70–90 D | FAIL against the stalled state (1.33× at 91 D); against `refine2` 1.34× (at 34 D); O-37 |
| V5 radial T at 20 D / 50 D | our flame wider on the lean side at 20 D (r/D 1.5–2.5) | stalled state; `refine2` | FAIL 3.1× / 1.36× against the stalled state; 1.06× / pass against `refine2`; O-34 |
| V3 centerline species | every species within budget except CO (1.002×, inconclusive against the stalled state; 1.28× against `refine2`) | | |
| V4 burning velocities | every velocity line within budget | stalled state, `refine2` | pass |
| V6 L_f | 60.81 D (60.76 D) | 60.71 D (stalled) | reported |
| V7 heat release | Q_f 9880 W = 1.018 ṁ_jet LHV (seeds burn); Q_T 0.5 % above | ≈ 9.89 kW expected | B3 identity 1.3×10⁻¹⁵: pass |
| V8 lip (burning) | h_rec 0.986 mm (M0) | 0.976 mm (stalled) | reported; ours 12 % mesh estimate |
| W1, W5 flame length against flame A | Z = 0.295 at 58.5 D; T peak 2162 K at 60.3 D | reference 58.7–61.1 D, 2143–2164 K at 59.7–62.4 D; **data 42.8 D, 1919 K at 40 D** | the model and the reference both ≈ 40 % too long; nothing fitted (§20) |
| W4 velocity against flame A | within 4–8 % of the data's range at 10–60 D; at the exit U_c 12 m s⁻¹ low (U_c/U_b 1.22 against 1.31) | | the constant viscosity's Re (hypothesis 4) |
| Validation overall | at least as close to the data as every reference state on 34 of 56 profile comparisons, further than all three on 8 | | 150 comparisons, each with Table 3 (G5.3) |
| Hypothesis (2), `F_BETA = :off` (M0) | Z = 0.295 at 40.5 D; T peak 2123 K at 40.9 D | | a test of a hypothesis, not a finding: one switch, one mesh, the peak still 204 K above the data |

---

## 20. Calibration policy

**There is nothing to fit in this project.** The reference's parameters and settings define the case; its outputs are
verification targets, not data. The flame A data are validation data; the departures of the reference from flame A are
switches with physical sources (the real-air coflow, the fuel viscosity), not fitted parameters. Fitting to model-generated
outputs makes the comparison circular (in our solution-thermodynamics work, Pitzer-generated tables in a fit did exactly
that, and were removed).

If a mismatch with the reference remains after Stage 4: (1) check the solver, the balances and the switch-off regressions
(§15, §14); (2) check every open decision by running both alternatives (§22); (3) check the reference's own error (§19.4);
(4) report the remaining difference with its most likely cause. Do not change a parameter to remove it. The same holds for the
data: a model–data gap is reported with the hypotheses of §19.2, never closed by adjusting A, B, Sc_T, Pr_T or the k-ω
constants.

**If a fit is ever added** (a later decision), the rules from our CO₂R fits apply (N24): fit measured data only, never
model-generated tables; calibrate a parameter to an independent measurement rather than fitting it whenever one exists; use
the fewest fitted parameters, with a parameter ledger (value, bounds, source of the bounds, sensitivity), BIC, an
identifiability check from the live factorisation's sensitivities, and leave-one-block-out validation (hold out a whole
station or a whole profile, never single points); held-out data outranks BIC and BIC outranks fitted loss; compare whole
curves, not single points; CMA-ES with bounds for more than about four parameters, with the start re-scored and kept as the
incumbent; a review page showing the model against **all** data; every physics change makes every fit stale.

---

## 21. Lessons carried over from the CO₂R, plasma and Li-ion work

The physics does not carry over; the lessons do. Each entry: what happened (ours), then the rule here.

### 21.1 Adding physics without breaking what works

- **Every new piece of physics is a switch, off by default, and "off" is bit-identical to the model before it.** All of the
  CO₂R model extensions went in this way (max |Δi| = 0 over 221 voltages with the switch off). *Rule:* `REACTIONS`,
  `ENERGY` and every departure from the reference (§14 registry) are switches; the bit-identical regression runs before the new
  physics is trusted (G3.1, G4.1).
- **Keep the previous model as the regression reference.** The Li-ion flat strip reproduced the 1D cell to all stored digits.
  *Rule:* the pipe interior reproduces Stage 1 (G2.5); frozen-T Stage 4 reproduces Stage 3; reactions-off Stage 3 reproduces
  Stage 2.
- **A new coupling enters through a blend θ, with θ = 0 exactly the previous model.** θ = 0 failing to reproduce "off" in one of our models exposed a bug (+1.7 K false heat). *Rule:* θ_r (reactions) starts from the previous
  stage exactly.
- **When a bug fix changes results, keep the old behaviour reachable for regression only and label every result computed
  before the fix.** Our gas-closure fix kept `SM_CORRECTION=0` and labelled 46 earlier sweeps as contaminated.

### 21.2 Consistency audits

- **Audit for physics counted twice** (§4.10). One CO₂R audit found ten defects; a double-counted transport term made a spurious fold.
  *Burner candidates:* the heat of reaction as both a source and part of h; turbulent heat flux as −(μ_T/Pr_T)∇h on top of
  λ_T∇T + Σh_i j_i; ρε added to the energy equation on top of the viscous dissipation with μ_e; the mixture correction applied
  twice; the isotropic −(2/3)ρk both in the stress and in a modified pressure.
- **One thermodynamic description per phase, used by every term that touches it.** *Burner:* the same h_i(T) (NASA) in the
  enthalpy, the enthalpy diffusion and the heat release diagnostics; the same c_p in λ_T, Pr and T(h); the same ρ(T, Y) in every
  row; the same ε in the k equation and τ_T.
- **Check that diffusive fluxes sum to zero at every face** (the CO₂R gas-closure bug created mass at every face). *Burner:*
  the mixture correction on the total flux (§4.4) and the face-flux unit test (§9.3).
- **Plot every quantity that must be continuous**: here the pressure and velocity across the pipe exit plane, the species and T
  across the stoichiometric surface, k and ω across the edge of the jet (a jump at a cell face is a bug).
- **A physical-plausibility objection deserves a full diagnosis before the result is defended.** Our gas-closure bug was found because a computed current trend made no physical sense. *Burner:* a temperature above T_ad, a lifted flame, a
  centerline Z that rises downstream, a negative heat release anywhere.

### 21.3 Numerics

Section 10 is the full list (N1–N24). The ones that cost the most days in earlier builds: the dense row that wrecked
colouring (N2), component-wise clamps and growth acceptance (N7, N9), uncondensed stiff local unknowns (N10), Pardiso's
weighted matching (N5; here to be measured, not copied), and the Stage-5 wrong-root landing of the CO₂R model (seeding from a
cache instead of continuing from an anchor; §10.2, the multiplicity bullet).

### 21.4 The solution path

The CO₂R model's Stage 5 had two roots near every voltage; both passed ‖F‖∞ and charge conservation; only the physics
diagnostics distinguished them. *Burner:* the attached, lifted and cold states can all satisfy the residual and every balance;
only the branch gates (§7.5) distinguish them. Start on the branch, continue along it, never seed from a cache of another case.

### 21.5 Provenance and data

- Every parameter verified by opening the primary PDF; ask Researcher B for PDFs by DOI (§8.2, `docs/sources_to_fetch.md`).
- When sources conflict, prefer the one with a citable published precedent; document the other as a sensitivity (the Fuller
  1966 and 1969 tables, O-4).
- Prefer the most rigorous, self-consistent option by default; report what changed and why rather than asking which to use
  (but still ask before anything irreversible or outward-facing).
- Fit only to measured data; never to model-generated tables (§20).
- Verify transcribed data against the source (the COMSOL data copies were checked against the TNF originals row by row;
  `literature/README.md`); record any data left out and why.

### 21.6 Running long jobs and working with agents

- Launch detached with full logs, cache every step, resume options, check memory first, one large job per machine (§16.3).
- Parallel agents work in their own worktrees and run directories at an explicit base commit; no agent runs a launch script it
  did not write (one of ours re-ran an old harness and overwrote its logs); merge only after the merged tree passes the tests
  on the machine that will run it.
- Keep the build history (requests, replies, diffs) and the full run logs next to the code (`build_history/`, CLAUDE.md).
- COMSOL is a verification reference. Describe our code as an implementation of the published physics; never as copying
  COMSOL. Do not modify the reference's `.mph` file or `comsol_reference/`.

---

## 22. Ambiguities and open decisions

Each item is implemented with the recommended default and carried as a labelled option where it is a modelling question.
"Resolve by" says what settles it. The items that were marked "before Stage 0" (O-2, O-15, O-18) were decided at the review
(§29.3) and are closed below with O-25 and O-26; the others are settled at the stage named.

| ID | Question | Default (recommended) | Alternative (switch) | Resolve by |
|---|---|---|---|---|
| O-1 | Does the reference's k-ω include f_β (vortex stretching) and f_β* (cross-diffusion sign function)? COMSOL documents its k-ω as Wilcox 1998 (DOMAIN_BRIEF §3.3); the stored constants are the 1998 values; whether f_β, f_β* are in the implementation is in COMSOL's CFD Module User's Guide, not an input here | both on (Wilcox 1998, S1) | `F_BETA`, `F_BETA_STAR = :off` | the COMSOL documentation (Researcher B); Stage 2: the cold jet's decay rate against the cold re-solve (f_β changes it by an estimated 10–20 %) **Answered 2026-11-29 for the reference:** the reference's k-ω includes f_β = (1 + 70χ_ω)/(1 + 80χ_ω) and f_β* = (1 + 680χ_k²)/(1 + 400χ_k²) with α = 13/25, β₀ = 9/125, β₀* = 9/100, σ = σ* = ½ (COMSOL 6.4 CFD Module User's Guide, pp. 261–262, Eqs. (3-113)–(3-115), citing Wilcox 1998): our defaults are the reference's. Wilcox's own 1998 text (S1) is still unopened. Freestream sensitivity (S20, pp. 2827–2828, Fig. 4: without cross diffusion the k-ω spreading rate falls as the freestream ω rises; negligible below 1 % of the shear layer's ω): in the reference's exports the coflow's ω over the axis ω is below 0.5 % to 60 D in the flame (0.7 % at 75 D, 1.4 % at 100 D) but exceeds 1 % from about 45 D in the cold jet (1.3 % at 50 D, 3.9 % at 100 D), so the cold jet's spreading fit over 30–100 D (V10) is in the sensitive range and the flame's to 60 D is not. **2026-11-29, `TURB_MODEL = :wilcox2006` on the cold jet** (Researcher B: try it; branch `kw2006`; run s2_all_kw06-coldjet_20261129-2042, `build_history/kw2006/`, `docs/kw2006/`): the 1998 control reproduced G2.11 (B 6.161, z0 3.76 D, S 0.0737); the 2006 model, by two routes and with its own 2006 pipe inlet, converged to one state: S 0.0699 (30–100 D), 0.0742 (20–60 D), B 5.99. It spreads the cold jet 5 % less than the 1998 model, not more; both stay below the measured free round jet (0.086–0.096, S20 Table 1, where the 2006 model's similarity solution gives 0.094). Not a fix for the flame's spreading; the gap to the free-jet value is shared by both models and by the reference (0.074) in this configuration (coflow, the first 100 D), a hypothesis not tested. **The flame (2026-11-29, Researcher B: run the full model with it; run s4_all_kw06-flame_20261129-2113, `runs/stage4_kw2006.toml`, `docs/kw2006/flame.csv`, figures/K2_flame):** from the record's M0 states, both routes to one state (axis T within 1e-12 K); the controls reproduce the record (Z = 0.295 at 58.36 D, T peak 2144.1 K at 59.65 D). With the 2006 k-ω: Z = 0.295 at 58.25 D, T peak 2140.0 K at 59.29 D; the velocity half-width slope over the LDV stations 20–60 D falls from 0.052 to 0.042 (flame A 0.062) and the axis u at 40 D rises from 47.1 to 50.5 m/s (LDV 40.6); with the experiment's inputs 58.17 D, 2249.6 K at 57.33 D, slope 0.041. The 2006 model leaves the flame's length and peak where they are and moves its velocity field further from the data. Gate FAILs only the record's lip items (B4, G4.6). |
| O-2 | **Closed at the review (§29.3 R2):** wall functions are the model (`WALL_TREATMENT = :wallfunction`) on M0 and M0×2; `:integrate` and the M1+ family after Tuesday. (Was: integrate for the model, wall functions on M0 for the identity runs.) | — | `WALL_TREATMENT = :integrate` | closed |
| O-3 | COMSOL's mixing-length limit (`MixingLengthLimit = Automatic`) | not implemented | implement per COMSOL's documentation if Stage 2 shows a free-stream or coflow k-ω difference attributable to it | Stage 2 verification; the COMSOL documentation Note 2026-11-29: `Automatic` is the shortest side of the geometry's bounding box (COMSOL 6.4 CFD Module User's Guide, p. 128), here 50 D = 229 mm, two orders above √k/ω in the jet: not expected to act. |
| O-4 | Fuller diffusion volumes: the 1966 table (S5) or the 1969 revision (S30) | 1966 (decision 6 names Fuller, Schettler and Giddings) | 1969 volumes as a row set in the table file | opening S5 and S30 |
| O-5 | χ_ω with S (Wilcox 1998) or Ŝ = S − ½(∇·u)I (Wilcox 2006, S20) in variable-density flow | S | `CHI_W_TENSOR = :Shat` | S1 (what the 1998 book says for compressible flow); Stage 4 ablation **Answered 2026-11-29 for the reference:** χ_ω uses S, not Ŝ (COMSOL 6.4 CFD Module User's Guide, p. 262, Eq. (3-115)); default stays S. Wilcox's 2006 model uses Ŝ with f_β = (1 + 85χ_ω)/(1 + 100χ_ω) and β₀ = 0.0708 (S20, pp. 2825 and 2827, Eqs. (12), (13), (25)). The Stage-4 ablation with Ŝ moved L_f by −0.25 D. |
| O-6 | Kays–Crawford for mass transfer: the species Schmidt number in Pe_t, Sc_T∞ = 0.85, and the Weigand (1997) extension | Kays 1994 form, per-species Sc_i, Sc_T∞ = Pr_T∞ = 0.85 | `SCT_MODEL = :constant` (0.85); the Weigand form if the documentation says so | S3, S4; COMSOL's coupling documentation; Stage 2–4 ablation **Answered 2026-11-29 for the reference:** Sc_T = [1/(2Sc_T∞) + 0.3Pe_T/√Sc_T∞ − (0.3Pe_T)²(1 − exp(−1/(0.3Pe_T√Sc_T∞)))]⁻¹, Sc_T∞ = 0.85, Pe_T = (ν_T/ν)Sc (COMSOL 6.4 CFD Module User's Guide, pp. 1035–1036); the Weigand extension is the reference's 'Extended Kays–Crawford' for Pr_T (liquid metals, p. 376), not used. The guide states Kays–Crawford is 'a good approximation for most kinds of turbulent wall bounded flows' (p. 376): a wall correlation used here in a free jet. |
| O-7 | τ_T in the EDM for k-ω: 1/(β* ω) or 1/(β₀* ω) | 1/(β* ω) (the ε of the k equation) | `TAU_T = :beta0_star` | COMSOL's Chemical Reaction Engineering documentation; Stage 3 sensitivity |
| O-8 | The reference's reaction-rate regularisation (damping limit 10⁻⁶) | not reproduced | `RATE_REG = :damp` (Y/(Y + 10⁻⁶) factors) | COMSOL's documentation; Stage 3 sensitivity (expected to matter only where Y < 10⁻⁵) |
| O-9 | Does the reference's temperature equation include the enthalpy-diffusion term −(Σ c_p,i j_i)·∇T? | yes (conservative enthalpy form) | `ENTHALPY_DIFFUSION = :off` | COMSOL's Nonisothermal Reacting Flow documentation; Stage 4 ablation (expected to matter on the H₂-rich side). **Measured** (M0): `:off` moves the centerline T peak by +2.7 K and lowers the lip hot spot's T_max by 190 K (2840 → 2650 K, still 400 K above T_ad); queued after Tuesday with O-31 (Researcher B, Stage-4 gate) |
| O-10 | Viscous dissipation form (μ + μ_T)Φ, and what `includeIrreversibleLosses` adds | (μ + μ_T)Φ, nothing else | `VISC_DISS = :off` | COMSOL's documentation; bound 3×10⁻⁴ of the heat release |
| O-11 | The coflow inlet's k and ω from I_T and L_T | k = 1.5 (I_T U_cf)², ω = k^{1/2}/(β₀*^{1/4} L_T) | — | COMSOL's documentation of the inlet's turbulence conditions |
| O-12 | The fuel inlet: our Stage-1 profile versus COMSOL's "fully developed flow" feature (its own auxiliary problem and wall treatment) | Stage-1 profile on the same cells (§6.2) | — | V0 (the reference's inlet-line export) |
| O-13 | The isotropic −(2/3)ρk in the stress | kept | `TKE_IN_STRESS = :off` | COMSOL's documentation; Stage 2 ablation (≤ 80 Pa against 2.4 kPa) |
| O-14 | Outlet backflow suppression | not reproduced; the smooth flux split with ambient inflow values (§6.6); backflow reported | — | G2.8 (expected no backflow) |
| O-15 | **Closed at the review (§29.3 R6):** the 9-coefficient fits of NASA/TP-2002-211556 (opened; `data/tables/nasa9_coefficients.csv`) replace the "7-coefficient" wording of decision 6 | — | — | closed |
| O-16 | Smoothing parameters: n of the smooth minimum, ε_up, ε_lim, ε_χ | n = 32, 10⁻³, 10⁻³, 10⁻⁶, each with a gate | the gate values | the gates of Stages 2–4 |
| O-17 | Burke–Schumann rich side (initial states only): CO and H₂ burn in proportion to their supply (linear to the fuel) | as §4.6 | — | none needed (only the initial state; the converged solution does not depend on it; B5 checks the path) |
| O-18 | **Closed at the review (§29.3 R7):** Stage 5 builds `COFLOW_O2 = :air` and `MU_MODEL = :fuel_value` only; physical μ and λ (S27–S29), radiation and dissociation are deferred, not built | — | — | closed |
| O-19 | Coflow temperature: 292 K (reference) against 290 ± 2 K (Sandia scalar experiments) and the coflow humidity X_H2O = 0.012 | reference values (register R5, R8) | a Stage-5 validation variant if decided | Researcher B; it changes Z_st and T by small amounts |
| O-20 | The effect of the simplified geometry (rectangle, slip wall, no chamfers) | measured inside COMSOL (decision 2): about 10 K at the peak temperature (stalled simplified against original), up to 4.4 m s⁻¹ in the cold centerline velocity at 10 D; the square lip strengthens the lip recirculation (§19.4) | — | measured on stalled states; final with a converged square-lip reference (O-29) |
| O-21 | Mixture fraction for comparisons: the model's Z with its own stream compositions, or the TNF stream compositions | each with its own streams (the model's Z for the model, the data's Fblgr for the data) | — | none needed; stated on every plot |
| O-22 | Flame length definition | L_f: the z_exp where the centerline Favre Z equals Z_st (the model's own Z_st: 0.2748 reference, 0.2960 air; the data's 0.295) | the T-peak location (reported too) | none needed |
| O-23 | The TNF documentation states Z_st = 0.295, its Table 2 gives 0.2929 with our atomic weights (derived) | use 0.295 for the data side, as the experimenters did | — | report at G0.4; S13 may explain it |
| O-24 | Pardiso matching on or off for the saddle-point system | benchmark (§9.6) | — | **Answered 10 November 2026 (operator, after the first build): off, with an a priori row swap** that puts the pressure-gradient and mass-flux entries on the continuity rows' diagonal (§11.2). On the Stage-4 M0×2 Jacobians: 0 perturbed pivots, 8–10 s per factorisation against UMFPACK's 92 s, 10⁻¹⁴ accuracy; MKL's default matching gave useless factors. Not available in the first build (Pardiso was not installed); UMFPACK solved every M0×2 problem. End to end on the M0×2 jump: 1,735 s against the record's 5,142 s, the same path and state (§11.2) |
| O-26 | **Closed (§29.3 R9):** the fixes made after the second cold-read audit were cold-read in a third round in the review pass, with the new decisions section; findings fixed or listed here (`build_history/audit3_report.md`) | — | — | closed |
| O-25 | **Closed by the re-solve:** the reference's boundary 10 is the slanted side, its second coflow inlet (the seeds entering there add ≈ 0.22 kW to `refine2`'s heat release if all of it burns, the README's estimate; its 10.14 kW
leaves 0.25 kW above the fuel and the inlet-plane seeds; `comsol_reference/README.md`); irrelevant to our geometry | — | — | closed |
| O-27 **(closed 31 October 2026: `:blended` confirmed)** | **The wall-function form at our wall-cell y⁺.** Our wall cells sit at y_P⁺ ≈ 9.2 (M0) and 4.6 (M0×2) on the inner pipe wall, not at the decision's node values 18 and 9; about 0.1 on the laminar outer wall; a few on the lip top (§6.3). Reichardt's τ_w is valid everywhere; the log-layer ω target and production are wrong by a factor ≈ 2 at y⁺ ≈ 5 and would generate turbulence on the laminar outer wall upstream of the flame anchor; and the log form's \|τ_w\| needs smoothing where the lip-top velocity changes sign (third cold read, findings 2, 14, 23) | `WF_FORM = :blended` (set in the review pass after the third cold read): ω target √(ω_vis² + ω_log²), wall-cell shear production μ_T,P (τ_w/μ_e,P)², exact in both limits and free of \|·\| | `WF_FORM = :log`, the form of the first review (log-layer only, with a smooth \|τ_w\|_ε), run as a sensitivity at Stages 1, 2 and 4 | Researcher B confirmed `:blended` before the freeze, and again at the Stage-4 gate; then G1.5w and the Stage-2 per-wall report; before the paper, the 1D integrated profile on a wall-resolved jet block as the reference for both forms (built at Stage 1 as the 1D wall-resolved check, X9). The lip top's form is O-31 |
| O-28 | **Mesh convergence before the paper.** Refining the wall-function family beyond M0×2 puts the wall cells at y_P⁺ ≈ 2.3 (M0×4) and below; the ≤ 0.25 % criterion (§29.3 R1) needs a family that converges, and wall functions converge to their own model, not to the k-ω continuum. **Evidence from the first build:** in 1D the wall-function family has no three-level order (f 0.0278, 0.0267, 0.0223 on M0, M0×2, M0×4; the differences grow; F1-6), while the wall-resolved 1D lines converge (order 0.55, Richardson ≈ +4 % against Blasius; X9); the two-level estimates are far above 0.25 % at 50 D (5 %) and on the lip quantities (12–20 %; §15.4) | the `:integrate` family M1–M3 for the paper's mesh convergence, with the wall-function results reported against it (E_wall then measured) | the `:blended` wall functions (O-27) on M0×2, M0×4, M0×8 | Researcher B after Tuesday (deferred at the Stage-4 gate) |
| O-29 | **A converged square-lip reference** (§29.3 R4): `simplified_unconverged` stalled, `simplified_refine2` crashed in its startup transient | — (COMSOL work, Researcher B's): a two-step COMSOL run (the coarse state interpolated onto the fine mesh, then solved) or a mesh refined locally at the lip | — | before the paper; until then every comparison on our geometry states the stall |
| O-30 | **The momentum face viscosity across the buffer layer** (F1-4). The arithmetic mean of μ_e at the wall-normal faces (1D) and corners (2D) overstates the effective viscosity where μ_e rises steeply (1.1 μ → 3.6 μ over the first interior face on M0×2), so the wall-function pipe flow has f +15 % (M0) and +10 % (M0×2) above Blasius (G1.6); the harmonic mean gives +0.9 % on M0×2, largely by error cancellation: with a mixing-length profile the integral-consistent face value lies about 20 % below the arithmetic mean and 17 % above the harmonic one (the operator's estimate, Stage-1 gate). Applied at every 2D corner the harmonic mean also moves the far field (r_½(50 D) +4.6 %, ṁ_e(50 D) −20 %) | arithmetic (Researcher B, Stage-1 gate: the model) | `SHEAR_FACE_MEAN = :harmonic` (reported sensitivity) | before the paper: either a face value consistent with the wall-function profile in the wall-adjacent faces only, or the question made moot by the `:integrate` family (O-28); never chosen by agreement with a target |
| O-31 | **The lip hot spot** (F4-5). In the first cell rows above the lip top the model of record has a super-adiabatic hot spot: T_max 2840 K (M0) and 2882 K (M0×2), not mesh-converged, in a laminar recirculation (μ_T/μ = 0.00) with H₂O-rich products (Y_H2O 0.16 against Y_CO2 0.08) and +0.8 … +1.5 MJ/kg of excess enthalpy over adiabatic mixing at the cell's Bilger Z. Reading: H₂ differential diffusion where molecular transport governs (with λ = 0.1 W m⁻¹ K⁻¹ and Fuller's D_H2 at 2800 K, Le_H2 ≈ 0.14; Σ h_k j_k carries H₂'s formation enthalpy in faster than conduction removes heat). Ablations (M0): every binary diffusivity × 1.1: 3005 K (+165 K); `ENTHALPY_DIFFUSION = :off`: 2650 K (−190 K); viscous dissipation: no change; `PROPS_CP = :comsol_ratio`: no change; smoothing: no change; `WF_FORM = :log`: 2377 K (μ_T/μ 0.3–0.4 in the recirculation; §6.3). The centerline T peak moves by ≤ 3 K in every one. The stalled reference has no hot spot (lip-window T_max 1769 K), with the same species-model form but COMSOL's diffusivities (S5 not opened) and its stabilisation | accepted as diagnosed for Tuesday (Researcher B, Stage-4 gate): the blended wall function stays (O-27); T_max reported only as a localized, unconverged feature; the paper's temperature metric is the centerline T peak and its position | queued after Tuesday, not run: `WF_FORM = :log` at the lip top only; O-9; opening S5 (Fuller) for the reference's diffusivities | after Tuesday, in that order (recommendation: the lip-top wall form first, because it alone moved T_max by 460 K); a three-level study of T_max with O-28 |
| O-32 | **Negative mass fractions at second order in Stage 2** (F2-9): with species in Y and ε = ε_lim S_φ/D, S_φ = 1, the smooth van Albada slope is effectively unlimited at the outer jet edge and undershoots by O(ε_lim) (Y_CO −1.9×10⁻⁴ on M0, −9×10⁻⁵ on M0×2, −1.6×10⁻⁵ with ε_lim = 10⁻⁴); the same smoothing fails G2.7 (ε_lim: ṁ_e 0.41 %) | accepted for Tuesday (Researcher B, Stage-2 gate); Stage 3 does not inherit it | ε_lim = 10⁻⁴ as the default for Y (queued before the paper: it changes the Stage-2 second-order state, and G2.7 is then re-run at 10⁻⁵); or S_φ for Y set from each species' own range | before the paper (recommendation: ε_lim = 10⁻⁴ for the Y form, the queued decision) |
| O-33 | **Switch continuations that drift near the square lip** (F2-10): at Stage 2, `F_BETA = :off` and the harmonic mean drifted from M0/default (μ rising while SER cut the CFL below 1, the worst rows in the outer lip column a few cells above the lip); the harmonic case converged by the other continuation, `F_BETA = :off` by neither. A slowly growing pseudo-time mode in the wake of the outer lip corner, on whose stable side the default state happens to sit; the reference's own stall on this geometry may be the same thing. At Stage 4 `F_BETA = :off` converged directly (19 pseudo-steps) | the other continuation of §7.4 step 4; a case that converges by neither is reported as not converged, never forced | the arclength diagnostic of §11.6 in a homotopy between the two switch values, or the dominant eigenvalue of the pseudo-time Jacobian at the stagnated state | if a switch the paper needs drifts again |
| O-34 | **The radial and far-field grading.** M0's coflow block grows by 1.37 per cell from r/D ≈ 0.7: it carries the 5 % two-level estimate of the 50 D outputs (accepted as an error band for Tuesday) and our wider lean side at 20 D (G4.7: 3.1× the budget in T against the stalled reference, 1.06× against `refine2`) | M0 and M0×2 as they are (the reference's counts) | a graded far-field radial block (more cells over r/D 1–20), with the identity runs repeated on it | after Tuesday (deferred at the Stage-3 and Stage-4 gates), with O-28 |
| O-35 | **B6: the reference's path from rest.** Our march does not start from the reference's initial state (first step rejected at every CFL from 1 to 7.8×10⁻³; X6), so B6 cannot say whether that path reaches our branch. Unverified lead: §12.2's local Δτ counts outflow and diffusion only, so an inlet cell at rest gets the diffusive time scale, ≈ 300 × the transit time of the 80 m s⁻¹ inflow  **Tried 2026-11-20 (the operator, for a like-for-like time against COMSOL; four runs on M0, `build_history/rest/`):** (1) `DTAU_INFLOW = :on`: rejected at every CFL from 1 to 0.03, now on the velocity guard at the pipe's first face row: continuity has no pseudo-time term, so the first step must carry the whole inflow (≈ 90 m s⁻¹) into the pipe whatever Δτ, against Δu_max = 15 m s⁻¹; (2) with `INLET_RAMP = :on`: the velocity guard no longer bound; rejected on the ℓ guard in the coflow inlet's first row, where the 10⁻⁵ seeds rise from Y_trace = 10⁻²⁰; (3) the start `coflow` (the coflow's composition, seeds included, everywhere): 12–25 Newton iterations per attempt, then the ℓ_k guard above the pipe exit at every CFL down to 0.008: the flow continuity sets up within the step strains the lip corner at S²/ω_cf ≈ 10⁹ s⁻¹, and the k-growth cap, computed at the state at rest, does not see it; (4) the start `coflow-k0` (§7.3's k₀, ω₀): the ℓ guard on CO₂ and H₂O in the outer coflow, where the EDM consumes the seeds at τ_T ≈ 2×10⁻⁴ s. Each device removed one stiff spot and exposed the next; the from-rest path was set aside for the comparison (TIMELOG). The switches stay, off by default | reported, not gated | count the inflow in the Δτ denominator (a path change) and rerun B6; or ramp the inlet velocity from rest | when the branch question matters for the paper **2026-11-21, `PTC_STEP = :linear_clip` (Researcher B: try a starter without the uniform guard and the rejection):** six runs on M0 (`runs/stage4_rest_lin_m0.toml`, logs `build_history/rest_lin/`, fields by `scripts/diag/state_summary.jl`), the first to pass the first pseudo-step from rest, none to a state. (1) from `air`, a step was taken with a linear residual of 0.78 where the relaxed k-growth cap (μ_0/μ_n = 2) had made Δτ λ = 1; the merit rose 0.39 → 0.67 in 28 steps. (2) the cap unrelaxed and the linear residual checked: the velocities clipped one by one stopped conserving mass (|u| 377 m/s behind a 90 m/s inlet, k 1e14 m²/s² by step 68). (3) the flow unknowns scaled by one factor, the inlet ramped: the scalars clipped one by one (k 7e3 m²/s² in the pipe, T 80 K below T₀), step 33 failed its linear residual at every CFL. (4) each cell's scalars by one factor: k still rose by about e^1.5 per step in the pipe from the coflow's k and ω (the k equation's growth rate S²/ω − β*ω under the pipe's shear until ω has risen: a transient of the k-ω model from ω_cf). (5) from `coflow-k0` (§7.3's k₀, ω₀): no k runaway; the march followed the transient at CFL 0.2–1 (the SER holds the CFL while the merit stays near 0.3): the fuel burning in the pipe against the gas it displaces, 1,800 K at the pipe's inlet rows, |u| 650 m/s on the axis by the expansion, the fuel front at row 39 after 66 steps. (6) the same at CFL₀ = 100: every cell clipped at every step, the flow block's one factor near zero (the velocity field did not develop), T down to the fits' lower limit. Reading: the uniform guard and the rejection were not the only obstacle; from rest the pseudo-transient itself is violent in this model (the k-ω growth from a small ω, the flame in the pipe), small steps follow it and a large coupled linearised step from rest is not a usable direction. What the reference's segregated solver has that this lacks is a large pseudo-time step on each group with the others frozen. **2026-11-21 to 23, `PTC_STEP = :segregated` (Researcher B: build the block sweeps behind a switch):** the first route from rest to the record's state, on M0 from `coflow-k0` (`runs/stage4_rest_seg_m0.toml`, `runs/stage4_handover_m0.toml`, logs `build_history/rest_seg/`, fields by `scripts/diag/state_diff.jl` and `lmix_summary.jl`). Five runs of the sweeps: (1, 2) with the diagonal blocks of the coupled Jacobian as they are, and then with the scalar rows less φ × the continuity row, T fell to the fits' lower limit and the seeds drifted: at the fuel inlet T fell 23 K per sweep (the energy row carries absolute enthalpies, so the inflow of a species' formation enthalpy, while the species group lags, reads as a heat sink), and the product-limited eddy-dissipation rate is a positive feedback on the species block's diagonal. Devices: the energy row in temperature form (less h_N2 × continuity and (h_i − h_N2) × the species rows) and a block diagonal never below its pseudo-time part. (3) the CFL, grown by 1.3 per sweep whatever the merit did, reached 10⁵ and the state degraded: growth only while the merit falls, × 0.7 after a rise. (4) the merit stalled at 0.076 with mixing lengths √k/ω up to 356 m in the far shear layer; the coupled march started from its sweeps 60 and 200 rejected its first step at every CFL: √k/ω ≤ W/10 as a projection after the turbulence group, and a CFL ceiling of 50. (5) merit 0.026 at sweep 143 (858 s on 16 threads), short of the hand-over threshold of 10⁻², after which the × 0.7 rule took the CFL to 10⁻⁷. From sweep 143, by a second run, the coupled first-order march of the model of record converged (24 pseudo-steps, 1 rejected, 145 Newton iterations, 244.4 s) and the second-order jump from it (17 pseudo-steps, 26 iterations, 81.3 s): states equal to the record's M0 `:upwind1` and M0 default within 1.1×10⁻¹¹ and 1.2×10⁻¹¹, so the route from rest reaches the same branch from this start. 1,184 s in all against the chain's 1,491 s (TIMELOG). **2026-11-23, the route in one run (Researcher B: keep going), and M0×2:** the hand-over inside the march (the switch table's row), the sweeps' Jacobian once per sweep, their settings in the run file's `[ptc]` table; run files `runs/stage4_rest_one_*.toml`, `runs/stage4_rest_seq_m0x2*.toml`, logs `build_history/rest_one/`, `build_history/rest_scan/`. (a) *Where the sweeps can hand over* (the coupled first-order march started by hand from saved sweeps of run s4_all_restsegM0_20261123-1458, 6 threads each): from sweeps 40 and 120 it converged (2 and 3 rejections), from sweeps 70 and 100 it had 13 and more rejections by CFL 10⁴ around rows 136–147 and was stopped: not monotone in the sweep number, so the merit threshold is backed by the return to the sweeps. The state from sweep 40 equals the record's within 10⁻¹⁰ except CO₂ and H₂O inside the pipe, 2×10⁻¹⁴ against 10⁻²⁰ in mass fraction (14 in ℓ): below the steady solve's tolerance in Y, so `scripts/diag/compare_states_y.jl` compares traces in Y. (b) *One run on M0 from `coflow-k0`*, hand-over at a merit of 0.03, 16 threads: with the sweeps' CFL at most 50, hand-over at sweep 131, six rejections, the return to the sweeps for 20, hand-over at sweep 167, converged, 1,040 s + the jump 82 s; at most 200, hand-over at sweep 79 (239 s, 3.0 s per sweep), the coupled march 197 s, the jump 81.6 s: 525 s (run s4_all_restoneM0js200t_20261123-2204); with the blocks factorised by Pardiso (`seg_linear`; 0.17 s against UMFPACK's 1.15 s per sweep, `scripts/diag/sweep_profile.jl`) and the coupled march started at the sweeps' CFL (`seg_handover_cfl = 200`: 12 coupled pseudo-steps instead of 27), hand-over at sweep 77 (183 s), the coupled march 140 s (340.8 s the case), the jump 91.4 s: 432 s (run s4_all_restoneM0js200h200_20261123-2316, an 8-thread job of ours beside it). Every converged state equals the record's M0 `:upwind1` or M0 default within 2×10⁻¹¹, with one exception: with the coupled march started at CFL 200 the first-order state keeps CO₂ and H₂O inside the pipe at ≈ 4×10⁻¹⁹ instead of 10⁻²⁰ (3.5 in ℓ, 5×10⁻¹⁶ in Y): the steady solve's norm does not weigh a trace, the polish in the guide's weights (§11.3) stalls on those rows (relative residual 0.8), and G4.2 passes only because its tolerance is measured on the case itself; the verified reuse refuses the state. The second-order state after the jump is polished (3.4×10⁻¹¹) and equals the record's within 1.3×10⁻¹¹. Started at CFL 1 the coupled march takes 15 more pseudo-steps and the pipe's traces reach 10⁻²⁰ (the 525 s run: every state at the record's standard). (c) *The reference's composition* (`air`: no seeds in the interior; with k_cf, ω_cf, and as `air-k0` with §7.3's k₀, ω₀): the sweeps wandered at a merit of 0.09–0.2 for 195 and 200 sweeps, the largest residuals in the pipe's rows; not converged. The from-rest route so far starts from the coflow's composition, its 10⁻⁵ seeds in every cell. (d) *M0×2 from rest directly* (run s4_all_restoneM0x2x2js200_20261123-2215, 14.5 s per sweep): the merit reached 0.03 at sweep 118 with the state far from the solution: T at (i=82, j=8), beside the coflow inlet, rose by 50 K per sweep from sweep 50 on (5,900 K by sweep 138, ≈ 850 cells hot, Y_H2 0.3 there), the jet's front at row 250 of 440; the coupled march rejected its first step six times after each of two hand-overs (`guard_stalled` after 1 iteration); stopped. The merit does not see a runaway in a few hundred cells: the hand-over needs a second condition (built after it, case (e)). (e) *M0×2 through M0* (`prolong:`, §7.3 row 5, which had stalled the coupled march in its first step at Stages 3 and 4): M0's first-order state from rest prolonged, 10 first-order sweeps on M0×2 (merit 0.102 → 0.017), the coupled first-order march (21 pseudo-steps, 0 returns), then the record's second-order jump (21 pseudo-steps, 30 Newton iterations, the record's counts): states equal to the record's M0×2 `:upwind1` (2.3×10⁻¹¹, traces in Y) and M0×2 default (1.4×10⁻¹¹) (run s4_all_restseqM0x2u_20261123-2308, 8 threads). Second-order sweeps from the prolonged second-order state failed the species block's linear residual at every CFL above ≈ 0.1 (runs s4_all_restseqM0x2_20261123-2231, -2300). The M0×2 sweeps were fragile as first run: on the prolonged state the species block's linear residual passes or fails its 10⁻⁶ by a hair at CFL 10–20, and two reruns in which those sweeps were accepted (once with Pardiso blocks, once with UMFPACK's) limited 1,400 to 13,000 unknowns per sweep, mostly traces in the pipe, and did not hand over a usable state (runs s4_all_restseqM0x2t_20261123-2337, -2359). Two conditions settle the leg (`seg_growth_clip`, `seg_handover_clip`, both 0.1 % of the unknowns, off by default; the case starts at CFL 1): the sweeps' CFL does not grow after a sweep that limited more, and no hand-over after one: no unknown limited from sweep 2 on, hand-over at sweep 10, the coupled march 23 pseudo-steps without a rejection (run s4_all_restseqM0x2t_20261124-0011). The second is also the condition case (d) lacked, as a guard (it would have held the hand-over; it does not cure the runaway). Times: TIMELOG. Open at that date: the reference's composition; M0×2 from rest directly (the runaway beside the coflow inlet); why the species block is nearly singular on a prolonged state at CFL ≳ 10. **2026-11-24, the reference's composition: four faults of the sweeps (operator; Researcher B: the air start first, then M0×2 directly).** From `air` the first sweep put ΔY ≈ 0.05 of each of the four species that start at Y_trace into ≈ 150 cells (the outlet's row, the far field), a flame lit beside the coflow inlet where only air can be (fuel 0.05 and 633 K at (i=42, j=5) by sweep 10; Y_O2 up to 0.9 and 5,300 K by sweep 130), and the merit stayed at 0.09–0.2 (the runs of case (c); diagnostics `scripts/diag/start_fields.jl`, `start_cells.jl`, `sweep_species_first.jl`). Four faults, each now a setting of the `[ptc]` table: (i) *The least diagonal* (`seg_diag = "transport"`). It was the row's pseudo-time part alone. Where a source's positive feedback exceeds the row's transport part (the product-limited rate at rest, where Δτ is large), flooring the diagonal at the pseudo-time part leaves a row that no longer dominates its couplings to its neighbours, and the species block's solution had entries of 10¹⁹ with alternating signs from cell to cell. The least diagonal is now the pseudo-time part plus the transport part (the row's negative entries for the same unknown in other cells, each taken from its column's ln φ to φ and into the row's own): the row without its sources' positive feedback. From the coflow's composition the same corrections had been cut harmlessly by the Δℓ limit (a species at 10⁻⁵ is not a trace); from air F2-4's trace map let each through as ΔY = 0.1. (ii) *The second iteration of a group* (`seg_chord = "scaled"`). The species and turbulence groups take two iterations on one factorisation, whose columns hold ∂R/∂φ · φ at the first iteration's state: after a trace rose from 10⁻²⁰ to 10⁻⁹ in the first iteration its second correction was multiplied by 10¹¹, and every trace in the outlet's backflow reached the map's cap in the first sweep. The reused correction is now multiplied by φ_J/φ. This was the larger of the two. (iii) *The block's scaling* (`seg_scale = "columns"`). UMFPACK, which scales rows only, lost the species block when its columns spanned twenty orders: |J d − b| of 10¹⁹ max|b| on a state of M0×2 at CFL 34, 5×10⁻¹⁵ with the columns in φ, and Pardiso 9×10⁻¹⁵ either way. These are the `linear_residual_species` rejections of the from-rest runs and the block "nearly singular" on prolonged states (case (e)), which closes that item. (iv) *The reaction run backward* (`seg_bounds = "dtau"`). The species block couples a cell's species through the linearised rate; the eddy-dissipation rate is a minimum, and its linearisation follows the limiting branch past zero, so with a large Δτ the block's solution can un-burn: at the fuel inlet's wall cell (ω 4×10⁷ s⁻¹) it asked for ΔY_O2 = +5.6 against a right-hand side asking for less O₂. The limiter scales such a direction and keeps it. This is the Y_O2 and fuel above their mixing bounds noted below for the first two runs, which escaped it; the third did not (run s4_all_restoneM0air200p_20261124-1555, settings (i) to (iii) with Pardiso blocks: 203 sweeps, the merit level at 0.04, the wall cell at 6,000 K, the fits' ceiling, with Y_O2 0.8 where the fuel enters; stopped by the stagnation rule). Now a cell in which the first solution takes any species outside [0, 1] gets Δτ/10 on its species rows and the block is solved again, up to three times (Δτ/1,000): the species stay coupled, so the correction stays stoichiometric, and it shrinks until the linearisation holds. Removing the cell's couplings instead, tried first, kept O₂ in range and made products without limit (Y_CO2 + Y_H2O = 1.0 in pipe cells; run s4_all_restoneM0air200b_20261124-1612, stopped at sweep 111). A first guess (the two products feeding each other's rate, which reads Y_CO2 + Y_H2O) was wrong: removing the pair's entries changed nothing, and the rule was not kept. *M0 from `air`* with (i) and (ii), UMFPACK blocks (12 threads, the machine shared; runs s4_all_restoneM0air200cs_20261124-1259 with one Jacobian per sweep and s4_all_restoneM0air200cg_20261124-1259 with one per group): the first sweeps are physical (the seeds enter at the coflow inlet and nothing else appears outside the pipe); the air that fills the pipe at the start burns as the fuel displaces it (up to 2,600 K in the pipe around sweeps 50 to 110 of the first run, with Y_O2 up to 0.39 and fuel up to 0.82 in single cells, both outside what mixing allows: fault (iv); gone by the hand-over); hand-over at sweep 136 and at sweep 94, the coupled march from CFL 1 with no return, then the record's jump (17 pseudo-steps, 26 Newton iterations, the record's counts). The second-order states equal the record's M0 default within 1.4×10⁻¹¹ and 1.3×10⁻¹¹ and are polished (3.4×10⁻¹¹). The first-order states differ from the record's `:upwind1` by 3.0×10⁻¹¹ and 2.3×10⁻¹⁰ in Y, and their polish stalls (relative residual 0.43 and 0.48: traces left in the pipe, as in case (b)); they are intermediates. *M0 from `air` with all four*, Pardiso blocks, one Jacobian per sweep (run s4_all_restoneM0air200b_20261124-1617, 16 threads): no sweep and no coupled step rejected; the air in the pipe burns off within its bounds (Y_O2 falling from 0.21, products at most 0.30, fuel at most the inlet's 0.584, T at most 1,630 K at the states looked at); hand-over at sweep 109, 28 coupled pseudo-steps from CFL 1, the steady solve polished (8.7×10⁻¹²: this first-order state is at the record's standard), the record's jump: states equal to the record's M0 `:upwind1` within 1.0×10⁻¹¹ and M0 default within 1.3×10⁻¹¹. With the coupled march started at the sweeps' CFL of 200 (run s4_all_restoneM0air200bh_20261124-1629): the same 109 sweeps, 17 coupled pseudo-steps, nothing rejected, the first-order state polished (9.9×10⁻¹²), the same two differences (1.1×10⁻¹¹, 1.3×10⁻¹¹). Times: TIMELOG. Logs: `build_history/rest_air/`. **Alone on the machine (2026-11-24, evening; `build_history/rest_air_idle/`, TIMELOG):** the two M0 runs again, 552 s and 508 s, and the route through M0 from `air` with the four settings on both meshes (`runs/stage4_rest_seq_m0x2_air.toml`), 1,434 s (M0 leg 427.5 s, prolonged leg 495.9 s with the hand-over at sweep 10, jump 511.1 s); nothing rejected in any of the three, states equal to the record's within 1.2×10⁻¹¹ (M0) and 1.5×10⁻¹¹ (M0×2). With `seg_scale = "columns"` the prolonged leg's UMFPACK blocks had no `linear_residual_species` rejection. Open: the coflow-composition routes rerun with the four settings (not run); M0×2 directly at a competitive time. *M0×2 from `air` directly, without M0* (all three settings, Pardiso blocks, one Jacobian per sweep, 16 threads; `runs/stage4_rest_one_m0x2_air200cs.toml`, `_air200p.toml`, `_air1000p.toml`). With (i) and (ii) only and UMFPACK blocks the sweeps were rejected again and again on the species block's linear residual from sweep 50 on (run s4_all_restoneM0x2air200cs_20261124-1318, stopped at sweep 111, merit 0.058): fault (iii), found on that run's state. With (iii): no rejected sweep, no runaway (case (d)'s did not recur). CFL at most 200 and a hand-over at a merit of 0.03 (sweep 114): the coupled march from CFL 1 had a rejection on most steps, returned to the sweeps once, and was stopped by the operator at pseudo-step 170, merit 0.016, with 11 rejections (run s4_all_restoneM0x2air200p_20261124-1352). CFL at most 1,000, a hand-over at 0.02 (sweep 102) and the coupled march from CFL 200: six rejections in 18 coupled steps, the return to the sweeps for 20 (merit 0.0072 at sweep 139), then 22 coupled steps without a rejection to the steady solve (polished, 1.2×10⁻¹⁰), and the record's jump (21 pseudo-steps, 30 Newton iterations): states equal to the record's M0×2 `:upwind1` within 1.4×10⁻¹¹ and M0×2 default within 2.0×10⁻¹¹ (run s4_all_restoneM0x2air1000p_20261124-1432: 4,103 s + 537.5 s, 4,751 s in all, its first 28 minutes beside the other M0×2 run). So the fine mesh is reached from the reference's initial state without the coarse mesh, at about twice the reference's time and 3.6 times the route through M0 (case (e), 1,310 s). The sweeps are the cheap part (≈ 9 s each on M0×2; a coupled step there took from under one to about five minutes); the hand-over at 0.02 was too early (the jet's front had not reached the outlet: the worst rows were ln k at rows 420 to 434 of 440), and the 20 sweeps of the return did what the coupled march could not. Not tried: a lower hand-over threshold or a higher CFL ceiling on M0×2. |
| O-36 | **Reichardt's constants with the reference's κ and B** (F4-1): S34 fixes 11 and 0.33 together with κ = 0.4 and c = 5.5 and calls them uncertain; ours pairs them with κ = 0.41 and B = 5.2. v1.1 takes c_R2 = 1/0.33 (decided) | 11 and 1/0.33 with κ = 0.41, B = 5.2 (S34 Eq. (32) allows the symbolic form) | — | none needed unless V0 or G1.6 points at the wall law (u⁺ moves by ≤ 0.23 % at the wall cells) |
| O-37 | **The centerline temperature rise** (G4.7, corrected at Stage 5). Ours heats the axis 40–70 K earlier than every reference state at 25–50 D (`refine2`'s worst point 1.34× its budget at 34 D); beyond 70 D the reference states disagree with one another by up to 140 K, and ours lies inside their spread against the converged ones (−89 … +15 K). Researcher B's acceptance at the Stage-4 gate ("the far-field excess beyond 70 D … above every reference state") rested on the build's first, wrong placement | a stated discrepancy in the agreement table, not chased | candidate causes to test, not to tune: the rise sits where the lean-side width at 20 D already differs (O-34) and where E_props (S5) and O-9 act | Researcher B: accept the corrected statement (open at the time of v1.1) |

**Decided at the review** (31 October 2026, §29.3): O-2, O-15, O-18 and O-26 are closed, the agreement-budget method of §19.5
is accepted with the stalled-state term, and the pending deviations are approved. O-27, the default wall-function form set after
the third cold read, was confirmed before the freeze (`:blended`). The other open items have defaults that let the build
run and are settled at the stage named.

**Added in v1.1** (from the first build, 31 October – 2 November 2026; §29.4): O-30 … O-37 are the known limitations and deferred
items the build left, each with its evidence; O-9, O-24 and O-28 carry the build's measurements. None blocks a v1.1 build: each
has a default the model of record used. Still open for Researcher B at the time of v1.1: O-37 (the corrected G4.7 statement), and
the order of the queued items of O-31.

---

## 23. Nomenclature

| Symbol | Meaning | Unit |
|---|---|---|
| A, B | eddy-dissipation constants (4, 0.5) | 1 |
| A_f, V | face area, control volume (per radian) | m², m³ |
| a_ei | number of atoms of element e in species i | 1 |
| c_p, c_p,i | mixture and species specific heat at constant pressure | J kg⁻¹ K⁻¹ |
| D, R | pipe inner diameter (4.58 mm), radius | m |
| D_ik, D_i^m, D_T,i | binary, mixture-averaged and turbulent diffusivity | m² s⁻¹ |
| f, f_β, f_β* | Darcy friction factor; k-ω functions | 1 |
| G | pressure gradient driving the pipe flow (Stage 1) | Pa m⁻¹ |
| H, W, L_p, t_w | domain height (130 D), width (50 D), pipe length in the domain (10 D), wall thickness (0.88 mm) | m |
| h, h_i | mixture and species enthalpy (including formation) | J kg⁻¹ |
| h_rec, L_rec | bubble height and recirculation length of the lip recirculation (§15.4) | m (reported in mm) |
| j_i | diffusive mass flux of species i | kg m⁻² s⁻¹ |
| k, ω | turbulent kinetic energy, specific dissipation rate | m² s⁻², s⁻¹ |
| L_f | flame length (centerline Z = Z_st) | m (reported in D) |
| M, M_i, W_e | mixture and species molar mass, atomic weight | kg mol⁻¹ |
| ṁ | mass flux through a face (per radian) | kg s⁻¹ |
| P_k | production of k | W m⁻³ |
| p, p_ref | dynamic (gauge) pressure; thermodynamic pressure (101325 Pa) | Pa |
| Pr, Pr_T, Sc_i, Sc_T,i | molecular and turbulent Prandtl and Schmidt numbers | 1 |
| Pe_t | turbulent Péclet number (μ_T/μ) Pr or (μ_T/μ) Sc_i | 1 |
| Q_f, Q_T, Q_vd, q′ | heat release (formation-enthalpy and local-T forms, §15.6), viscous dissipation, heat release per unit length q′(z) = Σ_i V_ij (−Σ_k h_k ω̇_k)_ij/Δz_j | W, W, W m⁻³, W m⁻¹ |
| R′ | molar reaction rate per unit length, R′(z) = Σ_i (r₁ + r₂)_ij V_ij/Δz_j | mol m⁻¹ s⁻¹ (per radian) |
| R | molar gas constant | J mol⁻¹ K⁻¹ |
| r, z, z_exp | radial and axial coordinates; axial distance from the nozzle exit (z − L_p) | m |
| r_j | rate of reaction j | mol m⁻³ s⁻¹ |
| S_ij, Ω_ij | mean strain-rate and rotation tensors | s⁻¹ |
| T, T₀, T_ad | temperature, inlet temperature (292 K), adiabatic flame temperature | K |
| u, v | axial and radial velocity (Favre) | m s⁻¹ |
| U_b, U_cf, U_c | bulk jet velocity (76 m s⁻¹), coflow velocity (0.7), centreline velocity | m s⁻¹ |
| u_τ, y⁺ | friction velocity, wall coordinate | m s⁻¹, 1 |
| x_i, Y_i | mole and mass fraction of species i | 1 |
| Z, Z_st | Bilger mixture fraction, its stoichiometric value | 1 |
| α, β, β*, β₀, β₀*, σ, σ* | k-ω coefficients | 1 |
| Γ | diffusion coefficient of a transported scalar | kg m⁻¹ s⁻¹ |
| δ, d_w | centre-to-centre distance; wall-to-centre distance | m |
| Δτ, CFL | pseudo-time step, CFL number | s, 1 |
| θ_r, θ_h, θ_lim | homotopy parameters (reaction, heat release, limiter) | 1 |
| λ, λ_eff | molecular and effective thermal conductivity | W m⁻¹ K⁻¹ |
| λ_c | growth rate of k in cell c, P_k/(ρk) − β*ω, where positive (the k-growth cap, §12.2) | s⁻¹ |
| μ, μ_T, μ_e | molecular, turbulent and effective viscosity | Pa s |
| μ_n, μ₀ | SER merit (relative residual RMS) after pseudo-step n; at the march's initial state | 1 |
| ν_ij | stoichiometric coefficient of species i in reaction j | 1 |
| ρ | density | kg m⁻³ |
| τ_T | turbulent mixing time of the EDM | s |
| τ_rr, τ_θθ, τ_zz, τ_rz | effective stress components | Pa |
| χ_ω, χ_k | k-ω invariants of §4.3 (both dimensionless) | 1 |
| ω̇_i | mass production rate of species i | kg m⁻³ s⁻¹ |
| ℓ_k, ℓ_ω, ℓ_i | ln k, ln ω, ln Y_i (unknowns) | 1 |


---

## 24. The same model: what "reproduce the reference" means

### 24.1 Two kinds of identity

1. **Model identity (required, complete, by default).** Every physics feature, setting, constant, boundary condition and
   property choice of the reference is reproduced, and each is traced to the documentation page or the model-file node that
   sets it (§25, §28), except the departures decided on 31 October 2026 (decisions 2–6: the simplified geometry, our solver,
   our discretisation, the near-wall treatment, our property sources), each in the deviation register (§25.3). This is
   checkable line by line.
2. **Discretisation identity (not possible, not sought).** The reference is a stabilised linear finite-element solution
   (P1+P1 for the flow, streamline and crosswind diffusion) on its mapped mesh, iterated to about 10⁻³. Ours is a
   finite-volume solution converged to the continuum. Two discrete solutions of one continuum model agree to within the sum of
   their discretisation errors, never bit for bit. The refined COMSOL variant measures the reference's part (§19.4).

So the claim we make is: *the same continuum model, solved independently, agreeing with the reference to within a budget
justified by both solutions' numerical errors and the measured effect of the decided property differences.* It is never a
claim that our code copies COMSOL's software: COMSOL is the verification reference. We read the reference's
documentation and its model file (read-only) to know which physics and settings were used; we implement that physics from
the primary papers.

### 24.2 Documentation consulted

| Document | Pages | What it settles |
|---|---|---|
| `models.cfd.round_jet_burner.pdf` (COMSOL 6.3, 50 pp.) | 1–12 (definition, results, references); 12–50 (build steps) | the interfaces (k-ω: p. 3, p. 13), the EDM form and constants (p. 3 Eq. 2, p. 4), the thermodynamic comparison (Tables 1–2, p. 7), the results (pp. 8–11, Figs. 3–8), the geometry (pp. 13–17), species and reactions (pp. 18–21), the boundary conditions (pp. 21–24), the mesh (pp. 24–26), the solver damping (p. 26), the data files and plot definitions (pp. 38–49) |
| `models.chem.round_jet_burner.pdf` | — | the same document filed under another module (DOMAIN_BRIEF §2); not read separately |
| `round_jet_burner.mph` (read-only) | `dmodel.xml` nodes listed in `docs/reference_model_settings.md` | the default k-ω constants, the wall treatment, Kays–Crawford, the transport-mechanism settings, the EDM settings (regularisation limit), the inlets' turbulence settings, the outlet options, the gravity flag, the mesh distributions, the solver groups and the stored solver log |

### 24.3 What the documentation and the file leave implicit

COMSOL's internal definitions that neither the documentation of this model nor its file states (each an open decision with a
default, §22): f_β and f_β* in the k-ω implementation (O-1), the automatic wall treatment's form (D8; O-27), the mixing-length
limit (O-3), τ_T (O-7), the rate regularisation (O-8), the energy equation's enthalpy-diffusion and dissipation terms (O-9,
O-10), the inlet turbulence conversion (O-11), the fully developed inlet's auxiliary problem (O-12), the isotropic stress term
(O-13), the binary diffusivities of its gas package (decision 6; measured as a budget item), its heat capacities above 300 K
(Table 2 gives two temperatures only; budget item).

### 24.4 The reference's mesh, as measured

The model file is saved compact (no mesh, no solution: `mesh2.mphbin` is 114 bytes); its mesh is regenerated by COMSOL from
the distributions in §28. The re-solve's exported nodes give it (`comsol_reference/README.md`): 12,800 mapped elements;
147,834 degrees of freedom; the pipe 20 radial elements (4:1 toward the wall) and 20 axial (200:1 toward the exit); the
coflow 20 radial (400:1 toward the pipe); downstream 200 axial (250:1 toward the exit); the lip about 20 (12 on the flat, the
rest on the chamfers); at the outlet 20 over the core (4:1 toward the axis), 20 over the wake (4:1) and 20 outside (8:1).
Our M0 reproduces the counts and the pipe, lip and inlet-plane gradings, not the nodes, and keeps the inlet-plane radial
gradings up to the outlet (§9.1).

### 24.5 Version

The model was saved by COMSOL 6.3.0.250. Researcher B
re-solves it on [workstation] (DOMAIN_BRIEF §2, §10); the solve times go in `TIMELOG.md`. Do not modify the `.mph`; describe our
code as an independent implementation.

### 24.6 Agreement targets

The agreement budget of §19.5, with the measured targets of §29.3 R4 as the reference's discretisation error: centerline T
40 K, axial velocity 2 m s⁻¹, mass fractions 0.01, the z of the peak temperature 2 D; on our geometry the stalled state's
iteration error is added and stated.

---

## 25. Model identity checklist and deviation register

Every item of the reference, where it is set, how our code reproduces it, and its status. "Identical" means the same continuum
model; discretisation and solver differences are registered in §25.3. Update the status column as stages land; the Stage-4
gate requires every row to read "identical", "decided deviation" or "open (O-…)" with its measured effect.

### 25.1 Physics, properties, conditions

| # | Item | Reference setting | Source | Ours (stage, function) | Status |
|---|---|---|---|---|---|
| M1 | space dimension | 2D axisymmetric | doc p. 13 | all stages | identical |
| M2 | flow model | weakly compressible RANS, p_ref = 1 atm, no gravity, no swirl | XML `spf/PhysicalModelProperty`, `grav1` disabled | §4.1–4.2, `momentum.jl` | identical |
| M3 | turbulence model | k-ω, Wilcox constants α 13/25, β₀ 9/125, β₀* 9/100, σ = σ* = 1/2 | XML `spf/TurbulenceModelProperty`; doc p. 3 | §4.3, `turbulence.jl` | identical constants; f_β, f_β* open (O-1) |
| M4 | wall treatment | automatic (wall functions in effect: first pipe node at y⁺ ≈ 18) | XML; re-solve | §6.3 wall functions (Reichardt with c_R2 = 1/0.33 from v1.1, Γ_pen = 10⁴ μ) | decided deviation D8 (our wall-function form; review §29.3 R2) |
| M5 | density | ideal gas from the thermodynamic system at 1 atm | XML `chem/mixture`, `tcs/cdm1` | §4.7 | identical |
| M6 | viscosity | 10⁻⁵ Pa s constant | parameters file; doc p. 20 | §5.4 | identical (register R3) |
| M7 | thermal conductivity | 0.1 W m⁻¹ K⁻¹ constant | parameters file; doc p. 20 | §5.4 | identical (register R4) |
| M8 | heat capacity, enthalpy | COMSOL gas package | doc Tables 1–2; XML `heatCapacitySel = Thermodynamics` | NASA (§5.2) | decided deviation D4 (decision 6) |
| M9 | species | 6 mass fractions, N₂ from the mass constraint | XML `tcs`; doc pp. 20–21 | §3.1, §4.4 | identical |
| M10 | diffusion model | Fick, mixture-diffusion correction, mole-fraction gradient | XML `tcs/TransportMechanism`, `AdvancedSettings` | §4.4 | identical form |
| M11 | binary diffusivities | from the gas package (`GasDiffusivitySel = Thermodynamics`) | XML `chem/CO` … | Fuller (§5.3) | decided deviation D5 (decision 6) |
| M12 | turbulent Schmidt and Prandtl numbers | Kays–Crawford (heat and mass) | XML `nirf1` | §4.4, §4.6 | identical intent; form open (O-6) |
| M13 | reactions | 2CO + O₂ ⇒ 2CO₂, 2H₂ + O₂ ⇒ 2H₂O, irreversible | doc pp. 19–20; XML `rch1`, `rch2` | §4.5 | identical |
| M14 | turbulent reaction model | eddy dissipation, A = 4, B = 0.5, infinitely fast | doc pp. 3–4, 20; XML | §4.5 | identical, with a smooth minimum (D6); τ_T open (O-7); the per-reaction product term is the reference's, not S2's total-products form (F4-3) |
| M15 | rate regularisation | on, damping limit 10⁻⁶ | XML | not reproduced | open (O-8), D10 |
| M16 | heat of reaction | from the thermodynamic system | XML `ReactionEnthalpy = Automatic` | in h_i (§4.6) | identical in the continuum |
| M17 | energy equation | heat transfer in fluids, viscous dissipation on | XML `nirf1`, `ht` | §4.6 | identical intent; enthalpy diffusion open (O-9) |
| M18 | fuel inlet | fully developed flow, U_av = 76 m s⁻¹, mole fractions 0.4/0.3/0.3, T₀ | doc pp. 21–23; XML `inl1`, `in1`, `ifl1` | §6.2 with the Stage-1 profile | decided deviation D9 (O-12) |
| M19 | coflow inlet | (0, 0.7 m s⁻¹), I_T 0.01, L_T 0.1 D, Y_O2 0.21 + seeds 10⁻⁵, T₀ | doc pp. 22–23; XML `inl2`, `in2` | §6.2 | identical (O-11 for the k, ω conversion) |
| M20 | outlet | p = 0, normal flow, backflow suppression; outflow for species and heat | doc pp. 22–23; XML `out1`, `ofl1` | §6.6 | identical except backflow suppression (O-14, D11) |
| M21 | walls | no slip, insulated, no flux | XML defaults | §6.3 | identical |
| M22 | axis | axial symmetry | XML `axi1` | §6.4 | identical |
| M23 | geometry | chamfered lip (0.13 mm), slanted outer side (its second coflow inlet), mesh-control lines | doc pp. 13–17; re-solve | rectangle, blocked cells with the square lip of the real nozzle, slip wall | decided deviation D1 (decision 2, §29.3 R3; measured in COMSOL on stalled states, §19.4); the chamfers are register R10 |
| M24 | initial state | air without products (Y_O2 = 0.21, other solved species 0), u = 0, default k, ω, T₀; the seeds enter through the coflow inlet | doc p. 21; XML `init1` | burning initial states (§7.3) | different path; the branch gated by B1–B5; B6 (the reference's path) reported: the coupled march does not start from its rest state, and block sweeps followed by the coupled march reach the record's state from it (2026-11-24, O-35) |
| M25 | radiation, dissociation | none | doc p. 2 (complete oxidation); XML radiation features disabled | none | identical (registers R6, R7) |

### 25.2 Study and solver settings

| # | Item | Reference | Ours | Status |
|---|---|---|---|---|
| S1 | study | stationary | steady (pseudo-time only as a solver device) | identical problem |
| S2 | nonlinear solver | segregated, 4 groups, damping 0.35–0.5, pseudo time stepping with CFL control, lower limits on k, ω, T, ≤ 300 iterations; 112 used | monolithic affine-covariant Newton with PTC/SER (§11–12) | D3 (decision 3): different path, same converged solution, tighter tolerance |
| S3 | linear solver | PARDISO per group | UMFPACK / Pardiso | no effect on the solution |
| S4 | discretisation | linear Lagrange FE, streamline and crosswind stabilisation, mapped mesh of 12,800 elements | cell-centred FV, MAC, upwind1 → van Albada, M0 and M0×2 (Tuesday) | D2 (decision 4) |
| S5 | tolerance | error estimates ≈ 10⁻³ at termination; on our geometry stalled at 2×10⁻³ (burning) and ≈ 7×10⁻³ (cold, doubled mesh) | rtol 10⁻⁸ and the relative residual assertion | tighter (budget item E_refiter, §19.5) |

### 25.3 Deviation register (each needs Researcher B's approval before it stands)

| ID | Deviation | Why | Effect bound | Approved |
|---|---|---|---|---|
| D1 | simplified geometry: rectangle [0, 50 D] × [0, 130 D], pipe wall as blocked cells with the square lip of the real nozzle, lateral slip wall | decision 2; the square lip is the physical geometry (§29.3 R3) | measured in COMSOL (§19.4: about 10 K at the peak, on stalled states); our comparison uses the simplified re-solve | **decision 2, 2026-10-31; review 2026-10-31** |
| D2 | cell-centred FV on a MAC grid instead of stabilised linear FE | decision 4; conservation to round-off; the proven solver stack | our discretisation error by mesh studies; the reference's by its refined variant | **decision 4, 2026-10-31** |
| D3 | monolithic Newton with PTC instead of the segregated solver | decision 3; robustness and tight convergence | none on the converged solution | **decision 3, 2026-10-31** |
| D4 | NASA 9-coefficient thermodynamics instead of COMSOL's gas package | decision 6; the 9-coefficient form (O-15 closed) | E_props of §19.5 (c_p differs by ≤ 1.2 % at 2000 K) | **decision 6, 2026-10-31; form: review 2026-10-31** |
| D5 | Fuller binary diffusivities with a mixture-averaged closure instead of the gas package's diffusivities | decision 6 | E_props (±10 % diffusivity sensitivity) | **decision 6, 2026-10-31** |
| D6 | smooth minimum (n = 32), smooth upwinding, smooth van Albada (its numerator corrected after the third cold read to P_δ(s₋s₊) + ε², §9.3), smooth \|χ\|, and for `WF_FORM = :log` a smooth \|τ_w\| | hazard 2; Newton needs C¹ residuals | the smoothing gates (≤ 0.25 %) | **review 2026-10-31** (the corrected limiter form is the same deviation; noted at the freeze) |
| D7 | logarithmic unknowns for k, ω (all stages) and Y_i (Stages 3–5) instead of lower limits; in Stage 2 the species unknowns are Y_i (§3.6) | hazard 4; species in Y for Stage 2: Researcher B, 31 October 2026 (§29.4, F2-8) | none on the converged first-order solution; at second order Stage 2 reconstructs Y, which allows undershoots of O(ε_lim) (O-32) | **hazard 4 of DOMAIN_BRIEF, 2026-10-31; Stage-2 species in Y, 2026-10-31 22:1x** |
| D8 | near-wall treatment: our wall functions (Reichardt's law with a k-based velocity scale, the ω penalty, the y⁺-insensitive `:blended` form by default, §6.3) instead of COMSOL's automatic wall treatment, whose form is not in our inputs; both run as wall functions in the pipe on these meshes | decision 5's rule (the reference's effective regime); review §29.3 R2 | V0 (G1.8); `WF_FORM = :log` ablation | **decision 5 and review, 2026-10-31**; the default form confirmed (O-27, 31 October; again at the Stage-4 gate) |
| D9 | fuel-inlet profile from our Stage-1 solution instead of COMSOL's fully developed inlet feature | the same physics, solved on the same cells | V0 | **review 2026-10-31** |
| D10 | the reference's rate regularisation not reproduced | its form is not documented in our inputs | `RATE_REG = :damp` sensitivity | **review 2026-10-31** |
| D11 | outlet backflow suppression not reproduced | no backflow expected (the re-solves have none: minimum outlet velocity 0.6 m s⁻¹) | G2.8 | **review 2026-10-31** |
| D12 | the mixing-length limit not reproduced | its form is not documented in our inputs | O-3 | **review 2026-10-31** |
| D13 | inlet trace Y_trace = 10⁻²⁰ instead of exact zeros (O₂, CO₂, H₂O in the fuel) | keeps every logarithmic unknown finite (§3.6) | below round-off on every output | **review 2026-10-31** |

No other deviation is allowed. A simplification found necessary during a stage is added here, with its bound, and the stage
stops until Researcher B approves it.

### 25.4 Register of differences between the reference and flame A (kept: decision 1)

These are not deviations of our model (our model keeps the reference's values); they are the places where the reference
departs from the experiment. Each has a switch so that its effect can be reported; none is applied by default.

| ID | Reference | Flame A (source) | Switch | Report in |
|---|---|---|---|---|
| R1 | coflow Y_O2 = 0.21 by mass | air 0.233 (dry, as O₂/N₂ = 21/79 by mole without argon, which the model does not carry: 0.232918 rounded; the 0.2314 of standard dry air includes argon; Stage-0 gate, F1-1); TNF Table 2: Y_O = 0.2356 including humidity | `COFLOW_O2 = :air` (the planned validation variant) | Stage 5 |
| R2 | seeds of 10⁻⁵ CO, CO₂, H₂, H₂O in the coflow | none (humidity aside) | `COFLOW_SEEDS = :off` | Stages 3, 5 |
| R3 | μ = 10⁻⁵ Pa s (Re 29,363) | ν = 2.083×10⁻⁵ m² s⁻¹ at the exit (Re 16,710), Table 1 | `MU_MODEL = :fuel_value` / `:mixture` | Stages 1, 5 |
| R4 | λ = 0.1 W m⁻¹ K⁻¹ (Pr ≈ 0.10–0.17) | real gas conductivity (≈ 0.025–0.15 W m⁻¹ K⁻¹ from 300 to 2000 K, estimate) | `LAMBDA_MODEL = :mixture` (if built) | Stage 5 |
| R5 | coflow T = 292 K | 290 ± 2 K (scalar experiments), p. 2 | — (O-19) | — |
| R6 | no radiation | radiation present but weak (sootless) | `RADIATION` (if built, O-18) | Stage 5 |
| R7 | complete oxidation, no dissociation | equilibrium near Z_st includes CO, H₂, OH; the data show Y_OH ≈ 2×10⁻³ | `CHEMISTRY` (if built, O-18) | Stage 5 |
| R8 | dry coflow (seeds aside) | X_H2O = 0.012 | — (O-19) | — |
| R9 | coflow 0.7 m s⁻¹ | 0.75 (Sandia) and 0.65 (ETH); 0.70 suggested | — | — |
| R10 | lip chamfered (0.13 mm, 45°) | a plain tube: square lip (§29.3 R3) | none: our geometry has the square lip; the effect is measured COMSOL against COMSOL (§19.4) | Stage 4 (with E_geom) |

---

## 26. Discretisation: finite volumes or finite elements

### 26.1 The options

| | A. Cell-centred FV, MAC (decided) | B. Stabilised P1 FE mirroring the reference |
|---|---|---|
| What it reproduces | the continuum model; agreement limited by the reference's discretisation error | the continuum model and, approximately, the reference's discretisation (P1+P1 with its stabilisation; COMSOL's exact stabilisation terms are internal) |
| Conservation | exact per control volume (mass, elements, enthalpy to round-off) | global only, and only approximately with stabilisation |
| Solver stack | the proven Newton/LU/cache stack | the same stack with FE assembly |
| Positivity | logarithmic unknowns; upwind-biased fluxes | needs stabilisation and limits |
| Cost | our meshes; ~10⁵–10⁶ unknowns | comparable |
| Risk | a residual gap to the reference that is its own discretisation error, explained but not removed | the stabilisation is not documented here, so a "mirror" would still differ |

### 26.2 Decision (decision 4) and why it is the right one here

FV is decided (decision 4) and is the right choice for this problem: the burner's verification hinges on conservation (the
heat release equals complete combustion of the fuel burnt; the elements are conserved; the flame length follows from the
mixture fraction), and FV gives those to round-off; the reference's own discretisation error is measured by its refined
variant instead of by a mirror. A 1D FE mirror (as in the Li-ion Stage 1) is not planned: the pipe flow is not where the
reference's error is concentrated, and COMSOL's stabilisation would not be reproduced.

---

## 27. Verifying with the COMSOL re-solves, and without them

In order of strength:

1. **The re-solves on the simplified geometry** (`comsol_reference/`, Researcher B): the burning state (`simplified_unconverged`)
   and the cold state on the doubled mesh (`simplified_cold_refine2_unconverged`), both stalled and approximate (§19.1,
   §29.3 R4); `simplified_cold` on the original counts was running at the review. No frozen-temperature variant exists
   (Stage 3 has no external target). Exported lines (centerline, radial lines at 0–100 D, the inlet, outlet and side lines)
   and nodal fields. These are the primary verification gates (V0–V11); a gate whose export does not exist reads "not
   available".
2. **The original-geometry re-solves** (`original`, `refine2`, `cold`, converged): the reference's own mesh error
   (`original` − `refine2`, which sets the agreement targets), the effect of decision 2 (COMSOL against COMSOL, E_geom), and the
   converged target `refine2`. The documentation's figures (T_max ≈ 2150 K, Figs. 6–8) are read from figures: low precision;
   never used where an export exists.
3. **Internal consistency, which needs no reference at all:** exact discrete identities (§9.8); manufactured solutions
   (§14.3, §14.4); conservation of mass, elements and enthalpy to round-off (§15.6); switch-off and limit regressions (§14);
   mesh convergence with Richardson estimates (§15.4); smoothing-parameter independence; the Burke–Schumann bound; the Stage-1
   pipe flow against the friction law and the log law.
4. **The flame A data** are validation, not verification: they test the model, not the implementation.

---

## 28. What the reference's documentation and file fix

`docs/reference_model_settings.md` is the complete record (read 31 October 2026); this section is the summary the rest of the
guide relies on.

- **Interfaces:** k-ω turbulent flow (weakly compressible, p_ref 1 atm, no gravity, no swirl, automatic wall treatment,
  Kays–Crawford thermal and mass turbulence models, standard thermal wall function), transport of concentrated species (Fick
  with mixture correction on the mole-fraction gradient, N₂ from the constraint), chemistry (two irreversible reactions, EDM
  A = 4, B = 0.5, infinitely fast, rate regularisation with limit 10⁻⁶; properties from the gas package except μ, λ constant),
  heat transfer in fluids; the Nonisothermal Reacting Flow coupling with viscous dissipation on.
- **k-ω constants stored:** α = 13/25, β₀ = 9/125, β₀* = 9/100, σ_k = σ_ω = 1/2, κ = 0.41, B = 5.2 (defaults, not edited).
- **Boundary conditions:** as §6 and §25.1 (M18–M22).
- **Initial values:** u = 0, p = 0, default k, ω; Y_O2 = 0.21, other solved species 0; T = T₀.
- **Mesh:** mapped quadrilaterals; distributions 20/4, 200/250, 20/400 (reversed), 20/200 (reversed), 20/8, 20/4 on the
  boundaries listed there; 12,800 elements and 147,834 degrees of freedom, as the re-solve measured (§24.4).
- **Solver:** segregated (u–p 0.40, species 0.35, T 0.5, turbulence 0.45), pseudo time stepping with CFL control, lower limits
  on ω, k, T, PARDISO; stored log: 112 segregated iterations, final error estimates 9.7×10⁻⁴, 4.2×10⁻⁴, 1.1×10⁻⁴, 2.6×10⁻⁴,
  688 s on 12 cores (2024 library solve).
- **Data:** the five TNF files with the model name prepended; plotted against the model with z_exp/D on the axis and r/D
  radially (doc pp. 38–49); the velocity comparison uses the LDV `uz` column scaled by U_jet.

**Reading rule.** The documentation's figures are of the original geometry; the re-solves of the simplified geometry are the
targets. The documentation's statement that radiation explains the downstream shift is its opinion; we test it as hypothesis
(5) of §19.2.

**What the file does not contain:** a mesh, a solution, the internal definitions listed in §24.3.

---

## 29. Decisions of 31 October – 2 November 2026

Researcher B decided the following on 31 October 2026 (DOMAIN_BRIEF §4). This section records them and their consequences; where
it disagrees with an earlier section other than §7.6, this section wins (earlier text is kept for the reasoning; the order of
precedence is the preamble's). §29.3 records his review of
the same afternoon and §29.4 his answers at the build gates of 31 October – 2 November; the solution path they decided is §7.6.

### 29.1 The decisions

| # | Decision | Consequence in this guide |
|---|---|---|
| 1 | **What the model reproduces:** the reference's physics and settings. Every modelling choice of the reference that departs from flame A is kept by default and is a named switch whose "off" gives the reference (in the registry of §14 this means: each switch's default value is the reference's choice): Y_O2 = 0.21 by mass in the coflow; constant μ (Re 29,400 against 16,700; 29,363 and 16,711 derived); constant λ; the 10⁻⁵ seeds; no radiation; complete oxidation without dissociation. One validation variant is planned: real air (Y_O2 = 0.233). | §1.2, §14 switch registry, register R1–R9 (§25.4), §19.2 hypotheses, Stage 5 |
| 2 | **Geometry: simplified,** and the reference is re-solved on it: rectangle [0, 50 D] × [0, 130 D]; the pipe wall as blocked cells, r ∈ [D/2, D/2 + 0.88 mm], z ∈ [0, 10 D], no chamfers; coflow inlet at z = 0 for r ∈ [D/2 + t_w, 50 D]; slip wall at r = 50 D. The effect of the simplification is measured inside COMSOL. | §2, §6.5, §9.1, D1, O-20 |
| 3 | **Nonlinear solver:** fully coupled Newton with pseudo-transient continuation (SER), exact sparse AD Jacobian with coloring, sparse direct LU; the templates' affine-covariant damped Newton kernel with a pseudo-time term; pseudo-time plays the role of the CO₂R voltage continuation. | §9.4–9.6, §11, §12, D3 |
| 4 | **Discretisation:** cell-centred finite volumes in integrated form, staggered (MAC) velocities, r-weighted volumes and faces; first-order upwind for bring-up, second-order upwind with the van Albada limiter (smooth) in production. | §4.8, §9.1, §9.3, §26, D2 |
| 5 | **Near-wall treatment:** follow the reference's effective regime; default: integrate k-ω to the wall with Wilcox's ω condition; confirm against the re-solve's wall y⁺; switch to wall functions only if the reference's near-wall cells are not resolved. | §6.3, O-2 (the estimate says they are not resolved: plan both), D8 |
| 6 | **Properties:** NASA polynomials (McBride, Zehe and Gordon, NASA/TP-2002-211556) for c_p, h, s; Fuller–Schettler–Giddings binary diffusivities with a mixture-averaged closure; μ and λ constant as in the reference; the difference from the reference's tables measured and entered in the agreement budget. | §5, §19.5, D4, D5, O-15 |
| 7 | **Builds:** one build with Researcher B at every gate (the model wanted by Tuesday 3 November 2026); then the guide is frozen and three autonomous builds follow; model and effort chosen per build and recorded. | §14 (hard STOPs), CLAUDE.md |
| 8 | **This folder** is a private local git repository; no remote. | CLAUDE.md (commits local only; never push) |

### 29.2 Decisions this guide still needed (summary of §22, as written before the review)

Before Stage 0: O-2 (wall-treatment plan), O-15 (9-coefficient NASA fits), O-18 (which Stage-5 switches to build), and
approval of the deviations still pending (D6, D9–D12) and of the agreement-budget method (§19.5). **All were decided at the
review the same afternoon: §29.3.**

### 29.3 Decisions of 31 October 2026 (review)

Researcher B reviewed the guide (commit `b0654bd`) and the Stage −1 report on the afternoon of 31 October 2026. His decisions
are in `build_history/REVIEW_DECISIONS_2026-10-31.md` and `build_history/REVIEW_INPUTS.md`; the second also carries the
measurements of his COMSOL re-solves (from `comsol_reference/README.md`). Every item is recorded here with its consequence.
**This subsection overrides §29.1–29.2 and every earlier section except §7.6; §7.6 and §29.4 override it (the
order of precedence in the preamble).** The operational sections were updated to
agree with it in the review pass of the same day; earlier reasoning is kept where it explains a choice, and nothing in this
subsection needs to be reconciled by the building agent.

| # | Decision (source) | Consequence in this guide |
|---|---|---|
| R1 | **The jelly roll's rules are adopted, with two relaxations for Tuesday** (REVIEW_INPUTS 1; DECISIONS 8). (a) Values from unopened sources carry "primary source NOT yet opened"; open the result-setting ones first: A and B (S2) and the k-ω constants (S1); the NASA coefficients are already opened. (b) Mesh independence for Tuesday is a Richardson estimate on two meshes; the ≤ 0.25 % criterion applies before the paper. Check at review that the guide has the model-identity checklist and the deviation register. | (a) Already the rule (§8.2); `docs/sources_to_fetch.md` puts S2 and S1 first. The Reichardt constants of the wall functions, now on the model's main path, are re-labelled "primary source NOT yet opened" (rows `wf_c1`, `wf_c2`; S34). (b) G1.4, G2.6, G3.6, G4.5 and G5.1 are the two-level Richardson estimate on M0 and M0×2 (§15.4: E_ours uses p = 1, the p = 2 value reported); the 0.25 % criterion is the pre-paper gate (O-28). Checked: the identity checklist is §25.1–25.2, the deviation register §25.3, the register of the reference's departures from flame A §25.4. |
| R2 | **Near-wall treatment: wall functions** (REVIEW_INPUTS 2; DECISIONS 1, closing O-2). Decision 5's own rule (follow the reference's effective regime) applies: the reference's first node off the pipe's inner wall is 0.0525 mm away, y⁺ ≈ 18 with the Blasius friction velocity, so its automatic wall treatment runs as wall functions. `WALL_TREATMENT = :wallfunction` is the default and the model; `:integrate` becomes a switch for after Tuesday. Production and identity runs use M0 (the reference's counts and gradings) and M0×2 (every count doubled at the same ratio, as COMSOL's `refine2`). The wall-resolved family M1+ and its gates (G1.5, y⁺ ≤ 1) apply only to `:integrate` runs and are deferred. | §6.3 (wall functions first; integration kept as the switch), §9.1 (the mesh family and `data/tables/meshes.csv`), §14 registry and Stage 1–5 tasks and gates, §19.5 (E_wall = 0), §25 (M4, D8), §22 (O-2 closed). **Finding while incorporating it (see the list below the table):** our first unknowns sit at y_P⁺ ≈ 9.2 (M0) and 4.6 (M0×2), half the decision's node values; after the third cold read the default wall-function form is the y⁺-insensitive one, confirmed by Researcher B (O-27). |
| R3 | **The pipe lip is square** (REVIEW_INPUTS 3): the real nozzle's geometry and the only one an orthogonal grid represents. The reference's 0.13 mm chamfers are a departure of the reference, recorded in the register. | Geometry unchanged (decision 2 already had no chamfers); register row R10 (§25.4); explicit convex-edge rules (§6.3); hazard R13 below. |
| R4 | **Verification references and targets for Tuesday** (REVIEW_INPUTS 4; DECISIONS 5, 9). The original geometry's mesh-converged target is `comsol_reference/exports/refine2` (577,194 DOF); `original` minus `refine2` is the reference's own mesh error. Our geometry's reference is `exports/simplified_unconverged`, approximate: COMSOL's turbulence error estimate stalled at 2×10⁻³ at the square lip, and every use of it says so. The agreement targets, measured from the reference's own mesh error, replace the guide's proposals: centerline T within 40 K; axial velocity within 2 m/s; mass fractions within 0.01; peak-temperature position within 2 D. On our geometry the stalled state's uncertainty is added and stated. A converged square-lip reference comes before the paper. | §19.1 (the export behind each target), §19.4 (the reference's measured error), §19.5 (the targets are E_refdisc; the pass rule), the verification gates G1.8, G2.10, G2.12, G4.7, G5.2; G3.7 has no reference (findings below); O-29 (the converged square-lip reference). |
| R5 | **The agreement-budget method of §19.5 is accepted** (a linear sum) with one term changed (DECISIONS 5): on the simplified geometry the reference's iteration error is its stalled turbulence error estimate, 2×10⁻³ for the burning state and about 7×10⁻³ for the cold state on the doubled mesh, stated with every comparison against those states. | §19.5: E_refiter = 2×10⁻³ \|y_ref\| against `simplified_unconverged`, 7×10⁻³ \|y_ref\| against `simplified_cold_refine2_unconverged`, 10⁻³ \|y_ref\| against the converged exports. A stalled error estimate is the size of the last segregated update, not a bound on the distance to the converged state; a fail within the budget plus 2 E_refiter is therefore annotated "inconclusive against a stalled reference" (§19.5), which does not change the pass rule. |
| R6 | **O-15 closed:** the 9-coefficient NASA fits of the cited report replace the "7-coefficient" wording (DECISIONS 2). | D4 (§25.3) and §5.2 unchanged (they already used them); O-15 closed. |
| R7 | **O-18 closed:** Stage 5 builds `COFLOW_O2 = :air` and `MU_MODEL = :fuel_value` only; physical μ and λ, radiation and dissociation are deferred (DECISIONS 3). | §14 registry (the deferred values marked "not built"), §14.7, §19.2 (hypotheses 3 and 5 reported as untested), registers R3, R4, R6, R7. |
| R8 | **Pending deviations approved** (DECISIONS 4): D6 (the smooth forms, each with its gate), D9 (the Stage-1 inlet profile), D10 (rate regularisation not reproduced), D11 (backflow suppression not reproduced), D12 (mixing-length limit not reproduced), D13 (inlet traces of 10⁻²⁰). | §25.3 approved column. |
| R9 | **O-26: a third cold read**, one round, of §6.3, §6.6, §9.3, §9.10, §11.3, the §14 gate tables and this subsection; fix the findings before the freeze (DECISIONS 6). | Done in the review pass: 0 blockers, 10 major, 19 minor (`build_history/audit3_report.md`); what changed is listed below the findings; O-26 closed. |
| R10 | **Every Julia run is on [workstation]** (`ssh [workstation]`), Stage 0 and the tests included (DECISIONS 7). The laptop runs no Julia (it was swapping: 8 of 9 GB of swap in use). Code is written and committed on the laptop and mirrored to the machine for each run; results come back to the repository; caches may stay on the machine with their manifests committed. COMSOL runs on the same machine (16 of its 32 cores while it runs), so a Julia job leaves room for it. | §16.3 (the recipe and `scripts/remote/`), `CLAUDE.md`, §1.5, §9.6, §11.11 (≤ 12 threads while COMSOL runs), §12.5, §13.2, §14.1, §16.2. |
| R11 | **The COMSOL reference is readable by the build** (DECISIONS 9): `comsol_reference/README.md` and `comsol_reference/exports/` at the verification gates (G1.8 and the V-targets of §19: G2.10, G2.12, G4.7, G5.2). The build never runs COMSOL, never reads the scripts or the models, never fits to the exports. Exports, each with its status in the README: `original`, `refine2` (original geometry); `cold` (original geometry, A = 0); `simplified_unconverged` (the burning state on our geometry: stalled, approximate); `simplified_cold_refine2_unconverged` (the cold state on our geometry, doubled mesh: stalled, approximate); `simplified_cold` (the cold state on our geometry, original counts: running at the time of the review). | §19.1, §27, `CLAUDE.md`. Each export file holds r, z, then u, w, p, k, ω, T, the six mass fractions, ρ, μ_T and the two rates; **COMSOL's u is radial and w axial** (ours: u axial, v radial; §17). Read each file's header for its units and the README for the variant's status at the time of the gate. |
| R12 | **The build session:** Claude Opus 5.5 (`claude-opus-5-5`) at effort xhigh, with Researcher B at every gate (DECISIONS 10). | `CLAUDE.md`; §30 records the model and effort per stage. |
| R13 | **Hazard: the square lip's corner flow is the hardest spot** (REVIEW_INPUTS, hazard 1). Within 2 D above the lip the square lip's recirculation is stronger than the chamfered one (most negative axial velocity −5.1 against −1.9 m s⁻¹) and ω peaks about three times higher (1.5×10⁷ against 5.1×10⁶ s⁻¹). COMSOL's segregated solver stalled there; on the doubled mesh it failed in the startup transient (CFL ratio cut from 0.075 to 3.5×10⁻⁴, then the inlet state left the property range). Expect the same; treat the ω condition at a convex 90° corner explicitly; watch the pseudo-time control there; gate Stage 2 on the lip recirculation. | §6.3 (convex lip edges), §12.4 (the lip watch and its ordered response), §15.4 (the lip window, u_min,lip, ω_max,lip), G2.12, V8, §17. |
| R14 | **Hazard: Newton without pseudo-time diverges on this system,** even from a near-converged state: COMSOL's fully coupled finish of the stalled state went from an error estimate of 0.2 to 2×10⁴² in 7 steps, then to negative pressure (REVIEW_INPUTS, hazard 2). This is the evidence for decision 3; the build does not skip pseudo-time. | §12.4 and §17: every solve, also from a cached, prolonged or converged state, starts with a pseudo-time march; the steady solve only ends a march. |
| R15 | **Hazard: "reactions off" is A = 0 in the rate** (REVIEW_INPUTS, hazard 3): deactivating the reactions is not a clean switch in COMSOL, and the reference's cold run uses A = 0. Our `REACTIONS = :off` is the reacting code path with the rate multiplied by zero, not a separate path. | §4.5, §14 registry, G3.1 (the bit-identical regression then tests exactly this path). |
| R16 | **Measurements for the gates** (REVIEW_INPUTS table; `comsol_reference/README.md`): peak T 2153.1 K at 61.4 D (`original`), 2163.7 K at 62.4 D (`refine2`), 2143.6 K (`simplified_unconverged`); pipe-exit centerline velocity 90.9 m s⁻¹ = 1.196 U_b (`original`; the 1/7 power law gives 1.22); heat release 10.14 kW (`refine2`: the fuel's 9.71 kW plus the seeds entering through both coflow inlets of the original geometry, ≈ 0.4 kW); on our geometry ≈ 9.71 + 0.18 = 9.89 kW if the seeds burn (one coflow inlet); cold jet centerline axial velocity 31.2 m s⁻¹ at 20 D and 10.4 m s⁻¹ at 50 D, T within 0.8 K of T₀ (`cold`); the reference's mesh error (`original` against `refine2`): centerline T 33 K max (RMS 20 K), w 2.0 m s⁻¹ max, Y_i 0.006. | §19.1 and §19.4 (reference values), B3 and G4.4 (9.89 kW expected), G1.6 and G1.8 (U_c/U_b), §14.6 expected behaviour; O-25 closed (the slanted side of the original geometry is its second coflow inlet). |

**Findings while incorporating the review** (the guide writer's, recorded so that nobody has to rediscover them; none
changes a decision):

1. **Our wall cells sit lower than the decision's y⁺.** The y⁺ ≈ 18 (M0) and ≈ 9 (M0×2) of R2 are at COMSOL's first node, one
   element from the wall. Our first unknowns are at the cell centre, half a cell from the wall: y_P⁺ ≈ 9.2 on M0 and ≈ 4.6 on
   M0×2 (§9.1 table; derived with u_τ = 4.17 m s⁻¹). Reichardt's law (τ_w) is valid at both. The ω target and the wall-cell
   production of §6.3 are log-layer forms whose error grows below y⁺ ≈ 11, and the M0 → M0×2 difference therefore contains a
   wall-model change as well as discretisation error (so does the reference's own `original` → `refine2` difference). After
   the third cold read the default is the y⁺-insensitive form (`WF_FORM = :blended`), the reviewed one a sensitivity
   (`:log`); Researcher B confirmed it before the freeze (O-27).
2. **The reference's mesh is not a tensor product above the pipe.** Its exported nodes (README) show the outlet distributed as
   20 elements over the core (4:1 toward the axis), 20 over the wake (4:1) and 20 outside (8:1), blended by the mapping from
   the inlet-plane distributions; our M0 keeps the inlet-plane gradings at every z. M0 matches the element count (12,800) and
   the pipe, lip and inlet-plane gradings, where the wall functions and the flame anchor are; the far-field radial
   distribution differs. That is our discretisation, measured by M0 → M0×2, not a deviation of the model (§9.1).
3. **No COMSOL variant at frozen temperature exists**, so Stage 3 has no external verification target: G3.7 reads "not
   available" and Stage 3 rests on its internal gates.
4. **`refine2`'s 10.14 kW is not comparable with our geometry:** it includes the seeds of the slanted second coflow inlet. On our
   geometry the expectation is 9.706 kW for the fuel plus at most 0.18 kW for the seeds (B3, G4.4: Q_f/(ṁ_jet LHV) ≤ 1.02).
5. **COMSOL's velocity names are the reverse of ours** (R11): u radial, w axial in the exports.

**The third cold read** (R9; one round, 31 October 2026; `build_history/audit3_report.md`): 0 blockers, 10 major, 19 minor.
What it changed in this guide:

- §9.3: the smooth van Albada numerator is P_δ(s₋s₊) + ε² with a sharp positive part (δ = ε/100, row `limiter_delta`); the
  first form was first order wherever |slope| ≲ ε and would have failed G2.2; the MMS uses its own ε scale.
- §6.3: the y⁺-insensitive wall-function form is the default (`WF_FORM = :blended`; the reviewed log form is `:log`, with a
  smooth |τ_w|); what P_wf replaces is stated; γ_c and Ω_c at wall-function corners are defined; the half-wall faces at the
  lip edges are split for the shear only, so no no-slip gradient times μ_T acts on a wall.
- §14 registry: `REACTIONS` and `ENERGY` are required keys of every run file (no silent cold or frozen default); every other
  default is the reference's choice.
- Gates: G2.12 is pass/fail only on the existence of the recirculation (values reported; the near field is not gated, as in
  G2.10), and so is V8 in G4.7; ω_max,lip excludes the wall cells and is reported only; the bit-for-bit regressions run on M0
  with UMFPACK under identical solver settings (recorded in the manifest); the 2D MMS treats the block's faces as
  prescribed-velocity faces; E_props has its run (`diff_scale`); G0.3, G1.8, G2.1, G4.6 and the backflow check made
  evaluable; the trace floor is a fraction to the boundary and `ell_stop` = −550 lies above it.
- §15.4 and §7.3: M0 and M0×2 are not nested; the two-level estimate uses the smallest local ratio (1.90), and prolongation
  is by overlap.
- Not adopted: making M0×2 an exact bisection of M0 (finding 25): COMSOL's `refine2` doubles the counts of each distribution
  at the same ratio (`comsol_reference/README.md`), which is what M0×2 does; the two consequences the finding names (the ratio
  in the estimate, the prolongation) are fixed instead.

### 29.4 Decisions of 31 October – 2 November 2026 (build gates)

The first build (Claude Opus 5.5 at effort xhigh, 31 October 17:30 – 2 November 13:10 EST, every Julia run on [workstation]) stopped
at every stage gate; Researcher B answered each stop. His answers are below verbatim, each with the recommendations he approved
(the operator's: Claude Code in Researcher B's session), as recorded in `build_history/BUILD_DIALOGUE.md` and the resume prompts
`build_history/build_prompt_stage1.md` … `stage5.md`, and with what each decided for the guide. **This subsection overrides
§29.3 and every earlier section except §7.6, which holds the path's values (the order of precedence in the preamble).** The operational sections were updated to agree with it in the v1.1 revision
(2 November 2026), and §7.6 states the path it decided, stage by stage; nothing here needs to be reconciled by a building
agent. The table is a record: an approval "for Stages 3 and 4" or "for Stage 4" is the permission the first build ran under,
and a procedure of that build (the restart on the plain path, the checkpoints, the Tuesday scope) is history; the path a v1.1
build follows, with the CFL₀ and the devices of each stage, is §7.6. §29.3 R1's relabelling of `wf_c1` and `wf_c2` as "NOT yet
opened" is superseded: S34 was opened on 1 November (`wf_c1` verified; `wf_c2`, §6.3). Every change, with its finding, class and effect on
the converged state, is in `build_history/GUIDE_V1_1_CHANGES.md`.

| # | Researcher B's answer (verbatim; date) | What it decided | Where in this guide |
|---|---|---|---|
| G0 | "For the data, yes as long as provenance is recorded. I will get the source pdfs later. I approve your recommendations" (Stage-0 gate, 31 October, 18:44) | The build's data additions stand, each with its provenance in `data/`: `T_ref_formation` (verified), `Y_O2_air` = 0.233 recorded as **derived** (O₂/N₂ = 21/79 by mole without argon, with the model's molar masses: 0.232918 rounded; the 0.2314 of standard dry air includes argon), `cp_ratio_gl_n`, `species_elements.csv`, `reactions.csv`. The build may update §30 at each stop, and only §30; findings against the rest go to `BUILD_DIALOGUE.md`. G0.8's check of the folder-root COMSOL copies is the operator's (identical). Values from unopened sources keep "NOT yet opened" until Researcher B supplies the PDFs. Other users' Julia processes on [workstation] are left alone | §4.5, §5.5, §8.1, §8.2, §14 rule 4, G0.8, R1, §16.3 (F0-2, F0-3, F0-9, F0-11, F1-1) |
| G1 | "approve 1–5" (Stage-1 gate, 31 October) | (1) The momentum face viscosity stays the arithmetic mean for every production run; the harmonic mean is a switch, run at Stage 2 as a reported sensitivity on M0, never chosen by agreement with a target (F1-4). (2) Γ_pen = 10⁴ μ is the default (F1-5); G1.5w compares 10⁴ with 10⁵ μ; Stage 1 re-run and the inlet profiles regenerated. (3) The Stage-1 failures are accepted as diagnosed: G1.6, G1.4 (no three-level convergence, O-28) and the M0×4 march, which reaches the state only with the recorded numerics overrides (F1-3); F1-2's corrected unit test stands. (4) Stage 2 approved. (5) A 1D wall-resolved check (`:integrate`, 1D pipe only, first cell at y⁺ ≤ 1, ≥ 2 refinements) that reports f, B, U_c/U_b and the k, ω profiles and changes neither the 2D model nor the inlet profile | §6.3, §7.3, §14.3 tasks 2, 4, 5, 7 and G1.4–G1.6, G1.8, §14 registry, O-30 |
| G2a | "Yes, I agree let's stop and do species in Y instead" (Stage 2 stopped by the operator, 31 October, 22:11) | Stage 2's species unknowns are Y (`SPECIES_VAR = :y`), ℓ from Stage 3 on; only the species change (ℓ_k, ℓ_ω stay); the residual stays smooth, intermediate iterates may hold small negative Y, with density and transport defined there; a step guard in Y replaces the ℓ rule; the reconstruction works in the unknown (Y); G2.9 in Y; identities (b) and (d) to 10⁻¹² in the Y form. Stage 3 unchanged (its start is built from the mixture fraction). Restart from the guide's plain path, F2-5's outlet split kept (a flaw of the outlet flux, not a path device), the other devices added back one at a time, each recorded; a checkpoint at 00:30 | §3.1, §3.6, §9.3, §9.10, §14.4, G2.9, D7 (F2-8, F2-5) |
| G2 | "Yes you can push, and I agree with the recommendations." (Stage-2 gate, 1 November) | (1) The negative Y at second order (F2-9, \|Y\| ≤ 2×10⁻⁴) accepted for Tuesday; G2.9 and G2.7 (ε_lim) accepted as diagnosed; ε_lim = 10⁻⁴ for Y queued before the paper, not changed (O-32). (2) `F_BETA = :off` accepted as not converged (a reported ablation; F2-10, O-33). (3) Path devices 1–5 (per-cell Δτ factors, the k-growth cap, `max_iter_ptc` 40, CFL₀ 100, the steady solve after a stagnated march) approved for Stages 3 and 4, with the condition: if a march stagnates far from the solution and device 5 fails, first make the k-growth cap relax as the march converges, record it, and only then consider anything new. (4) Stage 3 approved. (5) The lip metric fixed (L_rec read 0.000 mm) and recomputed from the cached states. (6) For Tuesday: M0 to each gate first, M0×2 only for each stage's final state, ungated ablations deferred, every gated item kept (a schedule rule: a v1.1 build runs every task). "Push" is the operator's push of the repository | §7.3, §7.4, §12.2–12.4, §14 registry, §15.4 (L_rec, h_rec), G2.7, G2.9, O-32, O-33 |
| G3 | "Yes, I approve and you can push." (Stage-3 gate, 1 November) | (1) F3-2 … F3-5 (first-order start from small CFL₀, the Y-equivalent weights, the mass-flux merit, the cap's relaxation, the easy-step CFL growth) and the final polish in the guide's weights approved for Stage 4, with Stage 2's condition (adjust the existing devices, F3-4's relaxation first, before adding one; add one at a time, recording the run that needed it). (2) The lip is compared with the reference by the bubble height only: the reference's −5 m s⁻¹ is a corner oscillation of the normal velocity at the lip-top nodes, not the slip velocity (F3-6 corrected); u_min,lip and L_rec are reported without a reference number. (3) The 5 % two-mesh estimate at 50 D accepted for Tuesday as an error band on every 50 D comparison; the far-field radial grading deferred (O-34). (4) Stage 4 approved, with a 23:00 checkpoint; the provenance of S2, S11, S19 and S34 to be opened and recorded; a time-to-solution summary | §7.3, §7.4, §11.3, §12.2, §12.3, §14.5, §14.6, §15.4, §19.1 V8, §8.3, O-34 |
| G4 | "I approve, and you can push. Go ahead" (Stage-4 gate, 2 November) | (1) The lip hot spot (F4-5) accepted as diagnosed for Tuesday; T_max (2840 K on M0, 2882 K on M0×2) is not mesh-converged and never called "not a mesh artifact" without that qualification; the paper's temperature metric is the centerline T peak and its position, T_max a localized feature (location, both mesh values, not converged); the blended wall function stays (O-27); queued after Tuesday, not run: `WF_FORM = :log` at the lip top only, O-9, opening S5 (O-31). (2) G4.7 accepted as reported: the far-field excess beyond 70 D a stated discrepancy, the 20 D lean side the deferred radial grading. **Correction at Stage 5:** that excess is against the stalled reference only; the discrepancy common to every reference state is the rise at 25–50 D; the acceptance rested on the wrong placement and is open again as O-37. (3) The overnight changes approved and recorded as findings for v1.1: F3-5 grows the CFL on easy steps only when the merit did not rise (F4-7); F2-6 also takes its per-cell cuts from the Newton correction at the rejected iterate (F4-8); the reuse check exempts `src/ptc.jl`, G4.2 re-checking every reused state (F4-9). F4-1: Reichardt's 3.0 kept for Tuesday, **1/0.33 with the v1.1 re-solve**. (4) Stage 5 approved in a shortened form, from the caches, no new solve: G5.1 in its Tuesday form, G5.2 from G4.7, validation against flame A at the reference coflow on M0×2 with the M0 band, F_BETA = :off reported as a test of hypothesis (2), the other switches and the three-level study deferred; every field map in the lab ramp | §6.3 (c_R2), §7.5 B4, §12.2, §12.3, §13.5, §14.6 (G4.3, G4.6, G4.7), §14.7, §15.4, §15.7, §19.6, O-31, O-34, O-37 |
| V | "Yes both sound good" and "Let's start the v1.1 write now." (2 November, after the Stage-5 stop) | The headless v1.1 revision, reviewed by the operator before Researcher B sees it; the `guide-v1.1` tag waits for Researcher B's approval | this revision; the header; §30's last line |

**Consequences that the table implies and the operational sections carry:**

- **The model of record and v1.1 differ in one physical input:** Reichardt's c_R2 (3.0 in the model of record, 1/0.33 in
  v1.1; F4-1). Row `wf_c2` of `data/parameters.csv` is changed, at Researcher B's instruction, when the re-solve is started (not by
  a building agent on its own); until then a build from v1.1 that reads 3.0 reproduces the model of record, and one that reads
  3.0303 is the v1.1 model, with its inlet profiles regenerated by Stage 1 (§6.3). Every other change of v1.1 is a clarification, a
  path device that cannot change a converged state, or already in the model of record (Γ_pen = 10⁴ μ, the outlet split, the Y
  species of Stage 2).
- **Gates the model of record failed stay failed in §30** (G1.4 three-level, G1.5 C_w, G1.6, the M0×4 march, G2.4, G2.7, G2.9,
  G4.2's three items, B4, G4.6, G4.7's seven items). v1.1 states for each what was measured, what the gate now asks and why
  (§14). Two gates now ask less than v1.0 did: G1.5's C_w item is reported, not pass/fail (v1.0's 0.1 % needs a first centre
  near y⁺ 0.03), and G4.2's enthalpy closure no longer applies to `ENTHALPY_DIFFUSION = :off`, which is non-conservative by
  design (its defect is reported). Neither change alters a result of the model of record, which keeps its failures in §30.
- **The reference's nodal lip value of §29.3 R13** (−5.1 m s⁻¹ in the square-lip state) is the corner oscillation of G3 (2), not
  a flow value; R13's hazard (the corner flow is the hardest spot) stands.
- **The repository has a private remote** (GitHub, since 1 November): the operator pushes it at Researcher B's request; the
  building agent never pushes (decision 8 of §29.1 otherwise stands).

---

## 30. Stage status and gate results

Updated at every STOP gate by the build agent (with the date, the gate table and the review page), and reviewed by Researcher B.
Code, drivers and review pages are named here as they are created.

**Stage −1 (guide writing, 31 October 2026): complete.** Two cold-read audits by fresh agents given only the guide and
`data/` (round 1: 2 blockers, 10 major, 43 minor; round 2: 0 blockers, 8 major, 37 minor); every finding fixed; reports in
`build_history/audit1_report.md`, `audit2_report.md`; narrative in `build_history/BUILD_NARRATIVE.md`.

**Guide review (31 October 2026, afternoon): incorporated.** Researcher B's decisions are §29.3; the operational sections were
updated to agree with them (review pass, Claude Opus 5.5). Third cold read (O-26, one round, §6.3, §6.6, §9.3, §9.10, §11.3,
the §14 gate tables and §29.3): 0 blockers, 10 major, 19 minor; 28 fixed, 1 not adopted with its consequences fixed (§29.3,
after the findings). Researcher B confirmed O-27, the default wall-function form set after this audit, and the guide
was frozen as v1.0 (tag `guide-v1.0`, 31 October 2026). The other open decisions are settled at the stage named in §22; none blocks Stage 0. The build session: Claude Opus 5.5 at effort xhigh,
every Julia run on [workstation], Researcher B at every gate.

**Stage 0 (data, properties, mesh, state relations; 31 October 2026, 17:30–18:15; approved by Researcher B 18:44):
complete.** Build agent Claude Opus 5.5 (`claude-opus-5-5`), effort xhigh; every Julia run on [workstation] (Julia 1.12.6 in
WSL). Run of record `s0_all_default_20261031-1848` (commit 2925b29, after the gate's data relabelling; 22 s, 4 threads);
tests `build_history/tests/test_20261031-184708.log` (542 passed). Gates G0.1–G0.8 all pass (77 items, 0 fail;
`docs/stage0/gates.md`, review page `docs/stage0/review.html`): the 69 derived quantities agree to 8×10⁻¹⁴ relative; AD of
h equals c_p to 8×10⁻¹⁵; the NASA intervals jump at 1000 K by 2×10⁻¹⁰–3.8×10⁻⁹ (c_p) and 1.3×10⁻¹⁰–1.6×10⁻⁹ (h);
T_ad(Z_st) = 2242.0345 K (NASA) and 2233.32 K with `PROPS_CP = :comsol_ratio` (−8.7 K); Z_st = 0.274759 (reference),
0.295954 (air), 0.29295 from the TNF Table 2 (stated 0.295); meshes M0 12,800, M0×2 51,200, M0×4 204,800, M1 41,856,
T12x16 180 fluid cells, volumes exact to 2×10⁻¹⁶, wall-cell y_P⁺ 9.24 (M0) and 4.64 (M0×2), smallest local M0 → M0×2
ratio 1.8986, largest aspect ratio 1.2×10³; unknowns 127,760 / 511,520 (Stages 2–3) and 140,560 / 562,720 (Stage 4) on
M0 / M0×2; the flame A data read back exactly (5,650 values against the TNF originals); the folder root's COMSOL copies
equal the originals (the operator's check, outside the build's read scope). Data added, provenance in `data/`: rows
`T_ref_formation` (verified), `Y_O2_air` (derived: O₂/N₂ = 21/79 by mole, rounded to 0.233), `cp_ratio_gl_n` (guide
choice); tables `species_elements.csv`, `reactions.csv` (124 rows: 28 verified, 13 reference settings, 3 derived, 21 not
yet opened, 58 guide choices, 1 decision). Findings F0-1 … F0-12 and F1-1 in `build_history/BUILD_DIALOGUE.md`.

**Stage 1 (fully developed turbulent pipe flow, 1D, k-ω with wall functions; 31 October 2026, 18:45–19:20; reviewed by
Researcher B, re-run 20:11 with his decisions): complete.** Same agent and machine. Run of record `s1_all_default_20261031-2011`
(commit 5abdf5d; 24 cases, 43 s, 4 threads); tests `build_history/tests/test_20261031-200802.log` (596 passed). 126 gate items
(`docs/stage1/gates.md`, review page `docs/stage1/review.html`). Pass: G1.1, G1.2 (≤ 10⁻¹⁴ in every converged case), G1.3 (MMS
order 1.94 uniform, 2.01 graded), G1.5w with Γ_pen = 10⁴ μ (the default since the Stage-1 gate, F1-5: 10⁴ → 10⁵ μ changes f by
0.015–0.025 %), G1.8 (V0: M0×2 centreline 92.67 m s⁻¹ against `refine2` 90.81 m s⁻¹, budget 2.43 m s⁻¹), G1.9, the AD check and
the persistent LU. **Accepted as diagnosed at the Stage-1 gate:** G1.6 (f +15 % on M0, +10 % on M0×2, −7.8 % on M0×4 against
Blasius: the arithmetic momentum face viscosity across the buffer layer, F1-4, kept for production with the harmonic mean a
reported Stage-2 sensitivity; a wall-function family that does not converge, F1-6), G1.4 (no three-level order, O-28), and the
M0×4 march (reaches the state only with the recorded numerics overrides, F1-3). The 1D wall-resolved check added at the gate
(`WALL_TREATMENT = :integrate`, reports only): f −4.1 %, −1.5 %, +0.2 % against Blasius on lines with first centres at y⁺ 0.69,
0.35, 0.18 (extrapolated ≈ +4 %), B 5.6–5.2; G1.5's C_w test fails (1.9 %, 1.0 %; F2-3). Inlet profiles `data/inlet_profiles/`
regenerated with Γ_pen = 10⁴ μ. Findings F1-1 … F1-7, F2-1 … F2-3 in `build_history/BUILD_DIALOGUE.md`.

**Stage 2 (the cold jet, 2D; 31 October 2026, 19:48 – 1 November 2026, 08:47 EST; at its STOP gate): built, with
failures to review.** Same agent and machine. Run of record `s2_all_default_20261101-0743` (commit ed59c38; 16 cases, 15
converged; 3830 s with the earlier runs' converged states reused under a src/data/switch/numerics check); tests
`build_history/tests/test_20261101-004150.log` (656 passed). 181 gate items (`docs/stage2/gates.md`, review page
`docs/stage2/review.html`), 16 FAIL. **Decisions taken on the way:** species unknowns in Y for Stage 2 (Researcher B, 31 October
22:1x; `SPECIES_VAR = :y`, ℓ from Stage 3 on; F2-8); the outlet's convective flux of k, ω, Y as a smooth flux split (F2-5). **Path
devices** (each added when a run showed it was needed; none changes a converged state): per-cell Δτ factors (F2-6), the cap
Δτ_c ≤ τ/λ_c for the k growth rate (F2-6b), `max_iter_ptc` 40 and CFL₀ = 100 (F1-3's), and the §12.4 steady solve after a
stagnated march; the θ_lim ladder of §7.4 step 3 was built and not needed (the earlier `:vanalbada` failures were a driver bug:
the `:upwind1` Jacobian pattern reused). **Pass:** G2.1 (2.6×10⁻¹⁶, 1.4×10⁻¹⁶, 3.8×10⁻¹⁹ on M0), G2.3 (tests), G2.5 (5.6×10⁻¹⁰,
6.9×10⁻¹⁴), G2.8, G2.10 (against `simplified_cold_refine2_unconverged`, an approximate reference stalled at a turbulence error
estimate of 7×10⁻³, E_refiter = 7×10⁻³ |y_ref| in every budget: all 21 gated line-quantities beyond 20 D within the §19.5 budget,
the tightest Y_CO at ratios 0.997 and 0.999), G2.12 (u_min,lip −1.71 and −1.45 m s⁻¹ on M0 and M0×2, negative in the reference),
balances ≤ 4×10⁻¹⁶ in every converged state. **Fail:** G2.9 (negative mass fractions up to −1.9×10⁻⁴ at the outer jet edge in
every `:vanalbada` state: the limiter's ε for Y; F2-9), G2.7 on ε_lim (ṁ_e 0.41 %; F2-9), G2.4 (F_BETA = :off did not converge
by either continuation, a drifting mode behind the outer lip corner, F2-10; a round-off REL_RES_TOL miss). **Not available:**
G2.2 (2D MMS not built), the Pardiso benchmark. **Reported:** G2.6 two-level E_ours u_c(20 D) 0.9 %, u_c(50 D) 2.0 %, Z_c(50 D)
4.7 %, r_½ 1.3 %, ṁ_e 12 %, u_min,lip 20 % (O-28 far off); G2.11 B 5.63, z₀ 6.7 D, S 0.074 (reference 5.47, 8.3 D, 0.074); the
harmonic face mean (inlet U_c −0.19 %, axis k −7.1 %, near field |Δu| ≤ 0.65 m s⁻¹, lip k −0.5 %; far field r_½ +4.6 %, ṁ_e
−20 %); UMFPACK on M0×2 73 s per factorisation. Findings F2-4 … F2-10 in `build_history/BUILD_DIALOGUE.md`.
**Reviewed (Researcher B, 1 November 2026):** G2.9 and G2.7 (ε_lim) accepted as diagnosed for Tuesday (ε_lim = 10⁻⁴ for Y queued
for before the paper, not changed); F_BETA = :off accepted as not converged; path devices 1–5 approved for Stages 3 and 4 (with
the condition on the k-growth cap of F2-6b); the lip metric fixed and recomputed from the cached states (run
`s2_all_postlip_20261101-0934`, post-processing only): recirculation length 0.595 and 0.581 mm, bubble height 0.680 and
0.688 mm on M0 and M0×2 (u_min,lip −1.708 and −1.446 m s⁻¹; the reference's bubble height 0.857 mm, stalled at 7×10⁻³).

**Stage 3 (eddy-dissipation reactions at frozen temperature; 1 November 2026, 09:30 – 15:40 EST; at its STOP gate): built, all
gates pass or are reported.** Same agent and machine. Run of record `s3_all_default_20261101-1431` (commit 88c95ba; 6 cases:
M0 `:upwind1`, M0/default, n64, n16, M0×2 `:upwind1`, M0×2/default; 4151 s with the earlier runs' converged states reused under
the src/data/switch/numerics check); tests `build_history/tests/test_20261101-111952.log` (1282 passed). 61 gate items plus
G3.1's three (`docs/stage3/gates.md`, review page `docs/stage3/review.html`), 0 FAIL. **Path** (each recorded with the run that
showed it was needed; none changes a converged state): the guide's direct second-order march from the Burke–Schumann state
(§7.3) failed its first step at every CFL. It failed for two reasons: the second-order ln Y faces across the sheet's 40-decade
trace jump couple each trace to its neighbours' fluxes, and the Burke–Schumann products raise ρ by 14–20 % at frozen T. So
the march starts at first order from CFL₀ 0.01 (F3-2) and then jumps to `:vanalbada` at CFL₀ 10 (§7.4; the jump succeeded
directly on both meshes). Further devices: F2-4's trace map (back), the kernel's Y-equivalent species weights (F3-1), the SER
merit's species rows on the mass-flux scale (F3-3, `MERIT_SCALE`), the k-growth cap relaxed with the merit (F3-4, Researcher B's
condition; built and run alone first: it binds in no cell at small CFL), and the CFL doubled on easy pseudo-steps (F3-5,
`CFL_GROWTH`). Every converged state is polished in §11.3's own weights before REL_RES_TOL is measured. M0×2 starts from its own
Stage-2 state (§14.5 task 3). **Pass:** G3.1 (bit for bit; Pardiso not available); G3.2 (balances ≤ 4×10⁻¹⁶, identity (d)
5×10⁻¹⁹, REL_RES_TOL); G3.3 B1 (z_b at the first cell above the lip: 0.007 D, 0.003 D; the Y_CO2 maximum at r = 2.38, 2.35 mm)
and B2 (3.6–4.2×10⁻⁸ kg s⁻¹ of fuel out); G3.4; G3.5 (n = 32 → 64: 1.8×10⁻⁵). **Reported:** G3.6 two-level E_ours Y_CO2,c 0.15 % (20 D),
5.0 % (50 D), L_f 0.50 %, u_c(20 D) 0.82 %, bubble height 0.10 %, u_min,lip 19 % (O-28 far off at 50 D); L_f 22.5–22.6 D; Q_f
9881 W; the AD spot check's worst column is central-difference round-off on a trace (shown by h). **Not available:** G3.7 (no
frozen-T re-solve). **Deferred:** G3.8 (Stage-2 gate, item 6). **Lip (F3-6, corrected at the Stage-3 gate):** the reference's −5.05
(cold) and −5.14 m s⁻¹ (burning) are a sign-alternating, decaying oscillation of the normal velocity w at the lip-top nodes next to
the inner corner (+44.1, −5.14, +1.51, −0.37, +0.10 m s⁻¹ from the corner node; the same at the outer corner), not a flow value and
not the slip velocity (the radial u, −4.8 m s⁻¹ at that node); values from our first cell-centre height still lie in the first
element layer beside it, and ours moves 19 % from M0 to M0×2, so u_min,lip and L_rec are not compared with the reference. The lip
is compared by its bubble height: ours 0.686 and 0.685 mm (M0, M0×2; 0.680 and 0.688 mm cold in Stage 2) against 0.873 mm (cold
refine2, stalled at 7×10⁻³) and 0.976 mm (burning, stalled at 2×10⁻³), 21–22 % and 30 % lower, far outside the stalled-state budget
terms. **Reviewed (Researcher B, 1 November 2026):** F3-2 … F3-5 and the polish approved for Stage 4; the 5 % two-mesh estimate at
50 D accepted for Tuesday (an error band on every 50 D comparison); far-field radial grading deferred. Findings F3-1 … F3-6 in
`build_history/BUILD_DIALOGUE.md`.

**Stage 4 (heat release and variable density, the full model; 1 November 2026, 17:01 EST – 2 November, 07:53 EST; at its
STOP gate): built, with failures to review.** Same agent and machine. Run of record `s4_all_final_20261102-0654` (commit 1e2d822; every converged
state reused under the parameter-value check); tests `build_history/tests/test_20261102-021238.log` (1297 passed). 346 gate items
(`docs/stage4/gates.md`, review page `docs/stage4/review.html`), 52 FAIL. **Built:** the energy equation in total-enthalpy
form with T the unknown (§4.6, §9.3; `ENERGY = :solve`), the heat-release homotopy θ_h, the T step guard, the energy audit.
**Found on the way:** F4-4, UMFPACK's automatic strategy chose its symmetric mode for the Stage-4 matrix (fill beyond 60 GB),
so the unsymmetric strategy is forced (14 s per M0 factorization); F3-5 adjusted twice (θ ≤ 0.1 counts as easy; an easy step
forces CFL growth only if the merit did not rise); F2-6 adjusted (on a rejection, the per-cell factors also from the rejected iterate). **Path:** M0 by Stage 3's path (first order from the Stage-3 state, then the
jump to second order); converged 19:42, before the 23:00 checkpoint. B5 (θ_h from T₀, nine rungs) lands on the same state.
M0×2 by the march from its own Stage-3 state (8.8 h over four runs; F3-5 and F2-6 adjusted on the way, both path devices); the prolonged start (§7.3) stalled in its first step, as at Stage 3.
**Pass:** G4.1 (identity (c) 7×10⁻¹⁶; `ENERGY = :frozen` bit-identical to the Stage-3 code; the energy rows at T ≡ T₀ the exact
combination of the species and continuity rows, 7.8×10⁻¹⁵), B1, B2, B3 (Q_f/(ṁ LHV) = 1.018), B5, G4.5 smoothing (every key
output within 10⁻⁴). Balances of mass, elements and total enthalpy ≤ 10⁻¹⁵ in every converged state. **Fail:** B4 and G4.6,
F4-5: T_max 2840 K (T_ad 2242 K) in the laminar recirculation above the lip, where H₂ diffuses in faster than heat leaves. It is
molecular (binary diffusivities × 1.1 → 3005 K; smoothing no effect), and the wall-function form decides whether the
recirculation is laminar (`WF_FORM = :log`: μ_T/μ 0.3–0.4 there, T_max 2377 K). G4.2: round-off misses of REL_RES_TOL in three
continuations, and the enthalpy audit of `ENTHALPY_DIFFUSION = :off` (non-conservative by design). G4.7 (against simplified_unconverged, stalled at ≈ 2×10⁻³, with E_ours, E_props and E_smooth in every budget): 18 of 25 items pass, every velocity line and the position of the centreline T peak (60.26 D against 59.74 D, budget 3.6 D) among them; T fails on the centreline beyond 70 D (ours 60–75 K hotter in the decay, 1.33×), at 20 D on the lean side (3.1×) with CO, O₂, CO₂ there (1.2–1.4×), and at 50 D (1.36×); against refine2 (converged, original geometry) only the centreline T (1.34×) and CO (1.28×) and the 20 D T (1.06×) exceed. **Reported:**
G4.5 mesh (M0 → M0×2, two levels): E_ours 1.1 % on the centreline T peak (2140.2 → 2161.9 K), 0.09 % on L_f (60.76 → 60.81 D), 0.8–1.6 % on u_c, 7 % on Y_CO2,c(20 D), 12 % on the bubble height, 1.6 % on T_max (2840 → 2882 K); G4.8 (all 16 M0 continuations converged, F_BETA off included: L_f 41.9 D); B6 (our march does not start from
the reference's rest state); the lip by bubble height (0.986 mm against the burning reference's 0.976 mm, stalled at ≈ 2×10⁻³,
E_refiter 0.002 mm). **Provenance** (the Stage-3 gate's item 4): S2, S11, S19, S34 opened; EDM_A, EDM_B, wf_c1 verified; findings
F4-1 (Reichardt's 0.33), F4-2 (the limiter's ε a guide choice), F4-3 (S2's product term). §9.3 still calls S11 and §6.3 S34 "not
yet opened": both have since been opened (`literature/README.md`). Seventeen parameter rows still cite sources not opened (Wilcox,
Menter, Kays, Fuller, Blasius; Sc_T∞ none named). Findings F4-1 … F4-5 in `build_history/BUILD_DIALOGUE.md`.
**Reviewed (Researcher B, 2 November 2026):** F4-5 accepted as diagnosed for Tuesday; T_max (2840 K on M0, 2882 K on M0×2) is not
mesh-converged and is reported only as a localized feature, the temperature metric of the paper's tables being the centreline
T peak and its position; the blended wall-function form stays (O-27). G4.7 accepted as reported: the excess beyond 70 D is a
stated discrepancy (a model difference within this mesh family), the 20 D lean-side width the deferred radial grading. The
overnight path changes approved and recorded as findings for v1.1: F4-6 (the prolongation carries T), F4-7 (F3-5 grows the CFL
only if the merit did not rise), F4-8 (F2-6 also at the rejected iterate), F4-9 (the reuse check exempts `src/ptc.jl`). F4-1:
3.0 kept for Tuesday, 1/0.33 with the v1.1 re-solve. **Queued for after Tuesday (not run):** `WF_FORM = :log` at the lip top
only; O-9 (the enthalpy-diffusion term in the reference's energy equation); opening S5 (Fuller); the radial and far-field
grading; the three-level mesh study (O-28).

**Stage 5 (validation and the paper's tables; 2 November 2026, 12:52 – 13:09 EST; at its STOP gate): SHORTENED (flagged, §14.1):
from the caches, no new solve.** Same agent and machine. Model values from the exports of the Stage-4 run of record
`s4_all_final_20261102-0654`; tables `docs/stage5/*.csv` (`plots/stage5_tables.py`), review page `docs/stage5/review.html`, gate
table `docs/stage5/gates.md`; tests `build_history/tests/test_20261102-130600.log` (1297 passed). **G5.1 pass (Tuesday form):** the
two-level estimate of 23 key outputs (E_ours 1.1 % on the centreline T peak, 2.5 % on its position, 0.09 % on L_f); ≤ 0.25 %
(O-28) deferred. **G5.2 pass:** G4.7 re-evaluated term by term (reproducing the run to 2×10⁻¹⁵), every line with its cause.
*Correction of the Stage-4 report:* the centreline T excess beyond 70 D is against the stalled state only; against the converged
original-geometry states ours lies within −89 … +15 K there (the reference states differ by up to 140 K), and the discrepancy
common to all three is the rise, +40 … +70 K at 25–50 D. **G5.3 pass:** 150 comparisons with flame A (centreline and radial T, Z,
Y_i at 20–75 D; LDV at 0–60 D), each with the data's systematic uncertainty (SANDchnDoc11 Table 3 p. 4, opened at this stage;
none stated for Y_O2, Z, the LDV means) and the Favre/Reynolds note. The model and the reference put the flame ≈ 40 % too long:
the centreline Z falls to 0.295 at 58.5 D (ours, M0×2) and 58.7–61.1 D (the reference) against 42.8 D measured; the T peak 2162 K
at 60.3 D (ours), 2143–2164 K at 59.7–62.4 D (the reference), 1919 K at 40 D measured; nothing fitted. **G5.4 pass:** 21 converged
cases cached with their manifests. **Task 4:** F_BETA = :off (M0) as a test of hypothesis (2): Z = 0.295 at 40.5 D, the T peak
2123 K at 40.9 D; COFLOW_O2 = :air and MU_MODEL = :fuel_value deferred; CHEMISTRY and RADIATION not built (O-18). **Deferred
after Tuesday:** the three-level mesh study (O-28); the task-4 switches; the radial and far-field grading; the F4-5 items above;
F4-1 and F4-6 … F4-9 with guide v1.1; W6 (rms); the Pardiso benchmark; the 17 parameter rows with unopened sources.

| Stage | Status | Gates | Review page | Notes |
|---|---|---|---|---|
| 0 | complete (approved 31 Oct 2026) | G0.1–G0.8: all pass | `docs/stage0/review.html` | run `s0_all_default_20261031-1848` |
| 1 | complete (reviewed 31 Oct 2026; re-run 20:11) | G1.1–G1.3, G1.5w, G1.8, G1.9 pass; G1.6, G1.4, M0×4 march accepted as diagnosed; G1.5 (wall-resolved check) C_w fails | `docs/stage1/review.html` | run `s1_all_default_20261031-2011` |
| 2 | complete (reviewed 1 Nov 2026) | G2.1, G2.3, G2.5, G2.8, G2.10, G2.12 pass; G2.9, G2.7 (ε_lim) accepted as diagnosed; G2.4 (F_BETA off) accepted as not converged; G2.2 not available | `docs/stage2/review.html` | run `s2_all_default_20261101-0743`; lip metrics `s2_all_postlip_20261101-0934`; species in Y (F2-8) |
| 3 | complete (reviewed 1 Nov 2026) | G3.1–G3.5 pass; G3.6 reported (5 % at 50 D accepted for Tuesday); G3.7 not available; G3.8 deferred | `docs/stage3/review.html` | run `s3_all_default_20261101-1431`; first-order start then the jump (F3-2 … F3-5, approved for Stage 4) |
| 4 | at its STOP gate (2 Nov 2026) | G4.1, B1–B3, B5, G4.5 smoothing pass; G4.5 mesh reported; G4.2 (B6 case, `:off` audit, a round-off miss), B4 and G4.6 (F4-5), G4.7 (T beyond 70 D, at 20 D and 50 D) fail; B6, G4.8 reported | `docs/stage4/review.html` | run `s4_all_final_20261102-0654`; M0×2 by its own path with F3-5 and F2-6 adjusted |
| 5 | at its STOP gate (2 Nov 2026), SHORTENED | G5.1 (Tuesday form), G5.2, G5.3, G5.4 pass; G5.1 at ≤ 0.25 % deferred | `docs/stage5/review.html` | from the caches of run `s4_all_final_20261102-0654`; validation at the reference coflow only |

**Guide v1.1 (2 November 2026, revision agent Claude Opus 5.5, headless; not yet tagged):** the build's findings F0-1 … F4-9,
the three overnight changes approved at the Stage-4 gate and the Stage-5 correction of the G4.7 far-field statement folded into
the operational sections, with the gate decisions in §29.4 and the open items O-30 … O-37 in §22; ledger
`build_history/GUIDE_V1_1_CHANGES.md`, report `build_history/GUIDE_V1_1_REPORT.md`. The history above is unchanged. One change
alters the converged state and needs a re-solve before a result can be called "built from v1.1": Reichardt's c_R2 = 1/0.33
(F4-1). The tag `guide-v1.1` waits for Researcher B's approval.
