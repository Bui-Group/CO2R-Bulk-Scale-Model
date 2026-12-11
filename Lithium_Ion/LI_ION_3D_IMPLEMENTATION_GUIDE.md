# 3D Prismatic Li-Ion Cell Model: Implementation Guide

**Scope.** A prismatic lithium-ion cell with two wound jelly rolls (LiMn₂O₄ spinel positive, carbon negative, LiPF₆
in EC:DMC with p(VdF-HFP)), aluminium and copper foils with tabs, connector plates and poles, a steel can, insulators
and air gaps, cycled once at 1C: constant-current discharge to 2.8 V, rest, constant-current charge to 4.2 V,
constant-voltage charge to C/20, rest. The electrochemistry is the porous-electrode (Doyle–Fuller–Newman) model with
concentrated-solution electrolyte transport and spherical-particle diffusion, solved in every resolved layer of the
wound sheet; heat is conducted through every domain of the cell with the electrochemical and Joule heat as sources.
The build runs in seven stages, from data extraction through a 1D porous-electrode model, a lumped thermal model, a
resolved 2D cross-section of one roll and a reduced 3D model with collectors and tabs, to the fully resolved 3D cell
and protocol variants.

**Goal.** An exact reimplementation of this model in Julia: the same equations, parameters, geometry, material functions,
boundary and initial conditions, couplings, protocol and study settings as the user's COMSOL model, built
independently and verified against its stored results. Sections 24–27 define "exact" (model identity, complete;
discretisation identity, approached by choice), give the model-identity checklist and the deviation register, choose
the discretisation, and say how the reimplementation is verified without running COMSOL. Section 28 records what the model's
own report fixes: the equations and compiled variables of every node. **Section 29 records the user's decisions of 12
October 2026 (route, meshes, symmetry, verification data) and overrides earlier text where they differ.** Read
sections 24–29 before Stage 0.

**Reference.** The user's COMSOL model `3D_prismatic_cell_compact.mph` (COMSOL 6.4) solves this cell. It is the
verification reference for this project: its parameters, geometry and operating protocol define the case, and its
stored results (a cell-voltage table, plotted data ranges, the slides) are the verification targets. The model report
the user exported from it (`docs/comsol_report/`, COMSOL 6.4 Build 429) prints the equations, the compiled variables
and weak expressions, and every setting of every node; it is the authority on what the model solves (section 28). We implement
the published physics independently, from the primary literature, and use the COMSOL results only to check that
our model solves the same problem correctly. Never describe this code as copying COMSOL.

**How to use this guide.** It is written so that a person or a coding agent can build the model from scratch.
Equations, unknown layouts, boundary conditions, numerical methods, the solver stack, verification gates and
debugging checks are all specified, with every number traced to the model file, the slides or a derivation in
`scripts/derived_quantities.py`. Section 10 states what changed in our numerical practice since the V7 guide of the
CO₂-reduction model and where each practice is used here; section 21 collects the transferable lessons of the CO₂R
and plasma projects. Section 22 lists the ambiguities in the reference that the next session must resolve or carry
as labelled options.

**Provenance convention.** A number in this guide is one of: *from the .mph* (with the COMSOL node), *from the
report* (the model report, with its section), *from the slides* (with the slide), *decoded* (a COMSOL result table read from the model archive, with the script),
*derived* (computed from those by `scripts/derived_quantities.py`, formula given), *measured in our CO₂R or plasma
builds* (labelled "ours"), or an *estimate* (labelled as such, to be replaced by a measurement). The physical
parameters were opened against their primary papers on 12 October 2026 (`docs/primary_source_verification.md`):
40 verified, 6 differing from the source (the model's value is kept, register §29.6), 23 sourced to the reference
model only (status column of `data/parameters.csv`).

---

## Table of Contents

1. [Design rationale: what the reference solves and what we must reproduce](#1-design-rationale-what-the-reference-solves-and-what-we-must-reproduce)
2. [Physical domains by stage](#2-physical-domains-by-stage)
3. [Unknowns and layout](#3-unknowns-and-layout)
4. [Governing equations](#4-governing-equations)
5. [Material properties and tables](#5-material-properties-and-tables)
6. [Boundary and interface conditions](#6-boundary-and-interface-conditions)
7. [The charge–discharge protocol](#7-the-chargedischarge-protocol)
8. [Parameters and data sources](#8-parameters-and-data-sources)
9. [Numerical methods](#9-numerical-methods)
10. [Numerical methods: what changed since the V7 guide](#10-numerical-methods-what-changed-since-the-v7-guide)
11. [Production solver stack](#11-production-solver-stack)
12. [Time integration](#12-time-integration)
13. [Solution caching](#13-solution-caching)
14. [Implementation stages](#14-implementation-stages)
15. [Physicality checks and debug plots](#15-physicality-checks-and-debug-plots)
16. [Module structure](#16-module-structure)
17. [Common pitfalls and solutions](#17-common-pitfalls-and-solutions)
18. [Units and conversions](#18-units-and-conversions)
19. [Verification targets](#19-verification-targets)
20. [Calibration policy](#20-calibration-policy)
21. [Lessons carried over from the CO₂R and plasma work](#21-lessons-carried-over-from-the-cor-and-plasma-work)
22. [Ambiguities and open decisions](#22-ambiguities-and-open-decisions)
23. [Nomenclature](#23-nomenclature)
24. [An exact reimplementation of the model: what "exact" means](#24-an-exact-reimplementation-of-the-model-what-exact-means)
25. [Model identity checklist](#25-model-identity-checklist)
26. [Discretisation: finite volumes or finite elements](#26-discretisation-finite-volumes-or-finite-elements)
27. [Verifying the reimplementation without COMSOL](#27-verifying-the-reimplementation-without-comsol)
28. [The model report: COMSOL's own equations and what they settle](#28-the-model-report-comsols-own-equations-and-what-they-settle)
29. [Decisions of 12 October 2026: route, mesh, symmetry, verification data](#29-decisions-of-12-october-2026-route-mesh-symmetry-verification-data)
30. [Stage status and gate results](#30-stage-status-and-gate-results)

**Conventions used throughout.** SI units internally (m, s, mol, A, V, K, J). Concentrations in mol m⁻³ (1 M =
1000 mol m⁻³). Current densities in A m⁻² (1 mA cm⁻² = 10 A m⁻²). The local reaction current density i_loc is
**positive anodic** (lithium leaves the solid; the electrode is oxidised), so during discharge i_loc > 0 in the
negative and < 0 in the positive (slide 17 states the same convention). The cell current I_cell is **positive on
charge**, as in the reference's cycling feature (charge current +Qcell/3600). The cell voltage E_cell is the
potential of the positive terminal with the negative terminal grounded. Stoichiometries are x = c_s/c_s,max in the
negative and y = c_s/c_s,max in the positive. Temperatures in K inside the code; plots in °C where the reference
used °C. §18 lists every conversion.

---

## 1. Design rationale: what the reference solves and what we must reproduce

### 1.1 The reference model in one paragraph

The `.mph` (details in `docs/comsol_model_summary.md`) is a full porous-electrode model solved in 3D in every layer of
two wound jelly rolls. Each roll is a racetrack of 8 windings of a 516 µm unit (separator 9 µm | negative 108 µm | Cu
13 µm | negative 108 µm | separator 9 µm | positive 130 µm | Al 9 µm | positive 130 µm), 161 mm wide, 11 mm thick and
95.5 mm tall, built from concentric half-annuli and straight strips that join into one continuous sheet. Sixteen 18
mm wide tabs per polarity (8 per roll) rise 1.5 mm from the foils to connector plates and poles in the lid. The can is
steel, 175 × 26.5 mm, 108 mm tall overall. The Lithium-Ion Battery interface solves the electrolyte concentration and
potential, the solid potential (electrodes, foils, tabs, plates) and the particle concentration in an extra radial
dimension; Heat Transfer in Solids solves the temperature in all 1659 domains; the Electrochemical Heating coupling
passes the heat source one way and the temperature the other. The study first solves a **primary** current
distribution for the potentials alone at t = 0 (Current Distribution Initialization: 883,557 degrees of freedom, φ_l on
446,964 nodes, φ_s on 436,591 and two globals, plus 881,738 internal boundary-flux variables; report §3.3, section 28)
and then integrates one 1C cycle with BDF (order ≤ 2) to 7802.8 s: about 6.63×10⁶ degrees of freedom (derived on the
decoded mesh, `data/comsol_dof_count.csv`; the stored log does not print it), 173 time steps, 11 h 42 min on 24 cores,
55.5 GB of memory (solver log in the .mph).

### 1.2 What "reproduce" means

Our model reproduces the reference when, with the same parameters, geometry and protocol, it matches the reference's
results within the larger of our discretisation error and the reference's (section 19). The targets, in decreasing
order of information:

1. **The cell-voltage curve** E_cell(t) over the whole cycle: 179 stored points decoded from the model archive
   (`data/comsol_reference/comsol_cell_voltage_probe.csv`) and printed in the model report (§4.3.1, Probe Table 1;
   the two agree to the report's five figures, `scripts/check_report_tables.py`), including the initial loaded
   voltage 4.0786 V, the discharge end, the relaxation during the rests and the CV current decay.
2. **The internal distributions** at stored times: foil potential spans (3.76 mV Al, 1.62 mV Cu at 6120 s), the
   temperature extremes and their locations at 6120 s (report §4.3.2, Maximum and Minimum Values), the local SOC and current-density ranges, the overpotential
   ranges at t = 0, the heat-source range.
3. **The qualitative structure** in the slides: inactive innermost positive and outermost negative layers, the edge
   effect at the sheet ends, current concentrating near the separator early in discharge, the foil-period
   temperature oscillation across the roll, a hotter bottom than top.

Three features of the reference set the verification method and recur through the guide:

- **It contains no measured data.** Every target is a model output. Nothing is fitted to it (section 20).
- **Its own numerics carry errors we must not chase.** It detected the voltage-limit events one time step late (13
  mV past 2.8 V; 14 mV past 4.2 V for about 75 s), and it used linear Lagrange elements on a mesh that is fine through the layers (12 elements per electrode coating)
  but coarse along the sheet (elements up to ~33 mm long) and up the roll (6 elements).
  We compare in a protocol-replay mode (section 7.4) and report residual differences with their cause instead of
  tuning anything.
- **It contains modelling choices we keep for verification and question separately.** The initial electrolyte
  concentration (1000 mol m⁻³) differs from the kinetic reference concentration (2000 mol m⁻³); the roll cores are
  electrolyte-filled separator; the electrolyte is ideal (thermodynamic factor 1). Section 22 lists these; each is a
  labelled option in our code, set to the reference's choice by default.

### 1.3 Why a staged build

The reference is expensive (11.7 h) because it resolves the electrochemistry in 3D everywhere. Most of what decides
its accuracy is not 3D: the through-thickness resolution of each layer, the particle discretisation and the time
step are 1D questions and are settled in Stage 1 at a cost of seconds. The in-plane questions (foil potential drops,
tab spreading, curvature, sheet ends) are settled in 2D and in a reduced 3D model (Stages 3–4) at a cost of minutes
to hours. The fully resolved 3D model (Stage 5) then has a mesh chosen from those studies, an anchor from the reduced
model, and a single job to do: confirm that nothing in-plane was lost.

Bugs compound across stages. In our CO₂R build every stage ended at a hard stop for review, and most errors were
caught at the stage that introduced them (section 14).

### 1.4 Three ways to represent the jelly roll in 3D, ranked

1. **Resolved layers (the reference's formulation; Stage 5).** Every electrode, separator and foil layer is meshed
   in 3D and the porous-electrode equations are solved in it. Exact for the stated physics; the most expensive. Our
   implementation uses a structured mesh in sheet-following coordinates (section 9.1), which makes it far cheaper
   than an unstructured mesh with the same resolution.
2. **Unrolled-sheet reduction (multi-scale, multi-domain; Stage 4).** The foils are 2D conducting sheets in
   sheet coordinates (s along the sheet, z up the roll); at every sheet point two local 1D porous-electrode models
   (the electrochemical cell on each side of the aluminium foil) couple the copper and aluminium sheets through the
   thickness; heat is solved in 3D. In-plane electrolyte transport is neglected. Its error is bounded in Stage 3 and
   measured against Stage 5 (section 14.6). This is the formulation of Kim et al., J. Electrochem. Soc. 158, A955
   (2011) (doi 10.1149/1.3597614, not yet opened).
3. **Homogenised anisotropic roll.** The roll as one anisotropic medium with a local 1D model per volume element.
   It cannot represent the sheet topology (which layer faces which across windings, the unpaired inner and outer
   layers, the sheet ends) and is not used except as the thermal model of Stage 4, where the laminate conductivities
   are exact averages of the resolved layers (k_in-plane 15.5, k_through 1.19 W m⁻¹ K⁻¹; derived).

### 1.5 Settle before Stage 0

- **Exact reimplementation first.** Every item of the model-identity checklist (§25) is reproduced, including the
  reference's modelling choices (section 22, A1–A20); "corrections" go behind switches and are compared afterwards;
  every deviation needs the user's approval (§25.3).
- **Discretisation route: decided** (§29.2): vertex-centred finite volumes (CVFE) on the decoded reference mesh and on
  our own meshes, exact particle condensation, Newton–Krylov with a physics-block preconditioner, direct LU as the
  half-cell fallback; the 1D FE mirror in Stage 1; a solver benchmark at Stage 3 before Stage 5.
- **Meshes: decided** (§29.3): the decoded COMSOL mesh for the reimplementation; our own generator in sub-stage 3M.
- **Symmetry: decided** (§29.4). The geometry is mirror-symmetric about the plane between the rolls (the plates span
  y = 4.25–22.25 mm about the mid-plane y = 13.25 mm; decoded). Half cell in Stages 4–5 after one coarse full-cell
  check.
- **Language.** Julia, for the reasons in section 16: one code base with the CO₂R and plasma models, ForwardDiff for
  exact Jacobians, Pardiso and Krylov wrappers already debugged in a larger CO₂R model of ours.
- **Compute.** Stages 0–3 on the laptop; Stages 4–5 on [workstation] (section 16.3).
- **Requests to the user:** none open. The primary PDFs are in and opened; COMSOL exports are not available
  (§29.5); the thermal properties, h and 21190 mol m⁻³ are cited to the report (§29.1).

---

## 2. Physical domains by stage

All coordinates are in the reference's global frame (decoded from the mesh; `data/geometry_domains.csv`): x along the
cell width (0–175 mm), y through the cell thickness (0–26.5 mm), z up (97–205 mm). The jelly rolls occupy z =
98–193.5 mm. In the 2D work plane of the reference, local x = −X and local y = −Y about the origin (87.5, 13.25,
193.5) mm.

### 2.1 Stage 1: one electrochemical cell in 1D

The 1D sandwich negative | separator | positive between a copper and an aluminium current-collector face, with the
particle dimension at every electrode point. Thicknesses from the .mph: 108, 9 and 130 µm. In the wound sheet each
foil is coated on both sides, so the unit contains two such cells back to back (A: Cu side 2 → sep → Al side 1; B:
Al side 2 → sep of the next winding → Cu side 1 of the next winding). Stage 1 models one of them; the current density
is the cell current divided by the paired positive-coating area (19.52 A m⁻² at 1C per positive coating; derived).

### 2.2 Stage 2: the same cell with a lumped energy balance

The Stage-1 sandwich drives one temperature T(t) for the whole cell: heat capacity of every domain of the cell
(volumes from the decoded mesh, properties from the .mph), convective loss h = 5 W m⁻² K⁻¹ to 293.15 K over the outer
surfaces of the can and lid parts. The electrochemistry sees T(t).

### 2.3 Stage 3: the cross-section of one roll in 2D

The (x, y) cross-section of one jelly roll at one height, every layer resolved: 65 layers in the left half-annulus,
57 in the right, the straight strips, the sheet ends, the electrolyte-filled core. Foils are 2D conductors in the
plane. No variation in z: the foils are equipotential in z, which isolates the in-plane questions of the wound
sheet (unpaired layers, sheet ends, curvature) from the tab question.

### 2.4 Stage 4: the reduced 3D cell (foils and tabs as sheets, local 1D electrochemistry, 3D heat)

- **Electrical:** the copper and aluminium foils as 2D sheets in (s, z), s along the unrolled sheet; the tabs as
  sheet extensions above z = 193.5 mm; connector plates and poles as resolved 3D conductors (geometry from
  `data/geometry_domains.csv`).
- **Electrochemical:** two 1D porous-electrode cells per sheet point (A and B above) with their particles.
- **Thermal:** the whole cell in 3D on a structured hexahedral mesh, the rolls as laminate-homogenised anisotropic
  media (exact series/parallel averages of the layers), can, lid, plates, poles, insulators and air gaps resolved.

### 2.5 Stage 5: the fully resolved 3D cell

The Stage-3 cross-section extruded over the roll height in z, every layer resolved, the tabs, plates, poles, can,
insulators and air gaps resolved, one roll plus the mirror plane (after a coarse full-cell check). The physics of the
reference.

### 2.6 Stage 6: protocols beyond the reference

Multiple cycles, other C-rates, rests of other lengths, pulse trains and drive cycles on the Stage-4 model (and
Stage 5 where the in-plane effects matter). The reference contains none of these, so they are predictions with no
verification target beyond the internal checks.

---

## 3. Unknowns and layout

### 3.1 Fields per control volume

| Control-volume type | Unknowns | Count |
|---|---|---|
| electrode (negative or positive) | ln c_l, φ_l, φ_s, T, and the particle shells c_s,1 … c_s,Nr (section 3.2) | 4 + N_r |
| separator and roll core | ln c_l, φ_l, T | 3 |
| foil, tab, plate, pole | φ_s, T | 2 |
| can, lid, insulator, air | T | 1 |
| global | E_cell (terminal potential) and I_cell (terminal current); the protocol mode is a discrete state, not an unknown | 2 |

Temperature is an unknown everywhere from Stage 2 on (one lumped T in Stage 2). In Stage 1 it is a fixed parameter
(T = 293.15 K, the reference's initial temperature).

### 3.2 Particle unknowns and their elimination

Each electrode control volume carries N_r particle shells (reference: 10 equal-volume shells; section 9.1). They
couple to the rest of the system only through the surface concentration in the kinetics and the reaction rate in
the surface flux. In the 3D models they are **eliminated locally** at every Newton iteration (static condensation,
section 9.10): the global system carries 4 unknowns per electrode volume, the particle shells are recovered by a
local solve. The reference treats them the same way in effect: 881,738 "internal" degrees of freedom (solver log).
In Stage 1 the particle shells stay in the global vector (the system is small), which gives the reference against
which the elimination is tested bit-for-bit (section 14.3).

### 3.3 The global unknowns and the protocol

E_cell is the solid potential of the positive terminal face (boundary 6527 in the reference), and I_cell the current
through it. One of them is prescribed by the protocol mode and the other is solved:

| Mode | Equation added | Unknown determined |
|---|---|---|
| CC discharge (CC_DCH) | I_cell = −I_1C | E_cell |
| rest (OC_DCH, OC_CH) | I_cell = 0 | E_cell |
| CC charge (CC_CH) | I_cell = +I_1C | E_cell |
| CV charge (CV_CH) | E_cell = 4.2 V | I_cell |

I_cell is linked to the field by the terminal-current equation, Σ over the terminal faces of the solid current
flowing out of the cell = I_cell (section 6.2). This is the bordered "current control" of the plasma guide (§10.8):
one extra row and column. Here the row is not dense: only the terminal-face control volumes enter it, so it does not
damage the Jacobian colouring (section 9.5).

### 3.4 Global layout and index functions

Order the unknowns **control volume by control volume**, with the strongest coupling varying fastest: through the
layer thickness first (n), then along the sheet (s), then up the roll (z). This keeps the bandwidth of the coupled
through-thickness blocks small and makes nested-dissection orderings effective. Within a control volume, the order is
ln c_l, φ_l, φ_s, T (absent fields skipped), then the particle shells (Stage 1 only). The globals go last.

```julia
struct Layout
    ncv::Int
    kind::Vector{UInt8}          # ELECTRODE_NEG, ELECTRODE_POS, SEPARATOR, CORE, FOIL_CU, FOIL_AL, PLATE, SOLID_T
    off::Vector{Int}             # off[c] + k is the k-th unknown of control volume c (1-based k)
    nper::Vector{Int}            # unknowns per control volume
    nr::Int                      # particle shells per electrode CV kept in the global vector (0 if eliminated)
    iE::Int                      # index of E_cell
    iI::Int                      # index of I_cell
    has_T::Bool
end

@inline lnc_idx(ly, c)  = ly.off[c] + 1                                  # electrolyte CVs only
@inline phil_idx(ly, c) = ly.off[c] + 2
@inline phis_idx(ly, c) = is_electrolyte(ly.kind[c]) ? ly.off[c] + 3 : ly.off[c] + 1   # electrodes; foils/plates
@inline T_idx(ly, c)    = ly.off[c] + ly.nper[c] - ly.nr * is_electrode(ly.kind[c])     # last field before shells
@inline cs_idx(ly, c, k) = ly.off[c] + ly.nper[c] - ly.nr + k                  # Stage 1 only
```

Write a `decode(ly, i) -> (kind, cv, field)` function on day one (section 9.9). Every stall diagnosis starts by
decoding the worst row.

### 3.5 Unknown counts by stage (estimates; recompute after each mesh study)

| Stage | Control volumes | Global unknowns | Local (eliminated) unknowns | Linear solver |
|---|---|---|---|---|
| 1 | ~40 (electrode 16+16, separator 4, foil faces as boundaries) | ~40 × 4 + 32 × 10 ≈ 500 | 0 | dense AD, UMFPACK |
| 2 | as Stage 1 + 1 lumped T | ≈ 500 | 0 | dense AD, UMFPACK |
| 3 | 40 per unit × 8 units × ~110 per winding ≈ 3.5×10⁴ per roll | ≈ 1.2×10⁵ | ≈ 2.8×10⁵ | element AD, UMFPACK or Pardiso |
| 4 | foils 2 × (N_s × N_z) ≈ 2 × 850 × 24 sheet points, each with 2 local cells of ~40 CVs; thermal ~2×10⁵ hexes | ≈ 2×10⁶ local + 2×10⁵ global (or monolithic ≈ 2×10⁶) | particles ≈ 6.5×10⁶ (eliminated) | Pardiso, or nested elimination (section 14.6) |
| 5 | 40 × 850 × 12 ≈ 4×10⁵ per roll (half cell) + can/lid/plates ~5×10⁴ | ≈ 1.6×10⁶ | ≈ 3.3×10⁶ | Pardiso with FGMRES fallback |

The reference's time-dependent system has about 6.63×10⁶ unknowns with linear Lagrange elements (derived on its
decoded mesh, `data/comsol_dof_count.csv`): φ_l and c_l on 446,964 nodes each, φ_s on 436,591, T on 607,456, and the
particle concentrations on 11 nodes for each of 2 × 213,304 electrode nodes (4.69×10⁶); its initialisation step
solves 883,557 (the potentials). Its mesh has 12 elements through each electrode coating, 2 through each separator,
1 through each foil, about 100 around each winding and 6 up the roll (§24.4). Our Stage-5 count of global unknowns is
of the same order, and our particle unknowns are eliminated locally; our in-plane and z resolution is set by mesh
studies, not chosen to match the reference.

### 3.6 Transformed and scaled unknowns

| Field | Unknown stored | Why |
|---|---|---|
| electrolyte concentration | u = ln(c_l / 1 mol m⁻³) | keeps c_l > 0 under any Newton step; makes the diffusion-potential term ∇ln c linear in the unknowns; same rule as the CO₂R and plasma models |
| particle concentration | stoichiometry x = c_s/c_s,max (0 < x < 1) | bounded on both sides; a log transform protects only one side. Protect both sides with the fraction-to-boundary guard (section 9.10) |
| potentials | φ in V | order 0–4.3 V; no scaling needed |
| temperature | T in K | order 300; steps limited to 10 K per iteration (section 9.10) |
| E_cell, I_cell | V, A | I_cell ~ 17 A; the kernel's weights are iterate-derived (section 11), so no manual scale is needed |

**The transient term must use the physical quantity**, not the transformed unknown, or the scheme stops conserving
lithium: ε_l V_c (c_l(u) − c_l^old)/Δt, never ε_l V_c c_l (u − u^old)/Δt (plasma guide §12.2, same rule).

The weighted norm of the Newton kernel uses natural blocks: {ln c_l}, {φ_l}, {φ_s in electrodes}, {φ_s in foils and
plates}, {T}, {x shells}, {E_cell, I_cell}. The block floor (section 11.3) protects φ_s on the grounded copper,
which passes through zero.

---
## 4. Governing equations

The equations are those of porous-electrode theory with a concentrated binary electrolyte (Doyle, Fuller & Newman,
J. Electrochem. Soc. 140, 1526 (1993), doi 10.1149/1.2221597; Newman & Thomas-Alyea, *Electrochemical Systems*;
neither opened yet: S3, S5 in `docs/sources_to_fetch.md`). Open S3 and S5 and confirm every equation and sign below
against them before Stage 1 is called verified; record the equation numbers in the code comments.

### 4.1 Electrolyte: concentrated binary salt

The salt LiPF₆ dissociates into Li⁺ and PF₆⁻ (ν₊ = ν₋ = 1, z₊ = 1, z₋ = −1). In a porous region with electrolyte
volume fraction ε_l, the volume-averaged equations are:

```
salt balance       ∂(ε_l c_l)/∂t + ∇·N_l = a_v i_loc / F                        (zero source in separator and core)
salt flux          N_l = −D_eff ∇c_l + t₊⁰ i_l / F                               (N_l: flux of Li⁺ relative to the solvent; convection neglected)
charge balance     ∇·i_l = a_v i_loc
ionic current      i_l = −κ_eff ∇φ_l + κ_D,eff ∇ln c_l
diffusional cond.  κ_D,eff = (2 R T κ_eff / F) (1 − t₊⁰) ν_T,         ν_T = 1 + d ln f± / d ln c_l
```

- φ_l is the potential of a lithium reference electrode immersed in the electrolyte at the point (Newman's
  convention). With this choice the kinetics use φ_s − φ_l and the equilibrium potentials are measured against Li.
- Expanding the divergence gives the familiar form ε_l ∂c_l/∂t = ∇·(D_eff∇c_l) + (1 − t₊⁰) a_v i_loc/F − i_l·∇t₊⁰/F.
  **The reference assembles this substituted form** (report: the salt weak expression adds (1 − t₊) i_v/F as a
  source and ∇t₊·i_l/F, never the migration flux; section 28.2). In the FV code **implement the flux form**: the
  face flux of salt is computed once and added to both neighbours with opposite signs, which conserves lithium to
  round-off (section 4.9). In this model t₊⁰ is constant, so the two forms are the same continuous equation; they
  differ by a discretisation term proportional to the charge-balance residual. The 1D FE mirror (§26.3) uses the
  reference's substituted form, so that the mirror matches the reference's discretisation as closely as possible.
- The reference guards the diffusion potential with max(c_l, 0.1 mol m⁻³) in the denominator of ∇ln c_l (report
  variable `cl_denom`). Implement it (inactive while c_l > 0.1 mol m⁻³; with ln c_l as the unknown it never acts).
- Effective properties (from the .mph): in the porous electrodes κ_eff = κ ε_l^3.3 and D_eff = D ε_l^3.3 (user-defined
  correction `epsl^brugg`, brugg = 3.3); in the separator and core the COMSOL "Bruggeman" option, documented as
  ε_l^1.5 (BDM User's Guide 6.4, pp. 251–252; A4). In the reference the same correction multiplies κ and D, so κ_D,eff carries the same factor.
- Values (from the .mph, mat4, cited to Doyle et al. 1996): D = 7.5×10⁻¹¹ m² s⁻¹ constant, t₊⁰ = 0.363 constant,
  κ(c_l) from a 16-point table over 0–3 M (`data/tables/electrolyte_conductivity.csv`), d ln f±/d ln c = 0.

### 4.2 The thermodynamic factor and activity-coefficient consistency

The reference sets d ln f±/d ln c = 0: an ideal binary electrolyte, ν_T = 1. Reproduce that. The thermodynamic
factor is nonetheless the place where the activity-coefficient lessons of our earlier electrolyte work apply,
and any later change to the electrolyte description must obey them.

**Where ν_T enters.** In this formulation ν_T appears in exactly two places, and they must use the same function:

1. the diffusion-potential term of the ionic current, κ_D,eff ∇ln c_l (section 4.1);
2. the electrolyte heat source, through the same κ_D,eff (section 4.7).

It does not enter D: the measured "diffusion coefficient" of a binary salt already contains the thermodynamic factor
(D = D_Fick, the coefficient of ∇c in the flux relative to the solvent). Putting ν_T on D as well counts it twice.
If a data source reports a Maxwell–Stefan diffusivity 𝒟 instead, convert once with Newman's relation, D = 𝒟 (c_T/c_0)(1 + d ln γ±/d ln m) (molal activity coefficient; S5), and record it.

**What is measured, and why sources must not be mixed.** Experiments on a binary electrolyte measure combinations:
concentration cells give (1 − t₊⁰) ν_T; restricted-diffusion or polarisation experiments give D; Hittorf or
polarisation experiments give t₊⁰; impedance gives κ. A self-consistent set (κ, D, t₊⁰, ν_T) for one electrolyte
comes from one study that measured them together (Valøen & Reimers 2005; Nyman et al. 2008; Landesfeind & Gasteiger
2019; S11–S14). Taking κ from one source and ν_T from another breaks the Onsager structure of the transport matrix:
the dissipation can turn negative at some concentrations and the model then creates energy. Our earlier electrolyte work hit this form of inconsistency repeatedly (section 21.2).

**Rules for any non-ideal electrolyte option (not in the reference; a labelled sensitivity only):**

- One thermodynamic description per phase, used by every term that touches it (flux, current, heat, concentration
  cell potential). In the CO₂R double-counting audit, two different equilibrium constants for one exchange created
  2–61 % spurious carbon (ours, 2026-10-01).
- Derive activity-dependent quantities from one free energy G(c, T) by automatic differentiation, and test it:
  Gibbs–Duhem between salt and solvent (~10⁻¹¹ in our tests), symmetry of the Hessian (Maxwell relations, ~10⁻¹⁰),
  homogeneity. In one of our models a Debye–Hückel form written on concentrations was not the gradient of any
  free energy once the volume depended on composition: the solvent-row asymmetry was 1.8×10⁻² for a single electrolyte and 0.11 for a mixture, and it vanished (6×10⁻¹¹) only with the charging-process free energy.
- Keep the concentration basis explicit. ν_T = 1 + d ln f±/d ln c (molar) differs from 1 + d ln γ±/d ln m (molal)
  by a term in the partial molar volume of the salt; convert with Newman's relation (S5), never by relabelling.
- Positivity over the whole state space the model visits: κ > 0, D > 0, ν_T > 0, and the transport matrix positive
  definite. Check at the minimum and maximum c_l reached during the cycle (section 15.6).
- No extrapolation beyond the measured range. The κ table covers 0–3 M. If the solution leaves the range, the run
  stops with a message; it does not extrapolate silently. In our solution-thermodynamics fits, functions fitted to 6
  m turned over beyond the fitted range (K₂CO₃ above 6.5 m); we then fitted the full measured range and scanned for
  spinodals beyond the data.
- Fit activity models to measured data only. Tables generated by another model (e.g. Pitzer output) are not data;
  we removed such tables from our fits after finding that the comparison was circular.
- Never adjust ν_T to improve agreement with a cell voltage. It is a property of the electrolyte, fixed by
  electrolyte measurements.

### 4.3 Solid-phase charge conservation

In electrodes, foils, tabs, connector plates and poles:

```
∇·i_s = −a_v i_loc            (zero outside the porous electrodes)
i_s   = −σ_eff ∇φ_s
```

- Electrodes: σ_eff = σ with **no porosity correction** (the reference sets "NoCorr"): 100 S m⁻¹ negative
  (`Ks_neg`), 3.8 S m⁻¹ positive (mat7, cited to Srinivasan & Wang 2003).
- Foils, tabs, plates and poles: Cu 5.998×10⁷ S m⁻¹, Al 3.774×10⁷ S m⁻¹ (COMSOL material library, no source stated;
  constant: the copper "linearized resistivity" sub-model is present but not referenced, ambiguity A8).
- The foil sheet resistances are 2.94 mΩ/□ (Al, 9 µm) and 1.28 mΩ/□ (Cu, 13 µm) (derived). With the reference's
  foil spans of 3.76 mV and 1.62 mV at 17.2 A, the foils carry a few millivolts of loss (targets T9, T10).

### 4.4 Kinetics

One insertion reaction per electrode, Li(solid) ⇌ Li⁺ + e⁻, Butler–Volmer form:

```
i_loc = i_0 [ exp(α_a F η / (R T)) − exp(−α_c F η / (R T)) ]
η     = φ_s − φ_l − E_eq(x_surf, T)
i_0   = i_0,ref (c_l / c_l,ref)^α_a ((c_s,max − c_s,surf)/(c_s,max − c_s,ref))^α_a (c_s,surf / c_s,ref)^α_c
```

with α_a = α_c = 0.5 in both electrodes (from the .mph). This **unit-safe reference form** is equivalent to the
reference's "lithium insertion" kinetics with the rate constant defined from i_0,ref:

```
k = i_0,ref / ( F (c_s,ref)^0.5 (c_s,max − c_s,ref)^0.5 )        (.mph parameters k_neg, k_pos)
i_0 = F k (c_s,max − c_s,surf)^α_a (c_s,surf)^α_c (c_l/c_l,ref)^α_a
```

The .mph multiplies the expression for k by a unit bracket that makes its stated unit inconsistent; the numerical
value (8.7106×10⁻¹⁰ negative, 9.6422×10⁻¹⁰ positive) is what COMSOL used. Writing i_0 relative to the reference state
avoids the unit question entirely. Check after implementing: i_0 = i_0,ref exactly at (c_l,ref, c_s,ref).

| | Negative | Positive | Source |
|---|---|---|---|
| i_0,ref | 0.11 mA cm⁻² = 1.1 A m⁻² | 0.08 mA cm⁻² = 0.8 A m⁻² | .mph globals |
| c_s,ref | 14870 mol m⁻³ (x = 0.5635) | 3900 mol m⁻³ (y = 0.1706) | .mph |
| c_s,max | 26390 mol m⁻³ | 22860 mol m⁻³ | .mph (positive: mat7 cEeqref) |
| c_l,ref | 2000 mol m⁻³ | 2000 mol m⁻³ | .mph `cl_ref` |
| a_v = 3 ε_s / r_p | 113,040 m⁻¹ | 111,375 m⁻¹ | derived (ε_s 0.471 / 0.297; r_p 12.5 / 8 µm) |

**This is the reference's implemented form** (from the report: the compiled variables `i0_ref_per1`,
`ilocmid_per1`, section 28.3). COMSOL writes i_0,ref = F k (0.5 c_s,max)^(α_a+α_c) and multiplies by
(2(1 − x))^α_a (2x)^α_c (c_l/c_l,ref)^α_a, which equals F k (c_s,max − c_s)^α_a c_s^α_c (c_l/c_l,ref)^α_a when
α_a + α_c = 1 (concentrations in mol m⁻³). Ambiguity A7 is therefore closed. Note that the initial electrolyte
concentration is 1000 mol m⁻³, half of c_l,ref, so at t = 0 the exchange current densities are 0.707 i_0,ref
(ambiguity A1).

**Regularisation near the stoichiometry limits (exact form, from the report).** With x = c_s,surf/c_s,max:

```
10⁻³ < x < 0.999 :  i_loc as above, with c_l replaced by max(c_l, 1 mol m⁻³) in the anodic factor (c_l/c_l,ref)^α_a
                    and the cathodic exponential multiplied by w(c_l) = min(c_l / (1 mol m⁻³), 1), floored at machine epsilon
x ≤ 10⁻³ :          i_loc = i_0(x_lo) [ (x/x_lo) exp(α_a f η_lo) − w(c_l) ((1 − x)/(1 − x_lo)) exp(−α_c f η_lo) ],
                    x_lo = 10⁻³,  η_lo = φ_s − φ_l − E_eq(x_lo)   (E_eq frozen at the window edge, no Jacobian term)
x ≥ 0.999 :         the same with x_hi = 0.999
```

(f = F/RT; the window width 10⁻³ is the "Extrapolation SOC window width", UG p. 134.) The guards switch with `if`
and `max`, so i_loc is continuous but not C¹ at the window edges and at c_l = 1 mol m⁻³. Implement exactly this
(`KIN_REG=reference`) and prove it inactive: report the min and max of x_surf, y_surf and c_l over the whole cycle
(Stage 1 onward, from our own solution: no COMSOL export exists, §29.5). If a state ever enters a window, the non-smooth switch is
part of the reference model and stays; record where and when, and expect the Newton kernel to need the step guards
of section 9.7, item 8. Ambiguity A13 is closed.

### 4.5 Particle diffusion

In every electrode control volume, spherical particles of radius r_p:

```
∂c_s/∂t = (1/r²) ∂/∂r ( r² D_s ∂c_s/∂r ),      0 < r < r_p
∂c_s/∂r = 0                                     at r = 0
−D_s ∂c_s/∂r = i_loc / F                         at r = r_p     (outward flux positive: anodic i_loc removes lithium)
```

- D_s = 3.9×10⁻¹⁴ m² s⁻¹ (negative), 1.0×10⁻¹³ m² s⁻¹ (positive), constant (from the .mph; the LMO material's
  Arrhenius D(T) is defined but not used).
- Diffusion times r_p²/D_s: 4006 s negative, 640 s positive (derived). The negative particles never equilibrate
  within the 3079 s discharge: surface and average stoichiometry differ substantially, which is why the reference
  plots both "at load" and average SOC.
- Initial values: c_s = 14870 mol m⁻³ (x₀ = 0.5635) and 3900 mol m⁻³ (y₀ = 0.1706), uniform (from the .mph).
- Discretisation: finite volumes in r on N_r spherical shells (section 9.1). The reference used 10 elements with
  vertices at (i/10)^(1/3) r_p, i.e. 10 equal-volume shells.

### 4.6 Equilibrium potentials

| Electrode | E_eq | Table | Interpolation in the .mph |
|---|---|---|---|
| negative | Eeq_neg(x_surf), x = c_s/26390 | 14 points, x = 0.05–0.70, 0.9761–0.0016 V (`data/tables/Eeq_neg.csv`) | cubic spline; extrapolation "nearest function" (the end polynomial continued) |
| positive | Eeq_int1(y) + dEeqdT_int1(y) (T − 298 K), y = c_s/22860 | 42 points, y = 0.175–0.995, 4.2763–3.5944 V (`Eeq_pos_LMO.csv`); dE/dT 33 points, y = 0.15–0.98 (`dEeqdT_pos_LMO.csv`) | piecewise cubic; extrapolation linear (OCP), default (dE/dT) |

- The negative has **no entropic term** (dE/dT = 0 is set explicitly in the .mph), so the negative contributes no
  reversible heat.
- The temperature reference in the positive OCP is 298 K, not 298.15 K (from the .mph). Keep 298 K.
- The initial stoichiometry of the positive, y₀ = 0.1706, lies **below** the first table point (0.175): the initial
  state already uses the linear extrapolation. The initial OCV is 4.2159 V (Stage 0, `tables.jl`: Eeq_pos continued
  linearly with its end slope to y₀, dE/dT from the piecewise-cubic table, minus Eeq_neg(x₀) by spline, at 293.15 K;
  the first estimate, 4.211 V, used the secant slope and a linear dE/dT). The reference's loaded voltage at t = 0 is
  4.0786 V.
- **COMSOL's interpolation rules (Reference Manual, "Interpolation" function page, COMSOL 6.2 documentation, read
  2026-10-13):** "Piecewise cubic" is a piecewise-cubic Hermite polynomial with continuous first derivatives that
  preserves the shape of the data and respects monotonicity (implemented: the Fritsch–Butland PCHIP of MATLAB and
  SciPy); "Cubic spline" is C²; extrapolation "Constant" (the default) takes the value of the closest grid point,
  "Linear" continues the function with continuous value **and first derivative** (the interpolant's end slope, not
  the secant), "Nearest function" continues the end polynomial. This settles A5 except the spline's end conditions
  (natural vs not-a-knot: 7 µV at t = 0, 1.4 s on the discharge end, Stage 1) and the PCHIP slope formula among the
  shape-preserving variants. Default: not-a-knot (`SPLINE_BC=:notaknot`), switch `:natural`. Every interpolant must be evaluated AD-safely (section 9.4: find the interval with
  `searchsortedlast`, then plain polynomial arithmetic on the Dual).

### 4.7 Energy balance and heat sources

```
ρ c_p ∂T/∂t = ∇·(k ∇T) + q          in every domain
```

with ρ c_p and k per domain from the .mph (section 5). The heat source q is the sum of the following terms, **each
counted once** (Bernardi et al. 1985; Rao & Newman 1997; Thomas & Newman 2003; S6–S8, not yet opened):

| Term | Expression | Where | Notes |
|---|---|---|---|
| reaction, irreversible + reversible | q_rxn = a_v i_loc (η + T ∂E_eq/∂T) | electrodes | equals a_v i_loc (φ_s − φ_l − U_H) with U_H = E_eq − T ∂E_eq/∂T the enthalpy potential; ∂E_eq/∂T = 0 in the negative |
| electronic Joule | q_s = −i_s·∇φ_s = σ_eff \|∇φ_s\|² | electrodes, foils, tabs, plates, poles | |
| ionic | q_l = −i_l·∇φ_l = κ_eff \|∇φ_l\|² − κ_D,eff ∇ln c_l·∇φ_l | electrolyte domains | includes the diffusion-potential work; do not add i_l²/κ on top (that counts the diffusion current as dissipative: in one of our models that form gave 39.8 kW m⁻² of heat for 36.6 kW m⁻² of electrical input) |
| heat of mixing (approximate) | q_mix = a_v i_loc [E_th(c_s,surf) − E_th(c_s,avg)], E_th = E_eq + T ∂E_eq/∂T as the reference defines it | electrodes | **on in the reference** (report, section 28.5; A6 closed); open: the sign in E_th (A22) and whether it acts in the positive (A23) |

**Discretise the Joule terms as face work** (as in one of our models): for every face, the work −i_f (φ_R − φ_L) A_f
(a power, W) computed with the same face current that enters the charge balance, split half to each adjacent control
volume. Then the total heat satisfies a discrete identity exactly, which is the energy-closure check of section 15.6:

```
Σ_cells q V  =  I_cell E_cell  −  Σ_cells a_v i_loc U_H V  +  Σ_cells q_mix V          (to round-off)
```

I_cell E_cell is the electrical power into the cell (negative on discharge, when I_cell < 0); −Σ a_v i_loc U_H V is the
enthalpy released by the reactions. The identity follows from summing the face work over the solid and ionic
networks: the interior terms cancel against a_v i_loc (φ_s − φ_l) and only the terminal term E_cell I_cell remains.
For the whole cell it is Bernardi's balance Q = I_d (U_H,cell − E_cell) with I_d the discharge current. The mixing
term is a separate volumetric source; it appears in the identity as itself and is reported separately.

**Heat of mixing (A6 closed by the report; A22, A23 open).** The reference disables the particle-resolved heat of
mixing (`HeatMix = 0`; the documented term is Q_mix = −N_s·∇(H_s − H_Θ) inside the particles, BDM User's Guide 6.4
pp. 132, 312–313) and sets the porous-electrode flag `UseApproximateHeatOfMixing = 1`, which the documentation does
not describe. The report shows what the flag does: each porous electrode adds

```
Qmix_tot = iv_per1 * eta_conc_therm,   eta_conc_therm = Etherm − subst(Etherm, cs_surface, cs_average),
Etherm   = Eeq + dEeqdT*T                                         (variables, report §2.4.11.15.7, §2.4.12.16.8)
```

to its heat source `liion2.Qh`, which `ech1` passes to the heat equation. So the reference default is
`MIXING_HEAT=approx` in exactly this form (the literature idea is the same: Thomas & Newman 2003, S8, the relaxation
of the concentration difference between particle surface and average). Two points stay open. A22: the documented
thermoneutral voltage is E_eq − T ∂E_eq/∂T (UG p. 311; the report's own image `equ_ech1_5`), the variable uses
E_eq + T ∂E_eq/∂T; the difference exists only in the positive (∂E_eq/∂T = 0 in the negative). A23: in the positive,
E_eq comes from the material through its model input, and whether `subst(…, cs_surface, cs_average)` reaches that
input cannot be read from the report; if it does not, the positive's mixing heat is zero. The exact reimplementation implements
the variable as printed (`MIXING_HEAT=approx`, `ETHERM_SIGN=reference`, `MIX_POS=on`); Stage 2 reports the heat with
the alternatives (`ETHERM_SIGN=documented`, `MIX_POS=off`). No export can settle them (§29.5): the primary sources
(Rao & Newman 1997 Eq. 15; Thomas & Newman 2003 p. A180) support the documented minus sign, the reimplementation keeps the
reference's plus sign by default (register R4), and Stage 2 reports whether the digitised T(t) curve can distinguish
them.

**Thermal properties** (from the .mph, section 5 table): the jelly-roll layers are isotropic and distinct, so the roll
is anisotropic only through its layering. Laminate averages of one unit (derived): k_in-plane = 15.46 W m⁻¹ K⁻¹,
k_through = 1.194 W m⁻¹ K⁻¹ (ratio 12.9), ρc_p = 2.531×10⁶ J m⁻³ K⁻¹. The conduction time across half a roll,
(Th_roll/2)² ρc_p/k_through, is 64 s (derived), short against the cycle, which is why the reference's temperature
spread is about 2 K (T11).

### 4.8 Temperature coupling into the electrochemistry

In the reference, T enters the electrochemistry through F/(RT) in the kinetics, the factor RT/F in κ_D, and the
(T − 298 K) term of the positive OCP. Nothing else depends on temperature (κ, D, t₊⁰, D_s and i_0 are constants in
the .mph). The coupling is therefore weak: a 10 K rise changes F/RT by 3 % and the positive OCP by at most 3 mV (|dE/dT|
≤ 0.30 mV K⁻¹ in the table). Weak coupling still belongs in the monolithic Newton system from Stage 2 on (section 9.7,
item 1), because splitting it costs a fixed-point iteration per step for no gain.

The reference's global parameter `T = 298 K` is shadowed inside the component by the temperature field (ambiguity
A2): the electrochemistry runs at the local solved T, initially 293.15 K.

### 4.9 Integrated finite-volume residuals (critical)

Write every balance in **integrated** form over the control volume, never divided by the volume:

```
F_c = V_c (ε_l c_l,c − ε_l c_l,c^old)/Δt  +  Σ_faces N_f·n̂ A_f  −  V_c a_v i_loc,c / F
```

The divided form (F_c / V_c) puts 1/V_c into the Jacobian, which on graded meshes with 9 µm separators and 0.5 mm
in-plane cells spans many decades and slows Newton; in our CO₂R model it gave Jacobian entries of ~10⁹ in fine
cells and divergence (plasma guide §4.9). With the integrated form and fluxes computed once per face and scattered
with opposite signs, every balance (lithium, charge, energy) closes to round-off up to the row residuals.

### 4.10 Equations by stage

| Stage | Electrolyte (4.1) | Solid (4.3) | Kinetics (4.4) | Particles (4.5) | Heat (4.7) | Protocol (7) |
|---|---|---|---|---|---|---|
| 1 | 1D | 1D in electrodes; foils as boundary faces | yes | N_r shells | none (T fixed) | yes (global row) |
| 2 | 1D | 1D | yes | yes | lumped T(t) | yes |
| 3 | 2D | 2D incl. foils in-plane | yes | eliminated | none or 2D | yes |
| 4 | 1D local (×2 per sheet point) | 2D foil sheets + 3D plates | yes | eliminated | 3D, laminate roll | yes |
| 5 | 3D | 3D | yes | eliminated | 3D resolved | yes |

---

## 5. Material properties and tables

Every value is in `data/parameters.csv` with its COMSOL node, expression, SI value, stated source and status, and is
read by the code from that file (one source of truth; section 16). The table below is a reading aid.

| Property | Negative | Separator / core | Positive | Source in the .mph |
|---|---|---|---|---|
| layer thickness | 108 µm | 9 µm | 130 µm | globals `L_neg`, `L_sep`, `L_pos` |
| ε_l | 0.503 | 0.4 | 0.63 | globals; sep1 |
| ε_s (active) | 0.471 | — | 0.297 | 1 − ε_l − filler (fillers 0.026, 0.073) |
| κ_eff/κ, D_eff/D | ε_l^3.3 = 0.1036 | ε_l^1.5 = 0.2530 (COMSOL Bruggeman option, documented) | ε_l^3.3 = 0.2177 | user-defined `epsl^brugg`; sep "Bruggeman" |
| σ_s | 100 S m⁻¹ | — | 3.8 S m⁻¹ | `Ks_neg`; mat7 |
| r_p, D_s | 12.5 µm, 3.9e-14 m² s⁻¹ | — | 8 µm, 1.0e-13 m² s⁻¹ | globals |
| c_s,max, c_s,0 | 26390, 14870 mol m⁻³ | — | 22860, 3900 mol m⁻³ | globals; mat7 |
| i_0,ref at (c_s,ref, c_l,ref) | 1.1 A m⁻² | — | 0.8 A m⁻² | globals |
| k, ρ, c_p (heat) | 1 W m⁻¹K⁻¹, 1350 kg m⁻³, 1437 J kg⁻¹K⁻¹ | 0.35, 1000, 1980 | 1.58, 2328, 1296 | ht solid3/2/4, no source |

| Material | σ (S m⁻¹) | k (W m⁻¹ K⁻¹) | ρ (kg m⁻³) | c_p (J kg⁻¹ K⁻¹) | Where |
|---|---|---|---|---|---|
| aluminium (positive foils, tabs, plates, pole) | 3.774e7 | 238 | 2700 | 900 | COMSOL library |
| copper (negative foils, tabs, plates, pole) | 5.998e7 | 400 | 8960 | 385 | COMSOL library |
| structural steel (can, lid) | (4.032e6; not in the electrical problem) | 44.5 | 7850 | 475 | COMSOL library |
| rubber (insulators) | — | 0.5 | 1100 | 1900 | COMSOL library |
| air (gaps; conducting solid) | — | k(T) polynomial | pM/(RT) | c_p(T) polynomial | COMSOL library (`docs/extracted/dmodel_feature_dump.txt`, mat8) |

**Tables.** All four tables are in `data/tables/` with provenance headers and are plotted in
`docs/figures/tables_overview.png`. Interpolate with AD-safe code:

```julia
"""Piecewise-cubic Hermite evaluation, AD-safe: the interval index comes from a Float64 comparison,
the polynomial is evaluated on the Dual itself."""
function hermite_eval(t::Table, x::Real)
    xv = ForwardDiff.value(x)                              # comparisons only
    i = clamp(searchsortedlast(t.x, xv), 1, length(t.x) - 1)
    h = t.x[i+1] - t.x[i]
    s = (x - t.x[i]) / h                                   # Dual arithmetic from here on
    h00 = (1 + 2s) * (1 - s)^2;  h10 = s * (1 - s)^2
    h01 = s^2 * (3 - 2s);        h11 = s^2 * (s - 1)
    return h00 * t.y[i] + h10 * h * t.m[i] + h01 * t.y[i+1] + h11 * h * t.m[i+1]
end
```

Outside the table: the extrapolation rule of the .mph for that table (section 4.6), implemented explicitly (linear
with the end slope, or the end polynomial continued), and **logged** with the number of evaluations outside the
range, so the extrapolation never acts silently.

---
## 6. Boundary and interface conditions

### 6.1 The rule for Dirichlet values (lesson from our builds)

**Impose a boundary value through the boundary face flux, never by overriding a control volume's residual row.** The
boundary value acts as a ghost neighbour at the half-cell distance h₀ from the first control-volume centre. In our
CO₂R model, overriding the first cell's row with φ_s = V decoupled the boundary current and broke charge
conservation (|Δi|/i ≈ 2); the ghost-face flux keeps the row's balance intact and conserves current exactly.

```julia
# terminal face of the positive pole, potential E (global unknown), first CV at distance h0, face area A
i_face = -sigma_f * (E - phi_s[c]) / h0        # current density from the terminal into the CV (A m^-2), positive into the cell
F[phis_idx(ly, c)] -= i_face * A               # added like any other face flux (sign: inflow)
I_terminal_out += -i_face * A                  # accumulated for the terminal-current equation (section 6.2)
```

### 6.2 Terminals: ground and the cycling controller

- **Negative terminal (ground):** φ_s = 0 on the top face of the negative pole (boundary 6786 in the reference),
  through the ghost face. No contact resistance (the reference's electric ground has contact resistance off).
- **Positive terminal:** φ_s = E_cell on the top face of the positive pole (boundary 6527), through the ghost face.
  E_cell is a global unknown. The terminal-current row closes the system:

```
R_I = Σ_{terminal faces} (current from the terminal into the cell) − I_cell = 0
R_mode = I_cell − I_set(mode)        (CC and rest modes)      or      E_cell − 4.2 V    (CV mode)
```

  Both rows are sparse: R_I touches only the terminal-face control volumes plus I_cell; R_mode touches one unknown.
  The reference's probe reports E_cell as the average of φ_s over boundary 6527; with a ghost-face Dirichlet value
  that average is E_cell itself.
- **How the reference implements both** (report, section 28.8): the ground is a pointwise elemental constraint
  φ_s = 0 on boundary 6786; the terminal is the elemental constraint φ_s − φ_s0 = 0 on boundary 6527 with φ_s0 a global
  unknown, whose equation `test(phis0)*Icell` makes the constraint force (the terminal current) equal I_cell; the
  mode equation is `CC_CH (I_ch − I_cell) + CC_DCH (I_cell − I_dch) = 0` in the CC states, with I_dch = −Q_cell/3600 s
  and I_ch = +Q_cell/3600 s; the CV state holds φ_s0 = 4.2 V. Our R_I and R_mode rows are the same equations.
- **Grounding check.** With the negative grounded, every potential is determined: φ_l is fixed relative to φ_s by the
  kinetics, so there is no electrolyte gauge to set (unlike our CO₂R cathode, where φ_L needed a gauge). A floating
  potential in a test (both terminals removed) shows up as one near-null vector; use it as a test of the null-vector
  diagnostic (section 9.9).

### 6.3 Internal interfaces

| Interface | Electrolyte (c_l, φ_l) | Solid (φ_s) | Heat (T) |
|---|---|---|---|
| electrode ↔ separator | continuous concentration and flux; continuous potential and current (two-point flux with harmonic-mean effective coefficients) | no solid current into the separator (zero flux) | continuous T and heat flux |
| electrode ↔ foil | no electrolyte flux (foil is not an electrolyte domain) | continuous φ_s and current; harmonic mean of σ (100 or 3.8 S m⁻¹ against ~10⁷ S m⁻¹: the electrode side sets the face conductance) | continuous |
| separator ↔ core (roll centre) | continuous: the core is electrolyte-filled separator in the reference (ambiguity A3) | — | continuous |
| foil ↔ tab ↔ connector plate ↔ pole | — | continuous (no contact resistance in the reference) | continuous |
| roll outer surface ↔ air gap / can | no flux | no current (the outermost layer is a separator or electrode; the can is not in the electrical problem) | continuous |
| any ↔ air, rubber, steel | — | — | continuous; air treated as a conducting solid (no convection or radiation inside the can) |

**Assembly pair in the reference.** The geometry is a COMSOL assembly of two objects (the rolls with the can; the
tabs with the connector plates and poles), joined by the identity pair `ap1`. Across it the reference imposes
continuity weakly: Nitsche-type terms with a penalty for φ_l, φ_s and c_l (`liion2` Continuity 1) and "Nitsche
constraints" for T (`ht` Continuity 1); report §2.4.8, §2.5.6, section 28.7. In the continuum this is plain continuity
of value and normal flux, which the rows above impose strongly. The difference is a discretisation one (D7 in the
deviation register, §25.3).

**Harmonic means at material interfaces.** For a face between control volumes L and R with half-distances d_L and d_R
and coefficients k_L, k_R, the face conductance is A / (d_L/k_L + d_R/k_R). This is exact for 1D conduction across
the interface and is the only stable choice when the coefficients differ by 10⁶ or more (foil against electrode,
copper against electrolyte heat conduction).

**The roll core.** The reference's separator selection includes the two roll cores (domains 228 and 229, 43.4 cm³
each, decoded). They are electrolyte-filled separator with ε_l = 0.4 and separator thermal properties, even though
the Air material is also assigned to them (the physics features override it). This lets ions pass across the core
between the innermost layers of the same roll, which is consistent with slide 22 ("the two last negative electrodes
are discharged … from the side, from the unpaired inner positive electrodes"). Reproduce it (`CORE=separator`);
`CORE=inert` (no electrolyte, insulating) is a labelled sensitivity.

### 6.4 Exterior boundaries

- Electrolyte: no flux of salt or ionic current through any exterior face (the reference's No Flux and Insulation
  defaults).
- Solid: insulated except the two terminal faces.
- Heat: convective flux on the outer faces of the can, lid and pole-insulator domains (the reference's selection
  "Explicit 12", ten domains), thermal insulation elsewhere (in practice only internal-looking exterior faces remain):

```
−k ∇T·n̂ = h (T − T_ext),     h = 5 W m⁻² K⁻¹,  T_ext = 293.15 K      (from the .mph; h has no stated source)
```

  Implement it as a ghost face with conductance A/(d/k + 1/h), which combines the half-cell conduction and the film in
  series and keeps the boundary row's balance intact.
- **Mirror plane** (half-cell models): zero normal flux of every quantity on the plane between the rolls. Verify the
  symmetry assumption once with a coarse full cell (section 14.7).

### 6.5 What the reference does not include (and we therefore do not add by default)

Contact resistances (tab–plate, electrode–foil), double-layer capacitance, SEI or film resistance, side reactions,
temperature dependence of κ, D, t₊⁰, D_s and i_0, convection and radiation inside the can, mechanics and volume change.
Each is a candidate extension for Stage 6, behind a switch, off by default (section 21.1).

---

## 7. The charge–discharge protocol

### 7.1 The reference protocol

From the .mph (Charge–Discharge Cycling 1) and the decoded voltage table (`data/protocol.csv`):

| Step | Mode | Control | Ends when | Reference switch time |
|---|---|---|---|---|
| 1 | CC_DCH | I_cell = −I_1C | E_cell ≤ 2.8 V | 3079.165 s (crossing interpolated at 3060.6 s) |
| 2 | OC_DCH | I_cell = 0 | rest time 500 s elapsed (reference: 505.000 s; A19) | 3584.165 s |
| 3 | CC_CH | I_cell = +I_1C | E_cell ≥ 4.2 V | 6143.434 s (crossing interpolated at 6067.7 s) |
| 4 | CV_CH | E_cell = 4.2 V | \|I_cell\| ≤ I_1C/20 = 0.860 A | 7297.849 s |
| 5 | OC_CH | I_cell = 0 | rest time 500 s elapsed (reference: 505.000 s) | 7802.849 s; cycle counter = 1, stop |

with I_1C = Qcell/3600 = 17.21 A (T1), Qcell = ∫_{intop3} 21190 mol m⁻³ × (0.9 − 0.01) × F × ε_s,pos dV. The integral
runs over 374 of the 400 positive-electrode domains (decoded: the 26 excluded domains, 7.68 cm³, are the innermost
positive coating around each roll core, which faces no negative electrode). The number 21190 mol m⁻³ is not c_s,max (22860); its origin is unstated (ambiguity A9). It only sets
the current; use it as given.

### 7.2 The protocol as a state machine

```julia
@enum Mode CC_DCH OC_DCH CC_CH CV_CH OC_CH DONE

struct ProtocolState
    mode::Mode
    t_start::Float64           # time the current mode started
    cycle::Int
end

"Prescribed equation for the mode (section 3.3); returns the residual of R_mode."
mode_residual(m::Mode, E, I, P) = m == CC_DCH ? I + P.I1C :
                                  m == CC_CH  ? I - P.I1C :
                                  m == CV_CH  ? E - P.Vmax :
                                                I                        # rests

"Event functions; a sign change from + to − ends the mode."
function event_value(m::Mode, t, E, I, st, P)
    m == CC_DCH && return E - P.Vmin
    m == CC_CH  && return P.Vmax - E
    m == CV_CH  && return abs(I) - P.I1C / 20
    (m == OC_DCH || m == OC_CH) && return P.t_rest - (t - st.t_start)
    return Inf
end
```

The mode is a discrete state, held fixed inside a time step. Never encode the protocol with max/min or smoothed step
functions of E or I inside the residual: that creates non-smooth rows that stall Newton (section 9.7, item 8) and
blurs the event times.

### 7.3 Event location

When the event value changes sign over an accepted step [t_n, t_n+1]:

1. Estimate the crossing t* from the event values at the two ends (and at t_n−1 for a quadratic estimate).
2. Reject the step and re-solve from t_n with Δt = t* − t_n; repeat until |event value| ≤ tolerance (1 mV for the
   voltage limits, 10⁻⁴ I_1C for the current limit, 10⁻³ s for the rest timer). Two or three re-solves suffice.
3. Switch the mode at t*, cache the state before and after (section 13), and **re-initialise consistently**: the
   differential unknowns (c_l, c_s, T) are continuous across the switch; the algebraic ones (φ_l, φ_s, E_cell, I_cell)
   jump. Solve the algebraic subsystem at fixed differential unknowns (one stationary Newton solve, the same as the
   initialisation at t = 0), then restart the integrator at first order with Δt = 1 s (the reference's initial step).

The reference performed the equivalent re-initialisation ("Enforcing consistency of the reinitialized state using
Backward Euler with artificial time step", solver log) but located the events only at step ends.

### 7.4 Two protocol modes for verification

- `PROTOCOL=events` (default): the physically correct protocol of section 7.3, events located to tolerance.
- `PROTOCOL=replay`: the mode switches are imposed at the reference's switch times (3079.165, 3584.165, 6143.434,
  7297.849, 7802.849 s) regardless of the event values. This reproduces the reference's late switches (its CC charge
  runs to 4.2144 V) and makes the whole voltage curve comparable point by point with T2.

Compare both: the replay mode verifies the model; the event mode is the model.

### 7.5 Initial state

At t = 0: uniform c_l = 1000 mol m⁻³ (the reference's Initial Values; ambiguity A1), uniform c_s at x₀ = 0.5635 and
y₀ = 0.1706, T = 293.15 K, mode CC_DCH. The potentials are not initial data. The reference computes them in two steps
(report, section 28.6):

1. **Current Distribution Initialization: a primary current distribution.** Unknowns φ_l, φ_s, I_cell and φ_s0 only
   (c_l, c_s, T and the cycling states frozen at their initial values); in both electrodes the kinetics are replaced
   by the constraint φ_s − φ_l = E_eq(x₀ or y₀) and i_v = 0; Ohm's law in the electrolyte (with the diffusion term at
   uniform c_l, i.e. zero) and in the solids; I_cell = I_dch. The problem is linear in the potentials. Stationary
   solver, relative tolerance 10⁻⁴; it converged in one Newton iteration (solver log).
2. **Consistent initialisation by the BDF solver** ("Backward Euler with artificial time step", solver log): the
   algebraic unknowns are re-solved with the full (secondary) kinetics at the frozen concentrations. The stored
   E_cell(0) = 4.0786 V is consistent with this state, not with step 1 (132 mV below the open-circuit voltage, more
   than a primary distribution's ohmic loss can give at 1C; inference, ambiguity A24).

Our reimplementation does the same: solve the primary problem (it is the anchor of section 9.8), then solve the full algebraic
system at fixed concentrations, and compare both E_cell values with 4.0786 V (T3); the one that reproduces it decides
A24 (no export exists, §29.5). Section 9.8 gives the anchor sequence that makes the second solve robust.

---

## 8. Parameters and data sources

### 8.1 Where the numbers live

| File | Content |
|---|---|
| `data/parameters.csv` | 148 rows: every global parameter, physics setting and material property of the .mph, plus 9 implicit values printed by the model report (ids `report:*`); columns id, group, COMSOL node and name, expression, SI value, unit, description, used in model, COMSOL-stated source, primary source, DOI, status, notes |
| `data/tables/*.csv` | Eeq_neg, Eeq_pos_LMO, dEeqdT_pos_LMO, electrolyte conductivity, each with a provenance header |
| `data/geometry.csv`, `data/geometry_domains.csv` | cell and roll dimensions; per-domain bounding boxes and volumes decoded from the mesh |
| `data/protocol.csv` | the protocol and its event timeline |
| `data/solver_settings.csv` | the reference's study and solver settings and run statistics |
| `data/derived_quantities.csv` | every derived number quoted in this guide, with its formula |
| `data/comsol_reference/` | the decoded voltage table and temperature extremes |

The code reads parameters from `data/parameters.csv` and tables from `data/tables/`, never from numbers typed into
source files. A parameter whose provenance changes is changed in one place.

### 8.2 Provenance status vocabulary

| Status | Meaning |
|---|---|
| from COMSOL model, primary source NOT yet opened | the .mph cites a source; nobody has opened it to check the number |
| from COMSOL model, no source stated in the .mph | the .mph gives the value without a citation |
| COMSOL built-in material library value, no source stated | aluminium, copper, steel, rubber, air |
| derived in COMSOL model from other parameters | e.g. ε_s = 1 − ε_l − filler |
| defined in COMSOL model but not referenced by any active feature | e.g. `cl_0`, `csmax_pos`, mat7 D(T) |
| COMSOL model setting | an option, not a physical value |
| verified: <source, page/table/eq.> | after someone opened the primary PDF and found the value (none yet) |

**Rule (from our CO₂R work):** a value is verified only by opening the primary PDF and finding it. Databases, citing
papers, agent summaries and memory are leads, not sources. When a source is paywalled, give the user its DOI and
what is needed from it, and wait for the PDF. `docs/sources_to_fetch.md` lists them in priority order.

### 8.3 The primary sources the .mph cites

| Source | DOI | Values the .mph attributes to it |
|---|---|---|
| Doyle, Newman, Gozdz, Schmutz, Tarascon, J. Electrochem. Soc. 143, 1890 (1996) | 10.1149/1.1836921 | electrolyte D, κ(c), t₊⁰, d ln f/d ln c, nominal concentration |
| Srinivasan & Wang, J. Electrochem. Soc. 150, A98 (2003) | 10.1149/1.1526512 | LMO E_eq(y), dE_eq/dT(y), c_s,max, σ, D(T) (unused) |
| Qi et al., J. Electrochem. Soc. 161, F3010 (2014) | 10.1149/2.0031411jes | LMO Young's modulus, Poisson's ratio (unused) |
| Nitta et al., Materials Today 18, 252 (2015) | 10.1016/j.mattod.2014.10.040 | LMO density (unused) |

The remaining physical parameters (particle sizes, diffusivities, porosities, kinetics, the negative OCP, thermal
properties) carry no citation in the file. The negative OCP was imported from a file named `li_battery_1d_Eeq_neg.txt`
and the window title of the model translates as "Li-ion battery isothermal model, 1D", so the parameter set appears
to descend from a 1D isothermal example; Doyle et al. 1996 is the first place to look for each of them (S1).

---
## 9. Numerical methods

**Decided 12 October 2026 (§29.2):** the production discretisation is vertex-centred (CVFE), not the cell-centred
scheme written out below. The mesh generation, AD, assembly, linear-algebra and diagnosis material of this section
carries over unchanged; the ghost-face Dirichlet rule and the harmonic face means are replaced by nodal constraints and
element-wise coefficients (§29.2, item 1). Cell-centred FV remains available for comparison studies.

### 9.1 Finite-volume mesh

Cell-centred finite volumes throughout. Every unknown lives at a control-volume centre except E_cell and I_cell
(global). The mesh is built from structured blocks, assembled into one face list (cells, faces with area, centre
distance and the two neighbours), so the residual is a loop over cells and faces regardless of stage.

```
|-- w[1] --|-- w[2] --|-- ... --|-- w[N] --|
|    c₁    |    c₂    |         |    c_N   |
x_f[1]     x_f[2]                x_f[N+1]          faces
      h[1] = x_c[2] − x_c[1]   (centre-to-centre distance, used in every flux)
h0 = x_c[1] − x_f[1]            (half distance from a boundary face to the first centre: ghost-face fluxes)
```

**Graded lines.** Reuse the graded-mesh function of the plasma guide (§10.1) for one- and two-sided grading; q is
the ratio of the largest to the smallest cell, not a per-cell growth factor.

```julia
"""graded_one_sided(N, L; q, fine_at=:right) -> (x_faces, x_centres, widths); q = largest/smallest width."""
function graded_one_sided(N::Int, L::Float64; q::Float64 = 1.5, fine_at::Symbol = :right)
    r = N > 1 ? q^(1 / (N - 1)) : 1.0
    w = [r^(i - 1) for i in 1:N]                 # fine at the left
    fine_at === :right && reverse!(w)
    w .*= L / sum(w)
    xf = [0.0; cumsum(w)]
    return xf, (xf[1:end-1] .+ xf[2:end]) ./ 2, w
end
```

**Through the thickness (n).** Each layer is its own graded line, so every material interface is a face.

| Layer | Starting estimate | Grading | Decided in |
|---|---|---|---|
| negative coating, 108 µm | 8 CVs (reference: 12 uniform linear elements) | two-sided, q = 1.5, finer at the separator and at the foil | Stage 1 mesh study |
| separator, 9 µm | 3 CVs (reference: 2) | uniform | Stage 1 |
| positive coating, 130 µm | 8 CVs (reference: 12) | two-sided, q = 1.5 | Stage 1 |
| Cu foil 13 µm, Al foil 9 µm | 1 CV | — | Stage 3 (check 2) |
| roll core | 4–8 CVs across | uniform | Stage 3 |

Why refine at both ends of an electrode: early in discharge the reaction concentrates next to the separator (slide
17), late in discharge next to the foil where the electrode is least utilised (slide 18).

**Particles (r).** N_r spherical shells per electrode CV. Start with the reference's 10 **equal-volume** shells (its
vertices at (i/10)^(1/3) r_p are exactly that). Equal volume puts the thinnest shell at the surface, where the
gradients are. Shell faces r_f, centres at the volume-weighted mean radius; face areas 4π r_f²; volumes
(4π/3)(r_f,i+1³ − r_f,i³). The surface concentration comes from the outermost shell by the ghost-face rule:
c_s,surf = c_s,N − (i_loc/F)(r_p − r_N)/D_s. Mesh study: N_r = 10, 20, 40 in Stage 1.

**Along the sheet (s) and around the ends.** The reference's cross-section (section 4 of
`docs/comsol_model_summary.md`) is a racetrack of 8 windings built from:

- a left half-annulus centred at C_L = (−75, 5.75) mm (work-plane coordinates), outer radius 5.5 mm, 65 layers;
- a right half-annulus centred at C_R = (75, 5.75 + 0.258) mm, outer radius 5.242 mm, 57 layers;
- straight strips joining them, offset by one unit (516 µm) on one side so that the layers form one continuous sheet;
- the mirror image about y = 0 (the second roll).

Build it as blocks: in each half-annulus, polar cells (r through the layers, θ around); in each straight part,
Cartesian cells (n through the layers, x along). Choose **one common set of breakpoints** in x for all straight
layers (in work-plane x: the junctions with the half-annuli at ±75 mm, the joint of the left and right strips at 0,
the end of the short strip and the partition line `ls1` at 62 mm, the tab edges at −60, −42, 40 and 58 mm; report
§2.2.2.1, guide §28.9) and
one common angular subdivision for all half-annuli. Then every face between a layer and the next layer (the same
winding, or the next winding across a separator) matches one-to-one: the mesh is conforming and orthogonal (radial
and angular faces in the annuli, Cartesian faces in the strips, aligned at the junctions). The two-point flux
approximation is then exact up to the mesh resolution, with no cross-diffusion correction.

Annular metrics (per unit height): radial face at r_f spanning Δθ has area r_f Δθ; angular face spanning [r_i, r_o]
has area r_o − r_i; cell area (r_o² − r_i²) Δθ/2; centre-to-centre distance in θ measured along the arc at the
centre radius.

Starting estimates (to be replaced by the Stage-3 and Stage-4 studies): Δs ≈ 3 mm in the straight parts, refined to
≤ 0.5 mm over 5 mm around each tab edge and each sheet end; 12 cells per half-annulus in θ. For comparison, the
reference (counted on its decoded mesh, §24.4) has 15 elements along a 75 mm straight piece, graded from 32.7 mm at the
roll end to 0.01 mm at the centre joint where the sheet ends; one 32.7 mm element spans the positive-tab location
(x = 29.5–47.5 mm) in the straight domains checked. Through the thickness it has 12 uniform elements per electrode
coating, 2 per separator and 1 per foil.

**Up the roll (z).** Graded toward the top, where the tabs collect the current: start with 12 cells and q = 3 (the
reference used 6 elements, nodes at z = 98.0, 124.5, 146.8, 164.9, 178.6, 188.2, 193.5 mm). Decided in Stage 4.

**Tabs, plates, poles, can, lid, insulators, air.** Structured hexahedral blocks from the decoded bounding boxes
(`data/geometry_domains.csv`); the poles' octagonal sections become squares of the same area (check the volume
against the decoded value; record the approximation). The tabs are 18 mm × 1.5 mm × foil thickness: one CV through
the thickness, 6 across the width, 3 in height (the reference swept them with 3 elements).

**Mesh studies change the cell count and the grading ratio together.** In our CO₂R model the error was set by the
finest cell at the reacting face; refining the count at a fixed ratio moved it too slowly to show convergence, and
both model variants converged to ≤ 0.25 % only when count and ratio were refined together (ours). Here the analogues
are the first electrode CV next to the separator and the outermost particle shell. Fit the error model
y = y∞ + a h_min + b h_max² to three or more meshes and choose the production mesh from the fit before running it;
in another of our CO₂R models the prediction from the fit (33.87) matched the run (33.93) (ours).

### 9.2 Transformed unknowns

Section 3.6 lists them. Two derived quantities used everywhere are computed directly from the unknowns:

```julia
cl   = exp(clamp(u[lnc_idx(ly, c)], -20.0, 10.0))        # mol m^-3; the clamp only guards exp, never the unknown
xsurf = surface_stoichiometry(u, ly, c, i_loc)            # ghost-face extrapolation from the outer shell
```

Clamp only the argument of `exp` and of table lookups; never clamp the unknowns themselves inside the residual.

### 9.3 Fluxes

**Salt and ionic current at a face** between control volumes L and R (positive from L to R):

```
i_l,f = −κ_f (φ_l,R − φ_l,L)/h  +  κ_D,f (u_R − u_L)/h                 u = ln c_l
N_f   = −D_f (c_l,R − c_l,L)/h  +  t₊⁰ i_l,f / F
```

with κ_f, κ_D,f, D_f the harmonic means of the cell values (each evaluated at its own cell's c_l and T, then
averaged; never evaluate a property at a face-averaged state). Because the binary-electrolyte formulation eliminates
the potential from the salt balance, the salt flux has no drift term proportional to c_l and needs no upwinding or
exponential fitting (unlike the plasma guide's charged species, §10.3). Computing i_l,f once and using it in both
the charge balance and the salt flux makes lithium and charge conserve together.

**Solid current:** i_s,f = −σ_f (φ_s,R − φ_s,L)/h, σ_f harmonic. **Heat:** q_f = −k_f (T_R − T_L)/h, k_f harmonic.

**Particle shells:** N_r,f = −D_s (c_s,o − c_s,i)/(r_c,o − r_c,i) across each shell face, times 4π r_f²; the
outermost face carries the reaction flux i_loc/F × 4π r_p² per particle. Write the shell balance per unit volume of
electrode by multiplying the per-particle balance by the particle number density 3ε_s/(4π r_p³); the reaction term
then matches a_v i_loc/F exactly.

**Boundary faces** use ghost values at h₀ (section 6.1).

### 9.4 Exact Jacobians: automatic differentiation

> **One rule:** every production solve uses an exact Jacobian from forward-mode automatic differentiation. Finite
> differences are acceptable only to bring up Stage 1 and to spot-check the AD Jacobian.

**Why finite differences fail here.** The rows span many decades: a copper-foil face conductance σ A/h is of order
6×10⁷ S m⁻¹ × A / (13 µm) while the kinetic coupling of the same potential is a_v i_0 F/(RT) V ≈ 10⁵ × 1 × 40 × V. A
forward-difference step leaves truncation errors in the large diagonal entries that bury the kinetic coupling. In our
CO₂R model the same effect buried a kinetic entry near 40 beside a diagonal near 4×10⁷, and Newton stalled at
‖F‖∞ ~ 10⁻³ at every stage past the first; ForwardDiff fixed it and was about 6× cheaper per Jacobian (ours; Brady
et al., J. Electrochem. Soc. 168, 113501 (2021), doi 10.1149/1945-7111/ac3274, report the same for porous-electrode
models).

**Type-generalisation checklist** (every function the residual calls):

1. Scalar arguments `::Real`, vectors `AbstractVector{<:Real}`; never `::Float64`.
2. Work arrays `zeros(eltype(u), n)`, never `zeros(n)`.
3. Accumulators seeded with `zero(ElT)`.
4. No `Float64(x)`, `convert(Float64, x)`, `round` or `floor` on anything that carries a derivative. Table lookups
   find the interval from `ForwardDiff.value(x)` and evaluate the polynomial on `x` (section 5).
5. Constant data (tables, mesh, parameters) stay `Float64`.
6. **Never name a type parameter `T`.** In this model T is the temperature, exactly the clash of our CO₂R build, where
   a `where {T<:Real}` silently shadowed the global temperature and produced wrong-type errors far from the cause.
   Use `ElT`.
7. Branches on values are fine; make every branch smooth enough for Newton (C¹ interpolants, smooth regularisations).

**Spot check** after every change to the residual: the AD Jacobian against central differences on 50 random columns
at a mild converged state (plasma guide §10.4 gives the code). For sparse assembly, compare **column by column with
unit seeds** against a dense ForwardDiff Jacobian on a small mesh; in a larger CO₂R model of ours this check found zero
difference this way. Do not use random directional derivatives for this check: the AD of x/expm1(x)
carries ~10⁻⁷ round-off for 10⁻¹⁰ < |x| < 10⁻⁵ and makes the comparison noisy (ours).

**Hand-derived Jacobians go stale.** Our analytic Jacobian was 8.7–48.6× faster than AD and exact to round-off,
until an audit changed the physics; it then no longer matched the residual and was disabled (2026-10-05, ours). Use
AD. If profiling ever demands an analytic block, keep a row-by-row comparison with AD in the test suite and run it on
every change.

### 9.5 Jacobian assembly at scale

| Stage | Unknowns | Assembly |
|---|---|---|
| 1, 2 | ≤ 10³ | dense `ForwardDiff.jacobian!` with a `JacobianConfig` built once (chunk 12), converted to sparse |
| 3–5 | 10⁵–10⁶ | element-by-element AD (below), pattern fixed by the mesh |
| any | — | coloured AD (SparseConnectivityTracer + SparseMatrixColorings + DifferentiationInterface) as a cross-check |

**Element-by-element AD (production for Stages 3–5).** Assemble the Jacobian from small local derivatives, as a
finite-element code does:

- for each control volume, `ForwardDiff.jacobian` of its source terms (kinetics, particle shells, heat sources,
  transient terms) with respect to its own unknowns;
- for each face, `ForwardDiff.jacobian` of the face fluxes (salt, ionic current, solid current, heat, and the face
  work for the Joule heat) with respect to the two adjacent cells' unknowns, scattered with opposite signs into both
  rows;
- for the global rows (terminal current, mode equation), the derivatives with respect to the terminal-face CVs and
  the globals.

Write the residual as the same loop over cells and faces calling the same `cell_source` and `face_flux` functions,
so the residual and the Jacobian can never disagree. A larger CO₂R model of ours assembled its 6.2×10⁵-unknown Jacobian this
way and matched ForwardDiff on the full residual to round-off on every column tested (ours).

**Keep dense rows and columns out of any colouring.** One row that depends on every cell forces every column into its
own colour: in one of our CO₂R models a single row summing a quantity over every cell raised the colour count from
87–92 to 927–960 and made sweeps 8.5× slower (158 to 18.5 min) until each cell's contribution became its
own unknown (2026-10-10, ours). Here the terminal-current row is sparse (terminal-face CVs only), so it is safe. Two
designs would create dense rows and must be avoided: computing I_cell as a volume integral of a_v i_loc over all
electrodes (use the terminal-face current instead; it is equal by charge conservation and sparse), and a Qcell-type
integral inside the residual (compute I_1C once, outside).

**Probe the sparsity pattern at a physical state plus two random perturbations.** At a symmetric or equilibrium
state some derivatives vanish exactly (at OCV, ∂i_loc/∂c_l is zero because the bracket is zero), the probed pattern
misses them, and Newton later stalls at a non-solution. In our CO₂R model a pattern probed at an extreme anchor came
out dense instead (677,293 entries and 2551 colours against 50,525 and 92) because dual parts were NaN there (ours).
Probe at the OCV state perturbed twice with a fixed seed.

### 9.6 Linear algebra by problem size

| Unknowns (global) | Linear solver | Where |
|---|---|---|
| ≤ 5×10³ | sparse LU (UMFPACK, `lu`/`lu!`), symbolic analysis reused | Stages 1, 2 |
| 5×10³ – 2×10⁵ | UMFPACK with persistent symbolic analysis (section 11.2) | Stage 3, coarse Stage 4 |
| 2×10⁵ – 2×10⁶ | Pardiso (MKL, `Pardiso.jl`), multithreaded, settings below; FGMRES fallback with the factors as preconditioner | Stages 4, 5 |
| > 2×10⁶ | Newton–Krylov: FGMRES with a physics-block preconditioner (exact per-cell blocks, algebraic multigrid on the potential and heat operators) | full-cell Stage 5 at fine meshes |

**Lessons from our large solves (each cost days to find; a larger CO₂R model of ours, October 2026):**

- **Memory, not time, is the limit for direct solvers.** UMFPACK held more than 57 GB and spent 28 min in one
  single-threaded factorisation at 6.2×10⁵ unknowns; Pardiso factorised the same system in 10.2 GB (peak 15.5 GB,
  1.09×10⁹ factor non-zeros). Our code had also been factorising twice per iteration; one factorisation with `lu!`
  reusing the symbolic analysis is the rule.
- **Turn off weighted matching in Pardiso:** `iparm(13) = 0`. With the default MC64 matching our solves had relative
  residual 2×10¹⁰; with it off, 1.7×10⁻⁶. The cause was a block structure in which each local potential block was
  singular on its own (set only through neighbours). The battery has the same structure: the potential of an isolated
  electrode layer is set only through its foil and the electrolyte.
- `iparm(2) = 3` (parallel nested dissection), `REAL_NONSYM` matrix type, the CSC arrays passed as the CSR arrays of
  the transpose (`fix_iparm!(:N)` and the transposed-solve flag), threads = `Threads.nthreads()`.
- **Equilibrate rows before a direct solve** (divide each row and its right-hand side by the row's largest entry).
  Here rows span foil conductances near 10⁷ and particle rows near 10⁻⁶: more than 12 decades. This is a linear-solve
  detail only; the Newton kernel never measures a scaled residual.
- **Recompute the linear residual yourself** after every solve, ‖Jx − b‖∞/‖b‖∞. Keep an iterative-refinement sweep only
  if it lowers that residual by at least 10 %; if the solve misses 10⁻⁹, switch to Krylov.
- **Flexible GMRES, not GMRES,** with the (adaptively perturbed, hence varying) Pardiso factorisation as right
  preconditioner. Plain GMRES reported 10⁻⁹ while the true residual stayed at 9×10⁻⁶ and Newton stalled; FGMRES
  (`Krylov.fgmres`, absolute tolerance 10⁻⁹‖b‖, memory 100) solved to 10⁻⁹–10⁻¹⁰ in 4–30 iterations (ours).
- Order the unknowns CV by CV with the strongest coupling fastest (section 3.4) and let nested dissection do the
  rest.

### 9.7 Why naive Newton fails on this system

A textbook damped Newton (finite-difference Jacobian, residual-norm line search, start at φ = 0) fails here in
several independent ways. Implement every treatment from the start.

1. **Monolithic coupling.** The potentials are algebraic (no double-layer capacitance), coupled to the
   concentrations through exponential kinetics and to each other through four networks (electrolyte, electrode
   solid, foils, plates). Segregated schemes need many outer iterations: the reference ran five segregated groups
   with up to 10 iterations and Anderson acceleration per step. One residual, one Jacobian, one linear solve for all
   unknowns (with the particles condensed, section 9.10) removes the outer loop. Temperature joins the monolithic
   system from Stage 2 on.
2. **Exact Jacobian** (section 9.4).
3. **Conductance disparity.** Foil and electrode conductances differ by 10⁵–10⁷; the electrode–foil faces need
   harmonic means (section 9.3) and the linear solver needs row equilibration (section 9.6). Never scale rows inside
   the Newton kernel: in our CO₂R model row scaling crushed the kinetic feedback (~40) against the conduction
   diagonal (~4×10⁷) and Newton ignored it (ours, V7 guide §9.4 item 5).
4. **Exponential kinetics from a bad start.** Starting from φ = 0 puts η ≈ −E_eq ≈ −4 V in the positive, and
   exp(0.5 × 39.6 × 4) ≈ 10³⁴: the first residual is meaningless and so is the first Newton step. Start from the
   exact open-circuit state (section 9.8) and guard the potential step (section 9.10).
5. **Bounded stoichiometry.** A full Newton step can push x or y outside (0, 1): the OCP then extrapolates and i_0
   takes the square root of a negative number. The fraction-to-boundary guard (section 9.10) prevents it.
6. **Steep OCP at the ends.** The positive OCP falls from 3.87 V at y = 0.975 to 3.59 V at y = 0.995 (table), and the
   negative OCP rises steeply as x → 0.05. The discharge ends there, at the 2.8 V event: smaller time steps and more
   Newton iterations near the end of discharge are expected, not a bug.
7. **Algebraic jumps at mode switches.** At each event the current or voltage changes discontinuously; the potentials
   jump. Re-initialise consistently (section 7.3) instead of letting the first BDF step absorb the jump.
8. **Non-smooth terms.** A clamp, max, min or abs of an unknown inside the residual makes the Jacobian jump. In a larger
   CO₂R model of ours a minor species' mass fraction clamped at zero stalled every sweep at 2.73–2.79 V until the formulation
   that needed the clamp was corrected; Newton cycling at a fixed residual with full steps is the signature (ours).
   Here: never write the protocol with max/min in the residual (section 7.2); use C¹ interpolants; make every
   regularisation smooth.
9. **Multiple branches are not expected in galvanostatic operation of this model** (for given concentrations the
   potential problem with monotone Butler–Volmer kinetics is expected to have one solution; confirm with the branch
   check of section 11.5), so pseudo-arclength continuation is a diagnostic here, not a production tool (section
   11.6). Potentiostatic sweeps (CV mode, or a voltage-controlled study) can approach the
   transport limit, where the current–voltage curve flattens; continue in current, not voltage, wherever the choice
   exists.

### 9.8 Initial states and anchors

**The battery analogue of "solve the equilibrium exactly".** In our CO₂R model the most important single detail was
starting every cell at the exact chemical equilibrium of the stiff buffer reactions, so that their large forward and
reverse rates cancelled from the first residual (V7 guide §9.6). Here the exact equilibrium is the open-circuit state,
and it is known in closed form:

```
c_l   = c_l,0 (uniform)        x = x₀, y = y₀ in every shell        T = T₀
φ_s   = 0                       in the negative electrode, Cu foils, tabs, plates and pole
φ_l   = −Eeq_neg(x₀)            everywhere in the electrolyte
φ_s   = Eeq_pos(y₀, T₀) − Eeq_neg(x₀)   in the positive electrode, Al foils, tabs, plates and pole
E_cell = Eeq_pos(y₀, T₀) − Eeq_neg(x₀) = 4.2159 V       I_cell = 0      mode: rest (I_cell = 0)
```

At this state every residual is zero to round-off (no gradients, η = 0, i_loc = 0). **Assert it** (section 14.2,
check 4): `maximum(abs, F) ≤ 1e-12 × (largest term)`. A nonzero residual at the exact OCV state is a residual bug;
find it before anything else.

**Anchors by stage.**

| Stage | Anchor | Then |
|---|---|---|
| 1, 2 | the OCV state above, in rest mode | continue in I_cell from 0 to −I_1C at fixed concentrations (stationary; tangent predictor; 5–10 steps) = the reference's current-distribution initialisation; then integrate in time |
| 3 | the OCV state on the 2D mesh | the same current ramp; if it fails, the λ-homotopy below |
| 4 | the OCV state (every column identical) | current ramp; the reduced model starts from uniform columns, which is close to the solution (the foil losses are millivolts) |
| 5 | the Stage-4 solution at t = 0 mapped onto the resolved mesh | λ-homotopy in the in-plane electrolyte coupling from the Stage-4 state (section 9.10), then the time integration |

**Anchor away from thresholds.** An anchor that sits where the physics switches regime is nearly singular; one of
ours sat on the voltage where liquid starts to flow out of a porous layer, and moving it fixed the anchor (ours).
Here: the OCV state is not near any threshold; do not anchor at the end of discharge or at 4.2 V.

### 9.9 Diagnosing near-singular Jacobians and stalled rows

Write these tools at the start, not when a run stalls.

- **Decode any unknown or row** into (kind, CV, field) (section 3.4). The largest residual row at a stall names the
  culprit.
- **Find the near-null direction** by inverse iteration with the live factorisation: start from a random vector, apply
  x ← J⁻¹x/‖J⁻¹x‖ five to ten times, decode the largest entries. In one of our CO₂R models this found σ_min ~ 4×10⁻¹¹ with the null vector on one carbonate unknown, and Ruiz-equilibrated SVDs found pressure-level modes
  at 10⁻¹² (ours).
- **Usual causes of singularity in this model:**
  - no ground (both terminals floating: φ_s and φ_l shift together);
  - an isolated conductor (a plate or tab not connected through the mesh: a geometry error; φ_s on it floats);
  - an electrolyte CV with ε_l = 0 (e.g. `CORE=inert` implemented by setting ε_l = 0 instead of removing the unknowns);
  - the CV mode with E_cell prescribed and I_cell left without its terminal row;
  - a particle shell with zero volume (a mesh-generation bug).
- **Condition estimate.** For N ≤ ~2000 (Stage 1) compute `svdvals(Matrix(J))` once at the anchor and record the
  extremes. A large condition number alone is not a bug: our CO₂R Stage-5 system had cond(J) ~ 10²⁰ and was solved
  robustly by the stack of section 11.

### 9.10 Homotopy, nonlinear elimination and step guards

**Static condensation of the particle shells (default for Stages 3–5).** In each electrode CV, the N_r shell
equations couple only to that CV's (φ_s, φ_l, ln c_l, T) through the surface reaction. Order the local unknowns as
[shells; CV fields] and eliminate the shells from the Newton linear system by a Schur complement on the CV's block:

```
[ A_ss  A_sv ] [Δs]   [−F_s]          Δs   = A_ss⁻¹ (−F_s − A_sv Δv)
[ A_vs  A_vv ] [Δv] = [−F_v]   →      (A_vv − A_vs A_ss⁻¹ A_sv) Δv = −F_v + A_vs A_ss⁻¹ F_s
```

A_ss is tridiagonal plus the surface coupling (N_r ≤ 40), so the elimination costs O(N_r) per CV. The Newton
iterates are **identical** to the monolithic ones; only the linear algebra shrinks (the reference's 881,738
"internal" DOFs are the same idea). Test: Stage-1 results with and without condensation agree to round-off.

**Nonlinear elimination (option `NL_ELIM=1`, when damping collapses).** Re-solve each CV's particle shells (and,
if needed, its local reaction state) by a small local Newton at every trial point of the global iteration, with the
CV's potentials and electrolyte frozen. This changes the iteration path, not the solution. In a larger CO₂R model of ours the stiff local unknowns (250 of every 491 unknowns) blew up under every full global step and the damping factor
collapsed to 0.01; re-solving them locally at every trial point turned 31 iterations stuck at α = 0.01 into full steps
and convergence in 11 iterations (ours, 2026-10-03). Battery translation: the particle shells become the
stiff local block at high C-rate or with small particles (when r_p²/D_s ≪ Δt the shells are quasi-steady and their
rows dominate the step). Implement it as the `trial_hook!` of the kernel (section 11.3).

**Coupling homotopy (anchors for Stages 3 and 5).** Blend a solvable problem (λ = 0) into the target (λ = 1):
F(u; λ) = λ F_coupled(u) + (1 − λ) F_columns(u), where F_columns treats every through-thickness column as an
independent 1D cell (no in-plane electrolyte flux; foils still conducting) and F_coupled is the full residual.
Blending in the residual handles changes of topology that a parameter ramp cannot. Rules measured on a larger CO₂R model of ours: Δλ ≤ 0.175, and ≤ 0.0875 near λ = 1; one Jacobian pattern holds both residuals; cache every converged λ
and resume from the last one; save failed states too. That homotopy took 2.6 h of compute at 6.2×10⁵ unknowns (ours).

**Step guards (all applied as one uniform factor on the whole step):**

| Guard | Limit per Newton iteration | Why |
|---|---|---|
| electrolyte | max \|Δ ln c_l\| ≤ 2 | a factor e² per iteration; ln c already keeps c_l > 0 |
| potentials | max \|Δφ\| ≤ 0.2 V (φ_l, φ_s, E_cell) | keeps exp(αFη/RT) from changing by more than e^4 per iteration; the same size as our CO₂R potential clamp, applied uniformly here |
| stoichiometry | fraction to boundary, τ = 0.5: no shell's distance to 0 or to 1 shrinks by more than half | x, y stay in (0, 1) |
| temperature | max \|ΔT\| ≤ 10 K | as in one of our models |

**Scale the whole step, never clip components.** In our larger CO₂R runs, component-wise clipping rotated the Newton
direction: ‖F‖∞ grew from 1.7×10³ to 1.8×10¹⁰, and clipping one unknown while its tightly coupled partner
stayed free made every damping factor raise the residual (ours, 2026-10-03). One factor for all guards keeps the
direction.

```julia
"Uniform step guard: returns the factor s ≤ 1 to apply to the whole step du."
function step_factor(du, u, ly; dlnc = 2.0, dphi = 0.2, tau = 0.5, dT = 10.0)
    s = 1.0
    for c in 1:ly.ncv
        k = ly.kind[c]
        if is_electrolyte(k)
            s = min(s, dlnc / max(abs(du[lnc_idx(ly, c)]), eps()))
            s = min(s, dphi / max(abs(du[phil_idx(ly, c)]), eps()))
        end
        has_phis(k) && (s = min(s, dphi / max(abs(du[phis_idx(ly, c)]), eps())))
        ly.has_T && (s = min(s, dT / max(abs(du[T_idx(ly, c)]), eps())))
        if is_electrode(k) && ly.nr > 0
            for j in 1:ly.nr
                x = u[cs_idx(ly, c, j)]; d = du[cs_idx(ly, c, j)]
                d < 0 && (s = min(s, tau * x / -d))            # stay above 0
                d > 0 && (s = min(s, tau * (1 - x) / d))       # stay below 1
            end
        end
    end
    s = min(s, dphi / max(abs(du[ly.iE]), eps()))
    return s
end
```

**Never accept a step that raises the merit.** Our larger CO₂R runs wandered while trials with a rising merit were
accepted (‖F‖∞ climbed from 6.7×10⁵ to 10⁷ over 20 full steps under a 10× growth allowance); descent-only
acceptance fixed it (ours). The affine-covariant kernel enforces this through its monotonicity test.

**An averaged merit hides single rows.** An RMS over all rows can fall while one row grows by orders of magnitude.
Check the decoded worst row, not only the average.

---
## 10. Numerical methods: what changed since the V7 guide

The V7 guide of our CO₂R bulk model (`../Implementation_Guide/`,
October 2026) defined the solver this project starts from: a monolithic Newton system with log concentrations, an
exact dense ForwardDiff Jacobian converted to sparse, UMFPACK with a persistent symbolic analysis, the affine-covariant
error-oriented damped Newton kernel (Deuflhard's NLEQ-ERR), a tangent predictor over an 89-point voltage grid, an
absolute residual assertion, an exact-equilibrium initial guess, and per-stage binary caches. It solved 400–1480
unknowns in 2–11 s per sweep at 2.0 Newton iterations per step.

Everything after V7 was learned by taking that solver to larger and stiffer CO₂R models (up to 9×10⁵ unknowns) and to models with more physics; the plasma guide (§10–§13, §21) collected part of it.
This section makes the changes explicit. Each row gives the V7 practice, the current practice, why it changed (the
evidence, all "ours"), and where this guide uses it. The practices are not optional extras: the stage plans of
section 14 call them by these row numbers (N1–N24).

### 10.1 The map

| # | V7 practice | Current practice | Why it changed (evidence) | Used here |
|---|---|---|---|---|
| N1 | Dense ForwardDiff Jacobian, `sparse(J)` each iteration; colouring "only if N ≳ 5000, measure first" | Dense AD only below ~5×10³ unknowns; **element-by-element AD** (cell and face local Jacobians) for 2D/3D; coloured AD as a cross-check; residual and Jacobian built from the same `cell_source`/`face_flux` functions | A larger CO₂R model of ours at 6.2×10⁵ unknowns: a dense Jacobian is impossible (9.8 GB at 3.5×10⁴ already); element assembly matched dense ForwardDiff to round-off on every column | §9.5; Stages 3–5 |
| N2 | No guidance on dense rows | **Keep dense rows and columns out of the colouring**; give each cell's contribution to a global quantity its own unknown, or treat the global row separately | One global-sum row: 927–960 colours instead of 87–92; sweeps 158 → 18.5 min (8.5×), anchor 1574 → 285 s, identical results (2026-10-10). A current-balance row rewritten as a local condition: ~450 → 84 colours, sweep 77 → 17 s | §9.5: I_cell from the terminal faces, never a volume integral; I_1C computed outside the residual |
| N3 | Pattern from the dense Jacobian | **Probe the sparsity pattern at a physical state plus two random perturbations** (fixed seed) | Symmetric or equilibrium states give exact zeros, so entries go missing and Newton stalls at a non-solution; a probe at an extreme anchor gave NaN duals and a dense pattern (677,293 entries, 2551 colours vs 50,525 and 92) | §9.5: probe at the perturbed OCV state |
| N4 | (Analytic Jacobian developed after V7) | **AD by default; analytic blocks only with a row-by-row AD test** | The analytic Jacobian was 8.7–48.6× faster and exact, then went stale after the physics audit and was disabled (2026-10-05) | §9.4; Stage 5 profiling only |
| N5 | UMFPACK only; "no external linear-solver binary" | **Pardiso** for 2×10⁵–2×10⁶ unknowns: `iparm(13)=0` (matching off), `iparm(2)=3`, row equilibration, the linear residual recomputed, refinement kept only if it lowers it ≥ 10 %; **FGMRES** fallback with the factors as right preconditioner | UMFPACK: > 57 GB, 28 min single-threaded at 6.2×10⁵; Pardiso: 10.2 GB. MC64 matching: residual 2×10¹⁰ vs 1.7×10⁻⁶ without. Plain GMRES reported 10⁻⁹ while the true residual was 9×10⁻⁶; FGMRES reached 10⁻⁹–10⁻¹⁰ in 4–30 iterations | §9.6, §11.11; Stages 4–5 |
| N6 | Affine-covariant kernel (NLEQ-ERR), correction norms only | **Kept as the kernel** (plasma guide §11), with N7–N10 added. Note: the production code of a larger CO₂R model (`damped_newton.jl`) used a scaled-residual merit with descent-only acceptance and an absolute residual cap; its lessons transfer to either kernel | The kernel's decisions are invariant under row scaling, which matters more here (rows span 12+ decades) than in CO₂R | §11.3; every stage |
| N7 | Log-step clamp on the liquid block only (5 log units) | **One uniform factor** for the whole step from all guards (log concentration, potentials, bounded variables, temperature) | Component-wise clipping rotated the direction: ‖F‖∞ 1.7×10³ → 1.8×10¹⁰; clipping one of two tightly coupled unknowns made every α raise the residual (2026-10-03) | §9.10 `step_factor`; every stage |
| N8 | Log variables guarantee positivity | **Fraction-to-boundary guard (τ = 0.5)** for bounded non-log unknowns; floors never exactly zero | CO₂ in one region was driven to the floor until a positivity scale was added; a floor of exactly 0 with max(ω, 0) in the residual left an empty Jacobian column | §9.10: stoichiometry x, y ∈ (0, 1) |
| N9 | Monotonicity test of the kernel | **Descent only; never accept a rising merit; check the decoded worst row, not only the average** | A 10× growth allowance let ‖F‖∞ climb 6.7×10⁵ → 10⁷ over 20 full steps; a step from merit 22 to 368 was accepted and Newton wandered for hundreds of iterations | §11.3; §15.3 |
| N10 | — | **Nonlinear elimination of stiff local unknowns** through a trial hook; **static condensation** of local blocks in the linear solve | Stiff local unknowns (250 of every 491 unknowns) collapsed α to 0.01 for 31 iterations; local re-solves gave full steps and convergence in 11 iterations (2026-10-03, root cause of that model's stalls) | §9.10: particle shells, condensed by default, nonlinear elimination as `NL_ELIM=1` |
| N11 | Tangent predictor; φ_s-shift fallback | Tangent primary; **secant fallback** through the last two states (step ratio ≤ 2; on failure retry from the plain start before splitting); never polynomial extrapolation from past states | With a shift-only predictor, curved rows held α ~ 10⁻⁵ for up to 300 iterations per step; the secant cut a sweep from > 25 min to 1.28 min with identical states | §11.4: current ramps (Stages 1–5); in time, the BDF extrapolation polynomial is the predictor (§12.2) |
| N12 | Halve the step once on failure | **Recursive halving (≤ 6 levels), then pseudo-arclength to diagnose**; every failed step saves its state | A stall partway through a sweep turned out, under arclength, to be a real fold of the physics; others were bugs (a double-counted transport term made a false fold) | §11.5–11.6; §15.3 |
| N13 | No folds expected | **Keller pseudo-arclength with the bordered Jacobian**, accepted only when the full bordered update is ≤ 10⁻⁶ (`ARC_TIGHT`), tangent in fixed physical units | The legacy corrector accepted points inside a 10⁻³ residual band, drifted along near-null modes (σ ≈ 10⁻¹²) and crept at constant contraction (0.80, 0.72, 0.54) | §11.6: diagnostic for failed steps; potentiostatic sweeps |
| N14 | Anchor at the mildest voltage from the exact equilibrium | Equilibrium start **converged as a real solve** (an old anchor "solve" had taken one α = 10⁻⁴ step); anchor at reference parameters, then ramp to the loaded ones; **anchor away from thresholds**; **reaction homotopy** to equilibrium activities for stiff couplings | One of our anchors stalled until a homotopy to the equilibrium activities was added; an anchor on a switching threshold was near-singular until moved | §9.8: exact OCV state, then a current ramp; Stage 5 from Stage 4 |
| N15 | — | **Residual-blended coupling homotopy** for multi-dimensional anchors: F = λF_coupled + (1−λ)F_columns; Δλ ≤ 0.175, ≤ 0.0875 near λ = 1; cache and resume every λ | Direct Newton failed on a larger CO₂R model of ours, even at mild voltage; the homotopy converged (2.6 h at 6.2×10⁵ unknowns); uncapped Δλ = 0.225 cost 20 iterations and 3252 s | §9.10; Stages 3 and 5 |
| N16 | Absolute post-solve check ‖F‖∞ ≤ 10⁻⁶ | **Relative residual per row against the gross size of the row's own terms**, tolerances per row group set from measurement; polish rows that need it | Rows of incommensurate size: an absolute tolerance either never passes or always passes; some rows (pore liquid) needed a polish to 10⁻⁶ with a 2×10⁻⁷ round-off floor | §11.7; every stage |
| N17 | N_CL = 80, q = 1.3 "within 0.2 %" | **Refine count and grading together; fit y = y∞ + a h_min + b h_max²; choose the production mesh from the fit**; ≤ 0.25 % accepted | At fixed q, more cells only shrink the end cells too slowly; an apparent 20–77 % "mesh dependence" was a fixed-concentration term in the flux, not resolution | §9.1; Stage 1 (thickness, particles), Stage 3–4 (in-plane), Stage 5 (confirm) |
| N18 | Steady state only | **Time integration on the same kernel**; protocol simulation | In one of our models fast ramps failed at small Δt (non-smoothness) and slow ramps passed; it needed no BDF2, but the battery needs a real DAE integrator | §12 (new for this project: BDF2 variable step, events, consistent re-initialisation) |
| N19 | Cache every converged state | Plus **manifest with parameter and code hashes, atomic writes, never delete caches, save failed states**, post-processing refuses mismatched parameter echoes | Stale caches looked converged; deleted caches cost 20–30 min each to recompute; failures without saved states could not be diagnosed | §13 |
| N20 | Physics added stage by stage | **Every addition behind a switch; "off" bit-identical to the previous model; a new coupling enters through θ with θ = 0 exactly the old model**; ablation tables | The θ = 0 check exposed a bug (+1.7 K false heat) that had looked like a cascade of physical folds; a gas-closure fix kept `SM_CORRECTION=0` for regression and labelled 46 earlier sweeps | §14 workflow rule; §21.1 |
| N21 | Mass-balance check | **Conservation and double-counting audits** at every cached state: element, charge, energy closures to ~10⁻⁹; every physical effect listed with every equation it enters | An audit found ten double-counting defects; non-summing mixture fluxes created mass at every face and contaminated every result until fixed | §4.7, §15.6 |
| N22 | — | **No max/min/abs/clamp of unknowns in the residual; no unknown obtained as a small difference of large ones** | A clamped minor species stalled the sweeps of a larger model at 2.73–2.79 V; Cs⁺ from electroneutrality (0.2 % of the anion charge) flipped sign on a 0.3 % step | §9.7 items 5, 8; §7.2 |
| N23 | Single process | **Machine operations**: ≤ 2–3 Julia processes; check swap and load first; detached runs with full logs (never tails); keep-alive for WSL; one large job per machine | 221 processes crashed the laptop; a swapping laptop ran 17× slower; jobs launched from a subshell died with the ssh session | §16.3 |
| N24 | Nelder–Mead on 4 kinetic parameters | **CMA-ES with bounds** for > 4 parameters, start re-scored and kept as incumbent; measured data only; held-out sets; ablation; refit after every physics change | CMA-ES never evaluates its start, so a child run "lost" to its parent by search failure alone; Pitzer-generated tables in a fit made it circular | §20 (no fitting in this project until measured data exist) |

### 10.2 Battery translations of the stiffness lessons

The CO₂R stiffness came from fast buffer reactions, gas–liquid exchange coefficients near 10⁸ and stiff local unknowns. The battery's is different in kind; the same tools apply.

- **Slow solid diffusion against fast algebraic potentials.** In this cell the particles are the slow part
  (r_p²/D_s = 4006 s negative, 640 s positive) and the electrolyte across an electrode is comparable (650–760 s);
  the potentials are instantaneous (no double layer), so the system is an index-1 DAE. The algebraic block is the
  stiff one: exponential kinetics coupled to conductances that span 10⁷. Tools: exact Jacobian (N1, N4), monolithic
  solve, step guards on Δφ (N7), consistent re-initialisation at mode switches (§7.3).
- **Fast solid diffusion** (small particles, high D_s, or long time steps where r_p²/D_s ≪ Δt) makes the shells
  quasi-steady and their rows stiff relative to the global step: the direct analogue of the stiff local unknowns in our CO₂R models. Tool:
  static condensation by default, nonlinear elimination when α collapses (N10).
- **Butler–Volmer exponentials at high C-rate.** At 1C the overpotentials are below 0.1 V (T14: 89 mV maximum at
  t = 0). At 5–10C they reach several RT/F multiples and Newton overshoots. Tools: the uniform Δφ guard (N7),
  continuation in C-rate with the tangent predictor (N11), recursive step halving (N12); never change the kinetic form
  (no asinh substitution) to help the solver: that changes the physics.
- **Thermal–electrochemical coupling.** Weak in this model (T enters through F/RT and one OCP term; §4.8) and slow
  (cell time constant much longer than the conduction time across a roll, 64 s). Monolithic with T from Stage 2 on;
  a segregated temperature step is acceptable only if it reproduces the monolithic results to the gate tolerance (N20
  bit-identical rule does not apply across solvers, so state the tolerance).
- **3D collector–cell coupling.** Foil sheet resistances of 1–3 mΩ/□ against electrode-scale resistances many orders
  larger: the foil rows are nearly equipotential constraints. Tools: harmonic-mean face conductances, row equilibration
  and matching off in Pardiso (N5), and FGMRES with recomputed residuals (N5). The terminal-current row is the
  bordered global equation, kept sparse (N2).
- **Sheet topology.** The wound sheet couples a CV at the outer face of winding k with one at the inner face of
  winding k + 1, far apart in a naive (i, j, k) numbering. The face list carries these connections explicitly
  (§9.1) and the ordering keeps through-thickness neighbours close (§3.4).

### 10.3 What did not change

- One monolithic residual, one exact Jacobian, one linear solve per Newton iteration.
- Integrated finite-volume residuals, fluxes computed once per face (§4.9).
- Correction norms with iterate-derived weights; error-estimate termination at rtol = 10⁻⁸; the final simplified
  correction applied for free (§11.3).
- Every converged state cached before anything else is done with it (§13).
- Every stage ends at a hard stop for human review (§14).

---

## 11. Production solver stack

> **If you read one section of the numerics, read this one.** This is the nonlinear solver used at every stage: for
> the stationary initialisation and current ramps directly, and inside every implicit time step (§12). It is the
> V7/plasma kernel with the post-V7 practices of section 10 wired in. In the CO₂R model it ran every stage at 2.0
> Newton iterations per continuation step with ‖F‖∞ ≤ ~10⁻⁷ on a system with cond(J) ~ 10²⁰ (ours).
>
> It is an **error-oriented, affine-covariant damped Newton method** (Deuflhard, *Newton Methods for Nonlinear
> Problems*, Springer 2011, §3.3, NLEQ-ERR; doi 10.1007/978-3-642-23899-4) wrapped in **predictor continuation**.
> No residual norm is taken inside the kernel; termination is an estimate of the remaining solution error; the
> predictor is the true local sensitivity from one back-substitution.

### 11.1 Components, in dependency order

```
exact Jacobian (AD)              §9.4–9.5        jac!(u) -> SparseMatrixCSC
particle condensation            §9.10           condense!(J, F) / expand!(du)    (Stages 3–5)
persistent sparse LU / Pardiso   §11.2, §11.11   factor_solve!, resolve
affine-covariant Newton          §11.3           newton_affine!
step guard and trial hook        §9.10           step_factor, trial_hook!
tangent / secant predictor       §11.4           tangent_predictor!
continuation driver              §11.5           ramp!, advance!
pseudo-arclength (diagnostic)    §11.6           arclength!
post-solve residual assertion    §11.7           assert_residual!
BDF2 time integrator, events     §12             step_bdf!, integrate!
```

### 11.2 Persistent sparse LU workspace

Across a continuation or a time integration the sparsity pattern is fixed, so the symbolic analysis runs once and
`lu!` refreshes only the numbers. The factorisation stays **live** after each solve, so the kernel's simplified
correction and the tangent predictor back-substitute against it without refactorising. The code is the plasma guide's
§11.2 (`AffineLU`, `aff_factor_solve!`, `aff_resolve`); copy it unchanged. For Pardiso, wrap the handle in an object
with the same three functions (§11.11).

### 11.3 The affine-covariant damped Newton kernel

**The residual carries its parameter.** One callable object, mutated by the drivers, serves a whole continuation or
time integration (one ForwardDiff tag):

```julia
mutable struct ResFun{C}
    ctx::C            # mesh, layout, parameters, tables, protocol state, previous time levels, Δt
    p::Float64        # continuation parameter: I_cell ramp value, C-rate, λ, or unused in time stepping
end
(rf::ResFun)(F, u) = residual!(F, u, rf.p, rf.ctx)
```

**Weights.** w_j = |u_j| + afrac · rms(|u| over j's block), with the blocks of section 3.6; a block that is
identically zero gets unit weights. ‖d‖_w = sqrt(Σ (d_j/w_j)²/N).

**One iteration** (iterate u_k):

1. Weights from the current iterate.
2. Ordinary Newton correction: build the exact Jacobian, condense the particle shells (Stages 3–5), factorise, solve
   J_k Δu = −F(u_k), expand the shell components. Scale the **whole** step by `step_factor` (§9.10).
3. A-priori damping from the previous iteration (Kantorovich-type estimate), clamped to [α_min, 1]; α = `alpha_init`
   at the first iteration.
4. Trial point u_k + αΔu; call the trial hook (nonlinear elimination, if on); evaluate F; back-substitute against the
   **still-live** factorisation: J_k Δū = −F(u_k + αΔu). Δū is the simplified correction.
5. Monotonicity test: accept iff ‖Δū‖_w ≤ (1 − α/2)‖Δu‖_w; on rejection halve α and repeat 4. An accepted step may
   be retried once with a much larger α if the a-posteriori estimate proposes ≥ 4× the current one.
6. Terminate when ‖Δū‖_w ≤ rtol; add the last Δū to the iterate (free extra order of convergence).

```julia
function newton_affine!(u::Vector{Float64}, rf, S;
                        rtol = 1e-8, max_iter = 40, alpha_init = 1.0, afrac = 1e-3,
                        alpha_min = 1e-8, final_correction = true,
                        guard = (du, u) -> 1.0,          # uniform step factor (§9.10)
                        trial_hook! = nothing)           # nonlinear elimination (§9.10) or nothing
    N = length(u); w = ones(N)
    F = zeros(N); Ftr = zeros(N); utr = zeros(N); scr = zeros(N)
    du = zeros(N); dub = zeros(N); dub_prev = zeros(N)
    trial_hook! === nothing || trial_hook!(u)
    rf(F, u); all(isfinite, F) || return (converged = false, reason = :nonfinite_initial_residual, iterations = 0)
    alpha = alpha_init; alpha_prev = alpha_init; du_prev_n = NaN; dub_n = NaN
    for it in 1:max_iter
        J = S.jac!(u)
        d, ok = S.factor_solve!(J, -F)                                   # condensation inside (Stages 3–5)
        ok || return (converged = false, reason = :linear_solve_failed, iterations = it)
        copyto!(du, d)
        s = guard(du, u); s < 1.0 && (du .*= s)                          # ONE factor for the whole step
        build_weights!(w, u, S.blocks, afrac)
        du_n = wnorm(du, w)
        du_n == 0.0 && return (converged = true, reason = :exact_step, iterations = it, err_est = 0.0)
        if it > 1 && isfinite(du_prev_n) && isfinite(dub_n)               # a-priori damping
            @inbounds for j in 1:N; scr[j] = dub_prev[j] - du[j]; end
            den = wnorm(scr, w) * du_n
            den > 0 && (alpha = min(1.0, du_prev_n * dub_n / den * alpha_prev))
        end
        alpha = clamp(alpha, alpha_min, 1.0)
        accepted = false
        while alpha >= alpha_min
            @inbounds for j in 1:N; utr[j] = u[j] + alpha * du[j]; end
            trial_hook! === nothing || trial_hook!(utr)
            rf(Ftr, utr)
            if all(isfinite, Ftr)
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
            final_correction && (u .+= dub; trial_hook! === nothing || trial_hook!(u); rf(F, u))
            return (converged = true, reason = :converged, iterations = it, err_est = dub_n,
                    theta = dub_n / du_n, alpha_final = alpha, residual = maximum(abs, F))
        end
        copyto!(dub_prev, dub); du_prev_n = du_n; alpha_prev = alpha
    end
    return (converged = false, reason = :max_iter, iterations = max_iter)
end
```

(The plasma guide's §11.3 has the full version with the a-posteriori retry and diagnostics; use it as the reference
implementation and keep this structure.)

**Why correction norms and not residual norms here.** The rows span foil current balances (A, with conductances near
10⁷ S m⁻¹), particle shells (mol s⁻¹ per tiny volume), heat (W) and the terminal row (A). Any residual-norm merit
needs a weight per row, and one wrong weight hides a row: in our CO₂R model a pressure-continuity row of ~10⁻⁵ divided
by a 10⁵ Pa scale became invisible and a sweep stalled at 66 of 89 voltages (V7 guide). The kernel's decisions are
invariant under row scaling, so the problem does not arise.

### 11.4 Tangent predictor

At a converged state with the factorisation live, du/dp = −J⁻¹ ∂F/∂p is one back-substitution (plasma guide §11.4
code). Structure of ∂F/∂p, a cheap correctness probe:

| Continuation parameter | Rows with nonzero ∂F/∂p |
|---|---|
| I_cell ramp value (current initialisation, C-rate sweeps) | only the mode row R_mode |
| E_cell in a potentiostatic ramp | only R_mode |
| coupling λ (§9.10) | the rows of the in-plane fluxes λ scales |

Count the nonzeros once at the first converged state; a different count means p enters somewhere it should not.
Fallback when no factorisation is live (Krylov solves): the **secant** through the last two converged states, step
ratio capped at 2; on failure retry once from the plain previous state before splitting the step (N11). Never
extrapolate quadratically through past states: in our CO₂R build that walked across a bend onto a wrong branch.

### 11.5 Continuation driver

```
anchor:    exact OCV state (§9.8)  →  newton_affine!(alpha_init = 1e-2, max_iter = 200)
           →  assert residual  →  cache  →  tangent
ramp:      for each next parameter value:
               predictor  u .+= Δp .* dudp
               newton_affine!(alpha_init = 1.0, max_iter = 40)
               assert residual  →  cache (first thing after acceptance)  →  tangent
recovery:  on failure roll back, refresh the factorisation at the last converged state,
           halve Δp recursively (≤ 6 levels), alpha_init = 1e-2 on the half steps;
           if all halvings fail, continue in pseudo-arclength from the last state and write the path (§11.6)
```

The plasma guide's §11.5 has the code (`sweep!`, `advance!`). Uses here: the current ramp from 0 to −I_1C at t = 0
(8 steps of I_1C/8 to start; refine where the iteration count exceeds 4), C-rate sweeps in Stage 6, λ ramps in Stages
3 and 5.

**Branch check (once per build).** Reproduce a few ramp points by an independent route (the time integration from the
OCV state to the same current, or a ramp from the other end) and confirm they agree to well under 1 %.

### 11.6 Pseudo-arclength continuation (diagnostic)

Make the parameter an unknown, add the arclength equation in scaled coordinates, solve the bordered system with the
same kernel (plasma guide §11.6 code: `dFdp`, `bordered`, `Arc`). Use fixed physical scales for the tangent
(ln c_l: 1; potentials: 0.05 V; x: 0.1; T: 1 K; I_cell: I_1C) and accept a corrector point only when the full bordered
update is ≤ 10⁻⁶ in those units (N13). Use it when a ramp step fails after all halvings, to tell a turning point from a
solver failure, and report every fold. Before interpreting a fold as physics, check the balances (§15.6) and the
switch-off regressions (§14): our false folds came from a double-counted term and an inconsistent bath (N12, N20).

### 11.7 Post-solve residual assertion

`rtol` bounds the estimated solution error, not the residual. Enforce a residual guarantee separately, relative to the
gross size of each row's own terms (N16):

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

Set `REL_RES_TOL` per row group (electrolyte, solid, particles, heat, globals) from the distribution over the first
clean run at rtol = 10⁻⁸, about ten times above its maximum (expect 10⁻¹⁰–10⁻⁸). On failure, polish once (rtol 10⁻¹⁰,
3 iterations), re-check, and stop with the decoded row if it still fails. Folding a residual threshold into the
termination test costs iterations everywhere for nothing (+37–47 % in our builds that did it).

### 11.8 Production settings (starting values; measure before changing)

| Setting | Value | Why |
|---|---|---|
| `rtol` | **1e-8** | the accuracy dial; in CO₂R 1e-3 → 1.03 iterations per step, 1e-6 → 1.28, 1e-8 → 2.0 |
| `REL_RES_TOL` | measured per row group | §11.7 |
| anchor `alpha_init` | **1e-2** | anchors are approximate (the OCV state is exact at I = 0, the first ramp step is not) |
| continuation and time-step `alpha_init` | **1.0** | the predictor is in the basin |
| `alpha_min` | **1e-8** | below this the damping has stalled: recover by halving the step |
| `max_iter` | **40** (steps) / **200** (anchor) | expect ~2–4 |
| step guards | Δ ln c ≤ 2; Δφ ≤ 0.2 V; τ = 0.5 for x, y; ΔT ≤ 10 K; one uniform factor | §9.10 |
| `afrac` | **1e-3** | weight floor per block; insensitive |
| tangent `h` | 10⁻⁶ × max(\|p\|, 1) | central difference for ∂F/∂p |
| current-ramp step | I_1C/8, halved on failure | refine where iterations > 4 |
| homotopy Δλ | **≤ 0.175**, **≤ 0.0875** near λ = 1 | measured on a larger CO₂R model of ours |
| recovery | ≤ 6 halvings, then arclength | safety net |

### 11.9 Reproducibility checklist

- [ ] `Project.toml` lists ForwardDiff, SparseArrays, LinearAlgebra; Pardiso and Krylov only from Stage 4.
- [ ] Residual chain fully type-generic (§9.4); AD spot-checked against central differences; sparse assembly checked
      column by column against dense AD on a small mesh.
- [ ] Residual and Jacobian built from the same `cell_source`/`face_flux` functions.
- [ ] Persistent LU: the second factorisation reuses the symbolic analysis; the factorisation stays live.
- [ ] Kernel: correction-norm damping and monotonicity, error-estimate termination at rtol = 1e-8, final correction,
      uniform step factor. **No residual norm anywhere in the kernel.**
- [ ] Particle condensation reproduces the uncondensed Stage-1 iterates to round-off.
- [ ] Tangent predictor with the secant fallback; recursive halving; arclength diagnosis wired.
- [ ] Relative residual assertion at every cached state.
- [ ] Every converged state cached before anything else (§13).
- [ ] Balances (§15.6) pass at every cached state: lithium, charge, energy.
- [ ] Branch check done once.

### 11.10 First-build sanity tests (in order; fix each failure before continuing)

| Step | Test | Pass criterion |
|---|---|---|
| 1 | Persistent LU: factorise and solve the same Jacobian twice | the second call skips the symbolic phase; `resolve` works without refactorising |
| 2 | OCV state residual (§9.8) | max \|F\| ≤ 10⁻¹² of the largest term, in every row group |
| 3 | AD spot check at a mild loaded state | worst relative difference ≤ 10⁻⁵ |
| 4 | i_0 at the reference state | equals i_0,ref to round-off, both electrodes |
| 5 | Current ramp 0 → −I_1C at t = 0 (Stage 1) | ~2 iterations per step; relative residual ≤ 10⁻¹⁰ after the final correction |
| 6 | ∂F/∂p probe | one nonzero (the mode row) |
| 7 | Predictor A/B over the ramp | tangent closer than carry-forward at every step |
| 8 | Lithium, charge and energy balances at every cached state | ≤ 10⁻⁹ relative (exact up to the row residuals in the integrated FV form; a larger error is a bug) |
| 9 | Stage-specific gates | §14 |

**If step 2 fails:** the residual is wrong, not the solver: check the OCP evaluation (table units, the stoichiometry
definition), the sign convention of i_loc, the diffusion-potential term with uniform c_l (must vanish), and the
type-generic checklist.

### 11.11 Scaling the stack: Pardiso and Newton–Krylov

The kernel needs J_k⁻¹ twice per iteration (correction and simplified correction) and once more for the tangent, all
with the same J_k: back-substitutions with a direct solver.

- **Pardiso (2×10⁵–2×10⁶ unknowns, Stages 4–5).** An object with the same three functions: `factor_solve!` runs the
  numeric factorisation (analysis once per pattern) after row equilibration; `resolve` runs the solve phase,
  recomputes the true residual, refines only if refinement lowers it by ≥ 10 %, and falls back to FGMRES with the
  factors as right preconditioner when it stays above 10⁻⁹ (§9.6). Settings: `iparm(13) = 0`, `iparm(2) = 3`,
  `REAL_NONSYM`, threads from `Threads.nthreads()`.
- **Newton–Krylov (beyond ~2×10⁶).** Each back-substitution becomes an FGMRES solve with a fixed preconditioner per
  Newton iteration; warm-start the simplified correction from (1 − α)Δu. Start at a relative linear tolerance of 10⁻⁶
  and loosen only after measuring (Knoll & Keyes, J. Comput. Phys. 193, 357 (2004)). Precondition with exact per-CV
  blocks composed with algebraic multigrid on the potential and heat operators.
- **Factorisation reuse across time steps.** In the transient, the Jacobian changes slowly between steps. Keep the
  factorisation of an earlier step as an FGMRES preconditioner and refactorise only when FGMRES needs more than ~20
  iterations or the Newton contraction θ exceeds 0.5. Measure it in Stage 4 before relying on it: it trades exact
  back-substitutions (which the kernel's simplified correction assumes) for iterative ones.

Measure before choosing. In our CO₂R models the numeric factorisation dominated the iteration cost at every size;
each Pardiso iteration took 1.5–2.7 min on 32 threads at 6.2×10⁵ unknowns (ours).

---
## 12. Time integration

### 12.1 The time problem

The model is an index-1 differential-algebraic system: c_l, c_s and T carry time derivatives; φ_l, φ_s, E_cell and
I_cell do not. The protocol switches the algebraic constraint at events (§7). Time scales (derived): particle
diffusion 640 s (positive) and 4006 s (negative); electrolyte across an electrode 650–760 s; heat conduction across a
half roll 64 s; the cycle 7803 s; after each mode switch, transients of seconds (the reference took steps of 1.4 s
right after each event).

| Problem | Method |
|---|---|
| t = 0 initialisation (potentials at fixed concentrations) | stationary Newton with the current ramp (§9.8, §11.5) |
| the cycle (and Stage 6 protocols) | BDF2 with variable steps, error control on the differential unknowns, event location, consistent re-initialisation |
| Stage 1–2 cross-check | an established DAE integrator (`OrdinaryDiffEq.jl`, `FBDF()` or `QNDF()` with a mass matrix, AD Jacobian) at tight tolerance |

The reference used BDF with maximum order 2, an initial step of 1 s, relative tolerance 10⁻³, absolute tolerance 0.1
times its variable scales, and excluded the algebraic variables from the error estimate (`.mph`, `sol3/t1`). Our
production tolerance is tighter (10⁻⁴, §12.3) so that our time-discretisation error sits below the reference's.

### 12.2 BDF2 with variable steps on the Newton kernel

**Integrated, conservative form.** The transient term uses the physical quantities (section 3.6):

```
F_c(u^{n+1}) = V_c [ a₀ q_c(u^{n+1}) + a₁ q_c(u^n) + a₂ q_c(u^{n−1}) ] / Δt_n  +  (spatial terms at t^{n+1})
q_c = ε_l c_l (electrolyte), the shell's c_s (particles), ρ c_p T (heat; ρc_p constant per domain except air)
```

With step ratio ω = Δt_n/Δt_{n−1}: a₀ = (1 + 2ω)/(1 + ω), a₁ = −(1 + ω), a₂ = ω²/(1 + ω). The first step and the
first step after every event use BDF1 (a₀ = 1, a₁ = −1, a₂ = 0). Algebraic rows (potentials, terminal, mode) carry no
transient term.

**Each step is one call of the kernel** (§11.3) with `alpha_init = 1.0`. The predictor is the extrapolation
polynomial through the last two (BDF1: one) accepted states evaluated at t^{n+1}: the time-domain analogue of the
tangent predictor. For the first step after an event, the predictor is the re-initialised state (§7.3).

### 12.3 Error control and step size

- Local error estimate: the difference between the BDF2 solution and the predictor, scaled by the BDF2 error
  constant, measured in the weighted norm of §11.3 **over the differential unknowns only** (as the reference did:
  algebraic variables excluded).
- Accept if the estimate ≤ `rtol_t` (production 10⁻⁴; study 10⁻³, 10⁻⁴, 10⁻⁵ in Stage 1); new step
  Δt_new = Δt × clamp(0.9 (rtol_t/err)^(1/3), 0.2, 2.0).
- Reject and halve on a failed Newton solve or a rejected error test; cache the failing state (§13).
- Cap Δt so that no output time of the reference (every 60 s, `range(0,60,8000)`) is stepped over: land on them, so
  that comparisons with the decoded table need no interpolation.

### 12.4 Events and re-initialisation

Section 7.3. Two implementation rules:

- Evaluate the event functions on accepted steps only, and locate the crossing by re-solving from the last accepted
  state with a shorter step. Never accept a step that crosses an event and patch it afterwards.
- After the switch, solve the algebraic subsystem at fixed differential unknowns (a stationary Newton solve with the
  new mode row), cache that state, and restart at BDF1 with Δt = 1 s.

### 12.5 Cost estimates and the protocol run

| Stage | Steps (estimate) | Newton iterations per step | Cost per iteration | Cycle |
|---|---|---|---|---|
| 1, 2 | 300–600 | 2–3 | milliseconds | seconds |
| 3 | 300–600 | 2–3 | ~1 s (UMFPACK, 1.2×10⁵) | 15–30 min |
| 4 | 300–600 | 2–4 | 10–60 s (estimate) | hours |
| 5 | 300–600 | 2–4 | 1–3 min (Pardiso, 1.6×10⁶; extrapolated from our 6.2×10⁵ CO₂R timing) | 1–3 days on [workstation] |

The Stage-5 estimate is the reason for factorisation reuse (§11.11), the half-cell symmetry and the mesh studies that
precede it. Measure the Stage-4 costs and re-estimate before launching Stage 5.

---

## 13. Solution caching

### 13.1 Why caching is non-negotiable

**Rule: never compute a solution and discard it.** Save every converged state to disk before doing anything else
with it. Warm starts, restarts after a crash, plots for review, and provenance all depend on it. In our CO₂R work a
script that computed eleven Stefan–Maxwell solutions without saving them wasted 30 minutes, and a cache deleted for a
minor parameter change cost 20–30 minutes to rebuild that a warm start would have done in 1–2 iterations (ours).
Never delete a cache directory unless the user asks; a cache from slightly different parameters is still a good warm
start.

### 13.2 Directory layout

```
liion3d/
├── output_stage1/<run>/states/      t+0000000.000000.bin …     every accepted step (time series)
│                       events/      ev01_CC_DCH_end_pre.bin, ev01_..._post.bin …
│                       ramp/        I-1.720553e+01.bin …       t = 0 current ramp
│                       failed/      fail_t+0003059.190514.bin  the failing state and the last converged state
│                       MANIFEST.toml, run.log, summary.csv
├── output_stage2/<run>/…
├── output_stage3/<mesh>/<run>/…
├── output_stage4/<mesh>/<run>/…
├── output_stage5/<mesh>/<run>/…        (one directory per mesh of the mesh study)
└── output_stage6/<protocol>/<run>/…
```

`<run>` encodes the switches that differ from the defaults (e.g. `core-inert_mix-none`), so two physics options
never share a directory. A remote run's console log and launch script carry the name `s<stage>_<run>_<YYYYMMDD-HHMM>`
(`build_history/sync_logs.sh` collects them into `logs/`).

### 13.3 Binary format

Raw binary, no serialisation library: an Int64 count, the Float64 vector, and a small header with the time, the
mode and the step size (plasma guide §13.3 code, extended):

```julia
function save_state!(dir, t::Float64, mode::Mode, dt::Float64, u::Vector{Float64})
    mkpath(dir)
    fn = joinpath(dir, @sprintf("t%+017.6f.bin", t)); tmp = fn * ".tmp"
    open(tmp, "w") do f
        write(f, Int64(length(u))); write(f, t); write(f, Int64(Int(mode))); write(f, dt); write(f, u)
    end
    mv(tmp, fn; force = true)                       # atomic: a crash never leaves a half-written file
end
```

From Python: `n = np.fromfile(fn, '<i8', 1)[0]; t, = np.fromfile(fn, '<f8', 1, offset=8)`; the vector starts at byte 32.

### 13.4 Cache on every step

Inside the ramp, the time loop and the homotopies, save immediately after acceptance and the residual assertion,
before printing or plotting. Save both sides of every event. Save failures (§15.3).

### 13.5 Manifest and stale-cache detection

```toml
stage        = 4
created      = "2026-10-20T14:02:00"
git_commit   = "…"
params_sha256 = "…"          # hash of data/parameters.csv and data/tables/*
switches     = { CORE = "separator", MIXING_HEAT = "approx", ETHERM_SIGN = "reference", MIX_POS = "on", PROTOCOL = "replay", KIN_REG = "reference", SEP_BRUGG = 1.5 }
mesh         = "n: 8/3/8/1; r: 10 equal-volume; s: 3 mm, 0.5 mm at tabs; z: 12, q 3"
layout_N     = 1600000
```

Every driver recomputes the hashes at start-up and refuses a cache whose manifest does not match, saying why. Every
run also writes its parameters and switches as plain text next to its results (our CO₂R models wrote `kinetics.txt`
and `transport.txt`, and the post-processing refused a mismatch).

### 13.6 Warm starts across stages

- Stage 2 starts from the Stage-1 t = 0 state (identical electrochemistry, plus T).
- Stage 4 starts from the Stage-1 OCV state mapped to every column.
- Stage 5 starts from the Stage-4 t = 0 state mapped onto the resolved mesh, then the λ homotopy (§9.10).
- Resume a transient from the last cached step (state, mode, Δt), restarting at BDF1.

Warm starts serve anchors; they never replace continuation. Seeding each output time independently from a cache
invites a different branch at neighbouring points (V7 guide, §9.7).

---
## 14. Implementation stages

> **Workflow rule: every stage ends at a hard STOP gate.** After completing a stage:
> 1. **Cache** every converged state (§13).
> 2. **Make every required plot** for the stage (§15.7), from the caches.
> 3. **Print a summary:** states computed, iterations per step, worst relative residual, worst balance error, mesh
>    study result, comparison with every verification target the stage can address.
> 4. **Update `build_history/BUILD_NARRATIVE.md`** (what the stage took, what failed, the fix) and refresh the build
>    history (CLAUDE.md).
> 5. **Stop and wait for human review.** Do not start the next stage until the reviewer confirms the plots and checks.
>
> Bugs compound across stages and are far harder to find two stages later. In our CO₂R build this rule caught most
> errors at the stage that introduced them.

**Add physics behind switches (N20).** Every option that departs from the reference (`CORE`, `MIXING_HEAT`,
`SEP_BRUGG`, `KIN_REG`, `INIT_CL`, a non-ideal electrolyte, temperature-dependent properties) is a switch whose
default is the reference's choice. Every new piece of physics is off by default, and with it off the run reproduces
the cached states of the previous version **bit for bit** before the new physics is trusted. A new coupling enters
through a blend θ with θ = 0 exactly the old model.

### 14.1 Stage progression

**As decided on 12 October 2026 (§29.7):** the production discretisation is vertex-centred FV (CVFE) in every stage;
Stage 0 adds the digitisation of F1–F13; Stage 3 adds the solver benchmark (§29.2.6) and runs on the decoded
top-layer mesh; sub-stage 3M (own mesh generator, §29.3) follows Stage 3; Stage 5 runs on the decoded mesh, half cell;
no COMSOL exports exist (§29.5). The table below gives the earlier estimates; §29.2 gives the decided solvers.

| Stage | Adds | Global unknowns (estimate) | Continuation / time | Linear algebra | Solver practices (§10) |
|---|---|---|---|---|---|
| 0 | data, geometry reconstruction, tables, unit tests | — | — | — | N19 provenance, N21 |
| 1 | 1D P2D, isothermal, protocol | ~500 | current ramp; BDF2 cycle | dense AD, UMFPACK | N6, N7, N8, N9, N11, N12, N16, N17, N18 |
| 2 | lumped thermal | ~500 | as 1 | dense AD | + N20 (thermal off = Stage 1 bit for bit), N21 energy closure |
| 3 | 2D resolved cross-section of one roll | ~1.2×10⁵ | current ramp (+λ homotopy if needed); BDF2 cycle | element AD, UMFPACK; particle condensation | + N1, N2, N3, N10, N15, N17 in-plane |
| 4 | reduced 3D: foils and tabs as sheets, local P2D, 3D heat | ~2×10⁶ local + 2×10⁵ thermal | as 3 | element AD, Pardiso, FGMRES | + N5, N13 diagnostic, N23 |
| 5 | fully resolved 3D (half cell) | ~1.6×10⁶ | λ homotopy from Stage 4; BDF2 cycle | element AD, Pardiso + FGMRES, factorisation reuse | all |
| 6 | protocol variants | as 4 or 5 | C-rate continuation; BDF2 | as 4/5 | N11, N12 |

### 14.2 Stage 0: data, geometry and verification targets

**Goal.** Every number the model needs in files with provenance; the geometry reconstructed from the .mph's sequence
and checked against the decoded mesh; every verification target in one table. Most of the extraction is done
(`docs/comsol_model_summary.md`); the next session completes the rest.

**Tasks.**

1. Re-run the extraction scripts (`docs/comsol_model_summary.md`, top) and confirm `git diff` is empty: the
   extraction is reproducible.
2. Open the Priority-1 PDFs (`docs/sources_to_fetch.md`) as the user provides them; for every value found, change its
   status in `data/parameters.csv` to "verified: <source, page/table/eq.>"; for every value not found, write
   "not in <source>" and ask the user.
3. Write `geometry.jl`: reconstruct the 2D cross-section of one roll exactly as the .mph builds it (§9.1 and
   `docs/comsol_model_summary.md` §4): the 65-layer and 57-layer half-annuli, the straight strips and their offsets,
   the cut at W_straight_short, the tab footprints, the mirror. Output every layer as a polygon with its material.
4. Write the parameter and table readers (`params.jl`, `tables.jl`) and the units module.
5. Collect the verification targets into `test/targets.toml` from `docs/pptx/verification_targets.md`.
6. **Digitise the slide figures F1–F13** (decision 5, §29.5): every curve to CSV in data coordinates
   (`data/digitized/`), every colour map to its colour-bar range and the location of its extremes; an error estimate per
   value (axis calibration, line width, colour quantisation) and its source slide; an overlay image per figure
   (`docs/digitized/`) that redraws the digitised data on the original, proving the digitisation. Calibrate the error
   on F1 against the exact decoded voltage table (R1).

**Checks (gate).**

1. Layer volumes from the reconstructed geometry × H_jr against the decoded mesh volumes (`data/comsol_mesh_stats.csv`):
   positive 122.297 cm³ (all) and 114.613 cm³ (the intop3 subset), negative 102.085, separator 8.467, cores 86.788,
   Cu foil 6.144, Al foil 4.233 cm³; agreement ≤ 0.1 %.
2. I_1C = Qcell/3600 = 17.21 A from the reconstructed intop3 volume (T1).
3. The plot of the reconstructed cross-section against slide 4's figure (`docs/pptx/media/slide04_image12.png`):
   same layer order, same sheet ends, same unpaired inner positive and outer negative layers.
4. The four tables plotted (`docs/figures/tables_overview.png`) and the interpolants evaluated AD-safely with
   `ForwardDiff.derivative` matching central differences.
5. The OCV state residual (§9.8) is exactly zero on a toy 1D layout (prepares §11.10 step 2).
6. The initial OCV: 4.2159 V (derived with the documented interpolation rules, §4.6) reproduced by `tables.jl`.

**STOP gate.** Geometry overlay, volume table, table plots, the provenance status count (how many parameters are
verified, how many open), the list of PDFs still missing, the digitisation table with the overlays and the measured
digitisation error on F1.

### 14.3 Stage 1: 1D P2D, isothermal

**Goal.** A verified porous-electrode model of one electrochemical cell of the wound sheet, with the full protocol,
mesh-converged in the thickness, particle and time discretisations. This stage decides the through-thickness and
particle resolution of every later stage.

**Unknowns.** Vertex-centred (CVFE, §29.2): per electrolyte node ln c_l, φ_l; per electrode node + φ_s and N_r shells
(kept in the global vector in this stage); E_cell, I_cell. Nodes sit on the layer interfaces, as the reference's linear
Lagrange nodes do; the foil faces are the end nodes of the coatings. T = 293.15 K fixed.

**Geometry.** Negative 108 µm | separator 9 µm | positive 130 µm; foils as boundary faces (φ_s continuous into an
equipotential foil; the negative foil grounded; the positive foil at E_cell). The current density is
I_cell/A_pos with A_pos = V_intop3/L_pos (the paired positive-coating area, derived: 0.8816 m²; 1C = 19.52 A m⁻²).

**Residual sketch** (integrated FV, §4.9; one function for every CV and face, called by the residual and by the
element Jacobian):

```julia
function residual_p2d!(F, u, p, ctx; gross = nothing)
    (; ly, mesh, P, tab, prot, dt, old, bdf) = ctx
    ElT = eltype(u); fill!(F, zero(ElT)); G = gross
    # 1. faces: electrolyte (salt + ionic current), solid current
    for f in mesh.faces
        L, R = f.L, f.R
        if f.electrolyte
            il = ionic_face_current(u, ly, L, R, f, P, tab)              # −κ_f Δφ_l/h + κ_D,f Δln c/h
            N  = salt_face_flux(u, ly, L, R, f, P, tab, il)               # −D_f Δc/h + t₊ il/F
            acc!(F, G, lnc_idx(ly, L),  N * f.A);  acc!(F, G, lnc_idx(ly, R), -N * f.A)
            acc!(F, G, phil_idx(ly, L), il * f.A); acc!(F, G, phil_idx(ly, R), -il * f.A)
        end
        if f.solid
            is = -f.sigma * (u[phis_idx(ly, R)] - u[phis_idx(ly, L)]) / f.h
            acc!(F, G, phis_idx(ly, L), is * f.A); acc!(F, G, phis_idx(ly, R), -is * f.A)
        end
    end
    # 2. cells: transient, reaction, particles
    for c in electrode_cvs(ly)
        iloc = local_current(u, ly, c, P, tab)                            # Butler–Volmer, §4.4, at the surface stoichiometry
        aV = P.a_v[c] * mesh.V[c]
        acc!(F, G, lnc_idx(ly, c),  -aV * iloc / F_CONST)                 # salt source
        acc!(F, G, phil_idx(ly, c), -aV * iloc)                           # ∇·i_l = a i
        acc!(F, G, phis_idx(ly, c),  aV * iloc)                           # ∇·i_s = −a i
        particle_rows!(F, G, u, ly, c, iloc, P, dt, old, bdf)             # shells, §4.5 / §9.3
    end
    for c in electrolyte_cvs(ly)
        acc!(F, G, lnc_idx(ly, c), mesh.V[c] * P.eps_l[c] * bdf_dt(cl(u, ly, c), old, c, dt, bdf))
    end
    # 3. terminals and the protocol rows (§6.2, §7)
    terminal_rows!(F, G, u, ly, mesh, P, prot)
    return F
end
```

**Tasks.**

1. Build the 1D mesh (§9.1 starting estimates), the layout, the residual, the dense AD Jacobian, the kernel.
2. Run the first-build sanity tests (§11.10), all of them.
3. t = 0: the OCV anchor, then the current ramp to −I_1C at fixed concentrations (the reference's current-distribution
   initialisation). Compare E_cell at the end of the ramp with T3 (4.0786 V); note that T3 is a 3D result (see the
   expected differences below).
4. Integrate the full protocol in both modes, `PROTOCOL=replay` and `PROTOCOL=events` (§7.4).
5. **Mesh studies (N17), count and grading together:** through-thickness (electrode 4/8/16/32 CVs with q 2.0/1.5/
   1.25/1.12; separator 2/3/6), particle shells (10/20/40 equal-volume), time tolerance (rtol_t 10⁻³/10⁻⁴/10⁻⁵). Outputs:
   E_cell at t = 0, the discharge-end crossing time, the charge-end crossing time, the RMS voltage difference over the
   CC segments, max surface stoichiometries. Accept the production resolution when every output changes by ≤ 0.25 %
   (times) or ≤ 0.5 mV (voltages) to the next refinement, and report the Richardson estimate.
6. Ambiguity tests (§22): A1 (initial c_l 1000 vs 2000 mol m⁻³), A4 (separator exponent 1.5 vs 3.3), A5
   (interpolants), A7 (kinetic form): run each alternative, tabulate its effect on T3, T4, T6. Keep the reference's
   choice as default; report.
7. Independent cross-checks: (a) the same model integrated with `OrdinaryDiffEq.jl` (FBDF, mass matrix) at tight
   tolerance, agreement ≤ 0.1 mV; (b) a single-particle model (no electrolyte gradients) reached as the limit κ, D → ×10⁴,
   agreement with an independent SPM implementation ≤ 0.1 mV; (c) at C/100 the voltage equals OCV(x̄(t), ȳ(t)) to
   ≤ 1 mV.
8. **The 1D FE mirror** (§26.3): linear Lagrange with the reference's 12/2/12 elements, 10 linear particle elements,
   BDF order ≤ 2 at rtol 10⁻³, replay mode. Its difference from the converged FV result is the reference-type
   discretisation error in 1D; report it and replace the Level-1 proposals of §24.6 with it.
9. Update the model-identity checklist (§25) rows M1–M8, M11, M14, M22–M27 to their verified status.

**Checks.**

- Lithium conservation: ∫ε_l c_l + ∫ε_s c̄_s constant to ≤ 10⁻¹² relative over the whole cycle (the protocol moves
  lithium between the electrodes; the total is fixed).
- Charge: ∫a_v i_loc dV over the negative = −∫ over the positive = −I_cell (per area) at every step, ≤ 10⁻¹⁰.
- Electroneutrality is built in (binary salt); check that c_l stays inside the table range 0–3000 mol m⁻³.
- Report min/max x_surf, y_surf: are the kinetic regularisations ever active (§4.4)?

**Expected differences from the 3D reference (to report, not to remove).** The 1D isothermal cell lacks the foil
losses (a few millivolts, T9, T10, which lower the reference's discharge voltage), the temperature rise (the reference
reaches 28–30 °C at 6120 s, which lowers its polarisation and raises its discharge voltage), the unpaired layers and
the sheet ends. Expect the Stage-1 curve to differ from T2 by the net of these effects; measure the sign and size
rather than assume them (the temperature effect probably dominates late in the cycle). Stage 2 removes most of the
temperature part; Stages 4–5 the rest.

**STOP gate.** Plots P1–P4 (§15.7); the mesh-study table; the ambiguity table; the cross-check results; the balances;
the FE-mirror difference and the revised Level-1 tolerances.

### 14.4 Stage 2: P2D with a lumped energy balance

**Goal.** The Stage-1 cell with one temperature for the whole cell, its heat source decomposed and closed exactly.

**Unknowns.** Stage 1 plus T (one global unknown).

**Equation.**

```
C_th dT/dt = (A_pos / A_cell-ref) Σ_cells q V_c   −  h A_ext (T − T_ext)
C_th   = Σ over every domain of the cell of ρ c_p V      (volumes from data/geometry_domains.csv; properties from §5)
A_ext  = outer area of the can and lid parts with the convective condition (from the decoded bounding boxes)
```

The 1D heat per paired area is scaled to the cell by the paired area A_pos; the unpaired layers produce no heat in
1D (they do in 3D; small).

**Tasks.**

1. Implement the heat sources of §4.7 per CV, the face-work Joule heat, the reversible term with the positive's
   dE/dT, and the approximate heat of mixing exactly as the reference defines it (`MIXING_HEAT=approx` default,
   section 28.5), with `none`, `ETHERM_SIGN=documented` and `MIX_POS=off` as labelled alternatives.
2. Switch-off regression (N20): with the thermal model off (T fixed at 293.15 K) the run reproduces Stage 1 bit for
   bit.
3. Run the protocol in both modes.
4. Report the mixing heat's share of the total heat over the cycle, and the change from `ETHERM_SIGN=documented` and
   `MIX_POS=off` (A22, A23). No export exists (§29.5): close the total heat against the digitised T(t) curve of slide
   25 (F11) and the exact T extremes at 6120 s (R2) with Bernardi's balance (Eq. 24), and report whether the curve
   can tell the alternatives apart (it constrains only the total).

**Checks.**

- Energy closure at every step (§4.7, §15.6): Σ q V = I_cell E_cell − Σ a_v i_loc U_H V + Σ q_mix V to ≤ 10⁻⁹
  relative.
- Global energy balance over the cycle: ∫(heat generated) dt = C_th (T_end − T_0) + ∫ h A (T − T_ext) dt.
- Heat-source decomposition plot: irreversible reaction, reversible, ionic Joule, electronic Joule, mixing.
- T(6120 s) against T11–T12 (the reference's 3D range 28.34–30.42 °C): the lumped T should fall inside or within
  0.5 K of it (estimate of the gate; the 3D spread is about 2 K).

**STOP gate.** Plots P1–P6; the energy closure; T(t); the heat decomposition.

### 14.5 Stage 3: the cross-section of one roll in 2D

**Goal.** The wound sheet's in-plane physics at one height: unpaired layers, sheet ends, curvature, the core. It also
bounds the error of the Stage-4 reduction.

**Unknowns.** Per CV as §3.1 (no T, or 2D heat as an option), particles condensed (N10). Foils resolved as 2D
conductors; each foil connected at its tab footprint to an equipotential terminal (the tabs and plates add millivolts
in z and are left to Stage 4). One roll, grounded through its Cu tab footprints, E_cell on its Al tab footprints.

**Tasks.**

0. **Run on the decoded top-layer mesh** (the reference's cross-section at z = 193.5 mm, 64,258 cells; decision 3) and on
   the structured mesh of `geometry.jl`; **run the solver benchmark of §29.2.6** (direct UMFPACK and Pardiso against
   FGMRES with P1/P2/P3 at three refinements) and record the decision rule's outcome at the STOP gate.
1. Mesh from `geometry.jl` (§9.1): through-thickness resolution from Stage 1; s and θ as starting estimates.
2. Element-by-element AD (N1), pattern probed at the perturbed OCV state (N3); check against dense AD on a coarse mesh
   column by column.
3. Particle condensation (N10), tested against the uncondensed version on the coarse mesh.
4. **The flat-sheet limit:** replace the spiral by straight unwound layers with periodic coupling: must reproduce Stage
   1 (per area) to round-off. This is the stage's bit-identity anchor (N20).
5. Anchor and current ramp; if the ramp fails, the λ homotopy from independent columns (N15).
6. Run the protocol (replay mode first).
7. Mesh study in s and θ (N17).

**Checks.**

- Lithium, charge balances per roll (≤ 10⁻⁹).
- Zero net reaction in the innermost positive and outermost negative coatings away from the sheet ends, except the
  current they draw across the core (A3) (slides 15, 18, 22).
- Through-thickness current profiles at the analogues of positions 1 and 6 (slides 17–22) and across the curved part
  (slide 23): qualitative agreement.
- **Bound the in-plane transport** (for Stage 4): compare the Stage-3 solution with the reduced model on the same
  cross-section (independent through-thickness columns coupled only by the foils). Report the voltage difference and
  the local-current difference away from the sheet ends and near them. This number is the Stage-4 error bound; it
  is a neglected-physics bound in the sense of BUI_STYLE H2, and Stage 5 runs the full physics anyway.
- `CORE=inert` sensitivity (A3).

**STOP gate.** Plots P1–P4, P7–P9; the in-plane bound; the flat-sheet regression; the mesh study; the solver
benchmark table and the decided solver for Stages 4–5 (§29.2). Then sub-stage 3M (§29.3) with its gates G3M-1 to G3M-3
(G3M-3 in 2D here; in 3D at the Stage-4 gate).

### 14.6 Stage 4: the reduced 3D cell (foils and tabs as sheets, local P2D, 3D heat)

**Goal.** The cell-scale current and heat distribution at a cost of hours: foil losses (T9, T10), temperature field
(T11–T13), the voltage curve within the reduction's bound.

**Model.**

- **Foil sheets.** Each copper and aluminium foil is a 2D conducting sheet in (s, z) with sheet conductance σ t
  (siemens per square): Cu 779.7 S, Al 339.7 S (derived). The tabs are sheet extensions above z = 193.5 mm, 18 mm wide
  and 1.5 mm tall, connected to the resolved 3D plates and poles.
- **Local electrochemistry.** At every sheet point two P2D cells: A (Cu side 2 | sep | Al side 1) and B (Al side 2 | sep
  of the next winding | Cu side 1 of the next winding). Cell B couples the Al sheet at s with the Cu sheet at
  s + P(s), where P(s) is the perimeter of the current winding at s: this is how the wound topology enters. The two
  coatings at the sheet ends and the unpaired innermost and outermost coatings are handled exactly as in Stage 3.
- **Heat.** 3D structured hex mesh of the whole cell; each roll a laminate-homogenised anisotropic medium (k_in-plane
  15.46 and k_through 1.194 W m⁻¹ K⁻¹ in the sheet-following frame, ρc_p 2.531×10⁶ J m⁻³ K⁻¹; derived), the heat source
  from the local cells and the sheets mapped onto the hexes conservatively; can, lid, plates, poles, insulators and air
  resolved (`data/geometry_domains.csv`).
- **Coupling.** Monolithic: sheet potentials, local cell unknowns, plate potentials, T, E_cell, I_cell in one system,
  with the local particle shells condensed. If memory forbids, the nested option: condense each local cell's interior
  onto its two sheet potentials and its T (an exact Schur complement per sheet point), leaving a global system of
  sheet potentials + plates + T.

**Tasks.**

1. Unrolled-sheet geometry: s(x, y) for every point of the Stage-3 cross-section; P(s); the tab positions in s.
2. Assembly, solver (Pardiso, N5), condensation.
3. **Limits (N20):** σ_foil → ∞ and isothermal reproduces Stage 1 per area (the unpaired layers excluded) to round-off;
   σ_foil → ∞ with the lumped thermal limit (k → ∞ everywhere) reproduces Stage 2.
4. Half cell with the mirror plane; one coarse full-cell run to confirm the symmetry (≤ 0.1 mV, ≤ 0.05 K).
5. Mesh study in s and z (N17).
6. Run the protocol in both modes.

**Checks.**

- Foil potential spans at 6120 s against T9, T10 (≤ 0.2 / 0.1 mV).
- T extremes and locations at 6120 s against T11; external range T12; SOC ranges T13.
- Voltage curve against T2 within the Stage-3 in-plane bound plus the Stage-1 mesh error.
- Balances: lithium, charge (per roll and per tab), energy (exact), heat flow out through h = generation − storage.

**STOP gate.** Plots P1–P13; the verification table T1–T16 with every entry pass/fail/not-addressed; the mesh study;
**the decision on the 3D FE mirror** (§26.2, item 3) and on using the decoded reference mesh (§24.4), both by the user.

### 14.7 Stage 5: the fully resolved 3D cell

**Goal.** The physics of the reference, every layer resolved, on our mesh. Confirms (or corrects) Stage 4 and
addresses every target.

**Model (as decided, §29.2–29.4).** CVFE on the **decoded reference mesh** (half cell with the mirror plane after the
coarse full-cell symmetry check), tabs, plates, poles, can, lid, insulators and air as the mesh has them; and the same
model on our generator's mesh for gate G3M-3. Particles condensed exactly. Temperature monolithic. Solver: the one the
Stage-3 benchmark chose (§29.2.6).

**Tasks.**

1. Mesh: thickness and particles from Stage 1, s and θ from Stage 3, z from Stage 4.
2. Anchor: the Stage-4 state at t = 0 mapped onto the resolved mesh; λ homotopy in the in-plane electrolyte coupling
   (N15: Δλ ≤ 0.175, ≤ 0.0875 near 1; cache every λ).
3. The first full protocol in replay mode; then events mode.
4. Mesh confirmation: one refinement in s and z together (N17), accepted if every target output changes by less than
   its tolerance.
5. Compare with Stage 4 everywhere: the difference is the in-plane transport the reduction neglects; it must lie within
   the Stage-3 bound.
6. Factorisation reuse in the transient (§11.11), measured.

**Checks.** Everything of Stage 4, plus the through-thickness current profiles at positions 1, 2, 3, 6 and the curved
cut (F6–F9, digitised), the temperature profiles across the roll at positions 1–4 (F12, the foil-period oscillation),
the heat-source maximum and its location (T16), the overpotential and current ranges at t = 0 (T14, T15).

**STOP gate.** Every verification target with pass/fail and the reason for every fail; the Stage-4 vs Stage-5
comparison; the cost table against the reference's (11.7 h, 55.5 GB); every row of the model-identity checklist (§25)
"identical" or an approved deviation.

**Stage 5b (not planned since §29.2; kept for reference): the 3D FE mirror.** Linear Lagrange finite elements on the decoded
reference mesh (`scripts/decode_mesh_geometry.py` gives vertices, elements and domain numbers), the particle extra
dimension as one 10-element linear chain per spatial node of the electrode domains, BDF order ≤ 2 at rtol 10⁻³, replay
mode; same Newton, Pardiso and cache stack. Target: Level 2 of §24.6. Cost comparable to the reference's (about 6.63×10⁶
unknowns, of which 4.69×10⁶ particle unknowns, full cell; `data/comsol_dof_count.csv`).

### 14.8 Stage 6: protocols beyond the reference

C-rate sweeps (continuation in C-rate with the tangent predictor; recursive halving), multiple cycles, longer or
shorter rests, pulses, drive cycles, ambient temperatures and cooling coefficients, on the Stage-4 model (Stage 5 where
Stage 3 showed in-plane effects matter). No verification target exists; the internal checks (balances, mesh,
switch-off regressions) still apply, and every result is labelled a prediction of the reference's parameter set.
Physics extensions the reference lacks (a measured thermodynamic factor with its matching κ, D, t₊⁰; Arrhenius
kinetics and transport; contact resistances; SEI) enter here behind switches, one at a time, with ablation tables
(N20, §21.5).

---
## 15. Physicality checks and debug plots

### 15.1 Data checks (before any solve)

The Stage-0 gate (§14.2): reproducible extraction, geometry volumes against the decoded mesh, I_1C = 17.21 A, tables
plotted, interpolants AD-safe, the initial OCV 4.2159 V.

### 15.2 Equilibrium and limit checks

- **The OCV state is an exact solution** (§9.8): every residual zero to round-off.
- **Zero current, non-uniform state:** after a rest long compared with every time constant (run 10⁵ s at I = 0), the
  cell relaxes to uniform c_l and uniform particles, and E_cell to the OCV of the average stoichiometries.
- **Low rate:** at C/100, E_cell = OCV(x̄, ȳ) within 1 mV.
- **Single-particle limit:** κ, D × 10⁴ gives the single-particle model.
- **Flat-sheet limit** (Stage 3), **infinite-foil-conductivity limit** (Stage 4), **thermal-off limit** (Stage 2 onward):
  bit for bit against the earlier stage.

### 15.3 Convergence monitoring

Print one line per accepted step and keep the log (full, never a tail):

```julia
@printf("t = %10.3f s  mode %-6s  dt %8.3f  it %2d  err %.1e  θ %.2f  α %.2f  E %.5f V  I %+.4f A  rel.res %.1e (%s)\n",
        t, mode, dt, info.iterations, info.err_est, info.theta, info.alpha_final, E, I, r, decode(ly, iw))
```

| Symptom | Likely cause | Action |
|---|---|---|
| More than ~5 Newton iterations per time step | step too large near an event or the end of discharge; predictor missing; inexact Jacobian | let the step control shrink Δt; run the AD spot check (§9.4) |
| θ near 1 for several iterations | inexact Jacobian, or a non-smooth term | AD spot check; search the residual for max/min/abs/clamp of unknowns |
| `damping_stalled` at a mild state | a residual bug | §11.10 step 2 |
| α collapses to 10⁻² and stays there | a stiff local block (particles at high rate) | `NL_ELIM=1` (§9.10) |
| Small error estimate, large relative residual | a weight block floor hides one row group | inspect the decoded worst row; check the blocks |
| Linear-solve residual above 10⁻⁸ | linear solver trouble | row equilibration, matching off, FGMRES (§9.6) |
| Newton cycles at a fixed residual with α = 1 | non-smooth term or inconsistent Jacobian | §9.7 item 8 |
| Time step shrinks repeatedly at a mode switch | missing consistent re-initialisation | §7.3 |
| A ramp step fails after all halvings | a fold or a real failure | arclength (§11.6) |
| Voltage spikes at one stored time | event located late or a step accepted across an event | §12.4 |

**Every failed step saves its evidence**: the failing state, the last converged state, the decoded rows whose
residuals cycle (`failed/`, §13.2). A failure without a saved state cannot be diagnosed later.

### 15.4 Mesh independence

Refine the count and the grading together (N17). Track: E_cell at t = 0; the 2.8 V and 4.2 V crossing times; the RMS
voltage over each CC segment; the foil potential spans; T_max at 6120 s; the max |i_loc| and the SOC ranges.
Report the change between the last two meshes and a Richardson estimate; accept ≤ 0.25 % on times and ≤ 0.5 mV on
voltages. In our CO₂R model both variants converged to ≤ 0.25 % on the production mesh, verified against a mesh more
than ten times finer (ours).

### 15.5 Domain and symmetry independence

- Half cell against full cell once (Stage 4, coarse): ≤ 0.1 mV and ≤ 0.05 K.
- The air gaps and insulators are thermal only; check that removing the air conduction (k_air → 0) changes T_max by
  less than the T11 tolerance, so the air treatment is not decisive (report it; keep the reference's treatment).

### 15.6 Conservation balances

The integrated FV form makes every balance exact up to the row residuals. Compute them with one function at every
cached state and treat a failure as a bug:

```
lithium (cell):    d/dt [ ∫ε_l c_l dV + Σ_electrodes ∫ε_s c̄_s dV ] = 0                          (closed cell)
charge:            ∫_neg a_v i_loc dV = −∫_pos a_v i_loc dV = −I_cell (with sign convention §1)
terminal current:  Σ terminal-face currents = I_cell; current through every tab sums to I_cell per polarity
energy (exact):    Σ q V = I_cell E_cell − Σ a_v i_loc U_H V + Σ q_mix V                           (§4.7)
heat (global):     ∫ q dV = d/dt ∫ ρc_p T dV + ∮ h (T − T_ext) dA
property range:    min/max c_l within the κ table (0–3000 mol m⁻³); κ, D, ν_T > 0; x, y in (0, 1)
```

```julia
"Relative errors of every balance at state u: |imbalance| / (sum of |terms| in that balance)."
function balances(u, ctx)
    return (lithium = lithium_balance(u, ctx), charge = charge_balance(u, ctx),
            terminal = terminal_balance(u, ctx), energy = energy_closure(u, ctx),
            heat = heat_balance(u, ctx), ranges = property_ranges(u, ctx))
end
```

> **The bugs these checks caught in our builds.** A gas closure that took one species from the others but left the
> diffusive fluxes not summing to zero created mass at every face; every result looked plausible and every sweep
> before the fix was discarded (2026-10-02). Two different equilibrium constants for one exchange created 2–61 %
> spurious carbon (2026-10-01). A Dirichlet condition supplied 9–45 % of an uptake without debiting the source. Run the
> balances from the first day.

### 15.7 Debug plot checklist

**Every stage makes all its required plots, every time, from the caches.** Sweep and time-series families are drawn
as thin lines in one light-to-dark colour ramp with a shared colourbar; **check that the colourbar runs the same way
as the lines** (a reversed colormap on the bar alone misread silently in our build). Field maps use smooth (Gouraud)
shading with a rainbow scale, a labelled colourbar and the geometry outlined (the convention the user expects, matching
the reference's figures; describe the style, never say a figure reproduces COMSOL).

| Plot | Content | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| **P1** voltage and current vs time | E_cell, I_cell over the cycle; the reference T2 overlaid; replay and events modes; mode shading | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **P2** difference to the reference | E_cell − E_ref vs time, with the segment boundaries | ✓ | ✓ | ✓ | ✓ | ✓ | |
| **P3** through-thickness profiles | c_l, φ_l, φ_s, i_loc, x_surf, y_surf across the sandwich at 60 s, 3060 s of discharge, 60 s, 2540 s of charge (the slide times) | ✓ | ✓ | ✓ | ✓ | ✓ | |
| **P4** particle profiles | c_s(r) at the separator and the foil side of each electrode, same times | ✓ | ✓ | ✓ | ✓ | ✓ | |
| **P5** heat decomposition | the terms of §4.7 vs time, stacked; energy-closure error vs time | | ✓ | | ✓ | ✓ | ✓ |
| **P6** temperature vs time | lumped T or T_min/T_mean/T_max; the T11 range at 6120 s marked | | ✓ | | ✓ | ✓ | ✓ |
| **P7** cross-section maps | i_loc, SOC, c_l over one roll's cross-section at the slide times | | | ✓ | | ✓ | |
| **P8** unpaired layers and sheet ends | i_loc along the sheet for the innermost positive and outermost negative coatings | | | ✓ | ✓ | ✓ | |
| **P9** in-plane bound | Stage-3 resolved vs reduced: voltage and i_loc difference along the sheet | | | ✓ | | ✓ | |
| **P10** foil potentials | φ_s on the Cu and Al sheets (unrolled), and the spans vs time (T9, T10) | | | | ✓ | ✓ | ✓ |
| **P11** temperature field | top view and cuts at 6120 s (cf. slide 25), external surfaces (slide 27) | | | | ✓ | ✓ | ✓ |
| **P12** temperature across the roll | T at positions 1–4 after 2540 s of charge (cf. slide 26) | | | | ✓ | ✓ | |
| **P13** verification table | every target T1–T16 and F1–F13: value, reference, difference, tolerance, pass/fail | ✓ | ✓ | ✓ | ✓ | ✓ | |
| **P14** solver convergence | Newton iterations per step, Δt, relative residual, balance errors vs time | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **P15** mesh studies | each tracked output vs 1/N (or h), with the Richardson fit | ✓ | | ✓ | ✓ | ✓ | |

**A review page.** From Stage 1 on, keep one review page (an HTML artifact the user can open) that shows the model
against **every** verification target and every reference figure at once, regenerated from the caches by a script,
with each panel labelled with its source and its tolerance. In our CO₂R work the user repeatedly found panels missing
or stale on the review page and asked that every update show the model against all the data (2026-10-12). Here the
"data" are the COMSOL targets; if measured data ever arrive, they go on the page too, marked as measured.

---

## 16. Module structure

```
liion3d/
├── Project.toml            # ForwardDiff, SparseArrays, LinearAlgebra, Printf, TOML; OrdinaryDiffEq (Stage-1 check);
│                           # Pardiso, Krylov (Stage 4+); SparseConnectivityTracer, SparseMatrixColorings (cross-checks)
├── constants.jl            # F, R (CODATA 2018) and nothing else
├── units.jl                # conversions (§18), applied on reading, never inside the residual
├── params.jl               # reads data/parameters.csv; switches; Ref-backed values for sensitivity runs
├── tables.jl               # reads data/tables/*.csv; AD-safe interpolants and logged extrapolation (§5)
├── geometry.jl             # the cross-section of the .mph's geometry sequence; unrolled sheet coordinates; tabs; can parts
├── mesh.jl                 # graded lines; polar and Cartesian blocks; face list; extrusion in z; hex blocks for the can
├── layout.jl               # Layout, index functions, blocks, decode
├── electrolyte.jl          # κ, D, t₊, ν_T; face fluxes (§9.3)
├── kinetics.jl             # i0, Butler–Volmer, regularisation options (§4.4)
├── particle.jl             # shells, surface extrapolation, static condensation, nonlinear elimination (§9.10)
├── thermal.jl              # heat sources (§4.7), face work, laminate averages, convective ghost faces
├── protocol.jl             # Mode, mode rows, event functions, replay schedule (§7)
├── residual_p2d.jl         # Stages 1–2
├── residual_2d.jl          # Stage 3
├── residual_msmd.jl        # Stage 4
├── residual_3d.jl          # Stage 5 (same cell_source / face_flux functions)
├── jacobian.jl             # dense AD, element-by-element AD, pattern probe, check_jacobian
├── linsolve.jl             # AffineLU (UMFPACK), PardisoLU (iparm, equilibration, refinement, FGMRES)
├── newton_affine.jl        # the kernel, weights, step guard hook — ONE copy for all stages
├── continuation.jl         # ramps, recursive halving, arclength, residual assertion
├── timeint.jl              # BDF2, error control, events, consistent re-initialisation
├── cache.jl                # save/load, manifests, hashes, resume
├── balances.jl             # §15.6
├── run_stage0.jl … run_stage6.jl
├── plots/                  # every plot script reads the caches
├── test/                   # unit tests, targets.toml, regression gates
└── output_stageN/          # caches, logs, figures (git-ignored except summaries)
```

**Every `run_stageN.jl`:** writes or checks its manifest; prints the parameters' hash and the switches; caches every
accepted state immediately; computes the balances; makes every required plot; prints the summary; **exits** (it
never starts the next stage).

**Parameters that a sensitivity run changes** live in `Ref`s, so a driver can change them without restarting Julia:

```julia
const _sep_brugg = Ref(1.5)                    # A4: COMSOL "Bruggeman" option assumed 1.5 (data/parameters.csv)
sep_brugg() = _sep_brugg[]
set_sep_brugg!(v) = (_sep_brugg[] = v)
```

### 16.1 Why Julia

One language with the CO₂R and plasma models, so the solver stack (`newton_affine.jl`, the Pardiso wrapper, the
element-AD assembly, the caches) is reused, not rewritten. ForwardDiff gives exact Jacobians of type-generic code
with no hand derivation (N1, N4). The sparse direct and Krylov solvers we debugged at 6.2×10⁵ unknowns (Pardiso.jl,
Krylov.jl) are Julia packages. The models stay single-process programs that run on the laptop, [workstation] and [second machine] alike.

### 16.2 Tests

`test/` runs in minutes on the laptop and is run before every commit: the OCV residual, AD against central
differences, sparse against dense AD column by column on a small mesh, condensed against uncondensed, the switch-off
regressions (bit-identical), the balances on a short Stage-1 run, the interpolant checks, the parameter readers
against `data/parameters.csv`. A script is run end to end before it is committed; a result in the REPL does not count
(a committed script once carried a clamp of ±0.05 on unknowns of order 10⁵ that the REPL session had not had, and it
cost weeks; ours).

### 16.3 Running Julia, and the machines

- **Never more than 2–3 Julia processes at once** on one machine (each takes ~350 MB of JIT memory before any model;
  221 at once crashed the laptop). One large job per machine for Stages 4–5.
- **Check memory first:** `uptime`, `sysctl -n vm.swapusage`, `ps -ax -o %cpu,rss,command -r | head` on the laptop
  (16 GB; shared with the user's own jobs: never kill processes that are not yours). A swapping laptop ran a 5-minute
  test in 24 minutes (ours).
- **[workstation]** (lab workstation, Xeon w7-3565X, 32 cores, 191 GB RAM, of which WSL sees 93 GB unless `.wslconfig` raises
  it): `ssh [workstation]`, login shell Windows cmd; run Linux work as `ssh [workstation] 'wsl -e bash -lc "..."'` (filter the
  banner); never nest `\"` inside that string (cmd does not honour it): write a script, `scp` it, run
  `wsl -e bash /mnt/c/Users/[user]/x.sh`. Julia at `<workspace>/.juliaup/bin/julia`. Launch every job as
  `nohup setsid bash job.sh > /dev/null 2>&1 < /dev/null &`; a job started from a plain subshell dies with the ssh
  session, and the WSL VM itself stops about 60 s after the last session ends, so hold a session open (a local
  background task) or use the Windows Task Scheduler. `scp` lands in `C:\Users\[user]\` (`/mnt/c/Users/[user]/` in
  WSL); strip CRs from scripts. Make the project's `Project.toml` complete (do not rely on a global environment).
- **[second machine]** (Windows, i9-9900K, 8 cores, 32 GB, ~19 GB free): `ssh [second machine]`, PowerShell (`;` not `&&`). Julia 1.12.5 at
  `C:\Users\[user]\AppData\Local\Programs\Julia-1.12.5\bin\julia.exe`. Launch detached with
  `Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="cmd.exe /c <file>.cmd"}`;
  write `.cmd` files from Python with CRLF. A watchdog must find Julia as the child of its launcher (the process
  command line shows only `julia.exe`). The user's own jobs and repos there are theirs: check
  `Get-Process julia,python` first and touch nothing else. Suitable for Stages 1–4, not for a fine Stage 5.
- **Log every remote run in full** (`> run.log 2>&1`, never `| tail`), keep the launch script next to the log, name
  runs so `build_history/sync_logs.sh` finds them (CLAUDE.md).

---

## 17. Common pitfalls and solutions

| Pitfall | Symptom | Fix |
|---|---|---|
| Starting Newton from φ = 0 | exp overflows or a meaningless first step | start from the exact OCV state (§9.8) |
| Override of a boundary CV's row for a terminal potential | current not conserved (\|Δi\|/i ≈ 2 in our CO₂R build) | ghost face (§6.1) |
| Divided FV form | Jacobian entries spanning many decades; slow or divergent Newton | integrated form (§4.9) |
| Transient term written with ln c | lithium not conserved in time | ε_l V (c(u) − c_old)/Δt (§3.6) |
| ν_T applied to both the current and D | thermodynamic factor counted twice | D already contains it (§4.2) |
| κ, D, t₊, ν_T from different sources | negative dissipation at some concentrations | one self-consistent set per electrolyte (§4.2) |
| i²/κ as the electrolyte heat | heat larger than the electrical input | face work −i_l·∇φ_l (§4.7) |
| Joule heat computed from cell-centred gradients | energy closure fails by a few % | face work with the same face currents as the charge balance (§4.7) |
| Property evaluated at a face-averaged state | inconsistent fluxes at material interfaces | evaluate at cell centres, average harmonically (§9.3) |
| Arithmetic mean conductance at the foil–electrode face | wrong potential drop at the interface | harmonic mean (§6.3) |
| `zeros(n)`, `Float64(x)`, `floor` in the residual | ForwardDiff errors or a silently wrong Jacobian | type-generic checklist (§9.4) |
| A type parameter named `T` | shadows the temperature; cryptic type errors | `ElT` |
| Finite-difference Jacobian in production | Newton stalls near ‖F‖ ~ 10⁻³ | exact AD (§9.4) |
| Residual-norm line search with row weights | one row invisible; stalls | affine-covariant kernel (§11.3) |
| Component-wise step clamps | rotated direction; ‖F‖ grows | one uniform factor (§9.10) |
| Accepting steps with a rising merit | iterates wander | monotonicity test (§11.3) |
| max/min/abs/clamp of unknowns in the residual; protocol written with max() | Newton cycles at a fixed residual | smooth forms; discrete modes (§7.2, §9.7) |
| Stoichiometry stepping outside (0, 1) | NaN in i_0 (square root of a negative) | fraction-to-boundary guard (§9.10) |
| Pattern probed at the OCV state without perturbation | missing Jacobian entries; stall later under load | probe at a perturbed state (§9.5) |
| I_cell computed as a volume integral of a_v i_loc | a dense row; colouring collapses | terminal-face current (§9.5) |
| Pardiso with weighted matching on | linear solves wrong by orders of magnitude | `iparm(13) = 0` (§9.6) |
| Trusting GMRES's own residual | Newton stalls while GMRES reports success | recompute ‖Jx − b‖; FGMRES (§9.6) |
| Accepting a step that crosses an event | voltage beyond the limit; wrong protocol timing | locate the event, re-solve (§7.3, §12.4) |
| No consistent re-initialisation after a switch | tiny steps and failed Newton right after the event | algebraic solve at fixed differential state (§7.3) |
| Comparing an exact-event model with the late-switching reference point by point | apparent errors of 10–75 s after each switch | replay mode for point-by-point comparison (§7.4) |
| Tuning a parameter to close a gap to the reference | a model that matches for the wrong reason | the reference is not data; diagnose (§20) |
| Mixing the reference's cl_ref = 2000 with the initial 1000 unknowingly | initial i_0 0.707 i_0,ref, surprising early voltages | it is the reference's choice (A1); keep it and report |
| Treating the roll core as void | inner layers behave differently from the reference | the core is separator in the reference (A3) |
| Stale cache after a parameter change | wrong results that look converged | manifest hashes; refuse mismatched caches (§13.5) |
| Deleting caches | 20–30 min to rebuild each | never delete; warm-start from them (§13.1) |
| Several large Julia processes at once | swapping or a crash | one large job per machine (§16.3) |
| Logging only a tail of a remote run | the failure that matters is gone | full logs, launch scripts kept (§16.3) |

---

## 18. Units and conversions

Convert on reading, in one place (`units.jl`), never inside the residual.

| Quantity | Common unit | To SI |
|---|---|---|
| current density | mA cm⁻² | × 10 → A m⁻² (the .mph's i_0,ref 0.11 mA cm⁻² = 1.1 A m⁻²) |
| concentration | mol L⁻¹ (M) | × 1000 → mol m⁻³ |
| specific capacity | mAh g⁻¹ | × 3.6 → C g⁻¹ |
| capacity | Ah | × 3600 → C (Qcell = 61,940 C ≈ 17.2 Ah; derived) |
| C-rate | 1C | I_1C = Qcell/3600 s = 17.21 A for this cell |
| areal capacity | mAh cm⁻² | × 36 → C m⁻² |
| conductivity | mS cm⁻¹ | × 0.1 → S m⁻¹ (κ(1 M) = 0.2873 S m⁻¹ = 2.873 mS cm⁻¹) |
| diffusivity | cm² s⁻¹ | × 10⁻⁴ → m² s⁻¹ |
| temperature | °C | + 273.15 → K (the positive OCP references 298 K, not 298.15 K) |
| heat source | W cm⁻³ | × 10⁶ → W m⁻³ |
| sheet resistance | mΩ/□ | × 10⁻³ → Ω per square |
| entropic coefficient | mV K⁻¹ | × 10⁻³ → V K⁻¹ |
| thermal voltage | RT/F | 25.26 mV at 293.15 K (derived) |
| F/(RT) | — | 39.6 V⁻¹ at 293.15 K |

Constants (CODATA 2018): F = 96 485.332 12 C mol⁻¹, R = 8.314 462 618 J mol⁻¹ K⁻¹. The .mph uses COMSOL's built-in
`F_const` and `R_const`; recomputing the .mph's k_neg and k_pos from i_0,ref with the CODATA F reproduces COMSOL's
values to 3.4×10⁻¹¹ relative (derived), so the constants agree.

---
## 19. Verification targets

### 19.1 What the targets are

The reference contains no measured data. Its results are verification targets: an independent implementation of the
same physics with the same parameters should reproduce them within the larger of the two discretisation errors. The
full list, with sources and proposed tolerances, is `docs/pptx/verification_targets.md`.

**Primary gates: the numeric tables COMSOL printed in the model report** (with the digitised slide figures, these and
the stored plot ranges are all the verification data there will be; §29.5). Two result tables, each held twice (decoded
from the model archive at full precision, and printed by the report to five figures; `scripts/check_report_tables.py`
asserts they agree):

| Gate | Report | Data | Gates |
|---|---|---|---|
| R1 | §4.3.1 Probe Table 1: average of φ_s over boundary 6527 (the cell voltage) vs time, 179 rows | `data/comsol_reference/comsol_cell_voltage_probe.csv` (decoded), `report_probe_table1.csv` (printed) | T2–T8: Stage 1 (with the expected 3D differences), Stage 4, **Stage 5 acceptance** |
| R2 | §4.3.2 Maximum and Minimum Values: T extremes and their locations at 6120 s | `comsol_temperature_minmax_t6120.csv`, `report_maxmin_temperature.csv` | T11: Stage 2 (bracket), Stages 4 and 5 |
| R3 | §2.7 mesh statistics and the §3.3 solver log | `data/comsol_mesh_stats.csv`, `data/comsol_dof_count.csv` | Stage 0 (geometry volumes sum to 4.841×10⁻⁴ m³), the FE mirror on the decoded mesh (§26: DOF counts per field) |

The report's "Surface Average 1" (§4.2.2, φ_s averaged over the same boundary 6527) has no stored values: it is the
same quantity as R1. Its 23 plot groups carry no data (the file stores no solution; `docs/comsol_report/plot_groups.md`);
the stored plot ranges below (T9–T16) and the slides are what remains of the fields. The numeric core:

| ID | Target | Reference value | Stage first addressed |
|---|---|---|---|
| T1 | 1C current | 17.21 A (slide 12: "~17 A") | 0 |
| T2 | E_cell(t), 179 points (R1) | `data/comsol_reference/comsol_cell_voltage_probe.csv`; report §4.3.1 | 1 (with expected 3D differences), 4, 5 |
| T3 | E_cell at t = 0 | 4.0786 V | 1, 5 |
| T4 | 2.8 V crossing (reference switch) | 3060.6 s interpolated (3079.165 s switch) | 1, 5 |
| T5, T8 | rest ends | 3584.165 s, 7802.849 s (505 s rests, A19) | 1 |
| T6 | 4.2 V crossing (reference switch) | 6067.7 s interpolated (6143.434 s switch) | 1, 5 |
| T7 | end of CV (C/20 = 0.860 A) | 7297.849 s | 1, 5 |
| T9, T10 | foil potential spans at 6120 s | Al 3.76 mV (slide: ~3.8 mV); Cu 1.62 mV (slide: ~1.6 mV) | 4, 5 |
| T11 | T_min, T_max at 6120 s (R2) | 28.3419 °C at (0.004, 0.00475, 0.198) m; 30.4223 °C at (0.0875, 0.013812, 0.16485) m; report §4.3.2 | 2 (lumped), 4, 5 |
| T12 | external T range at 6120 s | 27.6877–30.4789 °C | 4, 5 |
| T13 | SOC ranges at 6120 s | negative 0.33176–0.59282; positive 0.16455–0.42543 | 3, 4, 5 |
| T14 | overpotential ranges at t = 0 | negative −0.0736…89.007 mV; positive −75.702…0.176 mV | 3, 5 |
| T15 | local current ranges | negative (t = 0) −0.00227…4.3954 A m⁻²; positive (6120 s) up to 2.2173 A m⁻² | 3, 5 |
| T16 | heat source at 6120 s | ln(Q_h) −15.867…15.316 (Q_h,max ≈ 4.5×10⁶ W m⁻³) | 4, 5 |

Figure targets F1–F13 (slides 12–27) must be digitised before use, with the digitisation error recorded.

### 19.2 How to compare

- **Voltage:** in `PROTOCOL=replay` point by point at the 179 stored times (our time steps land on the reference's
  60 s output grid; event times are imposed); in `PROTOCOL=events` segment by segment, time-aligned at each segment
  start, plus the interpolated crossings T4, T6.
- **Ranges at a stored time:** compare our minimum and maximum over the **same domain selection** the reference
  plotted (`docs/comsol_model_summary.md` §8 names the plot groups; the selections are in
  `docs/extracted/dmodel_feature_dump.txt`), at the same time, with the reference's units.
- **Locations:** T11 gives coordinates: our T_max and T_min must lie in the same region (cell centre, top corner).

### 19.3 The reference's own error

The reference used BDF with rtol 10⁻³ (algebraic variables excluded), detected events one step late (§7.4), and
used linear Lagrange elements, 12 through each electrode coating but only about 15 along each 75 mm straight piece and 6
up the roll (`docs/comsol_model_summary.md` §6). Its
voltage curve therefore carries a time-discretisation error and a through-thickness discretisation error of its own.
Estimate both in Stage 1: run our P2D at the reference's resolution (one or two CVs per layer) and at ours, and at
rtol_t 10⁻³ and 10⁻⁵. The differences bound how closely we can expect to agree. If our mesh-converged model differs
from the reference by more than that bound, look for a formulation difference (§22) before anything else; if it
differs by less, the agreement is as good as the reference allows. Never tune a parameter to close the gap.

---

## 20. Calibration policy

**There is nothing to fit in this project at present.** The reference's parameters define the case; its outputs are
verification targets, not data. Fitting to model-generated outputs makes the comparison circular (in our solution-
thermodynamics work, Pitzer-generated tables in a fit did exactly that, and were removed).

If a mismatch with the reference remains after Stage 5:

1. Check the solver and the balances (§15) and the switch-off regressions (§14).
2. Check every ambiguity (§22) by running both alternatives.
3. Check the reference's own error (§19.3).
4. Report the remaining difference with its most likely cause. Do not change a parameter to remove it.

**If measured data arrive later** (a cell of this design cycled in the lab), the rules from our CO₂R fits apply
(N24): fit only to measured data; calibrate a parameter to an independent measurement rather than fitting it whenever
one exists; rank parameters by their sensitivities from the live factorisation before fitting (plasma guide §20.2);
fewer fitted parameters unless more are physically required; CMA-ES with bounds for more than about four parameters,
with the start re-scored and kept as the incumbent (CMA-ES never evaluates its start; in our fits a child run "lost"
to its parent by search failure alone); a sloped penalty for infeasible trials; held-out data sets; an ablation table
for every feature; a review page showing the model against **all** measured data; every physics change makes every
fit stale.

---

## 21. Lessons carried over from the CO₂R and plasma work

The physics does not carry over; the lessons do. Each entry: what happened (ours), then the rule here.

### 21.1 Adding physics without breaking what works

- **Every new piece of physics is a switch, off by default, and "off" is bit-identical to the model before it.** All
  of our CO₂R model extensions went in this way (e.g. max |Δi| = 0 over 221 voltages with the switch off).
  *Rule:* every departure from the reference (§22) and every extension (§14.8) is a switch; run the bit-identical
  regression before trusting it.
- **Keep the previous model as the regression reference.** Our larger model's 1D mode had to reproduce the 1D curve byte
  for byte. *Rule:* the flat-sheet limit of Stage 3, the infinite-foil limit of Stage 4 and the thermal-off limit of
  Stage 2 reproduce the earlier stage exactly.
- **A new coupling enters through a blend θ, with θ = 0 exactly the previous model.** θ = 0 failing to reproduce "off"
  in one of our models exposed a bug (+1.7 K false heat and a spurious mass source) that had looked like a cascade of
  physical folds. *Rule:* the λ homotopy of Stage 5 starts from the Stage-4 state exactly.
- **When a bug fix changes results, keep the old behaviour reachable for regression only and label every result
  computed before the fix.** Our gas-closure fix kept `SM_CORRECTION=0` and labelled 46 earlier sweeps as
  contaminated.

### 21.2 Consistency audits

- **Audit for physics counted twice.** List every physical effect and every equation it enters. One CO₂R audit found
  ten defects; a double-counted transport term made a spurious fold. *Battery candidates:* ν_T on both D and the
  current (§4.2); heat of reaction counted both as a·i·η and inside an "entropic" term; Joule heat in the electrolyte
  as i²/κ on top of the face work (§4.7); the foil current counted in the electrode's σ as well; the heat of mixing
  both in the particles and in the electrode (the reference turns one off).
- **One thermodynamic description per phase, used by every term that touches it.** Each side of an interface uses
  its own properties (a rule every one of our models follows). *Battery:* the same
  E_eq(x, T) in the kinetics, the reversible heat and the OCV checks; the same κ_D in the current and the heat; the
  same t₊ in the salt flux and the concentration-cell potential.
- **Gibbs–Duhem and Maxwell consistency for any activity model** (§4.2).
- **Check reciprocity of every cross-coupling.** A one-way coupling is not Onsager-symmetric; our reciprocity measure,
  which must stay below 1, reached 21 in a catalyst layer at high current. *Battery:* the electrolyte transport matrix
  (κ, κ_D, D, t₊) must be positive definite; thermal diffusion terms, if ever added, need their Dufour partners.
- **Plot every quantity that must be continuous across every interface:** φ_s and current across electrode–foil and
  foil–tab–plate faces; c_l, φ_l and ionic current across electrode–separator faces; T and heat flux everywhere. A chemical potential jumping 18.6 J mol⁻¹ at an internal face exposed an inconsistent interface condition in one of our models.
- **A physical-plausibility objection deserves a full diagnosis before the result is defended.** Our gas-closure bug was found because a computed current trend made no physical sense.

### 21.3 Numerics

Section 10 is the full list (N1–N24). The four that cost the most days: the dense row that wrecked colouring (N2,
8.5×), component-wise clamps and growth acceptance (N7, N9), uncondensed stiff local unknowns (N10, the root cause of
the stalls of a larger CO₂R model of ours), Pardiso's weighted matching (N5, residual 2×10¹⁰).

### 21.4 Time and protocol

Compare with what was measured: when the measurements are potential or current holds rather than a steady sweep,
simulate the protocol and compare the averages the experiment reports, not the steady state a sweep would give.
*Battery:* simulate the protocol exactly as the reference ran it (replay mode, §7.4) before comparing, and
know the reference's own event and step behaviour (§19.3).

### 21.5 Provenance and data

- Every parameter verified by opening the primary PDF; ask the user for PDFs by DOI (§8.2).
- When sources conflict, prefer the one with a citable published (PDF) precedent; document the other as a sensitivity.
- Prefer the most rigorous, self-consistent option by default; report what changed and why rather than asking which to
  use (but still ask before anything irreversible or outward-facing, such as pushing).
- Fit only to measured data; never to model-generated tables (§20).
- Verify transcribed data against the source; record any data left out and why.

### 21.6 Running long jobs and working with agents

- Launch detached with full logs, cache every step, resume options, check memory first, one large job per machine
  (§16.3).
- Parallel agents work in their own worktrees and run directories at an explicit base commit; no agent runs a launch
  script it did not write (one of ours re-ran an old harness and overwrote its logs); merge only after the merged tree
  passes the tests on the machine that will run it.
- Keep the build history (requests, replies, diffs) and the full run logs next to the code (`build_history/`,
  CLAUDE.md). They are how a later reader, or a later agent, finds out why something is the way it is.
- COMSOL is a verification reference. Describe our code as an implementation of the published porous-electrode
  physics; never as copying COMSOL. Do not modify the user's .mph files.

---

## 22. Ambiguities and open decisions

Each ambiguity is reproduced as in the reference by default and carried as a labelled option. "Resolve" says what
settles it.

| ID | Ambiguity | Reference choice (default) | Alternative (switch) | Resolve by |
|---|---|---|---|---|
| A1 | Initial electrolyte concentration: Initial Values sets c_l = 1000 mol m⁻³; the global `cl_0` = 2000 is unused; the kinetics reference c_l,ref = 2000 | 1000 (`INIT_CL=1000`) | 2000 | **decided (decision 7):** 1000, the model's value; Doyle 1996 Table II has 2.00 mol dm⁻³ for the cell whose kinetic reference the model uses (register R1); Stage 1 reports the 2000 run as a sensitivity |
| A2 | Global `T` = 298 K is shadowed by the temperature field; T₀ = 293.15 K | field T | constant 298 K | Stage 1: T3 at 293.15 K vs 298 K |
| A3 | The roll cores (domains 228, 229) are electrolyte-filled separator, although the Air material is also assigned | separator (`CORE=separator`) | inert core | slide 22 supports the reference; Stage 3 sensitivity |
| A4 | Separator Bruggeman exponent not stored in the file | 1.5 (`SEP_BRUGG=1.5`) | 3.3 (as the electrodes) | **resolved**: COMSOL documents its Bruggeman option as ε^1.5 (BDM UG 6.4 pp. 251–252), the report shows it (`equ_liion2_sep1_5`), and Fuller 1994 (p. 2–3) uses ε^1.5 with void fraction 0.4; Doyle 1996 used ε = 1 in its polymer separator (register R2) |
| A5 | Interpolation schemes: "cubic spline" end conditions; "piecewise cubic"; extrapolation of dE/dT | not-a-knot spline; shape-preserving PCHIP; Eeq_pos linear with the end slope (C¹); κ linear and dE/dT constant outside (defaults) | natural spline (`SPLINE_BC`); constant Eeq_pos extrapolation (`EEQ_POS_EXTRAP`) | **mostly resolved** by the COMSOL Reference Manual's interpolation page (§4.6): only the spline's end conditions remain; Stage 1: natural vs not-a-knot moves E(0) by 7 µV, the 2.8 V crossing by 1.4 s (0.05 %), the CC RMS by 0.1 mV (`docs/stage1/register_effects.csv`); the secant extrapolation of the first estimate would have moved E(0) by 5 mV, constant extrapolation by 24 mV |
| A6 | `UseApproximateHeatOfMixing = 1` (porous electrodes) is undocumented; particle-resolved heat of mixing is off (documented, UG pp. 132, 312) | `MIXING_HEAT=approx`: i_v [E_th(surface) − E_th(average)] | `none` | the report (§28.5) prints the term in each electrode's heat source; **but see A27**: the reference's temperatures say it does not act |
| A7 | Kinetic form "lithium insertion": exponent placement on (c_s,max − c_s), c_s and c_l/c_l,ref | i_0 as §4.4 | — | **resolved** by the report's compiled `ilocmid_per1` (§28.3); still check i_0 = i_0,ref at the reference state |
| A8 | Copper "linearized resistivity" sub-model present but not referenced | σ constant 5.998×10⁷ S m⁻¹ | ρ(T) = 1.72×10⁻⁸ (1 + 0.0039 (T − 298)) Ω m | COMSOL default behaviour of "from material"; Stage 4 sensitivity (foil span) |
| A9 | Qcell uses 21190 mol m⁻³ × (0.9 − 0.01), not c_s,max | as given (17.21 A) | — | **settled (decision 6):** cited to the report §2.1.1.1; primary source not identified; it only sets the current |
| A10 | No contact resistance anywhere (ground's option off; identity pairs) | none | tab–plate contact resistance | not in the reference |
| A11 | Can and collector CAD only as decoded bounding boxes and volumes | boxes with matched volumes | STEP geometry | the user (sources_to_fetch, last section) |
| A12 | Reference particle discretisation: 10 **linear** elements (`Nord = 1`), cube-root spacing (UG p. 132); ours finite volumes | 40 equal-volume shells (production) | 10, 20, 80; the 1D FE mirror (§26.3) | **measured (Stage 1):** N_r = 10/20/40 differ from N_r = 80 by 4.0/1.9/0.8 mV at most (in the first second after a current step), 1.07/0.39/0.10 mV RMS; crossing times within 0.004 % from N_r = 20; production N_r = 40 |
| A13 | "Extrapolate insertion kinetics": first-order kinetics within 10⁻³ of the stoichiometry limits, and the c_l guards | the report's expressions (§4.4, §28.3; guards at 1 mol m⁻³, not 10⁻³) | off | **form resolved** by the report; Stage 1 still proves them inactive (min/max x_surf, y_surf, c_l from our own solution) |
| A14 | Air in the gaps is a conducting solid (no convection or radiation) | as reference | — | not in the reference |
| A15 | The tolerance of the reference (rtol 10⁻³, algebraic excluded) and its coarse along-sheet and z mesh | — | — | **through-thickness, particle and time part measured (Stage 1):** the 1D FE mirror at the reference's counts and tolerance differs from the converged solution by 0.37/0.48 mV RMS (CC discharge/charge) and 2.0 mV at most (after current steps); along the sheet and in z: Stage 4 |
| A16 | Work-plane orientation (local x = −X, local y = −Y) | as decoded | — | resolved by the tab positions in the mesh |
| A17 | `tabledata2` decoded as min/max (x, y, z, T) at 6120 s | as decoded | — | resolved: matches the stored plot range |
| A18 | The global SOC variables use `socmin_neg`, `liion2.socmin`, `mat7` limits; unused by any active feature | ignored | — | none needed |
| A19 | Both rests in the reference last 505.000 s, not the set 500 s | replay the reference's switch times (`PROTOCOL=replay`); 500 s in `events` mode | `REST_S=505` in events mode | COMSOL documentation of the cycling feature's rest timer; or ask the user |
| A20 | Event detection one step late in the reference (13 mV and 14 mV overshoot) | exact location in `events`, imposed times in `replay` | — | §7.4 |
| A21 | Type of the Current Distribution Initialization | primary (constraint φ_s − φ_l = E_eq, i_v = 0; potentials only) | secondary | **resolved** by the report (§28.6) and UG p. 64 (the default is primary); converged in one iteration, as a linear problem does |
| A22 | Thermoneutral voltage in the approximate mixing heat: the compiled variable is E_eq + T ∂E_eq/∂T; the UG (p. 311) and the report's image `equ_ech1_5` give E_eq − T ∂E_eq/∂T | as compiled (`ETHERM_SIGN=reference`) | `documented` | primary sources (Rao & Newman 1997 Eq. 15, Thomas & Newman 2003 p. A180) support the documented sign; reference kept (R4); no export exists; Stage 2 reports the size of the difference (positive only) and whether T(t) can tell |
| A23 | Does `subst(Etherm, cs_surface, cs_average)` reach the positive's E_eq, which comes from the material through its model input? | yes (`MIX_POS=on`) | no: zero mixing heat in the positive | no export exists; Stage 2 brackets both |
| A24 | What the stored t = 0 point is: the primary CDI state, or BDF's consistent initialisation with the kinetics | consistent initialisation | the CDI state | **resolved (Stage 1):** the primary distribution gives 4.2128 V, the consistent kinetic state 4.0840 V against the stored 4.0786 V; the stored point is the kinetic state |
| A25 | Q_cell = intop3(21190 × 0.89) F ε_s,pos over the 374 paired positive domains, I_1C = Q_cell/3600 s: on straight-sided elements (17.2056 A) or on the exact arcs (17.2446 A, +0.23 %)? | **straight-sided, 17.2056 A** (`QCELL_GEOM=:reference`) | `:exact_arcs` (17.2446 A) | **resolved 13 October 2026 from the reference itself:** (1) I_dch = −Q_cell/3600[s] is an expression, not a typed value (`/var2`, `liion2/cdc1:Ich`, report §2.1.1.1); intop3 is an Integration coupling with default settings (`/intop3`); (2) the component's geometry shape function is "Automatic" (report §2), and every compile log prints three lines, "Linear Lagrange, Quadratic Lagrange, Quadratic Lagrange", in the order of the component-geometry map `[geom2, pce1 particle dimension, pce2 particle dimension]` (`p:compgeommap`); the two identical particle dimensions are the two quadratic lines, so the 3D geometry geom2 compiles with **linear** geometry shape functions (isoparametric with its linear physics): every integral, Q_cell included, runs over the straight-sided elements, whose volumes the decoded mesh gives exactly; (3) the slides' current plateaus agree: F1 reads 17.178 A, F11 17.211 A (one pixel = 0.036 A); the straight-sided value sits within 0.8 px of both, the curved one 1.8 px from F1's. Not evidence: T1's 17.21 A, which was our own recomputation from the decoded volume. In the 1D model nothing changes (i_1C = 19.5155 A m⁻² on the straight-sided paired area A_pos = 0.881637 m²); the switch matters only for our own curved meshes (sub-stage 3M) |
| A27 | Does the printed approximate heat of mixing act in the reference's solve? | **`MIXING_HEAT=approx`: decided ON by the user on 14 October 2026** (the reference's own setting, `UseApproximateHeatOfMixing = 1`; the COMSOL 6.4 solve behind R1 has it). It was `none` from 13 to 14 October ("Agree, turn it off and confirm at the 3D stage"): the gate results of Stages 2–4 and the Stage-5 runs before `s5_fx_*` were run with it off | `none` (the switch; `mix=none`) | Stage 2 evidence: as printed the lumped cell generates 23.4 kJ up to 6120 s (27 % mixing heat) and reaches 32.3 °C, 1.8 K above the reference's exact maximum (R2, 30.42 °C) and 2 K above its hottest point (F11) all cycle. The reference's temperatures bound its heat by about 19.4 kJ, even with its hottest point taken as the mean. Without the term the cell generates 16.6 kJ and reaches 28.8 °C, inside the reference's range. Literal evaluation of the printed expression on our states (`scripts/check_mixing_literal.jl`): nonzero, since the negative's E_eq contains `liion2.cs_surface` literally; our term matches it to 3 × 10⁻¹⁵, 6.4 kJ in the negative and 0.6 kJ in the positive over the cycle. Audit, no slip found: the heat capacity covers all 1659 domains (4.8406 × 10⁻⁴ m³, the reported mesh volume) with the reference's properties; h·A uses h = 5 W m⁻² K⁻¹ on exactly the 43 boundaries Heat Flux 1 lists, less the 2 in contact. **Confirm in Stage 4** against the exact 3D extremes (R2) **Reopened 14 Oct 2026 (branch `fix1d`, for the user's decision): R1 and the temperature targets come from two different solves.** R1 is the 14 April 2026 solve in COMSOL 6.4.0.343 (`lastComputationVersion`; events 6143.4, 7297.8, 7802.8 s in its log); F1, F11 and the stored plot ranges come from an earlier solve (pg44 stores data to 7779.909 s, the study's `p:t`; the slides' switches 3071/3574/6137/7276/7780 s). F1 − R1 in the CC discharge follows minus the 1D signature of the printed term (−0.15/0.01/0.52/0.66/0.64/1.28 against 0.04/0.18/0.40/0.61/0.72/1.44 mV in 500 s bins), and the 3D error against R1 contains 0.91–1.0 × that signature: the solve behind R1 has the term (`UseApproximateHeatOfMixing = 1` on both electrodes), the solve behind the temperatures does not. `MIXING_HEAT=:approx` runs in 3D (segregated solve; the monolithic solve refuses it and asks for `segregated` or `mix=none`); **decided ON by the user on 14 October 2026 and the default again** in 1D, Stage 4 and Stage 5 (`docs/stage5/offset_fix1d/`) |
| A26 | The roll has no separator on its outer surface (the layer facing the can) | as the reference (Stage 0: the reconstruction matches the decoded cross-section to 10⁻¹¹ only without it) | — | **resolved** by the decoded mesh (Stage 0); consistent with the deletions del1, del2 of the sequence |

**Decisions (12 October 2026, §29.1):** reference choices are the defaults; half cell approved after one full-cell
check; PDFs opened (`docs/primary_source_verification.md`); no COMSOL exports. Differences between the
reference and its primary sources are kept and listed in register §29.6 (R1–R7).

---

## 23. Nomenclature

| Symbol | Meaning | Unit |
|---|---|---|
| a_v | specific interfacial area, 3ε_s/r_p | m⁻¹ |
| c_l | electrolyte salt concentration | mol m⁻³ |
| c_s, c_s,surf, c̄_s | particle concentration, at the surface, particle average | mol m⁻³ |
| c_s,max | maximum particle concentration | mol m⁻³ |
| c_p | specific heat capacity | J kg⁻¹ K⁻¹ |
| D, D_eff | electrolyte salt diffusivity, effective | m² s⁻¹ |
| D_s | solid diffusivity | m² s⁻¹ |
| E_cell | cell voltage (positive terminal, negative grounded) | V |
| E_eq | equilibrium potential vs Li/Li⁺ | V |
| F | Faraday constant | C mol⁻¹ |
| f± | mean molar activity coefficient of the salt | 1 |
| h | heat-transfer coefficient; also centre-to-centre distance | W m⁻² K⁻¹; m |
| I_cell, I_1C | cell current (positive on charge); 1C current | A |
| i_l, i_s | ionic and electronic current densities | A m⁻² |
| i_loc | local reaction current density, positive anodic | A m⁻² |
| i_0, i_0,ref | exchange current density, at the reference state | A m⁻² |
| k | thermal conductivity | W m⁻¹ K⁻¹ |
| N_l | salt (Li⁺) flux | mol m⁻² s⁻¹ |
| q | volumetric heat source | W m⁻³ |
| R | gas constant | J mol⁻¹ K⁻¹ |
| r, r_p | radial coordinate, particle radius | m |
| T | temperature | K |
| t₊⁰ | cation transference number relative to the solvent | 1 |
| U_H | enthalpy potential E_eq − T ∂E_eq/∂T | V |
| x, y | stoichiometry in the negative, positive | 1 |
| α_a, α_c | anodic, cathodic transfer coefficients | 1 |
| ε_l, ε_s | electrolyte, active-solid volume fractions | 1 |
| η | overpotential φ_s − φ_l − E_eq | V |
| κ, κ_eff, κ_D,eff | conductivity, effective, diffusional conductivity | S m⁻¹ |
| ν_T | thermodynamic factor 1 + d ln f±/d ln c_l | 1 |
| ρ | density | kg m⁻³ |
| σ, σ_eff | electronic conductivity, effective | S m⁻¹ |
| φ_l, φ_s | electrolyte potential (vs a Li reference), solid potential | V |

---

## 24. An exact reimplementation of the model: what "exact" means

The goal set by the user is an **exact reimplementation of the model in Julia**: the same equations, parameters, geometry,
material functions, boundary and initial conditions, couplings, protocol and study settings as the reference, built
independently from the primary literature and checked against the reference's results. Nobody builds anything in
COMSOL in this project (§29.5). This
section defines the claim precisely; section 25 is the checklist that enforces it; section 26 chooses
the discretisation; section 27 says how the reimplementation is verified without COMSOL.

### 24.1 Two kinds of identity

1. **Model identity (required, complete).** Every physics feature, setting, default, material function, table, boundary
   condition, coupling, initial condition and study step of the reference is reproduced, and each is traced to the
   XML node that sets it, to the model report's compiled variables and weak expressions for that node (section 28),
   or, where both leave a value implicit, to the page of the COMSOL 6.4 Battery Design Module documentation that
   defines the default. Nothing is simplified without an entry in the deviation register
   (§25.3) that the user has approved. This is checkable, line by line, and it is the core requirement.
2. **Discretisation identity (not possible exactly; approached by choice).** The reference is a finite-element
   solution: linear Lagrange elements for φ_l, c_l, φ_s and T, linear elements in the particle dimension (10 per
   particle, cube-root spacing), on its own mesh, integrated with variable-step BDF (order ≤ 2, rtol 10⁻³) and a
   segregated nonlinear solver (§7 of `docs/comsol_model_summary.md`). Our solution is a different discrete
   approximation of the same continuum. Two discrete solutions of one continuum model agree to within the sum of their
   discretisation errors, never bit for bit. Section 26 decides how close we make them.

So the claim we make is: *the same model, solved independently, agreeing with the reference to within stated
tolerances that are justified by both solutions' numerical errors.* It is never a claim that our code copies
COMSOL's software: COMSOL is the verification reference.
We read the user's own model file, the report COMSOL printed for it, and COMSOL's public documentation to know which
physics was solved; we implement that physics from the primary papers and from the expressions the model itself
defines.

### 24.2 Documentation consulted (COMSOL 6.4)

**First: the model report** (`docs/comsol_report/`, exported by the user from this model in COMSOL 6.4 Build 429).
It prints, per node, the equations (69 images, transcribed in `docs/comsol_report/equations.md`), the compiled
variables (1656), the weak expressions (23), the constraints (3), the shape functions and every setting. Where the
report and the public documentation differ, the report is what this model solves (example: the thermoneutral voltage,
A22). Read it in each node's study-step context (section 28.1).

Then the public documentation, downloaded from doc.comsol.com into `literature/comsol_docs/` (git-ignored; copyright COMSOL AB; re-download with
the URLs below):

| Document | URL | Pages used | What it settles |
|---|---|---|---|
| Battery Design Module User's Guide, v6.4 (908 pp.) | https://doc.comsol.com/6.4/doc/com.comsol.help.battery/BatteryDesignModuleUsersGuide.pdf | 126–134 (Electrolyte, Separator, Porous Electrode, Particle Intercalation, Porous Electrode Reaction nodes); 143–155 (Theory for the Lithium-Ion Battery Interface); 236 (Charge–Discharge Cycling); 251–252 (the Bruggeman correction option); 307–313 (Theory for Electrochemical Heat Sources) | the governing equations of the interface (§24.3), the meaning of `Nord`, the particle-resolved heat-of-mixing option, the rate-constant unit, the default kinetic extrapolation, the Bruggeman exponent |
| Application note "1D Isothermal Lithium-Ion Battery" (`li_battery_1d`), v6.4 | https://doc.comsol.com/6.4/doc/com.comsol.help.models.battery.li_battery_1d/models.battery.li_battery_1d.pdf | all | the example this file descends from: Bruggeman exponent 3.3 on κ and D in the electrodes, electrolyte "2 M LiPF6 … p(VDF-HFP)", initial c_l = `cl_0` in the example's instructions, `Nord` = 2 for its positive particles, reference: Doyle et al. 1996 |
| Application note "Thermal Modeling of a Cylindrical Lithium-Ion Battery in 3D" (`li_battery_thermal_3d`), v6.4 | https://doc.comsol.com/6.4/doc/com.comsol.help.models.battery.li_battery_thermal_3d/models.battery.li_battery_thermal_3d.pdf | 1–3 | not the source of the layer thermal properties (they remain unsourced, S10) |

### 24.3 What the documentation fixes that the XML leaves implicit

| Item | Documentation (BDM User's Guide 6.4 unless stated) | Consequence here |
|---|---|---|
| Electrolyte current | i_l = −σ_l∇φ_l + (2σ_l RT/F)(1 + ∂ln f/∂ln c_l)(1 − t₊)∇ln c_l; ∇·i_l = i_tot + Q_l (p. 143, 154) | identical to §4.1 (σ_l is the effective conductivity in porous domains) |
| Salt balance | ε_l ∂c_l/∂t + ∇·(−ε_l D_l∇c_l) = R_l − (i_tot + Q_l)t₊/F, with R_l = −Σ A_v ν_Li⁺ i_loc/(nF) and ν_Li⁺ = −1, n = 1 (pp. 143, 146); the file selects the **conservative form** (`ElectrolyteSaltMaterialBalanceForm = cons`, pp. 153–154) and solves for c_l (`logcl = 0`) | identical to §4.1 for constant ε_l and t₊ (the D_l in the documented form is the corrected diffusivity; the file supplies f_Dl = ε_l^3.3) |
| Solid current | i_s = −σ_s∇φ_s; ∇·i_s = −i_tot (pp. 143–144) | §4.3 |
| Particles | ∂c_s/∂t + ∇·N_s = 0, N_s = −D_s∇c_s (Fick), N_s = 0 at r = 0, N_s = −R_LiΘ at r_p, solved "locally … in a 1D pseudo dimension, with the solid phase concentrations at the nodal points for the element discretization of the particle as the independent variables" (pp. 144–146) | §4.5; the surface flux equals i_loc/F with the scaling factor A_v/((N_shape ε_s)/r_p) = 1 for particle-based area |
| Particle element order and distribution | "Particle Discretization: … the Distribution of the mesh and the Element order of the extra particle dimension … Cubic root sequence … denser mesh toward the particle surface" (p. 132) | `Nord` = 1: linear elements; 10 elements; cube-root vertex placement (equal-volume shells) |
| Particle-resolved heat of mixing | Q_mix = −N_s·∇(H_s − H_Θ), defined only when "Define particle-resolved heat of mixing and power losses" is ticked (pp. 132, 312–313) | the file has `HeatMix = 0`: no particle-resolved mixing heat. The porous-electrode flag `UseApproximateHeatOfMixing = 1` is not documented; **the report shows it**: Q_mix,tot = i_v [E_th(c_s,surf) − E_th(c_s,avg)] in each electrode (A6 closed, §28.5) |
| Heat sources | Q_JH = −(i_s·∇φ_s + i_l·∇φ_l) (eq. 4-38, p. 310); reaction heat q = (η + T ∂E_eq/∂T) i_loc per unit area, Q_EC = Σ a_v q (eqs. 4-45, p. 311–312) | identical to §4.7 |
| Lithium insertion kinetics | "Reference exchange current density i0,ref(T) (SI unit: A/m²) or the Rate constant k (SI unit: m/s)" (p. 134); the full expression is not printed in the guide | supports the form of §4.4; **the report's compiled variables give it exactly** (A7 closed, §28.3) |
| Kinetic extrapolation | "Extrapolate insertion kinetics using first order kinetics for high and low socs … enabled by default … Extrapolation soc window width" (p. 134) | the regularisation is first-order kinetics within 10⁻³ of the stoichiometry limits; **the report prints the expressions**, with c_l guards at 1 mol m⁻³ (A13 closed, §28.3; prove it inactive) |
| Bruggeman correction | "The default correction is Bruggeman, which multiplies the diffusivity and mobility values by the porosity to the power of 1.5" (pp. 251–252, stated for the same correction option in another interface) | separator and core: ε_l^1.5 (A4 resolved by documentation; keep the Stage-1 sensitivity) |
| Charge–discharge cycling | each cycle starts with a constant-current period ending at the voltage limit, optional constant-voltage period ending at the cutoff current, optional rest; cycle counter for a stop condition (p. 236); event switching is internal (implicit events for voltage-dependent switching, Load Cycle note p. 238) | §7; implicit events are detected at step ends, which explains the reference's late switches (A20) |
| Shape functions | `order_* = 1` in the `ShapeProperty` nodes of `liion2` and `ht` (XML); the report's shape-function tables: "Lagrange (Linear)" for φ_l, c_l, φ_s, T and both particle fields | linear Lagrange for all fields (the log's "Quadratic Lagrange" is the geometry mapping) |
| Current Distribution Initialization | "a first step to solve for the potentials only … you may have to change the 'Current distribution type' setting to Secondary" (p. 64); primary-condition handling (p. 220) | the reference's CDI is the default **primary** distribution: the report's CDI-context variables set i_v = 0 and constrain φ_s − φ_l = E_eq (§7.5, §28.6) |

### 24.4 The reference's mesh can be read

The finite-element mesh stored in the model archive (`mesh1.mphbin`) was decoded by `scripts/decode_mesh_geometry.py`:
607,456 vertices and every element with its nodes and domain number; the element counts match the mesh build output
recorded in the XML exactly (hexahedra 506,880, tetrahedra 67,984, prisms 37,952, pyramids 3,552), and the report
confirms the decoding twice: its mesh statistics (same counts, mesh volume 4.841×10⁻⁴ m³ against our decoded
4.8406×10⁻⁴ m³) and the degrees of freedom of the initialisation step (φ_l and φ_s counted on the decoded nodes of
their domain selections, plus two globals, give 883,557, the solver log's number exactly; `scripts/report_dof_count.py`).
This gives the
reference's resolution (12 elements through each electrode coating, 2 through each separator, 1 through each foil, 15
graded elements along a 75 mm straight piece, 6 up the roll) and, if the user wants it, a node-for-node copy of the
reference mesh for a finite-element mirror (§26). COMSOL documents its .mphtxt/.mphbin mesh format in its programming
reference; check the reader against that description before relying on the mesh as an input, and record the user's
decision on using it.

### 24.5 Version risk

- The model was saved by **COMSOL 6.4.0.343** (file version 2092).
  COMSOL files are not forward compatible: **a 6.4 file does not open in
  earlier versions**.
- The model report of 12 October 2026 was exported with COMSOL 6.4 Build 429, but the model
  was not re-solved in this project, and the
  file stores no solution fields (the report's field plots are blank). No export will exist.
- Consequence for the plan: verification uses what the file and the report contain (the decoded and printed voltage
  table and temperature extremes, the stored plot ranges, the solver log, the compiled equations), the slide figures
  digitised in Stage 0, and our own internal checks (§27, §29.5). `docs/comsol_exports_needed.md` is kept as a record.
- Do not modify the .mph, and do not describe our code as copying COMSOL (§24.1).

### 24.6 Agreement targets after mesh convergence (and why these numbers)

Two levels, depending on the discretisation route of §26:

| Quantity | Level 1: FV converged to the continuum | Level 2: FE mirror on the reference's mesh and settings | Basis |
|---|---|---|---|
| E_cell over each CC segment (replay mode) | RMS ≤ 5 mV, max ≤ 10 mV | RMS ≤ 1 mV | the reference integrated with rtol 10⁻³: relative state errors of order 10⁻³, i.e. ~4 mV on 3.7 V; its along-sheet and z resolution adds error that our converged model does not share (Level 1); a mirror shares it (Level 2) |
| limit-crossing times (T4, T6) | ±0.5 % of the segment | ±0.1 % | voltage error / end-of-segment slope (0.67 mV s⁻¹ at the 2.8 V end, derived from the table) |
| T_min, T_max at 6120 s (T11, T12) | ±0.3 K | ±0.05 K | ~3 % of the ~10 K rise for Level 1 (coarse z and along-sheet mesh in the reference); solver tolerance for Level 2 |
| foil potential spans (T9, T10) | ±0.2 mV (Al), ±0.1 mV (Cu), i.e. ~5 % | ±1 % | one 32.7 mm reference element spans the positive-tab location in the domains checked (§9.1): the reference's foil field is coarse there |
| local SOC ranges (T13) | ±0.005 | ±0.001 | extremes sit at sheet ends and unpaired layers, where resolution matters most |
| local current and overpotential extremes (T14, T15) | ±3 % and ±2 mV | ±0.5 % and ±0.5 mV | the reference resolves the electrode thickness with 12 linear elements; extremes at the separator face are resolution sensitive |

These are proposals. **Replace them with measurements in Stage 1**: run our 1D model at the reference's resolution
(12/2/12 linear elements, 10 linear particle elements, BDF2 at rtol 10⁻³: the 1D FE mirror of §26.3) and at full
convergence; the difference is the reference's own error in the through-thickness direction, and it sets the honest
Level-1 tolerance. The along-sheet and z contributions are measured the same way in Stage 4.

**Measured in Stage 1 (13 October 2026; `docs/stage1/fe_mirror_vs_converged.csv`).** The 1D FE mirror at the
reference's counts, particle mesh and tolerance against the converged solution (FE 48/8/48, N_r 40, rtol 10⁻⁵, which
agrees with the converged FV to 0.06 mV RMS): CC discharge 0.37 mV RMS, 1.8 mV max; rest 1 0.66 / 2.0 mV; CC charge
0.48 / 2.0 mV; rest 2 0.12 / 0.20 mV. The maxima sit in the first second after a current step (the particle surface
layer, which 10 elements resolve poorly). **Revised Level 1, through-thickness, particle and time part:** E_cell RMS
≤ 0.7 mV per segment and max ≤ 2.5 mV; the 3D tolerances of the table become this part plus the along-sheet and z part
that Stage 4 measures. The remaining 1D-vs-3D difference of Stage 1 (about +5 mV in discharge, −10 mV in charge) is
physics the 1D cell lacks (temperature, foils, unpaired layers), not discretisation.

---

## 25. Model identity checklist

Every item of the reference, where it is set, how our code reproduces it, and its status. "Identical" means the same
continuum model; discretisation and solver differences are handled in §26 and registered in §25.3. Update the
status column as stages land; the Stage-5 gate requires every row to read "identical" or an approved deviation.

### 25.1 Physics, materials, conditions

| # | Item (COMSOL node) | Setting in the reference | Source | Julia stage / function | Status |
|---|---|---|---|---|---|
| M1 | Lithium-Ion Battery `liion2` on 1650 domains | fields φ_l, c_l, φ_s, c_s(r); binary 1:1 liquid electrolyte (`ElectrolyteType`) | XML /liion2 | 1–5 `layout.jl`, `residual_*.jl` | identical (FV unknown ln c_l: same continuum, D6); **Stage 1:** 1D CVFE (`src/p2d_fv.jl`) and FE mirror (`src/p2d_fe.jl`) agree to 0.06 mV RMS when converged |
| M2 | Electrolyte 1 (default) | κ, D, t₊, fcl from mat4 | XML /liion2/ice1 | none: overridden on every domain | **resolved** by the report: its shape functions have "No domains" (no bulk-electrolyte domain) |
| M3 | Porous Electrode, Negative `pce1` on `neg` (400 domains) | ε_l 0.503; ε_s 0.471; f_l = f_Dl = ε_l^3.3; σ_s = 100 S m⁻¹, no correction; no film | XML /liion2/pce1 | 1 `electrolyte.jl`, `params.jl` | identical; Stage 1: implemented (1D), tested |
| M4 | Particle Intercalation (neg) | spheres, r 12.5 µm, D_s 3.9e-14, c_s,init 14870, c_s,max 26390; Fick; 10 linear elements, cube root; fast assembly off; particle heat of mixing off; no stress | XML /liion2/pce1/pin1; UG pp. 130–133 | 1 `particle.jl` | identical model; discretisation D5; Stage 1: implemented (FV shells and the FE mirror's 10 linear elements); D5 measured (A12) |
| M5 | Porous Electrode Reaction (neg) | E_eq = Eeq_neg(c_s,surf/26390); lithium insertion from k_neg, c_l,ref = 2000; α_a = α_c = 0.5; particle-based a_v; first-order kinetics outside 10⁻³ < x < 0.999 with E_eq frozen at the edge; c_l guards at 1 mol m⁻³; heat of reaction from dE/dT = 0; approximate mixing heat on; no limiting current | XML /liion2/pce1/per1; report §2.4.11.15 (variables); UG p. 134 | 1 `kinetics.jl` | identical (A7, A13 closed by the report, §28.3); Stage 1: implemented exactly (`iloc` in `src/cell1d.jl`), i_0 = i_0,ref at the reference state to 10⁻⁹ (test); window and c_l guards never active over the cycle (x_s 0.050–0.645, y_s 0.171–0.966, c_l 158–1920 mol m⁻³) |
| M6 | Porous Electrode, Positive `pce2` on `pos` (400 domains) | ε_l 0.63; ε_s 0.297; ε_l^3.3 corrections; σ_s from mat7 (3.8), no correction | XML /liion2/pce2 | 1 | identical; Stage 1: implemented (1D), tested |
| M7 | Particle Intercalation (pos) | r 8 µm, D_s 1e-13 (user-defined; mat7 D(T) unused), c_s,init 3900, c_s,max from mat7 (22860); 10 linear elements, cube root | XML /liion2/pce2/pin1 | 1 | identical model; D5; Stage 1: implemented, D5 measured |
| M8 | Porous Electrode Reaction (pos) | E_eq and dE/dT from mat7 tables; k_pos; c_l,ref 2000; α 0.5/0.5; same options as M5 | XML /liion2/pce2/per1; report §2.4.12.16 | 1 `kinetics.jl`, `tables.jl` | as M5; A5 (interpolant), A22, A23 (mixing heat) open; Stage 1: implemented; A5 mostly resolved (§4.6) |
| M9 | Separator `sep1` on `sep` (402 domains incl. cores 228, 229) | ε_l 0.4; Bruggeman ε^1.5 | XML /liion2/sep1; UG pp. 251–252 | 1, 3 | identical (A3 core as separator; A4 resolved); Stage 1: implemented (1D, without the cores) |
| M10 | Current conductors `ece1`, `ece2` on foils, tabs, plates, poles | σ = Cu 5.998e7, Al 3.774e7 S m⁻¹ (constant; linearised resistivity unused) | XML /liion2/ece1–2, mat5–6 | 3–5 | identical (A8 to confirm) |
| M11 | Initial Values `init1` | c_l = 1000 mol m⁻³; φ_l = φ_s = 0 (replaced by the initialisation) | XML /liion2/init1 | 1 §7.5 | identical (A1 noted: the parent example used 2 M); Stage 1: implemented; R1 switch `INIT_CL` reported (`docs/stage1/register_effects.csv`) |
| M12 | No Flux, Insulation, Continuity (defaults) | zero salt flux and current on exterior boundaries; continuity of φ_l, φ_s, c_l across pair `ap1`, imposed weakly (Nitsche-type terms with penalty) | XML; report §2.4.5–2.4.8 | 1–5 §6.3, §6.4 | identical in the continuum; strong continuity in our discretisation (D7) |
| M13 | Electric Ground `egnd1` on boundary 6786 | φ_s = 0; no contact resistance | XML | 1–5 §6.2 | identical (boundary identified in Stage 0) |
| M14 | Charge–Discharge Cycling `cdc1` on boundary 6527 | discharge first; I = ∓Qcell/3600; 2.8/4.2 V; CV charge to Qcell/3600/20; CV discharge off; rests 500 s; stop at cycle_counter > 0 | XML /liion2/cdc1; UG p. 236 | 1–5 `protocol.jl` | identical in replay mode; A19 (505 s rests) and A20 (event lag) open in events mode; Stage 1: both modes implemented (`src/timeint.jl`); replay reproduces the reference's switches; switch times read at full precision from the probe table |
| M15 | Disabled features | SOC and Initial Charge Distribution; Non-Faradaic Reactions; heat-transfer opacity, radiation, isothermal and nonequilibrium features | XML (DISABLED flags) | — | not implemented (correct) |
| M16 | Heat Transfer in Solids `ht`, Solid 1 | k, ρ, c_p from the domain materials (Al, Cu, steel, rubber, air with k(T), c_p(T), ρ(p, T)) | XML /ht/solid1, mat5–mat10 | 2, 4, 5 `thermal.jl` | identical; Stage 2: lumped (C_th = 968 J/K from every domain, `data/thermal_lumped.csv`) |
| M17 | Solid nodes for separator, negative, positive | isotropic k 0.35/1/1.58; ρ 1000/1350/2328; c_p 1980/1437/1296 | XML /ht/solid2–4 | 2, 4, 5 | identical (unsourced, S10) |
| M18 | Initial temperature | 293.15 K | XML /ht/init1 | 2, 4, 5 | identical |
| M19 | Heat Flux `hf1` | convective, h = 5 W m⁻² K⁻¹, T_ext 293.15 K, on the outer faces of 10 can/lid/insulator domains (Explicit 12) | XML /ht/hf1 | 2 (lumped), 4, 5 | identical (face set identified in Stage 0 from the decoded mesh); **Stage 0–2:** the 41 boundaries not in contact, A = 518.24 cm² from the decoded boundary elements (boundaries 7 and 6472 coincide: in contact, no flux), `data/convective_boundaries.csv` |
| M20 | Thermal insulation, continuity | elsewhere; "Nitsche constraints" on pair `ap1`; on boundaries 7 and 6472 the convective flux is switched off where in contact | XML; report §2.5.5, §2.5.6, §2.5.10 | 4, 5 | identical in the continuum (D7) |
| M21 | Electrochemical Heating `ech1` | Q_h = `liion2.Qh` into ht (electrodes: ohmic electrolyte + ohmic solid + irreversible + reversible + approximate mixing; separator and core: ohmic electrolyte; conductors: ohmic solid); T into liion2 | XML /ech1; report §2.6, §28.5; UG pp. 307–313 | 2, 4, 5 | identical (A6 closed; A22, A23 open); **Stage 2:** implemented in the lumped cell (`heat_components`, `src/p2d_fv.jl`), energy closure 10⁻¹¹; A27: the approximate mixing heat off by default (user's decision, confirm in Stage 4) |
| M22 | Temperature in the electrochemistry | model input T = the solved field (global T = 298 K shadowed) | XML /cminpt | 2–5 | identical (A2); Stage 1: T = T₀ = 293.15 K fixed (isothermal stage) |
| M23 | Electrolyte material mat4 | κ(c/1000 mol m⁻³) table; D 7.5e-11; t₊ 0.363; fcl 0 | XML /mat4 | 1 `tables.jl` | identical (A5 for κ interpolation); Stage 1: implemented, κ linear with constant extrapolation (documented defaults) |
| M24 | LMO material mat7 | E_eq(soc) + dE/dT(soc)(T − 298 K); piecewise cubic, linear extrapolation; σ 3.8 | XML /mat7 | 1 | identical except A5; Stage 1: implemented with the documented rules (§4.6) |
| M25 | Eeq_neg (global interpolation) | 14 points, cubic spline, "nearest function" extrapolation | XML /int1 | 1 | identical except A5; Stage 1: implemented; not-a-knot default, natural as switch |
| M26 | Qcell variable | ∫_intop3 21190 × 0.89 × F × ε_s,pos dV (374 positive domains) | XML /var2, /intop3 | 0 (computed once: 17.21 A) | identical (A9); **identical:** the reference integrates on straight-sided (linear-geometry) elements: 17.2056 A, reproduced exactly by `one_c_current` (A25 resolved); 1D uses the density 19.5155 A m⁻² |
| M27 | Probe | average φ_s on boundary 6527 = E_cell | XML /bnd1 | 1–5 output | identical; Stage 1: E_cell = φ_s at the positive foil |
| M28 | Geometry sequence | work plane, layered half-annuli (65, 57 layers), strips, offsets, tabs, mirror, extrusions (H_jr, H_tab) | XML /geom2 | 0 `geometry.jl` | identical (to be confirmed by the Stage-0 volume check); **Stage 0: identical** (`src/geometry.jl`): with the decoded mesh's straight-sided arcs (8 and 6 per half-annulus) every material's cross-section area equals the decoded one to 10⁻¹¹; no separator on the outer surface (A26) |
| M29 | CAD imports (can, collectors) | Parasolid solids inside .mphbin (not parsed) | XML /geom2/imp1–2 | 0 decoded bounding boxes and volumes | deviation D1 until the exact shapes are available |
| M30 | Assembly, partition, collapse faces | identity pairs; faces < 0.175 mm perimeter collapsed | XML /geom2/fin, clf1 | — | no physical effect expected; confirm in Stage 0 |

### 25.2 Study and solver settings

| # | Item | Reference | Ours | Status |
|---|---|---|---|---|
| S1 | Current Distribution Initialization | **primary** current distribution (φ_s − φ_l = E_eq in the electrodes, i_v = 0), unknowns φ_l, φ_s, I_cell, φ_s0; c_l, c_s, T frozen; stationary, rel. tol. 10⁻⁴, fully coupled, PARDISO; converged in one iteration; then BDF's consistent initialisation (Backward Euler, artificial step) with the full kinetics | the same two solves (§7.5): the linear primary problem, then the algebraic system with the kinetics at fixed concentrations, rtol 10⁻⁸ | identical problems, tighter tolerance (A24: which one the stored t = 0 shows) |
| S2 | Time Dependent | range(0, 60, 8000) s; BDF order ≤ 2; initial step 1 s; rtol 10⁻³; algebraic variables excluded from the error estimate; events stored before/after | BDF2, initial step 1 s, rtol 10⁻⁴ (study 10⁻³–10⁻⁵), algebraic excluded, steps land on the 60 s grid | identical scheme family; D4 for event location |
| S3 | Stop condition | cycle_counter > 0 | end of the second rest | identical |
| S4 | Nonlinear solver | segregated, 5 groups, Anderson acceleration, ≤ 10 iterations | monolithic affine-covariant Newton (§11) | D3: different path, same converged solution |
| S5 | Linear solver | PARDISO | UMFPACK / Pardiso | no effect on the solution |
| S6 | Discretisation | linear Lagrange FE on the reference mesh; linear particle FE | FV (§26) or FE mirror | D2, D5 |

### 25.3 Deviation register (each needs the user's approval before it stands; D1–D7 approved 2026-10-12)

Since decision 3 the reimplementation runs on the decoded mesh, so D1 applies only to our own generated meshes (sub-stage 3M).
D2 now reads: vertex-centred finite volumes (CVFE: lumped storage and reaction, strong interface continuity) instead of
Galerkin linear finite elements (§29.2). The reference's own differences from its primary sources are not deviations of
the reimplementation; they are listed in register §29.6 (R1–R7) and kept. **R1 in particular:** the reimplementation starts from the
model's c_l = 1000 mol m⁻³; the parent example (and Doyle 1996 cell 1, whose i₀ the model uses) starts from
2000 mol m⁻³; the switch `INIT_CL=2000` reports the effect in Stage 1 (decision 7). Implementation choices made during
a stage that the reference does not fix (interpolant end conditions, for example) are listed in §22 (A-items) with
their measured effect.


| ID | Deviation | Why | Effect bound | Approved |
|---|---|---|---|---|
| D1 | Can, lid, plates, poles and insulators built from decoded bounding boxes with matched volumes (octagonal poles as squares of equal area) instead of the CAD | the CAD is Parasolid data the project cannot read | thermal only, far from the jelly roll; bound by a sensitivity on the plate and pole shapes in Stage 4 | **approved 2026-10-12** |
| D2 | Finite volumes instead of linear finite elements (if the FV route is chosen) | proven solver stack; convergence to the continuum (§26) | measured by the 1D FE mirror in Stage 1 and the Stage-4/5 mesh studies | **approved 2026-10-12** |
| D3 | Monolithic Newton instead of the segregated scheme | robustness (N-items of §10) | none on the converged solution; tolerance tighter than the reference's | **approved 2026-10-12** |
| D4 | Exact event location in `PROTOCOL=events` | physical protocol | replay mode reproduces the reference's switches exactly | **approved 2026-10-12** |
| D5 | Particle FV shells instead of linear particle elements (FV route) | consistency with the FV stack | measured by the 1D particle study (10/20/40 shells and the FE mirror) | **approved 2026-10-12** |
| D6 | ln c_l as the unknown instead of c_l | positivity and conditioning (same continuum; COMSOL offers the same option) | none on the converged solution | **approved 2026-10-12** |
| D7 | Strong continuity across the assembly interfaces (foil–tab, roll and can–collector parts) instead of the reference's Nitsche-type weak continuity on pair `ap1` | a conforming FV interface has no penalty parameter to choose | none in the continuum; at most the reference's penalty-consistency error, which vanishes with mesh refinement | **approved 2026-10-12** |

No other deviation is allowed. A simplification found necessary during a stage is added here, with its bound, and
the stage stops until the user approves it.

---

## 26. Discretisation: finite volumes or finite elements

### 26.1 The options

| | A. Finite volumes, converged (our CO₂R/plasma stack) | B. Finite elements mirroring the reference (Julia: Ferrite.jl or Gridap.jl) |
|---|---|---|
| What it reproduces | the continuum model; agreement with the reference limited by the reference's discretisation error | the continuum model **and** the reference's discretisation (linear Lagrange, its element counts, its particle mesh, its BDF settings); with the decoded mesh, node for node |
| Solver stack | proven: element-by-element AD, affine-covariant Newton, Pardiso with matching off, FGMRES, caches (§9–§13) | the same Newton/Pardiso/BDF2/cache stack (assembly-agnostic), with FE assembly (local element residuals differentiated by ForwardDiff fit the element-AD pattern) |
| New code | sheet-following structured mesh, face list | mixed-element FE assembly (hexahedra, tetrahedra, prisms, pyramids: check the package's support for all four), the particle extra dimension as a tensor product (one 10-element particle chain per spatial node of the electrode domains), import of the decoded mesh, consistent initialisation with an FE mass matrix |
| Conservation | exact per control volume (lithium, charge, energy closures to round-off) | global only; local balances hold weakly; the energy closure of §4.7 holds only approximately |
| Cost in 3D | our mesh, chosen by studies; half cell | the reference's ≈ 6.63×10⁶ unknowns (1.94×10⁶ field + 4.69×10⁶ particle; it took 11.7 h and 55 GB on 24 cores); full cell unless the reference mesh is symmetric |
| Agreement target | Level 1 (§24.6) | Level 2 |
| Risk | a residual gap to the reference that is the reference's own error, explained but not removed | effort; FE details COMSOL does not document (quadrature order, the legacy hexahedron type `hexlegacy63`, stabilisation) remain differences |

The reference's mesh cannot be regenerated from its settings: COMSOL's mesher is not reproducible outside COMSOL, so a
mesh built from the XML size settings would differ element by element. It **can** be read from the decoded binary
(§24.4), which is the only way to a node-for-node mirror.

### 26.2 Recommendation (superseded by the decision of §29.2)

The user asked for the fastest and most scalable route (12 October 2026). §29.2 decides it: vertex-centred FV (CVFE)
on the decoded mesh and on our own meshes, the 1D FE mirror kept, the 3D FE mirror not planned. The text below is the
earlier recommendation, kept for its reasoning.

1. **FV is the production discretisation for every stage** (route A). It reuses the proven stack, conserves exactly,
   converges to the continuum, and makes the cheaper Stage-4 model possible. Its answer is the model's answer.
2. **Build the 1D FE mirror in Stage 1** (route B in 1D; a few hundred lines on top of the same kernel): linear
   Lagrange with the reference's through-thickness counts (12 / 2 / 12 elements), 10 linear particle elements with
   cube-root spacing, BDF order ≤ 2 at rtol 10⁻³. Comparing it with the converged FV result measures the reference's
   through-thickness and time error. That number replaces the Level-1 proposals of §24.6.
3. **Decide on the 3D FE mirror at the Stage-4 gate.** If the Stage-4 comparison with the reference (T2, T9–T13) lies
   within Level 1, the FV reimplementation is complete. If it does not, and the gap is attributable to the reference's coarse
   along-sheet and z resolution, build the 3D FE mirror on the decoded mesh (Stage 5b, [workstation]) to show it; that needs
   the user's decision on using the decoded mesh (§24.4).

### 26.3 The 1D FE mirror, specified

```
elements      linear Lagrange; negative 12, separator 2, positive 12, uniform within each layer (reference counts)
fields        φ_l, c_l, φ_s (electrodes); particle c_s on 10 linear elements per spatial node, vertices r_i = r_p (i/10)^(1/3)
weak form     the reference's weak expressions term by term (§28.2–28.4): conservative salt form with the migration
              term substituted, (1 − t₊) i_v/F as a source; the particle weak form in X = r/r_p with X² weights;
              i_loc from the compiled kinetics (§28.3), evaluated at quadrature points (integration order 2)
initial state the primary CDI solve, then a consistent initialisation (§7.5)
time          BDF with variable order ≤ 2, initial step 1 s, rtol 10⁻³, algebraic variables excluded, events at step ends
              (replay mode for comparison)
output        E_cell at the reference's 179 stored times
compare with  the converged FV P2D; the difference is the reference-type discretisation error in 1D
```

---

## 27. Verifying the reimplementation without COMSOL

The plan uses only what exists (no COMSOL exports will exist, §29.5). The reimplementation is verified with what exists, in
order of strength:

1. **The report's numeric tables, R1 and R2** (§19.1; exact numbers, not digitised): the cell-voltage curve at 179
   stored times (nine significant digits decoded, five printed by the report, the two in agreement), and the
   temperature extremes with their coordinates at 6120 s (`data/comsol_reference/`). These are the primary gates:
   point-by-point comparison in replay mode (§7.4).
2. **The stored plot ranges** in the XML (exact numbers): foil potential spans, temperature ranges, SOC, overpotential,
   local current and heat-source extremes at stated times (`docs/comsol_model_summary.md` §8). Compare the minimum and
   maximum over the same domain selections at the same times.
3. **The slides**: statements with numbers (17 A, 3075/3580/6144 s, ~3.8 mV and ~1.6 mV foil losses, "< 1 °C" across the
   roll) and figures. Digitised figures carry about 1–2 % of full scale of error (axis calibration and line width);
   record the digitisation error with every digitised value and never use a figure where a decoded number exists.
4. **Internal consistency, which needs no reference at all:** exact lithium, charge and energy balances (§15.6); the
   OCV state as an exact solution; switch-off and limit regressions (§15.2); AD against finite differences; mesh and
   time-step convergence with Richardson estimates (§15.4); the analytic limits (C/100 → OCV; single-particle limit;
   long rest → uniform state); the 1D FE mirror against FV (§26.3).
5. **The compiled model itself** (report, section 28): every residual term of ours is checked against the variable
   or weak expression it reproduces, term by term, before it is trusted (the identity checklist, §25).
6. **The digitised slide figures F1–F13** (Stage 0; `data/digitized/` with an overlay per figure in `docs/digitized/`
   proving the digitisation, and an error estimate per value). Where verification is weaker for lack of exports is
   stated in §29.5.

---

## 28. The model report: COMSOL's own equations and what they settle

On 12 October 2026 the user exported the HTML model report of the reference from COMSOL 6.4 (Build 429)
(`docs/comsol_report/`; README there). It is the most direct statement of what the reference solves: for every
physics node it prints the equations as images, the variables COMSOL compiled (1656 rows), the weak expressions it
assembles (23), the constraints (3), the shape functions and all settings with their defaults filled in. The
extracts are greppable (`docs/comsol_report/extracted/`); the transcriptions of all 69 equation images, with the
implemented forms quoted verbatim, are `docs/comsol_report/equations.md`. This section is the summary that the rest of
the guide relies on.

### 28.1 Reading rule: each node is printed in one study step's context

Every node has a hidden "show equation assuming" setting (`StudyStep` in `dmodel.xml`). It is the Time Dependent step
for `ech1`, `liion2/pce1`, `pce1/per1` and `pce1/pin1`, and the Current Distribution Initialization (CDI) step for every
other node, including the positive electrode, the separator, the cycling node and all heat-transfer nodes. A node in
the CDI context shows the initialisation problem: no time derivatives, particles frozen (`c_s = c_s,init`), and, in the
positive electrode, i_v = 0 with the constraint φ_s − φ_l = E_eq. The time problem of the positive electrode and the
separator is the negative's form with their own parameters. Never read a missing ∂/∂t in a CDI-context node as a
property of the time problem.

### 28.2 Electrolyte (`liion2`: Separator 1, Porous Electrodes)

- Current: **i**_l = f_l κ [−∇φ_l + (2RT/F)(1 + fcl)(1 − t₊) ∇c_l / max(c_l, 0.1 mol m⁻³)] with fcl = 0, f_l = ε_l^3.3
  (electrodes, user-defined `epsl^brugg`) or ε_l^1.5 (separator and cores, "Bruggeman"); the same factor on D.
  Images `equ_liion2_5`, `pce1_5`, `pce1_7`, `sep1_4`, `sep1_5`; variables `ix`, `ilx`, `cl_denom`, `fl`, `fDl`.
- Salt: ∂(ε_l c_l)/∂t + ∇·(−D_eff ∇c_l) = (1 − t₊) i_v / F − **i**_l·∇t₊ / F, assembled with the migration term
  **substituted** by the charge balance (weak expression of `pce1`; `equ_liion2_pce1_1`). Constant t₊ makes the last
  term zero. §4.1 says which form each of our discretisations uses.
- Charge: ∇·**i**_l = i_v, ∇·**i**_s = −i_v (`pce1_2`, `pce1_3`); weak forms `Il·∇v + ivtot v` and `Is·∇v − ivtot v`.

### 28.3 Kinetics (Porous Electrode Reaction 1, both electrodes)

i_0,ref = F k (0.5 c_s,max)^(α_a+α_c); i_loc = i_0,ref (2(1 − x))^α_a (2x)^α_c (max(c_l, 1)/c_l,ref)^α_a
[e^{α_a f η} − w(c_l) e^{−α_c f η}] for 10⁻³ < x < 0.999, first-order forms with E_eq frozen at x = 10⁻³ or 0.999
outside; w(c_l) = min(c_l/1 mol m⁻³, 1). η = φ_s − φ_l − E_eq (no film), i_v = (3ε_s/r_p) i_loc. Verbatim in
`equations.md` §2.3; in words in §4.4. Closes A7 and A13.

### 28.4 Particles (Particle Intercalation 1, both electrodes)

Weak form in X = r/r_p (material frame, 10 linear elements on a cube-root sequence, integration order 2):
X² (−r_p² v ∂c_s/∂t − D_s ∂c_s/∂X ∂v/∂X) + X² R_LiΘ r_p v at X = 1, with R_LiΘ = −i_v r_p /(3 ε_s F) = −i_loc/F;
in strong form −D_s ∂c_s/∂r = i_loc/F at r_p (`equ_liion2_pce1_pin1_1`, `_2`). c_s,surf = c_s(X = 1); the particle
average is 3 ∫₀¹ c_s X² dX (`cs_average`). Identical to §4.5.

### 28.5 Heat (Electrochemical Heating 1 and the heat sources of `liion2`)

ρc_p ∂T/∂t = ∇·(k∇T) + Q_h (`equ_ech1_1`), with Q_h = `liion2.Qh` per domain:

| Domains | Q_h | Variables |
|---|---|---|
| porous electrodes | −**i**_l·∇φ_l − **i**_s·∇φ_s + i_v η + i_v T ∂E_eq/∂T + i_v [E_th(c_s,surf) − E_th(c_s,avg)] | `p_loss_l_ohmic`, `p_loss_s`, `Qirrevv_per1`, `Qrevv_per1`, `Qmix_tot_pce*` |
| separator and cores | −**i**_l·∇φ_l | `p_loss_l_ohmic` |
| foils, tabs, connectors | −**i**_s·∇φ_s | `p_loss_s` |
| can, lid, rubber, air | 0 | not in `liion2` |

**i**_l in the ohmic term is the total electrolyte current (with its diffusion part): `equ_ech1_3`, UG p. 310. The last
electrode term is the approximate heat of mixing (A6 closed); E_th is compiled as E_eq + T ∂E_eq/∂T (A22) and its
reach into the positive's material input is A23. The particle-resolved mixing heat (`equ_ech1_5`, `_6`) is off. The
boundary heat source Q_b,tot (`equ_ech1_7`, `_8`) is zero (no boundary electrode reactions). Heat Transfer in Solids
adds h (T_ext − T) on the exterior (h = 5 W m⁻² K⁻¹, 293.15 K; switched off on the two pair boundaries 7 and 6472
where in contact), insulation elsewhere, Nitsche continuity on `ap1`. Its streamline and crosswind stabilisation are on
by default and inactive (no velocity).

### 28.6 Initialisation (A21)

The CDI step solves a primary current distribution (§7.5): unknowns φ_l (446,964 nodes), φ_s (436,591 nodes), I_cell
and φ_s0, i.e. the log's 883,557 DOFs exactly (`scripts/report_dof_count.py`); c_l, c_s, T and the cycling states are
not solved ("Solve for this field = Off", report §3.3.1.2). The constraint `liion2.Ect − liion2.Eeq` (force
`test(phis2 − phil2)`) holds on all 400 positive domains in the printed CDI context; one Newton iteration converged it.
The time-dependent solver then makes the state consistent with the kinetics (Backward Euler with an artificial step).
Which of the two states the stored t = 0 point shows is A24.

### 28.7 Continuity across the assembly pair `ap1`

Form Assembly joins two objects (rolls with can; tabs with plates and poles) by identity pair `ap1`. `liion2`
Continuity 1 adds, where a variable lives on both sides, the weak terms `kTestgrad*jump + kgrad*test(u_src) −
jump_pen*test(jump)*jump` (integration order 4) for φ_l, φ_s and c_l; `ht` Continuity 1 uses "Nitsche constraints".
Continuum: continuity of value and normal flux. Ours: strong continuity (D7).

### 28.8 Terminals and cycling

Ground: `phisbnd − phis2 = 0` on boundary 6786, pointwise, elemental, "all physics (symmetric)". Terminal:
`phis2 − phis0 = 0` on boundary 6527, elemental. Global equations: `test(phis0)*Icell` and
`test(Icell)*(CC_CH (Ich − Icell) + CC_DCH (Icell − Idch))/1[A]`, I_ch = Q_cell/3600 s, I_dch = −Q_cell/3600 s,
φ_s0 initial value 1 V, discharge counter 1 at start. `equ_liion2_cdc1_1`: −∫_∂Ω **i**_s·**n** dS = I_cell. Solver
scales: φ 1, I_cell and φ_s0 17 (log), c_l 1000, c_s 10⁴ (manual).

### 28.9 Geometry and mesh, as printed

Geometry statistics after all operations: **1659 domains, 6812 boundaries, 8890 edges, 3786 vertices** (report §2.2;
the Form Assembly build message's 6818/8900/3790 precede the virtual operation Collapse Faces 1, which removes faces
703, 5311, 6489, 6532, 6794, 6814). The 2D work-plane sequence that builds both rolls, exactly as printed (parameters
from `data/parameters.csv`):

| Step | Operation (report §2.2.2.1) | Definition |
|---|---|---|
| wp1 | work plane | parallel to face 11 of the imported can (`imp1`), offset 0.0955 m along its normal, origin at the face centre |
| c1 | left half-annulus | radius Th_roll/2, sector 180°, rotation 90°, centre (Th_roll/2 − W_roll/2, y_postion); 65 layers: 8 × (L_sep, L_neg, L_neg_cc, L_neg, L_sep, L_pos, L_pos_cc, L_pos), then L_sep |
| r1, arr1 | lower straight unit, arrayed | W_roll/2 − Th_roll/2 by L_unit at (Th_roll/2 − W_roll/2, y_postion − Th_roll/2), layers L_sep, L_neg, L_neg_cc, L_neg, L_sep, L_pos, L_pos_cc (+ L_pos); N_units copies, step (0, L_unit) |
| r36 | closing separator | W_roll/2 − Th_roll/2 by L_sep, at y_postion − Th_roll/2 + N_units L_unit |
| mir2 | mirror arr1, r36 | about the line through (0, y_postion), normal (0, 1), keep input |
| r15 | short straight | W_straight_short by L_unit at (0, y_postion − Th_roll/2), same 7 layers |
| copy1, mir3, mov1 | right straight units | copy arr1(2–8) and r36 by (0.075, 0); mirror about (0, y_postion); move by (0, L_unit = 5.16×10⁻⁴ m): the one-unit offset that makes the sheet continuous |
| c3 | right half-annulus | radius (Th_roll − L_unit)/2, sector 180°, rotation −90°, centre (W_roll/2 − Th_roll/2, y_postion + L_unit/2); 57 layers in the same pattern |
| ls1 | partition line | x = W_straight_short, from y_postion − Th_roll/2 to + N_units L_unit + L_sep |
| uni1, del1 | union; delete domains 196, 498 | |
| r32, arr5 `tab_neg1` | negative tab footprints | 3 w_cc by L_neg_cc at (Th_roll/2 − W_roll/2 + 0.015, y_postion − Th_roll/2 + L_sep + L_neg); N_units copies, step (0, L_unit) |
| r33 | negative tab strip | 3 w_cc by N_units L_unit + L_sep at (Th_roll/2 − W_roll/2 + 0.015, y_postion − Th_roll/2) |
| r34, arr6 `tab_pos` | positive tab footprints | 3 w_cc by L_pos_cc at (0.04, y_postion − Th_roll/2 + N_units L_unit − L_sep − L_pos); 8 copies, step (0, −L_unit) |
| r35 | positive tab strip | 3 w_cc by N_units L_unit + L_sep at (0.04, y_postion − Th_roll/2) |
| uni2, del2 | union; delete domains 1–2, 131, 260–261, 326, 391, 512–513, 578, 643, 700, 813 | |
| mir1, uni3 | second roll | mirror about the line through (0, 0), normal (0, 1), keep; union |
| sel1–sel5 | 2D selections | pos_cc, pos, neg_cc, neg, sep (explicit domain lists) |

In 3D: extrude neg_cc, neg, pos_cc, pos and sep faces by H_jr (reverse direction; `ext4`–`ext8`), unite with the can,
extrude the tab footprints by H_tab (`ext2`), import the collectors (`imp2`), unite tabs and collectors (`uni4`),
partition the can's inner domain by the extended face 11 (`pard2`), form the assembly (`fin`), collapse the six small
faces (`clf1`).

Mesh (report §2.7): user-controlled; global size "Normal" (max 17.5 mm, min 3.15 mm, growth 1.5); edge distributions of
12 elements (each electrode coating), 2 (separator), 10 with element ratio 1000 (exponential), 12 with ratio 200, 15 with
ratio 3000 (the straight pieces; 32.7 mm to 0.011 mm, consistent with the decoded mesh); mapped and free-triangular face
meshes; Copy Face 1; two swept meshes ("Hexahedra (legacy version 6.3)"): 6 elements with ratio 5 up the roll (plus 2)
and 3; two free tetrahedral meshes ("Extremely fine": max 3.5 mm, min 35 µm) for the can and collector parts.
Statistics: 607,456 vertices; 506,880 hexahedra, 67,984 tetrahedra, 37,952 prisms, 3,552 pyramids; 321,556 quads,
34,226 triangles; 57,400 edge and 3,786 vertex elements; minimum element quality 0.005223, average 0.9042; mesh volume
4.841×10⁻⁴ m³. All counts and the volume agree with our decoding (`scripts/check_report_tables.py`).

### 28.10 The equation images, node by node

| Node (COMSOL tag) | Context | Images | Equations |
|---|---|---|---|
| Lithium-Ion Battery (`liion2`) | — | `equ_liion2_1` … `_7` | ∂c_l/∂t + ∇·**J**_l = R_l; ∇·**i**_l = Q_l; ∇·**i**_s = Q_s; **J**_l = −D_l∇c_l + **i**_l t₊/F; **i**_l = −σ_l∇φ_l + (2σ_l RT/F)(1 + ∂ln f/∂ln c_l)(1 − t₊)∇ln c_l; **i**_s = −σ_s∇φ_s; φ_l = phil2, φ_s = phis2, c_l = cl2 |
| Electrolyte 1 (`ice1`) | CDI | `equ_liion2_ice1_1` … `_4` | ∇·**J**_l = R_l; ∇·**i**_l = Q_l; flux and current as above (overridden on every domain) |
| No Flux 1 (`nf1`) | CDI | `equ_liion2_nf1` | −**n**·**J**_l = 0 |
| Insulation 1 (`ins1`) | CDI | `equ_liion2_ins1` | −**n**·**i**_l = 0, −**n**·**i**_s = 0 |
| Negative/Positive Current Collector (`ece1`, `ece2`) | CDI | `equ_liion2_ece1`, `_ece2` | ∇·**i**_s = Q_s, **i**_s = −σ_s∇φ_s |
| Porous Electrode, Negative (`pce1`) | time | `equ_liion2_pce1_1` … `_8` | ∂(ε_l c_l)/∂t + ∇·**J**_l = R_l, R_l = −Σ_m ν_Li+,m i_v,m/F − ν_Li+ i_v,dl/(nF) + R_l,src; ∇·**i**_l = i_v,total + Q_l; ∇·**i**_s = −i_v,total + Q_s; **J**_l = −D_l,eff∇c_l + **i**_l t₊/F; **i**_l with σ_l,eff; **i**_s = −σ_s,eff∇φ_s; D_l,eff = f_l D_l, σ_l,eff = f_l σ_l, σ_s,eff = σ_s; i_v,total = Σ_m i_v,m + i_v,dl |
| Particle Intercalation 1 (`pce1/pin1`) | time | `equ_liion2_pce1_pin1_1`, `_2` | ∂c_s/∂t = ∇·(D_s∇c_s); ∂c_s/∂r = 0 at r = 0; −D_s ∂c_s/∂r = Σ_m ν_LiΘ,m i_v,m r_p/(n_m F 3ε_s) at r = r_p |
| Porous Electrode Reaction 1 (`pce1/per1`) | time | `equ_liion2_pce1_per1_1`, `_2` | η = E_ct − E_eq, E_ct = φ_s − φ_l; i_v = a_v i_loc |
| Porous Electrode, Positive (`pce2`) | CDI | `equ_liion2_pce2_1` … `_8` | ∇·**J**_l = R_l, R_l = −Σ_m ν_Li+,m i_v,m/F + R_l,src; the rest as `pce1_2` … `_8` |
| Particle Intercalation 1 (`pce2/pin1`) | CDI | `equ_liion2_pce2_pin1` | c_s = c_s,init |
| Porous Electrode Reaction 1 (`pce2/per1`) | CDI | `equ_liion2_pce2_per1_1`, `_2` | η = E_ct − E_eq, E_ct = φ_s − φ_l; i_v = a_v i_loc (compiled: i_v = 0 and the constraint E_ct − E_eq = 0) |
| Electric Ground 1 (`egnd1`) | CDI | `equ_liion2_egnd1` | φ_s = 0 |
| Separator 1 (`sep1`) | CDI | `equ_liion2_sep1_1` … `_5` | ∇·**J**_l = R_l; ∇·**i**_l = Q_l; flux and current with D_l,eff, σ_l,eff; D_l,eff = ε_l^1.5 D_l, σ_l,eff = ε_l^1.5 σ_l |
| Charge–Discharge Cycling 1 (`cdc1`) | CDI | `equ_liion2_cdc1_1`, `_2` | −∫_∂Ω **i**_s·**n** dS = I_cell; I_cell = I_dch |
| Heat Transfer in Solids (`ht`) and Solid 1–4 | CDI | `equ_ht_1`, `_2`, `equ_ht_solid1_1` … `solid4_2` | ρC_p **u**·∇T + ∇·**q** = Q + Q_ted; **q** = −k∇T |
| Thermal Insulation 1 (`ht/ins1`) | CDI | `equ_ht_ins1` | −**n**·**q** = 0 |
| Continuity 1 (`ht/dcont1`) | CDI | `equ_ht_dcont1_1`, `_2` | −**n**_dst·**q**_dst = **n**_src·**q**_src; T_dst = T_src |
| Heat Flux 1 (`ht/hf1`) | CDI | `equ_ht_hf1_1`, `_2` | −**n**·**q** = q_0; q_0 = h(T_ext − T) |
| Electrochemical Heating 1 (`ech1`) | time | `equ_ech1_1` … `_8` | ρC_p ∂T/∂t + ρC_p **u**·∇T = ∇·(k∇T) + Q_h; Q_h = Q_JH + Σ_m a_v,m Q_m + Q_mix; Q_JH = −(**i**_s·∇φ_s + **i**_l·∇φ_l); Q_m = (φ_s − φ_l − E_eq,m + T ∂E_eq,m/∂T) i_loc,m; q_mix = −F D_s (∂E_eq,therm/∂c_s)(∇c_s)·(∇c_s), E_eq,therm = E_eq − (∂E_eq/∂T)T; Q_mix = 3ε_s ∫₀¹ q_mix X² dX (spherical particle; off here); −**n**·(−k∇T) = Q_b,tot; Q_b,tot = Σ_m Q_m |

Cross-check against the documentation: the electrolyte equations match UG p. 143; the reaction and Joule heat match
pp. 310–311 (eqs. 4-38, 4-45); the Bruggeman option matches pp. 251–252; the kinetic window is described (not printed)
on p. 134; the CDI step on p. 64; the thermoneutral voltage on p. 311 (with the opposite sign to the compiled variable:
A22).

### 28.11 What the report does not contain

- **No field results.** The 23 plot groups are blank (no stored solution); only Probe Plot Group 48 (from Probe
  Table 1) is drawn. Their definitions and the stored ranges (T9–T16) are mapped to stage gates in
  `docs/comsol_report/plot_groups.md`.
- **No values for "Surface Average 1"** (the same quantity as Probe Table 1).
- **No transient DOF count**: the stored time-dependent log starts mid-run. Our derived count is 6.63×10⁶
  (`data/comsol_dof_count.csv`); no export can confirm it (§29.5).
- **No sources** for the parameters beyond what the XML already names.

### 28.12 What changed in this guide because of the report

§1.1 (initialisation and DOF counts), §3.5 (reference unknowns), §4.1 (salt form, `cl_denom`), §4.4 (exact kinetics and
regularisation), §4.7 (mixing heat on; energy identity with q_mix), §6.2 (terminal implementation), §6.3 (assembly
pair), §7.5 (two-step initialisation), §13.5 and Stage 2 (switch defaults `MIXING_HEAT=approx`, `ETHERM_SIGN`,
`MIX_POS`), §19.1 (R1–R3 primary gates), §22 (A6, A7, A13, A21 resolved; A22–A24 new), §24 (report as first
documentation; version risk), §25 (M2, M5, M8, M12, M20, M21, S1; D7), §26.3, §27.

---

## 29. Decisions of 12 October 2026: route, mesh, symmetry, verification data

The user decided the open items of the setup on 12 October 2026. This section records them and the decisions that
follow; where it disagrees with an earlier section, this section wins (the earlier text is kept for the reasoning).

### 29.1 The decisions

| # | Decision (user) | Consequence |
|---|---|---|
| 1 | Deviations D1–D7: **approved** | §25.3 marked approved; new deviations still need approval |
| 2 | Route: "whatever is going to run the fastest and be the most scalable for this problem" | §29.2: vertex-centred finite volumes, Newton–Krylov with a physics-block preconditioner and exact particle condensation; direct LU as the half-cell fallback; benchmark before Stage 5 |
| 3 | Use the decoded COMSOL mesh; also build our own generalised mesh generator for wound and prismatic rolls that beats COMSOL's | §29.3: the reimplementation runs on the decoded mesh; new sub-stage 3M (own generator) with a mesh-independence protocol and gates |
| 4 | Half cell by symmetry: **approved**, after one full-cell check | Stages 4–5 run the half cell; the full cell once, coarse, to confirm the symmetry |
| 5 | COMSOL exports: **not available** | §29.5: the verification rests only on what exists; `docs/comsol_exports_needed.md` is a record |
| 6 | Layer thermal properties, h = 5 and 21190 mol m⁻³: cite the COMSOL model report | `data/parameters.csv`: "sourced to the reference model; primary source not identified" (report §2.5.7.1–2.5.9.2, §2.5.10.1, §2.1.1.1) |
| 7 | Initial electrolyte concentration: the model's 1000 mol m⁻³; keep every model value that differs from its primary source | register R1–R7 (§29.6); `docs/primary_source_verification.md` |

### 29.2 The decided route, and why it is the fastest at this size

**Problem size** (counted on the decoded mesh, `data/comsol_dof_count.csv` and `scripts/report_dof_count.py`):

| | Full cell | Half cell |
|---|---|---|
| field unknowns (φ_l, c_l on 446,964 / 223,482 nodes; φ_s on 436,591 / 218,589; T on 607,456 / 304,854) | 1.94 × 10⁶ | 0.97 × 10⁶ |
| particle unknowns (11 per electrode node; 426,608 / 213,304 nodes) | 4.69 × 10⁶ | 2.35 × 10⁶ |
| Jacobian nonzeros after particle condensation (vertex stencils counted on the decoded elements, field couplings of §4) | 1.13 × 10⁸ | 5.6 × 10⁷ |

**1. Discretisation: vertex-centred finite volumes (control-volume finite elements, CVFE).** Unknowns sit at the mesh
nodes, exactly where the reference's linear Lagrange unknowns sit (the node set and counts above are the reference's;
the initialisation's 883,557 unknowns are reproduced exactly on it). Fluxes are computed element by element from the
linear shape-function gradients; storage, reaction and boundary terms are lumped to the node's dual control volume.
Why this and not the cell-centred scheme of §9 or Galerkin FE:

- It is the only finite-volume scheme that is consistent on the decoded mixed mesh (hexahedra, prisms, tetrahedra,
  pyramids; decision 3). Cell-centred two-point fluxes are inconsistent on the non-orthogonal tetrahedra of the can and
  collectors.
- It conserves charge, salt and energy exactly per dual volume, so the balances of §15.6 close to round-off.
- Lumping makes the diffusion operators M-matrices on non-obtuse meshes, keeping c_l and the particle concentrations
  positive. A Galerkin consistent mass matrix couples neighbours in time and needs quadrature for every nonlinear
  source term: about 2–3× the assembly cost of CVFE for the same unknowns, with no gain in order.
- The difference from the reference's Galerkin discretisation is exactly mass and reaction lumping (and strong instead
  of Nitsche continuity, D7). The 1D FE mirror of Stage 1 measures it (§26.3); D2 covers it (approved).
- On the structured meshes of our own generator (§29.3), the same code applies unchanged.

The ghost-face and harmonic-mean material of §6.1, §6.3 and §9 applies to the cell-centred 1D studies only. In CVFE,
material interfaces are nodes shared by the elements of both materials; each element brings its own coefficients, so
no harmonic mean is needed, and Dirichlet values (ground, terminal) are nodal constraints, as in the reference.

**2. Particles: exact static condensation.** Each electrode node's 10 equal-volume shells (D5) couple only to that
node's φ_s − φ_l, c_l and T, through i_loc. Per Newton iteration, eliminate them exactly: δp = A_pp⁻¹(−r_p − A_pf δf),
then add the 4 × 4 Schur update A_ff − A_fp A_pp⁻¹ A_pf to the node's field block (A_pp is tridiagonal, 10 × 10). The
cost is O(10) per node, negligible; the global system shrinks 3.4× (6.63 × 10⁶ → 1.94 × 10⁶ full cell).

**3. Linear solver: Newton–Krylov first, direct LU as the half-cell fallback.**

- *Direct LU, monolithic.* The one measured data point on this mesh is the reference itself: its largest direct solve,
  the 883,557 potentials (2 fields per electrode node), peaked at 55.5 GB on 24 cores (solver log). Fill per node grows
  with the square of the coupled fields per node (2 → 4) and as about N^(4/3) with the node graph. That puts the
  monolithic full cell at roughly 150–220 GB (estimate) and the half cell at roughly 60–90 GB (estimate): beyond
  [workstation]'s 93 GB under WSL for the full cell, at its limit for the half cell, impossible on the laptop (16 GB) or [second machine]
  (32 GB). With one factorisation per time step (reused within the step, §11.11) at an estimated 2–5 min each, 300–600
  steps cost 10–50 h for the half cell.
- *Segregated direct* (the reference's own scheme: 5 groups, Anderson acceleration): 11.7 h on 24 cores for one cycle
  (measured); kept only as the last resort.
- *Newton–Krylov.* FGMRES on the condensed Jacobian (1.13 × 10⁸ nonzeros, 1.4 GB in CSC with 32-bit indices; Krylov
  basis of 50 vectors 0.8 GB; AMG hierarchy about 2× the matrix): under 8 GB for the full cell, under 4 GB for the half
  cell. One sparse product costs about 0.1 s single-threaded (estimate at 1–2 GB/s effective bandwidth), so 30
  iterations with a V-cycle preconditioner (about 3 products each) cost 5–10 s per Newton step, 1–3 h per cycle for the
  half cell at 300–600 steps × 3 Newton iterations (estimate). That is an order of magnitude faster than direct LU,
  scales linearly in memory and time, and runs on every machine.
- *Preconditioner*, in the order to benchmark: **P2 (default) physics-block**: block Gauss–Seidel over [φ_s, φ_l | ln
  c_l | T], each scalar block by one algebraic-multigrid V-cycle (classical Ruge–Stüben: its strength-of-connection
  coarsening follows the 10⁷-to-1 through-thickness anisotropy of these layers, h_n ≈ 9 µm against h_s up to 33 mm),
  the local 2 × 2 reaction coupling of φ_s and φ_l in a pointwise block smoother; the c_l and T blocks are
  mass-dominated (ε/Δt, ρc_p/Δt) and converge in one or two cycles. **P3 two-level line + sheet**: exact
  block-tridiagonal solves along through-roll node lines (all fields) plus a coarse correction on the foil-sheet
  potentials, the Stage-4 unknowns (physically, along-sheet current flows almost only in the foils: 340–780 S per
  square against about 0.01 S for a coating). P3 needs line structure (our generator; the mapped parts of the decoded
  mesh). **P1 ILU(0)** with RCM ordering: the cheap baseline.
- *Fallback order:* P2 → P3 → direct LU on the half cell on [workstation] (MKL Pardiso, factorisation reused within a step) →
  segregated direct.

**4. Threads and memory.** Element assembly threaded over element colours (no write conflicts), with a precomputed
scatter map from each element's local Jacobian into the CSC values, so assembly allocates nothing; sparse products
threaded by rows; BLAS threads set to 1 in Krylov runs and to the core count in Pardiso runs (never both). Budgets:
laptop (16 GB, one Julia process, swap checked) Stages 0–3; [second machine] (32 GB) Stages 3–4; [workstation] (93 GB under WSL) Stages
4–5 and the direct fallback.

**5. Julia packages.** ForwardDiff (element AD), SparseArrays with SuiteSparse (UMFPACK, KLU: the direct baseline),
Pardiso.jl (MKL, [workstation]), Krylov.jl (FGMRES), AlgebraicMultigrid.jl, IncompleteLU.jl, LinearAlgebra, TOML (manifests),
DelimitedFiles; OrdinaryDiffEq (FBDF) only for the Stage-1 cross-check. Plots from the cached CSV in Python
(matplotlib), so the Julia environment stays small.

**6. Benchmarks that confirm the choice before Stage 5.**

| Where | What | Decision rule |
|---|---|---|
| Stage 1 (1D, 10²–10⁴ unknowns) | dense AD against sparse element AD; UMFPACK; BDF2 step and Newton counts; the CVFE against the FE mirror | the element-AD Jacobian matches dense AD to round-off; the cost per step is recorded as the base of the extrapolation |
| Stage 3 (2D cross-section, the decoded top-layer mesh 64 k nodes ≈ 1.9 × 10⁵ unknowns, and refined 2×, 4× through the layers and along the sheet, up to ≈ 3 × 10⁶) | time and memory per Newton step for UMFPACK, Pardiso, FGMRES + P1/P2/P3; Krylov iterations against refinement | choose the fastest solver whose iterations grow at most logarithmically with refinement; fit time ∝ N^a and memory ∝ N^b and extrapolate to 0.97 × 10⁶ (half cell, 3D) |
| Stage 4 gate | the chosen solver on the reduced 3D model, half cell | confirm the extrapolation within 2× before committing Stage 5 |

**Outcome at Stage 3 (13 October 2026): MKL Pardiso, direct, for Stages 4–5** (`scripts/run_stage3_bench.jl`,
`docs/stage3/solver_benchmark*.csv`; the rule's outcome, for the user's review). The system is the condensed Newton
matrix of one time step (BDF1, Δt = 30 s, CC discharge) on the reference's top-layer mesh of roll 1, particles
eliminated (N10), equilibrated (rows by their largest entry, then columns: unscaled, the foil rows dominate every
residual and the direct solvers looked like 10⁻⁶). Each solve is judged by the scaled residual
and by its field error against UMFPACK with three refinement steps.

| Level (N condensed) | UMFPACK | Pardiso, 8 threads | FGMRES + ILU(10⁻⁴) [P1] | AMG on S [P0], block GS [P2] |
|---|---|---|---|---|
| 0 (94,230) | 2.3 s, 424 MB | 0.43 s, 221 MB | 386 iterations, 17 s | broke down |
| 1 (369,664) | 7.2 s, 1.5 GB | 2.1 s, 0.99 GB | 771 iterations, 280 s | broke down |

Both direct solvers reach a scaled residual of 10⁻¹³ and a field error ≤ 2 × 10⁻⁶. P1's iterations double per
refinement, so it fails the rule; P0 and P2 broke down (FGMRES returns non-finite values within 8 iterations). Signing
the rows to positive diagonals did not change that (re-run 13 October 05:17, `docs/stage3/solver_benchmark_signed.csv`),
so the cause is still open; with Pardiso adopted it is not needed for Stages 4–5. Pardiso is the fastest
solver at every level (time ∝ N^1.2, memory ∝ N^1.1 in 2D).

The 2D graph understates 3D fill, so the direct solvers were also timed on the graph of the swept 3D roll: the
condensed 2D system on nz node layers, coupled as swept hexahedra couple (the 27-point stencil, S3 = M_z ⊗ S + K_z ⊗
D). The half cell's roll has 7 node layers (223,482 = 7 × 31,926 electrolyte nodes, §29.2 table).

| nz (N) | Pardiso, 16 threads | UMFPACK |
|---|---|---|
| 3 (282,690) | 2.6 s, 1.6 GB | 11.7 s, 2.3 GB |
| 5 (471,150) | 6.8 s, 3.9 GB | 76 s, 7.3 GB |
| 9 (848,070) | 19.0 s, 11.9 GB | — |

So the half cell's roll (nz = 7, about 0.66 × 10⁶ field unknowns without T) factorises in about 12 s with about 8 GB
(interpolated), and with T as a fourth field per node in about 30 s with about 15 GB (estimate: fill grows with the
square of the fields per node, time with the cube): far below the 60–90 GB estimated in item 3 (the sweep has few layers, so the fill grows as
a thick 2D graph, not as N^(4/3)). Pardiso runs on [workstation] (MKL). The condensed solve takes its factorisation from the
hook `LiIon3D.SCHUR_FACTORIZE` (UMFPACK by default), so a driver can plug Pardiso in without the module depending on
MKL: `scripts/pardiso_lu.jl` (`use_pardiso!()`; tested: the condensed solve with Pardiso equals UMFPACK's to 6 × 10⁻⁷
relative). **Adopted for Stages 4–5 (coordinator, on the user's behalf, 13 October 2026).** The Stage-4 gate confirms
the cost within 2×.

### 29.3 Meshes: the decoded reference mesh, and our own generator (sub-stage 3M)

**The reimplementation runs on the decoded COMSOL mesh** (`mesh1.mphbin`, decoded by `scripts/decode_mesh_geometry.py`; 607,456
nodes, 616,368 elements). With CVFE its unknowns coincide with the reference's. The can and collectors then come from
the mesh itself, so deviation D1 (bounding-box shapes) applies only to our own meshes. The mesh is used, not
redistributed outside this project.

**Sub-stage 3M: our own generalised mesh generator** (after Stage 3, before Stage 4; `src/meshgen/`).

- *Parametric:* number of windings, every layer thickness and order, roll shape (racetrack with two half-annuli and
  straight strips of any length, cylindrical, flat-wound with unequal end radii), the one-unit offset that makes the
  sheet continuous, inner and outer sheet ends, tab number, width and placement along the sheet, roll height,
  mirror-symmetric pairs of rolls; the can, lid, plates and poles as structured blocks.
- *Structured and conforming through the layers:* every material interface is a mesh surface; the cross-section is
  built as blocks (polar in the annuli, Cartesian in the strips) with one common set of breakpoints, so the dual
  control volumes are orthogonal through the layers.
- *Graded where the physics needs it:* two-sided grading in each coating toward the separator and the foil (count and
  ratio chosen together, N17); refinement along the sheet around tab edges, at the roll ends (annulus junctions) and the
  sheet ends; grading up the roll toward the tabs; particle shells equal-volume.
- *Mesh-independence protocol (to show it beats the reference's mesh):* outputs E_cell(t) (RMS over each CC segment),
  the crossing times T4 and T6, the foil spans T9–T10, T_min/T_max at 6120 s, local SOC and i_loc extremes. Compute a
  Richardson-extrapolated reference from a sequence of our meshes (count and grading refined together, ≥ 3 levels).
  Then compare at matched cost: (a) **same accuracy at fewer unknowns**: our mesh reaching the decoded mesh's error
  with ≤ 50 % of its unknowns; or (b) **better accuracy at the same unknowns**: ≥ 2× smaller error at ±10 % of its
  unknown count.
- *Gates:* G3M-1, the generator reproduces the decoded geometry (layer volumes ≤ 0.1 %, the Stage-0 checks, the unpaired
  inner positive and outer negative layers, tab positions); G3M-2, the 2D cross-section results on our mesh and on the
  decoded top-layer mesh agree within the decoded mesh's own discretisation error; G3M-3, criterion (a) or (b) met in 2D
  (Stage 3 problem) and confirmed in 3D at the Stage-4 gate; G3M-4, generation time under a minute for the full cell.

### 29.4 Symmetry

Stages 4 and 5 run one roll with a zero-flux mirror plane at y = 13.25 mm (§6.4). Once, at a coarse mesh, the full
cell runs too; the half cell must agree within 0.1 mV in E_cell and 0.05 K in T at every stored time.

**Decision of 13 October 2026 (coordinator, on the user's behalf): Stage 5's reference-resolution runs use the full cell.** The
user had accepted the half cell assuming an exact cut. On the decoded mesh it is not: the rolls' hexahedra split
cleanly at y = 13.25 mm, but 4859 tetrahedra, prisms and pyramids of the can, air, insulators and connector plates
(the positive pole among them) straddle the plane, because the upper part is not meshed symmetrically. Cut exactly,
they leave slivers (volume/edge³ down to 3 × 10⁻¹⁹); with the vertices that would leave them moved onto the plane
(421 vertices, ≤ 0.42 mm) the worst is still 1.5 × 10⁻⁷, against 3.6 × 10⁻⁴ in the reference's own mesh
(`scripts/stage5_export_mesh.py`, manifest of `data/mesh3d/half/`). The full cell is the reference's exact mesh
(607,456 nodes, the identity pair as 2411 slaves). The half cell stays available for speed later, but only after
the full-versus-half check above, and with a cleaner cut if one can be made. Stage 4 (its own structured meshes) is
not affected.

### 29.5 Verification with what exists

No COMSOL output beyond what the file and the report already hold will exist (decision 5). The verification rests on:

| Data | Exact or digitised | Gates |
|---|---|---|
| R1: cell voltage at 179 stored times (decoded, report §4.3.1) | exact (9 digits) | Stages 1, 2, 4, 5: the primary gate |
| R2: T_min, T_max and their locations at 6120 s (decoded, report §4.3.2) | exact, **of an earlier solve** (below) | Stages 2, 4, 5 |
| T9–T16: stored plot ranges at stated times (foil spans, external T, SOC, overpotential, i_loc, heat source) | exact extremes, **of an earlier solve** (below) | Stages 3–5 |
| the report's equations, compiled variables and settings (§28) | exact | every residual term (§25) |
| F1–F13: the slide figures, digitised in Stage 0 (`data/digitized/`, overlays in `docs/digitized/`) | about 1–2 % of full scale, per value | Stages 1–5 as listed in `data/digitized/README.md` |

**Two COMSOL solves (found 14 October 2026, branch `fix1d`; user's decision of the same day).** R1 is the solve of
14 April 2026 in COMSOL 6.4.0.343 (`lastComputationVersion`; its solver log has events at 6143.4, 7297.8 and
7802.8 s, R1's switch times). The slides F1–F13, the stored plot ranges T9–T16 and the Max/Min table R2 come from an
earlier solve: plot group pg44 stores data to t = 7779.909 s (also the study's stored `p:t`), and the slides' current
steps sit at 3071, 3574, 6137, 7276 and 7780 s against R1's 3079.2, 3584.2, 6143.4, 7297.8 and 7802.8 s
(`docs/stage5/offset_fix1d/two_solves.csv`); its current range, 17.205574 A, equals ours. The earlier solve has no
heat of mixing (our temperatures without it match F11 to ±0.1 K and R2 to 0.05 K), the R1 solve has it (F1 − R1 in
the CC discharge follows minus the heat-of-mixing signature, 500 s bins). R2, T9–T16 and F1–F13 are therefore
comparisons against that earlier solve, without the heat of mixing; R1 remains the primary gate, and it is matched
with the heat of mixing on (A27).

**Where verification gets weaker without exports.**

- *The split of the heat source into its terms* (Joule, irreversible, reversible, mixing) can no longer be checked
  term by term. Only the total is constrained: through the energy balance (Bernardi Eq. 24) against the digitised T(t)
  curve of slide 25 and the exact T extremes at 6120 s. A22 (sign of E_th) and A23 (mixing heat in the positive) stay
  open; Stage 2 brackets them and reports whether the T(t) curve can tell them apart.
- *Profiles across the roll* (i_loc at positions 1–6, T across the roll) are known only as digitised slide curves,
  about 1–2 % of full scale and limited by line width; their tolerances widen accordingly.
- *Field maps* are known as exact extremes (T9–T16) and digitised colour maps (location of extremes, ranges).
- *The stored t = 0 state* (A24) is decided only by which initialisation reproduces E_cell(0) = 4.0786 V.
- *The voltage* is unaffected: R1 is exact and remains the primary gate.

### 29.6 Register of differences between the reference and its primary sources (kept: decision 7)

These are not deviations of the reimplementation (the reimplementation keeps the reference's values); they are places where the
reference differs from the papers it rests on (`docs/primary_source_verification.md`). Each has a switch so that its
effect can be reported, never applied by default.

| ID | Reference | Primary source | Switch | Effect to report |
|---|---|---|---|---|
| R1 | initial c_l = 1000 mol m⁻³, while the kinetics are referenced to 2000 (the global cl_0 = 2000 is unused) | Doyle 1996 Table II: c₀ = 2.00 mol dm⁻³ for cell 1, the cell whose i₀ (at the initial conditions, p. 1894), t₊ and D the model uses | `INIT_CL=2000` | Stage 1: T3, T4, T6 and the RMS voltage difference |
| R2 | separator ε_l = 0.4 with Bruggeman ε^1.5 | Doyle 1996 Appendix A: ε = 1 in the separator; Fuller 1994 p. 3: void fraction 0.4 (the model follows Fuller) | `SEP_MODEL=doyle96` | Stage 1 |
| R3 | σ_s,pos = 3.8 S m⁻¹ with no porosity correction | Doyle 1996 p. 1892: 3.8 S m⁻¹ is the matrix value; the measured porous-electrode value is 0.6 S m⁻¹ | `SIGMA_POS=doyle96_effective` | Stage 1 (and Stage 4: in-plane current) |
| R4 | E_th = E_eq + T ∂E_eq/∂T in the approximate mixing heat | Rao & Newman 1997 Eq. 15; Thomas & Newman 2003 p. A180: U_H = U − T ∂U/∂T | `ETHERM_SIGN=documented` | Stage 2 (A22); **Stage 2:** −0.16 K at 6120 s, 1.4 % of the heat |
| R5 | r_p,pos = 8 µm | Doyle 1996 Table II and Srinivasan & Wang 2003: 8.5 µm | `RP_POS=8.5e-6` | Stage 1 |
| R6 | E_eq,pos table 0.1–3.2 mV above Doyle 1996 Eq. B-1 | Eq. B-1 | `OCP_POS=doyle96_B1` | Stage 1 |
| R7 | negative entropic coefficient 0 | Srinivasan & Wang 2003 Eq. 8 gives one for carbon | `DUDT_NEG=sw2003` | Stage 2; **Stage 2:** Eq. 8 (p. A100, mV/K, read from the page image) in the OCP and the heat: +5.3 K at the end of discharge, +12 % heat; RMS vs R1 worse (4.4 / 8.7 mV) |

### 29.7 Stage plan as decided

0 data, geometry, **digitisation of F1–F13** → 1 1D P2D isothermal (CVFE) **+ 1D FE mirror** + benchmark row 1 → 2 lumped
thermal, energy balance against the digitised T(t) → 3 2D cross-section of one roll (the decoded top-layer mesh) +
**solver benchmark** (§29.2.6) → **3M own mesh generator** (§29.3) → 4 reduced 3D, half cell, + one coarse full-cell
symmetry check → 5 fully resolved 3D on the decoded mesh, half cell (and on our generator's mesh for G3M-3) → 6
protocol variants. Every stage ends at a STOP gate for the user's review.

---

## 30. Stage status and gate results

The build narrative (`build_history/BUILD_NARRATIVE.md`, section 7) has what each stage took; this section keeps the
gate numbers next to the plan. Code: `src/` (module `LiIon3D`), drivers `scripts/run_stage0.jl`,
`scripts/run_stage1.jl`, tests `test/runtests.jl`; runs on [workstation] through `scripts/remote/` with full logs in `logs/`.

**Stage 0 (13 October 2026): gate passed.** Parameters and tables read from `data/` (151 rows: 41 verified, 6 kept
where they differ, 23 sourced to the reference model, none unopened). Interpolants AD-safe (AD = central differences to
3 × 10⁻⁷) with COMSOL's documented rules (§4.6); initial OCV 4.2159 V. Geometry (`src/geometry.jl`): the work-plane
sequence of §28.9 reproduced exactly; with the decoded mesh's straight-sided arcs (8 and 6 elements per half-annulus)
every material's cross-section equals the decoded mesh to 10⁻¹¹, once the outer separator is left out (A26); the
reference compiles its 3D geometry with linear shape functions, so it integrates exactly these straight-sided volumes:
I_1C = Q_cell/3600 = 17.2056 A (A25, resolved from the compile log; the exact arcs would give 17.2446 A, switch
`QCELL_GEOM=:exact_arcs`). Overlay: `docs/stage0/geometry_overlay.png`; tables `docs/stage0/`. OCV residual exactly
zero (FV), 3 × 10⁻²³ (FE). Digitisation of F1–F13: `data/digitized/` (F1 current axis corrected in Stage 1).

**Stage 1 (13 October 2026): accepted by the user the same day.** The offsets are left for Stages 2 and 4–5 to
explain, with no tuning; the production resolution is accepted.

**Stage 1 results:** Results in `docs/stage1/` (tables and plots P1–P4,
P14, P15, `review.html`):

- Production: CVFE 16/6/16 CVs (graded q 1.25), N_r = 40, BDF2 rtol 10⁻⁴: 826–1506 unknowns, a cycle in about 1–6 s.
  Richardson deviations of the production resolution: E(0) 0.07 mV, the 2.8 V crossing 0.02 s, the CC charge to 4.2 V
  0.36 s (0.014 %), the RMS voltage metrics ≤ 0.11 mV; observed orders ≈ 2 (thickness, particles).
- Against R1 (replay): CC discharge 4.9 mV RMS (ours higher, 6.9 mV max), CC charge 10.1 mV RMS (ours lower, 11.9 mV
  max), rests 1.5 and 3.4 mV; E(0) 4.0840 V against 4.0786 V (A24 settled). Events: 2.8 V at 3070.5 s (+0.32 % against
  the reference's interpolated 3060.6 s; within T4), CC charge 2537.5 s to 4.2 V (+2.2 % against 2483.5 s; outside
  T6 because of the 10 mV charge offset). The offsets are 1D-vs-3D physics (temperature, foils, unpaired layers), to
  be reduced by Stages 2 and 4–5, not removed by adjustment.
- Through-thickness current distribution against the 3D reference (F6, F7 at position 1, four times, both
  electrodes): the 1D ranges lie within 0.0–2.1 % of the reference's interior coatings.
- Conservation: lithium 2–3 × 10⁻¹⁴ relative over the cycle (FV), 2 × 10⁻¹³ (FE, global); charge 2 × 10⁻¹⁴ of I_1C.
- Cross-checks: converged FE = converged FV to 0.06 mV RMS; single-particle limit against an independent Python SPM
  0.012 mV; at C/100 and C/1000 the voltage approaches the OCV of the particle averages linearly in the current
  (2.66 and 0.27 mV: the guide's ≤ 1 mV at C/100 was below the real kinetic and diffusion polarisation).
- FE mirror (reference-type discretisation error, §24.6): 0.4–0.7 mV RMS, 2.0 mV max.
- Register and ambiguity runs (`docs/stage1/register_effects.csv`): R1 (c_l,0 = 2000) moves E(0) by +5.0 mV and the
  2.8 V crossing by +17.6 s; R2 +1.8 mV, +6.8 s; R3 −1.4 mV, −0.9 s; R5 −2.4 mV, −5.0 s; R6 +5.8 mV, −3.9 s; the spline
  end condition 1.4 s; the salt-balance form (flux vs substituted) nothing.
- Benchmark row 1: the coloured sparse AD Jacobian equals dense AD exactly (8 colours at every size); UMFPACK
  0.1–2.5 ms per factorisation up to 2926 unknowns.

**Stage 2 (13 October 2026): accepted.** Lumped energy balance (`ThermalLumped`,
`src/cell1d.jl`; `heat_components`, `src/p2d_fv.jl`; driver `scripts/run_stage2.jl`; report `scripts/stage2_report.py`,
`docs/stage2/review.html`):

- C_th = 968.36 J/K from every domain of the cell (decoded volumes; the layer values of Heat Transfer in Solids,
  copper, aluminium, steel, rubber, air with ρ(T) and c_p(T)); convection h A = 0.259 W/K over the 41 boundaries of
  Heat Flux 1 not in contact (518.24 cm², decoded boundary elements; `data/convective_boundaries.csv`).
- N20: with `THERMAL=false` the run reproduces Stage 1 bit for bit (states.bin identical). The energy row couples every
  unknown, so it is left out of the colouring and filled by unit seeds (N-rule: no dense rows in the colouring).
- Energy closure Σq = E·i − Σ i_v U_H + q_mix: ≤ 3 × 10⁻¹¹ at every step; the cycle balance (generated = stored +
  convected) holds to 10⁻⁴ (the trapezoid of the check). Converged: T(6120 s) moves ≤ 0.005 K with 32 CVs, 80 shells
  or rtol 10⁻⁵.
- As printed: T 29.5 °C at the end of discharge, 32.3 °C at 6120 s (R2: 28.34–30.42 °C; F11 hot point 30.42 °C);
  mixing heat 27 % of 25.5 kJ. The voltage moves toward R1: CC discharge 3.6 mV RMS, CC charge 6.3 mV; the 2.8 V
  crossing at 3060.9 s (reference 3060.6 s), the CC charge to 4.2 V +0.3 % (inside T6).
- **A27, decided by the user on 13 October 2026:** the reference's temperatures bound its heat by about 19.4 kJ to
  6120 s, against 23.4 kJ as printed; without the approximate mixing heat the cell generates 16.6 kJ and reaches
  28.8 °C. The user: "Agree, turn it off and confirm at the 3D stage." The default is now `MIXING_HEAT=none`; the
  printed form is the switch `approx`. A22 and R7: "do whatever is in the model itself", so the printed E_th form and
  no negative entropic coefficient stay the defaults. A23 is moot with the mixing heat off.

**Stage 2 accepted by the user, 13 October 2026.**

**Stage 3 (13 October 2026): essentials at the STOP gate** (the coordinator's order: anchor, cross-section, solver
benchmark, in-plane bound first; mesh study, `CORE=inert`, our structured mesh and 3M after). Code `src/cvfe2d.jl`
(2D CVFE: element matrices, pair-difference fluxes on exactly symmetric element matrices, structural coloured Jacobian
with the Al-terminal rows combined, exact particle condensation `condense_fast` with tridiagonal blocks,
`CondensedLU` with two refinement steps, the hook `SCHUR_FACTORIZE`), `src/meshgen2d.jl` (our structured mesh, built,
not yet run), drivers `scripts/run_stage3.jl`, `scripts/run_stage3_bench.jl`, report `scripts/stage3_report.py`,
`docs/stage3/review.html`. Isothermal, N_r = 40, BDF2 rtol 10⁻⁴, replay mode.

- **N20:** the flat strip (the Stage-1 production cell, three columns) reproduces Stage 1: 376 stored states at the same
  times, E to 10⁻¹¹ V (all stored digits), lithium 10⁻¹⁴.
- **The cross-section on the reference's top-layer mesh of roll 1** (`data/xsec/`, 31,926 nodes, 32,129 elements;
  1,343,582 unknowns; 362 steps, 851 Newton iterations, 1 h 51 min): against R1, CC discharge 4.20 mV RMS (6.4 max),
  CC charge 9.14 mV RMS (11.3 max), rests 1.13 and 3.11 mV; E(0) 4.08306 V. Against the 1D cell: −0.79 mV on the
  discharge, +0.98 mV on the charge (both toward R1). Lithium 2.6 × 10⁻¹⁴, charge 4 × 10⁻¹¹. Through-thickness current
  ranges along positions 1 and 3 within 2 % of F6–F8; across the curved part (F9) the positive minimum is 18 % lower.
  The positive coating at the outer sheet end (x_wp = 62 mm) saturates at the end of discharge (θ_surf 0.998, c_l
  7 mol m⁻³; 1D 0.966, 411 mol m⁻³). This is in-plane physics of the reference's geometry: unit 2's negative coating
  continues to 75 mm with no positive under it and discharges through the electrolyte into the last 2.5 mm of unit 1's
  positive (the reference's mesh is graded toward that end, 61.07 → 62.00 mm); the reduced model concentrates it on
  the end node (half control volume). Local SOC at 6120 s against T13: positive 0.1643–0.4339 (T13 0.1646–0.4254),
  negative 0.3431–0.5855 (0.3318–0.5928); the positive maximum is at this end (`docs/stage3/outer_end.csv`,
  `t13_local_soc.csv`, `scripts/stage3_edge.py`).
- **In-plane bound for Stage 4** (`docs/stage3/inplane_bound.csv`): the reduced model (transport in the coatings and
  separator along the through-thickness direction only, foils in-plane, core left out) is within 0.09 mV of the full
  cross-section over the cycle (RMS 0.04 mV discharge, 0.06 mV charge). |Δi_loc| as a share of the 95th-percentile
  |i_loc|: interior ≤ 0.3 % (95th percentile), ≤ 8 % (max); within 3 mm of the sheet ends ≤ 0.04 % (95th percentile),
  60–200 % at single end nodes; the core-facing coatings 29–84 % (A3: the core current is absent from the reduced
  model).
- **Solver:** MKL Pardiso, direct (§29.2.6 outcome; adopted by the coordinator on the user's behalf).
- **Review (13 October 2026, coordinator on the user's behalf):** essentials approved; Pardiso adopted; the in-plane bound
  accepted (the core-facing coatings need the core current path or a stated local error in Stage 4); the saturating
  outer sheet end to be examined in the mesh study against T13 and the slide maps.

**Stage 5 (in preparation, 13 October 2026).** The code of the fully resolved cell is written and unit-tested at small
size; no run on the decoded mesh yet ([workstation] is held for the Stage-4 production run).

- *Mesh* (`scripts/stage5_export_mesh.py`, binaries in `data/mesh3d/<half|full>/`, git-ignored). The decoded mesh is
  conforming within its lower part (rolls, can walls, air beside the rolls) and its upper part (tabs, plates, rivets,
  poles, lid, insulators); they meet at z = 193.5 mm on the identity pair ap1 (continuity in both physics, liion2 and
  ht `dcont1`), with non-matching nodes (a tab bottom has 32 nodes at 1.2 mm on a foil top with nodes 9 mm apart).
  Every destination node is a slave of the source face that contains it (bilinear on hexahedron tops, linear on
  triangles; position error 2 × 10⁻¹⁵ m), its balance rows added to its masters with the same weights: strong
  continuity (D7), conservative. Half cell: the rolls' hexahedra split cleanly at Y = 13.25 mm, but 4859 tetrahedra,
  prisms and pyramids of the can, air, insulators and connectors straddle it (the upper part is not meshed
  symmetrically); they are cut exactly (prisms and pyramids into tetrahedra with the smallest-index diagonal,
  Dompierre et al. 1999), after moving the 421 vertices whose edges would be cut within 10 % of their length onto
  the plane (≤ 0.42 mm). Volumes per role are exactly half the full cell's (to 10⁻⁷), the convective and pair areas
  too; the worst cut tetrahedra stay poor (volume/edge³ 1.5 × 10⁻⁷, 967 below 10⁻⁴; the original mesh's worst is
  3.6 × 10⁻⁴), all in steel, air, rubber and connector plates. The full cell (607,456 nodes, 2411 slaves) needs no
  cut.
- *Model* (`src/cvfe3d.jl`): the 2D engine's CVFE in 3D on tetrahedra, pyramids (collapsed hexahedra, 27 Gauss
  points), prisms and hexahedra; φ_s in coatings, foils, tabs, plates, rivets and poles (Cu or Al by role); the
  electrolyte in coatings, separators and cores; particles condensed; one temperature per node of every domain with
  the per-domain ρ c_p and k (air: ρ(T), c_p(T), k(T)), convection on the 41 boundaries of Heat Flux 1, and the heat
  sources as face work of every pair flux plus i_v (η + T ∂E_eq/∂T) at the electrode nodes; terminals on boundaries
  6527 (E_cell) and 6786 (ground).
- *Memory and the solver (13 October 2026).* The monolithic full cell (four fields per roll node after condensing the
  particles) passed 64 GB in Pardiso's analysis and factorisation on [workstation] and was stopped. **Decision (coordinator,
  on the user's behalf; option (a)): the temperature is solved apart from the electrochemistry and the two are
  iterated to convergence at every step.** This is what the reference's own transient solver does: report §3.3.1.7.2,
  Segregated 1 (se1), groups in order Battery Current Distribution (φ_l, φ_s, the cycling states, I_cell), Electrolyte
  Salt Concentration, the two particle concentrations, and Temperature (ht1, Jacobian once per step), Anderson
  acceleration, at most 10 segregated iterations (`data/solver_settings.csv`). Ours keeps the electrochemistry
  monolithic (one Newton system, particles condensed) and segregates only the temperature; the passes repeat until the
  temperature correction is below the Newton tolerance (10⁻¹⁰ in the weighted norm), so the converged state solves the
  monolithic equations (test: E within 10⁻⁹ V and T within 10⁻⁷ K of the monolithic solve on the strip).
  Measured on the full cell at N_r = 10 (6,627,206 unknowns, 1,934,518 after condensation): electrochemistry 1.12 × 10⁸
  raw nonzeros, 150 colours, Jacobian 13 s, condensation 8 s, Pardiso's predicted factor 17.2 GB + 3.7 GB permanent
  (nnz(L+U) 2.09 × 10⁹), first factorisation 37 s, then 24 s with the analysis reused, a solve with refinement 10 s;
  temperature 2.1 × 10⁷ nonzeros, 80 colours, factor 4.5 GB, 15 s. Peak 35 GB; each phase's factor is released when
  the phase ends. Every Stage-5 job runs under a hard cap (systemd scope, MemoryMax = available − 25 GB, no swap).
- *Tests* (`test/runtests.jl`, all passing on [workstation]): every element type's stiffness (zero row sums, exact energy of
  linear fields, exact volumes of planar-faced elements); the pair (two non-matching blocks: AD = central differences,
  constants pass the pair, linear fields balance every row off the pair); the electrochemical strip with the
  temperature field (AD = central differences); and two N20 limits: the 3D flat strip reproduces Stage 1 (E within
  10⁻¹¹ V after the initialisation and three steps) and, with very large conductivities and the cell's heat capacity
  and convection scaled to its area, Stage 2 (E within 10⁻⁸ V, T within 10⁻⁶ K).
- **The voltage residual (the user's question at the Stage-2 review):** the reference-type discretisation estimate
  (0.4–0.5 mV RMS in the CC segments, ≤ 2 mV) is about a tenth of the Stage-2 residual (3.6 / 6.3 mV with the printed
  mixing heat, 3.9 / 7.4 mV with the default); the cross-section closes 0.8 / 1.0 mV, the foils along z and the tabs
  about 0.9 mV more (estimate: about 0.05 mΩ from the decoded geometry and conductivities); about 2 and 4.5–5.5 mV
  remain for the 3D distribution (Stages 4–5) and for the reference's coarse in-plane and z mesh, to be measured
  there.
- **Solver speed (13 October 2026, branch `speed`, [workstation] `<workspace>/liion3d_speed`).** Goal: one cycle faster than the
  reference's 11.7 h. Profile of one time step (half cell, N_r 10, the first full-cell solver, 0–120 s, 19 steps, 138 s per
  step): Pardiso solves 47 % (each solve of the kernel = up to three condensed solves, each with Pardiso's own two
  refinement steps), numeric factorisation 31 % (condensation 9 %, Pardiso 22 %), the Jacobian 12 %, the temperature
  phase 9 %, residuals 2 %, I/O 0.1 %. **Modified Newton** (`MNEWTON`, driver flag `mn`, `solve_segregated_mn!` in
  `src/cvfe3d.jl`; off by default, the kernel untouched): the segregated solve as block Gauss–Seidel sweeps, A
  (electrochemistry, T held) then B (temperature), one chord correction per phase per sweep with that phase's held
  condensed factorisation; the fixed point is the monolithic F(u) = 0 whatever the held Jacobian; termination as the
  kernel (both weighted corrections ≤ 10⁻¹⁰) plus two polishing sweeps. Refresh rule (Jacobian + numeric
  factorisation; the symbolic analysis kept, the pattern being fixed): first use; a mode or kinetics change; a0/Δt moved
  by more than `gamma` (4) since the factorisation; a correction contracting worse than `theta` (0.5) against the
  previous sweep (refresh at the next sweep; at once and the correction discarded if θ ≥ 1); a fresh factorisation that
  does not contract hands the step back to the kernel. The initialisation, re-initialisations and retries keep the
  kernel. Pardiso's iterative refinement is off in these solves (`pir=0`: every sweep recomputes the exact residual,
  so solve accuracy only sets the contraction). The particle-block back-substitution is threaded (blocks independent).
  Assembly was already threaded colour by colour (test: threads equal serial bit for bit). Validation (half cell,
  0–120 s, 21 stored states, same steps): against the first full-cell solver |ΔE| ≤ 6.8 × 10⁻¹¹ V, |ΔT_min|, |ΔT_max| ≤
  7.2 × 10⁻¹¹ K, every block's weighted difference ≤ 2.6 × 10⁻¹⁰ (`docs/stage5/compare_*.csv`). Speed (half cell):
  25 s per step against 138 (5.5×); the whole cycle in 2.41 h (303 steps, 0 rejected, 0 hand-backs to the kernel;
  R1 RMS 1.19 / 3.28 mV in CC discharge / charge). Projection to the full cell (each component scaled by its measured
  full/half cost): about 6.2 h against the reference's 11.7 h. Options measured but not default: `aa=<m>` (Anderson
  acceleration of the sweeps, as the reference's se1; `aa=3` took 0–600 s 16 % faster, |ΔE| ≤ 3 × 10⁻¹¹ V against the
  first full-cell solver, but block maxima up to 1.1 × 10⁻⁹), `stops=ref` (land only on the reference's own 173 steps and the
  slide times, no step limit, as the reference, which interpolates its 60 s outputs; **approved by the user on
  14 October 2026 as a second run beside the exact-comparison run**; half-cell cycle 1.33 h against 2.41 h (1.82×,
  174 steps against 303); against the default stepping at the 179 R1 times E moves 0.07 / 0.12 / 0.17 / 0 / 0.56 mV
  RMS (CC discharge / rest 1 / CC charge / CV / rest 2), the T extremes ≤ 0.026 K; R1 RMS 1.17 / 3.12 mV in CC
  discharge / charge), `mnstepB` (the temperature Jacobian once per
  step, the reference's ht setting).
- **Rest and charge offsets against R1 (14 October 2026, overnight).** Stage 5 (first full-cell and fast runs alike) sits
  2.3–3.3 mV below R1 in rest 1 and 2.8–3.6 mV below in CC charge. Localisation: not a resolved 3D region. Stage 4
  (reduced, N_r 40) and Stage 5 agree at the end of rest 1 (3.13103 against 3.13105 V at 3576 s), and the 1D cell with
  the lumped energy balance (Stage 2, `s2_alt_mixing_none`) is already −2.24 mV there (Stage 5 −2.33 mV; isothermal
  Stage 1 −1.42 mV). The extreme local states (negative surface stoichiometry 0.0009 at the end of discharge, the
  positive outer end at 0.998, Stage 3) are the reference geometry's in-plane physics and do not move the rest voltage.
  OCV slopes: d E_eq/dθ = −3.16 V (negative, θ = 0.09) and −2.27 V (positive, θ = 0.96) at the end of discharge, against
  −1.62 and −0.84 V mid-discharge, so a fixed inventory error costs 2–3× more there. One cause found in the model
  itself: the particle mass. The reference discretises the particle with linear elements (report 2.4.11.14.5:
  10 elements, cube-root sequence, order 1), i.e. a consistent mass ∫X²ψ_kψ_l dX; ours lumps it (D5). Same vertices,
  same stiffness, same surface vertex; only the mass differs. On the 1D cell (the 3D code's strip, isothermal, 16/6/16,
  rtol 10⁻⁴, `strip` task) N_r 10 lumped → consistent moves the mean against R1 by −0.23 (CC discharge), +0.84 (rest 1),
  +0.74 mV (CC charge), to within 0.17–0.25 mV of N_r 40 (lumped N_r 10 was 0.39–1.0 mV off). Switch
  `PARTICLE_MASS=:consistent` (`pmass=consistent`; default `:lumped`, bit-identical to before). The rest of the offset
  (about −1.4 mV isothermal, −0.8 mV more with heating) is in the 1D physics shared by Stages 2–5, still open.
  Full cell with the switch (`s5_sp_full_pmass_refsteps_20261014-0026`, `stops=ref`): R1 RMS 1.171 / 2.531 / 2.217 /
  0.582 mV (CC discharge / rest 1 / CC charge / rest 2) against 1.172 / 3.475 / 3.119 / 0.546 mV with the lumped mass;
  5.2 h of integrator wall time.
- **The rest of the offset (branch `fix1d`, 14 October 2026; `docs/stage5/offset_fix1d/`, narrative).** 38 one-at-a-time
  1D ablations (reference particle, lumped T): no interpolant, tolerance or kinetic-window choice moves rest 1 the
  right way; every equilibrium, inventory and temperature setting of the model file matches ours. The 3D error
  against R1 (1.93 mV RMS) is two 1D signatures to 0.22 mV: (B) 0.91–1.0 × the printed approximate heat of mixing,
  because R1 comes from the COMSOL 6.4 solve of 14 April 2026, which includes it, while F1/F11 and the stored
  ranges (R2, T9–T16) come from an earlier solve without it (A27, reopened); (A) an inventory-like −0.154 % of the
  current (or +0.17 % negative capacity), present in both COMSOL solves (F1 − our 3D follows it), with no model
  setting behind it; a 1D emulation of the reference's two-sweep segregated steps (frozen particle Jacobians,
  damping 0.8) gives the opposite sign (multiple on (A) −0.39), leaks lithium the other way and would leave mV in
  rest 2, so the segregated stepping is ruled out as its cause (`segregated_emulation.csv`).
  **User's decisions, 14 October 2026:** A27 ON (`MIXING_HEAT=approx` the default again; the gate results recorded
  above for Stages 2–4 and the earlier Stage-5 runs were run with it off and stand as recorded); R2, T9–T16 and the
  slides reclassified as comparisons against the earlier solve (§29.5); (A) accepted as a known residual, about
  1 mV, no further search. Evidence for (A): every equilibrium, inventory and temperature setting of the model file
  matches ours; no interpolant, tolerance or kinetic-window choice produces it; its shape is a −0.154 % current (or
  +0.17 % negative capacity) shift to 0.22 mV RMS; F1 − our 3D follows it in both solves (0.11, 0.41, 1.23, 1.75,
  2.03, 2.79 mV against 0.35, 0.53, 0.91, 1.51, 1.92, 2.82 mV); not the FE-vs-FV discretisation (1D FE mirror) and
  not the segregated stepping (emulation). `s5_fx_full_mix_20261014-1054` is the Stage-5 production run.
  `MIXING_HEAT=:approx` in 3D (`mix=approx`, segregated only). **Results (branch `stage5-wrap`, 14–16 October
  2026):** half cell to 3717 s (`s5_fx_half_mix_20261014-1054`): R1 mean / RMS −1.46 / 1.92 mV (CC discharge),
  −3.13 / 3.18 mV (rest 1), against the 1D prediction −1.42 / 1.85 and −3.08 / 3.13 mV. Full cell, the production run
  (`s5_fx_full_mix_20261014-1054`; 191 stored states, 0 rejected, 5267 Newton iterations, 16,921 s = 4.7 h of
  integrator wall time against the reference's 11.7 h, peak 47.3 GB): R1 RMS 1.890 (max 4.605) / 3.182 / 1.208 (max
  2.388) / 0.213 mV (CC discharge / rest 1 / CC charge / rest 2), against the 1D prediction 1.83 / 3.13 / 1.26 /
  0.21 mV (all R1 points). T at 6120 s 30.68–34.42 °C, 3–4 K above R2 (28.34–30.42 °C, the earlier solve without the
  term; the run without it matched R2 within 0.05 K). T13: negative 0.34248 … 0.59111, positive 0.16378 … 0.42937
  (only the negative minimum misses, +0.0107, at the same outer-sheet-end node as before). Results page
  `docs/stage5/stage5_results.html`, built from this run.
- **Remeshing for speed (sub-stage 3M), decided from existing data (13 October 2026): not worth building now.**
  Question: can our own mesh match the decoded mesh's accuracy with ≥ 1.5× fewer unknowns? Evidence: the Stage-3
  cross-section study (top layer of roll 1, N_r 10, whole cycle), E(t) differences at the R1 times, with st2 (55,512
  nodes) as the reference: decoded dec0 (31,926 nodes) differs by 0.13 / 0.23 mV RMS (CC discharge / charge), our
  structured st1 (15,502 nodes, 0.49×) by 0.37 / 0.38 mV, so st1 is 1.6–2.8× less accurate at half the nodes. With
  st2's own error about (st1 − st2)/3 ≈ 0.12 mV (second order, refinement ratio 2), dec0's error is 0.1–0.35 mV and
  the structured family's error ≈ 0.49 mV × 15,502/N, which reaches it at N ≈ 22,000–50,000 nodes: 0.7–1.6× dec0's
  count, central about 1×. Stage 1 says st1's error is mostly through the thickness (8/3/8 at q 1.5: 0.28 / 0.50 mV;
  16/6/16: 0.06 / 0.11 mV); an untested 12/4/12 split at 10 mm along the sheet might reach dec0's accuracy with about
  0.75× its nodes (1.3×), still under 1.5×, and the z direction (7 node layers) is if anything under-resolved. The can,
  air and insulators carry only T (about 7 % of the field unknowns; the temperature phase is 12 % of the run time), so
  coarsening them gains at most about 4 %. Larger levers measured instead: the modified Newton (5.5×) and the
  reference's own step sequence (`stops=ref`).

**Stage 4 (13 October 2026, overnight, branch `stage4`, built in parallel with Stage 3): the reduced 3D cell, half
cell, running.** Code `src/sheet3d.jl` (unrolled sheet), `src/reduced3d.jl` (model, residuals, 3D heat mesh),
`src/schur3d.jl` (exact Newton with every local cell condensed onto (φ_Cu, φ_Al, T); NLEQ-ERR kernel unchanged),
`src/timeint3d.jl` (BDF2, replay and events, resumable cache); driver `scripts/run_stage4.jl`; review
`docs/stage4/review.html` (`scripts/stage4_report.py`). [workstation] workspace `<workspace>/liion3d_s4`.

- Topology: one along-grid per roll piece shared by the eight windings, so cell B of winding u couples Al(u) with
  Cu(u+1) at the same piece and along-cell (s + P(s)); the foil runs from its outer end (lower-right strip at
  W_straight_short) to its inner end (upper-left strip at the joint). Paired areas sum to A_pos/2 to 1.5 × 10⁻⁹ (the
  decoded intop3 volume sums 7-digit domain volumes). Heat capacity 484.179142 J/K and h A 0.129560 W/K: Stage 2's
  halves to 10⁻¹⁵ (every role matched to its decoded volume, D1; convective faces matched to the decoded area).
- Mesh study at t = 0 (consistent initial state; s, z and the tab-edge grading refined together, 3108 → 29,280 local
  cells): E(0) = 4.077979, 4.078367, 4.078528, 4.078595 V, Richardson ≈ 4.07864 V against the reference's 4.0786 V
  (Stage 1: 4.0840 V). Production mesh m2 (7528 local cells, 11.4 × 10⁶ unknowns, 0.27 mV from the Richardson
  value). Foil spans at t = 0: Al 3.76–3.85 mV, Cu 1.65–1.68 mV (T9, T10 at 6120 s: 3.76, 1.62 mV).
- Provisional choices (pending the user and Stage 3): unpaired coatings carry no current (no in-plane electrolyte);
  planar local cells in the half-annuli (straight-sided positive-coating areas); Cartesian hex mesh with the
  laminate tensor's off-diagonal term dropped in the half-annuli (5 % of the roll) and cut cells mixed by volume; a
  tab's heat and capacity on its metal path; direct UMFPACK on the condensed system until the §29.2.6 benchmark
  decides.
- N20 limits passed: ideal foils + isothermal = Stage 1 at all 376 stored states (2.2 × 10⁻¹³, same steps and Newton
  iterations); ideal foils + lumped T = Stage 2 (MIXING_HEAT=none) at all 378 (1.1 × 10⁻¹⁰, the Newton tolerance);
  σ × 1, 10², 10⁴ converge to the ideal foils as 1/σ. Balances at every state: lithium and charge ≤ 10⁻¹⁴, energy
  closure ≤ 3 × 10⁻¹³.
- **Production run complete** (`s4_prod_20261013-0326`: 380 stored states, 815 Newton iterations, 3.84 h on 20
  threads). Against R1 (replay): CC discharge 2.21 mV RMS (4.03 max), rest 1 2.93, CC charge 1.57 (2.73), rest 2 0.51;
  crossings −5.9 s (T4) and +1.4 s (T6); CV end +11.2 s (T7, extrapolated); E(0) −0.23 mV. The residual has one sign
  in discharge, rest and charge (a state offset; hypothesis: the reference's core-facing coatings take part through
  the core, A3). At 6120 s: T11 over the reference's own selection (pg23 uses uni3 "Cell and Current Collectors")
  max +0.106 K, min +0.097 K; T12 (pg25, whole cell: its selection is disabled) +0.045 / +0.050 K; T9/T10 spans 3.780 /
  1.659 mV (pass); T16 2.4 × 10⁶ W m⁻³ at an Al tab root (pass). T13–T15 (local extremes at the sheet ends and the
  core-facing coatings) are not reproduced, as the Stage-3 in-plane bound predicts. A27 (no mixing heat) confirmed in
  3D. Stage 3's outer-end saturation does not appear in 3D. Balances over the cycle: lithium 1.2 × 10⁻¹⁴, charge
  7.6 × 10⁻¹⁵, energy closure 4.3 × 10⁻¹³; heat generated = stored + convected to 2.6 × 10⁻⁵ (trapezoid).
- Voltage error budget of Stage 4: Stage 3's in-plane bound 0.09 mV + Stage 1's mesh 0.11 + the sheet mesh (m2)
  0.28 = 0.48 mV; the reference's own through-thickness discretisation 0.7 mV RMS.
- Pending: the full-cell symmetry check (running, `symmetry` task; FULL_CELL checked at t = 0), the m1 events run
  (running; its 2.8 V event at 3054.2201 s), a third mesh level; the Stage-4 gate decisions (3D FE mirror, decoded
  mesh).
- Limits, balances, the full-cycle results and what is pending: `docs/stage4/review.html` and the build narrative.
