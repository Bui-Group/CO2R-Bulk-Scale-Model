# Syngas burner: Julia code

This folder holds the Julia package `SyngasJet`, its tests, the stage drivers and run files, the scripts that
compute the numbers reported for the syngas burner (Supplementary Note 12), the build's time log, the COMSOL scripts
and exports of the reference re-solves, and the model's input data. It is a curated copy of the model's own repository, not the whole
repository. The implementation guide, the build dialogue and the build narrative are one folder up.

## Source

Every file here comes from one commit of the model repository: `5096c3e` (branch `master`, 11 December 2026). Its
history holds the code of every run the paper reports:

- the Stage-4 run of record, `s4_all_final_20261102-0654` (commit `1e2d822`, 2 November 2026);
- the input variants of Stage 5b (to commit `9a2a4fc`, 3 November 2026);
- the final solver, which reaches the record's states from air at rest in 1,434 s (commit `d0b74d2`, 24 November 2026);
- the later diagnosis of the gap to flame A (commits `d096cf0` and `3ed9122`, 24 November 2026, merged in `5096c3e`);
- the run with Wilcox's 2006 k–ω model (commit `04ff375`, 29 November 2026).

The source changed after the run of record (the linear solver, type-stable residual code, the start from rest, and a
switch for the 2006 k–ω model, off by default). The final solver's states equal the record's to within 1.5 × 10⁻¹¹.

Names, machine details and account details were removed or replaced (Researcher A, Researcher B, `[workstation]`,
`[user]`, `<workspace>`, `<COMSOL installation>`), and a few comments, table labels and log entries were reworded or
shortened. No other line was changed.
For this reason the SHA-256 of `data/parameters.csv` differs from the one in the run records: five of its notes were
changed.

## Install

1. Install Julia 1.12 (the runs used 1.12.6).
2. In this folder, run `julia --project=. -e 'using Pkg; Pkg.instantiate()'`. `Manifest.toml` pins every package.
3. The default linear solver of Stages 2–4 is MKL Pardiso, through `Pardiso.jl`. MKL needs an x86-64 machine. The runs
   used Linux (Ubuntu 24.04 under WSL2) on 16–20 threads. The solver benchmarks in `scripts/diag/` use their own
   environment, `scripts/diag/bench/Project.toml`.
4. The Python scripts in `plots/` need Python 3 with NumPy and Matplotlib.

Run the tests with `julia --project=. test/runtests.jl` (the gate thresholds are in `test/gates.toml`).

## Running

Each stage driver takes a run file: `julia --project=. -t <threads> scripts/run_stage<N>.jl runs/<run file>.toml`.
A run caches every converged state under `output_stage<N>/` with its manifest, and writes its gate table, summary and
exports there. Later stages start from the cached states of earlier ones. The drivers compare with the COMSOL exports
in `comsol_reference/exports/` (see "COMSOL reference" below).

## Which script gives which number

| Paper item | Run file(s) and script | Notes |
|---|---|---|
| Suppl. Table 16 (stages and unknowns) | `run_stage0.jl runs/stage0_default.toml`, `run_stage1.jl runs/stage1_default.toml`, `run_stage2.jl runs/stage2_default.toml`, `run_stage3.jl runs/stage3_default.toml`, then Stage 4 below | unknowns are printed in each run's log |
| Stage-4 run of record (22 cases, 346 gate items, 52 failed; Suppl. Note 12.3) | `run_stage4.jl runs/stage4_final.toml` | it only reuses converged states: run first the earlier Stage-4 run files that its header names (among them `stage4_cont`, `stage4_b5`, `stage4_b6` and `stage4_m0x2r`); its gate G4.7 reads `field_nodes.txt` (see below) |
| Final solver, 1,434 s on M0×2 (Methods; Suppl. Note 12.7) | `-t 16 run_stage4.jl runs/stage4_rest_seq_m0x2_air.toml` | from air at rest, through M0 |
| Stage chain with the new linear solver, 5,347 s (Suppl. Note 12.7) | `runs/chain_s2.toml`, `chain_s3.toml`, `chain_s4.toml` with the Stage 2–4 drivers | |
| Linear solver and type stability (Suppl. Note 12.7) | `runs/stage4_solver_m0.toml`, `stage4_solver_m0x2.toml`, `stage4_typestab_m0.toml`, `stage4_typestab_m0x2.toml`; `scripts/diag/solver_bench.jl`, `typestab_check.jl`, `prof_residual.jl` | |
| Suppl. Tables 17 and 18; mesh estimates (Suppl. Note 12.4); agreement with COMSOL (Suppl. Note 12.5); validation against flame A (Suppl. Note 12.6) | `python3 plots/stage5_tables.py <run directory of the record>` | it also writes the time-to-solution table, from `TIMELOG.md` |
| Suppl. Table 19, cases A, A1, A2 and B | `runs/stage5b_A.toml`, `stage5b_A12.toml`, `stage5b_B.toml`, `stage5b_m0x2A.toml`, `stage5b_m0x2B2.toml` with `run_stage4.jl`; `python3 plots/stage5b_tables.py` | `stage5b_tables.py` reads `docs/stage5/hypothesis.csv`, written at the end of `stage5_tables.py` |
| Suppl. Table 19, f_β = 1 with the record's inputs | case `fbeta-off` of `runs/stage4_final.toml` | |
| Suppl. Table 19, A with f_β = 1; Suppl. Table 20; the velocity and spreading diagnosis (Suppl. Note 12.6) | `runs/flameA_s2_coldjet.toml`, `flameA_s4_combos.toml`, `flameA_s4_combos_c.toml`; `plots/flameA_equilibrium.py`, `flameA_conditional.py`, `flameA_spreading.py`, `flameA_combos.py`, `flameA_budget.py` (each script's header gives its arguments) | `flameA_conditional.py` reads the conditional means of the TNF archive (below); the tables it and the others wrote are in `docs/flameA_diagnosis/` |
| Suppl. Table 19, Wilcox's 2006 k–ω; its half-width growth (Suppl. Note 12.6) | `runs/stage4_kw2006.toml` (and `stage2_kw2006.toml` for the cold jet); `plots/kw2006_flame.py`, `plots/kw2006_spreading.py` | |
| Primary-source counts (Suppl. Note 12.6) | the status column of `data/parameters.csv` | |

The supplementary and main-text figures were drawn from the runs' exports by plotting scripts kept with the
manuscript. The plotted series are released separately as source data. The scripts in `plots/` draw the build's own
gate figures.

`TIMELOG.md` is the build's time log: development and solve times of every stage, the post-build solver work and the
COMSOL re-solves. It backs the solve times of Methods and Suppl. Note 12.7, and `plots/stage5_tables.py` parses its
time-to-solution table. The build-time figures are a record of the build, not something a rerun reproduces.

## COMSOL reference

`comsol_reference/` holds the scripts that re-solve the reference and the exports of the re-solved states.

- `scripts/RjbRun.java.in`: a COMSOL Java template that loads the Application Library model `round_jet_burner`, applies
  a variant (the original geometry, a refined mesh, our simplified geometry, cold flow), solves it and exports the
  lines and fields. `scripts/make_variant.py <variant> [base folder]` writes `RjbRun_<variant>.java` from it.
- `scripts/run_variant.bat` and `scripts/run_sequence.bat` compile and run the variants in batch mode on Windows (set
  `CB` to the `bin\win64` folder of the COMSOL installation and `BASE` to the working folder); `scripts/stamp.sh`
  timestamps the iterations of the solve-time runs from WSL.
- `exports/<variant>/`: the exported text files of each re-solved state: `original` (as published), `refine2` (doubled
  mesh, converged), `simplified_unconverged` (our geometry; the solver stalled), `cold`, and the two cold states on our
  geometry. Each file starts with a header naming the solved model file, the COMSOL version (6.4) and the date.

Regenerating the exports needs COMSOL Multiphysics (the re-solves used version 6.4) and the model file of the
Application Library model `round_jet_burner` (Application Gallery ID 14881), with the modules it requires.

Of the six field exports (`exports/<variant>/field_nodes.txt`), the three that the gates read are included:
`refine2` (23 MB) and `simplified_unconverged` (6 MB), read by gate G4.7 (the second also by the Stage-3 lip
metrics), and `simplified_cold_refine2_unconverged` (22 MB), read by gate G2.12, `plots/ref_lip.py` and the lip
plot of `plots/stage2_plots.py`. The other three (`original`, `cold` and `simplified_cold_unconverged`, 17 MB) are
not, to keep this folder small; no script reads them by default (`plots/ref_lip.py` takes them as arguments).

## Inputs

- `data/parameters.csv`: every number of the model, with its source, page and status.
- `data/tables/`: NASA 9-coefficient polynomials, Fuller diffusion volumes, the mesh levels, species elements, the two
  reactions, and `comsol_cp_table2.csv`, the reference's heat capacities and enthalpies of formation transcribed from
  its documentation (Tables 1–2; used only by a diagnostic switch and by the agreement budget, but read when the
  thermodynamics are built).
- `data/inlet_profiles/`: the fuel-inlet profiles from the Stage-1 runs (inputs to Stages 2–4).
- `data/flameA/`: flame A measurements (Favre-averaged scalars and LDV velocities), converted to CSV by
  `scripts/convert_tnf.py` from the TNF Workshop archives SANDchnAY and SANDchnAV, release 1.1,
  <https://tnfworkshop.org/data-archives/simplejet/sandchn/>. These data are not ours. The release's documentation
  asks users to contact R. S. Barlow (Sandia) and to cite R. S. Barlow et al., "Sandia/ETH-Zurich CO/H2/N2 Flame
  Data – Release 1.1" (2002), together with Barlow et al., *Combust. Flame* 120, 549–569 (2000), and M. Flury, PhD
  thesis, ETH Zürich (Diss. ETH Nr. 13312, 1999). To rebuild the files from the archives, run
  `python3 -I scripts/convert_tnf.py <SANDchnAY/chnAstatY> <SANDchnAV> data/flameA`. The diagnosis script
  `plots/flameA_conditional.py` reads the archive's conditional means directly (pass the `chnAstatY` folder).
- `data/validation/flameA_uncertainty.csv`: the measurement uncertainties from Table 3 of that documentation.
- `data/derived_quantities.csv`: derived numbers quoted in the guide (`scripts/derived_quantities.py`).
- `docs/flameA_diagnosis/*.csv`: the tables of the flame A diagnosis (budgets, equilibrium, conditional means,
  spreading, the combined runs), as its scripts wrote them.

## Not included

- The reference model file, its documentation PDF and its Application Library data files (`round_jet_burner_*`):
  see the Application Gallery, ID 14881. The COMSOL documentation the guide cites: <https://doc.comsol.com/>.
- Three of the six field exports of the COMSOL re-solves (above) and the COMSOL logs.
- `docs/` (except the diagnosis tables), `output_*` (run outputs), the build history (the dialogue and narrative are
  one folder up), scripts for the remote workstation (`scripts/remote/`), the model page (`viewer/`),
  the briefs and templates used to write the guide, and `literature/` (papers cited in the guide's §8).
