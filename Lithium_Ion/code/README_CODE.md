# Lithium-ion cell: Julia code

This folder holds the Julia package `LiIon3D`, its tests, the stage drivers, the scripts that compute the numbers
reported for the lithium-ion model (Supplementary Note 11), the scripts that read the reference model file, and the
model's input data. It is a curated copy of the model's own repository, not the whole repository. The implementation
guide and the build narrative are one folder up.

## Source

Every file here comes from one commit of the model repository: `29016ae` (branch `main`, 11 December 2026), which
merges the branch `stage4` (its last commits `fe6d6b8` and `fbf83a0`, 13 October 2026: the Stage-4 production cycle and
its final target table) into `7b46afa` (16 October 2026). Its history contains the code of the Stage-5 run of record
(commit `a13d6e0`) and of the Stage-5 run without the heat of mixing (commit `115058c`). Between `a13d6e0` and
`29016ae` the source (`src/`) changed only in the heat-of-mixing default (now on, in four places), in the 3D check on
that term (isothermal runs now accept it; it has no effect there) and in one post-processing hook, so the numerics of
the run of record are unchanged. The Stage-4 production run was launched from the working copy first committed as
`e1eef70`; the merged `src/` carries later changes made for Stage 5.

Names, machine details and account details were removed or replaced (Researcher A, Researcher B, `[workstation]`,
`<workspace>`), and a few comments and one plot title were reworded. One script, `scripts/extract_mph.py`, no longer copies the model
file's list of COMSOL products. No other line was changed.

## Install

1. Install Julia 1.12 (the runs used 1.12.6).
2. In this folder, run `julia --project=. -e 'using Pkg; Pkg.instantiate()'`. `Manifest.toml` pins every package.
3. The large runs use MKL Pardiso through `Pardiso.jl` (`scripts/pardiso_lu.jl`). MKL needs an x86-64 machine. The runs
   of record used Linux (Ubuntu 24.04 under WSL2). Stage 5 needs about 50 GB of memory.
4. The Python scripts need Python 3 with NumPy (and Matplotlib for the report scripts).

Run the tests with `julia --project=. test/runtests.jl`.

## The reference model file

The reference is the COMSOL Application Gallery model "3D Electrochemical and Thermal Analysis of a Prismatic
Lithium Battery", Application ID 124881. Its model file is not included. Stage 5 needs it: download it, save it in
this folder as `3D_prismatic_cell_compact.mph` (the name the scripts expect), and write the 3D mesh with

```bash
python3 scripts/stage5_export_mesh.py --full     # writes data/mesh3d/full/ (the half cell without --full)
```

The scripts read the file with Python only; they never write to it. The runs used the file as saved by COMSOL 6.4
(file version 2092). Every other input is in `data/`.

## Which script gives which number

Drivers write their outputs to `output_stage<N>/` and their summaries to `docs/stage<N>/`. Run them from this folder
with `julia --project=. [-t <threads>] scripts/<driver> <task> ...`.

| Paper item | Script and arguments | Notes |
|---|---|---|
| Suppl. Table 14, Stage 1 (run `s1_fv_prod_replay`) | `run_stage1.jl main` | the RMS values are in `docs/stage1/main_runs.csv`, which the driver writes. `stage1_tables.py` writes the mesh, finite-element and register tables, then stops at the slide comparison (F6–F7), which needs the digitized slide curves (not included) |
| Suppl. Table 14, Stage 2 (run `s2_alt_mixing_none_replay`; footnote a: `s2_thermal_replay`) | `run_stage2.jl main alt` | the RMS values are in `docs/stage2/alternative_runs.csv` and `main_runs.csv`, which the driver writes. `stage2_report.py` does not run: its first step reads a digitized slide curve (not included) |
| Suppl. Table 14, Stage 3 (run `s3_xsec_full_replay`) | `run_stage3.jl xsec` | the RMS values are in `docs/stage3/xsec_runs.csv`, which the driver writes. `stage3_report.py` writes two tables, then stops at the slide comparison (not included) |
| Suppl. Table 14, Stage 4 (run `s4_prod_replay`) | `-t 20 run_stage4.jl prod extract`; `stage4_report.py` | the final target table it wrote is `docs/stage4/targets_stage4.csv` |
| Suppl. Table 14, Stage 5; segment RMS values of Suppl. Note 11.3; Suppl. Note 11.7 (run of record) | `-t 16 run_stage5.jl run full pardiso segregated Nr=10 mn pir=0 theta=0.5 gamma=4 pth=24 stops=ref pmass=consistent mix=approx` | needs `data/mesh3d/full/`; the run prints the RMS per segment at its end |
| Stage 5 without the heat of mixing (Suppl. Table 14 footnote c, Suppl. Table 15, Suppl. Figs. 14b–16) | the same with `mix=none pth=16` | needs `data/mesh3d/full/`. Suppl. Figs. 14c, 15 and 16 also need the digitized slide curves (not included) |
| Suppl. Table 15 (T2–T16); main-text Fig. 5c | `stage5_page_extract.jl` on each Stage-5 run, then `stage5_page_build.py` | **does not run from this release**: the script reads the digitized slide data (`data/digitized/`, not included) before it computes the targets. It also needs the run's log (`log=`), the slide images (its second argument) and the tables in `docs/stage5/offset_fix1d/` (among them the `r1.csv` of the run without the heat of mixing), none of which is included |
| Suppl. Table 15, T1; the 1C current | `run_stage0.jl` | |
| Suppl. Note 11.4, location of the T13 extremes | `stage5_t13_locate.jl` | needs `data/mesh3d/full/` |
| Suppl. Note 11.5, heat of mixing and the unexplained residual (1D signatures, segregated emulation) | `scripts/dev/fix1d_ablate.jl`, `fix1d_tpath.jl`, `fix1d_segregated.jl`; `fix1d_offset_report.py`, `fix1d_mix_report.py`; `check_mixing_literal.jl` | `fix1d_offset_report.py` reads the 3D run's `r1.csv` from `docs/stage5/offset_fix1d/`; its last table (the two COMSOL solves) also needs the digitized slides (not included) |
| Suppl. Note 11.5, particle mass matrix | `run_stage5.jl` with `pmass=consistent` against the default | needs `data/mesh3d/full/` |
| Suppl. Note 11.6, limits | `run_stage4.jl limit_iso limit_lumped`; `run_stage3.jl anchor` | |
| Suppl. Note 11.6, resolution | `run_stage1.jl mesh`, `stage1_tables.py`; `run_stage4.jl meshinit` | `stage1_tables.py` writes these tables before it stops (above) |
| Suppl. Note 11.6, balances and the Stage-4 gate runs (symmetry, events) | the Stage-4 production log; `run_stage4.jl symmetry events_coarse` | |

The paper's Stage-5 solve time (4.6 h) is a repeat of the run of record on 2 December 2026
(`s5_rerun_full_mix_20261202-1437`, code `a13d6e0`, the same arguments): 16,497 s and 5263 Newton iterations, against
16,921 s and 5267 for the original run (14 October 2026). Every stored state of the repeat agrees with the original to
within 4.7 × 10⁻¹² V in cell voltage and 1.1 × 10⁻¹⁰ K in temperature. The logs of both runs are not included.

The supplementary and main-text figures were drawn from these runs' outputs by plotting scripts kept with the
manuscript. The plotted series are released separately as source data (`../../Source_Data/`).

The Stage 1–3 runs recorded earlier versions of `data/parameters.csv` (SHA-256 beginning `fbbdf068d714` for Stage 1
and `16dcd8645d58` for Stages 2–3). Later versions only added rows (the air properties for the thermal model). The
file here (`eb9449f9e7b2`) is the one the Stage 4 and Stage 5 runs recorded.

## Data

Model inputs:

- `data/parameters.csv`: every parameter and setting, with its provenance (written by `scripts/build_data.py`);
- `data/register_alternatives.csv`: the primary sources' values where the reference differs (register switches);
- `data/tables/`: open-circuit potentials, entropic coefficient, electrolyte conductivity;
- `data/geometry.csv`, `data/protocol.csv`, `data/solver_settings.csv`: the dimensions, the cycle and its switch
  times, and the reference's own numerics, for comparison (written by `scripts/build_data.py`);
- `data/derived_quantities.csv`: derived numbers quoted in the guide (`scripts/derived_quantities.py`).

One result table is included: `docs/stage4/targets_stage4.csv`, the Stage-4 target table (T1–T16 against the
reference, with tolerances and verdicts) as `stage4_report.py` wrote it from the production run.

Read from the reference model file (and its model report) by the scripts named:

| File | Contents | Written by |
|---|---|---|
| `data/comsol_reference/comsol_cell_voltage_probe.csv`, `comsol_temperature_minmax_t6120.csv` | the reference's stored voltage table (179 points) and temperature extremes at 6120 s: the verification targets | `decode_comsol_tables.py` |
| `data/comsol_reference/report_probe_table1.csv`, `report_maxmin_temperature.csv` | the same tables as printed in the model report | `extract_comsol_report.py` |
| `data/geometry_domains.csv` | box and volume of each of the 1659 domains | `decode_mesh_geometry.py` |
| `data/comsol_mesh_stats.csv`, `data/comsol_dof_count.csv` | element counts; degrees of freedom per field | `decode_mesh_geometry.py`, `report_dof_count.py` |
| `data/decoded_cross_section.csv` | areas of the roll cross-section (for the 1C current as the reference integrates it) | `stage0_crosssection.py` |
| `data/thermal_lumped.csv`, `data/convective_boundaries.csv` | volumes and convective areas for the thermal model | `stage2_thermal_data.py` |
| `data/xsec/` | the reference's top-layer mesh of roll 1 and its tab footprints (Stage 3) | `stage3_export_xsec.py` |
| `data/mesh3d/` (not included; write it as above) | the 3D mesh, half and full cell (Stage 5) | `stage5_export_mesh.py` |

To regenerate these files from the model file:

```bash
python3 scripts/extract_mph.py 3D_prismatic_cell_compact.mph docs/extracted   # dumps that build_data.py reads
python3 scripts/decode_comsol_tables.py 3D_prismatic_cell_compact.mph data/comsol_reference
python3 scripts/decode_mesh_geometry.py 3D_prismatic_cell_compact.mph data
python3 scripts/build_data.py 3D_prismatic_cell_compact.mph data
python3 scripts/stage0_crosssection.py
python3 scripts/stage3_export_xsec.py
python3 scripts/report_dof_count.py
python3 scripts/derived_quantities.py data docs/figures
```

Two files come from the model report rather than the model file: `report_*.csv` (by `extract_comsol_report.py`) and
the report outline that `stage2_thermal_data.py` reads. Exporting the model report needs COMSOL Multiphysics 6.4; the
report itself is not included. `check_report_tables.py` compares the report's tables with the stored ones.

## Not included

- The reference model file and the COMSOL documentation the guide cites: see the Application Gallery, ID 124881, and
  <https://doc.comsol.com/>.
- The slide deck that presents the reference's results (available from the model's Application Gallery page,
  <https://www.comsol.com/model/3d-electrochemical-and-thermal-analysis-of-a-prismatic-lithium-battery-124881>), its images (`docs/pptx/`), the curves digitized from it
  (`data/digitized/`) and the scripts that extract or digitize it. Without them, Suppl. Figs. 14c, 15 and 16 cannot
  be regenerated, nor can Suppl. Table 15 and main-text Fig. 5c, whose page build also needs the run logs and the
  `docs/stage5/offset_fix1d/` tables (not included); and `stage1_tables.py`, `stage2_report.py` and `stage3_report.py` stop at their slide
  comparisons (see the table above).
- `docs/` (except the Stage-4 target table), `logs/`, `output_*` and other run outputs; the build history (the
  narrative is one folder up).
- Scripts for the remote workstation (launch, push, fetch), debugging scripts, the 3D viewer of the cell, and the
  review-page and plotting scripts that compute no reported number.
- `literature/` (papers cited in the guide's §8).
