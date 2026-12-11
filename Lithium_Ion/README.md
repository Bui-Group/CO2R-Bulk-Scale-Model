# Lithium-ion transfer model: implementation guide, build record and code

The first transfer model of the manuscript: a time-dependent, three-dimensional model of a prismatic
lithium-ion cell with two wound jelly rolls, built in Julia from an implementation guide and verified
against the COMSOL Application Gallery model "3D Electrochemical and Thermal Analysis of a Prismatic
Lithium Battery" (Application ID 124881). Researcher A was the operator of the build.

## Files

| File | Manuscript section | Contents | Source |
|---|---|---|---|
| `LI_ION_3D_IMPLEMENTATION_GUIDE.md` (306 kB) | Results: *Transfer of the staged workflow to other systems*, Table 1, Figs. 4–5; Methods: *Lithium-ion battery model*; Supplementary Note 11; Supplementary Tables 12 (guide components, "Lithium-ion" column) and 13 (the three models) | The implementation guide as it stood at the end of the build: 30 sections, about 49,000 words (the guide as first written had 29 sections and about 42,000 words). Its §4 holds the governing equations that Supplementary Note 11 does not restate; §19 the verification targets T1–T16; §22 the ambiguities; §29 the decisions; §30 the stage status and gate results. An earlier state of this file (commit `7b46afa`, without the Stage-4 results now in §30) was the structural exemplar given to the flame guide's writer. | Li-ion model repository (`3D-Li-Ion-Jelly-Roll`), branch `main`, commit `29016ae` (11 Dec 2026), which merges the Stage-4 records of 13 Oct 2026 into the state of 16 Oct (`7b46afa`); last change to the guide in that commit. |
| `BUILD_NARRATIVE.md` (86 kB) | Supplementary Note 11 (stages, decisions and who made them, gate status, what the build found in the reference, solve time) | The build record kept by the agents during the build: the inputs and what each yielded, every decision with who made it, the assumptions and ambiguities, the primary sources, and per stage what it took, what failed and the fix (Stages 0–5, including the `stage4`, `speed`, `fix1d` and `t13` work, all merged into `main`). It plays the role of the CO₂R builds' `BUILD_DIALOGUE.md`; it is a curated record, not a transcript. | same repository, `main`, `29016ae` (`build_history/BUILD_NARRATIVE.md`) |
| `code/` (3.7 MB) | Supplementary Note 11; Supplementary Tables 14 and 15 | The Julia package, its tests, the stage drivers, the scripts that compute the reported numbers, the scripts that read the reference model file, and the input data. `code/README_CODE.md` explains how to install and run it, which script gives which number, and which inputs are not included. | same repository, `main`, `29016ae` |

The guide and the build records were lightly edited for release: names, machine and account details were removed
or replaced (Researcher A, Researcher B), and some passages were reworded.

Paths such as `src/`, `scripts/` and `data/` in the guide and the narrative name folders of the model's
repository; a curated copy of them is in `code/`. Its `docs/` (except the Stage-4 target table), `logs/` and
`build_history/` folders, and the
files `setup_session.md`, `dialog.md` and `battery_build_log.md` that the narrative mentions, are not included.

## Not included (third-party material)

- The reference model file: COMSOL Application Gallery, Application ID
  124881, <https://www.comsol.com/model/3d-electrochemical-and-thermal-analysis-of-a-prismatic-lithium-battery-124881>.
  Stage 5 runs on the reference's own mesh, which `code/scripts/stage5_export_mesh.py` writes from the model file
  (see `code/README_CODE.md`).
- The COMSOL 6.4 documentation cited by the guide: the user's guide and application notes listed, with
  their URLs at <https://doc.comsol.com/>, in the guide's §24.2.
- The slide deck that presents the reference's results (`prismatic_li_battery_3D.pptx` in the guide and
  narrative; available from the model's page, <https://www.comsol.com/model/3d-electrochemical-and-thermal-analysis-of-a-prismatic-lithium-battery-124881>), and the curves digitized from it.
- The primary papers: cited with DOIs in the guide's §8 and the narrative's §5.

## License

The code in `code/` (the Julia and Python files and the HTML template of the results page, with `Project.toml` and
`Manifest.toml`) is released under the MIT License. The guide, the narrative, the README files and the data files are
released under CC BY 4.0. Content taken from the COMSOL reference model or its documentation (which includes most of
`code/data/`, as `LICENSE` lists), and excerpts from published papers, are not covered and keep their own terms. See
`LICENSE` at the top of this repository.
