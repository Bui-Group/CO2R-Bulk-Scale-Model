# Syngas burner transfer model: implementation guide, build record and code

The second transfer model of the manuscript: a steady, two-dimensional axisymmetric model of a turbulent
syngas jet flame (the Sandia/ETH Zürich CO/H₂/N₂ flame A), built in Julia from an implementation guide,
verified against COMSOL re-solves of the COMSOL Application Library model "Syngas Combustion in a
Round-Jet Burner" (`round_jet_burner`, Application Gallery ID 14881) and validated against the flame A
measurements. Researcher B was the operator of the build. The build agent ran headless, one session per
stage; Claude Code in Researcher B's session relayed the gate reports and answers (the "operator" in the
records).

## Files

| File | Manuscript section | Contents | Source |
|---|---|---|---|
| `SYNGAS_JET_FLAME_IMPLEMENTATION_GUIDE.md` (508 kB) | Results: *Transfer of the staged workflow to other systems*, Table 1, Figs. 4–5; Methods: *Syngas burner model*, *Solve-time benchmarking*; Supplementary Note 12; Supplementary Tables 12 (guide components, "Flame" column) and 13 (the three models) | The implementation guide, version 1.2 (29 November 2026), as it stands after the post-build solver work: about 84,000 words in 30 sections. Version 1.0 (about 56,000 words) was frozen before any model code ran; version 1.1 (2 November 2026, about 78,000 words) folded in what the build found; version 1.2 adds the linear-solver, type-stability and start-from-rest work behind the solve times of Methods and Supplementary Note 12, and the Wilcox 2006 k–ω switch. §4 holds the governing equations, §19 the verification and validation targets, §22 the open decisions, §24–§28 what "the same model" means, §29 the decisions taken at the gates, §30 the stage status. | flame model repository (`Syngas Combustion for Manuscript`), branch `master`, commit `04ff375` (29 Nov 2026), which is also the guide's last change. Version 1.0 is tagged `guide-v1.0` there. |
| `BUILD_DIALOGUE.md` (129 kB) | Supplementary Note 12 (stages, gates, input variants) | The living build log of Stages 0–5 and 5b, kept by the build agent: every operator message verbatim, the errors hit and how each was fixed, and every finding against the guide (F0-1 … F5b-5) with the section and the choice taken. The build ran against version 1.0 of the guide, so the section numbers and findings here refer to that version, which is not included here. The counterpart of the CO₂R builds' `BUILD_DIALOGUE.md`. | same repository, `master`, `04ff375` (`build_history/BUILD_DIALOGUE.md`; last changed in `9a2a4fc`, 3 Nov 2026) |
| `BUILD_NARRATIVE.md` (54 kB) | Supplementary Note 12; Methods: *Solve-time benchmarking* | The summary record: Stage −1 (the guide's writing and its three cold-read audits), the review pass, Stages 0–5b, and two post-build entries (the linear solver, 9–11 November; type stability, 19 November). The start-from-rest solver work of 20–24 November and the Wilcox 2006 run are recorded in the guide (O-35, §30) and in `code/TIMELOG.md`, not here. | same repository, `master`, `04ff375` (`build_history/BUILD_NARRATIVE.md`; last changed in `e9d95b1`, 20 Nov 2026) |
| `code/` (62 MB) | Supplementary Note 12; Supplementary Tables 16–20 | The Julia package, its tests, the stage drivers and run files, the scripts that compute the reported numbers, the build's time log, the COMSOL scripts and exports of the reference re-solves, and the input data. `code/README_CODE.md` explains how to install and run it, which script gives which number, and which inputs are not included. | same repository, `master`, `5096c3e` (11 Dec 2026) |

The guide, the dialogue and the narrative are unchanged between `04ff375` and `5096c3e`, the commit of `code/`.

The guide and the build records were lightly edited for release: names, machine and account details were removed
or replaced (Researcher A, Researcher B), and some passages were reworded.

Paths such as `src/`, `scripts/`, `data/`, `runs/` and `plots/` in the guide and the records name folders of the
model's repository; a curated copy of them, with part of `comsol_reference/` and `docs/`, is in `code/`. Its
`build_history/` folder and the briefs the guide cites (`DOMAIN_BRIEF.md`, `GUIDE_BRIEF.md`, `CLAUDE.md`) are not
included.

## Not included (third-party material)

- The reference model and its documentation: COMSOL Application Gallery, Application ID 14881,
  <https://www.comsol.com/model/syngas-combustion-in-a-round-jet-burner-14881> (model file
  `round_jet_burner.mph` and its PDF documentation, `models.cfd.round_jet_burner.pdf`).
- The COMSOL 6.4 documentation the guide cites (page numbers in §4 and §22): available from
  <https://doc.comsol.com/>.
- The primary papers and the NASA thermodynamic coefficients report: cited in the guide's §8.

The flame A measurements come from the TNF Workshop, Sandia/ETH-Zürich CO/H₂/N₂ flame data, release 1.1:
documentation <https://tnfworkshop.org/wp-content/uploads/2019/02/SANDchnDoc11.pdf>, scalar statistics
<https://tnfworkshop.org/wp-content/uploads/2019/02/SANDchnAY.zip>, LDV statistics
<https://tnfworkshop.org/wp-content/uploads/2019/02/SANDchnAV.zip>. The CSV copies in `code/data/flameA/` were
converted from these archives by `code/scripts/convert_tnf.py`; they keep the terms of the data release.

## License

The code in `code/` (the Julia, Python, shell and batch files and the COMSOL Java template, with their project and
run files) is released under the
MIT License. The guide, the dialogue, the narrative, the README files and the data files we made are released
under CC BY 4.0. So are the exports of our COMSOL re-solves (`code/comsol_reference/exports/`), which are our
computed results; the model they come from, the Application Library model `round_jet_burner`, is not covered.
The flame A measurements, content taken from the COMSOL reference model or its documentation,
and excerpts from published papers are not covered and keep their own terms. See `LICENSE` at the top of this
repository.
