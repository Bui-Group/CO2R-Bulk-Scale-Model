# Time and effort log

For the auditable development-time and solve-time measurements (research strategy memo of 2026-10-29, priority 2).
Record every phase as it happens: wall-clock start and end, who did it (person, or agent with model and effort),
hardware, and cost where the tool reports it. Development time and solve time are recorded separately. Human review
time counts.

| Phase | Start | End | Who | Notes |
|---|---|---|---|---|
| Folder set up (COMSOL documentation and data copied) | 2026-10-31 11:46 | 11:47 | Researcher B | |
| Domain digestion and first plan (`SPEC_PLAN.md`) | 11:50 (approx.) | 12:11 | Claude Code, Opus 5.5, in Researcher B's session | read the COMSOL documentation, the model's settings and the data; computed the expected magnitudes |
| Plan review | 12:11 | 12:30 (approx.) | Researcher B | accepted D1–D8; decided on the transfer framing and the Tuesday target |
| Transfer design, briefs, templates fetched | 12:30 | 12:40 | Claude Code, same session | `DOMAIN_BRIEF.md`, `GUIDE_BRIEF.md`, `templates/` |
| Guide writing (Stage −1) | 2026-10-31 12:40 | 13:33 (first draft) | Claude Code 2.1.314, Opus 5.5 (`claude-opus-5-5`), headless, laptop | inputs read 12:40–12:50; sources fetched and opened 12:45–13:00; guide written 13:00–13:33 (3219 lines) |
| Cold-read audit, round 1 | 2026-10-31 13:34 | 14:02 | sub-agent, Opus 5.5, effort xhigh, given only the guide and `data/` | 1661 s; 2 blockers, 10 major, 43 minor findings (`build_history/audit1_report.md`) |
| Guide revision after round 1 | 2026-10-31 14:03 | 14:10 | Claude Code, Opus 5.5 | every finding fixed (commit a8f7090); guide 3417 lines |
| Cold-read audit, round 2 | 2026-10-31 14:10 | 14:39 | new sub-agent, Opus 5.5, effort xhigh, given only the guide and `data/` | 1749 s; 0 blockers, 8 major, 37 minor (`build_history/audit2_report.md`) |
| Guide revision after round 2 | 2026-10-31 14:40 | 14:43 | Claude Code, Opus 5.5 | every finding fixed; guide 3473 lines |
| Stage −1 wrap-up (status, narrative, final report) | 2026-10-31 14:42 | 14:44 | Claude Code, Opus 5.5 | `build_history/STAGE_MINUS1_REPORT.md`; Stage −1 total 12:40–14:44 |
| Stage −1 cost (whole headless run, including both audit sub-agents) | | | | 7,602 s of API time; 44,404 output tokens; 16.6 M cache-read tokens |
| Guide review | | | Researcher B | |
| Review pass: decisions incorporated (guide §29.3, operational sections, `CLAUDE.md`, data) | 2026-10-31 15:11 | 15:34 | Claude Code, Opus 5.5 (`claude-opus-5-5`), laptop | inputs: `build_history/REVIEW_INPUTS.md`, `REVIEW_DECISIONS_2026-10-31.md`, `comsol_reference/README.md` |
| Cold-read audit, round 3 (O-26): two background launches stopped by the headless runner | 2026-10-31 15:35 | 16:44 | sub-agents, Opus 5.5, effort xhigh, given only the guide and `data/` | no report from either (15:35–15:45 and 16:28–16:34 active) |
| Cold-read audit, round 3 (O-26), foreground | 2026-10-31 16:45 | 17:02 | new sub-agent, Opus 5.5, effort xhigh, given only the guide and `data/` | 1011 s; 0 blockers, 10 major, 19 minor (`build_history/audit3_report.md`) |
| Guide revision after round 3; records (audit disposition, Stage −1 report, narrative) | 2026-10-31 17:02 | 17:11 | Claude Code, Opus 5.5, laptop | 28 findings fixed, 1 not adopted (consequences fixed); default wall-function form changed, to confirm (O-27) |
| O-27 confirmed; guide frozen (tag `guide-v1.0`, commit 7be88c4) | 2026-10-31 17:16 | 17:30 | Researcher B (confirmed by message, away from his computer); Claude Code, Opus 5.5, Researcher B's session | status text in the guide and the decision addendum written by Claude; the tag is local until Researcher B pushes |
| Stage 0 build: reading (CLAUDE.md, the guide in full, data/, docs/, literature/README) | 2026-10-31 17:30 | 17:37 | Claude Code, Opus 5.5 (`claude-opus-5-5`), effort xhigh, headless, laptop | development |
| Stage 0 build: [workstation] check, package environment, code, tests, remote scripts (development and debugging) | 17:37 | 18:01 | same | development; 5 test runs on [workstation] (31–35 s each, 2 threads), the last 540/540 |
| Stage 0 build: plots, review page, G0.8 laptop check, fixes, rerun | 18:01 | 18:10 | same | development |
| Stage 0 build: records (dialogue, narrative, §30 entry, time log), commit, STOP | 18:10 | 18:15 | same | development |
| Stage 0 gate answer: recorded; Y_O2_air relabelled; operator's G0.8 check; Stage 0 re-run; §30 pasted | 2026-10-31 18:44 | 18:49 | Claude Code, Opus 5.5, effort xhigh, headless, laptop | development (Stage 0 re-run 22 s on [workstation], solve table) |
| Stage 1 build: reading at G1.8 (comsol_reference README, fuel-inlet exports); k-ω and wall functions, LU, Newton kernel, PTC driver, pipe residual, driver, tests | 18:49 | 18:59 | same | development; 2 test runs (49 s each) |
| Stage 1 diagnosis: friction excess (face viscosity), M0×4 march, penalty; diagnostic cases; reruns | 18:59 | 19:12 | same | development; 4 Stage-1 runs and 3 test runs on [workstation] |
| Stage 1 plots, review page, inlet profiles, records, §30, commit, STOP | 19:12 | 19:20 | same | development |
| Stage 1 gate answers (items 1–5): records, Γ_pen default and provenance, harmonic face mean as a switch, Stage-1 re-run, 1D wall-resolved check, Stage-1 review and §30 | 2026-10-31 19:48 | 20:16 | Claude Code, Opus 5.5 (`claude-opus-5-5`), effort xhigh, headless, laptop + [workstation] | development; Stage-1 runs 2009, 2011 (42–43 s each) |
| Stage 2 build: 2D residual, colored sparse AD, identities (T12x16) | 20:16 | 20:30 | same | development; tests 612/612 |
| Stage 2 build: driver, post-processing, smoke runs on T12x16; diagnosis of the first-step stall (F2-4 trace update, F2-5 outlet flux); launcher (systemd units), log flushing, BLAS cap | 20:30 | 21:15 | same | development; 6 test runs (≈ 100 s each), 4 smoke runs (≈ 50 s), M0 runs 2101 (died at launch), 2102 and 2107 (stopped in their first pseudo-step) |
| Stage 2 build: M0 first-step diagnosis on the log species (F2-4 second form, F2-6, F2-6b, diagnostics, jet-velocity continuation, correction rescaling); probes 2115–2205 | 21:15 | 22:08 | Claude Code, Opus 5.5, effort xhigh, headless, laptop + [workstation] | development; stopped by the operator at 22:08 |
| Stage 2 resume (Researcher B: species in Y): F2-8, the device switches, tests; probes 2216, 2225, 2240, 2258, 2308 (devices added one at a time); M0 `:upwind1` converged 00:18 EDT | 22:11 | 00:25 (1 Nov, EDT) | same | development; tests 653–654 pass; probe 2308 solve 4114 s |
| Stage 2 production run: launcher link fix, the vanalbada jump, θ_lim ladder, the Jacobian-pattern bug, device 5, the stagnation window, the ablation paths; runs 0025, 0029, 0055, 0118, 0141, 0239, 0612, 0743 (run of record) | 00:25 EDT | 08:47 EST | same | times after 02:00 EDT are EST (the clocks went back one hour on 1 November); solve times below |
| Stage 2 plots, review page, records, §30, commit, STOP | 08:47 EST | 08:50 EST | same | development; the WSL keep-alive task deleted at 08:49 EST |
| Stage 2 gate answer recorded; Stage 3 build: lip-metric fix and Stage-2 recompute (run 0934), EDM code, G3.1 regressions | 2026-11-01 09:30 EST | 10:02 EST | Claude Code, Opus 5.5 (`claude-opus-5-5`), effort xhigh, headless, laptop + [workstation] | development; the WSL keep-alive task created 09:34 EST; tests 1270–1272 pass |
| Stage 3: first-step failures from the Burke–Schumann start (runs 0953, 1003, 1018, 1027; F2-4 map back, F3-1), diagnosis (F3-2), CFL₀ 0.01; merit diagnosis (F3-3); F3-4, F3-5; runs 1057–1431; the guide-weight polish; F3-6 | 10:02 EST | 15:40 EST | same | development; tests 1276–1282 pass; solve times below |
| Stage 3 plots, review page, records, §30, commit, STOP | 15:40 EST | 15:43 EST | same | development; no job of ours left on [workstation]; the WSL keep-alive task deleted at 15:42 EST |
| Stage 3 gate answer recorded; F3-6 corrected in the records; provenance of S2, S11, S19, S34 (a sub-agent opened the PDFs; rows checked and applied) | 2026-11-01 17:01 EST | 17:30 EST | Claude Code, Opus 5.5 (`claude-opus-5-5`), effort xhigh, headless, laptop + [workstation] | development; the WSL keep-alive task created 17:18 EST |
| Stage 4 build: the energy equation, identity (c), θ_h, run_stage4.jl, G4.7, plots and review scripts; the LU memory incident and F4-4 (UMFPACK strategy); the job memory cap; F3-5 adjusted | 17:01 EST | 2 Nov 06:55 EST | same | development; tests 1294–1297 pass; M0 converged 19:42; M0×2 converged 06:50 after three path adjustments (F3-5, F2-6, the resume start) |
| Stage 4 gate assembly (run of record 0654), plots, review page, records, §30, commit, STOP | 2 Nov 06:55 EST | 07:53 EST | same | development; the WSL keep-alive task deleted at 07:53 EST |
| Stage 4 gate answer recorded; Stage 5 (shortened, from the caches): SANDchnDoc11 Table 3 opened; the validation, agreement, mesh, peak and time tables; the figures (lab ramp); the review page; records, §30, commit, STOP | 2026-11-02 12:52 EST | 13:09 EST | Claude Code, Opus 5.5 (`claude-opus-5-5`), effort xhigh, headless, laptop (Python) + [workstation] (tests and a cache listing only) | development; no solve; tests 1297 pass |
| Stage 5 answer recorded; Stage 5b (two input variants): code behind switches (SCT/PRT_MODEL = :sensitivity, the fuel-viscosity inlet profile, F5b-1's verified reuse), the G5b regression, runs A, A1, A2, B on M0 and A, B on M0×2; tables, figure, review page, records, commit, STOP (interrupted 22:04–23:43 when the operator's window closed; the network connection dropped 19:01–19:12) | 2026-11-02 18:28 EST | 3 Nov 02:16 EST | Claude Code, Opus 5.5 (`claude-opus-5-5`), effort xhigh, headless, laptop + [workstation] | development; tests 1301–1303 pass |
| COMSOL reference re-solves: scripting, runs, diagnosis of the simplified stall | 2026-10-31 12:50 | 14:20 | Claude Code, Opus 5.5, Researcher B's session (Researcher B connected to the network at 12:50) | solve times in the table below; `comsol_reference/README.md` |
| Operator after the first build: push, v1.1 review fixes, the solver benchmark (O-24) and the `:pardiso` backend (MKL Pardiso with an a priori row swap, matching off, GMRES; tests; comparison runs on M0 and M0×2) | 2026-11-09 15:00 EST | 2026-11-11 12:10 EST | Claude Code, Opus 5.5 (`claude-opus-5-5`), Researcher B's session (interactive; the network connection dropped four times) | development; [workstation] shared with other users' jobs (load 8–13) during the benchmark; the WSL VM restarted once (10 November); runs and logs below; `build_history/solver_bench/` |
| Operator: the type stability of the residual and the AD Jacobian (profile, JET, per-line allocations; three rounds of fixes, each checked bit for bit against the old code at cached states, with the test suite; the M0 and M0×2 jumps re-timed) | 2026-11-19 14:20 EST | 15:52 EST | Claude Code, Opus 5.5 (`claude-opus-5-5`), Researcher B's session (interactive) | development; [workstation] shared with other users' jobs (load 11–16); the code change not committed (runs from a tree of 8bf9d9a plus the patch, recorded in their manifests); `build_history/typestab/` |
| Operator: the like-for-like comparison with COMSOL (Researcher B, 2026-11-20: push, COMSOL reruns, try starting from rest): push of e9d95b1–2d87239; COMSOL `original` and `refine2` re-solved alone and `original` at stol 10⁻⁶ (timestamped iterations); O-35, four runs from rest with two new path switches, set aside | 2026-11-20 14:40 EST | 16:35 EST | Claude Code, Opus 5.5 (`claude-opus-5-5`), Researcher B's session (interactive) | development; [workstation] shared with other users' jobs (load 6–10); COMSOL's first two launches failed (a scheduled task: Ctrl-C at 3 s, then no threads; launched through WMI since); `comsol_reference/logs/`, `build_history/rest/` |

## Solve times

| Run | Machine | Threads | Unknowns | Wall time | Notes |
|---|---|---|---|---|---|
| COMSOL `original` (library model as published) | [workstation] (Xeon w7-3565X), COMSOL 6.4 | 16 | 147,834 | 726 s solve (765 s total) | 209 segregated iterations; 2026-10-31 12:59 |
| COMSOL `cold` (A = 0, mixing only) | [workstation], COMSOL 6.4 | 16 (three runs sharing the machine) | 147,834 | 493 s solve | 2026-10-31 13:16 |
| COMSOL `refine2` (2× mesh) | [workstation], COMSOL 6.4 | 16 (three runs sharing the machine) | 577,194 | 2,608 s solve | 165 segregated iterations; 2026-10-31 13:13 |
| COMSOL `simplified` | [workstation], COMSOL 6.4 | 16 (shared) | ~148,000 | 1,127 s total, not converged | stalled at 300 iterations; 2026-10-31 13:18 |
| Stage 0 `s0_all_default_20261031-1801` (no solve: data, properties, meshes M0/M0×2/M0×4/M1/T12x16, checks) | [workstation], WSL, Julia 1.12.6 | 4 | none (no solve; largest layout built: M0×4, 2,251,840 at Stage 4) | 22.6 s | commit d14542a; 0 gate failures |
| Stage 0 `s0_all_default_20261031-1806` (run of record) | [workstation], WSL, Julia 1.12.6 | 4 | none | 23.1 s | commit 8737da5; 0 gate failures |
| Stage 0 `s0_all_default_20261031-1848` (re-run on the relabelled data) | [workstation], WSL, Julia 1.12.6 | 4 | none | 21.9 s | commit 2925b29; 0 gate failures |
| Stage 1 `s1_all_default_20261031-1859` (9 cases) | [workstation], WSL, Julia 1.12.6 | 4 | 61 / 121 / 241 per case | 31.0 s (most of it compilation; a case 0.01–4 s) | commit 7cc49db |
| Stage 1 `s1_all_default_20261031-1907` (17 cases) | [workstation], WSL, Julia 1.12.6 | 4 | 61 / 121 / 241 | 31.5 s | commit 3ba8403 |
| Stage 1 `s1_all_default_20261031-1908` (17 cases) | [workstation], WSL, Julia 1.12.6 | 4 | 61 / 121 / 241 | 32.6 s | commit 649c806 |
| Stage 1 `s1_all_default_20261031-1911` (17 cases; run of record) | [workstation], WSL, Julia 1.12.6 | 4 | 61 / 121 / 241 | 32.7 s | commit 68a9dae; 89 gate items, 9 fail |
| Stage 2 probe `s2_M0_probe_20261031-2308` (M0 `:upwind1`, devices 1–4) | [workstation], WSL, Julia 1.12.6 | 12 | 127,760 | 4114 s | 46 pseudo-steps (15 rejected), steady solve 2 it; commit 6f0da1a |
| Stage 2 `s2_all_default_20261101-0055` (M0 `:upwind1` re-solved) | [workstation] | 12 | 127,760 | 4198 s | bit-identical to the probe's state |
| Stage 2 `s2_all_default_20261101-0141` (M0/default, `:vanalbada`) | [workstation] | 12 | 127,760 | 1193 s | 50 pseudo-steps, steady solve 5 it (device 5) |
| Stage 2 `s2_all_default_20261101-0239` (M0×2/default; 9 M0 continuations) | [workstation] | 12 | 511,520 / 127,760 | 5752 s (M0×2); 37–937 s per continuation | M0×2: 26 pseudo-steps, steady solve 5 it, ≈ 90 s per Newton iteration |
| Stage 2 `s2_all_default_20261101-0743` (run of record; converged states reused; fbeta-off, shear-harmonic via `:upwind1`) | [workstation] | 12 | as above | 3830 s | 16 cases, 15 converged |
| Stage 2 `s2_all_postlip_20261101-0934` (every converged state reused; the lip metric recomputed) | [workstation] | 12 | as above | post-processing | 15 cases reused |
| Stage 3 `s3_all_default_20261101-0953`, `-1003`, `-1017`, `-1018`, `-1027` (M0 from the Burke–Schumann state, second order, CFL₀ 10) | [workstation] | 8–12 | 127,760 | stopped in their first pseudo-step (5–15 min each) | F2-4 back, θ_r ladder, F3-1 |
| Stage 3 `s3_all_default_20261101-1057`, `-1108` (second order, CFL₀ 0.01) | [workstation] | 6 | 127,760 | first step rejected after 27 iterations (≈ 10 min), stopped | F3-2, F3-3 |
| Stage 3 `s3_all_upwind1_20261101-1057`, `-1108`; `s3_all_upwind1-kcap_20261101-1123` (first order, CFL₀ 0.01) | [workstation] | 6 | 127,760 | 383–443 s each | stagnation after 20 steps (μ flat; F3-3, F3-4 alone) |
| Stage 3 `s3_all_upwind1_20261101-1123` (M0 `:upwind1`, F3-4 + F3-5) | [workstation] | 6 | 127,760 | 1350 s | 46 pseudo-steps, steady solve 7 it |
| Stage 3 `s3_all_default_20261101-1149` (M0 `:upwind1` reused and polished; M0/default, n64, n16) | [workstation] | 6 | 127,760 | 1511 s (M0/default 926 s; n64, n16 ≈ 160 s each) | 20 pseudo-steps from the jump, steady solve 2 it; 35 gate items, 0 FAIL |
| Stage 3 `s3_all_m0x2-upwind1_20261101-1149` (M0×2 `:upwind1` from its own Stage-2 state) | [workstation] | 6 | 511,520 | 9506 s | 49 pseudo-steps, steady solve 9 it, polish 4 it |
| Stage 3 `s3_all_m0x2-prolonged_20261101-1239` (M0×2 from the prolonged M0 state; hedge) | [workstation] | 6 | 511,520 | stopped after 40 min in its first pseudo-step | — |
| Stage 3 `s3_all_default_20261101-1431` (run of record; M0 and M0×2/upwind1 reused; M0×2/default) | [workstation] | 12 | 511,520 / 127,760 | 4151 s (M0×2/default 3358 s) | 17 pseudo-steps from the jump, steady solve 1 it; 61 gate items, 0 FAIL |
| Stage 4 `s4_all_default_20261101-1717`, `-1724` and `s4_all_upwind1_…-1717`, `-1724` (M0) | [workstation] | 6 | 140,560 | 83–100 s each, killed | UMFPACK's symmetric strategy: 67 GB (F4-4) |
| Stage 4 `s4_all_default_20261101-1826`, `s4_all_upwind1_20261101-1826` (M0) | [workstation] | 6 | 140,560 | ≈ 1,000 s each, stopped | CFL stuck at 0.23 (F3-5 too strict) |
| Stage 4 `s4_all_upwind1_20261101-1844` (M0 `:upwind1`) | [workstation] | 6 | 140,560 | 2,183 s | 21 pseudo-steps, 0 rejected, 133 Newton iterations |
| Stage 4 `s4_all_default_20261101-1844` (M0, the guide's direct second-order march) | [workstation] | 6 | 140,560 | 2,509 s, stopped | step 7 rejected after 40 iterations at CFL 12.6 |
| Stage 4 `s4_all_default_20261101-1927` (M0/default: polish and the jump) | [workstation] | 6 | 140,560 | 1,093 s (the jump 765 s) | 14 pseudo-steps, 0 rejected, 22 Newton iterations |
| Stage 4 `s4_all_b5_20261101-1923` (B5, θ_h ladder on M0) | [workstation] | 6 | 140,560 | 9,264 s (solve 9,146 s) | 9 rungs, 141 pseudo-steps, 0 rejected |
| Stage 4 `s4_all_cont_20261101-1949` (16 M0 continuations) | [workstation] | 6 | 140,560 | 14,494 s | 215–2,270 s per case, all converged |
| Stage 4 `s4_all_m0x2_20261101-1946`, `-2211` (M0×2 `:upwind1`, steps 1–11) | [workstation] | 6, 12 | 562,720 | 8,305 s, 2,970 s, stopped | 12–15 kernel iterations per step, ≈ 100 s each (6 threads) |
| Stage 4 `s4_all_m0x2p_20261101-2300` (M0×2 prolonged from M0, second order) | [workstation] | 12 | 562,720 | 7,200 s, stopped | first step rejected three times; ≈ 3 min per iteration |
| Stage 4 `s4_all_m0x2r_20261102-0105` (M0×2 `:upwind1`, step 12) | [workstation] | 20 | 562,720 | 4,270 s, stopped | four rejections at CFL 254 |
| Stage 4 `s4_all_m0x2s_20261102-0217` (M0×2 `:upwind1` steps 13–28, then M0×2/default) | [workstation] | 20 | 562,720 | 16,636 s (`:upwind1` 10,935 s; default 5,142 s) | `:upwind1` 16 steps, 2 rejected, 121 iterations; default 21 steps, 0 rejected, 30 iterations |
| Stage 4 `s4_all_b6_20261101-2353` (B6 on M0) | [workstation] | 6 | 140,560 | 1,020 s | no step accepted (six halvings) |

| Solver benchmark `scripts/diag/solver_bench.jl`, runs m0b–m0e (M0, cached Stage-4 jump states) and m0x2a–m0x2b (M0×2) | [workstation] | 12–20 | 140,560 / 562,720 | 5–30 min each (no solve) | per factorisation on M0×2: UMFPACK 92 s; Pardiso with the row swap 8–10 s (20 threads); §11.2 |
| Stage 4 `s4_all_solverM0_20261111-1031` (M0: the jump from M0/upwind1 twice, UMFPACK and `:pardiso`) | [workstation] | 20 | 140,560 | 1,183 s total; jump UMFPACK 611.4 s, `:pardiso` 365.7 s | the same path (17 pseudo-steps, 26 Newton iterations); states equal to 8.6e-12 |
| Stage 4 `s4_all_solverM0x2_20261111-1105` (M0×2: the jump from M0x2/upwind1 with `:pardiso`) | [workstation] | 20 | 562,720 | jump 1,734.8 s (the record's: 5,142 s) | the record's path (21 pseudo-steps, 30 Newton iterations); 58 s per Newton iteration against 171 s; state equal to the record's to 1.0e-11 |
| Diagnostics `scripts/diag/prof_residual.jl` (run p1), `jet_residual.jl` (runs j1, jet2), `typestab_check.jl` (rounds c1–c3: residual and Jacobian at six cached states, the old tree against the new) | [workstation] | 12 | 127,760–562,720 | 5–30 min each (no solve) | M0×2: residual 2.8 → 0.26 s, AD Jacobian 36 → 4.6 s, pattern probe 220 → 39 s; bit for bit the old code's; `build_history/typestab/` |
| Stage 4 `s4_all_typestabM0_20261119-1534` (M0: the jump from M0/upwind1, `:pardiso`, the type-stable code; tree 8bf9d9a + patch, uncommitted) | [workstation] | 20 | 140,560 | 167.9 s total; jump 91.0 s (`:pardiso` before: 365.7 s) | the same path (17 pseudo-steps, 26 Newton iterations); state equal to run solverM0's and to the record's to 1.3e-11 |
| Stage 4 `s4_all_typestabM0x2_20261119-1537` (M0×2: the jump from M0x2/upwind1, as above) | [workstation] | 20 | 562,720 | 678.3 s total; jump 539.4 s (`:pardiso` before: 1,734.8 s; the record's: 5,142 s) | the record's path (21 pseudo-steps, 30 Newton iterations); 18 s per Newton iteration; state equal to the record's to 1.6e-11 |
| COMSOL `original_rerun` (the library model as published, alone) | [workstation], COMSOL 6.4 | 16 (other users' jobs on ≈ 8 cores) | 147,834 | 794.7 s solve | 213 segregated iterations (209 on 31 Oct); 2026-11-20 15:04; iterations timestamped (`comsol_reference/logs/original_rerun_stamps.csv`) |
| COMSOL `refine2_rerun` (2× mesh, alone) | [workstation], COMSOL 6.4 | 16 (as above) | 577,194 | 2,389.9 s solve | 167 segregated iterations (165 on 31 Oct, 2,608 s with three runs sharing the machine); 2026-11-20 15:18 |
| COMSOL `original_tight` (stol 10⁻⁶, at most 3,000 iterations) | [workstation], COMSOL 6.4 | 16 | 147,834 | stopped at 1,742 s (504 iterations) | max group estimate ≤ 10⁻³ at iteration 209 (794 s), ≤ 10⁻⁴ at 229 (858 s); the turbulence group then flat at ≈ 2×10⁻⁵ from iteration ≈ 300 (the others ≈ 10⁻⁶); `refine2_tight` not started |
| Stage 4 `s4_all_restM0_20261120-1527`, `-1556`, `-1605`, `-1620` (M0 from rest, O-35: `DTAU_INFLOW`; + `INLET_RAMP`; + start `coflow`; + start `coflow-k0`) | [workstation] | 4 | 140,560 | 6–13 min each (1527, 1620 stopped) | no pseudo-step accepted in any; `build_history/rest/`; guide O-35 |

## Time to solution (states of record, Stages 2–4; Stage-3 gate answer)

All on [workstation] (Intel Xeon w7-3565X, 32 cores; WSL2, Julia 1.12.6, UMFPACK). **Productive time** is the chain of runs that
produced a state, from the previous stage's converged state, with each cached state's *original* solve time (a reused state's
≈ 0 s is not counted); "from scratch" adds the chains of the earlier stages. **Exploratory time** (failed, stopped and
diagnostic runs, and duplicate re-solves) is totalled separately; for a stopped run whose log has no exit line, the duration is
the stop time recorded in `build_history/BUILD_DIALOGUE.md` where it was recorded, else the log's last write (a lower bound,
marked ≥). Continuations and ablations are other converged states, listed apart. COMSOL's timings (table above) used 16
threads with three runs sharing the machine (`original` 726 s converged; `refine2` 2,608 s converged; `simplified` stalled after
1,127 s).

| Stage | State | Chain (threads) | Productive (s) | From scratch (s) |
|---|---|---|---|---|
| 2 (cold, species in Y) | M0/default | `:upwind1` probe 2308 (12) 4,114 + `:vanalbada` run 0141 (12) 1,193 | 5,307 | 5,307 |
| 2 | M0×2/default | prolonged from M0/default; run 0239 (12) 5,752 | 5,752 | 11,059 |
| 3 (EDM, frozen T) | M0/default | `:upwind1` run 1123 (6) 1,350 + polish run 1149 (6) 48 + the jump, run 1149 (6) 926 | 2,324 | 7,631 |
| 3 | M0×2/default | `:upwind1` run m0x2-upwind1 1149 (6) 9,506 + polish run 1431 (12) 66 + the jump, run 1431 (12) 3,358 | 12,930 | 23,989 |
| 4 (full model) | M0/default | `:upwind1` from the Stage-3 `:upwind1` state, run upwind1 1844 (6) 2,183 + polish run 1927 (6) 24 + the jump, run 1927 (6) 765 | 2,972 | 10,603 |
| 4 | M0/default by θ_h (B5, a second path to the same state) | run b5 1923 (6) 9,146 from the Stage-3 M0 state at T₀ | 9,146 | (16,777) |
| 4 | M0×2/default | `:upwind1` from the Stage-3 M0×2 `:upwind1` state: run m0x2 1946 (6) 8,305 (steps 1–10, two rejections) + run m0x2 2211 (12) 2,970 (step 11, two rejections) + run m0x2r 0105 (20) 4,270 (step 12, four rejections) + run m0x2s 0217 (20) 10,935 (steps 13–28, steady solve) + the jump, run m0x2s 0217 (20) 5,142 | 31,622 | 55,611 |
| 5b (variants) | M0/exp-inputs (A) | from M0/default (Stage 4): run s5bA 1850 (8) 967; its inlet profile from run s1_all_mufuel 1842 (4) 55 | 1,022 | 11,625 |
| 5b | M0/coflow-air (A1) | from M0/default: run s5bA12 1914 (6) 1,856 (50 pseudo-steps, then the steady solve) | 1,856 | 12,459 |
| 5b | M0/mu-fuel (A2) | from M0/default: run s5bA12 1914 (6) 860; the inlet profile as A | 915 | 11,518 |
| 5b | M0/exp-inputs-sct07 (B) | from M0/default: run s5bB 1857 (8) 1,464; the inlet profile as A | 1,519 | 12,122 |
| 5b | M0×2/exp-inputs (A) | from M0×2/default (Stage 4): run s5bm0x2A 1913 (8) 6,218 (the reuse of M0×2/upwind1 and default before it: 1,512); the inlet profile as on M0 | 6,273 | 61,884 |
| 5b | M0×2/exp-inputs-sct07 (B) | from M0×2/default (the record's state, re-solved identically by run s5bm0x2B 2123): run s5bm0x2B2 2354 (20) 7,420 (its first attempt, OOM-killed, is exploratory); the inlet profile as on M0 | 7,475 | 63,086 |

| Stage | Exploratory runs | Time (s) |
|---|---|---|
| 2 | probes 2115–2258 (≥ 4,256), runs 2102 (≥ 52), 2107 (≥ 312), 0025 (≥ 58), 0029 (≥ 1,552), 0055 (the `:upwind1` re-solve, a duplicate: ≥ 4,957), 0118 (≥ 1,296), the rest of run 0141 (2,100) | ≥ 14,583 |
| 2 | continuations and ablations (runs 0239 beyond M0×2, 0612, 0743) | 16,125 |
| 3 | runs 0953 (480), 1003 (627), 1017 (26), 1018 (≈ 540), 1027 (≈ 450), 1057 second order (≈ 610), 1108 second order (≈ 880), 1057 and 1108 first order (445, 435), 1123 F3-4 alone (433), 1148 (73), m0x2-prolonged (≈ 2,530); diagnostics (≈ 1,400) | ≈ 8,930 |
| 3 | continuations n64, n16 (≈ 320) | ≈ 320 |
| 4 | runs 1717 (≥ 98, ≥ 83) and 1724 (≥ 100, ≥ 85): the LU memory incident (F4-4); runs 1826 (≥ 1,000, ≥ 999): F3-5 too strict; run 1844 default, the guide's direct second-order march (≥ 2,509); B6 run 2159 (≥ 577, stopped); B6 rerun 2353 (1,020, no step accepted, reported); the prolonged M0×2 path, run m0x2p 2300 (7,200 to its stop at 01:00); diagnostics `lu_s4` (≈ 600 and 702), `umf_s4` (489), `hot_lip_s4` (18, 2 × 20), `fail_s4` (2 × 30), `stall_s4` (≈ 480), `merit_s4` (≈ 60); the M0-only gate assemblies that stopped on driver bugs or were superseded, runs finalM0 0424 (≈ 40), 0426 (3,120), 0520 (3,060), 0613 (2,340, stopped) | ≈ 24,700 |
| 4 | continuations and ablations (run cont 1949: n64, ε_up, ε_lim, Γ_pen, props-comsol, diff-scale, enthalpy-diffusion-off, visc-diss-off, tau-beta0, chiw-shat, prt-const, sct-const, rate-reg-damp, tke-off, wf-log, fbeta-off) | 14,494 (6 threads; 215–2,270 per case) |
| 5b | run s5bB 1856 (stopped at start-up: a mistyped commit id, ≈ 60); the G5b regression of the defaults (8 threads, 838); the reuse and gate overhead of each variant run (run time minus case time: 441, 474, 541 for the M0 runs, 1,512 for M0×2 A); run s5bm0x2B 2123 (16 threads, 6,480 to its OOM kill: the M0×2/default re-solve 4,867, a path-independence check of the record, then B's first ≈ 1,080); run s5bm0x2B2 2348 (stopped after 5 min: a missing numerics override, ≈ 300) | ≈ 10,650 |

## Solve speed against COMSOL on the same mesh (operator's note of 2026-11-03, moved here 2026-11-09)

M0 has the reference's cell counts and gradings (from its exported nodes); M0×2 is COMSOL's `refine2`.

| | COMSOL `refine2` | Ours, M0×2 |
|---|---|---|
| Unknowns | 577,194 DOF (51,200 quads) | 562,720 |
| Solver | segregated, 4 groups, PARDISO in each; 165 iterations | fully coupled Newton, exact AD Jacobian (94–139 colours on M0×2), UMFPACK, pseudo-transient continuation |
| Stops at | error estimate ≈ 10⁻³ | relative residual ≈ 10⁻¹⁰ |
| Time, memory | 2,608 s (43 min, shared machine), 6.9 GB | 31,622 s (8.8 h) on the path from Stage 3; the second-order jump alone 5,142 s; up to ≈ 45 GB |

Cause: the linear algebra and the path, not the mesh. One LU of all 11 fields per Newton iteration (≈ 73 s of a 90 s
iteration on M0×2 at Stage 2, 1.3×10⁹ factor nonzeros; ≈ 100–170 s per iteration at Stage 4) against four small PARDISO
solves; UMFPACK factors mostly serially (threads help only inside BLAS), PARDISO in parallel; and the march spent hours on
rejected steps near the lip. The two stopping criteria differ by seven orders of magnitude, so the times are not a like-for-like
comparison.

**Update, 11 November (O-24 answered):** with the `:pardiso` backend (§11.2: MKL Pardiso with an a priori row swap) one
factorisation on M0×2 takes 8–10 s instead of 92 s, and the second-order jump took 1,735 s instead of 5,142 s on the same path
to the same state (run `s4_all_solverM0x2_20261111-1105`). A Newton iteration is now ≈ 58 s, of which the colored AD Jacobian
is ≈ 40 s and the residual evaluations most of the rest (narrower AD chunks made the Jacobian slower, 45–49 s: bench run m0x2c). The whole M0×2 chain from Stage 3 has not been re-run with it, so
no total is claimed.

**Update, 19 November (type stability):** the residual and the AD Jacobian were compiled with runtime dispatch (abstract field
types in the problem struct and a few closures; guide §11.2). Fixed without changing an operation (bit for bit at six cached
states): on M0×2 a residual takes 0.26 s instead of 2.8 s and the Jacobian 4.6 s instead of 36 s, and the second-order jump
took 539 s instead of 1,735 s (M0: 91 s instead of 366 s) on the same paths to the same states. A Newton iteration on M0×2 is
now ≈ 18 s, the Pardiso factorisation the largest part. The comparison with COMSOL is still not like for like: COMSOL's times
are one run from rest (u = 0, air) on the chamfered lip to its error estimate ≈ 10⁻³, on a shared machine; ours are the last
step of a chain of converged states (Stages 2–4, first order, then the jump) on the square lip to a relative residual ≈ 10⁻¹⁰,
and our march does not start from rest (B6, O-35). On the square lip COMSOL did not converge (`simplified` stalled,
`simplified_refine2` crashed). No chain total with the new code is claimed.

**Update, 20 November (COMSOL alone, and from rest):** re-solved alone on 16 cores (other users' jobs on ≈ 8 of the 32),
COMSOL took 795 s on `original` (213 segregated iterations) and 2,390 s on `refine2` (167). With stol 10⁻⁶ on `original` its
largest group error estimate fell below 10⁻³ at iteration 209 (794 s) and below 10⁻⁴ at 229 (858 s), and then its turbulence
group stayed at ≈ 2×10⁻⁵ for 200 iterations while the other groups were at ≈ 10⁻⁶: COMSOL's segregated solver does not converge
its own model past ≈ 2×10⁻⁵ (stopped after 504 iterations). Our march from COMSOL's state at rest (O-35) did not accept a first
pseudo-step in four tries, each device removing one stiff spot and exposing the next (guide O-35); the like-for-like time is
taken from inputs instead (pending).

**Update, 21 November (the chain from the inputs; a starter without the guard):** the stage chain rerun from the inputs with the current code, in a tree with empty output folders (`runs/chain_s2.toml`, `chain_s3.toml`, `chain_s4.toml`, `scripts/remote/chain.sh`; 16 threads, three single-core jobs of other users on the machine, and from 11:39 to 12:14 a 4-thread job of ours beside it). The first launch (11:17) failed at Stage 2: F2-6 as adjusted at Stage 4 (commit 39f1f46: the per-cell factors also from the rejected iterate) had changed the Stage-2 path (2,206 cells reduced at the first rejection against the record's 1,268; the march stagnated at CFL ≈ 2–6), unseen because every later run reused the cached Stage-2 states. `LOCAL_DTAU = :factors_start` restores the earlier rule; the relaunch (11:31) follows the record's Stage-2 path step for step. Solve times so far: Stage 2 M0 `:upwind1` 580.7 s (the record's 4,114 s), M0 default 138.5 s, M0×2 default 671.9 s; Stage 3 M0 `:upwind1` 305.9 s, default 84.9 s. `PTC_STEP = :linear_clip` (one linearised step per pseudo-step, limited cell by cell, no rejection): six runs from rest on M0, none to a state (guide, O-35). Tests 1337/1337 (`build_history/tests/test_20261121-linclip2.log`).

**Update, 23 November (the chain's totals; from rest by block sweeps):** the chain from the inputs finished (logs `build_history/chain/`; 16 threads, small trials of ours beside it during Stages 3 and 4). Solve times, M0: Stage 2 580.7 + 138.5 s, Stage 3 305.9 + 84.9 s, Stage 4 289.4 + 91.4 s (first order, then second order, each), 1,491 s in all against COMSOL's 795 s on `original`. M0×2: Stage 2 671.9 s (started from M0's Stage-2 state, so the 719 s of M0's Stage 2 count), Stage 3 1,476.7 + 424.9 s, Stage 4 1,498.7 + 555.9 s, 5,347 s in all against COMSOL's 2,390 s on `refine2`. Final states equal to the record's within 1.1×10⁻¹¹ (M0) and 1.5×10⁻¹¹ (M0×2). Not like for like in two ways that pull in opposite directions: ours is three models solved in turn (cold flow, mixing, flame), each to ≈ 10⁻¹⁰, and COMSOL's is one solve from rest to ≈ 10⁻³. From rest (`PTC_STEP = :segregated`, guide O-35): 143 block sweeps from `coflow-k0` (858 s), the coupled first-order march from there (244.4 s) and the second-order jump (81.3 s) reach the record's M0 state (1.2×10⁻¹¹) in 1,184 s. Caveats: the hand-over was a second run from a saved sweep; the start has §7.3's k₀, ω₀ and the coflow's composition, not COMSOL's air and its default k, ω; M0 only; a sweep builds four Jacobians (≈ 6 s; COMSOL 3.7 s per segregated iteration). Tests 1356/1356 (`build_history/tests/test_20261123-seg5.log`).

**Update, 23–24 November (from rest in one run; M0×2 through M0):** the hand-over from the block sweeps to the coupled march now happens inside the march (guide O-35 and the `PTC_STEP` row; run files `runs/stage4_rest_one_*.toml`, `runs/stage4_rest_seq_m0x2_t.toml`; logs `build_history/rest_one/`). All times are solve times on 16 threads from the state at rest with the coflow's composition (`coflow-k0`), to states equal to the record's within 2×10⁻¹¹.

| Route | Legs | Total | COMSOL alone, 16 cores | The chain from inputs |
|---|---|---|---|---|
| M0, coupled march from CFL 1 (run s4_all_restoneM0js200t_20261123-2204) | sweeps and first-order march 443.5 s (79 sweeps 239 s, march 197 s), jump 81.6 s | **525 s** | 795 s (`original`) | 1,491 s |
| M0, Pardiso blocks, coupled march from the sweeps' CFL (run s4_all_restoneM0js200h200_20261123-2316; an 8-thread job beside it) | 340.8 s (77 sweeps 183 s, march 140 s), jump 91.4 s | **432 s** | 795 s | 1,491 s |
| M0×2 through M0, one run, nothing reused, alone on the machine (run s4_all_restseqM0x2t_20261124-0036) | M0 from rest, first order 312.2 s; prolonged to M0×2, 10 sweeps and the first-order march 481.3 s; second-order jump 516.3 s | **1,310 s** | 2,390 s (`refine2`) | 5,347 s |

The whole job of the last row took 1,423 s of wall time (compilation, the Jacobian patterns, the gates and the exports included). Caveats: (1) the start has the coflow's 10⁻⁵ seeds and §7.3's k₀, ω₀ in every cell; from the reference's composition (air, no seeds in the interior) the sweeps did not converge (two runs). (2) M0×2 is reached through M0 (grid sequencing), which COMSOL's run did not use; from rest directly on M0×2 the sweeps ran away beside the coflow inlet and the run was stopped. (3) In the 432 s and 1,310 s routes the M0 first-order state, an intermediate, keeps two traces inside the pipe at 4×10⁻¹⁹ instead of 10⁻²⁰ (guide O-35 (b)); the states after it are at the record's standard. (4) COMSOL's solve stops at its error estimate ≈ 10⁻³ on the chamfered lip; ours end at a relative residual ≈ 10⁻¹⁰ on the square lip. Other runs of the two days (ceiling 50 with a return to the sweeps: 1,122 s; the hand-over scan; the failed M0×2 legs) are in the guide's O-35. Tests 1365/1365 (`build_history/tests/test_20261124-one11.log`).

**Update, 24 November (from the reference's own initial state):** the start from air at rest (Y_O2 = 0.21, the other solved species at Y_trace, the seeds entering only through the coflow inlet, k_cf and ω_cf everywhere: the reference's initial state, register row M24) now reaches the record's states, after four faults of the sweeps were found and fixed (guide O-35; settings `seg_diag`, `seg_chord`, `seg_scale`, `seg_bounds`, off by default so that the rows above reproduce). Solve times on 16 threads; the machine was shared with 11 to 12 single-thread jobs of another user throughout (64 logical cores), and the first row also with our own test suite for 3 minutes, so these are not times alone on the machine.

| Route from air at rest | Legs | Total | COMSOL alone, 16 cores |
|---|---|---|---|
| M0, the four settings, Pardiso blocks, coupled march from CFL 1 (run s4_all_restoneM0air200b_20261124-1617) | sweeps and first-order march 544.2 s (109 sweeps ≈ 246 s, march ≈ 289 s), jump 87.2 s | **631 s** | 795 s (`original`) |
| M0, the same with the coupled march from the sweeps' CFL of 200 (run s4_all_restoneM0air200bh_20261124-1629) | 478.6 s (109 sweeps ≈ 246 s, march ≈ 224 s), jump 86.4 s | **565 s** | 795 s |
| M0×2 directly, without M0 (run s4_all_restoneM0x2air1000p_20261124-1432; another M0×2 run of ours beside it for its first 28 minutes) | 4,103 s (122 sweeps and 39 coupled steps, one return to the sweeps), jump 537.5 s | **4,641 s** | 2,390 s (`refine2`) |

No sweep and no coupled step was rejected in the two M0 rows, and every state of theirs, the first-order ones included, is polished to the record's standard (≤ 10⁻¹¹) and equals the record's within 1.3×10⁻¹¹; the M0×2 states equal the record's within 2.0×10⁻¹¹. The whole jobs took 694 s, 628 s and 4,751 s of wall time. What this changes in the caveats of the update above: (1) is answered on M0 (the reference's composition, without seeds in the interior, at 0.71 to 0.79 of the reference's time, on a shared machine); (2) is answered as feasible but not as fast: M0×2 directly from air converges at 1.9 times the reference's time, and the route through M0 (1,310 s, from the coflow's composition) stays the fast one and has not been rerun from air. (4) stands: the reference stops at its error estimate ≈ 10⁻³ on the chamfered lip, ours at ≈ 10⁻¹⁰ on the square lip. Also not done: a time alone on the machine; the reference's default k and ω (ours are k_cf, ω_cf, a stand-in, B6). Earlier runs of the day (two that converged with two of the four settings at 12 threads; one that stalled at 6,000 K in the fuel inlet's wall cell; two M0×2 runs stopped) are in the guide's O-35. Tests 1395/1395 (`build_history/tests/test_20261124-air9.log`).

**Update, 24 November, evening (the same routes alone on the machine):** the two M0 rows above rerun, and the route through M0 run from air for the first time (`runs/stage4_rest_seq_m0x2_air.toml`: `runs/stage4_rest_seq_m0x2_t.toml` with the start `air` and the four settings on both meshes), one after the other with nothing else running (no other user's job at any launch; `build_history/rest_air_idle/`, commit 7a78617). 16 threads, nothing reused.

| Route from air at rest, alone on the machine | Legs | Total | COMSOL alone, 16 cores |
|---|---|---|---|
| M0, coupled march from CFL 1 (run s4_all_restoneM0air200b_20261124-1941) | sweeps and first-order march 471.4 s, jump 80.3 s | **552 s** | 795 s (`original`) |
| M0, coupled march from the sweeps' CFL of 200 (run s4_all_restoneM0air200bh_20261124-1932) | 428.8 s, jump 79.4 s | **508 s** | 795 s |
| M0×2 through M0 (run s4_all_restseqM0x2air_20261124-1951) | M0 from air, first order 427.5 s; prolonged to M0×2, 10 sweeps and the first-order march 495.9 s; second-order jump 511.1 s | **1,434 s** | 2,390 s (`refine2`) |

No sweep and no coupled step was rejected in any of the three runs (the M0 legs: hand-over at sweep 109 as in the afternoon; the M0×2 leg: hand-over at sweep 10 at a merit of 0.021, then 33 coupled steps). The states equal the record's within 1.2×10⁻¹¹ (M0) and 1.5×10⁻¹¹ (M0×2); the gate FAILs are the record's lip items (B4, G4.6). The whole jobs took 568 s, 602 s and 1,549 s of wall time. So from the reference's own initial state and alone on the machine the solve takes 0.64 to 0.69 of the reference's time on M0 and 0.60 on M0×2. The route through M0 costs 124 s more from air than from the coflow's composition (1,310 s), all of it in the M0 leg (427.5 s against 312.2 s). Standing caveats: M0×2 is reached through M0, which the reference's run did not use; the tolerance and the lip differ (ours ≈ 10⁻¹⁰ on the square lip, the reference's ≈ 10⁻³ on the chamfered lip); k and ω of the initial state are k_cf, ω_cf, a stand-in for the reference's defaults (B6); one run each.
