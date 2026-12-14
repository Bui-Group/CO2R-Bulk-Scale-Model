# Source data for the main figures

These workbooks hold the numbers behind every plotted panel of the main figures. Each sheet covers one panel. Its first rows say what the panel shows, give the quantity and unit of every column and say where each column comes from. The values follow, as the figure plots them: after the unit conversions, filtering and interpolation of the figure script, and before any styling.

Figs. 1 and 4 are schematics and Table 1 is a text table, so they have no source data. The small plots inside Fig. 3 are schematic, except the Case 4 symptom axis.

## Files and sheets

| File | Sheet | Panel |
|---|---|---|
| `Source_Data_Fig2.xlsx` | `Fig. 2a` | CO partial current density after each build stage, with the experimental CO data |
| | `Fig. 2b` | Stage-5 CO and H2 partial current densities of one build, COMSOL reference and experiment |
| | `Fig. 2c` | CO2(aq) across the catalyst layer at five potentials, one build against COMSOL |
| | `Fig. 2d` | Range over nine builds of the deviation of i_CO and i_H2 from COMSOL, with each build's deviation |
| `Source_Data_Fig3.xlsx` | `Fig. 3` | Table content of the planted-error figure, and the two values on the Case 4 symptom axis |
| `Source_Data_Fig5.xlsx` | `Fig. 5a` | Lithium-ion cell temperature at 6,120 s at the drawn mesh nodes |
| | `Fig. 5b` | Cell voltage over the 1C cycle, Julia against COMSOL, and the deviation strip |
| | `Fig. 5c` | Five voltage-curve targets as deviation over tolerance |
| | `Fig. 5d` | Flame temperature and mixture-fraction field, and the Z = 0.295 contour |
| | `Fig. 5e` | Centerline temperature: Julia, COMSOL and flame A, with the deviation strip and its budget |
| | `Fig. 5f` | Flame length of four model variants and the measured length |

In sheets with several blocks of columns, the blocks sit side by side, separated by one empty column, and each block has its own number of rows.

## Provenance by panel

Paths are relative to this folder. The Julia series of Fig. 5 come from run outputs and a results page that are not in this repository; here they exist only in these workbooks.

- **Fig. 2a.** Julia build `co2r_v7_2`, polarization output of Stages 1–5 and the fit step (`../Builds/Human_in_the_loop/co2r_v7_2/`). Experimental data from Romiluyi et al. (2023), as in Supplementary Table 3.
- **Fig. 2b.** Julia build `co2r_v7_2`, Stage 5. COMSOL reference: the authors' COMSOL model at the same fitted kinetics (`../COMSOL_Reference/JuliaCheck_07_08_26_exports/CDs.txt`). Experimental data from Romiluyi et al. (2023).
- **Fig. 2c.** Julia build `co2r_v7_2`, Stage-5 liquid profiles, interpolated in potential to the five plotted potentials. COMSOL reference: `cCO2aq.txt` from the same export folder, at solved potentials.
- **Fig. 2d.** All nine Stage-5 builds in `../Builds/`, interpolated onto the 44 COMSOL potentials inside the Julia window, against `CDs.txt`.
- **Fig. 3.** Text of the figure. The Case 4 values (0.243 and 7.7 cm² s⁻¹) are from Supplementary Note 6. The other quantities are cited to Supplementary Notes 6 and 7 and Supplementary Table 8.
- **Fig. 5a.** Julia lithium-ion model, Stage-5 run of record, as stored on its results page (8-bit stored values). The node coordinates are those of the reference model's mesh (`../Lithium_Ion/code/README_CODE.md` says how to write it from the model file).
- **Fig. 5b.** Julia: the same run's voltage record. COMSOL: the cell-voltage table stored in the reference model file (179 points), read from the file (`../Lithium_Ion/code/data/comsol_reference/comsol_cell_voltage_probe.csv`).
- **Fig. 5c.** Julia values from the run of record. Reference values from the same stored table (`../Lithium_Ion/code/data/comsol_reference/comsol_cell_voltage_probe.csv`); T4 and T6 are interpolated by the authors from it.
- **Fig. 5d.** Julia flame model of record, mesh M0x2: its field export.
- **Fig. 5e.** Julia: the model of record's centerline export. COMSOL: the authors' re-solve of the reference model on twice the mesh (`refine2`; `../Syngas_Burner/code/comsol_reference/exports/refine2/axis.txt`). Flame A: Favre-averaged centerline temperature from the TNF Workshop archive (Barlow et al., Sandia/ETH-Zurich CO/H2/N2 Flame Data, Release 1.1, 2002; `../Syngas_Burner/code/data/flameA/favre_centerline.csv`), with error bars of 2 % of the value. The budget combines Julia sensitivity runs and two further COMSOL re-solves, as the sheet lists.
- **Fig. 5f.** Crossings of Z = 0.295 on the centerline exports of the COMSOL reference (`../Syngas_Burner/code/comsol_reference/exports/refine2/axis.txt`) and three Julia runs. The measured length is the published value of Barlow et al., Combust. Flame 120, 549–569 (2000).

## COMSOL series

The COMSOL series are results computed with COMSOL Multiphysics: of the authors' own CO₂R model (Fig. 2) and of the authors' re-solves of the COMSOL Application Library model `round_jet_burner` (Figs. 5e and 5f). In Figs. 5b and 5c the COMSOL values, and in Fig. 5a the node coordinates, are values read from the lithium-ion reference model file (COMSOL Application Gallery, ID 124881).

## Data from other sources

- Experimental partial current densities (Figs. 2a and 2b): Romiluyi, O., Danilovic, N., Bell, A. T. & Weber, A. Z., Electrochem. Sci. Adv. 3, e2100186 (2023).
- Flame A temperatures and flame length (Figs. 5e and 5f): Barlow, R. S., Fiechtner, G. J., Carter, C. D. & Chen, J.-Y., Combust. Flame 120, 549–569 (2000); Barlow, R. S., Fiechtner, G. J., Carter, C. D. & Flury, M., Sandia/ETH-Zurich CO/H2/N2 Flame Data, Release 1.1 (2002); Flury, M., Diss. ETH Nr. 13312 (1999). The data release asks that publications using the data cite these references.

## License

The workbooks are released under the MIT License, except third-party content: the experimental data (Figs. 2a, 2b, 5e and 5f) and the values read from the lithium-ion reference model file (the node coordinates of Fig. 5a and the COMSOL values of Figs. 5b and 5c). See `LICENSE` at the top of this repository (Part 3).
