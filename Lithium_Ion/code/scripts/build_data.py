#!/usr/bin/env python3
"""Build data/ from the COMSOL model, read-only: parameters with provenance, tables,
geometry, protocol and solver settings.

Every VALUE written here is read from the .mph at run time (dmodel.xml for
expressions and settings, smodel.json for the SI value COMSOL evaluated). Only
the provenance columns are curated by hand, in the PROVENANCE tables below, so
a value can never drift from the model file.

Outputs
    data/parameters.csv              global parameters, physics settings, material properties
    data/tables/*.csv                OCPs, dE/dT, electrolyte conductivity (with provenance headers)
    data/geometry.csv                jelly-roll and cell dimensions (XML + decoded mesh)
    data/protocol.csv                charge-discharge cycling settings and the event timeline
    data/solver_settings.csv         study, time-stepping and solver settings, run statistics

Usage
    python3 scripts/build_data.py 3D_prismatic_cell_compact.mph data
Run scripts/decode_comsol_tables.py and scripts/decode_mesh_geometry.py first
(geometry.csv and protocol.csv cross-reference their outputs).
Standard library only.
"""
import csv
import json
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

STATUS_OPEN = "from COMSOL model, primary source NOT yet opened"
STATUS_NOSRC = "from COMSOL model, no source stated in the .mph"
STATUS_LIB = "COMSOL built-in material library value, no source stated in the .mph"
STATUS_UNUSED = "defined in COMSOL model but not referenced by any active feature"
STATUS_DERIVED = "derived in COMSOL model from other parameters"
STATUS_SETTING = "COMSOL model setting"

DOYLE1996 = ("M. Doyle, J. Newman, A.S. Gozdz, C.N. Schmutz, J.-M. Tarascon, J. Electrochem. Soc. 143, 1890 (1996)",
             "10.1149/1.1836921")
SW2003 = ("V. Srinivasan, C.Y. Wang, J. Electrochem. Soc. 150, A98 (2003)", "10.1149/1.1526512")
QI2014 = ("Y. Qi et al., J. Electrochem. Soc. 161, F3010 (2014)", "10.1149/2.0031411jes")
NITTA2015 = ("N. Nitta, F. Wu, J.T. Lee, G. Yushin, Materials Today 18, 252 (2015)", "10.1016/j.mattod.2014.10.040")
FULLER1994 = ("T.F. Fuller, M. Doyle, J. Newman, J. Electrochem. Soc. 141, 1 (1994)", "10.1149/1.2054684")
THOMAS2003 = ("K.E. Thomas, J. Newman, J. Electrochem. Soc. 150, A176 (2003)", "10.1149/1.1531194")
RAO1997 = ("L. Rao, J. Newman, J. Electrochem. Soc. 144, 2697 (1997)", "10.1149/1.1837884")
STATUS_VER = "verified"            # opened the primary PDF; value found and equal (page/table/eq. in notes)
STATUS_VER_DIFF = "verified, DIFFERS from the primary source; the model's value is kept (user decision 7, 2026-10-12)"
STATUS_REF = "sourced to the reference model; primary source not identified"
REPORT = "COMSOL model report (docs/comsol_report/Jelly Roll.html)"

# ---- primary-source verification (PDFs in literature/primary/, opened 2026-10-12; details in
#      docs/primary_source_verification.md). id -> (status, primary, doi, note). Replaces the provenance columns.
D96 = "Doyle 1996"
VERIFIED = {
    "P.Ds_neg": (STATUS_VER, *DOYLE1996, f"{D96} Table I (p. 1892): D_s = 3.9e-10 cm2/s for LixC6 (fitted, p. 1893)"),
    "P.Ds_pos": (STATUS_VER, *DOYLE1996, f"{D96} Table I (p. 1892): D_s = 1.0e-9 cm2/s for LiyMn2O4 (literature value, p. 1892)"),
    "P.rp_neg": (STATUS_VER, *DOYLE1996, f"{D96} Table II (p. 1892): R_s = 12.5 um"),
    "P.rp_pos": (STATUS_VER_DIFF, *DOYLE1996, f"{D96} Table II (p. 1892): R_s = 8.5 um for LiyMn2O4; the model uses 8 um "
                 "(Srinivasan & Wang 2003 Fig. 1 and Table I also give 8.5 um)"),
    "P.epsl_pos": (STATUS_VER, *DOYLE1996, f"{D96} Table II: eps_l 0.444 + eps_p (polymer) 0.186 = 0.630: the model's 'electrolyte' "
                   "is the plasticized electrolyte (liquid + polymer), as the paper's c and kappa_0 are (p. 1891); confirmed by the "
                   "tortuosity 2.9 = 0.63^(1-3.3) quoted on p. 1894"),
    "P.epsl_neg": (STATUS_VER, *DOYLE1996, f"{D96} Table II: eps_l 0.357 + eps_p 0.146 = 0.503 (plasticized electrolyte, as epsl_pos)"),
    "P.epss_filler_pos": (STATUS_VER, *DOYLE1996, f"{D96} Table II: eps_f = 0.073"),
    "P.epss_filler_neg": (STATUS_VER, *DOYLE1996, f"{D96} Table II: eps_f = 0.026"),
    "P.epss_pos": (STATUS_VER, *DOYLE1996, f"{D96} Eq. 6 (p. 1892): active fraction 1 - eps_l - eps_p - eps_f = 0.297"),
    "P.epss_neg": (STATUS_VER, *DOYLE1996, f"{D96} Eq. 6: 1 - 0.357 - 0.146 - 0.026 = 0.471"),
    "P.csmax_neg": (STATUS_VER, *DOYLE1996, f"{D96} Table I: c_t = 26.39 mol/dm3"),
    "P.csmax_pos": (STATUS_VER, *DOYLE1996, f"{D96} Table I: c_t = 22.86 mol/dm3 (unused global; the material carries the same value)"),
    "P.cs0_neg": (STATUS_VER, *DOYLE1996, f"{D96} Table II: c_s0 = 14.87 mol/dm3 (x0 = 0.5635, p. 1892)"),
    "P.cs0_pos": (STATUS_VER, *DOYLE1996, f"{D96} Table II: c_s0 = 3.90 mol/dm3 (y0 = 0.1705, p. 1892)"),
    "P.Ks_neg": (STATUS_VER, *DOYLE1996, f"{D96} Table I: sigma_0 = 1.0 S/cm for LixC6 ('assumed to be large', p. 1892)"),
    "P.i0_neg_ref": (STATUS_VER, *DOYLE1996, f"{D96} Table I and p. 1894: i0 = 0.11 mA/cm2 'evaluated at the initial conditions' "
                     "(c0 = 2 M, c_s0); the model takes the same reference state through cl_ref and cs_neg_ref"),
    "P.i0_pos_ref": (STATUS_VER, *DOYLE1996, f"{D96} Table I and p. 1894: i0 = 0.08 mA/cm2 at the initial conditions"),
    "P.cl_ref": (STATUS_VER, *DOYLE1996, f"{D96} Table II: c0 = 2.00 mol/dm3 (cell 1), the state at which i0 is quoted"),
    "P.cs_neg_ref": (STATUS_VER, *DOYLE1996, f"{D96} Table II: = c_s0 (the initial state of p. 1894)"),
    "P.cs_pos_ref": (STATUS_VER, *DOYLE1996, f"{D96} Table II: = c_s0"),
    "P.brugg": (STATUS_VER, *DOYLE1996, f"{D96} Eq. 5 and Table II: kappa = eps^p kappa_0 with p = 3.3, fitted (p. 1891); "
                "applied to D as well (p. 1891)"),
    "P.cl_0": (STATUS_VER, *DOYLE1996, f"{D96} Table II: c0 = 2.00 mol/dm3 (cell 1). Unused in the model, whose Initial Values set "
               "1000 mol/m3 (cell 2 used 1 M, p. 1895)"),
    "mat4/def:diffusion": (STATUS_VER, *DOYLE1996, f"{D96} p. 1895: D0 = 7.5e-7 cm2/s (fitted to cells 2 and 3)"),
    "mat4/SpeciesProperties:transpNum": (STATUS_VER, *DOYLE1996, f"{D96} p. 1895: t+0 = 0.363"),
    "mat4/SpeciesProperties:fcl": (STATUS_VER, *DOYLE1996, f"{D96} p. 1892: 'we assume that the solution is ideal'"),
    "mat4/ElectrolyteConductivity:sigmal": (STATUS_VER, *DOYLE1996, f"{D96} Eq. 2 (p. 1891, LiPF6 in 1:2 EC/DMC with p(VdF-HFP)): "
                                           "the 16-point table equals Eq. 2 at c = 0, 0.2, ..., 3.0 M to the table's 4 digits; "
                                           "Eq. 2 is stated valid for 0.10-4.0 M, so the c = 0 point is an extrapolation of the fit"),
    "mat4/ElectrolyteConductivity:c_ref": (STATUS_VER, *DOYLE1996, f"{D96} p. 1891: c in mol/dm3 in Eq. 2, i.e. c_ref = 1000 mol/m3"),
    "liion2/init1:cl2": (STATUS_VER_DIFF, *DOYLE1996, f"{D96} Table II: c0 = 2.00 mol/dm3 for cell 1 (whose i0, t+, D0 and kinetics "
                         "reference the model uses); the model starts at 1000 mol/m3 (cell 2 used 1 M, p. 1895). Kept per decision 7; "
                         "guide register R1"),
    "liion2/sep1:epsl": (STATUS_VER_DIFF, *FULLER1994, "Fuller 1994 p. 3: inert separator with 'a constant void fraction of 0.4' "
                         f"(liquid-electrolyte cell); {D96} Appendix A (p. 1902) uses eps = 1 in the separator (plasticized "
                         "polymer separator). The model follows Fuller, not Doyle 1996 (guide register R2)"),
    "liion2/sep1:IonicCorrModel": (STATUS_VER, *FULLER1994, "Fuller 1994 p. 2: kappa_eff = kappa eps^1.5 (Bruggeman); COMSOL's "
                                   "Bruggeman option is eps^1.5 (report image equ_liion2_sep1_5)"),
    "liion2/sep1:DiffusionCorrModel": (STATUS_VER, *FULLER1994, "Fuller 1994 p. 2: D_eff = D eps^1.5 (printed as eps^0.5 times "
                                       "eps in the material balance)"),
    "liion2/pce1/per1:alphaa": (STATUS_VER, *DOYLE1996, f"{D96} Eq. A-7 (p. 1902): exp(F(eta-U)/2RT), alpha = 0.5; Fuller 1994 Table I"),
    "liion2/pce1/per1:alphac": (STATUS_VER, *DOYLE1996, f"{D96} Eq. A-7"),
    "liion2/pce2/per1:alphaa": (STATUS_VER, *DOYLE1996, f"{D96} Eq. A-7"),
    "liion2/pce2/per1:alphac": (STATUS_VER, *DOYLE1996, f"{D96} Eq. A-7"),
    "liion2/pce1/per1:ElectrodeKinetics": (STATUS_VER, *FULLER1994, "Fuller 1994 Eq. 15 (p. 3): j_n = k c^aa (c_t-c_s)^aa c_s^ac "
                                           f"[exp(aa F eta/RT) - exp(-ac F eta/RT)], the 'lithium insertion' form; {D96} Eqs. A-7, "
                                           "A-9 with alpha = 0.5"),
    "liion2/pce2/per1:ElectrodeKinetics": (STATUS_VER, *FULLER1994, "Fuller 1994 Eq. 15; Doyle 1996 Eqs. A-7, A-9"),
    "liion2/pce1/per1:Eeq": (STATUS_VER, *DOYLE1996, f"{D96} Eq. B-2 (p. 1902): U = -0.16 + 1.32 exp(-3.0x) + 10.0 exp(-2000.0x); the "
                             "14-point table equals Eq. B-2 to 4.2e-5 V (rounding to 4 decimals); Fig. B-2 range 0 < x < 0.7"),
    "mat7/ElectrodePotential:Eeq": (STATUS_VER_DIFF, *DOYLE1996, f"{D96} Eq. B-1 (p. 1902) is the primary source (Srinivasan & Wang "
                                    "2003 take the OCP 'from that of Doyle et al.', p. A99). The 42-point table lies 0.1-3.2 mV "
                                    "above Eq. B-1 (smooth, largest at y = 0.75-0.8): close, not identical. The model's table is kept"),
    "mat7/ElectrodePotential:cEeqref": (STATUS_VER, *DOYLE1996, f"{D96} Table I: c_t = 22.86 mol/dm3; Srinivasan & Wang 2003 Table I: 0.02286 mol/cm3"),
    "mat7/def:electricconductivity": (STATUS_VER_DIFF, *DOYLE1996, f"{D96} Table I: sigma_0 = 0.038 S/cm is the porosity-corrected "
                                      "MATRIX value; the measured porous-electrode value is 6.0e-3 S/cm (p. 1892), i.e. sigma_0 x "
                                      "(solid fraction)^1.5. The model applies 3.8 S/m with no correction (6.3x the measured effective "
                                      "value). Kept; guide register R3"),
    "mat7/def:density": (STATUS_VER, *DOYLE1996, f"{D96} Table I: rho+ = 4.14 g/cm3 (the .mph cites Nitta 2015; unused)"),
    "mat7/def:diffusion": (STATUS_VER, *SW2003, "Srinivasan & Wang 2003 Table I (p. A100): cathode D_s = 1e-10 cm2/s, activation energy "
                           "20 kJ/mol; unused (the model's Ds_pos = Doyle 1996 value is 10x larger)"),
    "ht/solid2:k": (STATUS_REF, "", "", f"{REPORT} section 2.5.7.1 (Separator, Heat Conduction, Solid): 0.35 W/(m K)"),
    "ht/solid2:rho": (STATUS_REF, "", "", f"{REPORT} section 2.5.7.2: 1000 kg/m3"),
    "ht/solid2:Cp": (STATUS_REF, "", "", f"{REPORT} section 2.5.7.2: 1980 J/(kg K)"),
    "ht/solid3:k": (STATUS_REF, "", "", f"{REPORT} section 2.5.8.1 (Negative Electrode): 1 W/(m K)"),
    "ht/solid3:rho": (STATUS_REF, "", "", f"{REPORT} section 2.5.8.2: 1350 kg/m3"),
    "ht/solid3:Cp": (STATUS_REF, "", "", f"{REPORT} section 2.5.8.2: 1437 J/(kg K)"),
    "ht/solid4:k": (STATUS_REF, "", "", f"{REPORT} section 2.5.9.1 (Positive Electrode): 1.58 W/(m K)"),
    "ht/solid4:rho": (STATUS_REF, "", "", f"{REPORT} section 2.5.9.2: 2328 kg/m3"),
    "ht/solid4:Cp": (STATUS_REF, "", "", f"{REPORT} section 2.5.9.2: 1296 J/(kg K)"),
    "ht/hf1:h": (STATUS_REF, "", "", f"{REPORT} section 2.5.10.1 (Heat Flux 1): convective, h = 5 W/(m2 K), T_ext = 293.15 K"),
    "report:Etherm": (STATUS_VER_DIFF, *THOMAS2003, "Thomas & Newman 2003 p. A180 (before Eq. 22): U_H = U - T dU/dT; Rao & Newman 1997 "
                      "Eq. 15 the same. The compiled variable uses Eeq + dEeqdT*T; kept as the reference default (guide A22, R4)"),
    "report:Qmix_tot": (STATUS_VER, *THOMAS2003, "Thomas & Newman 2003 Eq. 26 (heat of mixing within particles) is the exact term; the "
                        "compiled variable is a one-point approximation of it (surface vs particle-average enthalpy potential)"),
}
_GEO = (f"{REPORT} section 1.1 (Parameters 1); a design value of this cell, not in the cited papers (Doyle 1996 cells: "
        "cell 1 100/52/174 um, Table II; cell 2 128/76/190 um, p. 1895; negative/separator/positive)")
for _k in ("P.H_jr", "P.L_pos_cc", "P.L_pos", "P.L_neg", "P.L_neg_cc", "P.L_sep", "P.w_cc", "P.y_postion", "P.H_tab",
           "P.Th_roll", "P.N_units"):
    VERIFIED[_k] = (STATUS_REF, "", "", _GEO)
VERIFIED["mat4/ElectrolyteSaltConcentration:cElsalt"] = (STATUS_REF, "", "", f"{REPORT} section 2.3.1 (mat4); the material's "
    "nominal salt concentration, not used by any equation of the model (the Initial Values node sets c_l)")
# The 21190 mol/m3 of the 1C definition (not a parameter row of its own): see data/protocol.csv and VERIFIED_EXTRA
VERIFIED_EXTRA = [
    ["mat7/ElectrodePotential:dEeqdT", "positive material LMO", "/mat7/ElectrodePotential", "dEeqdT", "dEeqdT_int1(soc)", "",
     "V/K", "entropic coefficient of the positive (table dEeqdT_pos_LMO.csv)", "yes", "Srinivasan & Wang 2003 (INFO in .mph)",
     SW2003[0], SW2003[1], STATUS_VER, "Srinivasan & Wang 2003 Eq. 7 (p. A100), fit to Thomas et al. data, in mV/K: the 33-point "
     "table follows Eq. 7 within 0.02 mV/K over most of the range, 0.05-0.06 mV/K at y = 0.545-0.59 and 0.18 mV/K at y = 0.15 "
     "(it appears read from the data of their Fig. 2)"],
    ["report:Qcell_21190", "cycling protocol", "/var2 (Variables 2)", "Qcell", "intop3(21190[mol/m^3]*(0.9 - 0.01))*F_const*epss_pos",
     "", "C", "cell capacity defining the 1C current (17.21 A)", "yes", "", "", "", STATUS_REF,
     f"{REPORT} section 2.1.1.1 (Variables 2): the factor 21190 mol/m3 x 0.89 has no stated source; 21190/22860 = 0.927"],
    ["report:sep_bruggeman_exponent", "separator", "/liion2/sep1", "fl = fDl (Bruggeman option)", "epsl^1.5", "1.5", "1",
     "exponent of COMSOL's Bruggeman option in the separator and the roll cores: sigma_l,eff = epsl^1.5 sigma_l, "
     "D_l,eff = epsl^1.5 D_l", "yes", "", *FULLER1994, STATUS_VER,
     f"{REPORT}: equation image equ_liion2_sep1_5 (D_l,eff = epsl^1.5 D_l, sigma_l,eff = epsl^1.5 sigma_l); BDM User's Guide 6.4 "
     "pp. 251-252; Fuller, Doyle & Newman 1994 p. 2: kappa_eff = kappa eps^1.5 (verified)"],
]

LINEAGE = ("parameter set apparently inherited from a COMSOL 1D isothermal Li-ion battery example: the negative OCP "
           "table was imported from a file named li_battery_1d_Eeq_neg.txt and the window title reads 'Li-ion battery "
           "isothermal model - 1D' (Chinese). The .mph cites Doyle et al. 1996 only for the electrolyte material; whether "
           "this value is in that paper is unverified until the PDF is opened")

# ---- curated provenance for global parameters: name -> (used, stated_source, primary, doi, status, note)
GLOBAL = {
    "Ds_neg": (True, "", *DOYLE1996, STATUS_NOSRC, "candidate primary: Doyle 1996; " + LINEAGE),
    "Ds_pos": (True, "", *DOYLE1996, STATUS_NOSRC, "used instead of the LMO material's Arrhenius D(T) (Ds_mat = userdef)"),
    "rp_neg": (True, "", *DOYLE1996, STATUS_NOSRC, ""),
    "rp_pos": (True, "", *DOYLE1996, STATUS_NOSRC, ""),
    "T": (False, "", "", "", "shadowed", "inside the component the symbol T is the heat-transfer temperature field; "
          "the global 298 K is shadowed (inference; verify by evaluating T at t = 0 = 293.15 K)"),
    "epsl_pos": (True, "", *DOYLE1996, STATUS_NOSRC, "electrolyte volume fraction"),
    "epss_pos": (True, "", "", "", STATUS_DERIVED, "COMSOL description says 'Porosity' but it is the active-solid fraction 1 - eps_l - filler"),
    "epss_filler_pos": (True, "", *DOYLE1996, STATUS_NOSRC, "enters only through epss_pos"),
    "cl_0": (False, "", "", "", STATUS_UNUSED, "2000 mol/m3 defined but the Initial Values node sets cl2 = 1000 mol/m3 (see init_cl)"),
    "epsl_neg": (True, "", *DOYLE1996, STATUS_NOSRC, ""),
    "epss_filler_neg": (True, "", *DOYLE1996, STATUS_NOSRC, "enters only through epss_neg"),
    "epss_neg": (True, "", "", "", STATUS_DERIVED, "active-solid fraction 1 - eps_l - filler"),
    "csmax_neg": (True, "", *DOYLE1996, STATUS_NOSRC, ""),
    "csmax_pos": (False, "", *SW2003, STATUS_UNUSED, "the positive uses the LMO material cEeqref = 22860 mol/m3 (same number)"),
    "cs0_neg": (True, "", *DOYLE1996, STATUS_NOSRC, "x0 = cs0_neg/csmax_neg = 0.5635"),
    "cs0_pos": (True, "", *DOYLE1996, STATUS_NOSRC, "y0 = cs0_pos/22860 = 0.1706"),
    "Ks_neg": (True, "", *DOYLE1996, STATUS_NOSRC, "no porosity correction (ElectricCorrModel = NoCorr)"),
    "i0_neg_ref": (True, "", *DOYLE1996, STATUS_NOSRC, "enters only through k_neg"),
    "i0_pos_ref": (True, "", *DOYLE1996, STATUS_NOSRC, "enters only through k_pos"),
    "cl_ref": (True, "", *DOYLE1996, STATUS_NOSRC, "electrolyte reference concentration of the kinetics; note initial cl = 1000"),
    "cs_neg_ref": (True, "", "", "", STATUS_NOSRC, "reference state of i0_neg_ref; enters only through k_neg"),
    "cs_pos_ref": (True, "", "", "", STATUS_NOSRC, "reference state of i0_pos_ref; enters only through k_pos"),
    "k_neg": (True, "", "", "", STATUS_DERIVED, "i0 = i0_ref at (cs_ref, cl_ref); see guide 4.4 for the unit-safe form"),
    "k_pos": (True, "", "", "", STATUS_DERIVED, "as k_neg"),
    "brugg": (True, "", *DOYLE1996, STATUS_NOSRC, "exponent of eps_l in BOTH kappa_eff and D_eff of the porous electrodes (user-defined f = eps^brugg)"),
    "H_jr": (True, "", "", "", STATUS_NOSRC, "geometry"),
    "r0": (False, "", "", "", STATUS_UNUSED, ""),
    "L_pos_cc": (True, "", "", "", STATUS_NOSRC, "Al foil"),
    "L_pos": (True, "", "", "", STATUS_NOSRC, "one coating side"),
    "L_neg": (True, "", "", "", STATUS_NOSRC, "one coating side"),
    "L_neg_cc": (True, "", "", "", STATUS_NOSRC, "Cu foil"),
    "L_sep": (True, "", "", "", STATUS_NOSRC, ""),
    "w_cc": (True, "", "", "", STATUS_NOSRC, "tab width is 3*w_cc = 18 mm in the geometry"),
    "y_postion": (True, "", "", "", STATUS_NOSRC, "roll centre offset from the mirror plane (spelling as in the .mph)"),
    "H_tab": (True, "", "", "", STATUS_NOSRC, ""),
    "x1": (False, "", "", "", STATUS_UNUSED, ""),
    "socmin_neg": (False, "", "", "", STATUS_UNUSED, "used only in SOC variables that no active feature or plot references"),
    "Th_roll": (True, "", "", "", STATUS_NOSRC, ""),
    "W_roll": (True, "", "", "", STATUS_DERIVED, ""),
    "W_straight_short": (True, "", "", "", STATUS_DERIVED, ""),
    "N_units": (True, "", "", "", STATUS_NOSRC, "windings per roll"),
    "L_unit": (True, "", "", "", STATUS_DERIVED, "thickness of one wound unit"),
}

UNITS = {
    "Ds_neg": "m^2/s", "Ds_pos": "m^2/s", "rp_neg": "m", "rp_pos": "m", "T": "K", "cl_0": "mol/m^3",
    "csmax_neg": "mol/m^3", "csmax_pos": "mol/m^3", "cs0_neg": "mol/m^3", "cs0_pos": "mol/m^3", "Ks_neg": "S/m",
    "i0_neg_ref": "A/m^2", "i0_pos_ref": "A/m^2", "cl_ref": "mol/m^3", "cs_neg_ref": "mol/m^3", "cs_pos_ref": "mol/m^3",
    "k_neg": "m/s (see note)", "k_pos": "m/s (see note)", "H_jr": "m", "r0": "m", "L_pos_cc": "m", "L_pos": "m",
    "L_neg": "m", "L_neg_cc": "m", "L_sep": "m", "w_cc": "m", "y_postion": "m", "H_tab": "m", "x1": "m",
    "Th_roll": "m", "W_roll": "m", "W_straight_short": "m", "L_unit": "m",
}


def load(mph):
    with zipfile.ZipFile(mph) as zf:
        dm = zf.read("dmodel.xml")
        sm = json.loads(zf.read("smodel.json"))
    return ET.fromstring(dm), sm


def smodel_globals(sm):
    out = {}

    def walk(x):
        if isinstance(x, dict):
            if x.get("tag") == "default" and x.get("type") == "Parameters":
                for s in x.get("settings", []):
                    out[s["name"]] = (s.get("value"), s.get("scalarReal"), s.get("description", ""))
            for n in x.get("nodes", []):
                walk(n)
    walk(sm)
    return out


def flat(v):
    if v is None:
        return ""
    if "|" not in v:
        return v
    rows = [re.findall(r"'((?:[^']|'')*)'", p) for p in v.split("|")[1:]]
    vals = [x for r in rows for x in r]
    return vals[0] if len(vals) == 1 else "[" + ", ".join(vals) + "]"


def find_feature(root, path):
    """path like 'liion2/pce1/per1' or 'mat4/def' (tags, nested)."""
    tags = path.split("/")
    cands = [el for el in root.iter() if el.get("tag") == tags[0] and el.tag in
             ("Physics", "Material", "MultiphysicsCoupling", "Study", "SolverSequence", "Expr", "Cpl")]
    if not cands:
        raise KeyError(path)
    el = cands[0]
    for t in tags[1:]:
        nxt = None
        for sub in el.iter():
            if sub is not el and sub.get("tag") == t:
                nxt = sub
                break
        if nxt is None:
            raise KeyError(path)
        el = nxt
    return el


def param(root, path, name):
    el = find_feature(root, path)
    for p in el.findall("param"):
        if p.get("param") == name:
            return flat(p.get("value"))
    for p in el.findall("propertyValue"):
        if p.get("name") == "p:" + name:
            return p.get("value") if p.get("value") is not None else flat(p.get("valueMatrix"))
    raise KeyError(f"{path}:{name}")


def si_number(expr):
    """Evaluate a plain number with an optional [unit] to SI, for the common units used here."""
    m = re.fullmatch(r"\s*\(?\s*([-+0-9.eE]+)\s*\)?\s*(?:\[([^\]]+)\])?\s*", expr or "")
    if not m:
        return ""
    v = float(m.group(1))
    u = (m.group(2) or "").replace(" ", "")
    f = {"": 1, "K": 1, "V": 1, "mV": 1e-3, "S/m": 1, "m^2/s": 1, "mol/m^3": 1, "W/(m*K)": 1, "J/(kg*K)": 1,
         "kg/m^3": 1, "1/K": 1, "ohm*m": 1, "GPa": 1e9, "Pa": 1, "s": 1, "A": 1, "%": 0.01, "m": 1, "mm": 1e-3,
         "um": 1e-6, "atm": 101325, "A/m^2": 1, "1/m": 1, "ohm*m^2": 1, "m/s": 1, "kHz": 1e3, "mA/cm^2": 10}.get(u)
    return "" if f is None else repr(v * f)


def diag(v):
    """First diagonal entry of a 3x3 tensor written as [a, 0, 0, 0, a, ...]."""
    if v.startswith("["):
        return v[1:-1].split(",")[0].strip()
    return v


def air_rows():
    """Air (mat8, COMSOL material library) and the pressure model input of Heat Transfer in Solids, read from the
    feature dump of dmodel.xml (docs/extracted/dmodel_feature_dump.txt): the lumped heat capacity of Stage 2 needs
    them (the air gaps hold about 0.02 % of it)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dump = open(os.path.join(root, "docs", "extracted", "dmodel_feature_dump.txt"), encoding="utf-8").read()
    blk = lambda tag: dump.split(f"### {tag} ")[1].split("\n### ")[0]
    cp = re.search(r"p:pieces = \[([0-9.]+), ([0-9.]+), (.*)\]", blk("/mat8/def/Cp"))
    rho = re.search(r"p:expr = (.*?)\s+#", blk("/mat8/def/rho")).group(1)
    kk = re.search(r"p:pieces = \[([0-9.]+), ([0-9.]+), (.*)\]", blk("/mat8/def/k"))       # Stage 4: 3D heat in the air
    pin = re.search(r"param minput_pressure = (.*)", blk("/ht/solid1")).group(1).strip()
    mm = re.search(r"param molarmass = ([0-9.]+)\[kg/mol\]", dump.split("### /mat8/def ")[1].split("\n### ")[0]).group(1)
    atm = 101325.0                                                     # 1 atm in Pa (definition)
    pval = float(pin.split("[")[0]) * (atm if pin.endswith("[atm]") else 1.0)
    return [
        ["mat8/def:heatcapacity", "material Air", "/mat8/def/Cp", "Cp(T)", cp.group(3), "", "J/(kg*K)",
         f"air heat capacity, piecewise polynomial in T (K), valid {cp.group(1)}-{cp.group(2)} K", "yes", "", "", "",
         STATUS_LIB, "COMSOL material library (mat8 Air), as stored in dmodel.xml"],
        ["mat8/def:thermalconductivity", "material Air", "/mat8/def/k", "k(T)", kk.group(3), "", "W/(m*K)",
         f"air thermal conductivity, piecewise polynomial in T (K), valid {kk.group(1)}-{kk.group(2)} K; extrapolation Constant",
         "yes", "", "", "", STATUS_LIB, "COMSOL material library (mat8 Air), as stored in dmodel.xml (Stage 4: air conduction)"],
        ["mat8/def:density", "material Air", "/mat8/def/rho", "rho(pA,T)", rho, "", "kg/m^3",
         "air density, ideal gas", "yes", "", "", "", STATUS_LIB, "COMSOL material library (mat8 Air), as stored in dmodel.xml"],
        ["mat8/def:molarmass", "material Air", "/mat8/def", "molarmass", f"{mm}[kg/mol]", mm, "kg/mol",
         "air molar mass", "yes", "", "", "", STATUS_LIB, "COMSOL material library (mat8 Air)"],
        ["ht/solid1:minput_pressure", "heat transfer", "/ht/solid1", "minput_pressure", pin, f"{pval}", "Pa",
         "absolute pressure model input of Solid 1 (enters the air density)", "yes", "", "", "", STATUS_SETTING,
         "Heat Transfer in Solids, Solid 1, Model Input (report 2.5.3.4: 1.0133E5 Pa)"],
    ]


def main():
    mph, out = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    root, sm = load(mph)
    g = smodel_globals(sm)
    rows = []
    H = ["id", "group", "comsol_node", "comsol_name", "expression_in_mph", "value_SI", "unit", "description",
         "used_in_model", "comsol_stated_source", "primary_source", "doi", "status", "notes"]

    for name, (expr, sreal, descr) in g.items():
        used, stated, prim, doi, status, note = GLOBAL.get(name, (True, "", "", "", STATUS_NOSRC, ""))
        rows.append([f"P.{name}", "global parameter", "/param (Parameters 1)", name, expr, sreal, UNITS.get(name, "1"),
                     descr, "yes" if used else "no", stated, prim, doi, status, note])

    def add(group, path, name, unit, descr, used=True, stated="", prim="", doi="", status=STATUS_SETTING, note="",
            transform=None):
        v = param(root, path, name)
        if transform:
            v = transform(v)
        rows.append([f"{path}:{name}", group, "/" + path, name, v, si_number(v), unit, descr,
                     "yes" if used else "no", stated, prim, doi, status, note])

    D = DOYLE1996
    # electrolyte material (mat4) and physics usage
    add("electrolyte", "mat4/def", "diffusion", "m^2/s", "salt diffusivity D (isotropic)", stated="Doyle et al. 1996 (INFO in .mph)",
        prim=D[0], doi=D[1], status=STATUS_OPEN, transform=diag)
    add("electrolyte", "mat4/ElectrolyteConductivity", "sigmal", "S/m", "conductivity kappa(c) = sigmal_int1(c/c_ref)",
        stated="Doyle et al. 1996 (INFO in .mph)", prim=D[0], doi=D[1], status=STATUS_OPEN, transform=diag,
        note="table in data/tables/electrolyte_conductivity.csv")
    add("electrolyte", "mat4/ElectrolyteConductivity", "c_ref", "mol/m^3", "argument scale of the kappa table",
        stated="", status=STATUS_NOSRC)
    add("electrolyte", "mat4/SpeciesProperties", "transpNum", "1", "cation transference number t+ (constant)",
        stated="Doyle et al. 1996 (INFO in .mph)", prim=D[0], doi=D[1], status=STATUS_OPEN)
    add("electrolyte", "mat4/SpeciesProperties", "fcl", "1", "activity-coefficient term d ln f/d ln c (thermodynamic factor = 1 + fcl)",
        stated="Doyle et al. 1996 (INFO in .mph)", prim=D[0], doi=D[1], status=STATUS_OPEN,
        note="0 means an ideal binary electrolyte in this model; see guide 4.2 and 9.4")
    add("electrolyte", "mat4/ElectrolyteSaltConcentration", "cElsalt", "mol/m^3", "material's nominal salt concentration",
        stated="Doyle et al. 1996 (INFO in .mph)", prim=D[0], doi=D[1], status=STATUS_OPEN)
    add("initial", "liion2/init1", "cl2", "mol/m^3", "initial electrolyte concentration (Initial Values 1)",
        status=STATUS_SETTING, note="1000; differs from the unused cl_0 = 2000 and from cl_ref = 2000 (ambiguity A1)")
    # separator
    for n, u, d in (("epsl", "1", "separator electrolyte fraction"), ("IonicCorrModel", "", "kappa correction model"),
                    ("DiffusionCorrModel", "", "D correction model")):
        add("separator", "liion2/sep1", n, u, d, status=STATUS_NOSRC if n == "epsl" else STATUS_SETTING,
            note="COMSOL 'Bruggeman' option: exponent not stored in the .mph (assumed 1.5; ambiguity A4)" if "Corr" in n else "")
    # porous electrodes
    for side, tag in (("neg", "pce1"), ("pos", "pce2")):
        grp = f"porous electrode {side}"
        add(grp, f"liion2/{tag}", "fl", "1", "kappa_eff/kappa (user-defined)")
        add(grp, f"liion2/{tag}", "fDl", "1", "D_eff/D (user-defined)")
        add(grp, f"liion2/{tag}", "ElectricCorrModel", "", "solid conductivity correction (NoCorr: sigma_eff = sigma)")
        add(grp, f"liion2/{tag}", "FilmResistanceType", "", "SEI/film resistance (none)")
        add(grp, f"liion2/{tag}/pin1", "ParticleConcentrationType", "", "particle diffusion solved in an extra dimension")
        add(grp, f"liion2/{tag}/pin1", "Nel", "1", "radial elements in the particle")
        add(grp, f"liion2/{tag}/pin1", "Distribution", "", "radial node distribution (vertices at (i/10)^(1/3))")
        add(grp, f"liion2/{tag}/pin1", "ParticleType", "", "particle shape")
        add(grp, f"liion2/{tag}/per1", "ElectrodeKinetics", "", "kinetics expression type (lithium insertion, Butler-Volmer form)")
        add(grp, f"liion2/{tag}/per1", "alphaa", "1", "anodic transfer coefficient", status=STATUS_NOSRC)
        add(grp, f"liion2/{tag}/per1", "alphac", "1", "cathodic transfer coefficient", status=STATUS_NOSRC)
        add(grp, f"liion2/{tag}/per1", "ActiveSpecificSurfaceAreaType", "", "a_v from particles: 3 eps_s / r_p")
        add(grp, f"liion2/{tag}/per1", "ExtrapolateInsertionKinetics", "", "kinetics regularised near SOC limits")
        add(grp, f"liion2/{tag}/per1", "xpolsoc", "1", "SOC distance from the limits where extrapolation starts")
        add(grp, f"liion2/{tag}/per1", "HeatofReactionType", "", "reversible heat from dEeq/dT")
        if side == "neg":
            add(grp, f"liion2/{tag}/per1", "Eeq", "V", "equilibrium potential (Eeq_mat = userdef)",
                status=STATUS_NOSRC, note="table in data/tables/Eeq_neg.csv")
            add(grp, f"liion2/{tag}/per1", "dEeqdT", "V/K", "entropic coefficient (dEeqdT_mat = userdef): zero",
                status=STATUS_SETTING, note="the negative contributes no reversible heat in this model")
        else:
            add(grp, f"liion2/{tag}/per1", "Eeq", "V", "user-defined value IGNORED (Eeq_mat = from_mat: mat7 supplies Eeq)",
                used=False, status=STATUS_UNUSED)
            add(grp, f"liion2/{tag}/per1", "dEeqdT", "V/K", "user-defined value IGNORED (dEeqdT_mat = from_mat: mat7 supplies dEeq/dT)",
                used=False, status=STATUS_UNUSED)
        add(grp, f"liion2/{tag}", "UseApproximateHeatOfMixing", "", "approximate heat of mixing flag (ambiguity A6)")
    add("porous electrode neg", "liion2/pce1", "sigma", "S/m", "solid conductivity (user-defined = Ks_neg)", transform=diag)
    # positive electrode material (LMO)
    S = SW2003
    add("positive material LMO", "mat7/def", "electricconductivity", "S/m", "solid conductivity used by pce2 (from material)",
        stated="Srinivasan & Wang 2003 (INFO in .mph)", prim=S[0], doi=S[1], status=STATUS_OPEN, transform=diag)
    add("positive material LMO", "mat7/def", "diffusion", "m^2/s", "Arrhenius D(T); NOT used (pin1 Ds = Ds_pos)",
        used=False, stated="Srinivasan & Wang 2003 (INFO in .mph)", prim=S[0], doi=S[1], status=STATUS_UNUSED, transform=diag)
    add("positive material LMO", "mat7/def", "density", "kg/m^3", "density; NOT used (HT uses user-defined layer values)",
        used=False, stated="Nitta et al. 2015 (INFO in .mph)", prim=NITTA2015[0], doi=NITTA2015[1], status=STATUS_UNUSED)
    add("positive material LMO", "mat7/def", "youngsmodulus", "Pa", "NOT used (StressStrain = 0)", used=False,
        stated="Qi et al. 2014 (INFO in .mph)", prim=QI2014[0], doi=QI2014[1], status=STATUS_UNUSED)
    add("positive material LMO", "mat7/ElectrodePotential", "Eeq", "V", "Eeq(soc, T) = Eeq_int1(soc) + dEeqdT_int1(soc)(T - 298 K)",
        stated="Srinivasan & Wang 2003 (INFO in .mph)", prim=S[0], doi=S[1], status=STATUS_OPEN,
        note="tables in data/tables/Eeq_pos_LMO.csv and dEeqdT_pos_LMO.csv")
    add("positive material LMO", "mat7/ElectrodePotential", "cEeqref", "mol/m^3", "maximum concentration (soc = c/cEeqref)",
        stated="Srinivasan & Wang 2003 (INFO in .mph)", prim=S[0], doi=S[1], status=STATUS_OPEN)
    add("positive material LMO", "mat7/OperationalSOC", "socmin", "1", "operational SOC lower limit (used by liion2.socmin)",
        status=STATUS_LIB)
    add("positive material LMO", "mat7/OperationalSOC", "socmax", "1", "operational SOC upper limit", status=STATUS_LIB)
    # collectors
    for mat, nm in (("mat5", "Aluminum"), ("mat6", "Copper"), ("mat9", "Structural steel"), ("mat10", "Rubber")):
        for prop, unit in (("electricconductivity", "S/m"), ("thermalconductivity", "W/(m*K)"), ("density", "kg/m^3"),
                           ("heatcapacity", "J/(kg*K)")):
            try:
                add(f"material {nm}", f"{mat}/def", prop, unit, f"{nm} {prop}", status=STATUS_LIB, transform=diag)
            except KeyError:
                pass
    add("material Copper", "mat6/linzRes", "rho0", "ohm*m", "linearized resistivity model present; NOT referenced (ambiguity A8)",
        used=False, status=STATUS_UNUSED)
    # heat transfer
    for tag, nm in (("solid2", "separator"), ("solid3", "negative electrode"), ("solid4", "positive electrode")):
        for prop, unit in (("k", "W/(m*K)"), ("rho", "kg/m^3"), ("Cp", "J/(kg*K)")):
            add("heat transfer", f"ht/{tag}", prop, unit, f"{nm} layer {prop} (isotropic, user-defined)",
                status=STATUS_NOSRC, transform=diag, note="no source in the .mph; ask the user (sources_to_fetch S7)")
    add("heat transfer", "ht/init1", "Tinit", "K", "initial temperature")
    add("heat transfer", "ht/hf1", "h", "W/(m^2*K)", "external convective heat-transfer coefficient (selection sel12)", status=STATUS_NOSRC)
    add("heat transfer", "ht/hf1", "Text", "K", "external temperature")
    # cycling
    for n, u, d in (("StartWith", "", "first step"), ("Ich", "A", "charge current"), ("Idch", "A", "discharge current"),
                    ("Vmax", "V", "upper voltage limit"), ("Vmin", "V", "lower voltage limit"),
                    ("item.CVCH", "", "CV charge enabled"), ("iupper", "A", "CV charge end current"),
                    ("item.CVDCH", "", "CV discharge enabled"), ("ilower", "A", "CV discharge end current (unused, CV discharge off)"),
                    ("item.OCCH", "", "rest after charge enabled"), ("trech", "s", "rest after charge"),
                    ("item.OCDCH", "", "rest after discharge enabled"), ("tredch", "s", "rest after discharge"),
                    ("phis0init", "V", "initial guess of the terminal potential")):
        add("cycling protocol", "liion2/cdc1", n, u, d)
    # Implicit values that the XML does not store but the model report prints (compiled variables and solver
    # settings of docs/comsol_report/Jelly Roll.html; see docs/comsol_report/equations.md and guide section 28).
    REPORT = "printed in the COMSOL model report (docs/comsol_report), section "
    for rid, grp, node, name, expr, si, unit, descr, note in (
        ("cl_denom", "electrolyte", "liion2 (pce1, pce2, sep1)", "cl_denom", "max(0.1[mol/m^3],cl2)", "0.1", "mol/m^3",
         "floor of c_l in the diffusion-potential term of the electrolyte current", REPORT + "2.4.11.11; inactive above 0.1 mol/m3"),
        ("kin_cl_floor", "kinetics", "liion2/pce*/per1", "cl_wrap2", "max(1[mol/m^3],cl2)/cl_ref", "1", "mol/m^3",
         "floor of c_l in the anodic concentration factor (c_l/c_l,ref)^alpha_a", REPORT + "2.4.11.15.7"),
        ("kin_cl_cathodic", "kinetics", "liion2/pce*/per1", "cl_wrap3", "if(cl2<eps,eps,if(cl2>1[mol/m^3],1,cl2/1[mol/m^3]))", "1", "mol/m^3",
         "scale of the cathodic exponential below c_l = 1 mol/m3", REPORT + "2.4.11.15.7"),
        ("kin_window", "kinetics", "liion2/pce*/per1", "cs_ref_low, cs_ref_high", "0.001*csmax, 0.999*csmax", "0.001; 0.999", "1",
         "stoichiometry window outside which first-order insertion kinetics apply (E_eq frozen at the edge, nojac)", REPORT + "2.4.11.15.7; xpolsoc = 1e-3"),
        ("Etherm", "heat", "liion2/pce*/per1", "Etherm_per1", "Eeq_per1+dEeqdT_per1*T", "", "V",
         "'thermoneutral voltage' used only in the approximate mixing heat", REPORT + "2.4.12.16.8; documented form is Eeq - T dEeq/dT (UG p. 311): guide A22"),
        ("Qmix_tot", "heat", "liion2/pce*/per1", "Qmix_tot_pce*", "iv_per1*(Etherm-subst(Etherm,cs_surface,cs_average))", "", "W/m^3",
         "approximate heat of mixing, part of liion2.Qh (UseApproximateHeatOfMixing = 1)", REPORT + "2.4.11.15.7; guide A6 (closed), A23"),
        ("cdi_type", "study", "std2/cdi", "current distribution type", "primary (default)", "", "",
         "initialisation: phis - phil = Eeq constraint, iv = 0; potentials, Icell, phis0 solved; cl, cs, T frozen", REPORT + "2.4.12.14, 3.3.1.2; UG p. 64; guide A21"),
        ("ht_Tref", "heat transfer", "ht", "reference temperature", "293.15[K]", "293.15", "K",
         "Heat Transfer in Solids reference temperature (user defined)", REPORT + "2.5.1.2"),
        ("scale_Icell", "solver", "sol3/s1", "scale (Icell, phis0)", "17", "17", "1",
         "automatic scale of the cycling globals in the initialisation solve", "stationary solver log (report 3.3, dmodel.xml)"),
    ):
        rows.append([f"report:{rid}", grp, node, name, expr, si, unit, descr, "yes", "", "", "", STATUS_SETTING, note])
    rows += VERIFIED_EXTRA
    rows += air_rows()
    for r in rows:
        if r[0] in VERIFIED:
            st, prim, doi, note = VERIFIED[r[0]]
            r[10], r[11], r[12], r[13] = prim, doi, st, note
    missing = set(VERIFIED) - {r[0] for r in rows}
    if missing:
        raise SystemExit(f"VERIFIED ids not found in the parameter rows: {sorted(missing)}")
    with open(os.path.join(out, "parameters.csv"), "w", newline="") as f:
        f.write("# Parameters of 3D_prismatic_cell_compact.mph, generated by scripts/build_data.py (values read from the .mph).\n")
        f.write("# value_SI: SI value as COMSOL evaluated it (globals) or parsed from the expression; blank if not a plain number.\n")
        f.write("# status vocabulary: 'from COMSOL model, primary source NOT yet opened' until someone opens the PDF and records\n")
        f.write("#   page/table/equation in the notes column. 'no source stated' means the .mph carries no citation.\n")
        f.write("# 2026-10-12: the eight primary PDFs (literature/primary/) were opened; 'verified' rows give page/table/eq.;\n")
        f.write("#   'DIFFERS' rows keep the model's value (user decision 7); docs/primary_source_verification.md has the details.\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(H)
        w.writerows(rows)
    print(f"parameters.csv: {len(rows)} rows")

    # ---- tables
    def table(feature_path, fname, xname, yname, header):
        el = find_feature(root, feature_path)
        tab = None
        for p in el.findall("propertyValue"):
            if p.get("name") == "p:table":
                tab = p.get("valueMatrix") or p.get("value")
        rws = [re.findall(r"'((?:[^']|'')*)'", r) for r in tab.split("|")[1:]]
        kept = [r for r in rws if len(r) == 2 and r[0].strip() and r[1].strip()]
        dropped = len(rws) - len(kept)
        with open(os.path.join(out, "tables", fname), "w", newline="") as f:
            for line in header:
                f.write("# " + line + "\n")
            if dropped:
                f.write(f"# {dropped} empty row(s) in the COMSOL table were dropped\n")
            w = csv.writer(f, lineterminator="\n")
            w.writerow([xname, yname])
            for r in kept:
                w.writerow([r[0].strip(), r[1].strip()])
        return len(kept)

    n1 = table("mat7/ElectrodePotential/int1", "Eeq_pos_LMO.csv", "soc", "Eeq_V", [
        "LMO equilibrium potential Eeq_int1(soc) at 298 K; soc = c_s/22860 mol m^-3",
        "COMSOL: mat7 'LMO, LiMn2O4 Spinel (Positive, Li-ion Battery)' > Equilibrium potential > Interpolation 1",
        "interpolation: piecewise cubic; extrapolation: linear (as set in the .mph)",
        "COMSOL-stated source: " + SW2003[0] + ", doi " + SW2003[1],
        "primary source: " + DOYLE1996[0] + ", Eq. B-1 (p. 1902); S&W 2003 took the OCP from Doyle et al. (p. A99)",
        "status: verified, DIFFERS slightly: the table lies 0.1-3.2 mV above Eq. B-1 (largest at y = 0.75-0.8); kept"])
    n2 = table("mat7/ElectrodePotential/int2", "dEeqdT_pos_LMO.csv", "soc", "dEeqdT_V_per_K", [
        "LMO entropic coefficient dEeq/dT(soc) [V/K]",
        "COMSOL: mat7 > Equilibrium potential > Interpolation 2; interpolation: piecewise cubic; extrapolation: COMSOL default",
        "COMSOL-stated source: " + SW2003[0] + ", doi " + SW2003[1],
        "status: verified against S&W 2003 Eq. 7 (p. A100, mV/K): within 0.02 mV/K over most of the range; 0.05-0.06 mV/K at",
        "  y = 0.545-0.59 and 0.18 mV/K at y = 0.15 (points apparently read from the data of their Fig. 2); kept"])
    n3 = table("mat4/ElectrolyteConductivity/int1", "electrolyte_conductivity.csv", "c_over_cref", "kappa_S_per_m", [
        "LiPF6 in 1:2 EC:DMC with p(VdF-HFP) (plasticized polymer electrolyte): kappa(c) [S/m] vs c/c_ref, c_ref = 1000 mol m^-3",
        "COMSOL: mat4 > Electrolyte conductivity > Interpolation 1 (sigmal_int1); interpolation/extrapolation: COMSOL defaults",
        "COMSOL-stated source: " + DOYLE1996[0] + ", doi " + DOYLE1996[1],
        "status: verified: equals Doyle 1996 Eq. 2 (p. 1891) at every point to 4 digits; Eq. 2 is stated valid for 0.10-4.0 M"])
    # global Eeq_neg is not under a Material; read it from the ModelParam-level function list
    for el in root.iter("FunctionFeature"):
        pv = {p.get("name"): p for p in el.findall("propertyValue")}
        if "p:funcname" in pv and pv["p:funcname"].get("value") == "Eeq_neg":
            tab = pv["p:table"].get("valueMatrix")
            rws = [re.findall(r"'((?:[^']|'')*)'", r) for r in tab.split("|")[1:]]
            with open(os.path.join(out, "tables", "Eeq_neg.csv"), "w", newline="") as f:
                for line in ["Negative-electrode equilibrium potential Eeq_neg(x) [V vs Li], x = c_s,surf/csmax_neg (26390 mol m^-3)",
                             "COMSOL: global Interpolation 1 (int1), imported from file li_battery_1d_Eeq_neg.txt",
                             "interpolation: cubic spline; extrapolation: 'interior' (nearest function) as set in the .mph",
                             "no dE/dT for the negative: per1 dEeqdT = 0 (user-defined), so the negative makes no reversible heat",
                             "source not stated in the .mph; primary source found: " + DOYLE1996[0] + ", Eq. B-2 (p. 1902):",
                             "  U = -0.16 + 1.32 exp(-3.0 x) + 10.0 exp(-2000.0 x) (MCMB 25-10 coke, 25 C, Fig. B-2 range 0 < x < 0.7)",
                             "status: verified: the 14 points equal Eq. B-2 to 4.2e-5 V (4-decimal rounding)"]:
                    f.write("# " + line + "\n")
                w = csv.writer(f, lineterminator="\n")
                w.writerow(["x", "Eeq_V"])
                for r in rws:
                    w.writerow([r[0].strip(), r[1].strip()])
    print(f"tables: Eeq_pos {n1}, dEeqdT_pos {n2}, kappa {n3}, Eeq_neg")

    # ---- geometry
    gv = {k: v[1] for k, v in g.items()}
    geo = [
        ("cell outer x (width)", "0.175", "m", "mesh1.mphbin vertex bounding box; slide 3 says 175 mm"),
        ("cell outer y (thickness)", "0.0265", "m", "mesh1.mphbin vertex bounding box; slide 3 says 27 mm"),
        ("cell outer z extent", "0.108", "m", "mesh1.mphbin: z 0.097 to 0.205 m; slide 3 dimension '96 mm' is the jelly-roll height (H_jr = 95.5 mm)"),
        ("can bottom thickness", "0.001", "m", "domain 1 steel, z 0.097-0.098 (geometry_domains.csv)"),
        ("can wall thickness x / y", "0.00075 / 0.0006", "m", "air domain 3 starts 0.75 mm / 0.6 mm inside the can (geometry_domains.csv)"),
        ("lid (top cap) z range", "0.198-0.200", "m", "domain 1607 steel"),
        ("insulating plate z range", "0.1935-0.198", "m", "domain 1608 rubber"),
        ("jelly rolls", "2", "-", "Mirror 1 about y = 0 in the work plane"),
        ("roll centres (work-plane y)", f"+/-{gv['y_postion']}", "m", "y_postion"),
        ("roll width W_roll", gv["W_roll"], "m", "Th_roll + 2*75 mm"),
        ("roll thickness Th_roll", gv["Th_roll"], "m", ""),
        ("roll height H_jr", gv["H_jr"], "m", "extrusion distance of every layer"),
        ("roll z range (global)", "0.098-0.1935", "m", "geometry_domains.csv (cores 228/229)"),
        ("windings per roll N_units", gv["N_units"], "-", ""),
        ("unit thickness L_unit", gv["L_unit"], "m", "sep|neg|Cu|neg|sep|pos|Al|pos"),
        ("layers in left end semicircle (c1)", "65", "-", "outer radius Th_roll/2, 8 units + 1 separator"),
        ("layers in right end semicircle (c3)", "57", "-", "outer radius (Th_roll - L_unit)/2, centre offset +L_unit/2"),
        ("tab footprint width", "0.018", "m", "3*w_cc (rectangles r32-r35)"),
        ("tab height H_tab", gv["H_tab"], "m", "extrusion of foil faces above the roll"),
        ("positive tabs global x", "0.0295-0.0475", "m", "geometry_domains.csv domains 1619-1634 (16 tabs, Al 9 um)"),
        ("negative tabs global x", "0.1295-0.1475", "m", "geometry_domains.csv domains 1637-1652 (16 tabs, Cu 13 um)"),
        ("work plane origin (global)", "(0.0875, 0.01325, 0.1935)", "m", "p:buildwpmatrix of wp1; local x = -X, local y = -Y (inferred)"),
        ("geometry entities", "1659 domains, 6812 boundaries, 8890 edges, 3786 vertices (after Collapse Faces 1; Form Assembly: 6818/8900/3790)", "-", "model report section 2.2 Geometry statistics; Form Assembly build message"),
        ("positive electrode volume, all 400 domains", "1.2230e-4", "m^3", "geometry_domains.csv"),
        ("positive electrode volume in intop3 (374 domains)", "1.1461275860e-4", "m^3", "capacity integral; 26 unpaired domains excluded; sum of the 374 intop3 domains in geometry_domains.csv"),
        ("1C current Qcell/3600", "17.21", "A", "intop3 volume x 21190 x 0.89 x F x 0.297 / 3600; slide 12 says ~17 A; log scale 17"),
    ]
    with open(os.path.join(out, "geometry.csv"), "w", newline="") as f:
        f.write("# Cell and jelly-roll geometry. Sources: dmodel.xml geometry sequence (parameters), decoded mesh (scripts/decode_mesh_geometry.py), pptx slide 3.\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["quantity", "value", "unit", "source"])
        w.writerows(geo)

    # ---- protocol (event timeline from the decoded probe table and the solver log)
    proto = [
        ("discharge, constant current", "0", "3079.165", "I = -Qcell/3600 = -17.2 A until E_cell <= Vmin 2.8 V",
         "switch time from comsol_cell_voltage_probe.csv (E = 2.787 V, detected one step late; interpolated 2.8 V crossing 3060.6 s); slide 12 says 3075 s"),
        ("rest after discharge", "3079.165", "3584.165", "I = 0; setting tredch = 500 s, but the reference rest lasted 505.000 s (ambiguity A19)", "probe table; slide 12 says until 3580 s"),
        ("charge, constant current", "3584.165", "6143.434", "I = +Qcell/3600 until E_cell >= Vmax 4.2 V",
         "probe table and solver log 'Implicit event 4 triggered at 6143.4' (E = 4.2144 V after an 84 s step; interpolated 4.2 V crossing 6067.7 s); slide 12 says 6144 s"),
        ("charge, constant voltage", "6143.434", "7297.849", "E_cell = 4.2 V until I <= Qcell/3600/20",
         "solver log 'Implicit event 0 triggered at 7297.8'"),
        ("rest after charge", "7297.849", "7802.849", "I = 0; setting trech = 500 s, reference rest lasted 505.000 s (A19); then cycle_counter = 1 stops the solver",
         "solver log 'Implicit event 1 triggered at 7802.8'; stop condition cycle_counter > 0"),
    ]
    with open(os.path.join(out, "protocol.csv"), "w", newline="") as f:
        f.write("# Charge-discharge protocol of the COMSOL study (liion2/cdc1) and the event times it produced.\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["step", "t_start_s", "t_end_s", "control", "source"])
        w.writerows(proto)

    # ---- solver settings
    sol = [
        ("study step 1", "Current Distribution Initialization (stationary; potentials only)", "std2/cdi", "stol 1e-4"),
        ("study step 2", "Time Dependent, output times range(0,60,8000) s", "std2/time", "rtol 1e-3"),
        ("time stepping", "BDF, max order 2, initial step 1 s, events stored before/after", "sol3/t1",
         "estrat = exclude (algebraic variables excluded from error estimate); mass matrix 'lumped'"),
        ("absolute tolerance", "global factor 0.1 on manual scales (cl 1000, cs 1e4, phi 1)", "sol3/v2, sol3/t1", ""),
        ("nonlinear solver (transient)", "Segregated, 5 groups: [phil, phis, cycling states, Icell, phis0], [cl], [cs_neg], [cs_pos], [T]",
         "sol3/t1/se1", "max 10 segregated iterations, Anderson acceleration; group 1 Jacobian every iteration"),
        ("nonlinear solver (initialization)", "Fully coupled, damped Newton, min damping 1e-6, max 50 iterations", "sol3/s1/fc1", ""),
        ("linear solver", "direct, PARDISO (AMG/GMG iterative options present but disabled)", "sol3/*/d1", ""),
        ("degrees of freedom", "CDI step: 883557 solved (phil 446964 + phis 436591 + Icell + phis0) + 881738 internal boundary-flux; time-dependent: about 6.63e6 (derived, data/comsol_dof_count.csv)", "stationary solver log; scripts/report_dof_count.py", "the stored transient log does not print its count"),
        ("run time", "42102 s (11 h 42 min) transient, 24 cores, 55.5 GB physical / 107 GB virtual", "transient solver log", "COMSOL 6.4.0.343"),
        ("time steps", "173 steps to t = 7802.8 s (log tail shows steps 119-173)", "transient solver log", ""),
        ("mesh", "hex 506880, tet 67984, prism 37952, pyramid 3552; 607456 vertices", "mesh1.mphbin + dmodel.xml buildOutput", ""),
        ("particle mesh", "10 elements per particle, vertices at (i/10)^(1/3)", "liion2_pce*_pin1_xdim", ""),
    ]
    with open(os.path.join(out, "solver_settings.csv"), "w", newline="") as f:
        f.write("# COMSOL study and solver settings (from dmodel.xml); these are the reference run's numerics, not ours.\n")
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item", "setting", "comsol_node", "detail"])
        w.writerows(sol)
    print("geometry.csv, protocol.csv, solver_settings.csv written")


if __name__ == "__main__":
    main()
