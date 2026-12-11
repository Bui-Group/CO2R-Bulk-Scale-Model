# Face reconstruction and smooth upwinding (guide §9.3, hazard 2). Generic in their arguments (AD through all of them).

"Smooth upwind sign s_ε(ṁ) = ṁ/√(ṁ² + δ²), δ = ε_up ρ_cf U_cf A_f (a constant of the face)."
smooth_sign(mdot, delta) = mdot / sqrt(mdot^2 + delta^2)

"Smooth positive part P_δ(x) = ½(x + √(x² + δ⁴)) of the van Albada numerator (guide §9.3)."
pos_delta(x, delta) = 0.5 * (x + sqrt(x^2 + delta^4))

"""
The smooth van Albada slope (guide §9.3): (P_δ(s₋s₊) + ε²)(s₋ + s₊)/(s₋² + s₊² + 2ε²); C^∞, TVD to O(ε²), equal slopes
reproduced to O(δ⁴/s⁴), O(ε²/|s|) at an extremum.
"""
va_slope(sm, sp, eps, delta) = (pos_delta(sm * sp, delta) + eps^2) * (sm + sp) / (sm^2 + sp^2 + 2 * eps^2)

"Left-side face value from LL, L, R (positions xLL, xL, xR) at the face position xf."
recon_left(fLL, fL, fR, xLL, xL, xR, xf, eps, delta) =
    fL + va_slope((fL - fLL) / (xL - xLL), (fR - fL) / (xR - xL), eps, delta) * (xf - xL)

"Right-side face value from L, R, RR."
recon_right(fL, fR, fRR, xL, xR, xRR, xf, eps, delta) =
    fR - va_slope((fRR - fR) / (xRR - xR), (fR - fL) / (xR - xL), eps, delta) * (xR - xf)

"Smooth-upwind blend of the two reconstructions: ½(1 + s) φ_L + ½(1 − s) φ_R."
upwind_blend(s, fL, fR) = 0.5 * (1 + s) * fL + 0.5 * (1 - s) * fR

"""
The smooth flux split of an outlet face (finding F2-5): ṁ⁺ = (ṁ + √(ṁ² + δ²))/2 ≥ 0 carries the cell value out, ṁ⁻ =
(ṁ − √(ṁ² + δ²))/2 ≤ 0 brings the ambient value in; ṁ⁺ + ṁ⁻ = ṁ. Unlike ṁ × upwind_blend(s, φ_c, φ_amb), whose ambient
coefficient ṁ(1 − s)/2 is positive for outflow (a sink of ambient material independent of the cell's own value), every
coefficient has the sign of a physical in- or outflow, so a scalar that vanishes in the cell is never driven negative.
The two algebraically equal forms of each part are chosen by the sign of ṁ only to avoid cancellation.
"""
function split_flux(mf, delta, fc, famb)
    r = sqrt(mf^2 + delta^2)
    mp, mm = mf >= 0 ? ((mf + r) / 2, -delta^2 / (2 * (r + mf))) : (delta^2 / (2 * (r - mf)), (mf - r) / 2)
    return mp * fc + mm * famb
end

"""
The smooth minimum of the eddy-dissipation rate in log form (§4.5): ln m_n(a₁, a₂, a₃) = −(1/n) logsumexp(−n ln a_k), from the
logarithms of the three arguments. The max inside logsumexp is a floating-point device: the value and every derivative are
the same on either side of a switch of the maximising index (no kink). m_n ≤ min a_k; m_n → min as n → ∞; m_n(c a) = c m_n(a).
"""
function smooth_min_log(n, la1, la2, la3)
    x1, x2, x3 = -n * la1, -n * la2, -n * la3
    xm = max(x1, x2, x3)
    return -(xm + log(exp(x1 - xm) + exp(x2 - xm) + exp(x3 - xm))) / n
end

