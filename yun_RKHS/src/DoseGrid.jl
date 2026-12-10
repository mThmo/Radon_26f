### Dose grid: data-level noise parameters from config/dose_grid.toml (bd blkMgc-83s; primer writeup/primers/dose_levels.md) ###
# A noise level is (dose, Gaussian share). The share s fixes the model's log-domain σ relative to the Poisson variance at the
# median ray through the object:  σ² = s/(1-s) / λ_med,  λ_med = I0 e^{-median p}.  This keeps "how Gaussian is the noise"
# comparable across doses (a fixed σ would be negligible at low dose and dominant at high dose).
module DoseGrid

using TOML, Statistics

export NoiseLevel, load_grid, noise_levels, p_max_for, effective_I0, sigma_for_share, gauss_share, DEFAULT_GRID

const DEFAULT_GRID = joinpath(dirname(@__DIR__), "config", "dose_grid.toml")

"""A noise level. `I0` = nominal dose from the grid; `share` = Gaussian share (NaN for fixed-σ levels, which set `σ` instead)."""
struct NoiseLevel
    name::String
    dose::String
    I0::Float64
    share::Float64
    σ::Float64          # NaN unless fixed
end
isfixed(l::NoiseLevel) = !isnan(l.σ)

load_grid(path::AbstractString=DEFAULT_GRID) = TOML.parsefile(path)

"""Noise levels of a section ("benchmark" or "report"): every dose × share, then the listed fixed levels."""
function noise_levels(grid, section::AbstractString="benchmark")
    sec = grid[section]; out = NoiseLevel[]
    for d in sec["doses"], s in sec["gauss_shares"]
        0 <= s < 1 || throw(ArgumentError("gauss share must be in [0, 1): $s"))
        push!(out, NoiseLevel("$(d)_s$(round(Int, 100s))", d, float(grid["doses"][d]), float(s), NaN))
    end
    for f in get(sec, "fixed", String[])
        I0, σ = grid["fixed"][f]
        push!(out, NoiseLevel(f, f, float(I0), NaN, float(σ)))
    end
    return out
end

p_max_for(grid, phantom::AbstractString) = float(get(grid["phantoms"], phantom, grid["phantoms"]["default"])["p_max"])

"""Photons per detector bin per view actually simulated, after the [scan] dose_matching rule, for a scan with `angles` views."""
function effective_I0(grid, I0::Real, angles::Integer)
    m = grid["scan"]["dose_matching"]
    m == "per_view" && return float(I0)
    m == "total" && return float(I0) * grid["scan"]["reference_views"] / angles
    throw(ArgumentError("unknown dose_matching \"$m\""))
end

"""Median λ over rays through the object (p ≥ floor·max p) of the rescaled line integrals `p`."""
function lambda_med(p::AbstractArray, I0::Real; floor::Real=0.01)
    pm = maximum(p); inside = p[p .>= floor * pm]
    return I0 * exp(-median(inside))
end

"""Log-domain σ giving Gaussian share `s` at the median object ray (σ = 0 for s = 0)."""
sigma_for_share(p::AbstractArray, I0::Real, s::Real; floor::Real=0.01) =
    s == 0 ? 0.0 : sqrt(s / (1 - s) / lambda_med(p, I0; floor=floor))

"""Gaussian share σ²/(1/λ + σ²) of the log-domain variance at photon count λ."""
gauss_share(λ, σ) = σ^2 / (1 / λ + σ^2)

"""(I0_view, σ) for level `l` on rescaled line integrals `p` with `angles` views."""
function resolve(grid, l::NoiseLevel, p::AbstractArray, angles::Integer)
    I0v = effective_I0(grid, l.I0, angles)
    σ = isfixed(l) ? l.σ : sigma_for_share(p, I0v, l.share; floor=grid["scan"]["median_p_floor"])
    return I0v, σ
end
export resolve, isfixed

end # module
