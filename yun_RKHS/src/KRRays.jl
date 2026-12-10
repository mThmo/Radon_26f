module KRRays
# Gaussian-kernel KR for an ARBITRARY set of rays (angle φ_r, detector position x_r), e.g. a uniform grid plus extra,
# denser detector samples for rays through a region of interest. Plus an analytic Shepp-Logan phantom (exact image and
# exact line integrals at any resolution) in the coordinates of Yun's code.
#
# Conventions (match KernelTomoRecons.thrd_gbckproj): a ray (φ, x) is the line {z : cos φ · z_x - sin φ · z_y = x} in the
# unit disc; images are indexed [row = z_y, column = z_x] on the grid -1 + (k-1)/div(M,2).

using LinearAlgebra
using SpecialFunctions: erf

export gram_rays, render_rays, sl_image, sl_projection, SL_ELLIPSES

## ------------------------------------------------------------------ Gram matrix for arbitrary rays
"""
    gram_rays(φ, x, γ; gind, ginn) -> Symmetric Gram matrix

W[r, s] = ⟨P*_{φ_r} k̃_{x_r}, P*_{φ_s} k̃_{x_s}⟩, computed with Yun's closed forms: `gind(x_r, x_s, γ)` when φ_r = φ_s,
`ginn(x_r, x_s, φ_r - φ_s, 0.0, γ)` otherwise (pass KernelTomoRecons.gind_ker / ginn_pr).
"""
function gram_rays(φ::Vector{Float64}, x::Vector{Float64}, γ::Integer; gind, ginn)
    n = length(φ); W = zeros(n, n); g = Int64(γ)
    Threads.@threads for s in 1:n
        for r in 1:s
            v = φ[r] == φ[s] ? gind(x[r], x[s], g) : ginn(x[r], x[s], φ[r] - φ[s], 0.0, g)
            @inbounds W[r, s] = v
            @inbounds W[s, r] = v
        end
    end
    return Symmetric(W)
end

## ------------------------------------------------------------------ evaluation of f̂ at arbitrary points
"""
    render_rays(α, φ, x, γ, zxs, zys) -> Matrix (length(zys) × length(zxs))

f̂(z) = Σ_r α_r P*_{φ_r}(k̃_{x_r})(z) on the tensor grid zxs × zys (any points; outside the unit disc → 0).
"""
function render_rays(α::Vector{Float64}, φ::Vector{Float64}, x::Vector{Float64}, γ::Integer,
                     zxs::AbstractVector{<:Real}, zys::AbstractVector{<:Real})
    n = length(α); cs, sn = cos.(φ), sin.(φ); hw = sqrt.(max.(1 .- x .^ 2, 0.0))
    sg = sqrt(float(γ)); pref = 0.5 * sqrt(pi / γ); cut = 40.0 / γ          # exp(-γ d²) < e^-40 beyond |d| > sqrt(40/γ)
    out = zeros(length(zys), length(zxs))
    Threads.@threads for k1 in eachindex(zxs)
        zx = zxs[k1]
        for k2 in eachindex(zys)
            zy = zys[k2]
            (zx^2 + zy^2 < 1) || continue
            acc = 0.0
            @inbounds for r in 1:n
                μ1 = cs[r] * zx - sn[r] * zy
                d = x[r] - μ1
                d * d > cut && continue
                μ2 = sn[r] * zx + cs[r] * zy
                acc += α[r] * exp(-γ * d * d) * (erf(sg * (hw[r] - μ2)) - erf(sg * (-hw[r] - μ2)))
            end
            out[k2, k1] = pref * acc
        end
    end
    return out
end

## ------------------------------------------------------------------ analytic Shepp-Logan (same parameters as PhantomImage.jl)
const SL_ELLIPSES = let
    cx = [0, 0, 0.22, -0.22, 0, 0, 0, -0.08, 0, 0.06]
    cy = [0, -0.0184, 0, 0, 0.35, 0.1, -0.1, -0.605, -0.605, -0.605]
    a  = [0.69, 0.6624, 0.11, 0.16, 0.21, 0.046, 0.046, 0.046, 0.023, 0.023]
    b  = [0.92, 0.874, 0.31, 0.41, 0.25, 0.046, 0.046, 0.023, 0.023, 0.046]
    th = [0, 0, -18.0, 18.0, 0, 0, 0, 0, 0, 0]
    ρ  = [1, -0.8, -0.2, -0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]     # high-contrast gray levels (PhantomImage default)
    [(cx[l], cy[l], a[l], b[l], deg2rad(th[l]), ρ[l]) for l in eachindex(cx)]
end

"Exact phantom value at (zx, zy) (times `scale`); matches PhantomImage.shepp_logan on its pixel centres."
function sl_image(zx::Real, zy::Real; scale=10.0)
    v = 0.0
    for (cx, cy, a, b, t, ρ) in SL_ELLIPSES
        c, s = cos(t), sin(t)
        ξ = c * (zx - cx) + s * (zy - cy); η = s * (zx - cx) - c * (zy - cy)
        (ξ / a)^2 + (η / b)^2 < 1 && (v += ρ)
    end
    return scale * v
end

"Exact line integral of the phantom along the ray (φ, x) (times `scale`)."
function sl_projection(φ::Real, x::Real; scale=10.0)
    u = (cos(φ), -sin(φ)); v = 0.0
    for (cx, cy, a, b, t, ρ) in SL_ELLIPSES
        c, s = cos(t), sin(t)
        A = u[1] * c + u[2] * s; B = u[1] * s - u[2] * c      # u·e1, u·e2 with e1 = (c, s), e2 = (s, -c)
        d = x - (u[1] * cx + u[2] * cy)
        q = a^2 * A^2 + b^2 * B^2
        disc = q - d^2
        disc > 0 && (v += ρ * 2a * b * sqrt(disc) / q)
    end
    return scale * v
end

end # module
