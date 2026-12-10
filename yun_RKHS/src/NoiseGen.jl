module NoiseGen
# Poisson + log-domain Gaussian noise for a sinogram, with strength independent of the phantom's scale.
#
# Pipeline (same order as FBP_implementation/noise.py: Poisson first, then Gaussian):
#   1. rescale line integrals so that max p = p_max      (phantom-independent attenuation scale)
#   2. counts N ~ Poisson(I0 * e^{-p})                    (I0 = photons per ray: THE dose knob; zeros kept)
#   3. y = -log(max(N,1) / I0) + ε,  ε ~ N(0, σ²)         (σ in the rescaled line-integral units)
#   4. pseudo-counts Ñ = N e^{-ε}                         (what PoissonKR's solver consumes; Ñ = 0 when N = 0)
# Var(y) ≈ e^{p}/I0 + σ², matching the model in poisson_normal_equations.tex. In count terms ε is a random
# multiplicative gain, so Var(Ñ) ≈ λ + σ²λ²: the negative-binomial variance used by the solver's loss.
# The "strength of λ" is controlled by I0 alone: scaling I0 scales every λ_ij, whatever the phantom.
# Only the log-domain data y need the clamp max(N,1); the Poisson/NB solver uses zeros exactly.

using Random
using Distributions: Poisson

export NoisySinogram, noisy_sinogram

struct NoisySinogram
    p::Matrix{Float64}        # true line integrals (rescaled, max = p_max)
    counts::Matrix{Float64}   # raw Poisson counts (may be 0)
    y::Matrix{Float64}        # noisy line-integral data, = -log(max(counts,1)/I0) + ε   (for FBP / Gaussian-loss KR)
    pseudo::Matrix{Float64}   # counts .* exp(-ε): non-integer pseudo-counts for the Poisson / PG solver
    scale::Float64            # rescale factor s: p = s * sino  (divide reconstructions by s)
    I0::Float64
    σ::Float64
end

"""
    noisy_sinogram(sino_scaled; I0=1e3, σ=0.0, p_max=5.0, rng=Random.default_rng()) -> NoisySinogram

`sino_scaled` is the noiseless sinogram in unit-ball units (skimage radon ./ div(M,2)).
`σ` is the Gaussian standard deviation in rescaled line-integral units (σ² = variance); σ = 0 gives pure Poisson.
Reconstruct `y` (log-domain methods) or `pseudo` (PoissonKR), then divide the image by `ns.scale`.
"""
function noisy_sinogram(sino_scaled::Matrix{Float64}; I0::Real=1e3, σ::Real=0.0, p_max::Real=5.0,
                        rng=Random.default_rng())::NoisySinogram
    m = maximum(sino_scaled)
    m > 0 || throw(ArgumentError("sinogram must have a positive maximum"))
    s = p_max / m
    minimum(sino_scaled) < -1e-8 * m && @warn "noisy_sinogram: negative line integrals (negative attenuation) clamped to 0; use a non-negative phantom" minimum(sino_scaled)
    p = max.(s .* sino_scaled, 0.0)
    counts = [float(rand(rng, Poisson(I0 * exp(-q)))) for q in p]
    ε = σ .* randn(rng, size(p))
    y = -log.(max.(counts, 1.0) ./ I0) .+ ε
    return NoisySinogram(p, counts, y, counts .* exp.(-ε), s, float(I0), float(σ))
end

end # module
