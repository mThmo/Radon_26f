module KRRender
# Evaluate a Gaussian-kernel reconstruction f̂(z) = Σ_ij α_ij P*_{R_i}(k̃_{x_j})(z) at ANY grid of points.
# Uses the same closed form as Yun's thrd_gbckproj (KernelTomoRecons.jl) but never stores the M²×NM backprojection
# matrix, so it works for large problems and for output grids finer than the detector grid ("interpolation":
# f̂ is a smooth function, not a pixel array).

using SpecialFunctions: erf

export kr_render

"""
    kr_render(α, M, Φ, γ, Mout) -> Matrix{Float64} (Mout × Mout)

`α` = coefficients (length M·N, column-major over (detector j, angle i) as in KernelTomoRecons),
`M` = detector points used in the fit (grid x_j = -1 + (j-1)/div(M,2)), `Φ` = angles (rad), `γ` = kernel parameter.
Evaluates f̂ on the Mout×Mout grid z = -1 + (k-1)/div(Mout,2) (same convention as Yun's code; Mout = M reproduces
`reshape(back * α, M, M)` exactly).
"""
function kr_render(α::Vector{Float64}, M::Int, Φ::Vector{Float64}, γ::Integer, Mout::Int)::Matrix{Float64}
    N = length(Φ); @assert length(α) == M * N
    xs = [-1 + (j - 1) / div(M, 2) for j in 1:M]
    hw = [sqrt(max(1 - x^2, 0.0)) for x in xs]
    cs, sn = cos.(Φ), sin.(Φ)
    sg = sqrt(float(γ)); pref = 0.5 * sqrt(pi / γ)
    out = zeros(Mout, Mout)
    Threads.@threads for k1 in 1:Mout
        zx = -1 + (k1 - 1) / div(Mout, 2)
        for k2 in 1:Mout
            zy = -1 + (k2 - 1) / div(Mout, 2)
            (zx^2 + zy^2 < 1) || continue
            acc = 0.0
            for i in 1:N
                μ1 = cs[i] * zx - sn[i] * zy
                μ2 = sn[i] * zx + cs[i] * zy
                base = (i - 1) * M
                @inbounds for j in 1:M
                    d = xs[j] - μ1
                    e = exp(-γ * d * d)
                    e < 1e-300 && continue
                    acc += α[base+j] * e * (erf(sg * (hw[j] - μ2)) - erf(sg * (-hw[j] - μ2)))
                end
            end
            out[k2, k1] = pref * acc
        end
    end
    return out
end

end # module
