module KR3D
# Kernel reconstruction (Yun & Panaretos) in 3D, parallel beam: the n = 3 case of their R^n theory.
#
# A ray k is the chord of the unit ball  {a_k + t u_k : |t| ≤ h_k},  u_k ∈ S² its direction, a_k = x₁e₁ + x₂e₂ its detector point
# (e₁, e₂ ⊥ u_k), h_k = √(1 - |a_k|²). With the Gaussian kernel K(z, z') = exp(-γ|z - z'|²):
#
#   Gram entry   W_kl = ∫∫ exp(-γ |a_k + s u_k - a_l - t u_l|²) ds dt          (s ∈ [-h_k, h_k], t ∈ [-h_l, h_l])
#   generator    g_k(z) = ∫ exp(-γ |z - a_k - t u_k|²) dt                      (the backprojected induced generator P*k̃)
#   estimate     f̂(z) = Σ_k α_k g_k(z)
#
# Closed forms. The exponent is a quadratic in (s, t):  |d + s u - t w|² = Q_min + (z - m)ᵀ A (z - m),  A = [1 -c; -c 1],
# c = u·w, d = a_k - a_l. So
#   * non-parallel (c² < 1): W = exp(-γ Q_min) · π / (γ √(1 - c²)) · P(rectangle) for the bivariate normal with mean m,
#     variances 1/(2γ(1-c²)) and correlation c, i.e. four bivariate normal CDFs. In 2D the lines intersect (Q_min = 0) and this
#     is Yun's `ginn_pr`; in 3D Q_min = squared distance between the two (skew) lines.
#   * parallel (u = ±w): both chords are centred at t = 0, so W = exp(-γ|d|²) · (F(√γ(h_k + h_l)) - F(√γ|h_k - h_l|)) / γ,
#     F(z) = √π z erf(z) + e^{-z²}; Yun's `gind_ker` with the detector distance now in the plane.
#   * generator: with t₀ = (z - a)·u and r² = |z - a|² - t₀², g(z) = exp(-γ r²) · √π/(2√γ) · (erf(√γ(h - t₀)) + erf(√γ(h + t₀))).
# A chord is symmetric, so (a, u) and (a, -u) are the same ray: we flip w so that c ≥ 0 (no near-antiparallel cancellation).
#
# The bivariate normal CDF is Genz's algorithm (Drezner-Wesolowsky / Gauss-Legendre), accurate to ~1e-15, rather than the
# Tsay-Ke approximation in KernelTomoRecons (fine in 2D, but in 3D small rectangle probabilities matter more).

using LinearAlgebra
using SpecialFunctions: erf, erfc

export Rays3D, fib_directions, make_rays, gram3d, render3d, ellipsoid_phantom, shepp3d, project_ellipsoids, voxelize

## ---------------------------------------------------------------- geometry
struct Rays3D
    u::Matrix{Float64}      # 3 × n directions
    a::Matrix{Float64}      # 3 × n detector points (a ⊥ u)
    h::Vector{Float64}      # half chord lengths
    dir::Vector{Int}        # direction index of each ray (CV folds hold out whole directions)
    x::Matrix{Float64}      # 2 × n detector coordinates (for drawing projection images)
end
Base.length(R::Rays3D) = length(R.h)

"`n` directions spread over the upper hemisphere (the Fibonacci points of the full sphere with z > 0); ±u give the same rays."
function fib_directions(n::Int)
    m = 2n; ga = π * (3 - √5); U = zeros(3, n); k = 0
    for i in 0:m-1
        z = 1 - (2i + 1) / m
        z > 0 || continue
        r = √(1 - z^2); k += 1; U[:, k] = [r * cos(i * ga), r * sin(i * ga), z]
    end
    return U
end

"Orthonormal detector basis (e₁, e₂) of the plane ⊥ u."
function detector_basis(u)
    t = abs(u[3]) < 0.9 ? [0.0, 0.0, 1.0] : [1.0, 0.0, 0.0]
    e1 = normalize(cross(u, t)); e2 = cross(u, e1)
    return e1, e2
end

"Rays for directions U (3 × D) and a P × P detector grid on [-1, 1]² (cell centres), keeping detector points with |x| ≤ rmax."
function make_rays(U::Matrix{Float64}, P::Int; rmax::Real=0.98)
    g = [-1 + (2k - 1) / P for k in 1:P]
    us, as, hs, ds, xs = Vector{Float64}[], Vector{Float64}[], Float64[], Int[], Vector{Float64}[]
    for d in axes(U, 2)
        u = U[:, d]; e1, e2 = detector_basis(u)
        for x2 in g, x1 in g
            r2 = x1^2 + x2^2
            r2 <= rmax^2 || continue
            push!(us, u); push!(as, x1 .* e1 .+ x2 .* e2); push!(hs, √(1 - r2)); push!(ds, d); push!(xs, [x1, x2])
        end
    end
    return Rays3D(reduce(hcat, us), reduce(hcat, as), hs, ds, reduce(hcat, xs))
end

## ---------------------------------------------------------------- bivariate normal CDF (Genz 2004, BVND)
const GL6 = ([0.1713244923791705, 0.3607615730481384, 0.4679139345726904], [0.9324695142031522, 0.6612093864662647, 0.2386191860831970])
const GL12 = ([0.04717533638651177, 0.1069393259953183, 0.1600783285433464, 0.2031674267230659, 0.2334925365383547, 0.2491470458134029],
              [0.9815606342467191, 0.9041172563704750, 0.7699026741943050, 0.5873179542866171, 0.3678314989981802, 0.1252334085114692])
const GL20 = ([0.01761400713915212, 0.04060142980038694, 0.06267204833410906, 0.08327674157670475, 0.1019301198172404,
               0.1181945319615184, 0.1316886384491766, 0.1420961093183821, 0.1491729864726037, 0.1527533871307259],
              [0.9931285991850949, 0.9639719272779138, 0.9122344282513259, 0.8391169718222188, 0.7463319064601508,
               0.6360536807265150, 0.5108670019508271, 0.3737060887154196, 0.2277858511416451, 0.07652652113349733])
Φ(x) = 0.5 * erfc(-x / √2)

"P(X > dh, Y > dk) for standard bivariate normal with correlation r (Genz's BVND)."
function bvnu(dh::Float64, dk::Float64, r::Float64)
    w, x = abs(r) < 0.3 ? GL6 : abs(r) < 0.75 ? GL12 : GL20
    h, k = dh, dk; hk = h * k; bvn = 0.0
    if abs(r) < 0.925
        hs = (h * h + k * k) / 2; asr = asin(r)
        for i in eachindex(w), s in (-1.0, 1.0)
            sn = sin(asr * (s * x[i] + 1) / 2)
            bvn += w[i] * exp((sn * hk - hs) / (1 - sn * sn))
        end
        bvn = bvn * asr / (4π) + Φ(-h) * Φ(-k)
    else
        if r < 0; k = -k; hk = -hk; end
        if abs(r) < 1
            as = (1 - r) * (1 + r); a = √as; bs = (h - k)^2; c = (4 - hk) / 8; d = (12 - hk) / 16
            bvn = a * exp(-(bs / as + hk) / 2) * (1 - c * (bs - as) * (1 - d * bs / 5) / 3 + c * d * as * as / 5)
            if hk > -160
                b = √bs
                bvn -= exp(-hk / 2) * √(2π) * Φ(-b / a) * b * (1 - c * bs * (1 - d * bs / 5) / 3)
            end
            a /= 2
            for i in eachindex(w), s in (-1.0, 1.0)
                xs = (a * (s * x[i] + 1))^2; rs = √(1 - xs)
                asr = -(bs / xs + hk) / 2
                if asr > -100
                    bvn += a * w[i] * exp(asr) * (exp(-hk * (1 - rs) / (2 * (1 + rs))) / rs - (1 + c * xs * (1 + d * xs)))
                end
            end
            bvn = -bvn / (2π)
        end
        if r > 0
            bvn += Φ(-max(h, k))
        else
            bvn = -bvn
            if k > h
                bvn += h < 0 ? Φ(k) - Φ(h) : Φ(-h) - Φ(-k)
            end
        end
    end
    return max(0.0, min(1.0, bvn))
end
"P(X ≤ p, Y ≤ q), correlation r."
bvncdf(p, q, r) = bvnu(-Float64(p), -Float64(q), Float64(r))

## ---------------------------------------------------------------- kernel quantities
F(z) = √π * z * erf(z) + exp(-z^2)

"Gram entry between ray (a1, u1, h1) and ray (a2, u2, h2)."
function gram_entry(a1, u1, h1, a2, u2, h2, γ::Float64)
    c = u1[1] * u2[1] + u1[2] * u2[2] + u1[3] * u2[3]
    sg = c < 0 ? -1.0 : 1.0; c = abs(c)                                    # flip the second ray: same chord
    d1, d2, d3 = a1[1] - a2[1], a1[2] - a2[2], a1[3] - a2[3]; dd = d1^2 + d2^2 + d3^2
    if 1 - c < 1e-12                                                     # parallel
        sγ = √γ
        return exp(-γ * dd) * (F(sγ * (h1 + h2)) - F(sγ * abs(h1 - h2))) / γ
    end
    du = d1 * u1[1] + d2 * u1[2] + d3 * u1[3]
    dw = sg * (d1 * u2[1] + d2 * u2[2] + d3 * u2[3])
    # Q = dd + s² + t² - 2c s t + 2 s du - 2 t dw ;  minimiser m = -A⁻¹ b with b = (du, -dw)
    den = 1 - c^2
    ms = (-du + c * dw) / den; mt = (dw - c * du) / den
    Qmin = dd + du * ms - dw * mt
    Qmin = max(Qmin, 0.0)
    σ = 1 / √(2γ * den)
    p1, p0 = (h1 - ms) / σ, (-h1 - ms) / σ; q1, q0 = (h2 - mt) / σ, (-h2 - mt) / σ
    P = bvncdf(p1, q1, c) - bvncdf(p0, q1, c) - bvncdf(p1, q0, c) + bvncdf(p0, q0, c)
    return exp(-γ * Qmin) * π / (γ * √den) * max(P, 0.0)
end

"Gram matrix of the rays (symmetric, threaded over columns)."
function gram3d(R::Rays3D, γ::Real)
    n = length(R); W = Matrix{Float64}(undef, n, n); γ = Float64(γ)
    Threads.@threads for l in 1:n
        a2 = view(R.a, :, l); u2 = view(R.u, :, l); h2 = R.h[l]
        for k in 1:l
            W[k, l] = gram_entry(view(R.a, :, k), view(R.u, :, k), R.h[k], a2, u2, h2, γ)
        end
    end
    for l in 1:n, k in l+1:n; W[k, l] = W[l, k]; end
    return W
end

"Cross block W[T, S] between two ray sets (for CV prediction or new rays)."
function gram3d(RT::Rays3D, RS::Rays3D, γ::Real)
    W = Matrix{Float64}(undef, length(RT), length(RS)); γ = Float64(γ)
    Threads.@threads for l in 1:length(RS)
        for k in 1:length(RT)
            W[k, l] = gram_entry(view(RT.a, :, k), view(RT.u, :, k), RT.h[k], view(RS.a, :, l), view(RS.u, :, l), RS.h[l], γ)
        end
    end
    return W
end

"Generator g_k at point z."
@inline function gen(z1, z2, z3, a, u, h, γ, sγ)
    e1, e2, e3 = z1 - a[1], z2 - a[2], z3 - a[3]
    t0 = e1 * u[1] + e2 * u[2] + e3 * u[3]
    r2 = e1^2 + e2^2 + e3^2 - t0^2
    γ * r2 > 40 && return 0.0
    return exp(-γ * r2) * (√π / (2sγ)) * (erf(sγ * (h - t0)) + erf(sγ * (h + t0)))
end

"f̂ = Σ α_k g_k on the voxel grid g × g × g (array index [ix, iy, iz]); zero outside the unit ball."
function render3d(α::AbstractVector, R::Rays3D, γ::Real, g::AbstractVector)
    n = length(g); A = zeros(n, n, n); γ = Float64(γ); sγ = √γ
    Threads.@threads for iz in 1:n
        for iy in 1:n, ix in 1:n
            z1, z2, z3 = g[ix], g[iy], g[iz]
            z1^2 + z2^2 + z3^2 < 1 || continue
            s = 0.0
            @inbounds for k in eachindex(α)
                s += α[k] * gen(z1, z2, z3, view(R.a, :, k), view(R.u, :, k), R.h[k], γ, sγ)
            end
            A[ix, iy, iz] = s
        end
    end
    return A
end

## ---------------------------------------------------------------- phantom: sum of uniform ellipsoids (exact line integrals)
struct Ellipsoid
    ρ::Float64; c::Vector{Float64}; ax::Vector{Float64}; Rm::Matrix{Float64}   # density, centre, semi-axes, rotation (columns = axes)
end
rotz(φ) = [cos(φ) -sin(φ) 0; sin(φ) cos(φ) 0; 0 0 1]

"3D Shepp-Logan-type head phantom (modified, high contrast; after Kak & Slaney / Toft), rotations about z only."
function shepp3d()
    T = [ #  ρ      a      b      c      x0     y0     z0    φ(deg)
          1.0  0.69   0.92   0.81    0.0    0.0    0.0     0;
         -0.8  0.6624 0.874  0.78    0.0  -0.0184  0.0     0;
         -0.2  0.11   0.31   0.22    0.22   0.0    0.0   -18;
         -0.2  0.16   0.41   0.28   -0.22   0.0    0.0    18;
          0.1  0.21   0.25   0.41    0.0    0.35  -0.15    0;
          0.1  0.046  0.046  0.05    0.0    0.1    0.25    0;
          0.1  0.046  0.046  0.05    0.0   -0.1    0.25    0;
          0.1  0.046  0.023  0.05   -0.08  -0.605  0.0     0;
          0.1  0.023  0.023  0.02    0.0   -0.606  0.0     0;
          0.1  0.023  0.046  0.02    0.06  -0.605  0.0     0]
    return [Ellipsoid(T[i, 1], T[i, 5:7], T[i, 2:4], rotz(deg2rad(T[i, 8]))) for i in axes(T, 1)]
end
ellipsoid_phantom(E) = E

"Exact line integrals of the phantom along the rays (chord length through each ellipsoid times its density)."
function project_ellipsoids(E::Vector{Ellipsoid}, R::Rays3D)
    y = zeros(length(R))
    for k in 1:length(R), e in E
        p = (e.Rm' * (R.a[:, k] .- e.c)) ./ e.ax; q = (e.Rm' * R.u[:, k]) ./ e.ax
        qq = q ⋅ q; pq = p ⋅ q; disc = pq^2 - qq * (p ⋅ p - 1)
        disc > 0 && (y[k] += e.ρ * 2 * √disc / qq * norm(R.u[:, k]))
    end
    return y
end

"Phantom values on the voxel grid g³ (array index [ix, iy, iz]), zero outside the unit ball."
function voxelize(E::Vector{Ellipsoid}, g::AbstractVector)
    n = length(g); A = zeros(n, n, n)
    for iz in 1:n, iy in 1:n, ix in 1:n
        z = [g[ix], g[iy], g[iz]]; z ⋅ z < 1 || continue
        for e in E
            p = (e.Rm' * (z .- e.c)) ./ e.ax
            p ⋅ p <= 1 && (A[ix, iy, iz] += e.ρ)
        end
    end
    return A
end

end # module
