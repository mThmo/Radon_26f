# Checks src/IncrementalKR.jl against PoissonKR.poisson_coefs (the reference solver) and the bordered factor against a
# direct Cholesky. Run from yun_RKHS:  julia --project=. -t 8 test/test_incremental_kr.jl  [M N]   (default 32 16)
using LinearAlgebra, Random, Printf
const SRC = joinpath(dirname(@__DIR__), "src")
include(joinpath(SRC, "KernelTomoRecons.jl")); include(joinpath(SRC, "PoissonKR.jl")); include(joinpath(SRC, "NoiseGen.jl"))
include(joinpath(SRC, "KRRays.jl")); include(joinpath(SRC, "IncrementalKR.jl"))
using .KernelTomoRecons, .PoissonKR, .NoiseGen, .KRRays, .IncrementalKR
const KTR = KernelTomoRecons

M = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 32
N = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 16
γ = 2^10; ω = 0.25; I0 = 1e4; σ = 0.02
gram(φ, x) = gram_rays(φ, x, γ; gind=KTR.gind_ker, ginn=KTR.ginn_pr)
function gblock(φT, xT, φS, xS)
    (φT === φS && xT === xS) && return Matrix(gram(φT, xT))
    W = zeros(length(φT), length(φS))
    Threads.@threads for s in eachindex(φS)
        for r in eachindex(φT)
            @inbounds W[r, s] = φT[r] == φS[s] ? KTR.gind_ker(xT[r], xS[s], γ) : KTR.ginn_pr(xT[r], xS[s], φT[r] - φS[s], 0.0, γ)
        end
    end
    W
end

rng = MersenneTwister(1); Φ = sort(rand(rng, N)) .* pi
xs = [-1 + (j - 1) / div(M, 2) for j in 1:M]
φb = repeat(Φ; inner=M); xb = repeat(xs; outer=N)
φe = repeat(Φ; inner=M ÷ 2); xe = repeat(xs[1:2:end] .+ 1 / M; outer=N)        # extra rays between detectors
p = [sl_projection(φ, x) for (φ, x) in zip(vcat(φb, φe), vcat(xb, xe))]
ns = noisy_sinogram(reshape(p, :, 1); I0=I0, σ=σ, rng=MersenneTwister(2)); Nall = vec(ns.pseudo)
nb = length(φb); Nb, Ne = Nall[1:nb], Nall[nb+1:end]
ok = true
check(name, err, tol) = (global ok &= err < tol; @printf("%-52s %.2e  %s\n", name, err, err < tol ? "ok" : "FAIL"))

# 1. base fit equals the reference solver
st = KRState(gblock, φb, xb, Nb, I0, ω, σ^2; cap=length(Nall))
res = @timed fit!(st); (it, cg) = res.value; t1 = res.time
res = @timed poisson_coefs(reshape(Nb, :, 1), I0, gram(φb, xb), ω; σ2=σ^2); αref = res.value; t2 = res.time
check("base: rel. diff of α vs poisson_coefs", norm(st.α - αref) / norm(αref), 1e-6)
@printf("   base: %d Fisher steps, %d CG iterations total (%.2f s) | reference %.2f s\n", it, cg, t1, t2)

# 2. bordered factor equals a direct Cholesky of the extended PWLS matrix
αb = copy(st.α)
pt, pv = predict_unmeasured(st, φe, xe; postvar=true)
extend!(st, φe, xe, Ne)
n = nrays(st); Wfull = Matrix(gram(vcat(φb, φe), vcat(xb, xe)))   # one orientation per pair, as gram_rays (ginn_pr is not exactly symmetric)
check("bordered W equals full Gram", norm(st.W[1:n, 1:n] - Wfull) / norm(Wfull), 1e-12)
A0 = Wfull + 2ω * Diagonal(1 ./ max.(Nall, 1.0) .+ σ^2)
Lb = LowerTriangular(st.L[1:n, 1:n])
check("bordered L: ‖LLᵀ - A₀‖/‖A₀‖", norm(Lb * Lb' - A0) / norm(A0), 1e-10)
check("warm start reproduces old fit and predicts new rays", norm(Wfull * st.α - vcat(Wfull[1:nb, 1:nb] * αb, pt)) / norm(pt), 1e-10)

# 3. refit after extension equals the reference solver on all rays
res = @timed fit!(st); (it, cg) = res.value; t1 = res.time
res = @timed poisson_coefs(reshape(Nall, :, 1), I0, gram(vcat(φb, φe), vcat(xb, xe)), ω; σ2=σ^2); αref = res.value; t2 = res.time
check("extended: rel. diff of α vs poisson_coefs", norm(st.α - αref) / norm(αref), 1e-6)
@printf("   extended: %d Fisher steps, %d CG iterations total (%.2f s) | reference %.2f s\n", it, cg, t1, t2)

# 4. posterior variance: direct formula
Wsb = Wfull[1:nb, nb+1:end]; A0b = A0[1:nb, 1:nb]
pvd = (diag(Wfull[nb+1:end, nb+1:end]) .- vec(sum(Wsb .* (A0b \ Wsb); dims=1))) ./ (2ω)
check("posterior variance vs direct formula", norm(pv - pvd) / norm(pvd), 1e-8)

# 5. truncate! returns to the base problem
truncate!(st, nb, αb); fit!(st)
check("truncate! then fit! reproduces base α", norm(st.α - αb) / norm(αb), 1e-6)

# 6. fast CV equals the reference CV (same folds, same scores)
Wb = gram(φb, xb); folds = angle_folds(φb, 3); ωs = 2.0 .^ (-4:2:2)
res = @timed cv_angle_pg(Wb, reshape(Nb, M, N), I0, ωs, [σ^2]; K=3); ref = vec(res.value); t2 = res.time
res = @timed cv_pg(Wb, Nb, I0, ωs, σ^2, folds); fast = res.value; t1 = res.time
check("cv_pg vs cv_angle_pg (max rel. diff of scores)", maximum(abs.(fast .- ref) ./ abs.(ref)), 1e-5)
@printf("   PG CV, %d ω values: fast %.2f s | reference %.2f s\n", length(ωs), t1, t2)
Yb = -log.(max.(Nb, 1.0) ./ I0); νs = 2.0 .^ (-10:2:-2)
res = @timed cv_angle_gaussian(Wb, Yb, M, νs; K=3); ref = res.value; t2 = res.time
res = @timed cv_gauss(Wb, Yb, νs, folds); fast = res.value; t1 = res.time
check("cv_gauss vs cv_angle_gaussian (max rel. diff of scores)", maximum(abs.(fast .- ref) ./ abs.(ref)), 1e-6)
@printf("   Gaussian CV, %d ν values: fast %.2f s | reference %.2f s\n", length(νs), t1, t2)

# 7. adaptive search extends the grid when the minimum is at an edge, then refines
lb, D = search_log2(xs -> (xs .- 9.3) .^ 2, [0.0, 2.0, 4.0]; step=2, lo=-10, hi=20)
check("search_log2 walks to the minimum (9.3) and refines", abs(lb - 9.0), 1e-12)
println(ok ? "ALL OK" : "SOME CHECKS FAILED"); ok || exit(1)
