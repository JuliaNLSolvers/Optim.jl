using Optim, Test, Distributions, Random, LinearAlgebra, StableRNGs
Random.seed!(3288)

# the decomposition `solve_tr_subproblem!` solves from, for the tests that hold one
# across several solves
tr_cache(gr, H) =
    Optim.refresh!(Optim.TRSubproblemCache(similar(gr), similar(H), similar(gr)), gr, H)

@testset "Newton Trust Region" begin
    @testset "Subproblems I" begin
        # verify that solve_tr_subproblem! finds the minimum
        n = 2
        gr = [-0.74637, 0.52388]
        H = [0.945787 -3.07884; -3.07884 -1.27762]

        s = zeros(n)
        m, interior = Optim.solve_tr_subproblem!(gr, H, 1.0, s)

        for j = 1:10
            bad_s = rand(n)
            bad_s ./= norm(bad_s)  # boundary
            model(s2) = (gr'*s2)[] + 0.5 * (s2'*H*s2)[]
            @test model(s) <= model(bad_s) + 1e-8
        end
    end

    @testset "Subproblems II" begin
        # random Hessians--verify that solve_tr_subproblem! finds the minimum
        for i = 1:10000
            n = rand(1:10)
            gr = randn(n)
            H = randn(n, n)
            H += H'

            s = zeros(n)
            m, interior = Optim.solve_tr_subproblem!(gr, H, 1.0, s)

            model(s2) = (gr' * s2) + 0.5 * (s2' * H * s2)
            @test model(s) <= model(zeros(n)) + 1e-8  # origin

            for j = 1:10
                bad_s = rand(n)
                bad_s ./= norm(bad_s)  # boundary
                @test model(s) <= model(bad_s) + 1e-8
                bad_s .*= rand()  # interior
                @test model(s) <= model(bad_s) + 1e-8
            end
        end
    end

    @testset "Test problems" begin
        #######################################
        # First test the subproblem.
        Random.seed!(42)
        n = 5
        H = rand(n, n)
        H = H' * H + 4 * I
        H_eig = eigen(H)
        U = H_eig.vectors

        gr = zeros(n)
        gr[1] = 1.0
        s = zeros(Float64, n)

        true_s = -H \ gr
        s_norm2 = dot(true_s, true_s)
        true_m = dot(true_s, gr) + 0.5 * dot(true_s, H * true_s)

        # An interior solution
        delta = sqrt(s_norm2) + 1.0
        m, interior, lambda, hard_case, reached_solution = Optim.solve_tr_subproblem!(gr, H, delta, s)
        @test interior
        @test !hard_case
        @test reached_solution
        @test abs(m - true_m) < 1e-12
        @test norm(s - true_s) < 1e-12
        @test abs(lambda) < 1e-12

        # A boundary solution
        delta = 0.5 * sqrt(s_norm2)
        m, interior, lambda, hard_case, reached_solution = Optim.solve_tr_subproblem!(gr, H, delta, s)
        @test !interior
        @test !hard_case
        @test reached_solution
        @test m > true_m
        @test abs(norm(s) - delta) < 1e-12
        @test lambda > 0

        # A "hard case" where the gradient is orthogonal to the lowest eigenvector

        # Test the checking
        hard_case, lambda_index =
            Optim.check_hard_case_candidate([-1.0, 2.0, 3.0], [0.0, 1.0, 1.0], sqrt(eps()), sqrt(eps()))
        @test hard_case
        @test lambda_index == 2

        hard_case, lambda_index =
            Optim.check_hard_case_candidate([-1.0, -1.0, 3.0], [0.0, 0.0, 1.0], sqrt(eps()), sqrt(eps()))
        @test hard_case
        @test lambda_index == 3

        hard_case, lambda_index =
            Optim.check_hard_case_candidate([-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], sqrt(eps()), sqrt(eps()))
        @test hard_case
        @test lambda_index == 4

        hard_case, lambda_index =
            Optim.check_hard_case_candidate([1.0, 2.0, 3.0], [0.0, 1.0, 1.0], sqrt(eps()), sqrt(eps()))
        @test !hard_case

        hard_case, lambda_index =
            Optim.check_hard_case_candidate([-1.0, -1.0, -1.0], [0.0, 0.0, 1.0], sqrt(eps()), sqrt(eps()))
        @test !hard_case

        hard_case, lambda_index =
            Optim.check_hard_case_candidate([-1.0, 2.0, 3.0], [1.0, 1.0, 1.0], sqrt(eps()), sqrt(eps()))
        @test !hard_case

        # Now check an actual hard case problem
        L = fill(0.1, n)
        L[1] = -1.0
        H = U * Matrix(Diagonal(L)) * U'
        H = 0.5 * (H' + H)
        @test issymmetric(H)
        gr = U[:, 2][:]
        @test abs(dot(gr, U[:, 1][:])) < 1e-12
        true_s = -H \ gr
        s_norm2 = dot(true_s, true_s)
        true_m = dot(true_s, gr) + 0.5 * dot(true_s, H * true_s)

        delta = 0.5 * sqrt(s_norm2)
        m, interior, lambda, hard_case, reached_solution = Optim.solve_tr_subproblem!(gr, H, delta, s)
        @test !interior
        @test hard_case
        @test reached_solution
        @test abs(lambda + L[1]) < 1e-4
        @test abs(norm(s) - delta) < 1e-12
        # The hard-case step must satisfy the boundary KKT system
        # (H + lambda*I)s = -gr; the reversed sign +gr also has norm delta
        # but is not the subproblem minimizer.
        @test norm((H + lambda * I) * s + gr) < 1e-10

        # An analytically solvable hard case: lambda = 2, p = [0, -1/3],
        # tau = sqrt(1 - 1/9), s = [±tau, -1/3], m = -7/6.
        H2 = Matrix(Diagonal([-2.0, 1.0]))
        gr2 = [0.0, 1.0]
        s2 = zeros(2)
        m2, interior2, lambda2, hard_case2, reached_solution2 =
            Optim.solve_tr_subproblem!(gr2, H2, 1.0, s2)
        @test hard_case2
        @test !interior2
        @test reached_solution2
        @test abs(lambda2 - 2.0) < 1e-12
        @test abs(norm(s2) - 1.0) < 1e-12
        @test abs(s2[2] + 1 / 3) < 1e-12
        @test abs(abs(s2[1]) - sqrt(8.0) / 3) < 1e-12
        @test abs(m2 - (-7 / 6)) < 1e-12


        #######################################
        # Next, test on actual optimization problems.

        function f(x::Vector)
            (x[1] - 5.0)^4
        end

        function g!(storage::Vector, x::Vector)
            storage[1] = 4.0 * (x[1] - 5.0)^3
        end

        function h!(storage::Matrix, x::Vector)
            storage[1, 1] = 12.0 * (x[1] - 5.0)^2
        end

        d = TwiceDifferentiable(f, g!, h!, [0.0])

        options =
            Optim.Options(store_trace = false, show_trace = false, extended_trace = true)
        results = Optim.optimize(d, [0.0], NewtonTrustRegion(), options)
        @test_throws ErrorException Optim.x_trace(results)
        @test length(results.trace) == 0
        @test Optim.g_converged(results)
        @test norm(Optim.minimizer(results) - [5.0]) < 0.01
        test_summary(results, "Newton's Method (Trust Region)")

        eta = 0.9

        function f_2(x::Vector)
            0.5 * (x[1]^2 + eta * x[2]^2)
        end

        function g!_2(storage::Vector, x::Vector)
            storage[1] = x[1]
            storage[2] = eta * x[2]
        end

        function h!_2(storage::Matrix, x::Vector)
            storage[1, 1] = 1.0
            storage[1, 2] = 0.0
            storage[2, 1] = 0.0
            storage[2, 2] = eta
        end

        d = TwiceDifferentiable(f_2, g!_2, h!_2, Float64[127, 921])

        results = Optim.optimize(d, Float64[127, 921], NewtonTrustRegion())
        @test Optim.g_converged(results)
        @test norm(Optim.minimizer(results) - [0.0, 0.0]) < 0.01

        # Test Optim.newton for all twice differentiable functions in
        # MultivariateProblems.UnconstrainedProblems.examples
        @testset "Optim problems" begin
            run_optim_tests(
                NewtonTrustRegion();
                skip = ("Trigonometric",),
                show_name = debug_printing,
            )
        end
    end


    @testset "PR #341" begin
        # verify that no PosDef exception is thrown
        gr = [0, 1.0]
        H = [-1000 0; 0.0 -999]
        Optim.solve_tr_subproblem!(gr, H, 1e-2, ones(2))
    end

    @testset "Handle Inf without erroring" begin
        o = optimize(
            TwiceDifferentiable(
                t -> rand(),
                (g, t) -> (g .= t .+ 10),
                (h, t) -> NaN * t * t',
                ones(10),
            ),
            ones(10),
            NewtonTrustRegion(),
        )
        @test !(Optim.f_converged(o) || Optim.g_converged(o) || Optim.x_converged(o))
    end

    @testset "delta_min" begin
        c =
            (t, Δ, D, ke) ->
                t < Δ ? -(exp(-ke * t) - 1) * D / (ke * Δ) :
                -(exp(-ke * Δ) - 1) * D / (ke * Δ) * exp(-ke * (t - Δ))

        ke₀ = 0.5
        D₀ = 100.0
        t₁ = 2.0
        ll =
            Δ -> begin
                sum(
                    map(
                        zip(
                            [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 8.0],
                            [
                                19.90278833504542,
                                29.50697731718643,
                                42.106713695572836,
                                60.402701110755814,
                                72.78413106065605,
                                48.58414814304506,
                                36.134598474160484,
                                24.137636435583193,
                                3.2819695104173814,
                            ],
                        ),
                    ) do (t, y)
                        ct = c(t, Δ, D₀, ke₀)
                        return logpdf(Normal(ct, ct * 0.1), y)
                    end,
                )
            end

        @test_throws DomainError NewtonTrustRegion(delta_min = -1.0)
        @test iszero(NewtonTrustRegion().delta_min)

        res = Optim.optimize(
            t -> -ll(t[1]),
            [2.1],
            NewtonTrustRegion(),
            Optim.Options(show_trace = false, allow_f_increases = false, g_tol = 1e-5),
        )
        # Stalled at the kink; the last accepted step may raise f within its rounding error.
        @test Optim.termination_code(res) in
              (Optim.TerminationCode.NoXChange, Optim.TerminationCode.ObjectiveIncreased)

        res = Optim.optimize(
            t -> -ll(t[1]),
            [2.1],
            NewtonTrustRegion(; delta_min = 1e-8),
            Optim.Options(show_trace = false, allow_f_increases = false, g_tol = 1e-5),
        )
        @test Optim.termination_code(res) == Optim.TerminationCode.SmallTrustRegionRadius
    end

    @testset "Singular Hessian in TR subproblem solve" begin
        H = [1.0 1.0; 1.0 1.0]   # positive-semidefinite, singular: eigenvalues 0 and 2
        g = [1.0, 1.0]           # gradient in image space of H
        s = fill(NaN, 2)
        m, interior, λ, hard_case, reached = Optim.solve_tr_subproblem!(g, H, 1.0, s)

        @test !hard_case
        @test all(isfinite, s)            # correctly update `s` to a finite value
        @test (H + λ*I)*s ≈ -g atol=1e-6  # solves trust region problem
        # Positive-semidefinite up to eigensolver noise: λ sits one ulp above
        # -min_H_ev, so the smallest eigenvalue of H + λI is zero to rounding.
        @test all(≥(-sqrt(eps())), eigvals(H + λ*I))
        # The minimizer is the interior pseudo-inverse step s = -[0.5, 0.5]
        # with ‖s‖ = 0.707 < delta = 1 and model value -0.5.
        @test reached
        @test interior
        @test m ≈ -0.5 atol = 1e-8
        @test s ≈ [-0.5, -0.5] atol = 1e-6
    end
    @testset "non-finite Hessian leaves a well-defined zero step" begin
        H = [1.0 0.0; 0.0 NaN]
        g = [1.0, 1.0]
        s = fill(NaN, 2)
        m, interior, λ, hard_case, reached = Optim.solve_tr_subproblem!(g, H, 1.0, s)
        @test m == Inf
        @test !reached
        @test all(iszero, s)
    end
    @testset "zero Hessian returns the exact linear-model solution" begin
        H = zeros(2, 2)
        g = [3.0, 4.0]
        s = fill(NaN, 2)
        m, interior, λ, hard_case, reached = Optim.solve_tr_subproblem!(g, H, 2.0, s)
        @test reached
        @test !interior
        @test s ≈ [-1.2, -1.6]        # -delta * g / ‖g‖
        @test m ≈ -10.0               # -delta * ‖g‖
        @test λ ≈ 2.5                 # ‖g‖ / delta

        s = fill(NaN, 2)
        g = zeros(2)
        m, interior, λ, hard_case, reached = Optim.solve_tr_subproblem!(g, H, 2.0, s)
        @test reached
        @test interior
        @test all(iszero, s)
        @test iszero(m)
    end

    @testset "zero gradient with an indefinite Hessian is the hard case" begin
        H = Matrix(Diagonal([-2.0, 1.0]))
        g = zeros(2)
        s = fill(NaN, 2)
        m, interior, λ, hard_case, reached = Optim.solve_tr_subproblem!(g, H, 1.0, s)
        @test hard_case
        @test reached
        @test abs(norm(s) - 1.0) < 1e-12   # step to the boundary along v₁
        @test m ≈ -1.0                     # 0.5 * λ_min * delta²
    end

    @testset "scaled and Float32 subproblems" begin
        # The classification must be invariant under H -> c*H, g -> c*g.
        H0 = [2.0 0.0; 0.0 1e-4]
        g0 = [1.0, 1.0]
        for c in (1e-6, 1e6)
            s = fill(NaN, 2)
            gr, H = c .* g0, c .* H0
            m, interior, λ, hard_case, reached = Optim.solve_tr_subproblem!(gr, H, 1.0, s)
            s0 = fill(NaN, 2)
            m0, interior0, _, _, reached0 = Optim.solve_tr_subproblem!(g0, H0, 1.0, s0)
            @test interior == interior0
            @test reached == reached0
            @test s ≈ s0 atol = 1e-8
            @test m ≈ c * m0 rtol = 1e-8
        end

        H32 = Float32[2.0 0.0; 0.0 3.0]
        g32 = Float32[1.0, 1.0]
        s32 = zeros(Float32, 2)
        m32, interior32, λ32, hard32, reached32 = Optim.solve_tr_subproblem!(g32, H32, 5.0f0, s32)
        @test m32 isa Float32
        @test λ32 isa Float32
        @test reached32
        @test interior32
        @test s32 ≈ Float32[-0.5, -1/3]

        # A Float32 boundary solve must be able to report convergence: the
        # historical absolute tolerance of 1e-10 sat below eps(Float32).
        s32 = zeros(Float32, 2)
        m32, interior32, λ32, hard32, reached32 = Optim.solve_tr_subproblem!(g32, H32, 0.1f0, s32)
        @test !interior32
        @test reached32
        @test abs(norm(s32) - 0.1f0) < 1e-5
    end
    @testset "the returned lambda and step describe the same solution" begin
        Random.seed!(4321)
        for _ = 1:300
            n = rand(2:8)
            H = randn(n, n)
            H = H + H'
            gr = randn(n)
            s = fill(NaN, n)
            m, interior, λ, hard_case, reached = Optim.solve_tr_subproblem!(gr, H, 1.0, s)
            @test all(isfinite, s)
            # λ is the multiplier that produced s, not a later iterate
            @test (H + λ * I) * s ≈ -gr rtol = 1e-10
            # m is the value of the quadratic it stands for
            @test m ≈ dot(gr, s) + dot(s, H, s) / 2 rtol = 1e-10
            @test m <= 0
            if !interior && !hard_case
                # the boundary is reached at the default iteration budget
                @test reached
                @test norm(s) ≈ 1.0 rtol = 1e-10
            end
        end
    end

    @testset "the model value describes the step on truncated solves" begin
        # A gradient component counts as zero for the hard case below
        # sqrt(eps)*‖H‖*delta. On a spectrum this wide that floor is 1.49, so the
        # step drops directions carrying real gradient and (H + λI)s = -gr does
        # not hold over them. The model value reported still has to be the value
        # of the step that comes back.
        Random.seed!(90210)
        Q = Matrix(qr(randn(5, 5)).Q)
        gr = Q * [0.9, 0.8, 1.1, 0.7, 0.6]
        for lambda_1 in (-1e-9, -1e-3, -1.0, -2.0)
            H = Q * Diagonal([lambda_1, 1e-4, 1.0, 1e4, 1e8]) * Q'
            H = (H + H') / 2
            s = fill(NaN, 5)
            m, = Optim.solve_tr_subproblem!(gr, H, 1.0, s)
            # The two ways of evaluating the same quadratic form agree only to
            # the rounding of the larger one, and dot(s, H, s) carries
            # eps*‖H‖*‖s‖², which here is 2.2e-8 against an m of order 1
            quadratic_slack = eps() * opnorm(H) * dot(s, s)
            @test m ≈ dot(gr, s) + dot(s, H, s) / 2 rtol = 1e-8 atol = quadratic_slack
        end
    end

    @testset "one decomposition serves a whole rejection chain" begin
        # Only delta changes as the radius shrinks, so decomposing once has to
        # give the same answers as decomposing before every solve
        Random.seed!(5150)
        for _ = 1:300
            n = rand(1:8)
            H = randn(n, n)
            H = H + H'
            gr = randn(n)
            spec = tr_cache(gr, H)
            for delta in (1.0, 0.25, 0.0625, 0.015625)
                s_once, s_each = fill(NaN, n), fill(NaN, n)
                once = Optim.solve_tr_subproblem!(spec, delta, s_once)
                each = Optim.solve_tr_subproblem!(gr, H, delta, s_each)
                @test once === each
                @test s_once == s_each
            end
        end
    end

    @testset "the subproblem solve stays inferable" begin
        for T in (Float64, Float32), n in (4, 40)
            gr = randn(T, n)
            H = Matrix(Symmetric(randn(T, n, n)))
            s = similar(gr)
            spec = tr_cache(gr, H)
            @test (@inferred Optim.solve_tr_subproblem!(spec, one(T), s)) isa
                  Tuple{T,Bool,T,Bool,Bool}
            @test (@inferred Optim.solve_tr_subproblem!(gr, H, one(T), s)) isa
                  Tuple{T,Bool,T,Bool,Bool}
        end
    end

    @testset "eigendecompositions in place up to 32 variables" begin
        rng = StableRNG(1732)
        for T in (Float64, Float32), n in (1, 2, 8, 32)
            A = randn(rng, T, n, n)
            H = A + A'
            vals, vecs = similar(H, n), copy(H)
            @test !Optim.tridiagonal_basis(vecs)
            Optim.symmetric_eigen!(vals, vecs)
            @test issorted(vals)
            @test vals ≈ eigvals(Symmetric(H))
            @test vecs' * vecs ≈ Matrix{T}(I, n, n)
            @test vecs * Diagonal(vals) * vecs' ≈ H
        end
    end

    @testset "above 32 variables the basis comes from a tridiagonal reduction" begin
        # H_eigvecs holds the eigenvectors W of T = QᵀHQ and `basis_to_original!`
        # applies Q, so the eigenvectors of H are QW
        rng = StableRNG(1733)
        for T in (Float64, Float32), n in (33, 40, 64)
            A = randn(rng, T, n, n)
            H = A + A'
            gr = randn(rng, T, n)
            cache = tr_cache(gr, H)
            @test Optim.tridiagonal_basis(cache)
            (; H_eigvals, H_eigvecs, qg) = cache
            @test issorted(H_eigvals)
            @test H_eigvals ≈ eigvals(Symmetric(H))
            @test Optim.basis_to_original!(cache, H_eigvecs * qg) ≈ gr
            v = randn(rng, T, n)
            x = Optim.basis_to_original!(cache, H_eigvecs * v)
            @test norm(x) ≈ norm(v)
            @test H * x ≈ Optim.basis_to_original!(cache, H_eigvecs * (H_eigvals .* v))
        end
    end

    @testset "subproblems above 32 variables" begin
        # The solve has to beat random steps of length at most delta in model value
        function probe_failures(gr, H, delta, s, λ, rng)
            T = eltype(gr)
            model(x) = dot(gr, x) + dot(x, H, x) / 2
            slack =
                abs(λ) * delta^2 * cbrt(eps(T)) +
                sqrt(eps(T)) * max(opnorm(H), norm(gr)) * delta
            bad = 0
            for _ = 1:20
                b = randn(rng, T, length(gr))
                b .*= delta / norm(b)
                bad += model(s) > model(b) + slack
                b .*= rand(rng, T)
                bad += model(s) > model(b) + slack
            end
            return bad
        end

        rng = StableRNG(1734)
        for T in (Float64, Float32), n in (33, 64), _ = 1:3
            Q = Matrix(qr(randn(rng, n, n)).Q)
            A = randn(rng, n, n)
            # 2x2 blocks: every eigenvalue is ±sqrt(13), repeated
            B = zeros(n, n)
            for i = 1:2:(n-1)
                B[i, i], B[i, i+1], B[i+1, i], B[i+1, i+1] = -2, 3, 3, 2
            end
            isodd(n) && (B[n, n] = 1)
            # bottom eigenvector almost orthogonal to the gradient
            nearhard_ev = sort(randn(rng, n))
            nearhard_ev[1] = -2
            nearhard_gr = randn(rng, n)
            nearhard_gr .-=
                dot(Q[:, 1], nearhard_gr) .* Q[:, 1] .* (1 - 10.0^(-rand(rng, 4:12)))
            hard_H = Q * Diagonal([-2; ones(n - 1)]) * Q'
            hard_gr = Q * [0; randn(rng, n - 1) / 10]
            cases = (
                (:indefinite, randn(rng, n), A + A', 1.0),
                (:posdef, randn(rng, n), Q * Diagonal(exp.(range(0, log(1e3), length = n))) * Q', 2 * rand(rng)),
                (:nearhard, nearhard_gr, Q * Diagonal(nearhard_ev) * Q', 1.0),
                (:small, 1e-6 * randn(rng, n), 1e-6 * (A + A'), 1.0),
                (:large, 1e6 * randn(rng, n), 1e6 * (A + A'), 1.0),
                (:blocks, randn(rng, n), B, 1.0),
                (:hard, hard_gr, hard_H, 1.0),
                (:zero, randn(rng, n), zeros(n, n), 2.0),
            )
            for (kind, g64, H64, delta64) in cases
                gr, H, delta = T.(g64), T.((H64 + H64') / 2), T(delta64)
                s = fill(T(NaN), n)
                m, interior, λ, hard_case, reached = Optim.solve_tr_subproblem!(gr, H, delta, s)
                @test all(isfinite, s)
                @test norm(s) <= delta * (1 + cbrt(eps(T)))
                @test probe_failures(gr, H, delta, s, λ, rng) == 0
                if kind in (:indefinite, :posdef, :small, :large, :blocks)
                    @test !hard_case
                    @test (H + λ * I) * s ≈ -gr rtol = T == Float64 ? 1e-8 : 1e-3
                elseif kind === :hard
                    @test hard_case
                    @test norm(s) ≈ delta
                elseif kind === :zero
                    @test s ≈ -delta * gr / norm(gr)
                end
            end
        end

        # LAPACK's MRRR throws on some of these tridiagonals, which sends `refresh!`
        # to the dense driver. How many depends on the LAPACK build.
        for n in (33, 40, 64, 100), _ = 1:12
            A = randn(rng, n, n)
            H = Float32.(1e6 * (A + A'))
            gr = Float32.(1e6 * randn(rng, n))
            s = fill(NaN32, n)
            m, interior, λ, hard_case, reached = Optim.solve_tr_subproblem!(gr, H, 1.0f0, s)
            @test all(isfinite, s)
            @test norm(s) <= 1 + cbrt(eps(Float32))
            @test probe_failures(gr, H, 1.0f0, s, λ, rng) == 0
            @test (H + λ * I) * s ≈ -gr rtol = 1e-3
        end
    end

    @testset "a cache without an eigenbasis is screened" begin
        # `eigen` cannot decompose a non-finite Hessian, so the cache is all NaN
        gr = [1.0, 1.0]
        H = [1.0 0.0; 0.0 NaN]
        cache = tr_cache(gr, H)
        @test all(isnan, cache.H_eigvals)

        s = fill(NaN, 2)
        m, _, _, _, reached = Optim.solve_tr_subproblem!(cache, 1.0, s)
        @test m == Inf
        @test !reached
        @test all(iszero, s)

        # a refresh must not leave a stale basis behind
        H_good = [2.0 0.0; 0.0 3.0]
        cache = tr_cache(gr, H_good)
        @test all(isfinite, cache.H_eigvals)
        Optim.refresh!(cache, gr, H)
        @test all(isnan, cache.H_eigvals)

        gr0 = Float64[]
        H0 = Matrix{Float64}(undef, 0, 0)
        m0, _, _, _, reached0 = Optim.solve_tr_subproblem!(gr0, H0, 1.0, Float64[])
        @test m0 == Inf
        @test !reached0
    end

    @testset "a trial point in a nonfinite region shrinks the radius" begin
        # f is finite only for x[1] >= -0.5. A NaN there makes rho NaN, and NaN
        # loses every comparison, so a radius update branching on rho would freeze.
        f(x) = x[1] < -0.5 ? NaN : (sqrt(x[1] + 0.5) - 0.5)^2 + (x[2] - 4.0)^2
        function g!(G, x)
            u = x[1] + 0.5
            G[1] = u < 0 ? NaN : (sqrt(u) - 0.5) / sqrt(u)
            G[2] = 2 * (x[2] - 4.0)
            return G
        end
        function h!(H, x)
            u = x[1] + 0.5
            H[1, 1] = u < 0 ? NaN : 0.25 * u^(-3 / 2)
            H[1, 2] = H[2, 1] = 0.0
            H[2, 2] = 2.0
            return H
        end

        # The unconstrained step along x[1] is about -34.7, so a radius of 10 puts
        # the first trial point at x[1] ≈ -5.5, inside the nonfinite region.
        deltas = Float64[]
        result = Optim.optimize(
            f,
            g!,
            h!,
            [4.5, 4.0],
            NewtonTrustRegion(initial_delta = 10.0),
            Optim.Options(
                iterations = 100,
                callback = st -> (push!(deltas, st.delta); false),
            ),
        )
        @test deltas[2] < 10.0
        @test Optim.converged(result)
        @test Optim.minimizer(result) ≈ [-0.25, 4.0] rtol = 1e-6
        @test Optim.iterations(result) < 100
    end

    @testset "f_abstol and x_reltol terminate the solver" begin
        # A shifted flat quartic: near the start the objective barely changes,
        # so a loose f_abstol should stop the run long before g_abstol does.
        f(x) = (x[1] - 5.0)^4 + 1.0
        g!(G, x) = (G[1] = 4.0 * (x[1] - 5.0)^3; G)
        h!(H, x) = (H[1, 1] = 12.0 * (x[1] - 5.0)^2; H)
        d2 = TwiceDifferentiable(f, g!, h!, [0.0])
        res = Optim.optimize(d2, [0.0], NewtonTrustRegion(),
            Optim.Options(f_abstol = 1e-3, g_abstol = 0.0, iterations = 10_000))
        @test Optim.f_converged(res)
        # With f_abstol honored this stops at 11 iterations; ignoring it, the
        # run only ends at 30 when the f change rounds to exactly zero.
        @test Optim.iterations(res) <= 15

        d3 = TwiceDifferentiable(f, g!, h!, [0.0])
        res = Optim.optimize(d3, [0.0], NewtonTrustRegion(),
            Optim.Options(x_reltol = 1e-3, g_abstol = 0.0, iterations = 10_000))
        @test Optim.x_converged(res)
        @test Optim.iterations(res) < 10_000
    end

    @testset "epsilon_f" begin
        @test iszero(NewtonTrustRegion().epsilon_f)
        @test_throws DomainError(-1.0, "noise level of the objective must be non-negative") NewtonTrustRegion(epsilon_f = -1.0)
    end

    @testset "a final step at the rounding level of f" begin
        # Robust regression: the predicted decrease of the last step is about eps(f).
        for n = 20:5:215
            rng = StableRNG(n)
            A = randn(rng, 2n, n) / sqrt(n)
            b = A * randn(rng, n) + 5 * randn(rng, 2n) .* (rand(rng, 2n) .< 0.3)
            f(x) = (r = A * x - b; sum(log1p, r .^ 2) + sum(abs2, x) / 2)
            g!(G, x) = (r = A * x - b; mul!(G, A', 2 .* r ./ (1 .+ r .^ 2)); G .+= x)
            function h!(H, x)
                r = A * x - b
                mul!(H, A', (2 .* (1 .- r .^ 2) ./ (1 .+ r .^ 2) .^ 2) .* A)
                H[diagind(H)] .+= 1
                return H
            end
            res = Optim.optimize(f, g!, h!, 3 * randn(rng, n), NewtonTrustRegion())
            @test Optim.converged(res)
            @test Optim.iterations(res) < 50
        end
    end

    @testset "a noisy objective" begin
        # A nonlinear least-squares objective in 5 variables with bounded noise
        # of level 1.5e-11 on f and 1e-13 on the gradient. The noise is a
        # function of the bits of x, so it is reproducible at a point and
        # independent at the next float, and splitmix64 keeps it the same on
        # every Julia version. Near the solution the predicted reduction falls
        # below the noise, which is where the classical ratio stops carrying
        # information.
        n = 5
        noise_f = 1.5e-11
        noise_g = 1.0e-13
        Q = qr(reshape([sin(3i + 7j) for i = 1:n, j = 1:n], n, n)).Q * I
        A = Q * Diagonal([1.08, 4.85, 16.1, 78.1, 1040.0]) * Q'
        xstar = [0.3, -0.7, 0.2, 0.9, -0.4]
        L = Matrix(cholesky(Symmetric(A)).L')
        # One step of SplitMix64, constants as in Vigna's public-domain
        # reference implementation (https://prng.di.unimi.it/splitmix64.c),
        # used here as a hash of the bits of x.
        function splitmix(z::UInt64)
            z += 0x9e3779b97f4a7c15
            z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
            z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
            return z ⊻ (z >> 31)
        end
        function nz(x, seed)
            h = splitmix(UInt64(seed))
            for xi in x
                h = splitmix(h ⊻ reinterpret(UInt64, Float64(xi)))
            end
            return 2 * (h / typemax(UInt64)) - 1
        end
        # r(u) = u + 0.3u.^2 with u = L(x - xstar), f = |r|^2/2 plus noise
        function f(x)
            u = L * (x .- xstar)
            return sum(abs2, u .+ 0.3 .* u .^ 2) / 2 + noise_f * nz(x, 0)
        end
        function g!(G, x)
            u = L * (x .- xstar)
            G .= L' * ((1 .+ 0.6 .* u) .* (u .+ 0.3 .* u .^ 2))
            G .+= noise_g .* [nz(x, i) for i = 1:n]
            return G
        end
        function h!(H, x)
            u = L * (x .- xstar)
            H .= L' * Diagonal((1 .+ 0.6 .* u) .^ 2 .+ 0.6 .* (u .+ 0.3 .* u .^ 2)) * L
            return H
        end
        x0 = xstar .+ [2.0, -1.5, 1.0, -2.0, 1.5]
        options = Optim.Options(g_abstol = 1e-8, iterations = 500,
                                store_trace = true, extended_trace = true)
        gnorm(res) = (G = zeros(n); g!(G, Optim.minimizer(res)); norm(G, Inf))

        # Without a noise level the radius collapses, but a step with no
        # predicted reduction is still accepted, so the run reaches g_abstol
        # instead of stopping with x unchanged at |g| ~ 4e-6.
        res = Optim.optimize(f, g!, h!, copy(x0), NewtonTrustRegion(), options)
        @test Optim.converged(res)
        @test gnorm(res) <= 1e-8

        # With the noise level supplied the radius never shrinks and the run
        # converges like a noiseless Newton method.
        res = Optim.optimize(f, g!, h!, copy(x0), NewtonTrustRegion(epsilon_f = noise_f), options)
        @test Optim.converged(res)
        @test gnorm(res) <= 1e-8
        @test Optim.iterations(res) <= 20
        @test minimum(t.metadata["delta"] for t in Optim.trace(res)) >= 1.0

        # A noise level a hundred times too small must do no worse than none.
        # Rejecting a step with no predicted reduction on f rising above it
        # stops the run at |g| ~ 4e-6 with the radius at 4e-17.
        res = Optim.optimize(f, g!, h!, copy(x0), NewtonTrustRegion(epsilon_f = noise_f / 100), options)
        @test Optim.converged(res)
        @test gnorm(res) <= 1e-8
    end
end
