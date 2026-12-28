@testset "Fminbox" begin
    # Quadratic objective function
    # For (A*x-b)^2/2
    function quadratic!(g, x, A, b)
        AtAx = A'A * x
        v = dot(x, AtAx) / 2 - dot(b' * A, x)
        if g !== nothing
            g .= AtAx .- A'b
        end
        return v
    end

    Random.seed!(1)
    N = 8
    boxl = 2.0
    # Generate a problem where the bounds-free solution lies outside of the chosen box
    function find_outbox(N, limit)
        outbox = false
        while !outbox
            # Random least squares problem
            A = randn(N, N)
            b = randn(N)
            # Useful calculation that can be re-used
            # Random starting point
            initial_x = A \ b

            # The objective
            funcg! = (g, x) -> quadratic!(g, x, A, b)
            g = similar(initial_x)
            funcg!(g, initial_x)
            # Find the minimum
            _objective = OnceDifferentiable(
                x -> funcg!(nothing, x),
                (g, x) -> funcg!(g, x),
                funcg!,
                initial_x,
            )
            results = optimize(_objective, initial_x, ConjugateGradient())
            @test Optim.converged(results)
            results = optimize(_objective, Optim.minimizer(results), ConjugateGradient())  # restart to ensure high-precision convergence
            @test Optim.converged(results)
            opt_x = Optim.minimizer(results)
            @test norm(g) < 1e-4
            if any(t -> abs(t) > boxl, opt_x)
                return _objective
            end
        end
        nothing
    end
    _objective = find_outbox(N, boxl)
    # fminbox
    l = fill(-boxl, N)
    u = fill(boxl, N)
    initial_x = (rand(N) .- 0.5) .* boxl
    for _optimizer in (ConjugateGradient(), GradientDescent(), LBFGS(), BFGS())
        debug_printing && printstyled("Solver: ", summary(_optimizer), "\n", color = :green)
        results = optimize(_objective, l, u, initial_x, Fminbox(_optimizer))
        @test Optim.converged(results)
        test_summary(results, "Fminbox with $(summary(_optimizer))")
        opt_x = Optim.minimizer(results)
        NLSolversBase.gradient!(_objective, opt_x)
        g = NLSolversBase.gradient(_objective)
        # check first-order constrained optimality conditions
        for i = 1:N
            @test abs(g[i]) < 3e-3 ||
                  (opt_x[i] < -boxl + 1e-3 && g[i] > 0) ||
                  (opt_x[i] > boxl - 1e-3 && g[i] < 0)
        end
    end

    # Throw ArgumentError when initial guess is outside the box
    @test_throws ArgumentError optimize(_objective, l, u, 2u, Fminbox(GradientDescent()))

    # tests for #180
    results = optimize(
        _objective,
        l,
        u,
        initial_x,
        Fminbox(),
        Optim.Options(outer_iterations = 2),
    )
    @test Optim.iterations(results) == 2
    @test Optim.minimum(results) == _objective.f(Optim.minimizer(results))


    # Warn when initial condition is not in the interior of the box
    initial_x = rand([-1, 1], N) * boxl
    @test_logs (
        :warn,
        "Initial position cannot be on the boundary of the box. Moving elements to the interior.\nElement indices affected: [1, 2, 3, 4, 5, 6, 7, 8]",
    ) optimize(_objective, l, u, initial_x, Fminbox(), Optim.Options(outer_iterations = 1))

    # might fail if changes are made to Optim.jl
    # TODO: come up with a better test
    #results = Optim.optimize(_objective, initial_x, l, u, Fminbox(); optimizer_o = Optim.Options(iterations = 2))
    #@test Optim.iterations(results) == 470
    @testset "simple input" begin
        function exponential(x)
            return exp((2.0 - x[1])^2) + exp((3.0 - x[2])^2)
        end

        function exponential_gradient!(storage, x)
            storage[1] = -2.0 * (2.0 - x[1]) * exp((2.0 - x[1])^2)
            storage[2] = -2.0 * (3.0 - x[2]) * exp((3.0 - x[2])^2)
            storage
        end

        function exponential_gradient(x)
            storage = similar(x)
            storage[1] = -2.0 * (2.0 - x[1]) * exp((2.0 - x[1])^2)
            storage[2] = -2.0 * (3.0 - x[2]) * exp((3.0 - x[2])^2)
            storage
        end

        initial_x = [0.0, 0.0]
        optimize(exponential, exponential_gradient!, initial_x, BFGS())
        lb = fill(-0.1, 2)
        ub = fill(1.1, 2)
        od = OnceDifferentiable(exponential, initial_x)
        optimize(od, lb, ub, initial_x, Fminbox())
        nd = NonDifferentiable(exponential, initial_x)
        optimize(nd, lb, ub, initial_x, Fminbox(NelderMead()))
        od_forward = OnceDifferentiable(exponential, initial_x; autodiff = AutoForwardDiff())
        optimize(od_forward, lb, ub, initial_x, Fminbox())
        optimize(exponential, lb, ub, initial_x, Fminbox())
        optimize(exponential, exponential_gradient!, lb, ub, initial_x, Fminbox())
        optimize(od, lb, ub, initial_x)
        optimize(od_forward, lb, ub, initial_x)
        optimize(exponential, lb, ub, initial_x)
        optimize(exponential, exponential_gradient!, lb, ub, initial_x)
        @testset "inplace and autodiff keywords #616" begin
            optimize(exponential, lb, ub, initial_x, Fminbox())
            optimize(exponential, lb, ub, initial_x, Fminbox(); autodiff = AutoFiniteDiff(; fdtype = Val(:central)))
            optimize(exponential, lb, ub, initial_x, Fminbox(); autodiff = AutoForwardDiff())
            optimize(
                exponential,
                exponential_gradient,
                lb,
                ub,
                initial_x,
                Fminbox(),
                inplace = false,
            )
        end
        @testset "error for second order methods #616" begin
            @test_throws ArgumentError optimize(
                x -> x,
                (G, x) -> x,
                rand(1),
                rand(1),
                rand(1),
                Fminbox(Newton()),
            )
            @test_throws ArgumentError optimize(
                x -> x,
                (G, x) -> x,
                rand(1),
                rand(1),
                rand(1),
                Fminbox(NewtonTrustRegion()),
            )
        end
        @testset "allow for an Optim.Options to be passed #623" begin
            optimize(exponential, lb, ub, initial_x, Fminbox(), Optim.Options())
            optimize(
                exponential,
                exponential_gradient!,
                lb,
                ub,
                initial_x,
                Fminbox(),
                Optim.Options(),
            )
            @test_broken optimize(
                exponential,
                exponential_gradient,
                lb,
                ub,
                initial_x,
                Optim.Options(),
            )
        end
        @testset "Guard against gbarrier_norm == 0 in computation of initial mu #1233" begin
            l_inf, u_inf = fill(-Inf, 2), fill(Inf, 2)
        
            # gnorm > 0, gbarrier_norm == 0: previously mu = gnorm/0 = Inf
            res = optimize(exponential, l_inf, u_inf, initial_x, Fminbox(), Optim.Options())
            @test Optim.converged(res)
            @test Optim.minimizer(res) ≈ [2.0, 3.0] atol = 1e-3
                                
            # gnorm == 0 and gbarrier_norm == 0: previously mu = 0/0 = NaN
            # ([2.0, 3.0] is the stationary point of `exponential`)
            res = optimize(exponential, l_inf, u_inf, [2.0, 3.0], Fminbox(), Optim.Options())
            @test Optim.converged(res)
            @test Optim.minimizer(res) ≈ [2.0, 3.0]
        
            # initial_mu unit tests
            box_inf = Optim.BoxBarrier(l_inf, u_inf)
            @test Optim.initial_mu(box_inf, [0.0, 0.0], [1.0, 1.0], Fminbox()) == 0  # Inf case
            @test Optim.initial_mu(box_inf, [0.0, 0.0], [0.0, 0.0], Fminbox()) == 0  # NaN case
        
            # half-bounded box: a single finite bound must still give mu > 0
            box_half = Optim.BoxBarrier([-Inf, 0.0], [Inf, Inf])
            @test Optim.initial_mu(box_half, [0.0, 1.0], [1.0, 1.0], Fminbox()) > 0
        
            # explicitly non-finite user-supplied mu0 should still throw
            @test_throws ArgumentError Optim.initial_mu(box_inf, [0.0, 0.0], [1.0, 1.0],
                                                        Fminbox(LBFGS(); mu0 = Inf))
        end
    end
end

@testset "Fminbox boundary starts ($T)" for T in (Float32, Float64)
    options = Optim.Options(g_abstol = T(1e-5), outer_g_abstol = T(1e-5))
    method = Fminbox(GradientDescent(); mu0 = T(NaN), mufactor = T(0.001))
    cases = (
        (0, Inf, 0, 1, 0.01, -1),
        (-Inf, 0, 0, -1, -0.01, 1),
        (10, Inf, 10, 11, 10.1, 9),
        (-Inf, -10, -10, -11, -10.1, -9),
        (2, 6, 2, 4, 2.04, 1),
        (2, 6, 6, 4, 5.96, 7),
    )
    @testset "[$lower, $upper] from $start" for (lower, upper, start, target, interior, outside) in cases
        objective_points = T[]
        gradient_points = T[]
        f = x -> begin
            push!(objective_points, only(x))
            value = abs2(only(x) - T(target))
            @test isfinite(only(x)) && isfinite(value)
            return value
        end
        g! = (g, x) -> begin
            push!(gradient_points, only(x))
            g[1] = 2 * (only(x) - T(target))
            @test isfinite(only(x)) && isfinite(g[1])
            return g
        end

        result = @test_logs (:warn, r"Moving elements to the interior") optimize(
            f, g!, T[lower], T[upper], T[start], method, options,
        )
        @test first(objective_points) ≈ T(interior) rtol = 2 * eps(T)
        @test first(gradient_points) ≈ T(interior) rtol = 2 * eps(T)
        @test only(Optim.minimizer(result)) ≈ T(target) atol = T(1e-4) rtol = 0

        empty!(objective_points)
        empty!(gradient_points)
        @test_throws ArgumentError optimize(f, g!, T[lower], T[upper], T[outside], method, options)
        @test isempty(objective_points) && isempty(gradient_points)
    end

    largest = floatmax(T)
    @test Optim._fminbox_step_above(prevfloat(largest)) == largest
    @test_throws ArgumentError Optim._fminbox_step_above(largest)
end

@testset "#631" begin
    # Fminbox evaluates outside the box #861
    # https://github.com/JuliaNLSolvers/Optim.jl/issues/861
    for m in (GradientDescent(), ConjugateGradient(), BFGS(), LBFGS())
        optimize(
            x -> sqrt(x[1]),
            (g, x) -> (g[1] = 1 / (2 * sqrt(x[1]))),
            [0.0],
            [10.0],
            [1.0],
            Fminbox(m),
        )
        optimize(x -> sqrt(x[1]), [0.0], [10.0], [1.0], Fminbox(m); autodiff = AutoForwardDiff())
    end
end

@testset "#865" begin
    optimize(x -> sum(x), [0.0, 0.0], [2.0, 2.0], [1.0, 1.0], Fminbox(NelderMead()))
end
