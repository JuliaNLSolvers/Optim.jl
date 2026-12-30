@testset "Nelder Mead" begin
    # Test Optim.nelder_mead for all functions except Large Polynomials in MultivariateProblems.UnconstrainedProblems.examples
    skip = (
        "Large Polynomial",
        "Extended Powell",
        "Quadratic Diagonal",
        "Extended Rosenbrock",
        "Paraboloid Diagonal",
        "Paraboloid Random Matrix",
        "Trigonometric",
        "Penalty Function I",
    )
    run_optim_tests(
        NelderMead(),
        minimum_exceptions = (("Exponential", 1),),
        skip = skip,
        show_name = debug_printing,
    )

    # Test if the trace is correctly stored.
    prob = MultivariateProblems.UnconstrainedProblems.examples["Rosenbrock"]
    res = Optim.optimize(
        MVP.objective(prob),
        prob.initial_x,
        NelderMead(),
        Optim.Options(
            store_trace = true,
            extended_trace = true,
        ),
    )
    @test (
        length(unique(Optim.g_norm_trace(res))) != 1 ||
        length(unique(Optim.f_trace(res))) != 1
    )
    @test issorted(Optim.f_trace(res); rev = true)
    @test !(res.trace[1].metadata["centroid"] === res.trace[end].metadata["centroid"])

    @testset "Infinite simplex vertex (#1231)" begin
        f(x) = norm(x) > 1 ? Inf : sum(x)
        result = optimize(f, [0.7, 0.3], NelderMead())
        @test Optim.iterations(result) > 0
        @test Optim.converged(result)
        @test Optim.minimum(result) < -1.3
        @test norm(Optim.minimizer(result)) <= 1

        # The same invalid initial vertex, but with a known interior minimizer.
        g(x) = norm(x) > 1 ? Inf : sum(abs2, x)
        result = optimize(g, [0.7, 0.3], NelderMead())
        @test Optim.converged(result)
        @test Optim.minimum(result) < 1e-7

        # If shrinking cannot find another admissible point, respect the iteration limit.
        x0 = [0.7, 0.3]
        result = optimize(x -> x == x0 ? 1.0 : Inf, x0, NelderMead(), Optim.Options(iterations = 3))
        @test Optim.iterations(result) == 3
        @test !Optim.converged(result)
        @test Optim.termination_code(result) == Optim.TerminationCode.Iterations
        @test Optim.minimizer(result) == x0

        # Other nonfinite values are still rejected at initialization.
        for invalid in (NaN, -Inf)
            result = optimize(x -> norm(x) > 1 ? invalid : sum(x), [0.7, 0.3], NelderMead())
            @test Optim.iterations(result) == 0
            @test !Optim.converged(result)
        end
        result = optimize(x -> Inf, [0.7, 0.3], NelderMead())
        @test Optim.iterations(result) == 0
        @test !Optim.converged(result)
    end

    # Callbacks and the trace see the best vertex so far (#1323)
    @testset "current estimate" begin
        ncalls = 0
        f(x) = (ncalls += 1; (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2)
        x0 = [-1.0, 1.0]
        xs = Vector{Float64}[]
        fx = Float64[]
        cb = s -> (push!(xs, copy(s.x)); push!(fx, s.f_x); false)
        res = optimize(
            f,
            x0,
            NelderMead(),
            Optim.Options(; iterations = 50, store_trace = true, callback = cb),
        )
        @test Optim.f_calls(res) == ncalls
        @test length(fx) == Optim.iterations(res) + 1
        @test xs[1] == x0
        @test fx[1] == f(x0)
        @test !all(==(fx[1]), fx)
        @test issorted(fx; rev = true)
        @test all(f(x) == fxk for (x, fxk) in zip(xs, fx))
        @test Optim.f_trace(res) == fx
        @test Optim.minimum(res) <= last(fx)
    end
end
