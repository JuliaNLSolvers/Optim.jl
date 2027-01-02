using NLSolversBase:
    value, value!, gradient!, value_gradient!
####### FIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIX THE MIDDLE OF BOX CASE THAT WAS THERE
mutable struct BarrierWrapper{TO,TB,Tm,TF,TDF} <: AbstractObjective
    obj::TO
    b::TB # barrier
    mu::Tm # multiplier
    Fb::TF
    Ftotal::TF
    DFb::TDF
    DFtotal::TDF
end

NLSolversBase.f_calls(obj::BarrierWrapper) = NLSolversBase.f_calls(obj.obj)
NLSolversBase.g_calls(obj::BarrierWrapper) = NLSolversBase.g_calls(obj.obj)
NLSolversBase.jvp_calls(obj::BarrierWrapper) = NLSolversBase.jvp_calls(obj.obj)
NLSolversBase.h_calls(obj::BarrierWrapper) = NLSolversBase.h_calls(obj.obj)
NLSolversBase.hvp_calls(obj::BarrierWrapper) = NLSolversBase.hvp_calls(obj.obj)

function BarrierWrapper(obj::NonDifferentiable, mu, lower, upper)
    barrier_term = BoxBarrier(lower, upper)

    BarrierWrapper(obj, barrier_term, mu, oftype(obj.F, NaN), oftype(obj.F, NaN), nothing, nothing)
end
function BarrierWrapper(obj::OnceDifferentiable, mu, lower, upper)
    barrier_term = BoxBarrier(lower, upper)

    BarrierWrapper(
        obj,
        barrier_term,
        mu,
        oftype(obj.F, NaN),
        oftype(obj.F, NaN),
        fill!(copy(obj.DF), NaN),
        fill!(copy(obj.DF), NaN),
    )
end

struct BoxBarrier{L,U}
    lower::L
    upper::U
end

_fixed_bound(l, u) = isfinite(l) && l == u

struct FixedBoxCoordinates{I, L} <: Manifold
    indices::I
    lower::L
end

function retract!(m::FixedBoxCoordinates, x)
    for i in m.indices
        x[i] = m.lower[i]
    end
    return x
end

function project_tangent!(m::FixedBoxCoordinates, g, x)
    for i in m.indices
        g[i] = zero(eltype(g))
    end
    return g
end

function in_box(bb::BoxBarrier, x)
    all(x -> x[1] <= x[2] <= x[3], zip(bb.lower, x, bb.upper))
end

# evaluates the value and gradient components coming from the log barrier
function _barrier_term_value(x::T, l, u) where {T}
    dxl = x - l
    dxu = u - x

    if dxl <= 0 || dxu <= 0
        return T(Inf)
    end
    vl = ifelse(isfinite(dxl), -log(dxl), T(0))
    vu = ifelse(isfinite(dxu), -log(dxu), T(0))
    return vl + vu
end
_barrier_value(bb::BoxBarrier, x) =
    mapreduce(x -> _barrier_term_value(x...), +, zip(x, bb.lower, bb.upper))

# Evaluates the gradient components coming from the log barrier
# usually identity is passed as transform but for the initial mu computation
# we use abs. This is a heuristic to avoid zero at central starting points.
function _barrier_term_gradient(x::T, l, u, transform) where {T}
    dxl = x - l
    dxu = u - x
    g = zero(T)
    if isfinite(l)
        g += transform(-one(T) / dxl)
    end
    if isfinite(u)
        g += transform(one(T) / dxu)
    end
    return g
end

function _barrier_weight_changes_gradient(box::BoxBarrier, x, g, mu, next_mu)
    next_mu < mu || return false
    return any(zip(x, g, box.lower, box.upper)) do (xi, gi, li, ui)
        bi = _barrier_term_gradient(xi, li, ui, identity)
        return muladd(mu, bi, gi) != muladd(next_mu, bi, gi)
    end
end

function _barrier_jvp(bb::BoxBarrier, x, v)
    return sum(Broadcast.instantiate(Broadcast.broadcasted((xi, li, ui, vi) -> dot(_barrier_term_gradient(xi, li, ui, identity), vi), x, bb.lower, bb.upper, v)))
end

# Wrappers
function NLSolversBase.value_gradient!(bb::BarrierWrapper, x)
    bb.DFb .= _barrier_term_gradient.(x, bb.b.lower, bb.b.upper, identity)
    bb.Fb = _barrier_value(bb.b, x)
    if in_box(bb.b, x)
        F, DF = value_gradient!(bb.obj, x)
        bb.DFtotal .= muladd.(bb.mu, bb.DFb, DF)
        bb.Ftotal = muladd(bb.mu, bb.Fb, F)
    else
        bb.DFtotal .= bb.mu .* bb.DFb
        bb.Ftotal = bb.mu * bb.Fb
    end
    return bb.Ftotal, bb.DFtotal
end
function NLSolversBase.value!(obj::BarrierWrapper, x)
    obj.Fb = _barrier_value(obj.b, x)
    if in_box(obj.b, x)
        F = value!(obj.obj, x)
        obj.Ftotal = muladd(obj.mu, obj.Fb, F)
    else
        obj.Ftotal = obj.mu * obj.Fb
    end
    return obj.Ftotal
end
function NLSolversBase.value(obj::BarrierWrapper, x)
    Fb = _barrier_value(obj.b, x)
    if in_box(obj.b, x)
        return muladd(obj.mu, Fb, value(obj.obj, x))
    else
        return obj.mu * Fb
    end
end
function NLSolversBase.gradient!(obj::BarrierWrapper, x)
    obj.DFb .= _barrier_term_gradient.(x, obj.b.lower, obj.b.upper, identity)
    if in_box(obj.b, x)
        DF = gradient!(obj.obj, x)
        obj.DFtotal .= muladd.(obj.mu, obj.DFb, DF)
    else
        obj.DFtotal .= obj.mu .* obj.DFb
    end
    return obj.DFtotal
end

function NLSolversBase.jvp!(obj::BarrierWrapper, x, v)
    JVPb = _barrier_jvp(obj.b, x, v)
    if in_box(obj.b, x)
        JVP = NLSolversBase.jvp!(obj.obj, x, v)
        return muladd(obj.mu, JVPb, JVP)
    else
        return obj.mu * JVPb
    end
end
function NLSolversBase.value_jvp!(obj::BarrierWrapper, x, v)
    JVPb = _barrier_jvp(obj.b, x, v)
    obj.Fb = _barrier_value(obj.b, x)
    if in_box(obj.b, x)
        F, JVP = NLSolversBase.value_jvp!(obj.obj, x, v)
        JVPtotal = muladd(obj.mu, JVPb, JVP)
        obj.Ftotal = muladd(obj.mu, obj.Fb, F)
    else
        JVPtotal = obj.mu * JVPb
        obj.Ftotal = obj.mu * obj.Fb
    end
    return obj.Ftotal, JVPtotal
end

# Default preconditioner for box-constrained optimization
# This creates the inverse Hessian of the barrier penalty
function precondprepbox!(P, x, l, u, dfbox)
    @. P.diag = 1 / (dfbox.mu * (1 / (x - l)^2 + 1 / (u - x)^2) + 1)
end

struct Fminbox{O<:AbstractOptimizer,T,P} <: AbstractConstrainedOptimizer
    method::O
    mu0::T
    mufactor::T
    precondprep::P
end

"""
# Fminbox
## Constructor
```julia
Fminbox(method;
        mu0=NaN,
        mufactor=0.0001,
        precondprep(P, x, l, u, mu) -> precondprepbox!(P, x, l, u, mu))
```
## Description
Fminbox implements a primal barrier method for optimization with simple
bounds (or box constraints). A description of an approach very close to
the one implemented here can be found in section 19.6 of Nocedal and Wright
 (sec. 19.6, 2006).

A finite initial coordinate on a one-sided bound moves into the interior by
`max(1, abs(bound)) / 100`, limited by the working precision's finite range.
If the working precision has no finite interior point, Fminbox throws an
`ArgumentError`.

Finite equal bounds hold coordinates fixed with LBFGS, BFGS, ConjugateGradient,
and GradientDescent on the default flat manifold. The initial fixed coordinates
must equal their bounds. For a plain objective with `AutoFiniteDiff`, central
and forward finite-difference probes stay inside the box. Supplied gradients
and prebuilt objectives must handle evaluation at the fixed bounds.

## References
 - Wright, S. J. and J. Nocedal (1999), Numerical optimization. Springer Science 35.67-68: 7.
"""
function Fminbox(
        method::AbstractOptimizer = LBFGS();
        mu0::Real = NaN,
        mufactor::Real = 0.001,
        precondprep = (P, x, l, u, dfbox) -> precondprepbox!(P, x, dfbox.b.lower, dfbox.b.upper, dfbox),
    )
    if method isa Newton || method isa NewtonTrustRegion
        throw(ArgumentError("Newton is not supported as the Fminbox optimizer."))
    end
    Fminbox(method, promote(mu0, mufactor)..., precondprep) # default optimizer
end

function Base.summary(io::IO, F::Fminbox)
    print(io, "Fminbox with ")
    summary(io, F.method)
    return
end

# barrier_method() constructs an optimizer to solve the barrier problem using m = Fminbox.method as the reference.
# Essentially it only updates the P and precondprep fields of `m`.

# fallback
barrier_method(m::AbstractOptimizer, P, precondprep) = error(
    "You need to specify a valid inner optimizer for Fminbox, $m is not supported. Please consult the documentation.",
)

barrier_method(m::ConjugateGradient, P, precondprep, manifold = Flat()) = ConjugateGradient(
    eta = m.eta,
    alphaguess = m.alphaguess!,
    linesearch = m.linesearch!,
    P = P,
    precondprep = precondprep,
    manifold = manifold,
)

barrier_method(m::LBFGS, P, precondprep, manifold = Flat()) = LBFGS(
    alphaguess = m.alphaguess!,
    linesearch = m.linesearch!,
    P = P,
    precondprep = precondprep,
    manifold = manifold,
)

barrier_method(m::GradientDescent, P, precondprep, manifold = Flat()) = GradientDescent(
    alphaguess = m.alphaguess!,
    linesearch = m.linesearch!,
    P = P,
    precondprep = precondprep,
    manifold = manifold,
)

barrier_method(
    m::Union{NelderMead,SimulatedAnnealing,ParticleSwarm,BFGS,AbstractNGMRES},
    P,
    precondprep,
) = m # use `m` as is

function barrier_method(m::BFGS, P, precondprep, manifold::FixedBoxCoordinates)
    return BFGS(
        m.alphaguess!, m.linesearch!, m.initial_invH, m.initial_stepnorm,
        manifold, m.initial_scaling, m.self_scaling,
    )
end

function barrier_method(m::AbstractOptimizer, P, precondprep, manifold)
    throw(ArgumentError(lazy"Fminbox with fixed coordinates does not support $(typeof(m))."))
end

# Attempt to compute a reasonable default mu: at the starting
# position, the gradient of the input function should dominate the
# gradient of the barrier. 
function initial_mu(box::BoxBarrier, x::AbstractArray, g_x::AbstractArray, F::Fminbox)
    # Compute 1-norm of gradient of input function and the gradient of the barrier
    _gnorm = sum(abs, g_x)
    _gbarrier_norm = sum(Broadcast.instantiate(Broadcast.broadcasted((xi, li, ui) -> (_barrier_term_gradient(xi, li, ui, abs)), x, box.lower, box.upper)))

    gnorm, gbarrier_norm, mufactor, mu0 = promote(_gnorm, _gbarrier_norm, F.mufactor, F.mu0)
    mu = if isnan(mu0)
        # Guard against gbarrier_norm == 0 case leading to mu = 0/0, which is NaN
        if gbarrier_norm > 0
            mufactor * gnorm / gbarrier_norm
        else
             # Presumably, there is no barrier function
            zero(gnorm)
        end
    else
        mu0
    end
    if !isfinite(mu)
        throw(ArgumentError(LazyString("Could not compute finite initial mu for Fminbox, got: ", mu0, ". Please provide a finite mu0 value.")))
    end
    return mu
end

function _fixed_box_finite_diff(f, x0::AbstractArray{T}, l, u, ad::ADTypes.AutoFiniteDiff) where {T}
    T <: AbstractFloat || throw(ArgumentError("Finite differences with fixed Fminbox coordinates require floating-point initial coordinates."))
    central = ad.fdtype in (Val(:central), Val{:central})
    if !(central || ad.fdtype in (Val(:forward), Val{:forward}))
        throw(ArgumentError("Fminbox with fixed coordinates supports central and forward finite differences."))
    end

    # Older supported ADTypes versions lack step-size and direction options.
    default_step = central ? cbrt(eps(T)) : sqrt(eps(T))
    relstep = hasproperty(ad, :relstep) ? something(ad.relstep, default_step) : default_step
    absstep = hasproperty(ad, :absstep) ? something(ad.absstep, relstep) : relstep
    dir = !central && hasproperty(ad, :dir) ? ad.dir : true
    trial = similar(x0)

    function fg!(g, x)
        fx = f(x)
        copyto!(trial, x)
        for i in eachindex(x, l, u)
            if _fixed_bound(l[i], u[i])
                g[i] = zero(T)
                continue
            end

            xi = x[i]
            h = max(absstep, relstep * abs(xi)) * abs(dir)
            lo, hi = T(l[i]), T(u[i])
            lo < l[i] && (lo = nextfloat(lo))
            hi > u[i] && (hi = prevfloat(hi))
            lo = max(lo, -floatmax(T))
            hi = min(hi, floatmax(T))
            left = clamp(T(xi - h), lo, hi)
            right = clamp(T(xi + h), lo, hi)
            if !(left < right)
                throw(ArgumentError(lazy"No representable finite difference step at index $i."))
            end

            # Use the actual displacement after clipping the probes to the box.
            if central
                trial[i] = left
                fl = left == xi ? fx : f(trial)
                trial[i] = right
                fr = right == xi ? fx : f(trial)
                g[i] = (fr - fl) / (right - left)
            else
                next = dir > 0 ? right : left
                if next == xi
                    next = dir > 0 ? left : right
                end
                trial[i] = next
                g[i] = (f(trial) - fx) / (next - xi)
            end
            trial[i] = xi
        end
        return fx
    end
    return OnceDifferentiable(f, fg!, fg!, x0, zero(T))
end

function optimize(
    f,
    l::AbstractArray,
    u::AbstractArray,
    x0::AbstractArray,
    F::Fminbox = Fminbox(),
    options::Options = Options();
    inplace::Bool=true,
    autodiff::ADTypes.AbstractADType = DEFAULT_AD_TYPE,
)
    if f isa NonDifferentiable
        f = f.f
    end
    od = if autodiff isa ADTypes.AutoFiniteDiff &&
            !(f isa Union{InplaceObjective, NotInplaceObjective}) &&
            any(t -> _fixed_bound(t...), zip(l, u))
        _fixed_box_finite_diff(f, x0, l, u, autodiff)
    else
        OnceDifferentiable(f, x0, zero(eltype(x0)); inplace, autodiff)
    end
    optimize(od, l, u, x0, F, options)
end

function optimize(
    f,
    g,
    l::AbstractArray,
    u::AbstractArray,
    x0::AbstractArray,
    F::Fminbox = Fminbox(),
    options::Options = Options();
    inplace::Bool = true,
)

    g! = inplace ? g : (G, x) -> copyto!(G, g(x))
    od = OnceDifferentiable(f, g!, x0, zero(eltype(x0)))

    optimize(od, l, u, x0, F, options)
end

function optimize(f, l::Number, u::Number, x0::AbstractArray; autodiff::ADTypes.AbstractADType = DEFAULT_AD_TYPE)
    T = eltype(x0)
    lower, upper = T(l), T(u)
    if _fixed_bound(lower, upper)
        return optimize(f, lower, upper, x0, Fminbox(); autodiff)
    end
    optimize(
        OnceDifferentiable(f, x0, zero(T); autodiff),
        Fill(lower, size(x0)...),
        Fill(upper, size(x0)...),
        x0,
        Fminbox(),
        Options(),
    )
end

function optimize(
    f,
    l::Number,
    u::Number,
    x0::AbstractArray,
    mo::AbstractConstrainedOptimizer,
    opt::Options = Options();
    inplace::Bool=true,
    autodiff::ADTypes.AbstractADType = DEFAULT_AD_TYPE,
)
    T = eltype(x0)
    optimize(
        f,
        Fill(T(l), size(x0)...),
        Fill(T(u), size(x0)...),
        x0,
        mo,
        opt;
        inplace,
        autodiff,
    )
end
function optimize(
    f,
    l::AbstractArray,
    u::Number,
    x0::AbstractArray,
    mo::AbstractConstrainedOptimizer = Fminbox(),
    opt::Options = Options();
    inplace::Bool=true,
    autodiff::ADTypes.AbstractADType = DEFAULT_AD_TYPE,
)
  T = eltype(x0)
optimize(f, T.(l), Fill(T(u), size(x0)...), x0, mo, opt; inplace, autodiff)
end
function optimize(
    f,
    l::Number,
    u::AbstractArray,
    x0::AbstractArray,
    mo::AbstractConstrainedOptimizer=Fminbox(),
    opt::Options = Options();
    inplace::Bool=true,
    autodiff::ADTypes.AbstractADType = DEFAULT_AD_TYPE,
)
    T = eltype(x0)
    optimize(f, Fill(T(l), size(x0)...), T.(u), x0, mo, opt; inplace, autodiff)
end
function optimize(
    f,
    g,
    l::Number,
    u::Number,
    x0::AbstractArray,
    opt::Options;
    inplace::Bool=true,
    autodiff::ADTypes.AbstractADType = DEFAULT_AD_TYPE,
) 

T = eltype(x0)
optimize(
    f,
    g,
    Fill(T(l), size(x0)...),
    Fill(T(u), size(x0)...),
    x0,
    Fminbox(),
    opt;
    inplace,
    autodiff,
)
end
function optimize(
    f,
    g,
    l::AbstractArray,
    u::Number,
    x0::AbstractArray,
    opt::Options;
    inplace::Bool=true,
    autodiff::ADTypes.AbstractADType = DEFAULT_AD_TYPE,
)
T = eltype(x0)
optimize(f, g, T.(l), Fill(T(u), size(x0)...), x0, opt; inplace, autodiff)
end

function optimize(
    f,
    g,
    l::Number,
    u::AbstractArray,
    x0::AbstractArray,
    opt::Options;
    inplace::Bool=true,
    autodiff::ADTypes.AbstractADType = DEFAULT_AD_TYPE,
)
    T= eltype(x0)
    optimize(f, g, Fill(T(l), size(x0)...), T.(u), x0, opt; inplace, autodiff)
end

function _fminbox_step_above(lower)
    step = max(one(lower), abs(lower)) / oftype(lower, 100)
    x = lower + step
    if isinf(x)
        x = floatmax(typeof(lower))
    elseif x == lower
        x = nextfloat(lower)
    end
    if !(lower < x && isfinite(x))
        throw(ArgumentError("No representable finite interior point for the one-sided bound."))
    end
    return x
end

function optimize(
    df::OnceDifferentiable,
    l::AbstractArray,
    u::AbstractArray,
    x0::AbstractArray,
    F::Fminbox = Fminbox(),
    options::Options = Options(),
)

    T = eltype(x0)
    t0 = time()

    outer_iterations = options.outer_iterations
    allow_outer_f_increases = options.allow_outer_f_increases
    show_trace, store_trace, extended_trace =
        options.show_trace, options.store_trace, options.extended_trace

    x = copy(x0)
    P = InverseDiagonal(copy(x0))
    # to be careful about one special case that might occur commonly
    # in practice: the initial guess x is exactly in the center of the
    # box. In that case, gbarrier is zero. But since the
    # initialization only makes use of the magnitude, we can fix this
    # by using the sum of the absolute values of the contributions
    # from each edge.
    boundaryidx = Vector{Int}()
    fixed = nothing
    for i in eachindex(l)
        thisx = x[i]
        thisl = l[i]
        thisu = u[i]

        if _fixed_bound(thisl, thisu)
            thisx == thisl || throw(ArgumentError(lazy"Initial x[$i]=$thisx must equal the fixed bound $thisl."))
            fixed === nothing && (fixed = eltype(eachindex(l))[])
            push!(fixed, i)
        elseif thisx == thisl
            x[i] = if isfinite(thisx) && thisu == Inf
                _fminbox_step_above(thisx)
            else
                T(99) / 100 * thisl + T(1) / 100 * thisu
            end
            push!(boundaryidx, i)
        elseif thisx == thisu
            x[i] = if isfinite(thisx) && thisl == -Inf
                -_fminbox_step_above(-thisx)
            else
                T(1) / 100 * thisl + T(99) / 100 * thisu
            end
            push!(boundaryidx, i)
        elseif thisx < thisl || thisx > thisu
            throw(
                ArgumentError(
                    "Initial x[$(Tuple(CartesianIndices(x)[i]))]=$thisx is outside of [$thisl, $thisu]",
                ),
            )
        end
    end
    if length(boundaryidx) > 0
        @warn(
            "Initial position cannot be on the boundary of the box. Moving elements to the interior.\nElement indices affected: $boundaryidx"
        )
    end

    bl, bu = l, u
    manifold = Flat()
    if fixed !== nothing
        if hasproperty(F.method, :manifold) && !(F.method.manifold isa Flat)
            throw(ArgumentError("Fminbox cannot combine fixed coordinates with another manifold."))
        end
        manifold = FixedBoxCoordinates(fixed, l)
        # The manifold enforces equality, so fixed coordinates contribute no barrier.
        bl = map((li, ui) -> _fixed_bound(li, ui) ? T(-Inf) : li, l, u)
        bu = map((li, ui) -> _fixed_bound(li, ui) ? T(Inf) : ui, l, u)
    end
    dfbox = BarrierWrapper(df, zero(T), bl, bu)
    # Use the barrier-aware preconditioner to define
    # barrier-aware optimization method instance (precondition relevance)
    precondprep = (P, x) -> F.precondprep(P, x, l, u, dfbox)
    _optimizer = if fixed === nothing
        barrier_method(F.method, P, precondprep)
    else
        barrier_method(F.method, P, precondprep, manifold)
    end

    # we wait until state has been initialized to set the initial mu because we need the gradient of the objective
    state = initial_state(_optimizer, options, df, x)
    @assert state.x == x
    f_x = state.f_x
    g_x = if hasproperty(state, :g_x)
        copy(state.g_x)
    else
        copy(gradient!(dfbox, x))
    end
    box = dfbox.b
    mu = initial_mu(box, x, g_x, F)

    if show_trace > 00
        println("Fminbox")
        println("-------")
        print("Initial mu = ")
        show(IOContext(stdout, :compact => true), "text/plain", dfbox.mu)
        println("\n")
    end

    # First iteration
    iteration = 1
    _time = time()

    # Optimize with current setting of mu
    if show_trace > 0
        header_string = "Fminbox iteration $iteration"
        println(header_string)
        println("-"^length(header_string))
        print("Calling inner optimizer with mu = ")
        show(IOContext(stdout, :compact => true), "text/plain", dfbox.mu)
        println("\n")
        println("(numbers below include barrier contribution)")
    end

    # We add the barrier term to the objective function
    # Since this changes the objective of the inner optimizer, we have to reset its state
    dfbox = BarrierWrapper(df, mu, bl, bu)
    reset!(_optimizer, state, dfbox, x)

    # Store current state
    x_previous = copy(x)
    f_x_previous = f_x

    results = optimize(dfbox, x, _optimizer, options, state)
    stopped_by_callback = results.stopped_by.callback
    # TODO: Reset everything? Add upstream API for resetting call counters?
    dfbox.obj.f_calls = 0
    if hasfield(typeof(dfbox.obj), :df_calls)
        dfbox.obj.df_calls = 0
    end
    if hasfield(typeof(dfbox.obj), :h_calls)
        dfbox.obj.h_calls = 0
    end

    # Compute function value and gradient (without barrier term)
    copyto!(x, minimizer(results))
    f_x, _g_x = value_gradient!(df, x)
    copyto!(g_x, _g_x)

    boxdist = Base.minimum(((xi, li, ui),) -> min(xi - li, ui - xi), zip(x, l, u)) # Base.minimum !== minimum
    if show_trace > 0
        println()
        println("Exiting inner optimizer with x = ", x)
        print("Current distance to box: ")
        show(IOContext(stdout, :compact => true), "text/plain", boxdist)
        println()
        println("Decreasing barrier term μ.\n")
    end

    # Test for convergence
    # Evaluate the projected displacement without subtracting a small step from x.
    g = clamp.(g_x, x .- u, x .- l)
    project_tangent!(manifold, g, x)
    _x_converged, _f_converged, _g_converged, f_increased =
        assess_convergence(
            x,
            x_previous,
            f_x,
            f_x_previous,
            g,
            options.outer_x_abstol,
            options.outer_x_reltol,
            options.outer_f_abstol,
            options.outer_f_reltol,
            options.outer_g_abstol,
        )
    # A stationary barrier subproblem can still have a nonzero box residual.
    # If the iterate did not move, let the next barrier weight change the subproblem.
    if !_g_converged && x == x_previous &&
            _barrier_weight_changes_gradient(box, x, g_x, mu, mu * T(F.mufactor))
        _x_converged = _f_converged = false
    end
    converged =
        _x_converged ||
        _f_converged ||
        _g_converged ||
        stopped_by_callback
    _time = time()
    stopped_by_time_limit = _time - t0 > options.time_limit
    stopped = stopped_by_time_limit

    if f_increased && !allow_outer_f_increases
        @warn("f(x) increased: stopping optimization")
    else
        while !converged && !stopped && iteration < outer_iterations
            # Increment the number of steps we've had to perform
            iteration += 1

            # Decrease mu
            mu *= T(F.mufactor)

            # Optimize with current setting of mu
            if show_trace > 0
                header_string = "Fminbox iteration $iteration"
                println(header_string)
                println("-"^length(header_string))
                print("Calling inner optimizer with mu = ")
                show(IOContext(stdout, :compact => true), "text/plain", dfbox.mu)
                println("\n")
                println("(numbers below include barrier contribution)")
            end

            # We need to update the barrier term of the objective function.
            # Since this changes the objective of the inner optimizer, we have to reset its state
            dfbox = BarrierWrapper(df, mu, bl, bu)
            reset!(_optimizer, state, dfbox, x)

            # Store current state
            copyto!(x_previous, x)
            f_x_previous = f_x

            resultsnew = optimize(dfbox, x, _optimizer, options, state)
            stopped_by_callback = resultsnew.stopped_by.callback
            append!(results, resultsnew)
            # TODO: Reset everything? Add upstream API for resetting call counters?
            dfbox.obj.f_calls = 0
            if hasfield(typeof(dfbox.obj), :df_calls)
                dfbox.obj.df_calls = 0
            end
            if hasfield(typeof(dfbox.obj), :h_calls)
                dfbox.obj.h_calls = 0
            end

            # Compute function value and gradient (without barrier term)
            copyto!(x, minimizer(results))
            f_x, _g_x = value_gradient!(df, x)
            copyto!(g_x, _g_x)

            boxdist = Base.minimum(((xi, li, ui),) -> min(xi - li, ui - xi), zip(x, l, u)) # Base.minimum !== minimum
            if show_trace > 0
                println()
                println("Exiting inner optimizer with x = ", x)
                print("Current distance to box: ")
                show(IOContext(stdout, :compact => true), "text/plain", boxdist)
                println()
                println("Decreasing barrier term μ.\n")
            end

            # Test for convergence
            g .= clamp.(g_x, x .- u, x .- l)
            project_tangent!(manifold, g, x)
            _x_converged, _f_converged, _g_converged, f_increased =
                assess_convergence(
                    x,
                    x_previous,
                    f_x,
                    f_x_previous,
                    g,
                    options.outer_x_abstol,
                    options.outer_x_reltol,
                    options.outer_f_abstol,
                    options.outer_f_reltol,
                    options.outer_g_abstol,
                )
            if !_g_converged && x == x_previous &&
                    _barrier_weight_changes_gradient(box, x, g_x, mu, mu * T(F.mufactor))
                _x_converged = _f_converged = false
            end
            converged =
                _x_converged ||
                _f_converged ||
                _g_converged ||
                stopped_by_callback
            if f_increased && !allow_outer_f_increases
                @warn("f(x) increased: stopping optimization")
                break
            end
            _time = time()
            stopped_by_time_limit = _time - t0 > options.time_limit
            stopped = stopped_by_time_limit
        end
    end

    dx = x_abschange(x, x_previous)
    df_abs = f_abschange(f_x, f_x_previous)
    if results.stopped_by.ls_failed
        # Unchanged x or f after a failed search cannot certify convergence.
        _x_converged &= !iszero(dx)
        _f_converged &= f_x < f_x_previous
    end

    stopped_by = (
        f_limit_reached = false,
        g_limit_reached = false,
        h_limit_reached = false,
        time_limit = stopped_by_time_limit,
        callback = stopped_by_callback,
        f_increased = f_increased && !options.allow_f_increases,
        ls_failed = results.stopped_by.ls_failed && !(_x_converged || _f_converged || _g_converged),
        iterations = results.stopped_by.iterations ||
            (iteration >= outer_iterations && !converged && !stopped),
        x_converged = _x_converged,
        f_converged = _f_converged,
        g_converged = _g_converged,
        small_trustregion_radius = false,
    )
    termination_code = if _g_converged
        TerminationCode.GradientNorm
    elseif stopped_by.ls_failed
        TerminationCode.FailedLinesearch
    elseif _x_converged
        iszero(dx) ? TerminationCode.NoXChange : TerminationCode.SmallXChange
    elseif _f_converged
        iszero(df_abs) ? TerminationCode.NoObjectiveChange : TerminationCode.SmallObjectiveChange
    else
        _nonconvergence_code((; f_x), stopped_by)
    end

    return MultivariateOptimizationResults(
        F,
        x0,
        x,
        f_x,
        iteration,
        oftype(results.x_abstol, options.outer_x_abstol),
        oftype(results.x_reltol, options.outer_x_reltol),
        dx,
        x_relchange(x, x_previous),
        oftype(results.f_abstol, options.outer_f_abstol),
        oftype(results.f_reltol, options.outer_f_reltol),
        df_abs,
        f_relchange(f_x, f_x_previous),
        oftype(results.g_abstol, options.outer_g_abstol),
        g_residual(g),
        results.trace,
        results.f_calls,
        results.g_calls,
        results.jvp_calls,
        results.h_calls,
        results.hvp_calls,
        options.time_limit,
        _time - t0,
        stopped_by,
        termination_code,
    )
end
