# Sampling a translated model with Turing.jl.

"""
    turing_sample(model; sampler = NUTS(1000, 0.8), ndraws = 1000, nchains = 4,
                  rng = default_rng(), ensemble = MCMCSerial(), init = nothing,
                  progress = false, kwargs...) -> MCMCChains.Chains

Sample the Turing.jl `model` with `sampler`, `nchains` chains of `ndraws` draws each, after
warmup. The default is NUTS with Stan's defaults: 1000 warmup (adaptation) steps and a target
acceptance rate of 0.8 (Turing's own default is 0.65). The result is an `MCMCChains.Chains`,
which keeps the start and stop time of each chain (see [`turing_elapsed`](@ref)).

Chains run one after another (`MCMCSerial()`); pass `ensemble = MCMCThreads()` to run them on
threads. The first run of a model includes Julia's compilation of its code.

`init` is a NamedTuple of starting values, as Stan's `init`: every chain starts there. A
vector of NamedTuples has the starting values of each chain. By default Turing chooses the
starting points.

Other keywords go to Turing's `sample`. Stan's `Sample(delta = 0.99)` is
`sampler = NUTS(1000, 0.99)`.

For models with hundreds of parameters use
`sampler = NUTS(1000, 0.8; adtype = AutoReverseDiff(; compile = true))`. A compiled tape is
only valid when the model has no `if`s or loops whose path depends on the parameter values.
`turing_sample` first checks the gradient at two points, and throws an error if the compiled
tape is not valid there.

### Example
```julia
@model function one_predictor(y, x)
    a ~ Flat()
    b ~ Flat()
    sigma ~ FlatPos(0.0)
    for i in eachindex(y)
        y[i] ~ Normal(a + b * x[i], sigma)
    end
end
chn = turing_sample(one_predictor(kidiq.kid_score, kidiq.mom_iq))
post = posterior_df(chn)
```
"""
function turing_sample(model::DynamicPPL.Model; sampler = NUTS(1000, 0.8), ndraws::Integer = 1000,
        nchains::Integer = 4, rng::AbstractRNG = Random.default_rng(), ensemble = MCMCSerial(),
        init = nothing, progress::Bool = false, kwargs...)
    check_tape(model, sampler)
    kw = isnothing(init) ? (; kwargs...) :
        (; initial_params = initial_params(init, nchains), kwargs...)
    sample(rng, model, sampler, ensemble, ndraws, nchains; chain_type = Chains, progress, kw...)
end

initial_params(init, nchains) = fill(InitFromParams(init), nchains)
function initial_params(init::AbstractVector, nchains)
    length(init) == nchains ||
        throw(ArgumentError("`init` has starting values for $(length(init)) chains, not $nchains"))
    InitFromParams.(init)
end
