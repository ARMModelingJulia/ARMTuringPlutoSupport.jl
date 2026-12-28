```@meta
CurrentModule = ARMTuringPlutoSupport
```

# Functions

The functions this package adds. Those of ARMModeling.jl are in [its documentation](https://armmodelingjulia.github.io/ARMModeling.jl/dev/functions/).

```@docs
ARMTuringPlutoSupport
```

## Sampling

```@docs
turing_sample
```

`ordered` is re-exported from [Bijectors.jl](https://turinglang.org/Bijectors.jl/stable/).

## Results

```@docs
posterior_df(::Chains)
posterior_df(::Any, ::Chains)
draws_array
turing_summary
sampler_summary
turing_elapsed
loglik(::Any, ::Chains)
```

## Comparison with Stan

```@docs
compare_with_stan
```
