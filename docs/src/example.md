# Example

The regression of a child's test score on the mother's IQ score, from section 3.1. In Stan it is:

```stan
data { int N; vector[N] x; vector[N] y; }
parameters { real a; real b; real<lower=0> sigma; }
model { y ~ normal(a + b * x, sigma); }
```

For Turing.jl, the `data` block becomes the arguments of the `@model` function and the `model` block its body. The Stan program has no priors, so the parameters have flat priors: `Flat()` for `real` and `FlatPos(0.0)` for `real<lower=0>`:

```julia
using CairoMakie
using ARMTuringPlutoSupport     # ARMModeling.jl and Turing.jl

kidiq = CSV.read(arm_datadir("KidIQ", "kidiq.csv"), DataFrame)

@model function one_predictor(y, x)
    a ~ Flat()
    b ~ Flat()
    sigma ~ FlatPos(0.0)
    for i in eachindex(y)
        y[i] ~ Normal(a + b * x[i], sigma)
    end
end

fit = turing_sample(one_predictor(kidiq.kid_score, kidiq.mom_iq))
turing_summary(fit)

post = posterior_df(fit)
model_summary(post, [:a, :b, :sigma])
trankplot(post, "b")
```

A prior replaces the flat one: `b ~ normal(0, 1)` becomes `b ~ Normal(0, 1)`.
