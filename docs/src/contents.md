# Contents

* Everything ARMModeling.jl exports: `arm_datadir` and the datasets, `model_summary`, `link`, `lppd`, `psisloo`, `waic`, `notebook_layout`, ….
* Turing.jl (`@model`, `NUTS`, `Flat`, `FlatPos`, `filldist`, …) and MCMCChains' `Chains`.
* The functions of this package:

  | Function | Does | With CmdStan.jl |
  |:--|:--|:--|
  | `turing_sample(model)` | samples a Turing `@model`; four chains of 1000 draws. `sampler`, `init` and `rng` are its main options | `stan(m, Sample(); data)` |
  | `posterior_df(chn)` | draws as a DataFrame, one column per parameter element (`mu`, `b.1`, `S.1.2`) | `posterior_df(fit)` |
  | `posterior_df(f, chn)` | the same, with the quantities that `f` computes from the parameters | `transformed parameters` and `generated quantities` |
  | `draws_array(chn)` | draws × chains × parameter elements | |
  | `turing_summary(chn)`, `turing_summary(post)` | mean, sd, bulk ESS and R̂, of all parameters or a selection | `fit_summary(fit)` |
  | `sampler_summary(chn)` | acceptance rate, tree depth, divergences and step size of each chain | CmdStan's diagnostics |
  | `loglik(f, chn)` | pointwise log likelihood, for `lppd`, `psisloo` and `waic` | `log_lik` in `generated quantities` |
  | `ordered(d)` | distribution of an increasing vector (from Bijectors.jl) | `ordered[n]` |
  | `turing_elapsed(chn)`, `turing_elapsed(post)` | elapsed time of the run | |
  | `compare_with_stan(name, prog, data, post)` | runs the Stan program and compares it with `post`; needs `using CmdStan` | |

A simple generated quantity can also be computed from the columns: `post.y_new = rand.(Normal.(post.a, post.sigma))`.
