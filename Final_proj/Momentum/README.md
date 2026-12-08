# VMC with momentum

Same variational Monte Carlo problem as [VMC/SGD](../VMC/README.md); only the
update differs: heavy-ball momentum, `v <- m*v + g`, `u = -eta*v`, applied to the
full physical gradient `g = 2 Cov(O, E_loc)` (`optax.sgd(momentum=m)`), followed
by the same applied-update norm cap (`--max-norm`, radius not squared). With
`--momentum 0` it reproduces plain SGD exactly. No Nesterov variant.

Only [Ising](Ising/PHYSICS.md) is implemented. Physics and sampling live in the
[shared backend](../shared/ising_backend.py); ED is the shared
[benchmark database](../benchmarks/README.md), used for evaluation only.
Momentum raises the effective step by about 1/(1-m), so its best learning rate
differs from SGD's. See the [tuned comparison](../benchmarks/ising/optimizer_comparison/README.md).
