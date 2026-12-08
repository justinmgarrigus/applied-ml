# Neural quantum states: optimizer comparison

Start with an **algorithm**, then choose **Ising** or **FQHE**. All methods use
variational energy as the loss. SPRING, SGD and MinSR use the variational
Monte Carlo (VMC) framework; SA currently uses exact full-basis Ising energy.

| Algorithm | Update | Start here |
|---|---|---|
| SPRING | Sample-space reconfiguration with remembered directions | [SPRING](SPRING/README.md) |
| VMC | Ordinary stochastic gradient descent on energy | [VMC](VMC/README.md) |
| Momentum (Ising only) | SGD with heavy-ball momentum, with update-norm cap | [Momentum](Momentum/README.md) |
| Adam (Ising only) | Adam on the energy gradient, with update-norm cap | [Adam](Adam/README.md) |
| RMSProp (Ising only) | RMSProp on the energy gradient, with update-norm cap | [RMSProp](RMSProp/README.md) |
| MinSR | Memory-free, damped minimum-norm/SR control | [MinSR](MinSR/README.md) |
| SA (Ising only) | Gradient-free weight search with exact full-basis loss | [SA](SA/README.md) |

```text
Final_proj/
├── SPRING/                 # checked first, before adding the controls
│   ├── README.md
│   ├── Ising/
│   │   ├── PHYSICS.md
│   │   ├── RUN_TRAINING.md
│   │   ├── training/       # entry point, configurations, PARAMETERS.md
│   │   └── results/        # retained evidence and fresh run directories
│   └── FQHE/               # same structure
├── VMC/                    # Ising/ and FQHE/, same structure
├── MinSR/                  # Ising/ and FQHE/, same structure
├── SA/                     # Ising only; exact-objective simulated annealing
├── shared/                 # common physics/model backend + licensed optimizer
├── benchmarks/             # shared ED solvers, inputs, outputs, validation
├── documents/              # reports and presentations
├── tools/                  # layout checks and curated Git export
└── AGENTS.md               # instructions for the next agent
```

There is **no benchmark folder inside a physics subfolder**. All methods use
the same [ED database](benchmarks/README.md). The frozen database has 11
Hamiltonian instances and 12,085 basis rows counted per instance: 1,488 Ising
and 10,597 FQHE. These are configurations, not supervised training labels.

Read [shared/README.md](shared/README.md) for installation. Each physics folder
explains the input, wavefunction output, Hamiltonian action, loss, sampling,
updates and saved files. Read its `training/PARAMETERS.md` before tuning.
Small smoke runs validate execution; they do not establish an optimizer
ranking. A matched, multi-seed convergence comparison remains research work.
K-FAC and Hubbard are not implemented here.

SA is a separate exact-objective small-Ising baseline, without sampled loss or
gradients. Its artificial temperature controls weight acceptance only. The
other runners retain sampled updates; these are not yet matched experiments.

Historical results include the accurate small Ising example and the stopped
large FQHE study. The latter uses a separate angular-momentum-aware research
protocol, not the portable energy-only baseline. See
[SPRING/FQHE/results](SPRING/FQHE/results/README.md) for provenance and limits.
The local old physics-first trees remain frozen archives, preserving absolute
checkpoint paths and source hashes. New work starts in the algorithm folders;
the Git export excludes those large archives. See [migration](MIGRATION.md).

The [Ising optimizer benchmark](benchmarks/ising/optimizer_comparison/README.md) includes tuning results, evaluation runs, and convergence figures.

The [two-page proposal](documents/project_report/SPRING_Proposal.pdf) remains the
canonical proposal. The current course materials are under
[presentation](documents/presentation/) and [project report](documents/project_report/).
See [submission details](SUBMISSION.md) and
[third-party notices](THIRD_PARTY.md). Contributor: **PassengerAn**.
