# Neural quantum states paper working draft

Read the compiled review copy: [build/main.pdf](build/main.pdf).

This is the manuscript workspace for the current project. The scope is both
Ising and FQHE, with **optimizer comparison as the main question** and
architecture dependence as a secondary question. The abstract, physics
introduction, shared wavefunction/optimizer methods, and conclusion and
discussion are drafted. Section 4 states the user-confirmed successful
optimization runs and discusses possible extensions to physics and AI.
Broader applicability is an expectation, not a measured result. The
architecture parameter table is intentionally blank, as requested;
Section 3 still contains a visibly marked writing plan. Training data,
results, and figures have not been imported or analyzed for this draft.
This is a working draft for collaboration, not a completed experimental
report.

The working title is “Optimizing Neural Quantum States: From Ising to
Fractional Quantum Hall Models.” Authors are alphabetized by surname:
Justin Garrigus, Anzhuoer Li, Hao Sun, and Yiming Xiong. As requested for the
final project, the affiliation area contains only an author-order note and
identifies the document as an Applied Machine Learning final project.
No institutional affiliations or corresponding-author placeholders are used.

## Edit and build

- `abstract.tex`: six-sentence, results-independent working abstract.
- `introduction.tex`: physical models, brief applications, and discrete bases.
- `methods.tex`: our anchored Cartesian coefficient representation and explicit
  parameter variations for energy-based VMC/Adam and vector-distance-based
  MinSR/SPRING; the MLP/Transformer/GNN settings table remains blank.
- `supplementary.tex`: FQHE occupation-sector constraints,
  Hilbert-space/Hamiltonian-dimension and storage discussion, and ground-state
  projection by imaginary-time evolution, Cartesian geometry and sampled fits,
  and Adam moment definitions; included as
  Appendix A after the references in the compiled PDF.
- `outline.tex`: the Section 3 results plan and completed Section 4 conclusion
  and discussion, including limitations and possible future applications.
- `main.tex`: title, authors, template configuration, and document assembly.
- `references.bib`: physics and optimization references used in the draft.
- `build/main.pdf`: compiled review copy.

From this directory:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The abstract describes the formulated comparison and proposed evaluation;
it does not yet state a measured finding. Once the experiments are
selected, revise its ending to state the principal result and its conditions.
Claims about superiority, convergence, speedup, or scaling require the
corresponding numerical evidence.

## Structure

1. **Introduction and Physical Background**: research question, related work,
   physical models and basis conventions.
2. **Neural Wavefunctions and Optimizer Comparisons**: common discrete
   wavefunction formulation and its connection to imaginary-time evolution,
   shared objective and sampling, optimizer updates, and MLP/Transformer/GNN
   architecture details.
3. **Experiments and Results**: A100 setup, matched optimizer comparisons,
   architecture dependence, evaluation, and figures.
4. **Conclusion and Discussion**: supported findings, limitations, and future work.

The former introduction subsection “Shared Discrete Formulation and
Hilbert-Space Growth” has been removed. Its wavefunction and variational
treatment is now introduced in the methods discussion. Hamiltonian dimensions,
the fixed-`Lz=0` constraint, and the entire ground-state imaginary-time
evolution subsection are collected in Appendix A.

Extended derivations, complete hyperparameter tables, and additional diagnostics
can go in appendices. The paper should explain that the projected variational
update approximates imaginary-time evolution. All compared methods operate
within VMC. Energy-based SGD/Adam updates follow the full energy gradient;
MinSR/SPRING fit a phase-aligned tangent-vector displacement and use half that
gradient as their force. The damped, memory-free MinSR control does not
implement the original MinSR paper's spectral filtering.

## Details to resolve when the results are added

The user reports MLP, Transformer, and GNN runs on a separate A100 system. Their
existence is user-provided; their code, configurations, architecture-to-system
mapping, optimizer coverage, and results have not been inspected for this draft.
The abstract describes the intended study, not a verified complete comparison
of every architecture, optimizer, and physical system.

The user asked to leave the A100 architecture settings empty for now. No local
RBM or portable MLP defaults have been substituted into the blank settings
table. Those reference implementations are distinct from the uninspected A100
configurations.

The Cartesian coefficient map is implemented in the repository's
[`fqh_spring/cartesian.py`](https://github.com/justinmgarrigus/applied-ml/blob/73b18a8bbaa4501842818bd42e0595027b6b1fc5/Final_proj/shared/fqh_spring/cartesian.py).
That code is separate from this paper folder.
It was also checked against the local historical floor helper
`SPRING/FQHE/results/runs/ne8_cartesian_floor_172k_20261128/historical_floor.py`,
which is outside this paper package.
It is `psi = exp(f0) * (1 + f_theta - f0)`, with a frozen initial-network
anchor. The trainable channels are auxiliary real/imaginary outputs, not
physical log magnitude and phase. The paper uses `psi` for raw coefficients
and `Phi` for the normalized state.

The Cartesian trainer supplies the full gradient `2*force` to SGD and the
half-gradient `force` to MinSR/SPRING. Adam's equations define the requested
energy-based comparator; its numerical configuration and executed A100 runs
have not been verified. No Adam defaults or results are asserted. The local
Cartesian evidence is from FQHE; architecture details for the separate Ising
and A100 models remain to be recorded. No scientific source or run was changed.

Record the remote models' inputs, auxiliary real/imaginary outputs and coefficient
map, tokenization or graph
definition, symmetry constraints, parameter counts, initialization, optimizer
settings, sampling, precision, software versions, and timing boundaries. Verify
which comparisons have matched seeds and budgets. The local Ising model is an
RBM and the local FQHE baseline is an occupation-coefficient MLP; these do not
establish the architecture details of the separate A100 runs. The A100 model,
memory capacity, and hardware allocation also remain to be recorded.

Local physics references for later writing are
[`SPRING/Ising/PHYSICS.md`](../../SPRING/Ising/PHYSICS.md),
[`SPRING/FQHE/PHYSICS.md`](../../SPRING/FQHE/PHYSICS.md), and the
[`SPRING` method derivation](../../SPRING/README.md). ED is evaluation-only in
the baseline protocol. Fixed `Lz=0` is different from total `L=0`; exact
full-sector measurements and Monte Carlo estimates must be labeled separately.

## Template provenance

The five `.sty`/`.bst` files in this directory were copied without modification
from the [official ICML 2025 style archive](https://media.icml.cc/Conferences/ICML2025/Styles/icml2025.zip),
linked by the [ICML 2025 author instructions](https://icml.cc/Conferences/2025/AuthorInstructions).
`template_provenance.json` records the download date and SHA-256 hashes.

The official style's `accepted` option is used solely to display the requested
author list. `main.tex` uses an author-order/final-project footnote in place of
the conference affiliation and publication notice, and sets final-project PDF
metadata. This does not claim acceptance, submission, or publication at ICML.
