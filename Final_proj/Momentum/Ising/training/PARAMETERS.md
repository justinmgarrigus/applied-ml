# VMC with momentum: Ising parameters

Flags are those of [VMC/SGD](../../../VMC/Ising/training/PARAMETERS.md) plus:

| Flag | Default | Meaning |
|---|---:|---|
| `--learning-rate` | 0.01 | Step size multiplying the momentum buffer. |
| `--momentum` | 0.9 | Heavy-ball coefficient m in [0,1); 0 equals SGD. |
| `--max-norm` | 0.1 | Active norm radius applied after the momentum transform. |
| `--optimizer` | momentum | Fixed by this entry point. |
