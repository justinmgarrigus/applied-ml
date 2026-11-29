# MinSR added to Yiming's stage-3 Ising comparison

Protocol: Yiming-dev 7fb690a `fair_comparison.py` unchanged (N=6, hidden 12, J=h=1, 250 updates x 128 Born draws; 40 trials on seeds 101-105, selection by worst tuning-seed error; final seeds 7-16).
MinSR candidates = SPRING's 40 recorded (lr, max_norm, damping) draws with mu=0 (replay verified against stage3_tune_results.json).

| Method | Median final error (J) | Mean | Worst seed | Best seed | Median fidelity |
|---|---:|---:|---:|---:|---:|
| SPRING | 2.87e-08 | 1.77e-07 | 8.95e-07 | 9.89e-12 | 1.000000 |
| MinSR (damped, mu=0) | 2.75e-07 | 3.51e-06 | 2.69e-05 | 7.24e-11 | 1.000000 |
| Adam | 2.88e-04 | 4.17e-04 | 1.47e-03 | 1.75e-04 | 0.999939 |
| SGD + momentum | 3.16e-04 | 1.26e-01 | 1.26e+00 | 2.07e-04 | 0.999944 |
| Simulated annealing | 4.77e-04 | 5.21e-04 | 8.71e-04 | 3.49e-04 | 0.999951 |
| SGD | 5.80e-04 | 6.55e-04 | 1.16e-03 | 3.48e-04 | 0.999906 |
| RMSProp | 1.61e-03 | 1.83e-03 | 4.83e-03 | 6.89e-04 | 0.999564 |

Selected MinSR: {"damping": 3.46e-05, "lr": 0.10428, "max_norm": 1.0, "mu": 0.0}
Simulated annealing reports its best of 10,000 exact-energy proposals (as in Yiming's table).
