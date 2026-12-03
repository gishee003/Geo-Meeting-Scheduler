# Solver comparison

Z3 (SMT), OR-Tools CP-SAT and PySAT RC2 (MaxSAT) as the referee, on the same compiled rules. Single-threaded; times are medians.

## Our ten scenarios

| Solver | Best slot correct | Median solve (ms) | Max solve (ms) | Impossible case: core size, minimal | Diagnose (ms) |
|---|---|---|---|---|---|
| Z3 (SMT) | 10/10 | 8.5 | 11.9 | 2 rules, minimal | 3.47 |
| OR-Tools CP-SAT | 10/10 | 2.0 | 7.1 | 2 rules, minimal | 7.26 |
| PySAT RC2 (MaxSAT) | 10/10 | 3.9 | 14.2 | 2 rules, minimal | 1.43 |

## Replaying the hybrid's referee decisions

124 verdicts from the 30 saved hybrid runs (proposals by the AI agents) re-checked.

| Solver | Verdicts matching the log | Median check (ms) |
|---|---|---|
| Z3 (SMT) | 124/124 | 3.17 |
| OR-Tools CP-SAT | 124/124 | 1.86 |
| PySAT RC2 (MaxSAT) | 124/124 | 0.04 |

## Scaling on generated schedules

| People | Days | Grid (min) | Options | Hard rules | Z3 (SMT) (ms) | OR-Tools CP-SAT (ms) | PySAT RC2 (MaxSAT) (ms) | All correct |
|---|---|---|---|---|---|---|---|---|
| 5 | 5 | 15 | 1,920 | 73 | 67.7 | 23.8 | 24.0 | yes |
| 10 | 10 | 15 | 3,840 | 196 | 169.3 | 49.4 | 61.5 | yes |
| 20 | 10 | 15 | 3,840 | 389 | 162.3 | 83.2 | 89.9 | yes |
| 20 | 20 | 15 | 7,680 | 677 | 715.5 | 235.1 | 154.2 | yes |
| 40 | 20 | 15 | 7,680 | 1348 | 545.2 | 324.4 | 123.8 | yes |
| 40 | 20 | 10 | 11,520 | 1348 | 540.5 | 324.8 | 172.0 | yes |
| 60 | 30 | 5 | 34,560 | 2779 | 967.6 | 680.2 | 689.4 | yes |
