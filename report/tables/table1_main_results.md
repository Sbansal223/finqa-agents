| System | n | Accuracy [95% CI] | Calls/q | Tokens/q | Seconds/q | Errors | p vs team |
|---|---|---|---|---|---|---|---|
| Direct | 100 | 33.0% [24.0%, 42.0%] | 1.0 | 1,112 | 3.9 | 0 | 0.038 |
| CoT | 100 | 46.0% [36.0%, 56.0%] | 1.0 | 1,247 | 10.8 | 0 | 1.000 |
| PoT | 100 | 55.0% [45.0%, 64.0%] | 1.2 | 1,495 | 11.2 | 8 | 0.243 |
| Self-consistency (5) | 100 | 62.0% [53.0%, 71.0%] | 5.0 | 6,245 | 42.8 | 0 | 0.024 |
| Self-refine | 100 | 57.0% [48.0%, 67.0%] | 2.4 | 3,357 | 16.3 | 9 | 0.154 |
| Team (full) | 100 | 47.0% [37.0%, 56.0%] | 4.5 | 4,729 | 37.6 | 16 | — |
| Team − Auditor * | 100 | 40.0% [30.0%, 50.0%] | 2.3 | 1,999 | 24.6 | 16 | 0.039 |
| Team, 1 round * | 100 | 45.0% [35.0%, 55.0%] | 3.8 | 3,822 | 33.0 | 16 | 0.688 |
| Team − Extractor | 100 | 59.0% [49.0%, 69.0%] | 4.4 | 6,394 | 39.2 | 3 | 0.088 |
| Team − code | 100 | 56.0% [46.0%, 65.0%] | 4.0 | 4,464 | 37.7 | 0 | 0.093 |

Accuracy with 95% bootstrap CI (1,000 resamples). p: exact McNemar test vs Team (full) on the same questions. * derived from Team (full)'s answer after that round, not run separately.
