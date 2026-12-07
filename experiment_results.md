# Experiment results

Generated: 2026-12-07 14:02:53

## RQ2 — Impact of feedback on error recovery

3 queries with intentional errors, each run with `enable_feedback=False` and `enable_feedback=True`.

| Query   | Feedback   | Status   |   Steps |   Time (s) |   Tokens | Note                                      |
|---------|------------|----------|---------|------------|----------|-------------------------------------------|
| Q1      | off        | SUCCESS  |       3 |      2.347 |     2983 | wrong column: 'Price' (real: Revenue_USD) |
| Q1      | on         | SUCCESS  |       3 |     10.415 |     3177 | wrong column: 'Price' (real: Revenue_USD) |
| Q2      | off        | FAILED   |       2 |      7.426 |     2104 | non-existent category: 'Automotive'       |
| Q2      | on         | SUCCESS  |       3 |      3.88  |     3083 | non-existent category: 'Automotive'       |
| Q3      | off        | FAILED   |       2 |      2.861 |     1735 | wrong column in find_anomalies: 'Price'   |
| Q3      | on         | SUCCESS  |       6 |    122.099 |     6325 | wrong column in find_anomalies: 'Price'   |

## RQ4 — Impact of max_steps on reliability and resources

One multi-step query run with `max_steps=2`, `max_steps=4` and `max_steps=8`.

|   max_steps | Status            |   Steps |   Time (s) |   Tokens |
|-------------|-------------------|---------|------------|----------|
|           2 | MAX_STEPS_REACHED |       2 |     24.317 |     1986 |
|           4 | MAX_STEPS_REACHED |       4 |      6.881 |     4756 |
|           8 | SUCCESS           |       5 |     22.557 |     6904 |

