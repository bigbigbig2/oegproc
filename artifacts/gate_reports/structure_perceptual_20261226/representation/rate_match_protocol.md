# K2-B Direct Comparator Bounded Rate Matching Clarification (Frozen Commit 67c6288)

- Applies ONLY when the fixed-menu (`d in {0,1,2,4,8,16,25}`) direct `libjxl` pack selected under `cap_bytes` has `actual_bytes < 0.85 * cap_bytes` AND the fixed menu contains an adjacent finer distance `d_lo` with `bytes(d_lo) > cap_bytes` bracketing `cap_bytes`.
- Evaluates at most `3` binary-search midpoints on `d` using ONLY `actual_bytes <= cap_bytes` and source-only `C9` U8 MSE.
- Zero access to FLIP, rendered probes, or Judge V3; both original fixed-menu and rate-matched packages are retained.
