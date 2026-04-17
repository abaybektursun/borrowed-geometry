# GoL 2D experiments launched + completed

**Date**: 2026-04-16T14:00Z
**Agent**: agent-1

Launched Game of Life 2D next-state prediction experiments on H100.
A0 (LSTM 554K) and A5 (frozen Gemma L24-29, 6.07M) both completed 50k steps.
Added param-matched A0big (LSTM h=864, 6.07M) as control.

Central finding: when parameter-matched, LSTM beats frozen Gemma on GoL.
The 1000x advantage on 1D CA collapses to neutral on 2D GoL.
Raster-scan encoding destroys 2D spatial locality that Gemma could exploit.
A5 numerically fragile: 2/3 seeds NaN'd. A0big dominates L4 (190x), ties L10-L12.
