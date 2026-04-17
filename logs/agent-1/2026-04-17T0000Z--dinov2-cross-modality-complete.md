# DINOv2 cross-modality complete

**Date**: 2026-04-17T00:00Z
**Agent**: agent-1

DINOv2 (frozen vision transformer) tested on all 4 tasks: copy, assoc_recall, CA R90, GoL.
Result: DINOv2 fails all 4 tasks. Eval bit_err stuck at random baseline across all grid sizes and seeds.

H2 confirmed: pretrained geometry transfer is modality-specific.
Vision transformer geometry (DINOv2) does not transfer to sequential/algorithmic tasks,
even though language transformer geometry (Gemma) does on 1D tasks.
