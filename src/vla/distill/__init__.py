"""Single-teacher distillation validation: V1 (BC) vs V2 (BC + Procrustes).

Pre-registered goal: does Procrustes alignment to cached Gemma 4 31B L29
hidden states improve a SmolVLA-450M student? Pass/fail gates dual-teacher.

Modules:
  data      - LIBERO chunks + teacher cache loader, paired by chunk_index
  pool      - 4-query attention-pool: [B,T,D] -> [B,4*D]
  loss      - DistillLoss: teacher projection + ds_proc residual
  student   - SmolVLAStudent: wraps lerobot SmolVLAPolicy, hooks suffix_out
  trainer   - train(): V1/V2 fine-tune loop
"""
