# Preparation log

## 2026-10-02: read-only provenance-audit serialization fix

The first cluster-side `audit_setup.py` execution completed its scientific
checks but failed while writing `protocol_audit.json` because pandas comparisons
returned `numpy.bool_` values, which the standard JSON encoder does not
serialize. No GPU job, model fit, checkpoint, prediction, or result file was
created. The audit now converts every check result to a native Python `bool`
before constructing the JSON payload. The complete audit is rerun after this
change; the failed attempt is not treated as a protocol or model-training
failure.
# 2026-10-02 smoke-test correction and two-GPU preparation

- CPU preflight job 405887 passed the corrected outer-test protocol audit.
- The first disposable smoke allocation, job 405943, stopped during
  Lightning's default two-batch validation sanity pass because that partial
  pass did not contain every retained endpoint. The complete inner-validation
  partition was independently verified to contain all endpoints.
- The LOTO trainer now sets `num_sanity_val_steps=0`; checkpoint selection is
  still based on the complete inner-validation loader after each training
  epoch. No production result was created by the failed smoke run.
- The blocked canary from that failed smoke was cancelled and must not be
  reused.
- A disjoint two-lane recovery helper and a two-GPU overlap audit were added.
  These affect scheduling only and cannot be released until the corrected
  smoke, the one-GPU real canary, and the two-GPU overlap gate all pass.
- A dependency-gated launcher was added so a successful canary is re-audited
  on CPU before the two-GPU overlap test. Production lanes depend on the
  overlap audit, and final aggregation waits for both lanes.
- The first overlap-array attempt revealed a cluster QoS limit of one GPU job
  per user. Its fold-1 task was retained, while its second task and downstream
  jobs were replaced. The corrected design requests two 40-GB GPU resources
  in one allocation and launches two exclusive one-GPU SLURM steps. Production
  uses the same single-allocation/two-step design, preserving isolated
  single-GPU model training while satisfying the QoS limit.
- The two-GPU allocation uses the cluster's dedicated `gpu40g24m` QoS
  (two `7g.40gb` devices, 24 CPUs, and 128 GB RAM). Each fold receives one
  GPU, 12 CPUs, and 64 GB RAM; the model retains its fixed eight DataLoader
  workers.
- Production keeps each acquired two-GPU allocation for multiple disjoint
  fold pairs. It stops launching new pairs after six hours of an eight-hour
  allocation, leaving a two-hour safety margin. Fold-level `last.ckpt` files
  support recovery if an unusually slow pair reaches the wall-time.
- The initial 24-CPU two-GPU request remained pending when exactly two 40-GB
  GPUs but only 23 CPU cores were free. The request was reduced to 22 CPUs,
  assigning 11 CPUs to each fold. This remains above the fixed eight
  DataLoader workers per fold and changes throughput allocation only, not the
  data, optimization, model, or evaluation protocol.
- The first 22-CPU/two-GPU allocation successfully created two concurrent
  one-GPU SLURM steps, but their login shells reset the virtual-environment
  `PATH`; both exited before training with a missing `pytorch_lightning`
  import. No fold output was completed. The steps now use the absolute project
  virtual-environment Python and non-login Bash shells.
- That failed allocation also showed that exported Bash functions did not
  inherit the parent shell's `errexit`; their final marker commands could mask
  an earlier Python failure. The step commands now explicitly enable
  `set -euo pipefail`, and the false overlap markers were removed before
  resubmission. No production dependency used those markers.
- At the user's request, the waiting two-GPU chain was replaced with one
  persistent `gpu40g` lane. It preserves completed folds, selects the next
  incomplete fold deterministically, reuses each eight-hour allocation for
  multiple folds, and retains the six-hour new-launch cutoff plus checkpoint
  recovery.
- The waiting two-GPU jobs 406027--406030 were cancelled before they acquired
  resources. The replacement serial array is job 406031 and its dependent CPU
  aggregation is job 406032. Array task 406031_0 (scheduler job 406033) started
  on `cuaim-dgx-01` with one `7g.40gb` GPU. It selected `NP-KV` fold 0,
  initialized W&B online, confirmed CUDA use, and wrote both the epoch-0 best
  checkpoint and resumable `last.ckpt`; the persistent lane was therefore
  accepted as healthy.
