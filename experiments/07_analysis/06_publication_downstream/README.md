# Publication downstream analysis

This workflow regenerates the manuscript's late Results analyses from the corrected
five-fold formal GCMG-DRP checkpoints.

- Reliability and case-study predictions are the row-wise mean of all five stored
  blended predictions on the fixed 15,910-pair held-out test set.
- Checkpoint labels must exactly match the test CSV. Truncation is forbidden.
- Attention and latent representations use the fold whose blended validation PCC
  is closest to the five-fold median. Test performance is not used to select it.
- Atom attention is descriptive model allocation, not causal evidence.
- t-SNE uses every held-out test pair in the formal run and supports qualitative
  local-pattern visualization only.

Use `slurm/submit_v7_downstream.sh` to submit smoke, formal, and validation jobs.
