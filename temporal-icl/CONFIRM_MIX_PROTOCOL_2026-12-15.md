# Frozen confirmation: query mixture in temporal ICL

Protocol ID: EXP-MIX-CONFIRM-01. Frozen before launching new training runs on 15 December 2026 (Asia/Saigon).

## Question and decision

Does replacing half of linked training queries with independent queries improve independent-query generalization relative to linked-only training, while preserving linked-query performance?

- Primary comparison: `p=0` versus `p=0.5`, where `p` is the probability of an independent query during training. Both use AR(1) demonstrations with `rho=0.9` and base query coupling `a=0.9`.
- Primary endpoint: clean independent-query MSE at 200,000 training updates, evaluated at `rho=0.9, a=0` on fresh tasks. Analyze the paired difference `MSE(p=0) - MSE(p=0.5)` by training seed. Success requires its mean and the lower endpoint of its two-sided 95% Student t confidence interval to be above zero.
- Secondary endpoint: clean linked-query MSE at 200,000 updates, evaluated at `rho=0.9, a=0.9`. Report paired difference and 95% confidence interval. Linked-query noninferiority is descriptive, with a prespecified tolerance of 0.02 MSE for `MSE(p=0.5) - MSE(p=0)`.
- Intermediate checkpoints at 50k, 100k and 150k are for trajectory analysis; they do not change the primary endpoint.

## Fixed design

- Training seeds: `3 4 5 6 7 8` (six paired seed blocks). Previous exploratory seeds `0 1 2` are excluded from the confirmatory estimate.
- Fresh evaluation seeds: `3000003 3000004`, each with 1,024 tasks. Average the two cohort means within each training seed before inference. The training seed is the replication unit.
- Development evaluation seed during training: `3000001`; it is excluded from confirmation.
- Model and optimization: `dim=20`, `context=40`, `width=64`, `layers=3`, `heads=2`, `batch=64`, `noise=0.3`, `lr=0.0001`, AdamW, FP32, final-query objective, fresh Gaussian task each update. Train both arms from scratch for 200,000 updates. All other `run.py` defaults are held fixed.
- Primary and secondary evaluation uses the same held-out tasks and seeds in both arms. Bayes full-context and last-point references are recorded by `evaluate_selected.py`.
- Fixed sources: `run.py` SHA256 `5ba69d8bed951fa90a6ea11bc7eaae3ce7d3d4ccf9123ecad250f04a60e4cccd`; `protocol.py` SHA256 `b9a75df0f543c5f74104f9d28dc38e0d41e5997c3fd185aa2533b9dc190cc5d3`.

## Evidence and limits

Training artifacts, checkpoints, and W&B offline logs: `/user-data/temporal-icl/runs/confirm200k/train`. Held-out per-task metrics: `/user-data/temporal-icl/runs/confirm200k/heldout`. Launcher log: `/user-data/temporal-icl/runs/confirm200k/launch.log`. Report all six paired effects and any failed or interrupted run. Do not substitute another training seed or select a different checkpoint after looking at outcomes.
