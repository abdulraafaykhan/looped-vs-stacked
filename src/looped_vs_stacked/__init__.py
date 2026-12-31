"""Looped vs stacked transformers: models, tasks and evaluation code for the comparison.

The package builds stacked and looped transformer models from shared parts and counts
their parameters and FLOPs, so that both model types can be trained and compared on the
same tasks. Its modules are used by the tests in tests/, by scripts/bench_speed.py in M1,
and by the training and evaluation code added in M2 and later milestones.

The study design is described in docs/METHODS.md.
"""
