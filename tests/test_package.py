"""Checks that the package imports and PyTorch is installed."""

import torch

import looped_vs_stacked


def test_package_imports() -> None:
    assert looped_vs_stacked.__doc__


def test_torch_runs() -> None:
    assert torch.ones(2).sum().item() == 2.0
