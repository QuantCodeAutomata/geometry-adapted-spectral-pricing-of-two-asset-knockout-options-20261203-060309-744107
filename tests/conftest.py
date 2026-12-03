"""Shared pytest fixtures.

This repository prices options on a model with parameters specified directly
by the paper (spot, rate, volatilities, correlation, barrier shape, maturity);
no market data or synthetic datasets are needed for any experiment, so no
``market_data`` marker or data fixtures are required here.
"""
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _fixed_seed():
    np.random.seed(0)
