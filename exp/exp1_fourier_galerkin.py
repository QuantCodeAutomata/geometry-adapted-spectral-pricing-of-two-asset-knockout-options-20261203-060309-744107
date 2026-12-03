"""Experiment 1: Spectral pricing on rectangles with Fourier-Galerkin modes
(paper Sec. 3.1, Table 2.1). Prices the double no-touch, the worst-of
down-and-out call and the spread call, reports price, Greeks, the Galerkin
price-level PDE residual (Sec. 5.3), and the table used for comparison
against the paper's reference prices (Sec. 6).

Run: python -m exp.exp1_fourier_galerkin
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src import config
from src.fourier_galerkin import FourierGalerkinPricer
from src.payoffs import get_contract
from src.transform import Market

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

_CONTRACTS = {
    "double_no_touch": dict(
        sigma1=config.DNT_SIGMA1, sigma2=config.DNT_SIGMA2, rho=config.DNT_RHO,
        n_per_side=config.DNT_MODES_PER_SIDE_PAPER, reference=config.DNT_REFERENCE_PRICE,
    ),
    "worst_of_call": dict(
        sigma1=config.WOF_SIGMA1, sigma2=config.WOF_SIGMA2, rho=config.WOF_RHO,
        n_per_side=config.WOF_MODES_PER_SIDE_PAPER, reference=config.WOF_REFERENCE_PRICE,
    ),
    "spread_call": dict(
        sigma1=config.SPR_SIGMA1, sigma2=config.SPR_SIGMA2, rho=config.SPR_RHO,
        n_per_side=config.SPR_MODES_PER_SIDE_RUN, reference=config.SPR_REFERENCE_PRICE,
    ),
}


def price_contract(name: str) -> dict:
    spec = _CONTRACTS[name]
    market = Market(sigma1=spec["sigma1"], sigma2=spec["sigma2"], rho=spec["rho"], r=config.RATE)
    contract = get_contract(name)
    S0 = np.array([config.S1_0, config.S2_0])

    t0 = time.perf_counter()
    pricer = FourierGalerkinPricer(market, contract, n_per_side=spec["n_per_side"])
    pricer.fit_contract()
    build_time = time.perf_counter() - t0

    result = pricer.price_and_greeks(config.S1_0, config.S2_0, config.MATURITY, S0)
    result["name"] = name
    result["n_per_side"] = spec["n_per_side"]
    result["n_modes"] = spec["n_per_side"] ** 2
    result["reference_price"] = spec["reference"]
    result["rel_diff_vs_reference_pct"] = 100.0 * (result["price"] - spec["reference"]) / spec["reference"]
    result["build_time_sec"] = build_time
    return result


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for name in _CONTRACTS:
        print(f"[exp1] pricing {name} ...")
        row = price_contract(name)
        print(f"  price={row['price']:.6f} ref={row['reference_price']:.6f} "
              f"rel_diff={row['rel_diff_vs_reference_pct']:+.4f}% "
              f"delta1={row['delta1']:.4f} delta2={row['delta2']:.4f} "
              f"theta={row['theta']:.4f} build_time={row['build_time_sec']:.1f}s")
        rows.append(row)

    out_path = RESULTS_DIR / "exp1_fourier_galerkin.json"
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"[exp1] wrote {out_path}")


if __name__ == "__main__":
    main()
