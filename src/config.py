"""Parameters for all experiments, taken from the paper's Table 2.1 (contract
definitions), Section 5 (benchmark grids) and Section 6.5 (sealed holdouts).

No market data is used anywhere in this repository: the paper prices options
on a model with parameters it specifies directly (spot, rate, volatilities,
correlation, barrier shape, maturity); it does not calibrate the model to an
observed price history. All "data requirements" below are therefore pricing
inputs, not a dataset to be downloaded.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Common contract parameters (paper Section 2.1): spot, rate and maturity are
# shared by all six production contracts (Table 2.1, p. 4).
# ---------------------------------------------------------------------------
S1_0 = 100.0  # reference price of asset 1 (paper Table 2.1), USD
S2_0 = 100.0  # reference price of asset 2 (paper Table 2.1), USD
RATE = 0.05  # risk-free rate r (paper Table 2.1), annualized
MATURITY = 1.0  # time to maturity T (paper Table 2.1), years

# ---------------------------------------------------------------------------
# Contract 1: double no-touch (Fourier/rectangle), Table 2.1
# ---------------------------------------------------------------------------
DNT_SIGMA1 = 0.20
DNT_SIGMA2 = 0.25
DNT_RHO = 0.40
DNT_S1_LO, DNT_S1_HI = 80.0, 125.0  # survival region for S1, USD
DNT_S2_LO, DNT_S2_HI = 75.0, 130.0  # survival region for S2, USD
DNT_MODES_PER_SIDE_PAPER = 20  # N per side, 400 total modes (paper Sec. 3.1 / Table 2.1)
DNT_REFERENCE_PRICE = 0.218904  # spectral reference price (paper Sec. 6, p. 13)

# ---------------------------------------------------------------------------
# Contract 2: worst-of down-and-out call (Fourier/rectangle), Table 2.1
# ---------------------------------------------------------------------------
WOF_SIGMA1 = 0.25
WOF_SIGMA2 = 0.30
WOF_RHO = 0.50
WOF_STRIKE = 90.0  # payoff (100*m - 90)^+
WOF_BARRIER_M = 0.6  # survival region m = min(S1/S1_0, S2/S2_0) >= 0.6
WOF_TRUNCATION_X = 1.5  # truncation of log-return domain above the barrier (paper p. 4)
WOF_MODES_PER_SIDE_PAPER = 32  # N per side, 1024 total modes
WOF_REFERENCE_PRICE = 10.44635

# ---------------------------------------------------------------------------
# Contract 3: spread call (Fourier/rectangle, unbarriered), Table 2.1
# ---------------------------------------------------------------------------
SPR_SIGMA1 = 0.25
SPR_SIGMA2 = 0.35
SPR_RHO = 0.60
SPR_STRIKE = 10.0  # payoff (S1 - S2 - 10)^+
SPR_TRUNCATION_X = 1.5  # domain truncated at |x_i| <= 1.5 (paper p. 4)
SPR_MODES_PER_SIDE_PAPER = 50  # N per side, 2500 total modes
SPR_MODES_PER_SIDE_RUN = 50  # executed value; full 2500x2500 Galerkin eigh fits the time budget
SPR_REFERENCE_PRICE = 6.79016

# ---------------------------------------------------------------------------
# Contract 4: Mahalanobis basket call (Bessel/disc), Table 2.1
# ---------------------------------------------------------------------------
MAH_SIGMA1 = 0.20
MAH_SIGMA2 = 0.30
MAH_RHO = 0.50
MAH_STRIKE = 180.0  # payoff (S1 + S2 - 180)^+
MAH_BARRIER_R = 1.5  # Mahalanobis radius: x^T Sigma^-1 x <= R^2
MAH_EPSILON = 1e-6  # mode-selection tolerance epsilon (paper Sec. 3.2)
MAH_TAU_MIN_FRACTION = 0.25  # tau_min = T / 4 (paper Sec. 3.2)
MAH_QUAD_NR = 40  # Gauss-Legendre nodes in r (paper Sec. 3.4)
MAH_QUAD_NTHETA = 96  # uniform nodes in theta (paper Sec. 3.4)
MAH_REFERENCE_PRICE = 10.72988

# ---------------------------------------------------------------------------
# Contract 5 & 6: Euclidean basket calls (Mathieu/ellipse), Table 2.1
# ---------------------------------------------------------------------------
EUC_SIGMA1 = 0.20
EUC_SIGMA2 = 0.30
EUC_RHO = 0.50
EUC_STRIKE = 180.0  # payoff (S1 + S2 - 180)^+
EUC_BARRIER_R = 0.5  # Euclidean barrier x1^2 + x2^2 <= R^2, wide basket
TIGHT_BARRIER_R = 0.3  # tight basket
EUC_QUAD_NMU = 50  # Gauss-Legendre nodes in mu (paper Sec. 3.4)
EUC_QUAD_NNU = 96  # uniform nodes in nu
EUC_REFERENCE_PRICE = 18.98997
TIGHT_REFERENCE_PRICE = 4.43674
MATHIEU_Q_FLOOR = 0.1  # floor of the root scan in q (paper Sec. 3.3)
MATHIEU_SCAN_POINTS_PER_Q = 15  # uniform scan points per unit of q (paper Sec. 3.3)
MATHIEU_ROOT_TOL = 1e-10  # Brent refinement tolerance in q (paper Sec. 3.3)
MATHIEU_TRUNC_MIN = 32  # truncation order floor, max(2n+16, 32) (paper Sec. 3.3)
MATHIEU_TRUNC_TOL = 1e-15  # relative truncation tolerance on last Fourier coefficient

# ---------------------------------------------------------------------------
# Finite-difference benchmark grids (exp_4), paper Section 5.1
# ---------------------------------------------------------------------------
FD_CURVED_M_PAPER = [40, 80, 160, 320]  # grid half-widths per axis
FD_CURVED_STEPS_PAPER = [125, 250, 500, 1000]
FD_RECT_N_PAPER = [160, 320, 640]
FD_RECT_STEPS_PAPER = [250, 500, 1000]
# Executed (reduced) grids: the finest paper grids (m=320/N=640 with 1000 steps)
# solve a sparse linear system at every one of up to 1000 time steps on a grid
# with O(m^2) unknowns; kept for curved barriers (cheap, O(m^2)<=10^5 unknowns)
# but capped for rectangles to fit the time available for all seven experiments.
FD_CURVED_M_RUN = [40, 80, 160, 320]
FD_CURVED_STEPS_RUN = [125, 250, 500, 1000]
FD_RECT_N_RUN = [80, 160, 320]
FD_RECT_STEPS_RUN = [125, 250, 500]
FD_RANNACHER_STEPS = 4  # implicit-Euler half-steps replacing the first CN steps (paper Sec. 5.1)

# ---------------------------------------------------------------------------
# Monte Carlo benchmark (exp_5), paper Section 5.2
# ---------------------------------------------------------------------------
MC_STEPS = 500  # time steps per path (paper Sec. 5.2)
MC_PATHS_PER_RUN_PAPER = 2_000_000  # 10^6 antithetic pairs
MC_RUNS_PAPER = 20  # independent runs averaged for the reference price
MC_PATHS_PER_RUN_RUN = 400_000  # reduced path count fitting the time budget for 6 contracts
MC_RUNS_RUN = 6  # reduced run count; paper uses 20 independent runs
MC_DELTA_BUMP_FRACTION = 0.01  # bump of 1% of spot for delta estimation (paper Sec. 5.2)
MC_SEED = 20260716  # fixed seed for reproducibility

# ---------------------------------------------------------------------------
# PDE residual test (exp_6), paper Section 5.3
# ---------------------------------------------------------------------------
RESIDUAL_EPSILON_COARSE = 4e-3  # finite-difference step for the per-mode residual
RESIDUAL_EPSILON_FINE = 1e-3  # quartered step
RESIDUAL_EPSILON_COMMON = 2e-3  # common step used to compare bases
RESIDUAL_N_POINTS = 16  # interior points drawn for the per-mode test (paper Sec. 5.3)
RESIDUAL_GRID_SIDE = 6  # 6x6 tensor grid per natural coordinate pair
RESIDUAL_INSET_FRACTION = 0.22  # central 56% of the radial/rectangular range used
RESIDUAL_SEED = 2026  # fixed seed for the random point selection
DNT_RHO_SWEEP = [0.50, 0.25, 0.0]  # correlation sweep on the double no-touch market

# ---------------------------------------------------------------------------
# Sealed holdout configurations (exp_7), paper Section 6.5 / p. 35
# ---------------------------------------------------------------------------
HOLDOUT_A = dict(sigma1=0.25, sigma2=0.18, rho=0.35, r=0.03, T=0.75,
                  K=165.0, w1=0.7, w2=1.3, R=0.55)
HOLDOUT_B = dict(sigma1=0.1639, sigma2=0.3141, rho=-0.0625, r=0.0448, T=0.948,
                  K=203.1, w1=1.3026, w2=0.6974, R=0.6229)
HOLDOUT_C = dict(sigma1=0.1502, sigma2=0.2066, rho=0.0435, r=0.047, T=0.6266,
                  K=170.28, w1=1.3481, w2=0.6519, R=0.4986)
HOLDOUT_MODES_PAPER = 85  # five radial roots per angular order (paper p. 35)
HOLDOUT_QUAD_NMU_PAPER = 50
HOLDOUT_QUAD_NNU_PAPER = 96
HOLDOUT_MODES_REFINED = 102  # adds a sixth radial root per angular order
HOLDOUT_QUAD_NMU_REFINED = 60
HOLDOUT_MC_PATHS_PAPER = 2_000_000
HOLDOUT_MC_PATHS_RUN = 300_000  # reduced path count fitting the time budget
HOLDOUT_GRID_GATE_FD = [160, 320]  # x-space FD grids used by gate (c), paper Sec. 6.5

# Greeks: central-difference steps (paper Sec. 4.2)
GAMMA_STEP = 1e-4  # step h in log-price for gamma from the analytic gradient
VEGA_BUMP = 0.01  # volatility bump for vegas
RHO_BUMP = 1e-4  # rate bump for rho

RNG_SEED = 2026  # default seed for reproducible randomized checks
