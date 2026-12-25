"""Experiment parameters of He and Rachev (2026), arXiv:2612.40368v1."""

# --- Data (Section 5.1) -------------------------------------------------------
# Zenodo record of the authors' replication package holding the audited curves.
DATA_URL = "https://zenodo.org/records/25585940/files/replication_package.zip?download=1"
# MD5 checksum of the archive, as published by Zenodo.
DATA_MD5 = "f331801188b84e198f94a460fe06990e"
# Directory of the audited daily yield changes inside the archive.
DATA_MEMBER_DIR = "replication_package/dataset/curves/audited"
# Monthly scores and hedge positions published with the authors' package, used to
# separate network-training differences from the rest of the pipeline.
REFERENCE_SCORES_MEMBER = "replication_package/dataset/results/manuscript/decision/scores.csv.gz"
# Download cache outside the repository (path).
DATA_CACHE_DIR = "/tmp/ycurve_cache"
# Markets, in the order used for random-stream seeding (Section 5.1).
MARKETS = ("US", "DE", "JP")
# Market display names (Section 5.1).
MARKET_NAMES = {"US": "US", "DE": "Germany", "JP": "Japan"}
# Zero-coupon maturities in years, 12 to 120 months (Section 5.1).
MATURITIES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
# First date of the shock window (Section 5.1).
INPUT_START = "1990-01-01"
# Last date of the shock window (Section 5.1).
INPUT_END = "2023-03-31"
# First interval opening eligible for evaluation (Section 5.1).
EVAL_START = "1994-01-01"

# --- Hedging problem (Section 3.1) --------------------------------------------
# Target portfolios of seven-year duration: maturity (years) -> market-value weight.
TARGETS = {
    "Bullet": {7: 1.0},
    "Barbell": {4: 0.5, 10: 0.5},
    "Ladder": {4: 1 / 7, 5: 1 / 7, 6: 1 / 7, 7: 1 / 7, 8: 1 / 7, 9: 1 / 7, 10: 1 / 7},
}
# Hedge instrument maturities in years (Section 3.1).
HEDGE_MATURITIES = (2, 5, 10)
# Box limit on each normalized hedge position, fraction of target value (Section 3.1).
POSITION_LIMIT = 2.0
# Ridge multiplier of the mean diagonal of the training covariance (Section 3.1).
RIDGE_MULTIPLIER = 1e-4
# Basis points per unit of decimal yield or value (Section 3.1).
BP = 1e4
# Expected-shortfall tail probability, one minus 97.5% (Section 3.1).
ES_TAIL = 0.025

# --- Representations (Section 3.2) --------------------------------------------
# Training window in daily changes (Section 5.1).
TRAIN_WINDOW = 756
# Rank of PCA and dimension of the autoencoder bottleneck (Section 3.2).
RANK = 3
# Units of the tanh layers of the 10-12-3-12-10 network (Section 3.2).
HIDDEN_UNITS = 12
# Exposure-weight strength lambda of W (equation 2).
EXPOSURE_LAMBDA = 3.0
# Maximum L-BFGS-B iterations (Section 3.2).
MAX_ITER = 2400
# L-BFGS-B relative function-reduction tolerance (Section 3.2).
FTOL = 1e-6
# L-BFGS-B projected-gradient tolerance (Section 3.2).
GTOL = 1e-5
# Glorot-uniform initialization seed; not specified in the paper, from the authors' code.
NETWORK_SEED = 20261123

# --- Historical inference (Section 5.2) ---------------------------------------
# Circular block-bootstrap draws for individual estimators (Section 5.2).
BOOTSTRAP_DRAWS = 49_999
# Block length in daily observations (Section 5.2).
BOOTSTRAP_BLOCK = 20
# Bootstrap seed; not specified in the paper, from the authors' code.
BOOTSTRAP_SEED = 412023
# Familywise level of the Holm adjustment (Section 5.2).
HOLM_ALPHA = 0.05

# --- Decision diagnostics (Section 6.3) ---------------------------------------
# Distance to a limit below which a position is binding; not specified, from the authors' code.
BOUND_TOL = 1e-8
# Draws of the monthly block interval of the conditional split; not specified, from the authors' code.
CONDITIONAL_DRAWS = 9_999
# Block length in months of that interval; not specified, from the authors' code.
CONDITIONAL_BLOCK = 12

# --- Model selection (Sections 5.2 and 6.4) -----------------------------------
# Completed validation months (Section 5.2).
VALIDATION_MONTHS = 12
# Alternative validation lengths in months (Section 6.4).
VALIDATION_SENSITIVITY = (6, 12, 24)
# First month of the matched comparison of validation lengths (Section 6.4).
VALIDATION_MATCHED_START = "1996-01"
# Circular bootstrap paths for selection inference (Section 5.2).
SELECTION_DRAWS = 9_999
# Block length in calendar months (Section 5.2).
SELECTION_BLOCK = 12
# Selection bootstrap seed; not specified in the paper, from the authors' code.
SELECTION_SEED = 48159
# Transaction cost in bp of value per unit of turnover (Section 6.4).
TRANSACTION_COST_BP = 5.0
# Daily intervals per year for annualized turnover (Section 3.1).
PERIODS_PER_YEAR = 252

# --- Sensitivity of the network fits to the arithmetic path -------------------
# Market re-estimated after perturbing its inputs; not specified in the paper.
PERTURBATION_MARKET = "JP"
# Relative size of the Gaussian input perturbation; not specified in the paper.
PERTURBATION_SCALE = 1e-15
# Seed of the perturbation; not specified in the paper.
PERTURBATION_SEED = 1

# --- Controlled simulations (Section 7.1) -------------------------------------
# Common-draw paths per scenario (Section 7.1).
SIM_PATHS = 200
# NumPy SeedSequence entropy (Section 7.1).
SIM_SEED = 512024
# Factor standard deviations kappa in yield bp (Section 7.1).
SIM_KAPPA = (14.0, 7.0, 3.5)
# Scales of the nonlinear directions q4, q5, q6 in yield bp (Section 7.1).
SIM_NONLINEAR_SCALES = (4.0, 3.0, 2.0)
# Node-noise standard deviation in yield bp (Section 7.1).
SIM_NOISE = 0.25
# Nonlinearity strengths gamma (Section 7.1).
SIM_GAMMAS = (0.0, 0.5, 1.0, 1.5)
# Training shocks per path (Section 7.1).
SIM_TRAIN = 756
# Static test shocks per path (Section 7.1).
SIM_TEST = 1500
# Rolling test block length and refit interval in observations (Section 7.1).
SIM_BLOCK = 63
# Number of rotating test blocks (Section 7.1).
SIM_ROTATING_BLOCKS = 6
# Degrees of freedom of the shared Student-t scaling (Section 7.1).
SIM_T_DF = 5
# Tighter position limit of the sensitivity check (Section 7.1).
SIM_TIGHT_LIMIT = 0.5
# Nonlinearity strengths with population diagnostics (Section 7.1).
SIM_DIAGNOSTIC_GAMMAS = (0.0, 1.0)

# --- Instrument dimension reduction (Section 7.2) -----------------------------
# Paired Monte Carlo samples per configuration (Section 7.2).
INSTR_REPS = 4000
# Retained sample principal directions (Section 7.2).
INSTR_K = 3
# Leading principal variances (Section 7.2).
INSTR_LEADING_VAR = 1.0
# Remaining principal variances (Section 7.2).
INSTR_WEAK_VAR = 0.01
# Omitted hedgeable variance B_3 (Section 7.2).
INSTR_B3 = 0.01
# Idiosyncratic target-error variance sigma^2 (Section 7.2).
INSTR_SIGMA2 = 1.0
# Norm of the loading on the three leading coordinates; not specified, from the authors' code.
INSTR_LEADING_BETA_NORM = 0.5
# Base ridge, P = 1e-4 I (Section 7.2).
INSTR_RIDGE = 1e-4
# Larger ridge of Table 9, 0.01 I (Section 7.2).
INSTR_LARGE_RIDGE = 0.01
# Extended-grid ridge, 0.1 I (Section 7.2).
INSTR_EXTREME_RIDGE = 0.1
# Base box limit (Section 7.2).
INSTR_LIMIT = 2.0
# Tighter box limit (Section 7.2).
INSTR_TIGHT_LIMIT = 0.5
# Instrument counts of Table 9 (Section 7.2).
INSTR_TABLE_M = (4, 8)
# Training lengths of Table 9 (Section 7.2).
INSTR_TABLE_N = (64, 252, 756)
# Extended instrument counts, 4 to 32 (Section 7.2).
INSTR_GRID_M = (4, 8, 16, 32)
# Extended training lengths, 64 to 756 (Section 7.2); intermediate values from the authors' code.
INSTR_GRID_N = (64, 126, 252, 504, 756)
# AR(1) coefficient of the serial-dependence variant (Section 7.2).
INSTR_AR = 0.6
# Halfway rotation of the loadings in degrees (Section 7.2).
INSTR_ROTATION_DEG = 30.0
# Seed entropy; not specified in the paper, from the authors' code.
INSTR_SEED = 21837

# --- Numerical theory checks (Sections 3.3 and 4) -----------------------------
# Synthetic covariance pairs (Section 3.3).
THEORY_PAIRS = 750
# Seed of the synthetic pairs (not specified in the paper).
THEORY_SEED = 2612
# Tolerance for identities and inequalities (numerical, not specified in the paper).
THEORY_TOL = 1e-8
# Maturity dimension of a synthetic pair; not specified, from the authors' code.
THEORY_DIMENSION = 6
# Instrument count of a synthetic pair; not specified, from the authors' code.
THEORY_INSTRUMENTS = 3
# Symmetric limit of the box set; not specified, from the authors' code.
THEORY_BOX_LIMIT = 0.5
# Multiple of I added to the random penalty matrix; not specified, from the authors' code.
THEORY_PENALTY_FLOOR = 0.1
# Covariance scale c of the Remark 2 check; not specified, from the authors' code.
THEORY_SCALE = 1.3
# Constraint violation accepted by the active-set solver (numerical).
THEORY_FEASIBILITY_TOL = 1e-9
# Error-covariance scale of the small-perturbation pairs of Remark 1 (numerical).
THEORY_SMALL_ERROR = 1e-3
# Curve dimension of the kernel check (Corollary 2).
THEORY_KERNEL_D = 10
# Instrument count of the kernel check (Corollary 2).
THEORY_KERNEL_M = 3

# --- Execution ----------------------------------------------------------------
# Worker processes (machine setting, not from the paper).
WORKERS = 4
