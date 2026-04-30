"""
=============================================================================
Bridge Traffic Load Simulation & Extreme Value Analysis
=============================================================================
Replicates the core methodology of:
  Mendoza-Lugo et al., "Estimating bridge criticality due to extreme
  traffic loads in highway networks", Engineering Structures 300 (2024) 117172

Methodology:
  Step 1 : Empirical Monte Carlo traffic simulation (200 synthetic days)
  Step 2 : Continuous-beam influence lines via matrix stiffness method
            -> Figure 6: Bending moment envelope for one day
  Step 3 : Block-maxima Extreme Value Analysis with truncated likelihood
            -> Figure 7: Exceedance probability plot + 50- & 1000-yr ELEs

Dependencies : numpy, pandas, scipy, matplotlib  (stdlib only)
=============================================================================
"""

# ── Standard imports ─────────────────────────────────────────────────────────
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless backend – swap to "TkAgg" for GUI
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import minimize
from scipy.stats import gumbel_r, weibull_min

warnings.filterwarnings("ignore")

# =============================================================================
# 0.  USER CONFIGURATION  –  edit these paths/constants as needed
# =============================================================================

# ── Path to your WIM database ─────────────────────────────────────────────────
# Replace with the actual query that loads tbl_2021_03 from your database.
# For standalone testing the script generates a synthetic stand-in dataset.
DB_PATH = 'tbl_2021_08.csv'        # e.g. "data/tbl_2021_03.parquet"  or  None for demo

# ── Bridge geometry (El Rosario I) ───────────────────────────────────────────
N_SPANS       = 9                # number of spans
BRIDGE_LENGTH = 264.4            # metres
SPAN_LENGTH   = BRIDGE_LENGTH / N_SPANS   # ≈ 29.38 m (equal spans assumed)
GRID_SIZE     = 0.2             # spatial resolution [m]

# ── Simulation settings ───────────────────────────────────────────────────────
N_DAYS           = 10         # simulated working days
VEHICLES_PER_DAY = 444           # AADTT for El Rosario I site
HIGHWAY_SPEED_KMH = 80.0         # assumed free-flow speed [km/h]
WORKING_DAYS_YR  = 254           # Mexican standard (excludes weekends/holidays)
RANDOM_SEED      = 42

# ── Figure output paths ───────────────────────────────────────────────────────
FIG6_PATH = "fig6_test.png"
FIG7_PATH = "fig7_test.png"

# =============================================================================
# 1.  DATA LOADING / DEMO DATASET
# =============================================================================

def load_wim_data(path: str | None) -> pd.DataFrame:
    """
    Load the WIM dataset.  If *path* is None (demo mode) a synthetic
    DataFrame is generated that mimics the tbl_2021_03 schema.
    """
    AXLE_COLS  = [f"AxleLoad_{i}"     for i in range(1, 11)]
    MAXLE_COLS = [f"MultipleAxleLoad_{i}" for i in range(1, 11)]

    if path is not None:
        # ── Production path ───────────────────────────────────────────────
        ext = path.rsplit(".", 1)[-1].lower()
        if ext == "parquet":
            df = pd.read_parquet(path)
        elif ext in ("csv", "txt"):
            df = pd.read_csv(path)
        else:
            raise ValueError(f"Unsupported file extension: .{ext}")
        df["MeasureDate"] = pd.to_datetime(df["MeasureDate"])
        return df

    # ── Demo / synthetic path ─────────────────────────────────────────────
    print("[INFO] DB_PATH is None – generating synthetic WIM demo dataset.")
    rng  = np.random.default_rng(RANDOM_SEED)
    n    = 5000   # synthetic observations

    # Vehicle type distribution mirrors El Rosario I site:
    #   45 % C2 (2-axle), 9.7 % C3 (3-axle), 43 % T3S2 (5-axle),
    #   1.4 % T3S3 (6-axle), 0.9 % T3S2R4 (9-axle)
    vtypes = rng.choice(
        ["C2","C3","T3S2","T3S3","T3S2R4"],
        size=n,
        p=[0.45, 0.097, 0.43, 0.014, 0.009]
    )
    axle_count = {"C2":2,"C3":3,"T3S2":5,"T3S3":6,"T3S2R4":9}

    # Random GVW drawn from empirical-like lognormal per vehicle type
    gvw_params = {
        "C2":   (130, 40),   # (mean kN, std kN)
        "C3":   (220, 60),
        "T3S2": (350, 90),
        "T3S3": (450, 110),
        "T3S2R4": (550, 120),
    }

    rows = []
    # Evenly spread over a fictitious 30-day period with jitter
    base_time = pd.Timestamp("2021-03-01")
    for idx in range(n):
        vtype = vtypes[idx]
        na    = axle_count[vtype]
        mu, sig = gvw_params[vtype]
        gvw = max(20, rng.normal(mu, sig))

        # Distribute GVW across axles with Dirichlet noise
        shares = rng.dirichlet(np.ones(na) * 3)
        axle_loads = shares * gvw

        # Inter-axle distances (mean axle dist ~ 2-5 m)
        mean_axle_d = rng.uniform(1.2, 5.0)
        length = na * mean_axle_d + rng.uniform(1, 4)

        # Timestamp: uniform random within 30 days
        offset_sec = rng.integers(0, 30*24*3600)
        ts = base_time + pd.Timedelta(seconds=int(offset_sec))

        row = {
            "DeviceDescription": "DEMO_WIM",
            "MeasureDate":       ts,
            "Outcomes":          "HV",
            "Weight":            gvw,
            "Length":            length,
            "AxleNumber":        na,
            "VehicleMeanWidth":  2.5,
            "MinAxleDistance":   mean_axle_d * 0.8,
            "MeanAxleDistance":  mean_axle_d,
        }
        for i in range(1, 11):
            row[f"AxleLoad_{i}"]       = axle_loads[i-1] if i <= na else np.nan
            row[f"MultipleAxleLoad_{i}"] = axle_loads[i-1] if i <= na else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    df["MeasureDate"] = pd.to_datetime(df["MeasureDate"])
    df = df.sort_values("MeasureDate").reset_index(drop=True)
    return df


# =============================================================================
# 2.  STEP 1 – EMPIRICAL MONTE CARLO TRAFFIC SIMULATION
# =============================================================================

def extract_inter_vehicle_gaps(df: pd.DataFrame) -> np.ndarray:
    """
    Compute observed inter-vehicle time gaps [seconds] from the WIM timestamps.
    Returns a 1-D numpy array of positive gap values.
    """
    df_sorted = df.sort_values("MeasureDate")
    gaps_sec  = df_sorted["MeasureDate"].diff().dt.total_seconds().dropna()
    gaps_sec  = gaps_sec[gaps_sec > 0].values
    return gaps_sec


def time_gap_to_distance(gap_sec: float, speed_kmh: float) -> float:
    """Convert a time gap [s] to a spatial headway [m] at a given speed."""
    return gap_sec * (speed_kmh / 3.6)


def build_vehicle_load_vector(row: pd.Series, grid_x: np.ndarray) -> np.ndarray:
    """
    Given a single WIM observation *row*, construct a sparse load vector [kN]
    aligned to the bridge spatial grid *grid_x*.

    Axles are positioned starting from 0 (front of vehicle) using MeanAxleDistance.
    Returns a dict: {grid_index: load_kN} for non-zero loads.
    """
    na           = int(row["AxleNumber"]) if not np.isnan(row["AxleNumber"]) else 1
    axle_spacing = row["MeanAxleDistance"] if (
        not np.isnan(row["MeanAxleDistance"]) and row["MeanAxleDistance"] > 0
    ) else 1.5   # fallback 1.5 m

    loads = {}
    for i in range(1, na + 1):
        col  = f"AxleLoad_{i}"
        if col not in row.index or np.isnan(row[col]):
            continue
        axle_pos_local = (i - 1) * axle_spacing   # distance from front axle
        # Grid index (will be offset when stepping over bridge)
        loads[axle_pos_local] = row[col]
    return loads


def simulate_one_lane(
    df: pd.DataFrame,
    grid_x: np.ndarray,
    gap_samples: np.ndarray,
    rng: np.random.Generator,
    speed_kmh: float = HIGHWAY_SPEED_KMH,
    vehicles_per_day: int = VEHICLES_PER_DAY,
) -> list[dict]:
    """
    Sample one independent lane's worth of vehicles for one day.
    Identical logic to the old simulate_one_day — kept separate so
    two calls produce two statistically independent convoys.
    """
    idx      = rng.integers(0, len(df), size=vehicles_per_day)
    sampled  = df.iloc[idx].reset_index(drop=True)

    gap_secs  = rng.choice(gap_samples, size=vehicles_per_day, replace=True)
    headways  = np.array([time_gap_to_distance(g, speed_kmh) for g in gap_secs])

    convoy = []
    current_pos = 0.0
    for k in range(vehicles_per_day):
        row       = sampled.iloc[k]
        loads_map = build_vehicle_load_vector(row, grid_x)
        convoy.append({"front_pos": current_pos, "axle_loads": loads_map})
        current_pos += headways[k]

    return convoy
    """
    Sample *vehicles_per_day* vehicles (with replacement) from *df*.
    Assign each vehicle a front-axle position on the road using sampled
    inter-vehicle headways.

    Returns a list of dicts:
        {"front_pos": float [m], "axle_loads": {local_offset_m: kN}}
    """
    # Sample vehicles
    idx      = rng.integers(0, len(df), size=vehicles_per_day)
    sampled  = df.iloc[idx].reset_index(drop=True)

    # Sample inter-vehicle gaps and convert to distance headways
    gap_secs  = rng.choice(gap_samples, size=vehicles_per_day, replace=True)
    headways  = np.array([time_gap_to_distance(g, speed_kmh) for g in gap_secs])

    convoy = []
    current_pos = 0.0
    for k in range(vehicles_per_day):
        row       = sampled.iloc[k]
        loads_map = build_vehicle_load_vector(row, grid_x)
        convoy.append({"front_pos": current_pos, "axle_loads": loads_map})
        current_pos += headways[k]

    return convoy


# =============================================================================
# 3.  STEP 2a – CONTINUOUS BEAM INFLUENCE LINE (MATRIX STIFFNESS METHOD)
# =============================================================================
# Architecture overview:
#   For an N-span continuous beam with (N-1) interior supports the unknowns
#   are the internal bending moments M_1 … M_{N-1} at the interior supports
#   (the Three-Moment / compatibility equation approach).
#
#   For a unit point load P=1 at position x along the beam:
#     (a) find which span s it occupies and its local coordinate a (= x - x_s)
#     (b) assemble the RHS of the L-normalised Three-Moment Equations
#     (c) solve for M_1 … M_{N-1}
#     (d) recover M(z) at every grid point from span-by-span equilibrium
#
#   The matrix A is the (N-1)×(N-1) tridiagonal system obtained by dividing
#   the classical Three-Moment Equation through by L (equal spans, const EI):
#       diagonal = 4,  off-diagonal = 1
#   The matching normalised RHS for a unit load at (span k, local pos a):
#       rhs[k-1] += -(a*(L²-a²)) / L²    (left interior node of span k)
#       rhs[k]   += -(b*(L²-b²)) / L²    (right interior node, b=L-a)
#   The 6 found in the un-normalised textbook form is NOT used here because
#   both sides of the equation are divided by L before assembly.
# =============================================================================

def build_three_moment_matrix(n_spans: int) -> np.ndarray:
    """
    Build the coefficient matrix A for the Three-Moment Equations on an
    (n_spans)-span beam with equal span lengths and pinned end supports
    (M_0 = M_{n_spans} = 0).

    The unknowns are the interior support moments M_1 … M_{n_spans-1}.
    Matrix size: (n_spans-1) × (n_spans-1).
    """
    n  = n_spans - 1   # number of unknowns
    A  = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 4.0
        if i > 0:
            A[i, i-1] = 1.0
        if i < n - 1:
            A[i, i+1] = 1.0
    return A


def compute_rhs_unit_load(
    n_spans: int, span_length: float, load_span: int, a: float
) -> np.ndarray:
    """
    Compute the RHS vector of the (L-normalised) Three-Moment Equations for
    a unit load P=1 placed in span *load_span* (0-indexed) at local distance
    *a* from its left support, b = L - a from its right support.

    ── Derivation ──────────────────────────────────────────────────────────────
    The classical Three-Moment Equation (Clapeyron, equal spans L, const EI):
        M_{i-1}·L + 4·M_i·L + M_{i+1}·L = -6EI·(θ_right - θ_left)

    For a unit load P=1 in span k at distance a from the left support:
        -6EI·Δθ at left interior node  = -6EI·a·(L²-a²)/(EI·L)
                                        = -6·a·(L²-a²)/L
        -6EI·Δθ at right interior node = -6·b·(L²-b²)/L

    The matrix A (built by build_three_moment_matrix) divides the equation
    through by L so its diagonal entries are 4 (not 4L).  The RHS must be
    divided by L² consistently, giving:
        rhs[left_node -1] += -(a·(L²-a²)) / L²
        rhs[right_node-1] += -(b·(L²-b²)) / L²

    The factor of 6 that appears in many textbooks is NOT present here
    because the A-matrix normalisation absorbs one factor of L from each side.
    """
    n   = n_spans - 1           # unknowns
    rhs = np.zeros(n)
    L   = span_length
    b   = L - a

    # Left interior node index (support at left of this span)
    left_node  = load_span      # support at x = load_span * L  → unknown index load_span-1
    right_node = load_span + 1  # support at x = (load_span+1)*L → unknown index load_span

    # ── CORRECTED RHS formulation (Correction 2) ─────────────────────────────
    # The stiffness matrix A was assembled by dividing the classical Three-
    # Moment Equation through by L (equal spans), giving diagonal entries of
    # 4.0 instead of 4L.  The RHS must therefore also be divided by L², and
    # the factor of 6 that appears in the textbook form is NOT re-applied here
    # because it is already embedded in the L-normalised system.
    #
    # Classical (un-normalised) form for a unit load in span k at distance a
    # from the left support, b = L - a from the right support:
    #   RHS contribution at left interior node  = -6EI * a*(L²-a²) / L
    #   RHS contribution at right interior node = -6EI * b*(L²-b²) / L
    # After dividing through by EI·L² (EI cancels for constant EI):
    #   rhs[left_node -1] += -(a*(L²-a²)) / L²
    #   rhs[right_node-1] += -(b*(L²-b²)) / L²
    #
    # The previous code used -6*a*(L²-a²)/L which is ~6/L ≈ 176× too large
    # for L ≈ 29 m, inflating all bending moments by that factor.

    if left_node >= 1 and left_node <= n:
        rhs[left_node - 1] += -(a * (L**2 - a**2)) / (L**2)
    if right_node >= 1 and right_node <= n:
        rhs[right_node - 1] += -(b * (L**2 - b**2)) / (L**2)

    return rhs


def recover_moment_at_section(
    z: float,
    span_moments: np.ndarray,
    span_length: float,
    n_spans: int,
    load_span: int,
    a: float,
) -> float:
    """
    Given interior support moments *span_moments* (length n_spans-1, i.e.,
    M_1 … M_{n_spans-1}; M_0 = M_{n_spans} = 0), compute the bending moment
    at position *z* (global) due to a unit load P=1 in span *load_span* at
    local coordinate *a*.

    Uses span-by-span equilibrium:
      M(z_local) = M_left*(1 - z_loc/L) + M_right*(z_loc/L)
                 + simply-supported bending moment from load
    """
    L        = span_length
    span_idx = int(z / L)                  # which span contains z?
    span_idx = min(span_idx, n_spans - 1)  # clamp
    z_local  = z - span_idx * L            # local coord within span [0,L]

    # Support moments bounding this span
    M_left  = span_moments[span_idx - 1] if span_idx >= 1               else 0.0
    M_right = span_moments[span_idx]     if span_idx <= n_spans - 2     else 0.0

    # Linear interpolation of support moments (clamping contribution)
    M_interp = M_left * (1.0 - z_local / L) + M_right * (z_local / L)

    # Simply-supported bending moment from unit load in same or different span
    if span_idx == load_span:
        b = L - a
        if z_local <= a:
            M_ss = (b / L) * z_local
        else:
            M_ss = (a / L) * (L - z_local)
    else:
        M_ss = 0.0

    return M_interp + M_ss


def build_influence_matrix(
    n_spans: int,
    span_length: float,
    grid_x: np.ndarray,
) -> np.ndarray:
    """
    Build the full unit influence matrix U_M.

    U_M[i, j] = bending moment at section j when unit load acts at position i
              = bending moment at section i when unit load acts at position j
                (by Betti's reciprocal theorem – used for verification only)

    Shape: (n_grid, n_grid)
    """
    n_grid  = len(grid_x)
    L       = span_length
    A_mat   = build_three_moment_matrix(n_spans)
    A_lu    = lu_factor(A_mat)   # factorize once (scipy.linalg)

    U_M = np.zeros((n_grid, n_grid))

    for load_idx in range(n_grid):
        x_load    = grid_x[load_idx]
        load_span = min(int(x_load / L), n_spans - 1)
        a_local   = x_load - load_span * L   # local coord of load in its span

        # Compute interior support moments
        rhs         = compute_rhs_unit_load(n_spans, L, load_span, a_local)
        span_moms   = lu_solve(A_lu, rhs)   # M_1 … M_{n-1}

        # Recover M at every section
        for sect_idx in range(n_grid):
            z = grid_x[sect_idx]
            U_M[load_idx, sect_idx] = recover_moment_at_section(
                z, span_moms, L, n_spans, load_span, a_local
            )

    return U_M


# =============================================================================
# 4.  STEP 2b – COMPUTE BENDING MOMENT ENVELOPE FOR ONE DAY
# =============================================================================

# ── Lane factor constants (from paper Section 2.3) ───────────────────────────
LANE_FACTOR_MOMENT = 1.0   # equal contribution per lane for bending moment
LANE_FACTOR_SHEAR  = 0.45  # per lane for shear force

def compute_daily_moment_envelope(
    convoy_lane1: list[dict],
    convoy_lane2: list[dict],
    grid_x: np.ndarray,
    U_M: np.ndarray,
    bridge_length: float,
    lane_factor: float = LANE_FACTOR_MOMENT,
) -> dict:
    """
    Compute signed bending moment envelope for one day with TWO independent
    lanes superposed at every sweep step, consistent with paper Section 2.3.

    The paper states: "6 independent streams of synthetic traffic are generated
    for each lane" and "an equal contribution is considered from each lane,
    represented by a factor of 1" for bending moments.

    Both lane convoys are swept simultaneously using the same shift variable.
    At each shift step the axle load vectors from both lanes are summed before
    multiplying by U_M — this correctly captures the worst-case simultaneous
    loading from both lanes.

    Parameters
    ----------
    convoy_lane1 : list of vehicle dicts for lane 1 (slow lane)
    convoy_lane2 : list of vehicle dicts for lane 2 (fast lane)
    grid_x        : bridge grid positions [m]
    U_M           : influence matrix (n_grid × n_grid)
    bridge_length : total bridge length [m]
    lane_factor   : per-lane axle load fraction (1.0 for bending moment)

    Returns
    -------
    dict with keys:
        'env_max' : sagging envelope [kN·m], shape (n_grid,)
        'env_min' : hogging envelope [kN·m], shape (n_grid,)
    """
    n_grid = len(grid_x)

    def _extract_axles(convoy):
        """Flatten a convoy into road-position and load arrays."""
        positions, loads = [], []
        for vehicle in convoy:
            front    = vehicle["front_pos"]
            axle_map = vehicle["axle_loads"]
            for local_offset, gross_kN in axle_map.items():
                positions.append(front + local_offset)
                loads.append(gross_kN * lane_factor)
        return np.array(positions, dtype=float), np.array(loads, dtype=float)

    pos1, ld1 = _extract_axles(convoy_lane1)
    pos2, ld2 = _extract_axles(convoy_lane2)

    # Handle degenerate case
    if len(pos1) == 0 and len(pos2) == 0:
        return {"env_max": np.zeros(n_grid), "env_min": np.zeros(n_grid)}

    # ── Sweep range: must cover both lanes' full extent ───────────────────────
    # Union of both convoys determines the shift bounds.
    all_pos   = np.concatenate([pos1, pos2]) if (len(pos1) and len(pos2)) \
                else (pos1 if len(pos1) else pos2)
    shift_min = all_pos.min()
    shift_max = all_pos.max() - bridge_length

    if shift_max < shift_min:
        # Entire convoy shorter than bridge — still sweep across
        shift_max = shift_min

    n_steps = int(np.ceil((shift_max - shift_min) / GRID_SIZE)) + 1
    shifts  = shift_min + np.arange(n_steps) * GRID_SIZE

    env_max = np.zeros(n_grid)
    env_min = np.zeros(n_grid)

    for shift in shifts:
        # ── Lane 1 axles on bridge ────────────────────────────────────────────
        axle_loads_on_bridge = np.zeros(n_grid)

        if len(pos1) > 0:
            bp1      = pos1 - shift
            on1      = (bp1 >= 0.0) & (bp1 <= bridge_length)
            if np.any(on1):
                gi1 = np.clip(np.round(bp1[on1] / GRID_SIZE).astype(int),
                              0, n_grid - 1)
                np.add.at(axle_loads_on_bridge, gi1, ld1[on1])

        # ── Lane 2 axles on bridge — added to same load vector ────────────────
        # This is the superposition: both lanes contribute simultaneously
        # to the same structural model at every sweep position.
        if len(pos2) > 0:
            bp2      = pos2 - shift
            on2      = (bp2 >= 0.0) & (bp2 <= bridge_length)
            if np.any(on2):
                gi2 = np.clip(np.round(bp2[on2] / GRID_SIZE).astype(int),
                              0, n_grid - 1)
                np.add.at(axle_loads_on_bridge, gi2, ld2[on2])

        if not np.any(axle_loads_on_bridge):
            continue

        # ── Bending moment via superposition ──────────────────────────────────
        M_vec = U_M.T @ axle_loads_on_bridge

        # ── Update signed envelopes ───────────────────────────────────────────
        env_max = np.maximum(env_max, M_vec)
        env_min = np.minimum(env_min, M_vec)

    return {"env_max": env_max, "env_min": env_min}
    """
    Returns a dict with keys 'env_max' and 'env_min':
      env_max[j] = maximum (sagging) moment at section j across all sweep positions
      env_min[j] = minimum (hogging) moment at section j across all sweep positions
    """
    n_grid = len(grid_x)

    axle_road_positions = []
    axle_road_loads     = []

    for vehicle in convoy:
        front    = vehicle["front_pos"]
        axle_map = vehicle["axle_loads"]
        for local_offset, gross_kN in axle_map.items():
            axle_road_positions.append(front + local_offset)
            axle_road_loads.append(gross_kN * lane_factor)

    axle_road_positions = np.array(axle_road_positions, dtype=float)
    axle_road_loads     = np.array(axle_road_loads,     dtype=float)

    if len(axle_road_positions) == 0:
        return {"env_max": np.zeros(n_grid), "env_min": np.zeros(n_grid)}

    convoy_head = axle_road_positions.min()
    convoy_tail = axle_road_positions.max()

    shift_min = convoy_head - 0.0
    shift_max = convoy_tail - bridge_length

    n_steps = int(np.ceil((shift_max - shift_min) / GRID_SIZE)) + 1
    shifts  = shift_min + np.arange(n_steps) * GRID_SIZE

    # ── Separate sagging and hogging envelopes ────────────────────────────────
    env_max = np.zeros(n_grid)   # tracks maximum (positive / sagging)
    env_min = np.zeros(n_grid)   # tracks minimum (negative / hogging)

    for shift in shifts:
        bridge_pos = axle_road_positions - shift

        on_bridge = (bridge_pos >= 0.0) & (bridge_pos <= bridge_length)
        if not np.any(on_bridge):
            continue

        bp_on = bridge_pos[on_bridge]
        ld_on = axle_road_loads[on_bridge]

        grid_indices = np.clip(
            np.round(bp_on / GRID_SIZE).astype(int), 0, n_grid - 1
        )

        axle_loads_on_bridge = np.zeros(n_grid)
        np.add.at(axle_loads_on_bridge, grid_indices, ld_on)

        M_vec = U_M.T @ axle_loads_on_bridge   # shape (n_grid,)

        # Update envelopes separately — no abs() here
        env_max = np.maximum(env_max, M_vec)
        env_min = np.minimum(env_min, M_vec)

    return {"env_max": env_max, "env_min": env_min}


# =============================================================================
# 5.  STEP 3 – EXTREME VALUE ANALYSIS WITH TRUNCATED LIKELIHOOD
# =============================================================================

# ── Truncation helpers ───────────────────────────────────────────────────────

def get_truncation_value(daily_maxima: np.ndarray, n: int) -> float:
    """
    Section 2.4: x0 = x_{ceil(2*sqrt(n))}.
    Sort the data and return the value at index ceil(2√n).
    """
    sorted_data = np.sort(daily_maxima)
    k           = int(np.ceil(2 * np.sqrt(n)))
    k           = min(k, len(sorted_data) - 1)   # safety clamp
    return float(sorted_data[k])


# ── Gumbel (2-parameter) ─────────────────────────────────────────────────────

def gumbel_cdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-np.exp(-(x - mu) / sigma))

def gumbel_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    z = (x - mu) / sigma
    return (1.0 / sigma) * np.exp(-z - np.exp(-z))

def neg_log_likelihood_gumbel(params, data, x0):
    mu, log_sigma = params
    sigma = np.exp(log_sigma)
    data_lo = data[data <= x0]
    data_hi = data[data > x0]
    ll = len(data_lo) * np.log(gumbel_cdf(x0, mu, sigma) + 1e-300)
    pdf_vals = gumbel_pdf(data_hi, mu, sigma)
    pdf_vals = np.clip(pdf_vals, 1e-300, None)
    ll += np.sum(np.log(pdf_vals))
    return -ll

def fit_gumbel(data: np.ndarray, x0: float | None = None):
    """Fit Gumbel with optional truncated likelihood."""
    # Initial guess from method-of-moments
    mu0    = np.mean(data) - 0.5772 * np.std(data) * np.sqrt(6) / np.pi
    sig0   = np.std(data) * np.sqrt(6) / np.pi

    if x0 is None:
        # Full MLE via scipy
        sig_fit, loc_fit = gumbel_r.fit(data, floc=None)[::-1]
        return {"mu": loc_fit, "sigma": sig_fit, "name": "Gumbel"}

    res = minimize(
        neg_log_likelihood_gumbel,
        x0=[mu0, np.log(sig0)],
        args=(data, x0),
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 10000},
    )
    mu, log_sigma = res.x
    return {"mu": mu, "sigma": np.exp(log_sigma), "name": "Gumbel_x0",
            "nll": res.fun}

def gumbel_quantile(p: float, mu: float, sigma: float) -> float:
    """Inverse CDF (quantile function) for Gumbel distribution."""
    return mu - sigma * np.log(-np.log(p))


# ── 2-parameter Weibull (reversed, for maxima) ───────────────────────────────
# For block maxima of bounded variables the Weibull (GEV with ξ<0) is used.
# We parameterize it as  F(x) = 1 - exp(-((x_upper - x)/beta)^alpha)
# where x_upper is an upper bound parameter. To keep things tractable we use
# scipy's weibull_min in a reflected / shifted parameterization or simply fit
# the GEV family directly.
#
# Alternatively (and more straightforwardly), we use:
#   Y = -(X - x_max_upper)  →  Y > 0, then fit a standard Weibull_min to Y.
# The upper bound is estimated as x_max_upper = max(data) + small_eps.

def _reflect(data: np.ndarray) -> tuple[np.ndarray, float]:
    upper = np.max(data) * 1.05   # shift point slightly above max
    return upper - data, upper

def neg_log_likelihood_weibull2(params, data, x0):
    """Truncated NLL for 2-parameter reflected Weibull."""
    log_alpha, log_beta = params
    alpha = np.exp(log_alpha)
    beta  = np.exp(log_beta)
    y_data, upper = _reflect(data)
    y0    = upper - x0

    # CDF of reflected data ≤ y0  →  X ≥ x0  →  P(X > x0) in original
    # Survival in reflected = CDF in original
    data_lo = data[data <= x0]
    data_hi = data[data >  x0]

    # For original CDF:  F(x) = 1 - exp(-((upper-x)/beta)^alpha)
    cdf_x0 = 1 - np.exp(-((upper - x0) / beta) ** alpha)
    ll      = len(data_lo) * np.log(cdf_x0 + 1e-300)

    y_hi = upper - data_hi
    y_hi = np.clip(y_hi, 1e-12, None)
    pdf  = (alpha / beta) * (y_hi / beta) ** (alpha - 1) * np.exp(-(y_hi / beta) ** alpha)
    pdf  = np.clip(pdf, 1e-300, None)
    ll  += np.sum(np.log(pdf))
    return -ll

def fit_weibull2(data: np.ndarray, x0: float | None = None):
    upper = np.max(data) * 1.05
    y     = upper - data
    # initial guess via MLE on reflected data
    shape0, _, scale0 = weibull_min.fit(y, floc=0)

    if x0 is None:
        shape_f, _, scale_f = weibull_min.fit(y, floc=0)
        return {"shape": shape_f, "scale": scale_f, "upper": upper,
                "name": "Weibull2"}

    res = minimize(
        neg_log_likelihood_weibull2,
        x0=[np.log(shape0), np.log(scale0)],
        args=(data, x0),
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 10000},
    )
    alpha, beta = np.exp(res.x[0]), np.exp(res.x[1])
    return {"shape": alpha, "scale": beta, "upper": upper,
            "name": "Weibull2_x0", "nll": res.fun}

def weibull2_quantile(p: float, shape: float, scale: float, upper: float) -> float:
    """Quantile of reflected 2-parameter Weibull for maxima."""
    # F(x) = 1 - exp(-((upper-x)/scale)^shape) = p
    # upper - x = scale * (-log(1-p))^(1/shape)
    return upper - scale * (-np.log(1.0 - p + 1e-15)) ** (1.0 / shape)


# ── 3-parameter Weibull ───────────────────────────────────────────────────────

def neg_log_likelihood_weibull3(params, data, x0):
    """Truncated NLL for 3-parameter reflected Weibull (with location)."""
    log_alpha, log_beta, upper_raw = params
    alpha = np.exp(log_alpha)
    beta  = np.exp(log_beta)
    upper = np.max(data) + np.exp(upper_raw)   # ensure upper > max

    data_lo = data[data <= x0]
    data_hi = data[data >  x0]

    cdf_x0 = 1 - np.exp(-((upper - x0) / beta) ** alpha)
    cdf_x0 = np.clip(cdf_x0, 1e-15, 1 - 1e-15)
    ll      = len(data_lo) * np.log(cdf_x0)

    y_hi = upper - data_hi
    y_hi = np.clip(y_hi, 1e-12, None)
    pdf  = (alpha / beta) * (y_hi / beta) ** (alpha - 1) * np.exp(-(y_hi / beta) ** alpha)
    pdf  = np.clip(pdf, 1e-300, None)
    ll  += np.sum(np.log(pdf))
    return -ll

def fit_weibull3(data: np.ndarray, x0: float | None = None):
    upper0 = np.max(data) * 1.1
    y      = upper0 - data
    shape0, _, scale0 = weibull_min.fit(y, floc=0)
    upper_excess0 = upper0 - np.max(data)   # initial excess above max

    if x0 is None:
        # Fit without truncation via numerical minimization (no scipy direct W3)
        res = minimize(
            lambda p, d, x: neg_log_likelihood_weibull3(p, d, x),
            x0=[np.log(shape0), np.log(scale0), np.log(upper_excess0 + 1)],
            args=(data, -np.inf),
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 20000},
        )
        alpha, beta = np.exp(res.x[0]), np.exp(res.x[1])
        upper_fit   = np.max(data) + np.exp(res.x[2])
        return {"shape": alpha, "scale": beta, "upper": upper_fit,
                "name": "Weibull3", "nll": res.fun}

    res = minimize(
        neg_log_likelihood_weibull3,
        x0=[np.log(shape0), np.log(scale0), np.log(upper_excess0 + 1)],
        args=(data, x0),
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 20000},
    )
    alpha, beta = np.exp(res.x[0]), np.exp(res.x[1])
    upper_fit   = np.max(data) + np.exp(res.x[2])
    return {"shape": alpha, "scale": beta, "upper": upper_fit,
            "name": "Weibull3_x0", "nll": res.fun}

def weibull3_quantile(p: float, shape: float, scale: float, upper: float) -> float:
    return upper - scale * (-np.log(1.0 - p + 1e-15)) ** (1.0 / shape)


# ── AIC helper ───────────────────────────────────────────────────────────────

def compute_aic(nll: float, n_params: int) -> float:
    """Akaike Information Criterion: AIC = 2k - 2*log(L) = 2k + 2*NLL."""
    return 2 * n_params + 2 * nll


def recompute_nll_gumbel(fit: dict, data: np.ndarray, x0: float) -> float:
    return neg_log_likelihood_gumbel(
        [fit["mu"], np.log(fit["sigma"])], data, x0
    )

def recompute_nll_weibull2(fit: dict, data: np.ndarray, x0: float) -> float:
    return neg_log_likelihood_weibull2(
        [np.log(fit["shape"]), np.log(fit["scale"])], data, x0
    )

def recompute_nll_weibull3(fit: dict, data: np.ndarray, x0: float) -> float:
    excess = fit["upper"] - np.max(data)
    return neg_log_likelihood_weibull3(
        [np.log(fit["shape"]), np.log(fit["scale"]), np.log(excess + 1)],
        data, x0
    )


# ── Return period → exceedance probability ───────────────────────────────────

def return_period_to_prob(T_years: float, working_days_per_year: int) -> float:
    """
    Convert a return period T [years] to the daily non-exceedance probability.
    P(X ≤ x_T) = 1 - 1/(T * working_days_per_year)
    """
    n_days_total = T_years * working_days_per_year
    return 1.0 - 1.0 / n_days_total


def quantile_from_fit(fit: dict, p: float) -> float:
    """Dispatch to the correct quantile function based on fit['name']."""
    name = fit["name"]
    if "Gumbel" in name:
        return gumbel_quantile(p, fit["mu"], fit["sigma"])
    elif "Weibull2" in name:
        return weibull2_quantile(p, fit["shape"], fit["scale"], fit["upper"])
    elif "Weibull3" in name:
        return weibull3_quantile(p, fit["shape"], fit["scale"], fit["upper"])
    raise ValueError(f"Unknown distribution name: {name}")


def cdf_from_fit(fit: dict, x: np.ndarray) -> np.ndarray:
    """CDF evaluated at array x."""
    name = fit["name"]
    if "Gumbel" in name:
        return gumbel_cdf(x, fit["mu"], fit["sigma"])
    elif "Weibull2" in name:
        return 1 - np.exp(-((fit["upper"] - x) / fit["scale"]) ** fit["shape"])
    elif "Weibull3" in name:
        return 1 - np.exp(-((fit["upper"] - x) / fit["scale"]) ** fit["shape"])
    raise ValueError(f"Unknown distribution name: {name}")


# =============================================================================
# 6.  FIGURE 6 – BENDING MOMENT ENVELOPE
# =============================================================================

def plot_figure6(grid_x: np.ndarray, env_max: np.ndarray, env_min: np.ndarray, day_idx: int = 0):
    """
    Replicate Fig. 6 — hogging (negative) plotted as upper boundary,
    sagging (positive) as lower, matching the paper's Fig. 6 convention
    where negative moments over supports read as the upper envelope peaks
    and positive mid-span moments read as lower troughs.

    Achieved simply by passing -env_min as the upper curve and
    -env_max as the lower curve, which flips the sign of both envelopes.
    """
    fig, ax = plt.subplots(figsize=(10, 4))

    # Flip signs: what was env_max (sagging, positive) becomes the lower
    # boundary, and what was env_min (hogging, negative) becomes upper.
    upper = -env_min   # hogging magnitude, now plotted positive (upper)
    lower = -env_max   # sagging magnitude, now plotted negative (lower)

    ax.plot(grid_x, upper, color="steelblue", lw=1.2, label="Hogging envelope (−M, flipped +)")
    ax.plot(grid_x, lower, color="darkorange", lw=1.2, label="Sagging envelope (+M, flipped −)")
    ax.fill_between(grid_x, lower, upper, alpha=0.15, color="steelblue")

    # Find peak absolute value across both original envelopes
    abs_max_idx = np.argmax(env_max)
    abs_min_idx = np.argmin(env_min)

    if env_max[abs_max_idx] >= abs(env_min[abs_min_idx]):
        peak_pos = grid_x[abs_max_idx]
        peak_val = -env_max[abs_max_idx]   # flipped sign for plot coords
        peak_abs = env_max[abs_max_idx]
    else:
        peak_pos = grid_x[abs_min_idx]
        peak_val = -env_min[abs_min_idx]   # flipped sign for plot coords
        peak_abs = abs(env_min[abs_min_idx])

    ax.annotate(
        f"Max |M| = {peak_abs:.1f} kN·m",
        xy=(peak_pos, peak_val),
        xytext=(peak_pos + 10, peak_val * 0.85),
        arrowprops=dict(arrowstyle="->", color="crimson"),
        color="crimson", fontsize=9,
    )
    ax.scatter([peak_pos], [peak_val], color="crimson", s=60, zorder=5,
               label=f"Max |M| = {peak_abs:.1f} kN·m")

    # Span boundaries
    for k in range(1, N_SPANS):
        ax.axvline(k * SPAN_LENGTH, color="grey", lw=0.6, ls="--", alpha=0.5)

    ax.axhline(0, color="black", lw=0.6, alpha=0.4)
    ax.set_xlabel("L [m]", fontsize=11)
    ax.set_ylabel("M [kN·m]", fontsize=11)
    ax.set_title(
        f"Load effects envelope – continuous bridge El Rosario I\n"
        f"(Day {day_idx + 1} of traffic simulation, bending moments)",
        fontsize=11,
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG6_PATH, dpi=150)
    plt.close(fig)
    print(f"[Figure 6 saved] → {FIG6_PATH}")
# =============================================================================
# 7.  FIGURE 7 – EXCEEDANCE PROBABILITY PLOT
# =============================================================================

def empirical_exceedance(data: np.ndarray):
    """
    Compute empirical exceedance probabilities using the Weibull plotting
    position: P(X > x_i) = (n + 1 - i) / (n + 1) where i is the rank.
    """
    n      = len(data)
    sorted_d = np.sort(data)
    ranks    = np.arange(1, n + 1)
    exceedance = (n + 1 - ranks) / (n + 1)
    return sorted_d, exceedance


def plot_figure7(
    daily_maxima: np.ndarray,
    fits: dict,          # {label: fit_dict}
    best_name: str,
    x0: float,
    M50: dict,
    M1000: dict,
):
    """Replicate Fig. 7 of Mendoza-Lugo et al. (2024)."""
    sorted_data, exceedance = empirical_exceedance(daily_maxima)

    # Build x-range for fitted CDFs
    x_lo = np.min(daily_maxima) * 0.95
    x_hi = max(M1000.values()) * 1.05
    x_plot = np.linspace(x_lo, x_hi, 500)

    # Colour/style map
    style_map = {
        "Gumbel":      dict(color="tab:orange",  ls="--",  lw=1.4),
        "Gumbel_x0":   dict(color="tab:olive",   ls=":",   lw=1.5),
        "Weibull2":    dict(color="tab:red",      ls="--",  lw=1.4),
        "Weibull2_x0": dict(color="tab:cyan",     ls=":",   lw=1.5),
        "Weibull3":    dict(color="black",        ls="--",  lw=2.0),
        "Weibull3_x0": dict(color="tab:purple",   ls=":",   lw=1.5),
    }

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_yscale("log")

    # Empirical data
    ax.scatter(sorted_data, exceedance, color="royalblue", s=22, zorder=5,
               label="Daily maxima (empirical)", alpha=0.8)

    # Truncation line
    x0_exceedance = 1 - np.searchsorted(sorted_data, x0) / (len(sorted_data) + 1)
    ax.axvline(x0, color="grey", lw=1.0, ls="-",
               label=f"$x_0$ = {x0:.1f} kN·m")
    ax.axvline(np.max(daily_maxima), color="dimgrey", lw=0.8, ls="-",
               label=f"max(x) = {np.max(daily_maxima):.1f} kN·m")

    # Fitted distributions
    for label, fit in fits.items():
        sty = style_map.get(label, dict(color="grey", ls="-", lw=1))
        cdf_vals = cdf_from_fit(fit, x_plot)
        cdf_vals = np.clip(cdf_vals, 1e-9, 1.0)
        exceedance_fit = 1.0 - cdf_vals
        exceedance_fit = np.clip(exceedance_fit, 1e-8, 1.0)
        ax.plot(x_plot, exceedance_fit, label=label, **sty)

    # ELE markers (best distribution)
    best_fit = fits[best_name]
    colours_ele = {"M50": ("gold", "*", 14), "M1000": ("darkorange", "^", 12)}
    for key, (col, marker, ms) in colours_ele.items():
        d = M50 if key == "M50" else M1000
        val = d[best_name]
        # Exceedance at this ELE
        p_daily    = return_period_to_prob(
            50 if key == "M50" else 1000, WORKING_DAYS_YR
        )
        exc_at_val = 1.0 - p_daily
        ax.scatter(val, exc_at_val, color=col, zorder=10, s=ms**2,
                   marker=marker,
                   label=f"{key} ({best_name}) = {val:.0f} kN·m")

    ax.set_xlabel("M [kN·m]", fontsize=11)
    ax.set_ylabel("P(X > x)", fontsize=11)
    ax.set_title(
        "Exceedance probability plot – Bridge El Rosario I\n"
        "Absolute bending moment daily maxima",
        fontsize=11,
    )
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    ax.grid(True, which="both", alpha=0.3)
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    plt.tight_layout()
    plt.savefig(FIG7_PATH, dpi=150)
    plt.close(fig)
    print(f"[Figure 7 saved] → {FIG7_PATH}")


# =============================================================================
# 8.  MAIN PIPELINE
# =============================================================================

def main():
    rng = np.random.default_rng(RANDOM_SEED)

    # ── 8.1  Load WIM data ────────────────────────────────────────────────────
    print("=" * 70)
    print("STEP 1  Loading WIM data …")
    df = load_wim_data(DB_PATH)
    print(f"         Dataset shape : {df.shape}")
    print(f"         Date range    : {df['MeasureDate'].min()} → "
          f"{df['MeasureDate'].max()}")

    # Extract inter-vehicle time gaps from timestamps
    gap_samples = extract_inter_vehicle_gaps(df)
    print(f"         Gap samples   : {len(gap_samples)} observations")

    # ── 8.2  Build influence matrix ───────────────────────────────────────────
    print("=" * 70)
    print("STEP 2a  Building influence matrix (matrix stiffness method) …")
    print(f"         Bridge : {N_SPANS} spans × {SPAN_LENGTH:.2f} m = "
          f"{BRIDGE_LENGTH} m total")

    grid_x  = np.arange(0.0, BRIDGE_LENGTH + GRID_SIZE, GRID_SIZE)
    n_grid  = len(grid_x)
    print(f"         Grid   : {n_grid} sections × {GRID_SIZE} m resolution")

    print("         Computing U_M matrix (this may take ~30–90 s) …", end="", flush=True)
    U_M = build_influence_matrix(N_SPANS, SPAN_LENGTH, grid_x)
    print(" done.")
    print(f"         U_M shape : {U_M.shape}")

    # ── 8.3  Monte Carlo simulation – 200 days ────────────────────────────────
    print("=" * 70)
    print(f"STEP 2b  Running {N_DAYS} Monte Carlo simulated days …")
    daily_maxima  = np.zeros(N_DAYS)
    saved_envelope = None   # save day-1 envelope for Figure 6

    # ── Initialise saved envelopes ────────────────────────────────────────────
    saved_env_max = None
    saved_env_min = None

    for day in range(N_DAYS):
        # Simulate two statistically independent lanes
        convoy_lane1 = simulate_one_lane(df, grid_x, gap_samples, rng,
                                         speed_kmh=HIGHWAY_SPEED_KMH,
                                         vehicles_per_day=VEHICLES_PER_DAY)
        convoy_lane2 = simulate_one_lane(df, grid_x, gap_samples, rng,
                                         speed_kmh=HIGHWAY_SPEED_KMH,
                                         vehicles_per_day=VEHICLES_PER_DAY)

        result  = compute_daily_moment_envelope(
            convoy_lane1, convoy_lane2, grid_x, U_M, BRIDGE_LENGTH,
            lane_factor=LANE_FACTOR_MOMENT
        )
        env_max = result["env_max"]
        env_min = result["env_min"]

        # EVA uses absolute daily maximum across both envelopes
        daily_maxima[day] = np.max(np.maximum(np.abs(env_max), np.abs(env_min)))

        if day == 0:
            saved_env_max = env_max.copy()
            saved_env_min = env_min.copy()

        if (day + 1) % 20 == 0 or day == 0:
            print(f"         Day {day+1:3d}/{N_DAYS}  "
                  f"max|M| = {daily_maxima[day]:.1f} kN·m")

    print(f"         Daily maxima stats:"
          f"  mean={np.mean(daily_maxima):.1f}"
          f"  std={np.std(daily_maxima):.1f}"
          f"  max={np.max(daily_maxima):.1f} kN·m")

    # ── 8.4  Figure 6 ─────────────────────────────────────────────────────────
    print("=" * 70)
    print("STEP 2c  Generating Figure 6 …")
    plot_figure6(grid_x, saved_env_max, saved_env_min, day_idx=0)

    # ── 8.5  Extreme Value Analysis ───────────────────────────────────────────
    print("=" * 70)
    print("STEP 3   Extreme Value Analysis …")
    n     = len(daily_maxima)
    x0    = get_truncation_value(daily_maxima, n)
    print(f"         n = {n},  x0 = {x0:.2f} kN·m  "
          f"(index ceil(2√{n}) = {int(np.ceil(2*np.sqrt(n)))})")

    # Fit all 6 distributions
    print("         Fitting distributions …")
    fits = {}
    fits["Gumbel"]      = fit_gumbel(daily_maxima, x0=None)
    fits["Gumbel_x0"]   = fit_gumbel(daily_maxima, x0=x0)
    fits["Weibull2"]    = fit_weibull2(daily_maxima, x0=None)
    fits["Weibull2_x0"] = fit_weibull2(daily_maxima, x0=x0)
    fits["Weibull3"]    = fit_weibull3(daily_maxima, x0=None)
    fits["Weibull3_x0"] = fit_weibull3(daily_maxima, x0=x0)

    # Compute AIC for each distribution (using truncated NLL for consistency)
    n_params_map = {
        "Gumbel": 2, "Gumbel_x0": 2,
        "Weibull2": 2, "Weibull2_x0": 2,
        "Weibull3": 3, "Weibull3_x0": 3,
    }
    aic_values = {}
    print("\n         Distribution fits & AIC:")
    print(f"         {'Name':<14} {'AIC':>10}  {'Params'}")
    for name, fit in fits.items():
        # Recompute NLL with truncated likelihood for fair comparison
        try:
            if "Gumbel" in name:
                nll = recompute_nll_gumbel(fit, daily_maxima, x0)
            elif "Weibull2" in name:
                nll = recompute_nll_weibull2(fit, daily_maxima, x0)
            else:
                nll = recompute_nll_weibull3(fit, daily_maxima, x0)
        except Exception:
            nll = 1e9
        k   = n_params_map[name]
        aic = compute_aic(nll, k)
        aic_values[name] = aic
        params_str = ", ".join(
            f"{k}={v:.3g}" for k, v in fit.items()
            if k not in ("name", "nll")
        )
        print(f"         {name:<14} {aic:>10.2f}  {params_str}")

    best_name = min(aic_values, key=aic_values.get)
    print(f"\n         ✔  Best distribution (min AIC): {best_name}  "
          f"(AIC = {aic_values[best_name]:.2f})")

    # ── 8.6  Compute ELEs ─────────────────────────────────────────────────────
    p50   = return_period_to_prob(50,   WORKING_DAYS_YR)
    p1000 = return_period_to_prob(1000, WORKING_DAYS_YR)

    M50   = {}
    M1000 = {}
    for name, fit in fits.items():
        try:
            M50[name]   = quantile_from_fit(fit, p50)
            M1000[name] = quantile_from_fit(fit, p1000)
        except Exception as e:
            print(f"         [WARN] {name}: quantile failed – {e}")
            M50[name] = M1000[name] = np.nan

    print(f"\n         Return period extrapolation (best: {best_name}):")
    print(f"         M_50   = {M50[best_name]:.1f} kN·m")
    print(f"         M_1000 = {M1000[best_name]:.1f} kN·m")

    # ── 8.7  Figure 7 ─────────────────────────────────────────────────────────
    print("=" * 70)
    print("STEP 3b  Generating Figure 7 …")
    plot_figure7(daily_maxima, fits, best_name, x0, M50, M1000)

    # ── 8.8  Summary ──────────────────────────────────────────────────────────
    print("=" * 70)
    print("SUMMARY")
    print(f"  Bridge          : El Rosario I ({N_SPANS}-span, L={BRIDGE_LENGTH} m)")
    print(f"  Simulated days  : {N_DAYS}")
    print(f"  Best EV dist    : {best_name}")
    print(f"  M_50  (50-yr)   : {M50[best_name]:.1f} kN·m")
    print(f"  M_1000 (1000-yr): {M1000[best_name]:.1f} kN·m")
    print(f"  Figure 6 saved  : {FIG6_PATH}")
    print(f"  Figure 7 saved  : {FIG7_PATH}")
    print("=" * 70)

    return {
        "grid_x":        grid_x,
        "U_M":           U_M,
        "daily_maxima":  daily_maxima,
        "fits":          fits,
        "aic_values":    aic_values,
        "best_name":     best_name,
        "x0":            x0,
        "M50":           M50,
        "M1000":         M1000,
    }


# =============================================================================
if __name__ == "__main__":
    results = main()