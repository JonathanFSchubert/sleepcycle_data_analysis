"""
Parts of this code were written with help from LLMs.
tested and changed by me; i think :)
"""

import csv
import math
import os
from datetime import datetime, timedelta
import datetime as dt


import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import statsmodels.api as sm
from scipy import stats

import matplotlib.dates as mdates

from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from changepoynt.algorithms.rulsif import RuLSIF
from changepoynt.algorithms.esst import ESST
from changepoynt.algorithms.bocpd import BOCPD

# Optional fixed sleep goal parameters (set to None to optimize, or provide a specific value/range)
# For bedtime/alarm: time string like "22:30" (fixed) or "22:00 - 23:00" (range) or seconds (0-86400)
# For time_in_bed: float hours like 8.0 (fixed) or "7.5 - 9.0" (range as string with hours)
FIXED_BEDTIME = (
    None  # e.g., "22:30" or "22:00 - 23:30" or 81000 (seconds) -> None to optimize
)
FIXED_ALARM_TIME = (
    None  # e.g., "07:00" or "07:00 - 09:00" or 25200 (seconds) -> None to optimize
)
FIXED_TIME_IN_BED_HOURS = None  # e.g., 8.0 or "7.5 - 9.0" -> None to optimize


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(SCRIPT_DIR, "sleepdata.csv")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
FIG_SIZE = 20


BANDWIDTH_DEFAULT = (
    0.3  # default multiplier for kernel bandwidth from data standard deviation
)
BANDWIDTH_CIRCULAR_FACTOR = 0.3  # circular bandwidth factor for time-of-day kernels
BANDWIDTH_MIN = 1e-6  # minimum kernel bandwidth to avoid zero width
BANDWIDTH_PRESSURE = 0.45
BANDWIDTH_ALARM = 45 * 60

TOP_N_SLEEP_GOAL_CADIDATES = 5  # number of top sleep-goal candidates to return

# Tunable parameters for reliability and shrinkage
RELIABILITY_DENOM = 1.8  # denominator added to n_eff when computing reliability -> Increase to make reliabilities smaller (reduces trust in local data)
GLOBAL_BIAS_DEFAULT = 0.15  # baseline weight when combining predictions -> Increase to make predictions move closer to the baseline when reliability is low
BASELINE_PERCENTILE = 25  # percentile used as conservative baseline

# Half-life for weighting older data points (in days) when computing weighted correlations and predictions
HALF_LIFE_DAYS = (
    365 * 2
)  # None for no decay (recommended MINIMUM: 30; recommended range: 365 to 365*10)

# default is ["Alarm_quality_prediction", "Alarm set"] ; set to [] for no control columns in correlation calculations
CONTROL_COLUMNS = ["Alarm_quality_prediction", "Alarm set"]

# Window size for change-point classification (in days)
WINDOW_DAYS_CLASSIFYY = 14

# Input parsing and time conversion
def yyyy_time_to_datetime(string):
    if string == "":
        return None
    return datetime.strptime(string, "%Y-%m-%d %H:%M:%S")


def yy_time_to_datetime(string):
    if string == "":
        return None
    return datetime.strptime(string, "%y-%m-%d %H:%M:%S")


def seconds_since_midnight(dt):
    if dt is None:
        return None
    return dt.hour * 3600 + dt.minute * 60 + dt.second


def format_seconds_to_24h_label(seconds):
    seconds = int(seconds) % 86400
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    return f"{hours:02d}:{minutes:02d}"


def seconds_to_hours(values):
    return [v / 3600.0 if v is not None else None for v in values]


def seconds_to_minutes(values):
    return [v / 60.0 if v is not None else None for v in values]


def parse_time_to_seconds(time_input):
    """Convert time input (string like '22:30' or int seconds) to seconds since midnight."""
    if time_input is None:
        return None
    if isinstance(time_input, (int, float)):
        return int(time_input)
    if isinstance(time_input, str):
        parts = time_input.split(":")
        if len(parts) == 2:
            hours, minutes = int(parts[0]), int(parts[1])
            return hours * 3600 + minutes * 60
    return None


def parse_time_range(time_input):
    """
    Parse time range input.
    Returns: (min_seconds, max_seconds) if range, or (seconds, seconds) if single value, or (None, None) if None.
    Examples:
    - "09:00" -> (32400, 32400)
    - "09:00 - 10:00" -> (32400, 36000)
    - None -> (None, None)
    """
    if time_input is None:
        return None, None

    if isinstance(time_input, (int, float)):
        return int(time_input), int(time_input)

    if isinstance(time_input, str):
        # Check if it's a range (contains " - ")
        if " - " in time_input:
            parts = time_input.split(" - ")
            if len(parts) == 2:
                start_sec = parse_time_to_seconds(parts[0].strip())
                end_sec = parse_time_to_seconds(parts[1].strip())
                if start_sec is not None and end_sec is not None:
                    return start_sec, end_sec
        else:
            # Single value
            sec = parse_time_to_seconds(time_input.strip())
            if sec is not None:
                return sec, sec

    return None, None


def parse_tib_range(tib_input):
    """
    Parse time-in-bed range input.
    Returns: (min_hours, max_hours) if range, or (hours, hours) if single value, or (None, None) if None.
    Examples:
    - 8.0 -> (8.0, 8.0)
    - "7.5 - 9.0" -> (7.5, 9.0)
    - None -> (None, None)
    """
    if tib_input is None:
        return None, None

    if isinstance(tib_input, (int, float)):
        return float(tib_input), float(tib_input)

    if isinstance(tib_input, str):
        # Check if it's a range (contains " - ")
        if " - " in tib_input:
            parts = tib_input.split(" - ")
            if len(parts) == 2:
                try:
                    start = float(parts[0].strip())
                    end = float(parts[1].strip())
                    return start, end
                except ValueError:
                    pass
        else:
            # Single value
            try:
                val = float(tib_input.strip())
                return val, val
            except ValueError:
                pass

    return None, None


def parse_float(s):
    if s == "" or s == "—":
        return None
    return float(s.replace(",", ".").rstrip("%"))


# Row and statistical helpers
def find_first_appearance_of_factor(rows, factor):
    for i, row in enumerate(rows):
        if factor in row["Notes"]:
            return i

    for i, row in enumerate(rows):
        if row[factor] not in (None, ""):
            return i

    return None


def effective_sample_size(weights):
    w = np.asarray(weights, dtype=float)
    return (w.sum() ** 2) / (np.sum(w**2))


def weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    return np.sum(values * weights) / np.sum(weights)


def weighted_partial_correlation(rows, factor, result, control_columns):
    """
    returns correlation value and p value.
    behaves like normal ordinary correlation when used without control columns and weight decay is None.
    uses weighted ordinary least squares
    """

    control_means = {}
    for c in control_columns:
        vals = []
        ws = []
        for r in rows:
            v = r[c]
            w = r["Weight"]
            if v is not None and w is not None:
                vals.append(v)
                ws.append(w)

        if len(vals) == 0:
            control_means[c] = None
        else:
            control_means[c] = weighted_mean(vals, ws)

    data = []
    for r in rows:
        x = r[factor]
        y = r[result]
        w = r["Weight"]
        if x is None or y is None or w is None:
            print("Error for x / y / w is None")
            continue

        controls = []
        valid = True
        for c in control_columns:
            v = r[c]
            if v is None:
                valid = False
                print("Error with v is None")
                break
            controls.append(v)

        if not valid:
            continue

        data.append((x, y, controls, w))

    if len(data) < 2:
        print("Error: not enough data points for correlation")
        return None

    X = np.asarray([d[0] for d in data], dtype=float)
    Y = np.asarray([d[1] for d in data], dtype=float)
    W = np.asarray([d[3] for d in data], dtype=float)

    if np.any(W <= 0.0):
        print("How Did We Get Here?")

    Controls = np.asarray([d[2] for d in data], dtype=float)

    # Make sure zero controls is represented as an (n, 0) matrix.
    if len(control_columns) == 0:
        Controls = np.empty((len(data), 0))

    Controls_const = sm.add_constant(Controls, has_constant="add")

    n_obs = len(X)
    n_params = Controls_const.shape[1]

    if n_obs <= n_params:
        return None

    model_x = sm.WLS(X, Controls_const, weights=W).fit()

    model_y = sm.WLS(Y, Controls_const, weights=W).fit()

    rx = model_x.resid
    ry = model_y.resid

    # WLS with an intercept already makes these approximately zero,
    # but explicitly centering is harmless.
    rx -= np.average(rx, weights=W)
    ry -= np.average(ry, weights=W)

    num = np.sum(W * rx * ry)
    den = np.sqrt(np.sum(W * rx**2) * np.sum(W * ry**2))

    if den == 0:
        return None

    r = num / den

    # approximate p-value
    n_eff = effective_sample_size(W)
    k = len(control_columns)

    df = n_eff - k - 2

    if df <= 0 or abs(r) >= 1:
        return None

    t = r * np.sqrt(df / (1 - r**2))
    p = 2 * stats.t.sf(abs(t), df)

    return float(r), float(p)


def weighted_quantile(values, weights, quantiles):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        print("Error with infinite value in weighted_quantile")
        return np.full(len(quantiles), np.nan)

    vals = values[mask]
    ws = weights[mask]
    order = np.argsort(vals)
    vals = vals[order]
    ws = ws[order]

    cdf = np.cumsum(ws)
    if cdf[-1] == 0:
        return np.full(len(quantiles), np.nan)

    cdf = cdf / cdf[-1]
    return np.interp(quantiles, cdf, vals)


def kernel_predict(x_query, x_vals, y_vals, weights, bandwidth):
    x_vals = np.asarray(x_vals, dtype=float)
    y_vals = np.asarray(y_vals, dtype=float)
    weights = np.asarray(weights, dtype=float)

    mask = np.isfinite(x_vals) & np.isfinite(y_vals) & np.isfinite(weights)
    if not np.any(mask):
        return np.nan

    x_vals = x_vals[mask]
    y_vals = y_vals[mask]
    weights = weights[mask]

    dists = np.abs(x_vals - x_query)
    kernel = np.exp(-0.5 * (dists / bandwidth) ** 2)
    w = kernel * weights

    if w.sum() == 0.0:
        print("Error with w.sum() == 0 in kernel_predict")
        return np.nan

    return np.sum(w * y_vals) / np.sum(w)


def kernel_smooth_curve(x_grid, x_vals, y_vals, weights, bandwidth):
    return np.array(
        [kernel_predict(x, x_vals, y_vals, weights, bandwidth) for x in x_grid]
    )


def circular_time_distance(a, b, period=86400):
    d = np.abs(a - b)
    return np.minimum(d, period - d)


def kernel_predict_circular(x_query, x_vals, y_vals, weights, bandwidth, period=86400):
    dists = circular_time_distance(x_vals, x_query, period)
    kernel = np.exp(-0.5 * (dists / bandwidth) ** 2)
    w = kernel * weights
    if w.sum() == 0.0:
        return np.nan
    return np.sum(w * y_vals) / np.sum(w)


def kernel_reliability(
    x_query, x_vals, weights, bandwidth, circular=False, period=86400
):
    x_vals = np.asarray(x_vals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(x_vals) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return 0.0

    x_vals = x_vals[mask]
    weights = weights[mask]
    if circular:
        dists = circular_time_distance(x_vals, x_query, period)
    else:
        dists = np.abs(x_vals - x_query)

    kernel = np.exp(-0.5 * (dists / bandwidth) ** 2)
    w = kernel * weights
    if w.sum() == 0:
        return 0.0

    return float(
        effective_sample_size(w) / (effective_sample_size(w) + RELIABILITY_DENOM)
    )


def kernel_smooth_curve_circular(
    x_grid, x_vals, y_vals, weights, bandwidth, period=86400
):
    return np.array(
        [
            kernel_predict_circular(x, x_vals, y_vals, weights, bandwidth, period)
            for x in x_grid
        ]
    )


# Plotting and visualization helpers
def plot_reliability_time_of_day(x, y, weights, xlabel, ylabel, title, bandwidth=None):
    x_arr, y_arr, w_arr = prepare_weighted_data(x, y, weights)

    if len(x_arr) == 0:
        return None

    x_arr = np.mod(x_arr, 86400)
    if bandwidth is None:
        bandwidth = max(
            circular_time_bandwidth(x_arr) * BANDWIDTH_CIRCULAR_FACTOR, BANDWIDTH_MIN
        )

    grid = np.linspace(0, 86400, 300, endpoint=False)
    reliabilities = [
        kernel_reliability(x, x_arr, w_arr, bandwidth, circular=True) for x in grid
    ]
    quality_preds = kernel_smooth_curve_circular(grid, x_arr, y_arr, w_arr, bandwidth)
    # use a conservative baseline (lower quartile) so low-reliability predictions are pulled down
    try:
        pct25 = (
            float(np.nanpercentile(y_arr, BASELINE_PERCENTILE))
            if len(y_arr) > 0
            else float(np.nanmean(y_arr))
        )
    except Exception:
        pct25 = float(np.nanmean(y_arr))
    try:
        local_min = float(np.nanmin(y_arr)) if len(y_arr) > 0 else pct25
    except Exception:
        local_min = pct25
    baseline = max(0.0, min(pct25, local_min - 1.0))
    # effective prediction pulls each prediction toward the conservative baseline by (1 - reliability)
    # use GLOBAL_BIAS_DEFAULT to control shrinkage strength
    quality_effective = [
        (pred * rel + baseline * GLOBAL_BIAS_DEFAULT) / (rel + GLOBAL_BIAS_DEFAULT)
        for pred, rel in zip(quality_preds, reliabilities)
    ]

    plt.figure(figsize=(FIG_SIZE, FIG_SIZE))
    ax = plt.gca()
    ax.plot(
        grid, reliabilities, color="tab:green", linewidth=2, label="Local reliability"
    )
    point_sizes = 100 * w_arr
    ax.scatter(
        x_arr,
        np.full_like(x_arr, 0.05),
        s=point_sizes,
        alpha=0.4,
        color="gray",
        edgecolors="none",
        label="Data points",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Reliability")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    configure_time_of_day_axis(ax)

    ax2 = ax.twinx()
    ax2.plot(
        grid,
        quality_preds,
        color="tab:orange",
        linewidth=2,
        linestyle="--",
        label="Raw quality",
    )
    ax2.plot(
        grid, quality_effective, color="tab:red", linewidth=2, label="Effective quality"
    )
    ax2.set_ylabel(ylabel)
    ax2.set_ylim(
        min(0, np.nanmin(quality_effective) - 5),
        max(100, np.nanmax(quality_effective) + 5),
    )

    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, loc="upper right")

    return save_plot(title)


def plot_reliability_line(x, y, weights, xlabel, ylabel, title, bandwidth=None):

    x_arr, y_arr, w_arr = prepare_weighted_data(x, y, weights)

    if len(x_arr) == 0:
        return None

    if bandwidth is None:
        bandwidth = max(np.std(x_arr) * BANDWIDTH_DEFAULT, BANDWIDTH_MIN)

    grid = np.linspace(x_arr.min(), x_arr.max(), 300)
    reliabilities = [kernel_reliability(x, x_arr, w_arr, bandwidth) for x in grid]
    quality_preds = kernel_smooth_curve(grid, x_arr, y_arr, w_arr, bandwidth)
    # use GLOBAL_BIAS_DEFAULT to control shrinkage strength
    try:
        pct25 = (
            float(np.nanpercentile(y_arr, BASELINE_PERCENTILE))
            if len(y_arr) > 0
            else float(np.nanmean(y_arr))
        )
    except Exception:
        pct25 = float(np.nanmean(y_arr))
    try:
        local_min = float(np.nanmin(y_arr)) if len(y_arr) > 0 else pct25
    except Exception:
        local_min = pct25
    baseline = max(0.0, min(pct25, local_min - 1.0))
    quality_effective = [
        (pred * rel + baseline * GLOBAL_BIAS_DEFAULT) / (rel + GLOBAL_BIAS_DEFAULT)
        for pred, rel in zip(quality_preds, reliabilities)
    ]

    plt.figure(figsize=(FIG_SIZE, FIG_SIZE))
    ax = plt.gca()
    ax.plot(
        grid, reliabilities, color="tab:green", linewidth=2, label="Local reliability"
    )
    point_sizes = 100 * w_arr
    ax.scatter(
        x_arr,
        np.full_like(x_arr, 0.05),
        s=point_sizes,
        alpha=0.4,
        color="gray",
        edgecolors="none",
        label="Data points",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Reliability")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if "hour" in xlabel.lower():
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.25))

    ax2 = ax.twinx()
    ax2.plot(
        grid,
        quality_preds,
        color="tab:orange",
        linewidth=2,
        linestyle="--",
        label="Raw quality",
    )
    ax2.plot(
        grid, quality_effective, color="tab:red", linewidth=2, label="Effective quality"
    )
    ax2.set_ylabel(ylabel)
    ax2.set_ylim(
        min(0, np.nanmin(quality_effective) - 5),
        max(100, np.nanmax(quality_effective) + 5),
    )

    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, loc="upper right")
    return save_plot(title)


def circular_time_bandwidth(x_arr, period=86400):
    angles = x_arr / period * 2 * np.pi
    mean_sin = np.mean(np.sin(angles))
    mean_cos = np.mean(np.cos(angles))
    R = np.hypot(mean_sin, mean_cos)
    if R <= 1e-12:
        return period / 4
    circ_std = np.sqrt(-2 * np.log(R)) * period / (2 * np.pi)
    return circ_std


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def sanitize_filename(name):
    safe = name.strip().lower().replace(" ", "_").replace("/", "_")
    safe = safe.replace("\\", "_").replace(":", "_")
    return safe


def save_plot(title):
    filename = sanitize_filename(title)
    path = os.path.join(OUTPUT_DIR, f"{filename}.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


def compute_expected_effects(
    rows, factor_names, result_column="Sleep Quality", control_columns=None
):
    if control_columns is None:
        control_columns = []
    if not factor_names:
        return []

    values = [row[result_column] for row in rows if row.get(result_column) is not None]
    sigma_y = np.std(values, ddof=1) if len(values) > 1 else 0.0

    results = {}
    for factor in factor_names:
        factor_values = np.array(
            [row[factor] for row in rows if row.get(factor) is not None], dtype=float
        )
        if len(factor_values) == 0:
            continue

        p = float(np.mean(factor_values))
        if p in (0.0, 1.0):
            results[factor] = 0.0
            continue

        corr_result = weighted_partial_correlation(
            rows=rows,
            factor=factor,
            result=result_column,
            control_columns=control_columns,
        )
        if corr_result is None:
            continue
        rho, p_value = corr_result
        results[factor] = rho * sigma_y / np.sqrt(p * (1.0 - p))

    return sorted(results.items(), key=lambda item: item[1][0], reverse=True)


def configure_time_of_day_axis(ax):
    ax.xaxis.set_major_locator(ticker.MultipleLocator(3600))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(1800))
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda val, pos: format_seconds_to_24h_label(val))
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")


def compute_moon_phase(date):
    if date is None:
        return None

    epoch = datetime(2000, 1, 6, 18, 14, 0)
    delta = date - epoch
    days = delta.days + delta.seconds / 86400.0
    return float(days / 29.530588853 % 1.0)


def configure_moon_phase_axis(ax):
    phase_positions = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
    phase_labels = [
        "New Moon",
        "Waxing Crescent",
        "First Quarter",
        "Waxing Gibbous",
        "Full Moon",
        "Waning Gibbous",
        "Last Quarter",
        "Waning Crescent",
    ]
    ax.set_xticks(phase_positions)
    ax.set_xticklabels(phase_labels, rotation=45, ha="right")
    ax.set_xlim(-0.01, 1.0)


def prepare_weighted_data(x, y, weights):
    data = [
        (xi, yi, w)
        for xi, yi, w in zip(x, y, weights)
        if xi is not None and yi is not None and w is not None
    ]

    if not data:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )

    x_arr, y_arr, w_arr = np.asarray(data, dtype=float).T
    return x_arr, y_arr, w_arr


def plot_weighted_scatter_time_of_day(
    x, y, weights, xlabel, ylabel, title, bandwidth=None
):
    x_arr, y_arr, w_arr = prepare_weighted_data(x, y, weights)

    if len(x_arr) == 0:
        return None

    x_arr = np.mod(x_arr, 86400)

    if bandwidth is None:
        bandwidth = max(
            circular_time_bandwidth(x_arr) * BANDWIDTH_CIRCULAR_FACTOR, BANDWIDTH_MIN
        )

    grid = np.linspace(0, 86400, 300, endpoint=False)
    preds = kernel_smooth_curve_circular(grid, x_arr, y_arr, w_arr, bandwidth)

    plt.figure(figsize=(FIG_SIZE, FIG_SIZE))
    sizes = 100 * w_arr
    plt.scatter(x_arr, y_arr, s=sizes, alpha=0.6, color="tab:blue", edgecolors="none")
    plt.plot(grid, preds, color="red", linewidth=2, label="Weighted kernel smooth")

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    ax = plt.gca()
    configure_time_of_day_axis(ax)
    plt.legend()
    return save_plot(title)


def plot_weighted_scatter(
    x,
    y,
    weights,
    xlabel,
    ylabel,
    title,
    bandwidth=None,
    postprocess_ax=None,
    circular=False,
    period=1.0,
):

    x_arr, y_arr, w_arr = prepare_weighted_data(x, y, weights)

    if len(x_arr) == 0:
        return None

    if bandwidth is None:
        bandwidth = max(np.std(x_arr) * BANDWIDTH_DEFAULT, BANDWIDTH_MIN)

    if circular:
        grid = np.linspace(0, period, 400, endpoint=False)
        preds = np.array(
            [
                kernel_predict_circular(xq, x_arr, y_arr, w_arr, bandwidth, period)
                for xq in grid
            ]
        )
    else:
        grid = np.linspace(x_arr.min(), x_arr.max(), 300)
        preds = kernel_smooth_curve(grid, x_arr, y_arr, w_arr, bandwidth)

    plt.figure(figsize=(FIG_SIZE + 1, FIG_SIZE))
    sizes = 100 * w_arr
    plt.scatter(x_arr, y_arr, s=sizes, alpha=0.6, color="tab:blue", edgecolors="none")
    plt.plot(grid, preds, color="red", linewidth=2, label="Weighted kernel smooth")

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    ax = plt.gca()
    if "hour" in xlabel.lower():
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.25))
    if postprocess_ax is not None:
        postprocess_ax(ax)
    plt.legend()
    return save_plot(title)


def plot_weighted_boxplot(group_values, group_weights, labels, ylabel, title):
    fig, ax = plt.subplots(figsize=(FIG_SIZE, FIG_SIZE))
    stats = []
    positions = list(range(1, len(labels) + 1))

    for values, weights in zip(group_values, group_weights):
        values = np.asarray(values, dtype=float)
        weights = np.asarray(weights, dtype=float)
        mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)

        if not np.any(mask):
            stats.append(
                {
                    "med": np.nan,
                    "q1": np.nan,
                    "q3": np.nan,
                    "whislo": np.nan,
                    "whishi": np.nan,
                    "fliers": [],
                }
            )
            continue

        vals = values[mask]
        ws = weights[mask]
        q1, med, q3 = weighted_quantile(vals, ws, [0.25, 0.5, 0.75])
        iqr = q3 - q1
        low_limit = q1 - 1.5 * iqr
        high_limit = q3 + 1.5 * iqr

        within_mask = (vals >= low_limit) & (vals <= high_limit)
        valid_vals = vals[within_mask]
        valid_ws = ws[within_mask]

        if len(valid_vals) == 0:
            whislo = np.min(vals)
            whishi = np.max(vals)
        else:
            # Whisker endpoints remain the most extreme non-outlier values,
            # but the fence itself is defined by weighted quartiles and IQR.
            whislo = np.min(valid_vals)
            whishi = np.max(valid_vals)

        fliers = vals[(vals < low_limit) | (vals > high_limit)].tolist()

        stats.append(
            {
                "med": med,
                "q1": q1,
                "q3": q3,
                "whislo": whislo,
                "whishi": whishi,
                "fliers": fliers,
            }
        )

    ax.bxp(stats, positions=positions, showfliers=False, widths=0.6, patch_artist=True)

    for i, (values, weights) in enumerate(zip(group_values, group_weights), start=1):
        values = np.asarray(values, dtype=float)
        weights = np.asarray(weights, dtype=float)
        mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
        if not np.any(mask):
            continue

        x_jitter = np.random.normal(i, 0.08, size=mask.sum())
        sizes = 100 * weights[mask]
        ax.scatter(
            x_jitter, values[mask], s=sizes, alpha=0.5, color="gray", edgecolors="none"
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    return save_plot(title)


def plot_alarm_time(rows, bandwidth=BANDWIDTH_ALARM):
    alarm_times = [
        r["Wake up window stop"]
        for r in rows
        if r["Wake up window stop"] is not None
        and r["Sleep Quality"] is not None
        and r["Weight"] is not None
    ]
    alarm_quality = [
        r["Sleep Quality"]
        for r in rows
        if r["Wake up window stop"] is not None
        and r["Sleep Quality"] is not None
        and r["Weight"] is not None
    ]
    alarm_weights = [
        r["Weight"]
        for r in rows
        if r["Wake up window stop"] is not None
        and r["Sleep Quality"] is not None
        and r["Weight"] is not None
    ]

    if len(alarm_times) == 0:
        return None

    return plot_weighted_scatter_time_of_day(
        alarm_times,
        alarm_quality,
        alarm_weights,
        "Alarm time",
        "Expected sleep quality",
        "Alarm time vs Sleep quality",
        bandwidth=bandwidth,
    )


def compute_best_sleep_goal(
    rows,
    time_in_bed_min_hours=5.0,
    time_in_bed_max_hours=12.0,
    step_minutes=5,
    fixed_bedtime=None,
    fixed_alarm_time=None,
    fixed_time_in_bed_hours=None,
    top_n=TOP_N_SLEEP_GOAL_CADIDATES,
):
    """
    Compute sleep-goal candidates by optimizing over bedtime, alarm time, and time in bed.

    Parameters:
    - rows: list of sleep data rows
    - time_in_bed_min_hours: minimum time in bed to consider (hours)
    - time_in_bed_max_hours: maximum time in bed to consider (hours)
    - step_minutes: step size for search grid (minutes)
    - fixed_bedtime: if provided (in seconds), use this bedtime and optimize the other two parameters
    - fixed_alarm_time: if provided (in seconds), use this alarm time and optimize the other two parameters
    - fixed_time_in_bed_hours: if provided (in hours), use this time in bed and optimize the other two parameters
    - top_n: number of highest-scoring candidates to return

    Returns: list of dicts with alarm_time, bedtime, time_in_bed_hours, predicted_quality
    """
    # Prepare predictors (x values, y quality, weights)
    bed_x = np.array(
        [
            r["Went to bed"]
            for r in rows
            if r["Went to bed"] is not None
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
        dtype=float,
    )
    bed_y = np.array(
        [
            r["Sleep Quality"]
            for r in rows
            if r["Went to bed"] is not None
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
        dtype=float,
    )
    bed_w = np.array(
        [
            r["Weight"]
            for r in rows
            if r["Went to bed"] is not None
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
        dtype=float,
    )

    alarm_x = np.array(
        [
            r["Wake up window stop"]
            for r in rows
            if r["Wake up window stop"] is not None
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
        dtype=float,
    )
    alarm_y = np.array(
        [
            r["Sleep Quality"]
            for r in rows
            if r["Wake up window stop"] is not None
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
        dtype=float,
    )
    alarm_w = np.array(
        [
            r["Weight"]
            for r in rows
            if r["Wake up window stop"] is not None
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
        dtype=float,
    )

    tib_x = np.array(
        [
            r["Time in bed (seconds)"] / 3600.0
            for r in rows
            if r["Time in bed (seconds)"] is not None
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
        dtype=float,
    )
    tib_y = np.array(
        [
            r["Sleep Quality"]
            for r in rows
            if r["Time in bed (seconds)"] is not None
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
        dtype=float,
    )
    tib_w = np.array(
        [
            r["Weight"]
            for r in rows
            if r["Time in bed (seconds)"] is not None
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
        dtype=float,
    )

    # Fallback means
    global_mean = (
        np.mean([r["Sleep Quality"] for r in rows if r["Sleep Quality"] is not None])
        if any(r["Sleep Quality"] is not None for r in rows)
        else 0
    )
    try:
        global_baseline = float(
            np.nanpercentile(
                [r["Sleep Quality"] for r in rows if r["Sleep Quality"] is not None],
                BASELINE_PERCENTILE,
            )
        )
    except Exception:
        global_baseline = global_mean

    # Bandwidths
    if len(bed_x) > 0:
        bed_bw = max(
            circular_time_bandwidth(bed_x) * BANDWIDTH_CIRCULAR_FACTOR, BANDWIDTH_MIN
        )
    else:
        bed_bw = BANDWIDTH_ALARM
    if len(alarm_x) > 0:
        alarm_bw = BANDWIDTH_ALARM
    else:
        alarm_bw = BANDWIDTH_ALARM
    if len(tib_x) > 0:
        tib_bw = max(np.std(tib_x) * BANDWIDTH_DEFAULT, BANDWIDTH_MIN)
    else:
        tib_bw = 0.5

    def local_effective_sample_size(weights):
        mask = np.isfinite(weights) & (weights > 0)
        if not np.any(mask):
            return 0.0
        w = np.asarray(weights, dtype=float)[mask]
        return float((w.sum() ** 2) / np.sum(w**2))

    def predict_with_reliability(
        query, x_vals, y_vals, weights, bandwidth, circular=False
    ):
        if len(x_vals) == 0:
            return np.nan, 0.0

        x_arr = np.asarray(x_vals, dtype=float)
        y_arr = np.asarray(y_vals, dtype=float)
        w_arr = np.asarray(weights, dtype=float)

        if circular:
            dists = circular_time_distance(x_arr, query)
        else:
            dists = np.abs(x_arr - query)

        kernel = np.exp(-0.5 * (dists / bandwidth) ** 2)
        w = kernel * w_arr
        if w.sum() == 0:
            return np.nan, 0.0

        pred = np.sum(w * y_arr) / np.sum(w)
        n_eff = local_effective_sample_size(w)
        reliability = n_eff / (n_eff + RELIABILITY_DENOM)
        return float(pred), float(reliability)

    step_sec = int(step_minutes * 60)
    alarm_candidates = np.arange(0, 86400, step_sec, dtype=int)
    tib_step = step_minutes / 60.0
    tib_candidates = np.arange(
        time_in_bed_min_hours, time_in_bed_max_hours + tib_step / 2.0, tib_step
    )

    # Parse parameter ranges
    bedtime_min, bedtime_max = parse_time_range(fixed_bedtime)
    alarm_min, alarm_max = parse_time_range(fixed_alarm_time)
    tib_min_fixed, tib_max_fixed = parse_tib_range(fixed_time_in_bed_hours)

    # Apply range constraints to candidates
    if alarm_min is not None and alarm_max is not None:
        alarm_candidates = alarm_candidates[
            (alarm_candidates >= alarm_min) & (alarm_candidates <= alarm_max)
        ]

    if tib_min_fixed is not None and tib_max_fixed is not None:
        tib_candidates = tib_candidates[
            (tib_candidates >= tib_min_fixed) & (tib_candidates <= tib_max_fixed)
        ]

    candidates = []

    # Optimize over free parameters with constraints applied to candidates
    for tib in tib_candidates:
        for at in alarm_candidates:
            bedtime = (at - int(tib * 3600)) % 86400

            # Check bedtime constraint if specified
            if bedtime_min is not None and bedtime_max is not None:
                if bedtime_min <= bedtime_max:
                    # Normal range (e.g., 22:00 - 23:00)
                    if not (bedtime_min <= bedtime <= bedtime_max):
                        continue
                else:
                    # Wraparound range (e.g., 23:00 - 02:00 crosses midnight)
                    if not (bedtime >= bedtime_min or bedtime <= bedtime_max):
                        continue

            q_bed, rel_bed = predict_with_reliability(
                bedtime, bed_x, bed_y, bed_w, bed_bw, circular=True
            )
            q_alarm, rel_alarm = predict_with_reliability(
                at, alarm_x, alarm_y, alarm_w, alarm_bw, circular=True
            )
            q_tib, rel_tib = predict_with_reliability(tib, tib_x, tib_y, tib_w, tib_bw)

            eff_bed = (
                (q_bed * rel_bed + global_baseline * GLOBAL_BIAS_DEFAULT)
                / (rel_bed + GLOBAL_BIAS_DEFAULT)
                if not np.isnan(q_bed)
                else global_baseline
            )
            eff_alarm = (
                (q_alarm * rel_alarm + global_baseline * GLOBAL_BIAS_DEFAULT)
                / (rel_alarm + GLOBAL_BIAS_DEFAULT)
                if not np.isnan(q_alarm)
                else global_baseline
            )
            eff_tib = (
                (q_tib * rel_tib + global_baseline * GLOBAL_BIAS_DEFAULT)
                / (rel_tib + GLOBAL_BIAS_DEFAULT)
                if not np.isnan(q_tib)
                else global_baseline
            )

            total_reliability = rel_bed + rel_alarm + rel_tib
            total_weight = total_reliability + GLOBAL_BIAS_DEFAULT
            score = (
                eff_bed * rel_bed
                + eff_alarm * rel_alarm
                + eff_tib * rel_tib
                + global_baseline * GLOBAL_BIAS_DEFAULT
            ) / total_weight

            candidates.append(
                {
                    "alarm_time": int(at),
                    "bedtime": int(bedtime),
                    "time_in_bed_hours": float(tib),
                    "predicted_quality": float(score),
                }
            )

    candidates.sort(key=lambda item: item["predicted_quality"], reverse=True)
    return candidates[: max(1, int(top_n))]


# Load and prepare the source data
def load_rows():
    rows = []
    with open(CSV_FILE, "r", encoding="utf-8-sig") as csvfile:
        reader = csv.DictReader(csvfile, delimiter=";")
        for row in reader:
            rows.append(row)

    for row in rows:
        row["Went to bed"] = yyyy_time_to_datetime(row.get("Went to bed", ""))
        row["Woke up"] = yyyy_time_to_datetime(row.get("Woke up", ""))
        row["Wake up window start"] = yy_time_to_datetime(
            row.get("Wake up window start", "")
        )
        row["Wake up window stop"] = yy_time_to_datetime(
            row.get("Wake up window stop", "")
        )

        row["Sleep Quality"] = (
            int(row["Sleep Quality"].rstrip("%")) if row.get("Sleep Quality") else None
        )
        row["Time in bed (seconds)"] = (
            int(row["Time in bed (seconds)"])
            if row.get("Time in bed (seconds)")
            else None
        )
        row["Time asleep (seconds)"] = (
            int(row["Time asleep (seconds)"])
            if row.get("Time asleep (seconds)")
            else None
        )
        row["Asleep after (seconds)"] = (
            int(row["Asleep after (seconds)"])
            if row.get("Asleep after (seconds)")
            else None
        )
        row["Snore time (seconds)"] = (
            int(row["Snore time (seconds)"])
            if row.get("Snore time (seconds)")
            else None
        )
        row["Steps"] = int(row["Steps"]) if row.get("Steps") else None
        row["Weather temperature (°C)"] = (
            int(row["Weather temperature (°C)"])
            if row.get("Weather temperature (°C)")
            else None
        )
        row["Alertness score"] = (
            int(row["Alertness score"].rstrip("%"))
            if row.get("Alertness score")
            else None
        )
        row["Alertness accuracy"] = (
            int(row["Alertness accuracy"].rstrip("%"))
            if row.get("Alertness accuracy")
            else None
        )

        row["Regularity"] = parse_float(row.get("Regularity", ""))
        row["Coughing (per hour)"] = parse_float(row.get("Coughing (per hour)", ""))
        row["Air Pressure (Pa)"] = parse_float(row.get("Air Pressure (Pa)", ""))
        row["Breathing disruptions (per hour)"] = parse_float(
            row.get("Breathing disruptions (per hour)", "")
        )
        row["Ambient noise (dB)"] = parse_float(row.get("Ambient noise (dB)", ""))
        row["Ambient light (lux)"] = parse_float(row.get("Ambient light (lux)", ""))
        row["Alertness reaction time (seconds)"] = parse_float(
            row.get("Alertness reaction time (seconds)", "")
        )
        row["Movements per hour"] = parse_float(row.get("Movements per hour", ""))

        did_snore = row.get("Did snore", "")
        row["Did snore"] = (
            None if did_snore == "" else (1 if did_snore == "true" else 0)
        )

        notes_value = row.get("Notes", "")
        row["Notes"] = [] if notes_value == "" else notes_value.split(":")

        for field in ("Weather type", "City"):
            if row.get(field, "") == "":
                row[field] = None

        if "Mood" in row:
            mood_text = row.get("Mood", "")
            if mood_text == "":
                row["Mood"] = None
            else:
                mood_mapping = {"Bad": 0, "OK": 1, "Good": 2}
                row["Mood"] = mood_mapping.get(mood_text, None)

    for index, row in enumerate(rows):
        row["Prev Sleep Quality"] = (
            rows[index - 1]["Sleep Quality"] if index > 0 else None
        )

    valid_woke = [row["Woke up"] for row in rows if row["Woke up"] is not None]
    latest_date = max(valid_woke) if valid_woke else None

    for row in rows:
        if latest_date is not None and row["Woke up"] is not None:
            row["Age (days)"] = (latest_date - row["Woke up"]).days
        else:
            row["Age (days)"] = None

    # HALF LIFE WEIGHT CALCULATION
    if HALF_LIFE_DAYS is None:
        for row in rows:
            row["Weight"] = 1.0
    elif HALF_LIFE_DAYS <= 0:
        print(
            "Warning: HALF_LIFE_DAYS must be positive. Using weight=1.0 for all rows."
        )
        for row in rows:
            row["Weight"] = 1.0
    else:
        LAMBDA = math.log(2) / HALF_LIFE_DAYS

        for row in rows:
            if row["Age (days)"] is None:
                print("Warning: Age (days) is None for a row. Setting weight to None.")
                row["Weight"] = None
            else:
                weight_temp = math.exp(-LAMBDA * row["Age (days)"])
                row["Weight"] = weight_temp
                if (weight_temp) == 0.0:
                    print(
                        f"Error with weight 0 for the day {row["Went to bed"]}. this may be a bug in the export from Sleepcycle; you may want to increase HALF_LIFE_DAYS."
                    )

    for row in rows:
        if row["Woke up"] is not None:
            row["Weekday"] = (row["Woke up"] - timedelta(days=1)).strftime("%A")
        else:
            row["Weekday"] = None

        if row["Went to bed"] is not None:
            row["Moon phase"] = compute_moon_phase(row["Went to bed"])
        else:
            row["Moon phase"] = None

        if row.get("Woke up") is not None:
            row["Sleep date"] = row["Woke up"].date()
        else:
            row["Sleep date"] = None

        if row["Went to bed"] is not None and row["Woke up"] is not None:
            if row["Went to bed"].date() == (row["Woke up"] - timedelta(days=1)).date():
                row["Went to bed"] = seconds_since_midnight(row["Went to bed"])
            else:
                row["Went to bed"] = seconds_since_midnight(row["Went to bed"]) + 86400
        else:
            row["Went to bed"] = None

        for field in ("Woke up", "Wake up window start", "Wake up window stop"):
            row[field] = seconds_since_midnight(row[field])

        row["Sleep drug"] = 1 if "Sleep drug" in row["Notes"] else 0
        row["Coffee"] = 1 if "Coffee" in row["Notes"] else 0
        row["Tea"] = 1 if "Tea" in row["Notes"] else 0

    global unique_weather_types, unique_cities, unique_notes
    unique_weather_types = sorted(
        {row["Weather type"] for row in rows if row["Weather type"] is not None}
    )
    unique_cities = sorted({row["City"] for row in rows if row["City"] is not None})
    unique_notes = sorted({note for row in rows for note in row["Notes"]})

    weekday_names = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    for row in rows:
        for note in unique_notes:
            row[f"Note {note}"] = 1 if note in row["Notes"] else 0
        for weather in unique_weather_types:
            row[f"Weather type {weather}"] = 1 if row["Weather type"] == weather else 0
        for city in unique_cities:
            row[f"City {city}"] = 1 if row["City"] == city else 0
        for weekday in weekday_names:
            row[f"Weekday {weekday}"] = 1 if row.get("Weekday") == weekday else 0

    day_seconds = 86400

    def circ_dist(a, b):
        d = abs(a - b)
        return min(d, day_seconds - d)

    alarm_times = []
    alarm_quality = []
    alarm_weights = []
    for row in rows:
        alarm_time = row["Wake up window stop"]
        quality = row["Sleep Quality"]
        weight = row["Weight"]
        if alarm_time is not None and quality is not None and weight is not None:
            alarm_times.append(alarm_time)
            alarm_quality.append(quality)
            alarm_weights.append(weight)

    alarm_times = np.array(alarm_times, dtype=float)
    alarm_quality = np.array(alarm_quality, dtype=float)
    alarm_weights = np.array(alarm_weights, dtype=float)

    def predict_alarm_quality(alarm_time):
        distances = np.array([circ_dist(alarm_time, value) for value in alarm_times])
        kernel = np.exp(-0.5 * (distances / BANDWIDTH_ALARM) ** 2)
        weighted = kernel * alarm_weights
        if weighted.sum() == 0:
            return None
        return np.sum(weighted * alarm_quality) / weighted.sum()

    no_alarm_values = [
        row["Sleep Quality"] * row["Weight"]
        for row in rows
        if row["Wake up window stop"] is None
        and row["Sleep Quality"] is not None
        and row["Weight"] is not None
    ]
    no_alarm_weights = [
        row["Weight"]
        for row in rows
        if row["Wake up window stop"] is None
        and row["Sleep Quality"] is not None
        and row["Weight"] is not None
    ]
    if no_alarm_values:
        no_alarm_mean = sum(no_alarm_values) / sum(no_alarm_weights)
    else:
        no_alarm_mean = np.mean(alarm_quality) if len(alarm_quality) > 0 else 0

    for row in rows:
        alarm_time = row["Wake up window stop"]
        row["Alarm set"] = 0 if alarm_time is None else 1
        row["Alarm_quality_prediction"] = (
            no_alarm_mean if alarm_time is None else predict_alarm_quality(alarm_time)
        )

    return rows


# Build analysis plots
def plot_all(rows):
    plots = []

    # sleep drug vs time to fall asleep
    sleep_drug_yes = [
        row["Asleep after (seconds)"] / 60
        for row in rows
        if row["Sleep drug"] == 1 and row["Asleep after (seconds)"] is not None
    ]
    sleep_drug_yes_weights = [
        row["Weight"]
        for row in rows
        if row["Sleep drug"] == 1
        and row["Asleep after (seconds)"] is not None
        and row["Weight"] is not None
    ]
    sleep_drug_no = [
        row["Asleep after (seconds)"] / 60
        for row in rows
        if row["Sleep drug"] == 0 and row["Asleep after (seconds)"] is not None
    ]
    sleep_drug_no_weights = [
        row["Weight"]
        for row in rows
        if row["Sleep drug"] == 0
        and row["Asleep after (seconds)"] is not None
        and row["Weight"] is not None
    ]
    plots.append(
        plot_weighted_boxplot(
            [sleep_drug_no, sleep_drug_yes],
            [sleep_drug_no_weights, sleep_drug_yes_weights],
            ["No sleep drug", "Sleep drug"],
            "Asleep after (minutes)",
            "Sleep drug vs time to fall asleep",
        )
    )

    # coffee vs time to fall asleep
    coffee_yes = [
        row["Asleep after (seconds)"] / 60
        for row in rows
        if row["Coffee"] == 1 and row["Asleep after (seconds)"] is not None
    ]
    coffee_yes_weights = [
        row["Weight"]
        for row in rows
        if row["Coffee"] == 1
        and row["Asleep after (seconds)"] is not None
        and row["Weight"] is not None
    ]
    coffee_no = [
        row["Asleep after (seconds)"] / 60
        for row in rows
        if row["Coffee"] == 0 and row["Asleep after (seconds)"] is not None
    ]
    coffee_no_weights = [
        row["Weight"]
        for row in rows
        if row["Coffee"] == 0
        and row["Asleep after (seconds)"] is not None
        and row["Weight"] is not None
    ]
    plots.append(
        plot_weighted_boxplot(
            [coffee_no, coffee_yes],
            [coffee_no_weights, coffee_yes_weights],
            ["No coffee", "Coffee"],
            "Asleep after (minutes)",
            "Coffee vs time to fall asleep",
        )
    )

    # tea vs time to fall asleep
    tea_yes = [
        row["Asleep after (seconds)"] / 60
        for row in rows
        if row["Tea"] == 1 and row["Asleep after (seconds)"] is not None
    ]
    tea_yes_weights = [
        row["Weight"]
        for row in rows
        if row["Tea"] == 1
        and row["Asleep after (seconds)"] is not None
        and row["Weight"] is not None
    ]
    tea_no = [
        row["Asleep after (seconds)"] / 60
        for row in rows
        if row["Tea"] == 0 and row["Asleep after (seconds)"] is not None
    ]
    tea_no_weights = [
        row["Weight"]
        for row in rows
        if row["Tea"] == 0
        and row["Asleep after (seconds)"] is not None
        and row["Weight"] is not None
    ]
    plots.append(
        plot_weighted_boxplot(
            [tea_no, tea_yes],
            [tea_no_weights, tea_yes_weights],
            ["No tea", "Tea"],
            "Asleep after (minutes)",
            "Tea vs time to fall asleep",
        )
    )

    # scatter plots
    plots.append(
        plot_weighted_scatter(
            [row["Sleep Quality"] for row in rows],
            [row["Alertness score"] for row in rows],
            [row["Weight"] for row in rows],
            "Sleep quality",
            "Alertness score",
            "Alertness vs Sleep quality",
        )
    )
    plots.append(
        plot_weighted_scatter(
            [row["Weather temperature (°C)"] for row in rows],
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Weather temperature (°C)",
            "Sleep quality",
            "Weather temperature vs Sleep quality",
        )
    )
    plots.append(
        plot_weighted_scatter(
            [row["Ambient noise (dB)"] for row in rows],
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Ambient noise (dB)",
            "Sleep quality",
            "Ambient noise vs Sleep quality",
        )
    )
    plots.append(
        plot_weighted_scatter(
            [row["Ambient light (lux)"] for row in rows],
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Ambient light (lux)",
            "Sleep quality",
            "Ambient light vs Sleep quality",
        )
    )

    # moon phase plots
    plots.append(
        plot_weighted_scatter(
            [row["Moon phase"] for row in rows],
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Moon phase",
            "Sleep quality",
            "Moon phase vs Sleep quality",
            postprocess_ax=configure_moon_phase_axis,
            circular=True,
            period=1.0,
        )
    )
    plots.append(
        plot_weighted_scatter(
            [row["Moon phase"] for row in rows],
            [row["Ambient light (lux)"] for row in rows],
            [row["Weight"] for row in rows],
            "Moon phase",
            "Ambient light (lux)",
            "Moon phase vs Ambient light",
            postprocess_ax=configure_moon_phase_axis,
            circular=True,
            period=1.0,
        )
    )

    plots.append(
        plot_weighted_scatter(
            seconds_to_hours([row["Time in bed (seconds)"] for row in rows]),
            [row["Alertness score"] for row in rows],
            [row["Weight"] for row in rows],
            "Time in bed (hours)",
            "Alertness score",
            "Alertness vs Time in bed",
        )
    )

    plots.append(
        plot_weighted_scatter(
            seconds_to_hours([row["Time asleep (seconds)"] for row in rows]),
            [row["Alertness score"] for row in rows],
            [row["Weight"] for row in rows],
            "Time asleep (hours)",
            "Alertness score",
            "Alertness vs Time asleep",
        )
    )

    plots.append(
        plot_weighted_scatter(
            [row["Prev Sleep Quality"] for row in rows],
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Sleep quality previous day",
            "Sleep quality",
            "Sleep inertia / carryover effect",
        )
    )

    plots.append(
        plot_weighted_scatter(
            [row["Regularity"] for row in rows],
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Regularity",
            "Sleep quality",
            "Sleep regularity vs Sleep quality",
        )
    )

    plots.append(
        plot_weighted_scatter(
            seconds_to_hours([row["Time in bed (seconds)"] for row in rows]),
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Time in bed (hours)",
            "Sleep quality",
            "Time in bed vs Sleep quality",
        )
    )
    plots.append(
        plot_reliability_line(
            seconds_to_hours([row["Time in bed (seconds)"] for row in rows]),
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Time in bed (hours)",
            "Sleep quality",
            "Time in bed vs Reliability",
        )
    )

    plots.append(
        plot_weighted_scatter(
            seconds_to_hours([row["Time asleep (seconds)"] for row in rows]),
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Time asleep (hours)",
            "Sleep quality",
            "Time asleep vs Sleep quality",
        )
    )

    plots.append(
        plot_weighted_scatter_time_of_day(
            [row["Went to bed"] for row in rows],
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Bedtime",
            "Sleep quality",
            "Bedtime vs Sleep quality",
        )
    )
    plots.append(
        plot_reliability_time_of_day(
            [row["Went to bed"] for row in rows],
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Bedtime",
            "Sleep quality",
            "Bedtime vs Reliability",
        )
    )

    plots.append(
        plot_weighted_scatter_time_of_day(
            [row["Went to bed"] for row in rows],
            seconds_to_minutes([row["Asleep after (seconds)"] for row in rows]),
            [row["Weight"] for row in rows],
            "Bedtime",
            "Time to fall asleep (minutes)",
            "Bedtime vs Time to fall asleep",
        )
    )

    plots.append(plot_alarm_time(rows))
    plots.append(
        plot_reliability_time_of_day(
            [row["Wake up window stop"] for row in rows],
            [row["Sleep Quality"] for row in rows],
            [row["Weight"] for row in rows],
            "Alarm time",
            "Sleep quality",
            "Alarm time vs Reliability",
        )
    )

    # airpressure vs sleep quality
    pressure = [
        row["Air Pressure (Pa)"]
        for row in rows
        if row["Air Pressure (Pa)"] is not None
        and row["Sleep Quality"] is not None
        and row["Weight"] is not None
    ]
    quality = [
        row["Sleep Quality"]
        for row in rows
        if row["Air Pressure (Pa)"] is not None
        and row["Sleep Quality"] is not None
        and row["Weight"] is not None
    ]
    pressure_weights = [
        row["Weight"]
        for row in rows
        if row["Air Pressure (Pa)"] is not None
        and row["Sleep Quality"] is not None
        and row["Weight"] is not None
    ]
    plots.append(
        plot_weighted_scatter(
            pressure,
            quality,
            pressure_weights,
            "Air pressure (Pa)",
            "Sleep quality",
            "Air pressure vs Sleep quality",
            bandwidth=BANDWIDTH_PRESSURE,
        )
    )

    # mood vs sleep quality
    mood_bad = [
        row["Sleep Quality"]
        for row in rows
        if row.get("Mood") == 0 and row["Sleep Quality"] is not None
    ]
    mood_bad_weights = [
        row["Weight"]
        for row in rows
        if row.get("Mood") == 0
        and row["Sleep Quality"] is not None
        and row["Weight"] is not None
    ]
    mood_ok = [
        row["Sleep Quality"]
        for row in rows
        if row.get("Mood") == 1 and row["Sleep Quality"] is not None
    ]
    mood_ok_weights = [
        row["Weight"]
        for row in rows
        if row.get("Mood") == 1
        and row["Sleep Quality"] is not None
        and row["Weight"] is not None
    ]
    mood_good = [
        row["Sleep Quality"]
        for row in rows
        if row.get("Mood") == 2 and row["Sleep Quality"] is not None
    ]
    mood_good_weights = [
        row["Weight"]
        for row in rows
        if row.get("Mood") == 2
        and row["Sleep Quality"] is not None
        and row["Weight"] is not None
    ]
    plots.append(
        plot_weighted_boxplot(
            [mood_bad, mood_ok, mood_good],
            [mood_bad_weights, mood_ok_weights, mood_good_weights],
            ["Bad", "OK", "Good"],
            "Sleep quality",
            "Mood vs Sleep quality",
        )
    )

    data = [
        [
            r["Sleep Quality"]
            for r in rows
            if r["Alarm set"] == 0 and r["Sleep Quality"] is not None
        ],
        [
            r["Sleep Quality"]
            for r in rows
            if r["Alarm set"] == 1 and r["Sleep Quality"] is not None
        ],
    ]
    weights = [
        [
            r["Weight"]
            for r in rows
            if r["Alarm set"] == 0
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
        [
            r["Weight"]
            for r in rows
            if r["Alarm set"] == 1
            and r["Sleep Quality"] is not None
            and r["Weight"] is not None
        ],
    ]
    plots.append(
        plot_weighted_boxplot(
            data,
            weights,
            ["No alarm", "Alarm set"],
            "Sleep quality",
            "Sleep quality vs alarm set",
        )
    )

    plots.append(plot_sleep_quality_change_points(rows))

    return plots


def plot_sleep_quality_change_points(rows):

    # Configuration

    MIN_OBSERVATIONS = 20
    MAX_INTERPOLATION_GAP = 2

    ESST_WINDOWS = [14, 30, 60]
    RULSIF_WINDOWS = [3, 7, 14]

    RULSIF_N_WINDOWS = 10
    BOCPD_RUN_LENGTH = 30
    TREND_WINDOW = 21

    # Noise reduction
    SCORE_SMOOTHING = 2
    MIN_PEAK_PROMINENCE = 20
    MIN_PEAK_DISTANCE = 14

    CONSENSUS_TOLERANCE = 7
    MIN_DETECTORS = 2

    # Date axis: one labelled tick every 7 days
    DATE_TICK_INTERVAL = 7

    # Extract data: preserve original input interface

    data = [
        (row["Sleep date"], float(row["Sleep Quality"]))
        for row in rows
        if row.get("Sleep date") is not None
        and row.get("Sleep Quality") is not None
        and np.isfinite(float(row["Sleep Quality"]))
    ]

    if len(data) < MIN_OBSERVATIONS:
        return None

    data.sort(key=lambda x: x[0])

    # Aggregate multiple observations on the same date.
    daily = {}

    for date, value in data:
        day = date.date() if isinstance(date, dt.datetime) else date
        daily.setdefault(day, []).append(value)

    daily = {date: float(np.mean(values)) for date, values in daily.items()}

    observed_dates = sorted(daily)

    start_date = observed_dates[0]
    end_date = observed_dates[-1]

    dates = [
        start_date + dt.timedelta(days=i)
        for i in range((end_date - start_date).days + 1)
    ]

    daily_values = np.full(len(dates), np.nan)

    date_to_index = {date: i for i, date in enumerate(dates)}

    for date, value in daily.items():
        daily_values[date_to_index[date]] = value

    # Interpolate only gaps of at most two days

    signal = daily_values.copy()

    missing_indices = np.where(~np.isfinite(signal))[0]

    if len(missing_indices):
        groups = np.split(
            missing_indices,
            np.where(np.diff(missing_indices) != 1)[0] + 1,
        )

        for group in groups:
            if len(group) > MAX_INTERPOLATION_GAP:
                continue

            start = group[0] - 1
            end = group[-1] + 1

            if (
                start >= 0
                and end < len(signal)
                and np.isfinite(signal[start])
                and np.isfinite(signal[end])
            ):
                signal[group] = np.interp(
                    group,
                    [start, end],
                    [signal[start], signal[end]],
                )

    # Split into continuous segments

    valid_indices = np.where(np.isfinite(signal))[0]

    if not len(valid_indices):
        return None

    groups = np.split(
        valid_indices,
        np.where(np.diff(valid_indices) != 1)[0] + 1,
    )

    segments = [group for group in groups if len(group) >= MIN_OBSERVATIONS]

    if not segments:
        return None

    # Initialize score arrays

    detector_scores = {
        "RuLSIF": np.full(len(signal), np.nan),
        "ESST": np.full(len(signal), np.nan),
        "BOCPD": np.full(len(signal), np.nan),
        "Trend": np.full(len(signal), np.nan),
    }

    rolling_mean = {window: np.full(len(signal), np.nan) for window in [7, 14, 30]}

    rolling_std = {window: np.full(len(signal), np.nan) for window in [7, 14, 30]}

    def insert_scores(target, indices, scores):
        scores = np.asarray(scores, dtype=float).squeeze()

        if scores.ndim != 1 or len(scores) == 0:
            return

        if len(scores) == len(indices):
            target[indices] = scores
        elif len(scores) < len(indices):
            target[indices[-len(scores) :]] = scores
        else:
            print(
                "Warning: Detector returned more scores than "
                "there are observations. Scores were skipped."
            )

    # Run change detectors

    for indices in segments:
        segment = signal[indices]
        n = len(segment)

        # RuLSIF: distribution changes
        for window in RULSIF_WINDOWS:
            if n < max(3 * window, 30):
                continue

            scale = max(float(np.std(segment)), 1.0)

            x = np.arange(n)
            signal_rulsif = segment + (np.sin(x * 1.618) * scale * 1e-4)

            try:
                detector = RuLSIF(
                    window_length=window,
                    n_windows=RULSIF_N_WINDOWS,
                    alpha=0.01,
                    symmetric=True,
                    scoring_step=1,
                    parallel=False,
                )

                scores = detector.transform(signal_rulsif)

                insert_scores(
                    detector_scores["RuLSIF"],
                    indices,
                    scores,
                )

            except Exception as exc:
                print(f"Warning: RuLSIF failed: {exc}")

        # ESST: temporal structure changes
        for window in ESST_WINDOWS:
            if n < 3 * window:
                continue

            try:
                detector = ESST(
                    window_length=window,
                    rank=5,
                    method="rsvd",
                    scoring_step=1,
                    scale=True,
                    mitigate_offset=False,
                )

                scores = detector.transform(segment)

                insert_scores(
                    detector_scores["ESST"],
                    indices,
                    scores,
                )

            except Exception as exc:
                print(f"Warning: ESST failed: {exc}")

        # BOCPD: probabilistic changes
        if n >= BOCPD_RUN_LENGTH:
            try:
                detector = BOCPD(
                    run_length=BOCPD_RUN_LENGTH,
                    change_length_threshold=3,
                )

                scores = detector.transform(segment)

                insert_scores(
                    detector_scores["BOCPD"],
                    indices,
                    scores,
                )

            except Exception as exc:
                print(f"Warning: BOCPD failed: {exc}")

        # Piecewise-linear trend changes
        if n >= 2 * TREND_WINDOW:
            trend = np.zeros(n)

            for i in range(TREND_WINDOW, n - TREND_WINDOW):
                before = segment[i - TREND_WINDOW : i]
                after = segment[i : i + TREND_WINDOW]

                x_before = np.arange(TREND_WINDOW)
                x_after = np.arange(TREND_WINDOW)

                combined = np.concatenate([before, after])
                x_combined = np.arange(2 * TREND_WINDOW)

                one_fit = np.polyfit(x_combined, combined, 1)

                one_error = np.sum((combined - np.polyval(one_fit, x_combined)) ** 2)

                fit_before = np.polyfit(x_before, before, 1)

                fit_after = np.polyfit(x_after, after, 1)

                two_error = np.sum(
                    (before - np.polyval(fit_before, x_before)) ** 2
                ) + np.sum((after - np.polyval(fit_after, x_after)) ** 2)

                trend[i] = max(
                    0.0,
                    (one_error - two_error) / max(one_error, 1e-10),
                )

            detector_scores["Trend"][indices] = gaussian_filter1d(trend, sigma=2)

        # Rolling statistics, calculated within each segment
        for window in [7, 14, 30]:
            half = window // 2

            for local_i, global_i in enumerate(indices):
                start = max(0, local_i - half)
                end = min(n, local_i + half + 1)

                local = segment[start:end]

                if len(local) < 3:
                    continue

                rolling_mean[window][global_i] = np.mean(local)
                rolling_std[window][global_i] = np.std(local)

    # Normalize detector scores

    normalized_scores = {}

    for name, scores in detector_scores.items():
        scores = np.asarray(scores, dtype=float)

        if name == "BOCPD":
            normalized_scores[name] = np.clip(scores, 0, 1) * 100
            continue

        positive = scores[np.isfinite(scores) & (scores > 0)]

        if len(positive) == 0:
            normalized_scores[name] = np.zeros(len(scores))
            continue

        scale = np.percentile(positive, 99)

        if scale <= 0:
            normalized_scores[name] = np.zeros(len(scores))
        else:
            normalized_scores[name] = np.clip(
                scores / scale * 100,
                0,
                100,
            )

    # Find significant peaks

    detections = []

    for name, scores in normalized_scores.items():
        for indices in segments:
            segment_scores = scores[indices]

            if not np.any(np.isfinite(segment_scores)):
                continue

            smoothed = gaussian_filter1d(
                np.nan_to_num(segment_scores, nan=0.0),
                sigma=SCORE_SMOOTHING,
            )

            peaks, properties = find_peaks(
                smoothed,
                prominence=MIN_PEAK_PROMINENCE,
                distance=MIN_PEAK_DISTANCE,
            )

            for peak in peaks:
                detections.append(
                    {
                        "index": int(indices[peak]),
                        "detector": name,
                        "score": float(smoothed[peak]),
                    }
                )

    detections.sort(key=lambda item: item["index"])

    # Group nearby detections and require consensus

    groups = []

    for detection in detections:
        if (
            not groups
            or detection["index"] - groups[-1][-1]["index"] > CONSENSUS_TOLERANCE
        ):
            groups.append([detection])
        else:
            groups[-1].append(detection)

    change_points = []

    for group in groups:
        detector_names = {item["detector"] for item in group}

        if len(detector_names) < MIN_DETECTORS:
            continue

        strongest = max(
            group,
            key=lambda item: item["score"],
        )

        index = strongest["index"]

        change_points.append(
            {
                "index": index,
                "date": dates[index],
                "detectors": sorted(detector_names),
            }
        )

    # Plot: three subplots

    BASE_ENTRIES = 700
    BASE_WIDTH = FIG_SIZE * 1.5
    BASE_HEIGHT = FIG_SIZE * 1.3

    # make the figure wider if there are many dates, to avoid overlapping x-axis labels
    figure_width = BASE_WIDTH * max(1, len(dates) / BASE_ENTRIES)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(figure_width, BASE_HEIGHT),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1.5, 1]},
    )

    ax_quality, ax_scores, ax_std = axes

    # 1. Sleep quality
    ax_quality.plot(
        dates,
        daily_values,
        color="black",
        marker=".",
        markersize=3,
        linewidth=1,
        alpha=0.7,
        label="Sleep quality",
    )

    for window in [7, 14, 30]:
        ax_quality.plot(
            dates,
            rolling_mean[window],
            linewidth=1.3,
            label=f"{window}-day rolling mean",
        )

    for change in change_points:
        date = change["date"]

        ax_quality.axvline(
            date,
            color="red",
            linestyle="--",
            alpha=0.65,
            linewidth=1,
        )

        ax_quality.annotate(
            date.strftime("%Y-%m-%d"),
            xy=(date, 0.98),
            xycoords=("data", "axes fraction"),
            xytext=(3, -3),
            textcoords="offset points",
            rotation=90,
            fontsize=8,
            color="red",
            va="top",
            ha="left",
        )

    ax_quality.set_title("Sleep quality and candidate change points")
    ax_quality.set_ylabel("Sleep quality")
    ax_quality.legend(loc="best", fontsize=8)
    ax_quality.grid(alpha=0.2)

    # 2. All change detector scores, including Trend
    for name, scores in normalized_scores.items():
        ax_scores.plot(
            dates,
            scores,
            linewidth=1,
            label=name,
        )

    ax_scores.set_title("Change detector scores (normalized)")
    ax_scores.set_ylabel("Score (0-100)")
    ax_scores.set_ylim(bottom=0)
    ax_scores.legend(loc="upper right", ncol=2, fontsize=8)
    ax_scores.grid(alpha=0.2)

    # 3. Rolling variability
    for window in [7, 14, 30]:
        ax_std.plot(
            dates,
            rolling_std[window],
            linewidth=1.2,
            label=f"{window}-day rolling SD",
        )

    ax_std.set_title("Rolling variability")
    ax_std.set_ylabel("Standard deviation")
    ax_std.set_xlabel("Sleep date")
    ax_std.legend(loc="best", fontsize=8)
    ax_std.grid(alpha=0.2)

    # Dense calendar date labels on every subplot

    locator = mdates.DayLocator(interval=DATE_TICK_INTERVAL)

    formatter = mdates.DateFormatter("%d %b %Y")

    for ax in axes:
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)

        ax.tick_params(
            axis="x",
            labelrotation=60,
            labelbottom=True,
            labelsize=8,
        )

    fig.tight_layout()

    # Write change-point candidates and classifications to output.txt
    change_point_lines = [f"Sleep-quality change-point candidates (classification window: {WINDOW_DAYS_CLASSIFYY} days):"]

    if not change_points:
        change_point_lines.append("No consensus change points found.")
    else:
        candidate_dates = [change["date"] for change in change_points]
        classification_results = classify_change_points(rows, candidate_dates)

        classifications_by_date = {
            result["date"]: result for result in classification_results
        }

        for change in change_points:
            date = change["date"]
            detectors = ", ".join(change["detectors"])
            result = classifications_by_date[date]

            if result["classification"] == "Insufficient data":
                classification_text = "Insufficient data"
            else:
                classification_text = (
                    f"{result['classification']} "
                    f"(Sleep quality: {result['quality_change']:+.2f}, "
                    f"Variation: {result['variation_change']:+.2f})"
                )

            change_point_lines.append(
                f"{date}: {classification_text} | Detectors: {detectors}"
            )

    write_output(change_point_lines)

    return save_plot("Sleep Quality Change Points")


def classify_change_points(
    rows,
    change_points,
    window_days=WINDOW_DAYS_CLASSIFYY,
    min_quality_change=1.0,
    min_variation_change=1.0,
):

    data = []

    for row in rows:
        if row.get("Sleep date") is None or row.get("Sleep Quality") is None:
            continue

        date = row["Sleep date"]
        if isinstance(date, str):
            date = datetime.fromisoformat(date).date()
        elif isinstance(date, datetime):
            date = date.date()

        quality = float(row["Sleep Quality"])

        if np.isfinite(quality):
            data.append((date, quality))

    results = []

    for change_point in change_points:
        if isinstance(change_point, datetime):
            change_point = change_point.date()

        before = [
            quality
            for date, quality in data
            if change_point - timedelta(days=window_days) <= date < change_point
        ]

        after = [
            quality
            for date, quality in data
            if change_point <= date < change_point + timedelta(days=window_days)
        ]

        if len(before) < 5 or len(after) < 5:
            results.append(
                {
                    "date": change_point,
                    "classification": "Insufficient data",
                }
            )
            continue

        mean_before = np.mean(before)
        mean_after = np.mean(after)

        std_before = np.std(before, ddof=1)
        std_after = np.std(after, ddof=1)

        quality_change = mean_after - mean_before
        variation_change = std_after - std_before

        quality_better = quality_change > min_quality_change
        quality_worse = quality_change < -min_quality_change

        variation_better = variation_change < -min_variation_change
        variation_worse = variation_change > min_variation_change

        if quality_better and variation_better:
            classification = "GOOD"
        elif quality_worse and variation_worse:
            classification = "BAD"
        elif not (
            quality_better or quality_worse or variation_better or variation_worse
        ):
            classification = "NEUTRAL"
        else:
            classification = "MIXED"

        results.append(
            {
                "date": change_point,
                "classification": classification,
                "quality_before": mean_before,
                "quality_after": mean_after,
                "quality_change": quality_change,
                "variation_before": std_before,
                "variation_after": std_after,
                "variation_change": variation_change,
            }
        )

    return results


# Write the text report
def clear_output(filename="output.txt"):
    ensure_output_dir()
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", encoding="utf-8"):
        pass
    return path


def write_output(lines, filename="output.txt"):
    ensure_output_dir()
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "a", encoding="utf-8") as file:
        if file.tell():
            file.write("\n")
        file.write("\n".join(lines).strip("\n") + "\n")
    return path


def run_analysis_prints(rows):
    factor_list = [
        "Went to bed",
        "Time in bed (seconds)",
        "Regularity",
        "Regularity",
        "Steps",
        "Weather temperature (°C)",
        "Air Pressure (Pa)",
        "Ambient noise (dB)",
        "Ambient light (lux)",
        "Wake up window stop",
    ]
    factor_list += [f"Note {note}" for note in unique_notes]
    factor_list += [f"Weather type {weather}" for weather in unique_weather_types]
    factor_list += [f"City {city}" for city in unique_cities]

    factor_list_notes = [f"Note {note}" for note in unique_notes]
    factor_list_weather = [
        f"Weather type {weather}" for weather in unique_weather_types
    ]
    factor_list_cities = [f"City {city}" for city in unique_cities]

    # notes
    correlation_results_notes = {}
    for factor in factor_list_notes:
        rho, p_value = weighted_partial_correlation(
            rows=rows,
            factor=factor,
            result="Sleep Quality",
            control_columns=CONTROL_COLUMNS,
        )
        correlation_results_notes[factor] = (rho, p_value)
    correlation_results_notes = {
        k: v for k, v in correlation_results_notes.items() if v is not None
    }

    # weather
    correlation_results_weather = {}
    for factor in factor_list_weather:
        rho, p_value = weighted_partial_correlation(
            rows=rows,
            factor=factor,
            result="Sleep Quality",
            control_columns=CONTROL_COLUMNS,
        )
        correlation_results_weather[factor] = (rho, p_value)
    correlation_results_weather = {
        k: v for k, v in correlation_results_weather.items() if v is not None
    }

    # cities
    correlation_results_cities = {}
    for factor in factor_list_cities:
        rho, p_value = weighted_partial_correlation(
            rows=rows,
            factor=factor,
            result="Sleep Quality",
            control_columns=CONTROL_COLUMNS,
        )
        correlation_results_cities[factor] = (rho, p_value)
    correlation_results_cities = {
        k: v for k, v in correlation_results_cities.items() if v is not None
    }

    sleep_quality = np.array(
        [row["Sleep Quality"] for row in rows if row["Sleep Quality"] is not None]
    )
    sigma_Y = np.std(sleep_quality, ddof=1) if len(sleep_quality) > 1 else 0

    expected_effects_notes = {}
    for factor, (r, p_value) in correlation_results_notes.items():
        factor_values = np.array(
            [row[factor] for row in rows if row[factor] is not None]
        )
        p = np.mean(factor_values) if len(factor_values) > 0 else 0
        if p in (0, 1):
            expected_effects_notes[factor] = (0, p_value)
        else:
            delta = r * sigma_Y / np.sqrt(p * (1 - p))
            expected_effects_notes[factor] = (delta, p_value)
    expected_effects_notes = sorted(
        expected_effects_notes.items(), key=lambda item: item[1][0], reverse=True
    )

    lines = []
    lines.append("Expected effects of weekdays:")
    for weekday in [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]:
        factor = f"Weekday {weekday}"
        factor_values = np.array(
            [row[factor] for row in rows if row.get(factor) is not None], dtype=float
        )
        if len(factor_values) == 0:
            effect = 0.0
        else:
            p = float(np.mean(factor_values))
            if p in (0.0, 1.0):
                effect = 0.0
            else:
                corr_result = weighted_partial_correlation(
                    rows=rows,
                    factor=factor,
                    result="Sleep Quality",
                    control_columns=CONTROL_COLUMNS,
                )

                if corr_result is None:
                    effect = 0.0
                    p_value = None
                else:
                    rho, p_value = corr_result

                    effect = (
                        0.0
                        if corr_result[0] is None
                        else corr_result[0] * sigma_Y / np.sqrt(p * (1.0 - p))
                    )
        lines.append(f"{weekday} -> {int(effect.round()):+} % (p = {p_value:.4f})")

    lines.append("\nExpected effects of Notes:")
    for key, (effect, p_value) in expected_effects_notes:
        lines.append(f"{key} -> {int(effect.round()):+} % (p = {p_value:.4f})")

    # weather
    expected_effects_weather = {}
    for factor, (r, p_value) in correlation_results_weather.items():
        factor_values = np.array(
            [row[factor] for row in rows if row[factor] is not None]
        )
        p = np.mean(factor_values) if len(factor_values) > 0 else 0
        if p in (0, 1):
            expected_effects_weather[factor] = 0
        else:
            delta = r * sigma_Y / np.sqrt(p * (1 - p))
            expected_effects_weather[factor] = (delta, p_value)
    expected_effects_weather = sorted(
        expected_effects_weather.items(), key=lambda item: item[1][0], reverse=True
    )

    lines.append("\nExpected effects of Weather types:")
    for key, (effect, p_value) in expected_effects_weather:
        lines.append(f"{key} -> {int(effect.round()):+} % (p = {p_value:.4f})")

    # cities
    expected_effects_cities = {}
    for factor, (r, p_value) in correlation_results_cities.items():
        factor_values = np.array(
            [row[factor] for row in rows if row[factor] is not None]
        )
        p = np.mean(factor_values) if len(factor_values) > 0 else 0
        if p in (0, 1):
            expected_effects_cities[factor] = 0
        else:
            delta = r * sigma_Y / np.sqrt(p * (1 - p))
            expected_effects_cities[factor] = (delta, p_value)
    expected_effects_cities = sorted(
        expected_effects_cities.items(), key=lambda item: item[1][0], reverse=True
    )

    lines.append("\nExpected effects of Cities:")
    for key, (effect, p_value) in expected_effects_cities:
        lines.append(f"{key} -> {int(effect.round()):+} % (p = {p_value:.4f})")

    # Compute top sleep goals (bedtime, alarm, time in bed)
    best_goals = compute_best_sleep_goal(rows, top_n=TOP_N_SLEEP_GOAL_CADIDATES)
    if best_goals:
        lines.append(
            f"\nTop {TOP_N_SLEEP_GOAL_CADIDATES} sleep goals (maximize expected sleep quality):"
        )
        for index, best in enumerate(best_goals, start=1):
            lines.append(
                f"{index}. Bedtime: {format_seconds_to_24h_label(best['bedtime'])}"
            )
            lines.append(f"   Alarm: {format_seconds_to_24h_label(best['alarm_time'])}")
            tib_h = int(best["time_in_bed_hours"])
            tib_min = int(round((best["time_in_bed_hours"] - tib_h) * 60))
            # Avoid showing 60 minutes (e.g., 11h 60m) — carry into hours
            if tib_min >= 60:
                tib_h += tib_min // 60
                tib_min = tib_min % 60
            lines.append(f"   Time in bed: {tib_h}h {tib_min}m")
            lines.append(
                f"   Predicted sleep quality: {best['predicted_quality']:.2f} %"
            )

    # Compute constrained sleep goals if any fixed parameters are set
    if (
        FIXED_BEDTIME is not None
        or FIXED_ALARM_TIME is not None
        or FIXED_TIME_IN_BED_HOURS is not None
    ):
        best_constrained_goals = compute_best_sleep_goal(
            rows,
            fixed_bedtime=FIXED_BEDTIME,
            fixed_alarm_time=FIXED_ALARM_TIME,
            fixed_time_in_bed_hours=FIXED_TIME_IN_BED_HOURS,
            top_n=TOP_N_SLEEP_GOAL_CADIDATES,
        )
        if best_constrained_goals:
            lines.append(
                f"\nTop {TOP_N_SLEEP_GOAL_CADIDATES} sleep goals (with constraints):"
            )
            for index, best_constrained in enumerate(best_constrained_goals, start=1):
                # Format bedtime with constraint info
                bedtime_min, bedtime_max = parse_time_range(FIXED_BEDTIME)
                if FIXED_BEDTIME is not None:
                    if bedtime_min == bedtime_max:
                        lines.append(
                            f"{index}. Bedtime: {format_seconds_to_24h_label(best_constrained['bedtime'])} (fixed to {format_seconds_to_24h_label(bedtime_min)})"
                        )
                    else:
                        lines.append(
                            f"{index}. Bedtime: {format_seconds_to_24h_label(best_constrained['bedtime'])} (range {format_seconds_to_24h_label(bedtime_min)} - {format_seconds_to_24h_label(bedtime_max)})"
                        )
                else:
                    lines.append(
                        f"{index}. Bedtime: {format_seconds_to_24h_label(best_constrained['bedtime'])}"
                    )

                # Format alarm with constraint info
                alarm_min, alarm_max = parse_time_range(FIXED_ALARM_TIME)
                if FIXED_ALARM_TIME is not None:
                    if alarm_min == alarm_max:
                        lines.append(
                            f"   Alarm: {format_seconds_to_24h_label(best_constrained['alarm_time'])} (fixed to {format_seconds_to_24h_label(alarm_min)})"
                        )
                    else:
                        lines.append(
                            f"   Alarm: {format_seconds_to_24h_label(best_constrained['alarm_time'])} (range {format_seconds_to_24h_label(alarm_min)} - {format_seconds_to_24h_label(alarm_max)})"
                        )
                else:
                    lines.append(
                        f"   Alarm: {format_seconds_to_24h_label(best_constrained['alarm_time'])}"
                    )

                # Format time in bed with constraint info
                tib_h = int(best_constrained["time_in_bed_hours"])
                tib_min = int(
                    round((best_constrained["time_in_bed_hours"] - tib_h) * 60)
                )
                if tib_min >= 60:
                    tib_h += tib_min // 60
                    tib_min = tib_min % 60

                tib_min_fixed, tib_max_fixed = parse_tib_range(FIXED_TIME_IN_BED_HOURS)
                if FIXED_TIME_IN_BED_HOURS is not None:
                    if tib_min_fixed == tib_max_fixed:
                        lines.append(
                            f"   Time in bed: {tib_h}h {tib_min}m (fixed to {tib_min_fixed:.1f}h)"
                        )
                    else:
                        lines.append(
                            f"   Time in bed: {tib_h}h {tib_min}m (range {tib_min_fixed:.1f}h - {tib_max_fixed:.1f}h)"
                        )
                else:
                    lines.append(f"   Time in bed: {tib_h}h {tib_min}m")

                lines.append(
                    f"   Predicted sleep quality: {best_constrained['predicted_quality']:.2f} %"
                )

    text_path = write_output(lines)
    print(f"Saved output to {text_path}")


if __name__ == "__main__":
    ensure_output_dir()
    clear_output()
    rows = load_rows()
    created = plot_all(rows)
    run_analysis_prints(rows)
    print(f"Saved {len([p for p in created if p])} plot files to {OUTPUT_DIR}")
