"""Thermal-only screening for the two single-phase, parallel-CHP demonstrations.

Hours are 0-based, contiguous 1 h means. Powers are kW. Temperatures are
degrees C on input and K inside the log. No helper authorizes commercial use.
"""
import math
from numbers import Real
from itertools import zip_longest

HOURS = 8760
EPS_KW = 1e-7
INPUTS = ('Flow Rate (kg/s)', 'Inlet Temp (°C)', 'Outlet Temp (°C)')
OUTPUTS = ('Electricity Output (kW)', 'Heat Output (kW)')


def _number(x):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError('Expected finite real number')
    return float(x)


def limits(flow, hot, cold, ambient=20.0):
    """Available heat and reversible power from cooling a single water stream."""
    flow, hot, cold, ambient = map(_number, (flow, hot, cold, ambient))
    if not (flow >= 0 and hot >= cold >= ambient > -273.15):
        raise ValueError('Require flow >= 0 and hot >= cold >= ambient > absolute zero')
    dt = hot - cold
    heat = _number(flow * 4.18 * dt)
    work = _number(flow * 4.18 * (dt - (ambient + 273.15)
                                  * math.log1p(dt / (cold + 273.15))))
    if work < -EPS_KW or work > heat + EPS_KW:
        raise ValueError('Invalid work limit')
    return heat, max(0.0, work)


def check_output(flow, hot, cold, gross, heat, ambient=20.0, *, parallel=False):
    """Reject rather than repair invalid raw values. Gross excludes pump loads."""
    q, w = limits(flow, hot, cold, ambient)
    gross, heat = map(_number, (gross, heat))
    if min(gross, heat) < 0:
        raise ValueError('Negative product power')
    if gross > w + EPS_KW:
        raise ValueError(f'Gross {gross:.6f} kW exceeds exergy {w:.6f} kW')
    if gross + heat > q + EPS_KW:
        raise ValueError('Electricity and heat exceed source heat')
    if parallel and q and gross > (1 - heat / q) * w + EPS_KW:
        raise ValueError('Gross exceeds the parallel power branch limit')
    return gross, heat


def _sigmoid(x):
    z = math.exp(-abs(_number(x)))
    return (1 if x >= 0 else z) / (1 + z)


def decode(flow, hot, cold, utilization_logit, heat_share_logit):
    """Map two *dimensionless logits* to gross kW and heat kW. Never pass raw kW."""
    q, w = limits(flow, hot, cold)
    f = _sigmoid(heat_share_logit)
    gross = (1 - f) * w * _sigmoid(utilization_logit)
    return check_output(flow, hot, cold, gross, f * q, parallel=True)


def encode(flow, hot, cold, gross, heat):
    """Only feasible, strictly interior parallel examples can be training data."""
    gross, heat = check_output(flow, hot, cold, gross, heat, parallel=True)
    q, w = limits(flow, hot, cold)
    if not (0 < heat < q and w > 0):
        raise ValueError('Need interior CHP training labels')
    f = heat / q
    eta = gross / ((1 - f) * w)
    if not 0 < eta < 1:
        raise ValueError('Need interior branch efficiency')
    return math.log(eta / (1 - eta)), math.log(f / (1 - f))


def map_pairs(fn, features, targets):
    """Pair by position, preserving randomized order in each split."""
    out = []
    for i, (x, y) in enumerate(zip_longest(features, targets)):
        if x is None or y is None:
            raise ValueError('Feature/target length mismatch')
        try:
            out.append(fn(*x, *y))
        except ValueError as exc:
            raise ValueError(f'Sample {i}: {exc}') from exc
    if not out:
        raise ValueError('Empty pairs')
    return out


def training_pairs(features, labels):
    """Convert kW labels to dimensionless targets before fitting any scaler."""
    if not features.index.equals(labels.index):
        raise ValueError('Feature and target indices disagree')
    return map_pairs(encode, features[list(INPUTS)].values, labels[list(OUTPUTS)].values)


def prediction_kw(features, logits):
    """Decode a batch of new model outputs in the exact order of model inputs."""
    return map_pairs(decode, features[list(INPUTS)].values, logits)


def annual_kwh(hours, average_kw):
    """Non-leap years only. Reject gaps and all implicit data filling."""
    def energy():
        for index, (hour, kw) in enumerate(zip_longest(hours, average_kw)):
            if _number(hour) != index or _number(kw) < 0:
                raise ValueError('Require consecutive 0-based hours and nonnegative kW')
            yield float(kw) * 1.0
    hours, average_kw = list(hours), list(average_kw)
    years, remainder = divmod(len(hours), HOURS)
    if not years or remainder or len(average_kw) != len(hours):
        raise ValueError('Need aligned complete 8,760-hour years')
    return math.fsum(energy()) / years


def evaluate_chp(rows, *, lifetime, rate, capex, opex, electric_cost_share):
    """Rows: hour, kg/s, hot C, cold C, gross kW, delivered heat kW, auxiliaries kW.

    Fixed representative annual output and O&M recur at year-end. Cost split
    must be explicitly specified. Imported electricity needs a separate ledger.
    """
    if not isinstance(lifetime, int) or isinstance(lifetime, bool) or lifetime < 1:
        raise ValueError('Invalid project years')
    rate, capex, opex, share = map(_number, (rate, capex, opex, electric_cost_share))
    if min(rate, capex, opex) < 0 or not 0 <= share <= 1:
        raise ValueError('Invalid costs, discount rate, or electricity share')
    time, gross_kw, net_kw, heat_kw = [], [], [], []
    for hour, flow, hot, cold, gross, heat, aux in rows:
        gross, heat = check_output(flow, hot, cold, gross, heat, parallel=True)
        aux = _number(aux)
        if not 0 <= aux <= gross:
            raise ValueError('Invalid auxiliary load or net import')
        time.append(hour)
        gross_kw.append(gross)
        net_kw.append(gross - aux)
        heat_kw.append(heat)
    gross = annual_kwh(time, gross_kw)
    net = annual_kwh(time, net_kw)
    heat = annual_kwh(time, heat_kw)
    if min(net, heat) <= 0:
        raise ValueError('CHP needs two positive delivered products')
    years = math.fsum((1 + rate)**(-i) for i in range(1, lifetime + 1))
    cost = _number(capex + years * opex)
    return dict(gross_kwh_y=gross, net_kwh_y=net, heat_kwh_y=heat,
                pv_usd=cost, pv_net_kwh=years * net, pv_heat_kwh=years * heat,
                lcoe_usd_kwh=share * cost / (years * net),
                lcoh_usd_kwh=(1 - share) * cost / (years * heat),
                commercial_use=False)


def synthetic_pair(hour, flow, hot, cold, scenario):
    """Illustrative teaching data only. No calibration to equipment or wells."""
    phase = 2 * math.pi * hour / HOURS + scenario * math.pi / 4
    utilization_logit = -0.7 + 0.01 * (hot - 140) + 0.1 * math.sin(phase)
    heat_share_logit = -1.1 + 0.1 * math.cos(phase)
    return decode(flow, hot, cold, utilization_logit, heat_share_logit)


def seasonal_folds(hours):
    """Calendar blocks repeated across all years and scenarios (70%, 15%, 15%)."""
    groups = [[], [], []]
    for index, hour in enumerate(hours):
        h = _number(hour)
        if h < 0 or not h.is_integer():
            raise ValueError('Expected nonnegative integral hours')
        phase = int(h) % HOURS
        fold = 0 if phase < 6132 else 1 if phase < 7446 else 2
        groups[fold].append(index)
    if not all(groups):
        raise ValueError('All three calendar blocks must contain observations')
    return groups
