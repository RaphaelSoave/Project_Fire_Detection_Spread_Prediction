"""Rothermel (1972) surface fire spread model with Anderson (1982) fuel models.

Physics used by the spread simulator:

* ``rate_of_spread``  – Rothermel's quasi-steady rate of spread of a surface fire,
  R = I_R * xi * (1 + phi_w + phi_s) / (rho_b * eps * Q_ig)
  (heat received by the unburnt fuel divided by the heat needed to ignite it).
* ``length_to_breadth`` – Anderson (1983) length-to-breadth ratio of the wind-driven
  elliptical fire shape.
* ``dead_fuel_moisture`` – equilibrium moisture content of dead fuel from air temperature and
  relative humidity (Simard 1968), used as 1-h dead fuel moisture.

The original equations are written in US customary units; inputs/outputs of the public
functions are SI (m/min, m/s, %, degC) and converted internally.

References
----------
Rothermel, R.C. (1972) A mathematical model for predicting fire spread in wildland fuels. USDA FS INT-115.
Albini, F.A. (1976) Estimating wildfire behavior and effects. USDA FS INT-30.
Anderson, H.E. (1982) Aids to determining fuel models for estimating fire behavior. USDA FS INT-122.
Anderson, H.E. (1983) Predicting wind-driven wild land fire size and shape. USDA FS INT-305.
Andrews, P.L. (2018) The Rothermel surface fire spread model and associated developments. RMRS-GTR-371.
Simard, A.J. (1968) The moisture content of forest fuels. Canadian Forest Service FF-X-14.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

TONS_PER_ACRE_TO_LB_PER_FT2 = 2000.0 / 43560.0
FT_TO_M = 0.3048
M_PER_S_TO_FT_PER_MIN = 196.850394
CHAINS_PER_HOUR_TO_M_PER_MIN = 20.1168 / 60.0

# Fuel particle constants (Rothermel 1972)
HEAT_CONTENT = 8000.0       # h, BTU/lb
PARTICLE_DENSITY = 32.0     # rho_p, lb/ft3
TOTAL_MINERAL = 0.0555      # S_T
EFFECTIVE_MINERAL = 0.010   # S_e
SAV_10H = 109.0             # 1/ft
SAV_100H = 30.0             # 1/ft


@dataclass(frozen=True)
class FuelModel:
    """Anderson (1982) fuel model. Loads in tons/acre, SAV in 1/ft, depth in ft, Mx in %."""
    code: int
    name: str
    load_1h: float
    load_10h: float
    load_100h: float
    load_live: float
    sav_1h: float
    sav_live: float
    depth: float
    mx_dead: float
    waf: float              # wind adjustment factor, 6.1-m (20-ft) wind -> midflame wind (unsheltered)


FUEL_MODELS = {
    1: FuelModel(1, "Short grass", 0.74, 0.00, 0.00, 0.00, 3500, 1500, 1.0, 12, 0.36),
    2: FuelModel(2, "Timber (grass and understory)", 2.00, 1.00, 0.50, 0.50, 3000, 1500, 1.0, 15, 0.36),
    4: FuelModel(4, "Chaparral / tall shrub", 5.01, 4.01, 2.00, 5.01, 2000, 1500, 6.0, 20, 0.55),
    5: FuelModel(5, "Brush", 1.00, 0.50, 0.00, 2.00, 2000, 1500, 2.0, 20, 0.42),
    6: FuelModel(6, "Dormant brush", 1.50, 2.50, 2.00, 0.00, 1750, 1500, 2.5, 25, 0.44),
    7: FuelModel(7, "Southern rough", 1.13, 1.87, 1.50, 0.37, 1750, 1500, 2.5, 40, 0.44),
    8: FuelModel(8, "Closed timber litter", 1.50, 1.00, 2.50, 0.00, 2000, 1500, 0.2, 30, 0.28),
    9: FuelModel(9, "Hardwood litter", 2.92, 0.41, 0.15, 0.00, 2500, 1500, 0.2, 25, 0.28),
    10: FuelModel(10, "Timber (litter and understory)", 3.01, 2.00, 5.01, 2.00, 2000, 1500, 1.0, 25, 0.36),
}

# Published rates of spread (chains/hour) at 8 % dead moisture, 100 % live moisture and
# 5 mi/h midflame wind, flat ground (Anderson 1982, Table 1) – used to validate the implementation.
ANDERSON_REFERENCE_ROS_CH_H = {1: 78, 2: 35, 4: 75, 5: 18, 6: 32, 7: 20, 8: 1.6, 9: 7.5, 10: 7.9}


def _moisture_damping(ratio: float) -> float:
    r = min(max(ratio, 0.0), 1.0)
    return 1.0 - 2.59 * r + 5.11 * r ** 2 - 3.52 * r ** 3


@dataclass(frozen=True)
class SpreadComponents:
    """Quantities that do not depend on wind or slope (US units)."""
    r0_ft_min: float        # no-wind, no-slope rate of spread
    reaction_intensity: float  # I_R, BTU/ft2/min
    beta_ratio: float       # beta / beta_op
    sigma: float            # characteristic SAV, 1/ft
    packing_ratio: float    # beta


def no_wind_spread(fm: FuelModel, m1h: float, m10h: float, m100h: float, m_live: float) -> SpreadComponents:
    """Rothermel no-wind, no-slope spread rate for one fuel model. Moistures in %."""
    w = TONS_PER_ACRE_TO_LB_PER_FT2
    dead = [(fm.load_1h * w, fm.sav_1h, m1h / 100), (fm.load_10h * w, SAV_10H, m10h / 100),
            (fm.load_100h * w, SAV_100H, m100h / 100)]
    dead = [p for p in dead if p[0] > 0]
    live = [(fm.load_live * w, fm.sav_live, m_live / 100)] if fm.load_live > 0 else []
    if not dead:
        return SpreadComponents(0.0, 0.0, 0.0, 0.0, 0.0)

    # surface-area weighting factors
    def area(parts):
        return [load * sav / PARTICLE_DENSITY for load, sav, _ in parts]

    a_dead, a_live = area(dead), area(live)
    A_dead, A_live = sum(a_dead), sum(a_live)
    A_tot = A_dead + A_live
    f_dead_cat, f_live_cat = A_dead / A_tot, A_live / A_tot
    f_dead = [a / A_dead for a in a_dead]
    f_live = [a / A_live for a in a_live] if A_live > 0 else []

    sigma_dead = sum(f * p[1] for f, p in zip(f_dead, dead))
    sigma_live = sum(f * p[1] for f, p in zip(f_live, live))
    sigma = f_dead_cat * sigma_dead + f_live_cat * sigma_live

    total_load = sum(p[0] for p in dead) + sum(p[0] for p in live)
    rho_b = total_load / fm.depth
    beta = rho_b / PARTICLE_DENSITY
    beta_op = 3.348 * sigma ** -0.8189
    beta_ratio = beta / beta_op

    # optimum reaction velocity
    a_coef = 133.0 * sigma ** -0.7913
    gamma_max = sigma ** 1.5 / (495.0 + 0.0594 * sigma ** 1.5)
    gamma = gamma_max * beta_ratio ** a_coef * math.exp(a_coef * (1.0 - beta_ratio))

    # net loads and moisture of each category
    wn_dead = sum(f * p[0] for f, p in zip(f_dead, dead)) * (1 - TOTAL_MINERAL)
    wn_live = sum(f * p[0] for f, p in zip(f_live, live)) * (1 - TOTAL_MINERAL)
    m_dead = sum(f * p[2] for f, p in zip(f_dead, dead))
    m_live_w = sum(f * p[2] for f, p in zip(f_live, live))

    mx_dead = fm.mx_dead / 100
    if live:
        # live fuel moisture of extinction (Albini 1976)
        fine_dead = sum(p[0] * math.exp(-138.0 / p[1]) for p in dead)
        fine_live = sum(p[0] * math.exp(-500.0 / p[1]) for p in live)
        fine_dead_m = sum(p[0] * math.exp(-138.0 / p[1]) * p[2] for p in dead) / fine_dead
        mx_live = 2.9 * (fine_dead / fine_live) * (1 - fine_dead_m / mx_dead) - 0.226
        mx_live = max(mx_live, mx_dead)
    else:
        mx_live = mx_dead

    eta_s = min(0.174 * EFFECTIVE_MINERAL ** -0.19, 1.0)
    i_r = gamma * HEAT_CONTENT * eta_s * (
        wn_dead * _moisture_damping(m_dead / mx_dead)
        + (wn_live * _moisture_damping(m_live_w / mx_live) if live else 0.0))

    xi = math.exp((0.792 + 0.681 * sigma ** 0.5) * (beta + 0.1)) / (192.0 + 0.2595 * sigma)

    # heat sink: heat needed to bring the fuel to ignition
    def q_ig(m):
        return 250.0 + 1116.0 * m

    heat_sink = rho_b * (
        f_dead_cat * sum(f * math.exp(-138.0 / p[1]) * q_ig(p[2]) for f, p in zip(f_dead, dead))
        + f_live_cat * sum(f * math.exp(-138.0 / p[1]) * q_ig(p[2]) for f, p in zip(f_live, live)))

    r0 = i_r * xi / heat_sink if heat_sink > 0 else 0.0
    return SpreadComponents(r0, i_r, beta_ratio, sigma, beta)


def wind_factor(comp: SpreadComponents, midflame_wind_m_s: float) -> float:
    """Rothermel wind coefficient phi_w (dimensionless)."""
    if comp.r0_ft_min <= 0 or midflame_wind_m_s <= 0:
        return 0.0
    u = midflame_wind_m_s * M_PER_S_TO_FT_PER_MIN
    u = min(u, 0.9 * comp.reaction_intensity)          # Rothermel's maximum reliable wind speed
    s = comp.sigma
    c = 7.47 * math.exp(-0.133 * s ** 0.55)
    b = 0.02526 * s ** 0.54
    e = 0.715 * math.exp(-3.59e-4 * s)
    return c * u ** b * comp.beta_ratio ** -e


def slope_coefficient(comp: SpreadComponents) -> float:
    """phi_s = slope_coefficient * tan(slope)^2 (Rothermel 1972)."""
    if comp.packing_ratio <= 0:
        return 0.0
    return 5.275 * comp.packing_ratio ** -0.3


def rate_of_spread(fm: FuelModel, m1h: float, m10h: float, m100h: float, m_live: float,
                   midflame_wind_m_s: float = 0.0, slope_tan: float = 0.0) -> float:
    """Head-fire rate of spread in m/min (wind and slope aligned)."""
    comp = no_wind_spread(fm, m1h, m10h, m100h, m_live)
    phi_w = wind_factor(comp, midflame_wind_m_s)
    phi_s = slope_coefficient(comp) * slope_tan ** 2
    return comp.r0_ft_min * (1.0 + phi_w + phi_s) * FT_TO_M


def length_to_breadth(midflame_wind_m_s: float) -> float:
    """Anderson (1983) length-to-breadth ratio of the fire ellipse (midflame wind in mi/h inside)."""
    u_mph = midflame_wind_m_s * 2.23694
    lb = 0.936 * math.exp(0.2566 * u_mph) + 0.461 * math.exp(-0.1548 * u_mph) - 0.397
    return min(max(lb, 1.0), 8.0)


def eccentricity(lb: float) -> float:
    return math.sqrt(max(lb * lb - 1.0, 0.0)) / lb


def dead_fuel_moisture(temp_c: float, rh_pct: float) -> float:
    """Equilibrium moisture content (%) of dead fuel (Simard 1968), used as 1-h fuel moisture."""
    t_f = temp_c * 9 / 5 + 32
    h = min(max(rh_pct, 0.0), 100.0)
    if h < 10:
        emc = 0.03229 + 0.281073 * h - 0.000578 * h * t_f
    elif h < 50:
        emc = 2.22749 + 0.160107 * h - 0.01478 * t_f
    else:
        emc = 21.0606 + 0.005565 * h ** 2 - 0.00035 * h * t_f - 0.483199 * h
    return max(emc, 1.0)


def wind_10m_to_midflame(wind_10m_m_s: float, fm: FuelModel) -> float:
    """10-m wind -> 6.1-m (20-ft) wind (factor 1/1.15) -> midflame wind (fuel-model WAF)."""
    return wind_10m_m_s / 1.15 * fm.waf
