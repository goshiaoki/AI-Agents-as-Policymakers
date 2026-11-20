"""Non-LLM control rules and SEIR integration used in Appendix Figure A1.

The government control multiplier is applied to transmission. The reactive
rule uses reported incidence (E / latent period) to set that multiplier.
"""

import math

import numpy as np
import pandas as pd
from scipy.integrate import odeint


# (key, legend label, colour, g(cases) function)
# These non-LLM benchmark strategies are a different axis from every other
# figure, so they use a distinct palette (grey / teal / magenta) rather than the
# blue/orange/red that the LLM comparisons use — grey = no control (neutral
# baseline), through to magenta = the strongest, reactive control.
STRATEGIES = [
    ("open",     "g = 1  (no control)",                "#595959", lambda c: 1.0),
    ("constant", "g = 0.8  (constant control)",        "#00868b", lambda c: 0.8),
    ("reactive", "g = exp(-0.00012·cases)  (reactive)", "#c71585", lambda c: math.exp(-0.00012 * c)),
]


def simulate(g_fn, beta, lat, inf, N, I0, E0, days, substeps=20, noises=None):
    """Integrate the SEIR model with beta_eff = beta * g(cases), day by day.

    noises: optional array of per-day multiplicative noise factors applied to the
    infection term exactly as the real simulation does (infection = beta_eff *
    S * I * noise / N, held constant over the day). None -> deterministic.
    """
    S, E, I, R = N - I0 - E0, E0, I0, 0.0

    def deriv(y, _t, beta_eff):
        s, e, i, r = y
        infection = beta_eff * s * i / N
        return [-infection, infection - e / lat, e / lat - i / inf, i / inf]

    rows = []
    for day in range(1, days + 1):
        reported = E / lat                       # current reported incidence
        g = max(0.0, min(1.0, g_fn(reported)))   # control held over the day
        noise = 1.0 if noises is None else float(noises[day - 1])
        beta_eff = beta * g * noise              # noise multiplies the infection term
        ts = np.linspace(0, 1, substeps + 1)
        sol = odeint(deriv, [S, E, I, R], ts, args=(beta_eff,))
        S, E, I, R = (max(0.0, v) for v in sol[-1])
        rows.append({"day": day, "cases": E / lat, "g": g,
                     "reduction": g, "S": S, "E": E, "I": I, "R": R})
    return pd.DataFrame(rows)
