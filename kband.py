from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from starforge import G, L_SUN, M_SUN, MDOT_KG_S, R_SUN

OBS = Path("observational_data")
MBOL_SUN = 4.74
T0 = 1e-3  # Gyr, youngest age in the evolution grid


def numeric_rows(path, min_cols):
    rows = (line.split() for line in open(path))
    return [r for r in rows if len(r) >= min_cols and r[0].replace(".", "").replace("-", "").isdigit()]


class KBandModel:
    def __init__(self):
        evo = np.array([r for r in numeric_rows(OBS / "sonora/evolution (1)/RedDiamondback_Zp000_age", 6) if len(r) == 6], float)
        self.mass_range = evo[:, 1].min(), evo[:, 1].max()
        nodes = np.log10(evo[:, [1, 0]])
        self.logL, self.teff, self.radius = (LinearNDInterpolator(nodes, evo[:, i]) for i in (2, 3, 5))

        path = OBS / "sonora/photometry (1)/syntheticPhotometry.dat"
        header = open(path).read().splitlines()[1].split()
        phot = pd.DataFrame(numeric_rows(path, 1), columns=header).apply(pd.to_numeric, errors="coerce")
        phot = phot[phot["[M/H]"] == 0]
        self.nodes = np.column_stack([phot.temp, np.log10(100 * phot.grav)])  # grav is in m/s^2
        self.K = self._interpolator(phot["K"].values)
        self.R_model = self._interpolator(phot["rad(Sol)"].values)

        wd = np.array([r[:17] for r in numeric_rows(OBS / "wd_bergeron/Table_DB", 17)], float)
        wd = wd[(wd[:, 0] > 3000) & (np.abs(wd[:, 1] - 7) < 0.01)]
        row = wd[np.argmin(np.abs(wd[:, 0] - 8000))]
        self.wd_K = row[16]
        self.wd_bc = row[3] - row[16]
        self.wd_L = 10 ** ((MBOL_SUN - row[3]) / 2.5)
        self.wd_R = np.sqrt(G * row[2] * M_SUN / 1e5) / R_SUN

    def _interpolator(self, values):
        linear = LinearNDInterpolator(self.nodes, values)
        nearest = NearestNDInterpolator(self.nodes, values)

        def f(p):
            v = linear(p)
            return np.where(np.isfinite(v), v, nearest(p))

        return f

    def __call__(self, mass, age, mdot):
        mass, age = np.asarray(mass, float), np.asarray(age, float)
        young = age < T0
        q = np.column_stack([np.log10(mass), np.log10(np.clip(age, T0, None))])
        x = np.where(young, age / T0, 1.0)
        R = self.radius(q) * x ** (-1 / 3)
        logL = self.logL(q) - 2 / 3 * np.log10(x)
        teff = self.teff(q)
        logg = np.log10(100 * G * mass * M_SUN / (R * R_SUN) ** 2)
        p = np.column_stack([teff, logg])
        p[~np.isfinite(p).all(1)] = 0  # outside the evolution grid, R stays nan
        K_phot = self.K(p) - 5 * np.log10(R / self.R_model(p))

        L_acc = G * mass * M_SUN * np.clip(mdot, 0, None) * MDOT_KG_S / (R * R_SUN) / L_SUN
        with np.errstate(divide="ignore"):
            K_bc = MBOL_SUN - 2.5 * np.log10(L_acc) - self.wd_bc
            K_scaled = self.wd_K - 2.5 * np.log10(L_acc / self.wd_L) - 5 * np.log10(R / self.wd_R)
        total = lambda K: -2.5 * np.log10(10 ** (-0.4 * K_phot) + 10 ** (-0.4 * K))
        return pd.DataFrame(dict(
            teff=teff, logg=logg, R=R, L_phot=10**logL, L_acc=L_acc, K_phot=K_phot,
            K_bc=total(K_bc), K=total(K_scaled), young=young,
        ))


class ATMOModel:
    def __init__(self, band="NIRCAM-F200W"):
        atmo = pd.read_csv(OBS / "chabrier_data/ATMO_CEQ_JWST_phot_NIRCAM_modA.csv")
        self.mag = LinearNDInterpolator(np.log10(atmo[["Mass", "Age"]].values), atmo[band].values)

    def __call__(self, mass, age):
        q = np.log10(np.column_stack([mass, np.maximum(age, 1.0001 * T0)]))
        return self.mag(q) + 5 / 3 * np.log10(np.minimum(age / T0, 1))
