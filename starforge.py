import re
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

RUN = "M2e4_R10_B0.01_v1.2"
SNAP_DIR = Path("starforge_data") / f"{RUN}_star_data" / "stars_only"
CATALOG = Path("data_products/sink_catalogs") / f"sink_dict_BD_{RUN}.hdf5"

G = 6.674e-11
SIGMA_SB = 5.670374419e-8
M_SUN, R_SUN, L_SUN = 1.98847e30, 6.957e8, 3.828e26
TIME_GYR = 0.97847  # 1 pc / (1 m/s)
MDOT_KG_S = 6.44e13  # Msun per code time
BD_LIMIT = 0.08  # Msun

COLUMNS = {
    "id": "ParticleIDs",
    "mass": "Masses",
    "bh_mass": "BH_Mass",
    "final_mass": "ZAMS_Mass",
    "formation": "ProtoStellarAge",  # stores formation time, not age
    "stage": "ProtoStellarStage",
    "mdot": "BH_Mdot",
    "lbol": "StarLuminosity_Solar",
    "radius_sol": "ProtoStellarRadius_inSolar",
}


def snap_number(path):
    return int(re.search(r"snapshot_(\d+)", path.name).group(1))


def snapshots(stride=1):
    return sorted(SNAP_DIR.glob("snapshot_*.hdf5"), key=snap_number)[::stride]


def read_sinks(path):
    with h5py.File(path) as f:
        if "PartType5" not in f:
            return None
        t = float(f["Header"].attrs["Time"])
        s = {k: f["PartType5"][v][:] for k, v in COLUMNS.items()}
    s["snap"] = snap_number(path)
    s["time"] = t * TIME_GYR
    s["age"] = (t - s["formation"]) * TIME_GYR
    return s


def effective_temperature(lbol, radius):
    return (lbol * L_SUN / (4 * np.pi * (radius * R_SUN) ** 2 * SIGMA_SB)) ** 0.25


def log_gravity(mass, radius):
    return np.log10(100 * G * mass * M_SUN / (radius * R_SUN) ** 2)


def build_catalog(paths, out=CATALOG):
    fields = ["age", "mass", "final_mass", "mdot", "lbol", "radius_sol", "teff", "log_g"]
    tracks = defaultdict(lambda: defaultdict(list))
    for path in paths:
        s = read_sinks(path)
        if s is None:
            continue
        s["teff"] = effective_temperature(s["lbol"], s["radius_sol"])
        s["log_g"] = log_gravity(s["mass"], s["radius_sol"])
        for i in np.flatnonzero((s["final_mass"] < BD_LIMIT) & (s["mass"] < BD_LIMIT)):
            for k in fields:
                tracks[int(s["id"][i])][k].append(s[k][i])
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        for pid, track in tracks.items():
            for k, v in track.items():
                f.create_dataset(f"{pid}/{k}", data=np.asarray(v), compression="gzip")


def load_tracks(min_steps=50, path=CATALOG):
    tracks = {}
    with h5py.File(path) as f:
        for pid, g in f.items():
            if len(g["age"]) < min_steps:
                continue
            order = np.argsort(g["age"][:])
            t = {k: g[k][:][order] for k in ("age", "teff", "lbol", "radius_sol", "mass")}
            t["age"] = t["age"] * 1e3
            t["final_mass"] = float(g["final_mass"][0])
            tracks[int(pid)] = t
    return tracks


if __name__ == "__main__":
    build_catalog(snapshots())
