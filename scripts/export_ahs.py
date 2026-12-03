"""
Export the AHS dimming-event fits of the paper for the website.

Source (paper2 analysis, not copied into the repo): paper_analysis/chains/<gaia_id>_ahs.txt (MCMC samples,
columns [f0, (d, t0, log10 tau_in, log10 tau_eg) per dip, log_f]) and the event / fit windows in
paper_analysis/scripts/common.py. Model (fit_ahs.py):
    f(t)/f0 = 1 - sum_k 2 d_k / (exp((t - t0_k)/tau_eg_k) + exp(-(t - t0_k)/tau_in_k))

Writes data/ahs/<object name>.json with the model shape (median and 68 % interval over the posterior)
on a time grid, the event and fit windows, and per-dip parameters. The website multiplies the shape by
each series' out-of-event baseline, so the curves sit on the same normalisation as the data.

Run: python scripts/export_ahs.py
"""

from __future__ import annotations

import json
import logging
import os
import re

import numpy as np

from common import BASE_DIR, load_overrides

log = logging.getLogger("export_ahs")

PAPER_ANALYSIS = "/home/jan/Documents/Projects/WD_debris/paper2/paper_analysis"
CHAINS_DIR = os.path.join(PAPER_ANALYSIS, "chains")
COMMON = os.path.join(PAPER_ANALYSIS, "scripts", "common.py")
OUT_DIR = os.path.join(BASE_DIR, "data", "ahs")
N_DRAW = 1000
N_GRID = 800
NDIP_PAR = 4


def paper_windows() -> dict[str, dict]:
    """event and fit windows per Gaia source_id, read from the paper's target table."""
    text = open(COMMON).read()
    out = {}
    for m in re.finditer(r"Target\('(\d+)'.*?event=\(([\d.]+), ([\d.]+)\).*?fit_window=\(([\d.]+), ([\d.]+)\)",
                         text, re.S):
        out[m.group(1)] = {"event": [float(m.group(2)), float(m.group(3))],
                           "fit_window": [float(m.group(4)), float(m.group(5))]}
    return out


def shape(t: np.ndarray, p: np.ndarray, n_dips: int) -> np.ndarray:
    """Normalised AHS shape 1 - sum(...) (f0 cancels); p = chain row."""
    s = np.ones_like(t)
    for k in range(n_dips):
        d, t0, lin, leg = p[1 + NDIP_PAR * k: 1 + NDIP_PAR * (k + 1)]
        x = t - t0
        div = np.exp(np.clip(x / 10 ** leg, -700, 700)) + np.exp(np.clip(-x / 10 ** lin, -700, 700))
        s -= 2 * d / div
    return s


def export(gaia_id: str, name: str, win: dict) -> None:
    chain = np.loadtxt(os.path.join(CHAINS_DIR, f"{gaia_id}_ahs.txt"))
    n_dips = (chain.shape[1] - 2) // NDIP_PAR
    rng = np.random.default_rng(3)
    sub = chain[rng.choice(len(chain), min(N_DRAW, len(chain)), replace=False)]
    grid = np.linspace(win["fit_window"][0], win["fit_window"][1], N_GRID)
    curves = np.array([shape(grid, p, n_dips) for p in sub])
    q = lambda a: [float(v) for v in np.percentile(a, [50, 16, 84])]  # noqa: E731
    dips = []
    for k in range(n_dips):
        c = chain[:, 1 + NDIP_PAR * k: 1 + NDIP_PAR * (k + 1)]
        dips.append({"t0": q(c[:, 1]), "tau_in_d": q(10 ** c[:, 2]), "tau_eg_d": q(10 ** c[:, 3]),
                     "d": q(c[:, 0])})
    out = {"name": name, "gaia_id": gaia_id, "n_dips": n_dips, "n_samples": int(len(chain)),
           "event": win["event"], "fit_window": win["fit_window"],
           "mjd": [round(float(x), 3) for x in grid],
           "shape_med": [round(float(x), 5) for x in np.median(curves, axis=0)],
           "shape_lo": [round(float(x), 5) for x in np.percentile(curves, 16, axis=0)],
           "shape_hi": [round(float(x), 5) for x in np.percentile(curves, 84, axis=0)],
           "dips": dips}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{name}.json"), "w") as f:
        json.dump(out, f)
    log.info("%s: %d dip(s), %d samples", name, n_dips, len(chain))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    windows = paper_windows()
    # website objects with a fit: their Gaia source_id is the candidate's gaia_id override
    for name, ov in load_overrides().items():
        gaia_id = str(ov.get("gaia_id", ""))
        if not gaia_id or gaia_id not in windows:
            continue
        if not os.path.exists(os.path.join(CHAINS_DIR, f"{gaia_id}_ahs.txt")):
            log.warning("%s: no chain for %s", name, gaia_id)
            continue
        export(gaia_id, name, windows[gaia_id])


if __name__ == "__main__":
    main()
