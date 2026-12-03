"""
Fetch ZTF alerts for each target from Babamul/BOOM (replaces Kowalski).
Credentials: env vars BOOM_USERNAME / BOOM_PASSWORD or an out-of-tree login file
(see boom_client.py). Never stored in the repo.

Per object, alert detections (alert candidates + prv_candidates, de-duplicated)
are put on a total-magnitude scale: F = F_ref(magnr) + sign(isdiffpos) * F_diff(magpsf).
magnr is only valid when the alert's nearest reference source is the target
(its position lies within MAX_REF_SEP of the catalogue position; this tolerates
proper motion, unlike distnr), unless a fixed per-target reference is given in
data/target_overrides.json.
"""

from __future__ import annotations

import json
import logging
import os

import numpy as np

from boom_client import Boom
from common import BASE_DIR, load_objects, load_overrides, record_status

log = logging.getLogger("fetch_alerts")

OUTPUT_DIR = os.path.join(BASE_DIR, "data", "alerts")
LSST_OUTPUT_DIR = os.path.join(BASE_DIR, "data", "alerts_lsst")
LSST_BANDS = ("u", "g", "r", "i", "z", "y")
LSST_MIN_RELIABILITY = 0.5
# bad-pixel and PSF flags, as in the star-dossier light-curve code
LSST_BAD_FLAGS = ("psfFlux_flag", "pixelFlags_bad", "pixelFlags_edge", "pixelFlags_saturatedCenter",
                  "pixelFlags_nodataCenter", "pixelFlags_suspectCenter")
TAI_MINUS_UTC_D = 37.0 / 86400.0
NJY_AB_ZP = 31.4  # AB magnitude = 31.4 - 2.5 log10(flux in nJy)
BAND_TO_FILTER = {"g": "ZTF_g", "r": "ZTF_r", "i": "ZTF_i"}
FID_TO_BAND = {1: "g", 2: "r", 3: "i"}
RADIUS_ARCSEC = 3.0
MAX_REF_SEP = 2.0  # arcsec: reference source must lie this close to the catalogue position


def band_of(cand: dict) -> str | None:
    """ZTF band letter from `band`, falling back to `fid`."""
    band = cand.get("band")
    if band in BAND_TO_FILTER:
        return band
    return FID_TO_BAND.get(cand.get("fid"))


def ref_is_target(cand: dict, ra: float, dec: float) -> bool:
    """True only if the alert's nearest reference source (ranr, decnr) is verifiably the target.
    Missing or non-finite positions are rejected rather than assumed to match."""
    ranr, decnr = cand.get("ranr"), cand.get("decnr")
    vals = [ranr, decnr]
    if any(v is None or not np.isfinite(v) for v in vals):
        return False
    dra = (ranr - ra) * np.cos(np.radians(dec)) * 3600.0
    ddec = (decnr - dec) * 3600.0
    return bool(np.hypot(dra, ddec) <= MAX_REF_SEP)


def total_mag(cand: dict, fixed_magnr: float | None, ra: float, dec: float) -> tuple[float, float] | None:
    """(mag, mag_unc) of the total flux, or None if the alert cannot be put on a total scale."""
    magpsf, sigmapsf = cand.get("magpsf"), cand.get("sigmapsf")
    if magpsf is None or not np.isfinite(magpsf):
        return None
    if fixed_magnr is not None:
        magnr, sigmagnr = fixed_magnr, 0.0
    else:
        magnr = cand.get("magnr")
        if magnr is None or not np.isfinite(magnr) or magnr <= 0:
            return None
        if not ref_is_target(cand, ra, dec):
            return None
        sigmagnr = cand.get("sigmagnr") or 0.0
    f_ref = 10 ** (-0.4 * magnr)
    f_diff = 10 ** (-0.4 * magpsf)
    sign = 1.0 if cand.get("isdiffpos") in ("t", "1", 1, True, "true") else -1.0
    f_total = f_ref + sign * f_diff
    if f_total <= 0:
        return None
    s_diff = 0.4 * np.log(10) * f_diff * (sigmapsf or 0)
    s_ref = 0.4 * np.log(10) * f_ref * sigmagnr
    mag_unc = 1.0857 * np.hypot(s_diff, s_ref) / f_total
    return -2.5 * np.log10(f_total), mag_unc


def fetch_object(boom: Boom, ra: float, dec: float, overrides: dict) -> dict[str, list]:
    """Alert light curve for all alerting BOOM objects within the cone."""
    fixed = overrides.get("ztf_magnr") or {}
    seen: set[tuple[float, str]] = set()
    out: dict[str, list] = {"jd": [], "mag": [], "mag_unc": [], "filter": [], "objectId": []}
    for doc in boom.objects("ztf", ra, dec, RADIUS_ARCSEC):
        oid = str(doc["_id"])
        cands = list(doc.get("prv_candidates") or []) + boom.alert_candidates("ztf", oid)
        for cand in cands:
            band, jd = band_of(cand), cand.get("jd")
            if band is None or jd is None or (round(jd, 5), band) in seen:
                continue
            res = total_mag(cand, fixed.get(band), ra, dec)
            if res is None:
                continue
            seen.add((round(jd, 5), band))
            out["jd"].append(jd)
            out["mag"].append(round(res[0], 4))
            out["mag_unc"].append(round(res[1], 4))
            out["filter"].append(BAND_TO_FILTER[band])
            out["objectId"].append(oid)
    order = np.argsort(out["jd"])
    return {k: [v[i] for i in order] for k, v in out.items()}


def fetch_lsst_object(boom: Boom, ra: float, dec: float) -> dict[str, list]:
    """Rubin (LSST) light curve within the cone: alert detections passing the quality cuts, plus the
    forced photometry on the same objects. Fluxes are total science fluxes (nJy) converted to the site's
    flux scale, 10^(-0.4 AB), so signed values are kept; the magnitude is only defined for positive flux."""
    out: dict[str, list] = {"jd": [], "mag": [], "mag_unc": [], "flux": [], "flux_unc": [], "filter": [],
                            "objectId": [], "is_alert": []}
    seen: set[tuple[float, str]] = set()
    site = 10 ** (-0.4 * NJY_AB_ZP)  # nJy -> site flux scale
    for doc in boom.objects("lsst", ra, dec, RADIUS_ARCSEC):
        oid = str(doc["_id"])
        alerts = [c for c in boom.alert_candidates("lsst", oid)
                  if (c.get("reliability") or 0) >= LSST_MIN_RELIABILITY and not any(c.get(f) for f in LSST_BAD_FLAGS)]
        # alert detections first, so a forced measurement of the same epoch is dropped as a duplicate
        rows = [(c, True) for c in alerts] + [(c, False) for c in doc.get("fp_hists") or []]
        for c, is_alert in rows:
            band, flux, err, t = c.get("band"), c.get("scienceFlux"), c.get("scienceFluxErr"), c.get("midpointMjdTai")
            if band not in LSST_BANDS or flux is None or err is None or t is None:
                continue
            jd = t + 2400000.5 - TAI_MINUS_UTC_D
            if (round(jd, 4), band) in seen:
                continue
            seen.add((round(jd, 4), band))
            out["is_alert"].append(is_alert)
            out["jd"].append(jd)
            out["flux"].append(flux * site)
            out["flux_unc"].append(err * site)
            out["mag"].append(round(NJY_AB_ZP - 2.5 * np.log10(flux), 4) if flux > 0 else None)
            out["mag_unc"].append(round(1.0857 * err / flux, 4) if flux > 0 else None)
            out["filter"].append(f"LSST_{band}")
            out["objectId"].append(oid)
    order = np.argsort(out["jd"])
    return {k: [v[i] for i in order] for k, v in out.items()}


def summary_mjd(lsst: dict) -> list[float]:
    """MJD of the Rubin alert detections (not the forced photometry), for the website summary."""
    return [jd - 2400000.5 for jd, a in zip(lsst["jd"], lsst["is_alert"]) if a]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    objects = load_objects()
    overrides = load_overrides()
    boom = Boom()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    newest_ztf: list[float] = []
    newest_lsst: list[float] = []

    for _, obj in objects.iterrows():
        name, ztf_id = obj["name"], obj["ztf_id"]
        file_key = ztf_id if isinstance(ztf_id, str) and ztf_id != "-" else name
        lc = fetch_object(boom, obj["ra_deg"], obj["dec_deg"], overrides.get(name, {}))
        result = {"name": name, "ztf_id": ztf_id, **lc}
        outpath = os.path.join(OUTPUT_DIR, f"{file_key}.json")
        with open(outpath, "w") as f:
            json.dump(result, f)
        log.info("Wrote %s (%d alerts)", outpath, len(lc["jd"]))
        if len(lc["jd"]):
            newest_ztf.append(max(lc["jd"]) - 2400000.5)

        lsst = fetch_lsst_object(boom, obj["ra_deg"], obj["dec_deg"])
        os.makedirs(LSST_OUTPUT_DIR, exist_ok=True)
        with open(os.path.join(LSST_OUTPUT_DIR, f"{file_key}.json"), "w") as f:
            json.dump({"name": name, "ztf_id": ztf_id, "alert_mjd": summary_mjd(lsst), **lsst}, f)
        log.info("Wrote Rubin light curve for %s (%d points)", name, len(lsst["jd"]))
        newest_lsst += summary_mjd(lsst)

    # reached only if every target was queried without an error
    record_status("ztf_alerts", max(newest_ztf, default=None))
    record_status("rubin_alerts", max(newest_lsst, default=None))


if __name__ == "__main__":
    main()
