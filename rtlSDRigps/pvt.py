# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""Single point positioning by least squares (pseudorange → position and receiver clock bias)"""
import numpy as np
from .orbit import sat_position, sat_clock, C, OMEGA_E, ecef2llh, az_el, tropo_delay, klobuchar


def solve(t_sv, ephs, use_tropo=True, el_mask=5.0, iono=None, t_rx=None):
    """t_sv: transmit time read from each satellite's signal (satellite time) [s]
    Receiver time is unknown, so start from a provisional t_rx and absorb the
    remaining error into the clock bias b."""
    t_sv = np.asarray(t_sv)
    if t_rx is None:                              # provisional receiver time (receiver clock reading)
        t_rx = t_sv.max() + 0.075
    pr = C * (t_rx - t_sv)                       # pseudorange including clock offset
    dts = np.array([sat_clock(e, t) for e, t in zip(ephs, t_sv)])
    t_tx = t_sv - dts
    sats = np.array([sat_position(e, t) for e, t in zip(ephs, t_tx)])

    x = np.zeros(4)
    use = np.ones(len(ephs), bool)
    for it in range(12):
        rows, res, idx = [], [], []
        for i, (s, p) in enumerate(zip(sats, pr)):
            tau = (p - x[3]) / C
            th = OMEGA_E * tau                    # Sagnac: rotate by Earth rotation during travel time
            sr = np.array([np.cos(th) * s[0] + np.sin(th) * s[1],
                           -np.sin(th) * s[0] + np.cos(th) * s[1], s[2]])
            rho = np.linalg.norm(sr - x[:3])
            corr = C * dts[i]
            if it > 2 and np.linalg.norm(x[:3]) > 6e6:
                az, el = az_el(x[:3], sr)
                if el < el_mask:
                    use[i] = False
                    continue
                if use_tropo:
                    corr -= tropo_delay(el)
                if iono is not None:
                    la, lo, _ = ecef2llh(x[:3])
                    corr -= klobuchar(iono[0], iono[1], la, lo, az, el, t_rx - x[3] / C)
            rows.append(np.r_[-(sr - x[:3]) / rho, 1.0])
            res.append(p + corr - rho - x[3])
            idx.append(i)
        H, r = np.array(rows), np.array(res)
        if len(r) < 4:
            return None
        dx = np.linalg.lstsq(H, r, rcond=None)[0]
        x += dx
        if np.linalg.norm(dx) < 1e-4:
            break
    Q = np.linalg.inv(H.T @ H)
    lat, lon, h = ecef2llh(x[:3])
    return dict(ecef=x[:3], lat=lat, lon=lon, h=h, clock_bias_m=x[3],
                t_rx=t_rx - x[3] / C, gdop=float(np.sqrt(np.trace(Q))),
                pdop=float(np.sqrt(np.trace(Q[:3, :3]))),
                residuals=r, n_sat=len(r), used=[ephs[i].prn for i in idx])
