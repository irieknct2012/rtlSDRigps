# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""Satellite position and clock correction from broadcast ephemeris (IS-GPS-200 Table 20-IV)"""
import numpy as np

MU = 3.986005e14
OMEGA_E = 7.2921151467e-5
C = 299792458.0
F_REL = -4.442807633e-10
WEEK = 604800.0


def _dt(t, t0):
    d = t - t0
    return d - WEEK * np.round(d / WEEK)


def _kepler(eph, t):
    A = eph.sqrta ** 2
    n = np.sqrt(MU / A ** 3) + eph.deltan
    tk = _dt(t, eph.toe)
    M = eph.m0 + n * tk
    E = M
    for _ in range(10):
        E = M + eph.e * np.sin(E)
    return A, tk, E


def sat_clock(eph, t_sv):
    """Clock correction dt_sv [s] for satellite time t_sv (includes relativity, minus TGD for L1 users)"""
    t = t_sv
    for _ in range(2):
        dtc = _dt(t, eph.toc)
        A, tk, E = _kepler(eph, t)
        dtr = F_REL * eph.e * eph.sqrta * np.sin(E)
        dts = eph.af0 + eph.af1 * dtc + eph.af2 * dtc ** 2 + dtr
        t = t_sv - dts
    return dts - eph.tgd


def sat_clock_true(eph, t_gps):
    """Satellite clock offset at GPS time t_gps (for the simulator; no TGD)"""
    dtc = _dt(t_gps, eph.toc)
    A, tk, E = _kepler(eph, t_gps)
    return eph.af0 + eph.af1 * dtc + eph.af2 * dtc ** 2 + F_REL * eph.e * eph.sqrta * np.sin(E)


def sat_position(eph, t):
    """ECEF position [m] at GPS time t (array allowed)"""
    t = np.asarray(t, dtype=float)
    A, tk, E = _kepler(eph, t)
    e = eph.e
    nu = np.arctan2(np.sqrt(1 - e * e) * np.sin(E), np.cos(E) - e)
    phi = nu + eph.omega
    s2, c2 = np.sin(2 * phi), np.cos(2 * phi)
    u = phi + eph.cus * s2 + eph.cuc * c2
    r = A * (1 - e * np.cos(E)) + eph.crs * s2 + eph.crc * c2
    i = eph.i0 + eph.idot * tk + eph.cis * s2 + eph.cic * c2
    x, y = r * np.cos(u), r * np.sin(u)
    Om = eph.omega0 + (eph.omegadot - OMEGA_E) * tk - OMEGA_E * eph.toe
    X = x * np.cos(Om) - y * np.cos(i) * np.sin(Om)
    Y = x * np.sin(Om) + y * np.cos(i) * np.cos(Om)
    Z = y * np.sin(i)
    return np.stack([X, Y, Z], axis=-1)


# ---- coordinate conversions ----
WGS_A = 6378137.0
WGS_F = 1 / 298.257223563
WGS_E2 = WGS_F * (2 - WGS_F)


def llh2ecef(lat, lon, h):
    lat, lon = np.radians(lat), np.radians(lon)
    N = WGS_A / np.sqrt(1 - WGS_E2 * np.sin(lat) ** 2)
    return np.array([(N + h) * np.cos(lat) * np.cos(lon),
                     (N + h) * np.cos(lat) * np.sin(lon),
                     (N * (1 - WGS_E2) + h) * np.sin(lat)])


def ecef2llh(r):
    x, y, z = r
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - WGS_E2))
    for _ in range(10):
        N = WGS_A / np.sqrt(1 - WGS_E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - WGS_E2 * N / (N + h)))
    return np.degrees(lat), np.degrees(lon), h


def enu_matrix(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([[-np.sin(lo), np.cos(lo), 0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])


def az_el(rx, sat):
    lat, lon, _ = ecef2llh(rx)
    enu = enu_matrix(lat, lon) @ (sat - rx)
    el = np.degrees(np.arcsin(enu[2] / np.linalg.norm(enu)))
    az = np.degrees(np.arctan2(enu[0], enu[1])) % 360
    return az, el


def klobuchar(alpha, beta, lat_deg, lon_deg, az_deg, el_deg, t_gps):
    """Klobuchar ionospheric model (IS-GPS-200 §20.3.3.5.2.5).  Returns the L1 delay [m].
    alpha, beta: 4 coefficients each from subframe 4 page 18 (or RINEX)"""
    E = el_deg / 180.0                      # semicircles
    A = np.radians(az_deg)
    phu, lmu = lat_deg / 180.0, lon_deg / 180.0
    psi = 0.0137 / (E + 0.11) - 0.022
    phi = np.clip(phu + psi * np.cos(A), -0.416, 0.416)
    lam = lmu + psi * np.sin(A) / np.cos(phi * np.pi)
    phm = phi + 0.064 * np.cos((lam - 1.617) * np.pi)
    t = (4.32e4 * lam + t_gps) % 86400.0
    F = 1.0 + 16.0 * (0.53 - E) ** 3
    amp = max(sum(a * phm ** n for n, a in enumerate(alpha)), 0.0)
    per = max(sum(b * phm ** n for n, b in enumerate(beta)), 72000.0)
    x = 2 * np.pi * (t - 50400.0) / per
    if abs(x) < 1.57:
        T = F * (5e-9 + amp * (1 - x ** 2 / 2 + x ** 4 / 24))
    else:
        T = F * 5e-9
    return C * T


def tropo_delay(el_deg):
    """Simple tropospheric model (zenith 2.47 m, mapping 1/(sin el + 0.0121))"""
    return 2.47 / (np.sin(np.radians(max(el_deg, 1.0))) + 0.0121)
