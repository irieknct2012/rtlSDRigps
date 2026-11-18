# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""Simulated GPS / QZSS L1 C/A signal generator (for testing; outputs the same uint8 IQ format as rtl_sdr)

Signal model (receiver true time t):
   transmit time   τ :  τ = t − (|R(ωe(t−τ))·r_sat(τ) − r_rx| + T_trop)/c
   satellite time  s = τ + dt_sv(τ)      (af0, af1, relativity)
   received signal = A · D(s) · CA(s) · exp(j2π(f_L1·(s−t) − f_L1·ε·t)) + noise
   (ε: crystal error; sample n is taken at t = t0 + n/(fs(1+ε)))
Ephemeris is quantised to the navigation message LSB first, then used for both
signal generation and the message itself, so the decoder can be checked exactly.
"""
import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rtlSDRigps.ca_code import ca_code, CODE_LEN, sat_name
from rtlSDRigps.navmsg import encode_word, encode_fields, decode_fields, Ephemeris, PREAMBLE, PI
from rtlSDRigps.orbit import sat_position, sat_clock_true, llh2ecef, az_el, tropo_delay, klobuchar, OMEGA_E, C

L1 = 1575.42e6


def _quantise(prn, v):
    """quantise to the message LSB through encode → decode, return (Ephemeris, fields)"""
    q = {}
    for sf in (1, 2, 3):
        w = [[0] * 24 for _ in range(10)]
        encode_fields(sf, v, w)
        q.update(decode_fields(sf, w))
    eph = Ephemeris(prn=prn, wn=int(q["wn"]), toc=q["toc"], af0=q["af0"], af1=q["af1"],
                    af2=q["af2"], tgd=q["tgd"], iodc=int(q["iodc"]), iode=int(q["iode"]),
                    crs=q["crs"], deltan=q["deltan"], m0=q["m0"], cuc=q["cuc"], e=q["e"],
                    cus=q["cus"], sqrta=q["sqrta"], toe=q["toe"], cic=q["cic"],
                    omega0=q["omega0"], cis=q["cis"], i0=q["i0"], crc=q["crc"],
                    omega=q["omega"], omegadot=q["omegadot"], idot=q["idot"])
    return eph, q


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def make_qzss(toe, wn):
    """みちびき (QZSS) の簡易モデル: 準天頂軌道 (IGSO) 3機 + 静止軌道 (GEO) 1機

    IGSO: 軌道傾斜角 41°, 離心率 0.075, 近地点引数 270°（北半球で遠地点 → 日本上空に長く滞在）,
          中心経度 ≈ 136°E の「8の字」軌道。3機は 8 時間ずつずらして配置（PRN 194, 195, 196）。
    GEO : 127°E 上空 (PRN 199)。
    いずれも GPS と同じ LNAV 形式の放送暦（ケプラー要素）で表す。
    """
    rng = np.random.default_rng(11)
    sqrta = np.sqrt(42164.17e3)          # 静止軌道と同じ長半径
    n_rate = np.sqrt(3.986005e14) / sqrta ** 3
    out = []
    specs = [(194, 0), (195, 1), (196, 2)]
    for prn, k in specs:
        # 恒星日周期なので、昇交点経度を 120° ずらし平均近点角を −120° ずらすと同じ地上軌跡を 8 h ずつ遅れて通る
        lam_node = np.radians(136.0) + k * np.radians(120.0)   # 地球固定の昇交点経度（下で微調整）
        m0 = _wrap(np.radians(-30.0) - k * np.radians(120.0))
        out.append((prn, dict(e=0.075, i0=np.radians(41.0), omega=np.radians(270.0) - 2 * np.pi,
                              lam=lam_node, m0=m0)))
    out.append((199, dict(e=0.0002, i0=np.radians(0.05), omega=0.0, lam=np.radians(127.0), m0=0.0)))
    ephs = []
    for prn, o in out:
        v = dict(wn=wn % 1024, sv_acc=0, sv_health=0, iodc=prn % 256, tgd=rng.uniform(-5e-9, 5e-9),
                 toc=toe, af2=0.0, af1=rng.uniform(-2e-12, 2e-12), af0=rng.uniform(-1e-4, 1e-4),
                 iode=prn % 256, crs=0.0, deltan=0.0, m0=o["m0"], cuc=0.0, e=o["e"], cus=0.0,
                 sqrta=sqrta, toe=toe, fit=0, cic=0.0, cis=0.0, i0=o["i0"], crc=0.0, omega=o["omega"],
                 omega0=0.0, omegadot=-3.0e-9, iode3=prn % 256, idot=0.0)
        # Ω0 = 地球固定の昇交点経度 + ωe·toe（週初めの値に換算）
        v["omega0"] = _wrap(o["lam"] + OMEGA_E * toe)
        if prn != 199:
            # 地上軌跡の中心経度が 136°E になるよう Ω0 を補正（離心率で軌跡がずれる分）
            eph, _ = _quantise(prn, v)
            tt = toe + np.arange(0, 86164, 300.0)
            r = sat_position(eph, tt)
            lon = np.arctan2(r[:, 1], r[:, 0])
            c = np.angle(np.mean(np.exp(1j * lon)))
            v["omega0"] = _wrap(v["omega0"] + _wrap(np.radians(136.0) - c))
        else:
            # GEO: 経度 127°E に合わせる
            eph, _ = _quantise(prn, v)
            r = sat_position(eph, np.array([toe]))
            c = np.arctan2(r[0, 1], r[0, 0])
            v["omega0"] = _wrap(v["omega0"] + _wrap(np.radians(127.0) - c))
        ephs.append(_quantise(prn, v))
    return ephs


def make_constellation(toe, wn):
    """Simplified 30-satellite constellation (6 planes × 5) with small perturbation terms to exercise the code"""
    rng = np.random.default_rng(7)
    ephs = []
    for plane in range(6):
        for slot in range(5):
            prn = plane * 5 + slot + 1
            v = dict(
                wn=wn % 1024, sv_acc=0, sv_health=0, iodc=prn + 40,
                tgd=rng.uniform(-1e-8, 1e-8), toc=toe,
                af2=0.0, af1=rng.uniform(-5e-12, 5e-12), af0=rng.uniform(-3e-4, 3e-4),
                iode=prn + 40, crs=rng.uniform(-80, 80), deltan=4.5e-9,
                m0=((slot * 72 + plane * 25 + 7) % 360 - 180) * PI / 180,
                cuc=rng.uniform(-5e-6, 5e-6), e=rng.uniform(0.002, 0.02), cus=rng.uniform(-5e-6, 5e-6),
                sqrta=5153.6 + rng.uniform(-0.5, 0.5), toe=toe, fit=0,
                cic=rng.uniform(-2e-7, 2e-7), omega0=((plane * 60 + 20) % 360 - 180) * PI / 180,
                cis=rng.uniform(-2e-7, 2e-7), i0=np.radians(55 + rng.uniform(-1, 1)),
                crc=rng.uniform(100, 300), omega=rng.uniform(-0.3, 0.3),
                omegadot=-8.0e-9, iode3=prn + 40, idot=rng.uniform(-3e-10, 3e-10),
            )
            ephs.append(_quantise(prn, v))
    return ephs


def nav_bits(q, t_frame0, n_sub, iono=None):
    """Bit stream (0/1) of n_sub subframes starting at frame start time t_frame0"""
    bits = []
    prev = (0, 0)
    for j in range(n_sub):
        sfid = j % 5 + 1
        t_start = t_frame0 + 6 * j
        tow = int(round((t_start + 6) / 6)) % 100800
        w = [[0] * 24 for _ in range(10)]
        w[0][:8] = PREAMBLE
        for i in range(17):
            w[1][i] = (tow >> (16 - i)) & 1
        for i in range(3):
            w[1][19 + i] = (sfid >> (2 - i)) & 1
        if sfid <= 3:
            encode_fields(sfid, q, w)
        elif sfid == 4 and iono is not None:
            # for testing, every subframe 4 carries page 18 (ionospheric parameters)
            w[2][0], w[2][1] = 0, 1
            encode_fields("iono", dict(svid=56, a0=iono[0][0], a1=iono[0][1], a2=iono[0][2], a3=iono[0][3],
                                       b0=iono[1][0], b1=iono[1][1], b2=iono[1][2], b3=iono[1][3]), w)
        for k in range(10):
            tx = encode_word(w[k], *prev, solve_t=(k in (1, 9)))
            bits += tx
            prev = (tx[28], tx[29])
    return np.array(bits, dtype=np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="sim_gps.bin")
    ap.add_argument("--fs", type=float, default=2.048e6)
    ap.add_argument("--dur", type=float, default=26.0, help="length [s]")
    ap.add_argument("--lat", type=float, default=32.8800)
    ap.add_argument("--lon", type=float, default=130.7500)
    ap.add_argument("--h", type=float, default=60.0)
    ap.add_argument("--ppm", type=float, default=0.8,
                    help="RTL-SDR crystal error [ppm] (applied to both LO and sample clock)")
    ap.add_argument("--cn0", type=float, nargs=2, default=[40.0, 47.0], help="C/N0 range [dB-Hz]")
    ap.add_argument("--maxsat", type=int, default=8, help="max number of GPS satellites")
    ap.add_argument("--qzss", action="store_true", help="add QZSS (みちびき) IGSO ×3 + GEO ×1")
    ap.add_argument("--lead", type=float, default=2.0, help="seconds before subframe 1 starts")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sow", type=float, default=347400.0,
                    help="GPS seconds of week at subframe 1 start (multiple of 30; changes the sky geometry)")
    ap.add_argument("--wn", type=int, default=2444, help="GPS week number")
    ap.add_argument("--drop-at", type=float, default=None, help="simulate a USB sample drop at this time [s]")
    ap.add_argument("--drop-samples", type=int, default=0, help="number of samples dropped")
    ap.add_argument("--drift", type=float, default=0.0,
                    help="crystal frequency drift [ppm/min] (simulates warm-up)")
    ap.add_argument("--iono", action="store_true",
                    help="add Klobuchar ionospheric delay (×--iono-scale) to the signal")
    ap.add_argument("--iono-scale", type=float, default=1.0,
                    help="actual delay = Klobuchar × this factor (model error test)")
    ap.add_argument("--page18", action="store_true", help="put Klobuchar coefficients in subframe 4")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    wn = a.wn
    T1 = float(a.sow)                  # subframe 1 start (multiple of 30 s)
    assert T1 % 30 == 0 and 1800 <= T1 < 604800 - 60, "--sow must be a multiple of 30"
    toe = T1 - 1800                    # ephemeris reference time 30 min before
    t0 = T1 - a.lead                   # receiver time of the first sample
    assert float(t0).is_integer()
    rx = llh2ecef(a.lat, a.lon, a.h)
    # typical daytime coefficients (quantised to the message LSB)
    IONO = ([1.1176e-08, 7.4506e-09, -5.9605e-08, -5.9605e-08],
            [9.0112e+04, 3.2768e+04, -1.9661e+05, -6.5536e+04])
    from rtlSDRigps.navmsg import decode_fields as _df
    _w = [[0] * 24 for _ in range(10)]
    encode_fields("iono", dict(svid=56, a0=IONO[0][0], a1=IONO[0][1], a2=IONO[0][2], a3=IONO[0][3],
                               b0=IONO[1][0], b1=IONO[1][1], b2=IONO[1][2], b3=IONO[1][3]), _w)
    _q = _df("iono", _w)
    IONO = ([_q["a0"], _q["a1"], _q["a2"], _q["a3"]], [_q["b0"], _q["b1"], _q["b2"], _q["b3"]])

    ephs = make_constellation(toe, wn)
    vis = []
    for eph, q in ephs:
        az, el = az_el(rx, sat_position(eph, t0))
        if el > 10:
            vis.append((el, az, eph, q))
    vis.sort(key=lambda v: -v[0])
    vis = vis[: a.maxsat]
    if a.qzss:
        for eph, q in make_qzss(toe, wn):
            az, el = az_el(rx, sat_position(eph, t0))
            if el > 10:
                vis.append((el, az, eph, q))
    print(f"visible satellites: " + ", ".join(f"{sat_name(v[2].prn)}(el {v[0]:.0f}°)" for v in vis))

    fs = a.fs
    eps = a.ppm * 1e-6
    N = int(a.dur * fs)
    grid = np.arange(0, a.dur + 0.002, 1e-3)    # 1 ms grid (relative time)
    sats = []
    for el, az, eph, q in vis:
        t = t0 + grid
        trop = tropo_delay(el)
        ion = (klobuchar(IONO[0], IONO[1], a.lat, a.lon, az, el, t0) * a.iono_scale) if a.iono else 0.0
        trop += ion
        delta = np.full_like(grid, -0.075)
        for _ in range(5):
            tau = t + delta
            rs = sat_position(eph, tau)
            th = OMEGA_E * (-delta)
            x = np.cos(th) * rs[:, 0] + np.sin(th) * rs[:, 1]
            y = -np.sin(th) * rs[:, 0] + np.cos(th) * rs[:, 1]
            rng_m = np.sqrt((x - rx[0]) ** 2 + (y - rx[1]) ** 2 + (rs[:, 2] - rx[2]) ** 2)
            delta = -(rng_m + trop) / C
        u = delta + sat_clock_true(eph, t + delta) - eph.tgd   # s − t (L1 includes TGD)
        cn0 = rng.uniform(*a.cn0)
        frame0 = T1 - 30
        bits = nav_bits(q, frame0, int((30 + a.dur) / 6) + 3, IONO if a.page18 else None)
        sats.append(dict(eph=eph, u=u, cn0=cn0, bits=bits, frame0=frame0, el=el, az=az, ion=ion,
                         dopp=float(-np.gradient(rng_m)[0] / 1e-3 / C * L1)))

    sigma = 20.0
    chunk = int(0.25 * fs)
    with open(a.out, "wb") as f:
        for s0 in range(0, N, chunk):
            n = np.arange(s0, min(s0 + chunk, N))
            sn = n / fs
            if a.drop_at is not None:
                sn = sn + np.where(sn >= a.drop_at, a.drop_samples / fs, 0.0)
            dr = a.drift * 1e-6 / 60.0         # [1/s²]
            trel = sn - (eps * sn + 0.5 * dr * sn ** 2)   # true time of sample n (1st order)
            sig = np.zeros(len(n), np.complex128)
            for s in sats:
                u = np.interp(trel, grid, s["u"])
                chips = np.floor((trel + u) * 1.023e6).astype(np.int64) % CODE_LEN
                bidx = np.floor((t0 - s["frame0"] + trel + u) * 50).astype(np.int64)
                d = 1 - 2 * s["bits"][bidx]
                ph = 2 * np.pi * (L1 * u - L1 * (eps * trel + 0.5 * dr * trel ** 2))
                A = np.sqrt(10 ** (s["cn0"] / 10) / fs * 2 * sigma ** 2)
                sig += A * d * ca_code(s["eph"].prn)[chips] * np.exp(1j * ph)
            sig += sigma * (rng.standard_normal(len(n)) + 1j * rng.standard_normal(len(n)))
            out = np.empty(2 * len(n), np.uint8)
            out[0::2] = np.clip(np.round(sig.real + 127.5), 0, 255)
            out[1::2] = np.clip(np.round(sig.imag + 127.5), 0, 255)
            f.write(out.tobytes())
    truth = dict(lat=a.lat, lon=a.lon, h=a.h, ecef=rx.tolist(), t0_tow=t0, wn=wn, ppm=a.ppm, drift_ppm_per_min=a.drift,
                 iono=dict(alpha=IONO[0], beta=IONO[1]) if a.iono else None,
                 sats=[dict(prn=s["eph"].prn, el=s["el"], az=s["az"], cn0=s["cn0"],
                            doppler_at_t0=s["dopp"] - L1 * eps, ion=s["ion"]) for s in sats])
    with open(os.path.splitext(a.out)[0] + "_truth.json", "w") as f:
        json.dump(truth, f, indent=1)
    print(f"wrote: {a.out} ({N} samples, {a.dur} s)")
    for s in truth["sats"]:
        print(f"  {sat_name(s['prn'])} el={s['el']:5.1f}° C/N0={s['cn0']:.1f} dB-Hz  apparent Doppler={s['doppler_at_t0']:+.0f} Hz"
              f"  iono={s['ion']:.1f} m")


if __name__ == "__main__":
    main()
