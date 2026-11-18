# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""RTL-SDR 水晶（TCXO）の周波数誤差・安定度の評価

  python -m rtlSDRigps gps.bin --json result.json --save-track track.npz
  python tools/clock_analysis.py result.json track.npz --ref 32.876928495 130.747742608 122.630

2通りの独立な推定:
  (A) 搬送波: 追尾ドップラ − 予測ドップラ（衛星軌道・衛星時計・既知の受信位置から計算）
      → 全衛星に共通な残差 = LO の周波数誤差   ε = −Δf / f_L1
  (B) コード: 測位で得た受信機時計バイアス b(t) の傾き
      → サンプルクロックの周波数誤差          ε = (db/dt) / c
RTL-SDR は LO もサンプルクロックも同じ 28.8 MHz 水晶から作るので、(A) と (B) は一致するはず。
"""
import argparse
import json
import os
import sys
import warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rtlSDRigps.navmsg import Ephemeris
from rtlSDRigps.receiver import clock_jumps
from rtlSDRigps.orbit import sat_position, sat_clock_true, llh2ecef, OMEGA_E, C

L1 = 1575.42e6
LAM = C / L1


def geo_range(eph, rx, t_rx):
    """受信時刻 t_rx における幾何距離（光行差・サニャック込み）"""
    d = 0.075
    for _ in range(4):
        rs = sat_position(eph, t_rx - d)
        th = OMEGA_E * d
        sr = np.array([np.cos(th) * rs[0] + np.sin(th) * rs[1], -np.sin(th) * rs[0] + np.cos(th) * rs[1], rs[2]])
        r = np.linalg.norm(sr - rx)
        d = r / C
    return r, t_rx - d


def predicted_doppler(eph, rx, t, h=0.5):
    r1, _ = geo_range(eph, rx, t - h)
    r2, tt = geo_range(eph, rx, t + h)
    rdot = (r2 - r1) / (2 * h)
    ddts = (sat_clock_true(eph, tt + h) - sat_clock_true(eph, tt - h)) / (2 * h)
    return -rdot / LAM + L1 * ddts


def adev_freq(y, tau0, taus):
    """周波数データ y（平均間隔 tau0）からのオーバーラップ・アラン偏差"""
    out = []
    x = np.concatenate([[0], np.cumsum(y) * tau0])   # 位相に積分
    for m in taus:
        if 2 * m >= len(x):
            out.append(np.nan)
            continue
        d = x[2 * m:] - 2 * x[m:-m] + x[:-2 * m]
        out.append(np.sqrt(np.mean(d ** 2) / (2 * (m * tau0) ** 2)))
    return np.array(out)


def adev_phase(x, tau0, taus):
    out = []
    for m in taus:
        if 2 * m >= len(x):
            out.append(np.nan)
            continue
        d = x[2 * m:] - 2 * x[m:-m] + x[:-2 * m]
        out.append(np.sqrt(np.mean(d ** 2) / (2 * (m * tau0) ** 2)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result", help="rtlSDRigps --json の出力")
    ap.add_argument("track", help="rtlSDRigps --save-track の出力 (.npz)")
    ap.add_argument("--ref", type=float, nargs=3, metavar=("LAT", "LON", "H"),
                    help="基準位置（楕円体高）。省略時は測位結果の平均")
    ap.add_argument("--bin", type=float, default=1.0, help="平均化の単位 [s]")
    ap.add_argument("--window", type=float, default=30.0, help="(B) の傾きを求める窓 [s]")
    ap.add_argument("--tmin", type=float, default=None, help="解析に使う区間の開始 [s]（録音先頭から）")
    ap.add_argument("--tmax", type=float, default=None, help="解析に使う区間の終了 [s]")
    ap.add_argument("-o", "--out", default="clock_analysis.png")
    a = ap.parse_args()

    R = json.load(open(a.result))
    T = np.load(a.track)
    fs = float(T["fs"])
    S = R["solutions"]
    if a.tmin is not None:
        S = [s for s in S if s["sample"] / fs >= a.tmin]
    if a.tmax is not None:
        S = [s for s in S if s["sample"] / fs <= a.tmax]
    if len(S) < 10:
        raise SystemExit("測位エポックが少なすぎます")
    if a.ref:
        rx = llh2ecef(*a.ref)
        ref_txt = f"基準 {a.ref[0]:.7f}, {a.ref[1]:.7f}, h={a.ref[2]:.2f} m"
    else:
        rx = np.mean([s["ecef"] for s in S], axis=0)
        ref_txt = "基準 = 測位平均"

    ns = np.array([s["sample"] for s in S], float)
    tow = np.array([s["tow"] for s in S])           # 推定した真の受信時刻
    bias_m, jumps = clock_jumps((ns - ns[0]) / fs, np.array([s["clock_bias_m"] for s in S]), fs)
    bias = bias_m / C
    for j in jumps:
        print(f"受信機時計のとび t≈{j['t']:.1f} s: {j['jump_us']:+.2f} µs（≈{j['samples']:.0f} サンプル欠落）→ 補正して評価")
    p = np.polyfit(ns, tow, 2)                        # n → 真の時刻（外挿用に2次式）

    ephs = {}
    keys = Ephemeris.__dataclass_fields__.keys()
    for ch in R["channels"]:
        if ch["ephemeris"]:
            e = ch["ephemeris"]
            ephs[ch["prn"]] = Ephemeris(**{k: e[k] for k in keys if k in e})

    # ---- (A) 搬送波 ----
    t_all = np.polyval(p, ns) - np.polyval(p, ns[0])
    t_end = (ns[-1] - ns[0]) / fs
    edges = np.arange(0, t_end + a.bin, a.bin)
    per_sat = {}
    for prn in T["prns"]:
        prn = int(prn)
        if prn not in ephs:
            continue
        n = T[f"n_{prn}"]
        f = T[f"f_{prn}"]
        keep = (n >= ns[0]) & (n <= ns[-1])
        n, f = n[keep], f[keep]
        t = np.polyval(p, n)
        # 予測は1秒ごとに計算して補間（軌道計算の回数を減らす）
        tg = np.arange(t.min() - 1, t.max() + 2, 1.0)
        fg = np.array([predicted_doppler(ephs[prn], rx, ti) for ti in tg])
        res = f - np.interp(t, tg, fg)
        trel = t - np.polyval(p, ns[0])
        k = np.digitize(trel, edges) - 1
        m = np.full(len(edges) - 1, np.nan)
        for i in range(len(m)):
            sel = (k == i) & (trel > 1.0)              # 最初の1秒（引き込み）は除外
            if sel.sum() >= max(2, int(0.5 * a.bin / 0.1)):
                m[i] = res[sel].mean()
        per_sat[prn] = m
    M = np.array(list(per_sat.values()))
    common = np.nanmedian(M, axis=0)
    tc = 0.5 * (edges[:-1] + edges[1:])
    ok = ~np.isnan(common)
    eps_A = -common / L1                              # 無次元
    spread = np.nanstd(M - common[None, :], axis=1)   # 衛星ごとの残差ばらつき [Hz]

    # ---- (B) 時計バイアス ----
    tb = (ns - ns[0]) / fs
    w = a.window
    tB, eps_B = [], []
    for t0 in np.arange(0, tb[-1] - w + 1e-9, w / 2):
        sel = (tb >= t0) & (tb < t0 + w)
        if sel.sum() >= 5:
            tB.append(t0 + w / 2)
            eps_B.append(np.polyfit(tb[sel], bias[sel], 1)[0])
    tB, eps_B = np.array(tB), np.array(eps_B)
    k_all = np.polyfit(tb, bias, 1)[0]

    # ---- 統計 ----
    eA = eps_A[ok]
    tA = tc[ok]
    drift = np.polyfit(tA, eA, 1)[0] * 60 if len(eA) > 5 else np.nan
    taus = np.unique(np.round(np.logspace(0, np.log10(max(len(eA) // 3, 1)), 20)).astype(int))
    adA = adev_freq(eA - eA.mean(), a.bin, taus)
    eA_d = eA - np.polyval(np.polyfit(tA, eA, 1), tA) if len(eA) > 5 else eA - eA.mean()
    adA_d = adev_freq(eA_d, a.bin, taus)            # 線形ドリフト除去後
    dt_sol = np.median(np.diff(tb))
    tausB = np.unique(np.round(np.logspace(0, np.log10(max(len(bias) // 3, 1)), 20)).astype(int))
    adB = adev_phase(bias, dt_sol, tausB)

    print(f"{ref_txt}")
    print(f"解析区間 {tb[-1]/60:.1f} 分, 衛星 {len(per_sat)} 機")
    print("\n(A) 搬送波から（LO）")
    print(f"  平均周波数誤差   {eA.mean()*1e6:+.4f} ppm  （L1 で {-eA.mean()*L1:+.1f} Hz）")
    print(f"  最大−最小        {(eA.max()-eA.min())*1e9:.1f} ppb")
    print(f"  線形ドリフト     {drift*1e9:+.2f} ppb/分")
    print("  衛星ごとの残差ばらつき [Hz]: " + ", ".join(f"PRN{p_}:{s_:.2f}" for p_, s_ in zip(per_sat, spread)))
    print("\n(B) 受信機時計バイアスから（サンプルクロック）")
    print(f"  全区間の傾き     {k_all*1e6:+.4f} ppm")
    print(f"  (A)との差        {(k_all - eA.mean())*1e9:+.1f} ppb")
    print("\nアラン偏差 σy(τ)    (A)そのまま / (A)ドリフト除去後 / (B)")
    for tau in (1, 10, 100):
        iA = np.where(taus * a.bin == tau)[0]
        iB = np.where(np.isclose(tausB * dt_sol, tau))[0]
        sA = f"{adA[iA[0]]:.2e}" if len(iA) and not np.isnan(adA[iA[0]]) else "   -    "
        sB = f"{adB[iB[0]]:.2e}" if len(iB) and not np.isnan(adB[iB[0]]) else "   -    "
        sD = f"{adA_d[iA[0]]:.2e}" if len(iA) and not np.isnan(adA_d[iA[0]]) else "   -    "
        print(f"  τ={tau:4d} s   {sA}   {sD}   {sB}")

    out = dict(eps_mean_ppm=float(eA.mean() * 1e6), drift_ppb_per_min=float(drift * 1e9),
               clock_slope_ppm=float(k_all * 1e6),
               adev_carrier=dict(tau=(taus * a.bin).tolist(), adev=adA.tolist(), adev_detrended=adA_d.tolist()),
               adev_clock=dict(tau=(tausB * dt_sol).tolist(), adev=adB.tolist()))
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(out, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].plot(tA / 60, eA * 1e6, ".", ms=3, label="(A) carrier (LO)")
    if len(tB):
        ax[0, 0].plot(tB / 60, eps_B * 1e6, "o-", ms=4, label=f"(B) clock bias slope ({w:.0f} s)")
    ax[0, 0].set_xlabel("time [min]"); ax[0, 0].set_ylabel("frequency error [ppm]")
    ax[0, 0].set_title("crystal frequency error"); ax[0, 0].legend(); ax[0, 0].grid(alpha=.3)
    for prn, m in per_sat.items():
        ax[0, 1].plot(tc / 60, m - common, lw=0.7, label=f"PRN{prn}")
    ax[0, 1].set_xlabel("time [min]"); ax[0, 1].set_ylabel("Hz")
    ax[0, 1].set_title("per-satellite Doppler residual minus common"); ax[0, 1].legend(fontsize=7, ncol=3)
    ax[0, 1].grid(alpha=.3)
    ax[1, 0].plot(tb / 60, (bias - np.polyval(np.polyfit(tb, bias, 1), tb)) * 1e9, lw=0.7)
    ax[1, 0].set_xlabel("time [min]"); ax[1, 0].set_ylabel("ns")
    ax[1, 0].set_title("clock bias minus linear fit"); ax[1, 0].grid(alpha=.3)
    ax[1, 1].loglog(taus * a.bin, adA, "o-", label="(A) carrier")
    ax[1, 1].loglog(taus * a.bin, adA_d, "^-", label="(A) carrier, drift removed")
    ax[1, 1].loglog(tausB * dt_sol, adB, "s-", label="(B) clock bias (code)")
    ax[1, 1].set_xlabel("τ [s]"); ax[1, 1].set_ylabel("σy(τ)"); ax[1, 1].set_title("Allan deviation")
    ax[1, 1].grid(which="both", alpha=.3); ax[1, 1].legend()
    fig.tight_layout(); fig.savefig(a.out, dpi=110)
    print(f"\n図: {a.out}")


if __name__ == "__main__":
    main()
