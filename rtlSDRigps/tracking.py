# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""Tracking: one channel, 2nd-order DLL + FLL-assisted Costas PLL
 1回のループ = C/A コード1周期 (1 ms)。各周期について
   - E/P/L 相関値
   - その周期のコード先頭が入力の何サンプル目か（小数）→ 擬似距離に使う
 を記録する。
"""
from dataclasses import dataclass, field
import numpy as np
from .ca_code import ca_code, CHIP_RATE, CODE_LEN

L1 = 1575.42e6


@dataclass
class TrackResult:
    prn: int
    I_P: np.ndarray
    Q_P: np.ndarray
    E: np.ndarray
    L: np.ndarray
    carr_freq: np.ndarray       # Hz
    code_freq: np.ndarray       # chip/s
    code_start: np.ndarray      # 各 ms のコード先頭サンプル位置（小数）
    pll_lock: np.ndarray        # 20ms 平均の位相ロック指標 (−1..1)
    lost: bool = False          # ロック喪失で打ち切ったか


def track(iq, fs, prn, code_start_sample, doppler, duration_ms=None,
          pll_bw=(18.0, 15.0), fll_bw=(10.0, 0.0), dll_bw=(2.0, 1.0),
          pull_in_ms=1000, el_spacing=0.5, verbose=False, stop_on_loss=True,
          loss_threshold=0.3, loss_ms=600) -> TrackResult:
    code = ca_code(prn).astype(np.float32)
    code_ext = np.concatenate([code[-1:], code, code[:2]])  # 先頭に1つ、末尾に2つ拡張
    T = 1e-3

    ptr = int(code_start_sample)
    rem_code = 0.0            # ブロック先頭でのコード位相 [chip]
    rem_carr = 0.0            # ブロック先頭での搬送波位相 [rad]
    carr_freq = doppler
    vel = 2 * np.pi * doppler  # PLL/FLL の周波数積分器 [rad/s]
    dll_acc = 0.0
    code_freq = CHIP_RATE * (1 + doppler / L1)
    prev_P = None

    max_ms = int((iq.n - ptr) / fs * 1000) - 2
    if duration_ms is not None:
        max_ms = min(max_ms, duration_ms)

    out = {k: np.zeros(max_ms) for k in ("I", "Q", "E", "L", "cf", "kf", "cs")}
    lost = False
    sI = sQ = 0.0
    lock_avg = 1.0
    low_ms = 0
    for k in range(max_ms):
        pull = k < pull_in_ms
        Bp = pll_bw[0] if pull else pll_bw[1]
        Bf = fll_bw[0] if pull else fll_bw[1]
        Bd = dll_bw[0] if pull else dll_bw[1]

        step = code_freq / fs
        blk = int(np.ceil((CODE_LEN - rem_code) / step))
        try:
            x = iq.read(ptr, blk)
        except EOFError:
            max_ms = k
            break
        out["cs"][k] = ptr - rem_code / step   # このコード周期の先頭サンプル位置

        tc = rem_code + step * np.arange(blk)
        ip = np.floor(tc).astype(np.int64) + 1
        ie = np.floor(tc + el_spacing).astype(np.int64) + 1
        il = np.floor(tc - el_spacing).astype(np.int64) + 1
        ph = rem_carr + 2 * np.pi * carr_freq * np.arange(blk + 1) / fs
        bb = x * np.exp(-1j * ph[:blk]).astype(np.complex64)

        P = np.dot(bb, code_ext[ip])
        E = np.dot(bb, code_ext[ie])
        L = np.dot(bb, code_ext[il])

        rem_code = rem_code + step * blk - CODE_LEN
        rem_carr = ph[blk] % (2 * np.pi)
        ptr += blk

        # --- 搬送波ループ (Costas PLL + FLL) ---
        Ip, Qp = P.real, P.imag
        ep = np.arctan(Qp / Ip) if Ip != 0 else 0.0           # rad, データ符号に不感
        ef = 0.0
        if prev_P is not None and Bf > 0:
            dot = prev_P.real * Ip + prev_P.imag * Qp
            cross = prev_P.real * Qp - Ip * prev_P.imag
            ef = (np.arctan(cross / dot) if dot != 0 else 0.0) / T   # rad/s
        prev_P = P
        wp = Bp / 0.53
        wf = Bf / 0.25
        vel += T * (wp ** 2 * ep + wf * ef)
        carr_freq = (vel + 1.414 * wp * ep) / (2 * np.pi)

        # --- code loop (2nd-order DLL + carrier aiding) ---
        aE, aL = abs(E), abs(L)
        ed = (aE - aL) / (aE + aL) if (aE + aL) > 0 else 0.0
        err_chip = ed * (1 - el_spacing)
        wd = Bd / 0.53
        dll_acc += T * wd ** 2 * err_chip            # rate-offset integrator [chip/s]
        code_freq = CHIP_RATE * (1 + carr_freq / L1) + dll_acc + 1.414 * wd * err_chip

        out["I"][k], out["Q"][k] = Ip, Qp
        # --- ロック監視（20 ms ごと）: 全チャネル同時の喪失はサンプル欠落の典型 ---
        sI += abs(Ip); sQ += abs(Qp)
        if (k + 1) % 20 == 0:
            ind = (sI * sI - sQ * sQ) / max(sI * sI + sQ * sQ, 1e-12)
            lock_avg = 0.8 * lock_avg + 0.2 * ind
            sI = sQ = 0.0
            if stop_on_loss and k > pull_in_ms + 500:
                low_ms = low_ms + 20 if lock_avg < loss_threshold else 0
                if low_ms >= loss_ms:
                    lost = True
                    max_ms = max(k - low_ms - 300, 0)   # 喪失前の確実な区間だけ残す
                    break
        out["E"][k], out["L"][k] = aE, aL
        out["cf"][k], out["kf"][k] = carr_freq, code_freq
        if verbose and k % 5000 == 0:
            print(f"  PRN{prn:3d} {k/1000:5.1f}s  dopp={carr_freq:8.1f} Hz")

    sl = slice(0, max_ms)
    I, Q = out["I"][sl], out["Q"][sl]
    nb = len(I) // 20
    lock = np.zeros(len(I))
    if nb:
        Ib = np.abs(I[: nb * 20].reshape(nb, 20)).sum(1)
        Qb = np.abs(Q[: nb * 20].reshape(nb, 20)).sum(1)
        ind = (Ib ** 2 - Qb ** 2) / np.maximum(Ib ** 2 + Qb ** 2, 1e-12)
        lock[: nb * 20] = np.repeat(ind, 20)
        lock[nb * 20:] = ind[-1]          # last partial 20 ms block: keep the previous value
    return TrackResult(prn, I, Q, out["E"][sl], out["L"][sl], out["cf"][sl], out["kf"][sl],
                       out["cs"][sl], lock, lost)
