# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""捕捉 (Acquisition): FFT による並列コード位相探索
 1 ms coherent integration × n_noncoh non-coherent sums (default 40)でドップラ×コード位相の2次元探索。
 その後、コードを剥がした信号を2乗(データ符号除去)して FFT し、周波数を細かく推定する。
"""
from dataclasses import dataclass
import numpy as np
from .ca_code import sampled_code, CHIP_RATE

L1 = 1575.42e6


@dataclass
class AcqResult:
    prn: int
    detected: bool
    metric: float        # 1位ピーク / 2位ピーク
    code_start: int      # 探索区間先頭からのコード先頭サンプル位置
    doppler: float       # Hz（LO誤差を含む見かけのドップラ）
    surface: np.ndarray = None


def acquire(x: np.ndarray, fs: float, prn: int, dopp_range=10000.0, dopp_step=250.0,
            n_noncoh=40, threshold=2.0, keep_surface=False) -> AcqResult:
    N = int(round(fs * 1e-3))
    blocks = x[: N * n_noncoh].reshape(n_noncoh, N)
    code = sampled_code(prn, fs, N).astype(np.float32)
    C = np.conj(np.fft.fft(code))
    t = np.arange(N) / fs
    dopps = np.arange(-dopp_range, dopp_range + 1e-6, dopp_step)
    surf = np.zeros((len(dopps), N), dtype=np.float32)
    for i, fd in enumerate(dopps):
        # 各ブロック先頭の位相の違いは非コヒーレント加算なので無視してよい
        bb = blocks * np.exp(-2j * np.pi * fd * t)[None, :]
        r = np.fft.ifft(np.fft.fft(bb, axis=1) * C[None, :], axis=1)
        surf[i] = np.sum(np.abs(r) ** 2, axis=0)

    fi, ki = np.unravel_index(np.argmax(surf), surf.shape)
    peak = surf[fi, ki]
    # 2位ピーク: 同じドップラ列で ±1チップ以外の最大
    spc = int(np.ceil(fs / CHIP_RATE)) + 1
    row = surf[fi].copy()
    excl = (np.arange(N) - ki) % N
    row[(excl <= spc) | (excl >= N - spc)] = 0
    second = row.max()
    metric = float(peak / second) if second > 0 else np.inf
    det = metric > threshold

    fd = float(dopps[fi])
    if det:
        fd = fine_frequency(x, fs, prn, ki, fd)
    return AcqResult(prn, det, metric, int(ki), fd, surf if keep_surface else None)


def fine_frequency(x, fs, prn, code_start, fd_coarse, ms=40, search=150.0):
    """コード剥ぎ取り → 小ブロック平均 → 2乗(BPSK除去) → FFT で周波数を精密化"""
    n = min(int(round(fs * 1e-3 * ms)), len(x) - code_start)
    seg = x[code_start: code_start + n]
    t = np.arange(len(seg)) / fs
    code = sampled_code(prn, fs, len(seg), 0.0, CHIP_RATE * (1 + fd_coarse / L1))
    bb = seg * code * np.exp(-2j * np.pi * fd_coarse * t)
    dec = 64
    m = len(bb) // dec
    y = bb[: m * dec].reshape(m, dec).sum(axis=1)
    fs2 = fs / dec
    nfft = 1 << 15
    Y = np.abs(np.fft.fft(y ** 2, nfft))
    f = np.fft.fftfreq(nfft, 1 / fs2)
    sel = np.abs(f) <= 2 * search
    k = np.argmax(np.where(sel, Y, 0))
    return fd_coarse + f[k] / 2.0


def acquire_all(x, fs, prns=None, **kw):
    from .ca_code import ALL_PRNS
    prns = ALL_PRNS if prns is None else prns
    return [acquire(x, fs, p, **kw) for p in prns]
