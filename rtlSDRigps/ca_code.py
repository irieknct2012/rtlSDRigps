# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""L1 C/A コード生成 (GPS: IS-GPS-200 Table 3-Ia / QZSS: IS-QZSS-PNT)

GPS PRN 1-32 と みちびき (QZSS) PRN 193-202 に対応。
C/A コード = G1 XOR (G2 を PRN ごとの遅延チップ数だけずらしたもの)。
G2 の遅延で表す方法は、GPS の「2つのタップ」の方法と同じコードになる。
"""
import numpy as np

# G2 遅延（チップ数）
G2_DELAY = {
    # GPS PRN 1..32
    1: 5, 2: 6, 3: 7, 4: 8, 5: 17, 6: 18, 7: 139, 8: 140, 9: 141, 10: 251,
    11: 252, 12: 254, 13: 255, 14: 256, 15: 257, 16: 258, 17: 469, 18: 470, 19: 471, 20: 472,
    21: 473, 22: 474, 23: 509, 24: 512, 25: 513, 26: 514, 27: 515, 28: 516, 29: 859, 30: 860,
    31: 861, 32: 862,
    # QZSS (みちびき) PRN 193..202
    193: 339, 194: 208, 195: 711, 196: 189, 197: 263, 198: 537, 199: 663, 200: 942,
    201: 173, 202: 900,
}

GPS_PRNS = list(range(1, 33))
QZSS_PRNS = list(range(193, 203))
ALL_PRNS = GPS_PRNS + QZSS_PRNS

CHIP_RATE = 1.023e6
CODE_LEN = 1023

_cache = {}
_g1 = None
_g2 = None


def is_qzss(prn: int) -> bool:
    return 193 <= prn <= 202


def sat_name(prn: int) -> str:
    """表示用の衛星名 (GPS: G05, QZSS: J01 = PRN193 …)"""
    return f"J{prn - 192:02d}" if is_qzss(prn) else f"G{prn:02d}"


def _mseq(taps):
    r = [1] * 10
    out = np.empty(CODE_LEN, dtype=np.int8)
    for i in range(CODE_LEN):
        out[i] = r[9]
        f = 0
        for t in taps:
            f ^= r[t - 1]
        r = [f] + r[:9]
    return out


def ca_code(prn: int) -> np.ndarray:
    """1023チップの C/A コードを ±1 (int8) で返す。論理0→+1, 論理1→-1"""
    global _g1, _g2
    if prn in _cache:
        return _cache[prn]
    if prn not in G2_DELAY:
        raise ValueError(f"未対応の PRN: {prn} (GPS 1-32, QZSS 193-202)")
    if _g1 is None:
        _g1 = _mseq([3, 10])                  # 1 + x^3 + x^10
        _g2 = _mseq([2, 3, 6, 8, 9, 10])      # 1+x^2+x^3+x^6+x^8+x^9+x^10
    c = _g1 ^ np.roll(_g2, G2_DELAY[prn])
    code = (1 - 2 * c).astype(np.int8)
    _cache[prn] = code
    return code


def first10_octal(prn: int) -> str:
    """先頭10チップを8進表記（IS-GPS-200 / IS-QZSS の表と照合用）"""
    bits = (1 - ca_code(prn)[:10]) // 2
    return oct(int("".join(str(b) for b in bits), 2))[2:]


def parse_prns(s: str):
    """'1-32,193-202' や 'gps', 'qzss', 'all' を PRN リストに"""
    s = s.strip().lower()
    if s in ("all", ""):
        return list(ALL_PRNS)
    if s == "gps":
        return list(GPS_PRNS)
    if s in ("qzss", "qzs", "j"):
        return list(QZSS_PRNS)
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if part in ("gps",):
            out += GPS_PRNS
        elif part in ("qzss", "qzs", "j"):
            out += QZSS_PRNS
        elif "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    bad = [p for p in out if p not in G2_DELAY]
    if bad:
        raise ValueError(f"未対応の PRN: {bad}")
    return sorted(set(out))


def sampled_code(prn: int, fs: float, n: int, code_phase0: float = 0.0, code_rate: float = CHIP_RATE):
    """サンプリング周波数 fs で n サンプル分の C/A コード"""
    idx = np.floor(code_phase0 + np.arange(n) * code_rate / fs).astype(np.int64) % CODE_LEN
    return ca_code(prn)[idx]
