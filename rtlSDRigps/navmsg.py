# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""GPS LNAV navigation message: parity, subframe decoding, ephemeris
Reference: IS-GPS-200 §20.3.  Bit numbers are 1-based within a 30-bit word (d1..d24 = data, D25..D30 = parity).
"""
from dataclasses import dataclass
import numpy as np

PREAMBLE = [1, 0, 0, 0, 1, 0, 1, 1]
PI = 3.1415926535898  # value specified by IS-GPS-200

# Bit numbers for each parity bit (d1..d24)
_PAR = [
    (29, [1, 2, 3, 5, 6, 10, 11, 12, 13, 14, 17, 18, 20, 23]),
    (30, [2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 18, 19, 21, 24]),
    (29, [1, 3, 4, 5, 7, 8, 12, 13, 14, 15, 16, 19, 20, 22]),
    (30, [2, 4, 5, 6, 8, 9, 13, 14, 15, 16, 17, 20, 21, 23]),
    (30, [1, 3, 5, 6, 7, 9, 10, 14, 15, 16, 17, 18, 21, 22, 24]),
    (29, [3, 5, 6, 8, 9, 10, 11, 13, 15, 19, 22, 23, 24]),
]


def parity_bits(d, D29s, D30s):
    """d: 24 source data bits → 6 parity bits D25..D30"""
    out = []
    for star, idx in _PAR:
        p = D29s if star == 29 else D30s
        for i in idx:
            p ^= d[i - 1]
        out.append(p)
    return out


def check_word(w, D29s, D30s):
    """w: 30 received bits.  Returns (ok, d[24])"""
    d = [b ^ D30s for b in w[:24]]
    return parity_bits(d, D29s, D30s) == list(w[24:30]), d


def encode_word(d, D29s, D30s, solve_t=False):
    """Encode 24 source bits into 30 transmit bits.  If solve_t, pick d23,d24 so that D29=D30=0"""
    d = list(d)
    if solve_t:
        for a in (0, 1):
            for b in (0, 1):
                d[22], d[23] = a, b
                p = parity_bits(d, D29s, D30s)
                if p[4] == 0 and p[5] == 0:
                    break
            else:
                continue
            break
    p = parity_bits(d, D29s, D30s)
    return [b ^ D30s for b in d] + p


# ---- field definitions: (name, [(word, first bit, bit count), ...], signed, scale) ----
#      multiple segments are concatenated MSB first
FIELDS = {
    1: [
        ("wn", [(3, 1, 10)], False, 1),
        ("sv_acc", [(3, 13, 4)], False, 1),
        ("sv_health", [(3, 17, 6)], False, 1),
        ("iodc", [(3, 23, 2), (8, 1, 8)], False, 1),
        ("tgd", [(7, 17, 8)], True, 2.0 ** -31),
        ("toc", [(8, 9, 16)], False, 2.0 ** 4),
        ("af2", [(9, 1, 8)], True, 2.0 ** -55),
        ("af1", [(9, 9, 16)], True, 2.0 ** -43),
        ("af0", [(10, 1, 22)], True, 2.0 ** -31),
    ],
    2: [
        ("iode", [(3, 1, 8)], False, 1),
        ("crs", [(3, 9, 16)], True, 2.0 ** -5),
        ("deltan", [(4, 1, 16)], True, 2.0 ** -43 * PI),
        ("m0", [(4, 17, 8), (5, 1, 24)], True, 2.0 ** -31 * PI),
        ("cuc", [(6, 1, 16)], True, 2.0 ** -29),
        ("e", [(6, 17, 8), (7, 1, 24)], False, 2.0 ** -33),
        ("cus", [(8, 1, 16)], True, 2.0 ** -29),
        ("sqrta", [(8, 17, 8), (9, 1, 24)], False, 2.0 ** -19),
        ("toe", [(10, 1, 16)], False, 2.0 ** 4),
        ("fit", [(10, 17, 1)], False, 1),
    ],
    3: [
        ("cic", [(3, 1, 16)], True, 2.0 ** -29),
        ("omega0", [(3, 17, 8), (4, 1, 24)], True, 2.0 ** -31 * PI),
        ("cis", [(5, 1, 16)], True, 2.0 ** -29),
        ("i0", [(5, 17, 8), (6, 1, 24)], True, 2.0 ** -31 * PI),
        ("crc", [(7, 1, 16)], True, 2.0 ** -5),
        ("omega", [(7, 17, 8), (8, 1, 24)], True, 2.0 ** -31 * PI),
        ("omegadot", [(9, 1, 24)], True, 2.0 ** -43 * PI),
        ("iode3", [(10, 1, 8)], False, 1),
        ("idot", [(10, 9, 14)], True, 2.0 ** -43 * PI),
    ],
}


# subframe 4 page 18 (SV ID = 56): ionospheric parameters
IONO_FIELDS = [
    ("svid", [(3, 3, 6)], False, 1),
    ("a0", [(3, 9, 8)], True, 2.0 ** -30),
    ("a1", [(3, 17, 8)], True, 2.0 ** -27),
    ("a2", [(4, 1, 8)], True, 2.0 ** -24),
    ("a3", [(4, 9, 8)], True, 2.0 ** -24),
    ("b0", [(4, 17, 8)], True, 2.0 ** 11),
    ("b1", [(5, 1, 8)], True, 2.0 ** 14),
    ("b2", [(5, 9, 8)], True, 2.0 ** 16),
    ("b3", [(5, 17, 8)], True, 2.0 ** 16),
]
FIELDS["iono"] = IONO_FIELDS


def iono_from_subframes(subframes):
    """Return (alpha, beta) from subframe 4 page 18 if present, else None"""
    for sf in subframes:
        if sf.sfid == 4:
            p = decode_fields("iono", sf.words)
            if int(p["svid"]) == 56:
                return ([p["a0"], p["a1"], p["a2"], p["a3"]], [p["b0"], p["b1"], p["b2"], p["b3"]])
    return None


def _ffloat(s):
    return float(s.strip().replace("D", "E").replace("d", "E"))


def iono_from_rinex(path):
    """Read Klobuchar coefficients from a RINEX navigation file (v2: ION ALPHA/BETA,
    v3: IONOSPHERIC CORR GPSA/GPSB, v4: '> ION G.. LNAV' records)"""
    alpha = beta = None
    lines = open(path, errors="ignore").read().splitlines()
    for i, ln in enumerate(lines):
        label = ln[60:].strip()
        if label == "ION ALPHA":
            alpha = [_ffloat(ln[2 + 12 * k: 14 + 12 * k]) for k in range(4)]
        elif label == "ION BETA":
            beta = [_ffloat(ln[2 + 12 * k: 14 + 12 * k]) for k in range(4)]
        elif label == "IONOSPHERIC CORR" and ln.startswith("GPSA"):
            alpha = [_ffloat(ln[5 + 12 * k: 17 + 12 * k]) for k in range(4)]
        elif label == "IONOSPHERIC CORR" and ln.startswith("GPSB"):
            beta = [_ffloat(ln[5 + 12 * k: 17 + 12 * k]) for k in range(4)]
        elif ln.startswith("> ION G") and "LNAV" in ln and i + 2 < len(lines):
            # RINEX 4: line 1 = epoch (23 columns) + α0..α2, line 2 = α3 β0 β1 β2, line 3 = β3 ...
            def fields(s, start, n):
                out = []
                for k in range(n):
                    f = s[start + 19 * k: start + 19 * (k + 1)]
                    if f.strip():
                        out.append(_ffloat(f))
                return out
            v = fields(lines[i + 1], 23, 3) + fields(lines[i + 2], 4, 4) + fields(lines[i + 3], 4, 1)
            if len(v) >= 8:
                alpha, beta = v[0:4], v[4:8]
        if alpha and beta:
            return alpha, beta
        if label == "END OF HEADER" and alpha and beta:
            break
    return (alpha, beta) if alpha and beta else None


def _get_bits(words, word, first, n):
    v = 0
    for i in range(n):
        v = (v << 1) | words[word - 1][first - 1 + i]
    return v


def decode_fields(sfid, words):
    """words: list of 10 × 24 data bits"""
    res = {}
    for name, segs, signed, scale in FIELDS.get(sfid, []):
        v, nbits = 0, 0
        for w, f, n in segs:
            v = (v << n) | _get_bits(words, w, f, n)
            nbits += n
        if signed and v >= 1 << (nbits - 1):
            v -= 1 << nbits
        res[name] = v * scale
    return res


def encode_fields(sfid, values, words):
    """Write values into words (10 × 24 lists).  Values are quantised to the LSB."""
    for name, segs, signed, scale in FIELDS[sfid]:
        nbits = sum(n for _, _, n in segs)
        v = int(round(values[name] / scale))
        if signed:
            assert -(1 << (nbits - 1)) <= v < (1 << (nbits - 1)), name
            v &= (1 << nbits) - 1
        else:
            assert 0 <= v < (1 << nbits), (name, v)
        pos = nbits
        for w, f, n in segs:
            pos -= n
            seg = (v >> pos) & ((1 << n) - 1)
            for i in range(n):
                words[w - 1][f - 1 + i] = (seg >> (n - 1 - i)) & 1


def how_fields(d):
    tow = 0
    for b in d[0:17]:
        tow = (tow << 1) | b
    sfid = (d[19] << 2) | (d[20] << 1) | d[21]
    return tow, sfid


@dataclass
class Subframe:
    bit_index: int      # position of the subframe's first bit in the bit sequence
    sfid: int
    tow: int            # TOW count in HOW (×6 s = start time of the *next* subframe)
    words: list         # 10 × 24 data bits

    @property
    def t_start(self):
        """GPS time of week at the start of this subframe [s]"""
        return self.tow * 6.0 - 6.0


def find_subframes(bits):
    """bits: 0/1 array (polarity unknown).  Return all subframes that pass parity on every word"""
    bits = [int(b) for b in bits]
    res = []
    i = 2
    n = len(bits)
    while i + 300 <= n:
        D30s = bits[i - 1]
        if [b ^ D30s for b in bits[i: i + 8]] == PREAMBLE:
            D29s = bits[i - 2]
            words = []
            ok = True
            for w in range(10):
                wb = bits[i + 30 * w: i + 30 * w + 30]
                good, d = check_word(wb, D29s, D30s)
                if not good:
                    ok = False
                    break
                words.append(d)
                D29s, D30s = wb[28], wb[29]
            if ok:
                tow, sfid = how_fields(words[1])
                if 1 <= sfid <= 5:
                    res.append(Subframe(i, sfid, tow, words))
                    i += 300
                    continue
        i += 1
    return res


@dataclass
class Ephemeris:
    prn: int
    wn: int; toc: float; af0: float; af1: float; af2: float; tgd: float; iodc: int
    iode: int; crs: float; deltan: float; m0: float; cuc: float; e: float; cus: float
    sqrta: float; toe: float; cic: float; omega0: float; cis: float; i0: float
    crc: float; omega: float; omegadot: float; idot: float; sv_health: int = 0


def ephemeris_from_subframes(prn, subframes):
    """Assemble an ephemeris from subframes 1, 2, 3 whose IODs agree (order does not matter).
    Uses the most recent set."""
    latest = {}
    for sf in subframes:
        if sf.sfid in (1, 2, 3):
            latest.setdefault(sf.sfid, []).append(decode_fields(sf.sfid, sf.words))
    if not all(k in latest for k in (1, 2, 3)):
        return None
    for s2 in reversed(latest[2]):
        for s3 in reversed(latest[3]):
            if s3["iode3"] != s2["iode"]:
                continue
            for s1 in reversed(latest[1]):
                if (int(s1["iodc"]) & 0xFF) == s2["iode"]:
                    p = {**s1, **s2, **s3}
                    return Ephemeris(prn=prn, wn=int(p["wn"]), toc=p["toc"], af0=p["af0"],
                                     af1=p["af1"], af2=p["af2"], tgd=p["tgd"], iodc=int(p["iodc"]),
                                     iode=int(p["iode"]), crs=p["crs"], deltan=p["deltan"],
                                     m0=p["m0"], cuc=p["cuc"], e=p["e"], cus=p["cus"],
                                     sqrta=p["sqrta"], toe=p["toe"], cic=p["cic"],
                                     omega0=p["omega0"], cis=p["cis"], i0=p["i0"], crc=p["crc"],
                                     omega=p["omega"], omegadot=p["omegadot"], idot=p["idot"],
                                     sv_health=int(p["sv_health"]))
    return None
