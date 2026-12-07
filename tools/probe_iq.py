# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""IQ ファイルの形式とサンプリング周波数を調べる（録音条件がわからないファイル用）

使い方:  python tools/probe_iq.py gps_l1.bin
  1. ファイルの先頭を見て WAV か生データかを判定
  2. 値の分布から uint8（rtl_sdr の標準）か int8 かを判定
  3. よく使われるサンプリング周波数を順に試し、GPS 衛星がいちばん多く捕捉できるものを選ぶ
最後に rtlSDRigps に渡すオプション（--fs, --fmt, --skip）を表示する。
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rtlSDRigps.acquisition import acquire  # noqa: E402

CANDIDATES = [2.048e6, 2.4e6, 2.5e6, 2.56e6, 2.0e6, 1.024e6, 1.2e6, 1.92e6, 2.88e6, 3.2e6]


def main(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(64)
    print(f"File: {path}  {size / 1e6:.1f} MB")
    if head[:4] == b"RIFF":
        print("  WAV file (SDR# / SDR++ recording?). rtlSDRigps reads raw rtl_sdr files only.")
        print("  Record again with:  rtl_sdr -f 1575420000 -s 2048000 -g 40 -n 122880000 gps.bin")
        return 2

    raw = np.memmap(path, dtype=np.uint8, mode="r")
    probe = np.asarray(raw[min(len(raw) // 2, 4_000_000): min(len(raw) // 2, 4_000_000) + 2_000_000])
    m8 = probe.mean()
    as_i8 = probe.view(np.int8).astype(np.float32)
    fmt = "u8" if abs(m8 - 127.5) < abs(as_i8.mean()) + 20 else "i8"
    x = probe.astype(np.float32) - 127.5 if fmt == "u8" else as_i8
    clip = np.mean((probe == 0) | (probe == 255)) * 100 if fmt == "u8" else np.mean(np.abs(as_i8) >= 127) * 100
    print(f"  sample format: {fmt}   mean {x.mean():+.2f}   std {x.std():.1f}   clipped {clip:.2f} %")
    if x.std() < 3:
        print("  !! signal level is very low: antenna not powered (bias tee off?) or gain too low")
    elif clip > 10:
        print("  !! many samples clipped: gain too high")

    best = None
    print("\n  trying sampling rates (GPS PRN 1-32, 10 ms non-coherent):")
    for fs in CANDIDATES:
        n_samp = size // 2
        skip = int(0.5 * fs)                          # skip start-up transient
        need = int(fs * 0.012)
        if n_samp < skip + need:
            continue
        seg = np.asarray(raw[2 * skip: 2 * (skip + need)])
        seg = (seg.astype(np.float32) - 127.5) if fmt == "u8" else seg.view(np.int8).astype(np.float32)
        xs = seg.view(np.complex64)
        det = []
        for prn in range(1, 33):
            r = acquire(xs, fs, prn, dopp_range=10000, dopp_step=500, n_noncoh=10, threshold=2.5)
            if r.detected:
                det.append((prn, r.metric))
        dur = n_samp / fs
        print(f"    fs = {fs / 1e6:6.3f} MHz   duration {dur:7.1f} s   satellites {len(det):2d}  "
              + " ".join(f"G{p:02d}" for p, _ in det))
        if best is None or len(det) > len(best[1]):
            best = (fs, det, dur)

    print()
    if best is None or len(best[1]) < 4:
        print("  Could not find 4 or more GPS satellites at any sampling rate.")
        print("  Check: antenna sky view, bias tee for an active antenna, centre frequency 1575.42 MHz,")
        print("  and record at least 40-60 s.")
        return 1
    fs, det, dur = best
    print(f"  => sampling rate {fs / 1e6:.3f} MHz, format {fmt}, {len(det)} satellites, {dur:.0f} s of data")
    if dur < 40:
        print("  !! shorter than 40 s: ephemeris (subframes 1-3) may not be complete; 60 s or more is recommended")
    print(f"\n  python -m rtlSDRigps \"{path}\" --fs {fs:.0f} --fmt {fmt} --skip 0.5")
    with open(os.path.splitext(path)[0] + "_probe.txt", "w") as f:
        f.write(f"{fs:.0f} {fmt}\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
