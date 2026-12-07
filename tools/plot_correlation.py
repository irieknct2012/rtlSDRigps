# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""Correlation function (the "triangle") measured from a real IQ recording,
and a theory figure showing how multipath distorts it and moves the Early / Late balance point.

usage:
  python tools/plot_correlation.py gps13.bin                       # all acquired satellites
  python tools/plot_correlation.py gps13.bin --prn 4,27,194        # chosen satellites
  python tools/plot_correlation.py gps13.bin --t0 2 --avg 5 -o corr
  python tools/plot_correlation.py --theory-only                   # multipath figure only (no IQ file)
  options: --fs 2.048e6  --fmt u8  --skip 0  --mp-amp 0.5  --mp-delay 0.3

writes (folder given by -o, default "<file>_corr"):
  corr_<sat>.png         measured correlation vs replica offset, with E / P / L points
  corr_all.png           all satellites overlaid (normalised)
  corr_multipath.png     theory: direct + reflected path, in-phase and anti-phase, and the
                         code-tracking error envelope

How the measurement works
  The receiver is tracked normally (DLL + PLL). Then, for every 1 ms code period after pull-in,
  the carrier is removed with the tracked frequency and the block is correlated with replicas
  shifted by -1.5 ... +1.5 chip. Each 1 ms result is rotated by the phase of its own prompt value
  (this removes the carrier phase and the navigation-bit sign) and the real parts are averaged.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rtlSDRigps.iq import IQFile                      # noqa: E402
from rtlSDRigps.acquisition import acquire            # noqa: E402
from rtlSDRigps.tracking import track                 # noqa: E402
from rtlSDRigps.ca_code import ca_code, sat_name, parse_prns, CHIP_RATE, CODE_LEN  # noqa: E402

CHIP_M = 299792458.0 / CHIP_RATE    # 1 chip = 293 m
EL = 0.5                            # Early/Late offset used by the receiver [chip]


# ---------------------------------------------------------------- theory
def tri(x):
    """ideal C/A autocorrelation near the peak (infinite bandwidth)"""
    return np.maximum(1 - np.abs(x), 0.0)


def bandlimited_tri(x, bw_hz, os_=64):
    """C/A autocorrelation after a brick-wall filter of total width bw_hz (replica unfiltered)"""
    c = np.repeat(ca_code(1).astype(float), os_)
    n = len(c)
    f = np.fft.fftfreq(n, d=1 / (CHIP_RATE * os_))
    C = np.fft.fft(c)
    Cf = C * (np.abs(f) <= bw_hz / 2)
    r = np.real(np.fft.ifft(Cf * np.conj(C))) / n          # circular xcorr, lag in samples
    lag = np.fft.fftfreq(n, d=1 / n)                       # samples
    lag_chip = lag / os_
    o = np.argsort(lag_chip)
    return np.interp(x, lag_chip[o], r[o])


def composite(x, a, dm, sign):
    return tri(x) + sign * a * tri(x - dm)


def dll_balance(f, d=EL):
    """offset x* where |f(x-d)| = |f(x+d)| (zero of the E-L discriminator), searched near 0"""
    xs = np.linspace(-0.6, 0.9, 30001)
    D = np.abs(f(xs - d)) - np.abs(f(xs + d))
    i = np.where(np.diff(np.sign(D)) != 0)[0]
    if len(i) == 0:
        return np.nan
    i = i[np.argmin(np.abs(xs[i]))]
    return xs[i] - D[i] * (xs[i + 1] - xs[i]) / (D[i + 1] - D[i])


def theory_figure(path, a=0.5, dm=0.3):
    x = np.linspace(-1.6, 2.0, 1441)
    fig = plt.figure(figsize=(12, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.42, wspace=0.22)
    for j, (sign, name, col) in enumerate([(+1, "in-phase (reflection adds)", "tab:blue"),
                                           (-1, "anti-phase (reflection subtracts)", "tab:red")]):
        ax = fig.add_subplot(gs[0, j])
        f = lambda u, s=sign: composite(u, a, dm, s)       # noqa: E731
        xb = dll_balance(f)
        ax.plot(x, tri(x), color="0.55", ls="--", lw=1.2, label="direct path only")
        ax.plot(x, sign * a * tri(x - dm), color="0.55", ls=":", lw=1.2,
                label=f"reflected: {a:g}× amplitude, {dm:g} chip later")
        ax.plot(x, f(x), color=col, lw=2.2, label="received = direct + reflected")
        # ideal E/P/L (no multipath) and the balance point with multipath
        for xx, lab in [(-EL, "E"), (0, "P"), (EL, "L")]:
            ax.plot(xx, tri(xx), "o", mfc="white", mec="0.4", ms=7)
        for xx, lab in [(xb - EL, "E"), (xb, "P"), (xb + EL, "L")]:
            ax.plot(xx, f(xx), "o", color=col, ms=8)
            ax.annotate(lab, (xx, f(xx)), textcoords="offset points", xytext=(0, 9), ha="center",
                        fontsize=11, fontweight="bold", color=col)
        ax.hlines(f(xb - EL), xb - EL, xb + EL, color=col, lw=0.8, ls="-.")
        ax.axvline(0, color="k", lw=0.8)
        ax.axvline(xb, color=col, lw=1.0, ls="--")
        ax.annotate("", xy=(xb, -0.33), xytext=(0, -0.33),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
        ax.text(xb / 2, -0.62, f"error {xb:+.3f} chip = {xb*CHIP_M:+.0f} m", ha="center",
                color=col, fontsize=10)
        ax.set_ylim(-0.75, 2.45)
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("replica offset from the true (direct) delay [chip]   ← early | late →")
        ax.set_ylabel("correlation")
        ax.set_title(f"multipath, {name}")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.5)
    # error envelope
    ax = fig.add_subplot(gs[1, :])
    dms = np.linspace(0, 1.6, 321)
    for d, ls, lab in [(EL, "-", f"E–L spacing {2*EL:g} chip (this receiver)"),
                       (0.05, "--", "E–L spacing 0.1 chip (narrow correlator)")]:
        for sign, col in [(+1, "tab:blue"), (-1, "tab:red")]:
            e = [dll_balance(lambda u: composite(u, a, m, sign), d) for m in dms]
            ax.plot(dms, np.array(e) * CHIP_M, color=col, ls=ls, lw=1.8 if ls == "-" else 1.2,
                    label=f"{'in' if sign > 0 else 'anti'}-phase, {lab}")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(dm, color="0.5", lw=0.8, ls=":")
    ax.set_xlabel("extra path delay of the reflection [chip]   (1 chip = 293 m)")
    ax.set_ylabel("code tracking error [m]")
    ax.set_ylim(-85, 135)
    ax.set_title(f"multipath error envelope (reflection amplitude {a:g} of direct, infinite bandwidth)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, ncol=2, loc="upper right")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- measurement
def measure(iq, fs, prn, start, t0, avg, offsets, threshold, noncoh):
    x = iq.read(start, int(fs * (noncoh + 5) * 1e-3))
    a = acquire(x, fs, prn, n_noncoh=noncoh, threshold=threshold)
    if not a.detected:
        return None
    k0, k1 = int(t0 * 1000), int((t0 + avg) * 1000)
    tr = track(iq, fs, prn, start + a.code_start, a.doppler, duration_ms=k1 + 2, stop_on_loss=False)
    k1 = min(k1, len(tr.code_start) - 1)
    if k1 - k0 < 50:
        return None
    code = ca_code(prn).astype(np.float32)
    acc = np.zeros(len(offsets))
    used = 0
    for k in range(k0, k1):
        cs, ce = tr.code_start[k], tr.code_start[k + 1]
        if not (0.9 * fs * 1e-3 < ce - cs < 1.1 * fs * 1e-3):    # skip sample drops
            continue
        n0 = int(np.ceil(cs))
        blk = int(np.floor(ce)) - n0
        xb = iq.read(n0, blk)
        n = np.arange(blk)
        bb = xb * np.exp(-2j * np.pi * tr.carr_freq[k] * n / fs).astype(np.complex64)
        tc = (n0 - cs + n) * CODE_LEN / (ce - cs)                  # code phase [chip] of each sample
        R = np.array([np.dot(bb, code[np.floor(tc - o).astype(np.int64) % CODE_LEN]) for o in offsets])
        p = R[np.argmin(np.abs(offsets))]
        acc += np.real(R * np.conj(p) / abs(p))
        used += 1
    if used == 0:
        return None
    r = acc / used
    return dict(prn=prn, r=r / r.max(), metric=a.metric, used=used,
                lock=float(np.mean(tr.pll_lock[k0:k1])))


def plot_one(path, m, offsets, fs):
    r = m["r"]
    xs = np.linspace(offsets[0], offsets[-1], 1201)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(xs, tri(xs), color="0.6", ls="--", lw=1.2, label="ideal triangle (infinite bandwidth)")
    ax.plot(xs, bandlimited_tri(xs, fs * 0.9) / bandlimited_tri(np.array([0.0]), fs * 0.9),
            color="0.3", ls=":", lw=1.3, label=f"theory with {fs*0.9/1e6:.1f} MHz front-end bandwidth")
    ax.plot(offsets, r, color="tab:blue", lw=2, marker=".", ms=4, label="measured (this recording)")
    for xx, lab in [(-EL, "E"), (0.0, "P"), (EL, "L")]:
        y = np.interp(xx, offsets, r)
        ax.plot(xx, y, "o", color="tab:red", ms=8, zorder=5)
        ax.annotate(lab, (xx, y), textcoords="offset points", xytext=(0, 9), ha="center",
                    color="tab:red", fontweight="bold", fontsize=11)
    yE, yL = np.interp(-EL, offsets, r), np.interp(EL, offsets, r)
    ax.text(0.02, 0.95, f"E = {yE:.3f}   L = {yL:.3f}   (E−L)/(E+L) = {(yE-yL)/(yE+yL):+.3f}\n"
            f"averaged over {m['used']} ms,  PLL lock {m['lock']:.2f}",
            transform=ax.transAxes, va="top", fontsize=9)
    ax.axvline(0, color="k", lw=0.6)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlim(offsets[0], offsets[-1]); ax.set_ylim(-0.15, 1.2)
    ax.set_xlabel("replica offset [chip]   ← early | late →   (1 chip = 293 m)")
    ax.set_ylabel("correlation (normalised)")
    ax.set_title(f"{sat_name(m['prn'])} (PRN{m['prn']}) code correlation function")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="plot the code correlation triangle and a multipath illustration")
    ap.add_argument("file", nargs="?", help="IQ file recorded with rtl_sdr")
    ap.add_argument("--fs", type=float, default=2.048e6)
    ap.add_argument("--fmt", default="u8", choices=["u8", "i8", "f32"])
    ap.add_argument("--prn", default="1-32,193-202")
    ap.add_argument("--skip", type=float, default=0.0, help="seconds to skip at the start")
    ap.add_argument("--t0", type=float, default=1.5, help="start of averaging after tracking starts [s]")
    ap.add_argument("--avg", type=float, default=2.0, help="averaging length [s]")
    ap.add_argument("--threshold", type=float, default=2.0)
    ap.add_argument("--noncoh", type=int, default=40)
    ap.add_argument("--mp-amp", type=float, default=0.5, help="reflection amplitude for the theory figure")
    ap.add_argument("--mp-delay", type=float, default=0.3, help="reflection delay [chip] for the theory figure")
    ap.add_argument("--theory-only", action="store_true")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()

    if a.theory_only or not a.file:
        out = a.out or "."
        os.makedirs(out, exist_ok=True)
        theory_figure(os.path.join(out, "corr_multipath.png"), a.mp_amp, a.mp_delay)
        print("wrote", os.path.join(out, "corr_multipath.png"))
        return
    out = a.out or os.path.splitext(a.file)[0] + "_corr"
    os.makedirs(out, exist_ok=True)
    iq = IQFile(a.file, a.fmt)
    offsets = np.round(np.arange(-1.5, 1.5001, 0.05), 3)
    start = int(a.skip * a.fs)
    res = []
    for p in parse_prns(a.prn):
        m = measure(iq, a.fs, p, start, a.t0, a.avg, offsets, a.threshold, a.noncoh)
        if m is None:
            continue
        res.append(m)
        f = os.path.join(out, f"corr_{sat_name(p)}.png")
        plot_one(f, m, offsets, a.fs)
        print(f"  {sat_name(p)}  peak ratio {m['metric']:.2f}  lock {m['lock']:.2f}  -> {f}")
    if res:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        xs = np.linspace(-1.5, 1.5, 601)
        ax.plot(xs, tri(xs), color="0.6", ls="--", lw=1.2, label="ideal")
        for m in res:
            ax.plot(offsets, m["r"], lw=1.2, label=sat_name(m["prn"]))
        for xx in (-EL, 0, EL):
            ax.axvline(xx, color="tab:red", lw=0.7, ls=":")
        ax.set_xlabel("replica offset [chip]   ← early | late →"); ax.set_ylabel("correlation (normalised)")
        ax.set_title("code correlation functions, all satellites  (red dotted: E / P / L)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)
        fig.savefig(os.path.join(out, "corr_all.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
    theory_figure(os.path.join(out, "corr_multipath.png"), a.mp_amp, a.mp_delay)
    print("wrote", out)


if __name__ == "__main__":
    main()
