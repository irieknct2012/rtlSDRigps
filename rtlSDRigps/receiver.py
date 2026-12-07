# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""GPS L1 C/A software receiver — main processing
  acquisition → tracking → bit sync → subframe decoding → ephemeris → pseudoranges → positioning
"""
import argparse
import json
import time
import numpy as np

from .iq import IQFile
from .acquisition import acquire
from .tracking import track
from .ca_code import ALL_PRNS, is_qzss, sat_name, parse_prns
from .navmsg import find_subframes, ephemeris_from_subframes, iono_from_subframes, iono_from_rinex
from .pvt import solve


def bit_sync(I, start_ms=300):
    """Find which ms (mod 20) the bit edges fall on, from the histogram of sign changes"""
    s = np.sign(I[start_ms:])
    ch = np.nonzero(s[1:] != s[:-1])[0] + 1 + start_ms
    hist = np.bincount(ch % 20, minlength=20)
    off = int(np.argmax(hist))
    quality = hist[off] / max(hist.sum(), 1)
    return off, quality, hist


def make_bits(I, offset):
    nb = (len(I) - offset) // 20
    sums = I[offset: offset + nb * 20].reshape(nb, 20).sum(1)
    return (sums < 0).astype(np.uint8), sums


def cn0_estimate(I, Q, T=1e-3):
    """C/N0 estimate under PLL lock: signal power from |I|, noise from the variance of Q"""
    sig = np.mean(np.abs(I)) ** 2
    nvar = np.var(Q)
    return 10 * np.log10(max(sig / (2 * nvar * T), 1e-3))


class Segment:
    """Continuous tracking interval (lock is held throughout)"""
    def __init__(self, trk, bit_offset, bit_q, subframes):
        self.trk = trk
        self.bit_offset = bit_offset
        self.bit_q = bit_q
        self.subframes = subframes
        self.anchor = None   # (ms index, satellite time [s])
        if subframes:
            self.anchor = (bit_offset + 20 * subframes[0].bit_index, subframes[0].t_start)


class Channel:
    def __init__(self, prn):
        self.prn = prn
        self.acq = None
        self.segs = []
        self.eph = None
        self.cn0 = None
        self.losses = []     # sample positions where lock was lost

    @property
    def subframes(self):
        return [sf for g in self.segs for sf in g.subframes]

    @property
    def trk(self):
        """All segments joined (for display and saving)"""
        from types import SimpleNamespace
        cat = lambda name: np.concatenate([getattr(g.trk, name) for g in self.segs]) if self.segs else np.zeros(0)
        return SimpleNamespace(I_P=cat("I_P"), Q_P=cat("Q_P"), carr_freq=cat("carr_freq"),
                               code_start=cat("code_start"), pll_lock=cat("pll_lock"))

    def valid_range(self):
        """Sample range usable for pseudoranges (excluding the first 1.5 s of each segment)"""
        out = []
        for g in self.segs:
            cs = g.trk.code_start
            if g.anchor is not None and len(cs) > 1600:
                out.append((cs[1500], cs[-2]))
        return out

    def t_sv_at(self, n):
        """Satellite transmit time (satellite time) of the signal arriving at receiver sample n"""
        for g in self.segs:
            cs = g.trk.code_start
            if g.anchor is None or len(cs) < 1600 or not (cs[1500] <= n < cs[-2]):
                continue
            k = int(np.searchsorted(cs, n, side="right") - 1)
            frac = (n - cs[k]) / (cs[k + 1] - cs[k])
            k0, t0 = g.anchor
            return t0 + (k - k0 + frac) * 1e-3
        return None


def clock_jumps(t, b, fs, thr_m=150.0):
    """Find jumps in the receiver clock bias b [m] (sample drops).  Returns (corrected b, list of jumps)"""
    if len(b) < 5:
        return b, []
    dt = np.diff(t)
    rate = np.diff(b) / dt
    med = np.median(rate)
    dev = np.diff(b) - med * dt
    jumps = []
    corr = np.zeros(len(b))
    acc = 0.0
    for i, d in enumerate(dev):
        if abs(d) > thr_m:
            acc += d
            jumps.append(dict(t=float(t[i + 1]), jump_us=float(d / 299792458.0 * 1e6),
                              samples=float(-d / 299792458.0 * fs)))
        corr[i + 1] = acc
    return b - corr, jumps


def healthy(prn, sv_health):
    """衛星の健全性。みちびきは LSB (L6/LEX 等の健全性) を無視する（RTKLIB と同じ扱い）"""
    if is_qzss(prn):
        return (sv_health & 0xFE) == 0
    return sv_health == 0


def run(path, fs=2.048e6, fmt="u8", prns=tuple(ALL_PRNS), acq_threshold=2.0, n_noncoh=40, skip_s=0.0,
        max_track_s=None, sol_interval_s=1.0, use_tropo=True, verbose=True, plot_dir=None,
        iono=None, iono_mode="auto", save_track=None, fll_hold=0.0):
    iq = IQFile(path, fmt)
    log = print if verbose else (lambda *a, **k: None)
    log(f"Input: {path}  {iq.n/fs:.1f} s ({iq.n} samples, fs={fs/1e6:.3f} MHz)")

    # --- acquisition ---
    t0 = time.time()
    start = int(skip_s * fs)
    x = iq.read(start, int(fs * (n_noncoh + 5) * 1e-3))
    chans = []
    log(f"\n[1] Acquisition (FFT parallel code-phase search, 1 ms × {n_noncoh} non-coherent)")
    acq_all = []
    for p in prns:
        a = acquire(x, fs, p, n_noncoh=n_noncoh, threshold=acq_threshold, keep_surface=plot_dir is not None)
        acq_all.append(a)
        if a.detected:
            ch = Channel(p)
            ch.acq = a
            chans.append(ch)
            log(f"  {sat_name(p)}  peak ratio={a.metric:5.2f}  Doppler={a.doppler:+8.1f} Hz  code start={a.code_start}")
    log(f"  → {len(chans)} satellites acquired ({time.time()-t0:.1f} s)")

    # --- tracking and decoding ---
    log("\n[2] Tracking (DLL + FLL-assisted Costas PLL) and navigation message decoding")
    end_sample = min(iq.n, start + int(max_track_s * fs)) if max_track_s else iq.n
    for ch in chans:
        t1 = time.time()
        pos, fd = start + ch.acq.code_start, ch.acq.doppler
        reacq_log = []
        while True:
            dur = int((end_sample - pos) / fs * 1000) - 2
            if dur < 1500:
                break
            trk = track(iq, fs, ch.prn, pos, fd, duration_ms=dur, fll_bw=(10.0, fll_hold))
            if len(trk.I_P) >= 1500:
                off, q, _ = bit_sync(trk.I_P)
                bits, _ = make_bits(trk.I_P, off)
                ch.segs.append(Segment(trk, off, q, find_subframes(bits)))
            if not trk.lost:
                break
            # --- lost lock → re-acquire ---
            lost_at = trk.code_start[-1] if len(trk.code_start) else pos
            ch.losses.append(lost_at)
            resume = lost_at + 0.5 * fs
            found = False
            for _ in range(30):
                need = int(fs * (n_noncoh + 5) * 1e-3)
                if resume + need + fs * 2 > end_sample:
                    break
                a = acquire(iq.read(int(resume), need), fs, ch.prn, n_noncoh=n_noncoh, threshold=acq_threshold)
                if a.detected:
                    pos, fd, found = int(resume) + a.code_start, a.doppler, True
                    break
                resume += 2 * fs
            reacq_log.append(f"lost {lost_at/fs:.1f}s→" + (f"reacq {pos/fs:.1f}s" if found else "not found"))
            if not found:
                break
        ch.eph = ephemeris_from_subframes(ch.prn, ch.subframes)
        tk = ch.trk
        lk = np.concatenate([g.trk.pll_lock[1000:] for g in ch.segs]) if ch.segs else np.zeros(0)
        locked = np.mean(lk > 0.6) if len(lk) else 0
        ch.cn0 = cn0_estimate(np.concatenate([g.trk.I_P[1000:] for g in ch.segs]),
                              np.concatenate([g.trk.Q_P[1000:] for g in ch.segs])) if len(lk) > 100 else None
        q = np.mean([g.bit_q for g in ch.segs]) if ch.segs else 0
        cover = sum(len(g.trk.I_P) for g in ch.segs) / 1000
        ids = "".join(str(s.sfid) for s in ch.subframes)
        if len(ids) > 24:
            ids = ids[:10] + f"…({len(ids)})"
        cn0s = f"{ch.cn0:4.1f}" if ch.cn0 is not None else "  - "
        log(f"  {sat_name(ch.prn)}  C/N0≈{cn0s} dB-Hz  tracked {cover:6.1f} s in {len(ch.segs)} seg  "
            f"lock {locked*100:5.1f}%  bit sync {q*100:4.0f}%  subframes[{ids}]  "
            f"ephemeris {'OK' if ch.eph else '--'}  ({time.time()-t1:.0f} s)")
        for r_ in reacq_log:
            log(f"         {r_}")

    # loss of lock on many channels at once → sample drop (or front-end glitch) suspected
    allloss = sorted((l / fs, c.prn) for c in chans for l in c.losses)
    events = []
    for tl, prn in allloss:
        if events and tl - events[-1][0] < 2.0:
            events[-1][1].append(prn)
        else:
            events.append([tl, [prn]])
    common_losses = [e_ for e_ in events if len(e_[1]) >= max(2, len(chans) // 2)]
    for tl, prns_ in common_losses:
        log(f"  !! all/most channels lost lock together at t≈{tl:.1f} s ({len(prns_)} ch) "
            f"→ dropped samples (USB) or front-end glitch suspected")

    good = [c for c in chans if c.eph is not None and c.valid_range() and healthy(c.prn, c.eph.sv_health)]
    log(f"\n[3] Satellites usable for positioning: {[sat_name(c.prn) for c in good]}")
    result = dict(acquisition=[dict(prn=a.prn, detected=bool(a.detected), metric=float(a.metric),
                                    doppler=float(a.doppler)) for a in acq_all],
                  channels=[], solutions=[],
                  lock_loss_events=[dict(t=t_, prns=p_) for t_, p_ in common_losses])
    for c in chans:
        result["channels"].append(dict(prn=c.prn, cn0=c.cn0, subframes=[s.sfid for s in c.subframes],
                                       ephemeris=(c.eph.__dict__ if c.eph else None)))
    # --- ionospheric coefficients ---
    iono_src = "none"
    if iono_mode != "off":
        if iono is not None:
            iono_src = "user-supplied (command line / RINEX)"
        else:
            # GPS を優先（みちびきの Klobuchar 係数は日本周辺向けに最適化された別の値）
            for c in sorted(chans, key=lambda c: is_qzss(c.prn)):
                ip = iono_from_subframes(c.subframes)
                if ip:
                    iono, iono_src = ip, (f"decoded from navigation message ({sat_name(c.prn)} "
                                          f"{'QZSS iono parameters' if is_qzss(c.prn) else 'subframe 4 page 18'})")
                    break
    else:
        iono = None
    if iono is not None:
        log(f"  Ionosphere: Klobuchar  source: {iono_src}")
        log(f"    alpha = {', '.join(f'{v:.4e}' for v in iono[0])}")
        log(f"    beta  = {', '.join(f'{v:.4e}' for v in iono[1])}")
    else:
        log("  Ionosphere: no correction (page 18 not received in this recording; use --iono or --nav)")
    result["iono"] = dict(source=iono_src, alpha=iono[0] if iono else None, beta=iono[1] if iono else None)

    if len(good) < 4:
        log("  Fewer than 4 satellites; cannot compute a position. Record longer (≥ 40 s) or check antenna/gain.")
        if plot_dir:
            _plots(plot_dir, chans, acq_all, fs)
        return result

    # --- positioning ---
    rngs = [r_ for c in good for r_ in c.valid_range()]
    n_first, n_last = min(r_[0] for r_ in rngs), max(r_[1] for r_ in rngs)
    step = int(sol_interval_s * fs)
    log("\n[4] Positioning (least squares, Sagnac, satellite clock, relativity, TGD, simple troposphere"
        + (", Klobuchar ionosphere)" if iono else ")"))
    # receiver clock: t_rx(n) = t_rx0 + (n - n0)/fs (counts samples with nominal fs, so the
    # crystal error appears as a drift of the clock bias, and dropped samples as a jump)
    t_rx0 = n0 = None
    for n in range(int(n_first), int(n_last), step):
        use = [(c, c.t_sv_at(n)) for c in good]
        use = [(c, t_) for c, t_ in use if t_ is not None]
        if len(use) < 4:
            continue
        tsv = [t_ for _, t_ in use]
        if t_rx0 is None:
            t_rx0, n0 = max(tsv) + 0.075, n
        sol = solve(tsv, [c.eph for c, _ in use], use_tropo=use_tropo, iono=iono,
                    t_rx=t_rx0 + (n - n0) / fs)
        if sol is None:
            continue
        result["solutions"].append(dict(sample=n, tow=sol["t_rx"], lat=sol["lat"], lon=sol["lon"],
                                        h=sol["h"], ecef=sol["ecef"].tolist(), pdop=sol["pdop"],
                                        n_sat=sol["n_sat"], clock_bias_m=sol["clock_bias_m"],
                                        prns=[c.prn for c, _ in use]))
    if result["solutions"]:
        S = result["solutions"]
        lat = np.mean([s["lat"] for s in S]); lon = np.mean([s["lon"] for s in S]); h = np.mean([s["h"] for s in S])
        e = np.array([s["ecef"] for s in S])
        spread = np.sqrt(np.mean(np.sum((e - e.mean(0)) ** 2, 1)))
        wn = good[0].eph.wn
        log(f"  {len(S)} epochs  PDOP={np.median([s_['pdop'] for s_ in S]):.2f} (median)  "
            f"satellites={min(s_['n_sat'] for s_ in S)}–{max(s_['n_sat'] for s_ in S)}")
        log(f"  first epoch TOW={S[0]['tow']:.3f} s (GPS week mod 1024 = {wn})")
        log(f"  mean position  lat {lat:.7f}°  lon {lon:.7f}°  ellipsoidal height {h:.1f} m")
        log(f"  epoch-to-epoch scatter (3D RMS) {spread:.1f} m")
        result["mean"] = dict(lat=lat, lon=lon, h=h, spread_m=spread)
        if len(S) >= 3:
            tt = np.array([s["sample"] for s in S]) / fs
            bb = np.array([s["clock_bias_m"] for s in S])
            bb, jumps = clock_jumps(tt, bb, fs)
            for j in jumps:
                log(f"  receiver clock jump at t≈{j['t']:.1f} s: {j['jump_us']:+.2f} µs "
                    f"(≈ {j['samples']:.0f} samples dropped)")
            result["clock_jumps"] = jumps
            k = np.polyfit(tt, bb, 1)[0] / 299792458.0
            log(f"  receiver clock drift {k*1e6:+.3f} ppm (sample clock = crystal error estimate)")
            result["clock_drift_ppm"] = k * 1e6
    if save_track:
        d = dict(fs=fs, prns=np.array([c.prn for c in good]))
        for c in good:
            fl, nl = [], []
            for g in c.segs:                      # 100 ms means within each segment (skip pull-in)
                cf, cs = g.trk.carr_freq[1000:], g.trk.code_start[1000:]
                nb = len(cf) // 100
                if nb:
                    fl.append(cf[: nb * 100].reshape(nb, 100).mean(1))
                    nl.append(cs[50: nb * 100: 100])
            d[f"f_{c.prn}"] = np.concatenate(fl) if fl else np.zeros(0)   # [Hz]
            d[f"n_{c.prn}"] = np.concatenate(nl) if nl else np.zeros(0)   # centre sample
        np.savez_compressed(save_track, **d)
        log(f"  tracking log saved: {save_track}")
    if plot_dir:
        _plots(plot_dir, chans, acq_all, fs)
    return result


def plot_acq_surface(path, surf, prn, fs, metric=None, dopp_range=10.0):
    """Acquisition surface on a white background: the correlation peak is drawn dark.
    left : whole search space (code axis max-pooled so the 1-2 sample wide peak survives)
    right: zoom around the peak (the diamond formed by the code and Doppler triangles)
    bottom: cuts through the peak along code phase and Doppler"""
    import matplotlib.pyplot as plt
    nd, N = surf.shape
    z = surf / np.median(surf)                    # 1 = noise floor
    fi, ki = np.unravel_index(np.argmax(z), z.shape)
    dopps = np.linspace(-dopp_range, dopp_range, nd)
    step = (dopps[1] - dopps[0]) if nd > 1 else 1.0
    pool = 4
    zp = z[:, : N // pool * pool].reshape(nd, N // pool, pool).max(2)
    vmax = z.max()
    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], height_ratios=[1.6, 1], hspace=0.45, wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(zp, aspect="auto", origin="lower", cmap="Blues", vmin=1, vmax=vmax,
                   extent=[0, N, dopps[0] - step / 2, dopps[-1] + step / 2], interpolation="nearest")
    ax.plot(ki, dopps[fi], "o", mfc="none", mec="red", ms=14, mew=1.5)
    ax.set_xlabel("code phase [sample]"); ax.set_ylabel("Doppler [kHz]")
    t = f"{sat_name(prn)} (PRN{prn}) acquisition surface"
    if metric is not None:
        t += f"   peak ratio {metric:.2f}"
    ax.set_title(t)
    fig.colorbar(im, ax=ax, pad=0.01).set_label("power / noise floor")
    # zoom (wrap around the code period)
    hw, hd = 12, min(8, nd // 2)
    rows = np.clip(np.arange(fi - hd, fi + hd + 1), 0, nd - 1)
    cols = (np.arange(ki - hw, ki + hw + 1)) % N
    zz = z[np.ix_(rows, cols)]
    az = fig.add_subplot(gs[0, 1])
    az.imshow(zz, aspect="auto", origin="lower", cmap="Blues", vmin=1, vmax=vmax, interpolation="nearest",
              extent=[-hw - 0.5, hw + 0.5, dopps[rows[0]] - step / 2, dopps[rows[-1]] + step / 2])
    az.set_xlabel(f"code phase − {ki} [sample]"); az.set_ylabel("Doppler [kHz]")
    az.set_title("zoom around the peak")
    # cuts
    a1 = fig.add_subplot(gs[1, 0])
    a1.plot(np.arange(N), z[fi], color="tab:blue", lw=0.6)
    a1.axhline(1, color="gray", lw=0.6, ls=":")
    a1.set_xlim(0, N); a1.set_xlabel("code phase [sample]"); a1.set_ylabel("power / noise")
    a1.set_title(f"cut at Doppler {dopps[fi]*1e3:+.0f} Hz  (1 chip = {fs/1.023e6:.2f} samples)")
    a2 = fig.add_subplot(gs[1, 1])
    a2.plot(dopps, z[:, ki], color="tab:blue", marker=".", ms=3, lw=0.8)
    a2.axhline(1, color="gray", lw=0.6, ls=":")
    a2.set_xlabel("Doppler [kHz]"); a2.set_ylabel("power / noise")
    a2.set_title(f"cut at code phase {ki}")
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def _plots(d, chans, acq_all, fs):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(d, exist_ok=True)
    # acquisition summary
    fig, ax = plt.subplots(figsize=(9, 3))
    m = [a.metric for a in acq_all]
    ax.bar(range(len(acq_all)), m, color=["tab:blue" if a.detected else "lightgray" for a in acq_all])
    ax.set_xticks(range(len(acq_all)), [sat_name(a.prn) for a in acq_all], rotation=90, fontsize=7)
    ax.set_xlabel("satellite"); ax.set_ylabel("peak ratio"); ax.set_title("Acquisition result")
    fig.tight_layout(); fig.savefig(f"{d}/acquisition.png", dpi=120); plt.close(fig)
    for c in chans:
        if c.acq.surface is not None:
            plot_acq_surface(f"{d}/acq_prn{c.prn:02d}.png", c.acq.surface, c.prn, fs, c.acq.metric)
        tk = c.trk
        if len(tk.I_P) == 0:
            continue
        t = tk.code_start / fs
        fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
        axs[0].plot(t, tk.I_P, ".", ms=0.5, label="I_P"); axs[0].plot(t, tk.Q_P, ".", ms=0.5, label="Q_P")
        axs[0].legend(loc="upper right"); axs[0].set_title(f"{sat_name(c.prn)} (PRN{c.prn}) tracking")
        axs[1].plot(t, tk.carr_freq, ".", ms=0.5); axs[1].set_ylabel("Doppler [Hz]")
        axs[2].plot(t, tk.pll_lock, ".", ms=0.5); axs[2].set_ylabel("PLL lock"); axs[2].set_xlabel("time [s]")
        fig.tight_layout(); fig.savefig(f"{d}/track_prn{c.prn:02d}.png", dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="GPS / QZSS L1 C/A software receiver for RTL-SDR IQ files")
    ap.add_argument("file", help="IQ file recorded with rtl_sdr (uint8 IQ interleaved)")
    ap.add_argument("--fs", type=float, default=2.048e6, help="sample rate [Hz] (default 2.048e6)")
    ap.add_argument("--fmt", default="u8", choices=["u8", "i8", "f32"])
    ap.add_argument("--prn", type=str, default="1-32,193-202",
                    help="PRNs to search: e.g. 1-32,193-202 (default), gps, qzss, 3,7,194")
    ap.add_argument("--threshold", type=float, default=2.0, help="acquisition threshold (peak ratio)")
    ap.add_argument("--noncoh", type=int, default=40, help="acquisition non-coherent sums [ms]")
    ap.add_argument("--skip", type=float, default=0.0, help="seconds to skip at file start")
    ap.add_argument("--max-track", type=float, default=None, help="max tracking length [s]")
    ap.add_argument("--interval", type=float, default=1.0, help="positioning interval [s]")
    ap.add_argument("--no-tropo", action="store_true")
    ap.add_argument("--iono", default=None,
                    help="Klobuchar coefficients, 8 comma-separated values a0,a1,a2,a3,b0,b1,b2,b3")
    ap.add_argument("--nav", default=None, help="RINEX navigation file to read Klobuchar coefficients from")
    ap.add_argument("--no-iono", action="store_true", help="disable ionospheric correction")
    ap.add_argument("--save-track", default=None, help="save Doppler time series as .npz (for clock_analysis.py)")
    ap.add_argument("--plot", default=None, help="directory for plot PNGs")
    ap.add_argument("--json", default=None, help="write results to JSON")
    ap.add_argument("--fll", type=float, default=0.0,
                    help="keep the FLL on after pull-in with this bandwidth [Hz] (e.g. 5) for dongles "
                         "whose LO frequency wanders quickly; default 0 = PLL only")
    a = ap.parse_args()
    prns = parse_prns(a.prn)
    iono = None
    if a.iono:
        v = [float(t) for t in a.iono.split(",")]
        assert len(v) == 8, "--iono needs 8 values"
        iono = (v[:4], v[4:])
    elif a.nav:
        iono = iono_from_rinex(a.nav)
        if iono is None:
            raise SystemExit(f"no GPS Klobuchar coefficients found in {a.nav}")
    res = run(a.file, a.fs, a.fmt, prns, a.threshold, a.noncoh, a.skip, a.max_track, a.interval,
              not a.no_tropo, True, a.plot, iono, "off" if a.no_iono else "auto",
              a.save_track, a.fll)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
