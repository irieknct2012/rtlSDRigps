# SPDX-License-Identifier: BSD-2-Clause
# Copyright (c) 2026 Hiroki Irie
"""Plot the positioning results saved by  python -m rtlSDRigps FILE --json result.json

usage:
  python tools/plot_result.py result.json                          # reference = mean position
  python tools/plot_result.py result.json --ref LAT LON H          # reference = known position (e.g. RTK)
  python tools/plot_result.py result.json --ref LAT LON H -o figs  # output folder (default: next to the JSON)

writes:
  <name>_enu.png      East / North / Up error vs time (sample-drop times shown as dashed lines)
  <name>_scatter.png  horizontal scatter (East vs North)
  <name>_dop.png      number of satellites and PDOP vs time
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)


def llh2ecef(lat, lon, h):
    la, lo = np.radians(lat), np.radians(lon)
    n = A / np.sqrt(1 - E2 * np.sin(la) ** 2)
    return np.array([(n + h) * np.cos(la) * np.cos(lo), (n + h) * np.cos(la) * np.sin(lo),
                     (n * (1 - E2) + h) * np.sin(la)])


def enu_matrix(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([[-np.sin(lo), np.cos(lo), 0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])


def main():
    ap = argparse.ArgumentParser(description="plot rtlSDRigps positioning results")
    ap.add_argument("json")
    ap.add_argument("--ref", nargs=3, type=float, metavar=("LAT", "LON", "H"),
                    help="reference position (ellipsoidal height); default = mean of the solutions")
    ap.add_argument("--fs", type=float, default=2.048e6, help="sampling rate used for the recording")
    ap.add_argument("-o", "--out", default=None, help="output folder")
    a = ap.parse_args()

    r = json.load(open(a.json, encoding="utf-8"))
    S = r.get("solutions", [])
    if not S:
        print("no solutions in", a.json)
        return 1
    xyz = np.array([s["ecef"] for s in S])
    if a.ref:
        lat0, lon0, h0 = a.ref
        ref_label = "reference position"
    else:
        lat0, lon0, h0 = r["mean"]["lat"], r["mean"]["lon"], r["mean"]["h"]
        ref_label = "mean position"
    M = enu_matrix(lat0, lon0)
    e = (xyz - llh2ecef(lat0, lon0, h0)) @ M.T
    t = np.array([s["sample"] for s in S]) / a.fs / 60.0          # minutes from start of recording
    drops = [j["t"] / 60.0 for j in r.get("clock_jumps", [])]

    out = a.out or os.path.dirname(os.path.abspath(a.json))
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, os.path.splitext(os.path.basename(a.json))[0])

    # 1. ENU vs time
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, (lab, c) in enumerate([("East", "tab:green"), ("North", "tab:blue"), ("Up", "tab:orange")]):
        ax.plot(t, e[:, k], lw=0.8, color=c, label=f"{lab} (mean {e[:, k].mean():+.1f} m)")
    for d in drops:
        ax.axvline(d, color="red", ls="--", lw=1)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("time from start of recording [min]")
    ax.set_ylabel(f"difference from {ref_label} [m]")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", ncol=3, fontsize=9)
    ax.set_title(f"{os.path.basename(a.json)}: {len(S)} epochs" + ("  (red dashed = sample drop)" if drops else ""))
    fig.tight_layout(); fig.savefig(base + "_enu.png", dpi=130); plt.close(fig)

    # 2. horizontal scatter
    hz = np.hypot(e[:, 0] - e[:, 0].mean(), e[:, 1] - e[:, 1].mean())
    lim = max(5.0, np.ceil(np.percentile(np.abs(e[:, :2]), 99) + 1))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(e[:, 0], e[:, 1], s=4, alpha=0.4, color="tab:blue", label=f"solutions ({len(S)})")
    ax.plot(0, 0, "r+", ms=16, mew=2, label=ref_label)
    ax.plot(e[:, 0].mean(), e[:, 1].mean(), "o", color="tab:orange", ms=8,
            label=f"mean ({np.hypot(e[:, 0].mean(), e[:, 1].mean()):.1f} m)")
    for rr in (2, 5, 10, 20):
        if rr < lim:
            ax.add_patch(plt.Circle((0, 0), rr, fill=False, ls=":", color="gray"))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]"); ax.grid(alpha=0.3)
    ax.set_title(f"horizontal scatter: 95% within {np.percentile(hz, 95):.1f} m of the mean")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout(); fig.savefig(base + "_scatter.png", dpi=130); plt.close(fig)

    # 3. satellites and PDOP
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ns = [s["n_sat"] for s in S]
    ax.plot(t, ns, color="tab:blue", lw=1, label="satellites")
    ax.set_ylim(0, max(ns) + 2)
    ax.set_xlabel("time from start of recording [min]"); ax.set_ylabel("satellites", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(t, [s["pdop"] for s in S], color="tab:red", lw=1)
    ax2.set_ylabel("PDOP", color="tab:red")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(base + "_dop.png", dpi=130); plt.close(fig)

    print(f"mean error  E {e[:, 0].mean():+.2f}  N {e[:, 1].mean():+.2f}  U {e[:, 2].mean():+.2f} m"
          f"   (from {ref_label})")
    for suf in ("_enu.png", "_scatter.png", "_dop.png"):
        print("wrote", base + suf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
