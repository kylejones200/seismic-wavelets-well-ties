#!/usr/bin/env python3
"""Wavelet estimation for well ties on a synthetic reflectivity/trace pair."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import lstsq
from scipy.signal import windows

ROOT = Path(__file__).resolve().parent
_LIB_ROOT = ROOT if (ROOT / "demo_lib").is_dir() else next(p for p in ROOT.parents if (p / "demo_lib").is_dir())
if str(_LIB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LIB_ROOT))

from demo_lib import Config, apply_minimal_style, run_demo, save_hero, savefig  # noqa: E402


def norm(data: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(data))
    return data / peak if peak else data


def ormsby_wavelet(duration: float, dt: float, freqs: list[float]):
    n = int(round(duration / dt)) | 1  # force odd length, centered at t=0
    t = (np.arange(n) - n // 2) * dt
    f1, f2, f3, f4 = map(float, freqs)

    def term(fc: float) -> np.ndarray:
        return (np.pi * fc) ** 2 * np.sinc(fc * t) ** 2

    w = ((term(f4) - term(f3)) / (f4 - f3)) - ((term(f2) - term(f1)) / (f2 - f1))
    return t, norm(w * windows.hann(n))


def make_synthetic(n, n_spikes, seed, noise_sigma, dt, freqs, duration):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    idx = rng.choice(np.arange(40, n - 40), size=n_spikes, replace=False)
    r[idx] = np.clip(rng.normal(0, 0.18, size=n_spikes), -0.45, 0.45)
    tw, w = ormsby_wavelet(duration, dt, freqs)
    s = np.convolve(r, w, mode="same") + noise_sigma * rng.normal(size=n)
    return np.arange(n) * dt, r, s, tw, w


def spectral_division(reflectivity: np.ndarray, data: np.ndarray) -> np.ndarray:
    seis_fft = np.fft.fft(data)
    ref_fft = np.fft.fft(reflectivity)
    eps = 1e-3 * np.max(np.abs(ref_fft))
    return np.fft.ifft(seis_fft * np.conj(ref_fft) / (np.abs(ref_fft) ** 2 + eps**2)).real


def least_squares_wavelet(rpp: np.ndarray, seismic: np.ndarray, wavelet_size: int, dt: float):
    half = wavelet_size // 2
    lags = np.arange(-half, half + 1)
    G = np.column_stack([np.roll(rpp, int(lag)) for lag in lags])
    coef, *_ = lstsq(G, seismic, rcond=None)
    return lags * dt, coef


def main(config_path: Path) -> None:
    apply_minimal_style()
    cfg = Config.load(config_path)
    images = cfg.ensure("images")["images"]
    dpi = cfg.int("dpi", 160)
    dt = cfg.float("dt", 0.002)
    wavelet_size = cfg.int("wavelet_size", 65)

    print(f"config: {cfg.config_path}")
    t, r, s, tw, w = make_synthetic(
        n=cfg.int("n_samples", 500),
        n_spikes=cfg.int("n_spikes", 18),
        seed=cfg.int("seed", 7),
        noise_sigma=cfg.float("noise_sigma", 0.02),
        dt=dt,
        freqs=cfg.list("ormsby_freqs", [5, 80, 130, 160]),
        duration=cfg.float("ormsby_duration", 0.256),
    )
    print(f"synthetic: n={len(t)}, dt={dt}s, spikes={int(np.count_nonzero(r))}")

    ac = np.correlate(s, s, mode="full")
    ac = ac[ac.size // 2 - 64 : ac.size // 2 + 65]
    w_spec = spectral_division(r, s)
    tw_ls, w_ls = least_squares_wavelet(r, s, wavelet_size, dt)

    fig, axes = plt.subplots(1, 2, figsize=(4.5, 7), sharey=True)
    axes[0].plot(r, t, "k", lw=0.9)
    axes[0].set(xlim=(-0.5, 0.5), title="Reflectivity", ylabel="time (s)")
    axes[0].invert_yaxis()
    axes[1].plot(s, t, "k", lw=0.9)
    axes[1].set_title("Seismic")
    axes[1].invert_yaxis()
    for ax in axes:
        ax.set_xticks([])
    fig.tight_layout()
    savefig(fig, images / "reflectivity_seismic.png", dpi=dpi)

    half = len(tw_ls) // 2
    mid = len(w_spec) // 2
    w_spec_c = w_spec[mid - half : mid + half + 1]
    tw_auto = (np.arange(len(ac)) - len(ac) // 2) * dt
    tw_spec = (np.arange(len(w_spec_c)) - half) * dt

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(tw, w, color="#222222", label="true", lw=1.8)
    ax.plot(tw_auto, norm(ac), color="#888888", label="autocorr", lw=1.2)
    ax.plot(tw_spec, norm(w_spec_c), color="#555555", label="spectral", lw=1.2)
    ax.plot(tw_ls, norm(w_ls), color="#c0392b", label="least squares", lw=1.5)
    ax.set(xlim=(-0.08, 0.08), xlabel="time (s)", ylabel="amplitude", title="Recovered wavelets vs true Ormsby")
    ax.legend(loc="upper right")
    fig.tight_layout()
    savefig(fig, images / "wavelets_compare.png", dpi=dpi)

    synth = np.convolve(r, norm(w_ls), mode="same")
    corr = float(np.corrcoef(norm(s), norm(synth))[0, 1])

    # Hero: overlay seismic vs synthetic
    fig, ax = plt.subplots(figsize=(3.6, 7.2))
    ax.plot(norm(s), t, color="#222222", lw=1.0, label="seismic")
    ax.plot(norm(synth), t, color="#c0392b", lw=1.2, label="synthetic")
    ax.invert_yaxis()
    ax.set(ylabel="time (s)", title=f"well tie  r={corr:.2f}")
    ax.legend(loc="upper right")
    ax.set_xticks([])
    fig.tight_layout()
    save_hero(fig, images, dpi=dpi)

    fig, ax = plt.subplots(figsize=(3.6, 7.2))
    ax.plot(norm(s), t, color="#222222", lw=1.0, label="seismic")
    ax.plot(norm(synth), t, color="#c0392b", lw=1.2, label="synthetic")
    ax.invert_yaxis()
    ax.set(ylabel="time (s)", title="Well-tie QC")
    ax.legend(loc="upper right")
    ax.set_xticks([])
    fig.tight_layout()
    savefig(fig, images / "well_tie_qc.png", dpi=dpi)
    print(f"well-tie corr={corr:.3f}")
    print("\nDone.")


if __name__ == "__main__":
    run_demo(main, ROOT / "config.yaml", description=__doc__)
