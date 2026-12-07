# Seismic Wavelets and Well Ties

Estimate a wavelet three ways (autocorrelation, spectral division, least squares) and QC the well-to-seismic tie on a synthetic reflectivity / trace pair.

## What it shows

1. Build a sparse reflectivity series and an Ormsby wavelet
2. Convolve to make a seismic trace (+ mild noise)
3. Recover the wavelet by autocorrelation, spectral division, and least squares
4. Compare recovered wavelets and a synthetic seismogram

No external `.npy` files — data is generated in code.

## Run

```bash
uv sync
uv run python demo.py
```

## Source

Adapted from `keep/geoscience/seismic-wavelets-and-well-ties.ipynb`
(TLE June 2016 wavelet-estimation tutorial workflow; bruges optional path replaced with a local Ormsby).
