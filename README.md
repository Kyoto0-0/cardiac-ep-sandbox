# CARDIA-GPU — Real-Time WebGL2 Cardiac Electrophysiology & Defibrillator Sandbox

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25653708.svg)](https://doi.org/10.5281/zenodo.25653708)

**Live Demo:** https://kyoto0-0.github.io/cardiac-ep-sandbox/

A 100% client-side, GPU-accelerated **Cardiac Electrophysiology & Biphasic Defibrillator Sandbox** running entirely in **WebGL2** + **Web Audio API** — zero backend, zero external audio/image assets, and zero faked or pre-baked ECG traces.

- Every electrical wave on screen emerges from solving the coupled 2D heterogeneous **Aliev–Panfilov (1996)** reaction-diffusion PDE on GPU ping-pong framebuffers.
- Every ECG trace is computed directly from the live spatial transmembrane potential field $u(x,y,t)$ via the Einthoven dipole field integral and multi-pass GPU average reduction.
- Every defibrillation success or failure emerges organically from apex–sternum biphasic field dynamics and excitable-gap phase.

## Architecture & Physics

### Governing PDE (2D Heterogeneous Aliev–Panfilov, 1996)

$$\frac{\partial u}{\partial t} = \nabla \cdot (D(x,y)\nabla u) - k u (u - a_{\text{loc}})(u - 1) - uv + I_{\text{stim}}(x,y,t)$$

$$\frac{\partial v}{\partial t} = \left(\varepsilon_{\text{loc}} + \frac{\mu_1 v}{\max(u, 0) + \mu_2}\right)\left(-v - k u (u - a_{\text{loc}} - 1)\right)$$

- **GPU Ping-Pong FBOs**: `RGBA32F` (`EXT_color_buffer_float`) with automatic fallback to `RGBA16F` (`EXT_color_buffer_half_float`) and strict `gl.NEAREST` + `texelFetch` across every pass (no `OES_texture_float_linear` dependency).
- **Dynamic CFL Safety**: `dt` is computed dynamically every frame with a `0.5×` safety margin on `1 / (4·D/dx² + max(k·a, k·(1−a)) + k·((a+1)/2)²)` and substeps scale cleanly across `D` sweeps and `256²` ↔ `512²` grids (`dx = 1.0` vs `0.5`).
- **Heterogeneous Tissue & Scar Isolation**: Face-averaged harmonic conductance $D_{\text{face}} = \frac{2 D_i D_j}{D_i + D_j + 10^{-6}}$ with strict Neumann zero-flux edges and complete isolation across 1-pixel `D = 0` dead infarct scars.
- **Transient Hyperpolarization & Biphasic Defibrillation**: Clamped safety bounds `u ∈ [-0.35, 1.35]`, `v ∈ [0, 5.0]` with `max(u, 0) + μ₂` singularity guard. Dominant depolarizing Phase 1 + shorter lower-amplitude reverse Phase 2 across an apex–sternum gradient (`50–360 J`).
- **Real-Time GPU Pseudo-ECG Reduction**: Evaluates $-D(x,y)\,\nabla u \cdot \nabla(1/r)$ for virtual Einthoven electrodes (`RA`, `LA`, `LL`) and average-reduces down to a single `1×1` pixel (`Lead I`, `Lead II`, `meanU`, `activeFrac` + packed instability OR-bit) with zero `RGBA16F` overflow.
- **Live Clinical DSP**: 200 Hz resampled **Pan-Tompkins** adaptive R-peak detector with `360 ms` T-wave ratio discrimination, **512-point radix-2 FFT** (dominant frequency & organization index), and hysteresis-gated rhythm classification (`NSR`, `VT`, `VF`, `ASYSTOLE`).
- **Procedural Web Audio API**: Synthesizes QRS pulse-ox beeps (strictly from live R-peaks), flatline/asystole tone (>4 s silence), rising capacitor charge whine, ready chirp, biphasic recoil thump, and VT/VF telemetry chimes (muted by default until enabled).

## Features

- **Interactive Tissue Brushes**: Stimulus Probe (with `1.0 t.u.` single-click latch), Infarct Scar Brush (with ischemic border halo), Fibrosis Spray, Heal Eraser, and Virtual Overdrive Pacemaker Lead — all with continuous drag interpolation.
- **Clinical Protocols**: SA Node Pacemaker (`40–180 BPM`), deterministic S1–S2 Cross-Field Spiral Wave (`VT`), Heterogeneous Micro-Fibrosis Breakup (`VF`), and Transmural Myocardial Infarction Isthmus Re-entry.
- **Visualization Overlays**: `Voltage u` (with subtle hyperpolarization tint), `Refractory v`, `∇u Vectors`, `Split u | v`, contour isolines, and 2D Jacobian phase-singularity rotor-tip glow.
- **Live Controls**: Excitability `a`, Conductivity `D`, Restitution `μ₁`, target substeps/frame, Pause/Freeze, Single-Step, and `256²` / `512²` toggle.

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `Space` | Pause / Resume simulation & ECG sweep |
| `.` | Single-step PDE |
| `1` – `5` | Select brush (Stim / Scar / Fibrosis / Heal / Pacemaker Lead) |
| `V` | Trigger S1–S2 Spiral Wave (VT) |
| `F` | Induce Fibrillation (VF) |
| `I` | Load Myocardial Infarction Preset |
| `C` | Charge Defibrillator |
| `X` / `Enter` | Deliver Biphasic Shock (when Ready) |
| `M` | Toggle procedural Web Audio |
| `R` | Reset simulation |
| `?` | Open Keyboard Shortcuts modal |

## Local Development

```bash
npm install
npm run dev      # Start Vite dev server (http://127.0.0.1:5173)
npm test         # Run Vitest CPU reference & DSP test suite
npm run build    # Type-check (tsc --noEmit) and build production bundle
```

## Scientific References

Verified via PubMed (see [`.licenses/pubmed_database_LICENSE.txt`](.licenses/pubmed_database_LICENSE.txt) for NCBI disclaimer & policy links):

- Aliev, R. R. & Panfilov, A. V. (1996). *A simple two-variable model of cardiac excitation.* Chaos, Solitons & Fractals.
- Belhamadia & Rammal (2021) — [PMID 33454534](https://pubmed.ncbi.nlm.nih.gov/33454534/)
- Beheshti et al. (2016) — [PMID 27357301](https://pubmed.ncbi.nlm.nih.gov/27357301/)
- Sakaguchi & Fujimoto (2003) — [PMID 16241390](https://pubmed.ncbi.nlm.nih.gov/16241390/)
- Moreau-Villéger et al. (2006) — [PMID 16916080](https://pubmed.ncbi.nlm.nih.gov/16916080/)
- Trayanova, Skouibine & Moore (1998) — [PMID 9785947](https://pubmed.ncbi.nlm.nih.gov/9785947/)
- Tomii et al. (2018) — [PMID 29522372](https://pubmed.ncbi.nlm.nih.gov/29522372/)
- Beaumont et al. (1998) — [PMID 9649363](https://pubmed.ncbi.nlm.nih.gov/9649363/)

## Citation

If you use this software, please cite it using [`CITATION.cff`](CITATION.cff) or the Zenodo archive DOI [`10.5281/zenodo.25653708`](https://doi.org/10.5281/zenodo.25653708).
