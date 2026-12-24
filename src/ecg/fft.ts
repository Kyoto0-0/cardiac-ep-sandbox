import type { SpectrumSnapshot } from './types'

/**
 * In-place iterative Cooley-Tukey radix-2 FFT.
 * `re` and `im` must have identical power-of-2 length.
 */
export function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length
  if (n <= 1 || (n & (n - 1)) !== 0) {
    throw new Error(`FFT length must be a power of 2, got ${n}`)
  }

  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    while (j & bit) {
      j ^= bit
      bit >>= 1
    }
    j ^= bit
    if (i < j) {
      const tr = re[i]
      re[i] = re[j]
      re[j] = tr
      const ti = im[i]
      im[i] = im[j]
      im[j] = ti
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1
    const angle = (-2 * Math.PI) / len
    const wLenR = Math.cos(angle)
    const wLenI = Math.sin(angle)

    for (let i = 0; i < n; i += len) {
      let wR = 1.0
      let wI = 0.0
      for (let j = 0; j < half; j++) {
        const uIdx = i + j
        const vIdx = uIdx + half
        const uR = re[uIdx]
        const uI = im[uIdx]
        const tR = re[vIdx] * wR - im[vIdx] * wI
        const tI = re[vIdx] * wI + im[vIdx] * wR

        re[uIdx] = uR + tR
        im[uIdx] = uI + tI
        re[vIdx] = uR - tR
        im[vIdx] = uI - tI

        const nextWR = wR * wLenR - wI * wLenI
        wI = wR * wLenI + wI * wLenR
        wR = nextWR
      }
    }
  }
}

interface FftWorkspace {
  re: Float32Array
  im: Float32Array
  freqs: Float32Array
  magnitudes: Float32Array
  hannCacheLen: number
  hann: Float32Array
  lastSampleRateHz: number
  snapshot: SpectrumSnapshot
}

const workspaces = new Map<number, FftWorkspace>()

function getWorkspace(fftSize: number, sampleRateHz: number): FftWorkspace {
  let ws = workspaces.get(fftSize)
  if (!ws) {
    const bins = fftSize >> 1
    const freqs = new Float32Array(bins)
    const magnitudes = new Float32Array(bins)
    ws = {
      re: new Float32Array(fftSize),
      im: new Float32Array(fftSize),
      freqs,
      magnitudes,
      hannCacheLen: -1,
      hann: new Float32Array(fftSize),
      lastSampleRateHz: -1,
      snapshot: { freqs, magnitudes, dominantFreqHz: 0, organizationIndex: 0 },
    }
    workspaces.set(fftSize, ws)
  }
  if (ws.lastSampleRateHz !== sampleRateHz) {
    const df = sampleRateHz / fftSize
    for (let k = 0; k < ws.freqs.length; k++) ws.freqs[k] = k * df
    ws.lastSampleRateHz = sampleRateHz
  }
  return ws
}

/**
 * Computes Hann-windowed power spectrum, dominant frequency (0.5–12 Hz),
 * and organization index (power in DF±0.45 Hz + 2nd harmonic / band power)
 * using reusable preallocated buffers (zero hot-path GC allocations).
 */
export function computeEcgSpectrum(
  signal: Float32Array | number[],
  sampleRateHz: number,
  fftSize = 512,
  minFreqHz = 0.5,
  maxFreqHz = 12.0,
): SpectrumSnapshot {
  const ws = getWorkspace(fftSize, sampleRateHz)
  const { re, im, freqs, magnitudes } = ws
  re.fill(0)
  im.fill(0)

  const len = Math.min(signal.length, fftSize)
  const offset = signal.length > len ? signal.length - len : 0

  if (ws.hannCacheLen !== len) {
    const denom = Math.max(1, len - 1)
    for (let i = 0; i < len; i++) {
      ws.hann[i] = 0.5 * (1.0 - Math.cos((2 * Math.PI * i) / denom))
    }
    ws.hannCacheLen = len
  }

  let mean = 0
  for (let i = 0; i < len; i++) {
    mean += signal[offset + i]
  }
  mean = len > 0 ? mean / len : 0

  for (let i = 0; i < len; i++) {
    re[i] = (signal[offset + i] - mean) * ws.hann[i]
  }

  fftRadix2(re, im)

  const bins = fftSize >> 1
  const invNorm = len > 0 ? 1 / (len * 0.5) : 0
  let peakBin = 0
  let peakPow = 0
  let totalBandPow = 0

  for (let k = 0; k < bins; k++) {
    const f = freqs[k]
    const mag = Math.hypot(re[k], im[k]) * invNorm
    magnitudes[k] = mag
    if (f >= minFreqHz && f <= maxFreqHz) {
      const p = mag * mag
      totalBandPow += p
      if (p > peakPow) {
        peakPow = p
        peakBin = k
      }
    }
  }

  const dominantFreqHz = totalBandPow > 1e-10 ? freqs[peakBin] : 0
  let harmonicPow = 0
  if (dominantFreqHz > 0 && totalBandPow > 1e-10) {
    const bw = 0.45
    for (let k = 0; k < bins; k++) {
      const f = freqs[k]
      if (f < minFreqHz || f > maxFreqHz) continue
      if (Math.abs(f - dominantFreqHz) <= bw || Math.abs(f - 2 * dominantFreqHz) <= bw) {
        harmonicPow += magnitudes[k] * magnitudes[k]
      }
    }
  }

  ws.snapshot.dominantFreqHz = dominantFreqHz
  ws.snapshot.organizationIndex = totalBandPow > 1e-10 ? Math.min(1, harmonicPow / totalBandPow) : 0
  return ws.snapshot
}
