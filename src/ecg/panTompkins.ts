/**
 * Real-time Pan-Tompkins-style adaptive R-peak detector operating strictly
 * on the live pseudo-ECG stream.
 *
 * Resamples incoming frames to uniform 200 Hz, applies:
 *   1. Bandpass filter (5–15 Hz cascaded 2nd-order LP + HP)
 *   2. 5-point derivative
 *   3. Positive-upstroke squaring (rejects inverted homogeneous-sheet T-waves)
 *   4. 150 ms moving-window integration (30 samples @ 200 Hz)
 *   5. Dual adaptive thresholds (SPKI / NPKI) with 180 ms refractory blanking
 *      PLUS 360 ms T-wave amplitude/ratio discrimination (prevents upright T-wave double-beeps)
 */
export interface PanTompkinsResult {
  rPeakDetected: boolean
  bpm: number
  rrVariabilityMs: number
  rrCV: number
  lastBeatAgeSec: number
  sampleRateHz: number
}

export class PanTompkinsDetector {
  readonly sampleRateHz = 200
  private readonly dt = 1 / 200

  private hasLastInput = false
  private lastInputTime = 0
  private lastInputVal = 0
  private nextSampleTime = 0

  private hpX1 = 0
  private hpX2 = 0
  private hpY1 = 0
  private hpY2 = 0
  private lpX1 = 0
  private lpX2 = 0
  private lpY1 = 0
  private lpY2 = 0

  private derivBuf = new Float64Array(5)
  private derivIdx = 0

  private readonly mwiLen = 30
  private mwiBuf = new Float64Array(30)
  private mwiIdx = 0
  private mwiSum = 0

  private prevMwi = 0
  private prevPrevMwi = 0
  private sampleCount = 0

  private spki = 0.00012
  private npki = 0.00002
  private thresholdI1 = 0.00006
  private lastQrsPeakMwi = 0
  private warmedUp = false

  private lastPeakSample = -1000
  private lastPeakTimeSec = -999
  private rrIntervalsSec: number[] = []
  private readonly maxRrHistory = 10

  private readonly ecgHistoryLen = 512
  private ecgHistory = new Float32Array(512)
  private ecgOrderedOut = new Float32Array(512)
  private ecgWriteIdx = 0
  private ecgFilled = 0

  private lastSeenTimeSec = 0

  private readonly resultOut: PanTompkinsResult = {
    rPeakDetected: false,
    bpm: 0,
    rrVariabilityMs: 0,
    rrCV: 0,
    lastBeatAgeSec: 0,
    sampleRateHz: 200,
  }

  private readonly hpB0: number
  private readonly hpB1: number
  private readonly hpB2: number
  private readonly hpA1: number
  private readonly hpA2: number
  private readonly lpB0: number
  private readonly lpB1: number
  private readonly lpB2: number
  private readonly lpA1: number
  private readonly lpA2: number

  constructor() {
    const fs = this.sampleRateHz
    const q = Math.SQRT1_2

    {
      const w0 = (2 * Math.PI * 5) / fs
      const c = Math.cos(w0)
      const alpha = Math.sin(w0) / (2 * q)
      const a0 = 1 + alpha
      this.hpB0 = (1 + c) / 2 / a0
      this.hpB1 = -(1 + c) / a0
      this.hpB2 = (1 + c) / 2 / a0
      this.hpA1 = (-2 * c) / a0
      this.hpA2 = (1 - alpha) / a0
    }

    {
      const w0 = (2 * Math.PI * 15) / fs
      const c = Math.cos(w0)
      const alpha = Math.sin(w0) / (2 * q)
      const a0 = 1 + alpha
      this.lpB0 = (1 - c) / 2 / a0
      this.lpB1 = (1 - c) / a0
      this.lpB2 = (1 - c) / 2 / a0
      this.lpA1 = (-2 * c) / a0
      this.lpA2 = (1 - alpha) / a0
    }
  }

  reset(): void {
    this.hasLastInput = false
    this.lastInputTime = 0
    this.lastInputVal = 0
    this.nextSampleTime = 0
    this.hpX1 = this.hpX2 = this.hpY1 = this.hpY2 = 0
    this.lpX1 = this.lpX2 = this.lpY1 = this.lpY2 = 0
    this.derivBuf.fill(0)
    this.derivIdx = 0
    this.mwiBuf.fill(0)
    this.mwiIdx = 0
    this.mwiSum = 0
    this.prevMwi = 0
    this.prevPrevMwi = 0
    this.sampleCount = 0
    this.spki = 0.00012
    this.npki = 0.00002
    this.thresholdI1 = 0.00006
    this.lastQrsPeakMwi = 0
    this.warmedUp = false
    this.lastPeakSample = -1000
    this.lastPeakTimeSec = -999
    this.rrIntervalsSec.length = 0
    this.ecgHistory.fill(0)
    this.ecgWriteIdx = 0
    this.ecgFilled = 0
    this.lastSeenTimeSec = 0
  }

  /** Returns the ordered recent uniformly sampled ECG buffer (200 Hz) for FFT (zero allocation when full). */
  getRecentEcgBuffer(): Float32Array {
    if (this.ecgFilled < this.ecgHistoryLen) {
      return this.ecgHistory.subarray(0, this.ecgFilled)
    }
    const first = this.ecgHistoryLen - this.ecgWriteIdx
    this.ecgOrderedOut.set(this.ecgHistory.subarray(this.ecgWriteIdx), 0)
    this.ecgOrderedOut.set(this.ecgHistory.subarray(0, this.ecgWriteIdx), first)
    return this.ecgOrderedOut
  }

  getRecentPeakToPeak(windowSec = 2.0): number {
    const count = Math.min(this.ecgFilled, Math.round(windowSec * this.sampleRateHz))
    if (count < 4) return 0
    let minV = Infinity
    let maxV = -Infinity
    for (let i = 0; i < count; i++) {
      const idx = (this.ecgWriteIdx - 1 - i + this.ecgHistoryLen) % this.ecgHistoryLen
      const v = this.ecgHistory[idx]
      if (v < minV) minV = v
      if (v > maxV) maxV = v
    }
    return maxV - minV
  }

  pushSample(timeSec: number, value: number): PanTompkinsResult {
    const safeVal = Number.isFinite(value) ? value : 0
    this.lastSeenTimeSec = timeSec
    let detected = false

    if (!this.hasLastInput) {
      this.hasLastInput = true
      this.lastInputTime = timeSec
      this.lastInputVal = safeVal
      this.nextSampleTime = timeSec
      return this.buildResult(false)
    }

    if (timeSec < this.lastInputTime - 1e-6) {
      this.reset()
      this.hasLastInput = true
      this.lastInputTime = timeSec
      this.lastInputVal = safeVal
      this.nextSampleTime = timeSec
      return this.buildResult(false)
    }

    const span = timeSec - this.lastInputTime
    if (span > 1e-9) {
      if (span > 2.0) {
        this.nextSampleTime = timeSec
      }
      while (this.nextSampleTime <= timeSec + 1e-9) {
        const alpha = Math.max(0, Math.min(1, (this.nextSampleTime - this.lastInputTime) / span))
        const interp = this.lastInputVal + (safeVal - this.lastInputVal) * alpha
        if (this.processUniformSample(this.nextSampleTime, interp)) {
          detected = true
        }
        this.nextSampleTime += this.dt
      }
    }

    this.lastInputTime = timeSec
    this.lastInputVal = safeVal

    return this.buildResult(detected)
  }

  private processUniformSample(tSec: number, x: number): boolean {
    this.ecgHistory[this.ecgWriteIdx] = x
    this.ecgWriteIdx = (this.ecgWriteIdx + 1) % this.ecgHistoryLen
    if (this.ecgFilled < this.ecgHistoryLen) this.ecgFilled++

    // 1. High-pass filter (5 Hz)
    const hpY =
      this.hpB0 * x +
      this.hpB1 * this.hpX1 +
      this.hpB2 * this.hpX2 -
      this.hpA1 * this.hpY1 -
      this.hpA2 * this.hpY2
    this.hpX2 = this.hpX1
    this.hpX1 = x
    this.hpY2 = this.hpY1
    this.hpY1 = hpY

    // 2. Low-pass filter (15 Hz)
    const lpY =
      this.lpB0 * hpY +
      this.lpB1 * this.lpX1 +
      this.lpB2 * this.lpX2 -
      this.lpA1 * this.lpY1 -
      this.lpA2 * this.lpY2
    this.lpX2 = this.lpX1
    this.lpX1 = hpY
    this.lpY2 = this.lpY1
    this.lpY1 = lpY

    // 3. 5-point derivative
    const b = this.derivBuf
    const idx = this.derivIdx
    b[idx] = lpY
    const x0 = b[idx]
    const x1 = b[(idx + 4) % 5]
    const x3 = b[(idx + 2) % 5]
    const x4 = b[(idx + 1) % 5]
    this.derivIdx = (idx + 1) % 5
    const deriv = (2 * x0 + x1 - x3 - 2 * x4) * 0.125

    // 4. Positive-upstroke squaring (tracks positive Lead-II QRS R-wave upstroke)
    const sq = x > 0.01 && lpY > 0 && deriv > 0 ? deriv * deriv : 0

    // 5. Moving-window integration (150 ms)
    const oldSq = this.mwiBuf[this.mwiIdx]
    this.mwiBuf[this.mwiIdx] = sq
    this.mwiSum = Math.max(0, this.mwiSum + sq - oldSq)
    this.mwiIdx = (this.mwiIdx + 1) % this.mwiLen
    const mwi = this.mwiSum / this.mwiLen

    // Brief 120 ms warmup to avoid swallowing the initial SA beat into noise floor
    this.sampleCount++
    if (!this.warmedUp) {
      this.npki = Math.min(0.0001, Math.max(this.npki * 0.99, mwi * 0.15))
      if (this.sampleCount >= 24) {
        this.warmedUp = true
        this.spki = Math.max(0.00005, this.npki * 2.5)
        this.thresholdI1 = this.npki + 0.35 * (this.spki - this.npki)
      }
      this.prevPrevMwi = this.prevMwi
      this.prevMwi = mwi
      return false
    }

    // Decay peak estimate smoothly if signal goes flat or drops in amplitude
    if (this.sampleCount - this.lastPeakSample > 320) {
      this.spki = Math.max(0.00004, this.spki * 0.996)
      this.lastQrsPeakMwi *= 0.996
      this.thresholdI1 = this.npki + 0.35 * (this.spki - this.npki)
    }

    let isRPeak = false
    const refractorySamples = 36 // 180 ms hard blanking
    const tWaveWindowSamples = 72 // 360 ms T-wave discrimination window
    const minFloor = 0.000012

    if (this.prevMwi > this.prevPrevMwi && this.prevMwi >= mwi) {
      const peakVal = this.prevMwi
      const dtSamples = this.sampleCount - 1 - this.lastPeakSample

      // Inside 180–360 ms post-QRS window, reject smaller upright T-wave peaks
      const passesTWaveCheck =
        dtSamples >= tWaveWindowSamples ||
        this.lastQrsPeakMwi <= 0 ||
        peakVal >= 0.55 * this.lastQrsPeakMwi

      if (
        peakVal > Math.max(this.thresholdI1, minFloor) &&
        dtSamples >= refractorySamples &&
        passesTWaveCheck
      ) {
        this.spki = 0.2 * peakVal + 0.8 * this.spki
        this.lastQrsPeakMwi = peakVal
        this.thresholdI1 = this.npki + 0.35 * (this.spki - this.npki)

        const peakTime = tSec - this.dt
        if (this.lastPeakTimeSec > -100) {
          const rr = peakTime - this.lastPeakTimeSec
          if (rr >= 0.18 && rr <= 2.5) {
            this.rrIntervalsSec.push(rr)
            if (this.rrIntervalsSec.length > this.maxRrHistory) {
              this.rrIntervalsSec.shift()
            }
          } else if (rr > 2.5) {
            this.rrIntervalsSec.length = 0
          }
        }
        this.lastPeakSample = this.sampleCount - 1
        this.lastPeakTimeSec = peakTime
        isRPeak = true
      } else if (dtSamples >= refractorySamples * 0.5) {
        this.npki = 0.125 * peakVal + 0.875 * this.npki
        this.thresholdI1 = this.npki + 0.35 * (this.spki - this.npki)
      }
    }

    this.prevPrevMwi = this.prevMwi
    this.prevMwi = mwi
    return isRPeak
  }

  private buildResult(rPeakDetected: boolean): PanTompkinsResult {
    const out = this.resultOut
    const lastBeatAgeSec =
      this.lastPeakTimeSec > -100 ? Math.max(0, this.lastSeenTimeSec - this.lastPeakTimeSec) : this.lastSeenTimeSec

    out.rPeakDetected = rPeakDetected
    out.lastBeatAgeSec = lastBeatAgeSec

    if (this.rrIntervalsSec.length === 0 || lastBeatAgeSec > 3.5) {
      out.bpm = 0
      out.rrVariabilityMs = 0
      out.rrCV = 0
      return out
    }

    const rrs = this.rrIntervalsSec
    let sum = 0
    for (let i = 0; i < rrs.length; i++) sum += rrs[i]
    const meanRR = sum / rrs.length
    out.bpm = meanRR > 0 ? 60 / meanRR : 0

    let rmssd = 0
    let cv = 0
    if (rrs.length >= 2) {
      let sqDiffSum = 0
      let varSum = 0
      for (let i = 0; i < rrs.length; i++) {
        const d = rrs[i] - meanRR
        varSum += d * d
        if (i > 0) {
          const sd = (rrs[i] - rrs[i - 1]) * 1000
          sqDiffSum += sd * sd
        }
      }
      rmssd = Math.sqrt(sqDiffSum / (rrs.length - 1))
      const std = Math.sqrt(varSum / rrs.length)
      cv = meanRR > 0 ? std / meanRR : 0
    }

    out.rrVariabilityMs = rmssd
    out.rrCV = cv
    return out
  }
}
