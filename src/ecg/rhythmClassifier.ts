import type { RhythmState } from './types'

export interface RhythmInput {
  timeSec: number
  bpm: number
  rrCV: number
  dominantFreqHz: number
  organizationIndex: number
  activeFrac: number
  peakToPeakEcg: number
  lastBeatAgeSec: number
}

/**
 * Strictly signal-derived rhythm classifier (zero protocol knowledge).
 * Classifies live pseudo-ECG + GPU active area into:
 *   ASYSTOLE | NSR | VT | VF
 * with 400 ms state hysteresis to avoid badge flicker.
 */
export class RhythmClassifier {
  private currentState: RhythmState = 'ASYSTOLE'
  private candidateState: RhythmState = 'ASYSTOLE'
  private candidateSinceSec = 0
  private readonly hysteresisSec = 0.4

  reset(initial: RhythmState = 'NSR'): void {
    this.currentState = initial
    this.candidateState = initial
    this.candidateSinceSec = 0
  }

  get state(): RhythmState {
    return this.currentState
  }

  classify(input: RhythmInput): RhythmState {
    const raw = this.classifyRaw(input)
    if (raw === this.currentState) {
      this.candidateState = raw
      this.candidateSinceSec = input.timeSec
      return this.currentState
    }

    if (raw !== this.candidateState) {
      this.candidateState = raw
      this.candidateSinceSec = input.timeSec
    }

    if (raw === 'ASYSTOLE' || input.timeSec - this.candidateSinceSec >= this.hysteresisSec) {
      this.currentState = raw
    }

    return this.currentState
  }

  private classifyRaw(input: RhythmInput): RhythmState {
    const {
      bpm,
      rrCV,
      dominantFreqHz,
      organizationIndex,
      activeFrac,
      peakToPeakEcg,
      lastBeatAgeSec,
    } = input

    if (activeFrac < 0.008 && peakToPeakEcg < 0.04 && lastBeatAgeSec > 2.2) {
      return 'ASYSTOLE'
    }
    if (activeFrac < 0.004 && lastBeatAgeSec > 1.2) {
      return 'ASYSTOLE'
    }

    const freqBpm = dominantFreqHz * 60
    const effectiveRate = bpm > 0 ? Math.max(bpm, freqBpm > 150 ? freqBpm : 0) : freqBpm

    const isChaoticSpectrum =
      dominantFreqHz >= 3.2 && organizationIndex < 0.52 && peakToPeakEcg > 0.03
    const isFastDisorganized =
      (dominantFreqHz >= 4.2 && organizationIndex < 0.65) ||
      (bpm >= 185 && rrCV >= 0.14 && organizationIndex < 0.6)
    const isBroadTurbulent =
      activeFrac > 0.42 && rrCV >= 0.18 && dominantFreqHz >= 2.8 && organizationIndex < 0.55

    if (isChaoticSpectrum || isFastDisorganized || isBroadTurbulent) {
      return 'VF'
    }

    if (
      effectiveRate >= 145 ||
      (dominantFreqHz >= 2.4 && organizationIndex >= 0.5) ||
      (bpm >= 140 && activeFrac > 0.18)
    ) {
      return 'VT'
    }

    if (activeFrac > 0.01 || peakToPeakEcg > 0.06 || bpm > 0) {
      return 'NSR'
    }

    return lastBeatAgeSec > 2.2 ? 'ASYSTOLE' : this.currentState
  }
}
