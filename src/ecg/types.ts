export type RhythmState = 'NSR' | 'VT' | 'VF' | 'ASYSTOLE'

export interface EcgMetrics {
  bpm: number
  rrVariabilityMs: number
  rrCV: number
  dominantFreqHz: number
  organizationIndex: number
  rhythm: RhythmState
  leadII: number
  leadI: number
  meanU: number
  activeFrac: number
  lastBeatAgeSec: number
  rPeakDetected: boolean
}

export interface SpectrumSnapshot {
  freqs: Float32Array
  magnitudes: Float32Array
  dominantFreqHz: number
  organizationIndex: number
}
