export type { EcgMetrics, RhythmState, SpectrumSnapshot } from '../ecg/types'

export type GridSize = 256 | 512

export type OverlayMode = 'voltage' | 'refractory' | 'gradient' | 'split'

export type BrushTool = 'stim' | 'scar' | 'fibrosis' | 'heal' | 'pacemaker'

export type DefibState = 'DISARMED' | 'CHARGING' | 'READY' | 'DELIVERING'

export interface SimParams {
  k: number
  a: number
  eps0: number
  mu1: number
  mu2: number
  dHealthy: number
  dx: number
  dt: number
  substepsPerFrame: number
}

export interface Vec2 {
  x: number
  y: number
}

export interface ActiveStimulus {
  x: number // normalized [0, 1]
  y: number // normalized [0, 1]
  radius: number // normalized radius
  amplitude: number
}

export interface RectStimulus {
  x0: number // normalized [0, 1]
  y0: number // normalized [0, 1]
  x1: number // normalized [0, 1]
  y1: number // normalized [0, 1]
  amplitude: number
}

export type TissuePreset = 'healthy' | 'infarction' | 'fibrosis_vf'
