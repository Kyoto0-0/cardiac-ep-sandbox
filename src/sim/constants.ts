import type { SimParams, Vec2 } from './types'

export const DEFAULT_PARAMS: SimParams = {
  k: 8.0,
  a: 0.15,
  eps0: 0.002,
  mu1: 0.2,
  mu2: 0.3,
  dHealthy: 1.0,
  dx: 1.0,
  dt: 0.037,
  substepsPerFrame: 12,
}

/**
 * Physiological time scaling:
 * 1 dimensionless Aliev-Panfilov time unit = 10 ms (0.010 s).
 * Baseline APD ≈ 24.25 t.u. ≈ 242.5 ms, CV ≈ 1.26 cells/t.u.
 * Supports 1:1 capture across the full 40–180 BPM SA Node range.
 */
export const TIME_SCALE_SEC = 0.01

/** Safety clamps allowing brief hyperpolarization during biphasic shock Phase 2 */
export const U_MIN = -0.35
export const U_MAX = 1.35
export const V_MIN = 0.0
export const V_MAX = 5.0

/** Shared active tissue threshold across GPU reduction and CPU reference */
export const ACTIVE_VOLTAGE_THRESHOLD = 0.25

/** Shared ischemic border zone & spatial apico-basal repolarization gradient constants */
export const EPS0_BORDER_MAX_SHIFT = 0.05
export const EPS0_BORDER_ATTEN = 0.35
export const EPS0_APICAL_GRADIENT = 0.015

/** Defibrillator constants */
export const DEFIB_MAX_ENERGY_J = 360.0
export const DEFIB_MIN_ENERGY_J = 50.0
export const DEFIB_CHARGE_DURATION_SEC = 1.6

/**
 * Explicit PDE stability limit with 0.5x safety margin:
 *   dt_safe = 0.5 / (4 * D_max / dx^2 + max(k * a, k * (1 - a)) + k * ((a + 1) / 2)^2)
 */
export function computeSafeDt(params: Pick<SimParams, 'dHealthy' | 'dx' | 'k' | 'a'>): number {
  const safeDx = Math.max(0.1, params.dx)
  const diff = (4.0 * Math.max(0, params.dHealthy)) / (safeDx * safeDx)
  const reactLin = Math.max(params.k * params.a, params.k * (1.0 - params.a))
  const reactQuad = params.k * Math.pow((params.a + 1.0) / 2.0, 2)
  return 0.5 / Math.max(1e-6, diff + reactLin + reactQuad)
}

/**
 * Computes CFL-safe dt and scaled substep count per frame so cranking D or
 * switching 256² <-> 512² preserves stability and smooth simulation speed.
 */
export function computeFrameStepping(
  params: SimParams,
  gridSize: 256 | 512 = 256,
): { substeps: number; stepDt: number; safeDt: number } {
  const safeDt = computeSafeDt(params)
  const targetFrameTU = params.substepsPerFrame * 0.05
  const rawSubsteps = Math.max(1, Math.ceil(targetFrameTU / safeDt))
  // Cap 512² substeps so GPU queue stays responsive while strictly obeying stepDt <= safeDt
  const maxSubsteps = gridSize === 512 ? 16 : 36
  const substeps = Math.min(maxSubsteps, rawSubsteps)
  const stepDt = Math.min(safeDt, targetFrameTU / substeps)
  return { substeps, stepDt, safeDt }
}

/**
 * Virtual Einthoven electrodes outside normalized [0,1]^2 myocardium domain
 * in bottom-up WebGL coordinate convention (y=0 bottom, y=1 top).
 */
export const EINTHOVEN_ELECTRODES: { RA: Vec2; LA: Vec2; LL: Vec2; z0: number } = {
  RA: { x: -0.25, y: 1.25 }, // Right Arm (top-left, anatomical superior-right)
  LA: { x: 1.25, y: 1.25 }, // Left Arm (top-right, anatomical superior-left)
  LL: { x: 0.5, y: -0.35 }, // Left Leg (bottom-center, anatomical inferior apex)
  z0: 0.45,
}

/** Defibrillator paddle normalized coordinates (y=0 bottom, y=1 top) */
export const DEFIB_PADDLES: { sternum: Vec2; apex: Vec2 } = {
  sternum: { x: 0.8, y: 0.84 }, // Anterior upper-right sternum
  apex: { x: 0.2, y: 0.16 }, // Lateral lower-left apex
}

/** Biphasic shock timing in dimensionless time units (dominant P1 + shorter P2) */
export const SHOCK_PHASE1_DURATION_TU = 1.8
export const SHOCK_PHASE2_DURATION_TU = 0.75
export const SHOCK_TOTAL_DURATION_TU = SHOCK_PHASE1_DURATION_TU + SHOCK_PHASE2_DURATION_TU

/** SA node normalized position (top-left in WebGL coords) */
export const SA_NODE_POS: Vec2 = { x: 0.1, y: 0.9 }
export const SA_NODE_RADIUS = 0.068

/** Apico-basal coordinate [0 at proximal SA/base -> 1 at distal LL/apex] */
export function computeApicoBasal(nx: number, ny: number): number {
  return Math.max(0, Math.min(1, 0.5 * (nx + (1.0 - ny))))
}

/** Matches GLSL local eps calculation verbatim (border slowing + mild apical gradient) */
export function computeLocalEps(
  eps0: number,
  aShift: number,
  nx: number,
  ny: number,
  epsApicalGrad = EPS0_APICAL_GRADIENT,
): number {
  const borderRatio = Math.max(0, Math.min(1, aShift / EPS0_BORDER_MAX_SHIFT))
  const apicoBasal = computeApicoBasal(nx, ny)
  return eps0 * (1.0 - EPS0_BORDER_ATTEN * borderRatio) + epsApicalGrad * apicoBasal
}

/**
 * Matches GLSL `apexSternumShockCurrent(...)` verbatim.
 * Dominant depolarizing Phase 1 + shorter lower-amplitude reverse Phase 2
 * across an apex–sternum field gradient (produces transient hyperpolarization
 * near the sternum in Phase 2 while low-energy 50 J shocks leave excitable gaps).
 */
export function computeApexSternumShockCurrent(
  energyJ: number,
  nx: number,
  ny: number,
  phase: 0 | 1 | 2,
): number {
  if (phase === 0 || energyJ <= 0) return 0
  const dx1 = nx - DEFIB_PADDLES.sternum.x
  const dy1 = ny - DEFIB_PADDLES.sternum.y
  const dx2 = nx - DEFIB_PADDLES.apex.x
  const dy2 = ny - DEFIB_PADDLES.apex.y
  const gauss = Math.exp(-(dx1 * dx1 + dy1 * dy1) * 2.4) + Math.exp(-(dx2 * dx2 + dy2 * dy2) * 2.4)
  // Unit-ish axis pointing sternum -> apex: (-0.66, -0.75)
  const proj = (nx - 0.5) * -0.66 + (ny - 0.5) * -0.75
  const eNorm = Math.max(0, Math.min(1, energyJ / DEFIB_MAX_ENERGY_J))
  const baseAmp = 0.08 + 2.4 * eNorm * eNorm
  if (phase === 1) {
    return baseAmp * (0.42 + 0.58 * gauss) * (1.0 + 0.22 * proj)
  }
  return -0.5 * baseAmp * (0.38 + 0.62 * gauss) * (1.0 - 0.55 * proj)
}

/** Returns the active biphasic shock phase (0 | 1 | 2) for elapsed time since shock onset. */
export function getBiphasicPhase(elapsedTU: number): 0 | 1 | 2 {
  if (elapsedTU < 0) return 0
  if (elapsedTU < SHOCK_PHASE1_DURATION_TU) return 1
  if (elapsedTU < SHOCK_TOTAL_DURATION_TU) return 2
  return 0
}

/** Pseudo-ECG scaling factor to yield convenient millivolt-like display range (~[-1.5, +1.5]) */
export const PSEUDO_ECG_DISPLAY_SCALE = 100.0
