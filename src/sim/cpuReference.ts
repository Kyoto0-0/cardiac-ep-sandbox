import {
  ACTIVE_VOLTAGE_THRESHOLD,
  computeApexSternumShockCurrent,
  computeLocalEps,
  computeSafeDt,
  EINTHOVEN_ELECTRODES,
  EPS0_APICAL_GRADIENT,
  getBiphasicPhase,
  PSEUDO_ECG_DISPLAY_SCALE,
  SHOCK_TOTAL_DURATION_TU,
  U_MAX,
  U_MIN,
  V_MAX,
  V_MIN,
} from './constants'
import { buildS1S2Schedule } from './protocols'
import type { SimParams } from './types'

export interface CpuGrid {
  width: number
  height: number
  u: Float32Array
  v: Float32Array
  uNext: Float32Array
  vNext: Float32Array
  /** Normalized conductivity in [0, 1] (1.0 healthy, 0.35 border, 0.0 scar) */
  maskD: Float32Array
  /** Local excitability shift a_shift >= 0 (ischemic border zone) */
  maskShift: Float32Array
  instabilityCount: number
}

export type CpuStimFn = (x: number, y: number, nx: number, ny: number) => number

export function createCpuGrid(width: number, height: number = width): CpuGrid {
  const size = width * height
  const maskD = new Float32Array(size)
  maskD.fill(1.0)
  return {
    width,
    height,
    u: new Float32Array(size),
    v: new Float32Array(size),
    uNext: new Float32Array(size),
    vNext: new Float32Array(size),
    maskD,
    maskShift: new Float32Array(size),
    instabilityCount: 0,
  }
}

export function resetCpuWaveState(grid: CpuGrid): void {
  grid.u.fill(0)
  grid.v.fill(0)
  grid.uNext.fill(0)
  grid.vNext.fill(0)
  grid.instabilityCount = 0
}

/**
 * Single-cell Aliev-Panfilov (1996) Euler step (D = 0).
 * Guards denominator with Math.max(u, 0.0) + mu2 so hyperpolarization u ∈ [-0.35, 0)
 * never hits the u = -mu2 singularity.
 */
export function stepSingleCell(
  u: number,
  v: number,
  stim: number,
  params: SimParams,
  aShift = 0,
  epsApicalGrad = 0,
): { u: number; v: number; unstable: boolean } {
  const aLoc = params.a + aShift
  const epsLoc = computeLocalEps(params.eps0, aShift, 0, 1, epsApicalGrad)

  const du = -params.k * u * (u - aLoc) * (u - 1.0) - u * v + stim
  const dv =
    (epsLoc + (params.mu1 * v) / (Math.max(u, 0.0) + params.mu2)) *
    (-v - params.k * u * (u - aLoc - 1.0))

  let uOut = u + params.dt * du
  let vOut = v + params.dt * dv
  const unstable =
    !Number.isFinite(uOut) ||
    !Number.isFinite(vOut) ||
    uOut < -0.8 ||
    uOut > 2.5 ||
    vOut < -0.5 ||
    vOut > 8.0

  if (!Number.isFinite(uOut)) uOut = 0
  if (!Number.isFinite(vOut)) vOut = 0

  uOut = Math.max(U_MIN, Math.min(U_MAX, uOut))
  vOut = Math.max(V_MIN, Math.min(V_MAX, vOut))

  return { u: uOut, v: vOut, unstable }
}

/**
 * Exact 2D heterogeneous Aliev-Panfilov (1996) step matching `step.frag.glsl` verbatim.
 * Uses harmonic face-averaged conductance:
 *   D_face = 2 * D_i * D_j / (D_i + D_j + 1e-6)
 * with strict Neumann zero-flux domain boundaries and zero leak across dead scars.
 */
export function stepCpuGrid(
  grid: CpuGrid,
  params: SimParams,
  stimFn?: CpuStimFn,
  epsApicalGrad = EPS0_APICAL_GRADIENT,
): void {
  const { width: w, height: h, u, v, uNext, vNext, maskD, maskShift } = grid
  const { k, a, eps0, mu1, mu2, dHealthy, dx, dt } = params
  const invDx2 = 1.0 / (dx * dx)

  for (let y = 0; y < h; y++) {
    const yD = y > 0 ? y - 1 : 0
    const yU = y < h - 1 ? y + 1 : h - 1
    const ny = (y + 0.5) / h
    const row = y * w
    const rowD = yD * w
    const rowU = yU * w

    for (let x = 0; x < w; x++) {
      const idx = row + x
      const dNormC = maskD[idx]

      // Strict dead scar isolation: zero electrical state & zero leakage
      if (dNormC <= 1e-5) {
        uNext[idx] = 0
        vNext[idx] = 0
        continue
      }

      const xL = x > 0 ? x - 1 : 0
      const xR = x < w - 1 ? x + 1 : w - 1
      const nx = (x + 0.5) / w

      const idxL = row + xL
      const idxR = row + xR
      const idxD = rowD + x
      const idxU = rowU + x

      const dC = dNormC * dHealthy
      const dL = maskD[idxL] * dHealthy
      const dR = maskD[idxR] * dHealthy
      const dD = maskD[idxD] * dHealthy
      const dU = maskD[idxU] * dHealthy

      const dfL = (2.0 * dC * dL) / (dC + dL + 1e-6)
      const dfR = (2.0 * dC * dR) / (dC + dR + 1e-6)
      const dfD = (2.0 * dC * dD) / (dC + dD + 1e-6)
      const dfU = (2.0 * dC * dU) / (dC + dU + 1e-6)

      const ui = u[idx]
      const vi = v[idx]

      const divFlux =
        (dfL * (u[idxL] - ui) +
          dfR * (u[idxR] - ui) +
          dfD * (u[idxD] - ui) +
          dfU * (u[idxU] - ui)) *
        invDx2

      const aShift = maskShift[idx]
      const aLoc = a + aShift
      const epsLoc = computeLocalEps(eps0, aShift, nx, ny, epsApicalGrad)

      const stim = stimFn ? stimFn(x, y, nx, ny) : 0
      const du = divFlux - k * ui * (ui - aLoc) * (ui - 1.0) - ui * vi + stim
      const dv =
        (epsLoc + (mu1 * vi) / (Math.max(ui, 0.0) + mu2)) *
        (-vi - k * ui * (ui - aLoc - 1.0))

      let uOut = ui + dt * du
      let vOut = vi + dt * dv

      if (
        !Number.isFinite(uOut) ||
        !Number.isFinite(vOut) ||
        uOut < -0.8 ||
        uOut > 2.5 ||
        vOut < -0.5 ||
        vOut > 8.0
      ) {
        grid.instabilityCount++
        if (!Number.isFinite(uOut)) uOut = 0
        if (!Number.isFinite(vOut)) vOut = 0
      }

      uNext[idx] = Math.max(U_MIN, Math.min(U_MAX, uOut))
      vNext[idx] = Math.max(V_MIN, Math.min(V_MAX, vOut))
    }
  }

  grid.u = uNext
  grid.v = vNext
  grid.uNext = u
  grid.vNext = v
}

function gradInvR(nx: number, ny: number, ex: number, ey: number, z0: number): [number, number] {
  const rx = nx - ex
  const ry = ny - ey
  const r2 = rx * rx + ry * ry + z0 * z0
  const invR3 = -1.0 / (r2 * Math.sqrt(r2))
  return [rx * invR3, ry * invR3]
}

/**
 * Exact spatial pseudo-ECG field integral matching `ecgMap.frag.glsl` + averaging reduction.
 */
export function computeCpuPseudoEcg(
  grid: CpuGrid,
  dHealthy: number,
): { leadI: number; leadII: number; meanU: number; activeFrac: number } {
  const { width: w, height: h, u, maskD } = grid
  const { RA, LA, LL, z0 } = EINTHOVEN_ELECTRODES
  const ecgScale = PSEUDO_ECG_DISPLAY_SCALE * (Math.max(w, h) / 128.0)
  let sumLeadI = 0
  let sumLeadII = 0
  let sumU = 0
  let activeCount = 0

  for (let y = 0; y < h; y++) {
    const yD = y > 0 ? y - 1 : 0
    const yU = y < h - 1 ? y + 1 : h - 1
    const ny = (y + 0.5) / h
    const row = y * w
    const rowD = yD * w
    const rowU = yU * w

    for (let x = 0; x < w; x++) {
      const idx = row + x
      const xL = x > 0 ? x - 1 : 0
      const xR = x < w - 1 ? x + 1 : w - 1
      const ui = u[idx]
      sumU += ui
      if (ui > ACTIVE_VOLTAGE_THRESHOLD) activeCount++

      const gx = 0.5 * (u[row + xR] - u[row + xL])
      const gy = 0.5 * (u[rowU + x] - u[rowD + x])
      const dLoc = maskD[idx] * dHealthy
      const nx = (x + 0.5) / w

      const gRA = gradInvR(nx, ny, RA.x, RA.y, z0)
      const gLA = gradInvR(nx, ny, LA.x, LA.y, z0)
      const gLL = gradInvR(nx, ny, LL.x, LL.y, z0)

      const phiRA = -dLoc * (gx * gRA[0] + gy * gRA[1])
      const phiLA = -dLoc * (gx * gLA[0] + gy * gLA[1])
      const phiLL = -dLoc * (gx * gLL[0] + gy * gLL[1])

      sumLeadI += (phiLA - phiRA) * ecgScale
      sumLeadII += (phiLL - phiRA) * ecgScale
    }
  }

  const total = w * h
  return {
    leadI: sumLeadI / total,
    leadII: sumLeadII / total,
    meanU: sumU / total,
    activeFrac: activeCount / total,
  }
}

export function getGridStats(grid: CpuGrid): {
  activeCount: number
  activeFrac: number
  maxU: number
  minU: number
  meanU: number
} {
  const { u } = grid
  let activeCount = 0
  let maxU = -Infinity
  let minU = Infinity
  let sumU = 0
  for (let i = 0; i < u.length; i++) {
    const val = u[i]
    sumU += val
    if (val > ACTIVE_VOLTAGE_THRESHOLD) activeCount++
    if (val > maxU) maxU = val
    if (val < minU) minU = val
  }
  return {
    activeCount,
    activeFrac: activeCount / u.length,
    maxU,
    minU,
    meanU: sumU / u.length,
  }
}

/**
 * Runs the EXACT shared `buildS1S2Schedule` protocol on a CPU grid with CFL-safe `dt`.
 */
export function runS1S2ProtocolCpu(
  size: number,
  params: SimParams,
  postS2TU = 60.0,
): { grid: CpuGrid; s2StartTU: number; dtUsed: number; stats: ReturnType<typeof getGridStats> } {
  const grid = createCpuGrid(size, size)
  const dtUsed = Math.min(params.dt, computeSafeDt(params))
  const safeParams: SimParams = { ...params, dt: dtUsed }
  const { pulses, s2StartTU, s2EndTU } = buildS1S2Schedule(size, safeParams, 0)
  const totalSteps = Math.ceil((s2EndTU + postS2TU) / dtUsed)

  for (let step = 0; step < totalSteps; step++) {
    const t = step * dtUsed
    let activeRect = null as (typeof pulses)[number]['rect'] | null
    for (let i = 0; i < pulses.length; i++) {
      if (t >= pulses[i].startTU && t <= pulses[i].endTU) {
        activeRect = pulses[i].rect
        break
      }
    }

    stepCpuGrid(
      grid,
      safeParams,
      activeRect
        ? (_x, _y, nx, ny) =>
            nx >= activeRect!.x0 &&
            nx <= activeRect!.x1 &&
            ny >= activeRect!.y0 &&
            ny <= activeRect!.y1
              ? activeRect!.amplitude
              : 0
        : undefined,
    )
  }

  return { grid, s2StartTU, dtUsed, stats: getGridStats(grid) }
}

/**
 * Applies a complete biphasic apex–sternum defibrillation shock using CFL-safe `dt`
 * and tracks minU/maxU observed during the shock plus post-settle survival/extinction.
 */
export function applyBiphasicShockCpu(
  grid: CpuGrid,
  energyJ: number,
  params: SimParams,
  settleTU = 40.0,
): ReturnType<typeof getGridStats> & { shockMinU: number; shockMaxU: number } {
  const dtUsed = Math.min(params.dt, computeSafeDt(params))
  const safeParams: SimParams = { ...params, dt: dtUsed }
  const shockSteps = Math.ceil(SHOCK_TOTAL_DURATION_TU / dtUsed)
  let shockMinU = Infinity
  let shockMaxU = -Infinity

  for (let s = 0; s < shockSteps; s++) {
    const phase = getBiphasicPhase(s * dtUsed)
    stepCpuGrid(
      grid,
      safeParams,
      phase !== 0
        ? (_x, _y, nx, ny) => computeApexSternumShockCurrent(energyJ, nx, ny, phase)
        : undefined,
    )
    for (let i = 0; i < grid.u.length; i++) {
      const val = grid.u[i]
      if (val < shockMinU) shockMinU = val
      if (val > shockMaxU) shockMaxU = val
    }
  }

  const settleSteps = Math.ceil(settleTU / dtUsed)
  for (let s = 0; s < settleSteps; s++) {
    stepCpuGrid(grid, safeParams)
  }

  return { ...getGridStats(grid), shockMinU, shockMaxU }
}
