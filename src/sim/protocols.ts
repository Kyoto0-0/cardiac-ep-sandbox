import {
  DEFIB_CHARGE_DURATION_SEC,
  DEFIB_MAX_ENERGY_J,
  DEFIB_MIN_ENERGY_J,
  getBiphasicPhase,
  SA_NODE_POS,
  SA_NODE_RADIUS,
  SHOCK_TOTAL_DURATION_TU,
  TIME_SCALE_SEC,
} from './constants'
import type {
  ActiveStimulus,
  DefibState,
  RectStimulus,
  SimParams,
  Vec2,
} from './types'

export interface ScheduledPulse {
  startTU: number
  endTU: number
  rect: RectStimulus
}

export interface SubstepStimuli {
  saStim: ActiveStimulus | null
  leadStim: ActiveStimulus | null
  rectStim: RectStimulus | null
  shockEnergyJ: number
  shockPhase: 0 | 1 | 2
}

/**
 * Shared pure schedule builder for S1–S2 cross-field spiral rotor induction.
 * Used identically by both the live WebGL2 runtime and the Vitest CPU reference.
 * Computes physical domain width as `gridSize * params.dx` so timing is invariant
 * across 256² (dx=1.0) and 512² (dx=0.5) grids.
 */
export function buildS1S2Schedule(
  gridSize: number,
  params: Pick<SimParams, 'dHealthy' | 'dx'>,
  startTimeTU = 0,
): { pulses: ScheduledPulse[]; s2StartTU: number; s2EndTU: number } {
  const domainLen = gridSize * params.dx
  const cvEst = 1.26 * Math.sqrt(Math.max(0.05, params.dHealthy))
  const s1Width = 0.2
  const travelDelay = ((0.5 - s1Width) * domainLen) / cvEst + 23.0
  const s2StartTU = startTimeTU + travelDelay
  const s2EndTU = s2StartTU + 1.2

  const pulses: ScheduledPulse[] = [
    {
      startTU: startTimeTU,
      endTU: startTimeTU + 1.0,
      rect: { x0: 0.0, y0: 0.0, x1: s1Width, y1: 1.0, amplitude: 1.75 },
    },
    {
      startTU: s2StartTU,
      endTU: s2EndTU,
      rect: { x0: 0.0, y0: 0.0, x1: 0.56, y1: 0.52, amplitude: 1.9 },
    },
  ]

  return { pulses, s2StartTU, s2EndTU }
}

/** Pure schedule builder for heterogeneous multi-wavelet VF breakup. */
export function buildVFSchedule(
  gridSize: number,
  params: Pick<SimParams, 'dHealthy' | 'dx'>,
  startTimeTU = 0,
): { pulses: ScheduledPulse[]; endTU: number } {
  const domainLen = gridSize * params.dx
  const cvEst = 1.26 * Math.sqrt(Math.max(0.05, params.dHealthy))
  const travel = ((0.5 - 0.16) * domainLen) / cvEst + 21.0
  const s2Start = startTimeTU + travel
  const s3Start = s2Start + 24.0
  const s4Start = s3Start + 20.0

  return {
    pulses: [
      { startTU: startTimeTU, endTU: startTimeTU + 1.0, rect: { x0: 0.0, y0: 0.0, x1: 0.16, y1: 1.0, amplitude: 1.85 } },
      { startTU: s2Start, endTU: s2Start + 1.1, rect: { x0: 0.0, y0: 0.0, x1: 0.55, y1: 0.5, amplitude: 1.95 } },
      { startTU: s3Start, endTU: s3Start + 1.0, rect: { x0: 0.45, y0: 0.48, x1: 0.92, y1: 0.92, amplitude: 2.0 } },
      { startTU: s4Start, endTU: s4Start + 1.0, rect: { x0: 0.28, y0: 0.22, x1: 0.68, y1: 0.62, amplitude: 2.0 } },
    ],
    endTU: s4Start + 1.0,
  }
}

/** Pure schedule builder for anatomical MI isthmus re-entry. */
export function buildInfarctSchedule(
  gridSize: number,
  params: Pick<SimParams, 'dHealthy' | 'dx'>,
  startTimeTU = 0,
): { pulses: ScheduledPulse[]; endTU: number } {
  const domainLen = gridSize * params.dx
  const cvEst = 1.26 * Math.sqrt(Math.max(0.05, params.dHealthy))
  const travel = ((0.52 - 0.16) * domainLen) / cvEst + 22.0
  const s2Start = startTimeTU + travel

  return {
    pulses: [
      { startTU: startTimeTU, endTU: startTimeTU + 1.0, rect: { x0: 0.0, y0: 0.0, x1: 0.16, y1: 1.0, amplitude: 1.75 } },
      { startTU: s2Start, endTU: s2Start + 1.2, rect: { x0: 0.18, y0: 0.35, x1: 0.6, y1: 0.56, amplitude: 1.9 } },
    ],
    endTU: s2Start + 1.2,
  }
}

/**
 * Coordinates deterministic EP protocols, SA node pacing, virtual pacemaker lead,
 * and biphasic defibrillator state machine strictly in PDE simulation time.
 */
export class ProtocolController {
  simTimeTU = 0

  // SA Node pacemaker
  saEnabled = true
  saBpm = 72
  private nextSaTU = 0.5
  private saSuppressUntilTU = -1

  // Virtual overdrive pacemaker lead
  leadEnabled = false
  leadPos: Vec2 = { x: 0.72, y: 0.28 }
  leadBpm = 140
  private nextLeadTU = 0

  // Scheduled rectangular S1/S2/S3 protocol pulses
  private pulses: ScheduledPulse[] = []

  // Defibrillator state machine
  readonly chargeDurationSec = DEFIB_CHARGE_DURATION_SEC
  defibState: DefibState = 'DISARMED'
  selectedEnergyJ = 200
  lockedEnergyJ = 200
  chargeProgress = 0
  private chargeElapsedSec = 0
  private shockElapsedTU = 0
  shockFlash = 0
  onChargeStart: ((durationSec: number) => void) | null = null
  onDefibReady: (() => void) | null = null
  onShockDelivered: ((energyJ: number) => void) | null = null

  activeProtocolLabel = 'SA NODE PACING'

  // Preallocated substep return objects (zero per-substep GC allocation)
  private readonly saStimObj: ActiveStimulus = {
    x: SA_NODE_POS.x,
    y: SA_NODE_POS.y,
    radius: SA_NODE_RADIUS,
    amplitude: 1.85,
  }
  private readonly leadStimObj: ActiveStimulus = {
    x: 0.72,
    y: 0.28,
    radius: 0.048,
    amplitude: 1.9,
  }
  private readonly substepOut: SubstepStimuli = {
    saStim: null,
    leadStim: null,
    rectStim: null,
    shockEnergyJ: 0,
    shockPhase: 0,
  }

  resetClock(): void {
    this.simTimeTU = 0
    this.nextSaTU = 0.5
    this.saSuppressUntilTU = -1
    this.nextLeadTU = 0.5
    this.pulses = []
    if (this.defibState === 'DELIVERING') {
      this.defibState = 'DISARMED'
      this.shockElapsedTU = 0
      this.chargeProgress = 0
      this.chargeElapsedSec = 0
    }
    this.shockFlash = 0
    this.activeProtocolLabel = this.saEnabled ? 'SA NODE PACING' : 'QUIESCENT'
  }

  setLeadPosition(pos: Vec2): void {
    this.leadPos = { x: pos.x, y: pos.y }
    this.leadEnabled = true
    this.nextLeadTU = this.simTimeTU + 0.1
  }

  scheduleS1S2Spiral(gridSize: number, params: SimParams): void {
    const sched = buildS1S2Schedule(gridSize, params, this.simTimeTU + 0.2)
    this.pulses = sched.pulses
    this.saSuppressUntilTU = sched.s2StartTU + 12.0
    this.nextSaTU = Math.max(this.nextSaTU, this.saSuppressUntilTU + 1.0)
    this.activeProtocolLabel = 'S1–S2 CROSS-FIELD VT'
  }

  scheduleVFBreakup(gridSize: number, params: SimParams): void {
    const sched = buildVFSchedule(gridSize, params, this.simTimeTU + 0.2)
    this.pulses = sched.pulses
    this.saSuppressUntilTU = sched.endTU + 14.0
    this.nextSaTU = Math.max(this.nextSaTU, this.saSuppressUntilTU + 1.0)
    this.activeProtocolLabel = 'MULTI-WAVELET VF'
  }

  scheduleInfarctReentry(gridSize: number, params: SimParams): void {
    const sched = buildInfarctSchedule(gridSize, params, this.simTimeTU + 0.2)
    this.pulses = sched.pulses
    this.saSuppressUntilTU = sched.endTU + 10.0
    this.nextSaTU = Math.max(this.nextSaTU, this.saSuppressUntilTU + 1.0)
    this.activeProtocolLabel = 'MI ISTHMUS RE-ENTRY'
  }

  setEnergyJ(energyJ: number): void {
    if (this.defibState !== 'DISARMED') {
      return // Energy is locked while charging/ready/delivering
    }
    this.selectedEnergyJ = Math.max(DEFIB_MIN_ENERGY_J, Math.min(DEFIB_MAX_ENERGY_J, Math.round(energyJ)))
  }

  startCharge(): boolean {
    if (this.defibState !== 'DISARMED') return false
    this.defibState = 'CHARGING'
    this.lockedEnergyJ = this.selectedEnergyJ
    this.chargeElapsedSec = 0
    this.chargeProgress = 0
    this.onChargeStart?.(this.chargeDurationSec)
    return true
  }

  disarm(): void {
    if (this.defibState === 'DELIVERING') return
    this.defibState = 'DISARMED'
    this.chargeProgress = 0
    this.chargeElapsedSec = 0
  }

  triggerShock(): boolean {
    if (this.defibState !== 'READY') return false
    this.defibState = 'DELIVERING'
    this.shockElapsedTU = 0
    this.shockFlash = 1.0
    this.activeProtocolLabel = 'POST-SHOCK RECOVERY'
    this.onShockDelivered?.(this.lockedEnergyJ)
    this.nextSaTU = Math.max(this.nextSaTU, this.simTimeTU + 36.0)
    return true
  }

  /** Advance wall-clock timers (charge progress, discharge flash fade). */
  tickWallClock(deltaSec: number): void {
    const dt = Math.min(0.1, Math.max(0, deltaSec))
    if (this.defibState === 'CHARGING') {
      this.chargeElapsedSec += dt
      this.chargeProgress = Math.min(1, this.chargeElapsedSec / this.chargeDurationSec)
      if (this.chargeElapsedSec >= this.chargeDurationSec) {
        this.defibState = 'READY'
        this.chargeProgress = 1
        this.onDefibReady?.()
      }
    }
    if (this.shockFlash > 0) {
      this.shockFlash = Math.max(0, this.shockFlash - dt * 2.8)
    }
  }

  getPaddleGlow(): number {
    if (this.defibState === 'CHARGING') return 0.25 + 0.5 * this.chargeProgress
    if (this.defibState === 'READY') return 0.92
    if (this.defibState === 'DELIVERING') return 1.0
    return 0
  }

  /** Returns preallocated active stimuli for the current PDE substep and advances simTimeTU by `dtTU`. */
  nextSubstep(dtTU: number): SubstepStimuli {
    const t = this.simTimeTU
    const pulseDur = 0.85
    const out = this.substepOut
    out.saStim = null
    out.leadStim = null
    out.rectStim = null
    out.shockEnergyJ = 0
    out.shockPhase = 0

    // SA Node pacemaker
    if (this.saEnabled && t >= this.saSuppressUntilTU) {
      const periodTU = 60 / Math.max(30, this.saBpm) / TIME_SCALE_SEC
      if (t >= this.nextSaTU && t < this.nextSaTU + pulseDur) {
        out.saStim = this.saStimObj
      } else if (t >= this.nextSaTU + pulseDur) {
        while (this.nextSaTU + pulseDur <= t) {
          this.nextSaTU += periodTU
        }
      }
    }

    // Virtual overdrive pacemaker lead
    if (this.leadEnabled) {
      const periodTU = 60 / Math.max(40, this.leadBpm) / TIME_SCALE_SEC
      if (t >= this.nextLeadTU && t < this.nextLeadTU + pulseDur) {
        this.leadStimObj.x = this.leadPos.x
        this.leadStimObj.y = this.leadPos.y
        out.leadStim = this.leadStimObj
      } else if (t >= this.nextLeadTU + pulseDur) {
        while (this.nextLeadTU + pulseDur <= t) {
          this.nextLeadTU += periodTU
        }
      }
    }

    // Scheduled rectangular protocol pulse
    for (let i = this.pulses.length - 1; i >= 0; i--) {
      const p = this.pulses[i]
      if (t > p.endTU) {
        this.pulses.splice(i, 1)
      } else if (t >= p.startTU && t <= p.endTU) {
        out.rectStim = p.rect
      }
    }

    // Biphasic defibrillator waveform
    if (this.defibState === 'DELIVERING') {
      const phase = getBiphasicPhase(this.shockElapsedTU)
      if (phase !== 0) {
        out.shockEnergyJ = this.lockedEnergyJ
        out.shockPhase = phase
      }
      this.shockElapsedTU += dtTU
      if (this.shockElapsedTU >= SHOCK_TOTAL_DURATION_TU) {
        this.defibState = 'DISARMED'
        this.chargeProgress = 0
        this.shockElapsedTU = 0
      }
    }

    this.simTimeTU += dtTU
    return out
  }
}
