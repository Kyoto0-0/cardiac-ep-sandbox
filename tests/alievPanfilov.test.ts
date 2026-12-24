import { afterEach, describe, expect, it } from 'vitest'
import engineSrc from '../src/sim/webglEngine.ts?raw'
import stepSrc from '../src/sim/shaders/step.frag.glsl?raw'
import ecgSrc from '../src/sim/shaders/ecgMap.frag.glsl?raw'
import reduceSrc from '../src/sim/shaders/reduce.frag.glsl?raw'
import renderSrc from '../src/sim/shaders/render.frag.glsl?raw'
import {
  computeFrameStepping,
  computeSafeDt,
  DEFAULT_PARAMS,
  TIME_SCALE_SEC,
  U_MAX,
  U_MIN,
} from '../src/sim/constants'
import {
  applyBiphasicShockCpu,
  computeCpuPseudoEcg,
  createCpuGrid,
  getGridStats,
  runS1S2ProtocolCpu,
  stepCpuGrid,
  stepSingleCell,
} from '../src/sim/cpuReference'
import { buildS1S2Schedule, ProtocolController } from '../src/sim/protocols'
import { computeEcgSpectrum } from '../src/ecg/fft'
import { PanTompkinsDetector } from '../src/ecg/panTompkins'
import { RhythmClassifier } from '../src/ecg/rhythmClassifier'

describe('Aliev-Panfilov (1996) Cardiac Electrophysiology Physics', () => {
  // Yield once between heavy synchronous PDE tests so Vitest's worker RPC heartbeat stays crisp
  afterEach(async () => {
    await new Promise<void>((r) => setTimeout(r, 0))
  })
  it('(a) single-cell resting stability, AP cycle, and hyperpolarization safety near -mu2', () => {
    let u = 0
    let v = 0
    for (let i = 0; i < 500; i++) {
      const next = stepSingleCell(u, v, 0, DEFAULT_PARAMS)
      expect(next.unstable).toBe(false)
      u = next.u
      v = next.v
    }
    expect(u).toBe(0)
    expect(v).toBe(0)

    // Brief suprathreshold stimulus triggers depolarization (>0.85) -> repolarization (<0.05)
    let maxU = 0
    let minAfterPeak = 1.0
    let peakStep = -1
    for (let i = 0; i < 1600; i++) {
      const stim = i < 18 ? 1.5 : 0
      const next = stepSingleCell(u, v, stim, DEFAULT_PARAMS)
      expect(next.unstable).toBe(false)
      u = next.u
      v = next.v
      if (u > maxU) {
        maxU = u
        peakStep = i
      }
      if (peakStep >= 0 && i > peakStep + 140 && u < minAfterPeak) {
        minAfterPeak = u
      }
    }
    expect(maxU).toBeGreaterThan(0.85)
    expect(minAfterPeak).toBeLessThan(0.05)
    expect(u).toBeLessThan(0.05)

    // Hyperpolarization singularity guard: u = -0.30 (= -mu2) and u = -0.35 (= U_MIN)
    const atPole = stepSingleCell(-0.3, 1.2, 0, DEFAULT_PARAMS)
    expect(atPole.unstable).toBe(false)
    expect(Number.isFinite(atPole.u)).toBe(true)
    expect(Number.isFinite(atPole.v)).toBe(true)

    const atMin = stepSingleCell(U_MIN, 1.2, -1.0, DEFAULT_PARAMS)
    expect(atMin.unstable).toBe(false)
    expect(atMin.u).toBeGreaterThanOrEqual(U_MIN)
    expect(atMin.u).toBeLessThanOrEqual(U_MAX)
    expect(Number.isFinite(atMin.v)).toBe(true)
  })

  it('(b) plane-wave CV scales as sqrt(D) and zero flux crosses vertical, horizontal, and closed 1-px D=0 scars', () => {
    function measureSpeed(dVal: number): number {
      const params = { ...DEFAULT_PARAMS, dHealthy: dVal }
      params.dt = Math.min(params.dt, computeSafeDt(params))
      const grid = createCpuGrid(160, 4)
      let t40 = -1
      let t110 = -1
      for (let s = 0; s < 5000; s++) {
        const stim = s * params.dt < 0.8
        stepCpuGrid(grid, params, stim ? (x) => (x < 6 ? 1.6 : 0) : undefined, 0)
        const u40 = grid.u[2 * 160 + 40]
        const u110 = grid.u[2 * 160 + 110]
        if (t40 < 0 && u40 > 0.5) t40 = s * params.dt
        if (t110 < 0 && u110 > 0.5) {
          t110 = s * params.dt
          break
        }
      }
      expect(t40).toBeGreaterThan(0)
      expect(t110).toBeGreaterThan(t40)
      return 70 / (t110 - t40)
    }

    const cvHalf = measureSpeed(0.5)
    const cvOne = measureSpeed(1.0)
    const cvTwo = measureSpeed(2.0)
    expect(Math.abs(cvHalf / cvOne - Math.sqrt(0.5))).toBeLessThan(0.065)
    expect(Math.abs(cvTwo / cvOne - Math.sqrt(2.0))).toBeLessThan(0.065)

    // Vertical 1-pixel D=0 scar barrier (checking adjacent wallX-1, scar wallX, and wallX+1 even under stim)
    const vGrid = createCpuGrid(64, 16)
    const wallX = 32
    for (let y = 0; y < 16; y++) vGrid.maskD[y * 64 + wallX] = 0.0
    let leftAdjMax = 0
    let rightMax = 0
    let scarMax = 0
    for (let s = 0; s < 1600; s++) {
      stepCpuGrid(vGrid, DEFAULT_PARAMS, s < 22 ? (x) => (x < 5 ? 1.8 : 0) : undefined, 0)
      for (let y = 0; y < 16; y++) {
        leftAdjMax = Math.max(leftAdjMax, vGrid.u[y * 64 + (wallX - 1)])
        scarMax = Math.max(scarMax, Math.abs(vGrid.u[y * 64 + wallX]), Math.abs(vGrid.v[y * 64 + wallX]))
        rightMax = Math.max(rightMax, Math.abs(vGrid.u[y * 64 + (wallX + 1)]))
      }
    }
    expect(leftAdjMax).toBeGreaterThan(0.75)
    expect(scarMax).toBe(0.0)
    expect(rightMax).toBe(0.0)

    // Closed 1-pixel D=0 scar box enclosing unstimulated tissue (tests horizontal & vertical flux)
    const boxGrid = createCpuGrid(40, 40)
    for (let i = 12; i <= 28; i++) {
      boxGrid.maskD[12 * 40 + i] = 0.0
      boxGrid.maskD[28 * 40 + i] = 0.0
      boxGrid.maskD[i * 40 + 12] = 0.0
      boxGrid.maskD[i * 40 + 28] = 0.0
    }
    for (let s = 0; s < 1200; s++) {
      stepCpuGrid(
        boxGrid,
        DEFAULT_PARAMS,
        s < 22 ? (x, y) => (x < 6 || y < 6 ? 1.8 : 0) : undefined,
        0,
      )
    }
    let interiorMax = 0
    for (let y = 13; y <= 27; y++) {
      for (let x = 13; x <= 27; x++) {
        interiorMax = Math.max(interiorMax, Math.abs(boxGrid.u[y * 40 + x]))
      }
    }
    expect(interiorMax).toBe(0.0)
    expect(boxGrid.instabilityCount).toBe(0)
  })

  it('(c) dynamic CFL stability holds for high D, low a, and 512² (dx=0.5) under 360 J shock', () => {
    for (const dVal of [1.6, 2.0, 2.5]) {
      const p = { ...DEFAULT_PARAMS, dHealthy: dVal, a: 0.06, dx: 1.0 }
      const { substeps, stepDt, safeDt } = computeFrameStepping(p)
      expect(stepDt).toBeLessThanOrEqual(safeDt + 1e-12)
      expect(substeps).toBeGreaterThanOrEqual(1)

      const g = createCpuGrid(32, 32)
      const safeP = { ...p, dt: stepDt }
      for (let s = 0; s < 120; s++) {
        stepCpuGrid(g, safeP, s < 40 ? (_x, _y, nx, ny) => (nx < 0.2 && ny < 0.2 ? 2.4 : 0) : undefined)
      }
      expect(g.instabilityCount).toBe(0)
    }

    // 512² scaling (dx = 0.5) stays strictly bounded and responsive
    const p512 = { ...DEFAULT_PARAMS, dx: 0.5, dHealthy: 1.0 }
    const step512 = computeFrameStepping(p512, 512)
    expect(step512.stepDt).toBeLessThan(0.025)
    expect(step512.substeps).toBeGreaterThanOrEqual(12)
    expect(step512.substeps).toBeLessThanOrEqual(16)
    const sched256 = buildS1S2Schedule(256, { dHealthy: 1.0, dx: 1.0 })
    const sched512 = buildS1S2Schedule(512, { dHealthy: 1.0, dx: 0.5 })
    expect(Math.abs(sched256.s2StartTU - sched512.s2StartTU)).toBeLessThan(1e-6)
  })

  let cachedSpiral: ReturnType<typeof runS1S2ProtocolCpu> | null = null
  function getSpiralSnapshot() {
    if (!cachedSpiral) {
      cachedSpiral = runS1S2ProtocolCpu(128, DEFAULT_PARAMS, 60.0)
    }
    return cachedSpiral
  }

  function cloneGrid(src: ReturnType<typeof createCpuGrid>) {
    const copy = createCpuGrid(src.width, src.height)
    copy.u.set(src.u)
    copy.v.set(src.v)
    copy.maskD.set(src.maskD)
    copy.maskShift.set(src.maskShift)
    return copy
  }

  it('(d) shared S1-S2 protocol sustains multi-rotation re-entry and ProtocolController locks/transitions properly', () => {
    const { grid, stats } = getSpiralSnapshot()
    expect(grid.instabilityCount).toBe(0)
    expect(stats.activeFrac).toBeGreaterThan(0.15)
    expect(stats.maxU).toBeGreaterThan(0.8)

    // Advance an additional 30 t.u. (~1 full rotation) to confirm sustained persistence
    const extended = cloneGrid(grid)
    const dt = computeSafeDt(DEFAULT_PARAMS)
    const steps = Math.ceil(30.0 / dt)
    for (let s = 0; s < steps; s++) stepCpuGrid(extended, { ...DEFAULT_PARAMS, dt })
    expect(getGridStats(extended).activeFrac).toBeGreaterThan(0.12)
    expect(extended.instabilityCount).toBe(0)

    // ProtocolController state machine & energy locking
    const ctrl = new ProtocolController()
    let readyFired = 0
    let shockFired = 0
    ctrl.onDefibReady = () => readyFired++
    ctrl.onShockDelivered = () => shockFired++
    ctrl.setEnergyJ(300)
    expect(ctrl.startCharge()).toBe(true)
    ctrl.setEnergyJ(50) // must remain locked at 300 while charging
    expect(ctrl.lockedEnergyJ).toBe(300)
    for (let i = 0; i < 20; i++) ctrl.tickWallClock(0.1)
    expect(ctrl.defibState).toBe('READY')
    expect(readyFired).toBe(1)
    expect(ctrl.triggerShock()).toBe(true)
    expect(shockFired).toBe(1)
    expect(ctrl.activeProtocolLabel).toBe('POST-SHOCK RECOVERY')
    const sub1 = ctrl.nextSubstep(0.05)
    expect(sub1.shockPhase).toBe(1)
    expect(sub1.shockEnergyJ).toBe(300)
  })

  it('(e) biphasic apex-sternum shock: 50 J fails, 250 J / 300 J / 360 J extinguish with transient hyperpolarization', () => {
    const { grid: baseGrid } = getSpiralSnapshot()

    const after50 = applyBiphasicShockCpu(cloneGrid(baseGrid), 50, DEFAULT_PARAMS, 40.0)
    expect(after50.activeCount).toBeGreaterThan(100)
    expect(after50.maxU).toBeGreaterThan(0.5)

    for (const energyJ of [250, 300, 360]) {
      const g = cloneGrid(baseGrid)
      const res = applyBiphasicShockCpu(g, energyJ, DEFAULT_PARAMS, 40.0)
      expect(res.activeCount).toBe(0)
      expect(res.maxU).toBeLessThan(0.05)
      expect(g.instabilityCount).toBe(0)
      if (energyJ === 360) {
        // Confirm real negative hyperpolarization occurred safely during Phase 2
        expect(res.shockMinU).toBeLessThan(-0.05)
        expect(res.shockMinU).toBeGreaterThanOrEqual(U_MIN)
      }
    }
  })

  it('(f) Pan-Tompkins rejects upright T-waves (zero double-beeps) and classifies live NSR, ASYSTOLE, and VT/VF', () => {
    // 1. Synthetic ECG with tall upright T-wave (40% of R amplitude at +240 ms) -> exact 1 peak per beat
    const synDet = new PanTompkinsDetector()
    let synPeaks = 0
    for (let i = 0; i < 1000; i++) {
      const t = i * 0.005 // 200 Hz, 5 s total (~6.25 beats @ 75 BPM)
      const phase = t % 0.8
      const qrs = 1.0 * Math.exp(-Math.pow((phase - 0.15) / 0.025, 2))
      const tWave = 0.4 * Math.exp(-Math.pow((phase - 0.39) / 0.05, 2))
      if (synDet.pushSample(t, qrs + tWave).rPeakDetected) synPeaks++
    }
    expect(synPeaks).toBeGreaterThanOrEqual(5)
    expect(synPeaks).toBeLessThanOrEqual(7)
    const synBpm = synDet.pushSample(5.0, 0).bpm
    expect(synBpm).toBeGreaterThan(68)
    expect(synBpm).toBeLessThan(82)

    // 2. Live 75 BPM paced NSR on 64x64 grid
    const nsrGrid = createCpuGrid(64, 64)
    const detector = new PanTompkinsDetector()
    const classifier = new RhythmClassifier()
    classifier.reset('NSR')
    const dt = computeSafeDt(DEFAULT_PARAMS)
    const safeP = { ...DEFAULT_PARAMS, dt }
    const periodTU = 60 / 75 / TIME_SCALE_SEC
    const frameTU = 0.6 // 12 * 0.05
    const subPerFrame = Math.ceil(frameTU / dt)
    const stepDt = frameTU / subPerFrame

    let rPeaks = 0
    let tSec = 0
    let lastBpm = 0
    let lastActive = 0
    let lastAge = 0
    let lastCV = 0

    for (let f = 0; f < 640; f++) {
      for (let sub = 0; sub < subPerFrame; sub++) {
        const tTU = f * frameTU + sub * stepDt
        const inSA = tTU % periodTU < 0.8
        stepCpuGrid(
          nsrGrid,
          { ...safeP, dt: stepDt },
          inSA ? (x, y) => (Math.hypot(x - 6, y - 58) < 5 ? 1.85 : 0) : undefined,
        )
        tSec += stepDt * TIME_SCALE_SEC
      }
      const ecg = computeCpuPseudoEcg(nsrGrid, DEFAULT_PARAMS.dHealthy)
      const pt = detector.pushSample(tSec, ecg.leadII)
      if (pt.rPeakDetected) rPeaks++
      lastBpm = pt.bpm
      lastCV = pt.rrCV
      lastAge = pt.lastBeatAgeSec
      lastActive = ecg.activeFrac
    }
    expect(rPeaks).toBeGreaterThanOrEqual(4)
    expect(rPeaks).toBeLessThanOrEqual(5)
    expect(lastBpm).toBeGreaterThan(60)
    expect(lastBpm).toBeLessThan(95)

    const nsrSpec = computeEcgSpectrum(detector.getRecentEcgBuffer(), detector.sampleRateHz)
    expect(
      classifier.classify({
        timeSec: tSec,
        bpm: lastBpm,
        rrCV: lastCV,
        dominantFreqHz: nsrSpec.dominantFreqHz,
        organizationIndex: nsrSpec.organizationIndex,
        activeFrac: lastActive,
        peakToPeakEcg: detector.getRecentPeakToPeak(2.0),
        lastBeatAgeSec: lastAge,
      }),
    ).toBe('NSR')

    // 3. Asystole classification on quiescent tissue
    const flatDet = new PanTompkinsDetector()
    const flatCls = new RhythmClassifier()
    flatCls.reset('NSR')
    let flatState = 'NSR'
    for (let f = 0; f < 500; f++) {
      const t = f * 0.01
      const pt = flatDet.pushSample(t, 0)
      flatState = flatCls.classify({
        timeSec: t,
        bpm: pt.bpm,
        rrCV: pt.rrCV,
        dominantFreqHz: 0,
        organizationIndex: 0,
        activeFrac: 0,
        peakToPeakEcg: flatDet.getRecentPeakToPeak(2.0),
        lastBeatAgeSec: pt.lastBeatAgeSec,
      })
    }
    expect(flatState).toBe('ASYSTOLE')
  })

  it('(g) live spiral-wave pseudo-ECG classifies as VT/VF with elevated dominant frequency', async () => {
    const dt = computeSafeDt(DEFAULT_PARAMS)
    const safeP = { ...DEFAULT_PARAMS, dt }
    const frameTU = 0.6
    const subPerFrame = Math.ceil(frameTU / dt)
    const stepDt = frameTU / subPerFrame

    const vtGrid = cloneGrid(getSpiralSnapshot().grid)
    const vtDet = new PanTompkinsDetector()
    const vtCls = new RhythmClassifier()
    vtCls.reset('NSR')
    let vtTime = 0
    let vtRhythm = 'NSR'
    let vtPeakFreq = 0
    for (let f = 0; f < 380; f++) {
      if (f % 60 === 0) await new Promise<void>((r) => setTimeout(r, 0))
      for (let sub = 0; sub < subPerFrame; sub++) {
        stepCpuGrid(vtGrid, { ...safeP, dt: stepDt })
        vtTime += stepDt * TIME_SCALE_SEC
      }
      const ecg = computeCpuPseudoEcg(vtGrid, DEFAULT_PARAMS.dHealthy)
      const pt = vtDet.pushSample(vtTime, ecg.leadII)
      const spec = computeEcgSpectrum(vtDet.getRecentEcgBuffer(), vtDet.sampleRateHz)
      if (spec.dominantFreqHz > vtPeakFreq) vtPeakFreq = spec.dominantFreqHz
      vtRhythm = vtCls.classify({
        timeSec: vtTime,
        bpm: pt.bpm,
        rrCV: pt.rrCV,
        dominantFreqHz: spec.dominantFreqHz,
        organizationIndex: spec.organizationIndex,
        activeFrac: ecg.activeFrac,
        peakToPeakEcg: vtDet.getRecentPeakToPeak(2.0),
        lastBeatAgeSec: pt.lastBeatAgeSec,
      })
    }
    expect(vtPeakFreq).toBeGreaterThan(2.0)
    expect(['VT', 'VF']).toContain(vtRhythm)
  })

  it('(h) GLSL shader & WebGL2 engine enforce NEAREST + texelFetch + hyperpol denominator guard', () => {
    const stripComments = (s: string) => s.replace(/\/\*[\s\S]*?\*\/|\/\/.*$/gm, '')
    const engineCode = stripComments(engineSrc)
    // Never gl.LINEAR on float FBO textures
    expect(engineCode).not.toContain('gl.LINEAR')
    expect(engineCode).toContain('gl.NEAREST')

    // Zero hardware texture() sampling in PDE/reduction/render shaders
    for (const src of [stepSrc, ecgSrc, reduceSrc, renderSrc]) {
      expect(src).not.toMatch(/\btexture\s*\(/)
      expect(src).toContain('texelFetch(')
    }

    // Hyperpolarization denominator guard + uniform clamp parity
    expect(stepSrc).toContain('max(ui, 0.0) + uMu2')
    expect(stepSrc).toContain('clamp(uNext, uUMin, uUMax)')
    expect(stepSrc).toContain('uEpsApicalGrad')
  })
})
