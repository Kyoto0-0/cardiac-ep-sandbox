import './styles/main.css'
import { ClinicalAudioEngine } from './audio/clinicalAudio'
import { computeEcgSpectrum } from './ecg/fft'
import { PanTompkinsDetector } from './ecg/panTompkins'
import { RhythmClassifier } from './ecg/rhythmClassifier'
import type { EcgMetrics, RhythmState, SpectrumSnapshot } from './ecg/types'
import { computeFrameStepping, DEFAULT_PARAMS, TIME_SCALE_SEC } from './sim/constants'
import { ProtocolController } from './sim/protocols'
import type {
  ActiveStimulus,
  BrushTool,
  GridSize,
  OverlayMode,
  SimParams,
  TissuePreset,
} from './sim/types'
import { WebGLCardiacEngine } from './sim/webglEngine'
import { EcgMonitorCanvas } from './ui/ecgMonitorCanvas'
import { HudController, renderFatalError } from './ui/hudController'

function bootstrap(): void {
  const root = document.getElementById('app')
  if (!root) return

  let engine: WebGLCardiacEngine
  const params: SimParams = { ...DEFAULT_PARAMS }
  const protocols = new ProtocolController()
  const detector = new PanTompkinsDetector()
  const classifier = new RhythmClassifier()
  classifier.reset('NSR')
  const audio = new ClinicalAudioEngine()

  let paused = false
  let singleStepQueued = false
  let contextLostActive = false
  let activeBrush: BrushTool = 'stim'
  let brushRadius = 0.055
  let overlayMode: OverlayMode = 'voltage'
  let showContours = true
  let showRotorTips = true
  let currentPreset: TissuePreset = 'healthy'
  let activeStimPointer: ActiveStimulus | null = null
  let latchedStim: ActiveStimulus | null = null
  let stimLatchTU = 0
  let lastPaintPos: { x: number; y: number } | null = null
  let paintSeed = 1.0

  let lastFrameMs = performance.now()
  let fpsSmooth = 60
  let lastUiUpdateMs = 0
  let lastFftMs = 0
  let cachedSpectrum: SpectrumSnapshot | null = null
  let lastRhythm: RhythmState = 'NSR'
  let unstableWarning = false

  // Wire defibrillator audio callbacks (single source of truth on ProtocolController)
  protocols.onChargeStart = (dur) => audio.startChargeWhine(dur)
  protocols.onDefibReady = () => audio.playReadyChirp()
  protocols.onShockDelivered = (energyJ) => audio.playShockThump(energyJ)

  // Unlock AudioContext cleanly on the very first user gesture
  const unlockOnce = () => {
    audio.unlock()
    window.removeEventListener('pointerdown', unlockOnce)
    window.removeEventListener('keydown', unlockOnce)
  }
  window.addEventListener('pointerdown', unlockOnce, { passive: true })
  window.addEventListener('keydown', unlockOnce, { passive: true })

  let monitor: EcgMonitorCanvas

  const zeroMetrics: EcgMetrics = {
    bpm: 0,
    rrVariabilityMs: 0,
    rrCV: 0,
    dominantFreqHz: 0,
    organizationIndex: 0,
    rhythm: 'NSR',
    leadII: 0,
    leadI: 0,
    meanU: 0,
    activeFrac: 0,
    lastBeatAgeSec: 0,
    rPeakDetected: false,
  }

  function resetSessionState(preset: TissuePreset, seed = 1.0): void {
    activeStimPointer = null
    latchedStim = null
    stimLatchTU = 0
    lastPaintPos = null
    protocols.disarm()
    audio.stopChargeWhine()
    audio.setAsystoleTone(false)
    currentPreset = preset
    engine.applyTissuePreset(preset, seed)
    engine.resetWaveState()
    protocols.resetClock()
    detector.reset()
    classifier.reset('NSR')
    monitor.reset()
    cachedSpectrum = null
    lastRhythm = 'NSR'
    unstableWarning = false
    zeroMetrics.rhythm = 'NSR'
    hud.updateTelemetry(zeroMetrics, fpsSmooth, protocols.activeProtocolLabel, '')
    hud.updateDefibUi(protocols.defibState, protocols.chargeProgress, protocols.selectedEnergyJ, protocols.lockedEnergyJ)
  }

  const hud = new HudController(root, {
    onTogglePause: () => {
      paused = !paused
      hud.setPausedUi(paused)
      if (paused) audio.setAsystoleTone(false)
    },
    onSingleStep: () => {
      paused = true
      hud.setPausedUi(true)
      singleStepQueued = true
    },
    onResetAll: () => {
      const keepDx = engine.gridSize === 512 ? 0.5 : 1.0
      Object.assign(params, DEFAULT_PARAMS, { dx: keepDx })
      hud.syncParamsUi(params)
      protocols.saEnabled = true
      hud.setSaChecked(true)
      protocols.leadEnabled = false
      hud.setLeadChecked(false)
      resetSessionState('healthy')
    },
    onSelectBrush: (tool) => {
      activeBrush = tool
      if (tool !== 'stim') activeStimPointer = null
    },
    onBrushRadiusChange: (r) => {
      brushRadius = r
    },
    onOverlayChange: (mode) => {
      overlayMode = mode
    },
    onToggleContours: (on) => {
      showContours = on
    },
    onToggleRotorTips: (on) => {
      showRotorTips = on
    },
    onToggleLeadI: (on) => {
      monitor.setShowLeadI(on)
    },
    onToggleGridSize: (size: GridSize) => {
      if (engine.isContextLost) return
      engine.resizeGrid(size)
      // Sync dx AFTER resizeGrid so physical domain size stays invariant even on context loss
      params.dx = engine.gridSize === 512 ? 0.5 : 1.0
      hud.setPrecisionLabel(`${engine.formatInfo.precision} · ${engine.gridSize}²`)
      resetSessionState(currentPreset, paintSeed)
    },
    onToggleSa: (on) => {
      protocols.saEnabled = on
    },
    onSaBpmChange: (bpm) => {
      protocols.saBpm = bpm
    },
    onToggleLead: (on) => {
      protocols.leadEnabled = on
    },
    onLeadBpmChange: (bpm) => {
      protocols.leadBpm = bpm
    },
    onTriggerS1S2: () => {
      params.a = DEFAULT_PARAMS.a
      params.mu1 = DEFAULT_PARAMS.mu1
      params.dHealthy = DEFAULT_PARAMS.dHealthy
      hud.syncParamsUi(params)
      resetSessionState('healthy')
      protocols.scheduleS1S2Spiral(engine.gridSize, params)
      hud.updateTelemetry(zeroMetrics, fpsSmooth, protocols.activeProtocolLabel, '')
    },
    onTriggerVF: () => {
      params.mu1 = 0.09
      params.a = 0.125
      params.dHealthy = 1.0
      hud.syncParamsUi(params)
      resetSessionState('fibrosis_vf', Math.random() * 100)
      protocols.scheduleVFBreakup(engine.gridSize, params)
      hud.updateTelemetry(zeroMetrics, fpsSmooth, protocols.activeProtocolLabel, '')
    },
    onLoadInfarction: () => {
      params.a = DEFAULT_PARAMS.a
      params.mu1 = DEFAULT_PARAMS.mu1
      params.dHealthy = 1.0
      hud.syncParamsUi(params)
      resetSessionState('infarction')
      protocols.scheduleInfarctReentry(engine.gridSize, params)
      hud.updateTelemetry(zeroMetrics, fpsSmooth, protocols.activeProtocolLabel, '')
    },
    onDefibEnergyChange: (energyJ) => {
      protocols.setEnergyJ(energyJ)
    },
    onDefibCharge: () => {
      protocols.startCharge()
    },
    onDefibShock: () => {
      protocols.triggerShock()
    },
    onDefibDisarm: () => {
      protocols.disarm()
      audio.stopChargeWhine()
    },
    onParamChange: (patch) => {
      Object.assign(params, patch)
    },
    onToggleAudio: () => audio.toggle(),
    onPointerAction: (nx, ny, isDown, isFirst) => {
      if (!isDown) {
        activeStimPointer = null
        lastPaintPos = null
        return
      }
      if (activeBrush === 'stim') {
        activeStimPointer = { x: nx, y: ny, radius: brushRadius, amplitude: 2.0 }
        if (isFirst) {
          // Latch fast single clicks for 1.0 t.u. (matching SA Node pulse duration)
          latchedStim = { x: nx, y: ny, radius: brushRadius, amplitude: 2.0 }
          stimLatchTU = 1.0
        }
      } else if (activeBrush === 'pacemaker') {
        if (isFirst) {
          protocols.setLeadPosition({ x: nx, y: ny })
          hud.setLeadChecked(true)
        }
      } else {
        if (isFirst || !lastPaintPos) {
          paintSeed += 0.37
          engine.paintTissue(activeBrush, nx, ny, brushRadius, paintSeed)
          lastPaintPos = { x: nx, y: ny }
        } else {
          // Interpolate drag segment so fast strokes never leave gaps in scar walls
          const dx = nx - lastPaintPos.x
          const dy = ny - lastPaintPos.y
          const dist = Math.hypot(dx, dy)
          const spacing = Math.max(0.008, brushRadius * 0.35)
          const steps = Math.max(1, Math.ceil(dist / spacing))
          for (let s = 1; s <= steps; s++) {
            const t = s / steps
            paintSeed += 0.13
            engine.paintTissue(
              activeBrush,
              lastPaintPos.x + dx * t,
              lastPaintPos.y + dy * t,
              brushRadius,
              paintSeed,
            )
          }
          lastPaintPos = { x: nx, y: ny }
        }
      }
    },
  })

  try {
    engine = new WebGLCardiacEngine(hud.refs.simCanvas, 256)
  } catch (err) {
    window.removeEventListener('pointerdown', unlockOnce)
    window.removeEventListener('keydown', unlockOnce)
    hud.dispose()
    renderFatalError(root, err instanceof Error ? err.message : String(err))
    return
  }

  engine.onContextLost = () => {
    contextLostActive = true
    hud.setBannerMessage('WebGL2 context lost — pausing simulation until GPU restores…')
    audio.setAsystoleTone(false)
  }
  engine.onContextRestored = () => {
    contextLostActive = false
    hud.setPrecisionLabel(`${engine.formatInfo.precision} · ${engine.gridSize}²`)
    hud.setBannerMessage('')
  }

  hud.setPrecisionLabel(`${engine.formatInfo.precision} · ${engine.gridSize}²`)
  monitor = new EcgMonitorCanvas(hud.refs.ecgCanvas, hud.refs.spectrumCanvas)

  const handleResize = () => {
    monitor.resize()
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const rect = hud.refs.simCanvas.getBoundingClientRect()
    const w = Math.max(256, Math.floor(rect.width * dpr))
    const h = Math.max(256, Math.floor(rect.height * dpr))
    if (hud.refs.simCanvas.width !== w || hud.refs.simCanvas.height !== h) {
      hud.refs.simCanvas.width = w
      hud.refs.simCanvas.height = h
    }
  }
  window.addEventListener('resize', handleResize)
  handleResize()

  let rafId = 0
  let disposed = false

  const cleanup = () => {
    if (disposed) return
    disposed = true
    cancelAnimationFrame(rafId)
    window.removeEventListener('resize', handleResize)
    window.removeEventListener('pagehide', cleanup)
    window.removeEventListener('pointerdown', unlockOnce)
    window.removeEventListener('keydown', unlockOnce)
    audio.dispose()
    hud.dispose()
    engine.dispose()
  }
  window.addEventListener('pagehide', cleanup)
  if (import.meta.hot) {
    import.meta.hot.dispose(cleanup)
  }

  function frame(nowMs: number): void {
    if (disposed) return
    const dtWallSec = Math.min(0.1, Math.max(0.001, (nowMs - lastFrameMs) / 1000))
    lastFrameMs = nowMs
    fpsSmooth += (1 / dtWallSec - fpsSmooth) * 0.08

    if (!contextLostActive && !engine.isContextLost) {
      const shouldAdvance = !paused || singleStepQueued
      let latestMetrics: EcgMetrics | null = null

      if (shouldAdvance) {
        // Freeze defibrillator charge/flash wall-clock cleanly while paused
        protocols.tickWallClock(dtWallSec)

        // Dynamic CFL stability calculation with 0.5x safety margin
        const { substeps, stepDt } = computeFrameStepping(params, engine.gridSize)
        const stepsToRun = singleStepQueued ? 1 : substeps
        singleStepQueued = false

        for (let i = 0; i < stepsToRun; i++) {
          const sub = protocols.nextSubstep(stepDt)
          let stim = activeStimPointer
          if (!stim && stimLatchTU > 0 && latchedStim) {
            stim = latchedStim
            stimLatchTU = Math.max(0, stimLatchTU - stepDt)
            if (stimLatchTU === 0) latchedStim = null
          }
          engine.step(
            params,
            stepDt,
            stim,
            sub.saStim,
            sub.leadStim,
            sub.rectStim,
            sub.shockEnergyJ,
            sub.shockPhase,
          )
        }

        const readout = engine.computePseudoEcg(params.dHealthy)
        if (readout.unstable) unstableWarning = true

        const simTimeSec = protocols.simTimeTU * TIME_SCALE_SEC
        const pt = detector.pushSample(simTimeSec, readout.leadII)

        if (pt.rPeakDetected) {
          audio.triggerQrsBeep(pt.bpm)
        }

        if (nowMs - lastFftMs >= 120) {
          lastFftMs = nowMs
          const buf = detector.getRecentEcgBuffer()
          if (buf.length >= 64) {
            cachedSpectrum = computeEcgSpectrum(buf, detector.sampleRateHz, 512, 0.5, 10.0)
          }
        }

        const df = cachedSpectrum?.dominantFreqHz ?? 0
        const oi = cachedSpectrum?.organizationIndex ?? 0
        const p2p = detector.getRecentPeakToPeak(2.0)

        const rhythm = classifier.classify({
          timeSec: simTimeSec,
          bpm: pt.bpm,
          rrCV: pt.rrCV,
          dominantFreqHz: df,
          organizationIndex: oi,
          activeFrac: readout.activeFrac,
          peakToPeakEcg: p2p,
          lastBeatAgeSec: pt.lastBeatAgeSec,
        })

        audio.setAsystoleTone(!paused && rhythm === 'ASYSTOLE' && pt.lastBeatAgeSec > 4.0)
        if (rhythm !== lastRhythm) {
          if (rhythm === 'VT' || rhythm === 'VF') {
            audio.playArrhythmiaChime(rhythm)
          }
          lastRhythm = rhythm
        }

        monitor.pushSample(readout.leadII, readout.leadI, pt.rPeakDetected)

        latestMetrics = {
          bpm: pt.bpm,
          rrVariabilityMs: pt.rrVariabilityMs,
          rrCV: pt.rrCV,
          dominantFreqHz: df,
          organizationIndex: oi,
          rhythm,
          leadII: readout.leadII,
          leadI: readout.leadI,
          meanU: readout.meanU,
          activeFrac: readout.activeFrac,
          lastBeatAgeSec: pt.lastBeatAgeSec,
          rPeakDetected: pt.rPeakDetected,
        }
      }

      engine.render(hud.refs.simCanvas.width, hud.refs.simCanvas.height, {
        overlayMode,
        showContours,
        showRotorTips,
        saEnabled: protocols.saEnabled,
        leadEnabled: protocols.leadEnabled,
        leadPos: protocols.leadPos,
        paddleGlow: protocols.getPaddleGlow(),
        shockFlash: protocols.shockFlash,
      })
      monitor.render(cachedSpectrum)

      if (nowMs - lastUiUpdateMs >= 65) {
        lastUiUpdateMs = nowMs
        hud.updateDefibUi(
          protocols.defibState,
          protocols.chargeProgress,
          protocols.selectedEnergyJ,
          protocols.lockedEnergyJ,
        )
        if (latestMetrics) {
          hud.updateTelemetry(
            latestMetrics,
            fpsSmooth,
            protocols.activeProtocolLabel,
            unstableWarning ? 'Numerical instability detected — clamping state variables to safe bounds.' : '',
          )
        }
      }
    }

    rafId = requestAnimationFrame(frame)
  }

  rafId = requestAnimationFrame(frame)
}

bootstrap()
