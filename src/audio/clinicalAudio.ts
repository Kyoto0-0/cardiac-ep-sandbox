/**
 * 100% procedural Web Audio API clinical synthesizer (zero external audio files).
 * Muted by default until user enables audio; cleanly unlocks on user gesture
 * and properly stops/disconnects all oscillator nodes.
 */
export class ClinicalAudioEngine {
  private ctx: AudioContext | null = null
  private masterGain: GainNode | null = null
  private enabled = false

  // Continuous flatline / asystole tone nodes (fully tracked & cleaned up on stop)
  private flatOsc: OscillatorNode | null = null
  private flatHarm: OscillatorNode | null = null
  private flatHarmGain: GainNode | null = null
  private flatGain: GainNode | null = null
  private desiredFlatActive = false
  private flatRunning = false

  // Charge whine nodes
  private chargeOsc: OscillatorNode | null = null
  private chargeGain: GainNode | null = null

  private lastAlarmTimeMs = 0

  get isEnabled(): boolean {
    return this.enabled
  }

  /** Pre-unlock AudioContext on first user gesture so subsequent toggles respond instantaneously. */
  unlock(): void {
    const ctx = this.ensureContext()
    if (ctx && ctx.state === 'suspended') {
      void ctx.resume().then(() => {
        if (this.enabled) {
          this.syncAsystoleNode()
        }
      })
    }
  }

  toggle(): boolean {
    this.setEnabled(!this.enabled)
    return this.enabled
  }

  setEnabled(on: boolean): void {
    this.enabled = on
    if (on) {
      const ctx = this.ensureContext()
      if (ctx) {
        const apply = () => {
          if (!this.enabled || !this.masterGain || !this.ctx) return
          this.masterGain.gain.setTargetAtTime(0.45, this.ctx.currentTime, 0.03)
          this.syncAsystoleNode()
        }
        if (ctx.state === 'suspended') {
          void ctx.resume().then(apply)
        } else {
          apply()
        }
      }
    } else {
      this.stopChargeWhine()
      this.stopAsystoleNodes()
      if (this.masterGain && this.ctx) {
        this.masterGain.gain.setTargetAtTime(0.0, this.ctx.currentTime, 0.03)
      }
    }
  }

  /** Releases all oscillators and closes the underlying AudioContext on teardown/HMR. */
  dispose(): void {
    this.enabled = false
    this.desiredFlatActive = false
    this.stopChargeWhine()
    this.stopAsystoleNodes()
    const ctx = this.ctx
    this.ctx = null
    this.masterGain = null
    if (ctx) {
      void ctx.close()
    }
  }

  private ensureContext(): AudioContext | null {
    if (this.ctx) return this.ctx
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
    if (!AudioCtx) return null
    const ctx = new AudioCtx()
    const master = ctx.createGain()
    master.gain.value = this.enabled ? 0.45 : 0.0
    master.connect(ctx.destination)
    this.ctx = ctx
    this.masterGain = master
    return ctx
  }

  /** Crisp pulse-oximeter QRS beep triggered strictly by Pan-Tompkins R-peak detections. */
  triggerQrsBeep(bpm: number): void {
    if (!this.enabled) return
    const ctx = this.ensureContext()
    if (!ctx || !this.masterGain || ctx.state !== 'running') return

    const now = ctx.currentTime
    const clampedBpm = Math.max(40, Math.min(240, bpm || 72))
    const freq = 760 + ((clampedBpm - 40) / 200) * 320

    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.type = 'sine'
    osc.frequency.setValueAtTime(freq, now)

    gain.gain.setValueAtTime(0.0001, now)
    gain.gain.exponentialRampToValueAtTime(0.24, now + 0.006)
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.068)

    osc.connect(gain)
    gain.connect(this.masterGain)
    osc.onended = () => {
      osc.disconnect()
      gain.disconnect()
    }
    osc.start(now)
    osc.stop(now + 0.075)
  }

  /** Requests continuous clinical flatline tone; synced safely whenever AudioContext becomes running. */
  setAsystoleTone(active: boolean): void {
    this.desiredFlatActive = active
    this.syncAsystoleNode()
  }

  private syncAsystoleNode(): void {
    const shouldPlay = this.desiredFlatActive && this.enabled
    if (!shouldPlay) {
      if (this.flatRunning) {
        this.stopAsystoleNodes()
      }
      return
    }

    const ctx = this.ctx
    const master = this.masterGain
    if (!ctx || !master || ctx.state !== 'running') return
    if (this.flatRunning) return

    const now = ctx.currentTime
    const osc = ctx.createOscillator()
    const harm = ctx.createOscillator()
    const harmGain = ctx.createGain()
    const g = ctx.createGain()

    osc.type = 'sine'
    osc.frequency.value = 440
    harm.type = 'sine'
    harm.frequency.value = 880
    harmGain.gain.value = 0.08
    g.gain.setValueAtTime(0.0001, now)
    g.gain.exponentialRampToValueAtTime(0.22, now + 0.08)

    osc.connect(g)
    harm.connect(harmGain)
    harmGain.connect(g)
    g.connect(master)

    osc.start(now)
    harm.start(now)

    this.flatOsc = osc
    this.flatHarm = harm
    this.flatHarmGain = harmGain
    this.flatGain = g
    this.flatRunning = true
  }

  private stopAsystoleNodes(): void {
    const osc = this.flatOsc
    const harm = this.flatHarm
    const harmGain = this.flatHarmGain
    const g = this.flatGain
    this.flatOsc = null
    this.flatHarm = null
    this.flatHarmGain = null
    this.flatGain = null
    this.flatRunning = false

    if (!osc && !harm && !g) return
    const ctx = this.ctx
    const stopAt = ctx ? ctx.currentTime + 0.09 : 0

    if (g && ctx) {
      g.gain.cancelScheduledValues(ctx.currentTime)
      g.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.025)
    }

    const cleanup = () => {
      try {
        osc?.disconnect()
        harm?.disconnect()
        harmGain?.disconnect()
        g?.disconnect()
      } catch {
        /* already disconnected */
      }
    }

    try {
      if (osc) {
        osc.onended = cleanup
        osc.stop(stopAt)
      }
      harm?.stop(stopAt)
    } catch {
      cleanup()
    }
  }

  /** Rising exponential capacitor charge whine. */
  startChargeWhine(durationSec = 1.6): void {
    if (!this.enabled) return
    const ctx = this.ensureContext()
    if (!ctx || !this.masterGain || ctx.state !== 'running') return
    this.stopChargeWhine()

    const now = ctx.currentTime
    const osc = ctx.createOscillator()
    const g = ctx.createGain()
    osc.type = 'sawtooth'
    osc.frequency.setValueAtTime(320, now)
    osc.frequency.exponentialRampToValueAtTime(2400, now + durationSec)

    const filter = ctx.createBiquadFilter()
    filter.type = 'bandpass'
    filter.frequency.setValueAtTime(700, now)
    filter.frequency.exponentialRampToValueAtTime(2600, now + durationSec)
    filter.Q.value = 2.5

    g.gain.setValueAtTime(0.001, now)
    g.gain.linearRampToValueAtTime(0.16, now + 0.08)
    g.gain.setValueAtTime(0.16, now + Math.max(0.1, durationSec - 0.05))
    g.gain.linearRampToValueAtTime(0.0001, now + durationSec + 0.08)

    osc.connect(filter)
    filter.connect(g)
    g.connect(this.masterGain)

    osc.onended = () => {
      osc.disconnect()
      filter.disconnect()
      g.disconnect()
      if (this.chargeOsc === osc) {
        this.chargeOsc = null
        this.chargeGain = null
      }
    }

    osc.start(now)
    osc.stop(now + durationSec + 0.1)
    this.chargeOsc = osc
    this.chargeGain = g
  }

  stopChargeWhine(): void {
    const osc = this.chargeOsc
    const g = this.chargeGain
    this.chargeOsc = null
    this.chargeGain = null
    if (!osc) return
    try {
      osc.stop()
      osc.disconnect()
    } catch {
      /* already stopped */
    }
    try {
      g?.disconnect()
    } catch {
      /* already disconnected */
    }
  }

  playReadyChirp(): void {
    if (!this.enabled) return
    const ctx = this.ensureContext()
    if (!ctx || !this.masterGain || ctx.state !== 'running') return
    const now = ctx.currentTime

    for (const offset of [0, 0.11]) {
      const osc = ctx.createOscillator()
      const g = ctx.createGain()
      osc.type = 'triangle'
      osc.frequency.setValueAtTime(1920, now + offset)
      g.gain.setValueAtTime(0.0001, now + offset)
      g.gain.exponentialRampToValueAtTime(0.24, now + offset + 0.005)
      g.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.075)
      osc.connect(g)
      g.connect(this.masterGain)
      osc.onended = () => {
        osc.disconnect()
        g.disconnect()
      }
      osc.start(now + offset)
      osc.stop(now + offset + 0.085)
    }
  }

  playShockThump(energyJ: number): void {
    this.stopChargeWhine()
    if (!this.enabled) return
    const ctx = this.ensureContext()
    if (!ctx || !this.masterGain || ctx.state !== 'running') return

    const now = ctx.currentTime
    const scale = 0.45 + 0.55 * (energyJ / 360)

    const osc = ctx.createOscillator()
    const g = ctx.createGain()
    osc.type = 'sine'
    osc.frequency.setValueAtTime(125, now)
    osc.frequency.exponentialRampToValueAtTime(36, now + 0.22)
    g.gain.setValueAtTime(0.001, now)
    g.gain.exponentialRampToValueAtTime(0.65 * scale, now + 0.006)
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.34)
    osc.connect(g)
    g.connect(this.masterGain)
    osc.onended = () => {
      osc.disconnect()
      g.disconnect()
    }
    osc.start(now)
    osc.stop(now + 0.36)

    const bufLen = Math.floor(ctx.sampleRate * 0.09)
    const buf = ctx.createBuffer(1, bufLen, ctx.sampleRate)
    const data = buf.getChannelData(0)
    for (let i = 0; i < bufLen; i++) {
      data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (bufLen * 0.25))
    }
    const noise = ctx.createBufferSource()
    noise.buffer = buf
    const lp = ctx.createBiquadFilter()
    lp.type = 'lowpass'
    lp.frequency.value = 1400
    const ng = ctx.createGain()
    ng.gain.value = 0.35 * scale
    noise.connect(lp)
    lp.connect(ng)
    ng.connect(this.masterGain)
    noise.onended = () => {
      noise.disconnect()
      lp.disconnect()
      ng.disconnect()
    }
    noise.start(now)
  }

  playArrhythmiaChime(type: 'VT' | 'VF'): void {
    if (!this.enabled) return
    const ms = performance.now()
    if (ms - this.lastAlarmTimeMs < 4000) return
    this.lastAlarmTimeMs = ms

    const ctx = this.ensureContext()
    if (!ctx || !this.masterGain || ctx.state !== 'running') return
    const now = ctx.currentTime
    const notes = type === 'VF' ? [988, 784, 988] : [880, 698]

    notes.forEach((freq, i) => {
      const t = now + i * 0.13
      const osc = ctx.createOscillator()
      const g = ctx.createGain()
      osc.type = 'sine'
      osc.frequency.setValueAtTime(freq, t)
      g.gain.setValueAtTime(0.0001, t)
      g.gain.exponentialRampToValueAtTime(0.16, t + 0.01)
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.105)
      osc.connect(g)
      g.connect(this.masterGain!)
      osc.onended = () => {
        osc.disconnect()
        g.disconnect()
      }
      osc.start(t)
      osc.stop(t + 0.115)
    })
  }
}
