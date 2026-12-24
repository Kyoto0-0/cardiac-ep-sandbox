import { DEFAULT_PARAMS } from '../sim/constants'
import type {
  BrushTool,
  DefibState,
  EcgMetrics,
  GridSize,
  OverlayMode,
  SimParams,
} from '../sim/types'

export interface HudCallbacks {
  onTogglePause: () => void
  onSingleStep: () => void
  onResetAll: () => void
  onSelectBrush: (tool: BrushTool) => void
  onBrushRadiusChange: (r: number) => void
  onOverlayChange: (mode: OverlayMode) => void
  onToggleContours: (on: boolean) => void
  onToggleRotorTips: (on: boolean) => void
  onToggleLeadI: (on: boolean) => void
  onToggleGridSize: (size: GridSize) => void
  onToggleSa: (on: boolean) => void
  onSaBpmChange: (bpm: number) => void
  onToggleLead: (on: boolean) => void
  onLeadBpmChange: (bpm: number) => void
  onTriggerS1S2: () => void
  onTriggerVF: () => void
  onLoadInfarction: () => void
  onDefibEnergyChange: (energyJ: number) => void
  onDefibCharge: () => void
  onDefibShock: () => void
  onDefibDisarm: () => void
  onParamChange: (patch: Partial<SimParams>) => void
  onToggleAudio: () => boolean
  onPointerAction: (nx: number, ny: number, isDown: boolean, isFirst: boolean) => void
}

export interface HudRefs {
  simCanvas: HTMLCanvasElement
  ecgCanvas: HTMLCanvasElement
  spectrumCanvas: HTMLCanvasElement
}

const RHYTHM_LABELS: Record<EcgMetrics['rhythm'], string> = {
  NSR: 'NORMAL SINUS RHYTHM',
  VT: 'VENTRICULAR TACHYCARDIA',
  VF: 'VENTRICULAR FIBRILLATION',
  ASYSTOLE: 'ASYSTOLE / FLATLINE',
}

export class HudController {
  readonly refs: HudRefs
  private readonly cb: HudCallbacks
  private readonly root: HTMLElement
  private brush: BrushTool = 'stim'
  private brushRadius = 0.055
  private isDragging = false
  private prevFocusedEl: HTMLElement | null = null

  // Cached DOM elements scoped strictly to `root` (zero per-frame document.querySelector)
  private rhythmPill!: HTMLElement
  private fpsEl!: HTMLElement
  private precisionEl!: HTMLElement
  private protocolEl!: HTMLElement
  private bpmEl!: HTMLElement
  private rrEl!: HTMLElement
  private dfEl!: HTMLElement
  private activeEl!: HTMLElement
  private oiEl!: HTMLElement
  private defibStatusEl!: HTMLElement
  private energyReadout!: HTMLElement
  private energySlider!: HTMLInputElement
  private chargeTrackEl!: HTMLElement
  private chargeFill!: HTMLElement
  private chargeBtn!: HTMLButtonElement
  private shockBtn!: HTMLButtonElement
  private disarmBtn!: HTMLButtonElement
  private paddleSternum!: HTMLElement
  private paddleApex!: HTMLElement
  private warningBanner!: HTMLElement
  private pauseBtn!: HTMLButtonElement
  private audioBtn!: HTMLButtonElement
  private helpBtn!: HTMLButtonElement
  private closeHelpBtn!: HTMLButtonElement
  private splitLabels!: HTMLElement
  private reticle!: HTMLElement
  private shortcutsModal!: HTMLElement

  private sliderA!: HTMLInputElement
  private valA!: HTMLElement
  private sliderMu1!: HTMLInputElement
  private valMu1!: HTMLElement
  private sliderD!: HTMLInputElement
  private valD!: HTMLElement
  private sliderSub!: HTMLInputElement
  private valSub!: HTMLElement
  private saToggle!: HTMLInputElement
  private leadToggle!: HTMLInputElement

  // Dirty-check caches for minimal DOM writes
  private lastPrecision = ''
  private lastWarning = ''

  private readonly onKeyDown = (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return

    const modalOpen = this.shortcutsModal.classList.contains('open')
    if (modalOpen) {
      if (e.key === 'Escape') {
        e.preventDefault()
        this.closeShortcutsModal()
      } else if (e.key === 'Tab') {
        e.preventDefault()
        this.closeHelpBtn.focus()
      }
      return
    }

    const target = e.target as HTMLElement | null
    if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement) return

    const key = e.key.toLowerCase()
    const isOnButton = target instanceof HTMLButtonElement || !!target?.closest?.('button')

    if (key === ' ') {
      if (isOnButton) return
      e.preventDefault()
      this.cb.onTogglePause()
    } else if (key === '.') {
      this.cb.onSingleStep()
    } else if (key === '1') {
      this.selectBrush('stim')
    } else if (key === '2') {
      this.selectBrush('scar')
    } else if (key === '3') {
      this.selectBrush('fibrosis')
    } else if (key === '4') {
      this.selectBrush('heal')
    } else if (key === '5') {
      this.selectBrush('pacemaker')
    } else if (key === 'v') {
      this.cb.onTriggerS1S2()
    } else if (key === 'f') {
      this.cb.onTriggerVF()
    } else if (key === 'i') {
      this.cb.onLoadInfarction()
    } else if (key === 'c') {
      this.cb.onDefibCharge()
    } else if (key === 'x') {
      this.cb.onDefibShock()
    } else if (key === 'enter') {
      if (isOnButton) return
      this.cb.onDefibShock()
    } else if (key === 'm') {
      this.setAudioUi(this.cb.onToggleAudio())
    } else if (key === 'r') {
      this.cb.onResetAll()
    } else if (key === '?') {
      this.openShortcutsModal()
    }
  }

  constructor(root: HTMLElement, cb: HudCallbacks) {
    this.root = root
    this.cb = cb
    root.innerHTML = this.renderMarkup()

    this.refs = {
      simCanvas: root.querySelector('#sim-canvas') as HTMLCanvasElement,
      ecgCanvas: root.querySelector('#ecg-canvas') as HTMLCanvasElement,
      spectrumCanvas: root.querySelector('#spectrum-canvas') as HTMLCanvasElement,
    }

    this.cacheElements(root)
    this.syncParamsUi(DEFAULT_PARAMS)
    this.bindEvents(root)
  }

  private renderMarkup(): string {
    return `
      <div class="console-shell">
        <header class="topbar">
          <div class="brand">
            <div class="brand-mark" aria-hidden="true">EP</div>
            <h1 class="brand-title">CARDIA-GPU</h1>
            <div class="brand-sub">ALIEV–PANFILOV 2D · WEBGL2 PDE · PSEUDO-ECG</div>
          </div>
          <div class="topbar-right">
            <div class="status-chip"><span class="status-dot" aria-hidden="true"></span><span id="precision-readout">RGBA32F</span></div>
            <div class="status-chip">FPS <strong id="fps-readout">60</strong></div>
            <div class="rhythm-pill" id="rhythm-pill" data-rhythm="NSR" role="status" aria-live="polite">NORMAL SINUS RHYTHM</div>
            <button type="button" class="btn sm" id="btn-audio" aria-pressed="false" title="Toggle procedural Web Audio (M)">AUDIO OFF</button>
            <button type="button" class="btn sm" id="btn-help" aria-label="Keyboard shortcuts" aria-haspopup="dialog" aria-expanded="false">?</button>
          </div>
        </header>

        <main class="workspace">
          <!-- LEFT: GPU PDE MYOCARDIUM -->
          <section class="panel" aria-label="Myocardium Simulation">
            <div class="panel-header">
              <h2 class="panel-title">Myocardium Voltage Field u(x,y,t)</h2>
              <span class="panel-meta" id="protocol-meta">SA NODE PACING</span>
            </div>

            <div class="tissue-stage">
              <div class="canvas-frame" id="canvas-frame">
                <canvas id="sim-canvas" width="512" height="512" aria-label="Interactive 2D cardiac myocardium voltage field"></canvas>
                <span class="electrode-tag ra" aria-hidden="true">RA</span>
                <span class="electrode-tag la" aria-hidden="true">LA</span>
                <span class="electrode-tag ll" aria-hidden="true">LL</span>
                <span class="paddle-tag sternum" id="paddle-sternum" aria-hidden="true">STERNUM</span>
                <span class="paddle-tag apex" id="paddle-apex" aria-hidden="true">APEX</span>
                <div class="split-labels" id="split-labels" aria-hidden="true">
                  <span>VOLTAGE (u)</span>
                  <span>REFRACTORY (v)</span>
                </div>
                <div class="brush-reticle" id="brush-reticle" aria-hidden="true"></div>
              </div>
            </div>

            <div class="colorbar-row" aria-hidden="true">
              <span>HYPERPOL −0.35</span>
              <div class="colorbar-grad"></div>
              <span>DEPOL +1.35</span>
            </div>

            <div class="tissue-toolbar">
              <div class="btn-group" id="overlay-group" role="group" aria-label="Overlay mode">
                <button type="button" class="btn sm active" aria-pressed="true" data-overlay="voltage">Voltage u</button>
                <button type="button" class="btn sm" aria-pressed="false" data-overlay="refractory">Refractory v</button>
                <button type="button" class="btn sm" aria-pressed="false" data-overlay="gradient">∇u Vectors</button>
                <button type="button" class="btn sm" aria-pressed="false" data-overlay="split">Split u | v</button>
              </div>
              <div class="btn-group">
                <button type="button" class="btn sm active" aria-pressed="true" id="btn-contours">Isolines</button>
                <button type="button" class="btn sm active" aria-pressed="true" id="btn-rotors">Rotor Tips</button>
                <button type="button" class="btn sm active" aria-pressed="true" data-grid="256">256²</button>
                <button type="button" class="btn sm" aria-pressed="false" data-grid="512">512²</button>
              </div>
            </div>
          </section>

          <!-- CENTER: LIVE PSEUDO-ECG MONITOR + DEFIBRILLATOR -->
          <div class="monitor-col">
            <section class="panel" style="flex:1" aria-label="Pseudo-ECG Monitor">
              <div class="panel-header">
                <h2 class="panel-title">Live Pseudo-ECG Monitor · Einthoven Integral</h2>
                <button type="button" class="btn sm active" aria-pressed="true" id="btn-lead1">Lead I Overlay</button>
              </div>

              <div class="metrics-grid">
                <div class="metric-card">
                  <div class="metric-label">Heart Rate</div>
                  <div class="metric-value"><span id="metric-bpm">--</span><span class="metric-unit">BPM</span></div>
                </div>
                <div class="metric-card">
                  <div class="metric-label">RR Variability</div>
                  <div class="metric-value cyan"><span id="metric-rr">--</span><span class="metric-unit">ms</span></div>
                </div>
                <div class="metric-card">
                  <div class="metric-label">Dominant Freq</div>
                  <div class="metric-value amber"><span id="metric-df">--</span><span class="metric-unit">Hz</span></div>
                </div>
                <div class="metric-card">
                  <div class="metric-label">Active Tissue</div>
                  <div class="metric-value slate"><span id="metric-active">0</span><span class="metric-unit">%</span></div>
                </div>
              </div>

              <div class="ecg-wrap">
                <canvas id="ecg-canvas" aria-label="Live sweeping Lead II and Lead I pseudo-ECG waveform"></canvas>
              </div>

              <div class="spectrum-wrap">
                <div class="spectrum-head">
                  <span>ROLLING FFT POWER SPECTRUM (0–10 Hz)</span>
                  <span id="oi-readout">OI: --</span>
                </div>
                <canvas id="spectrum-canvas" aria-label="Rolling FFT power spectrum"></canvas>
              </div>
            </section>

            <!-- BIPHASIC DEFIBRILLATOR UNIT -->
            <section class="panel defib-panel" aria-label="Biphasic Defibrillator">
              <div class="panel-header">
                <h2 class="panel-title" style="color:var(--amber-bright)">Biphasic Defibrillator · Apex–Sternum</h2>
                <span class="panel-meta" id="defib-status" role="status" aria-live="polite">DISARMED</span>
              </div>
              <div class="defib-body">
                <div class="defib-top">
                  <div class="energy-readout"><span id="energy-val">200</span><span>J</span></div>
                  <div style="flex:1">
                    <div class="slider-head">
                      <label for="slider-energy">Energy Selector (50–360 J)</label>
                      <code>Biphasic</code>
                    </div>
                    <input id="slider-energy" name="defibEnergy" class="amber" type="range" min="50" max="360" step="10" value="200" />
                  </div>
                </div>
                <div class="charge-bar-track" id="charge-bar-track" role="progressbar" aria-label="Defibrillator charge" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
                  <div class="charge-bar-fill" id="charge-bar-fill"></div>
                </div>
                <div class="defib-actions">
                  <button type="button" class="btn charge" id="btn-charge">CHARGE <span class="kbd" aria-hidden="true">C</span></button>
                  <button type="button" class="btn shock" id="btn-shock" disabled>SHOCK <span class="kbd" aria-hidden="true">X</span></button>
                  <button type="button" class="btn" id="btn-disarm" disabled>Disarm</button>
                </div>
              </div>
            </section>
          </div>

          <!-- RIGHT: CLINICAL CONTROLS HUD -->
          <aside class="panel" aria-label="Electrophysiology Controls">
            <div class="panel-header">
              <h2 class="panel-title">EP Protocol &amp; Controls</h2>
              <div class="btn-group">
                <button type="button" class="btn sm" id="btn-pause" aria-pressed="false" title="Space">Pause</button>
                <button type="button" class="btn sm" id="btn-step" title="Single step (.)">Step</button>
                <button type="button" class="btn sm" id="btn-reset" title="Reset (R)">Reset</button>
              </div>
            </div>

            <div class="controls-scroll">
              <div class="control-section">
                <h2 class="section-label">Electrophysiology Protocols</h2>
                <div class="protocol-grid">
                  <button type="button" class="btn proto vt" id="btn-s1s2">
                    <span>Trigger S1–S2 Spiral (VT)</span><span class="kbd" aria-hidden="true">V</span>
                  </button>
                  <button type="button" class="btn proto vf" id="btn-vf">
                    <span>Induce Fibrillation (VF)</span><span class="kbd" aria-hidden="true">F</span>
                  </button>
                  <button type="button" class="btn proto" id="btn-mi">
                    <span>Myocardial Infarction Preset</span><span class="kbd" aria-hidden="true">I</span>
                  </button>
                </div>
              </div>

              <div class="control-section">
                <h2 class="section-label">Interactive Tissue Brushes</h2>
                <div class="brush-grid" id="brush-group" role="group" aria-label="Tissue brush tool">
                  <button type="button" class="btn sm active" aria-pressed="true" data-brush="stim">Stim Probe <span class="kbd" aria-hidden="true">1</span></button>
                  <button type="button" class="btn sm" aria-pressed="false" data-brush="scar">Infarct Scar <span class="kbd" aria-hidden="true">2</span></button>
                  <button type="button" class="btn sm" aria-pressed="false" data-brush="fibrosis">Fibrosis Spray <span class="kbd" aria-hidden="true">3</span></button>
                  <button type="button" class="btn sm" aria-pressed="false" data-brush="heal">Heal Eraser <span class="kbd" aria-hidden="true">4</span></button>
                  <button type="button" class="btn sm" aria-pressed="false" data-brush="pacemaker" style="grid-column: span 2">Place Pacemaker Lead <span class="kbd" aria-hidden="true">5</span></button>
                </div>
                <div class="slider-row">
                  <div class="slider-head"><label for="slider-radius">Brush Radius</label><code id="val-radius">0.055</code></div>
                  <input id="slider-radius" name="brushRadius" type="range" min="0.02" max="0.14" step="0.005" value="0.055" />
                </div>
              </div>

              <div class="control-section">
                <h2 class="section-label">Pacing Units</h2>
                <label class="toggle-line" for="toggle-sa">
                  <span>SA Node Pacemaker</span>
                  <input type="checkbox" id="toggle-sa" name="saEnabled" checked />
                </label>
                <div class="slider-row">
                  <div class="slider-head"><label for="slider-sa-bpm">SA Rate</label><code id="val-sa-bpm">72 BPM</code></div>
                  <input id="slider-sa-bpm" name="saBpm" type="range" min="40" max="180" step="2" value="72" />
                </div>

                <label class="toggle-line" for="toggle-lead" style="margin-top:4px">
                  <span>Virtual Pacemaker Lead</span>
                  <input type="checkbox" id="toggle-lead" name="leadEnabled" />
                </label>
                <div class="slider-row">
                  <div class="slider-head"><label for="slider-lead-bpm">Lead Capture Rate</label><code id="val-lead-bpm">140 BPM</code></div>
                  <input id="slider-lead-bpm" name="leadBpm" type="range" min="60" max="220" step="5" value="140" />
                </div>
              </div>

              <div class="control-section">
                <h2 class="section-label">Aliev–Panfilov Parameters</h2>
                <div class="slider-row">
                  <div class="slider-head"><label for="slider-a">Excitability (a)</label><code id="val-a">0.150</code></div>
                  <input id="slider-a" name="paramA" type="range" min="0.06" max="0.24" step="0.005" value="0.15" />
                </div>
                <div class="slider-row">
                  <div class="slider-head"><label for="slider-d">Conductivity (D)</label><code id="val-d">1.00</code></div>
                  <input id="slider-d" name="paramD" type="range" min="0.4" max="2.2" step="0.05" value="1.0" />
                </div>
                <div class="slider-row">
                  <div class="slider-head"><label for="slider-mu1">Restitution (μ₁)</label><code id="val-mu1">0.200</code></div>
                  <input id="slider-mu1" name="paramMu1" type="range" min="0.05" max="0.35" step="0.01" value="0.2" />
                </div>
                <div class="slider-row">
                  <div class="slider-head"><label for="slider-sub">Target Substeps / Frame</label><code id="val-sub">12</code></div>
                  <input id="slider-sub" name="substeps" type="range" min="4" max="24" step="1" value="12" />
                </div>
              </div>
            </div>
          </aside>
        </main>
      </div>

      <div class="warning-banner" id="warning-banner" role="alert" aria-live="assertive"></div>

      <div class="shortcuts-modal" id="shortcuts-modal" role="dialog" aria-modal="true" aria-labelledby="shortcuts-title">
        <div class="shortcuts-card">
          <h2 id="shortcuts-title">KEYBOARD SHORTCUTS</h2>
          <div class="shortcut-row"><span>Pause / Resume</span><span class="kbd" aria-hidden="true">Space</span></div>
          <div class="shortcut-row"><span>Single-Step PDE</span><span class="kbd" aria-hidden="true">.</span></div>
          <div class="shortcut-row"><span>Brushes (Stim/Scar/Fib/Heal/Lead)</span><span class="kbd" aria-hidden="true">1–5</span></div>
          <div class="shortcut-row"><span>Trigger S1–S2 Spiral (VT)</span><span class="kbd" aria-hidden="true">V</span></div>
          <div class="shortcut-row"><span>Induce Fibrillation (VF)</span><span class="kbd" aria-hidden="true">F</span></div>
          <div class="shortcut-row"><span>Myocardial Infarction Preset</span><span class="kbd" aria-hidden="true">I</span></div>
          <div class="shortcut-row"><span>Charge Defibrillator</span><span class="kbd" aria-hidden="true">C</span></div>
          <div class="shortcut-row"><span>Deliver Shock (when Ready)</span><span class="kbd" aria-hidden="true">X / Enter</span></div>
          <div class="shortcut-row"><span>Mute / Enable Web Audio</span><span class="kbd" aria-hidden="true">M</span></div>
          <div class="shortcut-row"><span>Reset Simulation</span><span class="kbd" aria-hidden="true">R</span></div>
          <button type="button" class="btn sm" id="btn-close-help" style="width:100%;margin-top:12px">Close</button>
        </div>
      </div>
    `
  }

  private cacheElements(root: HTMLElement): void {
    this.rhythmPill = root.querySelector('#rhythm-pill')!
    this.fpsEl = root.querySelector('#fps-readout')!
    this.precisionEl = root.querySelector('#precision-readout')!
    this.protocolEl = root.querySelector('#protocol-meta')!
    this.bpmEl = root.querySelector('#metric-bpm')!
    this.rrEl = root.querySelector('#metric-rr')!
    this.dfEl = root.querySelector('#metric-df')!
    this.activeEl = root.querySelector('#metric-active')!
    this.oiEl = root.querySelector('#oi-readout')!
    this.defibStatusEl = root.querySelector('#defib-status')!
    this.energyReadout = root.querySelector('#energy-val')!
    this.energySlider = root.querySelector('#slider-energy') as HTMLInputElement
    this.chargeTrackEl = root.querySelector('#charge-bar-track')!
    this.chargeFill = root.querySelector('#charge-bar-fill')!
    this.chargeBtn = root.querySelector('#btn-charge') as HTMLButtonElement
    this.shockBtn = root.querySelector('#btn-shock') as HTMLButtonElement
    this.disarmBtn = root.querySelector('#btn-disarm') as HTMLButtonElement
    this.paddleSternum = root.querySelector('#paddle-sternum')!
    this.paddleApex = root.querySelector('#paddle-apex')!
    this.warningBanner = root.querySelector('#warning-banner')!
    this.pauseBtn = root.querySelector('#btn-pause') as HTMLButtonElement
    this.audioBtn = root.querySelector('#btn-audio') as HTMLButtonElement
    this.helpBtn = root.querySelector('#btn-help') as HTMLButtonElement
    this.closeHelpBtn = root.querySelector('#btn-close-help') as HTMLButtonElement
    this.splitLabels = root.querySelector('#split-labels')!
    this.reticle = root.querySelector('#brush-reticle')!
    this.shortcutsModal = root.querySelector('#shortcuts-modal')!
    this.sliderA = root.querySelector('#slider-a') as HTMLInputElement
    this.valA = root.querySelector('#val-a')!
    this.sliderMu1 = root.querySelector('#slider-mu1') as HTMLInputElement
    this.valMu1 = root.querySelector('#val-mu1')!
    this.sliderD = root.querySelector('#slider-d') as HTMLInputElement
    this.valD = root.querySelector('#val-d')!
    this.sliderSub = root.querySelector('#slider-sub') as HTMLInputElement
    this.valSub = root.querySelector('#val-sub')!
    this.saToggle = root.querySelector('#toggle-sa') as HTMLInputElement
    this.leadToggle = root.querySelector('#toggle-lead') as HTMLInputElement
  }

  private bindEvents(root: HTMLElement): void {
    this.pauseBtn.addEventListener('click', () => this.cb.onTogglePause())
    root.querySelector('#btn-step')?.addEventListener('click', () => this.cb.onSingleStep())
    root.querySelector('#btn-reset')?.addEventListener('click', () => this.cb.onResetAll())

    this.audioBtn.addEventListener('click', () => {
      this.setAudioUi(this.cb.onToggleAudio())
    })

    this.helpBtn.addEventListener('click', () => {
      if (this.shortcutsModal.classList.contains('open')) this.closeShortcutsModal()
      else this.openShortcutsModal()
    })
    this.closeHelpBtn.addEventListener('click', () => this.closeShortcutsModal())
    this.shortcutsModal.addEventListener('click', (e) => {
      if (e.target === this.shortcutsModal) this.closeShortcutsModal()
    })

    root.querySelectorAll('[data-overlay]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = (btn as HTMLElement).dataset.overlay as OverlayMode
        root.querySelectorAll('[data-overlay]').forEach((b) => {
          b.classList.remove('active')
          b.setAttribute('aria-pressed', 'false')
        })
        btn.classList.add('active')
        btn.setAttribute('aria-pressed', 'true')
        this.splitLabels.classList.toggle('visible', mode === 'split')
        this.cb.onOverlayChange(mode)
      })
    })

    const contoursBtn = root.querySelector('#btn-contours') as HTMLButtonElement
    contoursBtn.addEventListener('click', () => {
      const on = contoursBtn.classList.toggle('active')
      contoursBtn.setAttribute('aria-pressed', String(on))
      this.cb.onToggleContours(on)
    })
    const rotorsBtn = root.querySelector('#btn-rotors') as HTMLButtonElement
    rotorsBtn.addEventListener('click', () => {
      const on = rotorsBtn.classList.toggle('active')
      rotorsBtn.setAttribute('aria-pressed', String(on))
      this.cb.onToggleRotorTips(on)
    })
    const lead1Btn = root.querySelector('#btn-lead1') as HTMLButtonElement
    lead1Btn.addEventListener('click', () => {
      const on = lead1Btn.classList.toggle('active')
      lead1Btn.setAttribute('aria-pressed', String(on))
      this.cb.onToggleLeadI(on)
    })

    root.querySelectorAll('[data-grid]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const size = Number((btn as HTMLElement).dataset.grid) as GridSize
        root.querySelectorAll('[data-grid]').forEach((b) => {
          b.classList.remove('active')
          b.setAttribute('aria-pressed', 'false')
        })
        btn.classList.add('active')
        btn.setAttribute('aria-pressed', 'true')
        this.cb.onToggleGridSize(size)
      })
    })

    root.querySelector('#btn-s1s2')?.addEventListener('click', () => this.cb.onTriggerS1S2())
    root.querySelector('#btn-vf')?.addEventListener('click', () => this.cb.onTriggerVF())
    root.querySelector('#btn-mi')?.addEventListener('click', () => this.cb.onLoadInfarction())

    root.querySelectorAll('[data-brush]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.selectBrush((btn as HTMLElement).dataset.brush as BrushTool)
      })
    })

    const radiusSlider = root.querySelector('#slider-radius') as HTMLInputElement
    const radiusVal = root.querySelector('#val-radius')!
    radiusSlider.addEventListener('input', () => {
      this.brushRadius = parseFloat(radiusSlider.value)
      radiusVal.textContent = this.brushRadius.toFixed(3)
      this.cb.onBrushRadiusChange(this.brushRadius)
    })

    this.saToggle.addEventListener('change', () => this.cb.onToggleSa(this.saToggle.checked))
    const saBpm = root.querySelector('#slider-sa-bpm') as HTMLInputElement
    const saBpmVal = root.querySelector('#val-sa-bpm')!
    saBpm.addEventListener('input', () => {
      const v = Number(saBpm.value)
      saBpmVal.textContent = `${v} BPM`
      this.cb.onSaBpmChange(v)
    })

    this.leadToggle.addEventListener('change', () => this.cb.onToggleLead(this.leadToggle.checked))
    const leadBpm = root.querySelector('#slider-lead-bpm') as HTMLInputElement
    const leadBpmVal = root.querySelector('#val-lead-bpm')!
    leadBpm.addEventListener('input', () => {
      const v = Number(leadBpm.value)
      leadBpmVal.textContent = `${v} BPM`
      this.cb.onLeadBpmChange(v)
    })

    this.sliderA.addEventListener('input', () => {
      const v = parseFloat(this.sliderA.value)
      this.valA.textContent = v.toFixed(3)
      this.cb.onParamChange({ a: v })
    })
    this.sliderD.addEventListener('input', () => {
      const v = parseFloat(this.sliderD.value)
      this.valD.textContent = v.toFixed(2)
      this.cb.onParamChange({ dHealthy: v })
    })
    this.sliderMu1.addEventListener('input', () => {
      const v = parseFloat(this.sliderMu1.value)
      this.valMu1.textContent = v.toFixed(3)
      this.cb.onParamChange({ mu1: v })
    })
    this.sliderSub.addEventListener('input', () => {
      const v = Number(this.sliderSub.value)
      this.valSub.textContent = String(v)
      this.cb.onParamChange({ substepsPerFrame: v })
    })

    this.energySlider.addEventListener('input', () => {
      const j = Number(this.energySlider.value)
      this.energyReadout.textContent = String(j)
      this.cb.onDefibEnergyChange(j)
    })
    this.chargeBtn.addEventListener('click', () => this.cb.onDefibCharge())
    this.shockBtn.addEventListener('click', () => this.cb.onDefibShock())
    this.disarmBtn.addEventListener('click', () => this.cb.onDefibDisarm())

    const canvas = this.refs.simCanvas
    const toNorm = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect()
      const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
      const ny = Math.max(0, Math.min(1, 1 - (e.clientY - rect.top) / rect.height))
      this.updateReticle(e.clientX - rect.left, e.clientY - rect.top, rect.width)
      return { nx, ny }
    }

    canvas.addEventListener('pointerdown', (e) => {
      e.preventDefault()
      canvas.setPointerCapture(e.pointerId)
      this.isDragging = true
      const { nx, ny } = toNorm(e)
      this.cb.onPointerAction(nx, ny, true, true)
    })
    canvas.addEventListener('pointermove', (e) => {
      const { nx, ny } = toNorm(e)
      if (this.isDragging) {
        this.cb.onPointerAction(nx, ny, true, false)
      }
    })
    const stopDrag = () => {
      if (!this.isDragging) return
      this.isDragging = false
      this.cb.onPointerAction(0, 0, false, false)
    }
    canvas.addEventListener('pointerup', stopDrag)
    canvas.addEventListener('pointercancel', stopDrag)
    canvas.addEventListener('pointerleave', () => {
      this.reticle.style.display = 'none'
      stopDrag()
    })

    window.addEventListener('keydown', this.onKeyDown)
  }

  private openShortcutsModal(): void {
    this.prevFocusedEl = document.activeElement instanceof HTMLElement ? document.activeElement : null
    this.shortcutsModal.classList.add('open')
    this.helpBtn.setAttribute('aria-expanded', 'true')
    this.closeHelpBtn.focus()
  }

  private closeShortcutsModal(): void {
    this.shortcutsModal.classList.remove('open')
    this.helpBtn.setAttribute('aria-expanded', 'false')
    this.prevFocusedEl?.focus()
    this.prevFocusedEl = null
  }

  private selectBrush(tool: BrushTool): void {
    this.brush = tool
    this.root.querySelectorAll('[data-brush]').forEach((b) => {
      const active = (b as HTMLElement).dataset.brush === tool
      b.classList.toggle('active', active)
      b.setAttribute('aria-pressed', String(active))
    })
    this.cb.onSelectBrush(tool)
  }

  private updateReticle(x: number, y: number, width: number): void {
    const px = Math.max(10, this.brushRadius * 2 * width)
    this.reticle.style.display = 'block'
    this.reticle.style.left = `${x}px`
    this.reticle.style.top = `${y}px`
    this.reticle.style.width = `${px}px`
    this.reticle.style.height = `${px}px`
    const color =
      this.brush === 'scar'
        ? '#f59e0b'
        : this.brush === 'fibrosis'
          ? '#fb7185'
          : this.brush === 'heal'
            ? '#34f58c'
            : this.brush === 'pacemaker'
              ? '#38bdf8'
              : '#fff'
    this.reticle.style.borderColor = color
  }

  setPrecisionLabel(label: string): void {
    if (label === this.lastPrecision) return
    this.lastPrecision = label
    this.precisionEl.textContent = label
  }

  setAudioUi(on: boolean): void {
    this.audioBtn.textContent = on ? 'AUDIO ON' : 'AUDIO OFF'
    this.audioBtn.classList.toggle('audio-on', on)
    this.audioBtn.setAttribute('aria-pressed', String(on))
  }

  setPausedUi(paused: boolean): void {
    this.pauseBtn.textContent = paused ? 'Resume' : 'Pause'
    this.pauseBtn.classList.toggle('active', paused)
    this.pauseBtn.setAttribute('aria-pressed', String(paused))
  }

  setLeadChecked(on: boolean): void {
    this.leadToggle.checked = on
  }

  setSaChecked(on: boolean): void {
    this.saToggle.checked = on
  }

  syncParamsUi(params: SimParams): void {
    this.sliderA.value = String(params.a)
    this.valA.textContent = params.a.toFixed(3)
    this.sliderMu1.value = String(params.mu1)
    this.valMu1.textContent = params.mu1.toFixed(3)
    this.sliderD.value = String(params.dHealthy)
    this.valD.textContent = params.dHealthy.toFixed(2)
    this.sliderSub.value = String(params.substepsPerFrame)
    this.valSub.textContent = String(params.substepsPerFrame)
  }

  setBannerMessage(message: string): void {
    if (message === this.lastWarning) return
    this.lastWarning = message
    if (message) {
      this.warningBanner.textContent = message
      this.warningBanner.classList.add('visible')
    } else {
      this.warningBanner.textContent = ''
      this.warningBanner.classList.remove('visible')
    }
  }

  updateDefibUi(state: DefibState, progress: number, selectedJ: number, lockedJ: number): void {
    if (this.defibStatusEl.textContent !== state) this.defibStatusEl.textContent = state
    const pct = Math.round(progress * 100)
    this.chargeFill.style.width = `${pct}%`
    this.chargeTrackEl.setAttribute('aria-valuenow', String(pct))
    const isArmed = state === 'CHARGING' || state === 'READY' || state === 'DELIVERING'
    this.energySlider.disabled = isArmed
    this.energyReadout.textContent = String(isArmed ? lockedJ : selectedJ)
    this.chargeBtn.disabled = state !== 'DISARMED'
    this.shockBtn.disabled = state !== 'READY'
    this.shockBtn.classList.toggle('ready', state === 'READY')
    this.disarmBtn.disabled = state === 'DISARMED' || state === 'DELIVERING'
    this.paddleSternum.classList.toggle('armed', isArmed)
    this.paddleApex.classList.toggle('armed', isArmed)
  }

  updateTelemetry(metrics: EcgMetrics, fps: number, protocolLabel: string, warningText: string): void {
    if (this.rhythmPill.dataset.rhythm !== metrics.rhythm) {
      this.rhythmPill.dataset.rhythm = metrics.rhythm
      this.rhythmPill.textContent = RHYTHM_LABELS[metrics.rhythm]
    }
    this.fpsEl.textContent = String(Math.round(fps))
    if (this.protocolEl.textContent !== protocolLabel) this.protocolEl.textContent = protocolLabel

    this.bpmEl.textContent = metrics.bpm > 0 ? String(Math.round(metrics.bpm)) : '--'
    this.rrEl.textContent = metrics.rrVariabilityMs > 0 ? String(Math.round(metrics.rrVariabilityMs)) : '--'
    this.dfEl.textContent = metrics.dominantFreqHz > 0 ? metrics.dominantFreqHz.toFixed(1) : '--'
    this.activeEl.textContent = String(Math.round(metrics.activeFrac * 100))

    this.oiEl.textContent =
      metrics.dominantFreqHz > 0 ? `OI: ${(metrics.organizationIndex * 100).toFixed(0)}%` : 'OI: --'

    this.setBannerMessage(warningText)
  }

  dispose(): void {
    window.removeEventListener('keydown', this.onKeyDown)
  }
}

export function renderFatalError(root: HTMLElement, message: string): void {
  root.innerHTML = `
    <div class="error-overlay" role="alert">
      <div class="error-card">
        <h1>WebGL2 Engine Unavailable</h1>
        <p>${message}</p>
        <p style="font-family:var(--font-mono);font-size:11px;color:var(--text-muted)">
          CARDIA-GPU requires WebGL2 with renderable floating-point framebuffers
          (EXT_color_buffer_float or EXT_color_buffer_half_float).
        </p>
      </div>
    </div>
  `
}
