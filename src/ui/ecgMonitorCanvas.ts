import type { SpectrumSnapshot } from '../ecg/types'

interface SweepSample {
  leadII: number
  leadI: number
  isPeak: boolean
}

/**
 * HiDPI clinical phosphor-green ECG monitor (Lead II primary + optional Lead I)
 * with offscreen-cached medical gridlines, trailing erase/fade sweep bar,
 * batched R-peak markers, and live FFT dominant-frequency spectrum view.
 *
 * `yGain` only updates inside `pushSample()`, guaranteeing 100% motionless freeze on Pause.
 */
export class EcgMonitorCanvas {
  private readonly ecgCanvas: HTMLCanvasElement
  private readonly ecgCtx: CanvasRenderingContext2D
  private readonly specCanvas: HTMLCanvasElement
  private readonly specCtx: CanvasRenderingContext2D

  private gridCacheCanvas: HTMLCanvasElement
  private gridCacheCtx: CanvasRenderingContext2D
  private specFillGrad: CanvasGradient | null = null

  private bufferLen = 420
  private samples: SweepSample[]
  private writeIdx = 0
  private showLeadI = true
  private yGain = 1.0
  private dpr = 1

  constructor(ecgCanvas: HTMLCanvasElement, specCanvas: HTMLCanvasElement) {
    this.ecgCanvas = ecgCanvas
    const ecgCtx = ecgCanvas.getContext('2d')
    if (!ecgCtx) throw new Error('Could not initialize 2D context for ECG monitor')
    this.ecgCtx = ecgCtx

    this.specCanvas = specCanvas
    const specCtx = specCanvas.getContext('2d')
    if (!specCtx) throw new Error('Could not initialize 2D context for FFT spectrum')
    this.specCtx = specCtx

    this.gridCacheCanvas = document.createElement('canvas')
    const gridCtx = this.gridCacheCanvas.getContext('2d')
    if (!gridCtx) throw new Error('Could not initialize grid cache canvas')
    this.gridCacheCtx = gridCtx

    this.samples = Array.from({ length: this.bufferLen }, () => ({
      leadII: 0,
      leadI: 0,
      isPeak: false,
    }))
    this.resize()
  }

  setShowLeadI(show: boolean): void {
    this.showLeadI = show
    this.rebuildGridCache()
  }

  reset(): void {
    for (let i = 0; i < this.samples.length; i++) {
      this.samples[i].leadII = 0
      this.samples[i].leadI = 0
      this.samples[i].isPeak = false
    }
    this.writeIdx = 0
    this.yGain = 1.0
  }

  resize(): void {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2)
    let resized = false
    for (const c of [this.ecgCanvas, this.specCanvas]) {
      const rect = c.getBoundingClientRect()
      const w = Math.max(120, Math.floor(rect.width))
      const h = Math.max(60, Math.floor(rect.height))
      const pw = Math.floor(w * this.dpr)
      const ph = Math.floor(h * this.dpr)
      if (c.width !== pw || c.height !== ph) {
        c.width = pw
        c.height = ph
        resized = true
      }
    }
    if (resized || this.gridCacheCanvas.width !== this.ecgCanvas.width) {
      this.rebuildGridCache()
      const plotH = Math.max(10, this.specCanvas.height - 18 * this.dpr)
      const grad = this.specCtx.createLinearGradient(0, 0, 0, plotH)
      grad.addColorStop(0, 'rgba(52, 245, 140, 0.38)')
      grad.addColorStop(1, 'rgba(6, 182, 212, 0.04)')
      this.specFillGrad = grad
    }
  }

  private rebuildGridCache(): void {
    const w = Math.max(1, this.ecgCanvas.width)
    const h = Math.max(1, this.ecgCanvas.height)
    const dpr = this.dpr
    this.gridCacheCanvas.width = w
    this.gridCacheCanvas.height = h
    const ctx = this.gridCacheCtx

    ctx.fillStyle = '#050b0c'
    ctx.fillRect(0, 0, w, h)

    const minorStep = 10 * dpr
    const majorStep = 50 * dpr
    ctx.lineWidth = 1

    ctx.strokeStyle = 'rgba(32, 92, 82, 0.20)'
    ctx.beginPath()
    for (let x = 0; x < w; x += minorStep) {
      ctx.moveTo(x + 0.5, 0)
      ctx.lineTo(x + 0.5, h)
    }
    for (let y = 0; y < h; y += minorStep) {
      ctx.moveTo(0, y + 0.5)
      ctx.lineTo(w, y + 0.5)
    }
    ctx.stroke()

    ctx.strokeStyle = 'rgba(42, 136, 114, 0.30)'
    ctx.beginPath()
    for (let x = 0; x < w; x += majorStep) {
      ctx.moveTo(x + 0.5, 0)
      ctx.lineTo(x + 0.5, h)
    }
    for (let y = 0; y < h; y += majorStep) {
      ctx.moveTo(0, y + 0.5)
      ctx.lineTo(w, y + 0.5)
    }
    ctx.stroke()

    const leadIIBase = this.showLeadI ? h * 0.37 : h * 0.52
    ctx.strokeStyle = 'rgba(52, 245, 140, 0.14)'
    ctx.beginPath()
    ctx.moveTo(0, leadIIBase)
    ctx.lineTo(w, leadIIBase)
    ctx.stroke()

    if (this.showLeadI) {
      const leadIBase = h * 0.76
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.14)'
      ctx.beginPath()
      ctx.moveTo(0, leadIBase)
      ctx.lineTo(w, leadIBase)
      ctx.stroke()
    }
  }

  pushSample(leadII: number, leadI: number, isPeak: boolean): void {
    const slot = this.samples[this.writeIdx]
    slot.leadII = leadII
    slot.leadI = leadI
    slot.isPeak = isPeak
    this.writeIdx = (this.writeIdx + 1) % this.bufferLen

    // Smooth auto-gain ONLY when a new sample arrives (freezes cleanly on Pause)
    let absMax = 0.35
    for (let i = 0; i < this.bufferLen; i++) {
      const a = Math.abs(this.samples[i].leadII)
      const b = this.showLeadI ? Math.abs(this.samples[i].leadI) : 0
      if (a > absMax) absMax = a
      if (b > absMax) absMax = b
    }
    const targetGain = Math.min(2.2, Math.max(0.45, 0.85 / absMax))
    this.yGain += (targetGain - this.yGain) * 0.08
  }

  render(spectrum: SpectrumSnapshot | null): void {
    this.drawEcg()
    this.drawSpectrum(spectrum)
  }

  private drawEcg(): void {
    const ctx = this.ecgCtx
    const w = this.ecgCanvas.width
    const h = this.ecgCanvas.height
    const dpr = this.dpr

    ctx.drawImage(this.gridCacheCanvas, 0, 0)

    const leadIIBase = this.showLeadI ? h * 0.37 : h * 0.52
    const leadIBase = h * 0.76
    const leadScale = (this.showLeadI ? h * 0.25 : h * 0.36) * this.yGain
    const fadeGap = 16
    const dx = w / (this.bufferLen - 1)

    const traceLine = (
      getter: (s: SweepSample) => number,
      baseY: number,
      color: string,
      glowColor: string,
      lineWidth: number,
    ) => {
      ctx.save()
      ctx.strokeStyle = color
      ctx.lineWidth = lineWidth * dpr
      ctx.lineJoin = 'round'
      ctx.lineCap = 'round'
      ctx.shadowColor = glowColor
      ctx.shadowBlur = 5 * dpr

      ctx.beginPath()
      let started = false
      for (let i = 0; i < this.bufferLen; i++) {
        const distAhead = (i - this.writeIdx + this.bufferLen) % this.bufferLen
        if (distAhead < fadeGap) {
          started = false
          continue
        }
        const x = i * dx
        const y = Math.max(4 * dpr, Math.min(h - 4 * dpr, baseY - getter(this.samples[i]) * leadScale))
        if (!started) {
          ctx.moveTo(x, y)
          started = true
        } else {
          ctx.lineTo(x, y)
        }
      }
      ctx.stroke()
      ctx.restore()
    }

    if (this.showLeadI) {
      traceLine((s) => s.leadI, leadIBase, '#38bdf8', 'rgba(56, 189, 248, 0.55)', 1.45)
    }
    traceLine((s) => s.leadII, leadIIBase, '#34f58c', 'rgba(52, 245, 140, 0.75)', 2.0)

    // Batched R-peak detection ticks above Lead II trace
    ctx.fillStyle = '#fbbf24'
    ctx.beginPath()
    const topY = 9 * dpr
    for (let i = 0; i < this.bufferLen; i++) {
      const distAhead = (i - this.writeIdx + this.bufferLen) % this.bufferLen
      if (distAhead < fadeGap || !this.samples[i].isPeak) continue
      const x = i * dx
      ctx.moveTo(x, topY)
      ctx.lineTo(x - 3.5 * dpr, topY - 6 * dpr)
      ctx.lineTo(x + 3.5 * dpr, topY - 6 * dpr)
      ctx.closePath()
    }
    ctx.fill()

    // Sweeping erase cursor bar
    const cursorX = this.writeIdx * dx
    const barW = fadeGap * dx
    const grad = ctx.createLinearGradient(cursorX - 6 * dpr, 0, cursorX + barW, 0)
    grad.addColorStop(0, 'rgba(5, 11, 12, 0.0)')
    grad.addColorStop(0.25, 'rgba(5, 11, 12, 0.92)')
    grad.addColorStop(1, 'rgba(5, 11, 12, 0.0)')
    ctx.fillStyle = grad
    ctx.fillRect(cursorX - 6 * dpr, 0, barW + 6 * dpr, h)

    // Leading phosphor dot
    const lastIdx = (this.writeIdx - 1 + this.bufferLen) % this.bufferLen
    const dotY = Math.max(4 * dpr, Math.min(h - 4 * dpr, leadIIBase - this.samples[lastIdx].leadII * leadScale))
    ctx.fillStyle = '#eafff3'
    ctx.beginPath()
    ctx.arc(lastIdx * dx, dotY, 2.7 * dpr, 0, Math.PI * 2)
    ctx.fill()

    ctx.font = `600 ${Math.round(10.5 * dpr)}px "JetBrains Mono", monospace`
    ctx.fillStyle = '#34f58c'
    ctx.fillText('LEAD II  [LL − RA]', 10 * dpr, 16 * dpr)
    if (this.showLeadI) {
      ctx.fillStyle = '#38bdf8'
      ctx.fillText('LEAD I   [LA − RA]', 10 * dpr, h * 0.56 + 10 * dpr)
    }
  }

  private drawSpectrum(spectrum: SpectrumSnapshot | null): void {
    const ctx = this.specCtx
    const w = this.specCanvas.width
    const h = this.specCanvas.height
    const dpr = this.dpr

    ctx.fillStyle = '#070d11'
    ctx.fillRect(0, 0, w, h)

    ctx.strokeStyle = 'rgba(56, 189, 248, 0.12)'
    ctx.lineWidth = 1
    ctx.beginPath()
    for (let f = 2; f <= 10; f += 2) {
      const x = (f / 10) * w
      ctx.moveTo(x + 0.5, 0)
      ctx.lineTo(x + 0.5, h - 14 * dpr)
    }
    ctx.stroke()

    ctx.font = `500 ${Math.round(8.5 * dpr)}px "JetBrains Mono", monospace`
    ctx.fillStyle = 'rgba(148, 163, 184, 0.78)'
    for (let f = 0; f <= 10; f += 2) {
      const x = (f / 10) * w
      ctx.fillText(`${f}`, Math.min(w - 14 * dpr, Math.max(2 * dpr, x - 3 * dpr)), h - 3 * dpr)
    }

    if (!spectrum || spectrum.magnitudes.length === 0) return

    const plotH = h - 18 * dpr
    let maxMag = 0.02
    for (let i = 0; i < spectrum.freqs.length; i++) {
      const f = spectrum.freqs[i]
      if (f >= 0.4 && f <= 10.0 && spectrum.magnitudes[i] > maxMag) {
        maxMag = spectrum.magnitudes[i]
      }
    }

    ctx.beginPath()
    ctx.moveTo(0, plotH)
    for (let i = 0; i < spectrum.freqs.length; i++) {
      const f = spectrum.freqs[i]
      if (f > 10.0) break
      const x = (f / 10.0) * w
      const y = plotH - (spectrum.magnitudes[i] / maxMag) * (plotH - 6 * dpr)
      ctx.lineTo(x, y)
    }
    ctx.lineTo(w, plotH)
    ctx.closePath()
    ctx.fillStyle = this.specFillGrad ?? 'rgba(52, 245, 140, 0.25)'
    ctx.fill()

    ctx.beginPath()
    for (let i = 0; i < spectrum.freqs.length; i++) {
      const f = spectrum.freqs[i]
      if (f > 10.0) break
      const x = (f / 10.0) * w
      const y = plotH - (spectrum.magnitudes[i] / maxMag) * (plotH - 6 * dpr)
      if (i === 0) ctx.moveTo(x, y)
      else ctx.lineTo(x, y)
    }
    ctx.strokeStyle = '#34f58c'
    ctx.lineWidth = 1.4 * dpr
    ctx.stroke()

    if (spectrum.dominantFreqHz >= 0.5 && spectrum.dominantFreqHz <= 10.0) {
      const dx = (spectrum.dominantFreqHz / 10.0) * w
      ctx.strokeStyle = '#fbbf24'
      ctx.lineWidth = 1.5 * dpr
      ctx.beginPath()
      ctx.moveTo(dx, 2 * dpr)
      ctx.lineTo(dx, plotH)
      ctx.stroke()
    }
  }
}
