import fullscreenVertSrc from './shaders/fullscreen.vert.glsl?raw'
import stepFragSrc from './shaders/step.frag.glsl?raw'
import tissuePaintFragSrc from './shaders/tissuePaint.frag.glsl?raw'
import ecgMapFragSrc from './shaders/ecgMap.frag.glsl?raw'
import reduceFragSrc from './shaders/reduce.frag.glsl?raw'
import renderFragSrc from './shaders/render.frag.glsl?raw'
import {
  ACTIVE_VOLTAGE_THRESHOLD,
  DEFIB_PADDLES,
  EINTHOVEN_ELECTRODES,
  EPS0_APICAL_GRADIENT,
  EPS0_BORDER_ATTEN,
  EPS0_BORDER_MAX_SHIFT,
  PSEUDO_ECG_DISPLAY_SCALE,
  SA_NODE_POS,
  U_MAX,
  U_MIN,
  V_MAX,
  V_MIN,
} from './constants'
import type {
  ActiveStimulus,
  GridSize,
  OverlayMode,
  RectStimulus,
  SimParams,
  TissuePreset,
  Vec2,
} from './types'

export interface FloatFormatInfo {
  precision: 'RGBA32F' | 'RGBA16F'
  internalFormat: number
  type: number
  extName: string
}

export interface GpuReadout {
  leadI: number
  leadII: number
  meanU: number
  activeFrac: number
  unstable: boolean
}

export interface RenderOptions {
  overlayMode: OverlayMode
  showContours: boolean
  showRotorTips: boolean
  saEnabled: boolean
  leadEnabled: boolean
  leadPos: Vec2
  paddleGlow: number
  shockFlash: number
}

interface TextureTarget {
  tex: WebGLTexture
  fbo: WebGLFramebuffer
  width: number
  height: number
}

const PAINT_MODE_CODES = {
  scar: 1,
  fibrosis: 2,
  heal: 3,
  healthy: 10,
  infarction: 11,
  fibrosis_vf: 12,
} as const

/** IEEE-754 half-precision (uint16) to float32 decoder for RGBA16F readPixels fallback. */
function halfToFloat(h: number): number {
  const s = (h & 0x8000) >> 15
  const e = (h & 0x7c00) >> 10
  const f = h & 0x03ff
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024)
  if (e === 0x1f) return f ? NaN : (s ? -1 : 1) * Infinity
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024)
}

function compileShader(gl: WebGL2RenderingContext, type: number, source: string, label: string): WebGLShader {
  const shader = gl.createShader(type)
  if (!shader) throw new Error(`Failed to allocate shader: ${label}`)
  gl.shaderSource(shader, source)
  gl.compileShader(shader)
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) ?? 'unknown shader error'
    gl.deleteShader(shader)
    throw new Error(`Shader compile failed [${label}]: ${log}`)
  }
  return shader
}

function linkProgram(gl: WebGL2RenderingContext, vertSrc: string, fragSrc: string, label: string): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc, `${label}.vert`)
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc, `${label}.frag`)
  const prog = gl.createProgram()
  if (!prog) throw new Error(`Failed to allocate program: ${label}`)
  gl.attachShader(prog, vs)
  gl.attachShader(prog, fs)
  gl.linkProgram(prog)
  gl.deleteShader(vs)
  gl.deleteShader(fs)
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) ?? 'unknown link error'
    gl.deleteProgram(prog)
    throw new Error(`Program link failed [${label}]: ${log}`)
  }
  return prog
}

export class WebGLCardiacEngine {
  readonly gl: WebGL2RenderingContext
  private readonly canvas: HTMLCanvasElement
  formatInfo!: FloatFormatInfo
  gridSize: GridSize
  private lastPreset: TissuePreset = 'healthy'

  private vao!: WebGLVertexArrayObject
  private stepProg!: WebGLProgram
  private paintProg!: WebGLProgram
  private ecgMapProg!: WebGLProgram
  private reduceProg!: WebGLProgram
  private renderProg!: WebGLProgram

  private stepUniforms: Record<string, WebGLUniformLocation | null> = {}
  private paintUniforms: Record<string, WebGLUniformLocation | null> = {}
  private ecgMapUniforms: Record<string, WebGLUniformLocation | null> = {}
  private reduceUniforms: Record<string, WebGLUniformLocation | null> = {}
  private renderUniforms: Record<string, WebGLUniformLocation | null> = {}

  private stateTargets!: [TextureTarget, TextureTarget]
  private stateIdx = 0
  private tissueTargets!: [TextureTarget, TextureTarget]
  private tissueIdx = 0

  private reduceTargets: TextureTarget[] = []
  private reduceFactors: number[] = []

  private readMode: 'float' | 'half' = 'float'
  private readBufFloat = new Float32Array(4)
  private readBufHalf = new Uint16Array(4)
  private readonly emptyReadout: GpuReadout = {
    leadI: 0,
    leadII: 0,
    meanU: 0,
    activeFrac: 0,
    unstable: false,
  }

  private contextLost = false
  private disposed = false
  onContextLost: (() => void) | null = null
  onContextRestored: (() => void) | null = null

  private readonly handleContextLost = (e: Event) => {
    e.preventDefault()
    this.contextLost = true
    this.onContextLost?.()
  }

  private readonly handleContextRestored = () => {
    this.contextLost = false
    try {
      this.initResources(this.gridSize)
      this.applyTissuePreset(this.lastPreset)
      this.resetWaveState()
      this.onContextRestored?.()
    } catch {
      this.contextLost = true
      this.onContextLost?.()
    }
  }

  constructor(canvas: HTMLCanvasElement, initialSize: GridSize = 256) {
    this.canvas = canvas
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      alpha: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      powerPreference: 'high-performance',
    })
    if (!gl) {
      throw new Error(
        'WebGL2 is not supported by this browser or GPU driver. Please enable hardware acceleration or use a WebGL2-capable browser.',
      )
    }
    this.gl = gl
    this.gridSize = initialSize

    canvas.addEventListener('webglcontextlost', this.handleContextLost)
    canvas.addEventListener('webglcontextrestored', this.handleContextRestored)

    this.initResources(initialSize)
    this.applyTissuePreset('healthy')
    this.resetWaveState()
  }

  get isContextLost(): boolean {
    return this.contextLost || this.gl.isContextLost()
  }

  private initResources(size: GridSize): void {
    const gl = this.gl
    this.formatInfo = this.selectFloatFormat(gl)

    const vao = gl.createVertexArray()
    if (!vao) throw new Error('Failed to create WebGL2 VAO')
    this.vao = vao

    this.stepProg = linkProgram(gl, fullscreenVertSrc, stepFragSrc, 'step')
    this.paintProg = linkProgram(gl, fullscreenVertSrc, tissuePaintFragSrc, 'paint')
    this.ecgMapProg = linkProgram(gl, fullscreenVertSrc, ecgMapFragSrc, 'ecgMap')
    this.reduceProg = linkProgram(gl, fullscreenVertSrc, reduceFragSrc, 'reduce')
    this.renderProg = linkProgram(gl, fullscreenVertSrc, renderFragSrc, 'render')

    this.stepUniforms = this.cacheUniforms(this.stepProg, [
      'uStateTex', 'uTissueTex', 'uGridSize',
      'uK', 'uA', 'uEps0', 'uEpsApicalGrad', 'uBorderMaxShift', 'uBorderAtten',
      'uMu1', 'uMu2', 'uDHealthy', 'uInvDx2', 'uDt',
      'uUMin', 'uUMax', 'uVMin', 'uVMax',
      'uStimPoint', 'uSaStim', 'uLeadStim',
      'uRectStim', 'uRectStimAmp',
      'uShockEnergyJ', 'uShockPhase', 'uPaddleSternum', 'uPaddleApex',
    ])
    this.paintUniforms = this.cacheUniforms(this.paintProg, [
      'uTissueTex', 'uGridSize', 'uMode', 'uBrushPos', 'uBrushRadius', 'uSeed',
    ])
    this.ecgMapUniforms = this.cacheUniforms(this.ecgMapProg, [
      'uStateTex', 'uTissueTex', 'uGridSize', 'uDHealthy', 'uActiveThreshold',
      'uElecRA', 'uElecLA', 'uElecLL', 'uZ0', 'uEcgScale',
    ])
    this.reduceUniforms = this.cacheUniforms(this.reduceProg, [
      'uSrcTex', 'uSrcSize', 'uFactor',
    ])
    this.renderUniforms = this.cacheUniforms(this.renderProg, [
      'uStateTex', 'uTissueTex', 'uGridSize',
      'uOverlayMode', 'uShowContours', 'uShowRotorTips',
      'uSaPos', 'uSaEnabled', 'uLeadPos', 'uLeadEnabled',
      'uPaddleSternum', 'uPaddleApex', 'uPaddleGlow', 'uShockFlash',
    ])

    this.stateTargets = [this.createTarget(size, size), this.createTarget(size, size)]
    this.tissueTargets = [this.createTarget(size, size), this.createTarget(size, size)]
    this.stateIdx = 0
    this.tissueIdx = 0
    this.buildReductionPyramid(size)
    this.probeReadPixelsMode()
  }

  private selectFloatFormat(gl: WebGL2RenderingContext): FloatFormatInfo {
    const extFloat = gl.getExtension('EXT_color_buffer_float')
    if (extFloat) {
      const candidate: FloatFormatInfo = {
        precision: 'RGBA32F',
        internalFormat: gl.RGBA32F,
        type: gl.FLOAT,
        extName: 'EXT_color_buffer_float',
      }
      if (this.testFormatRenderable(gl, candidate)) return candidate
    }

    const extHalf = gl.getExtension('EXT_color_buffer_half_float')
    if (extHalf || extFloat) {
      const candidate: FloatFormatInfo = {
        precision: 'RGBA16F',
        internalFormat: gl.RGBA16F,
        type: gl.HALF_FLOAT,
        extName: extHalf ? 'EXT_color_buffer_half_float' : 'EXT_color_buffer_float (RGBA16F)',
      }
      if (this.testFormatRenderable(gl, candidate)) return candidate
    }

    throw new Error(
      'This device does not support floating-point framebuffers (EXT_color_buffer_float or EXT_color_buffer_half_float). A GPU supporting WebGL2 renderable float textures is required to solve the cardiac PDE.',
    )
  }

  private testFormatRenderable(gl: WebGL2RenderingContext, info: FloatFormatInfo): boolean {
    const tex = gl.createTexture()
    if (!tex) return false
    const fbo = gl.createFramebuffer()
    if (!fbo) {
      gl.deleteTexture(tex)
      return false
    }
    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.texImage2D(gl.TEXTURE_2D, 0, info.internalFormat, 4, 4, 0, gl.RGBA, info.type, null)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.deleteFramebuffer(fbo)
    gl.deleteTexture(tex)
    return ok
  }

  private probeReadPixelsMode(): void {
    const gl = this.gl
    const last = this.reduceTargets[this.reduceTargets.length - 1]
    gl.bindFramebuffer(gl.FRAMEBUFFER, last.fbo)
    while (gl.getError() !== gl.NO_ERROR) {
      /* drain prior errors */
    }
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, this.readBufFloat)
    if (gl.getError() === gl.NO_ERROR) {
      this.readMode = 'float'
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
      return
    }
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.HALF_FLOAT, this.readBufHalf)
    if (gl.getError() === gl.NO_ERROR) {
      this.readMode = 'half'
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
      return
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    throw new Error('GPU driver does not support reading back FLOAT or HALF_FLOAT pixels from reduction FBO.')
  }

  private cacheUniforms(prog: WebGLProgram, names: string[]): Record<string, WebGLUniformLocation | null> {
    const map: Record<string, WebGLUniformLocation | null> = {}
    for (const name of names) {
      map[name] = this.gl.getUniformLocation(prog, name)
    }
    return map
  }

  private createTarget(width: number, height: number): TextureTarget {
    const gl = this.gl
    const tex = gl.createTexture()
    if (!tex) throw new Error('Failed to create WebGL2 texture')
    const fbo = gl.createFramebuffer()
    if (!fbo) {
      gl.deleteTexture(tex)
      throw new Error('Failed to create WebGL2 framebuffer')
    }

    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      this.formatInfo.internalFormat,
      width,
      height,
      0,
      gl.RGBA,
      this.formatInfo.type,
      null,
    )
    // Strictly gl.NEAREST + CLAMP_TO_EDGE on all float textures (never gl.LINEAR!)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0)
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER)
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.deleteFramebuffer(fbo)
      gl.deleteTexture(tex)
      throw new Error(`Framebuffer incomplete (${width}x${height}): status 0x${status.toString(16)}`)
    }
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    return { tex, fbo, width, height }
  }

  private deleteTarget(t: TextureTarget): void {
    this.gl.deleteFramebuffer(t.fbo)
    this.gl.deleteTexture(t.tex)
  }

  private buildReductionPyramid(size: GridSize): void {
    for (const t of this.reduceTargets) this.deleteTarget(t)
    this.reduceTargets = []
    this.reduceFactors = []

    this.reduceTargets.push(this.createTarget(size, size))
    let cur: number = size
    while (cur > 1) {
      const factor = cur >= 4 && cur % 4 === 0 ? 4 : 2
      const next = Math.max(1, Math.ceil(cur / factor))
      this.reduceTargets.push(this.createTarget(next, next))
      this.reduceFactors.push(factor)
      cur = next
    }
  }

  /** Resizes simulation buffers without imposing a tissue preset policy (caller restores/applies preset). */
  resizeGrid(newSize: GridSize): void {
    if (newSize === this.gridSize || this.disposed || this.isContextLost) return
    this.deleteTarget(this.stateTargets[0])
    this.deleteTarget(this.stateTargets[1])
    this.deleteTarget(this.tissueTargets[0])
    this.deleteTarget(this.tissueTargets[1])

    this.gridSize = newSize
    this.stateTargets = [this.createTarget(newSize, newSize), this.createTarget(newSize, newSize)]
    this.tissueTargets = [this.createTarget(newSize, newSize), this.createTarget(newSize, newSize)]
    this.stateIdx = 0
    this.tissueIdx = 0
    this.buildReductionPyramid(newSize)
    this.resetWaveState()
  }

  resetWaveState(): void {
    if (this.isContextLost || this.disposed) return
    const gl = this.gl
    gl.clearColor(0, 0, 0, 0)
    for (const t of this.stateTargets) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo)
      gl.clear(gl.COLOR_BUFFER_BIT)
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
  }

  applyTissuePreset(preset: TissuePreset, seed = 1.0): void {
    this.lastPreset = preset
    if (this.isContextLost || this.disposed) return
    const mode = PAINT_MODE_CODES[preset]
    this.runPaintPass(mode, 0.5, 0.5, 0.05, seed)
    this.runPaintPass(mode, 0.5, 0.5, 0.05, seed)
  }

  paintTissue(kind: 'scar' | 'fibrosis' | 'heal', nx: number, ny: number, radius: number, seed: number): void {
    if (this.isContextLost || this.disposed) return
    this.runPaintPass(PAINT_MODE_CODES[kind], nx, ny, radius, seed)
  }

  private runPaintPass(mode: number, nx: number, ny: number, radius: number, seed: number): void {
    const gl = this.gl
    const src = this.tissueTargets[this.tissueIdx]
    const dst = this.tissueTargets[1 - this.tissueIdx]

    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo)
    gl.viewport(0, 0, dst.width, dst.height)
    gl.useProgram(this.paintProg)
    gl.bindVertexArray(this.vao)

    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, src.tex)
    gl.uniform1i(this.paintUniforms.uTissueTex, 0)
    gl.uniform2i(this.paintUniforms.uGridSize, this.gridSize, this.gridSize)
    gl.uniform1i(this.paintUniforms.uMode, mode)
    gl.uniform2f(this.paintUniforms.uBrushPos, nx, ny)
    gl.uniform1f(this.paintUniforms.uBrushRadius, radius)
    gl.uniform1f(this.paintUniforms.uSeed, seed)

    gl.drawArrays(gl.TRIANGLES, 0, 3)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    this.tissueIdx = 1 - this.tissueIdx
  }

  step(
    params: SimParams,
    dtOverride: number,
    stimPoint: ActiveStimulus | null,
    saStim: ActiveStimulus | null,
    leadStim: ActiveStimulus | null,
    rectStim: RectStimulus | null,
    shockEnergyJ: number,
    shockPhase: 0 | 1 | 2,
  ): void {
    if (this.isContextLost || this.disposed) return
    const gl = this.gl
    const src = this.stateTargets[this.stateIdx]
    const dst = this.stateTargets[1 - this.stateIdx]
    const tissue = this.tissueTargets[this.tissueIdx]

    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo)
    gl.viewport(0, 0, dst.width, dst.height)
    gl.useProgram(this.stepProg)
    gl.bindVertexArray(this.vao)

    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, src.tex)
    gl.uniform1i(this.stepUniforms.uStateTex, 0)

    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, tissue.tex)
    gl.uniform1i(this.stepUniforms.uTissueTex, 1)

    gl.uniform2i(this.stepUniforms.uGridSize, this.gridSize, this.gridSize)
    gl.uniform1f(this.stepUniforms.uK, params.k)
    gl.uniform1f(this.stepUniforms.uA, params.a)
    gl.uniform1f(this.stepUniforms.uEps0, params.eps0)
    gl.uniform1f(this.stepUniforms.uEpsApicalGrad, EPS0_APICAL_GRADIENT)
    gl.uniform1f(this.stepUniforms.uBorderMaxShift, EPS0_BORDER_MAX_SHIFT)
    gl.uniform1f(this.stepUniforms.uBorderAtten, EPS0_BORDER_ATTEN)
    gl.uniform1f(this.stepUniforms.uMu1, params.mu1)
    gl.uniform1f(this.stepUniforms.uMu2, params.mu2)
    gl.uniform1f(this.stepUniforms.uDHealthy, params.dHealthy)
    gl.uniform1f(this.stepUniforms.uInvDx2, 1.0 / (params.dx * params.dx))
    gl.uniform1f(this.stepUniforms.uDt, dtOverride)
    gl.uniform1f(this.stepUniforms.uUMin, U_MIN)
    gl.uniform1f(this.stepUniforms.uUMax, U_MAX)
    gl.uniform1f(this.stepUniforms.uVMin, V_MIN)
    gl.uniform1f(this.stepUniforms.uVMax, V_MAX)

    if (stimPoint) {
      gl.uniform4f(this.stepUniforms.uStimPoint, stimPoint.x, stimPoint.y, stimPoint.radius, stimPoint.amplitude)
    } else {
      gl.uniform4f(this.stepUniforms.uStimPoint, 0, 0, 0, 0)
    }

    if (saStim) {
      gl.uniform4f(this.stepUniforms.uSaStim, saStim.x, saStim.y, saStim.radius, saStim.amplitude)
    } else {
      gl.uniform4f(this.stepUniforms.uSaStim, 0, 0, 0, 0)
    }

    if (leadStim) {
      gl.uniform4f(this.stepUniforms.uLeadStim, leadStim.x, leadStim.y, leadStim.radius, leadStim.amplitude)
    } else {
      gl.uniform4f(this.stepUniforms.uLeadStim, 0, 0, 0, 0)
    }

    if (rectStim) {
      gl.uniform4f(this.stepUniforms.uRectStim, rectStim.x0, rectStim.y0, rectStim.x1, rectStim.y1)
      gl.uniform1f(this.stepUniforms.uRectStimAmp, rectStim.amplitude)
    } else {
      gl.uniform4f(this.stepUniforms.uRectStim, 0, 0, 0, 0)
      gl.uniform1f(this.stepUniforms.uRectStimAmp, 0)
    }

    gl.uniform1f(this.stepUniforms.uShockEnergyJ, shockEnergyJ)
    gl.uniform1i(this.stepUniforms.uShockPhase, shockPhase)
    gl.uniform2f(this.stepUniforms.uPaddleSternum, DEFIB_PADDLES.sternum.x, DEFIB_PADDLES.sternum.y)
    gl.uniform2f(this.stepUniforms.uPaddleApex, DEFIB_PADDLES.apex.x, DEFIB_PADDLES.apex.y)

    gl.drawArrays(gl.TRIANGLES, 0, 3)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    this.stateIdx = 1 - this.stateIdx
  }

  /**
   * Computes true 2-lead pseudo-ECG via GPU dipole integral + O(1) spatial average reduction
   * with packed per-texel instability OR-bit, reading back only 1 pixel (4 floats).
   */
  computePseudoEcg(dHealthy: number): GpuReadout {
    if (this.isContextLost || this.disposed) return this.emptyReadout
    const gl = this.gl
    const state = this.stateTargets[this.stateIdx]
    const tissue = this.tissueTargets[this.tissueIdx]
    const mapTarget = this.reduceTargets[0]

    gl.bindFramebuffer(gl.FRAMEBUFFER, mapTarget.fbo)
    gl.viewport(0, 0, mapTarget.width, mapTarget.height)
    gl.useProgram(this.ecgMapProg)
    gl.bindVertexArray(this.vao)

    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, state.tex)
    gl.uniform1i(this.ecgMapUniforms.uStateTex, 0)

    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, tissue.tex)
    gl.uniform1i(this.ecgMapUniforms.uTissueTex, 1)

    gl.uniform2i(this.ecgMapUniforms.uGridSize, this.gridSize, this.gridSize)
    gl.uniform1f(this.ecgMapUniforms.uDHealthy, dHealthy)
    gl.uniform1f(this.ecgMapUniforms.uActiveThreshold, ACTIVE_VOLTAGE_THRESHOLD)
    gl.uniform2f(this.ecgMapUniforms.uElecRA, EINTHOVEN_ELECTRODES.RA.x, EINTHOVEN_ELECTRODES.RA.y)
    gl.uniform2f(this.ecgMapUniforms.uElecLA, EINTHOVEN_ELECTRODES.LA.x, EINTHOVEN_ELECTRODES.LA.y)
    gl.uniform2f(this.ecgMapUniforms.uElecLL, EINTHOVEN_ELECTRODES.LL.x, EINTHOVEN_ELECTRODES.LL.y)
    gl.uniform1f(this.ecgMapUniforms.uZ0, EINTHOVEN_ELECTRODES.z0)
    // Scale by gridSize/128 so pseudo-ECG voltage is physically invariant across 128/256/512 grids
    gl.uniform1f(this.ecgMapUniforms.uEcgScale, PSEUDO_ECG_DISPLAY_SCALE * (this.gridSize / 128.0))
    gl.drawArrays(gl.TRIANGLES, 0, 3)

    gl.useProgram(this.reduceProg)
    for (let i = 0; i < this.reduceFactors.length; i++) {
      const src = this.reduceTargets[i]
      const dst = this.reduceTargets[i + 1]
      const factor = this.reduceFactors[i]

      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo)
      gl.viewport(0, 0, dst.width, dst.height)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, src.tex)
      gl.uniform1i(this.reduceUniforms.uSrcTex, 0)
      gl.uniform2i(this.reduceUniforms.uSrcSize, src.width, src.height)
      gl.uniform1i(this.reduceUniforms.uFactor, factor)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    }

    let r = 0
    let g = 0
    let b = 0
    let a = 0
    if (this.readMode === 'float') {
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, this.readBufFloat)
      r = this.readBufFloat[0]
      g = this.readBufFloat[1]
      b = this.readBufFloat[2]
      a = this.readBufFloat[3]
    } else {
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.HALF_FLOAT, this.readBufHalf)
      r = halfToFloat(this.readBufHalf[0])
      g = halfToFloat(this.readBufHalf[1])
      b = halfToFloat(this.readBufHalf[2])
      a = halfToFloat(this.readBufHalf[3])
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)

    const hasWarn = Number.isFinite(a) && a >= 2.0
    const activeRaw = hasWarn ? a - 4.0 : a
    const unstable =
      !Number.isFinite(r) ||
      !Number.isFinite(g) ||
      !Number.isFinite(b) ||
      !Number.isFinite(a) ||
      hasWarn

    return {
      leadI: Number.isFinite(r) ? r : 0,
      leadII: Number.isFinite(g) ? g : 0,
      meanU: Number.isFinite(b) ? b : 0,
      activeFrac: Number.isFinite(activeRaw) ? Math.max(0, Math.min(1, activeRaw)) : 0,
      unstable,
    }
  }

  render(canvasWidth: number, canvasHeight: number, opts: RenderOptions): void {
    if (this.isContextLost || this.disposed) return
    const gl = this.gl
    const state = this.stateTargets[this.stateIdx]
    const tissue = this.tissueTargets[this.tissueIdx]

    const overlayIdx =
      opts.overlayMode === 'voltage'
        ? 0
        : opts.overlayMode === 'refractory'
          ? 1
          : opts.overlayMode === 'gradient'
            ? 2
            : 3

    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.viewport(0, 0, canvasWidth, canvasHeight)
    gl.useProgram(this.renderProg)
    gl.bindVertexArray(this.vao)

    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, state.tex)
    gl.uniform1i(this.renderUniforms.uStateTex, 0)

    gl.activeTexture(gl.TEXTURE1)
    gl.bindTexture(gl.TEXTURE_2D, tissue.tex)
    gl.uniform1i(this.renderUniforms.uTissueTex, 1)

    gl.uniform2i(this.renderUniforms.uGridSize, this.gridSize, this.gridSize)
    gl.uniform1i(this.renderUniforms.uOverlayMode, overlayIdx)
    gl.uniform1i(this.renderUniforms.uShowContours, opts.showContours ? 1 : 0)
    gl.uniform1i(this.renderUniforms.uShowRotorTips, opts.showRotorTips ? 1 : 0)
    gl.uniform2f(this.renderUniforms.uSaPos, SA_NODE_POS.x, SA_NODE_POS.y)
    gl.uniform1i(this.renderUniforms.uSaEnabled, opts.saEnabled ? 1 : 0)
    gl.uniform2f(this.renderUniforms.uLeadPos, opts.leadPos.x, opts.leadPos.y)
    gl.uniform1i(this.renderUniforms.uLeadEnabled, opts.leadEnabled ? 1 : 0)
    gl.uniform2f(this.renderUniforms.uPaddleSternum, DEFIB_PADDLES.sternum.x, DEFIB_PADDLES.sternum.y)
    gl.uniform2f(this.renderUniforms.uPaddleApex, DEFIB_PADDLES.apex.x, DEFIB_PADDLES.apex.y)
    gl.uniform1f(this.renderUniforms.uPaddleGlow, opts.paddleGlow)
    gl.uniform1f(this.renderUniforms.uShockFlash, opts.shockFlash)

    gl.drawArrays(gl.TRIANGLES, 0, 3)
  }

  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    this.canvas.removeEventListener('webglcontextlost', this.handleContextLost)
    this.canvas.removeEventListener('webglcontextrestored', this.handleContextRestored)
    if (this.gl.isContextLost()) return
    const gl = this.gl
    this.deleteTarget(this.stateTargets[0])
    this.deleteTarget(this.stateTargets[1])
    this.deleteTarget(this.tissueTargets[0])
    this.deleteTarget(this.tissueTargets[1])
    for (const t of this.reduceTargets) this.deleteTarget(t)
    gl.deleteProgram(this.stepProg)
    gl.deleteProgram(this.paintProg)
    gl.deleteProgram(this.ecgMapProg)
    gl.deleteProgram(this.reduceProg)
    gl.deleteProgram(this.renderProg)
    gl.deleteVertexArray(this.vao)
  }
}
