#version 300 es
precision highp float;

uniform sampler2D uStateTex;
uniform sampler2D uTissueTex;
uniform ivec2 uGridSize;

// Aliev-Panfilov (1996) parameters
uniform float uK;
uniform float uA;
uniform float uEps0;
uniform float uEpsApicalGrad;
uniform float uBorderMaxShift;
uniform float uBorderAtten;
uniform float uMu1;
uniform float uMu2;
uniform float uDHealthy;
uniform float uInvDx2;
uniform float uDt;

// Safety bounds (allow transient hyperpolarization u in [-0.35, 1.35])
uniform float uUMin;
uniform float uUMax;
uniform float uVMin;
uniform float uVMax;

// Active stimuli: (x, y, radius, amplitude)
uniform vec4 uStimPoint;
uniform vec4 uSaStim;
uniform vec4 uLeadStim;

// Rectangular protocol stimulus (x0, y0, x1, y1) and amplitude
uniform vec4 uRectStim;
uniform float uRectStimAmp;

// Biphasic defibrillator shock across apex–sternum gradient
uniform float uShockEnergyJ;
uniform int uShockPhase; // 0 = off, 1 = dominant depol, 2 = shorter reverse hyperpol
uniform vec2 uPaddleSternum;
uniform vec2 uPaddleApex;

out vec4 outState;

float apexSternumShockCurrent(vec2 uv, float energyJ, int phase) {
  if (phase == 0 || energyJ <= 0.0) return 0.0;
  vec2 d1 = uv - uPaddleSternum;
  vec2 d2 = uv - uPaddleApex;
  float gauss = exp(-dot(d1, d1) * 2.4) + exp(-dot(d2, d2) * 2.4);
  float proj = (uv.x - 0.5) * -0.66 + (uv.y - 0.5) * -0.75;
  float eNorm = clamp(energyJ / 360.0, 0.0, 1.0);
  float baseAmp = 0.08 + 2.4 * eNorm * eNorm;
  if (phase == 1) {
    return baseAmp * (0.42 + 0.58 * gauss) * (1.0 + 0.22 * proj);
  }
  return -0.50 * baseAmp * (0.38 + 0.62 * gauss) * (1.0 - 0.55 * proj);
}

bool isInvalid(float x) {
  return isnan(x) || isinf(x);
}

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  ivec2 maxCoord = uGridSize - ivec2(1);

  vec4 maskC = texelFetch(uTissueTex, coord, 0);
  float dNormC = maskC.r;

  // Strict dead infarct scar isolation: zero state & zero flux leakage
  if (dNormC <= 1e-5) {
    outState = vec4(0.0, 0.0, 0.0, 0.0);
    return;
  }

  vec4 stateC = texelFetch(uStateTex, coord, 0);
  float ui = stateC.r;
  float vi = stateC.g;
  float warnPrev = stateC.b;

  // Clamped Neumann zero-flux domain edges
  ivec2 cL = ivec2(max(coord.x - 1, 0), coord.y);
  ivec2 cR = ivec2(min(coord.x + 1, maxCoord.x), coord.y);
  ivec2 cD = ivec2(coord.x, max(coord.y - 1, 0));
  ivec2 cU = ivec2(coord.x, min(coord.y + 1, maxCoord.y));

  float dC = dNormC * uDHealthy;
  float dL = texelFetch(uTissueTex, cL, 0).r * uDHealthy;
  float dR = texelFetch(uTissueTex, cR, 0).r * uDHealthy;
  float dD = texelFetch(uTissueTex, cD, 0).r * uDHealthy;
  float dU = texelFetch(uTissueTex, cU, 0).r * uDHealthy;

  // Harmonic face-averaged conductance: strict zero flux across scar boundaries
  float dfL = (2.0 * dC * dL) / (dC + dL + 1e-6);
  float dfR = (2.0 * dC * dR) / (dC + dR + 1e-6);
  float dfD = (2.0 * dC * dD) / (dC + dD + 1e-6);
  float dfU = (2.0 * dC * dU) / (dC + dU + 1e-6);

  float uL = texelFetch(uStateTex, cL, 0).r;
  float uR = texelFetch(uStateTex, cR, 0).r;
  float uD = texelFetch(uStateTex, cD, 0).r;
  float uU = texelFetch(uStateTex, cU, 0).r;

  float divFlux = (
    dfL * (uL - ui) +
    dfR * (uR - ui) +
    dfD * (uD - ui) +
    dfU * (uU - ui)
  ) * uInvDx2;

  // Normalized tissue coordinate in [0, 1]^2
  vec2 uv = (vec2(coord) + 0.5) / vec2(uGridSize);

  // Local excitability shift, ischemic slowing, and mild apico-basal eps0 gradient
  float aShift = maskC.g;
  float aLoc = uA + aShift;
  float borderRatio = clamp(aShift / max(uBorderMaxShift, 1e-5), 0.0, 1.0);
  float apicoBasal = clamp(0.5 * (uv.x + (1.0 - uv.y)), 0.0, 1.0);
  float epsLoc = uEps0 * (1.0 - uBorderAtten * borderRatio) + uEpsApicalGrad * apicoBasal;

  float stim = 0.0;

  // Interactive stimulus probe
  if (uStimPoint.w > 0.0) {
    float dist = distance(uv, uStimPoint.xy);
    if (dist <= uStimPoint.z) {
      float falloff = smoothstep(uStimPoint.z, uStimPoint.z * 0.25, dist);
      stim += uStimPoint.w * falloff;
    }
  }

  // SA Node pacemaker
  if (uSaStim.w > 0.0) {
    if (distance(uv, uSaStim.xy) <= uSaStim.z) {
      stim += uSaStim.w;
    }
  }

  // Virtual overdrive pacemaker lead
  if (uLeadStim.w > 0.0) {
    if (distance(uv, uLeadStim.xy) <= uLeadStim.z) {
      stim += uLeadStim.w;
    }
  }

  // S1 / S2 / S3 cross-field rectangular stimulus
  if (uRectStimAmp != 0.0) {
    if (uv.x >= uRectStim.x && uv.x <= uRectStim.z && uv.y >= uRectStim.y && uv.y <= uRectStim.w) {
      stim += uRectStimAmp;
    }
  }

  // Biphasic defibrillator field across apex–sternum gradient
  if (uShockPhase != 0 && uShockEnergyJ > 0.0) {
    stim += apexSternumShockCurrent(uv, uShockEnergyJ, uShockPhase);
  }

  float du = divFlux - uK * ui * (ui - aLoc) * (ui - 1.0) - ui * vi + stim;
  // Guard denominator with max(ui, 0.0) so negative hyperpolarization never hits ui + mu2 = 0
  float dv = (epsLoc + (uMu1 * vi) / (max(ui, 0.0) + uMu2)) * (-vi - uK * ui * (ui - aLoc - 1.0));

  float uNext = ui + uDt * du;
  float vNext = vi + uDt * dv;

  float warn = warnPrev * 0.99;
  if (isInvalid(uNext) || isInvalid(vNext) || uNext < -0.8 || uNext > 2.5 || vNext < -0.5 || vNext > 8.0) {
    warn = 1.0;
    if (isInvalid(uNext)) uNext = 0.0;
    if (isInvalid(vNext)) vNext = 0.0;
  }

  uNext = clamp(uNext, uUMin, uUMax);
  vNext = clamp(vNext, uVMin, uVMax);

  outState = vec4(uNext, vNext, warn, clamp(du, -10.0, 10.0));
}
