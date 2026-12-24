#version 300 es
precision highp float;

uniform sampler2D uStateTex;
uniform sampler2D uTissueTex;
uniform ivec2 uGridSize;
uniform int uOverlayMode; // 0=voltage, 1=refractory, 2=gradient, 3=split
uniform bool uShowContours;
uniform bool uShowRotorTips;
uniform vec2 uSaPos;
uniform bool uSaEnabled;
uniform vec2 uLeadPos;
uniform bool uLeadEnabled;
uniform vec2 uPaddleSternum;
uniform vec2 uPaddleApex;
uniform float uPaddleGlow; // 0..1 during charge/ready/shock
uniform float uShockFlash; // 0..1 brief discharge overlay

in vec2 vUv;
out vec4 fragColor;

// High-contrast scientific colormap for transmembrane potential u in [-0.35, 1.35]
vec3 voltageColor(float u) {
  if (u < 0.0) {
    // Brief hyperpolarization tint during biphasic shock Phase 2
    float h = clamp(-u / 0.35, 0.0, 1.0);
    return mix(vec3(0.020, 0.031, 0.063), vec3(0.28, 0.08, 0.42), h);
  }
  float t = clamp(u / 1.05, 0.0, 1.0);
  vec3 c0 = vec3(0.020, 0.031, 0.063); // dark obsidian resting
  vec3 c1 = vec3(0.098, 0.094, 0.345); // deep indigo
  vec3 c2 = vec3(0.024, 0.440, 0.690); // electric cobalt-cyan
  vec3 c3 = vec3(0.070, 0.835, 0.895); // bright cyan plateau
  vec3 c4 = vec3(0.961, 0.620, 0.043); // hot amber depolarization
  vec3 c5 = vec3(1.000, 0.980, 0.920); // incandescent wavefront

  if (t < 0.22) return mix(c0, c1, t / 0.22);
  if (t < 0.48) return mix(c1, c2, (t - 0.22) / 0.26);
  if (t < 0.72) return mix(c2, c3, (t - 0.48) / 0.24);
  if (t < 0.90) return mix(c3, c4, (t - 0.72) / 0.18);
  return mix(c4, c5, (t - 0.90) / 0.10);
}

// Refractory tail colormap for slow recovery variable v
vec3 refractoryColor(float v) {
  float t = clamp(v / 2.2, 0.0, 1.0);
  vec3 c0 = vec3(0.025, 0.035, 0.055);
  vec3 c1 = vec3(0.180, 0.060, 0.320);
  vec3 c2 = vec3(0.600, 0.140, 0.440);
  vec3 c3 = vec3(0.950, 0.420, 0.200);
  vec3 c4 = vec3(1.000, 0.900, 0.560);
  if (t < 0.30) return mix(c0, c1, t / 0.30);
  if (t < 0.60) return mix(c1, c2, (t - 0.30) / 0.30);
  if (t < 0.85) return mix(c2, c3, (t - 0.60) / 0.25);
  return mix(c3, c4, (t - 0.85) / 0.15);
}

// Fibrous collagen texture for dead infarct scar
float scarPattern(vec2 uv) {
  float diag1 = sin((uv.x * 180.0 + uv.y * 110.0) + sin(uv.y * 40.0) * 1.4);
  float diag2 = sin((uv.x * 130.0 - uv.y * 155.0) * 0.7);
  return 0.5 + 0.28 * diag1 + 0.22 * diag2;
}

void main() {
  vec2 uv = vUv;
  ivec2 maxCoord = uGridSize - ivec2(1);
  vec2 fCoord = uv * vec2(uGridSize) - 0.5;
  ivec2 i0 = clamp(ivec2(floor(fCoord)), ivec2(0), maxCoord);
  ivec2 i1 = clamp(i0 + ivec2(1), ivec2(0), maxCoord);
  vec2 frac = clamp(fCoord - vec2(i0), 0.0, 1.0);

  // Manual bilinear sampling via texelFetch (strictly NEAREST textures, zero float_linear needed)
  vec4 s00 = texelFetch(uStateTex, i0, 0);
  vec4 s10 = texelFetch(uStateTex, ivec2(i1.x, i0.y), 0);
  vec4 s01 = texelFetch(uStateTex, ivec2(i0.x, i1.y), 0);
  vec4 s11 = texelFetch(uStateTex, i1, 0);
  vec4 state = mix(mix(s00, s10, frac.x), mix(s01, s11, frac.x), frac.y);

  vec4 mask = texelFetch(uTissueTex, clamp(ivec2(uv * vec2(uGridSize)), ivec2(0), maxCoord), 0);

  float u = state.r;
  float v = state.g;
  float duDt = state.a;

  // Spatial derivatives of u and v for contour lines, grad(u), and phase singularity Jacobian
  ivec2 c = clamp(ivec2(uv * vec2(uGridSize)), ivec2(0), maxCoord);
  ivec2 cL = ivec2(max(c.x - 1, 0), c.y);
  ivec2 cR = ivec2(min(c.x + 1, maxCoord.x), c.y);
  ivec2 cD = ivec2(c.x, max(c.y - 1, 0));
  ivec2 cU = ivec2(c.x, min(c.y + 1, maxCoord.y));

  vec4 stL = texelFetch(uStateTex, cL, 0);
  vec4 stR = texelFetch(uStateTex, cR, 0);
  vec4 stD = texelFetch(uStateTex, cD, 0);
  vec4 stU = texelFetch(uStateTex, cU, 0);

  vec2 gradU = 0.5 * vec2(stR.r - stL.r, stU.r - stD.r);
  vec2 gradV = 0.5 * vec2(stR.g - stL.g, stU.g - stD.g);

  vec3 col;
  if (uOverlayMode == 1) {
    col = refractoryColor(v);
  } else if (uOverlayMode == 3) {
    // Split side-by-side: left = Voltage (u), right = Refractory (v)
    col = uv.x < 0.5 ? voltageColor(u) : refractoryColor(v);
    float divider = smoothstep(0.004, 0.0, abs(uv.x - 0.5));
    col = mix(col, vec3(0.75, 0.88, 0.96), divider);
  } else {
    col = voltageColor(u);
    // Boost depolarization wavefront edge subtly using positive du/dt
    float frontBoost = smoothstep(0.08, 0.45, duDt) * smoothstep(0.05, 0.45, u);
    col += vec3(0.18, 0.14, 0.08) * frontBoost;
  }

  // Subtle contour isolines on voltage field
  if (uShowContours && uOverlayMode != 1 && mask.r > 0.05) {
    if (!(uOverlayMode == 3 && uv.x >= 0.5)) {
      float levels = max(u, 0.0) * 7.0;
      float line = abs(fract(levels - 0.5) - 0.5) / max(fwidth(levels), 0.001);
      float isoAlpha = (1.0 - smoothstep(0.0, 1.35, line)) * 0.16 * smoothstep(0.04, 0.18, u);
      col = mix(col, vec3(0.85, 0.97, 1.0), isoAlpha);
    }
  }

  // Action potential gradient vector field glyphs overlay
  if (uOverlayMode == 2 && mask.r > 0.05) {
    float cells = 22.0;
    vec2 cellUv = fract(uv * cells) - 0.5;
    vec2 cellCenter = (floor(uv * cells) + 0.5) / cells;
    ivec2 cc = clamp(ivec2(cellCenter * vec2(uGridSize)), ivec2(0), maxCoord);
    ivec2 ccL = ivec2(max(cc.x - 2, 0), cc.y);
    ivec2 ccR = ivec2(min(cc.x + 2, maxCoord.x), cc.y);
    ivec2 ccD = ivec2(cc.x, max(cc.y - 2, 0));
    ivec2 ccU = ivec2(cc.x, min(cc.y + 2, maxCoord.y));
    vec2 g = 0.25 * vec2(
      texelFetch(uStateTex, ccR, 0).r - texelFetch(uStateTex, ccL, 0).r,
      texelFetch(uStateTex, ccU, 0).r - texelFetch(uStateTex, ccD, 0).r
    );
    float mag = length(g);
    if (mag > 0.006) {
      vec2 dir = -g / mag;
      float proj = dot(cellUv, dir);
      float perp = abs(dot(cellUv, vec2(-dir.y, dir.x)));
      float len = clamp(mag * 4.5, 0.10, 0.42);
      float shaft = smoothstep(0.045, 0.015, perp) * step(-len * 0.65, proj) * step(proj, len * 0.85);
      float tipDist = length(cellUv - dir * (len * 0.85));
      float tip = smoothstep(0.095, 0.03, tipDist);
      float glyph = clamp(max(shaft, tip), 0.0, 1.0) * smoothstep(0.006, 0.04, mag);
      col = mix(col, vec3(0.45, 1.0, 0.72), glyph * 0.92);
    }
  }

  // Phase singularity / spiral rotor tip glow via 2D Jacobian |grad(u) x grad(v)|
  if (uShowRotorTips && mask.r > 0.05) {
    float jac = abs(gradU.x * gradV.y - gradU.y * gradV.x);
    float midGate = exp(-pow((u - 0.46) / 0.24, 2.0));
    float tipStrength = clamp(jac * 42.0 * midGate, 0.0, 1.0);
    if (tipStrength > 0.18) {
      vec3 tipColor = vec3(1.0, 0.24, 0.42);
      col = mix(col, tipColor, smoothstep(0.18, 0.9, tipStrength) * 0.92);
      col += vec3(1.0, 0.72, 0.80) * pow(tipStrength, 3.0) * 0.65;
    }
  }

  // Ischemic border zone driven consistently from mask.g (aShift) or mask.r
  if (mask.r > 0.001 && (mask.g > 0.002 || mask.r < 0.92)) {
    float borderWeight = max(
      clamp(mask.g / 0.045, 0.0, 1.0),
      1.0 - smoothstep(0.25, 0.92, mask.r)
    );
    float grain = fract(sin(dot(floor(uv * vec2(uGridSize) * 0.75), vec2(12.9898, 78.233))) * 43758.5453);
    vec3 borderCol = vec3(0.48, 0.28, 0.14);
    col = mix(col, borderCol, borderWeight * (0.24 + 0.14 * grain));
  }

  // Dead infarct scar tissue (desaturated fibrous collagen overlay)
  if (mask.r <= 1e-5) {
    float fiber = scarPattern(uv);
    float tex = mix(fiber, mask.b, 0.45);
    col = mix(vec3(0.14, 0.15, 0.17), vec3(0.30, 0.29, 0.28), tex);
    float edgeCheck = texelFetch(uTissueTex, cL, 0).r + texelFetch(uTissueTex, cR, 0).r +
                      texelFetch(uTissueTex, cD, 0).r + texelFetch(uTissueTex, cU, 0).r;
    if (edgeCheck > 0.05) {
      col *= 0.62;
    }
  }

  // Subtle myocardial fiber grain & dark instrument vignette
  float vignette = 1.0 - 0.18 * dot(uv - 0.5, uv - 0.5) * 2.2;
  col *= vignette;

  // Faint clinical mapping grid overlay (10x10)
  vec2 gUv = abs(fract(uv * 10.0 - 0.5) - 0.5) / fwidth(uv * 10.0);
  float gLine = 1.0 - min(min(gUv.x, gUv.y), 1.0);
  col = mix(col, vec3(0.28, 0.45, 0.58), gLine * 0.06);

  // SA Node visual beacon ring
  if (uSaEnabled) {
    float dSa = distance(uv, uSaPos);
    float ring = smoothstep(0.006, 0.0, abs(dSa - 0.036));
    col = mix(col, vec3(0.25, 0.96, 0.65), ring * 0.72);
  }

  // Virtual pacemaker lead indicator
  if (uLeadEnabled) {
    float dLead = distance(uv, uLeadPos);
    float ring = smoothstep(0.006, 0.0, abs(dLead - 0.028));
    float dotC = smoothstep(0.011, 0.004, dLead);
    col = mix(col, vec3(0.28, 0.78, 1.0), max(ring * 0.85, dotC));
  }

  // Defibrillator sternum/apex paddle rings when charging/ready/delivering
  if (uPaddleGlow > 0.01) {
    float dS = distance(uv, uPaddleSternum);
    float dA = distance(uv, uPaddleApex);
    float rS = smoothstep(0.010, 0.0, abs(dS - 0.105)) + exp(-dS * dS * 65.0) * 0.35;
    float rA = smoothstep(0.010, 0.0, abs(dA - 0.105)) + exp(-dA * dA * 65.0) * 0.35;
    col += vec3(1.0, 0.62, 0.14) * clamp(rS + rA, 0.0, 1.0) * uPaddleGlow * 0.85;
  }

  // Brief white-amber discharge flash on defibrillator SHOCK
  if (uShockFlash > 0.005) {
    col = mix(col, vec3(1.0, 0.96, 0.88), uShockFlash * 0.72);
  }

  // Highlight unstable warning flag if ever tripped
  if (state.b > 0.5) {
    col = mix(col, vec3(1.0, 0.0, 0.3), 0.35);
  }

  fragColor = vec4(col, 1.0);
}
