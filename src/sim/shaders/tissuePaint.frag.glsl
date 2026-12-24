#version 300 es
precision highp float;

uniform sampler2D uTissueTex;
uniform ivec2 uGridSize;
// mode: 0 = noop, 1 = scar brush, 2 = fibrosis spray, 3 = heal brush,
//       10 = preset healthy, 11 = preset infarction, 12 = preset fibrosis_vf
uniform int uMode;
uniform vec2 uBrushPos;
uniform float uBrushRadius;
uniform float uSeed;

out vec4 outTissue;

float hash21(vec2 p) {
  p = fract(p * vec2(234.34, 435.345));
  p += dot(p, p + 34.23);
  return fract(p.x * p.y);
}

float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float amp = 0.5;
  for (int i = 0; i < 3; i++) {
    v += amp * valueNoise(p);
    p *= 2.07;
    amp *= 0.5;
  }
  return v;
}

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  vec2 uv = (vec2(coord) + 0.5) / vec2(uGridSize);
  vec4 cur = texelFetch(uTissueTex, coord, 0);

  if (uMode == 10) {
    // Healthy myocardium
    outTissue = vec4(1.0, 0.0, 0.0, 0.0);
    return;
  }

  if (uMode == 11) {
    // Transmural myocardial infarction with narrow viable conducting isthmus
    float n = fbm(uv * 14.0 + vec2(2.3, 1.7));
    float warp = (n - 0.5) * 0.055;

    // Upper curved scar lobe
    vec2 p1 = (uv - vec2(0.50, 0.64)) * vec2(1.0, 1.45);
    float d1 = length(p1) + warp;

    // Lower curved scar lobe
    vec2 p2 = (uv - vec2(0.52, 0.31)) * vec2(1.0, 1.38);
    float d2 = length(p2) + warp;

    // Narrow conducting isthmus channel between the two lobes (~0.075 wide)
    float isthmusMask = smoothstep(0.04, 0.06, abs(uv.y - 0.475 + sin(uv.x * 10.0) * 0.015));

    float scarDist = min(d1, d2);
    float D = 1.0;
    float aShift = 0.0;
    float fiber = 0.0;
    float tag = 0.0;

    if (scarDist < 0.14 && isthmusMask > 0.25) {
      // Dead transmural infarct core
      D = 0.0;
      aShift = 0.06;
      fiber = clamp(fbm(uv * 42.0), 0.15, 1.0);
      tag = 1.0;
    } else if (scarDist < 0.21) {
      // Ischemic border zone halo
      D = mix(0.35, 0.68, smoothstep(0.14, 0.21, scarDist));
      aShift = mix(0.045, 0.015, smoothstep(0.14, 0.21, scarDist));
      fiber = 0.35 * n;
      tag = 0.5;
    } else if (abs(uv.y - 0.475) < 0.055 && uv.x > 0.34 && uv.x < 0.68) {
      // Slow-conducting viable isthmus channel
      D = 0.35;
      aShift = 0.025;
      fiber = 0.25 * n;
      tag = 0.5;
    }

    outTissue = vec4(D, aShift, fiber, tag);
    return;
  }

  if (uMode == 12) {
    // Diffuse patchy micro-fibrosis preset for realistic VF wavebreak
    vec2 cell = floor(uv * 56.0);
    float r1 = hash21(cell + vec2(uSeed * 0.13, 7.1));
    float r2 = hash21(uv * 112.0 + vec2(uSeed * 0.31, 3.7));
    float patchNoise = fbm(uv * 7.5 + vec2(1.4, 4.9));
    float centerWeight = smoothstep(0.55, 0.12, distance(uv, vec2(0.52, 0.50)));

    float D = 1.0;
    float aShift = 0.0;
    float fiber = 0.0;
    float tag = 0.0;

    if (r1 > 0.90 && r2 > 0.32 && centerWeight > 0.18) {
      // Tiny non-conducting micro-scar obstacle
      D = 0.0;
      aShift = 0.05;
      fiber = 0.8;
      tag = 1.0;
    } else if (patchNoise > 0.58 && centerWeight > 0.12) {
      // Heterogeneous slowed-conduction border zone
      D = mix(0.9, 0.42, (patchNoise - 0.58) / 0.42);
      aShift = mix(0.0, 0.04, (patchNoise - 0.58) / 0.42);
      fiber = 0.22;
      tag = 0.4;
    }

    outTissue = vec4(D, aShift, fiber, tag);
    return;
  }

  float dist = distance(uv, uBrushPos);

  if (uMode == 1) {
    // Infarct scar brush: D=0 core with ischemic border halo
    float coreR = uBrushRadius * 0.65;
    float haloR = uBrushRadius * 1.35;
    if (dist <= coreR) {
      float fiber = clamp(fbm(uv * 48.0), 0.25, 1.0);
      outTissue = vec4(0.0, 0.06, fiber, 1.0);
      return;
    } else if (dist <= haloR && cur.r > 0.0) {
      float t = smoothstep(coreR, haloR, dist);
      float newD = min(cur.r, mix(0.35, 0.88, t));
      float newShift = max(cur.g, mix(0.045, 0.008, t));
      outTissue = vec4(newD, newShift, max(cur.b, 0.25 * (1.0 - t)), max(cur.a, 0.5));
      return;
    }
  } else if (uMode == 2) {
    // Fibrosis spray: scatter patchy micro-scars within radius
    if (dist <= uBrushRadius) {
      vec2 micro = floor(uv * 96.0);
      float rnd = hash21(micro + vec2(uSeed * 1.7, uSeed * 3.1));
      float prob = mix(0.72, 0.96, dist / max(uBrushRadius, 1e-4));
      if (rnd > prob) {
        outTissue = vec4(0.0, 0.055, 0.78, 1.0);
        return;
      } else if (rnd > prob - 0.09 && cur.r > 0.0) {
        outTissue = vec4(min(cur.r, 0.42), max(cur.g, 0.032), max(cur.b, 0.25), max(cur.a, 0.4));
        return;
      }
    }
  } else if (uMode == 3) {
    // Heal eraser: restore healthy myocardium
    if (dist <= uBrushRadius * 1.1) {
      outTissue = vec4(1.0, 0.0, 0.0, 0.0);
      return;
    }
  }

  outTissue = cur;
}
