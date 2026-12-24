#version 300 es
precision highp float;

uniform sampler2D uStateTex;
uniform sampler2D uTissueTex;
uniform ivec2 uGridSize;
uniform float uDHealthy;
uniform float uActiveThreshold;

// Virtual Einthoven electrodes outside normalized [0,1]^2 domain
uniform vec2 uElecRA;
uniform vec2 uElecLA;
uniform vec2 uElecLL;
uniform float uZ0;
uniform float uEcgScale;

out vec4 outEcg;

vec2 gradInvR(vec2 uv, vec2 elecPos) {
  vec2 r = uv - elecPos;
  float r2 = dot(r, r) + uZ0 * uZ0;
  float invR3 = -1.0 / (r2 * sqrt(r2));
  return r * invR3;
}

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  ivec2 maxCoord = uGridSize - ivec2(1);

  vec4 stC = texelFetch(uStateTex, coord, 0);
  float uC = stC.r;
  float warnFlag = stC.b > 0.5 ? 1.0 : 0.0;

  float uL = texelFetch(uStateTex, ivec2(max(coord.x - 1, 0), coord.y), 0).r;
  float uR = texelFetch(uStateTex, ivec2(min(coord.x + 1, maxCoord.x), coord.y), 0).r;
  float uD = texelFetch(uStateTex, ivec2(coord.x, max(coord.y - 1, 0)), 0).r;
  float uU = texelFetch(uStateTex, ivec2(coord.x, min(coord.y + 1, maxCoord.y)), 0).r;

  // Central difference gradient of transmembrane voltage u
  vec2 gradU = 0.5 * vec2(uR - uL, uU - uD);

  float dLoc = texelFetch(uTissueTex, coord, 0).r * uDHealthy;
  vec2 uv = (vec2(coord) + 0.5) / vec2(uGridSize);

  float phiRA = -dLoc * dot(gradU, gradInvR(uv, uElecRA));
  float phiLA = -dLoc * dot(gradU, gradInvR(uv, uElecLA));
  float phiLL = -dLoc * dot(gradU, gradInvR(uv, uElecLL));

  float dLeadI = (phiLA - phiRA) * uEcgScale;
  float dLeadII = (phiLL - phiRA) * uEcgScale;
  float activeFlag = uC > uActiveThreshold ? 1.0 : 0.0;

  // Pack per-texel instability OR-bit (+4.0) into .a so average reduction stays O(1) for RGBA16F
  float aPacked = activeFlag + warnFlag * 4.0;

  outEcg = vec4(dLeadI, dLeadII, uC, aPacked);
}
