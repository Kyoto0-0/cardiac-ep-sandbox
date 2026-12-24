#version 300 es
precision highp float;

uniform sampler2D uSrcTex;
uniform ivec2 uSrcSize;
uniform int uFactor; // 4 or 2

out vec4 outReduced;

void main() {
  ivec2 dst = ivec2(gl_FragCoord.xy);
  ivec2 base = dst * uFactor;

  vec3 sumRgb = vec3(0.0);
  float sumActive = 0.0;
  float hasWarn = 0.0;
  float count = 0.0;

  for (int dy = 0; dy < 4; dy++) {
    if (dy >= uFactor) break;
    for (int dx = 0; dx < 4; dx++) {
      if (dx >= uFactor) break;
      ivec2 p = base + ivec2(dx, dy);
      if (p.x < uSrcSize.x && p.y < uSrcSize.y) {
        vec4 s = texelFetch(uSrcTex, p, 0);
        sumRgb += s.rgb;
        if (s.a >= 2.0) {
          hasWarn = 1.0;
          sumActive += (s.a - 4.0);
        } else {
          sumActive += s.a;
        }
        count += 1.0;
      }
    }
  }

  // Exact spatial average on rgb + activeFrac, OR-reduction on warn bit (+4.0).
  // Every pyramid level stays strictly bounded in O(1), safe for RGBA16F.
  float invCount = count > 0.0 ? 1.0 / count : 0.0;
  outReduced = vec4(sumRgb * invCount, sumActive * invCount + hasWarn * 4.0);
}
