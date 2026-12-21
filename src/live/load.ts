export type LoadLevel = 'off' | 'light' | 'medium' | 'heavy'

/** Ray steps per pixel. Fixed, so each level is the same work on every machine. */
export const LOAD_STEPS: Record<LoadLevel, number> = { off: 0, light: 28, medium: 64, heavy: 120 }
export const LOAD_LEVELS = Object.keys(LOAD_STEPS) as LoadLevel[]
/** The preview's slider goes past Heavy. */
export const MAX_STEPS = 240
export const LOAD_SIZE = { width: 1920, height: 1080 }

export const VERTEX = `#version 300 es
out vec2 uv;
void main() {
  vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  uv = corner;
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}`

/** A ray-marched kaleidoscopic IFS fractal, close to a Mandelbox, that keeps the GPU busy, as a game, 3D scene or video effect would. */
export const LOAD_SHADER = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 color;
uniform float time;
uniform int steps;
// Slows every movement, without changing the work.
const float SPEED = 0.25;

mat2 turn(float angle) {
  float c = cos(angle), s = sin(angle);
  return mat2(c, -s, s, c);
}

vec2 scene(vec3 p, float slow) {
  float scale = 1.0;
  float glow = 1e3;
  for (int i = 0; i < 9; i++) {
    p = abs(p) - vec3(0.62, 0.48, 0.71);
    p.xy *= turn(0.42 + 0.18 * sin(slow * 0.31));
    p.yz *= turn(0.27 + 0.14 * cos(slow * 0.23));
    float fold = clamp(1.25 / dot(p, p), 1.0, 2.3);
    p = p * fold * 1.06 + vec3(0.1, -0.06, 0.04);
    scale *= fold * 1.06;
    glow = min(glow, length(p.xz));
  }
  return vec2((length(p) - 0.9) / scale, glow);
}

void main() {
  float slow = time * SPEED;
  vec2 at = (uv - 0.5) * vec2(16.0 / 9.0, 1.0);
  vec3 origin = vec3(0.0, 0.0, -4.2 + 0.5 * sin(slow * 0.2));
  vec3 ray = normalize(vec3(at, 1.15));
  ray.xz *= turn(slow * 0.11);
  origin.xz *= turn(slow * 0.11);
  float travelled = 0.0;
  float light = 0.0;
  vec3 glow = vec3(0.0);
  // No early exit: every pixel costs the same, so the load does not change with the picture.
  for (int i = 0; i < steps; i++) {
    vec2 hit = scene(origin + ray * travelled, slow);
    float near = abs(hit.x);
    travelled += clamp(near * 0.7, 0.004, 0.5);
    light += near < 0.004 ? 1.0 : 0.0;
    glow += (0.5 + 0.5 * cos(vec3(0.0, 2.1, 4.2) + hit.y * 5.0 + travelled * 1.7 + slow * 0.4)) * exp(-near * 30.0 - travelled * 0.25);
  }
  float shade = 1.0 - light / float(steps);
  color = vec4(pow(1.0 - exp(-glow * shade * 6.0 / float(steps)), vec3(1.5)), 1.0);
}`
