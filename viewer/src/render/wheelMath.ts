// Steering and spin maths for the ego car's wheels (pure functions, unit-tested in wheelMath.test.ts).

/** steering-wheel degrees per road-wheel degree: fitted to the HF dataset's telemetry (steering_wheel_angle_deg
 *  against atan(wheelbase * yaw rate / speed), slope -12.8, correlation 0.998); a Model Y rack is ~13:1 */
export const STEER_RATIO = 12.8;
/** road-wheel lock (rad): about 36 degrees */
export const MAX_ROAD_ANGLE = 0.63;
/** a five-spoke wheel repeats every 72 degrees: above about half that per frame it aliases, so the step is capped */
export const MAX_SPIN_STEP = 0.58;

/** road-wheel angle (rad, positive = left) from the steering-wheel angle (degrees, positive = right) */
export function roadWheelAngle(steerDeg: number, ratio = STEER_RATIO, max = MAX_ROAD_ANGLE) {
  const a = (-steerDeg / ratio) * (Math.PI / 180);
  return Math.max(-max, Math.min(max, a));
}

/** wheel rotation (rad) for a distance driven ds (m) by a tyre of rolling radius r: exact up to `cap` a frame */
export function spinStep(ds: number, r: number, cap = MAX_SPIN_STEP) {
  return Math.max(-cap, Math.min(cap, ds / r));
}

/** Gaussian-smooths a series sampled at times t (sigma in seconds), so the wheel angle is a pure function of drive time */
export function gaussSmooth(t: ArrayLike<number>, v: ArrayLike<number>, sigma: number): Float32Array {
  const n = t.length, out = new Float32Array(n);
  let lo = 0;
  for (let i = 0; i < n; i++) {
    while (t[lo] < t[i] - 3 * sigma) lo++;
    let sw = 0, sv = 0;
    for (let j = lo; j < n && t[j] <= t[i] + 3 * sigma; j++) {
      const w = Math.exp(-0.5 * ((t[j] - t[i]) / sigma) ** 2);
      sw += w;
      sv += w * v[j];
    }
    out[i] = sw > 0 ? sv / sw : v[i];
  }
  return out;
}
