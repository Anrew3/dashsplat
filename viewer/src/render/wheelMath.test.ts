import { expect, test } from "bun:test";
import { gaussSmooth, MAX_ROAD_ANGLE, MAX_SPIN_STEP, roadWheelAngle, spinStep, STEER_RATIO } from "./wheelMath";

test("steering wheel to road wheel: ratio, sign, lock", () => {
  expect(Math.abs(roadWheelAngle(0))).toBe(0);
  expect(roadWheelAngle(-79.7)).toBeCloseTo((79.7 / STEER_RATIO) * (Math.PI / 180), 6); // left turn
  expect(roadWheelAngle(90)).toBeLessThan(0); // positive steering-wheel angle turns right
  expect(roadWheelAngle(900)).toBe(-MAX_ROAD_ANGLE);
  expect(roadWheelAngle(-900)).toBe(MAX_ROAD_ANGLE);
});

test("spin follows distance / radius, capped against strobing", () => {
  expect(spinStep(0.1, 0.38)).toBeCloseTo(0.1 / 0.38, 9);
  expect(spinStep(-0.1, 0.38)).toBeCloseTo(-0.1 / 0.38, 9);
  expect(spinStep(5, 0.38)).toBe(MAX_SPIN_STEP);
});

test("gaussSmooth removes 36 Hz jitter, keeps a ramp", () => {
  const t = Array.from({ length: 200 }, (_, i) => i / 36);
  const v = t.map((x, i) => 10 * x + (i % 2 ? 0.8 : -0.8));
  const s = gaussSmooth(t, v, 0.12);
  for (let i = 20; i < 180; i++) expect(Math.abs(s[i] - 10 * t[i])).toBeLessThan(0.2);
});
