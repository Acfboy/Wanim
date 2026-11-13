import { describe, expect, it } from "vitest";

import { Arrow, DoubleArrow, ORIGIN, RIGHT, ThreeDScene } from "../src/index.js";
import { pointRows } from "../src/utils/arrays.js";

function expectPoint(actual: unknown, expected: readonly number[], digits = 9): void {
  const row = pointRows(actual, 3)[0];
  expect(row).toBeDefined();
  for (let index = 0; index < 3; index += 1) {
    expect(row?.[index] ?? 0).toBeCloseTo(expected[index] ?? 0, digits);
  }
}

function normalize(vector: readonly number[]): number[] {
  const length = Math.hypot(...vector);
  return vector.map((value) => value / length);
}

/** Shaft anchors are the first and last control points of the line body. */
function shaftEnds(arrow: Arrow): [number[], number[]] {
  const rows = pointRows(arrow.points, 3);
  return [rows[0] ?? [0, 0, 0], rows[rows.length - 1] ?? [0, 0, 0]];
}

/** The arrow is consistent when its stored endpoints, shaft and tip all agree
 *  on the requested segment: the shaft starts at `start`, points along
 *  `end - start`, and the tip point sits at `end`. */
function expectArrowOnSegment(arrow: Arrow, start: readonly number[], end: readonly number[]): void {
  expectPoint(arrow.get_start(), start);
  expectPoint(arrow.get_end(), end);

  const [shaftStart, shaftEnd] = shaftEnds(arrow);
  const direction = normalize(end.map((value, index) => value - (start[index] ?? 0)));
  const shaftDirection = normalize(shaftEnd.map((value, index) => value - (shaftStart[index] ?? 0)));
  expectPoint(shaftDirection, direction, 6);
  expect(Math.hypot(...shaftEnd.map((value, index) => value - (shaftStart[index] ?? 0)))).toBeGreaterThan(0);

  // A tip shortens the line body: the shaft anchor on that side is the tip
  // base, while the requested endpoint is the tip point.
  if (arrow.has_tip()) {
    expectPoint(arrow.tip.tip_point, end);
    expectPoint(arrow.tip.base, shaftEnd, 9);
  } else {
    expectPoint(shaftEnd, end);
  }
  if (arrow.has_start_tip()) {
    expectPoint(arrow.start_tip.tip_point, start);
    expectPoint(arrow.start_tip.base, shaftStart, 9);
  } else {
    expectPoint(shaftStart, start);
  }
}

describe("Arrow.put_start_and_end_on in a 3D scene", () => {
  it("re-spans the shaft and tip onto a tilted 3D target", () => {
    const scene = new ThreeDScene();
    const arrow = new Arrow(ORIGIN, RIGHT);
    scene.add(arrow);

    arrow.put_start_and_end_on(ORIGIN, [1, 1, 1]);

    expectArrowOnSegment(arrow, [0, 0, 0], [1, 1, 1]);
  });

  it("keeps updating on repeated 3D retargets", () => {
    const scene = new ThreeDScene();
    const arrow = new Arrow(ORIGIN, RIGHT);
    scene.add(arrow);

    arrow.put_start_and_end_on(ORIGIN, [1, 1, 1]);
    expectArrowOnSegment(arrow, [0, 0, 0], [1, 1, 1]);

    arrow.put_start_and_end_on([1, 0, 0], [1, 2, 3]);
    expectArrowOnSegment(arrow, [1, 0, 0], [1, 2, 3]);
  });

  it("positions a DoubleArrow's start tip on a tilted 3D target", () => {
    const scene = new ThreeDScene();
    const arrow = new DoubleArrow(ORIGIN, RIGHT);
    scene.add(arrow);

    arrow.put_start_and_end_on(ORIGIN, [1, -2, 3]);

    expectArrowOnSegment(arrow, [0, 0, 0], [1, -2, 3]);
  });

  it("still re-spans a planar 2D target", () => {
    const scene = new ThreeDScene();
    const arrow = new Arrow(ORIGIN, RIGHT);
    scene.add(arrow);

    arrow.put_start_and_end_on(ORIGIN, [1, 1, 0]);

    expectArrowOnSegment(arrow, [0, 0, 0], [1, 1, 0]);
  });
});
