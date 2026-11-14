import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import {
  Scene,
  Square,
  ValueTracker,
  linear,
} from "../src/index.js";
import { apply_quality, run_scene } from "../src/renderer/scene_runner.js";

const dirs: string[] = [];

afterEach(() => {
  while (dirs.length > 0) rmSync(dirs.pop() as string, { recursive: true, force: true });
});

function renderScene(sceneClass: new (...args: any[]) => Scene): void {
  apply_quality("-ql");
  const dir = mkdtempSync(join(tmpdir(), "wanim-vt-"));
  dirs.push(dir);
  run_scene(sceneClass, join(dir, "scene.mjson"));
}

/**
 * Drive an animation through the same `Scene` bookkeeping as a play
 * (`compile_animation_data` / `begin_animations` / `update_to_time`) without a
 * renderer, returning the tracker values observed by its updater.
 */
function playTracker(
  tracker: ValueTracker,
  build: (t: ValueTracker) => { build(): any },
  times: number[],
  runTime = 2,
): { seen: number[]; values: number[] } {
  const seen: number[] = [];
  tracker.add_updater((m: ValueTracker) => seen.push(m.get_value()));
  const scene = new Scene();
  scene.add(tracker);
  const animation = build(tracker).build();
  animation.run_time = runTime;
  scene.compile_animation_data(animation);
  scene.begin_animations();
  const values: number[] = [];
  for (const time of times) {
    scene.update_to_time(time);
    values.push(tracker.get_value());
  }
  for (const anim of scene.animations) anim.finish();
  return { seen, values };
}

describe("ValueTracker .animate interpolation", () => {
  it("keeps the tracker's updater live and shows intermediate values during a play", () => {
    const seen: number[] = [];
    let final = Number.NaN;

    class TrackerScene extends Scene {
      construct(): void {
        const tracker = new ValueTracker(0);
        tracker.add_updater((m: ValueTracker) => seen.push(m.get_value()));
        this.add(tracker);
        this.play(tracker.animate.set_value(1), { run_time: 2, rate_func: linear });
        final = tracker.get_value();
      }
    }

    renderScene(TrackerScene);

    expect(final).toBeCloseTo(1, 9);
    expect(seen[0]).toBeCloseTo(0, 9);
    // Every recorded value belongs to the real tracker: the animation's
    // internal starting/target copies must not replay its updater with the
    // endpoint values 0 and 1.
    for (const value of seen) {
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThanOrEqual(1);
    }
    for (let index = 1; index < seen.length; index += 1) {
      // linear rate_func -> monotonically increasing value across frames.
      expect(seen[index]).toBeGreaterThanOrEqual((seen[index - 1] as number) - 1e-9);
    }
    expect(seen.some((value) => value > 0.2 && value < 0.8)).toBe(true);
    expect(seen[seen.length - 1]).toBeCloseTo(1, 9);
  });

  it("interpolates set_value, increment_value and chained calls numerically", () => {
    const cases: Array<{
      name: string;
      build: (t: ValueTracker) => { build(): any };
      expectedMid: number;
      expectedEnd: number;
    }> = [
      {
        name: "set_value",
        build: (t) => t.animate.set_value(2),
        expectedMid: 1,
        expectedEnd: 2,
      },
      {
        name: "increment_value",
        build: (t) => t.animate.increment_value(2),
        expectedMid: 1,
        expectedEnd: 2,
      },
      {
        name: "chained increments",
        build: (t) => t.animate.increment_value(1).increment_value(1),
        expectedMid: 1,
        expectedEnd: 2,
      },
      {
        name: "chained set then increment",
        build: (t) => t.animate.set_value(1).increment_value(1),
        expectedMid: 1,
        expectedEnd: 2,
      },
    ];

    for (const testCase of cases) {
      const tracker = new ValueTracker(0);
      const { values, seen } = playTracker(tracker, testCase.build, [0, 1, 2], 2);
      expect(values[0], `${testCase.name}: start`).toBeCloseTo(0, 9);
      expect(values[1], `${testCase.name}: mid`).toBeCloseTo(testCase.expectedMid, 9);
      expect(values[2], `${testCase.name}: end`).toBeCloseTo(testCase.expectedEnd, 9);
      // The updater saw intermediate values, not just the endpoints.
      expect(
        seen.some((value) => value > 0 && value < testCase.expectedEnd),
        `${testCase.name}: updater intermediates`,
      ).toBe(true);
      expect(seen[seen.length - 1]).toBeCloseTo(testCase.expectedEnd, 9);
    }
  });

  it("leaves set_value outside animations and other animate properties intact", () => {
    const tracker = new ValueTracker(0);
    tracker.set_value(2.5);
    expect(tracker.get_value()).toBe(2.5);
    tracker.increment_value(-0.5);
    expect(tracker.get_value()).toBe(2);

    // A tracker copy keeps the numeric value but not the live updaters (they
    // belong to the play; animation copies must not apply endpoint values).
    tracker.add_updater(() => undefined);
    const copy = tracker.copy();
    expect(copy.get_value()).toBe(2);
    expect(copy.get_updaters()).toEqual([]);
    expect(tracker.get_updaters()).toHaveLength(1);

    // Ordinary mobject properties still interpolate through `.animate`.
    const square = new Square();
    const animation: any = square.animate.shift([2, 0, 0]).build();
    animation.begin();
    animation.interpolate(0.5);
    expect(square.get_center()[0]).toBeCloseTo(1, 9);
    animation.finish();
    expect(square.get_center()[0]).toBeCloseTo(2, 9);
  });
});
