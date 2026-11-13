// FadeIn must end on a visible mobject even when the mobject was pre-hidden
// with `set_stroke(opacity=0)` / `set_opacity(0)`.  Before the fix the start
// and target opacities were both 0, so the animation rendered nothing.
import { describe, expect, it } from "vitest";

// Keep the module evaluation order used by the other animation tests:
// `animation.ts` and `mobject.ts` import each other, so loading `FadeIn`
// first would evaluate `mobject.ts` before `Animation` exists.
import { Group } from "../src/mobject/mobject.js";
import { FadeIn, FadeOut } from "../src/animation/fading.js";
import { Circle } from "../src/mobject/geometry/arc.js";
import { Square } from "../src/mobject/geometry/polygram.js";
import { VGroup } from "../src/mobject/types/vectorized_mobject.js";
import { RED } from "../src/utils/color/index.js";

function opacityAt(animation: FadeIn | FadeOut, alpha: number): void {
  animation.begin();
  animation.interpolate(alpha);
}

describe("FadeIn on a pre-hidden mobject", () => {
  it("raises a zero stroke opacity back to full visibility", () => {
    const square = new Square({ color: RED });
    square.set_stroke(undefined, undefined, 0);
    expect(square.get_stroke_opacity()).toBe(0);

    const animation = new FadeIn(square);
    opacityAt(animation, 0);
    expect(square.get_stroke_opacity()).toBe(0);
    animation.interpolate(0.5);
    expect(square.get_stroke_opacity()).toBeGreaterThan(0);
    expect(square.get_stroke_opacity()).toBeLessThan(1);
    animation.interpolate(1);
    expect(square.get_stroke_opacity()).toBeCloseTo(1, 9);
    // An outline stays an outline: FadeIn restores the hidden stroke, not a
    // fill the author never asked for.
    expect(square.get_fill_opacity()).toBe(0);
  });

  it("raises a fill-only mobject hidden with set_opacity(0)", () => {
    const circle = new Circle({ color: RED, fill_opacity: 1, stroke_width: 0 });
    circle.set_opacity(0);
    expect(circle.get_fill_opacity()).toBe(0);
    expect(circle.get_stroke_opacity()).toBe(0);

    const animation = new FadeIn(circle);
    opacityAt(animation, 0);
    expect(circle.get_fill_opacity()).toBe(0);
    animation.interpolate(1);
    expect(circle.get_fill_opacity()).toBeCloseTo(1, 9);
    expect(circle.get_stroke_opacity()).toBe(0);
  });

  it("preserves a partially transparent style", () => {
    const square = new Square({ color: RED });
    square.set_stroke(undefined, undefined, 0.4);
    square.set_fill(undefined, 0.25);

    const animation = new FadeIn(square);
    opacityAt(animation, 0);
    animation.interpolate(1);
    expect(square.get_stroke_opacity()).toBeCloseTo(0.4, 9);
    expect(square.get_fill_opacity()).toBeCloseTo(0.25, 9);
  });

  it("restores every hidden member of a fully transparent Group", () => {
    const first = new Square({ color: RED });
    const second = new Square({ color: RED }).shift([3, 0, 0]);
    first.set_stroke(undefined, undefined, 0);
    second.set_stroke(undefined, undefined, 0);
    const group = new Group(first, second);

    const animation = new FadeIn(group);
    opacityAt(animation, 0);
    animation.interpolate(1);
    expect(first.get_stroke_opacity()).toBeCloseTo(1, 9);
    expect(second.get_stroke_opacity()).toBeCloseTo(1, 9);
    expect(first.get_fill_opacity()).toBe(0);
    expect(second.get_fill_opacity()).toBe(0);
  });

  it("leaves a hidden member of an otherwise visible group hidden", () => {
    const visible = new Square({ color: RED });
    const hidden = new Square({ color: RED }).shift([3, 0, 0]);
    hidden.set_stroke(undefined, undefined, 0);
    const group = new VGroup(visible, hidden);

    const animation = new FadeIn(group);
    opacityAt(animation, 0);
    animation.interpolate(1);
    expect(visible.get_stroke_opacity()).toBeCloseTo(1, 9);
    expect(hidden.get_stroke_opacity()).toBe(0);
  });
});

describe("FadeOut remains a fade to transparent", () => {
  it("keeps fading visible mobjects to zero", () => {
    const square = new Square({ color: RED });
    expect(square.get_stroke_opacity()).toBe(1);

    const animation = new FadeOut(square);
    opacityAt(animation, 0);
    expect(square.get_stroke_opacity()).toBeCloseTo(1, 9);
    animation.interpolate(1);
    expect(square.get_stroke_opacity()).toBeCloseTo(0, 9);
    expect(square.get_fill_opacity()).toBe(0);
  });
});
