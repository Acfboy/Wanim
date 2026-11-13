import { describe, expect, test } from "vitest";
import { Camera } from "../src/camera/camera.js";
import { Chip } from "../src/interactive/controls.js";
import type { InteractiveContext } from "../src/interactive/controls.js";
import type { InteractiveHost } from "../src/interactive/host.js";
import { Mobject } from "../src/mobject/mobject.js";
import { Text } from "../src/mobject/text/text_mobject.js";
import { createRuntimeCore } from "../py2js/src/runtime_core.js";

function contextFor(): InteractiveContext {
  return { host: { live: false } as unknown as InteractiveHost, camera: new Camera() };
}

/** A rapydscript-style kwargs bag (`Object.create(None)` + tag symbol). */
function kwargsBag(entries: Record<string, unknown>): Record<string, unknown> {
  const bag = Object.create(null) as Record<string | symbol, unknown>;
  bag[Symbol.for("kwargs-object")] = true;
  for (const [key, value] of Object.entries(entries)) bag[key] = value;
  return bag as Record<string, unknown>;
}

describe("Chip choice mode", () => {
  test("reads and writes the selected index", () => {
    const chip = new Chip("", {
      choices: ["交换", "伸缩", "行替换"],
      init_index: 1,
      color: "#2563EB",
    });
    expect(chip.get_index()).toBe(1);
    expect(chip.get_value()).toBe(1);
    expect(chip.label.text).toBe("伸缩");

    chip.set_index(2);
    expect(chip.get_index()).toBe(2);
    expect(chip.get_value()).toBe(2);
    expect(chip.label.text).toBe("行替换");

    chip.set_value(0);
    expect(chip.get_index()).toBe(0);
    expect(chip.label.text).toBe("交换");

    // `set_value` also accepts the choice label.
    chip.set_value("伸缩");
    expect(chip.get_index()).toBe(1);
  });

  test("accepts the kwargs bag shape used by `Chip(choices=..., init_index=...)`", () => {
    // The py2js kwargs bridge passes a kwargs-only call as a leading options
    // bag, which is exactly the shape that used to swallow `choices` and
    // `init_index`.
    const chip = new Chip({
      choices: ["交换", "伸缩", "行替换"],
      init_index: 0,
      color: "#2563EB",
    });
    expect(chip.get_index()).toBe(0);
    expect(chip.get_value()).toBe(0);
  });

  test("resolves get_index through the Python attribute boundary", () => {
    const core = createRuntimeCore({
      wanim: { Chip, Mobject },
      np: {},
      NDArray: class FakeNDArray {},
    });
    const WrappedChip = core.wrapWanimNamespace({ Chip }).Chip as new (
      bag: Record<string, unknown>,
    ) => Chip;
    // Emulate `Chip(choices=[...], init_index=1, color=...)` after py2js'
    // kwargs bridge: a tagged null-prototype bag reaches the constructor.
    const chip = new WrappedChip(kwargsBag({
      choices: ["交换", "伸缩", "行替换"],
      init_index: 1,
      color: "#2563EB",
    }));
    expect(chip.get_index()).toBe(1);

    // Python reads `get_index` through getDot; before the fix this returned
    // the synthesized getter for a missing `index` and raised AttributeError.
    const getIndex = core.getDot(chip, "get_index") as () => number;
    expect(getIndex()).toBe(1);
    const setIndex = core.getDot(chip, "set_index") as (index: number) => Chip;
    setIndex(2);
    expect(chip.get_index()).toBe(2);
  });

  test("clicking advances the selection and fires on_input", () => {
    const chip = new Chip("", { choices: ["a", "b", "c"], init_index: 0 });
    const events: Array<[unknown, unknown]> = [];
    chip.on_input((_control, previous, next) => events.push([previous, next]));
    const context = contextFor();

    chip.on_press([0, 0, 0], context);
    expect(chip.get_index()).toBe(1);
    expect(events).toEqual([[0, 1]]);

    chip.on_press([0, 0, 0], context);
    chip.on_press([0, 0, 0], context);
    expect(chip.get_index()).toBe(0);
    expect(events).toEqual([
      [0, 1],
      [1, 2],
      [2, 0],
    ]);
  });

  test("programmatic writes stay silent", () => {
    const chip = new Chip("", { choices: ["a", "b"], init_index: 0 });
    const events: Array<[unknown, unknown]> = [];
    chip.on_input((_control, previous, next) => events.push([previous, next]));
    chip.set_index(1);
    chip.toggle();
    chip.set_value(0);
    expect(events).toEqual([]);
    expect(chip.get_index()).toBe(0);
  });

  test("keeps the chip centred when the selected label changes", () => {
    const chip = new Chip("", { choices: ["a", "a much longer choice"], init_index: 0 });
    chip.move_to([3, 2, 0]);
    const before = chip.get_center().toArray();
    chip.set_index(1);
    const after = chip.get_center().toArray();
    expect(after[0]).toBeCloseTo(before[0] as number, 10);
    expect(after[1]).toBeCloseTo(before[1] as number, 10);
  });

  test("a scaled chip keeps the new label at the chip's scale", () => {
    const chip = new Chip("", { choices: ["a", "a much longer choice"], init_index: 0 });
    chip.scale(0.5);
    chip.set_index(1);
    const expected = new Text("a much longer choice", { font_size: 24 }).scale(0.5);
    expect(chip.label.get_height()).toBeCloseTo(expected.get_height(), 6);
  });

  test("out-of-range indexes raise IndexError", () => {
    expect(() => new Chip("", { choices: ["a", "b"], init_index: 2 })).toThrowError(
      /out of range/,
    );
    const chip = new Chip("", { choices: ["a", "b"], init_index: 0 });
    expect(() => chip.set_index(-1)).toThrowError(/out of range/);
    expect(() => chip.set_index(2)).toThrowError(/out of range/);
  });
});

describe("Chip toggle mode remains unchanged", () => {
  test("plain value chips still report booleans", () => {
    const chip = new Chip("i", { value: true });
    expect(chip.get_value()).toBe(true);
    expect(chip.choices).toBeNull();
    expect(() => chip.get_index()).toThrowError(/requires a chip constructed with choices/);
    chip.on_press([0, 0, 0], contextFor());
    expect(chip.get_value()).toBe(false);
  });
});
