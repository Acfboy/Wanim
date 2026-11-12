import { describe, expect, test } from "vitest";
import { CanvasSceneRenderer } from "../src/renderer/canvas_renderer.js";
import { Circle } from "../src/mobject/geometry/arc.js";
import { Slider } from "../src/interactive/controls.js";
import type { InteractiveHost, PointerHandlers, TextEditOptions } from "../src/interactive/host.js";
import { NullInteractiveHost } from "../src/interactive/host.js";
import {
  ScenePresentation,
  dark_from_hex,
  type PresentationState,
} from "../src/interactive/presentation.js";
import { InteractiveScene } from "../src/scene/interactive_scene.js";
import { Scene } from "../src/scene/scene.js";
import {
  normalize_presentation_mode,
  normalize_presentation_theme,
  resolve_presentation_theme,
} from "../src/interactive/config.js";
import type { SceneConstructor } from "../src/renderer/scene_runner.js";

function mockContext(): CanvasRenderingContext2D {
  const noop = (): void => {};
  return {
    setTransform: noop,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineJoin: "round",
    lineCap: "round",
    beginPath: noop,
    moveTo: noop,
    bezierCurveTo: noop,
    closePath: noop,
    fill: noop,
    stroke: noop,
    fillRect: noop,
    createLinearGradient: () => ({ addColorStop: noop }),
  } as unknown as CanvasRenderingContext2D;
}

function makeRenderer(): CanvasSceneRenderer {
  return new CanvasSceneRenderer("", { ctx: mockContext(), drawFrames: true, recordFrames: false });
}

class FakeHost implements InteractiveHost {
  readonly live = true;
  handlers: PointerHandlers | null = null;
  buttons = new Map<string, () => void>();
  buttonsEnabled = true;
  visible = new Map<string, boolean>();
  dark: boolean | null = null;
  editor: TextEditOptions | null = null;
  nextPoint: number[] = [0, 0, 0];
  private resolvers: Array<() => void> = [];

  pointFromEvent(): number[] {
    return this.nextPoint;
  }

  onPointer(handlers: PointerHandlers): () => void {
    this.handlers = handlers;
    return () => {
      this.handlers = null;
    };
  }

  addButton(label: string, onClick: () => void, icon?: unknown): () => void {
    const key = typeof icon === "string" ? icon : label;
    this.buttons.set(key, onClick);
    return () => {
      this.buttons.delete(key);
    };
  }

  setButtonsEnabled(enabled: boolean): void {
    this.buttonsEnabled = enabled;
  }

  setButtonVisible(icon: string, visible: boolean): void {
    this.visible.set(icon, visible);
  }

  setControlTheme(dark: boolean): void {
    this.dark = dark;
  }

  onKey(_handlers: unknown): () => void {
    return () => {};
  }

  beginTextEdit(_mobject: unknown, _camera: unknown, options: TextEditOptions): void {
    this.editor = options;
  }

  endTextEdit(): void {
    this.editor = null;
  }

  nextFrame(): Promise<void> {
    return new Promise((resolve) => this.resolvers.push(resolve));
  }

  async advance(count = 1): Promise<void> {
    for (let index = 0; index < count; index += 1) {
      const resolve = this.resolvers.shift();
      if (resolve !== undefined) resolve();
      for (let tick = 0; tick < 6; tick += 1) await Promise.resolve();
    }
  }

  click(label: string): void {
    this.buttons.get(label)?.();
  }

  press(point: number[]): void {
    this.nextPoint = point;
    this.handlers?.down(new Event("pointerdown") as unknown as PointerEvent);
  }

  release(point: number[] = this.nextPoint): void {
    this.nextPoint = point;
    this.handlers?.up(new Event("pointerup") as unknown as PointerEvent);
  }
}

interface Factory {
  created: Array<InteractiveScene>;
  create: (sceneClass: SceneConstructor) => Scene;
}

function interactiveFactory(host: FakeHost): Factory {
  const created: Array<InteractiveScene> = [];
  const create = (sceneClass: SceneConstructor): Scene => {
    const scene = new sceneClass({ renderer: makeRenderer(), host });
    if (scene instanceof InteractiveScene) created.push(scene);
    return scene;
  };
  return { created, create };
}

class SliderScene extends InteractiveScene {
  slider!: Slider;
  constructs = 0;
  updates = 0;

  blueprint(): void {
    this.slider = new Slider({
      start: [-2, 0, 0],
      end: [2, 0, 0],
      value_range: [0, 10],
      init_value: 1,
    });
    const dot = new Circle(0.2);
    dot.add_reaction(() => {
      this.updates += 1;
    });
    this.add(this.slider, dot);
  }

  construct(): void {
    this.constructs += 1;
  }
}

class SecondScene extends SliderScene {}

describe("presentation mode/theme normalization", () => {
  test("accepts the host-facing mode names and aliases", () => {
    expect(normalize_presentation_mode("normal")).toBe("normal");
    expect(normalize_presentation_mode("default")).toBe("normal");
    expect(normalize_presentation_mode("auto")).toBeUndefined();
    expect(normalize_presentation_mode("slides")).toBe("slides");
    expect(normalize_presentation_mode("two-view")).toBe("two-view");
    expect(normalize_presentation_mode("two_view")).toBe("two-view");
    expect(normalize_presentation_mode("animation")).toBe("animation");
    expect(normalize_presentation_mode("  SLIDESHOW ")).toBe("slides");
    expect(normalize_presentation_mode("nope")).toBeUndefined();
    expect(normalize_presentation_mode(undefined)).toBeUndefined();
  });

  test("normalizes explicit themes and the auto preference", () => {
    expect(normalize_presentation_theme("dark")).toBe("dark");
    expect(normalize_presentation_theme(" LIGHT ")).toBe("light");
    expect(normalize_presentation_theme("auto")).toBe("auto");
    expect(normalize_presentation_theme(" system ")).toBe("auto");
    expect(normalize_presentation_theme("blue")).toBeUndefined();
    expect(normalize_presentation_theme(undefined)).toBeUndefined();
  });

  test("resolves a preference to the concrete scene theme", () => {
    expect(resolve_presentation_theme("dark", true)).toBe("dark");
    expect(resolve_presentation_theme("dark", false)).toBe("dark");
    expect(resolve_presentation_theme("light", true)).toBe("light");
    expect(resolve_presentation_theme("auto", true)).toBe("dark");
    expect(resolve_presentation_theme("auto", false)).toBe("light");
    expect(resolve_presentation_theme(undefined, true)).toBe("dark");
    expect(resolve_presentation_theme(undefined, false)).toBe("light");
  });
});

describe("dark_from_hex", () => {
  test("light icons on dark backdrops, dark icons on light ones", () => {
    expect(dark_from_hex("#000000")).toBe(true);
    expect(dark_from_hex("#202428")).toBe(true);
    expect(dark_from_hex("#ffffff")).toBe(false);
    expect(dark_from_hex("#eeeeee")).toBe(false);
    // A translucent/unknown backdrop is treated as light (white page).
    expect(dark_from_hex("#000000", 0)).toBe(false);
  });
});

describe("ScenePresentation", () => {
  test("non-slides: only blueprints pause, constructs flow into the next scene", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const controller = new ScenePresentation([SliderScene, SecondScene], {
      host,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(1);

    // Scene 1 blueprint: paused, next available, previous/replay hidden.
    expect(controller.state.sceneIndex).toBe(0);
    expect(controller.state.phaseKind).toBe("blueprint");
    expect(controller.state.canNext).toBe(true);
    expect(host.visible.get("next")).toBe(true);
    expect(host.visible.get("previous")).toBe(false);

    host.click("next");
    await host.advance(2);
    // Construct ran and flowed straight into scene 2's blueprint.
    expect(factory.created[0]!.constructs).toBe(1);
    expect(controller.state.sceneIndex).toBe(1);
    expect(controller.state.phaseKind).toBe("blueprint");

    host.click("next");
    await host.advance(2);
    expect(factory.created[1]!.constructs).toBe(1);
    await run;
    expect(controller.state.done).toBe(true);
  });

  test("slides: pause after every phase and remember blueprint inputs on previous", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const controller = new ScenePresentation([SliderScene, SecondScene], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(1);

    const first = factory.created[0]!;
    expect(controller.state.canPrevious).toBe(false);
    expect(controller.state.canReplay).toBe(true);
    // Reactions run once on entering the blueprint (the first pass) ...
    expect(first.updates).toBeGreaterThan(0);
    // ... and not again while the page sits idle without input.
    const idleUpdates = first.updates;
    await host.advance(3);
    expect(first.updates).toBe(idleUpdates);

    // Drag the slider to its maximum.
    const sliderBefore = first.slider;
    host.press([2, 0, 0]);
    host.release();
    await host.advance(1);
    expect(first.slider.get_value()).toBe(10);

    // Next: the construct pauses in slides mode.
    host.click("next");
    await host.advance(2);
    expect(controller.state.phaseKind).toBe("construct");
    expect(first.constructs).toBe(1);
    expect(host.visible.get("previous")).toBe(true);

    // Previous: rebuild the blueprint with the remembered input.  Rewinding
    // within a scene reuses its instance (the state is rebuilt from scratch).
    host.click("previous");
    await host.advance(2);
    expect(controller.state.phaseKind).toBe("blueprint");
    expect(first.slider).not.toBe(sliderBefore);
    expect(first.slider.get_value()).toBe(10);

    // Replay the blueprint: inputs are cleared back to the initial value.
    host.click("replay");
    await host.advance(2);
    expect(first.slider.get_value()).toBe(1);

    // Forward again: the construct replays (second run on this instance).
    host.click("next");
    await host.advance(2);
    expect(first.constructs).toBe(2);

    // Next from the last phase of scene 1 enters scene 2's blueprint.
    host.click("next");
    await host.advance(2);
    expect(controller.state.sceneIndex).toBe(1);
    expect(controller.state.phaseKind).toBe("blueprint");

    // Previous on the first page of scene 2 goes back to scene 1's last page.
    host.click("previous");
    await host.advance(2);
    expect(controller.state.sceneIndex).toBe(0);
    expect(controller.state.phaseKind).toBe("construct");

    // Forward returns to scene 2's blueprint.
    host.click("next");
    await host.advance(2);
    expect(controller.state.sceneIndex).toBe(1);
    expect(controller.state.phaseKind).toBe("blueprint");

    controller.abort();
    await host.advance(1);
    await run;
  });

  test("rewinding settles skipped pages: blueprint reactions and construct updaters run once", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const seen: number[] = [];
    const restored: number[] = [];
    let updaterRuns = 0;
    // Count only the work done while rewinding: the target blueprint stops the
    // recording before its own settle.  Without this a mobject from the first
    // page, still on screen, would also fire when the target page settles.
    let recording = false;

    class RewindScene extends InteractiveScene {
      slider!: Slider;

      override setup(): void {
        this.set_storyboard([
          [this.blueprint0, this.construct0],
          [this.blueprint1, this.construct1],
        ]);
      }

      blueprint0(): void {
        this.slider = new Slider({
          start: [-2, 0, 0],
          end: [2, 0, 0],
          value_range: [0, 10],
          init_value: 4,
        });
        const dot = new Circle(0.2);
        dot.add_reaction(() => {
          if (recording) seen.push(this.slider.get_value());
        });
        // Courseware mirrors control values into its own state; the restore on
        // a rewind must notify the listener (including on skipped pages).
        this.slider.on_input(() => {
          if (recording) restored.push(this.slider.get_value());
        });
        this.add(this.slider, dot);
      }

      construct0(): void {
        const dot = new Circle(0.2);
        dot.add_updater(() => {
          if (recording) updaterRuns += 1;
        });
        this.add(dot);
      }

      blueprint1(): void {
        recording = false;
      }
      construct1(): void {}
    }

    const controller = new ScenePresentation([RewindScene], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(1);

    // Move the slider away from its default so the restored value is checkable.
    host.press([2, 0, 0]);
    host.release();
    await host.advance(1);
    expect(controller.state.phaseIndex).toBe(0);

    host.click("next");
    await host.advance(2);
    host.click("next");
    await host.advance(2);
    host.click("next");
    await host.advance(2);
    expect(controller.state.phaseIndex).toBe(3);

    // "previous" from the last page rebuilds the scene and fast-forwards the
    // two phases before the target blueprint.  Those skipped pages must settle
    // like a live page: the blueprint reaction runs once (with the remembered
    // value) and the construct updater runs once.
    recording = true;
    host.click("previous");
    await host.advance(3);
    expect(controller.state.phaseIndex).toBe(2);
    expect(seen).toEqual([10]);
    expect(restored).toEqual([10]);
    expect(updaterRuns).toBe(1);

    controller.abort();
    await host.advance(1);
    await run;
  });

  test("previous replays the target construct from its start", async () => {
    const host = new FakeHost();
    const skips: boolean[] = [];
    const factory: Factory = {
      created: [],
      create: (sceneClass: SceneConstructor) => {
        const renderer = makeRenderer();
        const setSkip = renderer.set_skip_animations.bind(renderer);
        renderer.set_skip_animations = (skip: boolean): void => {
          skips.push(skip);
          setSkip(skip);
        };
        const scene = new sceneClass({ renderer, host });
        if (scene instanceof InteractiveScene) factory.created.push(scene);
        return scene;
      },
    };
    const counts = [0, 0, 0];
    class ThreeConstructs extends InteractiveScene {
      setup(): void {
        this.set_storyboard([
          [null, () => { counts[0] += 1; }],
          [null, () => { counts[1] += 1; }],
          [null, () => { counts[2] += 1; }],
        ]);
      }
    }
    const controller = new ScenePresentation([ThreeConstructs], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(2);
    host.click("next");
    await host.advance(2);
    host.click("next");
    await host.advance(2);
    expect(controller.state.phaseIndex).toBe(2);
    expect(counts).toEqual([1, 1, 1]);

    // Previous on c2 must replay c1 from its start (c1 runs normally, only c0
    // is fast-forwarded).
    skips.length = 0;
    host.click("previous");
    await host.advance(3);
    expect(controller.state.phaseIndex).toBe(1);
    expect(counts).toEqual([2, 2, 1]);
    expect(skips.filter(Boolean).length).toBe(1);

    controller.abort();
    await host.advance(1);
    await run;
  });

  test("slides controls stay live during playback: next skips, replay restarts", async () => {
    const host = new FakeHost();
    let release: (() => void) | null = null;
    let constructs = 0;
    let secondPage = 0;
    class SlowScene extends InteractiveScene {
      setup(): void {
        this.set_storyboard([
          [null, () => {
            constructs += 1;
            if (this.renderer?.skip_animations === true) return;
            return new Promise<void>((resolve) => {
              release = resolve;
            });
          }],
          [null, () => { secondPage += 1; }],
        ]);
      }
    }
    const factory = interactiveFactory(host);
    const controller = new ScenePresentation([SlowScene], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(2);

    // The first segment is still playing, yet the controls are available.
    expect(constructs).toBe(1);
    expect(host.visible.get("next")).toBe(true);
    expect(host.visible.get("replay")).toBe(true);

    // "next" during playback skips the rest of the segment and advances.
    host.click("next");
    await host.advance(1);
    expect(controller.state.phaseIndex).toBe(0);
    release?.();
    await host.advance(4);
    expect(secondPage).toBe(1);
    expect(controller.state.phaseIndex).toBe(1);

    // "replay" during playback restarts the segment from its beginning.
    host.click("previous");
    await host.advance(3);
    expect(controller.state.phaseIndex).toBe(0);
    const before = constructs;
    host.click("replay");
    await host.advance(1);
    release?.();
    await host.advance(4);
    expect(constructs).toBe(before + 1);
    expect(controller.state.phaseIndex).toBe(0);

    // Let the in-flight segment settle before aborting (in the browser the
    // scheduler cancellation unwinds a real animation; this fake phase waits
    // on a deferred the test owns).
    release?.();
    controller.abort();
    await host.advance(3);
    await run;
  });

  test("a trailing blueprint parks: no next, restart still rebuilds it", async () => {
    class ModelScene extends InteractiveScene {
      slider!: Slider;
      blueprint(): void {
        this.slider = new Slider({ start: [-2, 0, 0], end: [2, 0, 0], value_range: [0, 10] });
        this.add(this.slider);
      }
    }
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const controller = new ScenePresentation([ModelScene], {
      host,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(1);

    // A blueprint-only scene is a live model: no next and no finished state.
    expect(controller.state.phaseKind).toBe("blueprint");
    expect(controller.state.canNext).toBe(false);
    expect(host.visible.get("next")).toBe(false);
    host.click("next");
    await host.advance(2);
    expect(controller.state.done).toBe(false);
    const scene = factory.created[0] as ModelScene;
    expect(scene.mobjects.length).toBe(1);

    // The ignored "next" left the model live: interactions still work.
    host.press([2, 0, 0]);
    host.release();
    await host.advance(1);
    expect(scene.slider.get_value()).toBe(10);

    // Programmatic restart rebuilds the model from scratch.
    controller.restart();
    await host.advance(2);
    expect(factory.created.length).toBe(2);
    expect((factory.created[1] as ModelScene).slider.get_value()).toBe(0);

    controller.abort();
    await host.advance(1);
    await run;
  });

  test("slides: the last page parks instead of finishing on next", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const controller = new ScenePresentation([SliderScene], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(1);
    host.click("next");
    await host.advance(2);
    expect(controller.state.phaseKind).toBe("construct");
    expect(controller.state.canNext).toBe(false);
    expect(host.visible.get("next")).toBe(false);

    // "next" on the last page is a no-op: the run stays on the construct.
    host.click("next");
    await host.advance(2);
    expect(controller.state.done).toBe(false);
    expect(controller.state.phaseKind).toBe("construct");

    // The page's own controls still work: replay re-runs the construct.
    expect(controller.state.canReplay).toBe(true);
    host.click("replay");
    await host.advance(2);
    expect(factory.created[0]!.constructs).toBe(2);

    controller.abort();
    await host.advance(1);
    await run;
  });

  test("restart rebuilds from the first page", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const controller = new ScenePresentation([SliderScene], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(1);
    host.click("next");
    await host.advance(2);
    expect(controller.state.phaseKind).toBe("construct");

    controller.restart();
    await host.advance(2);
    expect(controller.state.sceneIndex).toBe(0);
    expect(controller.state.phaseKind).toBe("blueprint");
    // Restart rebuilds the scene from scratch (a fresh instance).
    expect(factory.created.length).toBe(2);
    expect(factory.created[1]!.slider.get_value()).toBe(1);

    controller.abort();
    await host.advance(1);
    await run;
  });

  test("headless hosts play every phase without pausing", async () => {
    const factory = interactiveFactory(new FakeHost());
    const controller = new ScenePresentation([SliderScene, SecondScene], {
      host: new NullInteractiveHost(),
      slidesMode: true,
      createScene: factory.create,
    });
    await controller.run();
    expect(controller.state.done).toBe(true);
    expect(factory.created.map((scene) => scene.constructs)).toEqual([1, 1]);
  });

  test("a plain Scene contributes a single construct page", async () => {
    let constructs = 0;
    class Plain extends Scene {
      override construct(): void {
        constructs += 1;
      }
    }
    const host = new FakeHost();
    const controller = new ScenePresentation([Plain], { host, createScene: (cls) => new cls({ renderer: makeRenderer(), host }) });
    await controller.run();
    expect(constructs).toBe(1);
    expect(controller.state.done).toBe(true);
  });
});

describe("ScenePresentation next_slide page breaks", () => {
  test("slides: next_slide splits one construct into pages", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const seen: string[] = [];
    class SplitConstruct extends InteractiveScene {
      async construct(): Promise<void> {
        seen.push("one");
        await this.next_slide();
        seen.push("two");
        await this.next_slide();
        seen.push("three");
      }
    }
    const controller = new ScenePresentation([SplitConstruct], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(2);

    // The first page pauses before "two" runs.
    expect(seen).toEqual(["one"]);
    expect(controller.state.phaseKind).toBe("construct");
    expect(controller.state.canNext).toBe(true);
    expect(host.visible.get("next")).toBe(true);

    host.click("next");
    await host.advance(2);
    expect(seen).toEqual(["one", "two"]);
    expect(controller.state.canPrevious).toBe(true);

    host.click("next");
    await host.advance(2);
    expect(seen).toEqual(["one", "two", "three"]);

    // The last page parks: a further "next" is a no-op.
    expect(controller.state.canNext).toBe(false);
    expect(host.visible.get("next")).toBe(false);
    host.click("next");
    await host.advance(2);
    expect(seen).toEqual(["one", "two", "three"]);

    controller.abort();
    await host.advance(1);
    await run;
  });

  test("slides: previous and replay walk the next_slide pages", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const seen: number[] = [];
    class SplitConstruct extends InteractiveScene {
      async construct(): Promise<void> {
        seen.push(1);
        await this.next_slide();
        seen.push(2);
        await this.next_slide();
        seen.push(3);
      }
    }
    const controller = new ScenePresentation([SplitConstruct], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(2);
    host.click("next");
    await host.advance(2);
    expect(seen).toEqual([1, 2]);

    // Previous goes back one segment (not one whole phase), rebuilding the
    // construct from its start and pausing at the first break again.
    host.click("previous");
    await host.advance(3);
    expect(seen).toEqual([1, 2, 1]);

    // Replay re-runs that same segment from its start too.
    host.click("replay");
    await host.advance(3);
    expect(seen).toEqual([1, 2, 1, 1]);

    // Walking forward resumes the suspended execution: segment 2, then 3.
    host.click("next");
    await host.advance(2);
    expect(seen).toEqual([1, 2, 1, 1, 2]);
    host.click("next");
    await host.advance(2);
    expect(seen).toEqual([1, 2, 1, 1, 2, 3]);

    controller.abort();
    await host.advance(1);
    await run;
  });

  test("slides: previous across a phase lands on its last next_slide page", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const seen: string[] = [];
    class TwoPhases extends InteractiveScene {
      override setup(): void {
        this.set_storyboard([
          [null, this.first],
          [null, this.second],
        ]);
      }

      async first(): Promise<void> {
        seen.push("a");
        await this.next_slide();
        seen.push("b");
        await this.next_slide();
        seen.push("c");
      }

      async second(): Promise<void> {
        seen.push("d");
      }
    }
    const controller = new ScenePresentation([TwoPhases], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(2);
    host.click("next");
    await host.advance(2);
    host.click("next");
    await host.advance(2);
    expect(seen).toEqual(["a", "b", "c"]);

    // Enter the second phase.
    host.click("next");
    await host.advance(2);
    expect(seen).toEqual(["a", "b", "c", "d"]);

    // Previous rebuilds the first phase and plays its last page ("c").  The
    // earlier pages still execute while fast-forwarding, so they append to
    // the log too; only the target page is drawn and paused on.
    host.click("previous");
    await host.advance(4);
    expect(seen).toEqual(["a", "b", "c", "d", "a", "b", "c"]);

    // One more previous goes to the middle page ("b"), fast-forwarding "a".
    host.click("previous");
    await host.advance(4);
    expect(seen).toEqual(["a", "b", "c", "d", "a", "b", "c", "a", "b"]);

    controller.abort();
    await host.advance(1);
    await run;
  });

  test("slides: a blueprint can split into interactive pages and remember inputs", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    class SplitBlueprint extends InteractiveScene {
      first!: Slider;
      second!: Slider;
      secondUpdates = 0;

      async blueprint(): Promise<void> {
        this.first = new Slider({
          start: [-2, 0, 0],
          end: [2, 0, 0],
          value_range: [0, 10],
          init_value: 1,
        });
        this.add(this.first);
        await this.next_slide();
        this.second = new Slider({
          start: [-2, -2, 0],
          end: [2, -2, 0],
          value_range: [0, 10],
          init_value: 5,
        });
        this.second.add_reaction(() => {
          this.secondUpdates += 1;
        });
        this.add(this.second);
      }
    }
    const controller = new ScenePresentation([SplitBlueprint], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(2);
    const scene = factory.created[0] as SplitBlueprint;
    expect(scene.mobjects.length).toBe(1);

    // Drag the first page's slider to its maximum before leaving.
    host.press([2, 0, 0]);
    host.release();
    await host.advance(1);
    expect(scene.first.get_value()).toBe(10);

    host.click("next");
    await host.advance(2);
    expect(scene.mobjects.length).toBe(2);
    expect(scene.second.get_value()).toBe(5);
    // A reaction registered after the break gets its first pass when the
    // resumed blueprint page settles.
    expect(scene.secondUpdates).toBeGreaterThan(0);

    // Previous returns to the first page with the remembered input.
    host.click("previous");
    await host.advance(3);
    expect(scene.mobjects.length).toBe(1);
    expect(scene.first.get_value()).toBe(10);

    // Replay drops the remembered input and shows the initial value.
    host.click("replay");
    await host.advance(3);
    expect(scene.first.get_value()).toBe(1);

    controller.abort();
    await host.advance(1);
    await run;
  });

  test("normal mode ignores next_slide", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const seen: string[] = [];
    class SplitConstruct extends InteractiveScene {
      async construct(): Promise<void> {
        seen.push("a");
        await this.next_slide();
        seen.push("b");
      }
    }
    const controller = new ScenePresentation([SplitConstruct], {
      host,
      createScene: factory.create,
    });
    await controller.run();
    expect(seen).toEqual(["a", "b"]);
    expect(controller.state.done).toBe(true);
  });

  test("headless slides mode plays every next_slide page", async () => {
    const factory = interactiveFactory(new FakeHost());
    const seen: string[] = [];
    class SplitConstruct extends InteractiveScene {
      async construct(): Promise<void> {
        seen.push("a");
        await this.next_slide();
        seen.push("b");
        await this.next_slide();
        seen.push("c");
      }
    }
    const controller = new ScenePresentation([SplitConstruct], {
      host: new NullInteractiveHost(),
      slidesMode: true,
      createScene: factory.create,
    });
    await controller.run();
    expect(seen).toEqual(["a", "b", "c"]);
    expect(controller.state.done).toBe(true);
  });

  test("slides: next during playback finishes the page and enters the next one", async () => {
    const host = new FakeHost();
    const factory = interactiveFactory(host);
    const seen: number[] = [];
    let release: (() => void) | null = null;
    class Slow extends InteractiveScene {
      async construct(): Promise<void> {
        seen.push(1);
        await new Promise<void>((resolve) => {
          release = resolve;
        });
        seen.push(2);
        await this.next_slide();
        seen.push(3);
        await this.next_slide();
        seen.push(4);
      }
    }
    class After extends InteractiveScene {
      construct(): void {
        seen.push(9);
      }
    }
    const controller = new ScenePresentation([Slow, After], {
      host,
      slidesMode: true,
      createScene: factory.create,
    });
    const run = controller.run();
    await host.advance(2);

    // The first page is still playing and the navigation controls are live
    // because a later phase exists.
    expect(seen).toEqual([1]);
    expect(host.visible.get("next")).toBe(true);

    host.click("next");
    await host.advance(1);
    release?.();
    await host.advance(3);

    // Page 0 finished, page 1 ("3") ran and paused; page 2 ("4") waits.
    expect(seen).toEqual([1, 2, 3]);

    host.click("next");
    await host.advance(3);
    expect(seen).toEqual([1, 2, 3, 4]);

    // The last page of the first phase pauses; another "next" enters the
    // following phase.
    host.click("next");
    await host.advance(3);
    expect(seen).toEqual([1, 2, 3, 4, 9]);

    controller.abort();
    await host.advance(1);
    await run;
  });
});

