import { describe, expect, test } from "vitest";
import { VideoPlayer } from "../src/interactive/video.js";
import { InteractiveScene } from "../src/scene/interactive_scene.js";
import { Slider, DraggablePoint } from "../src/interactive/controls.js";
import { Circle } from "../src/mobject/geometry/arc.js";
import { Square } from "../src/mobject/geometry/polygram.js";
import { Create } from "../src/animation/creation.js";
import { Transform } from "../src/animation/transform.js";
import { RIGHT, UP } from "../src/constants.js";
import { NullInteractiveHost, type InteractiveHost } from "../src/interactive/host.js";

function mockContext(): CanvasRenderingContext2D {
  const noop = (): void => {};
  return {
    setTransform: noop,
    transform: noop,
    translate: noop,
    scale: noop,
    rotate: noop,
    save: noop,
    restore: noop,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineJoin: "round",
    lineCap: "round",
    globalAlpha: 1,
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
    beginPath: noop,
    closePath: noop,
    moveTo: noop,
    lineTo: noop,
    quadraticCurveTo: noop,
    bezierCurveTo: noop,
    arc: noop,
    rect: noop,
    clearRect: noop,
    fillRect: noop,
    strokeRect: noop,
    clip: noop,
    fill: noop,
    stroke: noop,
    fillText: noop,
    strokeText: noop,
    drawImage: noop,
    measureText: () => ({ width: 10 }),
    createLinearGradient: () => ({ addColorStop: noop }),
    createPattern: () => null,
    getImageData: () => ({ data: new Uint8ClampedArray(4) }),
  } as unknown as CanvasRenderingContext2D;
}

function makeCanvas(): HTMLCanvasElement {
  const ctx = mockContext();
  return {
    width: 1280,
    height: 720,
    style: {} as CSSStyleDeclaration,
    getContext: () => ctx,
  } as unknown as HTMLCanvasElement;
}

class TestHost extends NullInteractiveHost {
  override readonly live = true;
  override nextFrame(): Promise<void> {
    return new Promise(() => {});
  }
}

function createManualFrameLoop(fps = 30) {
  let nowMs = 0;
  const errors: unknown[] = [];
  const rafQueue: Array<() => void> = [];
  const host = new TestHost();
  const opts = {
    host: host as InteractiveHost,
    now: () => nowMs,
    on_error: (err: unknown) => {
      errors.push(err);
      console.error("VideoPlayer error:", err);
    },
    frameSchedulerOptions: {
      fps,
      now: () => nowMs,
      wait_for_frame: (cb: (t: number) => void) => {
        rafQueue.push(() => cb(nowMs));
      },
    },
  };
  const pump = async (frames = 1, stepMs = 1000 / fps): Promise<void> => {
    for (let i = 0; i < frames; i += 1) {
      nowMs += stepMs;
      const batch = rafQueue.splice(0);
      for (const cb of batch) cb();
      // Flush microtasks (and chained continuations) thoroughly.
      await new Promise((r) => setTimeout(r, 0));
      await Promise.resolve();
    }
  };
  const pumpUntil = async (pred: () => boolean, maxFrames = 400, stepMs = 1000 / fps): Promise<void> => {
    for (let i = 0; i < maxFrames; i += 1) {
      if (pred()) return;
      await pump(1, stepMs);
    }
    if (!pred()) throw new Error(`pumpUntil timed out; errors=${JSON.stringify(errors.map(String))}`);
  };
  const pendingCount = (): number => rafQueue.length;
  return { opts, pump, pumpUntil, pendingCount, now: () => nowMs, errors };
}

/** Simulate a real user Slider gesture through on_press (fires on_input). */
function userSet(control: { on_press(p: number[], ctx: unknown): unknown; value_range?: number[]; path?: { get_start(): unknown; get_end(): unknown } }, value: number): void {
  const path = control.path!;
  const start = Array.from(path.get_start() as ArrayLike<number>);
  const end = Array.from(path.get_end() as ArrayLike<number>);
  const [lo, hi] = control.value_range!;
  const t = Math.max(0, Math.min(1, (value - lo) / (hi - lo)));
  const pt = [start[0]! + (end[0]! - start[0]!) * t, start[1]! + (end[1]! - start[1]!) * t, 0];
  control.on_press(pt, {});
}

describe("VideoPlayer", () => {
  test("dry-run reports total duration, play markers, speaker pauses and subcaptions", async () => {
    const loop = createManualFrameLoop();
    class TimelineDemo extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 10], init_value: 1 });
      override async blueprint(): Promise<void> {
        this.add(this.slider);
        this.slider.add_reaction(() => {});
        await this.play(this.slider.animate.set_value(2), { run_time: 1 });
      }
      override async construct(): Promise<void> {
        const c = new Circle({ radius: 1 });
        this.add(c);
        await this.play(new Create(c, { run_time: 2 }), { run_time: 2, subcaption: "circle" });
        await this.wait(1);
        await this.pause();
        await this.play(new Create(new Square(), { run_time: 0.5 }), { run_time: 0.5 });
      }
    }
    const player = new VideoPlayer(TimelineDemo, makeCanvas(), {
      ...loop.opts,
      autoplay: false,
    });
    const timeline = await player.ready;
    expect(timeline.plays.length).toBe(4);
    expect(timeline.plays[0]!.phaseKind).toBe("blueprint");
    expect(timeline.plays[0]!.start).toBeCloseTo(0, 6);
    expect(timeline.plays[0]!.duration).toBeCloseTo(1, 6);
    expect(timeline.plays[1]!.phaseKind).toBe("construct");
    expect(timeline.plays[1]!.start).toBeCloseTo(1, 6);
    expect(timeline.plays[2]!.kind).toBe("wait");
    expect(timeline.plays[2]!.start).toBeCloseTo(3, 6);
    expect(timeline.plays[3]!.start).toBeCloseTo(4, 6);
    expect(timeline.duration).toBeCloseTo(4.5, 5);
    expect(timeline.pauses).toEqual([{ pauseId: 1, time: 4 }]);
    expect(timeline.subcaptions.some((s) => s.content === "circle" && Math.abs(s.start - 1) < 0.05)).toBe(true);
    expect(player.state).toBe("paused");
    player.destroy();
  });

  test("external pause freezes a half-drawn Create and play resumes cleanly", async () => {
    const loop = createManualFrameLoop();
    class HalfDraw extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 5], init_value: 1 });
      circle = new Circle({ radius: 1 });
      override blueprint(): void {
        this.circle.add_reaction((m) => m.set_width(this.slider.get_value() as number));
        this.add(this.circle, this.slider);
      }
      override async construct(): Promise<void> {
        await this.play(new Create(this.circle, { run_time: 2 }));
      }
    }
    const player = new VideoPlayer(HalfDraw, makeCanvas(), { ...loop.opts, autoplay: true });
    await player.ready;
    await loop.pumpUntil(() => player.currentTime >= 0.8);
    player.pause();
    expect(player.state).toBe("paused");
    const pausedTime = player.currentTime;
    const scene = (player as unknown as { scene: HalfDraw }).scene;
    const partialCurves = scene.circle.get_num_curves();
    expect(partialCurves).toBeGreaterThan(1);
    await loop.pump(20);
    expect(player.currentTime).toBe(pausedTime);
    expect(scene.circle.get_num_curves()).toBe(partialCurves);

    // Edit while paused: reaction runs and changes both live partial shape and
    // the animation's full-circle reference target.
    const sceneForRefs = scene as unknown as { animations: Array<{ starting_mobject: Circle }> };
    userSet(scene.slider as never, 3);
    await loop.pump(2);
    expect(sceneForRefs.animations[0]!.starting_mobject.width).toBeCloseTo(3, 1);

    // Default preserve_pause_input = false -> restore transition back to baseline 1.
    player.play();
    await loop.pumpUntil(() => player.state === "transition");
    await loop.pumpUntil(() => player.state === "playing" || player.state === "ended", 100);
    expect(scene.slider.get_value()).toBeCloseTo(1, 1);
    await loop.pumpUntil(() => player.state === "ended", 100);
    // Full circle after resume was rebuilt from baseline width (slider = 1).
    expect(scene.circle.width).toBeCloseTo(1, 1);
    player.destroy();
  });

  test("preserve_pause_input=true keeps paused edits and seeks bring recorded edits back", async () => {
    const loop = createManualFrameLoop();
    let externalKv = -99;
    const messages: Array<{ key: unknown; timelineTime: number }> = [];
    class KeepEdits extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 10], init_value: 2 });
      readBack: unknown = null;
      override blueprint(): void {
        this.add(this.slider);
      }
      override async construct(): Promise<void> {
        const c = new Circle();
        const sq = new Square();
        await this.play(new Transform(c, sq, { run_time: 1 }), { run_time: 1 });
        await this.play(new Create(new Circle({ radius: 0.5 }), { run_time: 1 }), { run_time: 1 });
        this.readBack = this.get_kv("answer", -1);
        this.post_message("stage", 1);
        await this.play(new Create(new Square({ side_length: 2 }), { run_time: 1 }), { run_time: 1 });
      }
    }
    const player = new VideoPlayer(KeepEdits, makeCanvas(), {
      ...loop.opts,
      autoplay: false,
      get_kv: (key, def) => (key === "answer" ? externalKv : def),
      on_message: (m) => messages.push({ key: m.key, timelineTime: m.timelineTime }),
    });
    await player.ready;
    const scene = (player as unknown as { scene: KeepEdits; preserve_pause_input?: boolean }).scene;
    (scene as unknown as { preserve_pause_input?: boolean }).preserve_pause_input = true;
    expect(scene.readBack).toBe(null);
    expect(messages.length).toBe(0); // post_message sits after play 1, not reached yet; dry-run suppressed
    userSet(scene.slider as never, 7.5);
    await loop.pump(2);
    player.pause();
    const records = player.get_user_input_records();
    expect(records.length).toBeGreaterThan(0);
    expect(records[records.length - 1]!.value).toBeCloseTo(7.5, 5);

    // Seek past recorded time to play 1 start -> recorded slider edit restored.
    await player.seek(1.05, { autoplay: false });
    expect(player.state).toBe("paused");
    expect(player.currentTime).toBeCloseTo(1, 4);
    const scene2 = (player as unknown as { scene: KeepEdits }).scene;
    expect(scene2.slider.get_value()).toBeCloseTo(7.5, 4);
    expect(player.controls_enabled).toBe(true);
    // Playback after seek runs the code between play 1 and play 2: get_kv + post_message.
    externalKv = 42;
    player.play();
    await loop.pumpUntil(() => player.state === "ended", 200);
    expect(messages.filter((m) => m.key === "stage").length).toBe(1);
    expect(scene2.readBack).toBe(42);
    player.destroy();
  });

  test("self.pause() speaker pause halts playback until play() and seek skips pause points", async () => {
    const loop = createManualFrameLoop();
    class SpeakerPauseDemo extends InteractiveScene {
      override blueprint(): void {}
      override async construct(): Promise<void> {
        await this.play(new Create(new Circle()), { run_time: 1 });
        await this.pause();
        await this.play(new Create(new Square()), { run_time: 1 });
      }
    }
    const player = new VideoPlayer(SpeakerPauseDemo, makeCanvas(), { ...loop.opts, autoplay: true });
    await player.ready;
    await loop.pumpUntil(() => player.state === "speaker-pause", 200);
    expect(player.currentTime).toBeCloseTo(1, 2);
    await loop.pump(30);
    expect(player.state).toBe("speaker-pause");
    expect(player.currentTime).toBeCloseTo(1, 2);
    player.play();
    await loop.pumpUntil(() => player.state === "ended", 200);
    expect(player.currentTime).toBeCloseTo(2, 1);

    // Seek past the pause point lands at the play containing that timestamp.
    await player.seek(1.4, { autoplay: false });
    expect(player.state).toBe("paused");
    expect(player.currentTime).toBeCloseTo(1, 4);
    player.play();
    await loop.pumpUntil(() => player.state === "ended", 200);
    player.destroy();
  });

  test("construct playback locks controls while blueprint playback allows them", async () => {
    const loop = createManualFrameLoop();
    class LockCheck extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 1], init_value: 0.5 });
      override async blueprint(): Promise<void> {
        this.add(this.slider);
        await this.play(new Create(new Circle()), { run_time: 2 });
      }
      override async construct(): Promise<void> {
        await this.play(new Create(new Square()), { run_time: 2 });
      }
    }
    const player = new VideoPlayer(LockCheck, makeCanvas(), { ...loop.opts, autoplay: true });
    await player.ready;
    await loop.pump(2);
    expect(player.currentTime).toBeLessThan(2);
    expect(player.controls_enabled).toBe(true); // blueprint playing
    await loop.pumpUntil(() => player.currentTime >= 2.2, 200);
    expect(player.controls_enabled).toBe(false); // construct playing
    player.pause();
    expect(player.controls_enabled).toBe(true); // paused in construct
    player.destroy();
  });

  test("running code set_value restores deviation first and applies set_value after restore", async () => {
    const loop = createManualFrameLoop();
    let codeSetS2: ((v: number) => void) | null = null;
    class RunningEdit extends InteractiveScene {
      s1 = new Slider({ start: [-3, -2, 0], end: [0, -2, 0], value_range: [0, 10], init_value: 1 });
      s2 = new Slider({ start: [1, -2, 0], end: [4, -2, 0], value_range: [0, 10], init_value: 2 });
      override blueprint(): void {
        this.add(this.s1, this.s2);
        codeSetS2 = (v: number) => { this.s2.set_value(v); };
      }
      override async construct(): Promise<void> {
        await this.wait(3);
      }
    }
    const player = new VideoPlayer(RunningEdit, makeCanvas(), { ...loop.opts, autoplay: true });
    await player.ready;
    const scene = (player as unknown as { scene: RunningEdit }).scene;

    // Small deviation (0.4 / 10 = 0.04 < 0.1) -> code set_value applies immediately.
    userSet(scene.s1 as never, 1.4);
    codeSetS2!(8);
    await loop.pump(1);
    expect(player.state).toBe("playing");
    expect(scene.s1.get_value()).toBeCloseTo(1.4, 3);
    expect(scene.s2.get_value()).toBe(8);

    // Large deviation (9 - 1) / 10 = 0.8 -> set_value is deferred until AFTER restore.
    userSet(scene.s1 as never, 9);
    codeSetS2!(4);
    // set_value(4) must NOT have run yet; restore runs toward pre-set expected (s1=1, s2=8).
    expect(scene.s2.get_value()).toBe(8);
    await loop.pumpUntil(() => player.state === "transition", 10);
    await loop.pumpUntil(() => player.state === "playing" && scene.s2.get_value() === 4, 100);
    expect(scene.s1.get_value()).toBeCloseTo(1, 2); // pulled back to pre-set expected
    expect(scene.s2.get_value()).toBe(4);            // then code set_value applied
    player.destroy();
  });

  test("seek aborts a scene containing self.pause() without stale constructs hijacking state", async () => {
    const loop = createManualFrameLoop();
    class StalePauseDemo extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 1], init_value: 0.5 });
      override blueprint(): void {
        this.add(this.slider);
      }
      override async construct(): Promise<void> {
        await this.play(new Create(new Circle()), { run_time: 1 });
        await this.pause();
        await this.play(new Create(new Square()), { run_time: 1 });
      }
    }
    const player = new VideoPlayer(StalePauseDemo, makeCanvas(), { ...loop.opts, autoplay: false });
    await player.ready;
    expect(player.state).toBe("paused");
    // Repeatedly seek back and forth across a scene containing self.pause().
    // Each seek cancels a construct that may still unwind to self.pause().
    await player.seek(1.4, { autoplay: false });
    await player.seek(0, { autoplay: false });
    await player.seek(1.4, { autoplay: false });
    await player.pause();
    await loop.pump(30);
    await new Promise((r) => setTimeout(r, 20));
    expect(player.state).toBe("paused");
    expect(player.currentTime).toBeCloseTo(1, 3);
    player.destroy();
  });
});
