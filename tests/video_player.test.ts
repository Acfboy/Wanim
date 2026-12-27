import { describe, expect, test } from "vitest";
import { VideoPlayer, VideoScheduler } from "../src/interactive/video.js";
import { InteractiveScene } from "../src/scene/interactive_scene.js";
import { Scene } from "../src/scene/scene.js";
import { Mobject } from "../src/mobject/mobject.js";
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

  test("a paused click that barely nudges a control snaps back instead of stalling", async () => {
    const loop = createManualFrameLoop();
    class BarelyNudged extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 5], init_value: 1 });
      circle = new Circle({ radius: 1 });
      override blueprint(): void {
        this.add(this.circle, this.slider);
      }
      override async construct(): Promise<void> {
        await this.play(new Create(this.circle, { run_time: 2 }));
      }
    }
    const player = new VideoPlayer(BarelyNudged, makeCanvas(), { ...loop.opts, autoplay: true });
    await player.ready;
    await loop.pumpUntil(() => player.currentTime >= 0.8);
    player.pause();
    const scene = (player as unknown as { scene: BarelyNudged }).scene;
    // The click lands one pixel away from the knob: a real but invisible edit.
    userSet(scene.slider as never, 1.001);
    await loop.pump(2);
    expect(player.get_user_input_records()).toHaveLength(1);

    player.play();
    await loop.pump(1);
    // No visible restore transition, and the value is back at the baseline.
    expect(player.state).toBe("playing");
    expect(scene.slider.get_value()).toBeCloseTo(1, 3);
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

    // Seek past recorded time to 1.05s (inside play 1) -> lands there and restores recorded edit.
    await player.seek(1.05, { autoplay: false });
    expect(player.state).toBe("paused");
    expect(Math.abs(player.currentTime - 1.05)).toBeLessThanOrEqual(0.5 / 30 + 1e-3);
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

    // Seek past the pause point lands at the requested position (~1.4s) without stopping on the pause.
    await player.seek(1.4, { autoplay: false });
    expect(player.state).toBe("paused");
    expect(Math.abs(player.currentTime - 1.4)).toBeLessThanOrEqual(0.5 / 30 + 1e-3);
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
    expect(Math.abs(player.currentTime - 1.4)).toBeLessThanOrEqual(0.5 / 30 + 1e-3);
    player.destroy();
  });

  test("seek lands at arbitrary mid-play and mid-wait positions (frame-accurate) and resumes", async () => {
    const loop = createManualFrameLoop();
    class MidSeekDemo extends InteractiveScene {
      override blueprint(): void {}
      override async construct(): Promise<void> {
        await this.play(new Create(new Circle(), { run_time: 2 }));
        await this.wait(1);
        await this.play(new Create(new Square(), { run_time: 1 }));
      }
    }
    const player = new VideoPlayer(MidSeekDemo, makeCanvas(), { ...loop.opts, autoplay: false });
    await player.ready;

    // Mid-play at 0.75s of a 2s Create -> partial circle, timeline paused at ~0.75s.
    await player.seek(0.75, { autoplay: false });
    expect(player.state).toBe("paused");
    expect(Math.abs(player.currentTime - 0.75)).toBeLessThanOrEqual(0.5 / 30 + 1e-3);
    const scene = (player as unknown as { scene: MidSeekDemo }).scene;
    const curves = scene.mobjects.find((m) => m.constructor.name === "Circle")!.get_num_curves();
    expect(curves).toBeGreaterThan(0);
    expect(curves).toBeLessThan(new Circle().get_num_curves() - 2);

    // Resume from mid-play -> advances beyond 0.75 and reaches end cleanly.
    player.play();
    await loop.pumpUntil(() => player.state === "ended", 400);
    expect(player.currentTime).toBeGreaterThan(3.9);

    // Mid static wait (2..3s range): seek to 2.4 -> stays paused inside wait.
    await player.seek(2.4, { autoplay: false });
    expect(player.state).toBe("paused");
    expect(Math.abs(player.currentTime - 2.4)).toBeLessThan(0.05);
    await loop.pump(20);
    expect(Math.abs(player.currentTime - 2.4)).toBeLessThan(0.05);
    player.destroy();
  });

  test("fps defaults to config.frame_rate under -qh (60fps timeline runs at 1x wall speed)", async () => {
    const loop = createManualFrameLoop(60);
    class FastQuality extends InteractiveScene {
      override blueprint(): void {}
      override async construct(): Promise<void> {
        await this.play(new Create(new Circle()), { run_time: 2 });
      }
    }
    const player = new VideoPlayer(FastQuality, makeCanvas(), {
      ...loop.opts,
      quality: "-qh",
      autoplay: true,
    });
    await player.ready;
    // Pump 60 wall frames of 16.67ms (~1.0s wall time) -> timeline should be ~1.0s, not ~2.0s.
    await loop.pump(60, 1000 / 60);
    expect(player.currentTime).toBeGreaterThan(0.85);
    expect(player.currentTime).toBeLessThan(1.15);
    player.destroy();
  });

  test("0.4s pause restore tween uses wall clock even on 60Hz rAF ticks", async () => {
    const loop = createManualFrameLoop(60);
    class SlowTweenCheck extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 10], init_value: 1 });
      override blueprint(): void {
        this.add(this.slider);
      }
      override async construct(): Promise<void> {
        await this.wait(2);
      }
    }
    const player = new VideoPlayer(SlowTweenCheck, makeCanvas(), { ...loop.opts, fps: 30, autoplay: true });
    await player.ready;
    await loop.pump(2, 1000 / 60);
    player.pause();
    const scene = (player as unknown as { scene: SlowTweenCheck }).scene;
    userSet(scene.slider as never, 7);
    await loop.pump(2, 1000 / 60);

    player.play();
    await loop.pumpUntil(() => player.state === "transition", 10);
    let ticks = 0;
    while (player.state === "transition" && ticks < 200) {
      await loop.pump(1, 1000 / 60);
      ticks += 1;
    }
    // 0.4s at 16.67ms per rAF tick should take ~24 ticks (not 12!).
    expect(ticks).toBeGreaterThanOrEqual(20);
    expect(ticks).toBeLessThanOrEqual(28);
    player.destroy();
  });

  test("dry-run never calls on_scene_ready and seek rebuilds detach pointer listeners cleanly", async () => {
    const loop = createManualFrameLoop();
    let activeHandlers = 0;
    class CountingHost extends NullInteractiveHost {
      override readonly live = true;
      override onPointer(handlers: unknown): () => void {
        void handlers;
        activeHandlers += 1;
        return () => { activeHandlers -= 1; };
      }
      override nextFrame(): Promise<void> { return new Promise(() => {}); }
    }
    const host = new CountingHost();
    let readyCount = 0;
    class ListenerDemo extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 1], init_value: 0.5 });
      override blueprint(): void { this.add(this.slider); }
      override async construct(): Promise<void> { await this.play(new Create(new Circle()), { run_time: 1 }); }
    }
    const player = new VideoPlayer(ListenerDemo, makeCanvas(), {
      ...loop.opts,
      host: host as never,
      autoplay: false,
      on_scene_ready: () => { readyCount += 1; },
    });
    await player.ready;
    expect(activeHandlers).toBe(1); // dry-run attached zero host listeners
    expect(readyCount).toBe(1);     // only the live/seek scene triggered on_scene_ready
    for (let i = 0; i < 8; i += 1) {
      await player.seek(i * 0.1, { autoplay: false });
    }
    expect(activeHandlers).toBe(1); // no leaked listeners from previous scenes
    player.destroy();
    expect(activeHandlers).toBe(0);
  });

  test("pauseId matches timeline.pauses ordinal after seeking past an earlier self.pause()", async () => {
    const loop = createManualFrameLoop();
    class TwoPauses extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 1], init_value: 0.2 });
      override blueprint(): void { this.add(this.slider); }
      override async construct(): Promise<void> {
        await this.wait(1);
        await this.pause(); // pauseId 1 at t=1
        await this.wait(1);
        await this.pause(); // pauseId 2 at t=2
        await this.wait(0.5);
      }
    }
    const player = new VideoPlayer(TwoPauses, makeCanvas(), { ...loop.opts, autoplay: false });
    const tl = await player.ready;
    expect(tl.pauses.map((p) => p.pauseId)).toEqual([1, 2]);
    // Seek to 1.5 (past pause 1) then play -> must hit pause 2 with pauseId = 2.
    await player.seek(1.5, { autoplay: false });
    player.play();
    await loop.pumpUntil(() => player.state === "speaker-pause", 100);
    const scene = (player as unknown as { scene: TwoPauses }).scene;
    userSet(scene.slider as never, 0.8);
    const records = player.get_user_input_records();
    expect(records[records.length - 1]!.pauseId).toBe(2);
    player.destroy();
  });

  test("Proxy set trap forwards field writes and live reaction errors propagate via apply_reactions(map)", async () => {
    const loop = createManualFrameLoop();
    let throwInReaction = false;
    class ProxyTest extends InteractiveScene {
      override blueprint(): void {}
      override async construct(): Promise<void> {
        await this.wait(1);
      }
    }
    const player = new VideoPlayer(ProxyTest, makeCanvas(), { ...loop.opts, autoplay: true });
    await player.ready;
    const scene = (player as unknown as { scene: InteractiveScene }).scene;
    const circle = new Circle({ radius: 1 });
    scene.add(circle);
    circle.add_reaction((m) => {
      (m as unknown as Record<string, unknown>)["customTag"] = 42;
      if (throwInReaction) throw new Error("reaction boom");
    });
    const anim = new Create(circle, { run_time: 2 });
    anim.begin();
    const map = new Map<Mobject, Mobject[]>();
    for (const pair of anim.get_all_families_zipped()) map.set(pair[0]!, pair.slice(1));
    scene.apply_reactions(map);
    expect((anim.starting_mobject as unknown as Record<string, unknown>)["customTag"]).toBe(42);
    expect((circle as unknown as Record<string, unknown>)["customTag"]).toBe(42);
    throwInReaction = true;
    expect(() => scene.apply_reactions(map)).toThrow("reaction boom");
    player.destroy();
  });

  test("seek cancellation does not enter user try/catch around self.play or self.pause", async () => {
    const loop = createManualFrameLoop();
    const instances: Array<{ caught: boolean }> = [];
    class TryCatchScene extends InteractiveScene {
      caught = false;
      constructor(...args: unknown[]) {
        super(...(args as []));
        instances.push(this);
      }
      override blueprint(): void {}
      override async construct(): Promise<void> {
        try {
          await this.play(new Create(new Circle()), { run_time: 1 });
          await this.pause();
          await this.play(new Create(new Square()), { run_time: 1 });
        } catch {
          this.caught = true;
        }
      }
    }
    const player = new VideoPlayer(TryCatchScene, makeCanvas(), { ...loop.opts, autoplay: true });
    await player.ready;
    await loop.pump(5);
    await player.seek(1.4, { autoplay: false });
    await player.seek(0.2, { autoplay: false });
    await loop.pump(5);
    expect(instances.some((i) => i.caught)).toBe(false);
    expect(player.state).toBe("paused");
    player.destroy();
  });

  test("static probeTimeline returns identical timeline and initial_timeline skips dry-run", async () => {
    const loop = createManualFrameLoop();
    let constructRuns = 0;
    class ProbeCached extends InteractiveScene {
      override blueprint(): void {}
      override async construct(): Promise<void> {
        constructRuns += 1;
        await this.play(new Create(new Circle()), { run_time: 1.5 });
      }
    }
    const probed = await VideoPlayer.probeTimeline(ProbeCached, { canvas: makeCanvas() });
    expect(probed.duration).toBeCloseTo(1.5, 3);
    constructRuns = 0;
    const player = new VideoPlayer(ProbeCached, makeCanvas(), {
      ...loop.opts,
      autoplay: false,
      initial_timeline: probed,
    });
    await player.ready;
    expect(player.timeline).toBe(probed);
    expect(constructRuns).toBe(1); // only seek's construct, no second dry-run construct
    player.destroy();
  });

  test("outside video mode self.pause(null) still throws ValueError", () => {
    const s = new Scene();
    expect(() => s.pause(null)).toThrow();
    s.video = null;
    expect(() => s.pause(null)).toThrow();
  });

  test("VideoScheduler reports real inter-frame dt without carry-over double counting", async () => {
    let nowMs = 0;
    const rafQueue: Array<(t: number) => void> = [];
    const scheduler = new VideoScheduler(30, {
      now: () => nowMs,
      wait_for_frame: (cb) => {
        rafQueue.push(cb);
      },
    });
    scheduler.reanchor();
    // Background rAF driver ticking every 50 ms (slower than the 33.3 ms tick).
    let driving = true;
    const driver = (async () => {
      while (driving) {
        await new Promise((r) => setTimeout(r, 1));
        nowMs += 50;
        const batch = rafQueue.splice(0);
        for (const cb of batch) cb(nowMs);
      }
    })();
    // Each logical frame actually takes 50 ms of wall time (slower than 33.3 ms).
    // Old code measured elapsed since the pacing boundary and double-counted
    // the carry-over, inflating later frames to ~80+ ms.
    const dts: number[] = [];
    for (let i = 0; i < 12; i += 1) {
      const p = scheduler.next_frame();
      await p;
      dts.push(scheduler.last_frame_dt);
    }
    driving = false;
    await driver;
    scheduler.cancel();
    for (const dt of dts) expect(dt).toBeCloseTo(0.05, 2);
  });

  test("timeline clock tracks each rendered frame and never pins at a play end early", async () => {
    // 50 ms per delivered frame while timeline fps is 30.
    const loop = createManualFrameLoop(30);
    class SlowFrames extends InteractiveScene {
      circle = new Circle({ radius: 1 });
      override blueprint(): void {
        this.add(this.circle);
      }
      override async construct(): Promise<void> {
        await this.play(new Create(this.circle), { run_time: 1.8 });
        await this.wait(2.8);
      }
    }
    const player = new VideoPlayer(SlowFrames, makeCanvas(), { ...loop.opts, autoplay: false });
    await player.ready;
    const seen: Array<{ t: number; playT: number }> = [];
    let watch = false;
    await player.seek(0, { autoplay: false });
    const sceneObj = player.scene as unknown as {
      video: { hooks: { on_play_frame: (s: unknown, t: number, d: number) => void } };
    };
    const origFrame = sceneObj.video.hooks.on_play_frame.bind(sceneObj.video.hooks);
    sceneObj.video.hooks.on_play_frame = (s: unknown, t: number, d: number) => {
      const r = origFrame(s, t, d);
      if (watch) seen.push({ t, playT: player.currentTime });
      return r;
    };
    watch = true;
    player.play();
    // Drive until timeline time passes into the wait (past 1.8s).
    for (let i = 0; i < 200 && player.currentTime < 2.0; i += 1) {
      await loop.pump(1, 50);
    }
    watch = false;
    player.pause();
    player.destroy();

    // During the 1.8 s play, every recorded frame must advance currentTime with
    // the animation's own t rather than pinning at 1.8 ahead of time.
    const playFrames = seen.filter((x) => x.t <= 1.8);
    expect(playFrames.length).toBeGreaterThan(40);
    for (const f of playFrames) {
      expect(Math.abs(f.playT - f.t)).toBeLessThan(1e-6);
    }
    // And it never sits still on 1.8 s while play frames remain.
    const atEndEarly = playFrames.slice(0, -2).filter((f) => f.playT >= 1.8);
    expect(atEndEarly).toHaveLength(0);
  });

  test("export_mode ignores recorded inputs, steps deterministically and holds speaker pauses without blocking", async () => {
    const loop = createManualFrameLoop(30);
    let pausedAt: Array<{ pauseId: number; time: number }> = [];
    class ExportDemo extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 10], init_value: 1 });
      circle = new Circle({ radius: 1 });
      override blueprint(): void {
        this.add(this.circle, this.slider);
      }
      override async construct(): Promise<void> {
        await this.play(new Create(this.circle, { run_time: 1 }));
        await this.pause();
        await this.play(new Create(new Square(), { run_time: 1 }));
      }
    }
    const player = new VideoPlayer(ExportDemo, makeCanvas(), {
      ...loop.opts,
      export_mode: true,
      fps: 30,
      initial_records: [{ seq: 1, timelineTime: 0, pauseId: null, controlIndex: 0, value: 9 }],
      autoplay: false,
      on_export_speaker_pause: (info) => {
        pausedAt.push(info);
      },
    });
    const tl = await player.ready;
    await player.seek(0, { autoplay: true });
    // Pump until ended; no speaker-pause state should ever block export.
    for (let i = 0; i < 200 && player.state !== "ended"; i += 1) {
      await loop.pump(1, 1000); // wall-clock jump must NOT advance logical time
    }
    expect(player.state).toBe("ended");
    expect(pausedAt).toHaveLength(1);
    expect(pausedAt[0]!.time).toBeCloseTo(1, 2);
    expect(player.currentTime).toBeCloseTo(tl.duration, 4);
    expect(player.get_user_input_records()).toEqual([]);
    player.destroy();
  });

  test("inspect_scene, get_controls and simulate_input drive reactions and record paused edits", async () => {
    const loop = createManualFrameLoop(30);
    class ReactionDemo extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 10], init_value: 1 });
      dot = new Circle({ radius: 0.2 });
      override blueprint(): void {
        this.add(this.dot, this.slider);
        (this as unknown as { add_reaction: (fn: () => void) => void }).add_reaction(() => {
          this.dot.move_to([Number(this.slider.get_value()) - 5, 0, 0]);
        });
      }
    }
    class PauseDemo extends InteractiveScene {
      slider = new Slider({ start: [-3, -2, 0], end: [3, -2, 0], value_range: [0, 10], init_value: 1 });
      dot = new Circle({ radius: 0.2 });
      override blueprint(): void {
        this.add(this.dot, this.slider);
        (this as unknown as { add_reaction: (fn: () => void) => void }).add_reaction(() => {
          this.dot.move_to([Number(this.slider.get_value()) - 5, 0, 0]);
        });
      }
      override async construct(): Promise<void> {
        await this.wait(0.5);
        await this.pause();
        await this.wait(1);
      }
    }
    const player = new VideoPlayer(PauseDemo, makeCanvas(), {
      ...loop.opts,
      autoplay: false,
    });
    const tl = await player.ready;
    void tl;
    await player.seek(0, { autoplay: false });
    player.play();
    await loop.pumpUntil(() => player.state === "speaker-pause", 200);
    expect(player.state).toBe("speaker-pause");
    const controls = player.get_controls();
    expect(controls).toHaveLength(1);
    expect(controls[0]!.value).toBe(1);
    expect(controls[0]!.valueRange).toEqual([0, 10]);
    expect(controls[0]!.enabled).toBe(true);

    await player.simulate_input({ controlIndex: 0, value: 7 });
    expect(player.get_controls()[0]!.value).toBe(7);
    expect(player.get_user_input_records()).toHaveLength(1);
    expect(player.get_user_input_records()[0]!.value).toBe(7);

    const mobs = player.inspect_scene();
    expect(mobs.some((m) => m.isControl && m.controlIndex === 0)).toBe(true);
    expect(mobs.some((m) => m.bbox !== null)).toBe(true);
    player.destroy();
  });
});

describe("stop_at_pause", () => {
  test("seek with stop_at_pause lands in speaker-pause even before first play", async () => {
    const loop = createManualFrameLoop(30);
    class PDemo extends InteractiveScene {
      override async construct(): Promise<void> {
        await this.pause();
        await this.wait(0.8);
        await this.play(new Create(new Circle()), { run_time: 0.5 });
      }
    }
    const player = new VideoPlayer(PDemo, makeCanvas(), { ...loop.opts, autoplay: false });
    await player.ready;
    const seekP = player.seek(0, { autoplay: true, stop_at_pause: true } as never);
    for (let i = 0; i < 20 && player.state !== "speaker-pause"; i += 1) await loop.pump(1, 33);
    await seekP;
    expect(player.state).toBe("speaker-pause");
    player.play();
    for (let i = 0; i < 60 && player.state !== "ended"; i += 1) await loop.pump(1, 33);
    expect(player.state).toBe("ended");
    player.destroy();
  });
});
