/**
 * Video mode for wanim scenes: a controllable timeline over `play`/`wait`
 * segments with external pause/seek/play control and interactive pausing.
 *
 * Responsibilities:
 *  - `timeline`: total logical duration (seconds) plus every `play`/`wait`
 *    segment's start and duration (`PlayMarker`), `self.pause()` speaker-pause
 *    markers and subcaptions;
 *  - transport: `play()`, `pause()`, `seek(time)` to any timeline position
 *    (landing at frame precision; near-play-start snapping is owned by the
 *    host's progress bar), keeping the underlying `construct` alive so Play
 *    continues seamlessly from the landing point;
 *  - pause interaction: while paused (transport pause or `self.pause()`), user
 *    control edits re-run reactions and redraw without advancing the timeline.
 *    Whether to keep them on resume is controlled by Python via the class
 *    attribute `PRESERVE_PAUSE_INPUT = True` (default False: smooth restore over
 *    `PAUSE_RESTORE_DURATION` before playing). Only paused edits are recorded
 *    for replay on seek;
 *  - running edits during `blueprint` playback re-run reactions (not replayed).
 *    A code `control.set_value(v)` during playback checks deviation BEFORE
 *    applying `v`; if deviation exceeds `RUNNING_DEVIATION_THRESHOLD` the
 *    parameters smooth-restore to expected values over `RUNNING_RESTORE_DURATION`
 *    first and only then execute `set_value` (so that specific `set_value` takes
 *    effect after the restore tween; subsequent `self.play` calls await it);
 *  - cross-scene bridging: `get_user_input_records()` /
 *    `set_user_input_records()`, `post_message` timestamps via `on_message`
 *    (emitted also during seek fast-forward prefixes; hosts dedupe repeated
 *    seek replays by `(scene, localTime, key, value)`), and `get_kv` backed by
 *    the host's synchronous `get_kv` callback.
 *
 * The player only knows ONE scene's timeline. Multi-scene sequencing ("幕") is
 * owned entirely by the outer host application.
 */
import type { Animation } from "../animation/animation.js";
import { apply_quality, construct_scene, default_camera_class, type SceneConstructor } from "../renderer/scene_runner.js";
import { CanvasSceneRenderer } from "../renderer/canvas_renderer.js";
import { backgroundCss } from "../renderer/canvas.js";
import { config } from "../_config/utils.js";
import { Camera } from "../camera/camera.js";
import type { Mobject } from "../mobject/mobject.js";
import { Scene, type SceneVideoHooks, type SceneVideoRuntime } from "../scene/scene.js";
import type { InteractiveScene } from "../scene/interactive_scene.js";
import { NullInteractiveHost, type InteractiveHost } from "./host.js";
import { DomInteractiveHost } from "./dom_host.js";
import { describeSceneMobjects, mobjectScreenBox, type SceneMobjectInfo, type VideoControlInfo } from "./inspect.js";
export type { SceneMobjectInfo, VideoControlInfo } from "./inspect.js";
import {
  normalize_presentation_theme,
  prefers_dark_colour_scheme,
  resolve_presentation_theme,
  type PresentationThemePreference,
} from "./config.js";
import type { RenderScheduler, FrameSchedulerOptions } from "../utils/scheduler.js";
import { is_thenable } from "../utils/scheduler.js";

/** Hardcoded timing/threshold rules for video mode (seconds). */
export const PAUSE_RESTORE_DURATION = 0.4;
export const RUNNING_DEVIATION_THRESHOLD = 0.1;
/**
 * Paused edits below this normalized deviation are snapped back instantly
 * instead of running the visible restore tween: a plain click can nudge a
 * slider by a pixel, and stalling playback for that is not worth it.
 */
export const PAUSE_RESTORE_SNAP_THRESHOLD = 0.01;
export const RUNNING_RESTORE_DURATION = 0.4;

export type VideoPlayerState =
  | "idle"
  | "playing"
  | "paused"
  | "speaker-pause"
  | "transition"
  | "seeking"
  | "ended"
  | "error";

export interface PlayMarker {
  index: number;
  start: number;
  duration: number;
  kind: "play" | "wait";
  phaseKind: "blueprint" | "construct";
  /** 1-based Python source line that invoked play/wait (when instrumented). */
  line?: number;
  /** Host-injected stable id for this animation point (from `self.__tagged(id)`). */
  tag?: string;
  /** Source snippet of the calling statement (when recorded by host hooks). */
  snippet?: string;
}

export interface PauseMarker {
  pauseId: number;
  time: number;
  /** 1-based Python source line of `self.pause()` (when instrumented). */
  line?: number;
  tag?: string;
  snippet?: string;
}

export interface VideoSubcaption {
  content: string;
  start: number;
  end: number;
}

export interface VideoTimeline {
  duration: number;
  plays: PlayMarker[];
  pauses: PauseMarker[];
  subcaptions: VideoSubcaption[];
}

export interface UserInputRecord {
  seq: number;
  timelineTime: number;
  pauseId: number | null;
  controlIndex: number;
  value: unknown;
}

export interface VideoMessageEvent {
  key: unknown;
  value: unknown;
  timelineTime: number;
  pauseId: number | null;
}

export interface VideoDivergence {
  playIndex: number;
  reason: "count" | "duration";
  expectedStart?: number;
  expectedDuration?: number;
  actualStart: number;
  actualDuration: number;
}

export interface VideoPlayerOptions {
  quality?: string;
  fps?: number;
  background?: string;
  theme?: PresentationThemePreference;
  autoplay?: boolean;
  /**
   * Offline video-export mode: no DOM interactive host is created (so no
   * overlay buttons or text editors appear in the canvas), `initial_records`
   * default to empty so only code-driven values run, and the scheduler steps
   * deterministically by `1 / fps` per frame without waiting on wall time.
   * Speaker pauses (`self.pause()`) never block: they notify
   * `on_export_speaker_pause` instead and return immediately so the host can
   * hold the frame for its desired duration (e.g. 1 second).
   */
  export_mode?: boolean;
  /** Called in `export_mode` whenever `self.pause()` is reached (awaited before continuing). */
  on_export_speaker_pause?: (info: { pauseId: number; time: number }) => void | Promise<void>;
  /** Precomputed timeline (e.g. from `VideoPlayer.probeTimeline`) to skip dry-run. */
  initial_timeline?: VideoTimeline;
  initial_records?: UserInputRecord[];
  /** DOM host override (mainly for tests; defaults to DomInteractiveHost in browser). */
  host?: InteractiveHost;
  frameSchedulerOptions?: FrameSchedulerOptions;
  now?: () => number;
  on_state_change?: (state: VideoPlayerState) => void;
  on_time_update?: (time: number) => void;
  on_message?: (message: VideoMessageEvent) => void;
  on_records_change?: (records: UserInputRecord[]) => void;
  get_kv?: (key: unknown, defaultValue: unknown, context: { time: number; pauseId: number | null }) => unknown;
  on_error?: (error: unknown) => void;
  on_divergence?: (info: VideoDivergence) => void;
  /** Fired only for real playback/seek scenes (never for dry-run throwaway scenes). */
  on_scene_ready?: (scene: Scene) => void;
}

export interface VideoController {
  readonly timeline: VideoTimeline;
  readonly state: VideoPlayerState;
  play(): void;
  pause(): void;
  seek(time: number, opts?: { autoplay?: boolean; stop_at_pause?: boolean }): Promise<void>;
  get_user_input_records(): UserInputRecord[];
  set_user_input_records(records: UserInputRecord[]): void;
  /** Read-only snapshot of interactive controls currently on the scene. */
  get_controls?(): VideoControlInfo[];
  /**
   * Simulate a user gesture setting a control's value (runs the real input
   * pipeline: reaction pass, render, and paused-edit recording). Rejects if
   * controls are currently locked (e.g. construct playing).
   */
  simulate_input?(input: { controlIndex: number; value: unknown }): Promise<unknown>;
  /** Inspect visible mobjects on the current live scene. */
  inspect_scene?(): SceneMobjectInfo[];
}

interface VideoPhase {
  kind: "blueprint" | "construct";
  run: () => unknown;
}

interface SeekPlan {
  index: number;
  offsetInPlay: number;
  autoplay: boolean;
  onReached: () => void;
}

function default_now(): number {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now()
    : Date.now();
}

function default_wait_for_frame(cb: (time: number) => void): void {
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(cb);
  else setTimeout(() => cb(default_now()), 16);
}

function is_interactive_scene(scene: Scene): scene is InteractiveScene {
  return (scene as { is_interactive_scene?: boolean }).is_interactive_scene === true;
}

function is_wait_animation(anim: unknown): boolean {
  return (anim as { constructor?: { name?: string } } | null)?.constructor?.name === "Wait";
}

function all_wait_animations(anims: Animation[]): boolean {
  return anims.length > 0 && anims.every(is_wait_animation);
}

/**
 * Real-time frame scheduler for video mode. Blocks on a pause gate without
 * cancelling the play Promise (animations stay half-drawn while paused), paces
 * to `fps` on wall time, and reports `last_frame_dt` (active, unpaused wall
 * seconds since the previous frame) so both plays and waits share one clock.
 * `set_fast_forward(true)` resolves `next_frame` immediately on microtasks for
 * seek stepping inside a target segment.
 */
export class VideoScheduler implements RenderScheduler {
  readonly async = true;
  last_frame_dt = 0;
  private _cancelled = false;
  private _paused = false;
  private _fastForward = false;
  private _deterministic = false;
  private pauseWaiters: Array<() => void> = [];
  private readonly interval: number;
  private readonly tolerance: number;
  private readonly wait_for_frame: (cb: (time: number) => void) => void;
  private readonly clock: () => number;
  private lastFrameAt: number;
  private lastTickAt: number;

  constructor(fps: number, options: FrameSchedulerOptions = {}) {
    const rate = fps > 0 ? fps : 30;
    this.interval = 1000 / rate;
    this.tolerance = Math.max(0, options.tolerance_ms ?? 1);
    this.wait_for_frame = options.wait_for_frame ?? default_wait_for_frame;
    this.clock = options.now ?? default_now;
    this.lastFrameAt = this.clock();
    this.lastTickAt = this.lastFrameAt;
  }

  get cancelled(): boolean {
    return this._cancelled;
  }

  get paused(): boolean {
    return this._paused;
  }

  set_fast_forward(active: boolean): void {
    this._fastForward = active;
    if (!active) this.reanchor();
  }

  /** Deterministic stepping for offline export: each `next_frame` advances 1/fps. */
  set_deterministic(active: boolean): void {
    this._deterministic = active;
  }

  reanchor(): void {
    const now = this.clock();
    this.lastFrameAt = now;
    this.lastTickAt = now;
    this.last_frame_dt = 0;
  }

  set_paused(paused: boolean): void {
    if (this._paused === paused) return;
    this._paused = paused;
    if (!paused) {
      this.reanchor();
      this.release_pause_waiters();
    }
  }

  private release_pause_waiters(): void {
    const waiters = this.pauseWaiters.splice(0);
    for (const resolve of waiters) resolve();
  }

  private async wait_while_paused(): Promise<void> {
    while (this._paused && !this._cancelled) {
      await new Promise<void>((resolve) => this.pauseWaiters.push(resolve));
    }
  }

  async next_frame(): Promise<void> {
    if (this._cancelled) return;
    if (this._fastForward) {
      this.last_frame_dt = 0;
      return;
    }
    await this.wait_while_paused();
    if (this._cancelled || this.interval <= 0) return;
    if (this._deterministic) {
      // Let the host drive frame boundaries via `wait_for_frame`, advancing
      // logical time by exactly `1 / fps` per scheduler tick regardless of
      // how long encoding or canvas readback took in wall time.
      this.last_frame_dt = this.interval / 1000;
      await new Promise<void>((resolve) => this.wait_for_frame(() => resolve()));
      if (this._cancelled) return;
      return;
    }
    for (;;) {
      if (this._cancelled) return;
      await new Promise<void>((resolve) => this.wait_for_frame(() => resolve()));
      if (this._cancelled) return;
      if (this._paused) {
        await this.wait_while_paused();
        if (this._cancelled) return;
      }
      const at = this.clock();
      const elapsed = at - this.lastFrameAt;
      if (elapsed + this.tolerance >= this.interval) {
        if (elapsed > this.interval * 2) this.lastFrameAt = at;
        else this.lastFrameAt += this.interval;
        // Report wall time since the previous *returned* frame, not since the
        // last pacing-grid boundary: when rendering is slower than `fps` (say
        // 50 ms per frame at 30 fps) `lastFrameAt` only advances one 33 ms tick,
        // so `elapsed` double-counts the carry-over and inflates `dt` ~1.5-2x.
        this.last_frame_dt = Math.min(0.25, Math.max(0, (at - this.lastTickAt) / 1000));
        this.lastTickAt = at;
        return;
      }
    }
  }

  cancel(): void {
    this._cancelled = true;
    this.release_pause_waiters();
  }
}

/**
 * Non-pausable, already-cancelled scheduler attached to discarded scenes so
 * `scene.run_aborted()` is true and `self.play()` calls short-circuit during
 * natural unwind (no exceptions cross user `try/except`).
 */
const CANCELLED_SCHEDULER: RenderScheduler = {
  async: false,
  cancelled: true,
  next_frame: () => Promise.resolve(),
  cancel: () => {},
};

/**
 * Single source for cumulative play positions and pause ordinals. Both dry-run
 * and live/seek runs use `recordPlay` so segment starts and durations share one
 * bookkeeping implementation.
 */
/** Read the in-line source marker injected by py2js (`self.__wan_video_line__ = N`). */
function read_source_line(scene: Scene): number | undefined {
  const v = (scene as unknown as Record<string, unknown>).__wan_video_line__;
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : undefined;
}

/** Consume a host tag set by `self.__tagged(tag)` so nested waits do not inherit it. */
function take_video_tag(scene: Scene): { tag?: string } {
  const anyScene = scene as unknown as Record<string, unknown>;
  const tag = typeof anyScene.__wan_video_tag__ === "string" ? anyScene.__wan_video_tag__ : undefined;
  if (tag !== undefined) anyScene.__wan_video_tag__ = undefined;
  return tag !== undefined ? { tag } : {};
}

class TimelineAccumulator {
  readonly plays: PlayMarker[] = [];
  readonly pauses: PauseMarker[] = [];
  nextStart = 0;
  private pauseOrdinal = 0;
  private lastLine: number | undefined = undefined;

  recordPlay(duration: number, kind: "play" | "wait", phaseKind: "blueprint" | "construct", line?: number, extra?: { tag?: string }): PlayMarker {
    const resolvedLine = line ?? this.lastLine;
    if (line !== undefined) this.lastLine = line;
    // A static wait hook may not be preceded by a fresh marker assignment
    // after another statement, so only reuse explicit line within same play.
    const marker: PlayMarker = {
      index: this.plays.length,
      start: this.nextStart,
      duration,
      kind,
      phaseKind,
      ...(resolvedLine !== undefined ? { line: resolvedLine } : {}),
      ...(extra?.tag ? { tag: extra.tag } : {}),
    };
    this.plays.push(marker);
    this.nextStart += duration;
    return marker;
  }

  nextPause(time: number, record: boolean, line?: number, extra?: { tag?: string }): number {
    this.pauseOrdinal += 1;
    if (record) this.pauses.push({ pauseId: this.pauseOrdinal, time, ...(line !== undefined ? { line } : {}), ...(extra?.tag ? { tag: extra.tag } : {}) });
    return this.pauseOrdinal;
  }

  nextPauseId(time: number, record: boolean): number {
    return this.nextPause(time, record, undefined);
  }
}

/**
 * Explicit execution context for one live scene instance. Every async boundary
 * checks `player.run === ctx` (single identity check instead of scattered token
 * and scene comparisons); callbacks capture `ctx` so a superseded run cannot
 * mutate the new run's state. Playback mode (`fast-forward`/`stepping`/`live`)
 * lives here; user-facing `state` lives only on `VideoPlayer.state`.
 */
class RunContext {
  scheduler: VideoScheduler | null = null;
  readonly acc = new TimelineAccumulator();
  phaseKind: "blueprint" | "construct" = "construct";
  mode: "fast-forward" | "stepping" | "live" = "live";
  playCounter = 0;
  playStartTime = 0;
  playDuration = 0;
  activeAnimations: Animation[] = [];
  pauseOrdinal = 0;
  activeSpeakerPauseId: number | null = null;
  speakerPauseResolve: (() => void) | null = null;
  expectedValues: unknown[] = [];
  baselineBeforePause: unknown[] = [];
  userEditedSincePause = false;
  inInterpolate = false;
  inReaction = false;
  staticWaitOffset = 0;
  switchedToLive = false;
  diverged = new Set<number>();

  constructor(
    public readonly scene: Scene,
    public readonly renderer: CanvasSceneRenderer,
    public readonly abortController: AbortController,
  ) {}

  makeScheduler(fps: number, opts: FrameSchedulerOptions): VideoScheduler {
    const s = new VideoScheduler(fps, opts);
    this.scheduler = s;
    this.scene.set_run_scheduler(s);
    return s;
  }
}

function clone_value(value: unknown): unknown {
  if (value === null || typeof value !== "object") return value;
  const maybeArray = value as { toArray?: () => unknown };
  if (typeof maybeArray.toArray === "function") {
    try {
      return clone_value(maybeArray.toArray());
    } catch {
      return value;
    }
  }
  if (Array.isArray(value)) return value.map(clone_value);
  return value;
}

function is_array_like(value: unknown): value is Array<unknown> | { toArray(): unknown[] } {
  return Array.isArray(value) || (
    value !== null && typeof value === "object" && typeof (value as { toArray?: unknown }).toArray === "function"
  );
}

function to_array(value: unknown): unknown[] {
  if (Array.isArray(value)) return value;
  if (is_array_like(value)) return (value as { toArray(): unknown[] }).toArray();
  return [];
}

/**
 * Interpolates tween endpoints: numbers lerp, arrays/points lerp component-wise,
 * booleans and other discrete values (strings, Chip choices) switch at the
 * midpoint (`alpha >= 0.5`) — discrete controls do not have a continuous path.
 */
function interpolate_value(a: unknown, b: unknown, alpha: number): unknown {
  if (typeof a === "number" && typeof b === "number") return a + (b - a) * alpha;
  if (typeof a === "boolean" || typeof b === "boolean") return alpha < 0.5 ? a : b;
  if (is_array_like(a) || is_array_like(b)) {
    const arrA = to_array(a);
    const arrB = to_array(b);
    const len = Math.max(arrA.length, arrB.length);
    const out: unknown[] = [];
    for (let i = 0; i < len; i += 1) out.push(interpolate_value(arrA[i], arrB[i], alpha));
    return out;
  }
  return alpha < 0.5 ? a : b;
}

/**
 * Normalized deviation for one control between actual and expected values:
 *  - numbers: divided by `value_range` span when present, else by `max(|a|,|b|,1)`;
 *  - booleans: 0 or 1;
 *  - numeric vectors (e.g. DraggablePoint world coordinates): Euclidean
 *    distance divided by 4 world units (half a typical 8-unit frame height).
 */
function values_distance(a: unknown, b: unknown, control: unknown): number {
  if (typeof a === "number" && typeof b === "number") {
    const range = (control as { value_range?: unknown } | undefined)?.value_range;
    let scale = Math.max(Math.abs(a), Math.abs(b), 1);
    if (Array.isArray(range) && range.length >= 2 && typeof range[0] === "number" && typeof range[1] === "number") {
      scale = Math.abs(range[1] - range[0]) || scale;
    }
    return Math.abs(a - b) / scale;
  }
  if (typeof a === "boolean" || typeof b === "boolean") return a === b ? 0 : 1;
  if (is_array_like(a) && is_array_like(b)) {
    const arrA = to_array(a);
    const arrB = to_array(b);
    let sumSq = 0;
    for (let i = 0; i < Math.max(arrA.length, arrB.length); i += 1) {
      const d = (Number(arrA[i]) || 0) - (Number(arrB[i]) || 0);
      sumSq += d * d;
    }
    return Math.sqrt(sumSq) / 4;
  }
  return Object.is(a, b) ? 0 : 1;
}

function ease_smooth(alpha: number): number {
  const x = Math.max(0, Math.min(1, alpha));
  return x * x * (3 - 2 * x);
}

type InteractiveControlLike = Mobject & {
  set_value(v: unknown): unknown;
  get_value(): unknown;
  on_input?(listener: (...args: unknown[]) => void): unknown;
  notify_input?(p: unknown, n: unknown): void;
};

type DryRunOptions = Pick<VideoPlayerOptions, "quality" | "background" | "theme" | "get_kv">;

/**
 * Pure timeline dry-run on a fresh throwaway scene: skips all animations and
 * static waits (advancing exact `duration` logical time), never attaches a DOM
 * host, never calls `on_scene_ready` or `post_message`, and detaches/disposes
 * everything in `finally`.
 */
async function runDryRunTimeline(
  sceneClass: SceneConstructor,
  canvas: HTMLCanvasElement,
  options: DryRunOptions,
): Promise<VideoTimeline> {
  apply_quality(options.quality ?? "-qm");
  const cameraClass = default_camera_class(sceneClass);
  const camera = new cameraClass() as Camera;
  if (options.background !== undefined) camera.background_color = options.background;
  canvas.width = Math.max(1, Math.round(camera.pixel_width));
  canvas.height = Math.max(1, Math.round(camera.pixel_height));
  const ctx2d = canvas.getContext("2d", { alpha: camera.background_opacity < 1 });
  if (ctx2d === null) throw new Error("2d canvas context unavailable");

  const abortController = new AbortController();
  const renderer = new CanvasSceneRenderer("", {
    camera_class: cameraClass,
    ctx: ctx2d,
    drawFrames: false,
    recordFrames: false,
    abortSignal: abortController.signal,
    pixelRatio: 1,
  });
  renderer.set_skip_animations(true);
  renderer.drawFrames = false;
  const scene = construct_scene(sceneClass, renderer as never);
  scene.theme = resolve_presentation_theme(
    normalize_presentation_theme(options.theme),
    prefers_dark_colour_scheme(),
  );
  scene.set_run_scheduler(null);

  const acc = new TimelineAccumulator();
  let logicalTime = 0;
  const hooks: SceneVideoHooks = {
    before_play: (s, duration) => {
      const anims = (s.animations ?? []) as Animation[];
      const kind = all_wait_animations(anims) ? "wait" : "play";
      const pk = is_interactive_scene(s) ? s.phase_kind : "construct";
      acc.recordPlay(duration, kind, pk, read_source_line(s), take_video_tag(s));
      logicalTime = acc.nextStart;
    },
    on_play_frame: () => {},
    after_play: () => {
      logicalTime = acc.nextStart;
    },
    play_static_wait: async () => {
      logicalTime = acc.nextStart;
    },
  };
  scene.video = {
    hooks,
    on_speaker_pause: async () => {
      acc.nextPause(logicalTime, true, read_source_line(scene), take_video_tag(scene));
    },
    get_kv: options.get_kv
      ? (key, defaultValue) => options.get_kv!(key, defaultValue, { time: logicalTime, pauseId: null })
      : undefined,
  };
  scene.message_sink = null;

  try {
    scene.setup();
    const phases: VideoPhase[] = is_interactive_scene(scene)
      ? scene.presentation_phases().map((p) => ({ kind: p.kind, run: p.run }))
      : [{ kind: "construct", run: () => scene.construct() }];
    for (const phase of phases) {
      if (is_interactive_scene(scene)) {
        await scene.presentation_run_phase({ kind: phase.kind, run: phase.run });
      } else {
        const r = phase.run.call(scene);
        if (is_thenable(r)) await r;
      }
    }
    const writerSubs = (renderer.file_writer?.subcaptions ?? []) as Array<{ content: string; start: number; end: number }>;
    const sceneSubs = (scene.subcaptions ?? []) as Array<{ content: string; start: number; end: number }>;
    const rawSubs = writerSubs.length > 0 ? writerSubs : sceneSubs;
    const subcaptions: VideoSubcaption[] = rawSubs.map((s) => ({
      content: String(s.content),
      start: Math.max(0, s.start),
      end: Math.max(Math.max(0, s.start), s.end),
    }));
    return {
      duration: acc.nextStart,
      plays: acc.plays,
      pauses: acc.pauses,
      subcaptions,
    };
  } finally {
    abortController.abort();
    if (is_interactive_scene(scene)) scene.detach_host();
    if (is_interactive_scene(scene)) scene.presentation_end_phase();
    renderer.dispose();
  }
}

export class VideoPlayer implements VideoController {
  readonly ready: Promise<VideoTimeline>;
  timeline: VideoTimeline = { duration: 0, plays: [], pauses: [], subcaptions: [] };
  state: VideoPlayerState = "idle";

  private readonly canvas: HTMLCanvasElement;
  private readonly sceneClass: SceneConstructor;
  private readonly opts: VideoPlayerOptions;
  private readonly fps: number;
  private readonly clock: () => number;
  private readonly wait_for_frame: (cb: (time: number) => void) => void;
  private interactiveHost: InteractiveHost | null = null;
  private ownsHost = false;

  /** The single active live run context (`null` before init / after destroy). */
  private run: RunContext | null = null;
  private destroyed = false;
  private timelineReady = false;
  private _timelineTime = 0;

  private programmaticDepth = 0;
  private gestureDepth = 0;
  private pendingValueOps: Promise<void> = Promise.resolve();
  private stopAtPauseTarget: number | null = null;
  private stopAtPauseReached: (() => void) | null = null;

  private opsVersion = 0;

  private userInputRecords: UserInputRecord[] = [];
  private recordCursor = 0;
  private inputSeq = 0;
  private wrappedControls = new WeakSet<object>();
  private reactionFrameQueued = false;

  /**
   * Pure dry-run timeline discovery without creating a VideoPlayer or running
   * seek. Pass the result as `initial_timeline` to skip dry-run again.
   */
  static async probeTimeline(
    sceneClass: SceneConstructor,
    options: DryRunOptions & { canvas?: HTMLCanvasElement } = {},
  ): Promise<VideoTimeline> {
    const canvas = options.canvas ?? document.createElement("canvas");
    return runDryRunTimeline(sceneClass, canvas, options);
  }

  constructor(sceneClass: SceneConstructor, canvas: HTMLCanvasElement, options: VideoPlayerOptions = {}) {
    this.sceneClass = sceneClass;
    this.canvas = canvas;
    this.opts = options;
    apply_quality(options.quality ?? "-qm");
    // Default fps must follow apply_quality's config.frame_rate (e.g. 60 for -qh),
    // not a hardcoded 30.
    this.fps = options.fps ?? options.frameSchedulerOptions?.fps ?? (config.frame_rate as number) ?? 30;
    this.clock = options.now ?? default_now;
    this.wait_for_frame = options.frameSchedulerOptions?.wait_for_frame ?? default_wait_for_frame;
    // Export renders purely from code by default (never replay recorded edits).
    const initialRecords = options.export_mode ? [] : (options.initial_records ?? []);
    this.userInputRecords = initialRecords.map((r) => ({ ...r, value: clone_value(r.value) }));
    this.userInputRecords.sort((a, b) => a.seq - b.seq);
    this.inputSeq = this.userInputRecords.reduce((max, r) => Math.max(max, r.seq), 0);
    // Start initialization on a microtask so no user callback can fire before
    // `new VideoPlayer(...)` returns to its caller (avoids caller TDZ).
    this.ready = Promise.resolve().then(() => this.initialize(options.autoplay ?? true));
  }

  private async initialize(autoplay: boolean): Promise<VideoTimeline> {
    try {
      this.timeline = this.opts.initial_timeline ?? await runDryRunTimeline(this.sceneClass, this.canvas, this.opts);
      this.timelineReady = true;
      if (this.destroyed) return this.timeline;
      await this.seekInternal(0, autoplay);
      return this.timeline;
    } catch (error) {
      if (!this.destroyed) {
        this.set_state("error");
        this.opts.on_error?.(error);
      }
      throw error;
    }
  }

  // --- public transport ----------------------------------------------------

  play(): void {
    if (this.destroyed) return;
    void this.resumePlayback();
  }

  pause(): void {
    if (this.destroyed || this.state === "transition") return;
    if (this.state !== "playing" || !this.run) return;
    this.run.scheduler?.set_paused(true);
    this.run.baselineBeforePause = this.snapshot_controls();
    this.run.userEditedSincePause = false;
    this.set_state("paused");
    this.render_current_frame();
    this.emit_time();
  }

  async seek(time: number, opts: { autoplay?: boolean; stop_at_pause?: boolean } = {}): Promise<void> {
    if (this.destroyed) return;
    if (!this.timelineReady) await this.ready.catch(() => undefined);
    if (this.destroyed) return;
    return this.seekInternal(time, opts.autoplay ?? false, opts.stop_at_pause ?? false);
  }

  get currentTime(): number {
    return this._timelineTime;
  }

  /** Current live Scene instance (read-only; replaced on seek rebuilds). */
  get scene(): Scene | null {
    return this.run?.scene ?? null;
  }

  get controls_enabled(): boolean {
    if (this.destroyed || this.state === "transition" || this.state === "seeking" || !this.run) return false;
    if (this.state === "paused" || this.state === "speaker-pause") return true;
    if (this.state === "playing" && this.run.phaseKind === "blueprint") return true;
    return false;
  }

  get_user_input_records(): UserInputRecord[] {
    return this.userInputRecords.map((r) => ({ ...r, value: clone_value(r.value) }));
  }

  get_controls(): VideoControlInfo[] {
    const controls = this.control_list();
    return controls.map((c, controlIndex) => {
      const raw = c as unknown as Record<string, unknown>;
      const vr = raw.value_range;
      let value: unknown;
      try {
        value = clone_value(c.get_value());
      } catch {
        value = undefined;
      }
      const box = mobjectScreenBox(c as unknown as Mobject, this.run!.scene!).box;
      return {
        controlIndex,
        type: (c as unknown as { constructor?: { name?: string } }).constructor?.name || "Control",
        value,
        valueRange: Array.isArray(vr) && vr.length >= 2 ? [Number(vr[0]), Number(vr[1])] : null,
        enabled: this.controls_enabled,
        bbox: box,
      };
    });
  }

  async simulate_input(input: { controlIndex: number; value: unknown }): Promise<unknown> {
    const controls = this.control_list();
    const idx = input.controlIndex;
    if (!Number.isInteger(idx) || idx < 0 || idx >= controls.length) {
      throw new Error(`Invalid controlIndex ${idx}; scene currently has ${controls.length} controls.`);
    }
    if (!this.controls_enabled) {
      throw new Error(`Controls are currently locked (player state: ${this.state}, phase controls locked). Seek to a pause() or pause playback before simulating input.`);
    }
    const control = controls[idx]!;
    const prev = control.get_value();
    // Drive through the wrapped set_value path for code-like semantics? No:
    // a user drag writes directly to original set_value via gestureDepth, or
    // writes via set_value while paused. Here we emulate the gesture write and
    // notify input listeners explicitly so reactions AND input recording run.
    const raw = control as unknown as { set_value: (v: unknown) => unknown; notify_input?: (a: unknown, b: unknown) => void };
    // Temporarily use gestureDepth so wrapped set_value treats it as a user gesture.
    this.gestureDepth += 1;
    try {
      raw.set_value(input.value);
    } finally {
      this.gestureDepth -= 1;
    }
    const next = control.get_value();
    const beforeRecords = this.userInputRecords.length;
    if (typeof raw.notify_input === "function") {
      raw.notify_input(prev, next);
    }
    // Fallback when listeners were not wired (or produced no record in a
    // paused state): record explicitly through the same input pipeline.
    if (this.userInputRecords.length === beforeRecords) {
      this.handle_user_input(control, idx, prev, next);
    }
    // Run reactions + draw synchronously (do not wait on wall-clock rAF).
    if (this.run && !this.destroyed) {
      this.run_reaction_pass(this.run);
      this.render_frame(this.run);
    }
    this.reactionFrameQueued = true; // suppress duplicate queued rAF reaction
    this.wait_for_frame(() => { this.reactionFrameQueued = false; });
    return next;
  }

  inspect_scene(): SceneMobjectInfo[] {
    const scene = this.run?.scene;
    if (!scene || this.destroyed) return [];
    const controls = this.control_list(scene);
    const camera = (scene as unknown as { camera?: { pixel_width?: number; pixel_height?: number } }).camera;
    return describeSceneMobjects(scene, controls, camera?.pixel_width, camera?.pixel_height);
  }

  set_user_input_records(records: UserInputRecord[]): void {
    this.userInputRecords = records.map((r) => ({ ...r, value: clone_value(r.value) }));
    this.userInputRecords.sort((a, b) => a.seq - b.seq);
    this.inputSeq = this.userInputRecords.reduce((max, r) => Math.max(max, r.seq), this.inputSeq);
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.dispose_run();
    if (this.ownsHost) {
      (this.interactiveHost as unknown as { dispose?: () => void } | null)?.dispose?.();
    } else {
      this.interactiveHost?.endTextEdit();
    }
    this.interactiveHost = null;
  }

  // --- run context lifecycle -----------------------------------------------

  private dispose_run(): void {
    const ctx = this.run;
    this.run = null;
    if (!ctx) return;
    const resolvePause = ctx.speakerPauseResolve;
    ctx.speakerPauseResolve = null;
    ctx.activeSpeakerPauseId = null;
    if (resolvePause) resolvePause(); // resolve (not reject) -> clean user-code unwind
    ctx.abortController.abort();
    ctx.scheduler?.cancel();
    ctx.scene.set_run_scheduler(CANCELLED_SCHEDULER);
    if (is_interactive_scene(ctx.scene)) {
      ctx.scene.detach_host();
      ctx.scene.presentation_end_phase();
    }
    ctx.renderer.dispose();
  }

  private ensure_host(): InteractiveHost {
    if (this.opts.export_mode) {
      // Never attach DOM buttons / inline text editors during offline export.
      return new NullInteractiveHost();
    }
    if (this.interactiveHost !== null) return this.interactiveHost;
    if (this.opts.host) {
      this.interactiveHost = this.opts.host;
      return this.interactiveHost;
    }
    if (typeof document !== "undefined" && typeof DomInteractiveHost === "function") {
      try {
        const host = new DomInteractiveHost(this.canvas);
        this.interactiveHost = host;
        this.ownsHost = true;
        return host;
      } catch {
        /* fall through */
      }
    }
    this.interactiveHost = new NullInteractiveHost();
    return this.interactiveHost;
  }

  private create_live_context(initialMode: RunContext["mode"], seekPlan?: SeekPlan): RunContext {
    apply_quality(this.opts.quality ?? "-qm");
    const cameraClass = default_camera_class(this.sceneClass);
    const camera = new cameraClass() as Camera;
    if (this.opts.background !== undefined) camera.background_color = this.opts.background;
    const canvas = this.canvas;
    canvas.width = Math.max(1, Math.round(camera.pixel_width));
    canvas.height = Math.max(1, Math.round(camera.pixel_height));
    if (canvas.style && canvas.style.aspectRatio === "") {
      canvas.style.aspectRatio = `${camera.pixel_width} / ${camera.pixel_height}`;
    }
    const ctx2d = canvas.getContext("2d", { alpha: camera.background_opacity < 1 });
    if (ctx2d === null) throw new Error("2d canvas context unavailable");
    ctx2d.setTransform(1, 0, 0, 1, 0, 0);
    ctx2d.fillStyle = backgroundCss({
      background_color: camera.background_color.to_hex(),
      background_opacity: camera.background_opacity,
    });
    ctx2d.fillRect(0, 0, canvas.width, canvas.height);

    const abortController = new AbortController();
    const renderer = new CanvasSceneRenderer("", {
      camera_class: cameraClass,
      ctx: ctx2d,
      drawFrames: false,
      recordFrames: false,
      abortSignal: abortController.signal,
      pixelRatio: 1,
    });
    if (this.opts.background !== undefined) renderer.camera.background_color = this.opts.background;
    const scene = construct_scene(this.sceneClass, renderer as never);
    scene.theme = resolve_presentation_theme(
      normalize_presentation_theme(this.opts.theme),
      prefers_dark_colour_scheme(),
    );
    const rc = new RunContext(scene, renderer, abortController);
    rc.mode = initialMode;

    if (is_interactive_scene(scene) && !this.opts.export_mode) {
      scene.interactive_host = this.ensure_host();
      scene.interaction_gate = () => this.controls_enabled;
      scene.attach_host(scene.interactive_host);
    }
    if (this.opts.export_mode) {
      const scheduler = rc.makeScheduler(this.fps, { ...this.opts.frameSchedulerOptions, now: this.clock });
      scheduler.set_deterministic(true);
    }
    const runtime: SceneVideoRuntime = {
      hooks: this.create_video_hooks(rc, seekPlan),
      on_speaker_pause: () => this.handle_speaker_pause(rc),
      get_kv: (key, defaultValue) => {
        if (!this.opts.get_kv) return defaultValue;
        return this.opts.get_kv(key, defaultValue, { time: this._timelineTime, pauseId: rc.activeSpeakerPauseId });
      },
    };
    scene.video = runtime;
    scene.message_sink = (key, value) => {
      // Emitted during live playback AND seek fast-forward prefixes (host
      // deduplicates seek replays); suppressed for stale/cancelled runs.
      if (this.run !== rc || rc.scene.run_aborted()) return;
      this.opts.on_message?.({
        key,
        value,
        timelineTime: this._timelineTime,
        pauseId: rc.activeSpeakerPauseId,
      });
    };
    this.opts.on_scene_ready?.(scene);
    return rc;
  }

  private get_phases(scene: Scene): VideoPhase[] {
    if (is_interactive_scene(scene)) {
      return scene.presentation_phases().map((p) => ({ kind: p.kind, run: p.run }));
    }
    return [{ kind: "construct", run: () => scene.construct() }];
  }

  private async run_phase_call(scene: Scene, phase: VideoPhase): Promise<void> {
    if (is_interactive_scene(scene)) {
      await scene.presentation_run_phase({ kind: phase.kind, run: phase.run });
    } else {
      const r = phase.run.call(scene);
      if (is_thenable(r)) await r;
    }
  }

  private async seekInternal(time: number, autoplay: boolean, stopAtPause = false): Promise<void> {
    this.dispose_run();
    this.stopAtPauseTarget = stopAtPause ? time : null;

    const duration = this.timeline.duration;
    const targetTime = Math.max(0, Math.min(duration, Number.isFinite(time) ? time : 0));
    const plays = this.timeline.plays;
    let targetPlayIndex = this.find_play_index_at(targetTime);
    if (plays.length > 0) targetPlayIndex = Math.min(targetPlayIndex, plays.length - 1);
    const offsetInPlay = plays.length > 0 ? Math.max(0, targetTime - plays[targetPlayIndex]!.start) : 0;

    let settled = false;
    let settleReached!: () => void;
    const seekReached = new Promise<void>((resolve) => {
      settleReached = () => {
        if (settled) return;
        settled = true;
        resolve();
      };
    });
    const plan: SeekPlan = { index: targetPlayIndex, offsetInPlay, autoplay, onReached: settleReached };
    this.stopAtPauseReached = settleReached;
    this._timelineTime = 0;
    this.recordCursor = 0;
    this.set_state("seeking");

    const ctx = this.create_live_context("fast-forward", plays.length > 0 ? plan : undefined);
    this.run = ctx;
    // Start under sync skip_animations (fast microtask stepping over prior plays).
    ctx.renderer.set_skip_animations(true);
    ctx.renderer.drawFrames = false;
    ctx.scene.set_run_scheduler(this.opts.export_mode ? ctx.scheduler : null);

    const runPhases = (async () => {
      try {
        ctx.scene.setup();
        const phases = this.get_phases(ctx.scene);
        for (const phase of phases) {
          if (this.destroyed || this.run !== ctx) return;
          ctx.phaseKind = phase.kind;
          await this.run_phase_call(ctx.scene, phase);
        }
        if (this.destroyed || this.run !== ctx) return;
        ctx.mode = "live";
        ctx.renderer.set_skip_animations(false);
        ctx.renderer.drawFrames = true;
        if (!ctx.switchedToLive) {
          this.ensure_controls_wired(ctx.scene);
          this.capture_expected_from_current(ctx);
          this.apply_records_up_to(ctx, this._timelineTime);
          ctx.baselineBeforePause = this.snapshot_controls();
          ctx.userEditedSincePause = false;
          this.run_reaction_pass(ctx);
        }
        this.render_frame(ctx);
        this.emit_time();
        this.set_state("ended");
      } catch (error) {
        if (this.destroyed || this.run !== ctx) return;
        ctx.mode = "live";
        this.set_state("error");
        this.opts.on_error?.(error);
      } finally {
        settleReached();
      }
    })();
    void runPhases;
    return seekReached;
  }

    private find_play_index_at(time: number): number {
    const plays = this.timeline.plays;
    if (plays.length === 0) return 0;
    let idx = 0;
    for (let i = 0; i < plays.length; i += 1) {
      if (plays[i]!.start <= time + 1e-6) idx = i;
      else break;
    }
    return idx;
  }

  // --- hooks ---------------------------------------------------------------

  private check_divergence(ctx: RunContext, playIdx: number, actualStart: number, actualDuration: number): void {
    if (ctx.diverged.has(playIdx)) return;
    const expected = this.timeline.plays[playIdx];
    if (!expected) {
      if (playIdx >= this.timeline.plays.length) {
        ctx.diverged.add(playIdx);
        this.opts.on_divergence?.({ playIndex: playIdx, reason: "count", actualStart, actualDuration });
      }
      return;
    }
    const tol = 1 / this.fps + 1e-3;
    if (Math.abs(expected.duration - actualDuration) > tol || Math.abs(expected.start - actualStart) > tol) {
      ctx.diverged.add(playIdx);
      this.opts.on_divergence?.({
        playIndex: playIdx,
        reason: "duration",
        expectedStart: expected.start,
        expectedDuration: expected.duration,
        actualStart,
        actualDuration,
      });
    }
  }

  private create_video_hooks(ctx: RunContext, seekPlan?: SeekPlan): SceneVideoHooks {
    return {
      before_play: async (s, duration, skipping) => {
        // Superseded context unwinding: mark cancelled and return cleanly (never throw).
        if (this.run !== ctx) {
          s.set_run_scheduler(CANCELLED_SCHEDULER);
          return;
        }
        if (this.pendingValueOps) await this.pendingValueOps;
        if (this.run !== ctx || s.run_aborted()) return;
        const playIdx = ctx.playCounter;
        ctx.playCounter += 1;
        const anims = (s.animations ?? []) as Animation[];
        const kind = all_wait_animations(anims) ? "wait" : "play";
        const rec = ctx.acc.recordPlay(duration, kind, ctx.phaseKind, read_source_line(s), take_video_tag(s));
        ctx.playStartTime = rec.start;
        ctx.playDuration = duration;
        this.check_divergence(ctx, playIdx, rec.start, duration);

        if (this.opts.export_mode) {
          // Deterministic export from the beginning: turn off skipping on the
          // very first play (or target play) and keep the pre-installed
          // deterministic scheduler stepping by 1/fps per frame.
          ctx.mode = "live";
          ctx.switchedToLive = true;
          ctx.scheduler?.set_deterministic(true);
          ctx.scene.set_run_scheduler(ctx.scheduler);
          ctx.renderer.set_skip_animations(false);
          ctx.renderer.drawFrames = true;
          const plan = seekPlan ?? {
            index: playIdx,
            offsetInPlay: 0,
            autoplay: true,
            onReached: () => {},
          };
          this._timelineTime = ctx.playStartTime + plan.offsetInPlay;
          if (plan.offsetInPlay <= 1e-4) {
            this.arrive_at_target(ctx, plan);
          } else if (s.is_current_animation_frozen_frame()) {
            ctx.mode = "stepping";
            ctx.staticWaitOffset = plan.offsetInPlay;
            ctx.renderer.drawFrames = false;
          } else {
            ctx.mode = "stepping";
            ctx.renderer.drawFrames = false;
            ctx.scheduler?.set_fast_forward(true);
          }
          return;
        }

        if (ctx.mode === "fast-forward" && seekPlan) {
          if (playIdx < seekPlan.index && skipping) {
            this._timelineTime = rec.start + duration;
            return;
          }
          if (playIdx === seekPlan.index) {
            // Switch off animation skipping on this and every later play so the
            // same `construct` continues live after landing.
            ctx.switchedToLive = true;
            ctx.makeScheduler(this.fps, { ...this.opts.frameSchedulerOptions, now: this.clock });
            ctx.scheduler!.reanchor();
            ctx.renderer.set_skip_animations(false);
            this.ensure_controls_wired(s);

            if (seekPlan.offsetInPlay <= 1e-4) {
              this._timelineTime = ctx.playStartTime;
              this.arrive_at_target(ctx, seekPlan);
            } else if (s.is_current_animation_frozen_frame()) {
              ctx.mode = "stepping";
              ctx.staticWaitOffset = seekPlan.offsetInPlay;
              ctx.renderer.drawFrames = false;
            } else {
              ctx.mode = "stepping";
              ctx.renderer.drawFrames = false;
              ctx.scheduler!.set_fast_forward(true);
            }
          }
          return;
        }
        if (this.run === ctx && ctx.mode === "live") {
          this.ensure_controls_wired(s);
          this._timelineTime = ctx.playStartTime;
          ctx.scheduler?.reanchor();
        }
      },
      on_play_frame: (s, t, duration) => {
        if (this.run !== ctx) return;
        const clamped = Math.max(0, Math.min(duration, t));
        if (ctx.mode === "stepping" && seekPlan) {
          this._timelineTime = ctx.playStartTime + clamped;
          if (clamped + 0.5 / this.fps >= seekPlan.offsetInPlay || clamped >= duration - 1e-4) {
            this.arrive_at_target(ctx, seekPlan);
          }
          return;
        }
        if (ctx.mode === "live") {
          this.consume_clock_dt(ctx);
          // Track the rendered animation's own clock (`t`): the playhead and
          // readout must match the picture on screen and must never race ahead
          // and sit clamped at the segment end while later frames still draw.
          this._timelineTime = ctx.playStartTime + clamped;
          this.advance_live_records();
          this.emit_time();
        }
      },
      after_play: (s, interrupted) => {
        if (this.run !== ctx) return;
        if (ctx.mode === "stepping" && seekPlan && !interrupted) {
          this._timelineTime = ctx.playStartTime + ctx.playDuration;
          this.arrive_at_target(ctx, seekPlan, { skipDraw: true, forcePaused: true });
          return;
        }
        ctx.activeAnimations = [];
        this._timelineTime = ctx.playStartTime + ctx.playDuration;
        if (ctx.mode === "live" && !interrupted) {
          this.render_frame(ctx);
          this.emit_time();
        }
      },
      on_interpolate_begin: () => {
        ctx.inInterpolate = true;
      },
      on_interpolate_end: () => {
        ctx.inInterpolate = false;
      },
      play_static_wait: async (s, duration) => {
        if (this.run !== ctx || ctx.scene.run_aborted()) return;
    
        if (ctx.mode === "fast-forward") {
          this._timelineTime = ctx.playStartTime + duration;
          return;
        }
        const scheduler = ctx.scheduler;
        const startOffset = ctx.mode === "stepping"
          ? Math.max(0, Math.min(duration, ctx.staticWaitOffset))
          : 0;
        ctx.staticWaitOffset = 0;
        const planAtArrival = ctx.mode === "stepping" ? seekPlan : undefined;
        if (planAtArrival) {
          ctx.mode = "live";
          this._timelineTime = ctx.playStartTime + startOffset;
          ctx.renderer.set_skip_animations(false);
          ctx.renderer.drawFrames = true;
          scheduler?.set_fast_forward(false);
          scheduler?.reanchor();
          this.capture_expected_from_current(ctx);
          this.apply_records_up_to(ctx, this._timelineTime);
          ctx.baselineBeforePause = this.snapshot_controls();
          ctx.userEditedSincePause = false;
          this.run_reaction_pass(ctx);
          this.render_frame(ctx);
          scheduler?.set_paused(!planAtArrival.autoplay);
          this.set_state(planAtArrival.autoplay ? "playing" : "paused");
          this.emit_time();
          planAtArrival.onReached();
        } else {
          this._timelineTime = ctx.playStartTime + startOffset;
          this.render_frame(ctx);
          this.emit_time();
        }
        ctx.activeAnimations = [];
        let logical = startOffset;
        while (logical < duration && this.run === ctx && !scheduler?.cancelled && !ctx.scene.run_aborted()) {
          if (scheduler) {
            await scheduler.next_frame();
            if (this.run !== ctx || scheduler.cancelled || ctx.scene.run_aborted()) break;
            const dt = this.consume_clock_dt(ctx);
            logical += dt > 0 ? dt : 1 / this.fps;
          } else {
            await new Promise<void>((resolve) => this.wait_for_frame(() => resolve()));
            logical += 1 / this.fps;
          }
          this._timelineTime = ctx.playStartTime + Math.min(duration, logical);
          this.advance_live_records();
          this.emit_time();
        }
        if (this.run === ctx && ctx.mode === "live" && !scheduler?.cancelled) {
          this._timelineTime = ctx.playStartTime + duration;
          this.render_frame(ctx);
          this.emit_time();
        }
      },
    };
  }

  /** Consume the scheduler's active (unpaused) wall delta once. */
  private consume_clock_dt(ctx: RunContext): number {
    const dt = ctx.scheduler?.last_frame_dt ?? 0;
    if (ctx.scheduler) ctx.scheduler.last_frame_dt = 0;
    return Math.max(0, dt);
  }

  private arrive_at_target(
    ctx: RunContext,
    plan: SeekPlan,
    options: { skipDraw?: boolean; forcePaused?: boolean } = {},
  ): void {
    ctx.mode = "live";
    ctx.staticWaitOffset = 0;
    ctx.activeAnimations = options.skipDraw ? [] : [...(ctx.scene.animations ?? [])] as Animation[];
    ctx.renderer.set_skip_animations(false);
    ctx.renderer.drawFrames = true;
    ctx.scheduler?.set_fast_forward(false);
    ctx.scheduler?.reanchor();
    this.ensure_controls_wired(ctx.scene);
    this.capture_expected_from_current(ctx);
    this.apply_records_up_to(ctx, this._timelineTime);
    ctx.baselineBeforePause = this.snapshot_controls();
    ctx.userEditedSincePause = false;
    this.run_reaction_pass(ctx);
    if (!options.skipDraw) this.render_frame(ctx);
    const autoplayNow = options.forcePaused ? false : plan.autoplay;
    ctx.scheduler?.set_paused(!autoplayNow);
    this.set_state(autoplayNow ? "playing" : "paused");
    this.emit_time();
    plan.onReached();
  }

  private set_state(next: VideoPlayerState): void {
    if (this.state === next) return;
    this.state = next;
    this.opts.on_state_change?.(this.state);
  }

  private emit_time(): void {
    this.opts.on_time_update?.(this._timelineTime);
  }

  private render_frame(ctx: RunContext): void {
    ctx.renderer.set_skip_animations(false);
    ctx.renderer.drawFrames = true;
    ctx.renderer.render(ctx.scene, ctx.scene.last_t ?? 0, ctx.scene.moving_mobjects);
  }

  private render_current_frame(): void {
    if (this.run) this.render_frame(this.run);
  }

  private run_reaction_pass(ctx: RunContext): void {
    if (!is_interactive_scene(ctx.scene)) return;
    ctx.inReaction = true;
    try {
      ctx.scene.apply_reactions(this.build_target_map(ctx));
      const lastT = ctx.scene.last_t ?? 0;
      for (const anim of ctx.activeAnimations) {
        const rt = anim.run_time;
        if (typeof rt === "number" && rt > 0) anim.interpolate(lastT / rt);
      }
    } finally {
      ctx.inReaction = false;
    }
    ctx.scene.get_interactive_controls();
  }

  private build_target_map(ctx: RunContext): Map<Mobject, Mobject[]> {
    const map = new Map<Mobject, Mobject[]>();
    for (const anim of ctx.activeAnimations) {
      try {
        for (const pair of anim.get_all_families_zipped()) {
          const live = pair[0];
          if (!live) continue;
          map.set(live, pair.slice(1).filter((m): m is Mobject => m != null));
        }
      } catch {
        /* keep other animations */
      }
    }
    return map;
  }

  // --- playback / speaker pause --------------------------------------------

  private async resumePlayback(): Promise<void> {
    if (this.destroyed || this.state === "transition") return;
    if (this.state === "playing") return;
    if (this.state === "ended") {
      await this.seekInternal(0, true);
      return;
    }
    if (this.state !== "paused" && this.state !== "speaker-pause") return;
    const ctx = this.run;
    if (!ctx) return;

    // Only an actual value change needs restoring. A click that merely presses
    // a control (without moving it) must not stall playback behind a tween.
    const from = this.snapshot_controls();
    const to = [...ctx.baselineBeforePause];
    const deviation = this.max_distance(from, to);
    if (!this.preservePauseInputFromCode() && deviation > 0) {
      if (deviation > PAUSE_RESTORE_SNAP_THRESHOLD) {
        ctx.scheduler?.set_paused(true);
        if (is_interactive_scene(ctx.scene)) ctx.scene.end_control_interaction();
        this.set_state("transition");
        await this.run_value_tween(ctx, from, to, PAUSE_RESTORE_DURATION);
        if (this.destroyed || this.run !== ctx) return;
      } else if (is_interactive_scene(ctx.scene)) {
        const scene = ctx.scene;
        this.with_programmatic(() => scene.presentation_set_control_values(to));
        this.run_reaction_pass(ctx);
        this.render_frame(ctx);
      }
      this.skip_records_up_to(this._timelineTime);
    }

    ctx.userEditedSincePause = false;
    this.set_state("playing");
    ctx.scheduler?.set_paused(false);
    if (ctx.activeSpeakerPauseId !== null || ctx.speakerPauseResolve !== null) {
      ctx.activeSpeakerPauseId = null;
      const resolve = ctx.speakerPauseResolve;
      ctx.speakerPauseResolve = null;
      resolve?.();
    }
  }

  private preservePauseInputFromCode(): boolean {
    const scene = this.run?.scene as unknown as { PRESERVE_PAUSE_INPUT?: unknown } | undefined;
    return scene?.PRESERVE_PAUSE_INPUT === true;
  }

  private async handle_speaker_pause(ctx: RunContext): Promise<void> {
    // Advance code-order ordinal on EVERY call (including seek prefix and
    // cancelled unwinds) so live pauseIds always match timeline.pauses ordinals.
    const pauseLine = read_source_line(ctx.scene);
    const tagInfo = take_video_tag(ctx.scene);
    const pauseId = ctx.acc.nextPause(this._timelineTime, false, pauseLine, tagInfo);
    const tlPause = this.timeline.pauses.find((p) => p.pauseId === pauseId);
    if (tlPause && tlPause.line === undefined && pauseLine !== undefined) tlPause.line = pauseLine;
    if (tlPause && tlPause.tag === undefined && tagInfo.tag) tlPause.tag = tagInfo.tag;
    if (this.run !== ctx || this.destroyed || ctx.scene.run_aborted()) return;
    if (this.opts.export_mode) {
      ctx.activeSpeakerPauseId = pauseId;
      this.render_frame(ctx);
      this.emit_time();
      await this.opts.on_export_speaker_pause?.({ pauseId, time: this._timelineTime });
      ctx.activeSpeakerPauseId = null;
      return;
    }
    if (this.stopAtPauseTarget !== null && this._timelineTime <= this.stopAtPauseTarget + 0.05) {
      // Switch context into live mode so the normal speaker-pause branch below
      // suspends playback until user play(). Do not create a new scheduler here
      // — `self.pause()` blocks construct on this promise, so later plays never
      // start until it resolves.
      this.stopAtPauseTarget = null;
      ctx.mode = "live";
      ctx.scheduler?.set_fast_forward(false);
      ctx.renderer.set_skip_animations(false);
      ctx.renderer.drawFrames = true;
      if (this.stopAtPauseReached) {
        this.stopAtPauseReached();
        this.stopAtPauseReached = null;
      }
    }
    if (ctx.mode !== "live") return;
    ctx.activeSpeakerPauseId = pauseId;
    ctx.scheduler?.set_paused(true);
    ctx.baselineBeforePause = this.snapshot_controls();
    ctx.userEditedSincePause = false;
    this.set_state("speaker-pause");
    this.render_frame(ctx);
    this.emit_time();
    await new Promise<void>((resolve) => {
      ctx.speakerPauseResolve = resolve;
    });
  }

  // --- controls, reactions and tweens --------------------------------------

  private control_list(scene: Scene | null = this.run?.scene ?? null): InteractiveControlLike[] {
    if (scene === null || !is_interactive_scene(scene)) return [];
    return scene.get_interactive_controls() as unknown as InteractiveControlLike[];
  }

  private snapshot_controls(): unknown[] {
    return this.control_list().map((c) => {
      try {
        return clone_value(c.get_value());
      } catch {
        return undefined;
      }
    });
  }

  private capture_expected_from_current(ctx: RunContext): void {
    ctx.expectedValues = this.control_list(ctx.scene).map((control) => {
      try {
        return clone_value(control.get_value());
      } catch {
        return undefined;
      }
    });
  }

  private sync_expected_one(control: InteractiveControlLike, indexHint: number): void {
    const controls = this.control_list();
    const idx = controls.indexOf(control);
    const controlIndex = idx >= 0 ? idx : indexHint;
    if (controlIndex < 0 || controlIndex >= controls.length || !this.run) return;
    try {
      this.run.expectedValues[controlIndex] = clone_value(controls[controlIndex]!.get_value());
    } catch {
      /* ignore */
    }
  }

  private max_deviation(): number {
    if (!this.run || this.run.expectedValues.length === 0) return 0;
    return this.max_distance(this.snapshot_controls(), this.run.expectedValues);
  }

  /** Largest per-control normalized distance between two value snapshots. */
  private max_distance(current: unknown[], expected: unknown[]): number {
    const controls = this.control_list();
    let max = 0;
    for (let i = 0; i < Math.max(current.length, expected.length); i += 1) {
      const d = values_distance(current[i], expected[i], controls[i]);
      if (d > max) max = d;
    }
    return max;
  }

  private with_programmatic<T>(fn: () => T): T {
    this.programmaticDepth += 1;
    try {
      return fn();
    } finally {
      this.programmaticDepth -= 1;
    }
  }

  private ensure_controls_wired(scene: Scene): void {
    const controls = this.control_list(scene);
    controls.forEach((control, index) => {
      if (this.wrappedControls.has(control as object)) return;
      this.wrappedControls.add(control as object);
      const raw = control as unknown as Record<string, unknown>;
      for (const methodName of ["on_press", "on_drag", "on_release"]) {
        const orig = raw[methodName];
        if (typeof orig !== "function") continue;
        raw[methodName] = (...args: unknown[]) => {
          this.gestureDepth += 1;
          try {
            return (orig as (...a: unknown[]) => unknown).apply(control, args);
          } finally {
            this.gestureDepth -= 1;
          }
        };
      }

      control.on_input?.((...args: unknown[]) => {
        const prev = args.length >= 3 ? args[1] : undefined;
        const next = args.length >= 3 ? args[2] : control.get_value();
        this.handle_user_input(control, index, prev, next);
      });

      const originalSetValue = control.set_value.bind(control);
      const player = this;
      control.set_value = function (value: unknown): unknown {
        const ctx = player.run;
        // Programmatic tweens, user gestures, dry-run, seek and interpolation /
        // updater / reaction-driven writes apply synchronously and silently.
        if (player.gestureDepth > 0) {
          // User gesture write: never changes code's expectedValues.
          return originalSetValue(value);
        }
        if (
          player.programmaticDepth > 0 ||
          player.destroyed ||
          !ctx ||
          ctx.mode !== "live" ||
          ctx.inInterpolate ||
          ctx.inReaction
        ) {
          // Code/animation/reaction/programmatic writes update expected values.
          const res = originalSetValue(value);
          if (!player.destroyed && ctx && player.run === ctx) player.sync_expected_one(control, index);
          return res;
        }
        if (player.state !== "playing") {
          const res = originalSetValue(value);
          player.sync_expected_one(control, index);
          return res;
        }
        if (player.max_deviation() <= RUNNING_DEVIATION_THRESHOLD) {
          const res = originalSetValue(value);
          player.sync_expected_one(control, index);
          return res;
        }
        // Deviation too large: restore first, then apply this set_value. Only
        // unpause after the LAST queued set_value has finished.
        player.opsVersion += 1;
        const prevOps = player.pendingValueOps;
        const runCtx = ctx;
        const op = prevOps.then(() => player.run_restore_then_set_value(runCtx, control, index, value, originalSetValue));
        player.pendingValueOps = op.catch(() => undefined);
        return control;
      };
    });
  }

  private async run_restore_then_set_value(
    ctx: RunContext,
    control: InteractiveControlLike,
    index: number,
    value: unknown,
    originalSetValue: (v: unknown) => unknown,
  ): Promise<void> {
    if (this.destroyed || this.run !== ctx || ctx.scene.run_aborted()) return;
    const vAtStart = this.opsVersion;
    const shouldRestore = this.max_deviation() > RUNNING_DEVIATION_THRESHOLD;
    if (shouldRestore) {
      const wasInPlay = this.state === "playing" || this.state === "transition";
      ctx.scheduler?.set_paused(true);
      if (is_interactive_scene(ctx.scene)) ctx.scene.end_control_interaction();
      this.set_state("transition");
      const from = this.snapshot_controls();
      await this.run_value_tween(ctx, from, [...ctx.expectedValues], RUNNING_RESTORE_DURATION);
      if (this.destroyed || this.run !== ctx || ctx.scene.run_aborted()) return;
      this.with_programmatic(() => originalSetValue(value));
      this.sync_expected_one(control, index);
      this.run_reaction_pass(ctx);
      this.render_frame(ctx);
      // Only resume once no further queued set_value is still pending behind us.
      if (this.opsVersion === vAtStart) {
        if (wasInPlay && this.state === "transition") {
          this.set_state("playing");
          ctx.scheduler?.set_paused(false);
        } else if (this.state === "transition") {
          this.set_state("paused");
          ctx.scheduler?.set_paused(true);
        }
      }
    } else {
      this.with_programmatic(() => originalSetValue(value));
      this.sync_expected_one(control, index);
    }
  }

  private async run_value_tween(ctx: RunContext, from: unknown[], to: unknown[], durationSec: number): Promise<void> {
    const duration = Math.max(0, durationSec);
    const startWall = this.clock();
    for (;;) {
      if (this.destroyed || this.run !== ctx) return;
      // Pure wall-clock progress (rAF frequency never changes tween duration).
      const rawAlpha = duration > 0 ? Math.min(1, Math.max(0, (this.clock() - startWall) / 1000) / duration) : 1;
      const alpha = ease_smooth(rawAlpha);
      const count = Math.max(from.length, to.length);
      const nextValues: unknown[] = [];
      for (let i = 0; i < count; i += 1) nextValues.push(interpolate_value(from[i], to[i], alpha));
      if (is_interactive_scene(ctx.scene)) {
        const scene = ctx.scene;
        this.with_programmatic(() => scene.presentation_set_control_values(nextValues));
        this.run_reaction_pass(ctx);
        this.render_frame(ctx);
      }
      if (rawAlpha >= 1) break;
      await new Promise<void>((resolve) => this.wait_for_frame(() => resolve()));
    }
  }

  private handle_user_input(control: unknown, indexHint: number, _prev: unknown, next: unknown): void {
    if (this.destroyed || this.programmaticDepth > 0) return;
    const controls = this.control_list();
    const idx = controls.indexOf(control as never);
    const controlIndex = idx >= 0 ? idx : indexHint;
    if (controlIndex < 0) return;
    // Only paused edits are replayable; running blueprint edits are not.
    if (this.state === "paused" || this.state === "speaker-pause") {
      this.inputSeq += 1;
      this.userInputRecords.push({
        seq: this.inputSeq,
        timelineTime: this._timelineTime,
        pauseId: this.run?.activeSpeakerPauseId ?? null,
        controlIndex,
        value: clone_value(next),
      });
      if (this.run) this.run.userEditedSincePause = true;
      this.opts.on_records_change?.(this.get_user_input_records());
    }
    this.schedule_reaction_frame();
  }

  private apply_records_up_to(ctx: RunContext, time: number): void {
    const latest = new Map<number, unknown>();
    let count = 0;
    for (const record of this.userInputRecords) {
      if (record.timelineTime <= time + 1e-9) {
        latest.set(record.controlIndex, record.value);
        count += 1;
      }
    }
    const controls = this.control_list(ctx.scene);
    const batch: unknown[] = controls.map((c) => {
      try {
        return c.get_value();
      } catch {
        return undefined;
      }
    });
    for (const [idx, value] of latest) {
      if (idx >= 0 && idx < batch.length) batch[idx] = clone_value(value);
    }
    if (latest.size > 0 && is_interactive_scene(ctx.scene)) {
      const scene = ctx.scene;
      this.with_programmatic(() => scene.presentation_set_control_values(batch));
    }
    this.recordCursor = count;
  }

  private advance_live_records(): void {
    const ctx = this.run;
    if (!ctx || this.destroyed || !this.preservePauseInputFromCode()) {
      if (this.recordCursor >= this.userInputRecords.length) return;
      // Keep cursor advancing past stale timestamps without applying when not preserving.
      let i = this.recordCursor;
      while (i < this.userInputRecords.length && this.userInputRecords[i]!.timelineTime <= this._timelineTime + 1e-9) i += 1;
      this.recordCursor = i;
      return;
    }
    if (this.recordCursor >= this.userInputRecords.length) return;
    let lastApplicable = this.recordCursor - 1;
    for (let i = this.recordCursor; i < this.userInputRecords.length; i += 1) {
      if (this.userInputRecords[i]!.timelineTime <= this._timelineTime + 1e-9) lastApplicable = i;
      else break;
    }
    if (lastApplicable < this.recordCursor) return;
    const start = this.recordCursor;
    this.recordCursor = lastApplicable + 1;
    const batch: unknown[] = this.snapshot_controls();
    let touched = false;
    for (let i = start; i <= lastApplicable; i += 1) {
      const r = this.userInputRecords[i]!;
      if (r.controlIndex >= 0 && r.controlIndex < batch.length) {
        batch[r.controlIndex] = clone_value(r.value);
        touched = true;
      }
    }
    if (touched && is_interactive_scene(ctx.scene)) {
      const scene = ctx.scene;
      this.with_programmatic(() => scene.presentation_set_control_values(batch));
      this.schedule_reaction_frame();
    }
  }

  private skip_records_up_to(time: number): void {
    let i = this.recordCursor;
    while (i < this.userInputRecords.length && this.userInputRecords[i]!.timelineTime <= time + 1e-9) i += 1;
    this.recordCursor = i;
  }

  private schedule_reaction_frame(): void {
    if (this.reactionFrameQueued || this.destroyed) return;
    this.reactionFrameQueued = true;
    this.wait_for_frame(() => {
      this.reactionFrameQueued = false;
      if (this.destroyed || !this.run) return;
      this.run_reaction_pass(this.run);
      this.render_frame(this.run);
    });
  }
}
