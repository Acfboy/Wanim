/**
 * Video mode for wanim scenes: a controllable timeline over `play`/`wait`
 * segments with external pause/seek/play control and interactive pausing.
 *
 * Responsibilities:
 *  - `timeline`: total logical duration (seconds) plus the start time and
 *    duration of every `play` (for a host's progress bar and play dots),
 *    `self.pause()` speaker-pause points, and subcaptions;
 *  - transport: `play()`, `pause()`, `seek(time)` (fast-forwards earlier plays
 *    and steps frames to `time` at frame precision — any timeline position,
 *    not just play starts — plus play-state), and seamless resume on `play()`;
 *  - pause interaction: while paused (externally or via `self.pause()`), user
 *    control edits re-run reactions and redraw without advancing the timeline,
 *    and are recorded so seeking brings them back. On resume either keeps them
 *    (`preserve_pause_input`) or smoothly restores the code's values first;
 *  - running edits: during blueprint playback user adjustments re-run
 *    reactions; when code later calls `control.set_value(...)` and the controls
 *    deviate from code-expected values beyond a threshold, all controls smooth-
 *    tween back (off the timeline) and input loses focus;
 *  - cross-scene bridging: `get_user_input_records()` /
 *    `set_user_input_records()`, `post_message` timestamps via `on_message`,
 *    and `get_kv` backed by the host's synchronous `get_kv` callback.
 *
 * The player only knows ONE scene's timeline. Multi-scene sequencing ("幕") is
 * entirely owned by the outer host application.
 */
import type { Animation } from "../animation/animation.js";
import { apply_quality, construct_scene, default_camera_class, type SceneConstructor } from "../renderer/scene_runner.js";
import { CanvasSceneRenderer } from "../renderer/canvas_renderer.js";
import { backgroundCss } from "../renderer/canvas.js";
import { Camera } from "../camera/camera.js";
import type { Mobject } from "../mobject/mobject.js";
import { Scene, type SceneVideoHooks } from "../scene/scene.js";
import type { InteractiveScene } from "../scene/interactive_scene.js";
import { NullInteractiveHost, type InteractiveHost } from "./host.js";
import { DomInteractiveHost } from "./dom_host.js";
import {
  normalize_presentation_theme,
  prefers_dark_colour_scheme,
  resolve_presentation_theme,
  type PresentationThemePreference,
} from "./config.js";
import type { RenderScheduler, FrameSchedulerOptions } from "../utils/scheduler.js";
import { is_thenable } from "../utils/scheduler.js";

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
}

export interface PauseMarker {
  pauseId: number;
  time: number;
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

export interface VideoSettings {
  /** Keep paused user edits on resume (default false: smooth-restore first). */
  preserve_pause_input: boolean;
  /** Duration of the off-timeline restore tween on resume (seconds, default 0.45). */
  pause_restore_duration: number;
  /** Normalized deviation threshold for running-restore (default 0.1). */
  running_deviation_threshold: number;
  /** Max duration of the running-restore tween (seconds, default 0.5, <= 0.5). */
  running_restore_duration: number;
}

export type VideoSettingsInput = Partial<VideoSettings>;

export interface VideoMessageEvent {
  key: unknown;
  value: unknown;
  timelineTime: number;
  pauseId: number | null;
}

export interface VideoPlayerOptions {
  quality?: string;
  fps?: number;
  background?: string;
  theme?: PresentationThemePreference;
  autoplay?: boolean;
  settings?: VideoSettingsInput;
  initial_records?: UserInputRecord[];
  /** DOM host override; mainly for tests (defaults to DomInteractiveHost in browser). */
  host?: InteractiveHost;
  /** Frame timing overrides (defaults to requestAnimationFrame at 30 fps). */
  frameSchedulerOptions?: FrameSchedulerOptions;
  /** Wall clock for transitions and static waits (default performance.now). */
  now?: () => number;
  on_state_change?: (state: VideoPlayerState) => void;
  on_time_update?: (time: number) => void;
  on_message?: (message: VideoMessageEvent) => void;
  on_records_change?: (records: UserInputRecord[]) => void;
  get_kv?: (key: unknown, defaultValue: unknown, context: { time: number; pauseId: number | null }) => unknown;
  on_error?: (error: unknown) => void;
  /** Called whenever a scene instance is constructed (seek rebuild or start). */
  on_scene_ready?: (scene: Scene) => void;
}

/** Controller surface exposed through `mode: "video"` presentations. */
export interface VideoController {
  readonly timeline: VideoTimeline;
  readonly state: VideoPlayerState;
  play(): void;
  pause(): void;
  seek(time: number, opts?: { autoplay?: boolean }): Promise<void>;
  set_settings(settings: VideoSettingsInput): void;
  get_user_input_records(): UserInputRecord[];
  set_user_input_records(records: UserInputRecord[]): void;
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

interface PlayHookState {
  playStartTime: number;
  duration: number;
  kind: "play" | "wait";
  activeAnimations: Animation[];
}

class SeekSupersededError extends Error {
  constructor() {
    super("Video seek superseded");
    this.name = "SeekSupersededError";
  }
}

class SpeakerPauseCancelledError extends Error {
  constructor() {
    super("Speaker pause cancelled");
    this.name = "SpeakerPauseCancelledError";
  }
}

const PAUSE_RESTORE_DURATION = 0.4;
const RUNNING_DEVIATION_THRESHOLD = 0.1;
const RUNNING_RESTORE_DURATION = 0.4;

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
 * Scheduler driving `play_internal_async` for video mode: blocks on a pause
 * gate (without cancelling the play Promise, so animations stay half-drawn),
 * and paces frames to the target fps on wall time. `last_frame_dt` reports the
 * active (unpaused) seconds elapsed since the previous frame.
 */
export class VideoScheduler implements RenderScheduler {
  readonly async = true;
  last_frame_dt = 0;
  private _cancelled = false;
  private _paused = false;
  private _fastForward = false;
  private pauseWaiters: Array<() => void> = [];
  private readonly interval: number;
  private readonly tolerance: number;
  private readonly wait_for_frame: (cb: (time: number) => void) => void;
  private readonly clock: () => number;
  private lastFrameAt: number;

  constructor(fps: number, options: FrameSchedulerOptions = {}) {
    const rate = fps > 0 ? fps : 30;
    this.interval = 1000 / rate;
    this.tolerance = Math.max(0, options.tolerance_ms ?? 1);
    this.wait_for_frame = options.wait_for_frame ?? default_wait_for_frame;
    this.clock = options.now ?? default_now;
    this.lastFrameAt = this.clock();
  }

  get cancelled(): boolean {
    return this._cancelled;
  }

  get paused(): boolean {
    return this._paused;
  }

  /** During seek frame-stepping: next_frame() resolves immediately (microtask only). */
  set_fast_forward(active: boolean): void {
    this._fastForward = active;
    if (!active) this.lastFrameAt = this.clock();
  }

  set_paused(paused: boolean): void {
    if (this._paused === paused) return;
    this._paused = paused;
    if (!paused) {
      this.lastFrameAt = this.clock();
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
    if (this._fastForward) return;
    await this.wait_while_paused();
    if (this._cancelled || this.interval <= 0) return;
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
        this.last_frame_dt = Math.min(0.25, Math.max(0, elapsed / 1000));
        return;
      }
    }
  }

  cancel(): void {
    this._cancelled = true;
    this.release_pause_waiters();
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

export class VideoPlayer implements VideoController {
  readonly ready: Promise<VideoTimeline>;
  state: VideoPlayerState = "idle";
  timeline: VideoTimeline = { duration: 0, plays: [], pauses: [], subcaptions: [] };

  private readonly canvas: HTMLCanvasElement;
  private readonly sceneClass: SceneConstructor;
  private readonly opts: VideoPlayerOptions;
  private readonly fps: number;
  private readonly clock: () => number;
  private readonly wait_for_frame: (cb: (time: number) => void) => void;
  private settings: VideoSettings;
  private interactiveHost: InteractiveHost | null = null;
  private ownsHost = false;

  private scene: Scene | null = null;
  private renderer: CanvasSceneRenderer | null = null;
  private sceneAbort: AbortController | null = null;
  private scheduler: VideoScheduler | null = null;
  private runToken = 0;
  private destroyed = false;
  private timelineReady = false;
  private dryRunning = false;
  private seeking = false;
  private seekSwitchedToLive = false;
  private transitioning = false;
  private speakerPauseResolve: (() => void) | null = null;
  private speakerPauseReject: ((error: unknown) => void) | null = null;

  private currentPhaseKind: "blueprint" | "construct" = "construct";
  private activePauseId: number | null = null;
  private pauseCounter = 0;
  private dryPauseCounter = 0;
  private inputSeq = 0;

  private playHook: PlayHookState = { playStartTime: 0, duration: 0, kind: "play", activeAnimations: [] };
  private nextPlayStartTime = 0;
  private playCounterForRun = 0;
  private seekTargetIndex = 0;
  private seekingInTargetPlay = false;
  private staticWaitOffset = 0;
  private userEditedSincePause = false;
  private baselineBeforePause: unknown[] = [];

  private expectedValues: unknown[] = [];
  private userInputRecords: UserInputRecord[] = [];
  private recordCursor = 0;
  private wrappedControls = new WeakSet<object>();
  private isProgrammaticWrite = false;
  private userInputGeneration = 0;
  private reactionFrameQueued = false;
  private inUserGestureCall = false;
  private pendingValueOps: Promise<void> = Promise.resolve();
  private _timelineTime = 0;

  constructor(sceneClass: SceneConstructor, canvas: HTMLCanvasElement, options: VideoPlayerOptions = {}) {
    this.sceneClass = sceneClass;
    this.canvas = canvas;
    this.opts = options;
    this.clock = options.now ?? default_now;
    this.wait_for_frame = options.frameSchedulerOptions?.wait_for_frame ?? default_wait_for_frame;
    this.fps = options.fps ?? options.frameSchedulerOptions?.fps ?? 30;
    this.settings = {
      preserve_pause_input: false,
      pause_restore_duration: PAUSE_RESTORE_DURATION,
      running_deviation_threshold: RUNNING_DEVIATION_THRESHOLD,
      running_restore_duration: RUNNING_RESTORE_DURATION,
    };
    this.userInputRecords = (options.initial_records ?? []).map((r) => ({
      ...r,
      value: clone_value(r.value),
    }));
    this.userInputRecords.sort((a, b) => a.seq - b.seq);
    this.inputSeq = this.userInputRecords.reduce((max, r) => Math.max(max, r.seq), 0);
    this.ready = this.initialize(options.autoplay ?? true);
  }

  private async initialize(autoplay: boolean): Promise<VideoTimeline> {
    try {
      this.timeline = await this.runDryRun();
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
    if (this.destroyed || this.transitioning) return;
    if (this.state !== "playing") return;
    this.scheduler?.set_paused(true);
    this.baselineBeforePause = this.snapshot_controls();
    this.userEditedSincePause = false;
    this.set_state("paused");
    this.render_current_frame();
    this.emit_time();
  }

  async seek(time: number, opts: { autoplay?: boolean } = {}): Promise<void> {
    if (this.destroyed) return;
    if (!this.timelineReady) await this.ready.catch(() => undefined);
    if (this.destroyed) return;
    return this.seekInternal(time, opts.autoplay ?? false);
  }

  private async seekInternal(time: number, autoplay: boolean): Promise<void> {
    this.runToken += 1;
    const token = this.runToken;
    this.abort_current_run();

    const duration = this.timeline.duration;
    const targetTime = Math.max(0, Math.min(duration, Number.isFinite(time) ? time : 0));
    let targetPlayIndex = this.find_play_index_at(targetTime);
    if (this.timeline.plays.length > 0) {
      targetPlayIndex = Math.min(targetPlayIndex, this.timeline.plays.length - 1);
    }

    this.seeking = true;
    this.seekingInTargetPlay = false;
    this.seekSwitchedToLive = false;
    this.seekTargetIndex = targetPlayIndex;
    const targetOffset = Math.max(0, targetTime - (this.timeline.plays[targetPlayIndex]?.start ?? 0));
    this.recordCursor = 0;
    this.currentPhaseKind = "construct";
    this.activePauseId = null;
    this.pauseCounter = 0;
    this._timelineTime = 0;
    this.set_state("seeking");

    // Per-seek closure: never stored on `this`, so a superseded run unwinding
    // later can only resolve its OWN promise and never touches the new seek.
    let settledReached = false;
    let settleReached!: () => void;
    const seekReached = new Promise<void>((resolve) => {
      settleReached = () => {
        if (settledReached) return;
        settledReached = true;
        resolve();
      };
    });
    const plan: SeekPlan = {
      index: targetPlayIndex,
      offsetInPlay: targetOffset,
      autoplay,
      onReached: settleReached,
    };
    const { scene, renderer } = this.create_scene_instance(true, plan);
    this.scene = scene;
    this.renderer = renderer;
    renderer.set_skip_animations(true);
    renderer.drawFrames = false;
    scene.set_run_scheduler(null);
    this.nextPlayStartTime = 0;
    this.playCounterForRun = 0;

    const runPhases = (async () => {
      try {
        scene.setup();
        const phases = this.get_phases(scene);
        for (const phase of phases) {
          if (this.destroyed || token !== this.runToken || this.scene !== scene) return;
          this.currentPhaseKind = phase.kind;
          await this.run_phase_call(scene, phase);
        }
        if (this.destroyed || token !== this.runToken || this.scene !== scene) return;
        this.seeking = false;
        renderer.set_skip_animations(false);
        renderer.drawFrames = true;
        if (!this.seekSwitchedToLive) {
          // Scene had zero plays (or fewer than dry-run): settle and draw.
          this.ensure_controls_wired(scene);
          this.capture_expected_from_current(scene);
          this.apply_records_up_to(this.timelineTime, scene);
          this.baselineBeforePause = this.snapshot_controls();
          this.userEditedSincePause = false;
          this.run_reaction_pass(scene);
        }
        this.render_frame(scene, renderer);
        this.emit_time();
        this.set_state("ended");
      } catch (error) {
        if (this.destroyed || token !== this.runToken || this.scene !== scene) return;
        if (error instanceof SeekSupersededError || error instanceof SpeakerPauseCancelledError || scene.run_aborted()) {
          return;
        }
        this.seeking = false;
        this.set_state("error");
        this.opts.on_error?.(error);
      } finally {
        settleReached();
      }
    })();
    void runPhases;
    return seekReached;
  }

  set_settings(input: VideoSettingsInput): void {
    void input;
    // Hardcoded by video-mode design (restore 0.4s, deviation threshold 0.1);
    // preserve_pause_input is controlled from Python user code. Kept as a
    // compatibility no-op on the controller surface.
  }

  get_settings(): VideoSettings {
    return { ...this.settings, preserve_pause_input: this.preservePauseInputFromCode() };
  }

  get_user_input_records(): UserInputRecord[] {
    return this.userInputRecords.map((r) => ({ ...r, value: clone_value(r.value) }));
  }

  /** Current position on the scene's logical timeline (seconds). */
  get currentTime(): number {
    return this._timelineTime;
  }

  /** Whether controls currently accept pointer interaction. */
  get controls_enabled(): boolean {
    return this.is_control_interaction_allowed();
  }

  set_user_input_records(records: UserInputRecord[]): void {
    this.userInputRecords = records.map((r) => ({ ...r, value: clone_value(r.value) }));
    this.userInputRecords.sort((a, b) => a.seq - b.seq);
    this.inputSeq = this.userInputRecords.reduce((max, r) => Math.max(max, r.seq), this.inputSeq);
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.runToken += 1;
    this.abort_current_run();
    if (this.ownsHost) {
      (this.interactiveHost as unknown as { dispose?: () => void } | null)?.dispose?.();
    } else {
      this.interactiveHost?.endTextEdit();
    }
    this.interactiveHost = null;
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

  private set_state(next: VideoPlayerState): void {
    if (this.state === next) return;
    this.state = next;
    this.opts.on_state_change?.(this.state);
  }

  private emit_time(): void {
    this.opts.on_time_update?.(this.timelineTime);
  }

  private get timelineTime(): number {
    return this._timelineTime;
  }
  private set timelineTime(value: number) {
    this._timelineTime = value;
  }

  // --- scene / renderer construction ---------------------------------------

  private ensure_host(): InteractiveHost {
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
        /* fall through to headless host */
      }
    }
    this.interactiveHost = new NullInteractiveHost();
    return this.interactiveHost;
  }

  private create_scene_instance(forFastForward: boolean, seekPlan?: SeekPlan): { scene: Scene; renderer: CanvasSceneRenderer } {
    apply_quality(this.opts.quality ?? "-qm");
    const sceneClass = this.sceneClass;
    const cameraClass = default_camera_class(sceneClass);
    const camera = new cameraClass() as Camera;
    if (this.opts.background !== undefined) camera.background_color = this.opts.background;
    const pixelRatio = 1;
    const canvas = this.canvas;
    canvas.width = Math.max(1, Math.round(camera.pixel_width * pixelRatio));
    canvas.height = Math.max(1, Math.round(camera.pixel_height * pixelRatio));
    if (canvas.style && canvas.style.aspectRatio === "") {
      canvas.style.aspectRatio = `${camera.pixel_width} / ${camera.pixel_height}`;
    }
    const ctx = canvas.getContext("2d", { alpha: camera.background_opacity < 1 });
    if (ctx === null) throw new Error("2d canvas context unavailable");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = backgroundCss({
      background_color: camera.background_color.to_hex(),
      background_opacity: camera.background_opacity,
    });
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const abortController = new AbortController();
    this.sceneAbort = abortController;
    const renderer = new CanvasSceneRenderer("", {
      camera_class: cameraClass,
      ctx,
      drawFrames: !forFastForward,
      recordFrames: false,
      abortSignal: abortController.signal,
      pixelRatio,
    });
    if (this.opts.background !== undefined) renderer.camera.background_color = this.opts.background;
    const scene = construct_scene(sceneClass, renderer as never);
    scene.theme = resolve_presentation_theme(
      normalize_presentation_theme(this.opts.theme),
      prefers_dark_colour_scheme(),
    );
    if (is_interactive_scene(scene)) {
      scene.interactive_host = this.ensure_host();
      scene.interaction_gate = () => this.is_control_interaction_allowed();
      scene.attach_host(scene.interactive_host);
    }
    scene.message_sink = (key, value) => {
      if (this.dryRunning || scene.run_aborted()) return;
      if (!this.seeking && this.scene !== scene) return;
      this.opts.on_message?.({
        key,
        value,
        timelineTime: this.timelineTime,
        pauseId: this.activePauseId,
      });
    };
    scene.kv_getter = (key, defaultValue) => {
      if (!this.opts.get_kv) return defaultValue;
      return this.opts.get_kv(key, defaultValue, {
        time: this.timelineTime,
        pauseId: this.activePauseId,
      });
    };
    scene.video_pause_handler = () => this.handle_video_pause(scene);
    scene.video_hooks = this.create_video_hooks(scene, renderer, seekPlan);
    this.opts.on_scene_ready?.(scene);
    return { scene, renderer };
  }

  private is_control_interaction_allowed(): boolean {
    if (this.transitioning || this.seeking || this.destroyed) return false;
    if (this.state === "paused" || this.state === "speaker-pause") return true;
    if (this.state === "playing" && this.currentPhaseKind === "blueprint") return true;
    return false;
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
      const result = phase.run.call(scene);
      if (is_thenable(result)) await result;
    }
  }

  private abort_current_run(): void {
    this.scheduler?.cancel();
    this.scene?.run_scheduler?.cancel();
    const rejectPause = this.speakerPauseReject;
    this.speakerPauseResolve = null;
    this.speakerPauseReject = null;
    if (rejectPause) rejectPause(new SpeakerPauseCancelledError());
    this.sceneAbort?.abort();
    this.sceneAbort = null;
    const renderer = this.renderer;
    this.renderer = null;
    this.scene = null;
    this.scheduler = null;
    this.seeking = false;
    this.seekingInTargetPlay = false;
    this.seekSwitchedToLive = false;
    this.wrappedControls = new WeakSet<object>();
    this.expectedValues = [];
    this.reactionFrameQueued = false;
    this.playHook = { playStartTime: 0, duration: 0, kind: "play", activeAnimations: [] };
    renderer?.dispose();
  }

  // --- dry-run timeline discovery ------------------------------------------

  private async runDryRun(): Promise<VideoTimeline> {
    this.dryRunning = true;
    this.dryPauseCounter = 0;
    const plays: PlayMarker[] = [];
    const pauseMarkers: PauseMarker[] = [];
    let logicalTime = 0;
    let dryPlayStart = 0;
    try {
      const { scene, renderer } = this.create_scene_instance(true);
      renderer.set_skip_animations(true);
      renderer.drawFrames = false;
      scene.set_run_scheduler(null);
      scene.video_hooks = {
        before_play: (s, duration) => {
          dryPlayStart = logicalTime;
          const kind =
            (s as unknown as { phase_kind?: "blueprint" | "construct" }).phase_kind ?? "construct";
          const anims = (s.animations ?? []) as Animation[];
          const isWait = all_wait_animations(anims);
          plays.push({
            index: plays.length,
            start: dryPlayStart,
            duration,
            kind: isWait ? "wait" : "play",
            phaseKind: kind,
          });
          logicalTime += duration;
          this._timelineTime = dryPlayStart;
        },
        on_play_frame: () => {},
        after_play: () => {
          this._timelineTime = logicalTime;
        },
        play_static_wait: async (_s, duration) => {
          void _s;
          logicalTime = dryPlayStart + duration;
        },
      };
      scene.video_pause_handler = async () => {
        this.dryPauseCounter += 1;
        pauseMarkers.push({ pauseId: this.dryPauseCounter, time: logicalTime });
      };
      scene.setup();
      const phases = this.get_phases(scene);
      for (const phase of phases) {
        await this.run_phase_call(scene, phase);
      }
      const writerSubs = (renderer.file_writer?.subcaptions ?? []) as Array<{
        content: string;
        start: number;
        end: number;
      }>;
      const sceneSubs = (scene.subcaptions ?? []) as Array<{ content: string; start: number; end: number }>;
      const rawSubs = writerSubs.length > 0 ? writerSubs : sceneSubs;
      const subcaptions: VideoSubcaption[] = rawSubs.map((s) => ({
        content: String(s.content),
        start: Math.max(0, s.start),
        end: Math.max(Math.max(0, s.start), s.end),
      }));
      renderer.dispose();
      return {
        duration: logicalTime,
        plays,
        pauses: pauseMarkers,
        subcaptions,
      };
    } finally {
      this.dryRunning = false;
    }
  }

  // --- live / seek video hooks ---------------------------------------------

  private create_video_hooks(scene: Scene, renderer: CanvasSceneRenderer, seekPlan?: SeekPlan): SceneVideoHooks {
    return {
      before_play: async (s, duration, skipping) => {
        if (this.scene !== s || s.run_aborted()) throw new SeekSupersededError();
        // A deferred code `set_value` doing a pre-set restore must finish its
        // restore + set_value before the next play in user code starts.
        if (this.pendingValueOps) await this.pendingValueOps;
        if (this.scene !== s || s.run_aborted()) throw new SeekSupersededError();
        const playIdx = this.playCounterForRun;
        this.playCounterForRun += 1;
        this.playHook.playStartTime = this.nextPlayStartTime;
        this.playHook.duration = duration;
        const anims = (s.animations ?? []) as Animation[];
        this.playHook.kind = all_wait_animations(anims) ? "wait" : "play";
        this.playHook.activeAnimations = [...anims];
        this.nextPlayStartTime += duration;
        this.timelineTime = this.playHook.playStartTime;

        if (seekPlan && this.scene === s && this.seeking && !this.seekingInTargetPlay) {
          if (playIdx < seekPlan.index && skipping) return;
          if (playIdx === seekPlan.index) {
            // Reached the target play. Switch animations off skip_animations so
            // frames step normally, and keep drawing off while stepping to the
            // requested offset. This same `construct` keeps running so Play can
            // continue seamlessly from whatever frame we land on.
            this.seekSwitchedToLive = true;
            this.scheduler = new VideoScheduler(this.fps, {
              ...this.opts.frameSchedulerOptions,
              now: this.clock,
            });
            s.set_run_scheduler(this.scheduler);
            renderer.set_skip_animations(false);
            this.ensure_controls_wired(s);

            const atStart = seekPlan.offsetInPlay <= 1e-4;
            if (atStart) {
              this.arriveAtTarget(s, renderer, seekPlan);
            } else if (this.playHook.kind === "wait" && s.is_current_animation_frozen_frame()) {
              // Static wait is handled by play_static_wait below with an offset.
              this.seeking = false; // let play_static_wait take its non-skip path
              this.seekingInTargetPlay = true;
              this.staticWaitOffset = seekPlan.offsetInPlay;
              renderer.drawFrames = false;
              this.scheduler.set_fast_forward(true);
            } else {
              // Step play frames with the fast scheduler; on_play_frame detects arrival.
              this.seekingInTargetPlay = true;
              renderer.drawFrames = false;
              this.scheduler.set_fast_forward(true);
            }
          } else {
            throw new SeekSupersededError();
          }
        } else if (this.scene === s) {
          this.ensure_controls_wired(s);
        }
      },
      on_play_frame: (s, t, duration) => {
        if (this.scene !== s) return;
        if (this.seekingInTargetPlay && seekPlan) {
          const clamped = Math.max(0, Math.min(duration, t));
          this.timelineTime = this.playHook.playStartTime + clamped;
          // Nearest logical frame to requested offset (within half a frame).
          if (clamped + 0.5 / this.fps >= seekPlan.offsetInPlay || clamped >= duration - 1e-4) {
            this.arriveAtTarget(s, renderer, seekPlan);
          }
          return;
        }
        if (this.seeking) return;
        const clamped = Math.max(0, Math.min(duration, t));
        this.timelineTime = this.playHook.playStartTime + clamped;
        this.advance_live_records();
        this.emit_time();
      },
      after_play: (s, interrupted) => {
        if (this.scene !== s) return;
        // Safety net for offsets in the last half-frame of a dynamic play:
        // if play_internal finished before on_play_frame triggered, land on
        // the play's end state (also the next segment's position) cleanly.
        if (this.seekingInTargetPlay && seekPlan && !interrupted) {
          this.timelineTime = this.playHook.playStartTime + this.playHook.duration;
          this.arriveAtTarget(s, renderer, seekPlan, { skipDraw: true, forcePaused: true });
          this.render_frame(s, renderer);
          return;
        }
        this.playHook.activeAnimations = [];
        this.timelineTime = this.playHook.playStartTime + this.playHook.duration;
        if (!interrupted && !this.seeking) {
          this.render_frame(s, renderer);
          this.emit_time();
        }
      },
      play_static_wait: async (s, duration) => {
        if (this.seeking) {
          this.timelineTime = this.playHook.playStartTime + duration;
          return;
        }
        const scheduler = this.scheduler;
        const startOffset = Math.max(0, Math.min(duration, this.staticWaitOffset));
        this.staticWaitOffset = 0;
        if (startOffset > 0 && seekPlan) {
          // Pausing mid-static-wait during a seek: settle and draw right at startOffset.
          this.seekingInTargetPlay = false;
          this.timelineTime = this.playHook.playStartTime + startOffset;
          renderer.set_skip_animations(false);
          renderer.drawFrames = true;
          this.scheduler?.set_fast_forward(false);
          this.capture_expected_from_current(s);
          this.apply_records_up_to(this.timelineTime, s);
          this.baselineBeforePause = this.snapshot_controls();
          this.userEditedSincePause = false;
          this.run_reaction_pass(s);
          this.render_frame(s, renderer);
          this.scheduler?.set_paused(!seekPlan.autoplay);
          this.set_state(seekPlan.autoplay ? "playing" : "paused");
          this.emit_time();
          seekPlan.onReached();
        } else {
          this.timelineTime = this.playHook.playStartTime + startOffset;
          this.render_frame(s, renderer);
          this.emit_time();
        }
        let logical = startOffset;
        while (logical < duration && !scheduler?.cancelled && this.scene === s) {
          if (scheduler) {
            await scheduler.next_frame();
            if (scheduler.cancelled || this.scene !== s) break;
            logical += scheduler.last_frame_dt > 0 ? scheduler.last_frame_dt : 1 / this.fps;
          } else {
            await new Promise<void>((resolve) => this.wait_for_frame(() => resolve()));
            logical += 1 / this.fps;
          }
          this.timelineTime = this.playHook.playStartTime + Math.min(duration, logical);
          this.advance_live_records();
          this.emit_time();
        }
        if (!scheduler?.cancelled && this.scene === s) {
          this.timelineTime = this.playHook.playStartTime + duration;
          this.render_frame(s, renderer);
          this.emit_time();
        }
      },
    };
  }

  private arriveAtTarget(
    s: Scene,
    renderer: CanvasSceneRenderer,
    plan: SeekPlan,
    options: { skipDraw?: boolean; forcePaused?: boolean } = {},
  ): void {
    this.seeking = false;
    this.seekingInTargetPlay = false;
    this.staticWaitOffset = 0;
    this.playHook.activeAnimations = options.skipDraw ? [] : [...(s.animations ?? [])] as Animation[];
    renderer.set_skip_animations(false);
    renderer.drawFrames = true;
    this.scheduler?.set_fast_forward(false);
    this.ensure_controls_wired(s);
    this.capture_expected_from_current(s);
    this.apply_records_up_to(this.timelineTime, s);
    this.baselineBeforePause = this.snapshot_controls();
    this.userEditedSincePause = false;
    this.run_reaction_pass(s);
    if (!options.skipDraw) this.render_frame(s, renderer);
    const autoplayNow = options.forcePaused ? false : plan.autoplay;
    this.scheduler?.set_paused(!autoplayNow);
    this.set_state(autoplayNow ? "playing" : "paused");
    this.emit_time();
    plan.onReached();
  }

  private async resumePlayback(): Promise<void> {
    if (this.destroyed || this.transitioning) return;
    if (this.state === "playing") return;
    if (this.state === "ended") {
      await this.seekInternal(0, true);
      return;
    }
    if (this.state !== "paused" && this.state !== "speaker-pause") return;

    const needsRestore =
      !this.preservePauseInputFromCode() &&
      (this.userEditedSincePause || this.is_deviated_from_expected());
    if (needsRestore) {
      this.transitioning = true;
      this.scheduler?.set_paused(true);
      if (this.scene && is_interactive_scene(this.scene)) this.scene.end_control_interaction();
      this.set_state("transition");
      const from = this.snapshot_controls();
      const to = [...this.baselineBeforePause];
      await this.run_value_tween(from, to, PAUSE_RESTORE_DURATION);
      this.transitioning = false;
      if (this.destroyed) return;
      this.skip_records_up_to(this.timelineTime);
    }

    this.userEditedSincePause = false;
    this.set_state("playing");
    this.scheduler?.set_paused(false);
    if (this.activePauseId !== null || this.speakerPauseResolve !== null) {
      this.activePauseId = null;
      const resolve = this.speakerPauseResolve;
      this.speakerPauseResolve = null;
      this.speakerPauseReject = null;
      resolve?.();
    }
  }

  private async handle_video_pause(scene: Scene): Promise<void> {
    // Ignore stale constructs unwinding from a cancelled seek/abort: once a
    // scheduler is cancelled `play` returns early and `construct` rushes on,
    // potentially hitting a `self.pause()` from the OLD scene after the NEW
    // seek has already finished. Only the live current scene may pause us.
    if (this.scene !== scene || scene.run_aborted()) return;
    if (this.seeking || this.dryRunning || this.destroyed) return;
    this.pauseCounter += 1;
    const pauseId = this.pauseCounter;
    this.activePauseId = pauseId;
    this.scheduler?.set_paused(true);
    this.baselineBeforePause = this.snapshot_controls();
    this.userEditedSincePause = false;
    this.set_state("speaker-pause");
    this.render_frame(scene, this.renderer!);
    this.emit_time();
    await new Promise<void>((resolve, reject) => {
      this.speakerPauseResolve = resolve;
      this.speakerPauseReject = reject;
    });
  }

  // --- controls, reactions and value tweens --------------------------------

  private control_list(scene: Scene | null = this.scene): InteractiveControlLike[] {
    if (scene === null || !is_interactive_scene(scene)) return [];
    return scene.get_interactive_controls() as unknown as InteractiveControlLike[];
  }

  private preservePauseInputFromCode(): boolean {
    const s = this.scene as unknown as {
      preserve_pause_input?: unknown;
      PRESERVE_PAUSE_INPUT?: unknown;
    } | null;
    if (typeof s?.preserve_pause_input === "boolean") return s.preserve_pause_input;
    if (typeof s?.PRESERVE_PAUSE_INPUT === "boolean") return s.PRESERVE_PAUSE_INPUT;
    return false;
  }

  private snapshot_controls(): unknown[] {
    return this.control_list().map((control) => {
      try {
        return clone_value(control.get_value());
      } catch {
        return undefined;
      }
    });
  }

  private capture_expected_from_current(scene: Scene): void {
    this.expectedValues = this.control_list(scene).map((control) => {
      try {
        return clone_value(control.get_value());
      } catch {
        return undefined;
      }
    });
  }

  private max_deviation(): number {
    if (this.expectedValues.length === 0) return 0;
    const current = this.snapshot_controls();
    const controls = this.control_list();
    let max = 0;
    for (let i = 0; i < this.expectedValues.length; i += 1) {
      const d = values_distance(current[i], this.expectedValues[i], controls[i]);
      if (d > max) max = d;
    }
    return max;
  }

  private is_deviated_from_expected(): boolean {
    return this.max_deviation() > 1e-4;
  }

  private handle_user_input(control: unknown, indexHint: number, _prev: unknown, next: unknown): void {
    if (this.destroyed || this.dryRunning || this.isProgrammaticWrite) return;
    const controls = this.control_list();
    const idx = controls.indexOf(control as never);
    const controlIndex = idx >= 0 ? idx : indexHint;
    if (controlIndex < 0) return;
    // Only paused edits are replayable (task 2.1 / 5). Running modifications
    // during blueprint playback re-run reactions immediately but are NOT
    // recorded for later replay (task 2.4).
    const isPausedState = this.state === "paused" || this.state === "speaker-pause";
    if (isPausedState) {
      this.inputSeq += 1;
      this.userInputRecords.push({
        seq: this.inputSeq,
        timelineTime: this.timelineTime,
        pauseId: this.activePauseId,
        controlIndex,
        value: clone_value(next),
      });
      this.userEditedSincePause = true;
      this.opts.on_records_change?.(this.get_user_input_records());
    }
    this.schedule_reaction_frame();
  }

  private sync_expected_one(control: InteractiveControlLike, indexHint: number): void {
    const controls = this.control_list();
    const idx = controls.indexOf(control);
    const controlIndex = idx >= 0 ? idx : indexHint;
    if (controlIndex < 0 || controlIndex >= controls.length) return;
    try {
      this.expectedValues[controlIndex] = clone_value(controls[controlIndex]!.get_value());
    } catch {
      /* ignore */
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
          const prev = this.inUserGestureCall;
          this.inUserGestureCall = true;
          try {
            return (orig as (...a: unknown[]) => unknown).apply(control, args);
          } finally {
            this.inUserGestureCall = prev;
          }
        };
      }

      control.on_input?.((...args: unknown[]) => {
        const prev = args.length >= 3 ? args[1] : undefined;
        const next = args.length >= 3 ? args[2] : control.get_value();
        if (!this.isProgrammaticWrite) this.userInputGeneration += 1;
        this.handle_user_input(control, index, prev, next);
      });

      const originalSetValue = control.set_value.bind(control);
      const player = this;
      control.set_value = function (value: unknown): unknown {
        // Programmatic tweens/restores, gestures on controls, dry-run and seek
        // apply synchronously and never trigger the code-deviation restore.
        if (player.isProgrammaticWrite || player.dryRunning || player.seeking || player.inUserGestureCall || player.destroyed) {
          return originalSetValue(value);
        }
        if (player.state !== "playing" || player.transitioning) {
          const res = originalSetValue(value);
          player.sync_expected_one(control, index);
          return res;
        }
        // Code-initiated set_value during playback: compare CURRENT values to
        // expected BEFORE applying set_value; if deviation is large, restore
        // first, then apply set_value.
        if (player.max_deviation() <= RUNNING_DEVIATION_THRESHOLD) {
          const res = originalSetValue(value);
          player.sync_expected_one(control, index);
          return res;
        }
        const prevOps = player.pendingValueOps;
        const runScene = player.scene;
        const op = prevOps.then(() => player.run_restore_then_set_value(control, index, value, originalSetValue, runScene));
        player.pendingValueOps = op.catch(() => undefined);
        return control;
      };
    });
  }

  private async run_restore_then_set_value(
    control: InteractiveControlLike,
    index: number,
    value: unknown,
    originalSetValue: (v: unknown) => unknown,
    runScene: Scene | null,
  ): Promise<void> {
    if (this.destroyed || runScene === null || this.scene !== runScene) return;
    const token = this.runToken;
    const shouldRestore = this.max_deviation() > RUNNING_DEVIATION_THRESHOLD;
    if (shouldRestore) {
      const wasInPlay = this.state === "playing" || this.state === "transition";
      this.transitioning = true;
      this.scheduler?.set_paused(true);
      if (is_interactive_scene(runScene)) runScene.end_control_interaction();
      this.set_state("transition");
      try {
        const from = this.snapshot_controls();
        await this.run_value_tween(from, [...this.expectedValues], RUNNING_RESTORE_DURATION);
      } finally {
        this.transitioning = false;
      }
      // Superseded by a seek/rebuild while tweening: do not touch new scene.
      if (this.destroyed || token !== this.runToken || this.scene !== runScene) return;
      this.isProgrammaticWrite = true;
      try {
        originalSetValue(value);
      } finally {
        this.isProgrammaticWrite = false;
      }
      this.sync_expected_one(control, index);
      this.run_reaction_pass(runScene);
      if (this.renderer) this.render_frame(runScene, this.renderer);
      if (wasInPlay && this.state === "transition") {
        this.set_state("playing");
        this.scheduler?.set_paused(false);
      } else if (this.state === "transition") {
        this.set_state(wasInPlay ? "playing" : "paused");
        if (!wasInPlay) this.scheduler?.set_paused(true);
      }
    } else {
      this.isProgrammaticWrite = true;
      try {
        originalSetValue(value);
      } finally {
        this.isProgrammaticWrite = false;
      }
      this.sync_expected_one(control, index);
    }
  }

  private apply_records_up_to(time: number, scene: Scene): void {
    const latest = new Map<number, unknown>();
    let count = 0;
    for (const record of this.userInputRecords) {
      if (record.timelineTime <= time + 1e-9) {
        latest.set(record.controlIndex, record.value);
        count += 1;
      }
    }
    const controls = this.control_list(scene);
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
    if (latest.size > 0 && is_interactive_scene(scene)) {
      this.isProgrammaticWrite = true;
      try {
        scene.presentation_set_control_values(batch);
      } finally {
        this.isProgrammaticWrite = false;
      }
    }
    this.recordCursor = count;
  }

  private advance_live_records(): void {
    if (this.seeking || this.destroyed || !this.scene) return;
    if (this.recordCursor >= this.userInputRecords.length) return;
    let lastApplicable = this.recordCursor - 1;
    for (let i = this.recordCursor; i < this.userInputRecords.length; i += 1) {
      if (this.userInputRecords[i]!.timelineTime <= this.timelineTime + 1e-9) lastApplicable = i;
      else break;
    }
    if (lastApplicable < this.recordCursor) return;
    const start = this.recordCursor;
    this.recordCursor = lastApplicable + 1;
    if (!this.preservePauseInputFromCode()) return;
    const batch: unknown[] = this.snapshot_controls();
    let touched = false;
    for (let i = start; i <= lastApplicable; i += 1) {
      const r = this.userInputRecords[i]!;
      if (r.controlIndex >= 0 && r.controlIndex < batch.length) {
        batch[r.controlIndex] = clone_value(r.value);
        touched = true;
      }
    }
    if (touched && is_interactive_scene(this.scene)) {
      this.isProgrammaticWrite = true;
      try {
        (this.scene as InteractiveScene).presentation_set_control_values(batch);
      } finally {
        this.isProgrammaticWrite = false;
      }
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
      if (this.destroyed || !this.scene || !this.renderer) return;
      this.run_reaction_pass(this.scene);
      this.render_frame(this.scene, this.renderer);
    });
  }

  private build_target_map(): Map<Mobject, Mobject[]> {
    const map = new Map<Mobject, Mobject[]>();
    for (const anim of this.playHook.activeAnimations) {
      try {
        for (const pair of anim.get_all_families_zipped()) {
          const live = pair[0];
          if (!live) continue;
          const refs = pair.slice(1).filter((m): m is Mobject => m != null);
          map.set(live, refs);
        }
      } catch {
        /* animation family shape may vary */
      }
    }
    return map;
  }

  private run_reaction_pass(scene: Scene): void {
    if (!is_interactive_scene(scene)) return;
    scene.apply_reactions_with_targets(this.build_target_map());
    const lastT = (scene.last_t as number | undefined) ?? 0;
    for (const anim of this.playHook.activeAnimations) {
      const rt = anim.run_time;
      if (typeof rt === "number" && rt > 0) {
        try {
          anim.interpolate(lastT / rt);
        } catch {
          /* keep going */
        }
      }
    }
    scene.get_interactive_controls();
  }

  private render_frame(scene: Scene, renderer: CanvasSceneRenderer): void {
    renderer.set_skip_animations(false);
    renderer.drawFrames = true;
    renderer.render(scene, scene.last_t ?? 0, scene.moving_mobjects);
  }

  private render_current_frame(): void {
    if (this.scene && this.renderer) this.render_frame(this.scene, this.renderer);
  }

  private async run_value_tween(from: unknown[], to: unknown[], durationSec: number): Promise<void> {
    const token = this.runToken;
    const duration = Math.max(0, durationSec);
    const startWall = this.clock();
    const maxFrames = duration > 0 ? Math.max(2, Math.ceil(duration * this.fps)) : 1;
    let frameIndex = 0;
    for (;;) {
      if (this.destroyed || token !== this.runToken) return;
      const elapsed = (this.clock() - startWall) / 1000;
      const timeFrac = duration > 0 ? elapsed / duration : 1;
      const frameFrac = frameIndex / maxFrames;
      const rawAlpha = Math.min(1, Math.max(timeFrac, frameFrac));
      const alpha = ease_smooth(rawAlpha);
      const nextValues: unknown[] = [];
      const count = Math.max(from.length, to.length);
      for (let i = 0; i < count; i += 1) {
        nextValues.push(interpolate_value(from[i], to[i], alpha));
      }
      if (this.scene && is_interactive_scene(this.scene)) {
        this.isProgrammaticWrite = true;
        try {
          (this.scene as InteractiveScene).presentation_set_control_values(nextValues);
        } finally {
          this.isProgrammaticWrite = false;
        }
        this.run_reaction_pass(this.scene);
        if (this.renderer) this.render_frame(this.scene, this.renderer);
      }
      frameIndex += 1;
      if (rawAlpha >= 1) break;
      await new Promise<void>((resolve) => this.wait_for_frame(() => resolve()));
    }
  }
}
