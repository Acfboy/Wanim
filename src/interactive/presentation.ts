/**
 * `ScenePresentation`: play several `Scene` classes in order as one
 * presentation, with slide-style navigation.
 *
 * The task description it implements:
 *
 *  - scenes are played in declaration order, and a storyboard scene
 *    (`InteractiveScene`) contributes its `(blueprint, construct)` phases;
 *  - without `slides_mode` only `blueprint` phases pause for the user, every
 *    other phase plays and continues on its own;
 *  - with `slides_mode` every phase pauses, and the previous-page /
 *    replay-page controls stay available *while an animation plays*: pressing
 *    next skips the rest of the current page, pressing replay restarts it;
 *  - a phase may call `self.next_slide()` to split itself into several pages.
 *    The code before the call is one page and the code after it is the next
 *    page; the scene is not rebuilt between them.  A break before the target
 *    page of a rewind is fast-forwarded exactly like a skipped phase;
 *  - "previous" replays the previous page from its start (a blueprint is
 *    rebuilt with the user's remembered inputs, a construct plays again);
 *  - "replay" re-runs the current page: a blueprint is rebuilt (clearing the
 *    user's input) and a construct replays its animation;
 *  - "restart" (driven from JS only) rebuilds the whole presentation;
 *  - the run never finishes through "next": on the last page (a trailing
 *    blueprint in any mode, or the final page of a slides-mode run) "next" is
 *    a no-op and the run parks there, with replay/previous/restart still
 *    working.  Outside slides mode a trailing construct plays through and
 *    finishes on its own, without a user action.
 *
 * The player is renderer/DOM agnostic: it drives a caller-provided
 * {@link InteractiveHost} and creates scenes through a caller-provided factory
 * (so it can be unit-tested headless and can also drive one pre-built scene).
 * A presentation owns its pacing: scenes get their scheduler attached
 * explicitly, so two presentations on one page never interfere.
 *
 * Pages are always *executed* to be reached: moving forward runs the next
 * phase on the live state; moving backwards rebuilds the scene from its start
 * and fast-forwards earlier pages (computed without drawing or waiting), then
 * plays the target page normally.  A page is therefore always replayed
 * from its beginning when navigated to, never frozen at its end.
 */
import type { Scene } from "../scene/scene.js";
import type { SceneConstructor } from "../renderer/scene_runner.js";
import type { InteractiveHost } from "./host.js";
import { is_thenable, type RenderScheduler } from "../utils/scheduler.js";

/** The kind of half a story step is made of. */
export type PresentationPhaseKind = "blueprint" | "construct";

/** One replayable page: a named phase function and its kind. */
export interface PresentationPhase {
  kind: PresentationPhaseKind;
  run: () => unknown;
}

/** What a paused page can ask the presentation to do next. */
export type PresentationAction = "next" | "previous" | "replay" | "restart" | "abort";

/**
 * How one phase execution should treat its `self.next_slide()` calls.
 *
 * The player sets this around every phase.  A break with an index below
 * `pauseFrom` belongs to a page the player is fast-forwarding (or skipping to
 * reach the next one), so it returns immediately; a break at or after
 * `pauseFrom` suspends the phase until the player resumes navigation.
 */
export interface SlidePhasePolicy {
  /** Index of the first break that pauses; earlier breaks continue. */
  pauseFrom: number;
  /**
   * Called synchronously for every break, before the pause decision.  The
   * player uses it to restore the ended page's controls and to switch drawing
   * back on when a fast-forward reaches the target page.
   */
  onBreak?: (index: number) => void;
}

/**
 * Thrown into a suspended phase to unwind it when the player leaves the page
 * (previous/replay/restart/abort).  The player swallows it; scene code should
 * never see it.
 */
export class SlideCancelledError extends Error {
  constructor() {
    super("slide phase cancelled");
    this.name = "SlideCancelledError";
  }
}

/**
 * Accessible names (tooltips / aria-labels) for the navigation controls.  The
 * icons carry the look; hosts render the label into their accessible name and
 * the stable `data-wanim-action` attribute for automation.
 */
export const PRESENTATION_CONTROL_LABELS = {
  previous: "Previous page",
  replay: "Replay this segment",
  next: "Next page",
  interact: "Enter interaction mode",
} as const;

/** Observable presentation position/state, reported through `onStateChange`. */
export interface PresentationState {
  /** Index of the active scene (0-based). */
  sceneIndex: number;
  /** Number of scenes in the presentation. */
  sceneCount: number;
  /** Class name of the active scene. */
  sceneName: string;
  /** Index of the current phase (0-based). */
  phaseIndex: number;
  /** Number of phases of the active scene. */
  phaseCount: number;
  /** Kind of the current phase. */
  phaseKind: PresentationPhaseKind;
  /** Whether the run is in slides mode. */
  slidesMode: boolean;
  /** Whether the presentation finished (non-slides mode). */
  done: boolean;
  /** Whether the next-page control is available. */
  canNext: boolean;
  /** Whether the previous-page control is available. */
  canPrevious: boolean;
  /** Whether the replay-page control is available. */
  canReplay: boolean;
}

/**
 * Wraps the run's scheduler so the player can cancel a single phase (skip or
 * restart the page being played) without cancelling the whole run.  A run
 * abort through the base scheduler still propagates.
 */
class PhaseScheduler implements RenderScheduler {
  readonly async = true;
  private phaseCancelled = false;

  constructor(private readonly base: RenderScheduler) {}

  get cancelled(): boolean {
    return this.phaseCancelled || this.base.cancelled;
  }

  next_frame(): Promise<void> {
    return this.base.next_frame();
  }

  cancel(): void {
    this.phaseCancelled = true;
  }

  /** Re-enable playing after an interrupted segment. */
  resume(): void {
    this.phaseCancelled = false;
  }
}

/**
 * Structural view of the stepwise methods an `InteractiveScene` exposes for
 * the player.  Duck typing (the `is_interactive_scene` marker) keeps this
 * module free of a runtime import cycle with `interactive_scene.ts`.
 */
interface InteractiveSceneLike {
  is_interactive_scene: true;
  presentation_phases(): PresentationPhase[];
  presentation_run_phase(phase: PresentationPhase): Promise<void>;
  presentation_frame(): void;
  presentation_settle_phase(): void;
  presentation_reset(): void;
  presentation_control_values(): unknown[];
  presentation_set_control_values(values: unknown[]): void;
  presentation_begin_phase(policy: SlidePhasePolicy): void;
  presentation_end_phase(): void;
  presentation_slide_break(): Promise<void>;
  presentation_slide_pending(): boolean;
  presentation_resume_slide(): void;
  presentation_cancel_slide(): void;
  presentation_phase_breaks(): number;
  attach_host(host: InteractiveHost): void;
  detach_host(): void;
  requested_action(): PresentationAction | null;
}

function as_interactive(scene: Scene): InteractiveSceneLike | null {
  if ((scene as { is_interactive_scene?: boolean }).is_interactive_scene !== true) return null;
  return scene as unknown as InteractiveSceneLike;
}

/** A phase execution that may suspend on `next_slide()` and later resume. */
interface PhaseExecution {
  promise: Promise<void>;
  done: boolean;
  failure: unknown;
  /** Resolves when the next slide break is reached. */
  signal: Promise<void>;
  paused: boolean;
  /** Saved renderer drawing state while earlier pages are fast-forwarded. */
  savedDrawFrames: boolean | undefined;
  skipping: boolean;
}

type ExecutionOutcome =
  | { kind: "done" }
  | { kind: "break" }
  | { kind: "action"; action: PresentationAction }
  | { kind: "abort" }
  | { kind: "error"; error: unknown };

type PageResult =
  | { type: "advance"; fromBreak: boolean }
  | { type: "rewind-prev" }
  | { type: "rewind-current" }
  | { type: "restart" }
  | { type: "abort" };

/** A promise that never settles, used when a phase has no slide policy. */
const NO_SIGNAL: Promise<void> = new Promise<void>(() => {});

export interface ScenePresentationOptions {
  /** Environment services (pointer events, buttons, frame pacing). */
  host: InteractiveHost;
  /** Create (once per activation) the scene instance for a scene class. */
  createScene: (sceneClass: SceneConstructor) => Scene;
  /**
   * Run in slides mode: pause after every phase, keep the navigation controls
   * live during playback, expose previous/replay.  Defaults to `false` (only
   * blueprints pause, and the next control appears only then).
   */
  slidesMode?: boolean;
  /**
   * Dispose hook called when the player drops a scene (leaving it, restarting
   * or finishing).  The player itself only detaches the host.
   */
  disposeScene?: (scene: Scene) => void;
  /** Called right after a scene instance is prepared and ready to run. */
  onSceneActivated?: (scene: Scene, sceneIndex: number, sceneClass: SceneConstructor) => void;
  /** Called whenever the observable state changes. */
  onStateChange?: (state: PresentationState) => void;
  /** Called when the presentation finishes (non-slides) or is aborted. */
  onFinished?: (state: PresentationState) => void;
}

/** Play a list of scene classes as one navigable presentation. */
export class ScenePresentation {
  readonly sceneClasses: SceneConstructor[];
  readonly host: InteractiveHost;
  readonly slidesMode: boolean;

  private readonly createScene: (sceneClass: SceneConstructor) => Scene;
  private readonly disposeScene: ((scene: Scene) => void) | null;
  private readonly onSceneActivated: ScenePresentationOptions["onSceneActivated"];
  private readonly onStateChange: ScenePresentationOptions["onStateChange"];
  private readonly onFinished: ScenePresentationOptions["onFinished"];

  private scene: Scene | null = null;
  private sceneIndex = -1;
  private activeSceneIndex = -1;
  private phases: PresentationPhase[] = [];
  private phaseIndex = 0;
  /** Index of the current `next_slide()` page inside the current phase. */
  private slideIndex = 0;
  /** Whether the current phase is suspended on a `next_slide()` break. */
  private slidePaused = false;
  private execution: PhaseExecution | null = null;
  private pending: PresentationAction | null = null;
  private abortRequested = false;
  private done = false;
  private running = false;
  private phaseScheduler: PhaseScheduler | null = null;
  private readonly disposers: Array<() => void> = [];
  /**
   * Remembered interactive-control values per page, keyed
   * `sceneIndex:phaseIndex:slideIndex`.  This is what makes moving back to a
   * blueprint return with the user's inputs intact.
   */
  private readonly controlValues = new Map<string, unknown[]>();
  /**
   * Number of `next_slide()` pages discovered per phase, keyed
   * `sceneIndex:phaseIndex`.  A phase is always traversed forward before it
   * can be reached backwards, so the count of the previous phase is known.
   */
  private readonly segmentCounts = new Map<string, number>();

  constructor(sceneClasses: SceneConstructor[], options: ScenePresentationOptions) {
    this.sceneClasses = [...sceneClasses];
    this.host = options.host;
    this.slidesMode = options.slidesMode ?? false;
    this.createScene = options.createScene;
    this.disposeScene = options.disposeScene ?? null;
    this.onSceneActivated = options.onSceneActivated;
    this.onStateChange = options.onStateChange;
    this.onFinished = options.onFinished;
  }

  /** The current observable state (meaningful while paused / after running). */
  get state(): PresentationState {
    const sceneClass = this.sceneClasses[this.sceneIndex];
    const phase = this.phases[this.phaseIndex];
    const done = this.done;
    return {
      sceneIndex: Math.max(0, this.sceneIndex),
      sceneCount: this.sceneClasses.length,
      sceneName: sceneClass?.name ?? "",
      phaseIndex: this.phaseIndex,
      phaseCount: this.phases.length,
      phaseKind: phase?.kind ?? "construct",
      slidesMode: this.slidesMode,
      done,
      canNext: !done && this.has_current() && this.can_advance(),
      canPrevious: !done && this.slidesMode && this.can_step_back(),
      canReplay: !done && this.slidesMode && this.has_current(),
    };
  }

  // --- external controls -----------------------------------------------------

  /** Advance to the next page (or skip the playing segment, slides mode). */
  next(): void {
    this.request("next");
  }

  /** Replay the previous page from its start (maybe the previous scene's last). */
  previous(): void {
    if (!this.slidesMode) return;
    this.request("previous");
  }

  /** Re-run the current page (blueprint: clear inputs, construct: replay). */
  replay(): void {
    if (!this.slidesMode) return;
    this.request("replay");
  }

  /** Rebuild the whole presentation from its first page. */
  restart(): void {
    if (!this.running || this.done) {
      void this.run();
      return;
    }
    this.request("restart");
  }

  /** Abort the run at the next frame boundary. */
  abort(): void {
    this.abortRequested = true;
    this.pending = null;
  }

  /** Whether the presentation is currently running. */
  get active(): boolean {
    return this.running && !this.done;
  }

  private request(action: PresentationAction): void {
    if (!this.running || this.done) return;
    this.pending = action;
  }

  // --- run loop ---------------------------------------------------------------

  /**
   * Run the presentation until it finishes (non-slides) or is aborted.  A
   * slides-mode run parks on its last page until `restart()`/`abort()` is
   * called from JS.
   */
  async run(): Promise<void> {
    if (this.running) return;
    if (this.sceneClasses.length === 0) return;
    this.running = true;
    this.done = false;
    this.abortRequested = false;
    this.pending = null;
    this.controlValues.clear();
    this.segmentCounts.clear();
    this.install_controls();
    this.sceneIndex = 0;
    this.phaseIndex = 0;
    this.slideIndex = 0;
    this.slidePaused = false;
    this.execution = null;
    try {
      for (;;) {
        if (this.abortRequested) break;
        if (this.scene === null || this.activeSceneIndex !== this.sceneIndex) {
          await this.activate_scene(this.sceneIndex);
        }
        if (this.phases.length === 0) {
          // An empty storyboard contributes no page: move on (or finish).
          if (!this.advance_index()) {
            this.done = true;
            break;
          }
          continue;
        }
        const result = await this.play_page();
        if (result.type === "advance") {
          if (!this.advance_page(result.fromBreak)) {
            this.done = true;
            break;
          }
          continue;
        }
        if (result.type === "rewind-prev") {
          await this.rewind_previous();
          continue;
        }
        if (result.type === "rewind-current") {
          await this.rewind_to(this.sceneIndex, this.phaseIndex, this.slideIndex);
          continue;
        }
        if (result.type === "restart") {
          await this.restart_presentation();
          continue;
        }
        this.abortRequested = true;
        break;
      }
    } finally {
      this.hide_controls();
      await this.cancel_execution();
      const finishedState = this.state;
      this.dispose_current_scene();
      this.uninstall_controls();
      this.running = false;
      this.emit_state();
      this.onFinished?.(finishedState);
    }
  }

  /**
   * Register the overlay buttons and keyboard shortcuts.  The icons carry the
   * look; the English labels become the buttons' accessible names/tooltips,
   * and hosts tag the elements with `data-wanim-action` for automation (the
   * slides harness drives stories through `[data-wanim-action="next"]`).
   */
  private install_controls(): void {
    this.hide_controls();
    this.disposers.push(
      this.host.addButton(PRESENTATION_CONTROL_LABELS.previous, () => this.previous(), "previous"),
    );
    this.disposers.push(
      this.host.addButton(PRESENTATION_CONTROL_LABELS.replay, () => this.replay(), "replay"),
    );
    this.disposers.push(
      this.host.addButton(PRESENTATION_CONTROL_LABELS.next, () => this.next(), "next"),
    );
    this.disposers.push(
      this.host.onKey({
        next: () => this.next(),
        previous: () => this.previous(),
        replay: () => this.replay(),
      }),
    );
  }

  private uninstall_controls(): void {
    for (const dispose of this.disposers.splice(0)) {
      try {
        dispose();
      } catch {
        /* ignore */
      }
    }
  }

  // --- scene lifecycle --------------------------------------------------------

  private async activate_scene(index: number): Promise<void> {
    this.dispose_current_scene();
    const sceneClass = this.sceneClasses[index]!;
    const scene = this.createScene(sceneClass);
    this.scene = scene;
    this.sceneIndex = index;
    this.activeSceneIndex = index;
    this.execution = null;
    this.slideIndex = 0;
    this.slidePaused = false;
    this.reset_scene(scene);
    scene.setup();
    this.phases = this.phases_of(scene);
    this.phaseIndex = 0;
    // Wrap the run's scheduler so one page can be cancelled (skipped or
    // restarted) without aborting the whole presentation.
    const base = scene.run_scheduler;
    if (base !== null) {
      this.phaseScheduler = new PhaseScheduler(base);
      scene.set_run_scheduler(this.phaseScheduler);
    } else {
      this.phaseScheduler = null;
    }
    const interactive = as_interactive(scene);
    if (interactive !== null) interactive.attach_host(this.host);
    this.apply_control_theme(scene);
    this.onSceneActivated?.(scene, index, sceneClass);
    this.emit_state();
  }

  private dispose_current_scene(): void {
    const scene = this.scene;
    if (scene === null) return;
    this.scene = null;
    this.activeSceneIndex = -1;
    this.phaseScheduler = null;
    this.execution = null;
    this.slidePaused = false;
    const interactive = as_interactive(scene);
    interactive?.presentation_cancel_slide();
    interactive?.presentation_end_phase();
    interactive?.detach_host();
    this.disposeScene?.(scene);
  }

  private phases_of(scene: Scene): PresentationPhase[] {
    const interactive = as_interactive(scene);
    if (interactive !== null) return interactive.presentation_phases();
    // A plain `Scene` (or `ThreeDScene`, ...) is a single construct page.
    return [{ kind: "construct", run: () => scene.construct() }];
  }

  /** Drop all scene state so the phase functions can rebuild from scratch. */
  private reset_scene(scene: Scene): void {
    const interactive = as_interactive(scene);
    if (interactive !== null) {
      interactive.presentation_reset();
      return;
    }
    scene.mobjects = [];
    scene.foreground_mobjects = [];
    scene.moving_mobjects = [];
    scene.static_mobjects = [];
    scene.animations = [];
    scene.updaters = [];
    scene.last_t = 0;
    const renderer = scene.renderer as {
      clear_screen?: () => void;
      num_plays?: number;
      time?: number;
    } | null;
    if (renderer !== null && renderer !== undefined) {
      renderer.clear_screen?.();
      renderer.num_plays = 0;
      renderer.time = 0;
    }
  }

  // --- page execution ----------------------------------------------------------

  /**
   * Run (or resume) the current page and settle on its final state.  In slides
   * mode the navigation controls stay live while it runs, so the user can skip
   * or restart the page mid-playback.
   */
  private async play_page(): Promise<PageResult> {
    const phase = this.phases[this.phaseIndex];
    if (phase === undefined) return { type: "advance", fromBreak: false };
    const kind = phase.kind;
    if (this.execution === null) {
      this.begin_execution(this.phaseIndex, this.slideIndex);
    } else if (this.execution.paused) {
      this.slidePaused = false;
      this.resume_execution();
    }
    const interactive = this.scene === null ? null : as_interactive(this.scene);
    const watch = this.slidesMode && this.host.live && interactive !== null;
    if (!watch) {
      // No live navigation is possible: run the page straight through (the
      // scene code's own awaits pace it), then settle and pause if needed.
      const execution = this.execution;
      if (execution !== null) await execution.promise;
      const outcome: ExecutionOutcome =
        execution === null ? { kind: "done" } : this.execution_result(execution);
      if (outcome.kind === "error") throw outcome.error;
      if (outcome.kind === "abort") {
        await this.cancel_execution();
        return { type: "abort" };
      }
      this.finish_phase_page(kind);
      if (!this.should_pause(kind)) {
        this.hide_controls();
        return { type: "advance", fromBreak: false };
      }
      this.show_controls(kind);
      const action = await this.wait_for_action();
      this.hide_controls();
      return this.handle_paused_action(action, kind);
    }

    this.slidePaused = false;
    this.show_controls(kind);
    const outcome = await this.watch_execution(true);
    if (outcome.kind === "error") throw outcome.error;
    if (outcome.kind === "abort") {
      await this.cancel_execution();
      return { type: "abort" };
    }
    if (outcome.kind === "action") {
      const action = outcome.action;
      if (action === "abort") {
        await this.cancel_execution();
        return { type: "abort" };
      }
      if (action === "next") {
        // Finish this page instantly, then let the run loop enter the next
        // one (the next segment, or the next phase/scene).
        this.phaseScheduler?.cancel();
        const end = await this.watch_execution(false);
        this.phaseScheduler?.resume();
        if (end.kind === "error") {
          await this.cancel_execution();
          throw end.error;
        }
        if (end.kind === "abort") {
          await this.cancel_execution();
          return { type: "abort" };
        }
        this.record_page_controls(kind);
        if (end.kind === "break") {
          this.finish_break_page(kind);
          return { type: "advance", fromBreak: true };
        }
        const hasNext = this.has_next_phase();
        this.finish_phase_page(kind);
        if (!hasNext) {
          // "next" on the last page parks instead of finishing the run.
          this.show_controls(kind);
          const action = await this.wait_for_action();
          this.hide_controls();
          return this.handle_paused_action(action, kind);
        }
        return { type: "advance", fromBreak: false };
      }
      this.record_page_controls(kind);
      await this.cancel_execution();
      if (action === "previous") return { type: "rewind-prev" };
      if (action === "replay") {
        this.prepare_replay(kind);
        return { type: "rewind-current" };
      }
      return { type: "restart" };
    }
    if (outcome.kind === "break") {
      this.slidePaused = true;
      this.finish_break_page(kind);
      const action = await this.wait_for_action();
      this.hide_controls();
      const result = this.handle_paused_action(action, kind);
      if (
        result.type === "rewind-prev" ||
        result.type === "rewind-current" ||
        result.type === "restart" ||
        result.type === "abort"
      ) {
        await this.cancel_execution();
      }
      return result;
    }
    // The phase completed: this is its last page.
    this.finish_phase_page(kind);
    this.show_controls(kind);
    const action = await this.wait_for_action();
    this.hide_controls();
    return this.handle_paused_action(action, kind);
  }

  /**
   * Translate a settled page's navigation action.  Blueprint pages record
   * their control values here; a replay drops them so the rebuilt page starts
   * from its initial state.
   */
  private handle_paused_action(
    action: PresentationAction,
    kind: PresentationPhaseKind,
  ): PageResult {
    if (action === "next") {
      this.record_page_controls(kind);
      return { type: "advance", fromBreak: this.slidePaused };
    }
    this.record_page_controls(kind);
    if (action === "previous") return { type: "rewind-prev" };
    if (action === "replay") {
      this.prepare_replay(kind);
      return { type: "rewind-current" };
    }
    if (action === "restart") return { type: "restart" };
    return { type: "abort" };
  }

  /**
   * Start executing `phaseIndex` from its start, fast-forwarding its first
   * `slideIndex` pages when the page is reached through a rewind.  `skipAll`
   * runs the whole phase without drawing (used for phases before the target
   * page of a rewind).
   */
  private begin_execution(
    phaseIndex: number,
    slideIndex: number,
    options: { skipAll?: boolean } = {},
  ): void {
    const scene = this.scene;
    const phase = this.phases[phaseIndex];
    if (scene === null || phase === undefined) return;
    const interactive = as_interactive(scene);
    const skipAll = options.skipAll === true;
    const fastForward = skipAll || slideIndex > 0;
    const execution: PhaseExecution = {
      promise: Promise.resolve(),
      done: false,
      failure: null,
      signal: NO_SIGNAL,
      paused: false,
      savedDrawFrames: undefined,
      skipping: false,
    };
    this.phaseIndex = phaseIndex;
    this.slideIndex = slideIndex;
    this.slidePaused = false;

    if (fastForward) this.set_skipping(execution, true);

    if (interactive !== null && this.slidesMode && this.host.live) {
      const pauseFrom = skipAll ? Number.POSITIVE_INFINITY : Math.max(0, slideIndex);
      interactive.presentation_begin_phase({
        pauseFrom,
        onBreak: (index) => {
          if (phase.kind === "blueprint") this.restore_control_values(phaseIndex, index);
          // The break that opens the target page is the last one that is
          // fast-forwarded; drawing resumes with the page itself.
          if (!skipAll && index === slideIndex - 1) {
            this.set_skipping(execution, false);
          }
        },
      });
      execution.signal = interactive.presentation_slide_break();
    }

    execution.promise = this.run_phase(phase).then(
      () => {
        execution.done = true;
        interactive?.presentation_end_phase();
      },
      (error: unknown) => {
        execution.failure = error;
        execution.done = true;
        interactive?.presentation_end_phase();
      },
    );
    this.execution = execution;
  }

  /** Resume the phase suspended at its current slide break. */
  private resume_execution(): void {
    const execution = this.execution;
    if (execution === null) return;
    const interactive = this.scene === null ? null : as_interactive(this.scene);
    if (interactive === null) return;
    execution.paused = false;
    interactive.presentation_resume_slide();
    execution.signal = interactive.presentation_slide_break();
  }

  /**
   * Cancel the in-flight phase.  A suspended break is rejected (the async
   * method unwinds at its `next_slide()` call); a running phase finishes its
   * cancelled animations and stops at its next break.
   */
  private async cancel_execution(): Promise<void> {
    const execution = this.execution;
    if (execution === null) return;
    const interactive = this.scene === null ? null : as_interactive(this.scene);
    interactive?.presentation_cancel_slide();
    this.phaseScheduler?.cancel();
    try {
      await execution.promise;
    } catch {
      /* the phase promise is normalised above; keep the teardown quiet */
    }
    this.set_skipping(execution, false);
    interactive?.presentation_end_phase();
    this.execution = null;
    this.slidePaused = false;
    this.phaseScheduler?.resume();
  }

  private async run_phase(phase: PresentationPhase): Promise<void> {
    const scene = this.scene;
    if (scene === null || this.abortRequested) return;
    const interactive = as_interactive(scene);
    if (interactive !== null) {
      await interactive.presentation_run_phase(phase);
      return;
    }
    const result = phase.run.call(scene);
    if (is_thenable(result)) await result;
  }

  /**
   * Race the in-flight phase against its next slide break, navigation
   * requests and abort.  A suspended break keeps the phase promise alive, so
   * the same execution can be resumed by the next page.
   */
  private async watch_execution(watchActions: boolean): Promise<ExecutionOutcome> {
    const execution = this.execution;
    if (execution === null) return { kind: "done" };
    const interactive = this.scene === null ? null : as_interactive(this.scene);
    if (!this.host.live) {
      await execution.promise;
      return this.execution_result(execution);
    }
    for (;;) {
      if (execution.done) return this.execution_result(execution);
      if (
        execution.paused ||
        (interactive !== null && interactive.presentation_slide_pending())
      ) {
        execution.paused = true;
        return { kind: "break" };
      }
      if (watchActions) {
        const action = this.take_action();
        if (action !== null) return { kind: "action", action };
      }
      if (this.abortRequested || this.scene?.run_aborted()) return { kind: "abort" };
      const nextFrame = this.host.nextFrame();
      await Promise.race([execution.promise, execution.signal, nextFrame]);
    }
  }

  private execution_result(execution: PhaseExecution): ExecutionOutcome {
    if (execution.failure === null) return { kind: "done" };
    if (execution.failure instanceof SlideCancelledError) return { kind: "done" };
    return { kind: "error", error: execution.failure };
  }

  private settle_break_page(kind: PresentationPhaseKind): void {
    if (kind === "blueprint") this.restore_control_values(this.phaseIndex, this.slideIndex);
    const interactive = this.scene === null ? null : as_interactive(this.scene);
    const breaks = interactive?.presentation_phase_breaks() ?? this.slideIndex + 1;
    const key = this.phase_key(this.phaseIndex);
    const count = Math.max(this.segmentCounts.get(key) ?? 1, breaks + 1);
    this.segmentCounts.set(key, count);
    this.settle();
    this.show_controls(kind);
  }

  private finish_break_page(kind: PresentationPhaseKind): void {
    this.settle_break_page(kind);
  }

  /**
   * Finish the last page of a phase: restore its controls, remember its page
   * count and release the execution.  The page stays displayed for the
   * caller's pause.
   */
  private finish_phase_page(kind: PresentationPhaseKind): void {
    const execution = this.execution;
    const interactive = this.scene === null ? null : as_interactive(this.scene);
    if (kind === "blueprint") this.restore_control_values(this.phaseIndex, this.slideIndex);
    const breaks = interactive?.presentation_phase_breaks() ?? this.slideIndex;
    const key = this.phase_key(this.phaseIndex);
    const count = Math.max(
      this.segmentCounts.get(key) ?? 1,
      this.slideIndex + 1,
      breaks + 1,
    );
    this.segmentCounts.set(key, count);
    if (execution !== null) {
      this.set_skipping(execution, false);
      interactive?.presentation_end_phase();
    }
    this.execution = null;
    this.slidePaused = false;
    this.settle();
  }

  /** Turn fast-forward drawing on/off for one execution. */
  private set_skipping(execution: PhaseExecution, skip: boolean): void {
    const renderer = this.scene?.renderer as
      | { drawFrames?: boolean; set_skip_animations?: (skip: boolean) => void }
      | null
      | undefined;
    if (renderer === null || renderer === undefined) return;
    if (skip) {
      if (execution.skipping) return;
      execution.savedDrawFrames = renderer.drawFrames;
      renderer.set_skip_animations?.(true);
      renderer.drawFrames = false;
      execution.skipping = true;
      return;
    }
    if (!execution.skipping) return;
    renderer.set_skip_animations?.(false);
    renderer.drawFrames = execution.savedDrawFrames ?? true;
    execution.savedDrawFrames = undefined;
    execution.skipping = false;
  }

  /** Draw one frame in the settled phase and notify state listeners. */
  private settle(): void {
    if (this.abortRequested) return;
    this.tick();
    // A blueprint may change the camera background; keep the overlay icons
    // readable when the page settles.
    if (this.scene !== null) this.apply_control_theme(this.scene);
    this.emit_state();
  }

  /**
   * Run a phase with animations skipped, then settle its final state without
   * drawing.  A fast-forwarded page must reach the same state a live page
   * would: a blueprint applies its reactions once (state a later construct
   * builds on), and a construct runs its updaters once.  The skipped page's
   * model would otherwise stay at its raw construction values.
   */
  private async run_skipped_phase(index: number): Promise<void> {
    const phase = this.phases[index];
    if (phase === undefined) return;
    this.phaseIndex = index;
    this.slideIndex = 0;
    this.begin_execution(index, 0, { skipAll: true });
    const execution = this.execution;
    if (execution === null) return;
    await execution.promise;
    if (execution.failure !== null && !(execution.failure instanceof SlideCancelledError)) {
      this.release_execution(execution);
      throw execution.failure;
    }
    const interactive = this.scene === null ? null : as_interactive(this.scene);
    const breaks = interactive?.presentation_phase_breaks() ?? 0;
    if (phase.kind === "blueprint") this.restore_control_values(index, breaks);
    const key = this.phase_key(index);
    this.segmentCounts.set(key, Math.max(this.segmentCounts.get(key) ?? 1, breaks + 1));
    this.release_execution(execution);
    this.settle_skipped_phase();
  }

  private release_execution(execution: PhaseExecution): void {
    this.set_skipping(execution, false);
    const interactive = this.scene === null ? null : as_interactive(this.scene);
    interactive?.presentation_end_phase();
    if (this.execution === execution) this.execution = null;
    this.slidePaused = false;
  }

  /** One non-drawing frame for a fast-forwarded page (updaters/reactions only). */
  private settle_skipped_phase(): void {
    const scene = this.scene;
    if (scene === null) return;
    const interactive = as_interactive(scene);
    if (interactive !== null) {
      interactive.presentation_settle_phase();
      return;
    }
    const frameRate = (scene.camera?.frame_rate as number | undefined) ?? 30;
    const dt = frameRate > 0 ? 1 / frameRate : 1 / 30;
    scene.update_mobjects(dt);
    scene.update_self(dt);
  }

  private tick_plain_scene(scene: Scene): void {
    const frameRate = (scene.camera?.frame_rate as number | undefined) ?? 30;
    const dt = frameRate > 0 ? 1 / frameRate : 1 / 30;
    scene.update_mobjects(dt);
    scene.update_self(dt);
    if (typeof scene.renderer?.render === "function") {
      scene.renderer.render(scene, scene.time, scene.moving_mobjects);
    }
  }

  /** Tick the active page; called while waiting for user input. */
  private tick(): void {
    const scene = this.scene;
    if (scene === null) return;
    const interactive = as_interactive(scene);
    if (interactive !== null) interactive.presentation_frame();
    else this.tick_plain_scene(scene);
  }

  // --- navigation -------------------------------------------------------------

  /**
   * Rebuild the current scene from its start, fast-forward the phases before
   * `targetPhase`, then start `targetPhase` at `targetSlide`.  Blueprint values
   * are restored while fast-forwarding so the replay continues from the
   * remembered inputs.
   */
  private async rewind_to(
    sceneIndex: number,
    phaseIndex: number,
    slideIndex: number,
  ): Promise<void> {
    await this.cancel_execution();
    const scene = this.scene;
    if (scene === null || this.activeSceneIndex !== sceneIndex) {
      this.sceneIndex = sceneIndex;
      await this.activate_scene(sceneIndex);
    } else {
      this.reset_scene(scene);
      scene.setup();
      this.phases = this.phases_of(scene);
      this.phaseIndex = 0;
      this.slideIndex = 0;
      this.slidePaused = false;
    }
    await this.start_rewind_target(phaseIndex, slideIndex);
  }

  /** Fast-forward the phases before the target, then start the target. */
  private async start_rewind_target(phaseIndex: number, slideIndex: number): Promise<void> {
    this.phaseIndex = 0;
    this.slideIndex = 0;
    this.slidePaused = false;
    if (this.phases.length === 0) return;
    const targetPhase = Math.min(Math.max(0, phaseIndex), this.phases.length - 1);
    for (let index = 0; index < targetPhase; index += 1) {
      await this.run_skipped_phase(index);
    }
    this.phaseIndex = targetPhase;
    this.slideIndex = Math.max(0, slideIndex);
    this.begin_execution(targetPhase, this.slideIndex);
  }

  /** Move to the page before the current one. */
  private async rewind_previous(): Promise<void> {
    await this.cancel_execution();
    if (this.slideIndex > 0) {
      await this.rewind_to(this.sceneIndex, this.phaseIndex, this.slideIndex - 1);
      return;
    }
    if (this.phaseIndex > 0) {
      const count = this.segment_count(this.sceneIndex, this.phaseIndex - 1);
      await this.rewind_to(this.sceneIndex, this.phaseIndex - 1, count - 1);
      return;
    }
    if (this.sceneIndex > 0) {
      const sceneIndex = this.sceneIndex - 1;
      this.sceneIndex = sceneIndex;
      await this.activate_scene(sceneIndex);
      const lastPhase = this.phases.length - 1;
      if (lastPhase < 0) return;
      const count = this.segment_count(sceneIndex, lastPhase);
      await this.start_rewind_target(lastPhase, count - 1);
    }
  }

  /** Rebuild the whole presentation from its first page. */
  private async restart_presentation(): Promise<void> {
    await this.cancel_execution();
    this.controlValues.clear();
    this.segmentCounts.clear();
    this.phaseIndex = 0;
    this.slideIndex = 0;
    this.slidePaused = false;
    this.sceneIndex = 0;
    // `activate_scene` disposes the previous scene before creating the new
    // instance (the old code dropped the reference and leaked the instance).
    await this.activate_scene(0);
  }

  /** Move the page cursor forward without running anything. */
  private advance_index(): boolean {
    this.execution = null;
    this.slidePaused = false;
    if (this.phaseIndex + 1 < this.phases.length) {
      this.phaseIndex += 1;
      this.slideIndex = 0;
      return true;
    }
    if (this.sceneIndex + 1 < this.sceneClasses.length) {
      this.sceneIndex += 1;
      this.scene = null;
      this.activeSceneIndex = -1;
      this.phaseIndex = 0;
      this.slideIndex = 0;
      return true;
    }
    return false;
  }

  /**
   * Advance one page.  A break means the next segment of the same phase
   * (the suspended execution is resumed by the next `play_page`); otherwise
   * move to the next phase or scene.
   */
  private advance_page(fromBreak: boolean): boolean {
    this.slidePaused = false;
    if (fromBreak) {
      this.slideIndex += 1;
      return true;
    }
    return this.advance_index();
  }

  // --- waiting / actions -------------------------------------------------------

  private should_pause(kind: PresentationPhaseKind): boolean {
    if (!this.host.live) return false;
    if (kind === "blueprint") return true;
    return this.slidesMode;
  }

  private async wait_for_action(): Promise<PresentationAction> {
    for (;;) {
      const action = this.take_action();
      if (action !== null) return action;
      if (this.abortRequested) return "abort";
      if (this.scene?.run_aborted()) return "abort";
      this.tick();
      await this.host.nextFrame();
    }
  }

  private take_action(): PresentationAction | null {
    let action: PresentationAction | null;
    if (this.pending !== null) {
      action = this.pending;
      this.pending = null;
    } else {
      const interactive = this.scene === null ? null : as_interactive(this.scene);
      action = interactive?.requested_action() ?? null;
    }
    if (action === null) return null;
    // The last page has nothing after it: "next" is a no-op rather than a
    // finish, so the run parks there.  At a slide break there is always a next
    // page, even when the phase is the last one.
    if (action === "next" && !this.can_advance()) return null;
    // Scene-level JS calls (`scene.previous_step()`) honour the same slides
    // mode gate as the player's own methods.
    if (!this.slidesMode && (action === "previous" || action === "replay")) return null;
    return action;
  }

  // --- control values ----------------------------------------------------------

  private phase_key(phaseIndex: number, sceneIndex = this.sceneIndex): string {
    return `${sceneIndex}:${phaseIndex}`;
  }

  private segment_count(sceneIndex: number, phaseIndex: number): number {
    return Math.max(1, this.segmentCounts.get(this.phase_key(phaseIndex, sceneIndex)) ?? 1);
  }

  private value_key(phaseIndex: number, slideIndex: number): string {
    return `${this.sceneIndex}:${phaseIndex}:${slideIndex}`;
  }

  private record_page_controls(kind: PresentationPhaseKind): void {
    if (kind !== "blueprint") return;
    const interactive = this.scene === null ? null : as_interactive(this.scene);
    if (interactive === null) return;
    this.controlValues.set(
      this.value_key(this.phaseIndex, this.slideIndex),
      interactive.presentation_control_values(),
    );
  }

  private prepare_replay(kind: PresentationPhaseKind): void {
    if (kind !== "blueprint") return;
    // Replaying a blueprint starts from the page's default state: drop the
    // remembered values so the rebuilt controls show init values.
    this.controlValues.delete(this.value_key(this.phaseIndex, this.slideIndex));
  }

  private restore_control_values(phaseIndex: number, slideIndex: number): void {
    const interactive = this.scene === null ? null : as_interactive(this.scene);
    if (interactive === null) return;
    const values = this.controlValues.get(this.value_key(phaseIndex, slideIndex));
    if (values !== undefined) interactive.presentation_set_control_values(values);
  }

  // --- controls (buttons / state) ----------------------------------------------

  private has_current(): boolean {
    return this.scene !== null && this.sceneIndex >= 0;
  }

  /** Whether another phase follows the current one anywhere in the run. */
  private has_next_phase(): boolean {
    return this.phaseIndex + 1 < this.phases.length || this.sceneIndex + 1 < this.sceneClasses.length;
  }

  private can_advance(): boolean {
    // A suspended break always has a next page, even in the last phase.
    // While a phase plays, "next" appears only when a following phase/scene
    // exists; on a last-phase segment it becomes available at the break.
    return this.slidePaused || this.has_next_phase();
  }

  private can_step_back(): boolean {
    return this.slideIndex > 0 || this.phaseIndex > 0 || this.sceneIndex > 0;
  }

  private show_controls(_kind: PresentationPhaseKind): void {
    // Outside slides mode the only control is "next" (and only blueprint
    // phases ever pause): no previous/replay affordance appears.
    const slides = this.slidesMode;
    this.host.setButtonsEnabled(true);
    this.host.setButtonVisible?.("previous", slides && this.can_step_back());
    this.host.setButtonVisible?.("replay", slides);
    this.host.setButtonVisible?.("next", this.can_advance());
  }

  private hide_controls(): void {
    this.host.setButtonsEnabled(false);
    this.host.setButtonVisible?.("previous", false);
    this.host.setButtonVisible?.("replay", false);
    this.host.setButtonVisible?.("next", false);
  }

  private emit_state(): void {
    this.onStateChange?.(this.state);
  }

  /**
   * Tell the host whether the current backdrop is dark, so an overlaid control
   * bar can pick a readable icon colour on light and dark backgrounds alike.
   */
  private apply_control_theme(scene: Scene): void {
    if (typeof this.host.setControlTheme !== "function") return;
    const camera = scene.camera as {
      background_color?: { to_hex?: () => string };
      background_opacity?: number;
    } | null;
    if (camera === null || camera === undefined) return;
    const hex = camera.background_color?.to_hex?.();
    if (typeof hex !== "string") return;
    const opacity = camera.background_opacity ?? 1;
    this.host.setControlTheme(dark_from_hex(hex, opacity));
  }
}

/**
 * Relative luminance test for a `#rrggbb` colour: returns whether a control
 * overlay drawn over it should use light icons.  A translucent (or unknown)
 * backdrop is treated as light, matching the common white page.
 */
export function dark_from_hex(hex: string, opacity = 1): boolean {
  if (opacity < 0.5) return false;
  const match = /^#?([0-9a-fA-F]{6})$/.exec(hex.trim());
  if (match === null) return true;
  const value = Number.parseInt(match[1]!, 16);
  const r = (value >> 16) & 0xff;
  const g = (value >> 8) & 0xff;
  const b = value & 0xff;
  const luminance = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
  return luminance < 0.5;
}
