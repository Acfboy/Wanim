import type { NDArray } from "numpy-ts";
import { Transform } from "./transform.js";
import type { AnimationOptions } from "./animation.js";
import { ORIGIN } from "../constants.js";
import { Group, Mobject } from "../mobject/mobject.js";
import { VMobject } from "../mobject/types/vectorized_mobject.js";
import { pointRows, scalePoint, subtractPoints } from "../utils/arrays.js";

export interface FadeOptions extends AnimationOptions {
  shift?: number[] | readonly number[] | NDArray | null;
  target_position?: number[] | readonly number[] | NDArray | Mobject | null;
  scale?: number;
}

function isOptionsBag(value: unknown): boolean {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function splitMobjectsAndOptions(
  args: Array<Mobject | FadeOptions>,
): [Mobject[], FadeOptions] {
  const last = args[args.length - 1];
  if (last !== undefined && isOptionsBag(last)) {
    return [args.slice(0, -1) as Mobject[], last as FadeOptions];
  }
  return [args as Mobject[], {}];
}

/**
 * Make a fully transparent mobject visible again before a fade-in.
 *
 * Manim's `_Fade` builds the target from `this.mobject` unchanged, so a
 * mobject that was pre-hidden with `set_stroke(opacity=0)` (or
 * `set_opacity(0)`) fades from 0 to 0 and never appears.  FadeIn is expected
 * to introduce a visible object, so restore the hidden style to full opacity.
 *
 * The restore only runs when the whole mobject (and its family) is
 * transparent, so partially transparent styles and groups with visible
 * members are left intact.  For a shape the *stroke* is restored when it has
 * a visible stroke width, otherwise the fill: an outline that was hidden with
 * `set_stroke(opacity=0)` must not come back as a filled shape.
 */
interface OpacitySlots {
  fill_opacity?: number;
  stroke_opacity?: number;
  set_opacity?: (opacity: number) => unknown;
}

function is_fully_transparent(mobject: Mobject): boolean {
  if (mobject instanceof VMobject) {
    if (
      mobject.get_num_points() > 0 &&
      (mobject.get_fill_opacity() !== 0 || mobject.get_stroke_opacity() !== 0)
    ) {
      return false;
    }
  } else {
    const candidate = mobject as unknown as OpacitySlots;
    if (typeof candidate.fill_opacity === "number" || typeof candidate.stroke_opacity === "number") {
      if ((candidate.fill_opacity ?? 0) !== 0 || (candidate.stroke_opacity ?? 0) !== 0) return false;
    }
  }
  for (const submob of mobject.submobjects) {
    if (!is_fully_transparent(submob)) return false;
  }
  return true;
}

function reveal_hidden_leaf(mobject: Mobject): void {
  for (const submob of mobject.submobjects) reveal_hidden_leaf(submob);
  if (mobject instanceof VMobject) {
    if (mobject.get_num_points() === 0) return;
    if (mobject.get_stroke_width() > 0) {
      mobject.set_stroke(undefined, undefined, 1, false, false);
    } else {
      mobject.set_fill(undefined, 1, false);
    }
    return;
  }
  // Non-vector mobjects that expose both opacity slots (e.g. ImageMobject)
  // can be restored directly.  Containers such as Group have neither slot;
  // their children were already handled by the recursion above.
  const candidate = mobject as unknown as OpacitySlots;
  if (
    typeof candidate.set_opacity === "function" &&
    candidate.fill_opacity === 0 &&
    candidate.stroke_opacity === 0
  ) {
    candidate.set_opacity(1);
  }
}

function restore_hidden_opacity(mobject: Mobject): void {
  if (!is_fully_transparent(mobject)) return;
  reveal_hidden_leaf(mobject);
}

export class _Fade extends Transform {
  point_target: boolean;
  shift_vector: number[];
  scale_factor: number;

  constructor(...args: Array<Mobject | FadeOptions>) {
    const [mobjects, options] = splitMobjectsAndOptions(args);
    if (mobjects.length === 0) {
      const error = new Error("At least one mobject must be passed.");
      error.name = "ValueError";
      throw error;
    }
    const mobject = mobjects.length === 1 ? mobjects[0]! : new Group(...mobjects);
    const { shift, target_position, scale = 1, ...rest } = options;
    super(mobject, { ...rest });
    let point_target = false;
    let shiftVector: number[];
    if (shift === null || shift === undefined) {
      if (target_position !== null && target_position !== undefined) {
        const target = target_position instanceof Mobject
          ? target_position.get_center()
          : target_position;
        shiftVector = subtractPoints(
          pointRows(target, mobject.dim)[0] ?? [0, 0, 0],
          pointRows(mobject.get_center(), mobject.dim)[0] ?? [0, 0, 0],
          mobject.dim,
        );
        point_target = true;
      } else {
        shiftVector = [...ORIGIN];
      }
    } else {
      shiftVector = [...(pointRows(shift, mobject.dim)[0] ?? new Array(mobject.dim).fill(0))];
    }
    this.point_target = point_target;
    this.shift_vector = shiftVector;
    this.scale_factor = scale;
  }

  _create_faded_mobject(fadeIn: boolean): Mobject {
    const faded_mobject = this.mobject.copy();
    faded_mobject.fade(1);
    const direction_modifier = fadeIn && !this.point_target ? -1 : 1;
    faded_mobject.shift(scalePoint(this.shift_vector, direction_modifier, faded_mobject.dim));
    faded_mobject.scale(this.scale_factor);
    return faded_mobject;
  }
}

export class FadeIn extends _Fade {
  constructor(...args: Array<Mobject | FadeOptions>) {
    const [mobjects, options] = splitMobjectsAndOptions(args);
    super(...mobjects, { ...options, introducer: true });
  }

  override begin(): void {
    // Transform.begin() builds the target from `this.mobject` and then the
    // starting copy from the target, so restore visibility first: the copy
    // then fades from 0 to 1.
    restore_hidden_opacity(this.mobject);
    super.begin();
  }

  override create_target(): Mobject {
    return this.mobject;
  }

  override create_starting_mobject(): Mobject {
    return this._create_faded_mobject(true);
  }
}

export class FadeOut extends _Fade {
  constructor(...args: Array<Mobject | FadeOptions>) {
    const [mobjects, options] = splitMobjectsAndOptions(args);
    super(...mobjects, { ...options, remover: true });
  }

  override create_target(): Mobject {
    return this._create_faded_mobject(false);
  }

  override clean_up_from_scene(scene: any): void {
    super.clean_up_from_scene(scene);
    this.interpolate(0);
  }
}
