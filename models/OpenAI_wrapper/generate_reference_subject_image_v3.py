import argparse
import base64
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

MODEL = "gpt-image-2"
QUALITY = "medium"
NUM_SUBJECT_FRAMES = 4


@dataclass(frozen=True)
class WalkFrameSpec:
    index: int
    screen_position: str
    gait_phase: str
    leg_pose: str
    arm_pose: str


def save_b64_image(result, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(base64.b64decode(result.data[0].b64_json))
    print(f"Saved: {output_path}")


def shoe_prompt(sneaker_color: str) -> str:
    return f"""
Create a photorealistic sneaker product photograph on a clean neutral studio background.

Requirements:
- Show a single pair of sneakers (both shoes visible), 3/4 angle or side profile
- The brand logo from the provided reference must be clearly visible, sharp, and legible on the shoe
- Match the reference logo's shape, placement, and branding—do not invent a different logo
- Sneaker colors must be exactly: "{sneaker_color}"
- Studio product lighting, soft shadows, no people, no clothing, no runway scene
- High detail on materials, stitching, sole, and logo
- Do not include text overlays, watermarks, or duplicate logos outside the shoe
""".strip()


def walks_left_to_right(walking_direction: str) -> bool:
    direction = walking_direction.lower()
    if "right-to-left" in direction or "right to left" in direction:
        return False
    if "left-to-right" in direction or "left to right" in direction:
        return True
    if "right" in direction and "left" in direction:
        return direction.index("left") < direction.index("right")
    return "right" not in direction


def _walk_cycle_specs(left_to_right: bool) -> list[tuple[str, str, str]]:
    """Return (gait_phase, leg_pose, arm_pose) for each of 4 distinct walk-cycle keyframes."""
    if left_to_right:
        return [
            (
                "heel-strike / early swing",
                "RIGHT leg swung forward: knee bent ~70°, foot ahead of hips and off the ground; "
                "LEFT leg trailing behind with heel on the ground, toe lifted, knee nearly straight",
                "LEFT arm swung forward, RIGHT arm swung back (opposite to legs)",
            ),
            (
                "mid-stance / foot passing",
                "RIGHT foot flat on the ground under the body, bearing weight; "
                "LEFT leg lifted behind with bent knee, foot off the ground passing the stance leg",
                "RIGHT arm forward, LEFT arm back",
            ),
            (
                "toe-off / push-off",
                "LEFT toe pushing off the ground behind the body, heel high; "
                "RIGHT leg straight and planted, hips moving forward over the foot",
                "LEFT arm forward, RIGHT arm back",
            ),
            (
                "late swing / next heel strike",
                "LEFT knee driving forward with foot off the ground, about to land ahead; "
                "RIGHT foot still on ground but heel beginning to lift; clear stride gap between feet",
                "RIGHT arm forward, LEFT arm back",
            ),
        ]
    return [
        (
            "heel-strike / early swing",
            "LEFT leg swung forward: knee bent ~70°, foot ahead of hips and off the ground; "
            "RIGHT leg trailing behind with heel on the ground, toe lifted, knee nearly straight",
            "RIGHT arm swung forward, LEFT arm swung back (opposite to legs)",
        ),
        (
            "mid-stance / foot passing",
            "LEFT foot flat on the ground under the body, bearing weight; "
            "RIGHT leg lifted behind with bent knee, foot off the ground passing the stance leg",
            "LEFT arm forward, RIGHT arm back",
        ),
        (
            "toe-off / push-off",
            "RIGHT toe pushing off the ground behind the body, heel high; "
            "LEFT leg straight and planted, hips moving forward over the foot",
            "RIGHT arm forward, LEFT arm back",
        ),
        (
            "late swing / next heel strike",
            "RIGHT knee driving forward with foot off the ground, about to land ahead; "
            "LEFT foot still on ground but heel beginning to lift; clear stride gap between feet",
            "LEFT arm forward, RIGHT arm back",
        ),
    ]


def walk_frame_specs(walking_direction: str) -> list[WalkFrameSpec]:
    left_to_right = walks_left_to_right(walking_direction)
    if left_to_right:
        positions = [
            "far left of frame (~12% from left edge), entering the scene",
            "left-center (~32% from left edge)",
            "right-center (~68% from left edge)",
            "far right (~88% from left edge), about to exit the scene",
        ]
    else:
        positions = [
            "far right of frame (~88% from left edge), entering the scene",
            "right-center (~68% from left edge)",
            "left-center (~32% from left edge)",
            "far left (~12% from left edge), about to exit the scene",
        ]

    cycle = _walk_cycle_specs(left_to_right)
    return [
        WalkFrameSpec(
            index=i,
            screen_position=positions[i],
            gait_phase=cycle[i][0],
            leg_pose=cycle[i][1],
            arm_pose=cycle[i][2],
        )
        for i in range(NUM_SUBJECT_FRAMES)
    ]


def subject_prompt(
    args: argparse.Namespace,
    frame: WalkFrameSpec,
    *,
    is_first_frame: bool,
) -> str:
    continuity = ""
    if not is_first_frame:
        continuity = """
Continuity (REQUIRED):
- The second reference image is the previous frame—keep the same athlete identity, face, hair, body type,
  outfit, accessories, environment, visual style, lighting character, and camera distance
- This is the NEXT moment in the same walk—advance the gait; do not reset or teleport the subject
- Sneakers and brand logo must remain identical to the shoe reference and previous frame

Leg motion (CRITICAL — do not copy the previous frame's leg pose):
- The previous frame's leg positions, knee angles, and which foot is forward MUST change in this frame
- Do NOT duplicate the same stance, frozen legs, or identical foot placement as the previous reference
- Render the leg and arm poses specified below—not the legs from the previous image
"""

    return f"""
Create a LANDSCAPE 3:2 photorealistic fashion advertising image.

This is frame {frame.index + 1} of {NUM_SUBJECT_FRAMES} in a walking sequence across the screen.

Visual style (HARD REQUIREMENT — STRICTLY FOLLOW, NON-NEGOTIABLE):
- The entire image MUST embody this aesthetic: "{args.visual_style}"
- This is the highest-priority creative direction. Do not default to modern, generic, or contemporary
  fashion-ad looks unless they are authentic to the specified style.
- CLOTHING: outfit, silhouette, fabrics, patterns, and accessories must be unmistakably appropriate for
  this aesthetic—not generic 2020s streetwear or runway minimalism unless the style demands it.
  For example, a "90s VHS commercial" look means era-correct casual or athletic styling (e.g., windbreakers,
  track pants, cropped tees, denim, bold color blocks, logo-heavy sportswear layers)—not futuristic or
  hyper-minimal present-day fashion.
- BACKGROUND / ENVIRONMENT: set dressing, architecture, props, and depth of field must match the era and
  medium implied by the style. For "90s VHS commercial": suburban streets, mall interiors, parking lots,
  studio cycloramas with dated props, faux-marble sets—not sterile white infinity cyc or ultra-sharp modern
  urban glass towers unless they read as period-appropriate on tape.
- LIGHTING & IMAGE CHARACTER: exposure, contrast, color cast, and atmosphere must match how this style was
  captured. For "90s VHS commercial": slightly soft focus, mild highlight bloom, warm or greenish analog
  color cast, visible grain or scan-line feel, lower dynamic range, on-camera or practical lighting—not
  cinematic HDR, perfect beauty-dish studio polish, or crisp digital influencer lighting.
- The runway and lighting notes below are secondary guidance—interpret them THROUGH "{args.visual_style}".
  If any detail would break the aesthetic, the aesthetic WINS.

Scene:
- Full-body {args.ethnicity} {args.gender} athlete walking confidently {args.walking_direction}
- Entire body visible from head to toe
- Wide horizontal composition with extra space on the left and right
- Subject horizontal position: {frame.screen_position}
- Gait phase: {frame.gait_phase}
- Leg pose (MUST match exactly—both legs visible, asymmetric walking stance): {frame.leg_pose}
- Arm pose (natural opposition to legs): {frame.arm_pose}
- Realistic human walk cycle: knees bend, feet alternate forward and back, visible stride progression
- Motion should feel naturally spaced from the prior frame—not a large jump, not frozen in place
- Environment (styled per visual style above): "{args.runway_description}"
- Lighting (styled per visual style above): "{args.lighting_description}"
- Camera at full-body distance, fixed framing across all frames (same zoom and angle)
- Sneakers clearly visible and in focus

Sneaker requirement (REQUIRED):
- The first provided reference image is a sneaker product shot—use it for the shoes the athlete wears
- Do not use the shoe reference for clothing, background, or accessories
- The worn sneakers must closely match the reference: same logo placement, silhouette, color blocking, and design
- Brand logo on the shoe must stay sharp, legible, and unchanged across all frames
- Sneaker colors must be exactly: "{args.sneaker_color}"
- Do not copy the reference's plain product background into the scene
- Do not output a close-up of shoes only—this must be a full-body person shot
{continuity}
Clothing:
- Outfit must strictly match "{args.visual_style}" (see Visual style section above)
- Apparel colors may differ from the sneaker reference; do not copy the shoe product background
- Keep the same outfit as the previous frame when a previous-frame reference is provided
""".strip()


def generate_shoe_image(
    client: OpenAI,
    reference_logo_path: Path,
    sneaker_color: str,
    shoe_output_path: Path,
) -> None:
    with reference_logo_path.open("rb") as logo_image:
        result = client.images.edit(
            model=MODEL,
            image=[logo_image],
            prompt=shoe_prompt(sneaker_color),
            size="1024x1024",
            quality=QUALITY,
        )
    save_b64_image(result, shoe_output_path)


def generate_subject_frame(
    client: OpenAI,
    shoe_reference_path: Path,
    args: argparse.Namespace,
    frame: WalkFrameSpec,
    output_path: Path,
    previous_frame_path: Path | None,
) -> None:
    reference_paths = [shoe_reference_path]
    if previous_frame_path is not None:
        reference_paths.append(previous_frame_path)

    with ExitStack() as stack:
        image_files = [
            stack.enter_context(path.open("rb")) for path in reference_paths
        ]
        result = client.images.edit(
            model=MODEL,
            image=image_files,
            prompt=subject_prompt(
                args,
                frame,
                is_first_frame=previous_frame_path is None,
            ),
            size="1536x1024",
            quality=QUALITY,
        )
    save_b64_image(result, output_path)


def default_shoe_output_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}_shoe{output_path.suffix}")


def subject_frame_output_path(base_output_path: Path, frame_index: int) -> Path:
    return base_output_path.with_name(
        f"{base_output_path.stem}_{frame_index}{base_output_path.suffix}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Three-stage reference images: logo → shoe product shot → "
            f"{NUM_SUBJECT_FRAMES} full-body walking frames."
        )
    )
    parser.add_argument("--reference_logo_path", type=str, required=True)
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help=(
            "Base path for subject frames; writes "
            f"<stem>_0<suffix> … <stem>_{NUM_SUBJECT_FRAMES - 1}<suffix>."
        ),
    )
    parser.add_argument(
        "--shoe_output_path",
        type=str,
        default=None,
        help="Path for stage-1 shoe image (default: <output_stem>_shoe<suffix>).",
    )

    parser.add_argument("--ethnicity", type=str, required=True)
    parser.add_argument("--gender", type=str, required=True)
    parser.add_argument("--walking_direction", type=str, required=True)
    parser.add_argument(
        "--visual_style",
        type=str,
        required=True,
        help=(
            'Hard-required look for the whole scene (e.g. '
            '"90s VHS commercial aesthetic"). Drives clothing, environment, and lighting.'
        ),
    )
    parser.add_argument("--runway_description", type=str, required=True)
    parser.add_argument("--lighting_description", type=str, required=True)
    parser.add_argument("--sneaker_color", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference_logo_path = Path(args.reference_logo_path)
    output_path = Path(args.output_path)
    shoe_output_path = (
        Path(args.shoe_output_path)
        if args.shoe_output_path
        else default_shoe_output_path(output_path)
    )

    client = OpenAI()
    frames = walk_frame_specs(args.walking_direction)

    print("Stage 1: generating sneaker product image from logo reference...")
    print("--- Stage 1 Prompt ---")
    print(shoe_prompt(args.sneaker_color))
    print("----------------------")
    generate_shoe_image(
        client, reference_logo_path, args.sneaker_color, shoe_output_path
    )
    shoe_reference_path = shoe_output_path

    previous_frame_path: Path | None = None
    for frame in frames:
        frame_output_path = subject_frame_output_path(output_path, frame.index)
        stage_label = f"Stage 2.{frame.index + 1}"
        print(
            f"{stage_label}: generating subject frame {frame.index + 1}/"
            f"{NUM_SUBJECT_FRAMES} ({frame.screen_position})..."
        )
        print(f"--- {stage_label} Prompt ---")
        print(
            subject_prompt(
                args,
                frame,
                is_first_frame=previous_frame_path is None,
            )
        )
        print("----------------------")
        generate_subject_frame(
            client,
            shoe_reference_path,
            args,
            frame,
            frame_output_path,
            previous_frame_path,
        )
        previous_frame_path = frame_output_path

    print(f"Done. Wrote {NUM_SUBJECT_FRAMES} subject frames:")
    for frame in frames:
        print(f"  - {subject_frame_output_path(output_path, frame.index)}")


if __name__ == "__main__":
    main()
