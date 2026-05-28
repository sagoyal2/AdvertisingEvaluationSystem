import argparse
import base64
from pathlib import Path

from openai import OpenAI

MODEL = "gpt-image-2"
QUALITY = "medium"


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


def subject_prompt(args: argparse.Namespace) -> str:
    return f"""
Create a LANDSCAPE 3:2 photorealistic fashion advertising image.

Scene:
- Full-body {args.ethnicity} {args.gender} athlete walking confidently {args.walking_direction}
- Entire body visible from head to toe
- Wide horizontal composition with extra space on the left and right
- The runway is: "{args.runway_description}"
- The lighting is: "{args.lighting_description}"
- Camera at full-body distance, not a portrait crop
- Sneakers clearly visible and in focus

Sneaker requirement (REQUIRED):
- The provided reference image is a sneaker product shot—use it ONLY for the shoes the athlete wears
- Do not use the reference for clothing, background, or accessories
- The worn sneakers must closely match the reference: same logo placement, silhouette, color blocking, and design
- Sneaker colors must be exactly: "{args.sneaker_color}"
- Do not copy the reference's plain product background into the scene
- Do not output a close-up of shoes only—this must be a full-body person shot

Clothing (OPTIONAL):
- Outfit and apparel colors are your choice—any style and color palette is fine
- Clothing does not need to match the reference image or the sneaker colors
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


def generate_subject_image(
    client: OpenAI,
    shoe_reference_path: Path,
    args: argparse.Namespace,
    output_path: Path,
) -> None:
    with shoe_reference_path.open("rb") as shoe_image:
        result = client.images.edit(
            model=MODEL,
            image=[shoe_image],
            prompt=subject_prompt(args),
            size="1536x1024",
            quality=QUALITY,
        )
    save_b64_image(result, output_path)


def default_shoe_output_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}_shoe{output_path.suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Two-stage reference subject image: logo → shoe product shot → full-body athlete."
    )
    parser.add_argument("--reference_logo_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument(
        "--shoe_output_path",
        type=str,
        default=None,
        help="Path for stage-1 shoe image (default: <output_stem>_shoe<suffix>).",
    )
    
    parser.add_argument("--ethnicity", type=str, required=True)
    parser.add_argument("--gender", type=str, required=True)
    parser.add_argument("--walking_direction", type=str, required=True)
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

    print("Stage 1: generating sneaker product image from logo reference...")
    print("--- Stage 1 Prompt ---")
    print(shoe_prompt(args.sneaker_color))
    print("----------------------")
    generate_shoe_image(
        client, reference_logo_path, args.sneaker_color, shoe_output_path
    )
    shoe_reference_path = shoe_output_path

    print("Stage 2: generating full-body subject image from shoe reference...")
    print("--- Stage 2 Prompt ---")
    print(subject_prompt(args))
    print("----------------------")
    generate_subject_image(client, shoe_reference_path, args, output_path)


if __name__ == "__main__":
    main()
