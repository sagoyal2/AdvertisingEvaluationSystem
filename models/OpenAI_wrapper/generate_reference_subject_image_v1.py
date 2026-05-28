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

Sneaker requirement (REQUIRED):
- The provided reference image is the brand logo—use it ONLY for the sneakers the athlete wears
- Match the reference logo's shape, placement, and branding on the shoes—do not invent a different logo
- Sneaker colors must be exactly: "{args.sneaker_color}"


Clothing (OPTIONAL):
- Outfit and apparel colors are your choice—any style and color palette is fine
- Clothing does not need to match the reference image or the sneaker colors
""".strip()


def generate_subject_image(
    client: OpenAI,
    reference_logo_path: Path,
    prompt: str,
    output_path: Path,
) -> None:
    with reference_logo_path.open("rb") as logo_image:
        result = client.images.edit(
            model=MODEL,
            image=[logo_image],
            prompt=prompt,
            size="1536x1024",
            quality=QUALITY,
        )
    save_b64_image(result, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-stage reference subject image: logo + text prompt → full-body athlete."
    )
    parser.add_argument("--reference_logo_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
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
    prompt = subject_prompt(args)

    print("--- Prompt ---")
    print(prompt)
    print("--------------")

    client = OpenAI()
    print("Generating full-body subject image from logo reference...")
    generate_subject_image(client, reference_logo_path, prompt, output_path)


if __name__ == "__main__":
    main()
