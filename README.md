# Advertising Generation and Evaluation System

<table width="100%" cellspacing="8">
  <tr>
    <th align="center" width="33%">Logo</th>
    <th align="center" width="33%">(Commerical) Seedance 2.0 Video</th>
    <th align="center" width="34%">(Open) Our Video System </th>
  </tr>
  <tr>
    <td align="center" valign="top" width="33%">
      <img src="docs/Background/reference_air_jordon.jpg" alt="jumpman_logo" width="100%">
    </td>
    <td align="center" valign="top" width="33%">
      <img src="docs/Background/gif/bytedance_seedance_2.gif" alt="commercial_system" width="100%">
    </td>
    <td align="center" valign="top" width="34%">
      <img src="docs/Evaluation/gif/showcase.gif" alt="our_system" width="100%">
    </td>
  </tr>
</table>

As of May 2026 there are a multitude of video generation models out there, with a variety of capabilities in both the open source and Commercial setting. In the project we try to understand the generation capacity of such models and build a light evaluation framework on top. Concretely we will build a minimal end-to-end system that generates a short 5 second video of: "A model walking in sneakers, with a provided logo and a distinct visual style (e.g., 90s VHS commercial aesthetic)." We **strongly recommend** the user to read through the [Report](/docs/Report.md), as it covers the system in detail and which models we use for generation and evaluation.

## TLDR System Overview
|System Design|
|:---:|
|![system_design_tldf](/docs/Evaluation/images/SystemDesignTLDR.png)|

- **User Input**: We want to create a 90s VHS commercial aesthetic video of model walking with sneakers with a specific [Nike logo](https://about.nike.com/en/newsroom/collections/nike-inc-logos) and evaluate how good the generation is, particularly on the axis of logo preservation.
- **Stage 1: Key Frame Generation**: We use [OpenAI's gpt-image-2](https://developers.openai.com/api/docs/guides/image-generation) a SOTA closed source image generation model, to first create a reference product image from the logo, and then reference subject keyframes from the reference product image.
- **Stage 2: Video Generation**: We use [LTX-2.3](https://github.com/Lightricks/LTX-2/tree/main) an open source video generation model and condition the generation based on the reference keyframes and aesthetic prompt.
- **Evaluation**: We derive a similarity score metric using [SAPIENS 2](https://github.com/facebookresearch/sapiens2) and [DINO V2](https://github.com/facebookresearch/dinov2) to assess frame level visual quality.

## Code Setup

**Compute Requirements** This code requires you have access to at least an A100 gpu to run the open source models (LTX-2.3, Sapiens 2, DINO v2).

Clone Repo
```
git clone https://github.com/sagoyal2/AdvertisingEvaluationSystem.git DemoAdvertisingEvaluationSystem
```

Create and enable environment (with uv)
```
curl -LsSf https://astral.sh/uv/install.sh | sh
cd DemoAdvertisingEvaluationSystem
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
# you should see something like this (DemoAdvertisingEvaluationSystem) machine@ip:~/DemoAdvertisingEvaluationSystem$ 
```

We need to download the model repositories, weights for LTX-2.3 and Sapiens2
After cloning repo you will see this structure:
```
DemoAdvertisingEvaluationSystem/
├── ...
├── models/
│   ├── LTX-2_wrapper
│   ├── OpenAI_wrapper
│   └── sapiens2_wrapper
└── ...
```

After the below steps you should have the following structure:
```
DemoAdvertisingEvaluationSystem/
├── ...
├── models/
│   ├── LTX-2/
│   │   └── path/
│   │       └── to/
│   │           ├── Gemma/
│   │           │   └── ... # models here
│   │           └── LTXModels/
│   │               └── ... # models here
│   ├── LTX-2_wrapper
│   ├── OpenAI_wrapper
│   ├── sapiens2/
│   │   └── sapiens_host/
│   │       └── seg/
│   │           └── ... # models here
│   └── sapiens2_wrapper
└── ...
```

Clone LTX-2.3 repo and download weights
```
# clone repo
cd DemoAdvertisingEvaluationSystem/models
git clone https://github.com/Lightricks/LTX-2.git
cd LTX-2

# download LTX weights (this is 157GB)
hf download Lightricks/LTX-2.3 --local-dir /home/ubuntu/DemoAdvertisingEvaluationSystem/models/LTX-2/path/to/LTXModels

# download text encoder weights
hf auth login # you need to do this to access Gemma Model
hf download google/gemma-3-12b-it-qat-q4_0-unquantized --local-dir ~/DemoAdvertisingEvaluationSystem/models/LTX-2/path/to/Gemma
```

Clone Sapiens2 repo and download weights
```
# clone repo
cd DemoAdvertisingEvaluationSystem/models
git clone https://github.com/facebookresearch/sapiens2.git
cd sapiens2
export SAPIENS_ROOT=$(pwd)

# download segmentation model weights 
hf download facebook/sapiens2-seg-1b sapiens2_1b_seg.safetensors \
    --local-dir ~/DemoAdvertisingEvaluationSystem/models/sapiens2/sapiens2_host/seg

```


## Running Code

### Terminal Setup
For convenience we recommend opening 3 terminal shells connected to the same machine since each shell will require a different virtual environment to run the different stages and models.

1. Image Generation Terminal
```
cd DemoAdvertisingEvaluationSystem
source .venv/bin/activate # since you already have the .venv from above this should not need to install anything
# you should see something like this (DemoAdvertisingEvaluationSystem) machine@ip:~/DemoAdvertisingEvaluationSystem$ 
```

2. Video Generation Terminal
```
cd DemoAdvertisingEvaluationSystem/models/LTX-2
uv sync --frozen
source .venv/bin/activate
# you should see something like this (LTX-2) machine@ip:~/DemoAdvertisingEvaluationSystem/models/LTX-2$ 
```

3. Evaluation Terminal
```
cd DemoAdvertisingEvaluationSystem/models/sapiens2
uv venv
source .venv/bin/activate
uv pip install -e .
# you should see something like this (sapiens2) machine@ip:~/DemoAdvertisingEvaluationSystem/models/sapiens2$ 
```

### Run
Now we can run each stage, these happen in sequence and we must wait for one process to complete before running the next one. The data flow happens in and out of the `/inference` folder which at the beginning contains sample logos.

1. Stage 1: Keyframe Generation
```
export OPENAI_API_KEY="your-key-here"
cd DemoAdvertisingEvaluationSystem
# make sure you have DemoAdvertisingEvaluation venv
# (DemoAdvertisingEvaluationSystem) machine@ip:~/DemoAdvertisingEvaluationSystem$ 

python models/OpenAI_wrapper/generate_reference_subject_image_v3.py \
  --reference_logo_path inference/reference_converse.jpg \
  --output_path inference/example_walk_sequence.png \
  --ethnicity "East Asian" \
  --gender "female" \
  --walking_direction "left-to-right" \
  --visual_style "90s VHS commercial aesthetic" \
  --runway_description "suburban sidewalk, dated storefronts, soft background blur like camcorder depth of field" \
  --lighting_description "warm analog color cast, mild highlight bloom, on-camera practical light, visible grain" \
  --sneaker_color "cream and navy blue color blocking"
```

Writes `inference/example_walk_sequence_shoe.png` and keyframes `inference/example_walk_sequence_0.png` through `_3.png`.

2. Stage 2: Video Generation
```
cd DemoAdvertisingEvaluationSystem
# make sure you have LTX-2 venv
# (LTX-2) machine@ip:~/DemoAdvertisingEvaluationSystem$ 

python models/LTX-2_wrapper/generate_video_v2.py \
  --keyframes inference/example_walk_sequence_0.png inference/example_walk_sequence_3.png \
  --image-strength 0.85
```

Writes `inference/example_walk_sequence_0_video.mp4`. The wrapper invokes LTX-2 via `uv run` inside `models/LTX-2` (Terminal 2 setup must be done first).

3. Evaluation
```
cd DemoAdvertisingEvaluationSystem/models/sapiens2
export SAPIENS_ROOT=$(pwd)
# make sure you have sapiens2 venv
# (sapiens2) machine@ip:~/DemoAdvertisingEvaluationSystem$ 
cd ../sapiens2_wrapper

python get_segmentations_given_video.py \
  --video_1 ../../inference/example_walk_sequence_0_video.mp4 \
  --shoe_image ../../inference/example_walk_sequence_shoe.png \
  --output_folder ../../inference
```

Writes `inference/shoe_similarity.png`. Add `--video_2`, `--video_3`, etc. to compare multiple videos; use `--plot-median` for a median line per video.

At the end this is what your inference folder will look like:
```
inference/
├── video_1/
│   ├── frames/
│   │   └── ...
│   ├── overlays_crops/
│   │   └── ...
│   ├── overlays_full/
│   │   └── ...
│   └── shoes/
│       └── ...
├── example_walk_sequence_0.png
├── example_walk_sequence_0_video.mp4
├── example_walk_sequence_1.png
├── example_walk_sequence_2.png
├── example_walk_sequence_3.png
├── example_walk_sequence_shoe.png
├── reference_air_jordon.jpg
├── reference_converse.jpg
└── shoe_similarity.png
```


*Note* There are multiple ways to pipeline and orchestrate the generation and evaluation process using shell scripts so that multiple environments aren't needed, however this an easy task for any coding LLM and for now we only provide a minimal example.
