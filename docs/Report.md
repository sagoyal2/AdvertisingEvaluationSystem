

# Project Report
The goal of this project is to build a minimal end-to-end system that generates a short (5 second) video. Instead of optimizing for visual quality we will try to make something that is more end-to-end with evaluation metrics showing improvement. We will also only be running inference on various closed and open source models, so no fine-tuning or training of models was done for this effort.

## Table of contents

- [Background](#background)
- [Method](#method)
  - [Setting Baseline](#setting-baseline)
  - [Improving Baseline (consistency)](#improving-baseline-consistency)
  - [Extending Baseline (stylization, etc)](#extending-baseline-stylization-etc)
- [Evaluation](#evaluation)
  - [VLM Based Methods](#vlm-based-methods)
  - [Similarity Score Methods](#similarity-score-methods)
  - [Similarity Score on 90s VHS style](#similarity-score-on-90s-vhs-style)
- [Future Work and Limitations](#future-work-and-limitations)

## Background
As a means of doing a quick evaluation of where SOTA video generation models stand we used [FAL's API](https://fal.ai/dashboard) to create the following advertisement videos. We provided the same **image**:

<img src="Background/reference_air_jordon.jpg" alt="Air Jordon" width="320">

and **prompt**: A model walking in sneakers, with a provided logo and a distinct visual style (e.g., 90s VHS commercial aesthetic). *Note that while some models expect a specific starting frame video, we instead select the option to just provide an image (and don't given any other explicit guidance)*

Below are the generated videos along with the corresponding company, model, price and generation times.


<table>
  <tr>
    <td align="center" width="33%">
      <b>Alibaba / Happy Horse / $1.40 / 187.4 s</b><br>
      <img src="Background/gif/alibaba_happy_horse.gif" width="100%">
    </td>
    <td align="center" width="33%">
      <b>Bytedance / Seedance 2.0 / $1.52 / 187.4 s</b><br>
      <img src="Background/gif/bytedance_seedance_2.gif" width="100%">
    </td>
    <td align="center" width="33%">
      <b>Google / Veo 3 / $1.60 / 61.9 s</b><br>
      <img src="Background/gif/google_veo3.gif" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <b>Kling / v2.5 Turbo / $0.35 / 63.2 s</b><br>
      <img src="Background/gif/kling_video_v2.5_turbo.gif" width="100%">
    </td>
    <td align="center" width="33%">
      <b>Minimax / Hailuo 02 / $0.27 / 82.5 s</b><br>
      <img src="Background/gif/minimax_hailuo02.gif" width="100%">
    </td>
    <td align="center" width="33%">
      <b>xAI / Grok / $0.35 / 54.5 s</b><br>
      <img src="Background/gif/xai_grok_imagine_video.gif" width="100%">
    </td>
  </tr>
</table>

In general we see that the highest visual interest and quality are Seedance 2.0 and Veo 3. They do a good job of taking the reference image, making it pop/zap like a hard cut and then transition into a model walking with the shoes. The worst video generated is with Kling as it simply tries to animate the figure in the reference image directly and so the video does not correctly align with the prompt.

Among all the generated videos however we see some biases and common artifacts.

1. Their model is always an african america male athlete, while the Jumpman logo is a silhouette of the basketball player Michael Jordan, not all those who wear these shoes fit that demographics. This is especially important to global companies like Nike who have an audience of various backgrounds.

2. After looking at some real images of Air Jordons we see that the logo is usually visible on either the tongue or inner sole of the shoe. However only the Seedance 2.0 model is able to incorporate this brand specific placement in the video, the rest simply omit the logo entirely and only keep it on the first image.

Real Examples of [Air Jordon 1 Mid](https://www.nike.com/t/air-jordan-1-mid-shoes-tXSJ73/554724-069?):

<table>
  <tr>
    <th align="center">Side View</th>
    <th align="center">Top View</th>
  </tr>
  <tr>
    <td align="center"><img src="Background/side_view.png" alt="Side View" width="240" height="180" style="object-fit: contain;"></td>
    <td align="center"><img src="Background/top_view.png" alt="Top View" width="240" height="180" style="object-fit: contain;"></td>
  </tr>
</table>

3. Lastly, since we evaluated these models on a globally recognized brand like Nike we see that visuals created even with the Air Jordon logo were able to create videos with the iconic swoosh logo when **none** was provided. This is probably an example of bias in the training data set from real world images and in the case proves useful as means of better video generation. However this same sort of in-context learning is likely not going to occur for more obscure or unknown brands when they are not in the dataset during training, and adding multiple representative references is a difficult task.


Based on the above analysis, we proceed to build a system in the following manner with the following conditions:
1. We want to the model to easily be authorable / directable so that a user can add any sort of reference image (logo), or text (descriptions about the model's demographics, walking direction and shoe color, aesthetic quality) and the video should convey the desired message.

2. We want to be cheaper than commercial models, we will sacrifice visual quality for a more iterative and bespoke end to end system. Notice that above Seedance 2.0 took $1.52 and 3 minute to create the best 5 second video. The efficiency and quality standard by this method is what our system will try to beat.

## Method
### Setting Baseline
Our first step is to create videos that are temporally coherent and preserve the required logo. To do so we utilize [LTX-2.3](https://github.com/Lightricks/LTX-2/tree/main) a SOTA open-source video generation model. It has the capability to take both text and image as input and generate 5 seconds of video at 720p.

We first share results and then explain the steps to reach the baseline. The top row is the video and below is the keyframe reference image.

<table>
  <tr>
    <th align="center" width="25%">Prompt</th>
    <th align="center" width="25%">Prompt + Reference Logo</th>
    <th align="center" width="25%">Prompt + Reference Object Image</th>
    <th align="center" width="25%">Refined Prompt + Reference Subject Image</th>
  </tr>
  <tr>
    <td align="center" width="25%">
      <img src="Method/gif/output_distilled_w_prompt_wo_reference_logo.gif" alt="prompt" width="100%">
    </td>
    <td align="center" width="25%">
      <img src="Method/gif/output_distilled_w_prompt_w_reference_logo.gif" alt="prompt + reference logo" width="100%">
    </td>
    <td align="center" width="25%">
      <img src="Method/gif/output_distilled_w_prompt_w_reference_image_raw.gif" alt="prompt + reference object image" width="100%">
    </td>
    <td align="center" width="25%">
      <img src="Method/gif/output_distilled_w_prompt_w_reference_image_openai.gif" alt="prompt + reference subject image" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center" width="25%">N/A</td>
    <td align="center" width="25%">
      <img src="Background/reference_air_jordon.jpg" alt="reference logo" width="100%">
    </td>
    <td align="center" width="25%">
      <img src="Background/side_view.png" alt="reference object image" width="100%">
    </td>
    <td align="center" width="25%">
      <img src="Method/images/athlete_walking_air_jordan_landscape.png" alt="reference subject image" width="100%">
    </td>
  </tr>
</table>

1. We first attempted to generate a video with the same prompt above with no images. We see that the model create an upward panning shot starting with a focus on the shoes and then moving to the upper body of the model. Since we did not specify the type of "model" it choose to pick an individual who was walking on a fashion runway. This is slightly misaligned with our intention. However on the positive side, the model was capable of creating a spatially and temporally coherent video of the same character with smooth natural human body motion. This validates that LTX-2.3 has the capacity to achieve the required visual fidelity.

2. We next simply add in the reference logo from above. Notice that the video generation model has no notion of when to temporally use this logo and it has no notion of where to spatially place this logo in terms of the objects and subjects of the video. So it simply tries to hallucinate neighboring ideas like basketball and people walking on runways. Furthermore, there is no explicit mechanism to add "global reference" in LTX-2.3. In marketing and branding, logos and content in a brand kit serve to provide "vibes" and feelings but their actual product integration is not prescribed in this way. So injecting a global image is what is wanted by the user but not feasible by the model.

3. To alleviate this issue of the video model being unable to have global reference, we instead utilize it's keyframe and first frame conditioning along with a specific target object. We use a screenshot of an existing Air Jordon sneaker with the logo, and pass that in as keyframe conditioning with the same prompt. This video while capturing the prompt, isn't cohesive as the first half the video solely focuses on the shoe while the second half features someone walking but not with those shoes. The other issue we see is with improper 3D geometry of the shoes while the camera does a 360 degree pan around.

4. With the above findings we realize that LTX-2.3 is best capable of creating videos when the subject is clearly establish and only the motion is required to be defined. So, we decide the break the workflow in the following manner. We first use OpenAI's [gpt-image-2](https://developers.openai.com/api/docs/guides/image-generation) model to create an image capturing both the subject and object "A women wearing sneakers with nike logo", and then feed that image as the key frame during video generation. This way we are able to best utilize the strong image localization and reference provided by OpenAI and strong spatial and temporal coherence provided by LTX-2.3.


### Improving Baseline (consistency)
In this step we improved the baseline by making sure the system produced videos that adapted to all logos, and displayed the logo as prominently and clearly as possible.

We first share results and then explain the steps to improve the baseline.
| Version 1 | Version 2 | Version 3 |
|:---:|:---:|:---:|
|![version1](/docs/Method/gif/example_3_image_output_video_0.gif)|![version2](/docs/Method/gif/example_3_image_output_video_1.gif)|![version3](/docs/Method/gif/example_walk_sequence_1_video.gif)|

For completeness we also checked other nike logos to make sure that any the reference prompt and logo was able to generate a visual reference aligned with the reference logo, specifically we choose the white Converse logo:

<img src="Background/reference_converse.jpg" alt="Converse" width="320">

However we noticed with just the converse logo as the reference, OpenAI's `gpt-image-2` model was unable to produce a faithful transfer. Notice that the shoes for the keyframe image in Version 1, only has one star visible and does not include the sideways triangle bracket. This is likely because in the training dataset for the OpenAI it has seen less images of Converse logo than Nike logo, which makes sense as it is a smaller brand. So we decided to do a 2 step generation process where first we generate an image of just the product (the sneakers) with the logo and then use that generated product image as from the product reference for the full model.

**Version 1** — (GT) Logo Reference → (Generated) Keyframe Image → (Generated) Video

<table width="100%" cellspacing="8">
  <tr>
    <th align="center" width="50%">(Generated) Keyframe Reference</th>
    <th align="center" width="50%">(Generated) Video</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="Method/images/example_3_image_output_0.png" alt="(Generated) Keyframe Reference" width="100%" style="max-width: 560px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/gif/example_3_image_output_video_0.gif" alt="(Generated) Video" width="100%" style="max-width: 560px;">
    </td>
  </tr>
  <tr>
    <td valign="top" style="font-size: 0.72em; line-height: 1.3; color: #444; padding: 0 8px;">
      <b>Image prompt</b>
      <details>
        <summary style="cursor: pointer; font-size: 0.95em;">Show full prompt</summary>
        <pre style="margin: 6px 0 0 0; white-space: pre-wrap; font-family: inherit; font-size: 1em; line-height: 1.3;">Create a LANDSCAPE 3:2 photorealistic fashion advertising image.

Scene:
- Full-body East Asian female athlete walking confidently right-to-left across frame
- Entire body visible from head to toe
- Wide horizontal composition with extra space on the left and right
- The runway is: "urban sidewalk with soft bokeh city buildings in the background"
- The lighting is: "warm golden-hour sunlight from the left, natural shadows"
- Camera at full-body distance, not a portrait crop

Sneaker requirement (REQUIRED):
- The provided reference image is the brand logo—use it ONLY for the sneakers the athlete wears
- Match the reference logo's shape, placement, and branding on the shoes—do not invent a different logo
- Sneaker colors must be exactly: "cream and navy blue color blocking"

Clothing (OPTIONAL):
- Outfit and apparel colors are your choice—any style and color palette is fine
- Clothing does not need to match the reference image or the sneaker colors</pre>
      </details>
    </td>
    <td valign="top" style="font-size: 0.72em; line-height: 1.3; color: #444; padding: 0 8px;">
      <b>Video prompt</b>
      <p style="margin: 6px 0 0 0;">Style: photorealistic — The woman walks confidently forward, arms swinging naturally. Sunlight glints off her sneakers. Midway she turns smoothly and walks back with a light hop. Footsteps on pavement blend with distant city ambiance (traffic hum, faint conversation).</p>
    </td>
  </tr>
</table>

**Version 2** — (GT) Logo Reference → (Generated) Product Reference → (Generated) Keyframe Image → (Generated) Video

<table width="100%" cellspacing="8">
  <tr>
    <th align="center" width="33%">(Generated) Product Reference</th>
    <th align="center" width="33%">(Generated) Keyframe Reference</th>
    <th align="center" width="33%">(Generated) Video</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="Method/images/example_3_image_output_shoe_1.png" alt="(Generated) Product Reference" width="100%" style="max-width: 420px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/images/example_3_image_output_1.png" alt="(Generated) Keyframe Reference" width="100%" style="max-width: 420px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/gif/example_3_image_output_video_1.gif" alt="(Generated) Video" width="100%" style="max-width: 420px;">
    </td>
  </tr>
  <tr>
    <td valign="top" style="font-size: 0.68em; line-height: 1.25; color: #444; padding: 0 6px;">
      <b>Image prompt 1</b>
      <details>
        <summary style="cursor: pointer; font-size: 0.95em;">Show full prompt</summary>
        <pre style="margin: 6px 0 0 0; white-space: pre-wrap; font-family: inherit; font-size: 1em; line-height: 1.3;">Create a photorealistic sneaker product photograph on a clean neutral studio background.

Requirements:
- Show a single pair of sneakers (both shoes visible), 3/4 angle or side profile
- The brand logo from the provided reference must be clearly visible, sharp, and legible on the shoe
- Match the reference logo's shape, placement, and branding—do not invent a different logo
- Sneaker colors must be exactly: "cream and navy blue color blocking"
- Studio product lighting, soft shadows, no people, no clothing, no runway scene
- High detail on materials, stitching, sole, and logo
- Do not include text overlays, watermarks, or duplicate logos outside the shoe</pre>
      </details>
    </td>
    <td valign="top" style="font-size: 0.68em; line-height: 1.25; color: #444; padding: 0 6px;">
      <b>Image prompt 2</b>
      <details>
        <summary style="cursor: pointer; font-size: 0.95em;">Show full prompt</summary>
        <pre style="margin: 6px 0 0 0; white-space: pre-wrap; font-family: inherit; font-size: 1em; line-height: 1.3;">Create a LANDSCAPE 3:2 photorealistic fashion advertising image.

Scene:
- Full-body East Asian female athlete walking confidently right-to-left across frame
- Entire body visible from head to toe
- Wide horizontal composition with extra space on the left and right
- The runway is: "urban sidewalk with soft bokeh city buildings in the background"
- The lighting is: "warm golden-hour sunlight from the left, natural shadows"
- Camera at full-body distance, not a portrait crop
- Sneakers clearly visible and in focus

Sneaker requirement (REQUIRED):
- The provided reference image is a sneaker product shot—use it ONLY for the shoes the athlete wears
- Do not use the reference for clothing, background, or accessories
- The worn sneakers must closely match the reference: same logo placement, silhouette, color blocking, and design
- Sneaker colors must be exactly: "cream and navy blue color blocking"
- Do not copy the reference's plain product background into the scene
- Do not output a close-up of shoes only—this must be a full-body person shot

Clothing (OPTIONAL):
- Outfit and apparel colors are your choice—any style and color palette is fine
- Clothing does not need to match the reference image or the sneaker colors</pre>
      </details>
    </td>
    <td valign="top" style="font-size: 0.68em; line-height: 1.3; color: #444; padding: 0 6px;">
      <b>Video prompt</b>
      <p style="margin: 6px 0 0 0;">Style: photorealistic — The woman walks confidently forward, arms swinging naturally. Sunlight glints off her sneakers. Midway she turns smoothly and walks back with a light hop. Footsteps on pavement blend with distant city ambiance.</p>
    </td>
  </tr>
</table>


Now comparing **Version 1** to **Version 2** we see that the logo is present, however it's quality is not preserved through out the video. This suggests that perhaps a single keyframe is not enough signal as it only enforces the image at a single frame, when the length of the video is 121 frames.

So instead of a single keyframe we decide to add 2 keyframes evenly spread out throughout the video, frames 30 and frames 100. This is easy to implement as LTX-2.3 exposes this functionality, and we can ask OpenAI gpt-image-2 to generate these. 

**Version 3** — (GT) Logo Reference → (Generated) Product Reference → (Generated) Keyframe (30) Image, (Generated) Keyframe (100) Image  → (Generated) Video

<table width="100%" cellspacing="8">
  <tr>
    <th align="center" width="25%">(Generated) Keyframe @ frame 30</th>
    <th align="center" width="25%">(Generated) Keyframe @ frame 100</th>
    <th align="center" width="25%">(Generated) Video</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="Method/images/example_walk_sequence_1.png" alt="(Generated) Keyframe at frame 30" width="100%" style="max-width: 320px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/images/example_walk_sequence_3.png" alt="(Generated) Keyframe at frame 100" width="100%" style="max-width: 320px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/gif/example_walk_sequence_1_video.gif" alt="(Generated) Video" width="100%" style="max-width: 320px;">
    </td>
  </tr>
</table>


We also tested with more than 2 keyframes however we got degraded results as asking gpt-image-2 for more than 2 images of the same person at different spatial locations caused the model to simply **copy** the leg pose, leading to unnatural looking videos.

**Version 4 (Degradation)** — (GT) Logo Reference → (Generated) Product Reference → (Generated) Keyframe (10) Image, (Generated) Keyframe (50) Image, (Generated) Keyframe (80) Image, (Generated) Keyframe (120) Image  → (Generated) Video

<table width="100%" cellspacing="8">
  <tr>
    <th align="center" width="20%">(Generated) Keyframe @ frame 10</th>
    <th align="center" width="20%">(Generated) Keyframe @ frame 50</th>
    <th align="center" width="20%">(Generated) Keyframe @ frame 80</th> 
    <th align="center" width="20%">(Generated) Keyframe @ frame 120</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="Method/images/example_walk_sequence_0_0.png" alt="(Generated) Keyframe at frame 10" width="100%" style="max-width: 320px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/images/example_walk_sequence_1_0.png" alt="(Generated) Keyframe at frame 50" width="100%" style="max-width: 320px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/images/example_walk_sequence_2_0.png" alt="(Generated) Keyframe at frame 80" width="100%" style="max-width: 320px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/images/example_walk_sequence_3_0.png" alt="(Generated) Keyframe at frame 120" width="100%" style="max-width: 320px;">
    </td>    
  </tr>
</table>

Note that throughout the this process we also experimented with multiple different text prompts which can be viewed by clicking on the dropdown.

### Extending Baseline (stylization, etc)
From the improved baseline video the gap between the LTX-2.3 video and Seedance 2.0 video, is with the stylization and "90s VHS commercial aesthetic" and artistic cut between the logo and the model walking.

We aim to fix this by changing the second image generation prompt for the people specific images, as this best relates to the visual aesthetic.

Specifically we added this prompt:
```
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
```

And here were the arguments:
```
python models/OpenAI_wrapper/generate_reference_subject_image_v3.py \
  ...
  --visual_style "90s VHS commercial aesthetic" \
  --runway_description "suburban sidewalk, dated storefronts, soft background blur like camcorder depth of field" \
  --lighting_description "warm analog color cast, mild highlight bloom, on-camera practical light, visible grain" \
  ...
```

**Version 3 (East Asian Female 90s VHS commercial aesthetic)**

<table width="100%" cellspacing="8">
  <tr>
    <th align="center" width="25%">(Generated) Keyframe @ frame 30</th>
    <th align="center" width="25%">(Generated) Keyframe @ frame 100</th>
    <th align="center" width="25%">(Generated) Video</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="Method/images/example_walk_sequence_0_asian_90s.png" alt="(Generated) Keyframe at frame 30" width="100%" style="max-width: 320px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/images/example_walk_sequence_3_asian_90s.png" alt="(Generated) Keyframe at frame 100" width="100%" style="max-width: 320px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/gif/example_walk_sequence_0_video_asian_90s.gif" alt="(Generated) Video" width="100%" style="max-width: 320px;">
    </td>
  </tr>
</table>

And then by simply changing the demographics, gender and shoe color we can get something closer to Seedance 2.0
```
python models/OpenAI_wrapper/generate_reference_subject_image_v3.py \
  ... 
  --ethnicity "Black" \
  --gender "male" \
  --sneaker_color "red and black with white midsole"
  ...
```

**Version 3 (African American Male 90s VHS commercial aesthetic)**

<table width="100%" cellspacing="8">
  <tr>
    <th align="center" width="25%">(Generated) Keyframe @ frame 30</th>
    <th align="center" width="25%">(Generated) Keyframe @ frame 100</th>
    <th align="center" width="25%">(Generated) Video</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="Method/images/example_walk_sequence_0_black_90s.png" alt="(Generated) Keyframe at frame 30" width="100%" style="max-width: 320px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/images/example_walk_sequence_3_black_90s.png" alt="(Generated) Keyframe at frame 100" width="100%" style="max-width: 320px;">
    </td>
    <td align="center" valign="top">
      <img src="Method/gif/example_walk_sequence_0_video_black_90s.gif" alt="(Generated) Video" width="100%" style="max-width: 320px;">
    </td>
  </tr>
</table>

**Note** Compared to the Seedance 2.0 video the hard cuts between the logo, product and then final walking model are missing. But a similar pipeline can be used to stitch together multiple LTX-2.3 videos to generate a longer video, with all the requirements.

## Evaluation

### VLM Based Methods
We want to evaluation if the logo is preserved (we want to avoid common generation artifacts like logo mutation, typography distortion, change in shoe details and hallucinated branding). So we aim to come up with a metric that can easily detect if the video should "pass/fail", which could  trigger a regeneration event if desired.

Recall that we want the logo to be preserved throughout the entirety of the video which is several frames. A SOTA technique would be to use Vision Language Models to identify visual artifacts and prompt misalignment. These methods can directly ingest video and produce video annotation and spatial temporal analysis at both the frame and aggregate level. Example include [Google Gemini](https://ai.google.dev/gemini-api/docs) and [Physion-Atlas 1.0](https://physionlabs.ai/blog/physion-atlas1.0). However, these remain largely inaccessible without proper computing resources or are behind a paywall. 

Some open source alternatives like [Qwen3-VL](https://github.com/qwenlm/qwen3-vl) also have this capability but are cumbersome to setup for evaluation purposes. Furthermore, generic open source alternatives have no domain specificity when it comes to understanding if the same object is present within a series of images. Zooming out this is the problem of object localization and tracking which has it's own known challenges depending on the domain. 

### Similarity Score Methods
In our setting specifically, we aim to make ensure that the logo on the sneaker is clearly visible and coherent throughout the video to pass the acceptance criteria. At the time of this writing open source models are not strong enough reasoners to have a sense of these concepts.  So for our evaluation we decide to instead turn to a more classical method of visual preservation assessment: we simply check the cosine similarity between the generated reference sneaker (w logo) and a cropped bounding box of the model wearing the sneakers from the video. We compute this metric per frame.

To extract a bounding box of the shoes from the video we use [Sapien 2](https://github.com/facebookresearch/sapiens2) segmentation model. With the segmentation mask for the left and right shoe we can dilate them to cover the larger shoe area and create a bounding-box for that region. Then we feed both the reference sneaker image and the extracted sneaker image to a [DINO v2](https://github.com/facebookresearch/dinov2) model to get feature embeddings which we then use to compute the cosine similarity. An implementation detail to note is that the video crops still include non-shoe regions like the street, legs, socks (not to mention variation in pose and orientation). So instead of using the global CLS token as our feature embedding which captures "what does the whole crop look like" instead of the "what do the shoes look like", we create an embedding by averaging over the patch tokens that overlap with the segmentation mask. This makes sure that the metric is more focused on the regions of the cropped video frame where the shoes exist.

We first evaluate Version 1, 2, 3 above to sanity check that the steps we took to improve the baseline method provided quantitatively "better" (in terms of logo preservation) frames. We also display some of the worst and best shoe crops for each version. 

|Dinov2 Cosine Similarity between (Generated) Product Reference and (Generated) Video|
|:---:|
|![shoe_similarity_v123](/docs/Evaluation/images/shoe_similarity_v123.png)|


<table width="100%" cellspacing="8">
  <tr>
    <th align="center" width="12%"></th>
    <th align="center" width="29%">Version 1</th>
    <th align="center" width="29%">Version 2</th>
    <th align="center" width="29%">Version 3</th>
  </tr>
  <tr>
    <th align="center" valign="middle">Worst</th>
    <td align="center" valign="top">
      <img src="Evaluation/images/v1_worst_frame_000015.jpg" alt="Version 1 worst shoe crop at frame 15" width="100%" style="max-width: 280px;">
      <p style="margin: 6px 0 0 0; font-size: 0.85em; color: #444;">frame 15</p>
    </td>
    <td align="center" valign="top">
      <img src="Evaluation/images/v2_worst_frame_000052.jpg" alt="Version 2 worst shoe crop at frame 52" width="100%" style="max-width: 280px;">
      <p style="margin: 6px 0 0 0; font-size: 0.85em; color: #444;">frame 52</p>
    </td>
    <td align="center" valign="top">
      <img src="Evaluation/images/v3_worst_frame_000096.jpg" alt="Version 3 worst shoe crop at frame 96" width="100%" style="max-width: 280px;">
      <p style="margin: 6px 0 0 0; font-size: 0.85em; color: #444;">frame 96</p>
    </td>
  </tr>
  <tr>
    <th align="center" valign="middle">Best</th>
    <td align="center" valign="top">
      <img src="Evaluation/images/v1_best_frame_000026.jpg" alt="Version 1 best shoe crop at frame 26" width="100%" style="max-width: 280px;">
      <p style="margin: 6px 0 0 0; font-size: 0.85em; color: #444;">frame 26</p>
    </td>
    <td align="center" valign="top">
      <img src="Evaluation/images/v2_best_frame_000046.jpg" alt="Version 2 best shoe crop at frame 46" width="100%" style="max-width: 280px;">
      <p style="margin: 6px 0 0 0; font-size: 0.85em; color: #444;">frame 46</p>
    </td>
    <td align="center" valign="top">
      <img src="Evaluation/images/v3_best_frame_000117.jpg" alt="Version 3 best shoe crop at frame 117" width="100%" style="max-width: 280px;">
      <p style="margin: 6px 0 0 0; font-size: 0.85em; color: #444;">frame 117</p>
    </td>
  </tr>
</table>

As expected we see that the Version 3 video is significantly better with have similarity score twice as more as Version 1. To further visualize what the Sapien Segmentation Model isolates we visualize the masked shoe regions in the video compared against the shoe image. 

<table width="100%" cellspacing="8">
  <tr>
    <th align="center" width="25%">(Generated) Product Reference</th>
    <th align="center" width="75%">(Generated) Video Version 1, 2, 3 with Shoe Segmentation Mask</th>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%">
      <img src="Method/images/example_3_image_output_shoe_1.png" alt="Generated Product Reference" width="100%">
    </td>
    <td align="center" valign="top" width="75%">
      <img src="Evaluation/gif/shoe_mask_v123.gif" alt="Video Version 1, 2, 3 with Shoe Segmentation Mask" width="100%">
    </td>
  </tr>
  <tr>
    <td width="25%"></td>
    <td valign="top" width="75%" style="font-size: 0.72em; line-height: 1.3; color: #444; padding: 0 8px;">
      Note that in the Version 3 video the Sapiens Segmentation model seems to predict the back of the leg as being classified as left or right shoes, but this is not a concern since during the bounding box selection process and masking this region is small relative to the overall image and does not influence the results.
    </td>
  </tr>
</table>


We can use these findings to explicitly construct a threshold based on this median similarity score across all frames. For example based on the above DINO plot we can say "pass" all videos above a threshold of `0.18`. This is rather crude, but serves as a good start for evaluation.

### Similarity Score on 90s VHS style
We now run our evaluation on 6 videos for each Output setting


**Output 1** We pick the Converse logo with blue and cream color with east asian female model:
<table width="100%" cellspacing="8">
  <tr>
    <th align="center" colspan="2">Dinov2 Cosine Similarity between (Generated) Product Reference and (Generated) Video</th>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="Evaluation/images/east_asian_shoe_similarity.png" alt="shoe_similarity_v123" width="100%">
    </td>
  </tr>
  <tr>
    <th align="center" width="25%">(Generated) Product Reference</th>
    <th align="center" width="75%">Worst (Video 1) | Best (Video 5)</th>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%">
      <img src="Evaluation/images/east_asian_walk_shoe.png" alt="Generated Product Reference" width="100%">
    </td>
    <td align="center" valign="top" width="75%">
      <img src="Evaluation/gif/east_asian_vhs_comparison.gif" alt="Worst (Video __) Best (Video __)" width="100%">
    </td>
  </tr>
</table>


**Output 2** We pick the Jumpman logo with blue and cream color with african american male model:
<table width="100%" cellspacing="8">
  <tr>
    <th align="center" colspan="2">Dinov2 Cosine Similarity between (Generated) Product Reference and (Generated) Video</th>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="Evaluation/images/black_shoe_similarity.png" alt="shoe_similarity_v123" width="100%">
    </td>
  </tr>
  <tr>
    <th align="center" width="25%">(Generated) Product Reference</th>
    <th align="center" width="75%">Worst (Video 4) | Best (Video 6)</th>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%">
      <img src="Evaluation/images/black_walk_shoe.png" alt="Generated Product Reference" width="100%">
    </td>
    <td align="center" valign="top" width="75%">
      <img src="Evaluation/gif/black_vhs_comparison.gif" alt="Worst (Video __) Best (Video __)" width="100%">
    </td>
  </tr>
</table>

**Output 3** We pick the Jumpman logo with orange and black color with african america male model:
<table width="100%" cellspacing="8">
  <tr>
    <th align="center" colspan="2">Dinov2 Cosine Similarity between (Generated) Product Reference and (Generated) Video</th>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="Evaluation/images/orange_shoe_similarity.png" alt="shoe_similarity_v123" width="100%">
    </td>
  </tr>
  <tr>
    <th align="center" width="25%">(Generated) Product Reference</th>
    <th align="center" width="75%">Worst (Video 1) | Best (Video 3)</th>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%">
      <img src="Evaluation/images/orange_walk_shoe.png" alt="Generated Product Reference" width="100%">
    </td>
    <td align="center" valign="top" width="75%">
      <img src="Evaluation/gif/orange_vhs_comparison.gif" alt="Worst (Video __) Best (Video __)" width="100%">
    </td>
  </tr>
</table>

**Output 4** We pick the Jumpman logo with orange and black color with white male model:
<table width="100%" cellspacing="8">
  <tr>
    <th align="center" colspan="2">Dinov2 Cosine Similarity between (Generated) Product Reference and (Generated) Video</th>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="Evaluation/images/white_shoe_similarity.png" alt="shoe_similarity_v123" width="100%">
    </td>
  </tr>
  <tr>
    <th align="center" width="25%">(Generated) Product Reference</th>
    <th align="center" width="75%">Worst (Video 1) | Best (Video 3)</th>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%">
      <img src="Evaluation/images/white_walk_shoe.png" alt="Generated Product Reference" width="100%">
    </td>
    <td align="center" valign="top" width="75%">
      <img src="Evaluation/gif/white_vhs_comparison.gif" alt="Worst (Video __) Best (Video __)" width="100%">
    </td>
  </tr>
</table>


We see that the videos with worst median score are either have extreme logo distortion during walking motion (Output 1), completely the wrong logo (Output 2, 3, 4), or strong occlusions like cars (Output 4). Thus we see that the threshold that we set to pass or fail a video is prompt dependent but generally a median score of `0.31` or higher leads to best videos, and could be used as a filter.

Also note the oscillatory nature of the similarity scores stems from the fact that in general the clearest frames with the logo are when the foot is making contact with the ground, and not in motion. Thus the walk cycle and gait are correlated with score.

## Future Work and Limitations

This project provides a great starting point to build an end-to-end generation and evaluation system. Some directions for future work include benchmarking on more commercial closed source video generation models that are specifically designed for the advertising industry, like [Luma Dream Machine](https://dream-machine.lumalabs.ai/) and [Runway Gen 4](https://runwayml.com/product?utm_source=google&utm_medium=sem&utm_campaign=branded&utm_content=original&gad_source=1&gad_campaignid=22452532935&gbraid=0AAAAABiY0sNKD1GlVhyL62w-foHnO4X6y&gclid=Cj0KCQjwz9_QBhD_ARIsADnSCfASX6sMlYAdmDbN10qbQlJ5XF23soXRDo5ojMPuZ6LEw3fzxaVMA7IaAlUHEALw_wcB) to understand their capacity. Another evaluation we could do for our own model is using logo images that are completely unseen in the training dataset, for example both the Jumpman and Converse likely exist in the training corpus of LTX-2.3 and Seedance 2.0 and that is likely lead to the high video production quality, however a completely unseen logo could force the model to hallucinate the visual to closest neighbor in the dataset. This was already seen as the case when the iconic Nike Swoosh was being put on shoes when no mention of it existed in the text or image prompts. 

Some limitations from a production standpoint are one that if you are creating videos with human models, than current video generation are unable to generate faces that are consistent throughout all the frames. Subtle differences in identity, expression, and hair characteristics draw the audience away from the main focus of the video (this is evident in several of the videos above). However the community is well aware of this problem and ways of grounding identity are abundant, even for the specific LTX-2.3 model we choose with methods like [ID-Lora](https://github.com/ID-LoRA/ID-LoRA). A practical and unexplored limitation has to do with audio. Most advertising commercial are not silent films, and a catchy jingle or song resonates with customers. Adding either background music or lip-synced human voice is another element of video generation that could be explored, at the moment since LTX-2.3 is a joint audio-video generation model most of the videos have a camera recording sound as if someone is walking on a sidewalk. You can download the [showcase video](/docs/Evaluation/mp4/showcase.mp4) for yourself and listen.


For easy convenience and rapid iteration we only run the LTX-2.3 generation on a distilled pipeline with fp8-cast quantization, but for higher quality results we could easily run the production focused 2 stage pipeline on a larger gpu (H100) with full precision.

Let us also briefly compare inference speeds of our model vs Seedance 2.0.
```
Stage 1: Keyframe Generation takes 5 minutes 39 seconds
Stage 2: Video Generation takes 2 minutes 11 seconds
Evaluation takes 2 minutes 36 seconds
```

Only counting generation, our method takes roughly 8 minutes, and since A100s cost roughly $2.00 per hour each 5 second video costs our method roughly $0.26, which is significantly cheaper than Seedance's $1.52 per video. Since we would argue that the quality is almost equivalent (with some more guidance needed for hard cuts of the logo), the real decision making factor is the inference time, as Seedance 2.0 takes 3 minutes to generate a video.