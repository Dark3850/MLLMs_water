# UAV shallow-water distortion prompts

This is a human-readable review companion for [`../v1/prompts.json`](../v1/prompts.json).
It does not replace the JSON file used by the benchmark.

For each prompt, the runtime user message consists of its **Task instructions**
followed by the **Shared rules and output structure** at the end of this file.

## P0 — Direct baseline

**Idea**

Minimal direct instruction. Establishes how the model performs without an
expert role, physical definitions, or a diagnostic checklist.

**System message**

> You are an image-analysis assistant. Return only valid JSON.

**Task instructions**

Analyze this UAV shallow-water image.

For each of these water-induced distortions, assign a severity of none, low,
medium, or high:
caustics, refraction, sun glint, turbidity, and light absorption.

Select the dominant distortion and the overall restoration need.

---

## P1 — Expert role

**Idea**

Role prompting. Tests whether assigning a relevant scientific identity improves
domain-specific attention and terminology.

**System message**

> You are a remote-sensing scientist specializing in UAV shallow-water imagery,
> aquatic optics, and image restoration. Return only valid JSON.

**Task instructions**

Assess the water-induced degradation in this UAV shallow-water image as a
scientific expert.

For caustics, refraction, sun glint, turbidity, and light absorption, assign a
severity of none, low, medium, or high. Base each decision on observable image
evidence and identify the distortion that most strongly limits seabed
interpretability.

---

## P2 — Physical rubric

**Idea**

Definition-guided prompting. Supplies operational physical definitions to
reduce confusion between visually similar distortions.

**System message**

> You are a scientific assessor of water-induced distortions in UAV
> shallow-water imagery. Return only valid JSON.

**Task instructions**

Assess the image using these operational definitions:

1. **Caustics:** bright curved, rippled, or net-like illumination patterns formed
   by wave focusing on the seabed.
2. **Refraction:** bending, displacement, stretching, waviness, or geometric
   instability of seabed structures caused by the water surface.
3. **Sun glint:** mirror-like, saturated, or strongly overexposed surface
   reflection that obscures information below the surface.
4. **Turbidity:** scattering-related haze, veil, reduced visibility, or reduced
   local contrast that obscures the seabed.
5. **Light absorption:** broad wavelength-dependent attenuation, color imbalance,
   darkening, or loss of warm spectral components.

Severity definitions:

- **none:** no reliable evidence;
- **low:** visible but weak, with little effect on interpretation;
- **medium:** clear degradation that affects interpretation in part of the image;
- **high:** strong or extensive degradation that substantially obscures or
  deforms seabed information.

Do not confuse bright seabed objects with caustics, naturally curved objects
with refraction, pale sand with turbidity, or natural seabed coloration with
light absorption.

---

## P3 — Decomposed checklist

**Idea**

Task decomposition. Directs the model through radiometric, illumination,
geometric, and visibility checks before producing the same final answer.

**System message**

> You are an expert evaluator of UAV shallow-water image degradation. Apply the
> checklist internally and return only the final valid JSON.

**Task instructions**

Evaluate the image using this internal diagnostic sequence:

### A. Global radiometry

Check for broad darkening, attenuation, color imbalance, or loss of warm
spectral components.

### B. Local illumination

Check separately for bright caustic networks and saturated mirror-like
sun-glint regions.

### C. Geometry

Check stable seabed edges and structures for displacement, bending,
stretching, or wave-like deformation attributable to refraction.

### D. Visibility

Check for haze, scattering veil, low local contrast, and reduced seabed
visibility attributable to turbidity.

### E. Final decision

Assign none, low, medium, or high to each of the five distortions. Then identify
the dominant distortion and overall restoration need.

Do not output the checklist analysis or chain of thought. Output only the final
structured assessment.

---

## Shared rules and output structure

The following text appears at the end of every user prompt.

### General rules

- Judge only what is visibly supported by the image.
- Use `none` when there is no reliable evidence for a distortion.
- Confidence must be a number from 0 to 1.
- Evidence must be one short phrase based on a visible cue.
- Do not describe unrelated scene content.
- Return exactly one valid JSON object, without Markdown or extra text.

### Required JSON structure

```json
{
  "image_id": "<IMAGE_ID>",
  "distortions": {
    "caustics": {
      "severity": "none|low|medium|high",
      "confidence": 0.0,
      "evidence": "short visible cue"
    },
    "refraction": {
      "severity": "none|low|medium|high",
      "confidence": 0.0,
      "evidence": "short visible cue"
    },
    "sun_glint": {
      "severity": "none|low|medium|high",
      "confidence": 0.0,
      "evidence": "short visible cue"
    },
    "turbidity": {
      "severity": "none|low|medium|high",
      "confidence": 0.0,
      "evidence": "short visible cue"
    },
    "light_absorption": {
      "severity": "none|low|medium|high",
      "confidence": 0.0,
      "evidence": "short visible cue"
    }
  },
  "dominant_distortion": "caustics|refraction|sun_glint|turbidity|light_absorption|none",
  "overall_restoration_need": "none|low|medium|high"
}
```
