# InternVL-U restoration prompts

This prompt set compares four restoration strategies on the same ten images
and the same P3 distortion diagnosis:

1. `R0_priority_direct`: concise priority-guided baseline in direct image mode.
2. `R1_expert_optics`: expert shallow-water optics role in direct image mode.
3. `R2_reasoning_guided`: InternVL-U native `text_image` mode, which creates a
   text restoration plan before generating the image.
4. `R3_conservative_constraints`: minimum-change, evidence-preserving edit.

The runner replaces the JSON template tokens with the selected assessment and
the deterministic correction plan. Ground-truth severities stored in the
selection manifest are never inserted into a generation prompt.

The fixed order score is `base_priority * severity_score * confidence` using
Table I weights: sun glint 5, refraction 4, caustics 3, turbidity 3, and light
absorption 2. Severities map to none 0, low 1, medium 2, and high 3.
