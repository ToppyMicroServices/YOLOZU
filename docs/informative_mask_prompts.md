# Informative point prompts for box-to-mask refinement (Research)

This opt-in Python research module adapts the image-side cue fusion, diverse
point sampling and semantic verification in Sadeghi et al., *PinPoint:
Prompting with Informative Interior Points* (2026),
https://arxiv.org/abs/2605.26689. It starts from an existing detection box,
rather than requiring the paper's VLM localization stage. It is not an
implementation of a qualified adaptive routing bundle, and it does not
change the Stable predictions interface contract or the part inspection
acceptance rules. The upstream reported improvement is not YOLOZU evidence.

## Usage

The caller provides an RGB uint8 image, an in-bounds half-open integer
pixel xyxy box and the instance description. Convert normalized YOLO boxes
using the original image geometry before calling. The caller also supplies
a semantic verifier and a mask segmenter. No models or datasets are
downloaded, and no data are sent to a remote service by this module.

```python
from yolozu.informative_mask_prompts import (
    PointLabel, refine_mask, sam2_segmenter, select_points,
)

# Pure CPU point proposal, no model required:
points = select_points(rgb, (x0, y0, x1, y1), budget=5)

# With an independently configured local semantic verifier and SAM2 predictor:
# verify(image, query, box, points) returns one PointLabel(index, 0 or 1,
# confidence) for each candidate in the original sequence. It must distinguish
# the requested instance from neighboring parts, not merely identify foreground.
result = refine_mask(
    rgb, (x0, y0, x1, y1), instance_description,
    verifier=verify, segmenter=sam2_segmenter(predictor),
)
if result.status == "generated":
    mask = result.mask
# Otherwise preserve abstention; never create a zero mask or mark the part OK.
```

The code fuses CIELAB contrast, smoothed Sobel edge density, local gradient
entropy and a Gaussian center prior; both multiplicative and relaxed fusion
are available. It uses percentile normalization and greedy distance
suppression over local peaks. For a bounded CPU adaptation, square windows,
16 entropy bins, radius caps and binomial smoothing replace the paper's
disk/256-bin/Gaussian operations. Border pixels are excluded, the extended
crop is limited to 1,048,576 pixels, the point budget is 1–32, and weak
evidence may yield fewer points. Selection is deterministic for fixed inputs;
external model outputs need not be. Confidence 0.7 is an experimental filter,
not a calibrated probability. No verified positive, absent candidates or
a mask inconsistent with retained prompts yields abstention. Malformed
verifier results or invalid masks fail rather than silently falling back.

SAM2 is a caller-owned, optional predictor adapter. No VLM runtime, model
checkpoint, dataset or provider has been qualified by this work. Do not
treat the callback tests as a real VLM/SAM run. Model/license/hash/runtime
review remains necessary before an adaptive bundle may be activated.

## Preregistered comparison plan (not executed)

Use the same frozen boxes, model weights, image geometry, query, verifier and
single-mask SAM settings in all arms:

1. Box only (call the same segmenter with empty points and labels).
2. Uniform random interior points, fixed seed, same requested point budget,
   verifier and confidence filtering.
3. Informative points with multiplicative fusion.
4. Informative points with relaxed fusion.

Record requested, selected and retained point counts and compare both
equal-requested-budget and matched-actual-count cohorts; do not drop
abstentions from the full-cohort results. Use independent GT masks and
report per-instance IoU, aggregate intersection/union, coverage, latency
and peak memory. For missing masks report coverage and a zero-intersection
contribution against positive GT, separately from actual empty masks.
Freeze the matching policy and evaluation split before the comparison.
Include low contrast, thin scratches, specular surfaces, texture, occlusion,
holes and adjacent identical parts. Measure NOK recall and false rejection
at the part level only under a separate frozen inspection protocol. Mask
quality improvement by itself does not establish defect detection improvement.

First run the CPU structural tests:

```bash
python3 -m unittest tests.test_informative_mask_prompts
```

Real held-out industrial image results, resource measurements, real model
integration and evidence review are required before considering promotion.
