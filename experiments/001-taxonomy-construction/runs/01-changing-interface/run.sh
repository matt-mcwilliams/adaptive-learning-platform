#!/bin/bash
set -e

# [experiments.schema_default]
# batch_size = 5

# [experiments.schema_inline]
# batch_size = 5
# input_representation = "inline"

# [experiments.schema_explanation]
# batch_size = 5
# response_schema = "indexed_with_rationale"

# [experiments.schema_inline_explanation]
# batch_size = 5
# input_representation = "inline"
# response_schema = "indexed_with_rationale"


uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_default > \
    experiments/001-taxonomy-construction/runs/01-changing-interface/schema_default.json

uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_inline > \
    experiments/001-taxonomy-construction/runs/01-changing-interface/schema_inline.json

uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_explanation > \
    experiments/001-taxonomy-construction/runs/01-changing-interface/schema_explanation.json

uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_inline_explanation > \
    experiments/001-taxonomy-construction/runs/01-changing-interface/schema_inline_explanation.json
