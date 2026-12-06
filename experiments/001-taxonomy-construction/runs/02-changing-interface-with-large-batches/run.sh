#!/bin/bash
set -e

# [experiments.schema_default_25]
# batch_size = 25

# [experiments.schema_inline_25]
# batch_size = 25
# input_representation = "inline"

# [experiments.schema_explanation_25]
# batch_size = 25
# response_schema = "indexed_with_rationale"

# [experiments.schema_inline_explanation_25]
# batch_size = 25
# input_representation = "inline"
# response_schema = "indexed_with_rationale"



uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_default_25 > \
    experiments/001-taxonomy-construction/runs/02-changing-interface-with-large-batches/schema_default_25.json

uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_inline_25 > \
    experiments/001-taxonomy-construction/runs/02-changing-interface-with-large-batches/schema_inline_25.json

uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_explanation_25 > \
    experiments/001-taxonomy-construction/runs/02-changing-interface-with-large-batches/schema_explanation_25.json

uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_inline_explanation_25 > \
    experiments/001-taxonomy-construction/runs/02-changing-interface-with-large-batches/schema_inline_explanation_25.json
