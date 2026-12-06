#!/bin/bash
set -e

# [experiments.schema_inline_explanation_50]
# batch_size = 50
# input_representation = "inline"
# response_schema = "indexed_with_rationale"

# [experiments.schema_inline_explanation_50_shuffled]
# batch_size = 50
# pair_order = "shuffled"
# input_representation = "inline"
# response_schema = "indexed_with_rationale"



uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_inline_explanation_50 > \
    experiments/001-taxonomy-construction/runs/04-testing-evaluator-batch-size-50/schema_inline_explanation_50.json

uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_inline_explanation_50_shuffled > \
    experiments/001-taxonomy-construction/runs/04-testing-evaluator-batch-size-50/schema_inline_explanation_50_shuffled.json

