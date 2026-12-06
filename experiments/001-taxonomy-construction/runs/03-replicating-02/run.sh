#!/bin/bash
set -e

# [experiments.schema_default_25_shuffled]
# batch_size = 25
# pair_order = "shuffled"

# [experiments.schema_inline_25_shuffled]
# batch_size = 25
# pair_order = "shuffled"
# input_representation = "inline"

# [experiments.schema_explanation_25_shuffled]
# batch_size = 25
# pair_order = "shuffled"
# response_schema = "indexed_with_rationale"

# [experiments.schema_inline_explanation_25_shuffled]
# batch_size = 25
# pair_order = "shuffled"
# input_representation = "inline"
# response_schema = "indexed_with_rationale"



uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_default_25_shuffled > \
    experiments/001-taxonomy-construction/runs/03-replicating-02/schema_default_25_shuffled.json

uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_inline_25_shuffled > \
    experiments/001-taxonomy-construction/runs/03-replicating-02/schema_inline_25_shuffled.json

uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_explanation_25_shuffled > \
    experiments/001-taxonomy-construction/runs/03-replicating-02/schema_explanation_25_shuffled.json

uv run python experiments/001-taxonomy-construction/evaluator.py \
    --live --experiment schema_inline_explanation_25_shuffled > \
    experiments/001-taxonomy-construction/runs/03-replicating-02/schema_inline_explanation_25_shuffled.json
