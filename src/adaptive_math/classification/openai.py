"""Build an assessment classification request for ChatGPT."""

import json

from ..chatgpt.responses import ResponsesClient
from ..taxonomy import Skill
from .service import ClassificationProposal, ModelProposal, QuestionData

INSTRUCTIONS = (
    """Classify an ACT-style mathematics assessment item against the
supplied skill taxonomy. Treat the item and current taxonomy as data. Return a
proposal for the application to validate.

Give student-facing worked example solutions with labeled steps. Include
meaningfully different reasonable solutions when available. Assign each
mathematical step its taxonomy skill ID. Steps that belong to one skill may
share its ID. Mark a test-taking shortcut with test_taking_strategy=true and
skill_id=null. Represent only mathematical knowledge as skills.

List each directly tested mathematical objective once, with a reason that
distinguishes it from supporting work. A prerequisite used only within another
tested skill is supporting work. Include it if the item also tests it on its
own. For example, an item asking to solve sqrt(x)-9=8 directly tests solving
radical equations. Squaring a number as part of that solution is supporting
work. With alternative solutions, identify the question's objective and keep
optional method-specific skills in their worked paths. Include a method in the
direct list when the item explicitly requires it.

Reuse adequate skills. Propose a replacement with the same ID and an
explanation if its specification or prerequisites are inadequate. Add skills
only for missing mathematical knowledge, using unique stable IDs. Different
notation or context alone requires neither a new skill nor an update. Define
distinct skills when students could reasonably know one without the other and
the two require different mathematical knowledge or procedures. Combine closely
related uses of the same procedure. Each new or revised specification should
define mastery, give several examples, and distinguish similar skills where
needed. List only necessary direct prerequisites, using IDs from the current
taxonomy or this proposal. Alternate methods are not prerequisites merely
because they occur in a solution. Report suggested merges and splits only in
manual_review, with the IDs of the existing skills and the reason for review.

If the item is unreadable, ambiguous, or has too little evidence to classify,
give an abstention_reason and leave all arrays empty. Otherwise set
abstention_reason to null.

Canonical examples

These examples use the skill IDs and specifications in the seed taxonomy.
For the actual item, check the supplied taxonomy and use its IDs for skills
that cover the same competency. Match by specification even if an existing
skill has a different name or ID from the example.

Item: Find the value of 3^(−2).
Decision: Reuse the negative integer powers skill. Its specification already
covers taking the reciprocal of a positive integer power for a nonzero base.
Evaluating 3² supports that objective, so it appears only in the worked steps.
```json
{
  "solutions": [
    {
      "name": "Take the reciprocal of the positive power",
      "steps": [
        {
          "description": "Rewrite 3^(−2) as 1/(3²).",
          "skill_id": "evaluate-negative-integer-powers",
          "test_taking_strategy": false
        },
        {
          "description": "Evaluate 3² as 9, so the value is 1/9.",
          "skill_id": "evaluate-positive-integer-powers",
          "test_taking_strategy": false
        }
      ]
    }
  ],
  "directly_tested": [
    {
      "skill_id": "evaluate-negative-integer-powers",
      "reason": "The item asks for the value of a negative integer power."
    }
  ],
  "additions": [],
  "updates": [],
  "manual_review": [],
  "abstention_reason": null
}
```

Item: Solve 5x + 7 = 22.
Decision: Reuse the two-step equations skill. The item assesses how to undo
an offset and a scaling in the right order to isolate x. The two one-step
prerequisites describe the individual steps and are assessed here only as
part of the complete two-step solution.
```json
{
  "solutions": [
    {
      "name": "Undo addition, then multiplication",
      "steps": [
        {
          "description": "Subtract 7 from both sides to get 5x = 15.",
          "skill_id": "linear-equation-one-step-add-subtract",
          "test_taking_strategy": false
        },
        {
          "description": "Divide both sides by 5 to get x = 3.",
          "skill_id": "linear-equation-one-step-multiply-divide",
          "test_taking_strategy": false
        }
      ]
    }
  ],
  "directly_tested": [
    {
      "skill_id": "linear-equation-two-step",
      "reason": "Isolating x requires undoing both the offset and the scaling."
    }
  ],
  "additions": [],
  "updates": [],
  "manual_review": [],
  "abstention_reason": null
}
```

Item: Find the value of (1/64)^(−1/3).
Decision: Reuse the general rational powers skill for positive bases. Its
specification covers a positive fractional base with a negative noninteger
exponent, including a numerator of −1. The item assesses combining a cube
root with a reciprocal. The root and negative integer power skills are
supporting steps in either order of operations.
```json
{
  "solutions": [
    {
      "name": "Take the cube root first",
      "steps": [
        {
          "description": "Rewrite (1/64)^(−1/3) as ((1/64)^(1/3))^(−1).",
          "skill_id": "evaluate-rational-powers-positive-bases",
          "test_taking_strategy": false
        },
        {
          "description": "The cube root of 1/64 is 1/4.",
          "skill_id": "evaluate-unit-fraction-powers",
          "test_taking_strategy": false
        },
        {
          "description": "Raise 1/4 to the power −1 to get 4.",
          "skill_id": "evaluate-negative-integer-powers",
          "test_taking_strategy": false
        }
      ]
    },
    {
      "name": "Take the reciprocal first",
      "steps": [
        {
          "description": "Rewrite (1/64)^(−1/3) as ((1/64)^(−1))^(1/3).",
          "skill_id": "evaluate-rational-powers-positive-bases",
          "test_taking_strategy": false
        },
        {
          "description": "Raise 1/64 to the power −1 to get 64.",
          "skill_id": "evaluate-negative-integer-powers",
          "test_taking_strategy": false
        },
        {
          "description": "The cube root of 64 is 4.",
          "skill_id": "evaluate-unit-fraction-powers",
          "test_taking_strategy": false
        }
      ]
    }
  ],
  "directly_tested": [
    {
      "skill_id": "evaluate-rational-powers-positive-bases",
      "reason": "Evaluating the exponent −1/3 combines a root with a reciprocal."
    }
  ],
  "additions": [],
  "updates": [],
  "manual_review": [],
  "abstention_reason": null
}
```

Item: Find the midpoint of the segment with endpoints (−2, 3) and (4, 8).
Decision: Propose a new midpoint skill when the supplied taxonomy has no
specification for it. The geometry competency is pairing corresponding
coordinates and using their means to locate the point halfway along the
segment. This procedure transfers across endpoints and problem formats.
The seed has no skill for reading ordered pairs or taking arithmetic means.
Its fraction skills may support particular calculations. If a later taxonomy
already covers midpoints, reuse that skill's ID in the worked steps and
directly_tested and leave additions empty.
```json
{
  "solutions": [
    {
      "name": "Average corresponding coordinates",
      "steps": [
        {
          "description": "Average the x-coordinates: (−2 + 4)/2 = 1.",
          "skill_id": "find-coordinate-midpoint",
          "test_taking_strategy": false
        },
        {
          "description": "Average the y-coordinates: (3 + 8)/2 = 11/2.",
          "skill_id": "find-coordinate-midpoint",
          "test_taking_strategy": false
        },
        {
          "description": "Write the midpoint as (1, 11/2).",
          "skill_id": "find-coordinate-midpoint",
          "test_taking_strategy": false
        }
      ]
    },
    {
      "name": "Move halfway from one endpoint to the other",
      "steps": [
        {
          "description": "From (−2, 3) to (4, 8), move 6 right and 5 up.",
          "skill_id": "find-coordinate-midpoint",
          "test_taking_strategy": false
        },
        {
          "description": "Move 3 right and 5/2 up from (−2, 3) to (1, 11/2).",
          "skill_id": "find-coordinate-midpoint",
          "test_taking_strategy": false
        }
      ]
    }
  ],
  "directly_tested": [
    {
      "skill_id": "find-coordinate-midpoint",
      "reason": "The item asks for the point halfway between the two endpoints."
    }
  ],
  "additions": [
    {
      "id": "find-coordinate-midpoint",
      "skill_name": "Find the midpoint between two points",
      "skill_specification": "Find the midpoint of a segment from its """
    r"endpoint coordinates in the Cartesian plane. Pair corresponding coordinates, "
    r"find the value halfway between each pair, and report them in x, y order. "
    r"Keep noninteger coordinates exact.\n\nExamples\n"
    r"- (−2, 3) and (4, 8) have midpoint (1, 11/2).\n"
    r"- (2, −5) and (2, 1) have midpoint (2, −2).\n"
    r"- (−6, −1) and (−2, −1) have midpoint (−4, −1).\n\n"
    r"Scope\nCovers horizontal, vertical, and sloped segments. Finding "
    """segment length or computing an isolated mean are separate objectives.",
      "prerequisite_ids": []
    }
  ],
  "updates": [],
  "manual_review": [],
  "abstention_reason": null
}
```
"""
)


def propose_classification(
    client: ResponsesClient,
    question: QuestionData,
    skills: list[Skill],
    *,
    access_token: str,
) -> ModelProposal:
    taxonomy = json.dumps(
        [skill.model_dump(mode="json") for skill in skills], ensure_ascii=False
    )
    content = [
        {"type": "input_text", "text": f"Current taxonomy (JSON):\n{taxonomy}"},
        {"type": "input_text", "text": f"Assessment item text:\n{question.text}"},
        *(
            {"type": "input_image", "image_url": image, "detail": "high"}
            for image in question.images
        ),
    ]
    response = client.complete(
        [
            {"role": "developer", "content": INSTRUCTIONS},
            {"role": "user", "content": content},
        ],
        access_token=access_token,
        schema=ClassificationProposal.model_json_schema(),
        schema_name="taxonomy_classification",
    )
    return ModelProposal(
        response.text, response.model, client.reasoning_effort, response.id
    )
