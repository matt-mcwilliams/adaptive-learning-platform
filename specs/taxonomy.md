# Taxonomy Specification

## 1 Problem Statement

The classifier must be able to accept an ACT question and then do two things:

1. First, update the existing taxonomy if and only if the ACT question requires a new skill or reveals an inadequacy in the specification of an existing skill.
2. Second, return a list of skills that the question directly tests.

The taxonomy should be a directed acyclic graph, maintaining prerequisite relationships between skills.

The classifier should only return the skills directly tested, and not any prerequisite skills that are only used as intermediate steps in the application of another skill.

## 2 Proposed Solution

### 2.1 Taxonomy Structure

The taxonomy consists of skills containing the following fields:

- id
- skill_name
- skill_specification
- prerequisite_ids

The id of a skill should not change when its name or specification is updated.

#### 2.1.1 Skill Specification

The skill_specification should be a multiline string with the following data:

- Description of exactly what a student should be able to do if they have mastered this skill.
- Several example problems or steps within a problem that a student who has mastered this skill should be able to answer, assuming they have mastered the prerequisites.
- Any relevant distinctions between this skill and similar skills in the taxonomy, if necessary.

#### 2.1.2 Skill Specificity

Skills should be granular enough that it's rare but not impossible to only know part of a skill, but general enough that it isn't repetitive to teach two separate skills. For example, fraction multiplication and division should be separate, but complementary vs. supplementary angles should be the same skill (using the fact that their measures sum to 90 or 180 degrees, respectively).

Two skills should generally be separate if:

- It is reasonable for a student to have mastered one skill without having mastered the other.
- Teaching a student one of the skills would not ordinarily teach them the other.
- The skills require different mathematical knowledge or procedures, rather than simply applying the same knowledge in different contexts.

Skills should represent mathematical knowledge and NOT test taking hacks such as plugging in the answer (although these "hacks" can be part of valid solutions).

#### 2.1.3 Prerequisite Relationships

A skill should have another skill as a prerequisite if knowledge of the other skill is necessary to master the first skill as specified.

Only direct prerequisites should be stored in prerequisite_ids. Prerequisites that are already accounted for through another prerequisite should not be included redundantly.

The existence of two different ways to solve a type of problem does not imply that both methods are prerequisites of the skill being tested. Alternative methods should be accounted for in the classification of individual questions rather than by treating all of them as necessary prerequisites.

#### 2.1.4 Directly Tested Skills

A skill is directly tested if the question requires the student to apply that skill as a mathematical objective in its own right, rather than only in the context of applying another skill.

For example, solving sqrt(x) - 9 = 8 requires the student to isolate the radical, square both sides, and evaluate an integer power. If these skills are prerequisites of solving radical equations, the question should only be classified as directly testing the skill of solving radical equations.

However, if a question requires the student to apply a prerequisite skill separately from the application of the skill for which it is a prerequisite, both skills should be returned.

A skill does not necessarily have to be used in every possible solution to be directly tested. The classification should account for reasonable alternative solutions without treating every possible method of solving a question as a skill that the student must know.

#### 2.1.5 Updating the Taxonomy

The classifier should be able to do three things when mapping mathematical knowledge to the taxonomy:

1. Reuse an existing skill if it adequately represents the mathematical knowledge being applied.
2. Update an existing skill if it represents the same mathematical knowledge but its specification or prerequisite_ids are inadequate.
3. Create a new skill if no existing skill adequately represents the mathematical knowledge being applied.

An existing skill should not be updated or a new skill created simply because an ACT question presents an existing skill in a different context or uses different notation.

If two existing skills should be merged, or an existing skill should be split into multiple skills, this should be specified in the LLM output for manual review. The classifier should not automatically merge or split skills, since doing so could invalidate previous classifications.

#### 2.1.6 Skill Design Principles

| Principle | Rule |
| --- | --- |
| Granularity | Separate competencies when a student could reasonably master one while systematically failing the other. |
| Generalization | Skills should represent mathematical knowledge that transfers across problem formats and contexts. |
| Diagnostic value | Separating two skills should provide meaningful information for subsequent instruction. |
| Prerequisites | A prerequisite should represent knowledge necessary for mastery of the skill as specified. Use in one possible solution method is insufficient to establish a prerequisite. |
| Reuse | Reuse an existing skill whenever its specification sufficiently encompasses the competency being assessed. |
| Decomposition | Complex skills may have independently assessable constituent skills. |
| Scope | Do not generalize a skill so broadly that mastery becomes difficult to assess reliably. |

### 2.2 Program Interface

The following functions should be exposed:

1. get_taxonomy(): return the whole taxonomy as a list of skills
2. get_prerequisites(skill_id, recursive=False): return all of the direct prerequisites of a skill, or all prerequisites if recursive=True
3. classify_question(question_data): update the taxonomy if needed and return a list of skills directly tested by the question

#### 2.2.1 classify_question

classify_question should do the following using an LLM:

1. Create example solutions that a student might take with clearly labeled steps. Include multiple solutions if there are meaningfully different ways to solve the question.
2. Assign a taxonomy skill to each mathematical step. Multiple steps may be part of the application of a single skill. If a step is a test taking hack, it should be identified as such and not assigned a skill solely on that basis.
3. If a skill needs to be updated (for example due to an incomplete specification) or added (the skill doesn't exist in the taxonomy yet), that should be specified in the LLM output. Prerequisites should also be specified for any new skill.
4. Determine which skills the question directly tests. If one of the skills is a prerequisite of a different skill that is returned, return it only if it's used in a way that requires it outside of the context of the other skill.
5. Account for alternative solutions. For example, a quadratic equation can be solved by factoring or by using the quadratic formula. The classifier should distinguish the skill of solving quadratic equations from the skills used in each individual solution, rather than returning all of the possible methods as directly tested skills. If the question explicitly requires a particular method, that method should be accounted for in the classification.

The LLM should return a structured classification proposal containing the following data:

- Example solutions with the skills used in each step.
- List of skills directly tested by the question and an explanation of why each skill was included.
- List of skills to be added to the taxonomy, if any.
- List of existing skills to be updated and the reason for each update, if any.
- Any proposed merges or splits that require manual review.

The program should validate the proposal, update the taxonomy if needed, and return the list of directly tested skills. The remaining data should be stored alongside the classification so that it can be reviewed later.

#### 2.2.2 Taxonomy Validation

The LLM should not be responsible for directly modifying the taxonomy. It should specify the modifications to be made, and the program should make the modifications if they are valid.

The program must verify that:

- All skill ids are unique.
- All prerequisite_ids correspond to valid skills.
- The taxonomy remains a directed acyclic graph.
- All skills assigned to solution steps or returned by the classifier exist in the updated taxonomy.

If any part of a proposed modification is invalid, no changes should be made to the taxonomy. The program should return an error or request a corrected proposal from the LLM.

#### 2.2.3 Data Storage

The taxonomy should be stored separately from the questions and their classifications. The following data should be stored for each classified question:

- Original question data.
- Classification proposal returned by the LLM.
- List of skills directly tested.
- Version of the taxonomy used for the classification.
- Version of the taxonomy resulting from the classification.

The taxonomy should be versioned so that changes can be reviewed and previous versions can be recovered. A taxonomy update should only be committed once the entire proposal has been validated.

#### 2.2.4 Local Taxonomy Storage API

`adaptive_math.taxonomy` uses `data/taxonomy.jsonl` relative to the source checkout, or the working directory at import time for an installed package. The file contains one UTF-8 JSON object per line, with the four fields in §2.1. Within an object, `prerequisite_ids` is an array of skill IDs and line breaks in `skill_specification` are JSON-escaped. An empty file represents an empty taxonomy.

- `get_skill(skill_id)` returns an immutable `Skill` record. Lookup functions raise `KeyError` for an unknown ID.
- `get_taxonomy()` returns the current skill records in file or insertion order.
- `add_skill(skill)` inserts a record with a new ID, and `update_skill(skill)` replaces the record with the supplied existing ID. Both accept a `Skill` or a mapping of its four fields. An update to an unknown ID raises `KeyError`. Both operations validate the resulting graph before changing the working copy.
- `get_prerequisites(skill_id, recursive=False)` returns direct prerequisites in their stored order. With `recursive=True`, it traverses prerequisites breadth-first and returns each skill once. `get_dependents(skill_id)` returns direct dependents in file or insertion order.
- `validate()` raises `ValueError` for an invalid taxonomy. Structural validation covers the record schema, unique skill IDs, known prerequisites, duplicate prerequisite IDs, cycles, and redundant direct links. The specification's mathematical criteria still require review.
- The first access loads the file. `load()` explicitly reloads it and discards unsaved edits only after successful validation. `save()` validates the working copy and atomically replaces the JSONL file. Edits stay in memory until `save()` succeeds.

Use `Taxonomy(path)` to work with a separate existing JSONL file. Instances maintain independent working copies. If two instances save to the same file, the last save determines the file contents.

#### 2.2.5 Local Classification Records

The prototype uses `QuestionClassifier.classify_question(question_data, propose)` to return the directly tested `Skill` records. The `propose` callable receives the question and a snapshot of the taxonomy. The frontend calls `QuestionClassifier.classify` to receive the full review record.

The working taxonomy remains in `data/taxonomy.jsonl`. The prototype stores question text, the original image bytes as data URLs, the structured proposal, the returned skills, model metadata, and both taxonomy versions in `data/private/taxonomy-classifier/classifications/`. The version is the SHA-256 hash of the canonical JSONL serialization. Both taxonomy snapshots are retained in the adjacent `versions/` directory. A successful classification that reuses existing skills or abstains records the same version before and after.

The classifier validates all additions and updates as one candidate graph, then validates the solution and classification references. A write lock serializes classifier commits. If the graph changes during inference, the classifier rejects the stale proposal. A pending record lets the next classification recover the review record if the process stops during the taxonomy write. The standalone storage API still uses independent working copies and callers should coordinate edits made through it with classification.

### 2.3 User Interface

Users will input through an HTML document that communicates to the backend via an API. The interface should be simple but enable users to add pictures and text for the question that will be provided to the LLM's context.

After classification, the user should be able to view:

- The skills that the question directly tests.
- The example solutions and the skills assigned to each step.
- Any additions or modifications made to the taxonomy.
- Any proposed modifications that require manual review.

Users should also be able to view the existing taxonomy and the prerequisites of individual skills.

### 2.4 LLM Details

Use GPT-6.2 Sol with medium reasoning effort as the intended main driver. The model and reasoning effort should be configurable so that other models can be evaluated without changing the implementation of the classifier.

Integrate ChatGPT OAuth access token authentication if the intended model and application are supported by a documented OAuth flow. If this is not supported, use an authorized API integration instead. Authentication and model availability should be verified before implementing this part of the program.

## 3 Evaluation

### 3.1 Classification Accuracy

Manually classify a set of representative ACT questions using the same version of the taxonomy and compare these classifications to the output of the classifier.

Evaluate whether the classifier is:

- Returning skills that the question does not directly test.
- Failing to return skills that the question directly tests.
- Creating unnecessary skills instead of using existing skills.
- Incorrectly assigning prerequisite relationships.

Precision, recall, and F1 should be calculated for the directly tested skills using a fixed taxonomy. Individual errors should be reviewed to determine whether the issue is with the classifier or the specification of the taxonomy itself.

### 3.2 Taxonomy Consistency

The same set of questions should be processed in different orders starting from the same initial taxonomy to determine the extent to which the resulting taxonomy depends on the order in which questions are classified.

The resulting taxonomies should be compared based on the mathematical knowledge represented by the skills and their prerequisite relationships, rather than their ids or names alone.

The number of new skills created per question should also be tracked to determine whether the classifier is increasingly able to reuse existing skills as the taxonomy grows.

### 3.3 Program Performance

The following data should be recorded for each classification:

- Number of input and output tokens used.
- Time taken to classify the question.
- Number of skills created or updated.
- Number of failed validation attempts.

## 4 Initial Scope

The initial implementation should be limited to constructing and evaluating the taxonomy using ACT Math questions. Student mastery estimation, lesson generation, and adaptive question selection should be implemented separately once the taxonomy and classifier are sufficiently reliable.
