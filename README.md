# Adaptive Math

An experimental framework for representing mathematical knowledge, diagnosing student misconceptions, and assigning adaptive instruction.

## Objective

Create a generalized learning platform for mathematics by utilizing LLMs.

ACT mathematics serves as the initial domain of investigation.

## Current Status

The project is in early development.

The first milestone focuses on constructing a self-extending mathematical taxonomy from individual assessment items.

## Taxonomy

The [seed taxonomy](data/seed-taxonomy.jsonl) contains 21 reference skills in
linear equations, algebraic manipulation, exponents and radicals, and fractions.
Each follows the [taxonomy specification](specs/taxonomy.md) and includes worked
examples. The [working taxonomy](data/taxonomy.jsonl) starts from this seed and
is the file the classifier updates.

## Repository Structure

- `src/` — Core implementation.
- `specs/` — Technical and mathematical specifications.
- `experiments/` — Experimental implementations, methodologies, and results.
- `writeups/` — Research articles and technical discussions.
- `tests/` — Software correctness tests.
- `data/` — Dataset documentation and processing resources.

## Installation


## References


## License

Original software is licensed under the MIT License. Third-party datasets and resources retain their respective licenses.

This is an independent research project and is not affiliated with or endorsed by ACT.