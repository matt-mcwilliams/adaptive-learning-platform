# Results analysis

Evaluation is pending.


Experiments:

1. Experiment over first 20 questions of 26MC1. Created 39 skills with 11 prerequisites. Overall good, but inconsistencies with skill granularity. Another thing I noticed was that the model did not retroactively add prerequisite relationships.

2. Repeat experiment #1, but with shuffled dataset. Created 26 skills with only 3 prereqs. Much less granular skills. I think creating a seed dataset would help enormously, and I think adding canonical examples to the AI prompt would also be very helpful. That's what I'll add next.

3. Repeat #1 and #2 with seed dataset and canonical examples. 41 and 42 skills for the ordered and shuffled datasets, respectively. Very promising. Next I will work to quantify this.

