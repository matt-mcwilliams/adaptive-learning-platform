# Results analysis

Evaluation is pending.


Experiments:

1. Experiment over first 20 questions of 26MC1. Created 39 skills with 11 prerequisites. Overall good, but inconsistencies with skill granularity. Another thing I noticed was that the model did not retroactively add prerequisite relationships.

2. Repeat experiment #1, but with shuffled dataset. Created 26 skills with only 3 prereqs. Much less granular skills. I think creating a seed dataset would help enormously, and I think adding canonical examples to the AI prompt would also be very helpful. That's what I'll add next.

3. Repeat #1 and #2 with seed dataset and canonical examples. 41 and 42 skills for the ordered and shuffled datasets, respectively. Very promising. Next I will work to quantify this.

4. Run the evaluator on #3. Lots of good data but I'm going to create a new dataset that I haven't looked at yet pulled from first 30 questions of 25MC4. Then I'll requantify.

5. Create datasets for ordered, reverse, and three shuffled sortings of first 30 questions of 25MC4. Then ran evaluator using GPT-6 Luna. Luna made many mistakes, so I'm looking to create a way to evaluate the evaluator success rate.