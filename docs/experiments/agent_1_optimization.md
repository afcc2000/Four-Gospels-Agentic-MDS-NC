# Agent 1 Optimization Experiments

## Objective
Improve the accuracy of `agent_1_anchoring.py` in distinguishing between `MATCH` and `NEW_EVENT`.

## Starting Configuration (experiment baseline)

> Historical. These were the values at the start of the optimization round.
> The published run uses threshold **0.60** with the combined text+title score
> (Experiment 3 below), set in `run_pipeline.py`.

- **Similarity Threshold**: 0.75
- **Embedding Search**: Uses full pericope text (Gemma Local).
- **LLM Prompt**: Includes Title, Text, and Similarity Score.
- **Criteria**: Characters, Location/Time, Main Action, Specific Details.

## Planned Experiments

### Experiment 1: Baseline
Run with the current configuration to establish a baseline.

### Experiment 2: Title Only
- **Constraint**: The agent must compare ONLY the titles of the pericopes, without access to the text content.
- **Embedding Search**: Calculate similarity based on Titles only.
- **LLM Prompt**: Include ONLY Titles (no text).

### Experiment 3: Combined Score (Text + Title)
- **Constraint**: The similarity score should be the combination (sum/average) of Text Similarity and Title Similarity.
- **Embedding Search**: Score = (Text_Similarity + Title_Similarity) / 2
- **LLM Prompt**: Standard (Title + Text), but with the new combined score.

## Results (Subset: First 2 Pericopes of Luke)

### Baseline Results
- **Jesus Procures a Donkey**: MATCH -> Christ's Entry into Jerusalem (Score: 0.95)
- **Christ's Entry into Jerusalem**: NEW_EVENT

**Analysis**: The baseline correctly identified the first event despite the title difference, thanks to text comparison. However, it surprisingly failed to match the second event which has identical titles in both Gospels. This warrants further investigation (potential LLM confusion or embedding mismatch).

### Title Only Results
- **Jesus Procures a Donkey**: NEW_EVENT
- **Christ's Entry into Jerusalem**: MATCH -> Christ's Entry into Jerusalem (Score: 1.00)

**Analysis**: As expected, "Title Only" failed to match "Jesus Procures a Donkey" because the titles are significantly different. However, it perfectly matched "Christ's Entry into Jerusalem" where titles are identical. This suggests that for identical titles, this method is very robust.

### Combined Score Results
- **Jesus Procures a Donkey**: MATCH -> Christ's Entry into Jerusalem (Score: 0.95)
- **Christ's Entry into Jerusalem**: MATCH -> Christ's Entry into Jerusalem (Score: 0.95)

**Analysis**: This configuration performed the best on this small subset. It successfully matched both events. It leveraged the text similarity for the first event (where titles differed) and likely the title similarity helped solidify the match for the second event (where Baseline failed).

## Conclusion & Next Steps
The **Combined Score** approach appears to be the most promising as it combines the strengths of both methods. It was the only configuration to correctly match both test cases.

**Recommendation**:
1. Adopt the **Combined Score** logic (Average of Text and Title similarity) as the new standard.
2. Consider adjusting the `SIMILARITY_THRESHOLD` if false positives occur. (Outcome: it was
   lowered to 0.60 for the published run, to cut false negatives.)
3. Further testing on the full dataset is recommended to confirm these findings.


[Novos Eventos (NEW_EVENT)]
- Parable of the Wicked Tenants
- Devouring Widows Houses
- The Destruction of Jerusalem and the End of the World
- The Preparation for, and the Celebration of, the Passover
- The Walk to Gethsemane and the Agony
- The Guards Mistreat Jesus
- Christ before the Council of the Elders
[Eventos Correspondentes (MATCH)]
- Jesus Procures a Donkey
- Christ's Entry into Jerusalem
- Cleansing the Temple
- The Authority of Jesus
- The Pharisees Confounded
- The Sadducees Confounded
- Judas Agrees to Betray Jesus
- Jesus Arrested
- The Denial of Peter
- The Trial Before Pilate
- The Crucifixion and Death of Christ
- Jesus Buried
- The Resurrection of Christ