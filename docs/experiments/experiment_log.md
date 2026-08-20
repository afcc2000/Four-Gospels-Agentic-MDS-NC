# Experiment Log: Agent Configuration & Results

This document serves as a registry for the experiments conducted with the Gospel Consolidation Pipeline. It records the specific configurations, prompts, and parameters used in each run, allowing for accurate tracking of changes and their impact on the results.

## Experiment 1: Baseline (Initial Results)

**Date/Status**: Results generated prior to Step 224 (approx. 2026-01-17).
**Objective**: Establish a baseline performance for the pipeline.
**Observations**: User reported high false negative rate (Agent 1 finding NEW_EVENT when it should be MATCH).

### 1. Agent 1: Temporal Anchoring Strategy
Responsible for identifying if a new pericope matches an existing event.

- **Model**: `gpt-4o`
  - *Notes*: Temperature: 0.0
- **Similarity Threshold**: `0.75`
  - *Notes*: **High Threshold.** Requires 75% similarity to even query LLM.
  - *Superseded*: this baseline value produced the high false-negative rate noted above.
    The published run uses **`0.60`**.
- **Score Strategy**: `Combined (Title + Text)`
  - *Notes*: Average of (TitleSim + TextSim) / 2.
- **Decision Logic**: Two-Step
  - *Notes*: 1. Embeddings Filter -> 2. LLM Confirmation


**Prompt Template (Agent 1):**
```text
You are an expert in Gospel textual analysis.
Your task is to compare two pericopes (biblical passages) and determine if they describe the SAME historical/narrative EVENT or if they are DISTINCT events.

Pericope A (Candidate):
Title: {candidate_title}
Text: {candidate_text}

Pericope B (Target):
Title: {target_title}
Text: {target_text}

Calculated Semantic Similarity: {similarity_score:.4f}

Analyze the following criteria:
1. Characters involved.
2. Location and time.
3. Main action.
4. Specific details.

Respond exclusively in JSON with the format:
{
    "decision": "MATCH" or "NEW_EVENT",
    "confidence": <float between 0.0 and 1.0>,
    "justification": "brief explanation of why"
}
```

### 2. Agent 2: Consolidation Strategy
Responsible for merging two "MATCH" events into a unified text.

- **Model**: `gpt-4o`
  - *Notes*: Temperature: 0.0
- **Output Language**: English
  - *Notes*: Explicitly enforced in prompt.


**Prompt Template (Agent 2):**
```text
You are an expert in harmonizing biblical texts.
Your task is to create a CONSOLIDATED SUMMARY that merges two versions of the same event (Pericope A and Pericope B).

OBJECTIVE:
Create a single text that combines information from both sources, preserving ALL unique details from each. The text must be fluid and coherent.

[... Inputs: Title A, Text A, Title B, Text B ...]

GUIDELINES:
1. Use neutral and respectful language.
2. If there are conflicting details, try to harmonize them or mention both variations subtly.
3. DO NOT omit important details (names, places, numbers) that appear in only one of the versions.
4. The consolidated event title must be descriptive and encompass both versions.
5. **IMPORTANT**: The output text MUST be in ENGLISH.

Respond exclusively in JSON...
```

### 3. Agent 5: Fluency Strategy
Responsible for inserting transitional connectors between events.

- **Model**: `gpt-4o`
- **Context Window**: 300 chars
  - *Notes*: Looks at end of Event A and start of Event B.
- **Scope**: Connectors Only
  - *Notes*: Does NOT rewrite text. Inserts phrases like "Meanwhile".


**Prompt Template (Agent 5):**
```text
You are a narrative flow specialist. Your ONLY task is to check if a Transitional Connector is needed between two events to smooth the flow.
output JSON format: { "transitions": [ { "index": <int>, "connector": <string|null> }, ... ] }

RULES:
1. DO NOT re-write any text. ONLY provide the connecting phrase.
2. If the flow is natural, return null.
3. Connectors must be SHORT (max 10-15 words).
4. Be PARSIMONIOUS. Only add a connector if the jump is abrupt or confusing.
5. NO new facts. ONLY time/logic transitions (e.g. 'Meanwhile', 'The next day', 'Later').

PAIRS TO EVALUATE:
[JSON Data]
```

---

## Evaluation Results: Experiment 1

**User Evaluation Area**
Please record the errors found in the output.

| Anchor ID | Title | Missing Source (Target) | Expected Result | Actual Result | Error Type | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| matthew-21-12-21-16 | Christ Visits the Temple | Luke | | NEW_EVENT | | |
| matthew-21-12-21-16 | Christ Visits the Temple | Mark | | NEW_EVENT | | |
| matthew-21-12-21-16 | Christ Visits the Temple | John | | NEW_EVENT | | |
| matthew-21-17-21-22 | The Cursing of the Fig-Tree | Luke | | NEW_EVENT | | |
| matthew-21-17-21-22 | The Cursing of the Fig-Tree | Mark | | NEW_EVENT | | |
| matthew-21-17-21-22 | The Cursing of the Fig-Tree | John | | NEW_EVENT | | |
| matthew-21-23-21-46 | The Authority of Christ; The Parable of the Two Sons and the Wicked Husbandmen | Luke | | NEW_EVENT | | |
| matthew-21-23-21-46 | The Authority of Christ; The Parable of the Two Sons and the Wicked Husbandmen | Mark | | NEW_EVENT | | |
| matthew-21-23-21-46 | The Authority of Christ; The Parable of the Two Sons and the Wicked Husbandmen | John | | NEW_EVENT | | |
| matthew-22-1-22-14 | The Parable of the Marriage Feast | Luke | | NEW_EVENT | | |
| matthew-22-1-22-14 | The Parable of the Marriage Feast | Mark | | NEW_EVENT | | |
| matthew-22-1-22-14 | The Parable of the Marriage Feast | John | | NEW_EVENT | | |
| matthew-22-15-22-22 | The Question Concerning Tribute | Luke | | NEW_EVENT | | |
| matthew-22-15-22-22 | The Question Concerning Tribute | Mark | | NEW_EVENT | | |
| matthew-22-15-22-22 | The Question Concerning Tribute | John | | NEW_EVENT | | |
| matthew-22-23-22-33 | The Question of the Sadducees | John | | NEW_EVENT | | |
| matthew-22-34-22-46 | The Silencing of the Pharisees | Luke | | NEW_EVENT | | |
| matthew-22-34-22-46 | The Silencing of the Pharisees | Mark | | NEW_EVENT | | |
| matthew-22-34-22-46 | The Silencing of the Pharisees | John | | NEW_EVENT | | |
| matthew-23-1-23-39 | Jesus Warns About the Pharisees | Luke | | NEW_EVENT | | |
| matthew-23-1-23-39 | Jesus Warns About the Pharisees | Mark | | NEW_EVENT | | |
| matthew-23-1-23-39 | Jesus Warns About the Pharisees | John | | NEW_EVENT | | |
| matthew-24-1-25-46 | The Olivet Discourse | Luke | | NEW_EVENT | | |
| matthew-24-1-25-46 | The Olivet Discourse | Mark | | NEW_EVENT | | |
| matthew-24-1-25-46 | The Olivet Discourse | John | | NEW_EVENT | | |
| matthew-26-1-26-2 | Jesus Predicts Crucifixion | Luke | | NEW_EVENT | | |
| matthew-26-1-26-2 | Jesus Predicts Crucifixion | Mark | | NEW_EVENT | | |
| matthew-26-1-26-2 | Jesus Predicts Crucifixion | John | | NEW_EVENT | | |
| matthew-26-3-26-5 | Leaders Conspire | Luke | | NEW_EVENT | | |
| matthew-26-3-26-5 | Leaders Conspire | Mark | | NEW_EVENT | | |
| matthew-26-3-26-5 | Leaders Conspire | John | | NEW_EVENT | | |
| matthew-26-6-26-13 | A Woman Anoints Jesus | Luke | | NEW_EVENT | | |
| matthew-26-6-26-13 | A Woman Anoints Jesus | John | | NEW_EVENT | | |
| matthew-26-14-26-16 | Judas Bargains for Jesus | Luke | | NEW_EVENT | | |
| matthew-26-14-26-16 | Judas Bargains for Jesus | John | | NEW_EVENT | | |
| matthew-26-17-26-19 | Jesus Gives Instructions for Supper | Luke | | NEW_EVENT | | |
| matthew-26-17-26-19 | Jesus Gives Instructions for Supper | Mark | | NEW_EVENT | | |
| matthew-26-17-26-19 | Jesus Gives Instructions for Supper | John | | NEW_EVENT | | |
| matthew-26-20-26-25 | The Passover Meal | Luke | | NEW_EVENT | | |
| matthew-26-20-26-25 | The Passover Meal | John | | NEW_EVENT | | |
| matthew-26-26-26-29 | The Institution of the Lord's Supper | Luke | | NEW_EVENT | | |
| matthew-26-26-26-29 | The Institution of the Lord's Supper | Mark | | NEW_EVENT | | |
| matthew-26-26-26-29 | The Institution of the Lord's Supper | John | | NEW_EVENT | | |
| matthew-26-30-26-35 | On the Way to Gethsemane | Luke | | NEW_EVENT | | |
| matthew-26-30-26-35 | On the Way to Gethsemane | Mark | | NEW_EVENT | | |
| matthew-26-30-26-35 | On the Way to Gethsemane | John | | NEW_EVENT | | |
| matthew-26-36-26-46 | Events at Gethsemane | Luke | | NEW_EVENT | | |
| matthew-26-36-26-46 | Events at Gethsemane | John | | NEW_EVENT | | |
| matthew-26-47-26-56 | The Betrayal and Arrest | Luke | | NEW_EVENT | | |
| matthew-26-47-26-56 | The Betrayal and Arrest | Mark | | NEW_EVENT | | |
| matthew-26-47-26-56 | The Betrayal and Arrest | John | | NEW_EVENT | | |
| matthew-26-57-26-68 | The Trial Before Caiaphas | Luke | | NEW_EVENT | | |
| matthew-26-57-26-68 | The Trial Before Caiaphas | John | | NEW_EVENT | | |
| matthew-26-69-26-75 | The Denial of Peter | John | | NEW_EVENT | | |
| matthew-27-1-27-10 | The End of Judas | Luke | | NEW_EVENT | | |
| matthew-27-1-27-10 | The End of Judas | Mark | | NEW_EVENT | | |
| matthew-27-1-27-10 | The End of Judas | John | | NEW_EVENT | | |
| matthew-27-11-27-30 | The Trial Before Pilate | Mark | | NEW_EVENT | | |
| matthew-27-31-27-56 | The Crucifixion and Death of Christ | John | | NEW_EVENT | | |
| matthew-27-57-27-66 | The Burial of Christ | Luke | | NEW_EVENT | | |
| matthew-28-1-28-10 | The Resurrection of Christ | John | | NEW_EVENT | | |
| matthew-28-11-28-15 | The Resurrection of Christ | Luke | | NEW_EVENT | | |
| matthew-28-11-28-15 | The Resurrection of Christ | Mark | | NEW_EVENT | | |
| matthew-28-11-28-15 | The Resurrection of Christ | John | | NEW_EVENT | | |
