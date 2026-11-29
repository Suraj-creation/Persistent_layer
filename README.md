<p align="center">
  <img src="docs/readme/project-art.webp" alt="Learner model updated by a visible evidence slip" width="220">
</p>

<h1 align="center">Language-Grounded Learner State</h1>

<p align="center"><strong>Update a learner model from what a student can actually explain, and keep the evidence attached.</strong></p>

A local adaptive-learning research prototype. It asks a question, evaluates a learner’s text against a saved rubric, records exact supporting spans, and uses persistent topic state to choose a follow-up. Observation, model inference, and learner-state updates remain separate.

## Read the research contract

[The pipeline contract](docs/LEARNER_STATE_PIPELINE.md) describes verbatim evidence spans, rubric validation, transaction recovery, and follow-up selection. The [learner-state implementation](packages/learner_state_core/pipeline.py) and [regression report](RAG_AND_REGRESSION_REPORT.md) describe the practical implementation and its limits.

## Run the local research loop

Use Python 3.10+ and Node.js/npm. Start the API from the repository root.

```sh
python -m pip install -e .
python -m uvicorn apps.api.app.main:app --reload --host 127.0.0.1 --port 8002
```

In a second terminal, run the interface.

```sh
cd apps/web
npm ci
npm run dev
```

Use a sample topic and explanation to inspect how saved evidence affects the next question.

## Author

[Suraj Kumar](https://github.com/Suraj-creation) maintains this learner-state research and implementation. The [research PRD](Language_Grounded_Learner_State_Modeling_PRD.md) identifies the underlying papers and open-source projects.
