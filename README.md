# InsightEngine

**A local AI-powered Python SDK for data preparation, natural language analytics, and machine learning.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Version](https://img.shields.io/badge/Version-0.1.0-orange)
![Status](https://img.shields.io/badge/Status-MVP-yellow)
![Runtime](https://img.shields.io/badge/Runtime-Ollama-black)

## Overview

InsightEngine is a modular Python SDK that combines conventional data processing and machine learning with a locally hosted language model. It translates natural language requests into structured execution plans and analytical queries, rather than executing arbitrary LLM-generated Python code.

The SDK-first architecture separates backend functionality from presentation layers, allowing independent CLI and graphical interfaces to consume the same core functionality.

## Try the offline demo

From the root of this branch, with Python 3.10 or newer:

```bash
python -m pip install -e .
python examples/offline_demo.py
python examples/offline_demo.py --apply
```

The first run diagnoses a synthetic orders CSV, groups revenue by region, and previews duplicate removal and median imputation. It then shows that the SDK blocks the changes without approval. The second run explicitly approves the plan for that in-memory session and reruns the query. The raw data stays unchanged.

The demo runs through the SDK's actual query and validation components using fixed inputs; it does not demonstrate natural-language planning. Installing the SDK requires its Python dependencies, but running the demo needs no Ollama server, model download, API key, or external data.

## Project status

This is an experimental portfolio MVP, not a production-ready platform.

| Branch | Purpose | Status |
|---|---|---|
| [main](https://github.com/kanwasa/InsightEngine-v.1.0/tree/main) | Core Python SDK | MVP implemented |
| `interface/cli` | Interactive terminal extension | In development |
| `interface/gui` | Streamlit graphical extension | Planned |

## Features

- **Dataset management:** CSV ingestion, validation, independent raw and working DataFrames, and session reset.
- **Diagnostics:** schema, dimensions, missing values, duplicates, cardinality, numerical statistics, categorical frequencies and memory usage.
- **AI-assisted preprocessing:** structured plans for imputation, missing record removal, deduplication, column removal, renaming and type conversion.
- **Controlled execution:** operation allowlists, parameter validation, previews, explicit approval for destructive operations, and in-memory execution history. Failed preprocessing plans do not partially commit changes.
- **Natural language analytics:** read-only aggregations, grouped aggregations, filters, descriptive statistics, correlation, selection, counting, sorting and result limits.
- **Machine learning:** classification and regression, train-test splitting, numerical and categorical preprocessing, training and evaluation.
- **Model registry:** fitted pipeline persistence, JSON metadata, library version checks and explicit trust confirmation before deserialization.
- **Inference:** feature schema validation, column alignment and prediction using saved preprocessing and estimator pipelines.

## Architecture

```mermaid
flowchart TD
    U[Python application] --> SDK[InsightEngine SDK]
    CLI[CLI - in development] -.-> SDK
    GUI[Streamlit - planned] -.-> SDK
    SDK --> S[Session management]
    S --> R[Raw dataset]
    S --> W[Working dataset]
    SDK --> D[Diagnostics and context]
    W --> D
    D --> L[Local Qwen via Ollama]
    L --> P[Structured plan or query]
    P --> V[Validation and guardrails]
    V --> E[Controlled execution]
    E -->|Approved preprocessing| W
    E -->|Read-only analytics| A[Analytical results]
    SDK --> M[Machine learning]
    R --> M
    M --> T[Training and evaluation]
    T --> G[Model registry]
    G --> I[Schema-validated inference]
```

The `InsightEngine` class acts as a facade over the internal modules. Stateful components use object-oriented programming, while ML pipeline construction, training, evaluation and inference use functional interfaces.

## Technology stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn |
| Local LLM | Qwen 3.5 4B via Ollama |
| Structured validation | Pydantic |
| Persistence | Joblib, JSON |
| Packaging | Setuptools, pyproject.toml |
| Version control | Git, GitHub |

## Project structure

```text
insight-engine/
├── src/
│   └── insight_engine/
│       ├── __init__.py
│       ├── engine.py
│       ├── session.py
│       ├── config.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── loader.py
│       │   ├── diagnostics.py
│       │   ├── preprocessing.py
│       │   └── context.py
│       ├── analysis/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── ollama_client.py
│       │   ├── schemas.py
│       │   ├── executor.py
│       │   ├── query_schemas.py
│       │   ├── query_planner.py
│       │   └── query_executor.py
│       ├── guardrails/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── policy.py
│       │   └── validator.py
│       └── ml/
│           ├── __init__.py
│           ├── base.py
│           ├── pipeline.py
│           ├── training.py
│           ├── evaluation.py
│           ├── registry.py
│           └── inference.py
├── tests/
├── examples/
├── pyproject.toml
├── .gitignore
└── README.md
```

The local `models/` directory is created when required and is excluded from version control.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/kanwasa/InsightEngine-v.1.0.git
cd InsightEngine-v.1.0
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install the SDK

```bash
python -m pip install -e .
```

### 4. Configure Ollama (for AI features)

Install [Ollama](https://ollama.com/) and download the default model:

```bash
ollama pull qwen3.5:4b
```

If the Ollama server is not already running:

```bash
ollama serve
```

The default endpoint is `http://localhost:11434`. Diagnostics, conventional ML training and inference do not require a running Ollama server.

## Quick start

The examples below assume you provide a suitable CSV file. The illustrative employee dataset paths are not guaranteed to be included in the repository. Use datasets with the referenced columns and sufficient records for training.

### Initialize and diagnose

```python
import json
from insight_engine import InsightEngine

engine = InsightEngine("data/employees.csv")
print(engine.get_data().head())
print(json.dumps(engine.diagnose(), indent=4))

raw_df = engine.get_data(raw=True)
```

### AI-assisted preprocessing

```python
plan = engine.generate_plan(
    "Fill missing ages using the median and remove duplicate records."
)
print(plan.model_dump_json(indent=4))
print(json.dumps(engine.preview(plan), indent=4))

# Execute only after reviewing and approving the preview.
result = engine.execute(plan, approved=True)
print(result)
print(engine.get_history())
```

Restore the original dataset with `engine.reset()`.

### Natural language analytics

```python
analysis = engine.analyze("Calculate average salary by department.")
print(json.dumps(analysis, indent=4))
```

The request is converted into a structured query, validated and executed using Pandas without modifying the dataset.

### Train and save a regression model

```python
regression_result = engine.train(
    target="salary",
    task="regression",
    model="random_forest",
    test_size=0.2,
    random_state=42,
)
print(regression_result["metrics"])
engine.save_model("salary_model_v1", regression_result)
print(engine.list_models())
print(engine.get_model_metadata("salary_model_v1"))
```

For a separate classification dataset:

```python
classifier = InsightEngine("data/classification.csv")
classification_result = classifier.train(
    target="category",
    task="classification",
    model="logistic_regression",
)
print(classification_result["metrics"])
```

Training uses the raw dataset by default. Set `use_raw_data=False` to explicitly train on the working dataset, taking care to avoid data leakage.

### Model inference

```python
inference_engine = InsightEngine("data/new_employees.csv")
result = inference_engine.predict(
    model_name="salary_model_v1",
    trusted=True,
)
print(result["predictions"])
```

The inference dataset must contain the expected features. Use the same registry path as training. Only load artifacts you trust: Joblib deserialization can execute code, and the trust flag is not an authenticity check.

## Public SDK interface

| Method | Description |
|---|---|
| `get_data()` | Retrieve a copy of the working or raw dataset |
| `reset()` | Restore the original dataset |
| `diagnose()` | Generate diagnostics |
| `get_context()` | Construct structured dataset context |
| `generate_plan()` | Generate an AI preprocessing plan |
| `preview()` | Preview proposed changes |
| `execute()` | Validate and execute a plan |
| `get_history()` | Retrieve execution history |
| `analyze()` | Execute a natural language analytical request |
| `train()` | Train and evaluate a model |
| `save_model()` | Persist a fitted pipeline |
| `list_models()` | List registered models |
| `get_model_metadata()` | Retrieve model metadata |
| `load_model()` | Load a trusted model artifact |
| `predict()` | Generate predictions |

## LLM configuration

```python
from insight_engine import InsightEngine, LLMConfig

config = LLMConfig(
    model="qwen3.5:4b",
    host="http://localhost:11434",
    temperature=0.0,
    timeout=180.0,
    context_window=8192,
    max_output_tokens=2048,
)
engine = InsightEngine("data/employees.csv", llm_config=config)
```

The model receives structured context rather than the entire DataFrame: schema, dimensions, diagnostic statistics, categorical frequencies and optional limited sample records. Samples are disabled by default, but categorical summaries may still contain actual data values. Context is not anonymized.

## Machine learning workflow

```mermaid
flowchart LR
    A[Raw dataset] --> B[Validation]
    B --> C[Train-test split]
    C --> D[Training partition]
    C --> E[Testing partition]
    D --> F[Fit preprocessing and estimator]
    F --> G[Fitted pipeline]
    G --> H[Evaluation]
    E --> H
    G --> I[Model registry]
    I --> J[Schema validation]
    J --> K[Inference]
```

| Classification | Regression |
|---|---|
| Logistic Regression | Linear Regression |
| Random Forest Classifier | Random Forest Regressor |

Numerical features use median imputation and optional scaling; categorical features use most-frequent imputation and one-hot encoding. Preprocessing is fitted on the training partition and persisted with the estimator.

| Classification metrics | Regression metrics |
|---|---|
| Accuracy | MAE |
| Weighted precision | MSE |
| Weighted recall | RMSE |
| Weighted F1 | R² |
| Confusion matrix | |

### Model registry

```text
models/
└── salary_model_v1/
    ├── pipeline.joblib
    └── metadata.json
```

Metadata includes model configuration, feature schema, dataset dimensions, metrics, execution timings, creation timestamp and library versions.

## Current limitations

- CSV-only ingestion and in-memory Pandas processing.
- Limited preprocessing operations, analytical queries and ML algorithms.
- LLM output quality depends on the selected model; query accuracy has not been comprehensively benchmarked.
- Limited automated testing and security hardening; operation allowlists are not a complete security boundary.
- No comprehensive sensitive data redaction or persistent execution audit database.
- Preview approvals are not bound to dataset revisions.
- Single holdout evaluation; no automated hyperparameter optimization or model drift monitoring.
- Local filesystem model persistence and strict library version compatibility requirements.

## Roadmap

- [x] Core Python package and unified SDK interface
- [x] Dataset ingestion, diagnostics and session management
- [x] Local LLM integration and controlled preprocessing
- [x] Natural language analytics
- [x] ML training, evaluation, persistence and inference
- [ ] Interactive CLI extension
- [ ] Streamlit graphical extension
- [ ] Additional dataset formats and SQL-based analytical execution
- [ ] Expanded automated testing and benchmarking
- [ ] Data visualization and external data engineering platform integration

## Development and learning objectives

InsightEngine explores Python packaging, modular software architecture, data transformation, local language model integration, structured validation, controlled execution, and machine learning lifecycle management.

## Development transparency

This project was developed with AI-assisted coding and architectural guidance as part of a hands-on learning and portfolio development process. It is an exploratory implementation, not a production-ready platform or a fully benchmarked research system.

**Version: 0.1.0 — Core SDK MVP**
