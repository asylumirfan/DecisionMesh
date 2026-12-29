# DecisionMesh 🚀
### Cost-Aware Decision Infrastructure for AI Agents

DecisionMesh is a Python-based AI task routing system designed to optimize model selection based on task complexity, execution requirements, and estimated cost.

Instead of sending every request to an expensive LLM, DecisionMesh intelligently routes tasks between lightweight models, powerful models, and deterministic tools.

The goal is to reduce unnecessary inference costs while maintaining reliable task execution.

## ✨ Key Features

- **Intelligent Task Routing:** Selects execution strategies based on task characteristics.
- **Cost Optimization:** Avoids unnecessary calls to expensive language models.
- **Multi-Provider Support:** Supports OpenAI and Anthropic model adapters.
- **Deterministic Execution:** Handles supported arithmetic operations using a calculator tool.
- **Confidence-Based Routing:** Uses routing confidence and fallback policies.
- **Automatic Fallback:** Retries eligible failed cheap-model executions using a stronger model.
- **Performance Benchmarking:** Evaluates routing strategies against a strong-model-only baseline.
- **Execution Monitoring:** Tracks latency, token usage, and estimated inference costs.

## 🏗️ System Architecture

```text
             Incoming AI Task
                    |
                    v
          +--------------------+
          |    DecisionMesh    |
          |   Decision Layer   |
          +--------------------+
                    |
           Task Feature Extraction
                    |
                    v
          +--------------------+
          |   Routing Engine   |
          +--------------------+
                    |
          +---------+----------+
          |         |          |
          v         v          v
      Cheap LLM  Strong LLM  Calculator
          |         |          |
          +---------+----------+
                    |
                    v
          +--------------------+
          | Execution & Policy |
          |     Evaluation     |
          +--------------------+
                    |
                    v
              Task Result
```

## ⚙️ How It Works

1. **Task Input:** The system receives an incoming AI task.
2. **Feature Extraction:** Task characteristics and estimated complexity are evaluated.
3. **Decision Making:** The routing engine selects an appropriate execution strategy.
4. **Task Execution:** The selected LLM or deterministic tool processes the request.
5. **Fallback Handling:** Eligible execution failures can trigger a stronger-model retry.
6. **Result Tracking:** Execution metadata, latency, token usage, and estimated costs are recorded.

## 🧠 Routing Strategy

The current deterministic routing rules include:

| Task Type | Execution Strategy |
|---|---|
| Direct arithmetic | Calculator |
| Math reasoning | Strong LLM |
| Code-related tasks | Strong LLM |
| Simple classification | Cheap LLM |
| Simple information extraction | Cheap LLM |
| Complex general tasks | Strong LLM |

An optional Jev-based decision provider is also available for model-tier selection.

## 🛠️ Tech Stack

- **Language:** Python 3.12
- **AI Integration:** OpenAI API, Anthropic API
- **Architecture:** Modular Python components
- **Testing:** Pytest
- **Code Quality:** Ruff
- **Benchmarking:** JSON and CSV reporting
- **Environment Management:** Python Virtual Environment

## 📁 Project Structure

```text
DecisionMesh/
│
├── decisionmesh/
│   ├── decision/
│   ├── execution/
│   ├── features/
│   ├── integration/
│   ├── models/
│   ├── policy/
│   ├── router/
│   └── tools/
│
├── benchmarks/
│   └── results/
│
├── scripts/
│   ├── run_benchmark.py
│   ├── run_day14.py
│   └── smoke_provider.py
│
├── tests/
│
├── .env.example
├── .gitignore
├── pyproject.toml
├── LICENSE
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.12
- Git
- pip

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd DecisionMesh
```

### 2. Create a Virtual Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -e ".[dev]"
```

### 4. Run Tests

```bash
pytest -q
```

### 5. Check Code Quality

```bash
ruff check .
```

### 6. Run Benchmark

```bash
python -m scripts.run_benchmark
```

### 7. Run Additional Evaluation

```bash
python -m scripts.run_day14
```

## 🔑 Model Configuration

DecisionMesh supports three execution configurations:

- Mock provider (default)
- OpenAI provider
- Anthropic provider

To configure a real provider, set the appropriate environment variables.

Example:

```bash
export DECISIONMESH_PROVIDER=openai
export OPENAI_API_KEY="your-api-key"

export DECISIONMESH_CHEAP_MODEL="your-cheap-model"
export DECISIONMESH_STRONG_MODEL="your-strong-model"
```

For Anthropic, configure:

```bash
export DECISIONMESH_PROVIDER=anthropic
export ANTHROPIC_API_KEY="your-api-key"
```

The project also supports independently configuring the cheap and strong model providers.

**Note:** API requests may incur charges. Mock execution is enabled by default and can be used for offline development.

## 📊 Benchmarking

The benchmark evaluates DecisionMesh against a strong-model-only baseline.

Metrics include:

- Execution latency
- Token consumption
- Estimated inference costs
- Routing decisions
- Per-category performance
- Execution success

Benchmark reports are generated in JSON and CSV formats under:

```text
benchmarks/results/
```

The default benchmark uses illustrative cost assumptions, not actual provider billing prices. Real inference costs can be estimated by configuring provider token prices.

## 🔬 Research Objective

Can an intelligent decision layer reduce AI inference costs and execution latency while maintaining task success compared with using a single powerful language model for every request?

DecisionMesh explores this question through task classification, model routing, deterministic execution, fallback policies, and benchmarking.

## 🛣️ Future Improvements

Potential areas for further development:

- Advanced task classification and feature extraction.
- Adaptive routing based on historical execution results.
- More comprehensive model-quality evaluation.
- API integration using FastAPI.
- Persistent execution and routing analytics.
- Load testing and deployment support.
- Human-in-the-loop review workflows.

These are potential improvements, not currently implemented features.

## 📌 Current Status

**Runnable prototype**

The current implementation supports deterministic routing, optional Jev decision routing, mock and real model adapters, arithmetic execution, fallback policies, and benchmark reporting.

FastAPI integration, PostgreSQL persistence, load testing, and deployment are not yet implemented.

