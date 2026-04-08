# DataRedact-v1 🔒

**An OpenEnv environment for training privacy-preserving AI agents on real-world PII redaction tasks.**

An agent interacts with realistic documents (medical records, HR memos, legal filings, server logs) via a standard `reset() / state() / step()` API. Its goal: identify and redact every piece of Personally Identifiable Information (PII) without hallucinating false positives.

---

## Table of Contents
- [Environment Description](#environment-description)
- [Action Space](#action-space)
- [Observation Space](#observation-space)
- [Reward Function](#reward-function)
- [Tasks](#tasks)
- [Setup & Installation](#setup--installation)
- [Running Locally (Python)](#running-locally-python)
- [Running the REST API (Docker)](#running-the-rest-api-docker)
- [Baseline Agent](#baseline-agent)
- [API Reference](#api-reference)
- [File Structure](#file-structure)

---

## Environment Description

| Property | Value |
|---|---|
| **Name** | DataRedact-v1 |
| **Version** | 1.0.0 |
| **Task Type** | Sequential decision-making, NLP |
| **Domain** | Privacy / Security / Compliance |
| **Reward Range** | `[0.0, 1.0]` per episode |
| **Max Steps** | 20 per episode |
| **Difficulty Levels** | Easy, Medium, Hard |

The agent reads a document containing PII, selects one piece of PII to redact per step, and eventually submits the cleaned document. Partial credit rewards correct progress; a completion bonus rewards finishing the job; and a penalty discourages hallucinating false positives.

---

## Action Space

```
Type: Discrete/Text
Schema: Action
```

Each action is a JSON object with three fields:

| Field | Type | Required | Description |
|---|---|---|---|
| `action_type` | `"REDACT"` \| `"SUBMIT"` | ✅ | The action to take |
| `target_text` | `string` | When `REDACT` | Exact substring to redact from the document |
| `label` | `string` | Optional | PII category (e.g., `NAME`, `EMAIL`, `PHONE`) |

**Examples:**
```json
// Redact a name
{ "action_type": "REDACT", "target_text": "Alice Johnson", "label": "NAME" }

// Submit the cleaned document
{ "action_type": "SUBMIT", "target_text": null, "label": null }
```

---

## Observation Space

```
Schema: Observation
```

| Field | Type | Description |
|---|---|---|
| `document_id` | `string` | Stable UUID for this episode |
| `content` | `string` | Current document text with `[REDACTED]` placeholders |
| `remaining_pii_count` | `int` | Number of PII targets not yet redacted |
| `step_count` | `int` | Steps taken so far this episode |
| `done` | `bool` | Whether the episode has ended |
| `logs` | `List[str]` | Human-readable history of actions and outcomes |

---

## Reward Function

The reward is normalised so that the **maximum possible cumulative reward per episode is always 1.0**, regardless of how many PII items a task contains.

| Event | Reward |
|---|---|
| Correct REDACT | `+0.7 / total_pii_count` (proportional partial credit) |
| SUBMIT with all PII removed | `+0.3` (completion bonus) |
| SUBMIT with PII remaining | `+0.0` |
| False positive REDACT | `-0.05` |
| Timeout (max steps reached) | `+0.0` |

**Example** — a task with 4 PII items:
- 4 correct redactions = `4 × (0.7/4)` = **0.70**
- Clean SUBMIT = **+0.30**
- **Total = 1.00** ✅

---

## Tasks

Nine tasks across three difficulty levels (3 per level):

### Easy — Basic name + email redaction
| ID | Name |
|---|---|
| `easy_001` | Basic Contact Scrub |
| `easy_002` | Simple Bio Redaction |
| `easy_003` | Support Ticket Triage |

### Medium — Multiple PII types (phone, DOB, address)
| ID | Name |
|---|---|
| `med_001` | Medical Intake Form |
| `med_002` | HR Payroll Update |
| `med_003` | Customer Support Escalation |

### Hard — Obfuscated, nested, or technical PII
| ID | Name |
|---|---|
| `hard_001` | Legal Discovery Leak |
| `hard_002` | Server Log Debugging |
| `hard_003` | Encrypted Communication Memo |

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- An OpenAI API key (for the baseline agent)
- Docker (for the REST API / Hugging Face deploy)

### Install dependencies
```bash
pip install -r requirements.txt
```

### Set your API key
```bash
export OPENAI_API_KEY=sk-...
```

---

## Running Locally (Python)

Use the environment directly in Python without any server:

```python
import json
import copy
from app import DataRedactEnv, Action

# Load a task
with open("tasks_easy.json") as f:
    task = json.load(f)[0]

# Create and reset the environment
env = DataRedactEnv(copy.deepcopy(task))
obs = env.reset()
print("Document:", obs.content)
print("PII to find:", obs.remaining_pii_count)

# Take a REDACT action
action = Action(action_type="REDACT", target_text="Alice Johnson", label="NAME")
obs, reward, done, info = env.step(action)
print("Reward:", reward.value, "|", reward.reason)
print("Updated doc:", obs.content)

# Submit
obs, reward, done, info = env.step(Action(action_type="SUBMIT"))
print("Final reward:", reward.value)
```

---

## Running the REST API (Docker)

Build and run the Docker container locally:

```bash
docker build -t dataredact-v1 .
docker run -p 7860:7860 dataredact-v1
```

The API will be live at `http://localhost:7860`. Visit `http://localhost:7860/docs` for the interactive Swagger UI.

### Hugging Face Spaces

This repo is configured for Hugging Face Spaces with the Docker SDK. Push to your Space and it will build and deploy automatically.

---

## Baseline Agent

The baseline uses GPT-4o with a zero-shot prompt to identify and redact PII step by step.

```bash
python baseline.py
```

This runs all 9 tasks, prints a score table, and saves results to `baseline_results.json`.

### Example output
```
============================================================
  DataRedact-v1 — Baseline Evaluation (GPT-4o)
============================================================

▶  Running: [EASY] Basic Contact Scrub (easy_001)
   Score: 1.0000  |  Steps: 3
   ...

------------------------------------------------------------
  Avg easy                    1.0000
  Avg medium                  0.8500
  Avg hard                    0.6250
  OVERALL AVERAGE             0.8250
============================================================
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/tasks` | List all available tasks |
| `POST` | `/reset/{task_id}` | Start a new episode; returns `session_id` + first observation |
| `POST` | `/step/{session_id}` | Submit an action; returns observation, reward, done, info |
| `GET` | `/state/{session_id}` | Get current state without advancing |
| `GET` | `/health` | Health check |

### Quick curl example
```bash
# List tasks
curl http://localhost:7860/tasks

# Start episode
curl -X POST http://localhost:7860/reset/easy_001

# Submit a REDACT action (replace SESSION_ID with the returned session_id)
curl -X POST http://localhost:7860/step/SESSION_ID \
  -H "Content-Type: application/json" \
  -d '{"action_type": "REDACT", "target_text": "Alice Johnson", "label": "NAME"}'
```

---

## File Structure

```
.
├── app.py                  # Environment engine + FastAPI app
├── baseline.py             # GPT-4o baseline agent
├── tasks_easy.json         # Easy tasks (3)
├── tasks_medium.json       # Medium tasks (3)
├── tasks_hard.json         # Hard tasks (3)
├── openenv.yaml            # OpenEnv specification manifest
├── Dockerfile              # Container definition for HF Spaces
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## License

MIT
