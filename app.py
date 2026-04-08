from typing import List, Optional, Tuple, Dict, Any
from pydantic import BaseModel, Field
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uuid
import json
import os

# ---------------------------------------------------------------------------
# OpenEnv Typed Models
# ---------------------------------------------------------------------------

class Action(BaseModel):
    action_type: str = Field(
        ...,
        description="Either 'REDACT' or 'SUBMIT'",
        pattern="^(REDACT|SUBMIT)$"
    )
    target_text: Optional[str] = Field(
        None,
        description="The exact string to redact from the document"
    )
    label: Optional[str] = Field(
        None,
        description="The PII category (e.g., EMAIL, SSN, NAME, PHONE)"
    )


class Observation(BaseModel):
    document_id: str = Field(..., description="Stable ID for this episode's document")
    content: str = Field(..., description="Current document text (redacted so far)")
    remaining_pii_count: int = Field(..., description="How many PII targets are still unredacted")
    step_count: int = Field(..., description="Number of steps taken in this episode")
    done: bool = Field(..., description="Whether the episode has ended")
    logs: List[str] = Field(..., description="Action history for this episode")


class Reward(BaseModel):
    value: float = Field(..., description="Reward value, always in [0.0, 1.0] range cumulatively")
    reason: str = Field(..., description="Human-readable explanation of the reward signal")


# ---------------------------------------------------------------------------
# Environment Engine
# ---------------------------------------------------------------------------

class DataRedactEnv:
    """
    OpenEnv-compliant environment for PII redaction tasks.

    Reward structure (all cumulative rewards are normalised to [0.0, 1.0]):
      - Each correct REDACT:  +( 0.7 / total_pii_count )   — partial credit
      - Clean SUBMIT (all PII removed): +0.3               — completion bonus
      - Dirty SUBMIT (PII remaining):    +0.0               — no bonus
      - False-positive REDACT:          -0.05               — hallucination penalty
    Maximum possible reward per episode = 0.7 + 0.3 = 1.0
    """

    MAX_STEPS = 20  # safety cap to prevent infinite loops

    def __init__(self, task_data: Dict[str, Any]):
        self.task_data = task_data
        # Preserve original targets so reset() can restore them
        self._original_targets: List[str] = list(task_data["pii_targets"])
        self._original_content: str = task_data["content"]
        self._document_id: str = str(uuid.uuid4())  # stable for this instance
        self.reset()

    # ------------------------------------------------------------------
    # Core OpenEnv API
    # ------------------------------------------------------------------

    def reset(self) -> Observation:
        """Reset the environment to its initial state and return the first observation."""
        self.current_content: str = self._original_content
        self.remaining_targets: List[str] = list(self._original_targets)
        self.history: List[str] = []
        self.done: bool = False
        self.step_count: int = 0
        self._document_id = str(uuid.uuid4())  # new stable ID for each episode
        return self.state()

    def state(self) -> Observation:
        """Return the current observation without advancing the environment."""
        return Observation(
            document_id=self._document_id,
            content=self.current_content,
            remaining_pii_count=len(self.remaining_targets),
            step_count=self.step_count,
            done=self.done,
            logs=list(self.history),
        )

    def step(self, action: Action) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        """
        Advance the environment by one step.

        Returns:
            observation: updated Observation
            reward:      Reward object with value and reason
            done:        whether the episode has ended
            info:        auxiliary diagnostic dict
        """
        if self.done:
            return (
                self.state(),
                Reward(value=0.0, reason="Episode already finished. Call reset()."),
                True,
                {"warning": "step() called after episode ended"},
            )

        self.step_count += 1
        info: Dict[str, Any] = {}

        # ---- Max-step safety cap ----------------------------------------
        if self.step_count >= self.MAX_STEPS:
            self.done = True
            reward = Reward(
                value=0.0,
                reason=f"Episode terminated: reached max steps ({self.MAX_STEPS}).",
            )
            self.history.append(f"[TIMEOUT] Max steps reached.")
            return self.state(), reward, self.done, info

        # ---- REDACT action ----------------------------------------------
        if action.action_type == "REDACT":
            if not action.target_text:
                reward = Reward(value=-0.05, reason="REDACT action missing target_text.")
                self.history.append("Error: REDACT action had no target_text.")
                return self.state(), reward, self.done, info

            if action.target_text in self.remaining_targets:
                # Correct redaction — partial credit proportional to total PII count
                partial = round(0.7 / len(self._original_targets), 4)
                self.current_content = self.current_content.replace(
                    action.target_text, "[REDACTED]"
                )
                self.remaining_targets.remove(action.target_text)
                reward = Reward(
                    value=partial,
                    reason=f"Correctly redacted {action.label or action.target_text} (+{partial})",
                )
                self.history.append(
                    f"[OK] Redacted '{action.label or action.target_text}' "
                    f"({len(self.remaining_targets)} targets left)"
                )
            else:
                # False positive — penalise hallucination
                reward = Reward(
                    value=-0.05,
                    reason=f"'{action.target_text}' is not a PII target. Hallucination penalty.",
                )
                self.history.append(
                    f"[PENALTY] '{action.target_text}' is not sensitive data."
                )
                info["false_positive"] = action.target_text

        # ---- SUBMIT action ----------------------------------------------
        elif action.action_type == "SUBMIT":
            self.done = True
            if not self.remaining_targets:
                reward = Reward(
                    value=0.3,
                    reason="All PII successfully redacted before submit. Full completion bonus (+0.3).",
                )
                self.history.append("[SUBMIT] Clean submission — all PII removed.")
            else:
                missed = self.remaining_targets[:]
                reward = Reward(
                    value=0.0,
                    reason=f"Submitted with {len(missed)} PII item(s) still present. No completion bonus.",
                )
                self.history.append(
                    f"[SUBMIT] Incomplete — missed: {missed}"
                )
                info["missed_pii"] = missed

        else:
            reward = Reward(value=0.0, reason=f"Unknown action_type: '{action.action_type}'")
            self.history.append(f"[ERROR] Unknown action: {action.action_type}")

        return self.state(), reward, self.done, info


# ---------------------------------------------------------------------------
# FastAPI wrapper — required for Dockerfile / Hugging Face Spaces deploy
# ---------------------------------------------------------------------------

app = FastAPI(
    title="DataRedact-v1",
    description="OpenEnv environment for PII redaction. POST actions, GET state.",
    version="1.0.0",
)

# In-memory session store (one env per session_id)
_sessions: Dict[str, DataRedactEnv] = {}


def _load_tasks() -> List[Dict]:
    tasks = []
    for fname in ["tasks_easy.json", "tasks_medium.json", "tasks_hard.json"]:
        path = os.path.join(os.path.dirname(__file__), fname)
        if os.path.exists(path):
            with open(path) as f:
                tasks.extend(json.load(f))
    return tasks


_ALL_TASKS: List[Dict] = _load_tasks()
_TASK_MAP: Dict[str, Dict] = {t["task_id"]: t for t in _ALL_TASKS}


@app.get("/tasks", summary="List all available tasks")
def list_tasks():
    return [
        {"task_id": t["task_id"], "name": t["name"], "difficulty": t["difficulty"]}
        for t in _ALL_TASKS
    ]


@app.post("/reset/{task_id}", summary="Start a new episode for a task")
def reset_episode(task_id: str):
    if task_id not in _TASK_MAP:
        return JSONResponse(status_code=404, content={"error": f"Task '{task_id}' not found."})
    import copy
    env = DataRedactEnv(copy.deepcopy(_TASK_MAP[task_id]))
    obs = env.reset()
    session_id = obs.document_id
    _sessions[session_id] = env
    return {"session_id": session_id, "observation": obs.model_dump()}


@app.post("/step/{session_id}", summary="Submit an action and advance the environment")
def step_action(session_id: str, action: Action):
    if session_id not in _sessions:
        return JSONResponse(status_code=404, content={"error": "Session not found. Call /reset first."})
    env = _sessions[session_id]
    obs, reward, done, info = env.step(action)
    if done:
        del _sessions[session_id]  # clean up finished sessions
    return {
        "observation": obs.model_dump(),
        "reward": reward.model_dump(),
        "done": done,
        "info": info,
    }


@app.get("/state/{session_id}", summary="Get current state without advancing")
def get_state(session_id: str):
    if session_id not in _sessions:
        return JSONResponse(status_code=404, content={"error": "Session not found."})
    return {"observation": _sessions[session_id].state().model_dump()}


@app.get("/health")
def health():
    return {"status": "ok", "environment": "DataRedact-v1"}
