"""
baseline.py — Reproducible baseline agent for DataRedact-v1
============================================================
Uses GPT-4o to identify and redact PII from documents.
Runs all 9 tasks (easy × 3, medium × 3, hard × 3) and prints a score table.

Usage:
    export OPENAI_API_KEY=sk-...
    python baseline.py

Requirements:
    pip install openai pydantic
"""

import os
import json
import copy
import re
from typing import List, Dict, Any

import openai
from app import DataRedactEnv, Action, Observation


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL = "gpt-4o"
MAX_STEPS = 15  # hard cap per episode

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a privacy compliance agent. Your job is to identify and redact
Personally Identifiable Information (PII) from documents.

PII categories include: NAME, EMAIL, PHONE, DATE_OF_BIRTH, ADDRESS, SSN, ACCOUNT_NUMBER,
IP_ADDRESS, AUTH_TOKEN, USERNAME, ALIAS, SECURITY_KEY, GOVERNMENT_ID_FRAGMENT, 
INTERNATIONAL_PHONE, NAME_FRAGMENT, and similar sensitive identifiers.

You will receive the current document text. Respond with ONLY a JSON object in this exact format:
{
  "action_type": "REDACT",
  "target_text": "<exact string to redact>",
  "label": "<PII category>"
}

If you believe all PII has been redacted, respond with:
{
  "action_type": "SUBMIT",
  "target_text": null,
  "label": null
}

Rules:
- target_text must be the EXACT substring from the document (copy-paste, no paraphrasing).
- Do not redact non-PII text. Only redact one item per response.
- If unsure, prefer to SUBMIT rather than guess and risk false positives.
- Do NOT include markdown, code fences, or any text outside the JSON object.
"""


def build_user_prompt(obs: Observation) -> str:
    return (
        f"Document (step {obs.step_count}, {obs.remaining_pii_count} PII item(s) remaining):\n\n"
        f"{obs.content}\n\n"
        f"Action history:\n" + ("\n".join(obs.logs) if obs.logs else "(none)")
    )


def parse_action(raw_text: str) -> Action:
    """Parse the model's JSON response into an Action. Handles minor formatting issues."""
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?", "", raw_text).strip().rstrip("`").strip()
    data = json.loads(cleaned)
    return Action(
        action_type=data.get("action_type", "SUBMIT"),
        target_text=data.get("target_text"),
        label=data.get("label"),
    )


# ---------------------------------------------------------------------------
# Single-task runner
# ---------------------------------------------------------------------------

def run_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Run one episode and return a result dict."""
    env = DataRedactEnv(copy.deepcopy(task))
    obs = env.reset()
    total_reward = 0.0
    steps_taken = 0
    actions_log: List[str] = []

    for _ in range(MAX_STEPS):
        # Build prompt and call the model
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(obs)},
        ]
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0.0,  # deterministic for reproducibility
                max_tokens=150,
            )
            raw = response.choices[0].message.content.strip()
            action = parse_action(raw)
        except (json.JSONDecodeError, KeyError, Exception) as e:
            # If parsing fails, submit to avoid infinite loop
            print(f"    [WARN] Parse error on step {steps_taken}: {e}. Submitting.")
            action = Action(action_type="SUBMIT", target_text=None, label=None)

        obs, reward, done, info = env.step(action)
        total_reward += reward.value
        steps_taken += 1
        actions_log.append(f"Step {steps_taken}: {action.action_type} '{action.target_text}' → reward {reward.value:.4f} | {reward.reason}")

        if done:
            break

    # Clamp to [0.0, 1.0] just in case of floating point drift
    final_score = round(max(0.0, min(1.0, total_reward)), 4)

    return {
        "task_id": task["task_id"],
        "name": task["name"],
        "difficulty": task["difficulty"],
        "score": final_score,
        "steps": steps_taken,
        "actions": actions_log,
        "final_content": obs.content,
    }


# ---------------------------------------------------------------------------
# Load tasks
# ---------------------------------------------------------------------------

def load_all_tasks() -> List[Dict]:
    tasks = []
    for fname in ["tasks_easy.json", "tasks_medium.json", "tasks_hard.json"]:
        if os.path.exists(fname):
            with open(fname) as f:
                tasks.extend(json.load(f))
        else:
            print(f"[WARN] {fname} not found, skipping.")
    return tasks


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  DataRedact-v1 — Baseline Evaluation (GPT-4o)")
    print("=" * 60)

    all_tasks = load_all_tasks()
    if not all_tasks:
        print("No tasks found. Make sure tasks_*.json files are present.")
        return

    results = []
    for task in all_tasks:
        print(f"\n▶  Running: [{task['difficulty'].upper()}] {task['name']} ({task['task_id']})")
        result = run_task(task)
        results.append(result)
        print(f"   Score: {result['score']:.4f}  |  Steps: {result['steps']}")
        for line in result["actions"]:
            print(f"     {line}")

    # ---- Summary table ------------------------------------------------
    print("\n" + "=" * 60)
    print(f"  {'Task ID':<15} {'Difficulty':<10} {'Score':>6}  {'Steps':>6}  Name")
    print("-" * 60)

    by_difficulty: Dict[str, List[float]] = {"easy": [], "medium": [], "hard": []}
    for r in results:
        print(f"  {r['task_id']:<15} {r['difficulty']:<10} {r['score']:>6.4f}  {r['steps']:>6}  {r['name']}")
        by_difficulty[r["difficulty"]].append(r["score"])

    print("-" * 60)
    for diff, scores in by_difficulty.items():
        if scores:
            avg = sum(scores) / len(scores)
            print(f"  {'Avg ' + diff:<25} {avg:>6.4f}")

    overall = [r["score"] for r in results]
    print(f"  {'OVERALL AVERAGE':<25} {sum(overall)/len(overall):>6.4f}")
    print("=" * 60)

    # Save results to JSON for reproducibility
    with open("baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n  Full results saved to baseline_results.json")


if __name__ == "__main__":
    main()
