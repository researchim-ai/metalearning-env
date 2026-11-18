"""A real LLM can replace the hand-written JSON reply below."""
import json

from weight_space_env import EnvConfig
from weight_space_env.session import EditingSession

session = EditingSession(EnvConfig(tasks=("reach",), seed=7))
print(json.dumps(session.snapshot(), indent=2))
for _ in range(session.env.config.edit_budget):
    weights = session.snapshot()["policy"]["weights"]
    desired = {0: -1.5, 5: -1.5, 2: -1.2, 7: -1.2}
    reply = {"updates": [{"index": i, "delta": max(-0.25, min(0.25, target-weights[i]))}
                          for i, target in desired.items()]}
    state = session.edit(reply)
    print(json.dumps({k: state[k] for k in ("score", "reward", "remaining_edits")}))
