"""Reproducible mutations and an append-only archive of train-selected rules."""
import copy
import json
import random
import sqlite3
from contextlib import contextmanager, closing
from pathlib import Path

from .optimizer_rules import LORA_REVISION, validate_rule


def offspring(candidates, parents, count, seed):
    """Sample distinct legal edits of elite rules. Keep the comparison LR fixed."""
    rng = random.Random(seed)
    seen = {json.dumps(c["rule"], sort_keys=True) for c in candidates}
    result = []
    for attempt in range(500):
        parent = rng.choice(parents)
        rule = copy.deepcopy(candidates[parent]["rule"])
        index = rng.randrange(len(rule))
        operations = [{"op":"sign"}, {"op":"normalize"},
                      {"op":"clip","norm":rng.choice([.001,.01,.1,1.])},
                      {"op":"momentum","beta":rng.choice([.25,.5,.75,.9,.95])},
                      {"op":"rms","beta":rng.choice([.9,.95,.99,.999]),
                       "source":rng.choice(["input","gradient"])}]
        # Avoid exhausting finite neighbours if the same elites survive many rounds.
        if attempt>=50:
            operations[2]["norm"]=round(10**rng.uniform(-4,1),7)
            for item in operations[3:]:
                item["beta"]=round(rng.uniform(.05,.9999),6)
        edit = rng.choice(["insert","replace","move","delete"])
        if edit == "insert":
            rule.insert(rng.randrange(len(rule)+1),rng.choice(operations))
        elif edit == "replace":
            rule[index] = rng.choice(operations)
        elif edit == "move":
            item = rule.pop(index)
            rule.insert(rng.randrange(len(rule)+1),item)
        else:
            rule.pop(index)
        try:
            validate_rule(rule)
        except ValueError:
            continue
        key = json.dumps(rule,sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        result.append((parent,edit,{"rule":rule,"lr":candidates[parent]["lr"]}))
        if len(result)==count:
            return result
    raise ValueError("Mutation space exhausted for current elites")


@contextmanager
def archive(path):
    if path is None:
        yield None
        return
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS searches(
            id INTEGER PRIMARY KEY, revision TEXT NOT NULL, next_seed INTEGER NOT NULL,
            elites TEXT NOT NULL, summary TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS used_tasks(
            task_id TEXT PRIMARY KEY, search_id INTEGER NOT NULL)""")
        yield db


def recall(db, start, candidates):
    if db is None:
        return start,[]
    latest = db.execute("SELECT MAX(next_seed) FROM searches").fetchone()[0]
    origins = []
    for run,encoded in db.execute("SELECT id,elites FROM searches WHERE revision=? ORDER BY id DESC LIMIT 16",
                                  (LORA_REVISION,)):
        for rule in json.loads(encoded):
            validate_rule(rule)
            if any(rule==item["rule"] for item in candidates):
                continue
            origins.append({"candidate":len(candidates),"search":run})
            candidates.append({"lr":candidates[0]["lr"],"rule":rule})
            if len(origins)==3:
                break
        if len(origins)==3:
            break
    return max(start,latest) if latest is not None else start,origins


def remember(db, report, task_ids):
    if db is None:
        return
    # Fixed starting rules are always present. Reserve archive slots for novel ones.
    order=sorted(range(report["base_count"],len(report["candidates"])),
                 key=report["fit_gain"].__getitem__,reverse=True)
    elites = [report["candidates"][k]["rule"] for k in order[:3]]
    summary = {k:report[k] for k in ("seed_start","student","recipe","fit_gain","selected",
                                     "audit_delta_vs_adamw","generations","candidates","recalled")}
    cursor = db.execute("INSERT INTO searches(revision,next_seed,elites,summary) VALUES(?,?,?,?)",
                        (LORA_REVISION,report["next_seed"],json.dumps(elites),json.dumps(summary,allow_nan=False)))
    report["archive_id"] = cursor.lastrowid
    db.executemany("INSERT INTO used_tasks VALUES(?,?)",[(task,cursor.lastrowid) for task in task_ids])
