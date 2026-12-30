"""Text adaptation tasks. Documents are public; feedback/query answers are private."""
from dataclasses import dataclass,field
import hashlib
import json
import math
from pathlib import Path

import torch

from .tasks import rng

TEXT_TASK_REVISION = "text-tasks-v2-noisy-support-retention"


@dataclass
class TextTask:
    task_id: str
    family: str
    description: str
    source: str
    support: list
    pool: list
    feedback: list
    query: list
    public_facts: list
    retention: list = field(default_factory=list)


def text_pair(row):
    if (not isinstance(row, dict) or set(row) != {"input", "output"}
            or any(not isinstance(row[k], str) or not row[k].strip() for k in row)):
        raise ValueError("Text examples require exactly nonempty input and output strings")
    return dict(row)


def _external(config, seed, family):
    path = Path(config.backend_options["tasks_path"])
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    required = {"task_id", "split", "family", "description", "source", "support", "pool", "feedback", "query"}
    identities, candidates = set(), []
    for row in rows:
        if not isinstance(row, dict) or not required <= set(row):
            raise ValueError("JSONL task is missing required fields")
        if row["split"] not in ("train", "validation", "test_id", "test_ood"):
            raise ValueError("Invalid task split")
        if any(not isinstance(row[k], str) or not row[k] for k in ("task_id", "family", "description")) or not isinstance(row["source"], str):
            raise ValueError("Invalid task metadata")
        # A task ID may occur in only one split, preventing accidental cross-split reuse.
        if row["task_id"] in identities:
            raise ValueError("Task IDs must be globally unique across splits")
        identities.add(row["task_id"])
        row.setdefault("retention",[])
        for role in ("support", "pool", "feedback", "query", "retention"):
            if not isinstance(row[role], list):
                raise ValueError("Task partitions must be lists")
            row[role] = [text_pair(p) for p in row[role]]
        if not row["support"] or not row["feedback"] or not row["query"]:
            raise ValueError("Support, feedback and query must be nonempty")
        seen = set()
        for role in ("support", "pool", "feedback", "query", "retention"):
            prompts = [p["input"] for p in row[role]]
            if len(set(prompts)) != len(prompts) or seen.intersection(prompts):
                raise ValueError("Task partitions must have disjoint unique input strings")
            seen.update(prompts)
        if row["split"] == config.split and (family is None or row["family"] == family):
            candidates.append(row)
    if not candidates:
        raise ValueError("No external tasks for requested split/family")
    candidates.sort(key=lambda x: x["task_id"])
    index = torch.randint(len(candidates), (), generator=rng(seed, config.split, "text-task")).item()
    row = candidates[index]
    # Explicit file partitions are authoritative: never silently slice away query examples.
    return TextTask(row["task_id"], row["family"], row["description"], row["source"],
                    row["support"], row["pool"], row["feedback"], row["query"], [],row["retention"])


def sample_text_task(config, seed, family=None):
    task = _sample_clean_task(config,seed,family)
    noise = config.backend_options.get("support_noise",0.)
    if type(noise) not in (int,float) or not math.isfinite(noise) or not 0 <= noise <= 1:
        raise ValueError("support_noise must be in [0,1]")
    if noise:
        count = int(len(task.support)*noise+.5)
        positions = torch.randperm(len(task.support),generator=rng(seed,config.split,"support-noise"))[:count].tolist()
        task.support = [dict(row) for row in task.support]
        for index in positions:
            row = task.support[index]
            value = row["output"]
            if task.family == "knowledge" and value.isdigit():
                wrong = str(100+(int(value)-100+137)%900)
            elif task.family == "classification" and task.source.startswith("Classify by category") and value.startswith("L") and value[1:].isdigit():
                mapping = json.loads(task.source[task.source.index("{"):])
                labels = sorted(set(mapping.values()))
                wrong = labels[(labels.index(value)+1)%len(labels)]
            elif task.family == "extraction" and task.description.startswith("Learn this extraction schema."):
                fields = json.loads(value)
                key = sorted(fields)[0]
                fields[key] += "x"
                wrong = json.dumps(fields,sort_keys=True,separators=(",",":"))
            else:
                wrong = ("z" if value[0] != "z" else "a")+value[1:]
            row["output"] = wrong
    size = config.backend_options.get("retention_size",0)
    anchors = [
        {"input":"What is 2 plus 2? Answer with a number.","output":"4"},
        {"input":"What is 3 times 3? Answer with a number.","output":"9"},
        {"input":"Name the opposite of hot. Answer with one word.","output":"cold"},
        {"input":"Complete with one word: a week has seven ...","output":"days"}]
    if type(size) is not int or not 0 <= size <= len(anchors):
        raise ValueError("retention_size must be an integer in [0,4]; use JSONL retention for custom probes")
    if not task.retention and size:
        task.retention = anchors[:size]
    training_inputs = {p["input"] for role in (task.support,task.pool,task.feedback,task.query) for p in role}
    if any(row["input"] in training_inputs for row in task.retention):
        raise ValueError("Retention probes must be disjoint from task examples")
    return task


def _sample_clean_task(config, seed, family=None):
    if config.backend_options.get("tasks_path"):
        return _external(config, seed, family)
    generator = rng(seed, config.split, "text-task")
    family = family or config.families[torch.randint(len(config.families), (), generator=generator).item()]
    if family not in ("knowledge", "knowledge_chain", "rewrite", "classification", "extraction"):
        raise ValueError("Unknown built-in text task family")
    sizes = [config.support_size, config.pool_size, config.feedback_size, config.query_size]
    namespace = hashlib.sha256(f"{config.split}:{seed}".encode()).hexdigest()[:6]
    difficulty = config.backend_options.get("difficulty",0)
    if type(difficulty) is not int or difficulty not in (0,1,2):
        raise ValueError("Text task difficulty must be 0, 1 or 2")
    if family in ("classification","extraction"):
        return _structured_task(config,seed,family,generator,sizes,namespace,difficulty)
    if family == "knowledge_chain":
        return _chain_task(config,seed,generator,sizes,namespace,difficulty)
    if family == "knowledge":
        count = config.backend_options.get("fact_count", (4,8,12)[difficulty])
        if type(count) is not int or not 2 <= count <= 128:
            raise ValueError("fact_count must be in [2,128]")
        values = torch.randperm(900, generator=generator)[:count].tolist()
        facts = [{"entity": f"item_{namespace}_{i}", "attribute": "code", "value": str(100+v)}
                 for i, v in enumerate(values)]
        source = "\n".join(f"{f['entity']} has code {f['value']}." for f in facts)
        description = "Learn the document's entity codes. Answer each question with the code only."
        templates = ["What is the code of {entity}?", "Return the code assigned to {entity}.",
                     "Look up {entity}: which code?", "Code lookup for {entity}:"]
        partitions = []
        for role, size in enumerate(sizes):
            offset = torch.randint(count, (), generator=generator).item()
            rows = []
            for i in range(size):
                f = facts[(offset+i) % count]
                # Unique request IDs separate examples even for repeated facts. In OOD,
                # queries additionally reverse the sentence structure.
                template = "Which code belongs to the entity named {entity}?" if config.split == "test_ood" and role >= 2 else templates[role]
                rows.append({"input": f"Request {role}-{i}. "+template.format(**f), "output": f["value"]})
            partitions.append(rows)
    else:
        alphabet = list("abcdefghjkmnpqrstuvwxyz")
        if sum(sizes) > len(alphabet)**3:
            raise ValueError("Too many unique built-in rewrite examples; use external tasks for a larger dataset")
        shift = int(torch.randint(1, len(alphabet), (), generator=generator))
        mapping = {c: alphabet[(i+shift) % len(alphabet)] for i, c in enumerate(alphabet)}
        reverse = bool(torch.randint(2, (), generator=generator))
        source = "Substitute each letter using: "+", ".join(f"{a}={b}" for a,b in mapping.items())
        source += ". Then reverse the substituted string." if reverse else ". Preserve order."
        description = "Learn this text transformation. Return only the transformed string."
        partitions, used = [], set()
        for role, size in enumerate(sizes):
            rows = []
            while len(rows) < size:
                length = 3+difficulty+(3 if config.split == "test_ood" and role >= 2 else 0)
                word = "".join(alphabet[j] for j in torch.randint(len(alphabet), (length,), generator=generator).tolist())
                if word in used:
                    continue
                used.add(word)
                output = "".join(mapping[c] for c in word)
                rows.append({"input": f"Transform: {word}", "output": output[::-1] if reverse else output})
            partitions.append(rows)
        facts = []
    return TextTask(f"{config.split}:{family}:{seed}", family, description, source, *partitions, facts)


def _structured_task(config,seed,family,generator,sizes,namespace,difficulty):
    """New label maps and extraction schemas; hold out record templates in OOD."""
    partitions = []
    if family == "classification":
        categories = ["amber","birch","cobalt","dune"][:2+difficulty]
        permutation = torch.randperm(len(categories),generator=generator).tolist()
        mapping = {c:f"L{permutation[i]}" for i,c in enumerate(categories)}
        source = "Classify by category, ignoring the other fields. Mapping: "+json.dumps(mapping,sort_keys=True)
        description = "Learn the new category-to-label mapping. Output only the label."
    else:
        names = ["name","code","zone"][:2+(difficulty>0)]
        aliases = torch.randperm(7,generator=generator)[:len(names)].tolist()
        mapping = {name:f"field_{alias}" for name,alias in zip(names,aliases)}
        source = ("Extract the requested fields and rename them with this mapping: "+json.dumps(mapping,sort_keys=True)
            +". Ignore all other fields. Output compact JSON with keys sorted alphabetically; no spaces.")
        description = "Learn this extraction schema. Output only canonical JSON."
    serial = 0
    for role,size in enumerate(sizes):
        rows = []
        for index in range(size):
            serial += 1
            tag = f"{namespace}_{serial}"
            if family == "classification":
                category = categories[index % len(categories)]
                noise = int(torch.randint(100,999,(),generator=generator))
                if config.split == "test_ood" and role >= 2:
                    prompt = f"Record {tag}: ignore number {noise}; the category is {category}. Assign a label."
                else:
                    prompt = f"id={tag}; category={category}; noise={noise}. Label:"
                answer = mapping[category]
            else:
                values = {"name":f"n{serial}","code":str(int(torch.randint(100,999,(),generator=generator))),
                          "zone":["east","west","north"][serial % 3],"unused":tag}
                fields = list(values)
                order = torch.randperm(len(fields),generator=generator).tolist()
                text = "; ".join(f"{fields[i]}={values[fields[i]]}" for i in order)
                prompt = (f"Please extract from [{text}]." if config.split == "test_ood" and role >= 2
                          else f"Record: {text}. Extract:")
                answer = json.dumps({alias:values[name] for name,alias in mapping.items()},sort_keys=True,separators=(",",":"))
            rows.append({"input":prompt,"output":answer})
        partitions.append(rows)
    return TextTask(f"{config.split}:{family}:{seed}",family,description,source,*partitions,[])


def _chain_task(config, seed, generator, sizes, namespace, difficulty):
    count = config.backend_options.get("fact_count",(4,8,12)[difficulty])
    if type(count) is not int or not 2 <= count <= 128 or config.query_size < 2:
        raise ValueError("knowledge_chain requires 2..128 chains and query_size >= 2")
    curriculum = config.backend_options.get("curriculum",False)
    if curriculum and (count%2 or max(sizes[2:])>count):
        raise ValueError("curriculum requires even fact_count >= feedback_size and query_size")
    links = torch.randperm(count,generator=generator).tolist()
    codes = torch.randperm(900,generator=generator)[:count].tolist()
    boxes = [f"box_{namespace}_{i}" for i in range(count)]
    people = [f"user_{namespace}_{i}" for i in range(count)]
    if curriculum:
        # Split by randomly ordered owners, independent of the numeric suffix.
        people = [people[i] for i in torch.randperm(count,generator=generator).tolist()]
    facts = [{"entity":p,"attribute":"box","value":boxes[links[i]]} for i,p in enumerate(people)]
    facts += [{"entity":b,"attribute":"code","value":str(100+codes[i])} for i,b in enumerate(boxes)]
    source = "\n".join(f"{f['entity']} has {f['attribute']} {f['value']}." for f in facts)
    parts = []
    for role,size in enumerate(sizes):
        order = torch.randperm(count,generator=generator).tolist()
        if curriculum and role>=2:
            # First half of owners for practice and feedback, second for query.
            owners = [j for j in order if (j<count//2)==(role==2)]
        rows = []
        for i in range(size):
            # Only atomic facts may be revealed through support and label actions.
            linked = role >= 2 and i%2 == 1
            j = order[(i//2 if role>=2 else i)%count]
            if curriculum and linked:
                j = owners[i//2]
            who = people[j] if linked else boxes[j]
            code = codes[links[j] if linked else j]
            if linked:
                template = ("Give the code for the box assigned to {}." if role==2 else
                            "Which code opens the box belonging to {}?")
            else:
                template = ("What code opens {}?", "Find the code of {}.",
                            "Give the code for {}.", "Which code unlocks {}?")[role]
            if role==3 and config.split=="test_ood":
                template = "Owner {}. Report their box's access number." if linked else "Container {}. Report its access number."
            rows.append({"input":f"Request {role}-{i}. "+template.format(who),"output":str(100+code)})
        parts.append(rows)
    return TextTask(f"{config.split}:knowledge_chain:{seed}","knowledge_chain",
                    "Learn box assignments and access codes. For a box or its owner answer with the numeric code only.",
                    source,*parts,facts)


def chain_practice(facts):
    """Provide both atomic links for held-out owners, never the composed target."""
    codes = {f["entity"]:f["value"] for f in facts if f["attribute"]=="code"}
    owners = [f for f in facts if f["attribute"]=="box"]
    banks = {"direct":[],"two_hop":[]}
    for i,fact in enumerate(owners):
        owner,box = fact["entity"],fact["value"]
        composed = i<len(owners)//2
        bank = banks["two_hop" if composed else "direct"]
        bank.append({"input":f"Which box belongs to {owner}?","output":box})
        question = f"Box code for owner {owner}?" if composed else f"Access code for {box}?"
        bank.append({"input":question,"output":codes[box]})
    return banks


def public_augmentations(observation, *, compose=True):
    """A deliberately simple source-grounded synthesis baseline, no private access."""
    facts = observation.get("public_facts", [])
    if observation.get("task","").split("/")[-1]=="knowledge_chain" and facts:
        codes = {f["entity"]:f["value"] for f in facts if f["attribute"]=="code"}
        pairs = []
        for f in facts:
            if f["attribute"]=="box" and f["value"] in codes:
                box = f["value"]
                pairs.append({"input":f"Access code for {box}?","output":codes[box]})
                if compose:
                    pairs.append({"input":f"Box code for owner {f['entity']}?","output":codes[box]})
                else:
                    pairs.append({"input":f"Which box belongs to {f['entity']}?","output":box})
        return pairs
    if facts:
        return [{"input": f"What is the {f['attribute']} of {f['entity']}?", "output": f["value"]} for f in facts]
    return [{"input": "Please answer this task. "+p["input"], "output": p["output"]}
            for p in observation["support"]["examples"]]
