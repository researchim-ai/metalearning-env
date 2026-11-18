"""Public task mechanics for fast experiment-design / in-context meta-RL tasks.

Candidate models and probe menus depend on the public specification only. Hidden
parameters and private query inputs are sampled by AgentEpisode, never here.
"""
import itertools
import math
from functools import lru_cache

REVISION = "agent-meta-tasks-v1"
DESCRIPTIONS = {
    "tool_calibration":"Calibrate an unfamiliar scalar tool y=a*x+b; deploy its coefficients.",
    "symbolic_translation":"Learn an unknown alphabet permutation; translate unseen words compositionally.",
    "boolean_rule":"Identify a hidden XOR of selected binary features with an optional bias.",
    "causal_intervention":"Observational x=z is confounded. Intervene to learn treatment effect a+c*z in y=a*x+b*z+c*x*z.",
    "system_identification":"Identify scalar dynamics next_state=a*state+b*control+c from chosen transitions.",
    "preference_learning":"Learn a linear preference utility from pairwise comparisons; predict new preferences.",
    "contextual_bandit":"Explore context/action rewards and deploy a best-arm table for new contexts.",
    "change_point_bandit":"Rewards change after a fixed probe count. Deployment is ALWAYS evaluated after the change.",
    "memory_retrieval":"Acquire a private key/value mapping and retain it for later lookup requests.",
    "program_induction":"Infer a short string-transformation program from selected input/output experiments.",
    "hidden_navigation":"Identify unknown action displacements on a ring; a fixed planner is evaluated by real closed-loop goal-reaching efficiency.",
    "budget_allocation":"Learn item utilities from experiments; a fixed knapsack planner deploys allocations under unseen capacity constraints."}
FAMILIES = tuple(DESCRIPTIONS)
OPS = ("reverse","rotate_left","append_a","replace_a_b")


def specification(family,difficulty=0,ood=False):
    if family not in FAMILIES or type(difficulty) is not int or difficulty not in (0,1,2):
        raise ValueError("Unknown agent family or difficulty")
    level = difficulty+int(ood)
    values = {"family":family,"dimension":min(5,3+level),"arms":3+int(level>1),
        "contexts":min(5,3+level),"alphabet":list("abcdef"[:min(6,3+level)]),
        "coefficients":list(range(-3 if ood else -2,4 if ood else 3)),
        "keys":[f"key_{i}" for i in range(min(8,4+level))],
        "program_length":min(4,2+int(level>0)+int(ood)),"change_after":2,
        "query_word_length":3+level,"nodes":min(9,5+level),"moves":[-2,1,3] if ood else [-1,1,2],
        "item_costs":list(range(1,min(5,3+level)+1)),"capacity":6+level}
    keys = {
        "tool_calibration":("coefficients",),"system_identification":("coefficients",),
        "causal_intervention":("coefficients",),"boolean_rule":("dimension",),
        "symbolic_translation":("alphabet","query_word_length"),"preference_learning":("dimension",),
        "contextual_bandit":("contexts","arms"),"change_point_bandit":("arms","change_after"),
        "memory_retrieval":("keys",),"program_induction":("program_length","query_word_length"),
        "hidden_navigation":("nodes","moves"),"budget_allocation":("item_costs","capacity")}[family]
    return {"family":family,**{k:values[k] for k in keys}}


def default_model(s):
    f = s["family"]
    if f == "tool_calibration": return {"a":0.,"b":0.}
    if f == "system_identification": return {"a":0.,"b":0.,"c":0.}
    if f == "causal_intervention": return {"a":0.,"b":0.,"c":0.}
    if f == "symbolic_translation": return {"mapping":list(s["alphabet"])}
    if f == "boolean_rule": return {"mask":[0]*s["dimension"],"bias":0}
    if f == "preference_learning": return {"weights":[0.]*s["dimension"]}
    if f == "contextual_bandit": return {"arms":[0]*s["contexts"]}
    if f == "change_point_bandit": return {"before":1,"after":0}
    if f == "memory_retrieval": return {"values":["?"]*len(s["keys"])}
    if f == "hidden_navigation": return {"moves":list(s["moves"])}
    if f == "budget_allocation": return {"values":[0.]*len(s["item_costs"])}
    return {"ops":[]}


def candidates(s):
    """Finite public hypothesis class. Retrieval uses an observed-facts baseline."""
    f,values = s["family"],s.get("coefficients",())
    if f in ("tool_calibration","system_identification","causal_intervention"):
        names = ("a","b") if f == "tool_calibration" else ("a","b","c")
        return [dict(zip(names,row)) for row in itertools.product(values,repeat=len(names))]
    if f == "symbolic_translation":
        return [{"mapping":list(p)} for p in itertools.permutations(s["alphabet"])]
    if f == "boolean_rule":
        return [{"mask":list(row[:-1]),"bias":row[-1]} for row in itertools.product((0,1),repeat=s["dimension"]+1)]
    if f == "preference_learning":
        return [{"weights":list(row)} for row in itertools.product((-2,-1,1,2),repeat=s["dimension"])]
    if f == "contextual_bandit":
        return [{"arms":list(row)} for row in itertools.product(range(s["arms"]),repeat=s["contexts"])]
    if f == "change_point_bandit":
        return [{"before":a,"after":b} for a in range(s["arms"]) for b in range(s["arms"]) if a != b]
    if f == "program_induction":
        return [{"ops":list(row)} for row in itertools.product(OPS,repeat=s["program_length"])]
    if f == "hidden_navigation":
        return [{"moves":list(row)} for row in itertools.permutations(s["moves"])]
    if f == "budget_allocation":
        return [{"values":list(row)} for row in itertools.product((1,2,3),repeat=len(s["item_costs"]))]
    return []


def predict(s,model,x,probe_index=0,deployment=False):
    f = s["family"]
    if f == "tool_calibration": return model["a"]*x+model["b"]
    if f == "system_identification": return model["a"]*x[0]+model["b"]*x[1]+model["c"]
    if f == "causal_intervention":
        return model["a"]+model["c"]*x if deployment else model["a"]*x[0]+model["b"]*x[1]+model["c"]*x[0]*x[1]
    if f == "symbolic_translation":
        mapping = dict(zip(s["alphabet"],model["mapping"]))
        return "".join(mapping[c] for c in x)
    if f == "boolean_rule": return (sum(a*b for a,b in zip(x,model["mask"]))+model["bias"])%2
    if f == "preference_learning":
        utility = sum(w*(a-b) for w,a,b in zip(model["weights"],x[0],x[1]))
        return int(utility>0)-int(utility<0)
    if f == "contextual_bandit":
        return model["arms"][x] if deployment else int(model["arms"][x[0]] == x[1])
    if f == "change_point_bandit":
        arm = model["after"] if deployment or probe_index>=s["change_after"] else model["before"]
        return arm if deployment else int(arm == x)
    if f == "memory_retrieval": return model["values"][s["keys"].index(x)]
    if f == "hidden_navigation": return (x[0]+model["moves"][x[1]])%s["nodes"]
    if f == "budget_allocation": return model["values"][x]
    value = x
    for op in model["ops"]:
        if op == "reverse": value = value[::-1]
        elif op == "rotate_left": value = value[1:]+value[:1]
        elif op == "append_a": value += "a"
        elif op == "replace_a_b": value = value.replace("a","b")
    return value


def validate_model(s,model):
    expected = default_model(s)
    if not isinstance(model,dict) or set(model) != set(expected):
        raise ValueError("Hypothesis fields do not match model_contract")
    f = s["family"]
    if f in ("tool_calibration","causal_intervention","system_identification"):
        if any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>10 for v in model.values()):
            raise ValueError("Coefficients must be finite numbers in [-10,10]")
    elif f in ("preference_learning","budget_allocation"):
        row = model["weights"] if f == "preference_learning" else model["values"]
        length = s["dimension"] if f == "preference_learning" else len(s["item_costs"])
        if not isinstance(row,list) or len(row) != length or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>10 for v in row):
            raise ValueError("Invalid preference weights")
    elif f == "hidden_navigation":
        row = model["moves"]
        if not isinstance(row,list) or any(type(v) is not int for v in row) or sorted(row) != sorted(s["moves"]):
            raise ValueError("Navigation moves must permute the public move set")
    elif f == "boolean_rule":
        row = model["mask"]
        if not isinstance(row,list) or len(row) != s["dimension"] or any(type(v) is not int or v not in (0,1) for v in row) or type(model["bias"]) is not int or model["bias"] not in (0,1):
            raise ValueError("Invalid Boolean mask/bias")
    elif f == "symbolic_translation":
        row = model["mapping"]
        if not isinstance(row,list) or any(not isinstance(v,str) for v in row) or sorted(row) != sorted(s["alphabet"]):
            raise ValueError("mapping must be a permutation of the public alphabet")
    elif f == "memory_retrieval":
        row = model["values"]
        if not isinstance(row,list) or len(row) != len(s["keys"]) or any(not isinstance(v,str) or len(v)>16 for v in row):
            raise ValueError("Invalid lookup values")
    elif f == "program_induction":
        row = model["ops"]
        if not isinstance(row,list) or len(row)>s["program_length"] or any(not isinstance(v,str) or v not in OPS for v in row):
            raise ValueError("Invalid transformation program")
    else:
        row = model["arms"] if f == "contextual_bandit" else [model["before"],model["after"]]
        if not isinstance(row,list) or len(row) != (s["contexts"] if f == "contextual_bandit" else 2) or any(type(v) is not int or not 0<=v<s["arms"] for v in row):
            raise ValueError("Invalid arm policy")


def probe_menu(s,generator,limit=24):
    import torch
    f,d = s["family"],s.get("dimension",0)
    if f == "tool_calibration": return list(range(-3,4))
    if f in ("causal_intervention","system_identification"):
        return [list(row) for row in itertools.product((-1,0,1),repeat=2)]
    if f == "symbolic_translation":
        a = s["alphabet"]
        return a+[a[i]+a[(i+1)%len(a)] for i in range(len(a))]
    if f == "boolean_rule":
        basis = [[0]*d]+[[int(j==i) for j in range(d)] for i in range(d)]
        rest = [list(row) for row in itertools.product((0,1),repeat=d) if list(row) not in basis]
        order = torch.randperm(len(rest),generator=generator).tolist()
        return (basis+[rest[i] for i in order])[:limit]
    if f == "contextual_bandit": return [list(row) for row in itertools.product(range(s["contexts"]),range(s["arms"]))]
    if f == "change_point_bandit": return list(range(s["arms"]))
    if f == "memory_retrieval": return list(s["keys"])
    if f == "hidden_navigation": return [list(row) for row in itertools.product(range(s["nodes"]),range(len(s["moves"])))]
    if f == "budget_allocation": return list(range(len(s["item_costs"])))
    if f == "preference_learning":
        rows = [[[int(j==i) for j in range(d)],[0]*d] for i in range(d)]
        rows += [torch.randint(-2,3,(2,d),generator=generator).tolist() for _ in range(limit-d)]
        return rows
    return ["".join(row) for row in itertools.product("abc",repeat=2)]+["abc","caba","aa","bb"]


def private_inputs(s,generator,count):
    import torch
    f = s["family"]
    if f == "tool_calibration": return (torch.rand(count,generator=generator)*8-4).tolist()
    if f == "causal_intervention": return (torch.rand(count,generator=generator)*4-2).tolist()
    if f == "system_identification": return (torch.rand(count,2,generator=generator)*4-2).tolist()
    if f == "boolean_rule": return torch.randint(2,(count,s["dimension"]),generator=generator).tolist()
    if f == "preference_learning": return torch.randint(-3,4,(count,2,s["dimension"]),generator=generator).tolist()
    if f == "contextual_bandit": return torch.randint(s["contexts"],(count,),generator=generator).tolist()
    if f == "change_point_bandit": return [0]*count  # fixed deployment regime, independent of how long an agent explores
    if f == "memory_retrieval": return [s["keys"][i] for i in torch.randint(len(s["keys"]),(count,),generator=generator).tolist()]
    if f == "hidden_navigation":
        starts = torch.randint(s["nodes"],(count,),generator=generator).tolist()
        offsets = torch.randint(1,s["nodes"],(count,),generator=generator).tolist()
        return [[a,(a+b)%s["nodes"]] for a,b in zip(starts,offsets)]
    if f == "budget_allocation": return torch.randint(2,s["capacity"]+1,(count,),generator=generator).tolist()
    alphabet = s["alphabet"] if f == "symbolic_translation" else list("abc")
    indices = torch.randint(len(alphabet),(count,s["query_word_length"]),generator=generator).tolist()
    return ["".join(alphabet[i] for i in row) for row in indices]


def metrics(s,model,latent,inputs):
    if s["family"] == "hidden_navigation":
        scores,successes = [],[]
        for start,goal in inputs:
            optimal = len(shortest_path(start,goal,tuple(latent["moves"]),s["nodes"]))
            state,used = start,0
            for _ in range(s["nodes"]):
                path = shortest_path(state,goal,tuple(model["moves"]),s["nodes"])
                if not path: break
                state = (state+latent["moves"][path[0]])%s["nodes"]
                used += 1
                if state == goal: break
            successes.append(float(state == goal))
            scores.append(optimal/max(1,used) if state == goal else 0.)
        score = sum(scores)/len(scores)
        return {"score":score,"loss":1-score,"exact_match":sum(successes)/len(successes)}
    if s["family"] == "budget_allocation":
        scores = []
        for capacity in inputs:
            selected = allocation(tuple(model["values"]),tuple(s["item_costs"]),capacity)
            optimal = allocation(tuple(latent["values"]),tuple(s["item_costs"]),capacity)
            actual = sum(n*v for n,v in zip(selected,latent["values"]))
            best = sum(n*v for n,v in zip(optimal,latent["values"]))
            scores.append(actual/best)
        score = sum(scores)/len(scores)
        return {"score":score,"loss":1-score,"exact_match":sum(v>=1-1e-9 for v in scores)/len(scores)}
    numeric = s["family"] in ("tool_calibration","causal_intervention","system_identification")
    losses,exact = [],[]
    for x in inputs:
        a,b = predict(s,model,x,deployment=True),predict(s,latent,x,deployment=True)
        exact.append(float(a == b) if not numeric else float(abs(a-b)<1e-6))
        if numeric:
            losses.append((a-b)**2)
        elif isinstance(a,str):
            losses.append(1-sum(x==y for x,y in zip(a,b))/max(1,len(a),len(b)))
        else:
            losses.append(float(a != b))
    loss = sum(losses)/len(losses)
    return {"score":1/(1+loss) if numeric else 1-loss,"loss":loss,"exact_match":sum(exact)/len(exact)}


@lru_cache(maxsize=8192)
def shortest_path(start,goal,moves,nodes):
    queue,seen = [(start,())],{start}
    for state,path in queue:
        if state == goal: return path
        for index,move in enumerate(moves):
            after = (state+move)%nodes
            if after not in seen:
                seen.add(after)
                queue.append((after,(*path,index)))
    return ()


@lru_cache(maxsize=8192)
def allocation(values,costs,capacity):
    best,value = (0,)*len(costs),0.
    for counts in itertools.product(*(range(capacity//cost+1) for cost in costs)):
        if sum(n*c for n,c in zip(counts,costs)) <= capacity:
            reward = sum(n*v for n,v in zip(counts,values))
            if reward>value:
                best,value = counts,reward
    return best
