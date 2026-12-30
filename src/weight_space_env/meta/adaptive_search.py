"""Budgeted optimizer search with a fixed origin and delayed checkpoint selection."""
import copy
import json
import hashlib
from .optimizer_rules import DEFAULT_RULE, validate_rule, CONTRACT

REVISION = "adaptive-search-v3"
OPS = {"propose","commit"}
BASELINES = ("adaptive_search","fixed_search","fixed_high_rate","keep_adamw")
RECIPES = {"rms":DEFAULT_RULE, "sign":[{"op":"momentum","beta":.9},{"op":"sign"}]}


def initialize_scale(e):
    """Scale only the random input factor. The zero output factor preserves logits."""
    scales=e.options.get("search_init_scales")
    if scales is None:
        return None
    if ("propose" not in e.config.allowed_ops or not isinstance(scales,list) or not scales
            or any(type(x) not in (int,float) or not .0625<=x<=16 for x in scales)
            or len(set(scales))!=len(scales)):
        raise ValueError("search_init_scales requires search and distinct scales in [0.0625,16]")
    key=f"{e.config.split}/{e.family}/{e.seed}"
    index=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big")%len(scales)
    scale=scales[index]
    adapter=e.state["adapter"]
    inputs=[k for k in adapter if ".lora_A." in k]
    outputs=[k for k in adapter if ".lora_B." in k]
    if not inputs or len(inputs)!=len(outputs) or any(adapter[k].count_nonzero().item() for k in outputs):
        raise ValueError("Search requires LoRA with zero-initialized B matrices")
    for k in inputs:
        adapter[k]=adapter[k]*scale
    return scale


class AdaptiveSearch:
    def __init__(self,e):
        cfg=e.config
        if not e.rules or set(cfg.allowed_ops)!=OPS or not 3<=cfg.action_budget<=9:
            raise ValueError("Search requires optimizer_rules, propose and commit, 3..9 actions")
        if cfg.gradient_budget<cfg.action_budget or cfg.gradient_budget%cfg.action_budget:
            raise ValueError("Need equal positive steps for AdamW and each proposal")
        self.steps=cfg.gradient_budget//cfg.action_budget
        tokens=sum(len(e.engine.encode(e.dataset[i],e._context())[0]) for i in e.selected)
        if cfg.gradient_budget*len(e.selected)>cfg.example_budget or cfg.gradient_budget*tokens>e.token_budget:
            raise ValueError("Insufficient search example or token budget")
        self.pair_sft=e.options.get("search_pair_sft",False)
        if type(self.pair_sft)!=bool:
            raise ValueError("search_pair_sft must be boolean")
        self.scale=e.search_scale
        self.cache={}
        self.cache_hits=0
        self.mode="live"
        self.selected=None
        self.rows=[]
        self.states=[]
        self.evaluate(e,{"method":"adamw","rate":200})

    def __deepcopy__(self,memo):
        # The snapshots are immutable. Fork only the list of candidates.
        other=copy.copy(self)
        other.states=list(self.states)
        other.rows=copy.deepcopy(self.rows,memo)
        return other

    def evaluate(self,e,recipe):
        key=json.dumps(recipe,sort_keys=True)
        counters=("gradient_steps","rule_steps","gradient_examples","training_tokens","total_cost")
        if key in self.cache:
            outcome,loss,charges=self.cache[key]
            for field,value in charges.items():
                setattr(e,field,getattr(e,field)+value)
            self.states.append(outcome)
            self.rows.append({"id":len(self.rows),**copy.deepcopy(recipe),"loss":loss})
            self.cache_hits+=1
            return
        before={k:getattr(e,k) for k in counters}
        method=recipe["method"]
        update={"op":"train","lr":recipe["rate"]/1e6,"steps":self.steps,
                "optimizer":"adamw" if method=="adamw" else "rule"}
        if method!="adamw":
            update["rule"]=recipe["rule"] if method=="custom" else RECIPES[method]
        original=e.state,e.last_update
        try:
            e._train(update)
            feedback=e._feedback()
            loss=round(feedback["content_loss"]*1e6)
            # Optimizer moments cannot be reused across independent proposals.
            state={**e.state,"optimizer":None,"optimizer_kind":None}
            self.states.append((state,feedback))
            # Shared by clones of this task only. Bound CPU adapter storage.
            if len(self.cache)<16:
                self.cache[key]=((state,feedback),loss,{k:getattr(e,k)-v for k,v in before.items()})
            self.rows.append({"id":len(self.rows),**copy.deepcopy(recipe),"loss":loss})
        finally:
            e.state,e.last_update=original

    def snapshot(self,e):
        proposing=e.config.action_budget-e.actions_used>1
        rows=copy.deepcopy(self.rows)
        base=rows[0]["loss"]
        for row in rows:
            gain=base-row["loss"]
            if self.mode=="hidden" or (proposing and len(rows)>1 and self.mode=="no_probe"):
                row["loss"]=row["gain"]=None
            elif proposing and self.mode=="flip_probe":
                row["loss"]=base+gain
                row["gain"]=-gain
            else:
                row["gain"]=gain
        action={"op":"propose","method":"method name","rate":"integer"} if proposing else {"op":"commit","id":"integer"}
        actions={"allowed":[action["op"]],action["op"]:action}
        if proposing:
            actions.update(methods={"adamw":"AdamW",**copy.deepcopy(RECIPES),"custom":CONTRACT["operations"].copy()},
                           rate="integer learning rate in millionths, 1..10000. For custom add rule, 1..5 distinct operations.")
        decision="commit"
        if proposing:
            decision="first proposal" if len(rows)==1 else "revise proposal"
            actions["unused_examples"]=[{"method":m,"rate":r} for m,r in (("rms",200),("rms",400),("sign",200),("adamw",100))
                if all((row["method"],row["rate"])!=(m,r) for row in rows)]
        if self.scale is not None and proposing:
            actions["probe_rate"]=1600
            actions["unused_examples"]=[{"method":"rms","rate":r} for r in (1600,800,2400,400)
                if all(row["method"]!="rms" or row["rate"]!=r for row in rows)]
        return {"kind":"adaptive_optimizer_search","task":e.family,"done":e.done,
                "description":("LoRA initialization varies. Test rms at 1600 first. If gain is positive try 2400, otherwise try 800. Commit the lowest loss id."
                               if self.scale is not None else "Each proposal starts from the original weights on identical examples. Positive gain beats AdamW. Never repeat a method-rate pair. If improved, try doubling the rate. Otherwise try another method. Finally commit the lowest loss id."),
                "actions":actions,"steps_per_candidate":self.steps,"candidates":rows,
                "feedback":{"score":e.initial_feedback["score"]},"decision":decision,
                "last_gain":None if len(rows)==1 or rows[-1]["gain"] is None else f'{rows[-1]["gain"]:+d}'}

    def apply(self,e,action):
        if action["op"]=="commit":
            i=action.get("id")
            if e.actions_used!=e.config.action_budget or set(action)!={"op","id"} or type(i)!=int or not 0<=i<len(self.rows):
                raise ValueError("Commit one existing candidate on the last action")
            self.selected=i
            e.state,e.feedback=copy.deepcopy(self.states[i])
            return
        method=action.get("method")
        rate=action.get("rate")
        fields={"op","method","rate"}
        if method=="custom":
            fields.add("rule")
            validate_rule(action.get("rule"))
        elif method not in ("adamw",*RECIPES):
            raise ValueError("Unknown search method")
        if e.actions_used>=e.config.action_budget or set(action)!=fields or type(rate)!=int or not 1<=rate<=10000:
            raise ValueError("Invalid proposal or final action reserved for commit")
        recipe={k:v for k,v in action.items() if k!="op"}
        def identity(row):
            return row["rate"],RECIPES.get(row["method"],row.get("rule"))
        if any(identity(r)==identity(recipe) for r in self.rows):
            raise ValueError("Repeated proposal")
        self.evaluate(e,recipe)

    def report(self):
        losses=[r["loss"] for r in self.rows]
        return {"init_scale":self.scale,"candidates":copy.deepcopy(self.rows),"selected":self.selected,
                "metrics":{"search_proposals":len(losses)-1,"search_committed":int(self.selected is not None),
                           "search_found_gain":(losses[0]-min(losses))/1e6,
                           "search_best_selected":int(self.selected is not None and losses[self.selected]==min(losses))}}


def policy(obs,name="adaptive_search"):
    rows=obs["candidates"]
    if "commit" in obs["actions"]["allowed"]:
        i=0 if name=="keep_adamw" or rows[0]["loss"] is None else min(rows,key=lambda r:r["loss"])["id"]
        return {"op":"commit","id":i}
    if "probe_rate" in obs["actions"] and len(rows)<=2:
        rate=1600
        if len(rows)==2:
            high=name=="fixed_high_rate" or (name=="adaptive_search" and (rows[-1]["gain"] or 0)>0)
            rate=2400 if high else 800
        return {"op":"propose","method":"rms","rate":rate}
    if len(rows)==1:
        return {"op":"propose","method":"rms","rate":200}
    # Exploit a successful direction at a larger step, otherwise try a new one.
    best=max(rows,key=lambda r:r["gain"] or 0)
    if name=="fixed_high_rate" and len(rows)==2:
        return {"op":"propose","method":"rms","rate":400}
    if name=="adaptive_search" and best["method"]!="custom" and (best["gain"] or 0)>0:
        candidates=[(best["method"],best["rate"]*2),(best["method"],max(1,best["rate"]//2))]
    else:
        candidates=[]
    candidates.extend((method,rate) for rate in (200,100,400,800) for method in ("sign","adamw","rms"))
    for method,rate in candidates:
        if rate<=10000 and all((r["method"],r["rate"])!=(method,rate) for r in rows):
            return {"op":"propose","method":method,"rate":rate}
    raise ValueError("No unused teacher proposals")


def paired_search(reference,control):
    """Only credit response to an intervention after matching the first experiment."""
    peers={r["case_id"]:r for r in control}
    result={}
    for row in reference:
        if "search_proposals" not in row:
            continue
        other=peers[row["case_id"]]
        counts=result.setdefault(row["split"],dict(cases=0,matched_first=0,changed_followup=0,
                                                   both_committed=0,better_best_loss=0))
        counts["cases"]+=1
        left,right=[r["episodes"][-1]["search"] for r in (row,other)]
        a,b=left["candidates"],right["candidates"]
        if row["invalid_actions"] or other["invalid_actions"] or len(a)<3 or len(a)!=len(b) or a[:2]!=b[:2]:
            continue
        counts["matched_first"]+=1
        counts["both_committed"]+=int(left["selected"] is not None and right["selected"] is not None)
        def proposals(rows):
            return [{k:v for k,v in r.items() if k!="loss"} for r in rows[2:]]
        counts["changed_followup"]+=int(proposals(a)!=proposals(b))
        counts["better_best_loss"]+=int(min(r["loss"] for r in a)<min(r["loss"] for r in b))
    return result
