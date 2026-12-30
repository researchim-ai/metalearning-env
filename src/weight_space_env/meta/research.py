"""Matched optimizer experiments and bounded, feedback-only research memory."""
import copy
import math

from .optimizer_rules import DEFAULT_RULE, validate_rule
from .session import finite_number

REVISION = "paired-lora-v3"
OPS = {"recall","experiment","adopt"}
LIMIT = 64
CONTRACT = {
    "recall":{"op":"recall","note":"Read up to three findings from earlier attempts and prior training tasks in this family."},
    "experiment":{"op":"experiment","rule":DEFAULT_RULE,"lr":.0002,"steps":1,"prediction":"rule",
                  "note":"Compare a proposed rule to AdamW on selected rows from identical current weights and fresh optimizers. Both arms spend budgets. Prediction is rule or adamw. Results replace previous pair. No weights committed."},
    "adopt":{"op":"adopt","arm":"rule","publish":True,
             "note":"Keep rule or adamw branch without retraining. Publish shares this comparison with later attempts and, during training, future rollout batches. Train, reset or context changes discard the pending pair."}
}


def merge_findings(previous,results):
    """Called after the entire rollout batch, never by a sampling branch."""
    rows=list(previous)
    for result in results:
        for episode in result["episodes"]:
            for note in episode.get("train_findings",[]):
                if note not in rows:
                    rows.append(copy.deepcopy(note))
    return rows[-LIMIT:]


class Research:
    def __init__(self,episode):
        if not episode.rules or not (OPS|{"train"})<=set(episode.config.allowed_ops):
            raise ValueError("Research requires optimizer_rules, train, recall, experiment and adopt")
        self.memory=episode.options.get("research_memory",[])
        if not isinstance(self.memory,list) or len(self.memory)>LIMIT:
            raise ValueError("Invalid research memory")
        for note in self.memory:
            if (not isinstance(note,dict) or set(note)!={"family","task_id","student","rule","lr","steps","delta_ppm"}
                    or not all(isinstance(note[k],str) for k in ("family","task_id","student"))
                    or type(note["steps"]) is not int or note["steps"]<1 or type(note["delta_ppm"]) is not int):
                raise ValueError("Invalid research finding")
            validate_rule(note["rule"])
            finite_number(note["lr"],1e-6,.01,"lr")
        self.visible=None
        self.pending=None
        self.outcomes={}
        self.findings=[]
        self.prior=[]
        self.correct_predictions=0
        self.ties=0
        self.experiments=0
        self.adoptions=0
        self.archive_limit=3
        self.rotate_scores=False
        self.archive_reads=0
        self.storage=True
        self.live=True

    def configure(self,options,prior):
        self.archive_limit=options.archive_limit
        self.rotate_scores=options.rotate_archive_scores
        self.storage=options.storage_mode=="enabled"
        self.live=options.feedback_mode=="live"
        if self.storage and self.live and options.memory_mode in ("learned","summary"):
            self.prior=prior[-3:]

    def snapshot(self):
        return copy.deepcopy({"recalled":self.visible,"pending":self.pending,
                              "experiments":self.experiments,"adoptions":self.adoptions,
                              "metric":"delta_ppm = (AdamW loss - rule loss) / initial content loss in millionths. Positive favors rule."})

    def describe_actions(self,obs):
        """Show only feasible research operations and the current decision state."""
        budget=obs["budgets"]
        ids=obs["selected_ids"]
        tokens=sum(obs["training_tokens_per_example"][i] for i in ids)
        steps=min(budget["gradient_steps_remaining"],budget["training_examples_remaining"]//len(ids),
                  budget["training_tokens_remaining"]//tokens)
        blocked=set()
        if self.pending is None:
            blocked.add("adopt")
        if self.visible is not None:
            blocked.add("recall")
        if steps<2:
            blocked.add("experiment")
        if (not budget["gradient_steps_remaining"] or not budget["training_examples_remaining"]
                or min(obs["training_tokens_per_example"])>budget["training_tokens_remaining"]):
            blocked.add("train")
        actions=obs["actions"]
        actions.update(copy.deepcopy(CONTRACT))
        actions["allowed"]=[op for op in actions["allowed"] if op not in blocked]
        for op in blocked:
            actions.pop(op,None)
        if "train" not in actions["allowed"]:
            actions.pop("optimizer_rule",None)
        if "train" in actions:
            actions["train"]["steps"]=max(1,min(steps,2))
        if self.pending is not None:
            phase="comparison_ready"
        elif "train" in blocked:
            phase="training_budget_spent"
        elif self.adoptions:
            phase="branch_adopted"
        elif self.visible is None:
            phase="history_unread"
        else:
            phase="history_read"
        obs["decision"]={"phase":phase,"max_paired_steps":steps//2,"choose_one":actions["allowed"]}

    def discard(self):
        self.pending=None
        self.outcomes={}

    def apply(self,e,action):
        op=action["op"]
        if op=="recall":
            if set(action)!={"op"} or self.visible is not None:
                raise ValueError("Recall once per attempt without arguments")
            self.visible=[]
            if self.storage:
                for note in reversed(self.prior):
                    self.visible.append({k:note[k] for k in ("rule","lr","steps","delta_ppm")})
                    self.visible[-1].update(same_attempt_task=True,same_student=True)
                for note in reversed(self.memory):
                    if len(self.visible)>=3 or self.archive_reads>=self.archive_limit:
                        break
                    if note["family"]==e.family and note["task_id"]!=e.task.task_id:
                        self.visible.append({k:v for k,v in note.items() if k not in ("task_id","student","family")})
                        self.visible[-1]["same_student"]=note["student"]==e.engine.fingerprint
                        self.archive_reads+=1
                if self.rotate_scores and self.archive_reads>1:
                    # Preserve the hypotheses, ordering and marginal distribution of scores.
                    # Never rotate the within-trial handoff or mutate the original archive.
                    archived=self.visible[-self.archive_reads:]
                    scores=[note["delta_ppm"] for note in archived]
                    for note,score in zip(archived,scores[1:]+scores[:1],strict=True):
                        note["delta_ppm"]=score

            return
        if op=="adopt":
            arm=action.get("arm")
            publish=action.get("publish",False)
            if (set(action)-{"op","arm","publish"} or type(publish) is not bool
                    or arm not in ("rule","adamw") or not self.pending):
                raise ValueError("Adopt a pending rule or adamw arm")
            e.state,e.feedback,e.last_update=self.outcomes[arm]
            if publish and self.storage and self.live:
                self.findings.append({"family":e.family,"task_id":e.task.task_id,"student":e.engine.fingerprint,
                                      **{k:self.pending[k] for k in ("rule","lr","steps","delta_ppm")}})
            self.adoptions+=1
            self.discard()
            return
        if set(action)-{"op","rule","lr","steps","prediction"} or action.get("prediction") not in ("rule","adamw"):
            raise ValueError("Experiment requires a rule and prediction of rule or adamw")
        validate_rule(action.get("rule"))
        lr=finite_number(action.get("lr",.0002),1e-6,.01,"lr")
        steps=action.get("steps",1)
        if type(steps) is not int or not 1<=steps<=(e.config.gradient_budget-e.gradient_steps)//2:
            raise ValueError("Need gradient budget for both arms")
        context=e._context()
        tokens=sum(len(e.engine.encode(e.dataset[i],context)[0]) for i in e.selected)
        if (2*steps*len(e.selected)>e.config.example_budget-e.gradient_examples or
                2*steps*tokens>e.token_budget-e.training_tokens):
            raise ValueError("Need example and token budgets for both arms")
        original,diagnostics=e.state,e.last_update
        outcomes={}
        try:
            for arm in ("adamw","rule"):
                e.state={**original,"optimizer":None,"optimizer_kind":None}
                update={"op":"train","lr":lr,"steps":steps,"optimizer":arm}
                if arm=="rule":
                    update["rule"]=action["rule"]
                e._apply(update)
                outcomes[arm]=(e.state,e._feedback(),e.last_update)
        finally:
            e.state,e.last_update=original,diagnostics
        losses={k:v[1]["content_loss"] for k,v in outcomes.items()}
        delta=(losses["adamw"]-losses["rule"])/max(e.feedback["content_loss"],.1)
        if not math.isfinite(delta):
            raise FloatingPointError("Nonfinite experiment result")
        self.experiments+=1
        if round(delta*1e6)==0:
            self.ties+=1
        elif (delta>0)==(action["prediction"]=="rule"):
            self.correct_predictions+=1
        self.outcomes=outcomes
        winner="tie" if not round(delta*1e6) else ("rule" if delta>0 else "adamw")
        self.pending={"winner":winner,"rule":copy.deepcopy(action["rule"]),"lr":lr,"steps":steps,"prediction":action["prediction"],
                      "losses":losses,"delta_ppm":round(delta*1e6)}


def initial_memory(cfg):
    from .mixture import backend_configs
    student=backend_configs(cfg).get("llm_student")
    if student and "experiment" in student.allowed_ops:
        return student.backend_options.get("research_memory",[])
    return None


def with_memory(cfg,memory):
    from dataclasses import replace
    if memory is None:
        return cfg
    return replace(cfg,backend_options={**cfg.backend_options,"research_memory":memory})


def save_memory(path,config,memory):
    import json
    from pathlib import Path
    if memory is None:
        return
    root=copy.deepcopy(config)
    root["meta_env"].setdefault("backend_options",{})["research_memory"]=memory
    target=Path(path)/"research_config.json"
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(root,indent=2,allow_nan=False)+"\n")
    temp.replace(target)
