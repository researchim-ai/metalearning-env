"""One-shot selection of a real student checkpoint using anonymous feedback."""
from hashlib import sha256
import copy

from .optimizer_rules import DEFAULT_RULE, validate_rule
from .session import finite_number

REVISION="blind-choice-v1"
BASELINES=("lower_loss","higher_loss","always_a","always_b")


class BlindChoice:
    def __init__(self,episode):
        cfg=episode.config
        if not episode.rules or set(cfg.allowed_ops)!={"choose"} or cfg.action_budget!=1:
            raise ValueError("Blind choice requires optimizer_rules, choose only and action_budget=1")
        if cfg.gradient_budget<2 or cfg.gradient_budget%2:
            raise ValueError("Blind choice requires a positive even gradient budget")
        steps=cfg.gradient_budget//2
        if cfg.example_budget<2*steps*len(episode.selected):
            raise ValueError("Insufficient example budget for both arms")
        context=episode._context()
        tokens=sum(len(episode.engine.encode(episode.dataset[i],context)[0]) for i in episode.selected)
        if episode.token_budget<2*steps*tokens:
            raise ValueError("Insufficient token budget for both arms")
        rule=episode.options.get("choice_rule",DEFAULT_RULE)
        validate_rule(rule)
        lr=finite_number(episode.options.get("choice_lr",.0002),1e-6,.01,"choice_lr")
        key=f"{REVISION}/{cfg.split}/{episode.family}/{episode.seed}"
        self.reverse=bool(sha256(key.encode()).digest()[0]%2)
        self.show_delta=episode.options.get("choice_show_delta",False)
        self.mirror=episode.options.get("choice_mirror_sft",False)
        if type(self.show_delta) is not bool or type(self.mirror) is not bool:
            raise ValueError("choice_show_delta and choice_mirror_sft must be boolean")
        self.mode="live"
        self.selected=None
        self.outcomes=[]
        original=episode.state
        try:
            for optimizer in ("adamw","rule"):
                episode.state=original
                update={"op":"train","lr":lr,"steps":steps,"optimizer":optimizer}
                if optimizer=="rule":
                    update["rule"]=rule
                episode._train(update)
                self.outcomes.append((episode.state,episode._feedback()))
        finally:
            episode.state=original
            episode.last_update={}
        # Fixed-point measurements survive prompt rounding and share one precision
        # with the teacher, the tie criterion and the evaluation metrics.
        self.losses=[round(feedback["content_loss"]*1_000_000) for _,feedback in self.outcomes]

    def __deepcopy__(self,memo):
        # Both adapter snapshots are read-only. Each branch owns its decision.
        return copy.copy(self)

    def index(self,slot):
        return int(slot=="B") ^ self.reverse ^ (self.mode=="reverse_slots")

    def snapshot(self,e):
        values={slot:self.losses[self.index(slot) ^ (self.mode=="swap_measurements")]
                for slot in ("A","B")}
        if self.mode=="hidden":
            values=dict.fromkeys(values)
        comparison={"steps_per_arm":e.config.gradient_budget//2,"loss_millionths":values}
        if self.show_delta and self.mode!="raw":
            comparison["A_minus_B"]=None if values["A"] is None else f'{values["A"]-values["B"]:+d}'
        return {"task":e.family,"kind":"blind_optimizer_choice","done":e.done,
                "description":"Choose the checkpoint with lower measured loss. Both started from the same weights and trained on the same examples. Slots are randomized. Either is acceptable on ties.",
                "feedback":{"score":e.initial_feedback["score"]},
                "actions":{"allowed":["choose"],"choose":{"op":"choose","slot":"A or B"}},
                "comparison":comparison}

    def choose(self,e,action):
        if set(action)!={"op","slot"} or action["slot"] not in ("A","B"):
            raise ValueError("choose requires slot A or B")
        self.selected=action["slot"]
        state,feedback=self.outcomes[self.index(self.selected)]
        e.state=copy.deepcopy(state)
        e.feedback=copy.deepcopy(feedback)

    def metrics(self):
        result={"valid_choice":int(self.selected is not None),"choice_tie":int(self.losses[0]==self.losses[1])}
        i=self.index(self.selected) if self.selected is not None else None
        if i is not None:
            result.update(chose_a=int(self.selected=="A"),chose_rule=int(i==1),
                          feedback_regret=(self.losses[i]-min(self.losses))/1e6)
        if self.losses[0]!=self.losses[1]:
            result["lower_loss_choice"]=int(self.selected is not None and self.losses[i]==min(self.losses))
        return result


def choose_action(obs,name):
    values=obs["comparison"]["loss_millionths"]
    if name in ("always_a","always_b"):
        slot=name[-1].upper()
    elif values["A"] is None:
        slot="A"
    else:
        slot=(min if name=="lower_loss" else max)(values,key=values.get)
    return {"op":"choose","slot":slot}


def paired_decisions(reference,control):
    """Report slot sensitivity separately from the hidden-query reward."""
    peers={row["case_id"]:row for row in control}
    result={}
    for split in sorted({r["split"] for r in reference}):
        rows=[r for r in reference if r["split"]==split and "valid_choice" in r]
        valid=[(r["episodes"][-1]["choice_metrics"],peers[r["case_id"]]["episodes"][-1]["choice_metrics"])
               for r in rows if r["valid_choice"] and peers[r["case_id"]]["valid_choice"] and not r["choice_tie"]]
        result[split]={"cases":len(rows),"valid_non_tied_pairs":len(valid),
                       "slot_switches":sum(a["chose_a"]!=b["chose_a"] for a,b in valid),
                       "optimizer_switches":sum(a["chose_rule"]!=b["chose_rule"] for a,b in valid),
                       "preferred_lower_loss_both":sum(a["lower_loss_choice"] and b["lower_loss_choice"] for a,b in valid)}
    return result
