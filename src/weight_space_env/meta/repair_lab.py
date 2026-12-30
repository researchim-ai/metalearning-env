"""Repair a perturbed pretrained MLP with a bounded bank of experiments."""
import copy
import hashlib

import torch

from .session import MetaSession
from .tasks import rng

REVISION = "repair-lab-v1"
OPS = ("train", "checkpoint", "restore", "reset", "stop")
FAULTS = ("clean", "head_noise", "body_noise", "head_flip")


class RepairLab(MetaSession):
    def __init__(self, config, seed, family=None):
        opts = config.backend_options
        steps = opts.get("pretrain_steps",32)
        self.slots = opts.get("checkpoint_slots",3)
        fault = opts.get("fault","random")
        if (set(config.allowed_ops)!=set(OPS) or not config.hidden or not config.pool_size
                or config.label_budget or type(steps) is not int or not 1<=steps<=256
                or type(self.slots) is not int or not 1<=self.slots<=8 or fault not in (*FAULTS,"random")):
            raise ValueError("Repair lab requires hidden MLP, private pool, zero labels, valid actions, fault and limits")
        super().__init__(config,seed,family)
        self.learner.train(self.task,self.task.pool.x,self.task.pool.y,steps,.03,"adam","all",0.)
        self.initialization_usage={"pretrain_steps":steps,"pretrain_examples":steps*config.pool_size}
        self._clean=self.learner.weights.clone()
        g=rng(seed,config.split,"repair-fault")
        self._fault=FAULTS[torch.randint(len(FAULTS),(),generator=g).item()] if fault=="random" else fault
        damaged=self._clean.clone()
        start=self.learner.layout[-2]["start"]
        if self._fault=="head_flip":
            damaged[start:]*=-1
        elif self._fault!="clean":
            part=damaged[:start] if self._fault=="body_noise" else damaged[start:]
            part.add_(torch.randn(part.shape,generator=g)*.65)
        self.learner.initial_weights=damaged.clamp(-config.weight_limit,config.weight_limit)
        self.learner.reset()
        self.feedback=self._feedback()
        self.initial_feedback=dict(self.feedback)
        self.checkpoints_enabled=True
        self.bank={}
        self.fingerprint=hashlib.sha256((REVISION+self.fingerprint).encode()+
            self.learner.weights.numpy().tobytes()).hexdigest()

    def snapshot(self):
        obs=super().snapshot()
        obs["backend"]="repair_lab"
        obs["actions_used"]=self.actions_used
        obs["description"]+=" A pretrained model may be intact or damaged. Repair it or stop. Reset restores the supplied model."
        obs.pop("unlabeled_pool")
        for op in ("edit","label"):
            obs["actions"].pop(op)
        if self.checkpoints_enabled:
            obs["experiments"]={"slots":self.slots,"saved_feedback":{
                str(i):dict(score) for i,(_,score) in self.bank.items()}}
            for op in ("checkpoint","restore"):
                obs["actions"][op]={"op":op,"slot":0}
            obs["experiments"]["note"]="Zero-based slots store weights and optimizer. Restore keeps spent budgets."
        else:
            obs["actions"]["allowed"]=[op for op in OPS if op not in ("checkpoint","restore")]
        return obs

    def _apply(self,action):
        if not isinstance(action,dict) or action.get("op") not in ("checkpoint","restore"):
            return super()._apply(action)
        slot=action.get("slot")
        if (not self.checkpoints_enabled or set(action)!={"op","slot"} or
                type(slot) is not int or not 0<=slot<self.slots):
            raise ValueError("Invalid or disabled experiment slot")
        if action["op"]=="checkpoint":
            self.bank[slot]=(copy.deepcopy(self.learner),dict(self.feedback))
        elif slot in self.bank:
            self.learner=copy.deepcopy(self.bank[slot][0])
        else:
            raise ValueError("Empty experiment slot")

    @torch.no_grad()
    def finish(self):
        if self._result is None:
            super().finish()
            clean=self.task.metrics(self.learner.forward(self.task.query.x,self._clean),self.task.query.y)
            self._result["repair"]={"fault":self._fault,"clean_query":clean,
                "damage":clean["score"]-self._result["initial_query"]["score"],
                "remaining_gap":clean["score"]-self._result["final_query"]["score"]}
            self._result["query_evaluations"]+=1
        return copy.deepcopy(self._result)


def repair_policy(obs):
    """Compare head-only and full updates from the same initial state."""
    budget=obs["budgets"]
    lab=obs.get("experiments")
    left=min(budget["gradient_steps_remaining"],budget["training_examples_remaining"]//len(obs["support"]["inputs"]))
    step=obs["actions_used"]
    action={"op":"stop"}
    if lab and lab["slots"]>=2 and budget["actions_remaining"]+step>=6:
        if step==0 and left>=2:
            action={"op":"checkpoint","slot":0}
        elif step==1 and left>=2:
            action={"op":"train","steps":left//2,"scope":"head","optimizer":"adam","lr":.05}
        elif step==2:
            action={"op":"checkpoint","slot":1}
        elif step==3:
            action={"op":"restore","slot":0}
        elif step==4 and left:
            action={"op":"train","steps":left,"scope":"all","optimizer":"adam","lr":.05}
        elif step==5:
            saved=lab["saved_feedback"]
            best=max(saved,key=lambda k:saved[k]["score"])
            if saved[best]["score"]>obs["feedback"]["score"]:
                action={"op":"restore","slot":int(best)}
    elif left and step==0:
        action={"op":"train","steps":left,"scope":"all","optimizer":"adam","lr":.05}
    return {"action":action,"memory":""}
