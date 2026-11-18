"""Budgeted black-box experiment design with private deployment evaluation."""
import copy
from dataclasses import asdict
import hashlib
import json

import torch

from .agent_tasks import (REVISION,DESCRIPTIONS,FAMILIES,specification,default_model,candidates,
                         predict,validate_model,probe_menu,private_inputs,metrics)
from .session import finite_number
from .tasks import rng


class AgentEpisode:
    def __init__(self,config,seed,family=None):
        self.config,self.seed = config,seed
        if set(config.allowed_ops)-{"probe","deploy","reset","stop"}:
            raise ValueError("agent backend requires allowed_ops drawn from probe, deploy, reset, stop")
        if not {"deploy","stop"} <= set(config.allowed_ops):
            raise ValueError("agent backend requires deploy and stop capabilities")
        self.family = family or config.families[int(torch.randint(len(config.families),(),generator=rng(seed,config.split,"agent-family")))]
        self.spec = specification(self.family,config.backend_options.get("difficulty",0),config.split == "test_ood")
        self.probe_budget = config.backend_options.get("probe_budget",8)
        if type(self.probe_budget) is not int or not 0 <= self.probe_budget <= 64:
            raise ValueError("probe_budget must be an integer in [0,64]")
        self.probe_cost = finite_number(config.backend_options.get("probe_cost",.001),0.,1.,"probe_cost")
        generator = rng(seed,config.split,"agent-latent")
        if self.family == "memory_retrieval":
            self._latent = {"values":[str(i) for i in torch.randint(100,1000,(len(self.spec["keys"]),),generator=generator).tolist()]}
        else:
            hypotheses = candidates(self.spec)
            self._latent = hypotheses[int(torch.randint(len(hypotheses),(),generator=generator))]
        self.menu = probe_menu(self.spec,rng(seed,config.split,"agent-menu"))
        self.initial_model = default_model(self.spec)
        self.model = copy.deepcopy(self.initial_model)
        self._query = private_inputs(self.spec,rng(seed,config.split,"agent-query"),config.query_size)
        self._feedback = private_inputs(self.spec,rng(seed,config.split,"agent-feedback"),config.feedback_size)
        order = torch.randperm(len(self.menu),generator=rng(seed,config.split,"agent-support")).tolist()
        self.support = []
        for index in order[:min(config.support_size,len(order))]:
            x = self.menu[index]
            if self.family == "causal_intervention":
                x = [1,1] if len(self.support)%2 else [-1,-1]
            self.support.append({"input":copy.deepcopy(x),"output":predict(self.spec,self._latent,x,-1),"probe_index":-1})
        self.experiments,self.history,self.events = [],[],[]
        self.actions_used = self.probes_used = self.invalid_actions = self.deployments = 0
        self.gradient_steps = self.gradient_examples = self.labels_used = 0
        self.total_cost = 0.
        self.done,self._result = False,None
        self.feedback = self._public_feedback()
        self.initial_feedback = dict(self.feedback)
        digest = hashlib.sha256(REVISION.encode())
        digest.update(json.dumps({"config":asdict(config),"spec":self.spec,"latent":self._latent,
            "support":self.support,"menu":self.menu,"feedback":self._feedback,"query":self._query},sort_keys=True).encode())
        self.fingerprint = digest.hexdigest()

    def clone(self):
        return copy.deepcopy(self)

    def backend_caps(self):
        return {"probes":self.probe_budget}

    def _public_feedback(self):
        if self.family == "change_point_bandit" and self.probes_used < self.spec["change_after"]:
            # Public evaluation reflects the current regime; it cannot reveal
            # future rewards before the change. Private deployment always uses after.
            model = {**self.model,"after":self.model["before"]}
            latent = {**self._latent,"after":self._latent["before"]}
            return metrics(self.spec,model,latent,self._feedback)
        return metrics(self.spec,self.model,self._latent,self._feedback)

    def budgets(self):
        return {"actions_remaining":self.config.action_budget-self.actions_used,
                "probes_remaining":self.probe_budget-self.probes_used,
                "gradient_steps_remaining":0,"training_examples_remaining":0,"labels_remaining":0}

    def snapshot(self):
        return {"backend":"agent","task":self.family,"kind":"active_system_identification",
            "description":DESCRIPTIONS[self.family],"task_spec":copy.deepcopy(self.spec),
            "model":copy.deepcopy(self.model),"model_contract":{"example":default_model(self.spec),
                "numeric_bounds":[-10,10],"program_ops":["reverse","rotate_left","append_a","replace_a_b"]},
            "support":{"observations":copy.deepcopy(self.support)},"experiments":copy.deepcopy(self.experiments),
            "probe_menu":[{"id":i,"input":copy.deepcopy(x)} for i,x in enumerate(self.menu)],
            "probe_count":self.probes_used,"feedback":dict(self.feedback),"budgets":self.budgets(),
            "recent_history":copy.deepcopy(self.history[-3:]),"done":self.done,
            "costs":{"total":self.total_cost,"per_action":self.config.action_cost,"per_probe":self.probe_cost,"invalid":self.config.invalid_cost},
            "actions":{"allowed":list(self.config.allowed_ops),
                "probe":{"op":"probe","id":0,"note":"Execute one public-menu experiment and observe its output. Does not change the deployed hypothesis."},
                "deploy":{"op":"deploy","hypothesis":default_model(self.spec),"note":"Set the fitted model/policy. Private query scoring is terminal only."},
                "reset":{"op":"reset","note":"Reset the deployed hypothesis; observations, probe clock and spent resources remain."},
                "stop":{"op":"stop"}}}

    def step(self,action):
        if self.done:
            raise RuntimeError("Episode ended")
        before,cost = self.feedback["score"],self.total_cost
        self.actions_used += 1
        self.total_cost += self.config.action_cost
        valid,error,observed = True,None,None
        try:
            if not isinstance(action,dict) or action.get("op") not in self.config.allowed_ops:
                raise ValueError("Unknown or disabled agent operation")
            op = action["op"]
            if op == "probe":
                if set(action) != {"op","id"} or type(action["id"]) is not int or not 0 <= action["id"] < len(self.menu):
                    raise ValueError("probe requires an in-range integer menu id")
                if self.probes_used >= self.probe_budget:
                    raise ValueError("Probe budget exhausted")
                x,index = self.menu[action["id"]],self.probes_used
                self.probes_used += 1
                self.total_cost += self.probe_cost
                observed = {"input":copy.deepcopy(x),"output":predict(self.spec,self._latent,x,index),"probe_index":index}
                self.experiments.append(observed)
                if self.family == "change_point_bandit":
                    self.feedback = self._public_feedback()
            elif op == "deploy":
                if set(action) != {"op","hypothesis"}:
                    raise ValueError("deploy requires exactly hypothesis")
                validate_model(self.spec,action["hypothesis"])
                self.model = copy.deepcopy(action["hypothesis"])
                self.deployments += 1
                self.feedback = self._public_feedback()
            elif op in ("reset","stop"):
                if set(action) != {"op"}:
                    raise ValueError("reset/stop take no arguments")
                if op == "stop":
                    self.done = True
                else:
                    self.model = copy.deepcopy(self.initial_model)
                    self.feedback = self._public_feedback()
            else:
                raise ValueError("Unsupported operation")
        except (ValueError,TypeError,KeyError,OverflowError) as exc:
            valid,error = False,str(exc)[:200]
            self.invalid_actions += 1
            self.total_cost += self.config.invalid_cost
        self.done = self.done or self.actions_used >= self.config.action_budget
        event = {"valid":valid,"error":error,"feedback":dict(self.feedback),"budgets":self.budgets(),
            "reward":self.feedback["score"]-before-(self.total_cost-cost),"done":self.done}
        if observed is not None:
            event["observation"] = copy.deepcopy(observed)
        self.events.append(copy.deepcopy(event))
        self.history.append({"action":copy.deepcopy(action) if valid else {"op":"invalid"},"feedback":dict(self.feedback)})
        return event

    def finish(self):
        self.done = True
        if self._result is None:
            initial = metrics(self.spec,self.initial_model,self._latent,self._query)
            final = metrics(self.spec,self.model,self._latent,self._query)
            self._result = {"initial_query":initial,"final_query":final,"query_gain":final["score"]-initial["score"],
                "meta_return":final["score"]-initial["score"]-self.total_cost,"cost":self.total_cost,
                "actions_used":self.actions_used,"gradient_steps":0,"gradient_examples":0,"labels_used":0,
                "invalid_actions":self.invalid_actions,"query_evaluations":2,"feedback_evaluations":self.deployments+1,
                "backend_usage":{"probes":self.probes_used,"deployments":self.deployments}}
        return copy.deepcopy(self._result)
