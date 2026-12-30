"""SEAL-inspired data/LoRA adaptation of a separate causal language model."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from .llm_tasks import chain_practice, sample_text_task, text_pair
from . import research, blind_choice, adaptive_search
from .session import MetaSession, finite_number
from .student import student_engine, distillation_teacher


class LLMStudentEpisode:
    def __init__(self, config, seed, family=None):
        self.config, self.seed = config, seed
        self.options = config.backend_options
        self.rules = self.options.get("optimizer_rules",False)
        if type(self.rules) is not bool:
            raise ValueError("optimizer_rules must be boolean")
        self.rule_steps = 0
        self.closed_book = self.options.get("closed_book",False)
        if type(self.closed_book) is not bool:
            raise ValueError("closed_book must be boolean")
        if "student" not in self.options:
            raise ValueError("llm_student requires backend_options.student")
        allowed = {"synthesize","select","train","label","context","reset","stop","distill"}
        allowed.update(research.OPS)
        allowed.add("choose")
        allowed.update(adaptive_search.OPS)
        self.research=research.Research(self) if research.OPS.intersection(config.allowed_ops) else None
        self.teacher_budget = self.options.get("teacher_budget",0)
        if (type(self.teacher_budget) is not int or self.teacher_budget<0 or
                ("distill" in config.allowed_ops) != bool(self.teacher_budget)):
            raise ValueError("distill requires a positive integer teacher_budget and vice versa")
        self.teacher_cost = finite_number(self.options.get("teacher_cost",.001),0.,1.,"teacher_cost")
        self.teacher_calls = self.teacher_tokens = 0
        self.distilled = set()
        self._teacher_cache = {}
        if not set(config.allowed_ops) <= allowed:
            raise ValueError("Unsupported LLM student operation; configure allowed_ops explicitly")
        self.synthetic_budget = self.options.get("synthetic_budget",16)
        self.token_budget = self.options.get("training_token_budget",32768)
        self.max_chars = self.options.get("max_example_chars",1024)
        self.dataset_token_budget = self.options.get("dataset_token_budget",2048)
        for value in (self.synthetic_budget,self.token_budget,self.max_chars,self.dataset_token_budget):
            if type(value) is not int or value < 1:
                raise ValueError("LLM data/token/character budgets must be positive integers")
        self.synthetic_cost = finite_number(self.options.get("synthetic_cost",0.0005),0.,1.,"synthetic_cost")
        self.token_cost = finite_number(self.options.get("cost_per_1k_training_tokens",0.0001),0.,1.,"token_cost")
        self.task = sample_text_task(config,seed,family)
        self.family = self.task.family
        self.curriculum = self.options.get("curriculum",False)
        if type(self.curriculum) is not bool:
            raise ValueError("curriculum must be boolean")
        if self.curriculum and (self.family!="knowledge_chain" or self.options.get("tasks_path")
                                or config.feedback_size<2 or "train" not in config.allowed_ops):
            raise ValueError("curriculum requires procedural knowledge_chain, train and feedback_size >= 2")
        self.engine = student_engine(self.options["student"])
        self.teacher = distillation_teacher(self.options) if self.teacher_budget else None
        self.state = self.engine.initial_state()
        self.search_scale=adaptive_search.initialize_scale(self)
        self.dataset = [dict(p,origin="support") for p in self.task.support]
        self._validate_dataset(self.task.support)
        self.selected = list(range(len(self.dataset)))
        # Optional practice bank is public and separate from the default support selection.
        self.practice = {}
        self.practice_usage = {}
        if self.curriculum:
            for skill,rows in chain_practice(self.task.public_facts).items():
                start = len(self.dataset)
                self.dataset.extend(dict(row,origin="practice",skill=skill) for row in rows)
                self.practice[skill] = list(range(start,len(self.dataset)))
                self.practice_usage[skill] = 0
            self._validate_dataset(self.dataset)
        self.context_mode = "none"
        self.context_ids = []
        self.revealed = set()
        self.actions_used = self.gradient_steps = self.gradient_examples = self.labels_used = self.invalid_actions = 0
        self.synthetic_examples = self.training_tokens = self.feedback_tokens = self.feedback_evaluations = 0
        self.diagnostic_tokens = 0
        self.last_update = {}
        self.inner_seconds = 0.
        self.total_cost = 0.
        self.done, self.events, self.history, self._result = False, [], [], None
        self.feedback = self._feedback()
        self.initial_feedback = copy.deepcopy(self.feedback)
        self.choice=blind_choice.BlindChoice(self) if "choose" in config.allowed_ops else None
        self.search=adaptive_search.AdaptiveSearch(self) if adaptive_search.OPS.intersection(config.allowed_ops) else None
        self.initialization_usage = {"feedback_tokens":self.feedback_tokens,"feedback_evaluations":self.feedback_evaluations,
                                     "inner_seconds":self.inner_seconds}
        if self.choice or self.search:
            self.initialization_usage.update(gradient_steps=self.gradient_steps,training_tokens=self.training_tokens,
                                             diagnostic_tokens=self.diagnostic_tokens)
        self._initial_query_cache = {}
        self._initial_retention_cache = {}
        digest = hashlib.sha256(b"llm-student-v1:answer-token-likelihood")
        # Strict protocol identity: changed training/eval options fail comparison.
        digest.update(json.dumps(asdict(config),sort_keys=True).encode())
        digest.update(json.dumps(asdict(self.task),sort_keys=True).encode())
        digest.update(self.engine.fingerprint.encode())
        if self.teacher:
            digest.update(self.teacher.fingerprint.encode())
        if self.rules:
            from .optimizer_rules import LORA_REVISION
            digest.update(LORA_REVISION.encode())
        if self.research:
            digest.update(research.REVISION.encode())
        if self.choice:
            digest.update(blind_choice.REVISION.encode())
        if self.search:
            digest.update(adaptive_search.REVISION.encode())
        self.fingerprint = digest.hexdigest()

    def clone(self):
        result = object.__new__(type(self))
        for name,value in self.__dict__.items():
            setattr(result,name,value if name in ("engine","teacher","_teacher_cache","_initial_query_cache","_initial_retention_cache") else copy.deepcopy(value))
        if self.actions_used == 0:
            # Initial public feedback is already cached on the shared prototype;
            # copying it performs no inference. Report setup once, separately.
            result.feedback_tokens = result.feedback_evaluations = 0
            result.inner_seconds = 0.
        return result

    def backend_caps(self):
        return {**({"teacher_calls":self.teacher_budget} if self.teacher else {}),"synthetic_examples":self.synthetic_budget,"training_tokens":self.token_budget,
                "context_tokens":self.engine.context_limit,"dataset_tokens":self.dataset_token_budget}

    def budgets(self):
        return {**({"teacher_calls_remaining":self.teacher_budget-self.teacher_calls} if self.teacher else {}),
                "actions_remaining":self.config.action_budget-self.actions_used,
                "gradient_steps_remaining":self.config.gradient_budget-self.gradient_steps,
                "training_examples_remaining":self.config.example_budget-self.gradient_examples,
                "labels_remaining":self.config.label_budget-self.labels_used,
                "synthetic_examples_remaining":self.synthetic_budget-self.synthetic_examples,
                "training_tokens_remaining":self.token_budget-self.training_tokens}

    def _context(self,mode=None,ids=None):
        ids = self.context_ids if ids is None else ids
        return self.engine.context(self.task.source,[self.dataset[i] for i in ids],mode or self.context_mode)

    @staticmethod
    def _chain_groups(rows):
        # The procedural generator alternates direct and owner questions.
        return ["direct" if i%2==0 else "two_hop" for i in range(len(rows))]

    def _feedback(self):
        started = time.perf_counter()
        groups = self._chain_groups(self.task.feedback) if self.curriculum else None
        result = self.engine.evaluate(self.state,self.task.feedback,"" if self.closed_book else self._context(),groups=groups)
        self.feedback_tokens += result["tokens"]
        self.feedback_evaluations += 1
        self.inner_seconds += time.perf_counter()-started
        feedback = {k:result[k] for k in ("score","loss","content_loss","content_score")}
        if self.curriculum:
            feedback["groups"] = result["groups"]
        return feedback

    def snapshot(self):
        if self.search:
            return self.search.snapshot(self)
        if self.choice:
            return self.choice.snapshot(self)
        context = self._context()
        tokens_per_example = [len(self.engine.tokenizer(self.engine.prompt(p["input"],context),add_special_tokens=False)["input_ids"])
            +len(self.engine.tokenizer(p["output"],add_special_tokens=False)["input_ids"])+1 for p in self.dataset]
        obs = {"task":self.family,"description":self.task.description,"kind":"causal_lm_adaptation",
            "data_contract":{"support_labels":"unverified","pool_labels":"trusted after label action","source":"reference material"},
            "source":self.task.source,"public_facts":copy.deepcopy(self.task.public_facts),
            "model":{"name":self.options["student"]["model"],"adapter":"LoRA",
                     "rank":self.options["student"].get("rank",8),"context_mode":self.context_mode,
                     "context_ids":list(self.context_ids),"metric":"mean exp(-answer_token_NLL), includes EOS"},
            "support":{"examples":copy.deepcopy(self.task.support)},
            "dataset":[dict(p,id=i) for i,p in enumerate(self.dataset)],"selected_ids":list(self.selected),
            "training_tokens_per_example":tokens_per_example,
            "unlabeled_pool":[{"id":i,"input":p["input"]} for i,p in enumerate(self.task.pool) if i not in self.revealed],
            "feedback":copy.deepcopy(self.feedback),"budgets":self.budgets(),"done":self.done,
            "diagnostics":copy.deepcopy(self.last_update),
            "recent_history":copy.deepcopy(self.history[-3:]),
            "costs":{"total":self.total_cost,"per_action":self.config.action_cost,
                "per_gradient_step":self.config.gradient_cost,"per_synthetic_example":self.synthetic_cost,
                "per_1k_training_tokens":self.token_cost,"per_label":self.config.label_cost,"invalid":self.config.invalid_cost},
            "actions":{"allowed":list(self.config.allowed_ops),
                "synthesize":{"op":"synthesize","examples":[{"input":"question","output":"answer"}],
                              "max_chars_per_field":self.max_chars,"note":"Create examples from public source/support. Generated targets can be wrong; usefulness is judged by feedback."},
                "select":{"op":"select","ids":[0],"note":"Set default training subset by dataset IDs."},
                "train":{"op":"train","steps":2,"lr":0.0002,"optimizer":"adamw",
                    "lr_range":[1e-6,0.01],"optimizers":["adamw","sgd"],"weight_decay_range":[0.,0.1],
                    "note":"Optional ids override selected_ids. One step processes every chosen example in microbatches. Answer tokens only; optimizer state persists."},
                "label":{"op":"label","ids":[0]},
                "context":{"op":"context","mode":"source_examples","ids":[0],
                    "modes":["none","source","examples","source_examples"],"max_context_tokens":self.engine.context_limit},
                "reset":{"op":"reset","note":"Reset adapter/optimizer/context; dataset and spent resources remain."},
                "stop":{"op":"stop"}}}
        # Keep the prompt bounded by configured dataset/synthesis limits rather than
        # silently clipping away labels or action contracts.
        if self.closed_book:
            obs["data_contract"]["evaluation"]="Closed book. Context applies only to training. Feedback and final answers use student weights alone."
        if self.rules:
            from .optimizer_rules import CONTRACT
            contract=copy.deepcopy(CONTRACT)
            contract["example"].update(lr=.0002,steps=1)
            contract["state"]="Rule statistics persist across rule calls, including reorderings. Switching optimizer or resetting clears them."
            contract["order"]="Preclip global gradient norm to 1, add coupled weight decay, run 1..5 distinct operations in order. Cap update RMS at 1 before multiplying by lr and subtracting."
            obs["actions"]["optimizer_rule"]=contract
            obs["actions"]["train"]["optimizers"].append("rule")
        if self.research:
            obs["research"]=self.research.snapshot()
        if self.curriculum:
            obs["curriculum"] = {
                "practice_ids":copy.deepcopy(self.practice),
                "examples_trained":dict(self.practice_usage),
                "note":"Use train.ids to choose or mix practice rows. Direct maps box to code. Two-hop maps owner via box to code. Higher feedback.groups content_loss means weaker performance."
            }
        if self.teacher:
            obs["actions"]["distill"]={"op":"distill","ids":[0],
                "note":"Ask frozen teacher with public source for unrevealed pool IDs once. Adds unverified answers to selected training data. Train separately."}
            obs["distilled_pool_ids"]=sorted(self.distilled)
            obs["costs"]["per_teacher_question"]=self.teacher_cost
            obs["data_contract"]["teacher"]="Generated pseudo-labels, possibly incorrect. The label action can still obtain verified answers."
        if self.research:
            self.research.describe_actions(obs)
            if self.events and not self.events[-1]["valid"]:
                obs["decision"]["previous_error"]=self.events[-1]["error"]
        return obs

    def _append(self,rows,origin):
        start = len(self.dataset)
        self.dataset.extend(dict(p,origin=origin) for p in rows)
        self.selected.extend(range(start,len(self.dataset)))

    def _validate_dataset(self,rows):
        tokens = sum(len(self.engine.tokenizer(p["input"]+"\n"+p["output"],add_special_tokens=False)["input_ids"]) for p in rows)
        if tokens > self.dataset_token_budget:
            raise ValueError("Dataset exceeds public dataset_token_budget; select/create shorter examples")

    def _train(self,action):
        if set(action)-{"op","steps","lr","optimizer","ids","weight_decay","rule"}:
            raise ValueError("Unknown train fields")
        steps = action.get("steps",1)
        if type(steps) is not int or not 1 <= steps <= self.config.gradient_budget-self.gradient_steps:
            raise ValueError("Gradient budget exceeded")
        ids = action.get("ids",self.selected)
        MetaSession._indices(ids,len(self.dataset))
        if steps*len(ids)>self.config.example_budget-self.gradient_examples:
            raise ValueError("Training example budget exceeded")
        lr = finite_number(action.get("lr",2e-4),1e-6,0.01,"lr")
        decay = finite_number(action.get("weight_decay",0.),0.,0.1,"weight_decay")
        kind = action.get("optimizer","adamw")
        if kind=="rule" and self.rules:
            from .optimizer_rules import validate_rule
            validate_rule(action.get("rule"))
        elif kind not in ("adamw","sgd") or "rule" in action:
            raise ValueError("Unsupported optimizer or misplaced rule")
        context = self._context()
        encoded = [self.engine.encode(self.dataset[i],context) for i in ids]
        tokens = steps*sum(len(row[0]) for row in encoded)
        if tokens>self.token_budget-self.training_tokens:
            raise ValueError("Training token budget exceeded")
        # Reserve actual work; failure cannot refund compute. State is committed
        # only when the entire inner update succeeds.
        self.gradient_steps += steps
        if kind=="rule":
            self.rule_steps += steps
        self.gradient_examples += steps*len(ids)
        self.training_tokens += tokens
        for skill,bank in self.practice.items():
            self.practice_usage[skill] += steps*len(set(ids).intersection(bank))
        self.total_cost += steps*self.config.gradient_cost+tokens/1000*self.token_cost
        started = time.perf_counter()
        try:
            self.state = self.engine.train(self.state,encoded,steps,lr,kind,decay,**({"rule":action["rule"]} if kind=="rule" else {}))
            self.last_update = dict(self.state["diagnostics"])
            self.diagnostic_tokens += self.last_update.pop("diagnostic_tokens",0)
        finally:
            self.inner_seconds += time.perf_counter()-started

    def _apply(self,action):
        if not isinstance(action,dict) or action.get("op") not in self.config.allowed_ops:
            raise ValueError("Unknown or disabled LLM operation")
        op, changed = action["op"], False
        if op in adaptive_search.OPS:
            self.search.apply(self,action)
        elif op in research.OPS:
            self.research.apply(self,action)
        elif op == "synthesize":
            if set(action) != {"op","examples"} or not isinstance(action["examples"],list) or not action["examples"]:
                raise ValueError("synthesize requires a nonempty examples list")
            rows = [text_pair(row) for row in action["examples"]]
            if len(rows) > self.synthetic_budget-self.synthetic_examples:
                raise ValueError("Synthetic example budget exceeded")
            if any(len(p[k]) > self.max_chars for p in rows for k in ("input","output")):
                raise ValueError("Generated example exceeds character limit")
            if len({(p["input"],p["output"]) for p in rows}) != len(rows):
                raise ValueError("Duplicate generated examples in one action")
            for row in rows:
                self.engine.encode(row)  # validate before committing any examples
            self._validate_dataset(self.dataset+rows)
            self._append(rows,"synthetic")
            self.synthetic_examples += len(rows)
            self.total_cost += len(rows)*self.synthetic_cost
        elif op == "distill":
            if set(action)!={"op","ids"}:
                raise ValueError("distill requires exactly ids")
            ids=action["ids"]
            MetaSession._indices(ids,len(self.task.pool))
            if len(ids)>self.teacher_budget-self.teacher_calls or any(i in self.revealed or i in self.distilled for i in ids):
                raise ValueError("Teacher budget exceeded or pool ID already used")
            questions=[self.task.pool[i]["input"] for i in ids]
            source=self.teacher.context(self.task.source,[],"source")
            self.teacher_calls+=len(ids)
            self.total_cost+=len(ids)*self.teacher_cost
            self.distilled.update(ids)
            started=time.perf_counter()
            try:
                # Rollouts share deterministic inference only. Preserve batch shape
                # and order, and charge every branch the full logical cost.
                key=tuple(ids)
                answers=self._teacher_cache.get(key)
                if answers is None:
                    answers=self.teacher.generate_many(self.teacher.initial_state(),questions,source)
                    if len(self._teacher_cache)>=32:
                        self._teacher_cache.pop(next(iter(self._teacher_cache)))
                    self._teacher_cache[key]=answers
            finally:
                self.inner_seconds+=time.perf_counter()-started
            self.teacher_tokens+=sum(a["prompt_tokens"]+a["completion_tokens"] for a in answers)
            rows=[text_pair({"input":q,"output":a["answer"]}) for q,a in zip(questions,answers,strict=True)]
            for row in rows:
                if len(row["output"])>self.max_chars:
                    raise ValueError("Teacher answer exceeds character limit")
                self.engine.encode(row)
            self._validate_dataset(self.dataset+rows)
            self._append(rows,"teacher")
        elif op == "select":
            if set(action) != {"op","ids"}:
                raise ValueError("select requires exactly ids")
            MetaSession._indices(action["ids"],len(self.dataset))
            self.selected = list(action["ids"])
        elif op == "label":
            if set(action) != {"op","ids"}:
                raise ValueError("label requires exactly ids")
            ids = action["ids"]
            MetaSession._indices(ids,len(self.task.pool))
            if len(ids)>self.config.label_budget-self.labels_used or any(i in self.revealed for i in ids):
                raise ValueError("Label budget exceeded or label already revealed")
            self._validate_dataset(self.dataset+[self.task.pool[i] for i in ids])
            self._append([self.task.pool[i] for i in ids],"label")
            self.revealed.update(ids)
            self.labels_used += len(ids)
            self.total_cost += len(ids)*self.config.label_cost
        elif op == "context":
            if set(action)-{"op","mode","ids"} or action.get("mode") not in ("none","source","examples","source_examples"):
                raise ValueError("Invalid context action")
            mode, ids = action["mode"],action.get("ids",[])
            if mode in ("examples","source_examples"):
                MetaSession._indices(ids,len(self.dataset))
            elif ids:
                raise ValueError("This context mode takes no ids")
            context = self._context(mode,ids)
            if not self.closed_book:
                for row in self.task.feedback:
                    self.engine.encode(row,context)
            self.context_mode,self.context_ids,changed = mode,list(ids),True
        elif op == "train":
            self._train(action)
            changed=True
        elif op == "choose":
            self.choice.choose(self,action)
        elif op in ("reset","stop"):
            if set(action) != {"op"}:
                raise ValueError("stop/reset take no arguments")
            if op == "reset":
                self.state = self.engine.initial_state()
                self.last_update = {}
                self.context_mode,self.context_ids,changed = "none",[],True
            else:
                self.done = True
        else:
            raise ValueError("Unsupported operation")
        return changed

    def step(self,action):
        if self.done:
            raise RuntimeError("Episode ended")
        before,cost = self.feedback["score"],self.total_cost
        self.actions_used += 1
        self.total_cost += self.config.action_cost
        valid,error = True,None
        previous_state,previous_context,previous_ids = self.state,self.context_mode,list(self.context_ids)
        previous_update = copy.deepcopy(self.last_update)
        try:
            if self._apply(action):
                self.feedback = self._feedback()
                if self.research:
                    self.research.discard()
                if action.get("op") == "train":
                    self.last_update["feedback_score_delta"] = self.feedback["score"]-before
                    self.last_update["generalization_gap"] = self.feedback["content_loss"]-self.last_update["train_content_loss_after"]
        except (ValueError,TypeError,KeyError,OverflowError,FloatingPointError) as exc:
            self.state,self.context_mode,self.context_ids = previous_state,previous_context,previous_ids
            self.last_update = previous_update
            valid,error = False,str(exc)[:200]
            self.invalid_actions += 1
            self.total_cost += self.config.invalid_cost
        self.done = self.done or self.actions_used>=self.config.action_budget
        event = {"valid":valid,"error":error,"feedback":copy.deepcopy(self.feedback),"budgets":self.budgets(),
                 "reward":self.feedback["score"]-before-(self.total_cost-cost),"done":self.done}
        self.events.append(copy.deepcopy(event))
        self.history.append({"action":copy.deepcopy(action) if valid else {"op":"invalid"},
                             "feedback":copy.deepcopy(self.feedback),"total_cost":self.total_cost})
        return event

    def finish(self):
        self.done = True
        if self._result is None:
            exact = self.options.get("query_exact_match",False)
            started = time.perf_counter()
            measured_initial = exact not in self._initial_query_cache
            kwargs = {}
            if self.family=="knowledge_chain" and not self.options.get("tasks_path"):
                kwargs["groups"]=self._chain_groups(self.task.query)
            if measured_initial:
                self._initial_query_cache[exact] = self.engine.evaluate(self.engine.initial_state(),self.task.query,exact=exact,**kwargs)
            initial = self._initial_query_cache[exact]
            final = self.engine.evaluate(self.state,self.task.query,"" if self.closed_book else self._context(),exact=exact,**kwargs)
            query_seconds = time.perf_counter()-started
            retention = None
            retention_tokens = 0
            retention_seconds = 0.
            if self.task.retention:
                retention_started = time.perf_counter()
                # Baseline probes are cached only at the terminal boundary. They
                # never enter the action prompt, dataset, or inner optimizer.
                new_baseline = "initial" not in self._initial_retention_cache
                if new_baseline:
                    self._initial_retention_cache["initial"] = self.engine.evaluate(self.engine.initial_state(),self.task.retention)
                prior = self._initial_retention_cache["initial"]
                after = self.engine.evaluate(self.state,self.task.retention)
                retention = {"initial":prior,"final":after}
                retention_tokens = int(new_baseline)*prior["tokens"]+after["tokens"]
                retention_seconds = time.perf_counter()-retention_started
            self._result = {"initial_query":initial,"final_query":final,"query_gain":final["score"]-initial["score"],
                "meta_return":final["score"]-initial["score"]-self.total_cost,"cost":self.total_cost,
                "actions_used":self.actions_used,"gradient_steps":self.gradient_steps,"gradient_examples":self.gradient_examples,
                "labels_used":self.labels_used,"invalid_actions":self.invalid_actions,
                "feedback_evaluations":self.feedback_evaluations,"query_evaluations":1+int(measured_initial),
                "backend_usage":{"synthetic_examples":self.synthetic_examples,"training_tokens":self.training_tokens,
                    "diagnostic_tokens":self.diagnostic_tokens,
                    "retention_tokens":retention_tokens,
                    "retention_seconds":retention_seconds,
                    "feedback_tokens":self.feedback_tokens,"query_tokens":int(measured_initial)*initial["tokens"]+final["tokens"],
                    "query_generation_tokens":int(measured_initial)*initial.get("generation_tokens",0)+final.get("generation_tokens",0),
                    "inner_seconds":self.inner_seconds,"query_seconds":query_seconds},
                "context_mode":"none" if self.closed_book else self.context_mode,
                "training_context_mode":self.context_mode,"closed_book":self.closed_book,
                "student_fingerprint":self.engine.fingerprint}
            if self.search:
                self._result["search"]=self.search.report()
                self._result["backend_usage"]["proposal_cache_hits"]=self.search.cache_hits
            if self.choice:
                self._result["choice_metrics"]=self.choice.metrics()
            if self.research:
                self._result["backend_usage"].update(archive_reads=self.research.archive_reads,
                    experiments=self.research.experiments,
                    adoptions=self.research.adoptions,publications=len(self.research.findings),
                    correct_predictions=self.research.correct_predictions,prediction_ties=self.research.ties)
                if self.research.findings and self.config.split=="train":
                    self._result["train_findings"]=self.research.findings
                self.research.discard()
            if self.rules:
                self._result["backend_usage"]["rule_steps"]=self.rule_steps
            for skill,count in self.practice_usage.items():
                self._result["backend_usage"][f"practice_{skill}_examples"] = count
            if retention is not None:
                self._result["retention"] = retention
            if self.teacher:
                self._result["teacher_fingerprint"]=self.teacher.fingerprint
                self._result["backend_usage"].update(teacher_calls=self.teacher_calls,teacher_tokens=self.teacher_tokens)
        return copy.deepcopy(self._result)

    def export(self,path):
        """Export a usable PEFT adapter and its required inference context."""
        path = Path(path)
        path.mkdir(parents=True,exist_ok=True)
        self.engine.activate(self.state)
        self.engine.model.save_pretrained(path)
        self.engine.tokenizer.save_pretrained(path)
        (path/"adaptation.json").write_text(json.dumps({"student":self.options["student"],
            "student_fingerprint":self.engine.fingerprint,"context":"" if self.closed_book else self._context(),
            "context_mode":"none" if self.closed_book else self.context_mode,"closed_book":self.closed_book,
            "dataset":[] if self.closed_book else self.dataset,"selected_ids":[] if self.closed_book else self.selected,
            "task_id":self.task.task_id},indent=2)+"\n")
