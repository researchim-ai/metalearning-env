"""One shared frozen LM with CPU episode-local LoRA/optimizer states.

Inner updates never enter the controller's autograd graph. Loading/switching an
episode copies only adapters; neither clone() nor a candidate loads another LM.
"""
from contextlib import nullcontext
import copy
from functools import lru_cache
import hashlib
import inspect
import json
from pathlib import Path

import torch
import torch.nn.functional as F


STUDENT_RUNTIME_REVISION = "student-v2-batched-generation"

def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k,v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


class StudentEngine:
    def __init__(self, options):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training
        self.options = options
        self.device = torch.device(options.get("device", "cpu"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Student requires CUDA; choose device=cpu for an offline smoke test")
        if self.device.type == "cuda" and (self.device.index or 0) >= torch.cuda.device_count():
            raise ValueError("Student CUDA index is not visible; expose both GPUs for the two-GPU recipe")
        self.dtype = torch.bfloat16 if options.get("bf16", self.device.type == "cuda") else torch.float32
        self.max_length = options.get("max_length", 512)
        self.context_limit = options.get("context_tokens", 256)
        self.batch_size = options.get("batch_size", 2)
        for key, value, low in (("max_length", self.max_length, 16), ("context_tokens", self.context_limit, 0),
                                ("batch_size", self.batch_size, 1)):
            if type(value) is not int or value < low:
                raise ValueError(f"Invalid student {key}")
        self.tokenizer = AutoTokenizer.from_pretrained(options["model"], revision=options.get("revision"))
        if self.tokenizer.eos_token_id is None:
            raise ValueError("Student tokenizer requires an EOS token")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = dict(dtype=self.dtype, attn_implementation=options.get("attention", "sdpa"), revision=options.get("revision"))
        if options.get("qlora", False):
            if self.device.type != "cuda":
                raise ValueError("Student QLoRA requires CUDA")
            kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=self.dtype), device_map={"":str(self.device)})
        # Adapter initialization must not perturb the controller's sampling RNG.
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(options.get("seed", 17))
            model = AutoModelForCausalLM.from_pretrained(options["model"], **kwargs)
            if options.get("qlora", False):
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant":False})
            model = get_peft_model(model, LoraConfig(r=options.get("rank",8), lora_alpha=options.get("alpha",16),
                target_modules=options.get("target_modules","all-linear"), lora_dropout=0., bias="none", task_type="CAUSAL_LM"))
        self.model = model if options.get("qlora",False) else model.to(self.device)
        self.keep_logits = "logits_to_keep" in inspect.signature(self.model.get_base_model().forward).parameters
        self.model.config.use_cache = False
        if options.get("gradient_checkpointing",True):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.
        self.initial = cpu_tree(get_peft_model_state_dict(self.model))
        digest = hashlib.sha256(json.dumps({k:v for k,v in options.items() if k != "device"},sort_keys=True).encode())
        digest.update(STUDENT_RUNTIME_REVISION.encode())
        digest.update(str(getattr(self.model.config,"_commit_hash",None)).encode())
        local = Path(options["model"])
        if local.is_dir():
            # Once per engine: changing local base weights/tokenizer invalidates comparisons.
            for path in sorted(p for p in local.iterdir() if p.is_file() and p.suffix in (".json",".safetensors",".bin",".jinja")):
                digest.update(path.name.encode())
                with path.open("rb") as stream:
                    for block in iter(lambda:stream.read(1024*1024),b""):
                        digest.update(block)
        for name,tensor in sorted(self.initial.items()):
            digest.update(name.encode())
            digest.update(tensor.float().numpy().tobytes())
        self.fingerprint = digest.hexdigest()
        self.model.eval()

    def initial_state(self):
        return {"adapter":cpu_tree(self.initial), "optimizer":None, "optimizer_kind":None}

    def activate(self,state):
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.model,state["adapter"])

    def _autocast(self):
        return torch.autocast("cuda",dtype=self.dtype) if self.device.type == "cuda" and self.dtype != torch.float32 else nullcontext()

    def prompt(self, question, context):
        user = (context+"\n\n" if context else "")+question
        messages = [{"role":"system","content":"Answer the question concisely. Output only the answer."},
                    {"role":"user","content":user}]
        if self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return "Answer concisely.\nUser: "+user+"\nAssistant: "

    def encode(self,row,context=""):
        prompt = self.tokenizer(self.prompt(row["input"],context),add_special_tokens=False)["input_ids"]
        answer = self.tokenizer(row["output"],add_special_tokens=False)["input_ids"]+[self.tokenizer.eos_token_id]
        if not prompt or len(prompt)+len(answer) > self.max_length:
            raise ValueError("Student example exceeds max_length; shorten text/context (no silent truncation)")
        return prompt+answer, [-100]*len(prompt)+answer, len(prompt)

    def context(self, source, examples, mode):
        text = "\n".join(p["input"]+"\nAnswer: "+p["output"] for p in examples)
        value = {"none":"", "examples":text, "source":source,
                 "source_examples":source+"\n\n"+text}[mode]
        if len(self.tokenizer(value,add_special_tokens=False)["input_ids"]) > self.context_limit:
            raise ValueError("Student context exceeds context_tokens; select fewer examples")
        return value

    def _batch(self, rows):
        length = max(len(row[0]) for row in rows)
        inputs = torch.full((len(rows),length),self.tokenizer.pad_token_id,dtype=torch.long,device=self.device)
        labels = torch.full_like(inputs,-100)
        mask = torch.zeros_like(inputs)
        for i,(ids,targets,_) in enumerate(rows):
            inputs[i,:len(ids)] = torch.tensor(ids,device=self.device)
            labels[i,:len(ids)] = torch.tensor(targets,device=self.device)
            mask[i,:len(ids)] = 1
        return dict(input_ids=inputs,attention_mask=mask,labels=labels,use_cache=False)

    def _losses(self, batch, return_content=False):
        # Teacher forcing supervises answers only, never source/prompt/padding.
        labels = batch.pop("labels")
        start = 0
        if self.keep_logits:
            # Only the suffix from the earliest answer needs vocabulary logits.
            # Hidden-state computation still covers the complete causal prompt.
            start = (labels != -100).any(0).nonzero()[0].item()-1
            batch["logits_to_keep"] = labels.shape[1]-start
        labels = labels[:,start+1:]
        logits = self.model(**batch).logits[:,:-1].float()
        losses = F.cross_entropy(logits.reshape(-1,logits.shape[-1]),labels.reshape(-1),reduction="none",ignore_index=-100).view_as(labels)
        mask = labels != -100
        count = mask.sum(1)
        full = losses.sum(1)/count.clamp_min(1)
        if not return_content:
            return full
        if (count <= 1).any():
            raise ValueError("Student answer requires at least one content token before EOS")
        last = torch.where(mask,torch.arange(labels.shape[1],device=labels.device),-1).amax(1)
        eos_loss = losses.gather(1,last[:,None]).squeeze(1)
        return full,(losses.sum(1)-eos_loss)/(count-1)

    @torch.no_grad()
    def generate(self,state,question,context=""):
        return self.generate_many(state,[question],context)[0]

    @torch.no_grad()
    def generate_many(self,state,questions,context=""):
        """Greedy generation with left padding and per-example EOS accounting."""
        from transformers import GenerationConfig
        if not questions:
            return []
        new_tokens = self.options.get("max_answer_tokens",16)
        if type(new_tokens) is not int or new_tokens < 1:
            raise ValueError("max_answer_tokens must be positive")
        batch_size = self.options.get("generation_batch_size",self.batch_size)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("generation_batch_size must be positive")
        prompts=[self.tokenizer(self.prompt(q,context),add_special_tokens=False)["input_ids"] for q in questions]
        if any(not ids or len(ids)+new_tokens > self.max_length for ids in prompts):
            raise ValueError("Student generation exceeds max_length")
        self.activate(state)
        self.model.eval()
        generation = GenerationConfig(do_sample=False,max_new_tokens=new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,eos_token_id=self.tokenizer.eos_token_id,use_cache=True)
        results=[]
        for start in range(0,len(prompts),batch_size):
            batch=prompts[start:start+batch_size]
            width=max(map(len,batch))
            ids=torch.full((len(batch),width),self.tokenizer.pad_token_id,dtype=torch.long,device=self.device)
            mask=torch.zeros_like(ids)
            for index,prompt in enumerate(batch):
                ids[index,-len(prompt):]=torch.tensor(prompt,device=self.device)
                mask[index,-len(prompt):]=1
            with self._autocast():
                outputs=self.model.generate(input_ids=ids,attention_mask=mask,generation_config=generation)
            for index,prompt in enumerate(batch):
                completion=outputs[index,width:]
                eos=(completion==self.tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                if eos.numel():
                    completion=completion[:int(eos[0])+1]
                results.append({"answer":self.tokenizer.decode(completion,skip_special_tokens=True).strip(),
                    "prompt_tokens":len(prompt),"completion_tokens":completion.numel()})
        return results

    @torch.no_grad()
    def evaluate(self,state,rows,context="",exact=False,*,groups=None):
        self.activate(state)
        self.model.eval()
        encoded = [self.encode(row,context) for row in rows]
        losses, content_losses, correct, generated_tokens = [], [], [], 0
        for start in range(0,len(rows),self.batch_size):
            with self._autocast():
                full,content = self._losses(self._batch(encoded[start:start+self.batch_size]),return_content=True)
                losses.extend(full.cpu().tolist())
                content_losses.extend(content.cpu().tolist())
        if exact:
            outputs=self.generate_many(state,[row["input"] for row in rows],context)
            for row,output in zip(rows,outputs):
                correct.append(float(output["answer"] == row["output"].strip()))
                generated_tokens += output["completion_tokens"]
        values = torch.tensor(losses,dtype=torch.float64)
        result = {"loss":values.mean().item(), "score":(-values).exp().mean().item(),
                  "content_loss":sum(content_losses)/len(content_losses),
                  "content_score":torch.tensor(content_losses,dtype=torch.float64).neg().exp().mean().item(),
                  "tokens":sum(len(p[0]) for p in encoded), "examples":len(rows)}
        if correct:
            result["exact_match"] = sum(correct)/len(correct)
            result["generation_tokens"] = generated_tokens
        if not torch.isfinite(values).all():
            raise FloatingPointError("Nonfinite student evaluation")
        if groups is not None:
            if len(groups)!=len(rows):
                raise ValueError("One evaluation group required per example")
            result["groups"]={}
            for name in sorted(set(groups)):
                ids=[i for i,g in enumerate(groups) if g==name]
                metrics={"examples":len(ids),"score":(-values[ids]).exp().mean().item(),
                         "content_loss":sum(content_losses[i] for i in ids)/len(ids)}
                if correct:
                    metrics["exact_match"]=sum(correct[i] for i in ids)/len(ids)
                result["groups"][name]=metrics
        return result

    def train(self,state,encoded,steps,lr,kind,weight_decay,rule=None):
        from peft import get_peft_model_state_dict
        self.activate(state)
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        saved = state["optimizer"] if state["optimizer_kind"] == kind else None
        if kind == "rule":
            from .optimizer_rules import adapter_step, validate_rule
            validate_rule(rule)
            # transform replaces tensors out of place, so CPU snapshots stay immutable.
            moments = {k:tuple(t.to(self.device) for t in pair) for k,pair in (saved or {}).items()}
        else:
            cls = {"adamw":torch.optim.AdamW,"sgd":torch.optim.SGD}[kind]
            optimizer = cls(parameters,lr=lr,weight_decay=weight_decay)
            if saved is not None:
                optimizer.load_state_dict(copy.deepcopy(saved))
                for group in optimizer.param_groups:
                    group.update(lr=lr,weight_decay=weight_decay)
        self.model.train()
        train_before = None
        try:
            with torch.enable_grad():
                for step in range(steps):
                    self.model.zero_grad(set_to_none=True)
                    epoch_loss = 0.
                    # One logical step covers the chosen dataset; replay microbatches
                    # have the same mean-per-example objective regardless of length.
                    for start in range(0,len(encoded),self.batch_size):
                        with self._autocast():
                            losses = self._losses(self._batch(encoded[start:start+self.batch_size]))
                            loss = losses.sum()/len(encoded)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Nonfinite student loss")
                        epoch_loss += loss.detach().item()
                        loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(parameters,1.)
                    if not torch.isfinite(norm):
                        raise FloatingPointError("Nonfinite student gradient")
                    if kind=="rule":
                        adapter_step(parameters,rule,moments,lr,weight_decay)
                    else:
                        optimizer.step()
                    if step == 0:
                        train_before = epoch_loss
            adapter = cpu_tree(get_peft_model_state_dict(self.model))
            if not all(torch.isfinite(t).all() for t in adapter.values()):
                raise FloatingPointError("Nonfinite student adapter")
            self.model.eval()
            train_after,content_after = 0.,0.
            with torch.no_grad(),self._autocast():
                for start in range(0,len(encoded),self.batch_size):
                    full,content = self._losses(self._batch(encoded[start:start+self.batch_size]),return_content=True)
                    train_after += full.sum().item()/len(encoded)
                    content_after += content.sum().item()/len(encoded)
            delta = sum((adapter[name].float()-state["adapter"][name].float()).square().sum().item() for name in adapter)**0.5
            diagnostics = {"train_loss_before":train_before,"train_loss_after":train_after,
                "train_content_loss_after":content_after,"gradient_norm_before_clip":norm.item(),"adapter_update_norm":delta,
                "diagnostic_tokens":sum(len(row[0]) for row in encoded),"lr":lr,"optimizer":kind}
            if kind=="rule":
                diagnostics["rule"]=copy.deepcopy(rule)
            return {"adapter":adapter,"optimizer":cpu_tree(moments if kind=="rule" else optimizer.state_dict()),"optimizer_kind":kind,"diagnostics":diagnostics}
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.eval()


@lru_cache(maxsize=1)
def _engine(key):
    return StudentEngine(json.loads(key))


def student_engine(options):
    return _engine(json.dumps(options,sort_keys=True))


@lru_cache(maxsize=1)
def _teacher_engine(key):
    # Separate cache avoids evicting the active learner on each teacher call.
    return StudentEngine(json.loads(key))


def distillation_teacher(options):
    if "teacher" not in options:
        return student_engine(options["student"])
    spec = options["teacher"]
    if not isinstance(spec,dict) or not spec.get("model"):
        raise ValueError("teacher must specify a model")
    spec = {"device":options["student"].get("device","cpu"),"gradient_checkpointing":False,**spec}
    if torch.device(spec["device"]) != torch.device(options["student"].get("device","cpu")):
        raise ValueError("Use the student device for the distillation teacher")
    return _teacher_engine(json.dumps(spec,sort_keys=True))


def clear_student_cache():
    _engine.cache_clear()
    _teacher_engine.cache_clear()
