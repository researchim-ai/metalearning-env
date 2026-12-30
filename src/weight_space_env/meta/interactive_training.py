"""Sequential on-policy GRPO with LoRA, compact context and cross-episode returns."""
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import os
import hashlib
import time
from pathlib import Path

import torch

from . import research
from .backends import create_episode, episode_families
from .config import meta_config
from .curriculum import TaskCurriculum
from .interactive import LanguageSampler, clipped_loss, relative_advantages, token_logps
from .trials import run_trial, trial_config,INTERACTION_REVISION


def _save(accelerator, model, processor, optimizer, config, iteration, updates, output, curriculum=None, research_memory=None):
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        accelerator.unwrap_model(model).save_pretrained(path)
        processor.save_pretrained(path)
        research.save_memory(path,config,research_memory)
        torch.save({"research_memory":research_memory,"optimizer": optimizer.state_dict(), "iteration": iteration, "optimizer_steps": updates,
                    "world_size": accelerator.num_processes, "config": config,
                    "curriculum":curriculum.state_dict() if curriculum else None}, path/"interactive_state.pt")
        (path/"experiment.json").write_text(json.dumps({**config, "algorithm_version":"interactive-grpo-v2"}, indent=2))
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    torch.save(state, path/f"rng-rank{accelerator.process_index}.pt")
    accelerator.wait_for_everyone()


def train_interactive(config, stage="grpo", adapter=None, resume=None):
    from .transfer import validate_transfer
    validate_transfer(config,training=True,adapter=resume or adapter)
    cfg, options = meta_config(config), trial_config(config)
    if cfg.split != "train":
        raise ValueError("Interactive training requires split='train'")
    credit = config.get("credit_assignment", "trajectory")
    if credit not in ("trajectory","attempt_return_to_go"):
        raise ValueError("Invalid credit_assignment")
    validate_student_layout(config)
    if options.accuracy_weight and not cfg.backend_options.get("query_exact_match",False):
        raise ValueError("accuracy_weight requires backend_options.query_exact_match=true")
    config = student_runtime_config(config)
    if stage == "sft":
        return train_interactive_sft(config, adapter, resume)
    if config.get("scale_menu",False) and (cfg.backend!="llm_student" or cfg.action_budget!=3
            or not cfg.backend_options.get("search_init_scales") or config.get("visual_observations")
            or options.memory_chars or options.episodes!=1):
        raise ValueError("scale_menu requires one three-action text scale search without memory")
    retries = config.get("max_extra_groups",0)
    temperature = config.get("temperature",1.)
    retry_temperature = config.get("retry_temperature",temperature)
    if type(retries) is not int or retries<0:
        raise ValueError("max_extra_groups must be a nonnegative integer")
    if any(type(t) not in (int,float) or not 0<t<=10 for t in (temperature,retry_temperature)):
        raise ValueError("Interactive sampling temperature must be in (0,10]")
    if config.get("top_p",1.) != 1. or config.get("top_k",0) != 0:
        raise ValueError("On-policy interactive trainer requires top-p=1, top-k=0")
    require_quality=config.get("require_quality_spread",False)
    if type(require_quality)!=bool:
        raise ValueError("require_quality_spread must be boolean")
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from ..grpo import load_model
    torch.set_num_threads(config.get("cpu_threads", 1))
    accelerator = Accelerator(cpu=config.get("use_cpu", False),
        mixed_precision="bf16" if config.get("bf16", True) and not config.get("use_cpu", False) else "no")
    set_seed(config.get("seed", 42), device_specific=True)
    group = config.get("num_generations", 4)
    if group<2 or group % accelerator.num_processes:
        raise ValueError("num_generations must be >=2 and divisible by process count")
    local_group = group//accelerator.num_processes
    tasks_per_update = config.get("tasks_per_update",1)
    if type(tasks_per_update) is not int or tasks_per_update < 1:
        raise ValueError("tasks_per_update must be a positive integer")
    curriculum = TaskCurriculum(cfg,config.get("curriculum"),config.get("seed",42),episode_families(cfg))
    pilot_path = config.get("curriculum",{}).get("pilot_path")
    if pilot_path and not resume:
        from .pilot import seed_curriculum
        seed_curriculum(curriculum,pilot_path,config["student_runtime_identity"]["student"],options)
    model, processor = load_model(config, resume or adapter)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=config.get("learning_rate", 1e-6), weight_decay=0.)
    model, optimizer = accelerator.prepare(model, optimizer)
    notebook=research.initial_memory(cfg)
    start, updates = 0, 0
    if resume:
        state = torch.load(Path(resume)/"interactive_state.pt", map_location="cpu", weights_only=True)
        if state["world_size"] != accelerator.num_processes:
            raise ValueError("Resume requires the same distributed process count")
        for key in ("model", "meta_env", "trial", "num_generations", "lora_rank", "lora_alpha", "qlora", "policy_objective", "student_runtime_identity", "interaction_revision", "transfer_protocol", "tasks_per_update", "curriculum", "advantage_std_floor", "seed_start", "seed", "standardize_advantages", "clip_low", "clip_high", "beta"):
            if state["config"].get(key) != config.get(key):
                raise ValueError(f"Resume configuration changed: {key}")
        for key,default in (("temperature",1.),("retry_temperature",temperature),("max_extra_groups",0),
                            ("require_quality_spread",False),("scale_menu",False)):
            if state["config"].get(key,default)!=config.get(key,default):
                raise ValueError(f"Resume configuration changed: {key}")
        if state["config"].get("credit_assignment","trajectory") != credit:
            raise ValueError("Resume configuration changed: credit_assignment")
        optimizer.load_state_dict(state["optimizer"])
        for group_config in optimizer.param_groups:
            group_config["lr"]=config.get("learning_rate",1e-6)
        notebook=state.get("research_memory",notebook)
        start, updates = state["iteration"], state["optimizer_steps"]
        if state.get("curriculum"):
            curriculum.load_state_dict(state["curriculum"])
        else:
            curriculum.count = start*tasks_per_update
        rng = torch.load(Path(resume)/f"rng-rank{accelerator.process_index}.pt", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        if "cuda" in rng:
            torch.cuda.set_rng_state_all(rng["cuda"])
    output = Path(config.get("output_dir", "runs/interactive-meta"))
    output.mkdir(parents=True, exist_ok=True)
    iterations = config.get("max_steps", 200)
    if type(iterations) is not int or iterations<1 or iterations<start:
        raise ValueError("max_steps must be positive and not precede the checkpoint iteration")
    beta = config.get("beta", 0.)
    logs = []
    if accelerator.device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(accelerator.device)
    for iteration in range(start, iterations):
        started = time.perf_counter()
        model.eval()
        collected, groups, prototypes, all_returns = [], [], [], []
        pending_curriculum = []
        accepted = 0
        for task_index in range(tasks_per_update+retries):
            if accepted==tasks_per_update:
                break
            temp=temperature if task_index<tasks_per_update else retry_temperature
            # The curriculum counter is checkpointed and advances for rejected tasks too.
            seed = config.get("seed_start",0)+curriculum.count
            cell,family,task_cfg = curriculum.sample()
            prototype = create_episode(research.with_memory(task_cfg,notebook),seed,family)
            if cfg.backend=="llm_student":
                prototypes.append(dict(prototype.initialization_usage))
            samplers,results = [],[]
            for _ in range(local_group):
                sampler = LanguageSampler(accelerator.unwrap_model(model),processor,{**config,"temperature":temp},
                                          accelerator.device,autocast=accelerator.autocast)
                sampler.defer_logps = bool(retries or require_quality)
                results.append(run_trial(prototype,sampler,options,config.get("visual_observations",False)))
                samplers.append(sampler)
            targets = [r["return_to_go"] if credit=="attempt_return_to_go" else [r["meta_return"]]
                       for r in results]
            gathered = accelerator.gather(torch.tensor(targets,device=accelerator.device))
            returns = gathered[:,0]
            qualities = accelerator.gather(torch.tensor([r["weighted_utility_gain"]-r["weighted_retention_penalty"] for r in results],device=accelerator.device))
            # Compare the same attempt across all candidates, including other ranks.
            advantages = torch.stack([relative_advantages(column,config.get("standardize_advantages",False),
                config.get("advantage_std_floor",1e-4)) for column in gathered.unbind(1)],dim=1)
            offset = accelerator.process_index*local_group
            zero = bool((advantages.abs()<1e-8).all())
            no_quality = require_quality and bool(qualities.max()-qualities.min()<1e-8)
            skip = zero or no_quality
            accepted += int(not skip)
            groups.append({"temperature":temp,"accepted":not skip,
                "skip_reason":"zero_advantage" if zero else "no_quality_spread" if no_quality else None,
                "cell":cell,"family":family,"seed":seed,"mean_return":returns.mean().item(),
                "backend":prototype.config.backend,
                "credit_target_means":gathered.mean(0).tolist(),
                "credit_target_stds":gathered.std(0,unbiased=False).tolist(),
                "return_std":returns.std(unbiased=False).item(),"mean_quality_gain":qualities.mean().item(),
                "quality_std":qualities.std(unbiased=False).item(),"zero_advantage_group":zero,
                "gradient_budget":task_cfg.gradient_budget,"support_size":task_cfg.support_size})
            pending_curriculum.append((cell,qualities.tolist()))
            all_returns.append(returns)
            if skip:
                for sampler in samplers:
                    sampler.responses.clear()
            elif retries or require_quality:
                # The policy is still frozen in eval mode. Only replay useful groups.
                with torch.no_grad(), accelerator.autocast():
                    for sampler in samplers:
                        for response in sampler.responses:
                            if not response.old_logps.numel():
                                response.old_logps=token_logps(accelerator.unwrap_model(model),response,accelerator.device).cpu()
            collected.append((samplers,results,advantages[offset:offset+local_group],skip))
        # All trajectories above were collected before the policy changed. No old
        # trajectories are replayed across optimizer updates.
        for cell,quality in pending_curriculum:
            curriculum.observe(cell,quality)
        rollout_seconds = time.perf_counter()-started
        zero_group = all(g["zero_advantage_group"] for g in groups)
        divisor = accepted if retries or require_quality else tasks_per_update
        losses = []
        if accepted:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            work = []
            for samplers,results,local_adv,skip in collected:
                if skip:
                    continue
                for index,sampler in enumerate(samplers):
                    total = sum(r.completion.numel() for r in sampler.responses)
                    for response,step in zip(sampler.responses, results[index]["trajectory"], strict=True):
                        column = step["attempt"]-1 if credit=="attempt_return_to_go" else 0
                        work.append((response,local_adv[index,column],response.completion.numel()/total/local_group/divisor))
            # Exactly one final synchronized backward per rank, even when ranks
            # collect different numbers/lengths of assistant responses.
            for index,(response,advantage,weight) in enumerate(work):
                sync = nullcontext() if index==len(work)-1 else accelerator.no_sync(model)
                with sync:
                    reference = None
                    if beta:
                        unwrapped = accelerator.unwrap_model(model)
                        with torch.no_grad(),unwrapped.disable_adapter(),accelerator.autocast():
                            reference = token_logps(unwrapped,response,accelerator.device)
                    with accelerator.autocast():
                        current = token_logps(model,response,accelerator.device)
                        loss = clipped_loss(current,response.old_logps.to(accelerator.device),advantage,
                            config.get("clip_low",0.2),config.get("clip_high",0.28),reference,beta,
                            config.get("policy_objective","grpo"),config.get("importance_cap",2.))*weight
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite interactive policy loss")
                    accelerator.backward(loss)
                    losses.append(loss.detach())
            grad_norm=accelerator.clip_grad_norm_(model.parameters(),config.get("max_grad_norm",1.))
            if grad_norm is not None and not torch.isfinite(grad_norm):
                raise FloatingPointError("Nonfinite interactive gradient norm")
            optimizer.step()
            updates += 1
        samplers = [s for task in collected for s in task[0]]
        results = [r for task in collected for r in task[1]]
        if notebook is not None:
            notebook=research.merge_findings(notebook,results)
        returns = torch.cat(all_returns)
        usage = torch.tensor([sum(s.usage["completion_tokens"] for s in samplers),
            sum(s.usage["calls"] for s in samplers),sum(r["invalid_actions"] for r in results),
            sum(s.usage["truncated"] for s in samplers)],device=accelerator.device)
        usage = accelerator.gather(usage).view(accelerator.num_processes,-1).sum(0).tolist()
        learning = torch.tensor([sum(r["adaptation_gain"] for r in results)/len(results),
            sum(r["weighted_query_auc"] for r in results)/len(results),
            torch.cuda.max_memory_allocated(accelerator.device) if accelerator.device.type=="cuda" else 0.],
            device=accelerator.device,dtype=torch.float64)
        learning = accelerator.gather(learning).view(accelerator.num_processes,-1)
        record = {"iteration":iteration+1,"optimizer_steps":updates,"task":groups[0]["family"] if len(groups)==1 else "multi",
            "task_groups":groups,"tasks_per_update":tasks_per_update,
            "grad_norm":float(grad_norm) if accepted and grad_norm is not None else None,
            "scale_menu":config.get("scale_menu",False),
            "sampled_groups":len(groups),"accepted_groups":accepted,"extra_groups":len(groups)-tasks_per_update,
            "group_shortfall":tasks_per_update-accepted,"skipped_update":not accepted,
            "credit_assignment":credit,
            "policy_objective":config.get("policy_objective","grpo"),"mean_return":returns.mean().item(),
            "return_std":returns.std(unbiased=False).item(),"zero_advantage_group":zero_group,
            "zero_advantage_groups":sum(g["zero_advantage_group"] for g in groups),"completion_tokens":usage[0],"model_calls":usage[1],
            "invalid_actions":usage[2],"truncated_responses":usage[3],"adaptation_gain":learning[:,0].mean().item(),
            "weighted_query_auc":learning[:,1].mean().item(),"peak_allocated_bytes":learning[:,2].max().item(),
            "local_loss":sum(x.item() for x in losses),"rollout_seconds":rollout_seconds,
            "iteration_seconds":time.perf_counter()-started,
            "curriculum_probabilities":dict(zip((c["name"] for c in curriculum.cells),curriculum.probabilities()))}
        if notebook is not None:
            record["research_memory_size"]=len(notebook)
        record["local_backend_usage"] = {key:sum(r["backend_usage"].get(key,0) for r in results)
            for key in {k for r in results for k in r["backend_usage"]}}
        if cfg.backend == "llm_student":
            record["student_usage"] = {key:sum(r["backend_usage"].get(key,0) for r in results)
                for key in {k for r in results for k in r["backend_usage"]}}
            record["student_fingerprint"] = prototype.engine.fingerprint
            record["student_initialization_usage"] = {key:sum(p.get(key,0) for p in prototypes)
                for key in set().union(*prototypes)}
        if accelerator.is_main_process:
            print(json.dumps(record),flush=True)
            with (output/"interactive_metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record)+"\n")
        logs.append(record)
        if (iteration+1)%config.get("save_steps",25)==0:
            _save(accelerator,model,processor,optimizer,config,iteration+1,updates,output/f"checkpoint-{iteration+1}",curriculum,notebook)
    _save(accelerator,model,processor,optimizer,config,iterations,updates,output,curriculum,notebook)
    return {"model":model,"metrics":logs,"optimizer_steps":updates,"curriculum":curriculum.state_dict()}


def interactive_sft_rows(cfg, options, count, seed_start=0, visual=False, curriculum_settings=None,recovery_fraction=0.):
    """Format/behavior warm start. Teacher uses feedback only; no query calls."""
    from .teachers import teacher_plan
    from .trials import trial_messages, trial_observation, update_memory
    from .reward import episode_images
    from ..language import rounded
    from .tasks import rng
    if not 0 <= recovery_fraction <= 1:
        raise ValueError("sft_recovery_fraction must be in [0,1]")
    scheduler = TaskCurriculum(cfg,{**(curriculum_settings or {}),"enabled":False},seed_start,episode_families(cfg))
    notebook=research.initial_memory(cfg)
    for seed in range(seed_start, seed_start+count):
        _,family,task_cfg = scheduler.sample()
        prototype = create_episode(research.with_memory(task_cfg,notebook),seed,family)
        from .trials import episode_trial_config
        actual_options = episode_trial_config(options,prototype)
        memory = ""
        prior=[]
        for attempt in range(actual_options.episodes):
            if actual_options.memory_mode == "within_attempt":
                memory = ""
            episode = prototype.clone()
            if episode.config.backend == "repair_lab":
                getattr(episode,"inner",episode).checkpoints_enabled = actual_options.checkpoint_mode == "enabled"
            if episode.config.backend == "continual_harness":
                getattr(episode,"inner",episode).replay_enabled = actual_options.replay_mode == "enabled"
            if episode.config.backend in ("harness","continual_harness"):
                getattr(episode,"inner",episode).adaptation_mode = actual_options.adaptation_mode
                getattr(episode,"inner",episode).train_selection_mode = actual_options.train_selection_mode
                getattr(episode,"inner",episode).checkpoints_enabled = actual_options.checkpoint_mode == "enabled"
            if episode.config.backend == "stream_memory" and actual_options.storage_mode == "disabled":
                target = getattr(episode, "inner", episode)
                target.storage_enabled = False
            if (episode.config.backend == "llm_student" and "train" in episode.config.allowed_ops and episode.config.gradient_budget
                    and episode.config.action_budget > 1 and torch.rand((),generator=rng(seed,cfg.split,f"recovery:{attempt}")).item()<recovery_fraction):
                # Visit a perturbed state, then supervise only the corrective policy.
                # The exploratory prefix is NOT emitted as an imitation target.
                episode.step({"op":"train","steps":1,"lr":episode.config.backend_options.get("recovery_lr",0.01)})
            agent_teacher = None
            if getattr(episode,"search",None):
                from .llm_baselines import llm_baseline
                agent_teacher=llm_baseline("adaptive_search")
                plan=[None]*episode.config.action_budget
            elif getattr(episode,"choice",None):
                from .llm_baselines import llm_baseline
                episode.choice.mode=actual_options.choice_mode
                agent_teacher=llm_baseline("lower_loss")
                plan=[None]
            elif getattr(episode,"research",None):
                from .llm_baselines import llm_baseline
                episode.research.configure(actual_options,prior)
                agent_teacher=llm_baseline("explore_lora")
                plan=[None]*(episode.config.action_budget-episode.actions_used)
            elif episode.config.backend == "repair_lab":
                from .repair_lab import repair_policy
                agent_teacher = repair_policy
                plan = [None]*(episode.config.action_budget-episode.actions_used)
            elif episode.config.backend == "stream_memory":
                from .stream_memory import memory_policy
                agent_teacher = memory_policy
                plan = [None]*(episode.config.action_budget-episode.actions_used)
            elif episode.config.backend == "agent":
                from .agent_baselines import agent_policy
                agent_teacher = agent_policy()
                plan = [None]*(episode.config.action_budget-episode.actions_used)
            else:
                plan = teacher_plan(episode)["plan"] or [{"op":"stop"}]
            for action in plan:
                observation = trial_observation(episode, actual_options, attempt, memory)
                if agent_teacher:
                    reply = agent_teacher(observation)
                    action = reply["action"]
                evidence = {"score_before":observation["feedback"]["score"], "action":action.get("op"),
                            "lr":action.get("lr"), "attempt":attempt+1}
                if observation["recent_history"]:
                    evidence["previous_action"] = observation["recent_history"][-1].get("action",{})
                if "diagnostics" in observation:
                    evidence["observed_change"] = observation["diagnostics"].get("feedback_score_delta")
                proposed = json.dumps(rounded(evidence), separators=(",", ":"))[:actual_options.memory_chars]
                if agent_teacher:
                    proposed = reply["memory"]
                row = {"prompt":trial_messages(observation), "completion":[{"role":"assistant", "content":
                    json.dumps({"action":action,"memory":proposed}, separators=(",", ":"))}]}
                if visual:
                    row["images"] = episode_images(episode)
                yield row
                search=getattr(episode,"search",None)
                if (search and search.pair_sft and search.mode=="live" and len(search.rows)==2
                        and action["op"]=="propose" and observation["last_gain"]!="+0"):
                    # Hypothetical sign reversal for the next proposal only. No fake rollout or reward.
                    other=trial_observation(episode,replace(actual_options,search_mode="flip_probe"),attempt,memory)
                    search.mode="live"
                    alternative=agent_teacher(other)
                    if alternative["action"]!=action and other["candidates"][1]["loss"]>=0:
                        yield {**row,"prompt":trial_messages(other),"completion":[{"role":"assistant",
                            "content":json.dumps(alternative,separators=(",",":"))}]}
                choice=getattr(episode,"choice",None)
                if choice and choice.mirror and actual_options.feedback_mode=="live" and choice.mode=="live" and choice.losses[0]!=choice.losses[1]:
                    # Same student checkpoints and feedback, opposite presentation order.
                    mirrored=episode.clone()
                    mirrored.choice.mode="reverse_slots"
                    other=trial_observation(mirrored,actual_options,attempt,memory)
                    yield {**row,"prompt":trial_messages(other),"completion":[{"role":"assistant",
                        "content":json.dumps(agent_teacher(other),separators=(",",":"))}]}
                event=episode.step(action)
                public_event = event if actual_options.feedback_mode == "live" else {**event,"feedback":episode.initial_feedback}
                memory=update_memory(actual_options,proposed,action,public_event,observation,attempt)
                if episode.done:
                    break
            if getattr(episode,"research",None):
                prior.extend(episode.research.findings)
        if notebook is not None and prior and task_cfg.split=="train":
            notebook=research.merge_findings(notebook,[{"episodes":[{"train_findings":prior}]}])


def train_interactive_sft(config, adapter=None, resume=None):
    from datasets import Dataset
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer
    from trl.data_utils import prepare_multimodal_messages
    from ..grpo import load_model, prompt_length
    cfg, options = meta_config(config), trial_config(config)
    validate_student_layout(config)
    config = student_runtime_config(config)
    torch.set_num_threads(config.get("cpu_threads", 1))
    set_seed(config.get("seed",42))
    model, processor = load_model(config, adapter)
    tokenizer = getattr(processor,"tokenizer",processor)
    rows = cached_sft_rows(config,cfg,options)
    limit, completion_limit = config.get("max_prompt_tokens",4096), config.get("max_completion_length",192)
    for row in rows:
        if prompt_length(processor,row,config.get("enable_thinking",False))>limit:
            raise ValueError("Interactive SFT prompt exceeds context budget")
        prompt = prepare_multimodal_messages(row["prompt"],row["images"]) if "images" in row else row["prompt"]
        row["prompt"] = processor.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True,
                                                     enable_thinking=config.get("enable_thinking",False))
        row["completion"] = row["completion"][0]["content"]+tokenizer.eos_token
        if len(tokenizer(row["completion"],add_special_tokens=False)["input_ids"])>completion_limit:
            raise ValueError("Interactive teacher response exceeds completion budget")
    output = config.get("output_dir","runs/interactive-sft")
    args = SFTConfig(output_dir=output, max_steps=config.get("max_steps",100),
        learning_rate=config.get("sft_learning_rate",1e-4), per_device_train_batch_size=config.get("per_device_batch_size",1),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps",4), bf16=config.get("bf16",True),
        use_cpu=config.get("use_cpu",False), gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False}, ddp_find_unused_parameters=False,
        max_length=None if config.get("multimodal_model") else limit+completion_limit,
        completion_only_loss=True, packing=False, report_to="none",logging_steps=1,
        save_steps=config.get("save_steps",25), save_total_limit=2)
    reserve_student_gpu(args,cfg)
    trainer = SFTTrainer(model=model,args=args,train_dataset=Dataset.from_list(rows),processing_class=processor)
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(output)
    if trainer.accelerator.is_main_process:
        processor.save_pretrained(output)
        Path(output,"experiment.json").write_text(json.dumps({**config,"stage":"interactive-sft"},indent=2))
    return trainer


def cached_sft_rows(config,cfg,options):
    """Reusable text-only demonstrations, bound to tasks, student, and teacher settings."""
    cache = config.get("sft_cache")
    signature = {"meta_env":asdict(cfg),"trial":asdict(options),"count":config.get("dataset_size",256),
        "seed_start":config.get("sft_seed_start",config.get("seed_start",0)),"curriculum":config.get("curriculum"),
        "recovery":config.get("sft_recovery_fraction",0.),"student":config.get("student_runtime_identity"),
        "version":"interactive-demonstrations-v3-mixed","interaction_revision":config.get("interaction_revision")}
    digest = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    if cache and config.get("visual_observations",False):
        raise ValueError("sft_cache currently supports text-only demonstrations")
    if cache and Path(cache).exists():
        payload = json.loads(Path(cache).read_text())
        if payload.get("signature") != digest or not payload.get("rows"):
            raise ValueError("SFT cache configuration changed; use a new sft_cache path")
        return payload["rows"]
    rows = list(interactive_sft_rows(cfg,options,signature["count"],signature["seed_start"],
        config.get("visual_observations",False),config.get("curriculum"),signature["recovery"]))
    if not rows:
        raise ValueError("Interactive SFT produced no demonstrations")
    if cache:
        path = Path(cache)
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary = path.with_name(path.name+f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps({"signature":digest,"rows":rows}))
        temporary.replace(path)
    return rows


def reserve_student_gpu(args,cfg):
    """Trainer counts every visible GPU and would replicate the controller onto the student."""
    from .mixture import backend_configs
    if args.n_gpu>1 and any(child.backend in ("llm_student","harness","continual_harness")
                          and torch.device(child.backend_options["student"].get("device","cpu")).type=="cuda"
                          for child in backend_configs(cfg).values()):
        # Same override as Transformers Trainer uses for model-parallel layouts.
        args._n_gpu=1


def validate_student_layout(config):
    """Reserve the student GPU even when it is nested inside a task mixture."""
    from .mixture import backend_configs
    children = backend_configs(meta_config(config))
    learners = [cfg for cfg in children.values() if cfg.backend in ("llm_student", "harness", "continual_harness")]
    if not learners:
        return
    if int(os.environ.get("WORLD_SIZE","1")) != 1:
        raise ValueError("llm_student uses one controller process; GPU0=controller, GPU1=student. Use scripts/train_student_3090.sh, not the DDP launcher.")
    for cfg in learners:
        device = cfg.backend_options.get("student",{}).get("device","cpu")
        if not config.get("use_cpu",False) and torch.cuda.is_available():
            student_device = torch.device(device)
            if student_device.type == "cuda" and (student_device.index or 0) == torch.cuda.current_device():
                raise ValueError("Reserve a separate GPU for the student or explicitly use student device=cpu")


def student_runtime_config(config):
    """Bind caches/checkpoints to every configured backend and interaction contract."""
    from .mixture import backend_configs,REVISION as MIXTURE_REVISION
    cfg = meta_config(config)
    result = {**config,"interaction_revision":INTERACTION_REVISION}
    identities = {}
    for name,child in backend_configs(cfg).items():
        if child.backend == "repair_lab":
            from .repair_lab import REVISION
            from .optimizer_rules import REVISION as RULE_REVISION
            identities[name] = {"repair_revision":REVISION,"optimizer_rules_revision":RULE_REVISION}
        elif child.backend == "supervised" and child.backend_options.get("optimizer_rules"):
            from .optimizer_rules import REVISION
            identities[name] = {"optimizer_rules_revision":REVISION}
        elif child.backend == "inner_rl":
            from .inner_rl import REVISION
            identities[name] = {"inner_rl_revision":REVISION}
        elif child.backend == "stream_memory":
            from .stream_memory import REVISION
            identities[name] = {"stream_memory_revision":REVISION}
        elif child.backend == "agent":
            from .agent_tasks import REVISION
            identities[name] = {"agent_revision":REVISION}
        elif child.backend in ("llm_student", "harness", "continual_harness"):
            from .student import student_engine
            from .llm_tasks import TEXT_TASK_REVISION
            torch.set_num_threads(config.get("cpu_threads",1))
            identity = {"student":student_engine(child.backend_options["student"]).fingerprint,"task_revision":TEXT_TASK_REVISION}
            if child.backend=="llm_student" and "propose" in child.allowed_ops:
                from .adaptive_search import REVISION
                identity["search_revision"]=REVISION
            if child.backend=="llm_student" and "choose" in child.allowed_ops:
                from .blind_choice import REVISION
                identity["choice_revision"]=REVISION
            if child.backend=="llm_student" and "experiment" in child.allowed_ops:
                identity["research_revision"]=research.REVISION
            if child.backend=="llm_student" and child.backend_options.get("optimizer_rules"):
                from .optimizer_rules import LORA_REVISION
                identity["optimizer_rules_revision"]=LORA_REVISION
            if child.backend=="llm_student" and "distill" in child.allowed_ops:
                from .student import distillation_teacher
                identity["distillation_teacher"]=distillation_teacher(child.backend_options).fingerprint
                identity["distillation_revision"]="sequence-kd-v1"
            if child.backend_options.get("closed_book") or "knowledge_chain" in child.families:
                identity["compilation_revision"]="knowledge-compilation-v1"
            if child.backend_options.get("tasks_path"):
                identity["task_file_sha256"] = hashlib.sha256(Path(child.backend_options["tasks_path"]).read_bytes()).hexdigest()
            if child.backend == "continual_harness":
                from .continual import REVISION
                identity["continual_revision"] = REVISION
            if child.backend in ("harness","continual_harness"):
                from .harness import REVISION
                identity["harness_revision"] = REVISION
            identities[name] = identity
    pilot = config.get("curriculum",{}).get("pilot_path")
    if pilot and cfg.backend != "llm_student":
        raise ValueError("Pilot calibration currently applies to the dedicated llm_student recipe, not other backends")
    if cfg.backend == "mixture":
        result["student_runtime_identity"] = {"mixture_revision":MIXTURE_REVISION,"children":identities}
    elif cfg.backend in identities:
        identity = identities[cfg.backend]
        if pilot:
            identity["pilot_sha256"] = hashlib.sha256(Path(pilot).read_bytes()).hexdigest()
        result["student_runtime_identity"] = identity
    return result
