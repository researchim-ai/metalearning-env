"""Select portable LoRA updates from train feedback, with disjoint audit cases."""
import math
from statistics import mean

from .backends import create_episode, episode_families
from .llm_baselines import llm_baseline
from .optimizer_rules import DEFAULT_RULE, LORA_REVISION, validate_rule
from .trials import TrialConfig, trial_observation


def recipes(lr):
    """Include both orders of the two EMAs and optional sign projection."""
    if type(lr) not in (int,float) or not 1e-6 <= lr <= .01:
        raise ValueError("Invalid rule learning rate")
    for beta in (.5,.9):
        momentum = {"op":"momentum","beta":beta}
        rms = {"op":"rms","beta":.99,"source":"gradient"}
        for order in ([momentum,rms],[rms,momentum]):
            for suffix in ([],[{"op":"sign"}]):
                yield {"lr":lr,"rule":order+suffix}
    yield {"lr":lr,"rule":DEFAULT_RULE}


def rule_policy(recipe):
    if not isinstance(recipe,dict) or set(recipe)!={"lr","rule"}:
        raise ValueError("Expected rule and lr")
    validate_rule(recipe["rule"])
    lr=recipe["lr"]
    if type(lr) not in (float,int) or not 1e-6<=lr<=.01:
        raise ValueError("Invalid rule learning rate")
    return llm_baseline("rule_lora",lr=lr,rule=recipe["rule"])


def _evaluate(prototype,policy):
    branch=prototype.clone()
    options=TrialConfig(episodes=1)
    while not branch.done:
        action=policy(trial_observation(branch,options,0,""))["action"]
        event=branch.step(action)
        if not event["valid"]:
            raise ValueError(f"Invalid search update: {event['error']}")
    if not branch.gradient_steps:
        raise ValueError("Search needs a positive training budget")
    before=branch.initial_feedback["content_loss"]
    gain=(before-branch.feedback["content_loss"])/max(before,.1)
    if not math.isfinite(gain):
        raise ValueError("Nonfinite search feedback")
    return gain,(branch.gradient_steps,branch.gradient_examples,branch.training_tokens)


def _measure(config,tasks,candidates,indices,phase,records=None):
    rows=[] if records is None else records
    for i,(seed,family) in enumerate(tasks):
        prototype=create_episode(config,seed,family)
        if records is None:
            base=llm_baseline("fixed_lora",lr=candidates[0]["lr"])
            value,(steps,examples,tokens)=_evaluate(prototype,base)
            rows.append({"phase":phase,"family":family,"seed":seed,"scenario_digest":prototype.fingerprint,
                         "steps_per_policy":steps,"examples_per_policy":examples,"tokens_per_policy":tokens,
                         "relative_feedback_gain":{"adamw":value}})
        row=rows[i]
        if row["scenario_digest"]!=prototype.fingerprint:
            raise ValueError("Training task or model changed during evolution")
        for k in indices:
            gain,budget=_evaluate(prototype,rule_policy(candidates[k]))
            if budget!=(row["steps_per_policy"],row["examples_per_policy"],row["tokens_per_policy"]):
                raise ValueError("Unmatched candidate budgets")
            row["relative_feedback_gain"][str(k)]=gain
    return rows


def _evolve(config,tasks,initial,generations,seed):
    from .rule_evolution import offspring
    candidates=list(initial)
    scores=[]
    history=[]
    records=None
    for generation in range(generations):
        edits=[]
        if generation:
            children=offspring(candidates,elites,6,seed+generation)
            for parent,edit,recipe in children:
                edits.append({"parent":parent,"edit":edit,"candidate":len(candidates)})
                candidates.append(recipe)
        indices=range(len(scores),len(candidates))
        records=_measure(config,tasks,candidates,indices,"fit",records)
        scores.extend(mean(row["relative_feedback_gain"][str(k)] for row in records) for k in indices)
        elites=sorted(range(len(scores)),key=scores.__getitem__,reverse=True)[:3]
        history.append({"generation":generation,"elites":elites,"edits":edits,"best":scores[elites[0]]})
    return {"candidates":candidates,"selected":elites[0],"recipe":candidates[elites[0]],
            "fit_gain":scores,"generations":history,"records":records,
            "student":config.backend_options["student"]}


def _tasks(config,families,cases,start,db):
    from .llm_tasks import sample_text_task
    tasks=[]
    ids=set()
    seed=start
    for _ in range(cases):
        family=families[len(tasks)%len(families)]
        for _ in range(128):
            task=sample_text_task(config,seed,family)
            seed+=1
            if task.task_id in ids or (db is not None and db.execute(
                    "SELECT 1 FROM used_tasks WHERE task_id=?",(task.task_id,)).fetchone()):
                continue
            ids.add(task.task_id)
            tasks.append((seed-1,family))
            break
        else:
            raise ValueError(f"Insufficient fresh train tasks for {family}")
    return tasks,ids,seed


def discover(config,cases=8,seed_start=2000000,lr=2e-4,*,generations=1,archive_path=None,ranks=None,seed_rules=()):
    from dataclasses import replace
    from .rule_evolution import archive, recall, remember
    from .student import clear_student_cache
    if config.backend!="llm_student" or config.split!="train" or not config.backend_options.get("optimizer_rules"):
        raise ValueError("Search requires llm_student train split with optimizer_rules enabled")
    families=episode_families(config)
    if not families or cases<2*len(families):
        raise ValueError("Need at least two cases per family for selection and audit")
    if type(generations) is not int or not 1<=generations<=32:
        raise ValueError("Use 1..32 generations")
    configs=[config]
    if ranks is not None:
        if not ranks or any(type(r) is not int or not 1<=r<=128 for r in ranks) or len(set(ranks))!=len(ranks):
            raise ValueError("Choose distinct adapter ranks in 1..128")
        student=config.backend_options["student"]
        scale=student.get("alpha",16)/student.get("rank",8)
        configs=[replace(config,backend_options={**config.backend_options,
                  "student":{**student,"rank":r,"alpha":r*scale}}) for r in ranks]
    initial=list(recipes(lr))
    base_count=len(initial)
    for recipe in seed_rules:
        rule_policy(recipe)
        if not any(c["rule"]==recipe["rule"] for c in initial):
            initial.append({"lr":lr,"rule":recipe["rule"]})
    cutoff=cases-max(1,cases//(3*len(families)))*len(families)
    with archive(archive_path) as db:
        start,recalled=recall(db,seed_start,initial)
        tasks,ids,next_seed=_tasks(config,families,cases,start,db)
        searches=[]
        for cfg in configs:
            if len(configs)>1:
                clear_student_cache()
            searches.append(_evolve(cfg,tasks[:cutoff],initial,generations,start))
        best=max(range(len(configs)),key=lambda i:max(searches[i]["fit_gain"]))
        report=searches[best]
        if best!=len(configs)-1:
            clear_student_cache()
        winner=report["selected"]
        audit=_measure(configs[best],tasks[cutoff:],report["candidates"],[winner],"audit")
        report["records"].extend(audit)
        total_steps=sum(sum(len(row["relative_feedback_gain"])*row["steps_per_policy"]
                            for row in search["records"]) for search in searches)
        report.update(base_count=base_count,total_gradient_steps=total_steps,revision=LORA_REVISION,split="train",seed_start=start,next_seed=next_seed,
                      recalled=recalled,rank_searches=[{k:v for k,v in s.items() if k in
                          ("student","candidates","fit_gain","generations","selected")} for s in searches],
                      audit_delta_vs_adamw=mean(row["relative_feedback_gain"][str(winner)]-
                                                row["relative_feedback_gain"]["adamw"] for row in audit))
        remember(db,report,ids)
        return report
