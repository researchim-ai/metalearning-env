"""Feedback-conditioned, cross-episode adaptation with task-scoped fast memory.

Mechanisms inspired by ORBIT/LaMer and fast/slow contextual adaptation. This is
an adaptation to our support/query model-editing tasks, not a paper reproduction.
"""
from dataclasses import asdict, dataclass,replace
import copy
import json
import math

from ..language import parse_completion, rounded
from .reward import episode_images

INTERACTION_REVISION = "meta-trial-interface-v3-general-agents"

SYSTEM = ("Learn to adapt to the SAME hidden task through repeated attempts: fit a learner, identify rules, or discover a policy. "
    "Read the public task description, action contract, observations, budgets, feedback and retained memory. "
    "Return exactly {\"action\":{...},\"memory\":\"...\"}. Choose ONE supported action, not a plan. "
    "Memory replaces your previous memory and is retained across actions and attempts. "
    "Record useful evidence, failed settings and what to try next, using only observed feedback. "
    "Each attempt resets the learner/environment and data-revelation state; only memory carries over. "
    "Query examples and query scores are hidden until ALL attempts end. "
    "Early exploration can help later attempts. Respect resource and memory limits. No executable code.")


@dataclass(frozen=True)
class TrialConfig:
    episodes: int = 2
    memory_mode: str = "learned"
    memory_chars: int = 512
    history_actions: int = 1
    storage_mode: str = "enabled"
    archive_limit: int = 3
    rotate_archive_scores: bool = False
    search_mode: str = "live"
    choice_mode: str = "live"
    adaptation_mode: str = "both"
    checkpoint_mode: str = "enabled"
    replay_mode: str = "enabled"
    train_selection_mode: str = "selected"
    objective: str = "last"
    reward_mode: str = "score_gain"
    accuracy_weight: float = 0.
    loss_floor: float = 0.1
    cost_weight: float = 1.
    feedback_mode: str = "live"
    retention_weight: float = 0.
    retention_tolerance: float = .02

    def __post_init__(self):
        if self.train_selection_mode not in ("selected", "all_support"):
            raise ValueError("Invalid train_selection_mode")
        if type(self.episodes) is not int or self.episodes<1:
            raise ValueError("episodes must be positive")
        if self.replay_mode not in ("enabled","disabled"):
            raise ValueError("Invalid replay_mode")
        if self.checkpoint_mode not in ("enabled","disabled"):
            raise ValueError("Invalid checkpoint_mode")
        if self.adaptation_mode not in ("both","harness_only","weights_only","neither"):
            raise ValueError("Invalid adaptation_mode")
        if self.search_mode not in ("live","flip_probe","no_probe"):
            raise ValueError("Invalid search mode")
        if self.choice_mode not in ("live","hidden","reverse_slots","swap_measurements","raw"):
            raise ValueError("Unknown choice_mode")
        if type(self.rotate_archive_scores) is not bool:
            raise ValueError("rotate_archive_scores must be boolean")
        if type(self.archive_limit) is not int or not 0<=self.archive_limit<=3:
            raise ValueError("archive_limit must be an integer from zero to three")
        if self.storage_mode not in ("enabled", "disabled"):
            raise ValueError("storage_mode must be enabled or disabled")
        if self.memory_mode not in ("learned", "none", "summary", "within_attempt"):
            raise ValueError("memory_mode must be learned, none, within_attempt or summary")
        if type(self.memory_chars) is not int or self.memory_chars<0:
            raise ValueError("memory_chars must be nonnegative")
        if type(self.history_actions) is not int or self.history_actions<0:
            raise ValueError("history_actions must be nonnegative")
        if self.objective not in ("last", "uniform", "late"):
            raise ValueError("Unknown cross-episode objective")
        if self.reward_mode not in ("score_gain","relative_loss") or self.feedback_mode not in ("live","frozen"):
            raise ValueError("Invalid reward/feedback mode")
        if not math.isfinite(self.accuracy_weight) or not 0 <= self.accuracy_weight <= 1:
            raise ValueError("accuracy_weight must be in [0,1]")
        if not math.isfinite(self.loss_floor) or self.loss_floor <= 0 or not math.isfinite(self.cost_weight) or self.cost_weight < 0:
            raise ValueError("Invalid loss floor/cost weight")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (self.retention_weight,self.retention_tolerance)):
            raise ValueError("Retention weight/tolerance must be in [0,1]")

    def weights(self):
        if self.objective == "last":
            return [0.]*(self.episodes-1)+[1.]
        weights = [1.]*self.episodes if self.objective == "uniform" else list(range(1, self.episodes+1))
        return [w/sum(weights) for w in weights]


def trial_config(root):
    return TrialConfig(**root.get("trial", {}))


def episode_trial_config(options,episode):
    config = getattr(episode,"config",episode)
    overrides = config.backend_options.get("trial_overrides",{})
    allowed = {"reward_mode","accuracy_weight","loss_floor","cost_weight","retention_weight","retention_tolerance"}
    if not isinstance(overrides,dict) or set(overrides)-allowed:
        raise ValueError("Backend trial_overrides may change reward coefficients only, not memory, feedback or attempt protocols")
    return replace(options,**overrides) if overrides else options


def trial_observation(episode, options, index, memory):
    if getattr(episode,"search",None):
        episode.search.mode="hidden" if options.feedback_mode=="frozen" else options.search_mode
    obs = episode.snapshot()
    history = obs.get("recent_history", [])
    obs["recent_history"] = history[-options.history_actions:] if options.history_actions else []
    obs["trial"] = {"attempt": index+1, "attempts": options.episodes,
                    "memory": memory, "memory_chars_limit": options.memory_chars,
                    "objective":{"reward_mode":options.reward_mode,"cost_weight":options.cost_weight,
                        "retention_weight":options.retention_weight,"retention_tolerance":options.retention_tolerance}}
    if "comparison" in obs and options.feedback_mode=="frozen":
        obs["comparison"]["loss_millionths"]=dict.fromkeys(("A","B"))
        if "A_minus_B" in obs["comparison"]:
            obs["comparison"]["A_minus_B"]=None
    if "research" in obs:
        if options.storage_mode=="disabled" and obs["research"]["recalled"] is not None:
            obs["research"]["recalled"]=[]
        if options.feedback_mode=="frozen" and obs["research"]["pending"]:
            for key in ("delta_ppm","losses","winner"):
                obs["research"]["pending"].pop(key,None)
    if options.feedback_mode == "frozen":
        obs["feedback"] = copy.deepcopy(episode.initial_feedback)
        if "experiments" in obs:
            for slot in obs["experiments"]["saved_feedback"]:
                obs["experiments"]["saved_feedback"][slot]=dict(episode.initial_feedback)
        for row in obs["recent_history"]:
            if "feedback" in row:
                row["feedback"] = copy.deepcopy(episode.initial_feedback)
        for key in ("feedback_score_delta","generalization_gap"):
            obs.get("diagnostics",{}).pop(key,None)
    return obs


def quality_gain(initial,final,options):
    """Terminal utility. Accuracy mixing requires actual generated query answers."""
    if options.reward_mode == "score_gain":
        dense = final["score"]-initial["score"]
    else:
        key = "content_loss" if "content_loss" in initial else "loss"
        a,b = initial[key],final[key]
        if not all(math.isfinite(v) and v >= 0 for v in (a,b)):
            raise ValueError("Relative loss reward requires finite nonnegative losses")
        dense = max(-1.,min(1.,(a-b)/max(a,options.loss_floor)))
    if options.accuracy_weight:
        if "exact_match" not in initial or "exact_match" not in final:
            raise ValueError("Accuracy reward requires query_exact_match=true")
        accuracy = final["exact_match"]-initial["exact_match"]
        return (1-options.accuracy_weight)*dense+options.accuracy_weight*accuracy
    return dense


def retention_penalty(result,options):
    if not options.retention_weight:
        return 0.
    if "retention" not in result:
        raise ValueError("Retention reward requires private retention probes")
    before = result["retention"]["initial"]["content_loss"]
    after = result["retention"]["final"]["content_loss"]
    if not all(math.isfinite(v) and v >= 0 for v in (before,after)):
        raise ValueError("Invalid retention losses")
    degradation = min(1.,max(0.,(after-before)/max(before,options.loss_floor)-options.retention_tolerance))
    return options.retention_weight*degradation


def trial_messages(observation):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(rounded(observation), separators=(",", ":"))}]


def decode_reply(reply, limit):
    value = parse_completion(reply) if isinstance(reply, (str, list)) else reply
    if not isinstance(value, dict) or set(value) != {"action", "memory"}:
        raise ValueError("Expected exactly action and memory")
    if not isinstance(value["action"], dict) or not isinstance(value["memory"], str) or len(value["memory"])>limit:
        raise ValueError("Invalid action or memory exceeds character budget")
    return value["action"], value["memory"]


def update_memory(options, proposed, action, event, observation, index):
    if options.memory_mode in ("learned","within_attempt"):
        return proposed
    if options.memory_mode=="none":
        return ""
    summary={"attempt":index+1,"action":action.get("op"),"lr":action.get("lr"),
             "score":event["feedback"]["score"],"previous_score":observation["feedback"]["score"],
             "valid":event["valid"]}
    return json.dumps(rounded(summary),separators=(",",":"))[:options.memory_chars]


def run_trial(prototype, policy, options=TrialConfig(), visual=False):
    """Policy sees public observations only. Query scoring is deferred to the end.

    Fresh clones have identical latent task, initial learner, support/pool and
    feedback/query samples. Repeated attempts do not accumulate learner weights
    or refund a global cost: each attempt's costs enter the outer return.
    """
    options = episode_trial_config(options,prototype)
    if options.retention_weight and not getattr(getattr(prototype,"task",None),"retention",None):
        raise ValueError("Retention reward requires private retention probes")
    branches, trajectory, memory = [], [], ""
    prior=[]
    for index in range(options.episodes):
        if options.memory_mode == "within_attempt":
            memory = ""
        episode = prototype.clone()
        if getattr(episode,"choice",None):
            episode.choice.mode=options.choice_mode
        if getattr(episode,"research",None):
            episode.research.configure(options,prior)
        if episode.config.backend == "repair_lab":
            getattr(episode,"inner",episode).checkpoints_enabled = options.checkpoint_mode == "enabled"
        if episode.config.backend == "continual_harness":
            getattr(episode,"inner",episode).replay_enabled = options.replay_mode == "enabled"
        if episode.config.backend in ("harness","continual_harness"):
            getattr(episode,"inner",episode).adaptation_mode = options.adaptation_mode
            getattr(episode,"inner",episode).train_selection_mode = options.train_selection_mode
            getattr(episode,"inner",episode).checkpoints_enabled = options.checkpoint_mode == "enabled"
        if episode.config.backend == "stream_memory" and options.storage_mode == "disabled":
            target = getattr(episode, "inner", episode)
            target.storage_enabled = False
        while not episode.done:
            observation = trial_observation(episode, options, index, memory)
            if visual:
                observation["_images"] = episode_images(episode)
            reply = policy(observation)
            malformed = False
            try:
                action, proposed_memory = decode_reply(reply, options.memory_chars)
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                action, proposed_memory, malformed = {"op": "invalid_reply"}, memory, True
            event = episode.step(action)
            public_event = event if options.feedback_mode == "live" else {**event,"feedback":copy.deepcopy(episode.initial_feedback)}
            memory = update_memory(options,proposed_memory,action,public_event,observation,index)
            trajectory.append({"attempt": index+1, "reply": copy.deepcopy(reply),
                               "malformed": malformed, "event": event, "memory": memory})
        if getattr(episode,"research",None):
            prior.extend(episode.research.findings)
        branches.append(episode)
    # This is the first access to query metrics anywhere in the trial.
    results = [episode.finish() for episode in branches]
    scores = [r["final_query"]["score"] for r in results]
    gains = [r["query_gain"] for r in results]
    cost = sum(r["cost"] for r in results)
    weighted_gain = sum(w*g for w,g in zip(options.weights(), gains))
    utilities = [quality_gain(r["initial_query"],r["final_query"],options) for r in results]
    penalties = [retention_penalty(r,options) for r in results]
    weighted_penalty = sum(w*p for w,p in zip(options.weights(),penalties))
    weighted_utility = sum(w*g for w,g in zip(options.weights(),utilities))
    auc = sum((i+1)*s for i,s in enumerate(scores))/sum(range(1, len(scores)+1))
    # Query-derived targets are computed only after the final interaction.
    rewards = [w*(u-p)-options.cost_weight*r["cost"]
               for w,u,p,r in zip(options.weights(),utilities,penalties,results)]
    future = 0.
    returns_to_go = []
    for reward in reversed(rewards):
        future += reward
        returns_to_go.append(future)
    report = {"reward_by_attempt":rewards, "return_to_go":returns_to_go[::-1],
        "trial_config": asdict(options), "episodes": results, "trajectory": trajectory,
        "weighted_query_gain": weighted_gain, "weighted_utility_gain":weighted_utility,
        "utility_by_attempt":utilities,"retention_penalty_by_attempt":penalties,
        "weighted_retention_penalty":weighted_penalty,
        "meta_return": weighted_utility-options.cost_weight*cost-weighted_penalty, "cost": cost,
        "weighted_query_auc": auc, "last_query_score": scores[-1],
        "adaptation_gain": scores[-1]-scores[0], "final_memory": memory,
        "actions_used": sum(r["actions_used"] for r in results),
        "gradient_steps": sum(r["gradient_steps"] for r in results),
        "gradient_examples": sum(r["gradient_examples"] for r in results),
        "labels_used": sum(r["labels_used"] for r in results),
        "invalid_actions": sum(r["invalid_actions"] for r in results),
        "backend_usage": {key:sum(r.get("backend_usage",{}).get(key,0) for r in results)
                          for key in {k for r in results for k in r.get("backend_usage",{})}},
        "outer_usage": dict(getattr(policy, "usage", {}))}
    if "search" in results[-1]:
        report.update(results[-1]["search"]["metrics"])
    if "choice_metrics" in results[-1]:
        report.update(results[-1]["choice_metrics"])
    if "archive_reads" in report["backend_usage"]:
        usage=report["backend_usage"]
        report.update(archive_reads=usage["archive_reads"],archive_exposed=int(usage["archive_reads"]>0),
                      research_experiments=usage["experiments"],research_adoptions=usage["adoptions"],
                      research_tokens=usage["training_tokens"])
    if all("exact_match" in r["final_query"] for r in results):
        accuracies = [r["final_query"]["exact_match"] for r in results]
        report["last_query_exact_match"] = accuracies[-1]
        report["weighted_exact_match_auc"] = sum((i+1)*s for i,s in enumerate(accuracies))/sum(range(1,len(accuracies)+1))
    for group,metrics in results[-1]["final_query"].get("groups",{}).items():
        initial=results[-1]["initial_query"]["groups"][group]
        report[f"last_{group}_score"]=metrics["score"]
        report[f"last_{group}_gain"]=metrics["score"]-initial["score"]
        if "exact_match" in metrics:
            report[f"last_{group}_exact_match"]=metrics["exact_match"]
    if "repair" in results[-1]:
        report["last_repair_gap"]=results[-1]["repair"]["remaining_gap"]
        report["initial_damage"]=results[-1]["repair"]["damage"]
    if "continual" in results[-1]:
        continual=results[-1]["continual"]
        report["last_mean_forgetting"]=continual["mean_forgetting"]
        report["last_backward_transfer"]=continual["backward_transfer"]
        report["last_task_coverage"]=continual["visited_tasks"]/continual["total_tasks"]
    return report
