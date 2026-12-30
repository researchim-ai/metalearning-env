"""Discover the implemented task spectrum without loading an LLM."""
from .agent_tasks import DESCRIPTIONS
from .stream_memory import DESCRIPTIONS as MEMORY_DESCRIPTIONS


def task_catalog():
    from .inner_rl import DESCRIPTIONS as inner_families
    entries = {
        "inner_rl":{"adaptation":"REINFORCE on sampled contextual bandit rewards","families":dict(inner_families)},
        "continual_harness":{"adaptation":"persistent student across distinct tasks with terminal forgetting evaluation", "families":{
            "knowledge":"Sequential documents", "rewrite":"Sequential transformations",
            "classification":"Sequential label mappings", "extraction":"Sequential schemas"}},
        "harness":{"adaptation":"student context/instructions, direct versus draft-revision inference, optional inner LoRA", "families":{
            "knowledge":"Answer document questions", "rewrite":"Apply text transformations",
            "classification":"Use textual label mappings", "extraction":"Follow extraction schemas"}},
        "stream_memory":{"adaptation":"bounded explicit memory, disappearing events, delayed answers", "families":dict(MEMORY_DESCRIPTIONS)},
        "supervised":{"adaptation":"inner SGD/Adam, data acquisition, weight edits","families":{
            "affine":"Few-shot affine regression","sinusoid":"Nonlinear periodic regression",
            "classification":"New decision boundaries and class IDs","dynamics":"Learn transition models"}},
        "llm_student":{"adaptation":"data synthesis/curation and actual inner LoRA updates","families":{
            "knowledge_chain":"Direct lookup and two-hop owner-to-box-to-code queries",
            "knowledge":"Internalize new document facts","rewrite":"Learn text transformations",
            "classification":"Learn new textual label maps","extraction":"Learn new output schemas"}},
        "policy_repair":{"adaptation":"direct editing of neural control policies","families":{
            "reach":"Repair goal-reaching control","stabilize":"Repair stabilization control"}},
        "agent":{"adaptation":"active experiments and in-context rule/policy learning","families":dict(DESCRIPTIONS)}}
    entries["repair_lab"]={"adaptation":"repair pretrained MLPs and compare saved experiments",
                           "families":dict(entries["supervised"]["families"])}
    return {"backends":entries,"family_count":sum(len(row["families"]) for row in entries.values()),
            "mixture":"Use qualified backend/family names to train one controller across backends.",
            "scope":"Implemented synthetic task families, not a claim of universal coverage or learned transfer."}
