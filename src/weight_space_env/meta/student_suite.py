"""Evaluate a fixed controller against matched baselines on successive students."""
from dataclasses import replace
import gc
import json
from pathlib import Path
import re

import torch

from .scorecard import paired_scorecard
from .student import clear_student_cache
from .trial_evaluation import baseline, run, run_cells, write_run


def student_configs(config, targets):
    if config.backend not in ('harness', 'continual_harness', 'llm_student'):
        raise ValueError('Student suite requires a dedicated text student backend')
    if not isinstance(targets, dict) or not targets:
        raise ValueError('Supply at least one target student')
    source = config.backend_options['student']
    models = {source['model']}
    configs = {'source': config}
    for name, spec in targets.items():
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', name) or name == 'source':
            raise ValueError('Invalid or reserved student name')
        if not isinstance(spec, dict) or set(spec) - {'model', 'revision', 'target_modules'}:
            raise ValueError('Targets may only change model, revision and target_modules')
        model = spec.get('model')
        if not isinstance(model, str) or not model.strip() or model in models:
            raise ValueError('Require distinct nonempty student model identifiers')
        models.add(model)
        student = {k:v for k,v in source.items() if k != 'revision'}
        student.update(spec)
        configs[name] = replace(config, backend_options={**config.backend_options, 'student': student})
    return configs


def task_keys(rows):
    keys = {r['case_id']:(r['task_digest'], r['budget_caps'], r.get('cell')) for r in rows}
    if not keys or len(keys) != len(rows):
        raise ValueError('Require nonempty distinct student cases')
    return keys


def run_student_suite(config, options, factory, targets, output, *, cases=8, splits=('test_id',),
                      seed_start=1000000, cells=None, visual=False, policy=None, references=None):
    configs = student_configs(config, targets)
    if not splits or len(set(splits)) != len(splits) or set(splits)-{'test_id','test_ood','validation'}:
        raise ValueError('Student suite requires unique evaluation splits')
    allowed = {'noop','multitask_baseline'}
    if config.backend == 'harness':
        allowed.update(('harness_joint','harness_source'))
    if config.backend == 'llm_student':
        allowed.update(('fixed_lora','feedback_lora'))
        if "experiment" in config.allowed_ops:
            allowed.update(("research_lora","explore_lora"))
        if config.backend_options.get("optimizer_rules"):
            allowed.add("rule_lora")
        if config.backend_options.get("curriculum"):
            from .llm_baselines import CURRICULUM_BASELINES
            allowed.update(CURRICULUM_BASELINES)
        if 'distill' in config.allowed_ops:
            allowed.add('distill_lora')
    if config.backend=="llm_student" and "propose" in config.allowed_ops:
        from .adaptive_search import BASELINES
        allowed=set(BASELINES)
        if references is None:
            references=list(BASELINES)
    if config.backend=="llm_student" and "choose" in config.allowed_ops:
        from .blind_choice import BASELINES
        allowed=set(BASELINES)
        if references is None:
            references=["lower_loss","always_a","always_b"]
    if references is None:
        references = ['noop', 'harness_joint' if config.backend == 'harness' else 'multitask_baseline']
    if not references or set(references)-allowed or len(set(references)) != len(references):
        raise ValueError(f'Choose unique reference policies from {sorted(allowed)}')
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    report = {'protocol':'cross-student-eval-v1', 'status':'running', 'policy':policy or {},
              'targets':targets, 'references':references, 'students':{}}

    def save():
        tmp = path/'students.json.tmp'
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        tmp.replace(path/'students.json')

    expected = None
    save()
    for name, cfg in configs.items():
        try:
            def evaluate(make_policy, label):
                result = (run_cells(cfg,options,make_policy,cells,cases,splits,seed_start,visual)
                          if cells is not None else run(cfg,options,make_policy,cases,splits,seed_start,visual))
                rows = result['records']
                if expected is not None and task_keys(rows) != expected:
                    raise ValueError('Task content, cells or budgets changed across students')
                write_run(result,path/name/label)
                return rows

            candidate = evaluate(factory,'candidate')
            if expected is None:
                expected = task_keys(candidate)
            entry = {'model':cfg.backend_options['student']['model'],
                     'student_digest':candidate[0]['student_digest'], 'cases':len(candidate),
                     'comparisons':{}}
            report['students'][name] = entry
            for ref in references:
                rows = evaluate(lambda:baseline(ref),ref)
                entry['comparisons'][ref] = paired_scorecard(rows,candidate)
            save()
        except Exception as exc:
            report.update(status='failed',failed_student=name,error=str(exc))
            save()
            raise
        finally:
            clear_student_cache()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    report['status']='complete'
    save()
    return report
