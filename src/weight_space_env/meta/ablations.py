"""Matched interventions on a fixed policy, without checkpoint selection on tests."""
from dataclasses import asdict, replace
import json
from pathlib import Path

from .backends import episode_families
from .mixture import backend_configs
from .scorecard import paired_scorecard, scorecard
from .trial_evaluation import compare, run, run_cells, run_matched, write_run


def variants(config, options):
    children = backend_configs(config)
    candidates = {}
    if options.memory_mode != 'none' and options.memory_chars:
        candidates['no_text_memory'] = replace(options,memory_mode='none')
    if options.episodes > 1 and options.memory_mode == 'learned' and options.memory_chars:
        candidates['no_handoff'] = replace(options,memory_mode='within_attempt')
    if options.feedback_mode == 'live' and any(k!='stream_memory' for k in children):
        candidates['frozen_feedback'] = replace(options,feedback_mode='frozen')
    if 'llm_student' in children and 'choose' in children['llm_student'].allowed_ops and options.choice_mode=="live":
        if children["llm_student"].backend_options.get("choice_show_delta",False):
            candidates["raw"]=replace(options,choice_mode="raw")
        for mode in ("hidden","reverse_slots","swap_measurements"):
            candidates[mode]=replace(options,choice_mode=mode)
    if "llm_student" in children and "propose" in children["llm_student"].allowed_ops and options.search_mode=="live" and options.feedback_mode=="live":
        for mode in ("no_probe","flip_probe"):
            candidates[mode]=replace(options,search_mode=mode)
    research = 'llm_student' in children and 'experiment' in children['llm_student'].allowed_ops
    if research and options.storage_mode=="enabled" and children["llm_student"].backend_options.get("research_memory"):
        if options.archive_limit>=2 and not options.rotate_archive_scores:
            candidates["rotated_scores"]=replace(options,rotate_archive_scores=True)
        for limit in range(options.archive_limit):
            candidates["no_archive" if not limit else f"archive_{limit}"]=replace(options,archive_limit=limit)
    if ('stream_memory' in children or research) and options.storage_mode == 'enabled':
        candidates['no_storage'] = replace(options,storage_mode='disabled')
        if 'no_text_memory' in candidates:
            candidates['no_memory_channels'] = replace(options,storage_mode='disabled',memory_mode='none')
    if 'continual_harness' in children and children['continual_harness'].backend_options.get('replay_slots',0) and options.replay_mode=='enabled':
        candidates['no_replay']=replace(options,replay_mode='disabled')
    if "repair_lab" in children and options.checkpoint_mode=="enabled":
        candidates["no_checkpoints"]=replace(options,checkpoint_mode="disabled")
    harnesses=[c for k,c in children.items() if k in ('harness','continual_harness')]
    if harnesses:
        if options.train_selection_mode == 'selected' and options.adaptation_mode in ('both','weights_only') and any(h.backend_options.get('enable_training',False) for h in harnesses):
            candidates['no_train_selection'] = replace(options,train_selection_mode='all_support')
        if options.checkpoint_mode == 'enabled' and any(h.backend_options.get('checkpoint_slots',0) for h in harnesses):
            candidates['no_checkpoints'] = replace(options,checkpoint_mode='disabled')
        if options.adaptation_mode == 'both':
            if any(h.backend_options.get('enable_training',False) for h in harnesses):
                candidates['harness_only'] = replace(options,adaptation_mode='harness_only')
                candidates['weights_only'] = replace(options,adaptation_mode='weights_only')
            candidates['no_adaptation'] = replace(options,adaptation_mode='neither')
        elif options.adaptation_mode in ('harness_only','weights_only'):
            candidates['no_adaptation'] = replace(options,adaptation_mode='neither')
    return candidates


def action_effect(reference,ablated):
    """Compare executed actions, ignoring formatting, memory strings and invalid replies."""
    from .trials import decode_reply
    def actions(row):
        return [(step["attempt"],decode_reply(step["reply"],row["trial_config"]["memory_chars"])[0])
                for step in row["trajectory"] if step["event"]["valid"]]
    peers={r["case_id"]:r for r in ablated}
    result={}
    for split in sorted({r["split"] for r in reference}):
        rows=[r for r in reference if r["split"]==split and "archive_reads" in r]
        exposed=[r for r in rows if r["archive_reads"]]
        result[split]={"cases":len(rows),"exposed":len(exposed),
                       "changed_after_exposure":sum(actions(r)!=actions(peers[r["case_id"]]) for r in exposed)}
    return result


def handoff_effect(reference, ablated):
    """Matched micro differences after paired_scorecard validated both runs."""
    peers = {row['case_id']: row for row in ablated}
    result = {}
    for split in sorted({r['split'] for r in reference}):
        pairs = [(r, peers[r['case_id']]) for r in reference if r['split'] == split]
        def prefix(row):
            return [s['reply'] for s in row['trajectory'] if s['attempt'] == 1]
        attempts = []
        for i in range(pairs[0][0]['trial_episodes']):
            def delta(metric):
                return sum(metric(a)-metric(b) for a,b in pairs)/len(pairs)
            attempts.append({'attempt':i+1,
                'query_score':delta(lambda r:r['episodes'][i]['final_query']['score']),
                'utility':delta(lambda r:r['utility_by_attempt'][i]),
                'cost':delta(lambda r:r['episodes'][i]['cost']),
                'reward':delta(lambda r:r['reward_by_attempt'][i])})
        result[split] = {'cases':len(pairs), 'first_attempt_reply_mismatches':
                         sum(prefix(a)!=prefix(b) for a,b in pairs), 'attempts':attempts}
    return result


def run_suite(config, options, policy_factory, output, cases=8, splits=('test_id',),
              seed_start=1000000, visual=False, cells=None, use_cells=False,
              selected=None, policy_identity=None, progress=None):
    choices = variants(config,options)
    if selected is not None:
        if not selected or len(set(selected))!=len(selected) or set(selected)-choices.keys():
            raise ValueError(f'Choose unique applicable ablations from {tuple(choices)}')
        choices = {name:choices[name] for name in selected}
    if not splits or len(set(splits))!=len(splits) or cases<1:
        raise ValueError('Require positive cases and unique nonempty splits')
    path = Path(output)
    path.mkdir(parents=True,exist_ok=True)
    report = {'protocol':'matched-ablation-suite-v1','status':'running',
        'meta_env':asdict(config),'reference_trial':asdict(options),
        'policy':policy_identity or {},'seed_start':seed_start,'splits':list(splits),
        'cases_argument':cases,'cases_per_cell':use_cells,
        'planned_variants':['reference',*choices],
        'difference_direction':'reference_minus_ablated',
        'interpretation':'Fixed-policy interventions; not separately retrained policies. Frozen feedback does not hide probe outputs.',
        'runs':{},'comparisons':{}}
    def save():
        temporary=path/'suite.json.tmp'
        temporary.write_text(json.dumps(report,indent=2)+'\n')
        temporary.replace(path/'suite.json')
    save()
    reference = None
    name = 'reference'
    try:
        trials={"reference":options,**choices}
        shared=None
        if not use_cells and config.backend=="llm_student" and {"choose","propose"}.intersection(config.allowed_ops):
            report["shared_student_initialization"]=True
            if progress:
                for variant in trials:
                    progress(variant,"started")
            name="matched_choices"
            shared=run_matched(config,trials,policy_factory,cases,splits,seed_start,visual)
        for name,trial in trials.items():
            if progress and shared is None:
                progress(name,'started')
            if shared is not None:
                evaluated=shared[name]
            elif use_cells:
                evaluated=run_cells(config,trial,policy_factory,cells,cases,splits,seed_start,visual)
            else:
                evaluated=run(config,trial,policy_factory,cases,splits,seed_start,visual)
            write_run(evaluated,path/name)
            records=evaluated['records']
            report['runs'][name]={'trial':asdict(trial),'cases':len(records),
                'episodes_path':str(Path(name)/'episodes.jsonl'),
                'scorecard':scorecard(records,episode_families(config),
                    [c['name'] for c in evaluated.get('evaluation_cells',[])])}
            if reference is None:
                reference=records
            else:
                # Positive score difference means the enabled reference did better.
                balanced=paired_scorecard(records,reference)
                balanced['direction']='reference_minus_ablated'
                report['comparisons'][name]={'micro':compare(records,reference),'balanced':balanced}
                if name in ("no_probe","flip_probe"):
                    from .adaptive_search import paired_search
                    report["comparisons"][name]["search_effect"]=paired_search(reference,records)
                if name in ("hidden","reverse_slots","swap_measurements","raw"):
                    from .blind_choice import paired_decisions
                    report["comparisons"][name]["decisions"]=paired_decisions(reference,records)
                if name in ('no_archive','archive_1','archive_2','rotated_scores'):
                    report['comparisons'][name]['action_effect']=action_effect(reference,records)
                if name in ('no_handoff','no_archive','archive_1','archive_2'):
                    report['comparisons'][name]['handoff_by_split'] = handoff_effect(reference,records)
                storage_backends=tuple(k for k,c in backend_configs(config).items() if k=="stream_memory" or
                                      (k=="llm_student" and "experiment" in c.allowed_ops))
                affected_backend = ('continual_harness' if name=='no_replay' else
                    ('storage_backends' if len(storage_backends)>1 else storage_backends[0]) if name=='no_storage' else
                    'harness' if name in ('no_checkpoints','harness_only','weights_only','no_adaptation','no_train_selection') else None)
                if affected_backend:
                    relevant=('harness','continual_harness') if affected_backend=='harness' else (affected_backend,)
                    if name=='no_storage':
                        relevant=storage_backends
                    if name=='no_checkpoints':
                        relevant=(*relevant,'repair_lab')
                        if 'repair_lab' in backend_configs(config):
                            affected_backend='repair_lab' if not set(backend_configs(config)) & {'harness','continual_harness'} else 'checkpoint_backends'
                    select=lambda rows:[r for r in rows if (r['task'].split('/')[0] if config.backend=='mixture' else config.backend) in relevant]
                    a,b=select(records),select(reference)
                    local=paired_scorecard(a,b) if a else None
                    if local:
                        local['direction']='reference_minus_ablated'
                    report['comparisons'][name]['affected_backend']={'backend':affected_backend,'cases':len(a),'balanced':local}
            save()
            if progress:
                progress(name,'completed')
        report['status']='complete'
        save()
    except Exception as exc:
        report.update(status='failed',failed_variant=name,error=f'{type(exc).__name__}: {exc}')
        save()
        raise
    return report
