"""Matched interventions on a fixed policy, without checkpoint selection on tests."""
from dataclasses import asdict, replace
import json
from pathlib import Path

from .backends import episode_families
from .mixture import backend_configs
from .scorecard import paired_scorecard, scorecard
from .trial_evaluation import compare, run, run_cells, write_run


def variants(config, options):
    children = backend_configs(config)
    candidates = {}
    if options.memory_mode != 'none' and options.memory_chars:
        candidates['no_text_memory'] = replace(options,memory_mode='none')
    if options.feedback_mode == 'live' and any(k!='stream_memory' for k in children):
        candidates['frozen_feedback'] = replace(options,feedback_mode='frozen')
    if 'stream_memory' in children and options.storage_mode == 'enabled':
        candidates['no_storage'] = replace(options,storage_mode='disabled')
        if 'no_text_memory' in candidates:
            candidates['no_memory_channels'] = replace(options,storage_mode='disabled',memory_mode='none')
    if 'continual_harness' in children and children['continual_harness'].backend_options.get('replay_slots',0) and options.replay_mode=='enabled':
        candidates['no_replay']=replace(options,replay_mode='disabled')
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
        for name,trial in [('reference',options),*choices.items()]:
            if progress:
                progress(name,'started')
            evaluated = (run_cells(config,trial,policy_factory,cells,cases,splits,seed_start,visual)
                         if use_cells else run(config,trial,policy_factory,cases,splits,seed_start,visual))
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
                affected_backend = ('continual_harness' if name=='no_replay' else 'stream_memory' if name=='no_storage' else
                    'harness' if name in ('no_checkpoints','harness_only','weights_only','no_adaptation','no_train_selection') else None)
                if affected_backend:
                    relevant=('harness','continual_harness') if affected_backend=='harness' else (affected_backend,)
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
