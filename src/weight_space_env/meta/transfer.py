"""Family-held-out post-training protocols, including shared text-task generators."""
import copy
import hashlib
import json
from pathlib import Path

from .backends import episode_families
from .config import meta_config

VERSION='family-transfer-v1'


def family_group(config,family):
    backend,local = family.split('/',1) if config.backend=='mixture' else (config.backend,family)
    # These backends reuse the same task generator: holding out only one is leakage.
    if backend=="repair_lab":
        backend="supervised"
    return ('text' if backend in ('llm_student','harness','continual_harness') else backend)+'/'+local


def exposed_groups(config):
    from .mixture import backend_configs
    groups={family_group(config,f) for f in episode_families(config)}
    for child in backend_configs(config).values():
        if child.backend=='continual_harness' and child.backend_options.get('sequence_mode','same')!='same':
            pool=child.backend_options.get('sequence_families')
            if not isinstance(pool,list) or not pool or any(not isinstance(f,str) for f in pool):
                raise ValueError('Mixed sequences require a declared family pool')
            groups.update('text/'+f for f in pool)
    return groups


def validate_transfer(root,training=False,adapter=None):
    protocol=root.get('transfer_protocol')
    if not protocol:
        return
    cfg=meta_config(root)
    if protocol.get('version')!=VERSION or protocol.get('role') not in ('train','validation_seen','test_unseen'):
        raise ValueError('Invalid family-transfer protocol')
    train=set(protocol['train_groups']); held=set(protocol['heldout_groups'])
    if not train or not held or train & held:
        raise ValueError('Transfer training and held-out groups must be nonempty and disjoint')
    expected=held if protocol['role']=='test_unseen' else train
    anchors={family_group(cfg,f) for f in episode_families(cfg)}
    if anchors!=expected:
        raise ValueError('Configured families do not match transfer partition')
    actual=exposed_groups(cfg)
    if actual!=expected:
        raise ValueError('Configured families do not match transfer partition')
    if training and (protocol['role']!='train' or cfg.split!='train'):
        raise ValueError('Held-out/validation transfer configurations cannot be used for training')
    if protocol['role']!='train' and cfg.split=='train':
        raise ValueError('Evaluation transfer config cannot use train split')
    available=set(episode_families(cfg))
    if any(c['family'] not in available for c in root.get('curriculum',{}).get('cells',[])):
        raise ValueError('Curriculum leaks families outside the transfer partition')
    if adapter:
        path=Path(adapter)/'experiment.json'
        if not path.is_file():
            raise ValueError('Transfer requires adapter experiment.json provenance; use the base model or a fresh transfer-trained adapter')
        previous=json.loads(path.read_text())
        if not previous.get('transfer_protocol'):
            raise ValueError('Adapter has no family-transfer training provenance')
        validate_transfer(previous,training=True)
        prior=previous['transfer_protocol']
        if set(prior['train_groups'])!=train or set(prior['heldout_groups'])!=held:
            raise ValueError('Adapter was trained under a different transfer partition')


def make_protocol(root,heldout):
    cfg=meta_config(root)
    families=episode_families(cfg)
    if not heldout or len(set(heldout))!=len(heldout) or set(heldout)-set(families):
        raise ValueError('Choose unique held-out families from the source config')
    if exposed_groups(cfg)-{family_group(cfg,f) for f in families}:
        raise ValueError('Declare every sequence family among configured families before generating a transfer split')
    held_groups={family_group(cfg,f) for f in heldout}
    held=[f for f in families if family_group(cfg,f) in held_groups]
    train=[f for f in families if f not in held]
    if not train:
        raise ValueError('At least one task group must remain for training')
    train_groups=sorted({family_group(cfg,f) for f in train})
    identity={'version':VERSION,'train_groups':train_groups,'heldout_groups':sorted(held_groups)}
    identity['id']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    result={}
    for role,selected,split in [('train',train,'train'),('validation_seen',train,'validation'),('test_unseen',held,'test_id')]:
        child=copy.deepcopy(root)
        child['meta_env']['families']=selected
        child['meta_env']['split']=split
        if cfg.backend=='policy_repair':
            child['meta_env'].setdefault('policy_env',{})['tasks']=selected
        if cfg.backend=='mixture':
            active={f.split('/')[0] for f in selected}
            specs=child['meta_env']['backend_options']['backends']
            child['meta_env']['backend_options']['backends']={k:v for k,v in specs.items() if k in active}
        # Filter inner task pools as well as outer anchors; otherwise a held-out
        # family could silently occur later in a training sequence.
        selected_groups={family_group(cfg,f) for f in selected}
        options=child['meta_env'].setdefault('backend_options',{})
        sequence_options=[]
        if cfg.backend=='continual_harness':
            sequence_options.append(options)
        elif cfg.backend=='mixture':
            spec=options.get('backends',{}).get('continual_harness')
            if spec is not None:
                sequence_options.append(spec.setdefault('backend_options',{}))
            # Shared options can override child settings in backend_configs.
            if 'sequence_families' in options:
                sequence_options.append(options)
        for settings in sequence_options:
            if 'sequence_families' in settings:
                settings['sequence_families']=[f for f in settings['sequence_families'] if 'text/'+f in selected_groups]
        curriculum=child.setdefault('curriculum',{})
        if curriculum.get('cells'):
            curriculum['cells']=[c for c in curriculum['cells'] if c['family'] in selected]
            covered={c['family'] for c in curriculum['cells']}
            if set(selected)-covered:
                raise ValueError('Source curriculum does not cover every selected family')
        curriculum.pop('pilot_path',None)
        curriculum['enabled']=role=='train' and root.get('curriculum',{}).get('enabled',False)
        child.pop('sft_cache',None)
        child['transfer_protocol']={**identity,'role':role}
        child['output_dir']='runs/transfer-'+identity['id']+'/'+role
        validate_transfer(child,training=role=='train')
        result[role]=child
    return result


def write_protocol(root,heldout,output):
    configs=make_protocol(root,heldout)
    path=Path(output)
    if path.exists():
        raise FileExistsError('Transfer output already exists; choose a new directory')
    path.mkdir(parents=True)
    for role,config in configs.items():
        (path/(role+'.json')).write_text(json.dumps(config,indent=2)+'\n')
    return {'output_dir':str(path),'train_families':configs['train']['meta_env']['families'],
            'heldout_families':configs['test_unseen']['meta_env']['families'],
            'protocol_id':configs['train']['transfer_protocol']['id']}
