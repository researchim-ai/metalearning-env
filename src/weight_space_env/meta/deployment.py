"""Portable harness inference artifacts; private evaluation data is never exported."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from .student import student_engine
from .trials import decode_reply, episode_trial_config, trial_observation, update_memory

FORMAT = 'wse-harness-artifact-v1'


def export_harness(episode, output):
    from safetensors.torch import save_file
    path = Path(output)
    if path.exists():
        raise FileExistsError('Artifact destination already exists; choose a new directory')
    path.parent.mkdir(parents=True,exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.wse-export-',dir=path.parent))
    try:
        adapter = {k:v.detach().cpu().contiguous() for k,v in episode.state['adapter'].items()}
        save_file(adapter,str(staging/'adapter.safetensors'))
        metadata = {'format':FORMAT,'student':episode.engine.options,
            'student_fingerprint':episode.engine.fingerprint,
            'adapter_sha256':hashlib.sha256((staging/'adapter.safetensors').read_bytes()).hexdigest(),
            'context':episode._context(episode.recipe),'strategy':episode.recipe['strategy'],
            'recipe':episode.recipe,'provenance':{'task_id':episode.task.task_id,'family':episode.family,
                'actions_used':episode.actions_used,'gradient_steps':episode.gradient_steps}}
        (staging/'artifact.json').write_text(json.dumps(metadata,indent=2)+'\n')
        staging.rename(path)
    except Exception:
        shutil.rmtree(staging,ignore_errors=True)
        raise
    return metadata


class HarnessRunner:
    def __init__(self,path,device=None):
        from safetensors.torch import load_file
        import torch
        path=Path(path)
        metadata=json.loads((path/'artifact.json').read_text())
        if metadata.get('format')!=FORMAT or metadata.get('strategy') not in ('direct','revise'):
            raise ValueError('Unsupported harness artifact')
        if not isinstance(metadata.get('context'),str):
            raise ValueError('Invalid artifact context')
        if hashlib.sha256((path/'adapter.safetensors').read_bytes()).hexdigest()!=metadata['adapter_sha256']:
            raise ValueError('Adapter checksum mismatch')
        options=dict(metadata['student'])
        if device is not None:
            options['device']=device
        self.engine=student_engine(options)
        if self.engine.fingerprint!=metadata['student_fingerprint']:
            raise ValueError('Base student identity differs from exported artifact')
        self.state=self.engine.initial_state()
        adapter=load_file(str(path/'adapter.safetensors'))
        expected=self.state['adapter']
        if set(adapter)!=set(expected) or any(adapter[k].shape!=expected[k].shape or
                adapter[k].dtype!=expected[k].dtype or not torch.isfinite(adapter[k]).all() for k in adapter):
            raise ValueError('Invalid adapter tensors')
        self.state['adapter']=adapter
        self.context,self.strategy=metadata['context'],metadata['strategy']
        if len(self.engine.tokenizer(self.context,add_special_tokens=False)['input_ids'])>self.engine.context_limit:
            raise ValueError('Artifact exceeds context budget')

    def answer(self,question):
        from .harness import revision_question
        if not isinstance(question,str) or not question.strip():
            raise ValueError('question must be nonempty text')
        calls=tokens=0
        if self.strategy=='revise':
            draft=self.engine.generate(self.state,question,self.context)
            calls+=1
            tokens+=draft['prompt_tokens']+draft['completion_tokens']
            question=revision_question(question,draft['answer'])
        output=self.engine.generate(self.state,question,self.context)
        return {'answer':output['answer'],'solver_calls':calls+1,
                'solver_tokens':tokens+output['prompt_tokens']+output['completion_tokens']}


def adapt_and_export(prototype,policy,options,output):
    """One public-only attempt. Never finish(), score query, or select on query."""
    if prototype.config.backend!='harness':
        raise ValueError('Artifact adaptation currently requires harness backend')
    if Path(output).exists():
        raise FileExistsError('Artifact destination already exists; choose a new directory')
    options=replace(episode_trial_config(options,prototype),episodes=1)
    episode=prototype.clone()
    target=getattr(episode,'inner',episode)
    target.adaptation_mode=options.adaptation_mode
    target.train_selection_mode=options.train_selection_mode
    target.checkpoints_enabled=options.checkpoint_mode=='enabled'
    memory=''
    while not episode.done:
        obs=trial_observation(episode,options,0,memory)
        reply=policy(obs)
        try:
            action,proposed=decode_reply(reply,options.memory_chars)
        except (ValueError,TypeError,KeyError,OverflowError,RecursionError):
            action,proposed={'op':'invalid_reply'},memory
        event=episode.step(action)
        public_event=event if options.feedback_mode=='live' else {**event,'feedback':episode.initial_feedback}
        memory=update_memory(options,proposed,action,public_event,obs,0)
    metadata=export_harness(target,output)
    return {'artifact':str(output),'actions_used':episode.actions_used,'invalid_actions':episode.invalid_actions,
            'gradient_steps':episode.gradient_steps,'adaptation_cost':episode.total_cost,
            'public_usage':{'training_tokens':episode.training_tokens,'solver_calls':episode.solver_calls,
                            'solver_tokens':episode.solver_tokens,'evaluations':episode.evaluations},
            'strategy':metadata['strategy'],'private_evaluation_performed':False}
