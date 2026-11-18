"""Sequential new tasks with persistent student weights and terminal forgetting metrics."""
import copy
from dataclasses import asdict,replace
import hashlib
import json

from .harness import HarnessEpisode,DEFAULT,joint_teacher_plan,teacher_plan as harness_teacher

REVISION='continual-harness-v3-mixed-sequences'
COUNTERS=('actions_used','invalid_actions','gradient_steps','gradient_examples','labels_used',
          'training_tokens','diagnostic_tokens','evaluations','solver_calls','solver_tokens',
          'total_cost','checkpoint_saves','checkpoint_restores')


class ContinualHarnessEpisode:
    def __init__(self,config,seed,family=None):
        if 'advance_task' not in config.allowed_ops:
            raise ValueError('continual_harness requires advance_task')
        count=config.backend_options.get('sequence_length',3)
        if type(count) is not int or not 2<=count<=8:
            raise ValueError('sequence_length must be in [2,8]')
        mode=config.backend_options.get('sequence_mode','same')
        if mode not in ('same','cycle','shuffle'):
            raise ValueError('sequence_mode must be same, cycle or shuffle')
        pool=config.backend_options.get('sequence_families')
        if mode!='same' and (not isinstance(pool,list) or not pool or
                any(not isinstance(f,str) or not f for f in pool) or len(set(pool))!=len(pool)):
            raise ValueError('Mixed sequences require unique sequence_families')
        if mode!='same' and set(config.families)-set(pool):
            raise ValueError('All configured anchor families must belong to sequence_families')
        self.replay_slots=config.backend_options.get('replay_slots',0)
        self.replay_token_limit=config.backend_options.get('replay_tokens',2048)
        if type(self.replay_slots) is not int or not 0<=self.replay_slots<=64:
            raise ValueError('replay_slots must be in [0,64]')
        if type(self.replay_token_limit) is not int or self.replay_token_limit<1:
            raise ValueError('replay_tokens must be positive')
        ops={'remember','replay','forget'}
        if (set(config.allowed_ops)&ops)!=(ops if self.replay_slots else set()):
            raise ValueError('Replay operations must match replay_slots')
        self.replay_buffer={}
        self.replay_enabled=True
        self.replay_gradient_steps=self.replay_examples=self.replay_writes=0
        self.config,self.seed=config,seed
        child=replace(config,backend='harness',allowed_ops=tuple(op for op in config.allowed_ops if op not in ('advance_task','remember','replay','forget')))
        first=HarnessEpisode(child,seed*count,family)
        self.family=first.family
        order=[self.family]
        if mode=='same':
            order*=count
        else:
            from .tasks import rng
            import torch
            offset=pool.index(self.family)
            cycle=pool[offset:]+pool[:offset]
            generator=rng(seed,config.split,'continual-family-order')
            while len(order)<count:
                tail=[f for f in cycle if f!=self.family]
                if mode=='shuffle' and tail:
                    tail=[tail[i] for i in torch.randperm(len(tail),generator=generator).tolist()]
                order.extend(tail+[self.family])
            order=order[:count]
        self.sequence_families=order
        self.stages=[first]+[HarnessEpisode(child,seed*count+i,order[i]) for i in range(1,count)]
        if len({e.task.task_id for e in self.stages})!=count:
            raise ValueError('Continual sequence needs distinct task IDs; enlarge the external task pool')
        self.index=0
        self.completed=[]
        self._result=None
        self._adaptation_mode='both'
        self._checkpoints_enabled=True
        self.initialization_usage={k:sum(e.initialization_usage[k] for e in self.stages) for k in first.initialization_usage}
        self.fingerprint=hashlib.sha256(json.dumps({'revision':REVISION,'config':asdict(config),
            'stages':[e.fingerprint for e in self.stages]},sort_keys=True).encode()).hexdigest()

    @property
    def current(self):
        return self.stages[self.index]

    def __getattr__(self,name):
        return getattr(self.current,name)

    @property
    def train_selection_mode(self):
        return self.current.train_selection_mode

    @train_selection_mode.setter
    def train_selection_mode(self,value):
        for stage in self.stages:
            stage.train_selection_mode=value

    @property
    def adaptation_mode(self):
        return self._adaptation_mode

    @adaptation_mode.setter
    def adaptation_mode(self,value):
        self._adaptation_mode=value
        for stage in self.stages:
            stage.adaptation_mode=value

    @property
    def checkpoints_enabled(self):
        return self._checkpoints_enabled

    @checkpoints_enabled.setter
    def checkpoints_enabled(self,value):
        self._checkpoints_enabled=value
        for stage in self.stages:
            stage.checkpoints_enabled=value

    def clone(self):
        result=object.__new__(type(self))
        for key,value in self.__dict__.items():
            setattr(result,key,[stage.clone() for stage in value] if key=='stages' else copy.deepcopy(value))
        return result

    def backend_caps(self):
        caps=self.current.backend_caps()
        caps['solver_calls']=self.current.evaluation_budget*max(len(s.task.feedback) for s in self.stages)*(2+int(self.config.backend_options.get('query_exact_match',False)))
        return caps

    def snapshot(self):
        obs=self.current.snapshot()
        obs['backend']='continual_harness'
        obs['kind']='continual_student_adaptation'
        obs['last_operation']=self.current.history[-1]['action']['op'] if self.current.history else None
        obs['sequence']={'task_index':self.index,'tasks':len(self.stages),'completed_tasks':list(self.completed),'family_order':list(self.sequence_families),
            'protocol':'advance_task changes the task but retains weights, optimizer and all spent budgets. Recipe and checkpoint slots reset. stop ends the whole sequence; unvisited tasks still count in the terminal average. Final evaluation revisits every task with its last recipe and final student weights.'}
        obs['actions']['allowed'].append('advance_task')
        obs['actions']['advance_task']={'op':'advance_task'}
        obs['replay_buffer']={'enabled':self.replay_enabled,'slots':self.replay_slots,
            'token_limit':self.replay_token_limit,'tokens_used':sum(v['tokens'] for v in self.replay_buffer.values()),
            'entries':[{'slot':k,**copy.deepcopy(v)} for k,v in sorted(self.replay_buffer.items())]}
        if self.replay_slots and self.replay_enabled:
            obs['actions']['allowed'].extend(['remember','forget'])
            if 'train' in obs['actions']['allowed']:
                obs['actions']['allowed'].append('replay')
        obs['actions'].update(remember={'op':'remember','slot':0,'support_id':0},
            forget={'op':'forget','slot':0},replay={'op':'replay','slots':[0],'current_ids':[],
                'steps':1,'lr':.0002,'optimizer':'adamw',
                'note':'Train on saved public pairs plus optional current support; no source context.'})
        return obs

    def _replay_step(self,action):
        e=self.current
        if e.done:
            raise RuntimeError('Episode ended')
        e.actions_used+=1
        before=e.total_cost
        e.total_cost+=e.config.action_cost
        valid,error=True,None
        prior_steps,prior_examples=e.gradient_steps,e.gradient_examples
        try:
            op=action['op']
            if not self.replay_slots or not self.replay_enabled:
                raise ValueError('Replay buffer disabled')
            if op in ('remember','forget'):
                fields={'op','slot','support_id'} if op=='remember' else {'op','slot'}
                if set(action)!=fields or type(action['slot']) is not int or not 0<=action['slot']<self.replay_slots:
                    raise ValueError('Invalid replay slot or fields')
                slot=action['slot']
                if op=='forget':
                    self.replay_buffer.pop(slot,None)
                else:
                    index=action['support_id']
                    if type(index) is not int or not 0<=index<len(e.task.support):
                        raise ValueError('support_id must refer to current public support')
                    row=e.task.support[index]
                    tokens=len(e.engine.encode(row,'')[0])
                    total=tokens+sum(v['tokens'] for k,v in self.replay_buffer.items() if k!=slot)
                    if total>self.replay_token_limit:
                        raise ValueError('Replay token capacity exceeded')
                    self.replay_buffer[slot]={'row':copy.deepcopy(row),'task_index':self.index,'family':e.family,'tokens':tokens}
                    self.replay_writes+=1
            else:
                if set(action)-{'op','slots','current_ids','steps','lr','optimizer'}:
                    raise ValueError('Unknown replay fields')
                if self.adaptation_mode in ('harness_only','neither'):
                    raise ValueError('Weight adaptation disabled by ablation')
                slots=action.get('slots')
                ids=action.get('current_ids',[])
                if not isinstance(slots,list) or not slots or any(type(i) is not int or i not in self.replay_buffer for i in slots) or len(set(slots))!=len(slots):
                    raise ValueError('Replay requires unique occupied slots')
                if not isinstance(ids,list) or any(type(i) is not int or not 0<=i<len(e.task.support) for i in ids) or len(set(ids))!=len(ids):
                    raise ValueError('Invalid current support indices')
                rows=[self.replay_buffer[i]['row'] for i in slots]+[e.task.support[i] for i in ids]
                train={k:v for k,v in action.items() if k in ('steps','lr','optimizer')}
                e._train({'op':'train',**train},rows=rows,context='')
        except (ValueError,TypeError,KeyError,OverflowError,FloatingPointError) as exc:
            valid,error=False,str(exc)[:200]
            e.invalid_actions+=1
            e.total_cost+=e.config.invalid_cost
        if action.get('op')=='replay':
            self.replay_gradient_steps+=e.gradient_steps-prior_steps
            self.replay_examples+=e.gradient_examples-prior_examples
        e.done=e.actions_used>=self.config.action_budget
        event={'valid':valid,'error':error,'feedback':dict(e.feedback),'budgets':e.budgets(),
            'reward':-(e.total_cost-before),'done':e.done}
        e.events.append(copy.deepcopy(event))
        e.history.append({'action':copy.deepcopy(action) if valid else {'op':'invalid'},'feedback':dict(e.feedback)})
        return event

    def step(self,action):
        if isinstance(action,dict) and action.get('op') in ('remember','replay','forget'):
            return self._replay_step(action)
        if isinstance(action,dict) and action.get('op')=='advance_task':
            if set(action)!={'op'} or self.index+1>=len(self.stages):
                return self.current.step({'op':'invalid_advance_task'})
            previous=self.current
            event=previous.step({'op':'stop'}) # paid transition, no budget refund
            self.completed.append(self.index)
            if previous.actions_used>=self.config.action_budget:
                return event
            self.index+=1
            following=self.current
            following.state=copy.deepcopy(previous.state)
            following.state_version=previous.state_version+1
            following.feedback_state_version=-1
            following.last_update={}
            for name in COUNTERS:
                setattr(following,name,getattr(previous,name))
            event={**event,'done':False,'budgets':following.budgets(),'feedback':dict(following.feedback)}
            return event
        return self.current.step(action)

    def finish(self):
        self.current.done=True
        if self._result is not None:
            return copy.deepcopy(self._result)
        final_state=self.current.state
        initial,diagonal,final=[],[],[]
        private_usage=[]
        for i,stage in enumerate(self.stages):
            # No query access occurs before this terminal boundary.
            a,ua=stage._score(stage.task.query,DEFAULT,stage.engine.initial_state())
            d,ud=stage._score(stage.task.query,stage.recipe,stage.state)
            z,uz=stage._score(stage.task.query,stage.recipe,final_state)
            initial.append(a);diagonal.append(d);final.append(z)
            private_usage.append({'initial':ua,'at_task_end':ud,'final':uz})
        mean=lambda rows:{k:sum(r[k] for r in rows)/len(rows) for k in rows[0]}
        before,after=mean(initial),mean(final)
        visited=sorted(set(self.completed+[self.index]))
        old=[i for i in visited if i<self.index]
        bwt=sum(final[i]['score']-diagonal[i]['score'] for i in old)/len(old) if old else 0.
        forgetting=sum(max(0.,diagonal[i]['score']-final[i]['score']) for i in old)/len(old) if old else 0.
        deployment=self.current.call_cost*sum(2 if s.recipe['strategy']=='revise' else 1 for s in self.stages)/len(self.stages)
        cost=self.current.total_cost+deployment
        self._result={'initial_query':before,'final_query':after,'query_gain':after['score']-before['score'],
            'meta_return':after['score']-before['score']-cost,'cost':cost,
            **{k:getattr(self.current,k) for k in ('actions_used','gradient_steps','gradient_examples','labels_used','invalid_actions')},
            'feedback_evaluations':self.current.evaluations,'query_evaluations':3*len(self.stages),
            'backend_usage':{k:getattr(self.current,k) for k in ('training_tokens','diagnostic_tokens','evaluations',
                'solver_calls','solver_tokens','checkpoint_saves','checkpoint_restores')},
            'continual':{'family_order':list(self.sequence_families),'visited_tasks':len(visited),'total_tasks':len(self.stages),'backward_transfer':bwt,
                'mean_forgetting':forgetting,'initial':initial,'at_task_end':diagonal,'final':final},
            'private_evaluation_usage':private_usage}
        family_scores={}
        for family in sorted(set(self.sequence_families)):
            ids=[i for i,f in enumerate(self.sequence_families) if f==family]
            family_scores[family]={'tasks':len(ids),'initial_score':sum(initial[i]['score'] for i in ids)/len(ids),
                'at_task_end_score':sum(diagonal[i]['score'] for i in ids)/len(ids),
                'final_score':sum(final[i]['score'] for i in ids)/len(ids)}
        self._result['continual']['family_scores']=family_scores
        self._result['backend_usage'].update(replay_gradient_steps=self.replay_gradient_steps,replay_examples=self.replay_examples,replay_writes=self.replay_writes)
        if any(stage.task.retention for stage in self.stages):
            probes=[p for s in self.stages for p in s.task.retention]
            self._result['retention']={'initial':self.engine.evaluate(self.engine.initial_state(),probes),
                'final':self.engine.evaluate(final_state,probes)}
        return copy.deepcopy(self._result)


def teacher_plan(episode):
    branch=episode.clone();plan=[]
    if branch.replay_slots and branch.replay_enabled:
        while not branch.done:
            action=continual_policy(branch.snapshot())['action']
            branch.step(action);plan.append(action)
        return {'plan':plan}
    while not branch.done:
        remaining=branch.config.action_budget-branch.actions_used
        tasks_left=len(branch.stages)-branch.index
        # Reserve roughly equal action budgets for later tasks.
        allocation=max(1,remaining//tasks_left)
        work=branch.current.clone()
        work.config=replace(work.config,action_budget=work.actions_used+max(1,allocation-1))
        actions=(joint_teacher_plan(work) if work.training_enabled else harness_teacher(work))['plan']
        for action in actions:
            if action['op']=='stop' or branch.done:
                break
            branch.step(action);plan.append(action)
        if branch.done:
            break
        action={'op':'advance_task'} if branch.index+1<len(branch.stages) else {'op':'stop'}
        branch.step(action);plan.append(action)
    return {'plan':plan}


def continual_policy(obs):
    """Fixed one-update-per-task baseline, keeping stage-local progress in public history."""
    if obs.get('replay_buffer',{}).get('enabled') and obs['replay_buffer']['slots']:
        return replay_policy(obs)
    allowed=obs['actions']['allowed']
    last=obs['last_operation']
    if last is None and 'configure' in allowed:
        action={'op':'configure','recipe':{**DEFAULT,'context_mode':'source'}}
    elif last in (None,'configure') and 'train' in allowed and obs['budgets']['gradient_steps_remaining']>0 and obs['budgets']['training_examples_remaining']>=len(obs['support']):
        action={'op':'train','steps':1,'lr':.0002,'optimizer':'adamw'}
    elif last in ('configure','train') and obs['budgets']['evaluations_remaining']:
        action={'op':'evaluate'}
    else:
        action={'op':'advance_task'} if obs['sequence']['task_index']+1<obs['sequence']['tasks'] else {'op':'stop'}
    return {'action':action,'memory':''}


def replay_policy(obs):
    """Fixed bounded replay schedule; learning policies can choose other samples."""
    last=obs['last_operation'];allowed=obs['actions']['allowed']
    buffer=obs['replay_buffer'];stage=obs['sequence']['task_index']
    prior=[r['slot'] for r in buffer['entries'] if r['task_index']<stage]
    saved=any(r['task_index']==stage for r in buffer['entries'])
    gradients=obs['budgets']['gradient_steps_remaining']
    examples=obs['budgets']['training_examples_remaining']
    if last is None and 'configure' in allowed:
        action={'op':'configure','recipe':{**DEFAULT,'context_mode':'source'}}
    elif last in (None,'configure') and not saved and 'remember' in allowed:
        action={'op':'remember','slot':stage%buffer['slots'],'support_id':0}
    elif last in (None,'configure','remember') and 'train' in allowed and gradients and examples>=len(obs['support']):
        action={'op':'train','steps':1,'lr':.0002,'optimizer':'adamw'}
    elif last=='train' and prior and 'replay' in allowed and gradients and examples>=len(prior[:2])+1:
        action={'op':'replay','slots':prior[:2],'current_ids':[0],'steps':1,'lr':.0002,'optimizer':'adamw'}
    elif last in ('train','replay','remember','configure') and obs['budgets']['evaluations_remaining']:
        action={'op':'evaluate'}
    else:
        action={'op':'advance_task'} if stage+1<obs['sequence']['tasks'] else {'op':'stop'}
    return {'action':action,'memory':''}
