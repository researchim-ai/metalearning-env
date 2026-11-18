"""Adapt a frozen student's bounded inference recipe, never execute generated code."""
import copy
from dataclasses import asdict
import hashlib
import json

from .llm_tasks import sample_text_task
from .student import student_engine
from .session import finite_number

REVISION = 'harness-v8-causal-selection-teacher'
OPS = ('configure', 'evaluate', 'reset', 'stop')
DEFAULT = {'instruction':'', 'context_mode':'none', 'ids':[], 'strategy':'direct'}


def revision_question(question,draft):
    return question+"\nDraft answer: "+draft+"\nCheck the draft against the instructions and evidence. Correct any mistake. Output only the final answer."


class HarnessEpisode:
    def __init__(self, config, seed, family=None):
        if type(config.backend_options.get('teacher_support_search',False)) is not bool:
            raise ValueError('teacher_support_search must be boolean')
        self.training_enabled = config.backend_options.get('enable_training',False)
        if type(self.training_enabled) is not bool:
            raise ValueError('enable_training must be boolean')
        self.checkpoint_slots = config.backend_options.get('checkpoint_slots',0)
        if type(self.checkpoint_slots) is not int or not 0 <= self.checkpoint_slots <= 8:
            raise ValueError('checkpoint_slots must be in [0,8]')
        self.checkpoint_bytes_limit = config.backend_options.get('checkpoint_bytes',268435456)
        if type(self.checkpoint_bytes_limit) is not int or self.checkpoint_bytes_limit < 1:
            raise ValueError('checkpoint_bytes must be positive')
        self.checkpoints = {}
        self.checkpoints_enabled = True
        self.checkpoint_saves = self.checkpoint_restores = 0
        expected = ({'checkpoint','restore','delete_checkpoint'} if self.checkpoint_slots else set()) | set(OPS) | ({'train'} if self.training_enabled else set())
        if set(config.allowed_ops) != expected:
            raise ValueError('harness operations must match enable_training')
        self.adaptation_mode = 'both'
        self.train_selection_mode = 'selected'
        self.training_token_budget = config.backend_options.get('training_token_budget',8192)
        if type(self.training_token_budget) is not int or self.training_token_budget < 1:
            raise ValueError('training_token_budget must be positive')
        self.training_tokens = self.diagnostic_tokens = self.state_version = 0
        self.last_update = {}
        self.config, self.seed = config, seed
        self.task = sample_text_task(config,seed,family)
        self.family = self.task.family
        self.engine = student_engine(config.backend_options['student'])
        self.state = self.engine.initial_state()
        self.recipe = copy.deepcopy(DEFAULT)
        self.evaluation_budget = config.backend_options.get('evaluation_budget',3)
        if type(self.evaluation_budget) is not int or not 0 <= self.evaluation_budget <= 32:
            raise ValueError('evaluation_budget must be in [0,32]')
        self.token_cost = finite_number(config.backend_options.get('cost_per_1k_training_tokens',.0001),0.,1.,'cost_per_1k_training_tokens')
        self.call_cost = finite_number(config.backend_options.get('solver_call_cost',.001),0.,1.,'solver_call_cost')
        self.actions_used = self.invalid_actions = self.evaluations = 0
        self.gradient_steps = self.gradient_examples = self.labels_used = 0
        self.solver_calls = self.solver_tokens = 0
        self.total_cost = 0.
        self.done, self._result = False, None
        self.events, self.history = [], []
        self.feedback, usage = self._score(self.task.feedback, self.recipe)
        self.initial_feedback = dict(self.feedback)
        self.feedback_recipe = copy.deepcopy(DEFAULT)
        self.feedback_state_version = 0
        self.initialization_usage = usage
        self._initial_query_cache = {}
        self.fingerprint = hashlib.sha256(json.dumps({'revision':REVISION,'config':asdict(config),
            'task':asdict(self.task),'student':self.engine.fingerprint},sort_keys=True).encode()).hexdigest()

    def clone(self):
        result = object.__new__(type(self))
        for key,value in self.__dict__.items():
            setattr(result,key,value if key in ('engine','_initial_query_cache') else copy.deepcopy(value))
        return result

    def _context(self,recipe):
        context = self.engine.context(self.task.source,[self.task.support[i] for i in recipe['ids']],recipe['context_mode'])
        context = (recipe['instruction']+'\n\n'+context).strip()
        if len(self.engine.tokenizer(context,add_special_tokens=False)['input_ids']) > self.engine.context_limit:
            raise ValueError('Instruction plus context exceeds context_tokens')
        return context

    def _question(self,question,draft):
        return revision_question(question,draft)

    def _validate(self,recipe):
        if not isinstance(recipe,dict) or set(recipe)!=set(DEFAULT):
            raise ValueError('Recipe requires instruction, context_mode, ids, strategy')
        if not isinstance(recipe['instruction'],str) or len(recipe['instruction'])>512:
            raise ValueError('instruction must be a string of at most 512 characters')
        if recipe['context_mode'] not in ('none','source','examples','source_examples') or recipe['strategy'] not in ('direct','revise'):
            raise ValueError('Unknown context mode or strategy')
        ids=recipe['ids']
        if not isinstance(ids,list) or any(type(i) is not int or not 0<=i<len(self.task.support) for i in ids) or len(set(ids))!=len(ids):
            raise ValueError('ids must be unique support indices')
        context=self._context(recipe)
        # Validate only public examples here. Hidden query data is never used to
        # accept/reject an action. Deployment overflow is scored as failure.
        for row in self.task.support:
            self.engine.encode(row,context)
        return context

    def _score(self,rows,recipe,state=None):
        state = self.state if state is None else state
        context=self._context(recipe)
        if recipe["strategy"] == "direct":
            return self._score_direct(rows,context,state)
        # Generate independent drafts together, then evaluate their revisions.
        valid=[]
        for row in rows:
            length=len(self.engine.tokenizer(self.engine.prompt(row['input'],context),add_special_tokens=False)['input_ids'])
            if length+self.engine.options.get('max_answer_tokens',16)<=self.engine.max_length:
                valid.append(row)
        failed=len(rows)-len(valid)
        keys=('score','loss','content_loss','content_score')+(('exact_match',) if self.config.backend_options.get('query_exact_match',False) else ())
        sums={k:failed*(100. if k in ('loss','content_loss') else 0.) for k in keys}
        calls,tokens=len(rows),0
        if valid:
            drafts=self.engine.generate_many(state,[row['input'] for row in valid],context)
            revised=[{'input':self._question(row['input'],draft['answer']),'output':row['output']}
                     for row,draft in zip(valid,drafts)]
            values,usage=self._score_direct(revised,context,state)
            for key in keys:
                sums[key]+=len(valid)*values[key]
            calls+=usage['solver_calls']
            tokens=usage['solver_tokens']+sum(d['prompt_tokens']+d['completion_tokens'] for d in drafts)
        return {k:v/len(rows) for k,v in sums.items()},{'solver_calls':calls,'solver_tokens':tokens}

    def _score_direct(self,rows,context,state):
        """Batch likelihood forwards; preserve per-question logical costs.

        Validate lengths first so one oversized hidden example cannot fail a
        whole batch or cause partially executed generation to be counted twice.
        """
        exact=self.config.backend_options.get('query_exact_match',False)
        valid=[]
        generation_prompt_tokens=0
        for row in rows:
            try:
                encoded=self.engine.encode(row,context)
                if exact and encoded[2]+self.engine.options.get('max_answer_tokens',16)>self.engine.max_length:
                    raise ValueError('Student generation exceeds max_length')
                valid.append(row)
                if exact:
                    generation_prompt_tokens+=encoded[2]
            except ValueError as exc:
                if 'exceeds' not in str(exc):
                    raise
        keys=('score','loss','content_loss','content_score')+(('exact_match',) if exact else ())
        count=len(rows)
        failed=count-len(valid)
        sums={k:failed*(100. if k in ('loss','content_loss') else 0.) for k in keys}
        tokens=0
        if valid:
            value=self.engine.evaluate(state,valid,context,exact=exact)
            for key in keys:
                sums[key]+=len(valid)*value[key]
            tokens=value['tokens']+generation_prompt_tokens+value.get('generation_tokens',0)
        return {k:v/count for k,v in sums.items()}, {
            'solver_calls':count*(1+int(exact)), 'solver_tokens':tokens}

    def backend_caps(self):
        return {'evaluations':self.evaluation_budget,'training_tokens':self.training_token_budget,
                'solver_calls':self.evaluation_budget*len(self.task.feedback)*(2+int(self.config.backend_options.get('query_exact_match',False)))}

    def budgets(self):
        return {'actions_remaining':self.config.action_budget-self.actions_used,
            'evaluations_remaining':self.evaluation_budget-self.evaluations,
            'gradient_steps_remaining':self.config.gradient_budget-self.gradient_steps,
            'training_examples_remaining':self.config.example_budget-self.gradient_examples,
            'training_tokens_remaining':self.training_token_budget-self.training_tokens,'labels_remaining':0}

    def snapshot(self):
        return {'backend':'harness','kind':'joint_student_harness' if self.training_enabled else 'frozen_student_harness','task':self.family,
            'description':self.task.description,'source':self.task.source,'support':copy.deepcopy(self.task.support),
            'recipe':copy.deepcopy(self.recipe),'feedback':dict(self.feedback),
            'feedback_recipe':copy.deepcopy(self.feedback_recipe),'actions_used':self.actions_used,
            'student_state_version':self.state_version,'feedback_state_version':self.feedback_state_version,
            'adaptation_mode':self.adaptation_mode,'train_selection_mode':self.train_selection_mode,'diagnostics':copy.deepcopy(self.last_update),
            'feedback_note':'Metrics refer to the last explicit evaluation, not necessarily the current recipe.',
            'budgets':self.budgets(),'recent_history':copy.deepcopy(self.history[-3:]),'done':self.done,
            'checkpoints':{'enabled':self.checkpoints_enabled,'slots':self.checkpoint_slots,'tensor_bytes_limit':self.checkpoint_bytes_limit,
                'tensor_bytes_used':sum(self._tensor_bytes(c) for c in self.checkpoints.values()),
                'occupied_slots':sorted(self.checkpoints)},
            'limits':{'instruction_chars':512,'context_tokens':self.engine.context_limit},
            'costs':{'total':self.total_cost,'per_action':self.config.action_cost,'per_solver_call':self.call_cost,'per_gradient_step':self.config.gradient_cost,
                     'per_1k_training_tokens':self.token_cost,
                     'deployment_note':'Final recipe pays 1 call per question for direct, 2 for revise, averaged per question. Private scoring overhead is logged separately.'},
            'actions':{'allowed':[op for op in self.config.allowed_ops if not (op in ('checkpoint','restore','delete_checkpoint') and not self.checkpoints_enabled) and not (op=='train' and self.adaptation_mode in ('harness_only','neither')) and not (op=='configure' and self.adaptation_mode in ('weights_only','neither'))],
                'checkpoint':{'op':'checkpoint','slot':0},'restore':{'op':'restore','slot':0},
                'delete_checkpoint':{'op':'delete_checkpoint','slot':0},
                'train':{'op':'train','steps':1,'lr':.0002,'optimizer':'adamw',
                         'note':('all_support intervention: valid ids are accepted but train uses every current support example. Replay selection is unchanged. ' if self.train_selection_mode=='all_support' else '')+'Optional ids: nonempty unique support indices; omit to train on all support. Current recipe context is still used; choose context_mode=none to exclude other examples. Feedback requires evaluate.'},'configure':{'op':'configure','recipe':copy.deepcopy(DEFAULT)},
                'context_modes':['none','source','examples','source_examples'],'strategies':['direct','revise'],
                'evaluate':{'op':'evaluate'},'reset':{'op':'reset'},'stop':{'op':'stop'}}}

    @staticmethod
    def _tensor_bytes(value):
        import torch
        if isinstance(value,torch.Tensor):
            return value.numel()*value.element_size()
        if isinstance(value,dict):
            return sum(HarnessEpisode._tensor_bytes(v) for v in value.values())
        if isinstance(value,(list,tuple)):
            return sum(HarnessEpisode._tensor_bytes(v) for v in value)
        return 0

    def _checkpoint(self,op,slot):
        if not self.checkpoints_enabled:
            raise ValueError('Checkpoints disabled by ablation')
        if type(slot) is not int or not 0 <= slot < self.checkpoint_slots:
            raise ValueError('Invalid checkpoint slot')
        if op=='delete_checkpoint':
            self.checkpoints.pop(slot,None)
            return
        if op=='checkpoint':
            saved={name:getattr(self,name) for name in ('state','recipe','last_update','feedback',
                'feedback_recipe','state_version','feedback_state_version','adaptation_mode')}
            required=self._tensor_bytes(saved)+sum(self._tensor_bytes(v) for k,v in self.checkpoints.items() if k!=slot)
            if required>self.checkpoint_bytes_limit:
                raise ValueError('Checkpoint tensor byte budget exceeded')
            self.checkpoints[slot]=copy.deepcopy(saved)
            self.checkpoint_saves+=1
            return
        if slot not in self.checkpoints:
            raise ValueError('Checkpoint slot is empty')
        saved=self.checkpoints[slot]
        if saved['adaptation_mode']!=self.adaptation_mode:
            raise ValueError('Checkpoint belongs to another adaptation mode')
        restored=copy.deepcopy(saved)
        self.state_version+=1
        for name in ('state','recipe','last_update','feedback','feedback_recipe'):
            setattr(self,name,restored[name])
        self.feedback_state_version=self.state_version if saved['feedback_state_version']==saved['state_version'] else -1
        self.checkpoint_restores+=1

    def _train(self,action,rows=None,context=None):
        if not self.training_enabled or set(action)-{'op','steps','lr','optimizer','ids'}:
            raise ValueError('Unsupported train action')
        steps=action.get('steps',1)
        if type(steps) is not int or not 1 <= steps <= self.config.gradient_budget-self.gradient_steps:
            raise ValueError('Gradient budget exceeded')
        if 'ids' in action:
            ids = action['ids']
            if rows is not None or not isinstance(ids,list) or not ids or any(type(i) is not int or not 0 <= i < len(self.task.support) for i in ids) or len(set(ids)) != len(ids):
                raise ValueError('Train ids must be nonempty unique support indices')
            rows = self.task.support if self.train_selection_mode == 'all_support' else [self.task.support[i] for i in ids]
        rows=self.task.support if rows is None else rows
        count=len(rows)
        if steps*count > self.config.example_budget-self.gradient_examples:
            raise ValueError('Training example budget exceeded')
        lr=finite_number(action.get('lr',.0002),1e-6,.01,'lr')
        kind=action.get('optimizer','adamw')
        if kind not in ('adamw','sgd'):
            raise ValueError('Unknown optimizer')
        context=self._context(self.recipe) if context is None else context
        encoded=[self.engine.encode(row,context) for row in rows]
        tokens=steps*sum(len(row[0]) for row in encoded)
        if tokens>self.training_token_budget-self.training_tokens:
            raise ValueError('Training token budget exceeded')
        self.gradient_steps+=steps
        self.gradient_examples+=steps*count
        self.training_tokens+=tokens
        self.total_cost+=steps*self.config.gradient_cost+tokens/1000*self.token_cost
        # Work is reserved before execution; failed updates cannot refund it.
        state=self.engine.train(self.state,encoded,steps,lr,kind,0.)
        self.state=state
        self.state_version+=1
        self.last_update=dict(state['diagnostics'])
        self.diagnostic_tokens+=self.last_update.pop('diagnostic_tokens',0)

    def step(self,action):
        if self.done:
            raise RuntimeError('Episode ended')
        self.actions_used+=1
        before=self.total_cost
        self.total_cost+=self.config.action_cost
        valid,error=True,None
        try:
            if not isinstance(action,dict) or action.get('op') not in self.config.allowed_ops:
                raise ValueError('Unknown harness operation')
            op=action['op']
            if op=='train' and self.adaptation_mode in ('harness_only','neither'):
                raise ValueError('Weight adaptation disabled by ablation')
            if op=='configure' and self.adaptation_mode in ('weights_only','neither'):
                raise ValueError('Harness adaptation disabled by ablation')
            fields = {'op','slot'} if op in ('checkpoint','restore','delete_checkpoint') else ({'op','recipe'} if op=='configure' else {'op'})
            if op!='train' and set(action)!=fields:
                raise ValueError('Unexpected action fields')
            if op in ('checkpoint','restore','delete_checkpoint'):
                self._checkpoint(op,action['slot'])
            elif op=='train':
                self._train(action)
            elif op=='configure':
                self._validate(action['recipe'])
                self.recipe=copy.deepcopy(action['recipe'])
            elif op=='evaluate':
                if self.evaluations>=self.evaluation_budget:
                    raise ValueError('Evaluation budget exhausted')
                self.evaluations+=1
                self.feedback,usage=self._score(self.task.feedback,self.recipe)
                self.feedback_recipe=copy.deepcopy(self.recipe)
                self.feedback_state_version=self.state_version
                self.solver_calls+=usage['solver_calls']
                self.solver_tokens+=usage['solver_tokens']
                self.total_cost+=self.call_cost*usage['solver_calls']
            elif op=='reset':
                self.recipe=copy.deepcopy(DEFAULT)
                self.state=self.engine.initial_state()
                self.state_version+=1
                self.last_update={}
                self.feedback_state_version=self.state_version
                self.feedback=dict(self.initial_feedback)
                self.feedback_recipe=copy.deepcopy(DEFAULT)
            else:
                self.done=True
        except (ValueError,TypeError,KeyError,OverflowError,FloatingPointError) as exc:
            valid,error=False,str(exc)[:200]
            self.invalid_actions+=1
            self.total_cost+=self.config.invalid_cost
        self.done=self.done or self.actions_used>=self.config.action_budget
        event={'valid':valid,'error':error,'feedback':dict(self.feedback),'budgets':self.budgets(),
               'reward':-(self.total_cost-before),'done':self.done}
        self.events.append(copy.deepcopy(event))
        self.history.append({'action':copy.deepcopy(action) if valid else {'op':'invalid'},'feedback':dict(self.feedback)})
        return event

    def finish(self):
        self.done=True
        if self._result is None:
            if not self._initial_query_cache:
                initial,usage=self._score(self.task.query,DEFAULT,self.engine.initial_state())
                self._initial_query_cache.update(metrics=initial,usage=usage)
            initial=self._initial_query_cache['metrics']
            final,usage=self._score(self.task.query,self.recipe)
            deployment_cost=self.call_cost*(2 if self.recipe['strategy']=='revise' else 1)
            cost=self.total_cost+deployment_cost
            self._result={'initial_query':dict(initial),'final_query':final,'query_gain':final['score']-initial['score'],
                'meta_return':final['score']-initial['score']-cost,'cost':cost,'deployment_cost':deployment_cost,
                'actions_used':self.actions_used,'gradient_steps':self.gradient_steps,'gradient_examples':self.gradient_examples,'labels_used':0,
                'invalid_actions':self.invalid_actions,'feedback_evaluations':self.evaluations,'query_evaluations':2,
                'backend_usage':{'checkpoint_saves':self.checkpoint_saves,'checkpoint_restores':self.checkpoint_restores,'training_tokens':self.training_tokens,'diagnostic_tokens':self.diagnostic_tokens,'evaluations':self.evaluations,'solver_calls':self.solver_calls,'solver_tokens':self.solver_tokens},
                'private_evaluation_usage':{'initial':dict(self._initial_query_cache['usage']),'final':usage},
                'recipe':copy.deepcopy(self.recipe)}
            if self.task.retention:
                self._result['retention']={
                    'initial':self.engine.evaluate(self.engine.initial_state(),self.task.retention),
                    'final':self.engine.evaluate(self.state,self.task.retention)}
        return copy.deepcopy(self._result)


def harness_policy(obs):
    """Fixed source-context baseline: deliberately not a learned optimizer."""
    if obs['adaptation_mode'] in ('weights_only','neither'):
        action={'op':'stop'}
    elif obs['actions_used']==0:
        action={'op':'configure','recipe':{**DEFAULT,'context_mode':'source'}}
    elif obs['actions_used']==1 and obs['budgets']['evaluations_remaining']:
        action={'op':'evaluate'}
    else:
        action={'op':'stop'}
    return {'action':action,'memory':''}


def teacher_plan(episode):
    """Bounded public-feedback search; no query scoring, no privileged task facts."""
    if episode.training_enabled:
        return joint_teacher_plan(episode)
    if episode.adaptation_mode in ('weights_only','neither'):
        return {'plan':[{'op':'stop'}]}
    branch=episode.clone()
    best=copy.deepcopy(DEFAULT)
    best_score=branch.initial_feedback['score']-branch.call_cost
    plan=[]
    recipes=[{**DEFAULT,'context_mode':'source'},
             {**DEFAULT,'context_mode':'examples','ids':list(range(min(2,len(branch.task.support))))},
             {**DEFAULT,'context_mode':'source','strategy':'revise'}]
    for recipe in recipes:
        # Leave one action for restoring the winning recipe.
        if branch.evaluations>=branch.evaluation_budget or branch.config.action_budget-branch.actions_used<3:
            break
        try:
            branch._validate(recipe)
        except ValueError:
            continue
        action={'op':'configure','recipe':recipe}
        event=branch.step(action)
        plan.append(action)
        if not event['valid']:
            continue
        action={'op':'evaluate'}
        branch.step(action)
        plan.append(action)
        score=branch.feedback['score']-branch.call_cost*(2 if recipe['strategy']=='revise' else 1)
        if score>best_score:
            best_score,best=score,copy.deepcopy(recipe)
    if not branch.done:
        plan.append({'op':'configure','recipe':best})
    return {'plan':plan}


def joint_teacher_plan(episode):
    """Small causal recipe+update demonstration, selected by public feedback."""
    if episode.config.backend_options.get('teacher_support_search',False):
        searched = selection_teacher_plan(episode)
        if searched is not None:
            return searched
    branch=episode.clone()
    plan=[]
    def apply(action):
        if branch.done:
            return False
        event=branch.step(action)
        plan.append(action)
        return event['valid']
    if branch.adaptation_mode=='neither':
        return {'plan':[{'op':'stop'}]}
    if branch.adaptation_mode!='weights_only':
        recipe={**DEFAULT,'context_mode':'source'}
        try:
            branch._validate(recipe)
        except ValueError:
            recipe=copy.deepcopy(DEFAULT)
        apply({'op':'configure','recipe':recipe})
    before=branch.feedback['score']
    if not branch.done and branch.evaluations<branch.evaluation_budget:
        apply({'op':'evaluate'})
        before=branch.feedback['score']
    saved=copy.deepcopy(branch.recipe)
    # Leave space to evaluate and, if needed, restore the untrained recipe.
    if (branch.adaptation_mode!='harness_only' and not branch.done
            and branch.config.action_budget-branch.actions_used>=4
            and branch.evaluations<branch.evaluation_budget
            and branch.config.gradient_budget and branch.config.example_budget>=len(branch.task.support)):
        checkpointed=False
        if branch.checkpoints_enabled and branch.checkpoint_slots and branch.config.action_budget-branch.actions_used>=5:
            checkpointed=apply({'op':'checkpoint','slot':0})
        trained=apply({'op':'train','steps':1,'lr':.0002,'optimizer':'adamw'})
        if trained and apply({'op':'evaluate'}) and branch.feedback['score']<before:
            apply({'op':'restore','slot':0} if checkpointed else {'op':'reset'})
            if not checkpointed and saved!=DEFAULT and branch.adaptation_mode!='weights_only':
                apply({'op':'configure','recipe':saved})
    if not branch.done:
        plan.append({'op':'stop'})
    return {'plan':plan}


def selection_teacher_plan(episode):
    """Paid sequential subset search, including all exploration in the trace.

    Return None when capabilities cannot support a reversible search, allowing
    the caller to use its ordinary single-update demonstration.
    """
    if (not episode.training_enabled or episode.adaptation_mode in ('harness_only','neither')
            or episode.train_selection_mode != 'selected' or not episode.checkpoints_enabled
            or episode.checkpoint_slots < 2 or episode.checkpoints
            or len(episode.task.support) < 2
            or episode.config.action_budget-episode.actions_used < 8
            or episode.evaluation_budget-episode.evaluations < 2):
        return None
    branch=episode.clone()
    plan=[]
    def apply(action):
        event=branch.step(action)
        plan.append(action)
        return event['valid']
    # Read the score only when it describes the current weights and recipe.
    if branch.feedback_state_version != branch.state_version or branch.feedback_recipe != branch.recipe:
        if not apply({'op':'evaluate'}):
            return {'plan':plan}
    best_score=branch.feedback['score']
    best_slot=0
    if not apply({'op':'checkpoint','slot':0}):
        return {'plan':plan}
    n=len(branch.task.support)
    candidates=[list(range(0,n,2)),list(range(1,n,2)),list(range(n))]
    for index,ids in enumerate(candidates):
        # Reserve restore-best + stop, and potentially checkpoint-new-best.
        required=6 if index else 5
        if (branch.done or branch.config.action_budget-branch.actions_used < required
                or branch.evaluations>=branch.evaluation_budget
                or branch.gradient_steps>=branch.config.gradient_budget
                or branch.gradient_examples+len(ids)>branch.config.example_budget):
            break
        context=branch._context(branch.recipe)
        try:
            tokens=sum(len(branch.engine.encode(branch.task.support[i],context)[0]) for i in ids)
        except ValueError:
            continue
        if branch.training_tokens+tokens>branch.training_token_budget:
            continue
        if index and not apply({'op':'restore','slot':0}):
            break
        if not apply({'op':'train','ids':ids,'steps':1,'lr':.0002,'optimizer':'adamw'}):
            break
        if not apply({'op':'evaluate'}):
            break
        if branch.feedback['score']>best_score:
            if not apply({'op':'checkpoint','slot':1}):
                break
            best_score=branch.feedback['score']
            best_slot=1
    if not branch.done:
        apply({'op':'restore','slot':best_slot})
    if not branch.done:
        apply({'op':'stop'})
    return {'plan':plan}


def joint_policy(obs):
    """Fixed one-update comparator, respecting each ablation's capabilities."""
    allowed=obs['actions']['allowed']
    if obs['actions_used']==0 and 'configure' in allowed:
        action={'op':'configure','recipe':{**DEFAULT,'context_mode':'source'}}
    elif ('train' in allowed and obs['student_state_version']==0
          and obs['budgets']['gradient_steps_remaining']>0
          and obs['budgets']['training_examples_remaining']>=len(obs['support'])):
        action={'op':'train','steps':1,'lr':.0002,'optimizer':'adamw'}
    elif (obs['budgets']['evaluations_remaining'] and
          (obs['feedback_state_version']!=obs['student_state_version'] or obs['feedback_recipe']!=obs['recipe'])):
        action={'op':'evaluate'}
    else:
        action={'op':'stop'}
    return {'action':action,'memory':''}
