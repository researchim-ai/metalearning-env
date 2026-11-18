"""Bounded explicit memory over a disappearing event stream.

Inspired by memory-management environments, not a CAMP/Uni-Mem reproduction.
Only terminal scoring reads answer labels. No filesystem or code execution.
"""
import copy
from dataclasses import asdict
import hashlib
import json

import torch

from .tasks import rng

REVISION = 'stream-memory-v1'
DESCRIPTIONS = {
    'delayed_recall': 'Remember arbitrary facts after their source events disappear.',
    'fact_revision': 'Keep the highest-revision fact despite out-of-order updates.',
    'scoped_recall': 'Keep facts with identical names in separate scopes.'}
OPS = ('advance', 'put', 'get', 'delete', 'answer', 'stop')


class StreamMemoryEpisode:
    def __init__(self, config, seed, family=None):
        self.config, self.seed = config, seed
        self.family = family or config.families[int(torch.randint(len(config.families), (), generator=rng(seed, config.split, 'memory-family')))]
        if self.family not in DESCRIPTIONS:
            raise ValueError('Unknown stream_memory family')
        if set(config.allowed_ops) != set(OPS):
            raise ValueError('stream_memory requires advance, put, get, delete, answer, stop')
        options = config.backend_options
        difficulty = options.get('difficulty', 0)
        if type(difficulty) is not int or not 0 <= difficulty <= 2:
            raise ValueError('difficulty must be 0, 1 or 2')
        self.slots = options.get('memory_slots', 8)
        self.char_limit = options.get('storage_chars', 512)
        self.storage_enabled = options.get('storage_enabled', True)
        if type(self.storage_enabled) is not bool:
            raise ValueError('storage_enabled must be boolean')
        if type(self.slots) is not int or not 0 <= self.slots <= 64:
            raise ValueError('memory_slots must be in [0,64]')
        if type(self.char_limit) is not int or not 0 <= self.char_limit <= 8192:
            raise ValueError('storage_chars must be in [0,8192]')
        count = 3 + difficulty + (config.split == 'test_ood')
        generator = rng(seed, config.split, 'memory-events')
        self.keys = [(f'scope{i % 2}/name{i // 2}' if self.family == 'scoped_recall' else f'item{i}') for i in range(count)]
        stream = []
        self._labels = {}
        for key in self.keys:
            revisions = 3 if self.family == 'fact_revision' else 1
            for revision in range(revisions):
                value = str(int(torch.randint(100000, 1000000, (), generator=generator)))
                stream.append({'key': key, 'value': value, 'revision': revision})
                self._labels[key] = value
        order = torch.randperm(len(stream), generator=generator).tolist()
        self._stream = [stream[i] for i in order]
        query_generator = rng(seed, config.split, 'memory-requests')
        order = torch.randperm(count, generator=query_generator).tolist()
        self._requests = [self.keys[i] for i in order[:min(config.query_size, count)]]
        self.cursor = self.request_index = 0
        self.store, self._answers = {}, {}
        self.read_result = None
        self.actions_used = self.invalid_actions = 0
        self.gradient_steps = self.gradient_examples = self.labels_used = 0
        self.reads = self.writes = self.deletes = self.peak_chars = 0
        self.events, self.history = [], []
        self.total_cost = 0.
        self.done, self._result = False, None
        self.feedback = self.initial_feedback = {'score': 0.}
        self.fingerprint = hashlib.sha256(json.dumps({
            'revision': REVISION, 'config': asdict(config), 'stream': self._stream,
            'requests': self._requests}, sort_keys=True).encode()).hexdigest()

    def clone(self):
        return copy.deepcopy(self)

    @property
    def phase(self):
        return 'study' if self.cursor < len(self._stream) else 'answer'

    def backend_caps(self):
        # Reads/writes are cumulative; capacity is reported in observations instead.
        return {'reads': self.config.action_budget, 'writes': self.config.action_budget}

    def budgets(self):
        return {'actions_remaining': self.config.action_budget-self.actions_used,
                'gradient_steps_remaining': 0, 'training_examples_remaining': 0, 'labels_remaining': 0}

    def storage_size(self, store):
        return sum(len(k)+len(v['value'])+len(str(v['revision'])) for k,v in store.items())

    def snapshot(self):
        return {'backend': 'stream_memory', 'task': self.family, 'kind': 'stream_memory',
            'description': DESCRIPTIONS[self.family], 'phase': self.phase,
            'protocol': 'advance permanently hides the current event. Each model call gets a fresh context. Store values are visible only after get. Answers receive no correctness feedback until all attempts finish. Highest revision wins.',
            'current_event': copy.deepcopy(self._stream[self.cursor]) if self.phase == 'study' else None,
            'request': self._requests[self.request_index] if self.phase == 'answer' and self.request_index < len(self._requests) else None,
            'progress': {'events_seen': min(self.cursor+1,len(self._stream)), 'events_total': len(self._stream), 'answers_submitted': self.request_index, 'answers_total': len(self._requests)},
            'storage': {'enabled': self.storage_enabled, 'slots': self.slots, 'chars_limit': self.char_limit,
                'chars_used': self.storage_size(self.store),
                'directory': [{'key': k, 'revision': v['revision']} for k,v in sorted(self.store.items())],
                'read_result': copy.deepcopy(self.read_result)},
            'feedback': dict(self.feedback), 'budgets': self.budgets(), 'done': self.done,
            # Action payloads/old reads are intentionally absent, preventing a history side channel.
            'recent_history': copy.deepcopy(self.history[-1:]),
            'costs': {'total': self.total_cost, 'per_action': self.config.action_cost, 'invalid': self.config.invalid_cost},
            'actions': {'allowed': list(OPS), 'advance': {'op': 'advance'},
                'put': {'op': 'put', 'key': 'item0', 'value': '123456', 'revision': 0},
                'get': {'op': 'get', 'key': 'item0'}, 'delete': {'op': 'delete', 'key': 'item0'},
                'answer': {'op': 'answer', 'value': '123456'}, 'stop': {'op': 'stop'}}}

    def step(self, action):
        if self.done:
            raise RuntimeError('Episode ended')
        self.actions_used += 1
        self.total_cost += self.config.action_cost
        self.read_result = None
        valid, error = True, None
        try:
            if not isinstance(action, dict) or action.get('op') not in OPS:
                raise ValueError('Unknown memory operation')
            op = action['op']
            fields = {'advance': {'op'}, 'stop': {'op'}, 'put': {'op','key','value','revision'},
                      'get': {'op','key'}, 'delete': {'op','key'}, 'answer': {'op','value'}}[op]
            if set(action) != fields:
                raise ValueError('Unexpected operation fields')
            if op in ('get','put','delete'):
                if not self.storage_enabled:
                    raise ValueError('Explicit storage disabled')
                if not isinstance(action['key'], str) or not 1 <= len(action['key']) <= 64:
                    raise ValueError('key must contain 1..64 characters')
            if op in ('put','answer') and (not isinstance(action['value'],str) or len(action['value']) > 256):
                raise ValueError('value must be a string of at most 256 characters')
            if op == 'advance':
                if self.phase != 'study':
                    raise ValueError('Stream already ended')
                self.cursor += 1
            elif op == 'put':
                if type(action['revision']) is not int or not 0 <= action['revision'] <= 9999:
                    raise ValueError('revision must be an integer in [0,9999]')
                candidate = {**self.store, action['key']: {'value': action['value'], 'revision': action['revision']}}
                if len(candidate)>self.slots or self.storage_size(candidate)>self.char_limit:
                    raise ValueError('Storage capacity exceeded; delete or compress a record first')
                self.store = candidate
                self.writes += 1
                self.peak_chars = max(self.peak_chars,self.storage_size(self.store))
            elif op == 'get':
                self.read_result = {'key': action['key'], 'record': copy.deepcopy(self.store.get(action['key']))}
                self.reads += 1
            elif op == 'delete':
                self.store.pop(action['key'],None)
                self.deletes += 1
            elif op == 'answer':
                if self.phase != 'answer':
                    raise ValueError('Read the stream before answering')
                self._answers[self._requests[self.request_index]] = action['value']
                self.request_index += 1
                self.done = self.request_index == len(self._requests)
            else:
                self.done = True
        except (ValueError,TypeError,KeyError,OverflowError) as exc:
            valid, error = False, str(exc)
            self.invalid_actions += 1
            self.total_cost += self.config.invalid_cost
        self.done = self.done or self.actions_used >= self.config.action_budget
        event = {'valid': valid, 'error': error, 'feedback': dict(self.feedback), 'budgets': self.budgets(),
                 'done': self.done, 'reward': -self.config.action_cost-(0 if valid else self.config.invalid_cost)}
        self.events.append(copy.deepcopy(event))
        self.history.append({'action': {'op': action.get('op') if isinstance(action,dict) else 'invalid'}, 'valid': valid})
        return event

    def finish(self):
        self.done = True
        if self._result is None:
            score = sum(self._answers.get(k) == self._labels[k] for k in self._requests)/len(self._requests)
            self._result = {'initial_query': {'score':0.,'loss':1.,'exact_match':0.},
                'final_query': {'score':score,'loss':1-score,'exact_match':score}, 'query_gain':score,
                'meta_return':score-self.total_cost, 'cost':self.total_cost,
                'actions_used':self.actions_used,'gradient_steps':0,'gradient_examples':0,'labels_used':0,
                'invalid_actions':self.invalid_actions,'feedback_evaluations':0,'query_evaluations':1,
                'backend_usage':{'reads':self.reads,'writes':self.writes,'deletes':self.deletes},
                'storage_peak_chars':self.peak_chars}
        return copy.deepcopy(self._result)


def memory_policy(obs):
    """Stateless public-only teacher; all durable facts live in the explicit store."""
    store = obs['storage']
    if obs['phase'] == 'study':
        event = obs['current_event']
        previous = next((r for r in store['directory'] if r['key']==event['key']),None)
        if store['enabled'] and (previous is None or previous['revision'] < event['revision']):
            size = len(event['key'])+len(event['value'])+len(str(event['revision']))
            if previous or (len(store['directory']) < store['slots'] and store['chars_used']+size <= store['chars_limit']):
                action = {'op':'put',**event}
            else:
                action = {'op':'advance'}
        else:
            action = {'op':'advance'}
    else:
        read = store['read_result']
        if store['enabled'] and (read is None or read['key'] != obs['request']):
            action = {'op':'get','key':obs['request']}
        else:
            action = {'op':'answer','value':read['record']['value'] if read and read['record'] else ''}
    return {'action':action,'memory':''}
