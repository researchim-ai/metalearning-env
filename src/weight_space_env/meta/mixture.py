"""Explicit cross-backend task mixtures; split/seed cannot be overridden by children."""
from dataclasses import replace

import torch

from .tasks import rng

REVISION = "meta-backend-mixture-v1"


def backend_configs(config):
    if config.backend != "mixture":
        return {config.backend:config}
    specs = config.backend_options.get("backends",{})
    if not isinstance(specs,dict) or not specs:
        raise ValueError("mixture requires backend_options.backends specifications")
    names = {}
    for qualified in config.families:
        if not isinstance(qualified,str) or qualified.count("/") != 1:
            raise ValueError("Mixture families must be backend/family")
        backend,family = qualified.split("/")
        if not family or backend == "mixture" or backend not in specs:
            raise ValueError("Unknown or recursive mixture backend")
        names.setdefault(backend,[]).append(family)
    result = {}
    for backend,families in names.items():
        spec = specs[backend]
        if not isinstance(spec,dict) or set(spec)&{"backend","families","split","seed"}:
            raise ValueError("Child specs cannot override backend/families/split/seed")
        shared = {k:v for k,v in config.backend_options.items() if k != "backends"}
        overrides = {k:v for k,v in spec.items() if k != "backend_options"}
        options = {**spec.get("backend_options",{}),**shared}
        child = replace(config,backend=backend,families=tuple(families),backend_options=options,**overrides)
        if backend == "policy_repair":
            child = replace(child,policy_env={**child.policy_env,"tasks":tuple(families)})
        result[backend] = child
    return result


class MixtureEpisode:
    def __init__(self,root,qualified,inner):
        self.root,self.family,self.inner = root,qualified,inner

    @property
    def config(self):
        return self.inner.config

    def __getattr__(self,name):
        return getattr(self.inner,name)

    def clone(self):
        return MixtureEpisode(self.root,self.family,self.inner.clone())

    def snapshot(self):
        return {**self.inner.snapshot(),"backend":self.inner.config.backend,"task_family":self.family}

    def step(self,action):
        return self.inner.step(action)

    def finish(self):
        return self.inner.finish()


def create_mixture(config,seed,family=None):
    from .backends import create_episode
    children = backend_configs(config)
    qualified = family or config.families[int(torch.randint(len(config.families),(),generator=rng(seed,config.split,"mixture-family")))]
    if qualified not in config.families:
        raise ValueError("Requested mixture family is not configured")
    backend,local = qualified.split("/")
    return MixtureEpisode(config,qualified,create_episode(children[backend],seed,local))
