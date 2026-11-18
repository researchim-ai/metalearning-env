"""Measure likelihood evaluation or generation, using repeated public feedback rows.

No controller training, query access, or quality claim. GPU timing synchronizes.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time

import torch

from weight_space_env.meta import create_episode
from weight_space_env.meta.config import meta_config
from weight_space_env.meta.harness import DEFAULT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument("--mode",choices=("likelihood","generation"),default="likelihood")
    parser.add_argument('--family',default='knowledge')
    parser.add_argument('--rows',type=int,default=24)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--batch-size',type=int,default=4)
    args=parser.parse_args()
    if min(args.rows,args.repeats,args.batch_size)<1:
        parser.error('rows/repeats/batch-size must be positive')
    torch.set_num_threads(1)
    root=json.loads(Path(args.config).read_text())
    cfg=meta_config(root)
    if cfg.backend!='harness':
        parser.error('Use a dedicated harness config')
    cfg=replace(cfg,backend_options={**cfg.backend_options,'query_exact_match':False,
        'student':{**cfg.backend_options['student'],'batch_size':args.batch_size}})
    episode=create_episode(cfg,123,args.family)
    rows=[episode.task.feedback[i%len(episode.task.feedback)] for i in range(args.rows)]
    def serial():
        if args.mode=="generation":
            return [episode.engine.generate(episode.state,row["input"]) for row in rows]
        values=[episode.engine.evaluate(episode.state,[row]) for row in rows]
        return {key:sum(v[key] for v in values)/len(values) for key in ('score','loss','content_loss','content_score')}
    def batched():
        if args.mode=="generation":
            return episode.engine.generate_many(episode.state,[row["input"] for row in rows])
        return episode._score(rows,DEFAULT)[0]
    def sync():
        if episode.engine.device.type=='cuda':
            torch.cuda.synchronize(episode.engine.device)
    serial();batched();sync()
    samples={'serial':[],'batched':[]}
    values={}
    for iteration in range(args.repeats):
        # Alternate order to reduce systematic warm-cache/order bias.
        methods=[('serial',serial),('batched',batched)]
        if iteration%2:
            methods.reverse()
        for name,fn in methods:
            sync();start=time.perf_counter();values[name]=fn();sync()
            samples[name].append(time.perf_counter()-start)
    medians={name:statistics.median(times) for name,times in samples.items()}
    print(json.dumps({'scope':args.mode+' on repeated public feedback; no RL',
        'device':str(episode.engine.device),'dtype':str(episode.engine.dtype),'rows':len(rows),
        'batch_size':args.batch_size,'repeats':args.repeats,'median_seconds':medians,
        'speedup':medians['serial']/medians['batched'],
        'generation_outputs_match':values['serial']==values['batched'] if args.mode=='generation' else None,
        'max_metric_absolute_difference':max(abs(values['serial'][k]-values['batched'][k]) for k in values['serial']) if args.mode=='likelihood' else None},indent=2))


if __name__=='__main__':
    main()
