"""Three checked collect/train/select rounds, then one untouched paired test."""
import json
import subprocess
import time
from pathlib import Path
import h5py
import run_recovery_round3 as job

P = json.loads((job.OUT / 'overnight-plan.json').read_text())
job.PLAN = P


def collect_round(index, checkpoint, seen):
    parameters = P['rounds'][index-1]
    name = f'round{index}'
    destination = job.OUT/name
    destination.mkdir(exist_ok=False)
    job.save(destination/'rollin-model.json', dict(checkpoint=str(checkpoint), sha256=job.sha256(checkpoint)))
    for offset in range(0,len(parameters['collection']),2):
        job.wait_gpu(3,6)
        jobs=[]
        for spec in parameters['collection'][offset:offset+2]:
            path=job.ROOT/'data/recovery_round3'/(spec['name']+'.hdf5')
            args=[job.SOURCE/'collect_push_t.py','--output',path,'--task',spec['task'],
                '--train-demos',spec['train'],'--valid-demos',spec['valid'],'--train-seed',spec['train_seed'],
                '--valid-seed',spec['valid_seed'],'--size','160','--horizon','400','--orientation-bins','12',
                '--full-rotation-expert','--synchronize-observations']
            if spec['recover']:
                args+=['--rollin-checkpoint',checkpoint]
            jobs.append(job.launch('collect-'+spec['name'],args,3))
        job.wait(jobs)
    paths=[job.ROOT/'data/recovery_round3'/(s['name']+'.hdf5') for s in parameters['collection'] if s['recover']]
    job.run(name+'-recovery-check',[job.SOURCE/'check_recovery_dataset.py',*paths,
        '--output',destination/'recovery-acceptance.json'])
    heldout={s for r in P['rollouts'].values() for split in ['validation','test'] for s in r[split+'_seeds']}
    reports=[]
    for spec in parameters['collection']:
        path=job.ROOT/'data/recovery_round3'/(spec['name']+'.hdf5')
        with h5py.File(path,'r') as data:
            assert json.loads(data.attrs['collection_arguments'])['synchronize_observations']
            splits=json.loads(data.attrs['splits'])
            for split,count in [('train',spec['train']),('valid',spec['valid'])]:
                assert len(splits[split])==count
                bins=[0]*12
                for demo in splits[split]:
                    g=data[f'{split}/{demo}']; seed=int(g.attrs['seed']); q=json.loads(g.attrs['quality'])
                    assert seed not in seen and seed not in heldout
                    seen.add(seed)
                    assert q['success'] and q['stable_steps']>=20 and q['contact_steps']>0
                    if spec['recover']:
                        assert q['rollin_checkpoint_sha256']==job.sha256_cache
                    bins[q['orientation_bin']]+=1
                assert max(bins)-min(bins)<=1
        reports.append(dict(name=spec['name'],sha256=job.sha256(path),train=spec['train'],valid=spec['valid']))
    job.save(destination/'data-acceptance.json',dict(passed=True,seed_overlap=0,shards=reports))
    domains=[dict(name=d['name'],path=d['path']) for d in P['base_domains']]
    for domain in ['angle_clean','angle_recovery','complex_recovery']:
        shards=[job.ROOT/'data/recovery_round3'/(s['name']+'.hdf5')
                for round_ in P['rounds'][:index] for s in round_['collection'] if s['domain']==domain]
        path=job.ROOT/'data/recovery_round3'/(name+'-'+domain+'.hdf5')
        job.run(name+'-link-'+domain,[job.SOURCE/'link_datasets.py',path,*shards])
        domains.append(dict(name=domain,path=str(path)))
    spec=dict(domains=domains,statistics_weights=P['mixture_weights'],
        phases=[dict(until_step=8000,weights=P['mixture_weights'])])
    job.save(destination/'mixture.json',spec)
    return destination


def main():
    job.event('overnight','preflight',rounds=3,optimizer_steps_per_round=8000,batch_size=128)
    assert all(r['passed'] and r['first_label_recomputed'] and r['first_frame_replayed']
               for r in json.loads((job.OUT/'smoke-sync-acceptance.json').read_text()))
    for name,digest in json.loads((job.SOURCE/'manifest.json').read_text()).items():
        assert job.sha256(job.SOURCE/name)==digest
    for name,digest in P['metadata_sha256'].items():
        assert job.sha256(job.OUT/name)==digest
    for name,digest in P['act_sha256'].items():
        assert job.sha256(job.ROOT/name)==digest
    assert job.sha256(P['initial_checkpoint'])==P['initial_sha256']
    job.run('diagnosis-analysis',[job.SOURCE/'analyze_round3_diagnosis.py'])
    job.wait_gpu(2,10)
    base=[job.SOURCE/'train_lift.py','--data',job.ROOT/'data/recovery_round3/smoke_sync.hdf5',
        '--output',job.OUT/'training-smoke','--batch-size','128','--train-demos','6','--kl-weight','1',
        '--learning-rate','1e-5','--backbone-learning-rate','3e-6','--best-metric','inference_l1',
        '--validation-batches','2','--gpu-memory-gb','8']
    job.run('training-smoke',[*base,'--steps','3','--initialize',P['initial_checkpoint']],2)
    job.run('training-smoke-resume',[*base,'--steps','5','--resume',job.OUT/'training-smoke/last.pt'],2)
    job.run('training-smoke-artifacts',[job.SOURCE/'check_run_artifacts.py',job.OUT/'training-smoke'])
    seen=set()
    for d in P['base_domains']:
        with h5py.File(d['path'],'r') as data:
            for split,names in json.loads(data.attrs['splits']).items():
                for demo in names:
                    seed=int(data[f'{split}/{demo}'].attrs['seed'])
                    assert seed not in seen
                    seen.add(seed)
    candidates={}
    checkpoint=P['initial_checkpoint']
    for index in range(1,4):
        job.event('overnight','round-started',round=index,rollin_checkpoint=str(checkpoint))
        job.sha256_cache=job.sha256(checkpoint)
        directory=collect_round(index,checkpoint,seen)
        job.wait_gpu(2,10)
        job.run(f'round{index}-train',[job.SOURCE/'train_lift.py','--mixture-config',directory/'mixture.json',
            '--initialize',checkpoint,'--output',directory/'training','--steps','8000','--batch-size','128',
            '--learning-rate','1e-5','--backbone-learning-rate','3e-6','--warmup','300','--cosine',
            '--augment','--kl-weight','1','--seed',str(22+index),'--best-metric','inference_l1','--gpu-memory-gb','8'],2)
        job.run(f'round{index}-artifacts',[job.SOURCE/'check_run_artifacts.py',directory/'training'])
        if not candidates:
            candidates['baseline']=job.evaluate(P['initial_checkpoint'],'baseline','validation')
        acceptance=json.loads((directory/'training/artifact_acceptance.json').read_text())
        names=['best']+(['last'] if acceptance['best_step']!=acceptance['last_step'] else [])
        for suffix in names:
            name=f'round{index}-{suffix}'
            candidates[name]=job.evaluate(directory/'training'/(suffix+'.pt'),name,'validation')
        eligible=[n for n,c in candidates.items() if all(c['groups'][g]['successes']>=candidates['baseline']['groups'][g]['successes'] for g in ['basic','yaw60'])]
        winner=max(eligible,key=lambda n:(candidates[n]['macro_success'],candidates[n]['macro_final_iou']))
        checkpoint=candidates[winner]['checkpoint']
        choice=dict(selected=winner,checkpoint=str(checkpoint),candidates=candidates.copy(),test_data_read=False,
            criterion='No basic/yaw60 validation count regression; maximize six-group success then IoU')
        job.save(directory/'selection.json',choice)
        job.event('overnight','round-complete',round=index,selected=winner,checkpoint=str(checkpoint))
    job.save(job.OUT/'recommendation-before-test.json',choice)
    labels=[('baseline-test',P['initial_checkpoint'],2),('selected-test',checkpoint,3)]
    names=list(P['rollouts'])
    for offset in range(0,len(names),2):
        for _,_,gpu in labels:
            job.wait_gpu(gpu,6)
        jobs=[]
        for label,model,gpu in labels:
            for name in names[offset:offset+2]:
                spec=P['rollouts'][name]
                jobs.append(job.launch(f'{label}-{name}',[job.SOURCE/'evaluate_lift.py','--checkpoint',model,
                    '--output',job.OUT/'evaluations'/label/'test'/name,'--metadata-file',job.OUT/(name+'-metadata.json'),
                    '--seeds-file',job.OUT/f'test-{name}-seeds.json','--episodes','30','--execute',spec['execute'],
                    '--horizon','400','--hold-steps','20','--gpu-memory-gb','2','--synchronize-observations'],gpu))
        job.wait(jobs)
    report=dict(recommendation=choice,test={label:job.summarize(label,'test',model) for label,model,_ in labels})
    job.save(job.OUT/'final-report.json',report)
    job.run('final-audit',[job.SOURCE/'audit_recovery_round3.py'])
    assert job.sha256(P['initial_checkpoint'])==P['initial_sha256']
    job.event('overnight','complete',report=str(job.OUT/'final-report.json'),results=str(job.OUT/'RESULTS.txt'))


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        job.event('overnight','failed',error=repr(error),note='Only this coordinator owns and cleans up the listed children; logs and checkpoints retained.')
        for name,child,stream in job.CHILDREN:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
            stream.close()
        raise
