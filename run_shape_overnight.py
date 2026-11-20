"""Three supervised curricula: T+I, add L, then balanced recovery replay."""
import json
import subprocess
import time
import h5py
import run_recovery_round3 as job

job.OUT=job.ROOT/'outputs/shape_transfer_round1'
job.SOURCE=job.OUT/'source_v2'
P=json.loads((job.OUT/'overnight-plan.json').read_text())
job.PLAN=P


def check_inputs():
    for name,digest in json.loads((job.SOURCE/'manifest.json').read_text()).items():
        assert job.sha256(job.SOURCE/name)==digest
    for name,digest in P['metadata_sha256'].items():
        assert job.sha256(job.OUT/name)==digest
    for name,digest in P['act_sha256'].items():
        assert job.sha256(job.ROOT/name)==digest
    assert job.sha256(P['initial_checkpoint'])==P['initial_sha256']


def collect(index,checkpoint,seen,domain_paths):
    parameters=P['rounds'][index-1]
    directory=job.OUT/f'round{index}'
    directory.mkdir(exist_ok=False)
    policy_hash=job.sha256(checkpoint)
    job.save(directory/'rollin-model.json',dict(checkpoint=str(checkpoint),sha256=policy_hash))
    for offset in range(0,len(parameters['collection']),2):
        job.wait_gpu(3,6)
        pending=[]
        for spec in parameters['collection'][offset:offset+2]:
            path=job.ROOT/'data/shape_transfer_round1'/(spec['name']+'.hdf5')
            args=[job.SOURCE/'collect_push_t.py','--output',path,'--metadata-file',job.OUT/(spec['task']+'-metadata.json'),
                '--train-demos',spec['train'],'--valid-demos',spec['valid'],'--train-seed',spec['train_seed'],
                '--valid-seed',spec['valid_seed'],'--action-noise',spec['noise'],'--orientation-bins','6',
                '--size','160','--horizon','400','--full-rotation-expert','--synchronize-observations']
            if spec['recover']:
                args+=['--rollin-checkpoint',checkpoint,'--rollin-execute','5']
            pending.append(job.launch('collect-'+spec['name'],args,3))
        job.wait(pending)
    paths=[job.ROOT/'data/shape_transfer_round1'/(s['name']+'.hdf5') for s in parameters['collection']]
    job.run(f'round{index}-data-check',[job.SOURCE/'check_recovery_dataset.py',*paths,
        '--output',directory/'data-shape-acceptance.json'])
    heldout={seed for spec in P['rollouts'].values() for split in ['validation','test'] for seed in spec[split+'_seeds']}
    reports=[]
    for spec,path in zip(parameters['collection'],paths):
        with h5py.File(path,'r') as data:
            splits=json.loads(data.attrs['splits'])
            for split,count in [('train',spec['train']),('valid',spec['valid'])]:
                assert len(splits[split])==count
                bins=[0]*6
                for name in splits[split]:
                    g=data[f'{split}/{name}']; q=json.loads(g.attrs['quality']); seed=int(g.attrs['seed'])
                    assert seed not in seen and seed not in heldout
                    seen.add(seed)
                    assert q['success'] and q['stable_steps']>=20 and q['contact_steps']>0
                    assert q['initial_metrics']['shape']==spec['shape']
                    if spec['recover']:
                        assert q['rollin_checkpoint_sha256']==policy_hash
                    bins[q['orientation_bin']]+=1
                assert max(bins)-min(bins)<=1
        reports.append(dict(name=spec['name'],sha256=job.sha256(path),train=spec['train'],valid=spec['valid']))
    job.save(directory/'data-acceptance.json',dict(passed=True,seed_overlap=0,shards=reports))
    for domain in sorted({s['domain'] for s in parameters['collection']}):
        shards=[path for spec,path in zip(parameters['collection'],paths) if spec['domain']==domain]
        path=job.ROOT/'data/shape_transfer_round1'/(domain+'.hdf5')
        job.run('link-'+domain,[job.SOURCE/'link_datasets.py',path,*shards])
        domain_paths[domain]=str(path)
    spec=dict(domains=[dict(name=n,path=domain_paths[n]) for n in parameters['domains']],
        statistics_weights=parameters['weights'],phases=[dict(until_step=8000,weights=parameters['weights'])])
    job.save(directory/'mixture.json',spec)
    return directory


def choose(candidates):
    eligible=[n for n,c in candidates.items() if all(c['groups'][g]['successes']>=candidates['baseline']['groups'][g]['successes'] for g in ['t_basic','t_yaw60'])]
    def score(name):
        c=candidates[name]
        return min(c['groups'][g]['success_rate'] for g in ['t_basic','i_basic','l_basic']),c['macro_success'],c['macro_final_iou']
    winner=max(eligible,key=score)
    return dict(selected=winner,checkpoint=candidates[winner]['checkpoint'],candidates=candidates.copy(),test_data_read=False,
        criterion='No T validation regression; maximize minimum T/I/L success, then macro success and IoU')


def main():
    job.event('shape-overnight','preflight',rounds=3,optimizer_steps_per_round=8000,batch_size=128,
        scope='single target object T/I/L; no instruction-conditioned multi-object selection')
    check_inputs()
    deadline=time.monotonic()+900
    while not (job.ROOT/'data/shape_transfer_round1/l_smoke.hdf5').exists():
        if time.monotonic()>deadline:
            raise TimeoutError('L expert smoke did not complete')
        time.sleep(5)
    job.wait_gpu(3,4)
    job.run('smoke-data-replay',[job.SOURCE/'check_recovery_dataset.py',
        job.ROOT/'data/shape_transfer_round1/smoke.hdf5',job.ROOT/'data/shape_transfer_round1/l_smoke.hdf5',
        '--replay','--output',job.OUT/'smoke-data-acceptance.json'],3)
    job.wait_gpu(2,10)
    base=[job.SOURCE/'train_lift.py','--data',job.ROOT/'data/shape_transfer_round1/smoke.hdf5',
        '--output',job.OUT/'training-smoke','--batch-size','128','--train-demos','6','--kl-weight','1',
        '--learning-rate','1e-5','--backbone-learning-rate','3e-6','--best-metric','inference_l1',
        '--validation-batches','2','--gpu-memory-gb','8']
    job.run('training-smoke',[*base,'--steps','3','--initialize',P['initial_checkpoint']],2)
    job.run('training-smoke-resume',[*base,'--steps','5','--resume',job.OUT/'training-smoke/last.pt'],2)
    job.run('training-smoke-artifacts',[job.SOURCE/'check_run_artifacts.py',job.OUT/'training-smoke'])
    domain_paths={d['name']:d['path'] for d in P['base_domains']}
    seen=set()
    for path in domain_paths.values():
        with h5py.File(path,'r') as data:
            for split,names in json.loads(data.attrs['splits']).items():
                for name in names:
                    seed=int(data[f'{split}/{name}'].attrs['seed'])
                    assert seed not in seen
                    seen.add(seed)
    candidates={}; checkpoint=P['initial_checkpoint']
    for index in range(1,4):
        job.event('shape-overnight','round-started',round=index,checkpoint=str(checkpoint))
        directory=collect(index,checkpoint,seen,domain_paths)
        job.wait_gpu(2,10)
        job.run(f'round{index}-train',[job.SOURCE/'train_lift.py','--mixture-config',directory/'mixture.json',
            '--initialize',checkpoint,'--output',directory/'training','--steps','8000','--batch-size','128',
            '--learning-rate','1e-5','--backbone-learning-rate','3e-6','--warmup','300','--cosine',
            '--augment','--kl-weight','1','--seed',str(22+index),'--best-metric','inference_l1','--gpu-memory-gb','8'],2)
        job.run(f'round{index}-artifacts',[job.SOURCE/'check_run_artifacts.py',directory/'training'])
        if not candidates:
            candidates['baseline']=job.evaluate(P['initial_checkpoint'],'baseline','validation')
        a=json.loads((directory/'training/artifact_acceptance.json').read_text())
        for suffix in ['best']+(['last'] if a['best_step']!=a['last_step'] else []):
            name=f'round{index}-{suffix}'
            candidates[name]=job.evaluate(directory/'training'/(suffix+'.pt'),name,'validation')
        decision=choose(candidates); checkpoint=decision['checkpoint']
        job.save(directory/'selection.json',decision)
        job.event('shape-overnight','round-complete',round=index,selected=decision['selected'],checkpoint=str(checkpoint))
    job.save(job.OUT/'recommendation-before-test.json',decision)
    labels=[('baseline-test',P['initial_checkpoint'],2),('selected-test',checkpoint,3)]
    names=list(P['rollouts'])
    for offset in range(0,len(names),2):
        for _,_,gpu in labels:
            job.wait_gpu(gpu,6)
        pending=[]
        for label,model,gpu in labels:
            for name in names[offset:offset+2]:
                spec=P['rollouts'][name]
                pending.append(job.launch(f'{label}-{name}',[job.SOURCE/'evaluate_lift.py','--checkpoint',model,
                    '--output',job.OUT/'evaluations'/label/'test'/name,'--metadata-file',job.OUT/(name+'-metadata.json'),
                    '--seeds-file',job.OUT/f'test-{name}-seeds.json','--episodes','30','--execute','5',
                    '--horizon','400','--hold-steps','20','--gpu-memory-gb','2','--synchronize-observations'],gpu))
        job.wait(pending)
    report=dict(recommendation=decision,test={label:job.summarize(label,'test',model) for label,model,_ in labels})
    job.save(job.OUT/'final-report.json',report)
    job.run('final-audit',[job.SOURCE/'audit_shape_overnight.py'])
    check_inputs()
    job.event('shape-overnight','complete',report=str(job.OUT/'final-report.json'),results=str(job.OUT/'RESULTS.txt'))


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        job.event('shape-overnight','failed',error=repr(error),note='Logs/checkpoints preserved; no automatic retries.')
        for name,child,stream in job.CHILDREN:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
            stream.close()
        raise
