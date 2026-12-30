"""Complete two-group descriptive summary; original F0/raw receipts are mandatory."""
import argparse,hashlib,re
from pathlib import Path
import common,verify_raw

def bound(path,receipt_path,log_path,mode):
    result=verify_raw.verify_run(path,mode,replay=False)
    receipt=common.read(receipt_path);report=receipt['report'];attempt=common.read(Path(path)/'attempt.json')
    verify_raw.need(receipt['schema']=='sw-original-job-raw-v1' and receipt['source_digest']==result['source_digest'],'Wrong original receipt schema/source')
    expected={k:result[k] for k in ('source_digest','mode','signature_index','start','records','safe_inversions','identity_sha256','signature_sha256','execution_device','original_pbs_job_id','runtime','model','artifact_sha256')}
    verify_raw.need(all(report.get(k)==v for k,v in expected.items()) and report['status']=='raw_verified' and report['same_device_author_replay'] is True and report['execution_device']=='cuda:0','Missing original same-device author replay')
    verify_raw.need(receipt['job_id']==attempt['pbs_job_id'] and receipt['attempt_sha256']==common.sha(Path(path)/'attempt.json'),'Original job attempt differs')
    log=Path(log_path).read_text(encoding='utf-8')
    verify_raw.need(hashlib.sha256(log.encode()).hexdigest()==receipt['job_log_sha256'],'Original job log changed')
    scheduler=receipt['scheduler']
    verify_raw.need(scheduler['job_state']=='F' and str(scheduler['Exit_status'])=='0' and str(scheduler['Job_Owner']).split('@')[0]=='youruser','Original scheduler job lacks own-account F0')
    # A receipt must refer to the authoritative report printed by that original job.
    import json
    reports=[]
    for line in log.splitlines():
        try:value=json.loads(line)
        except ValueError:continue
        if isinstance(value,dict) and value.get('status')=='raw_verified':reports.append(value)
    verify_raw.need(reports==[report],'Receipt report does not match original job log')
    return common.read(Path(path)/'manifest.json')['identity'],common.read(Path(path)/'records.json'),result

def analyze(smoke,smoke_receipt,smoke_log,runs,receipts,logs):
    verify_raw.need(len(runs)==len(receipts)==len(logs)==2 and len({str(Path(p).resolve()) for p in runs})==2,'Require exactly two distinct complete group attempts')
    sm,smrows,smreport=bound(smoke,smoke_receipt,smoke_log,'smoke')
    verify_raw.need(sm['signature_index']==9001 and len(smrows)==3 and smreport['safe_inversions']==3,'Wrong disjoint smoke')
    rows=[];groups={};identities=[];jobs=[]
    for path,receipt,log in zip(runs,receipts,logs):
        identity,rr,report=bound(path,receipt,log,'formal');index=identity['signature_index']
        verify_raw.need(index in (0,1) and index not in groups and len(rr)==48,'Missing or repeated whole signature group')
        verify_raw.need(all(identity[k]==sm[k] for k in ('source_digest','runtime','model','protocol')),'Groups/smoke differ in scientific identity')
        verify_raw.need(identity['smoke_binding']=={'identity_sha256':smreport['identity_sha256'],'complete_sha256':smreport['artifact_sha256']['complete.json']},'Formal group not bound to original smoke')
        groups[index]=identity['signature_sha256'];rows.extend(rr);identities.append(report['identity_sha256']);jobs.append(report['original_pbs_job_id'])
    verify_raw.need(len(set(jobs+[smreport['original_pbs_job_id']]))==3 and len(set(identities))==2,'Repeated original attempt/job')
    expected={(s,c,h) for s in (0,1) for c in range(16) for h in ('clean','jpeg70','jpeg50')}
    verify_raw.need(len(rows)==96 and {(r['signature_index'],r['caption_index'],r['channel']) for r in rows}==expected,'Wrong complete 32-image/96-cell grid')
    summary=[]
    for sig in (0,1,None):
        for channel in ('clean','jpeg70','jpeg50'):
            values=[r for r in rows if r['channel']==channel and (sig is None or r['signature_index']==sig)]
            summary.append({'signature_index':sig,'channel':channel,'n':len(values),'mean_delivered_bit_accuracy':sum(r['delivered_bit_accuracy'] for r in values)/len(values),
                'delivered_exact_count':sum(r['delivered_exact'] for r in values),'safety_erasure_count':sum(r['safety_erasure'] for r in values)})
    return {'status':'complete_descriptive_summary','source_digest':common.source_digest(),'formal_images':32,'formal_cells':96,'signature_hashes':groups,
        'original_pbs_job_ids':jobs,'summaries':summary,'scope':'Archived-author-code validation with new captions/signatures; no tracing-rate or population-superiority inference'}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('smoke','smoke-receipt','smoke-log','output'):p.add_argument('--'+key,type=Path,required=True)
    for key in ('run','receipt','log'):p.add_argument('--'+key,type=Path,action='append',required=True)
    a=p.parse_args();verify_raw.need(not a.output.exists(),'Preserve prior summary')
    common.write(a.output,analyze(a.smoke,a.smoke_receipt,a.smoke_log,a.run,a.receipt,a.log))
