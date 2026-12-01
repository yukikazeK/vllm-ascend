#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated official and experimental A2 GDN Verify/Commit tile screen."""
from pathlib import Path
import argparse,os,json,time,statistics,traceback,importlib,gc
import run_microbench as c
p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--tp',type=int,choices=[1,2],default=1);p.add_argument('--batches',nargs='+',type=int,default=[16,32]);p.add_argument('--rounds',type=int,default=16);a=p.parse_args();r=Path(a.out);r.mkdir(parents=True,exist_ok=True)
s={'status':'running','tp':a.tp,'batches':a.batches,'scope':'isolated single-layer kernels; same inputs and independent FP64 reference, graph only','cases':[],'started_epoch':time.time()}
def save():c.atomic(r/'status.json',s)
def log(msg,**kw):
 l=json.dumps({'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'stage':msg,**kw},default=str,ensure_ascii=False);print(l,flush=True)
 with (r/'progress.log').open('a') as f:f.write(l+'\n')
save()
try:
 c.verified_source();import torch,torch_npu,vllm
 from vllm_ascend.device.device_config import get_ascend_device_type,check_ascend_device_type
 from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton,get_ub_size_bytes
 torch.npu.set_device(0);check_ascend_device_type();assert get_ascend_device_type().name=='A2';init_device_properties_triton();s['environment']={'soc':torch_npu.npu.get_soc_version(),'device':torch.npu.get_device_name(0),'ub_bytes':get_ub_size_bytes(),'vllm':vllm.__version__};save()
 importlib.import_module('vllm_ascend.ops.triton');c.load_module('vllm_ascend.ops.triton.gdn','vllm_ascend/ops/triton/gdn/__init__.py',True)
 vm=c.load_module('vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify','vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py');cm=c.load_module('vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit','vllm_ascend/ops/triton/gdn/gdn_recoverssm_commit.py');from forward_commit import commit_forward
 dev=torch.device('npu:0');D=128;Q=4;hk,hv=16//a.tp,48//a.tp;torch.manual_seed(731)
 def check(x,y,out=False):
  x=x.detach().cpu().double();y=y.detach().cpu().double();diff=(x-y).abs();atol,rtol,lim=(2**-6,2**-6,1) if out else (2**-16,2**-10,.01);ratio=float((diff<=atol+rtol*y.abs()).double().mean());l2=float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(y).clamp_min(1e-15));mx=float(diff.max());finite=bool(torch.isfinite(x).all());return {'pass':finite and ratio>=.99 and mx<=lim,'ratio':ratio,'max_abs':mx,'relative_l2':l2}
 def graph_bench(fn,reset,validate):
  reset();fn();torch.npu.synchronize();gr=torch.npu.NPUGraph()
  with torch.npu.graph(gr):fn()
  reset();gr.replay();torch.npu.synchronize();checks=validate();ok=all(v['pass'] if isinstance(v,dict) else v for v in checks.values())
  if not ok:return {'status':'numerical_review','checks':checks}
  # Warmed graph only. Reset outside timer, report device events and wall.
  vals=[];wall=[];e0=torch.npu.Event(enable_timing=True);e1=torch.npu.Event(enable_timing=True)
  for i in range(a.rounds+4):
   reset();torch.npu.synchronize();e0.record();t=time.perf_counter();gr.replay();e1.record();torch.npu.synchronize();w=(time.perf_counter()-t)*1000
   if i>=4:wall.append(w);vals.append(e0.elapsed_time(e1))
  return {'status':'ok','checks':checks,'device_ms':statistics.median(vals),'wall_ms':statistics.median(wall),'device_samples_ms':vals,'wall_samples_ms':wall}
 def test_case(B):
  T=B*Q;case={'batch':B,'verify':[],'commit':[]};s['cases'].append(case);save()
  with torch.inference_mode():
   seed=torch.randn((B,hv,D,D),device=dev)*.02;kpack=torch.randn((1,T,(2*hk+hv)*D),device=dev,dtype=torch.bfloat16);q,k,v=(x.unflatten(-1,(h,D)).contiguous() for x,h in zip(kpack.split([hk*D,hk*D,hv*D],-1),[hk,hk,hv]));A=torch.linspace(-.4,.3,hv,device=dev);bias=torch.linspace(-.2,.2,hv,device=dev);aa=torch.randn(T,hv,device=dev,dtype=torch.bfloat16);bb=torch.randn_like(aa)
   # Include distinct boundary destinations so the align path is tested rather than just no-boundary.
   state=torch.zeros((2*B+1,hv,D,D),device=dev);replay=torch.zeros((2*B+1,hv,Q,257),device=dev);out=torch.empty((1,T,hv,D),device=dev,dtype=torch.bfloat16);pages=torch.arange(1,B+1,device=dev,dtype=torch.int32);boundary=torch.arange(B+1,2*B+1,device=dev,dtype=torch.int32);zero=torch.zeros_like(pages);counts=torch.full_like(pages,Q);blens=torch.zeros_like(pages);offsets=torch.arange(0,T+1,Q,device=dev,dtype=torch.int32);addr=torch.tensor([[[state.data_ptr()],[state.stride(0)]],[[replay.data_ptr()],[replay.stride(0)]]],device=dev,dtype=torch.int64)
   def reset():state[1:B+1].copy_(seed);state[B+1:].zero_()
   # Independent full-batch FP64 Verify and accepted states, same formula as
   # official paper/reference. Compare every output AND record.
   aq=aa.cpu().double().reshape(B,Q,hv);bq=bb.cpu().double().reshape(B,Q,hv);qn=q[0].cpu().double().reshape(B,Q,hk,D);kn=k[0].cpu().double().reshape(B,Q,hk,D);vv=v[0].cpu().double().reshape(B,Q,hv,D);qn=(qn/(qn.square().sum(-1,keepdim=True)+1e-6).sqrt()).repeat_interleave(hv//hk,dim=2)*D**-.5;kn=(kn/(kn.square().sum(-1,keepdim=True)+1e-6).sqrt()).repeat_interleave(hv//hk,dim=2);dec=(-A.cpu().double().exp()*torch.nn.functional.softplus(aq+bias.cpu().double())).exp();beta=bq.sigmoid();ref=seed.cpu().double();states=[ref.clone()];ys=[];records=[]
   for i in range(Q):
    ref=ref*dec[:,i,:,None,None];corr=(vv[:,i]-torch.einsum('bhvk,bhk->bhv',ref,kn[:,i]))*beta[:,i,:,None];ref=ref+torch.einsum('bhv,bhk->bhvk',corr,kn[:,i]);states.append(ref.clone());ys.append(torch.einsum('bhvk,bhk->bhv',ref,qn[:,i]));records.append(torch.cat([corr,kn[:,i],dec[:,i,:,None]],dim=-1))
   oracle=torch.stack(ys,dim=1).reshape(1,T,hv,D);oracle_rec=torch.stack(records,dim=2)
   def vf():return vm.gdn_recoverssm_verify(A,aa,bb,bias,q,k,v,checkpoint_state=state,replay_cache=replay,query_start_loc=offsets,state_indices=pages,spec_query_len=Q,out=out)
   def vcheck():return {'output':check(out,oracle,True),'records':check(replay[1:B+1],oracle_rec),'checkpoint_preserved':bool(torch.equal(state[1:B+1],seed))}
   for tile in [64,32,128,16]:
    row={'value_tile':tile};case['verify'].append(row);log('verify tile',batch=B,tile=tile)
    try:vm.RECOVERSSM_VALUE_TILE=tile;row.update(graph_bench(vf,reset,vcheck))
    except BaseException as e:row.update(status='failed',error=repr(e),traceback=traceback.format_exc());log('verify tile failed',batch=B,tile=tile,error=repr(e))
    finally:save();gc.collect();torch.npu.empty_cache()
   vm.RECOVERSSM_VALUE_TILE=64;reset();vf();torch.npu.synchronize();assert check(replay[1:B+1],oracle_rec)['pass']
   # Both typical no-boundary and mixed acceptance with intermediate checkpoint.
   def get_expected(mixed):
    if not mixed:return states[4],torch.zeros_like(states[0])
    cs=[i%4+1 for i in range(B)];bs=[i%3 for i in range(B)];bs=[min(x,y) for x,y in zip(bs,cs)]
    return torch.stack([states[x][i] for i,x in enumerate(cs)]),torch.stack([states[x][i] for i,x in enumerate(bs)])
   for mixed in [False,True]:
    target_boundary=boundary if mixed else zero
    if mixed:
     counts.copy_(torch.tensor([i%4+1 for i in range(B)],device=dev,dtype=torch.int32));blens.copy_(torch.tensor([min(i%3,i%4+1) for i in range(B)],device=dev,dtype=torch.int32))
    else:counts.fill_(4);blens.zero_()
    expected,expected_b=get_expected(mixed)
    def checker():return {'final':check(state[1:B+1],expected),'boundary':check(state[B+1:],expected_b),'replay_unchanged':check(replay[1:B+1],oracle_rec)}
    for variant,tile,unroll in [('official',32,False),('official_noalign',64,False)]+[('forward',t,u) for t in [32,64,128,16] for u in [False,True]]:
     if variant=='official_noalign' and mixed:continue
     row={'variant':variant,'value_tile':tile,'unroll':unroll,'mixed_boundary':mixed};case['commit'].append(row);log('commit variant',batch=B,**row)
     try:
      if variant.startswith('official'):
       fn=lambda:cm.gdn_recoverssm_commit(state,replay,addr,pages,counts,pages,target_boundary,blens,spec_query_len=Q,align_mode=variant=='official')
      else:
       fn=lambda:commit_forward(state,replay,addr,pages,counts,pages,target_boundary,blens,spec_query_len=Q,align_mode=True,tile=tile,unroll=unroll)
      row.update(graph_bench(fn,reset,checker))
     except BaseException as e:row.update(status='failed',error=repr(e),traceback=traceback.format_exc());log('commit variant failed',batch=B,variant=variant,tile=tile,error=repr(e))
     finally:save();gc.collect();torch.npu.empty_cache()
  log('batch complete',batch=B,verify_valid=sum(x.get('status')=='ok' for x in case['verify']),commit_valid=sum(x.get('status')=='ok' for x in case['commit']))
 for B in a.batches:test_case(B);gc.collect();torch.npu.empty_cache()
 s['status']='finished'
except BaseException as e:s.update(status='failed',error=repr(e),traceback=traceback.format_exc());log('fatal',error=repr(e))
finally:s['ended_epoch']=time.time();save()
raise SystemExit(0 if s['status']=='finished' else 1)
