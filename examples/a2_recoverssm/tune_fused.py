#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare separate tuned commit+verify vs continuous fused step (one layer)."""
import argparse,os,time,json,traceback,statistics,importlib,gc
from pathlib import Path
import run_microbench as c
p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--tp',type=int,choices=[1,2],default=1);p.add_argument('--batches',nargs='+',type=int,default=[16,32]);a=p.parse_args();r=Path(a.out);r.mkdir(parents=True,exist_ok=True);S={'status':'running','tp':a.tp,'cases':[],'scope':'isolated continuous decode; old and new replay distinct, in-place final page, not scheduler integration'}
def save():c.atomic(r/'status.json',S)
def log(msg,**kw):
 line=json.dumps({'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'stage':msg,**kw},default=str,ensure_ascii=False);print(line,flush=True)
 with (r/'progress.log').open('a') as f:f.write(line+'\n')
save()
try:
 c.verified_source();import torch,torch_npu,vllm
 from vllm_ascend.device.device_config import get_ascend_device_type,check_ascend_device_type
 from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
 torch.npu.set_device(0);check_ascend_device_type();assert get_ascend_device_type().name=='A2';init_device_properties_triton()
 importlib.import_module('vllm_ascend.ops.triton');c.load_module('vllm_ascend.ops.triton.gdn','vllm_ascend/ops/triton/gdn/__init__.py',True);vm=c.load_module('vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify','vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py')
 from verify_a2 import A2Verify
 from forward_commit import commit_forward
 from fused_step_a2 import FusedStep
 dev=torch.device('npu:0');D=128;Q=4;hk,hv=16//a.tp,48//a.tp;torch.manual_seed(941)
 def check(x,y,bf=False):
  diff=(x.float()-y.float()).abs();atol,rtol,lim=(2**-6,2**-6,1.) if bf else (2**-16,2**-10,.01);ratio=float((diff<=atol+rtol*y.float().abs()).float().mean().item());mx=float(diff.max().item());return {'pass':ratio>=.99 and mx<=lim and bool(torch.isfinite(x).all()),'pass_ratio':ratio,'max_abs':mx}
 def benchmark(fn,reset,checkfn):
  reset();fn();torch.npu.synchronize();g=torch.npu.NPUGraph()
  with torch.npu.graph(g):fn()
  reset();g.replay();torch.npu.synchronize();proof=checkfn()
  if not all(v['pass'] if isinstance(v,dict) else v for v in proof.values()):return {'status':'numerical_review','proof':proof}
  ev1=torch.npu.Event(enable_timing=True);ev2=torch.npu.Event(enable_timing=True);device=[];wall=[]
  for i in range(20):
   reset();torch.npu.synchronize();ev1.record();t=time.perf_counter();g.replay();ev2.record();torch.npu.synchronize();ms=(time.perf_counter()-t)*1e3
   if i>=4:wall.append(ms);device.append(ev1.elapsed_time(ev2))
  return {'status':'ok','device_ms':statistics.median(device),'wall_ms':statistics.median(wall),'device_samples_ms':device,'wall_samples_ms':wall,'proof':proof}
 def one(B):
  T=B*Q;C={'batch':B,'variants':[]};S['cases'].append(C);save()
  with torch.inference_mode():
   seed=torch.randn((B,hv,D,D),device=dev,dtype=torch.float32)*.02
   def make():
    z=torch.randn((1,T,(hk*2+hv)*D),device=dev,dtype=torch.bfloat16);return tuple(t.unflatten(-1,(h,D)).contiguous() for t,h in zip(z.split([hk*D,hk*D,hv*D],-1),[hk,hk,hv]))
   q0,k0,v0=make();q,k,v=make();A=torch.linspace(-.4,.3,hv,device=dev);bias=torch.linspace(-.2,.2,hv,device=dev);aa=torch.randn(T,hv,device=dev,dtype=torch.bfloat16);bb=torch.randn_like(aa);aa0=torch.randn_like(aa);bb0=torch.randn_like(bb)
   state=torch.zeros((2*B+1,hv,D,D),device=dev,dtype=torch.float32);prev=torch.zeros((2*B+1,hv,Q,257),device=dev,dtype=torch.float32);nxt=torch.zeros_like(prev);out=torch.empty((1,T,hv,D),device=dev,dtype=torch.bfloat16);pages=torch.arange(1,B+1,device=dev,dtype=torch.int32);boundary=torch.arange(B+1,2*B+1,device=dev,dtype=torch.int32);zero=torch.zeros_like(pages);counts=torch.full_like(pages,Q);blens=torch.zeros_like(pages);offsets=torch.arange(0,T+1,Q,device=dev,dtype=torch.int32);addr=torch.tensor([[[state.data_ptr()],[state.stride(0)]],[[prev.data_ptr()],[prev.stride(0)]]],device=dev,dtype=torch.int64)
   def reset():state[1:B+1].copy_(seed);state[B+1:].zero_()
   reset();vm.gdn_recoverssm_verify(A,aa0,bb0,bias,q0,k0,v0,checkpoint_state=state,replay_cache=prev,query_start_loc=offsets,state_indices=pages,spec_query_len=Q,out=out);torch.npu.synchronize();prev_copy=prev.clone();tuned=A2Verify(q,v,tile=64,prepare=True,project=True,skiplast=True)
   for mode in ['accept4','accept2','mixed_boundary']:
    if mode=='mixed_boundary':counts.copy_(torch.tensor([i%4+1 for i in range(B)],device=dev,dtype=torch.int32));blens.copy_(torch.tensor([min(i%3,i%4+1) for i in range(B)],device=dev,dtype=torch.int32));bp=boundary
    else:counts.fill_(4 if mode=='accept4' else 2);blens.zero_();bp=zero
    def separate():
     commit_forward(state,prev,addr,pages,counts,pages,bp,blens,spec_query_len=Q,align_mode=True,tile=64,unroll=False)
     return tuned(A,aa,bb,bias,q,k,v,checkpoint_state=state,replay_cache=nxt,query_start_loc=offsets,state_indices=pages,spec_query_len=Q,out=out)
    reset();separate();torch.npu.synchronize();expect_state=state.clone();expect_out=out.clone();expect_nxt=nxt.clone()
    def proof():return {'state':check(state,expect_state),'next_records':check(nxt[1:B+1],expect_nxt[1:B+1]),'output':check(out,expect_out,True),'old_records_unchanged':bool(torch.equal(prev,prev_copy))}
    for label,tile in [('separate',64),('fused',64),('fused',32)]:
     row={'mode':mode,'variant':label,'tile':tile};C['variants'].append(row);log('fused step candidate',batch=B,**row)
     try:
      if label=='separate':fn=separate
      else:
       f=FusedStep(q,v,tile=tile)
       fn=lambda:f(A,aa,bb,bias,q,k,v,state=state,prev_replay=prev,next_replay=nxt,offsets=offsets,pages=pages,accepted=counts,boundary=bp,blens=blens,out=out)
      row.update(benchmark(fn,reset,proof))
     except BaseException as exc:row.update(status='failed',error=repr(exc),traceback=traceback.format_exc());log('candidate failed',batch=B,error=repr(exc))
     finally:save();gc.collect();torch.npu.empty_cache()
  log('batch finished',batch=B)
 for B in a.batches:one(B);gc.collect();torch.npu.empty_cache()
 S['status']='finished'
except BaseException as e:S.update(status='failed',error=repr(e),traceback=traceback.format_exc());log('fatal',error=repr(e))
finally:save()
raise SystemExit(0 if S['status']=='finished' else 1)
