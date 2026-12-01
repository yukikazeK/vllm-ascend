#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""48-layer synthetic GDN, comparing same shape native graph vs RecoverSSM verify + fused commit."""
from pathlib import Path
import argparse,json,os,statistics,time,traceback,sys,gc,importlib
import run_microbench as common
p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--tp',type=int,choices=[1,2],required=True);p.add_argument('--batches',nargs='+',type=int,default=[16,32]);p.add_argument('--layers',type=int,default=48);p.add_argument('--rounds',type=int,default=8);a=p.parse_args();r=Path(a.out);r.mkdir(parents=True,exist_ok=True)
s={'status':'running','tp_geometry':a.tp,'layers':a.layers,'batches':a.batches,'scope':'synthetic 48 GDN layers continuous decode; previous accepted state commit + next Q4 verify, per-layer fused, disjoint replay buffers; no boundary writes in timed runs','cases':[],'started_epoch':time.time()}
def save():common.atomic(r/'status.json',s)
def log(msg,**kw):
 d={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'stage':msg,**kw};line=json.dumps(d,ensure_ascii=False,default=str);print(line,flush=True)
 with (r/'progress.log').open('a') as f:f.write(line+'\n')
save()
try:
 common.verified_source()
 import torch,torch_npu,vllm
 from vllm_ascend.device.device_config import get_ascend_device_type,check_ascend_device_type
 from vllm_ascend.device.hardware import device_type_from_runtime_soc
 from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton,get_ub_size_bytes
 from fla_npu.ops.ascendc import recurrent_gated_delta_rule
 from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
 from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
 torch.npu.set_device(0);check_ascend_device_type();soc=torch_npu.npu.get_soc_version();assert get_ascend_device_type().name=='A2' and device_type_from_runtime_soc(soc).name=='A2';init_device_properties_triton();s['environment']={'device':torch.npu.get_device_name(0),'soc':soc,'ub':get_ub_size_bytes(),'vllm':vllm.__version__};save()
 importlib.import_module('vllm_ascend.ops.triton');common.load_module('vllm_ascend.ops.triton.gdn','vllm_ascend/ops/triton/gdn/__init__.py',True)
 verify=common.load_module('vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify','vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py').gdn_recoverssm_verify
 commit=common.load_module('vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit','vllm_ascend/ops/triton/gdn/gdn_recoverssm_commit.py').gdn_recoverssm_commit
 from verify_a2 import A2Verify
 from forward_commit import commit_forward
 from fused_step_a2 import FusedStep
 device=torch.device('npu:0');hk,hv,D,Q=16//a.tp,48//a.tp,128,4;torch.manual_seed(442)
 def stats(x):return {'median_ms':statistics.median(x),'min_ms':min(x),'max_ms':max(x),'all_ms':x}
 def timing(fn,reset):
  wall=[];gpu=[];ev1=torch.npu.Event(enable_timing=True);ev2=torch.npu.Event(enable_timing=True)
  for index in range(a.rounds+3):
   reset();torch.npu.synchronize();ev1.record();t=time.perf_counter();fn();ev2.record();torch.npu.synchronize();ms=(time.perf_counter()-t)*1000
   if index>=3:wall.append(ms);gpu.append(ev1.elapsed_time(ev2))
  return {'wall':stats(wall),'device_event':stats(gpu)}
 def tensor_bytes(x):return x.numel()*x.element_size()
 def run_case(B):
  T=B*Q;L=a.layers;case={'batch':B,'status':'running','timing':{},'correctness':{}};s['cases'].append(case);save();log('allocate layer geometry',batch=B,layers=L,tp=a.tp)
  with torch.inference_mode():
   # Distinct initial state in each layer (a different deterministic offset),
   # otherwise common QKV inputs so matched native and Recover paths.
   seed=torch.randn((B,hv,D,D),device=device,dtype=torch.float32)*.02
   packed=torch.randn((1,T,(2*hk+hv)*D),device=device,dtype=torch.bfloat16)
   q,k,v=(z.unflatten(-1,(h,D)).contiguous() for z,h in zip(packed.split([hk*D,hk*D,hv*D],-1),[hk,hk,hv]));A=torch.linspace(-.4,.3,hv,device=device);bias=torch.linspace(-.2,.2,hv,device=device);aa=torch.randn(T,hv,device=device,dtype=torch.bfloat16);bb=torch.randn_like(aa)
   idx=torch.arange(1,B*Q+1,device=device,dtype=torch.int32);starts=idx[::Q].long().contiguous();lens=torch.tensor([0]+[Q]*B,device=device,dtype=torch.int32);pages=torch.arange(1,B+1,device=device,dtype=torch.int32);offsets=torch.arange(0,T+1,Q,device=device,dtype=torch.int32);ones=torch.ones_like(pages);counts=torch.full_like(pages,Q);null=torch.zeros_like(pages)
   # Old states and new two-buffer states: measure allocation directly.
   torch.npu.synchronize();m0=torch.npu.memory_allocated();legacy=[torch.zeros((B*Q+1,hv,D,D),device=device,dtype=torch.float32) for _ in range(L)];torch.npu.synchronize();m1=torch.npu.memory_allocated()
   checkpoints=[torch.zeros((B+1,hv,D,D),device=device,dtype=torch.float32) for _ in range(L)];prev=[torch.empty((B+1,hv,Q,257),device=device,dtype=torch.float32) for _ in range(L)];nxt=[torch.empty_like(x) for x in prev];torch.npu.synchronize();m2=torch.npu.memory_allocated()
   case['memory']={'native_allocator_delta_bytes':m1-m0,'recover_2buffer_allocator_delta_bytes':m2-m1,'native_state_tensor_bytes':sum(tensor_bytes(x) for x in legacy),'recover_state_and_replays_bytes':sum(tensor_bytes(x) for x in checkpoints+prev+nxt),'scope':'states + two replay buffers only; excluded other memory'};save()
   out=[torch.empty((1,T,hv,D),device=device,dtype=torch.bfloat16) for _ in range(L)]
   table=torch.tensor([[[x.data_ptr() for x in checkpoints],[x.stride(0) for x in checkpoints]],[[x.data_ptr() for x in prev],[x.stride(0) for x in prev]]],device=device,dtype=torch.int64)
   tuned=A2Verify(q,v,tile=64,prepare=True,project=True,skiplast=True);fused=FusedStep(q,v,tile=64)
   # Distinct initial layer values, previous replay generated via pristine official verify.
   def reset_new():
    for i,x in enumerate(checkpoints):x[1:].copy_(seed+i*.0001)
   reset_new()
   for x,y,o in zip(checkpoints,prev,out):verify(A,aa,bb,bias,q,k,v,checkpoint_state=x,replay_cache=y,query_start_loc=offsets,state_indices=pages,spec_query_len=Q,out=o)
   torch.npu.synchronize();prev_sums=[float(x.sum().item()) for x in prev] # immutable previous buffer, full equality checked in one-layer study
   # New inputs differ, so fusion cannot accidentally reuse old output.
   packed2=torch.randn_like(packed);q2,k2,v2=(z.unflatten(-1,(h,D)).contiguous() for z,h in zip(packed2.split([hk*D,hk*D,hv*D],-1),[hk,hk,hv]));aa2=torch.randn_like(aa);bb2=torch.randn_like(bb)
   def separate(commit_kind,op):
    if commit_kind=='official':commit(checkpoints[0],prev[0],table,pages,counts,pages,null,null,spec_query_len=Q,align_mode=True)
    else:commit_forward(checkpoints[0],prev[0],table,pages,counts,pages,null,null,spec_query_len=Q,align_mode=True,tile=64,unroll=False)
    for x,y,o in zip(checkpoints,nxt,out):op(A,aa2,bb2,bias,q2,k2,v2,checkpoint_state=x,replay_cache=y,query_start_loc=offsets,state_indices=pages,spec_query_len=Q,out=o)
    return out
   def fused_all():
    for x,y,z,o in zip(checkpoints,prev,nxt,out):fused(A,aa2,bb2,bias,q2,k2,v2,state=x,prev_replay=y,next_replay=z,offsets=offsets,pages=pages,accepted=counts,boundary=null,blens=null,out=o)
    return out
   def old():
    result=[]
    for x in legacy:
     g,beta=fused_gdn_gating_patch(A,aa2,bb2,bias);qn=l2norm_fwd(q2);kn=l2norm_fwd(k2)
     result.append(recurrent_gated_delta_rule(qn.squeeze(0),kn.squeeze(0),v2.squeeze(0),x,g=g.squeeze(0),beta=beta.squeeze(0),scale=D**-.5,actual_seq_lengths=lens,ssm_state_indices=idx,num_accepted_tokens=ones).unsqueeze(0))
    return result
   # Verify cross-variant correctness against separate forward path all layers
   # for count4. Old native uses same committed checkpoint as starting state.
   reset_new();separate('forward',tuned);torch.npu.synchronize();committed=[x[1:].clone() for x in checkpoints];separate_out=[x.clone() for x in out];separate_records=[x[1:].clone() for x in nxt]
   reset_new();fused_all();torch.npu.synchronize()
   def close(x,y,atol,rtol,limit):
    e=(x.float()-y.float()).abs();return bool(torch.isfinite(x).all()) and float((e<=atol+rtol*y.float().abs()).float().mean().item())>=.99 and float(e.max().item())<=limit
   checks=[close(x[1:],st,2**-16,2**-10,.01) and close(o,oo,2**-6,2**-6,1.) and close(y[1:],rr,2**-16,2**-10,.01) for x,st,o,oo,y,rr in zip(checkpoints,committed,out,separate_out,nxt,separate_records)]
   case['correctness']['fused_vs_separate_all_layers']=sum(checks);assert all(checks),'fused state/output/records mismatch'
   assert prev_sums==[float(x.sum().item()) for x in prev];del separate_out,separate_records;torch.npu.empty_cache()
   def reset_old():
    for x,y in zip(legacy,committed):x.index_copy_(0,starts,y)
   sample=[0,L//2,L-1]
   for name,fn,reset in [('native',old,reset_old),('recover_official',lambda:separate('official',verify),reset_new),('recover_tuned',lambda:separate('forward',tuned),reset_new),('recover_fused',fused_all,reset_new)]:
    counts.fill_(4);reset();rr=fn();torch.npu.synchronize();expect=[rr[i].clone() for i in sample];st=[(legacy[i][1:].reshape(B,Q,hv,D,D)[:,Q-1] if name=='native' else checkpoints[i][1:]).clone() for i in sample];del rr
    log('capture 48-layer continuous graph',batch=B,arm=name)
    reset();fn();torch.npu.synchronize();graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):captured=fn()
    reset();graph.replay();torch.npu.synchronize();oo=[bool(torch.equal(captured[i],x)) for i,x in zip(sample,expect)];st_ok=[bool(torch.equal(legacy[i][1:].reshape(B,Q,hv,D,D)[:,Q-1] if name=='native' else checkpoints[i][1:],x)) for i,x in zip(sample,st)];assert all(oo) and all(st_ok),'graph differs from eager'
    case['correctness'][name+'_graph_matches']={'output_layers':sum(oo),'state_layers':sum(st_ok),'checked':3};case['timing'][name+'_graph_accept4']=timing(graph.replay,reset)
    if name!='native':counts.fill_(2);case['timing'][name+'_graph_accept2']=timing(graph.replay,reset_new);counts.fill_(4)
    del graph,captured,expect,st;gc.collect();torch.npu.empty_cache()
   case['status']='ok';case['graph_speedup']=case['timing']['native_graph_accept4']['wall']['median_ms']/case['timing']['recover_fused_graph_accept4']['wall']['median_ms'];case['fused_vs_official_speedup']=case['timing']['recover_official_graph_accept4']['wall']['median_ms']/case['timing']['recover_fused_graph_accept4']['wall']['median_ms'];log('layer case completed',batch=B,speedup=case['graph_speedup'],memory=case['memory'],timings={k:round(v['wall']['median_ms'],3) for k,v in case['timing'].items()});save()
 for B in a.batches:
  try:run_case(B)
  except BaseException as ex:
   s['cases'][-1].update(status='failed',error=repr(ex),traceback=traceback.format_exc());log('case failed',batch=B,error=repr(ex));save()
  finally:gc.collect();torch.npu.empty_cache()
 s['status']='finished';s['valid_cases']=sum(x['status']=='ok' for x in s['cases'])
except BaseException as ex:s.update(status='failed',error=repr(ex),traceback=traceback.format_exc());log('probe error',error=repr(ex))
finally:s['ended_epoch']=time.time();save()
raise SystemExit(0 if s.get('valid_cases')==len(a.batches) else 1)
