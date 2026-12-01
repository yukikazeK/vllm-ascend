#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""48-layer synthetic GDN, comparing same shape native graph vs RecoverSSM verify + fused commit."""
from pathlib import Path
import argparse,json,os,statistics,time,traceback,sys,gc,importlib
import run_microbench as common
p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--tp',type=int,choices=[1,2],required=True);p.add_argument('--batches',nargs='+',type=int,default=[16,32]);p.add_argument('--layers',type=int,default=48);p.add_argument('--rounds',type=int,default=8);a=p.parse_args();r=Path(a.out);r.mkdir(parents=True,exist_ok=True)
s={'status':'running','tp_geometry':a.tp,'layers':a.layers,'batches':a.batches,'scope':'synthetic 48 GDN layers only; native vs official RecoverSSM vs A2 optimized; align mode true, no boundary, actual graph','cases':[],'started_epoch':time.time()}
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
   # Actual tensor allocation deltas (allocated bytes, not reserved). Separate
   # persistent state vs replay storage; exclude null rows in the formula.
   torch.npu.synchronize();m0=torch.npu.memory_allocated();legacy=[torch.zeros((B*Q+1,hv,D,D),device=device,dtype=torch.float32) for _ in range(L)];torch.npu.synchronize();m1=torch.npu.memory_allocated()
   checkpoints=[torch.zeros((B+1,hv,D,D),device=device,dtype=torch.float32) for _ in range(L)];replay=[torch.empty((B+1,hv,Q,2*D+1),device=device,dtype=torch.float32) for _ in range(L)];torch.npu.synchronize();m2=torch.npu.memory_allocated()
   case['memory']={'native_state_tensor_bytes':sum(tensor_bytes(x) for x in legacy),'recover_checkpoint_tensor_bytes':sum(tensor_bytes(x) for x in checkpoints),'recover_replay_tensor_bytes':sum(tensor_bytes(x) for x in replay),'native_allocator_delta_bytes':m1-m0,'recover_allocator_delta_bytes':m2-m1,'scope':'synthetic live states/replay only; includes null row per layer; no convolution/checkpoint retention/pool padding/model weights'};save()
   out=[torch.empty((1,T,hv,D),device=device,dtype=torch.bfloat16) for _ in range(L)]
   tables=torch.tensor([[[x.data_ptr() for x in checkpoints],[x.stride(0) for x in checkpoints]],[[x.data_ptr() for x in replay],[x.stride(0) for x in replay]]],device=device,dtype=torch.int64)
   tables_single=[torch.tensor([[[x.data_ptr()],[x.stride(0)]],[[y.data_ptr()],[y.stride(0)]]],device=device,dtype=torch.int64) for x,y in zip(checkpoints,replay)]
   def reset_old():
    for i,x in enumerate(legacy):x.index_copy_(0,starts,seed+i*.0001)
   def reset_new():
    for i,x in enumerate(checkpoints):x[1:].copy_(seed+i*.0001)
   def old():
    result=[]
    for x in legacy:
     g,beta=fused_gdn_gating_patch(A,aa,bb,bias);qn=l2norm_fwd(q);kn=l2norm_fwd(k)
     result.append(recurrent_gated_delta_rule(qn.squeeze(0),kn.squeeze(0),v.squeeze(0),x,g=g.squeeze(0),beta=beta.squeeze(0),scale=D**-.5,actual_seq_lengths=lens,ssm_state_indices=idx,num_accepted_tokens=ones).unsqueeze(0))
    return result
   tuned=A2Verify(q,v,tile=64,prepare=True,project=True,unroll=False,skiplast=True)
   def verify_all(op=verify):
    for x,y,o in zip(checkpoints,replay,out):op(A,aa,bb,bias,q,k,v,checkpoint_state=x,replay_cache=y,query_start_loc=offsets,state_indices=pages,spec_query_len=Q,out=o)
   def commit_all(align=True):commit(checkpoints[0],replay[0],tables,pages,counts,pages,null,null,spec_query_len=Q,align_mode=align)
   def commit_tuned():commit_forward(checkpoints[0],replay[0],tables,pages,counts,pages,null,null,spec_query_len=Q,align_mode=True,tile=64,unroll=False)
   def recover():verify_all();commit_all(True);return out
   def recover_tuned():verify_all(tuned);commit_tuned();return out
   def separate():
    for x,y,t in zip(checkpoints,replay,tables_single):commit(x,y,t,pages,counts,pages,null,null,spec_query_len=Q,align_mode=True)
   # Verify fused address table against individual official commit on every
   # layer with different state. Retain CPU checksum, not massive snapshots.
   reset_new();verify_all();separate();torch.npu.synchronize();refs=[x[1:].clone() for x in checkpoints]
   reset_new();verify_all();commit_all(True);torch.npu.synchronize()
   eq=[bool(torch.equal(x[1:],ref)) for x,ref in zip(checkpoints,refs)];case['correctness']['fused_vs_separate_48_layers_exact']=sum(eq);assert all(eq),'fused commit mismatch'
   # Cross-variant verification against official RecoverSSM across all 48 layers.
   reset_new();recover_tuned();torch.npu.synchronize();checks=[]
   for x,ref in zip(checkpoints,refs):
    err=(x[1:]-ref).abs();ratio=float((err<=2**-16+2**-10*ref.abs()).float().mean().item());mx=float(err.max().item());checks.append((ratio,mx))
   case['correctness']['tuned_vs_official_48_layers']={'min_pass_ratio':min(x[0] for x in checks),'max_abs':max(x[1] for x in checks),'passed':all(x[0]>=.99 and x[1]<=.01 for x in checks)};assert case['correctness']['tuned_vs_official_48_layers']['passed']
   del refs;torch.npu.empty_cache();sample=[0,L//2,L-1]
   for name,fn,reset in [('native',old,reset_old),('recover_official',recover,reset_new),('recover_tuned',recover_tuned,reset_new)]:
    reset();rr=fn();torch.npu.synchronize();expect=[rr[i].clone() for i in sample];st=[(legacy[i][1:].reshape(B,Q,hv,D,D)[:,Q-1] if name=='native' else checkpoints[i][1:]).clone() for i in sample];del rr
    log('capture 48-layer graph',batch=B,arm=name)
    reset();fn();torch.npu.synchronize();graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):captured=fn()
    reset();graph.replay();torch.npu.synchronize()
    oo=[bool(torch.equal(captured[i],x)) for i,x in zip(sample,expect)];st_ok=[bool(torch.equal(legacy[i][1:].reshape(B,Q,hv,D,D)[:,Q-1] if name=='native' else checkpoints[i][1:],x)) for i,x in zip(sample,st)]
    case['correctness'][name+'_graph_same_as_eager']={'output_layers_match':sum(oo),'state_layers_match':sum(st_ok),'checked_layers':len(sample)};assert all(oo) and all(st_ok),'graph replay differs from eager'
    case['timing'][name+'_graph_accept4']=timing(graph.replay,reset)
    if name!='native':
     counts.fill_(2);case['timing'][name+'_graph_accept2']=timing(graph.replay,reset_new);counts.fill_(Q)
    del graph,captured,expect,st;gc.collect();torch.npu.empty_cache()
   for name,fn,reset in [('verify_all_official',verify_all,reset_new),('verify_all_tuned',lambda:verify_all(tuned),reset_new),('fused_commit_official',lambda:commit_all(True),reset_new),('fused_commit_tuned',commit_tuned,reset_new)]:
    reset();fn();torch.npu.synchronize();g=torch.npu.NPUGraph()
    with torch.npu.graph(g):fn()
    case['timing'][name]=timing(g.replay,reset);del g;gc.collect();torch.npu.empty_cache()
   case['status']='ok';case['graph_speedup']=case['timing']['native_graph_accept4']['wall']['median_ms']/case['timing']['recover_tuned_graph_accept4']['wall']['median_ms'];case['tuned_vs_official_speedup']=case['timing']['recover_official_graph_accept4']['wall']['median_ms']/case['timing']['recover_tuned_graph_accept4']['wall']['median_ms'];log('layer case completed',batch=B,speedup=case['graph_speedup'],memory=case['memory'],timings={k:round(v['wall']['median_ms'],3) for k,v in case['timing'].items()});save()
 for B in a.batches:
  try:run_case(B)
  except BaseException as ex:
   s['cases'][-1].update(status='failed',error=repr(ex),traceback=traceback.format_exc());log('case failed',batch=B,error=repr(ex));save()
  finally:gc.collect();torch.npu.empty_cache()
 s['status']='finished';s['valid_cases']=sum(x['status']=='ok' for x in s['cases'])
except BaseException as ex:s.update(status='failed',error=repr(ex),traceback=traceback.format_exc());log('probe error',error=repr(ex))
finally:s['ended_epoch']=time.time();save()
raise SystemExit(0 if s.get('valid_cases')==len(a.batches) else 1)
