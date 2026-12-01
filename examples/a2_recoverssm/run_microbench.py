#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated A2 GDN RecoverSSM feasibility/performance screen.
No installed source/package edits, no vLLM server or external network. Synthetic
per-rank geometry only; runtime imports and kernels must be proved on target.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, importlib, json, os, pathlib, statistics, sys, time, traceback
ROOT=pathlib.Path(__file__).resolve().parent
SRC=ROOT/'source'


def atomic(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n');tmp.replace(path)

def verified_source():
 m=json.loads((ROOT/'source-manifest.json').read_text())
 for name,n,sha256,sha1 in m['files']:
  data=(SRC/name).read_bytes()
  assert len(data)==n and hashlib.sha256(data).hexdigest()==sha256 and hashlib.sha1(('blob '+str(n)+'\0').encode()+data).hexdigest()==sha1,name
 return m

def load_module(name,rel,package=False):
 p=SRC/rel
 if name in sys.modules:raise RuntimeError(f'{name} unexpectedly installed/imported; not testing overlay')
 spec=importlib.util.spec_from_file_location(name,str(p),submodule_search_locations=[str(p.parent)] if package else None)
 if not spec or not spec.loader:raise RuntimeError(f'cannot import {p}')
 m=importlib.util.module_from_spec(spec);sys.modules[name]=m
 try:spec.loader.exec_module(m)
 except BaseException:
  sys.modules.pop(name,None);raise
 if '.' in name:
  parent,child=name.rsplit('.',1)
  setattr(importlib.import_module(parent),child,m)
 return m


def stats(xs):
 return {'n':len(xs),'median_ms':statistics.median(xs),'min_ms':min(xs),'max_ms':max(xs),'all_ms':xs}


def main(args):
 global torch
 out=pathlib.Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
 manifest=verified_source();state={'status':'running','scope':'isolated synthetic GDN operator; not end-to-end tok/s','source':manifest['commit'],'tp_geometry':args.tp,'batches':args.batches,'cases':[],'started_epoch':time.time()}; deadline=time.monotonic()+args.seconds
 atomic(out/'status.json',state)
 def event(msg,**kw):
  line=json.dumps({'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'stage':msg,**kw},ensure_ascii=False,default=str);print(line,flush=True)
  with (out/'progress.log').open('a') as f:f.write(line+'\n')
 try:
  import torch,torch_npu
  import vllm
  from vllm.triton_utils import HAS_TRITON,triton
  from vllm_ascend.device.device_config import get_ascend_device_type,is_950,check_ascend_device_type
  from vllm_ascend.device.hardware import device_type_from_runtime_soc
  from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton,get_ub_size_bytes
  from fla_npu.ops.ascendc import recurrent_gated_delta_rule
  from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
  from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
  if not torch.npu.is_available():raise RuntimeError('target NPU unavailable')
  if not HAS_TRITON:raise RuntimeError('pinned vLLM HAS_TRITON false')
  if not str(vllm.__version__).startswith('0.30.0'):raise RuntimeError(f'unexpected vLLM version {vllm.__version__}')
  torch.npu.set_device(0);check_ascend_device_type()
  dt=get_ascend_device_type();soc=torch_npu.npu.get_soc_version()
  if dt.name!='A2' or is_950() or device_type_from_runtime_soc(soc).name!='A2':raise RuntimeError(f'wrong target hardware: {dt}, soc={soc}')
  init_device_properties_triton()
  state['environment']={'torch':torch.__version__,'torch_npu':getattr(torch_npu,'__version__',None),'vllm':vllm.__version__,'triton':getattr(triton,'__version__',None),'soc':soc,'device_name':torch.npu.get_device_name(0),'build_device_type':str(dt),'ub_bytes':get_ub_size_bytes(),'visible_devices':os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),'native_module':recurrent_gated_delta_rule.__module__}
  event('target compatibility guard passed',**state['environment'])
  # Import pristine source under its canonical module name from PRIVATE bundle.
  importlib.import_module('vllm_ascend.ops.triton')
  load_module('vllm_ascend.ops.triton.gdn','vllm_ascend/ops/triton/gdn/__init__.py',True)
  verify=load_module('vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify','vllm_ascend/ops/triton/gdn/gdn_recoverssm_verify.py').gdn_recoverssm_verify
  commit=load_module('vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit','vllm_ascend/ops/triton/gdn/gdn_recoverssm_commit.py').gdn_recoverssm_commit
  device=torch.device('npu:0');torch.manual_seed(419)
  hk,hv,dim,Q=16//args.tp,48//args.tp,128,4
  # A real request has one accepted base state and four slots in the old
  # recurrent op; RecoverSSM keeps one persistent checkpoint + FP32 records.
  state['geometry']={'key_heads':hk,'value_heads':hv,'head_k_dim':dim,'head_v_dim':dim,'speculative_tokens':Q-1,'verify_tokens':Q,'activation_dtype':'bfloat16','state_dtype':'float32','old_native_persistent_state_bytes_per_request_layer':Q*hv*dim*dim*4,'new_checkpoint_bytes_per_request_layer':hv*dim*dim*4,'new_replay_bytes_per_request_layer':hv*Q*(dim+dim+1)*4,'excludes_conv_and_real_layout_padding':True}
  event('geometry',**state['geometry'])

  for B in args.batches:
   if time.monotonic()+90>deadline:break
   case={'batch':B,'status':'running','correctness':{},'timing':{},'graph':{}}
   state['cases'].append(case);atomic(out/'status.json',state)
   try:
    with torch.inference_mode():
     T=B*Q
     packed=torch.randn((1,T,(2*hk+hv)*dim),device=device,dtype=torch.bfloat16)
     q,k,v=(x.unflatten(-1,(h,dim)).contiguous() for x,h in zip(packed.split([hk*dim,hk*dim,hv*dim],-1),[hk,hk,hv]))
     A=torch.linspace(-0.4,0.3,hv,device=device,dtype=torch.float32)
     bias=torch.linspace(-0.2,0.2,hv,device=device,dtype=torch.float32)
     a=torch.randn(T,hv,device=device,dtype=torch.bfloat16);b=torch.randn(T,hv,device=device,dtype=torch.bfloat16)
     seed=torch.randn((B,hv,dim,dim),device=device,dtype=torch.float32)*.02
     native_state=torch.zeros((B*Q+1,hv,dim,dim),device=device,dtype=torch.float32)
     checkpoint=torch.zeros((B+1,hv,dim,dim),device=device,dtype=torch.float32)
     replay=torch.empty((B+1,hv,Q,2*dim+1),device=device,dtype=torch.float32)
     newout=torch.empty((1,T,hv,dim),device=device,dtype=torch.bfloat16)
     native_indices=torch.arange(1,B*Q+1,device=device,dtype=torch.int32)
     starts=native_indices[::Q].long().contiguous()
     old_lens=torch.tensor([0]+[Q]*B,device=device,dtype=torch.int32)
     pages=torch.arange(1,B+1,device=device,dtype=torch.int32)
     offsets=torch.arange(0,T+1,Q,device=device,dtype=torch.int32)
     ones=torch.ones_like(pages);counts=torch.full_like(pages,Q);null=torch.zeros_like(pages)
     addr=torch.tensor([[[checkpoint.data_ptr()],[checkpoint.stride(0)]],[[replay.data_ptr()],[replay.stride(0)]]],device=device,dtype=torch.int64)
     def reset_native():native_state.index_copy_(0,starts,seed)
     def reset_new():checkpoint[1:].copy_(seed)
     def native_call():
      g,beta=fused_gdn_gating_patch(A,a,b,bias)
      qn=l2norm_fwd(q);kn=l2norm_fwd(k)
      return recurrent_gated_delta_rule(qn.squeeze(0),kn.squeeze(0),v.squeeze(0),native_state,g=g.squeeze(0),beta=beta.squeeze(0),scale=dim**-.5,actual_seq_lengths=old_lens,ssm_state_indices=native_indices,num_accepted_tokens=ones).unsqueeze(0)
     def new_verify():return verify(A,a,b,bias,q,k,v,checkpoint_state=checkpoint,replay_cache=replay,query_start_loc=offsets,state_indices=pages,spec_query_len=Q,out=newout)
     def new_commit():return commit(checkpoint,replay,addr,pages,counts,pages,null,null,spec_query_len=Q,align_mode=False)
     def new_call():new_verify();new_commit();return newout
     def check(x,y,label):
      assert x.shape==y.shape,(label,x.shape,y.shape)
      x=x.detach().cpu().double();y=y.detach().cpu().double();dtype= 'fp32' if label.startswith('state') or label.startswith('cpu_state') else 'bf16'
      atol,rtol,limit=(2**-16,2**-10,0.01) if dtype=='fp32' else (2**-6,2**-6,1.0)
      e=(x-y).abs();finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all());ratio=float((e<=atol+rtol*y.abs()).double().mean());mx=float(e.max());l2=float(torch.linalg.vector_norm(e)/torch.linalg.vector_norm(y).clamp_min(1e-15));result={'dtype':dtype,'mixed_atol':atol,'mixed_rtol':rtol,'pass_ratio':ratio,'max_abs':mx,'max_abs_limit':limit,'relative_l2':l2,'finite':finite,'within_official_style_tolerance':finite and ratio>=0.99 and mx<=limit}
      case['correctness'][label]=result;return result['within_official_style_tolerance']
     # Compile/execute references independently. Check all Q verification outputs,
     # pristine checkpoint, then accepted 1..4 using the same records and old slots.
     event('compile and verify',batch=B)
     reset_native();base=native_call().clone();torch.npu.synchronize()
     # All actual candidate states from the current native path.
     old_snap=native_state[1:].view(B,Q,hv,dim,dim).clone()
     reset_new();before=checkpoint.clone();res=new_verify().clone();torch.npu.synchronize()
     case['correctness']['checkpoint_preserved_verify']=bool(torch.equal(before,checkpoint));check(res,base,'output_vs_native')
     # Independent FP64 recurrence for EVERY batch row. Native GDN rounds
     # Q/K and beta to BF16 before the recurrence; RecoverSSM fuses them in
     # FP32. Native FP32 state is thus a comparator, not the exact oracle.
     aq=a.cpu().double().reshape(B,Q,hv);bb=b.cpu().double().reshape(B,Q,hv);alog=A.cpu().double();db=bias.cpu().double()
     qq=q[0].cpu().double().reshape(B,Q,hk,dim);kk=k[0].cpu().double().reshape(B,Q,hk,dim);vv=v[0].cpu().double().reshape(B,Q,hv,dim)
     qq=qq/(qq.square().sum(-1,keepdim=True)+1e-6).sqrt();kk=kk/(kk.square().sum(-1,keepdim=True)+1e-6).sqrt();qq=qq.repeat_interleave(hv//hk,dim=2)*dim**-.5;kk=kk.repeat_interleave(hv//hk,dim=2)
     dc=(-alog.exp()*torch.nn.functional.softplus(aq+db)).exp();bt=bb.sigmoid();ref=seed.cpu().double();ys=[];ss=[]
     for i in range(Q):
      ref=ref*dc[:,i,:,None,None];delta=bt[:,i,:,None]*(vv[:,i]-torch.einsum('bhvk,bhk->bhv',ref,kk[:,i]));ref=ref+torch.einsum('bhv,bhk->bhvk',delta,kk[:,i]);ys.append(torch.einsum('bhvk,bhk->bhv',ref,qq[:,i]));ss.append(ref.clone())
     oracle=torch.stack(ys,dim=1).reshape(1,T,hv,dim);check(res,oracle,'cpu_output_recover');check(base,oracle,'cpu_output_native')
     for accepted in (1,2,3,4):
      reset_new();counts.fill_(accepted);new_commit();torch.npu.synchronize()
      check(checkpoint[1:],old_snap[:,accepted-1],f'state_accept{accepted}_vs_native')
      check(checkpoint[1:],ss[accepted-1],f'cpu_state_accept{accepted}_recover')
      check(old_snap[:,accepted-1],ss[accepted-1],f'cpu_state_accept{accepted}_native')
     counts.fill_(Q)
     recover_accepted4=checkpoint[1:].clone()
     case['correctness_pass']=case['correctness']['checkpoint_preserved_verify'] and all(case['correctness'][k]['within_official_style_tolerance'] for k in ['output_vs_native','cpu_output_recover','cpu_output_native']+[f'cpu_state_accept{i}_recover' for i in (1,2,3,4)])
     case['state_comparison_scope']='RecoverSSM against independent FP64 oracle; native BF16-normalized-input state difference reported, not treated as mathematical reference'
     atomic(out/f'b{B}-correctness.json',case['correctness']);atomic(out/'status.json',state)
     if not case['correctness_pass']:
      case['status']='numerical_review';event('numerical review required',batch=B,checks={k:v.get('pass_ratio') if isinstance(v,dict) else v for k,v in case['correctness'].items()});atomic(out/'status.json',state);continue
     def elapsed(fn,reset,rounds):
      # Measure synchronized wall time. Device event recorded too when supported.
      ws=[];ds=[]
      e1,e2=None,None
      try:e1,e2=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
      except Exception:pass
      for i in range(rounds+3):
       if time.monotonic()+5>deadline:break
       reset();torch.npu.synchronize()
       if e1:e1.record()
       t=time.perf_counter();fn()
       if e2:e2.record()
       torch.npu.synchronize();w=(time.perf_counter()-t)*1000
       if i>=3:
        ws.append(w)
        if e1:
         try:ds.append(e1.elapsed_time(e2))
         except Exception:pass
      if not ws:raise TimeoutError('no timed repeat completed')
      return {'wall':stats(ws),'device_event':stats(ds) if ds else None}
     case['timing']['native_eager']=elapsed(native_call,reset_native,args.rounds)
     case['timing']['recover_eager']=elapsed(new_call,reset_new,args.rounds)
     # NPUGraph capture uses identical shapes/addresses and resets only the base
     # state outside timing. Correctness of graph replay is rechecked explicitly.
     if args.graph:
      for name,fn,reset in [('native',native_call,reset_native),('recover',new_call,reset_new)]:
       event('capture graph',batch=B,arm=name)
       try:
        reset();fn();torch.npu.synchronize();gr=torch.npu.NPUGraph()
        with torch.npu.graph(gr):graph_output=fn()
        reset();gr.replay();torch.npu.synchronize()
        ref_out=base if name=='native' else res
        graph_ok=check(graph_output,ref_out,f'output_graph_{name}')
        expected=old_snap[:,Q-1] if name=='native' else recover_accepted4
        state_ok=check(native_state[1:].view(B,Q,hv,dim,dim)[:,Q-1] if name=='native' else checkpoint[1:],expected,f'state_graph_{name}')
        case['graph'][name]={'replay_output_ok':graph_ok,'replay_state_ok':state_ok}
        if graph_ok and state_ok:
         case['timing'][name+'_graph']=elapsed(gr.replay,reset,args.rounds)
         if name=='recover':
          for accepted in (1,2):
           counts.fill_(accepted);reset();gr.replay();torch.npu.synchronize()
           aok=check(checkpoint[1:],ss[accepted-1],f'cpu_state_graph_accept{accepted}_recover')
           if aok:case['timing'][f'recover_graph_accept{accepted}']=elapsed(gr.replay,reset,args.rounds)
          counts.fill_(Q)
       except BaseException as exc:
        case['graph'][name]={'error':repr(exc),'traceback':traceback.format_exc()};event('graph failed',batch=B,arm=name,error=repr(exc))
      if all(name+'_graph' in case['timing'] for name in ['native','recover']):
       case['graph_speedup']=case['timing']['native_graph']['wall']['median_ms']/case['timing']['recover_graph']['wall']['median_ms']
     case['eager_speedup']=case['timing']['native_eager']['wall']['median_ms']/case['timing']['recover_eager']['wall']['median_ms'];case['status']='ok' if (not args.graph or 'graph_speedup' in case) else 'graph_unqualified'
     event('case completed',batch=B,status=case['status'],eager_speedup=case['eager_speedup'],graph_speedup=case.get('graph_speedup'))
   except BaseException as exc:
    case.update(status='failed',error=repr(exc),traceback=traceback.format_exc());event('case failed',batch=B,error=repr(exc))
   finally:atomic(out/f'b{B}.json',case);atomic(out/'status.json',state)
  state['status']='finished' if len(state['cases'])==len(args.batches) else 'partial_budget'
  state['qualified_graph_cases']=sum(c['status']=='ok' and 'graph_speedup' in c for c in state['cases']);state['correct_cases']=sum(c.get('correctness_pass',False) for c in state['cases'])
 except BaseException as ex:
  state.update(status='failed',error=repr(ex),traceback=traceback.format_exc());event('compatibility failure',error=repr(ex))
 finally:
  state['ended_epoch']=time.time();atomic(out/'status.json',state);event('microbenchmark ended',status=state['status'],correct_cases=state.get('correct_cases'),graph_cases=state.get('qualified_graph_cases'))
 return 0 if state.get('qualified_graph_cases',0) or (not args.graph and state.get('correct_cases',0)) else 1

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--tp',type=int,choices=[1,2],default=2);p.add_argument('--batches',nargs='+',type=int,default=[1,16,32]);p.add_argument('--rounds',type=int,default=12);p.add_argument('--seconds',type=int,default=900);p.add_argument('--no-graph',dest='graph',action='store_false');a=p.parse_args();raise SystemExit(main(a))
