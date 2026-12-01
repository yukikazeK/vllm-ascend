# SPDX-License-Identifier: Apache-2.0
"""Experimental D128 FP32-state GDN Verify. Extra variants are mathematical
reformulations and must pass independent records/output checks on A2.
Not a general backend or production graph capture implementation.
"""
import torch
from vllm.triton_utils import triton,tl

@triton.jit
def _prepare(q,k,a,b,A,bias,qn,kn,decay,beta,HK:tl.constexpr,HV:tl.constexpr,SQ:tl.constexpr,SK:tl.constexpr,SA:tl.constexpr,SB:tl.constexpr):
    pid=tl.program_id(0);ti=pid//HK;hi=pid%HK;x=tl.arange(0,128)
    qv=tl.load(q+ti*SQ+hi*128+x).to(tl.float32);kv=tl.load(k+ti*SK+hi*128+x).to(tl.float32)
    qv=qv*tl.rsqrt(tl.sum(qv*qv,axis=0)+1e-6)*(128**-.5);kv=kv*tl.rsqrt(tl.sum(kv*kv,axis=0)+1e-6)
    tl.store(qn+ti*HK*128+hi*128+x,qv);tl.store(kn+ti*HK*128+hi*128+x,kv)
    ratio:tl.constexpr=HV//HK
    hh=hi*ratio+tl.arange(0,4);mask=hh<(hi+1)*ratio
    av=tl.load(a+ti*SA+hh,mask=mask,other=0).to(tl.float32)+tl.load(bias+hh,mask=mask,other=0).to(tl.float32)
    neg=-tl.exp(tl.load(A+hh,mask=mask,other=0).to(tl.float32));bv=tl.load(b+ti*SB+hh,mask=mask,other=0).to(tl.float32)
    sp=tl.where(av<=20,tl.log(1+tl.exp(av)),av)
    tl.store(decay+ti*HV+hh,tl.exp(neg*sp),mask=mask);tl.store(beta+ti*HV+hh,tl.sigmoid(bv),mask=mask)

@triton.jit
def _verify(q,k,v,a,b,A,bias,pq,pk,pd,pb,state,replay,offsets,pages,out,
            SQ:tl.constexpr,SK:tl.constexpr,SV:tl.constexpr,SA:tl.constexpr,SB:tl.constexpr,
            SSTATE:tl.constexpr,RSTR:tl.constexpr,OSTR:tl.constexpr,HK:tl.constexpr,HV:tl.constexpr,BV:tl.constexpr,Q:tl.constexpr,
            PREP:tl.constexpr,PROJECT:tl.constexpr,UNROLL:tl.constexpr,SKIPLAST:tl.constexpr):
    tile=tl.program_id(0);h=tl.program_id(1);row=tl.program_id(2)
    start=tl.load(offsets+row).to(tl.int64);end=tl.load(offsets+row+1).to(tl.int64);length=end-start
    if length<=0:return
    page=tl.load(pages+row).to(tl.int64);rk=tl.arange(0,128);rv=tile*BV+tl.arange(0,BV);keyhead=h//(HV//HK)
    if page<=0:
        for i in range(length):tl.store(out+(start+i)*OSTR[1]+h*OSTR[2]+rv,0.)
        return
    st=tl.load(state+page*SSTATE[0]+h*SSTATE[1]+rv[:,None]*SSTATE[2]+rk[None,:]*SSTATE[3]).to(tl.float32)
    if not PREP:
        neg=-tl.exp(tl.load(A+h).to(tl.float32));db=tl.load(bias+h).to(tl.float32)
    if UNROLL:
        for i in tl.static_range(Q):
            if i<length:
                st=_step(q,k,v,a,b,pq,pk,pd,pb,replay,out,st,start+i,i,length,page,h,keyhead,rk,rv,neg if not PREP else 0.,db if not PREP else 0.,SQ,SK,SV,SA,SB,RSTR,OSTR,HK,HV,PREP,PROJECT,SKIPLAST,tile)
    else:
        for i in range(length):
            st=_step(q,k,v,a,b,pq,pk,pd,pb,replay,out,st,start+i,i,length,page,h,keyhead,rk,rv,neg if not PREP else 0.,db if not PREP else 0.,SQ,SK,SV,SA,SB,RSTR,OSTR,HK,HV,PREP,PROJECT,SKIPLAST,tile)

@triton.jit
def _step(q,k,v,a,b,pq,pk,pd,pb,replay,out,st,ti,i,length,page,h,kh,rk,rv,neg,db,SQ:tl.constexpr,SK:tl.constexpr,SV:tl.constexpr,SA:tl.constexpr,SB:tl.constexpr,RSTR:tl.constexpr,OSTR:tl.constexpr,HK:tl.constexpr,HV:tl.constexpr,PREP:tl.constexpr,PROJECT:tl.constexpr,SKIPLAST:tl.constexpr,tile):
    if PREP:
        qv=tl.load(pq+ti*HK*128+kh*128+rk);kv=tl.load(pk+ti*HK*128+kh*128+rk);d=tl.load(pd+ti*HV+h);bt=tl.load(pb+ti*HV+h)
    else:
        qv=tl.load(q+ti*SQ+kh*128+rk).to(tl.float32);kv=tl.load(k+ti*SK+kh*128+rk).to(tl.float32)
        qv=qv*tl.rsqrt(tl.sum(qv*qv,axis=0)+1e-6)*(128**-.5);kv=kv*tl.rsqrt(tl.sum(kv*kv,axis=0)+1e-6)
        av=tl.load(a+ti*SA+h).to(tl.float32)+db;d=tl.exp(neg*tl.where(av<=20,tl.log(1+tl.exp(av)),av));bt=tl.sigmoid(tl.load(b+ti*SB+h).to(tl.float32))
    vv=tl.load(v+ti*SV+h*128+rv).to(tl.float32)
    if PROJECT:
        # Mathematically equivalent to recurrence but no full decayed-state
        # materialization before the K projection. Output from dot identities.
        corr=(vv-d*tl.sum(st*kv[None,:],axis=1))*bt
        y=d*tl.sum(st*qv[None,:],axis=1)+corr*tl.sum(kv*qv,axis=0)
        if SKIPLAST:
            if i+1<length:st=st*d+corr[:,None]*kv[None,:]
        else:st=st*d+corr[:,None]*kv[None,:]
    else:
        z=st*d;corr=(vv-tl.sum(z*kv[None,:],axis=1))*bt;st=z+corr[:,None]*kv[None,:];y=tl.sum(st*qv[None,:],axis=1)
    tl.store(out+ti*OSTR[1]+h*OSTR[2]+rv,y)
    rec=replay+page*RSTR[0]+h*RSTR[1]+i*RSTR[2]
    tl.store(rec+rv*RSTR[3],corr)
    if tile==0:
        tl.store(rec+(128+rk)*RSTR[3],kv);tl.store(rec+256*RSTR[3],d)
    return st

class A2Verify:
    """Preallocate reusable FP32 preprocessing scratch before capture."""
    def __init__(self,q,v,*,tile=64,prepare=False,project=False,unroll=False,skiplast=False):
        self.tile=tile;self.prepare=prepare;self.project=project;self.unroll=unroll;self.skiplast=skiplast
        T=q.shape[1];HK=q.shape[2];HV=v.shape[2];dev=q.device
        self.tmp=(torch.empty((T,HK,128),device=dev,dtype=torch.float32),torch.empty((T,HK,128),device=dev,dtype=torch.float32),torch.empty((T,HV),device=dev,dtype=torch.float32),torch.empty((T,HV),device=dev,dtype=torch.float32))
    def __call__(self,A,a,b,bias,q,k,v,*,checkpoint_state,replay_cache,query_start_loc,state_indices,spec_query_len,out):
        assert q.shape[-1]==v.shape[-1]==128 and checkpoint_state.dtype==torch.float32 and spec_query_len==4 and self.tile in (32,64,128)
        T=q.shape[1];HK=q.shape[2];HV=v.shape[2];assert HV==HK*3 and self.tmp[0].shape[:2]==(T,HK)
        pq,pk,pd,pb=self.tmp
        if self.prepare:_prepare[(T*HK,)](q,k,a,b,A,bias,pq,pk,pd,pb,HK,HV,q.stride(1),k.stride(1),a.stride(0),b.stride(0),num_warps=4,enable_fp_fusion=False)
        _verify[(128//self.tile,HV,state_indices.numel())](q,k,v,a,b,A,bias,pq,pk,pd,pb,checkpoint_state,replay_cache,query_start_loc,state_indices,out,q.stride(1),k.stride(1),v.stride(1),a.stride(0),b.stride(0),checkpoint_state.stride(),replay_cache.stride(),out.stride(),HK,HV,self.tile,spec_query_len,self.prepare,self.project,self.unroll,self.skiplast,num_warps=4,enable_fp_fusion=False)
        return out
