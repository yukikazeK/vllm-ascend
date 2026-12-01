# SPDX-License-Identifier: Apache-2.0
"""Experimental continuous Decode: apply previous accepted replay in registers,
store the new checkpoint, then verify next candidates using that same state.
Does not implement scheduler lifecycle or cache eviction/ownership transitions.
Restricted to D128 FP32 state, Q4, in-place final page, disjoint boundary page.
"""
import torch
from vllm.triton_utils import triton,tl
from verify_a2 import _prepare,_step

# Two replay buffers are independent. Never overwrite key/decay used by another
# tile until the previous step has finished; separate pointers avoid a race.
@triton.jit
def _fused_safe(q,k,v,a,b,A,bias,pq,pk,pd,pb,state,prev_replay,next_replay,offsets,pages,accepted,boundary,blens,out,
           SQ:tl.constexpr,SK:tl.constexpr,SV:tl.constexpr,SA:tl.constexpr,SB:tl.constexpr,SSTATE:tl.constexpr,RSTR:tl.constexpr,OSTR:tl.constexpr,HK:tl.constexpr,HV:tl.constexpr,BV:tl.constexpr,Q:tl.constexpr):
    tile=tl.program_id(0);h=tl.program_id(1);row=tl.program_id(2);start=tl.load(offsets+row).to(tl.int64);end=tl.load(offsets+row+1).to(tl.int64);length=end-start
    if length<=0:return
    page=tl.load(pages+row).to(tl.int64);rk=tl.arange(0,128);rv=tile*BV+tl.arange(0,BV);kh=h//(HV//HK)
    if page<=0:
        for i in range(length):tl.store(out+(start+i)*OSTR[1]+h*OSTR[2]+rv,0.)
        return
    span=h*SSTATE[1]+rv[:,None]*SSTATE[2]+rk[None,:]*SSTATE[3]
    st=tl.load(state+page*SSTATE[0]+span).to(tl.float32)
    prev=tl.minimum(tl.load(accepted+row),Q);bp=tl.load(boundary+row).to(tl.int64);bl=tl.minimum(tl.load(blens+row),prev)
    need=(bp>0)&~((bp==page)&(bl==prev))
    if need & (bl==0):tl.store(state+bp*SSTATE[0]+span,st)
    recbase=prev_replay+page*RSTR[0]+h*RSTR[1]
    for t in range(prev):
        ptr=recbase+t*RSTR[2];corr=tl.load(ptr+rv*RSTR[3]);key=tl.load(ptr+(128+rk)*RSTR[3]);dec=tl.load(ptr+256*RSTR[3]);st=st*dec+corr[:,None]*key[None,:]
        if need & (t+1==bl):tl.store(state+bp*SSTATE[0]+span,st)
    tl.store(state+page*SSTATE[0]+span,st)
    for i in range(length):
        st=_step(q,k,v,a,b,pq,pk,pd,pb,next_replay,out,st,start+i,i,length,page,h,kh,rk,rv,0.,0.,SQ,SK,SV,SA,SB,RSTR,OSTR,HK,HV,True,True,True,tile)

class FusedStep:
    def __init__(self,q,v,tile=64):
        self.tile=tile;T=q.shape[1];HK=q.shape[2];HV=v.shape[2];dev=q.device
        self.tmp=(torch.empty((T,HK,128),device=dev,dtype=torch.float32),torch.empty((T,HK,128),device=dev,dtype=torch.float32),torch.empty((T,HV),device=dev,dtype=torch.float32),torch.empty((T,HV),device=dev,dtype=torch.float32))
    def __call__(self,A,a,b,bias,q,k,v,*,state,prev_replay,next_replay,offsets,pages,accepted,boundary,blens,out):
        assert state.dtype==prev_replay.dtype==next_replay.dtype==torch.float32 and state.shape[-2:]==(128,128)
        assert prev_replay.shape==next_replay.shape and prev_replay.stride()==next_replay.stride() and prev_replay.data_ptr()!=next_replay.data_ptr()
        T=q.shape[1];HK=q.shape[2];HV=v.shape[2];assert HV==3*HK and self.tile in (32,64)
        pq,pk,pd,pb=self.tmp
        _prepare[(T*HK,)](q,k,a,b,A,bias,pq,pk,pd,pb,HK,HV,q.stride(1),k.stride(1),a.stride(0),b.stride(0),num_warps=4,enable_fp_fusion=False)
        _fused_safe[(128//self.tile,HV,pages.numel())](q,k,v,a,b,A,bias,pq,pk,pd,pb,state,prev_replay,next_replay,offsets,pages,accepted,boundary,blens,out,q.stride(1),k.stride(1),v.stride(1),a.stride(0),b.stride(0),state.stride(),prev_replay.stride(),out.stride(),HK,HV,self.tile,4,num_warps=4,enable_fp_fusion=False)
        return out
