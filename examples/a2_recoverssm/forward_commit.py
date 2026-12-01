# SPDX-License-Identifier: Apache-2.0
"""Experimental exact-algebra forward replay for A2, not production integration.
Preserves official commit pointer table and per-head strides. Only D128 FP32
checkpoint/replay geometry screened. No new persistent candidate state.
"""
import torch
from vllm.triton_utils import tl,triton

@triton.jit(do_not_specialize=['num_layers'])
def _forward_commit(state_ref,base_addrs,block_strides,replay_ref,replay_addrs,replay_block_strides,src_ids,lens,final_ids,boundary_ids,boundary_lens,
                    stride_state_head,stride_state_v,stride_state_k,stride_replay_head,stride_replay_pos,stride_replay_dim,stride_src,num_layers,H:tl.constexpr,BV:tl.constexpr,Q:tl.constexpr,UNROLL:tl.constexpr,ALIGN:tl.constexpr):
    pid=tl.program_id(0);tiles=128//BV
    pv=pid%tiles;z=pid//tiles;pb=z//(num_layers*H);z=z%(num_layers*H);pl=z//H;ph=z%H
    length=tl.minimum(tl.load(lens+pb),Q)
    src=tl.load(src_ids+pb*stride_src).to(tl.int64);final=tl.load(final_ids+pb).to(tl.int64)
    if length<=0 or src<=0 or final<=0:return
    state=tl.load(base_addrs+pl).to(tl.pointer_type(state_ref.dtype.element_ty));sstride=tl.load(block_strides+pl).to(tl.int64)
    rp=tl.load(replay_addrs+pl).to(tl.pointer_type(replay_ref.dtype.element_ty));rstride=tl.load(replay_block_strides+pl).to(tl.int64)
    kk=tl.arange(0,128);vv=pv*BV+tl.arange(0,BV)
    span=ph*stride_state_head+vv[:,None]*stride_state_v+kk[None,:]*stride_state_k
    val=tl.load(state+src*sstride+span).to(tl.float32)
    pos=rp+src*rstride+ph*stride_replay_head
    boundary=tl.load(boundary_ids+pb).to(tl.int64);blen=tl.minimum(tl.load(boundary_lens+pb),length)
    need=(boundary>0)&~((boundary==final)&(blen==length))
    if ALIGN:
        if need & (blen==0):tl.store(state+boundary*sstride+span,val)
    if UNROLL:
        for t in tl.static_range(Q):
            if t<length:
                rp_t=pos+t*stride_replay_pos
                correction=tl.load(rp_t+vv*stride_replay_dim).to(tl.float32)
                key=tl.load(rp_t+(128+kk)*stride_replay_dim).to(tl.float32)
                decay=tl.load(rp_t+256*stride_replay_dim).to(tl.float32)
                val=val*decay+correction[:,None]*key[None,:]
                if ALIGN:
                    if need & (t+1==blen):tl.store(state+boundary*sstride+span,val)
    else:
        for t in range(length):
            rp_t=pos+t*stride_replay_pos
            correction=tl.load(rp_t+vv*stride_replay_dim).to(tl.float32)
            key=tl.load(rp_t+(128+kk)*stride_replay_dim).to(tl.float32)
            decay=tl.load(rp_t+256*stride_replay_dim).to(tl.float32)
            val=val*decay+correction[:,None]*key[None,:]
            if ALIGN:
                if need & (t+1==blen):tl.store(state+boundary*sstride+span,val)
    tl.store(state+final*sstride+span,val)

def commit_forward(state,replay,addr,src,lens,final,boundary,blens,*,spec_query_len,align_mode,tile=64,unroll=False):
    assert state.dtype==replay.dtype==torch.float32 and state.shape[-2:]==(128,128) and replay.shape[-1]==257
    assert tile in (16,32,64,128) and align_mode in (True,False)
    L=addr.shape[2];H=state.shape[1];B=src.numel()
    _forward_commit[(L*H*B*(128//tile),)](state,addr[0,0],addr[0,1],replay,addr[1,0],addr[1,1],src,lens,final,boundary,blens,state.stride(1),state.stride(2),state.stride(3),replay.stride(1),replay.stride(2),replay.stride(3),src.stride(0),L,H,tile,spec_query_len,unroll,align_mode,num_warps=4,enable_fp_fusion=False)
