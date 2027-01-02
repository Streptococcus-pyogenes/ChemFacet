"""Opt-in kernel variants for the Fold 172M snapshot. No parameter rebinding."""
from types import MethodType
import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl
import molecular_masked_model as M
import fold_model as fm
import fast_attention as fa
import fast_attention_exact as fe
import fast_grada as fg


@triton.jit
def _swi(X, DY, Y, BWD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gi = i + (i // 2048) * 2048
    g = tl.load(X + gi)
    u = tl.load(X + gi + 2048)
    gf = g.to(tl.float32)
    sig = tl.sigmoid(gf)
    act = (gf * sig).to(g.dtype)
    if BWD:
        dy = tl.load(DY + i)
        dact = (dy * u).to(g.dtype).to(tl.float32)
        tl.store(Y + gi, dact * sig * (1. + gf * (1. - sig)))
        tl.store(Y + gi + 2048, dy * act)
    else:
        tl.store(Y + i, act * u)


class _Swi(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        assert x.is_contiguous() and x.shape[1] == 4096
        out = x.new_empty((x.shape[0], 2048))
        ctx.save_for_backward(x)
        _swi[(x.shape[0]*2,)](x, None, out, False, 1024)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        grad = torch.empty_like(x)
        _swi[(x.shape[0]*2,)](x, dy.contiguous(), grad, True, 1024)
        return grad


@triton.jit
def _save(X, IX, O, EPS: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 1024)
    z = tl.load(X + tl.load(IX + row) * 768 + j, j < 768, 0.).to(tl.float32)
    inv = 1. / tl.sqrt(tl.sum(z * z, 0) / 768. + EPS)
    tl.store(O + row * 768 + j, z * inv, j < 768)


@triton.jit
def _frozen_res(X, DELTA, GAIN, Y, OUT, EPS: tl.constexpr):
    i = tl.program_id(0) * 768 + tl.arange(0,1024)
    j = tl.arange(0,1024)
    x = tl.load(X + i, j < 768, 0.)
    d = tl.load(DELTA + i, j < 768, 0.)
    h = (x + d).to(x.dtype)
    tl.store(Y + i, h, j < 768)
    xf = h.to(tl.float32)
    inv = 1. / tl.sqrt(tl.sum(xf * xf, 0) / 768. + EPS)
    w = tl.load(GAIN + j, j < 768, 0.).to(tl.float32)
    tl.store(OUT + i, xf * inv * w, j < 768)


def _add_norm(x, delta, norm):
    assert x.is_contiguous() and delta.is_contiguous() and x.dtype == delta.dtype
    out = torch.empty_like(x)
    y = torch.empty_like(x)
    _frozen_res[(len(x),)](x, delta, norm.weight, y, out, norm.eps, num_warps=4)
    return y, out


def _linear(m, x, *proj):
    weights = tuple(p.weight for p in proj)
    if weights[0].requires_grad:
        # CatBackward splits weight gradients back to the original parameters.
        w = torch.cat(weights, 0)
    else:
        key = tuple((p.data_ptr(), p._version, p.dtype, p.device) for p in weights)
        if getattr(m, '_packed_key', None) != key:
            m._packed_weight = torch.cat(weights, 0)
            m._packed_key = key
        w = m._packed_weight
    return F.linear(x, w)


def _attn(self, x, cos, sin, cu, maximum):
    opts = self._opts
    n = x.shape[0]
    if 'qkv' in opts or ('fqkv' in opts and not self.q_proj.weight.requires_grad):
        q, k, v = _linear(self, x, self.q_proj, self.k_proj, self.v_proj).split((768,256,256),dim=1)
    else:
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
    q, k, v = q.view(n,12,64), k.view(n,4,64), v.view(n,4,64)
    if 'saved' in opts:
        import saved_norm
        q, k = saved_norm.qk(q,k,cos,sin,self.q_norm,self.k_norm)
    elif 'exact' in opts:
        q, k = fe.qk(q,k,cos,sin,self.q_norm,self.k_norm)
    elif 'safe' in opts:
        q, k = fe.qk_fast(q,k,cos,sin,self.q_norm,self.k_norm)
    elif 'qk' in opts:
        q, k = fa.qk(q,k,cos,sin,self.q_norm,self.k_norm)
    else:
        q, k = self.q_norm(q), self.k_norm(k)
        q = (q.float()*cos + M.rotate_half(q.float())*sin).to(v.dtype)
        k = (k.float()*cos + M.rotate_half(k.float())*sin).to(v.dtype)
    a = M.flash_attn_varlen_func(q,k,v,cu,cu,maximum,maximum,dropout_p=0.,causal=False)
    logits = self.output_gate(x)
    if 'gate' in opts:
        a = fa.gate(a,logits)
    else:
        a = a * logits.sigmoid().unsqueeze(-1)
    return self.o_proj(a.reshape(n,768))


def _ffn(self, x):
    return self.down_proj(_Swi.apply(_linear(self, x, self.gate_proj, self.up_proj)))


def unique_chains(raw):
    """Compact frozen-encoder input only. lm_ix scatters back to every structural residue."""
    seen, keep, indices, sizes = {}, [], [], []
    start = 0
    for a,b in zip(raw['cu_s'][:-1],raw['cu_s'][1:]):
        key = raw['tok'][a:b].tobytes(), raw['seqpos'][a:b].tobytes()
        if key not in seen:
            seen[key] = start
            keep.append(np.arange(a,b, dtype=np.int64))
            sizes.append(int(b-a))
            start += int(b-a)
        indices.append(np.arange(seen[key]+1,seen[key]+int(b-a)-1,dtype=np.int64))
    if len(keep) == len(indices): return raw
    ix, lm_ix = np.concatenate(keep), np.concatenate(indices)
    new = dict(raw,tok=raw['tok'][ix],seqpos=raw['seqpos'][ix],cu_s=np.cumsum([0]+sizes,dtype=np.int32),lm_ix=lm_ix)
    assert np.array_equal(new['tok'][lm_ix],raw['seq_cpu'])
    assert np.array_equal(new['seqpos'][lm_ix],raw['seqpos'][raw['lm_ix']])
    return new


@torch.no_grad()
def _layers(self,b):
    e = self.encoder
    args = (*fm.rope(b['seqpos'],e.inv_freq), b['cu_s'], b['max_s'])
    x = e.embed(b['tok'])
    ix = b['lm_ix']
    preallocate = bool(self._opts & {'store','direct'})
    out = x.new_empty((13,len(ix),768)) if preallocate else []
    def save(i,z):
        if 'direct' in self._opts:
            M.rms_norm_fn(z.index_select(0,ix),self.ones,None,eps=1e-6,out=out[i])
        elif 'store' in self._opts:
            assert z.is_contiguous()
            _save[(len(ix),)](z,ix,out[i],1.e-6,num_warps=4)
        else:
            out.append(M.rms_norm_fn(z.index_select(0,ix),self.ones,None,eps=1e-6))
    save(0,x)
    if 'res' in self._opts:
        a=e.blocks[0].attn_norm(x)
        for i,blk in enumerate(e.blocks):
            x,a=_add_norm(x,blk.attn(a,*args),blk.ffn_norm)
            next_norm=e.blocks[i+1].attn_norm if i<11 else e.norm
            x,a=_add_norm(x,blk.ffn(a),next_norm)
            save(i+1,x if i<11 else a)
    else:
        for i,blk in enumerate(e.blocks):
            x=blk(x,*args)
            save(i+1,e.norm(x) if i==11 else x)
    return out if preallocate else torch.stack(out,0)

def _forward(self,b,xt,t,condition=None,*,gate_probe=None):
    st=self.structure
    ix,cu=b['ix'],b['cu_h']
    n=b['labels'].numel()
    if xt.shape!=(len(ix),3,3) or t.shape!=(len(cu)-1,):
        raise ValueError('Invalid packed Fold input')
    ss=self.condition(b) if condition is None else condition
    s=ss.new_zeros((n,768)).index_copy_(0,ix,ss)
    feat=torch.cat((xt.reshape(-1,9),xt.new_ones((len(xt),3))),1)
    hp=st.input_proj(feat)
    h=hp.new_empty((n,768)).index_copy_(0,ix,hp)
    h.index_copy_(0,b['reg'],st.register_tokens.to(h.dtype).repeat(t.numel(),1))
    mods=self.modulation(t)
    labels=b['labels'].int()
    args=(*fm.rope(b['ax0'],st.inv_freq,b['ax1']),cu,b['max_h'])
    for j in range(24):
        blk=st.blocks[j//2]
        norm=blk.ffn_norm if j%2 else blk.attn_norm
        probe=gate_probe(j) if gate_probe is not None else None
        if j and 'write' in self._opts:
            h,s,a,w=fg.write_read(delta,w,self.gr[j],h,s,norm,mods[j],cu,labels,probe)
        else:
            a,w=fg.read(self.gr[j],h,s,norm,mods[j],cu,labels,probe)
        delta=blk.ffn(a) if j%2 else blk.attn(a,*args)
        if j==23 or 'write' not in self._opts:
            h,s=fm.gr_write(h,s,delta,w,fused=True)
    a,_=fg.read(self.gr[24],h.index_select(0,ix),s.index_select(0,ix),st.norm,
                mods[24],b['cu'],labels.index_select(0,ix),gate_probe(24) if gate_probe is not None else None)
    return self.velocity_head(a).float().view(-1,3,3)


def configure(m,opts):
    """Reversible selection on one model instance, including before DDP wrapping."""
    opts=set(opts)
    known={'base','safe','exact','qk','qkv','fqkv','gate','ffn','ffrozen','store','res','read','write','loss','unique','pin','direct'}
    known.add('saved')
    if opts-known: raise ValueError(opts-known)
    assert m.fused
    m._opts=opts
    def bind(x, name, func):
        if func is None: x.__dict__.pop(name,None)
        else: setattr(x,name,MethodType(func,x))
    bind(m,'forward',_forward if opts & {'read','write'} else None)
    bind(m,'layers',_layers if opts & {'res','store','direct'} else None)
    for sub in m.modules():
        if isinstance(sub,M.BidirectionalAttention):
            sub._opts=opts
            bind(sub,'forward',_attn if opts & {'saved','safe','exact','qk','gate','qkv','fqkv'} else None)
        elif isinstance(sub,M.SwiGLU):
            active='ffn' in opts or ('ffrozen' in opts and not sub.gate_proj.weight.requires_grad)
            bind(sub,'forward',_ffn if active else None)
    return m
