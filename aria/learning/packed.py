"""Optional packed first-layer scan for ARIA 3.0. No persistent graph state."""
import math
import numpy as np
import torch
from torch.autograd.function import once_differentiable


def _views(flat, cfg):
    n, m, d, *_ = cfg
    pos = 0
    for shape in ((n,d),(m,d),(d,),(1,),(d,d),(d,2*d),(d,),
                  (3*d,d),(3*d,d),(3*d,),(3*d,)):
        end = pos + math.prod(shape)
        yield flat[pos:end].reshape(shape)
        pos = end


def _history(t, limit, heads):
    if t <= limit:
        return slice(0,t)
    prefix = min(8,limit//8) if heads > 1 else 0
    if not prefix:
        return slice(t-limit,t)
    return np.concatenate((np.arange(prefix),np.arange(t-limit+prefix,t)))


def _sigmoid(x):
    return 1/(1+np.exp(-x))


def _mv(a,b):
    # Avoid starting a BLAS thread pool for a single small vector.
    return np.einsum('ij,j->i',a,b)


class Packed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat, cfg):
        n,m,d,h,limit,contrast = cfg
        x,past,prev,gain,q,g,b,wi,wh,bi,bh = _views(flat.numpy(),cfg)
        states = np.empty((m+n,d),dtype=x.dtype)
        states[:m] = past
        words = x.copy()
        query = (x @ q.T).reshape(n,h,-1)
        scale = (d//h)**-.5
        cache = []
        with np.errstate(over='ignore'):
            for i in range(n):
                t = m+i
                attn = None
                if t:
                    sel = _history(t,limit,h)
                    mem = states[sel].reshape(-1,h,d//h)
                    scores = np.einsum('thd,hd->th',mem,query[i])*scale
                    p = np.exp(scores-scores.max(0))
                    p /= p.sum(0)
                    read = np.einsum('th,thd->hd',p,mem).reshape(d)
                    pair = np.concatenate((x[i],read))
                    gate = _sigmoid(_mv(g,pair)+b)
                    base = states[t-1] if h>1 else 0.
                    mix = gate*read+(1-gate)*base
                    words[i] += gain*mix
                    cue = None
                    if contrast and h>1 and len(mem)>8:
                        v = (mem[:4].mean(0)-mem.mean(0)).reshape(d)
                        v -= v.mean()
                        inv = 1/math.sqrt(float((v*v).mean())+1.e-5)
                        cue = v*inv
                        words[i] += gain*cue
                        mix = mix+cue
                    attn = (sel,p,read,pair,gate,mix,cue,inv if cue is not None else None)
                a = _mv(wi,words[i])+bi
                z = _mv(wh,prev)+bh
                reset,update = _sigmoid(a[:2*d]+z[:2*d]).reshape(2,d)
                cand = np.tanh(a[2*d:]+reset*z[2*d:])
                states[t] = cand+update*(prev-cand)
                cache.append((attn,reset,update,cand,z[2*d:]))
                prev = states[t]
        ctx.save_for_backward(flat)
        ctx.data_parts = (cfg,cache,states,query,words)
        return torch.from_numpy(np.stack((words,states[m:])))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        cfg,cache,states,query,words = ctx.data_parts
        n,m,d,h,limit,contrast = cfg
        buf = ctx.saved_tensors[0].numpy()
        x,_,initial,gain,q,g,_,wi,wh,_,_ = _views(buf,cfg)
        result = np.zeros_like(buf)
        dx,dp,dh0,dgain,dq,dg,db,dwi,dwh,dbi,dbh = _views(result,cfg)
        dy,dh = grad.contiguous().numpy()
        ds = np.zeros_like(states)
        ds[m:] = dh
        di = np.empty((n,3*d),dtype=x.dtype)
        dr = np.empty_like(di)
        scale = (d//h)**-.5
        for i in reversed(range(n)):
            t = m+i
            attn,r,u,c,z = cache[i]
            prev = states[t-1] if i else initial
            dc = ds[t]*(1-u)*(1-c*c)
            di[i,:d] = dc*z*r*(1-r)
            di[i,d:2*d] = ds[t]*(prev-c)*u*(1-u)
            di[i,2*d:] = dc
            dr[i,:2*d] = di[i,:2*d]
            dr[i,2*d:] = dc*r
            prev_grad = ds[t]*u+_mv(wh.T,dr[i])
            if i:
                ds[t-1] += prev_grad
            else:
                dh0[:] = prev_grad
            dw = dy[i]+_mv(wi.T,di[i])
            dx[i] = dw
            if attn is None:
                continue
            sel,p,read,pair,gate,mix,cue,inv = attn
            mem = states[sel].reshape(-1,h,d//h)
            dgain[0] += dw @ mix
            dm = dw*gain
            base = states[t-1] if h>1 else 0.
            if h>1:
                ds[t-1] += dm*(1-gate)
            da = dm*(read-base)*gate*(1-gate)
            dg += np.outer(da,pair)
            db += da
            pair_grad = _mv(g.T,da)
            dx[i] += pair_grad[:d]
            dread = (dm*gate+pair_grad[d:]).reshape(h,-1)
            prob_grad = np.einsum('thd,hd->th',mem,dread)
            logits_grad = p*(prob_grad-(prob_grad*p).sum(0))*scale
            query_grad = np.einsum('th,thd->hd',logits_grad,mem).reshape(d)
            dq += np.outer(query_grad,x[i])
            dx[i] += _mv(q.T,query_grad)
            delta = (p[:,:,None]*dread+logits_grad[:,:,None]*query[i]).reshape(-1,d)
            if cue is not None:
                dv = inv*(dm-dm.mean()-cue*(dm*cue).mean())
                delta -= dv/len(delta)
                delta[:4] += dv/4
            ds[sel] += delta
        dp[:] = ds[:m]
        dwi[:] = di.T @ words
        dwh[:] = dr.T @ np.vstack((initial,states[m:m+n-1]))
        dbi[:] = di.sum(0)
        dbh[:] = dr.sum(0)
        return torch.from_numpy(result),None


def packed_scan(model, inputs, past, initial):
    cell = model.blocks[0].sequence
    cfg = (len(inputs),len(past),model.width,model.history_heads,
           model.history_limit,model.prefix_contrast)
    parts = (inputs,past,initial,model.history_gain,model.history_query.weight,
             model.history_gate.weight,model.history_gate.bias,
             cell.weight_ih,cell.weight_hh,cell.bias_ih,cell.bias_hh)
    flat = torch.cat([p.reshape(-1) for p in parts])
    return Packed.apply(flat.cpu(),cfg).to(inputs.device).unbind(0)
