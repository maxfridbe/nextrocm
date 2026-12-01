#!/usr/bin/env python3
"""CPU GGUF text oracle: reviewed HF equations, bounded dequantization, no remote code.

See docs/qwen35-dense.md for layout, provenance and limitations.
"""
import argparse
import hashlib
import inspect
import importlib.metadata
import json
import os
from pathlib import Path
import time
import resource

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HIP_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1] / 'reference/qwen35-dense'
HF_SOURCE_SHA = '2f2f22af459cbdf823bfd2deba38ad30992413742705fad325eeff2f80aac5d2'


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rms(x, weight, eps):
    # GGUF conversion has already added 1 to zero-centered HF norm weights.
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


def rope(x, pos, dim, base):
    # Text-only: all three MRoPE position axes coincide.
    freq = pos[:, None].float() / base ** (torch.arange(0, dim, 2).float() / dim)
    angle = torch.cat((freq, freq), -1)[:, None, :]
    a, b = x[..., :dim].chunk(2, -1)
    rotated = x[..., :dim] * angle.cos() + torch.cat((-b, a), -1) * angle.sin()
    return torch.cat((rotated, x[..., dim:]), -1)


def delta(q, k, v, g, beta, state=None, layout='gguf'):
    """[T,H,D]; state [H,K,V]. GGUF V-head order is [repeat,keyhead]."""
    hv, hk = v.shape[1], k.shape[1]
    if hv % hk:
        raise ValueError('value heads must divide into key-head groups')
    index = torch.arange(hv) % hk if layout == 'gguf' else torch.arange(hv) // (hv // hk)
    q, k = q[:, index], k[:, index]
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / q.shape[-1] ** .5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    if state is None:
        state = torch.zeros(hv, k.shape[-1], v.shape[-1])
    outputs = []
    for t in range(len(q)):
        state = state * g[t].exp()[:, None, None]
        correction = (v[t] - (state * k[t, :, :, None]).sum(-2)) * beta[t, :, None]
        state = state + k[t, :, :, None] * correction[:, None, :]
        outputs.append((state * q[t, :, :, None]).sum(-2))
    return torch.stack(outputs), state


class Weights:
    """Mmap compressed bytes; dequantize at most row_chunk rows of one matrix."""
    def __init__(self, path, row_chunk=256, max_dequant_mib=32):
        from gguf_connector.reader import GGUFReader
        from gguf_connector.quant import dequantize
        self.reader = GGUFReader(str(path))
        self.tensors = {t.name: t for t in self.reader.tensors}
        self.row_chunk = row_chunk
        self.max_bytes = max_dequant_mib * 1024**2
        self.dequantize = dequantize
        self.peak_dequant_bytes = 0

    def shape(self, name):
        return tuple(int(n) for n in self.tensors[name].shape[::-1])

    def get(self, name, expert=None, start=None, stop=None):
        t = self.tensors[name]
        shape = self.shape(name)
        data = t.data
        if expert is not None:
            if len(shape) != 3 or not 0 <= expert < shape[0]:
                raise ValueError((name, shape, expert))
            data, shape = data[expert], shape[1:]
        if start is not None:
            data, shape = data[start:stop], (stop-start, shape[-1])
        size = int(np.prod(shape)) * 4
        if size > self.max_bytes:
            raise ValueError(f'dequantization budget exceeded: {name} {shape} {size}')
        self.peak_dequant_bytes = max(size, self.peak_dequant_bytes)
        # Copy detaches returned tensors from read-only mmap and dequantizer temporaries.
        return torch.from_numpy(np.array(self.dequantize(data, t.tensor_type), dtype=np.float32, copy=True).reshape(shape))

    def linear(self, x, name, expert=None):
        shape = self.shape(name)[-2:]
        if shape[-1] != x.shape[-1]:
            raise ValueError((name, shape, tuple(x.shape)))
        rows = min(self.row_chunk, self.max_bytes // (shape[-1] * 4))
        if rows < 1:
            raise ValueError('one matrix row exceeds budget')
        out = torch.empty(*x.shape[:-1], shape[0])
        for start in range(0, shape[0], rows):
            stop = min(start + rows, shape[0])
            w = self.get(name, expert, start, stop)
            out[..., start:stop] = F.linear(x, w)
            del w
        return out

    def embed(self, ids):
        return torch.cat([self.get('token_embd.weight', start=i, stop=i+1) for i in ids])


def config(metadata):
    def v(key): return metadata['qwen35.' + key]
    if metadata['general.architecture'] != 'qwen35':
        raise ValueError('requires qwen35')
    return dict(layers=v('block_count'), hidden=v('embedding_length'), heads=v('attention.head_count'),
                kvheads=v('attention.head_count_kv'), dim=v('attention.key_length'),
                eps=v('attention.layer_norm_rms_epsilon'), rope_dim=v('rope.dimension_count'),
                rope_base=v('rope.freq_base'), interval=v('full_attention_interval'),
                kh=v('ssm.group_count'), vh=v('ssm.time_step_rank'), kd=v('ssm.state_size'),
                vd=v('ssm.inner_size')//v('ssm.time_step_rank'), conv=v('ssm.conv_kernel'),
                intermediate=v('feed_forward_length'))


def forward(w, c, ids, tap=lambda *args: None, kv='fp32', layout='gguf', layer_limit=None):
    x = w.embed(ids)
    tap('inp_embd', x)
    pos = torch.arange(len(ids))
    for i in range(c['layers'] if layer_limit is None else layer_limit):
        prefix = f'blk.{i}.'
        def name(s): return prefix + s + '.weight'
        def lin(y, s, expert=None): return w.linear(y, name(s), expert)
        def norm(y, s): return rms(y, w.get(name(s)), c['eps'])
        h = norm(x, 'attn_norm')
        tap(f'attn_norm-{i}', h)
        if (i+1) % c['interval'] == 0:
            q, gate = lin(h, 'attn_q').reshape(len(ids), c['heads'], 2*c['dim']).chunk(2, -1)
            k = lin(h, 'attn_k').reshape(len(ids), c['kvheads'], c['dim'])
            v = lin(h, 'attn_v').reshape_as(k)
            q = rope(norm(q, 'attn_q_norm'), pos, c['rope_dim'], c['rope_base'])
            k = rope(norm(k, 'attn_k_norm'), pos, c['rope_dim'], c['rope_base'])
            for label, y in [('Qcur',q),('Kcur',k),('Vcur',v)]: tap(f'{label}-{i}', y)
            if kv == 'fp16kv': k, v = k.half().float(), v.half().float()
            tap(f'Kcache-{i}', k); tap(f'Vcache-{i}', v)
            k = k.repeat_interleave(c['heads']//c['kvheads'], 1).transpose(0, 1)
            v = v.repeat_interleave(c['heads']//c['kvheads'], 1).transpose(0, 1)
            score = (q.transpose(0, 1) @ k.transpose(1, 2)) / c['dim']**.5
            score.masked_fill_(torch.ones(len(ids),len(ids),dtype=torch.bool).triu(1), float('-inf'))
            out = (score.softmax(-1) @ v).transpose(0, 1) * gate.sigmoid()
            out = lin(out.reshape(len(ids), -1), 'attn_output')
        else:
            qkv = lin(h, 'attn_qkv')
            z = lin(h, 'attn_gate').reshape(len(ids), c['vh'], c['vd'])
            beta = lin(h, 'ssm_beta').sigmoid()
            a = lin(h, 'ssm_alpha')
            g = w.get(prefix+'ssm_a') * F.softplus(a + w.get(prefix+'ssm_dt.bias'))
            convw = w.get(name('ssm_conv1d'))
            co = F.silu(F.conv1d(qkv.T[None], convw[:,None], groups=qkv.shape[-1], padding=c['conv']-1)[0,:,:len(ids)].T)
            tap(f'conv_out-{i}', co); tap(f'delta_g-{i}', g); tap(f'delta_beta-{i}', beta)
            q, k, v = co.split([c['kh']*c['kd'], c['kh']*c['kd'], c['vh']*c['vd']], -1)
            q, k, v = q.reshape(len(ids),c['kh'],c['kd']), k.reshape(len(ids),c['kh'],c['kd']), v.reshape(len(ids),c['vh'],c['vd'])
            out, state = delta(q,k,v,g,beta,layout=layout)
            tap(f'delta_out-{i}', out)
            # Native ABI stores state with value dimension before key dimension.
            tap(f'delta_state-{i}', state.transpose(-1,-2).contiguous())
            out = rms(out, w.get(name('ssm_norm')), c['eps']) * F.silu(z)
            out = lin(out.reshape(len(ids),-1), 'ssm_out')
        x = x + out
        tap(f'ffn_inp-{i}', x)
        h = norm(x, 'post_attention_norm')
        tap(f'ffn_norm-{i}', h)
        gate = lin(h, 'ffn_gate')
        up = lin(h, 'ffn_up')
        mid = F.silu(gate) * up
        out = lin(mid, 'ffn_down')
        tap(f'ffn_gate-{i}', gate); tap(f'ffn_up-{i}', up)
        tap(f'ffn_mid-{i}', mid); tap(f'ffn_out-{i}', out)
        x = x + out
        tap(f'l_out-{i}', x)
    if layer_limit is not None and layer_limit < c['layers']:
        return x
    x = rms(x, w.get('output_norm.weight'), c['eps'])
    tap('result_norm', x)
    head = 'output.weight' if 'output.weight' in w.tensors else 'token_embd.weight'
    logits = w.linear(x[-1:], head)
    tap('result_output', logits)
    return logits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gguf', type=Path, required=True)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--ids', required=True, help='comma-separated token IDs or JSON file containing input_ids')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--row-chunk', type=int, default=256)
    p.add_argument('--max-tokens', type=int, default=128)
    p.add_argument('--layers', type=int, help='diagnostic prefix only, no final logits')
    p.add_argument('--mode', choices=['fp32','fp16kv','both'], default='both')
    p.add_argument('--delta-layout', choices=['gguf','hf'], default='gguf')
    a = p.parse_args()
    if min(a.threads,a.row_chunk,a.max_tokens) < 1: p.error('limits must be positive')
    torch.set_num_threads(a.threads)
    torch.set_default_device('cpu')
    inventory = json.loads(a.inventory.read_text())
    provenance = json.loads((ROOT/'source-provenance.json').read_text())
    if sha(ROOT/'sources/modeling_qwen3_5.py') != HF_SOURCE_SHA:
        raise ValueError('wrong reviewed HF source')
    for item in provenance['files']:
        if sha(ROOT/item['file']) != item['sha256']: raise ValueError('changed source '+item['file'])
    if a.gguf.stat().st_size != inventory['selected']['size']: raise ValueError('model size mismatch')
    model_sha = sha(a.gguf)
    if model_sha != inventory['selected']['lfs']['sha256']: raise ValueError('model sha256 mismatch')
    ids = (list(map(int,a.ids.split(','))) if all(s.strip().isdigit() for s in a.ids.split(','))
           else json.loads(Path(a.ids).read_text())['input_ids'])
    if not 0 < len(ids) <= a.max_tokens: p.error('empty input or token limit exceeded')
    c = config(inventory['gguf']['metadata'])
    tokenizer_provenance = json.loads((ROOT/'tokenizer-provenance.json').read_text())
    for item in tokenizer_provenance['files']:
        if sha(ROOT/item['file']) != item['sha256']: raise ValueError('changed tokenizer/config '+item['file'])
    hf = json.loads((ROOT/'config.json').read_text())['text_config']
    mapping = dict(layers='num_hidden_layers', hidden='hidden_size', intermediate='intermediate_size',
                   heads='num_attention_heads', kvheads='num_key_value_heads', dim='head_dim',
                   interval='full_attention_interval', kh='linear_num_key_heads', vh='linear_num_value_heads',
                   kd='linear_key_head_dim', vd='linear_value_head_dim', conv='linear_conv_kernel_dim')
    for key, hfkey in mapping.items():
        if c[key] != hf[hfkey]: raise ValueError('GGUF/HF config mismatch: '+key)
    expected_types = ['full_attention' if (i+1)%c['interval']==0 else 'linear_attention' for i in range(c['layers'])]
    if hf['layer_types'] != expected_types: raise ValueError('attention schedule mismatch')
    if a.layers is not None and not 1 <= a.layers <= c['layers']: p.error('invalid layer prefix')
    w = Weights(a.gguf, a.row_chunk)
    for t in inventory['gguf']['tensors']:
        if w.shape(t['name']) != tuple(t['shape']): raise ValueError('tensor shape mismatch: '+t['name'])
    if any(i<0 or i>=w.shape('token_embd.weight')[0] for i in ids): p.error('token ID out of range')
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(status='actual_gguf_cpu_oracle_not_native_validation', model_sha256=model_sha,
                    inventory_sha256=sha(a.inventory), script_sha256=sha(__file__), torch=torch.__version__,
                    dequantizer_sha256=sha(inspect.getfile(w.dequantize)), input_ids=ids, config=c,
                    source_provenance=provenance,tokenizer_provenance=tokenizer_provenance,versions={k:importlib.metadata.version(k) for k in ['torch','numpy','gguf-connector']},
                    delta_layout=a.delta_layout, layers=a.layers or c['layers'], taps=[], runs={})
    for mode in ['fp32','fp16kv'] if a.mode == 'both' else [a.mode]:
        def tap(name, tensor):
            if not torch.isfinite(tensor).all(): raise ValueError('nonfinite tap '+name)
            file = mode+'-'+name+'.f32'
            arr = tensor.detach().contiguous().numpy().astype('<f4')
            arr.tofile(a.out/file)
            manifest['taps'].append(dict(mode=mode,name=name,file=file,shape=list(arr.shape),sha256=sha(a.out/file)))
            if name.startswith('l_out-'): print(mode, name, flush=True)
        start = time.monotonic()
        with torch.inference_mode(): output = forward(w,c,ids,tap,mode,a.delta_layout,a.layers)
        run = dict(seconds=time.monotonic()-start)
        if a.layers is None or a.layers == c['layers']:
            val, idx = output[0].topk(10)
            run['top10'] = [dict(id=i,logit=v) for i,v in zip(idx.tolist(),val.tolist())]
        manifest['runs'][mode] = run
        manifest['peak_dequant_bytes'] = w.peak_dequant_bytes
        manifest['max_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest['runs']), flush=True)


if __name__ == '__main__': main()
