"""CPU-only virtual row views; forward equations stay in the pinned original oracle.

The converter's concat dimension is the output row dimension. This module never
imports the native implementation and never changes, fuses or reorders arithmetic.
"""
def weight_class(base):
    class FusedViews(base):
        def __init__(self, path, config):
            super().__init__(path)
            self.aliases = {}
            qkv = 2 * config['kh'] * config['kd'] + config['vh'] * config['vd']
            gate = config['vh'] * config['vd']
            for i in range(config['layers']):
                if (i + 1) % config['interval'] == 0:
                    continue
                prefix = f'blk.{i}.'
                for fused, parts in [
                    ('attn_qkv_gate.weight', [('attn_qkv.weight', qkv), ('attn_gate.weight', gate)]),
                    ('ssm_beta_alpha.weight', [('ssm_beta.weight', config['vh']), ('ssm_alpha.weight', config['vh'])]),
                ]:
                    full = prefix + fused
                    expected = (sum(n for _, n in parts), config['hidden'])
                    if super().shape(full) != expected:
                        raise ValueError(('fused shape mismatch', full, super().shape(full), expected))
                    offset = 0
                    for name, rows in parts:
                        name = prefix + name
                        if name in self.tensors:
                            raise ValueError(('ambiguous fused/separate tensor', name))
                        self.aliases[name] = (full, offset, rows, config['hidden'])
                        offset += rows

        def shape(self, name):
            if name in self.aliases:
                _, _, rows, cols = self.aliases[name]
                return rows, cols
            return super().shape(name)

        def get(self, name, expert=None, start=None, stop=None):
            if name not in self.aliases:
                return super().get(name, expert, start, stop)
            if expert is not None:
                raise ValueError('expert index invalid for dense fused row view')
            full, offset, rows, _ = self.aliases[name]
            if start is None:
                if stop is not None:
                    raise ValueError('stop without start')
                start, stop = 0, rows
            if not isinstance(start, int) or not isinstance(stop, int) or not 0 <= start < stop <= rows:
                raise ValueError('row slice outside virtual tensor')
            return super().get(full, None, offset + start, offset + stop)
    return FusedViews
