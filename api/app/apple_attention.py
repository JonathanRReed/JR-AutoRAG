"""Bound the attention matrix when even one passage is too large for an Apple GPU."""

import torch


class SlicedAttention(torch.overrides.TorchFunctionMode):
    """Split only the query rows. Each row still sees every key and value.

    The override is local to this thread and this encode call. Causal attention
    needs the original row positions, so leave it to the model.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        options = kwargs or {}
        if (func is not torch.nn.functional.scaled_dot_product_attention or len(args) != 3
                or options.get("is_causal") or options.get("dropout_p")):
            return func(*args, **options)

        query, key, value = args
        options = options.copy()
        mask = options.pop("attn_mask", None)
        parts = []
        for start in range(0, query.size(-2), 256):
            rows = slice(start, start + 256)
            selected = mask if mask is None or mask.size(-2) == 1 else mask[..., rows, :]
            parts.append(func(query[..., rows, :], key, value, attn_mask=selected, **options))
        return torch.cat(parts, dim=-2)
