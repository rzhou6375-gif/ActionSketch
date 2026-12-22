import torch


def query_positions(q_index, *, batch_size, query_len, key_len, device):
    if q_index is None:
        if query_len != key_len:
            raise ValueError("Partial queries require explicit original q_index positions")
        return torch.arange(query_len, device=device).expand(batch_size, -1)
    if (q_index.dtype not in (torch.int32, torch.int64) or q_index.ndim != 2
            or tuple(q_index.shape) != (batch_size, query_len)):
        raise ValueError("q_index must be integer [batch, query_length]")
    if q_index.device != device:
        raise ValueError("q_index and queries must share a device")
    if q_index.numel() and (torch.any(q_index < 0) or torch.any(q_index >= key_len)):
        raise ValueError("q_index outside the original key sequence")
    return q_index.long()


def select_attention_rows(bias, *, batch_size, query_len, key_len, device, q_index=None):
    if bias is None:
        return None
    if bias.ndim != 4 or bias.shape[0] not in (1, batch_size):
        raise ValueError("attention_bias must broadcast as [batch, heads, full_Q, full_K]")
    if bias.device != device or bias.shape[-1] < key_len or bias.shape[-2] < key_len:
        raise ValueError("attention_bias must cover the original full sequence on query device")
    if bias.dtype != torch.bool and not bias.is_floating_point():
        raise ValueError("Use boolean allowed-mask or floating additive bias, never segment IDs")
    if q_index is None and query_len == key_len:
        return bias[..., :query_len, :key_len]
    positions = query_positions(q_index, batch_size=batch_size, query_len=query_len,
                                key_len=key_len, device=device)
    bias = bias.expand(batch_size, -1, -1, -1)[..., :key_len]
    rows = positions[:, None, :, None].expand(batch_size, bias.shape[1], query_len, key_len)
    return bias.gather(2, rows)
