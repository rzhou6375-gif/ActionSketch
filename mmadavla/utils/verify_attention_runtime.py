import torch
import torch.nn.functional as F
from .dllm_cache import dLLMCache, register_cache_MMaDA, unregister_cache_MMaDA, _attention


def _numeric_comparison(actual, reference):
    actual, reference = actual.float(), reference.float()
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        raise AssertionError("SDPA backend oracle produced a nonfinite value")
    difference = actual - reference
    ref_norm = reference.norm().item()
    difference_norm = difference.norm().item()
    max_abs = difference.abs().max().item()
    ref_max = reference.abs().max().item()
    relative_l2 = difference_norm / max(ref_norm, 1e-12)
    if relative_l2 > 0.025 or max_abs > 0.0625 * ref_max + 1e-6:
        raise AssertionError(f"Efficient SDPA vs math mismatch: relative_l2={relative_l2}, max_abs={max_abs}")
    return dict(relative_l2=relative_l2, max_abs=max_abs, reference_peak=ref_max,
                relative_l2_limit=0.025, peak_fraction_limit=0.0625)


def verify_sdpa_backend(block, q, k, v, attention_bias):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if q.device.type != "cuda":
        raise ValueError("Backend oracle requires an explicitly allocated CUDA device")
    before_rng = torch.cuda.get_rng_state(q.device).clone()
    batch, length, channels = q.shape
    if block.q_norm is not None:
        q = block.q_norm(q).to(dtype=k.dtype)
        k = block.k_norm(k).to(dtype=k.dtype)
    q = q.view(batch,length,block.config.n_heads,channels//block.config.n_heads).transpose(1,2)
    k = k.view(batch,length,block.config.n_heads,channels//block.config.n_heads).transpose(1,2)
    v = v.view(batch,length,block.config.n_heads,channels//block.config.n_heads).transpose(1,2)
    q,k = block.rotary_emb(q,k)
    outputs,gradients = {},{}
    with torch.inference_mode(False), torch.enable_grad():
        mask = None if attention_bias is None else attention_bias.detach().clone()
        upstream = (torch.arange(q.numel(),device=q.device,dtype=torch.float32).remainder(101)
                    .div(50).sub(1).reshape(q.shape).to(q.dtype))
        for name,backend in (("math",SDPBackend.MATH),("efficient",SDPBackend.EFFICIENT_ATTENTION)):
            inputs = [value.detach().clone().requires_grad_(True) for value in (q,k,v)]
            with sdpa_kernel(backend):
                output = F.scaled_dot_product_attention(*inputs,attn_mask=mask,dropout_p=0,is_causal=False)
                grad = torch.autograd.grad(output,inputs,grad_outputs=upstream)
            outputs[name] = output.detach()
            gradients[name] = [value.detach() for value in grad]
    if not torch.equal(before_rng,torch.cuda.get_rng_state(q.device)):
        raise AssertionError("No-dropout SDPA oracle unexpectedly advanced the CUDA RNG")
    return dict(output=_numeric_comparison(outputs["efficient"],outputs["math"]),
        gradients={name:_numeric_comparison(a,b) for name,a,b in
            zip(("q","k","v"),gradients["efficient"],gradients["math"])},
        strict_deterministic=torch.are_deterministic_algorithms_enabled(),
        model_gradients_or_optimizer_updated=False,rng_unchanged=True,
        scope="Full sequence one real block, BF16 QKV, isolated forward/backward vs math")


@torch.inference_mode()
def verify_attention_runtime(model, input_ids, attention_bias, prefix_length=387):
    if model.training or hasattr(model, "_feature_cache_owner"):
        raise ValueError("Probe requires an eval model without active feature cache")
    if input_ids.ndim != 2 or input_ids.shape[1] <= prefix_length:
        raise ValueError("Probe must have a valid fixed prefix and generation suffix")
    blocks = model.model.transformer.blocks
    captured = {}
    def capture(module, args):
        captured["x"] = args[0].detach()
    handle = blocks[0].register_forward_pre_hook(capture)
    try:
        ordinary = model(input_ids, attention_bias=attention_bias).logits
    finally:
        handle.remove()
    owner = dLLMCache.new_instance(prompt_interval_steps=6,gen_interval_steps=6,transfer_ratio=0)
    register_cache_MMaDA(model,"model.transformer.blocks",owner)
    try:
        owner.reset_cache(prefix_length)
        refreshed = model(input_ids,attention_bias=attention_bias).logits
        if not torch.equal(ordinary,refreshed):
            error=(ordinary.float()-refreshed.float()).abs().max().item()
            raise AssertionError(f"Fresh cache forward is not identical to ordinary forward: {error}")
    finally:
        unregister_cache_MMaDA(model)
    block=blocks[0]; x=block.attn_norm(captured["x"])
    q,k,v=block.q_proj(x),block.k_proj(x),block.v_proj(x)
    positions=torch.tensor([2,5,prefix_length,min(prefix_length+259,input_ids.shape[1]-1)],
        device=q.device,dtype=torch.long).unsqueeze(0).expand(q.shape[0],-1)
    selected=q.gather(1,positions[:,:,None].expand(-1,-1,q.shape[-1]))
    full,_=block.attention(q,k,v,attention_bias)
    reference=full.gather(1,positions[:,:,None].expand(-1,-1,full.shape[-1]))
    partial,_=_attention(block,selected,k,v,attention_bias,q_index=positions)
    if not torch.isfinite(partial).all():
        raise AssertionError("Partial cached attention contains nonfinite outputs")
    error=(partial.float()-reference.float()).abs()
    torch.testing.assert_close(partial.float(),reference.float(),atol=0.01,rtol=0.02)
    backend = verify_sdpa_backend(block,q,k,v,attention_bias)
    return {"fresh_cache_bitwise_equal":True,"registered_layers":len(blocks),
        "query_positions":positions[0].tolist(),"partial_max_abs":error.max().item(),
        "partial_mean_abs":error.mean().item(),"partial_reference_max_abs":reference.float().abs().max().item(),
        "dtype":str(q.dtype),"mask_dtype":None if attention_bias is None else str(attention_bias.dtype),
        "sdpa_backend_oracle":backend,"cache6_vs_uncached_sampling_equivalence_claimed":False}
