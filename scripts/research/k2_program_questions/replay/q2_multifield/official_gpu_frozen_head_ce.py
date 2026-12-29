"""Original HF Qwen full causal loss with bounded PyTorch checkpointed frozen head.
No new loss, reduced vocabulary, hidden truncation beyond official logits_to_keep,
or alternate mathematical model. Actual real input qualification before first update.
"""
import math

def shifted(labels,torch):
    return torch.nn.functional.pad(labels,(0,1),value=-100)[...,1:].contiguous()

def loss_from_actual_hidden(base,model,batch,labels,keep,torch,chunk_size=64):
    """Identical original multimodal Qwen .model then original LM head and HF CE.
    Head/CE projected only in a bounded token chunk via official Torch checkpoint,
    exact original full token denominator. Do not use fused LCE (BF16 differs).
    """
    from torch.utils.checkpoint import checkpoint
    assert len(labels.shape)==2 and labels.shape==(1,keep)
    assert not any(p.requires_grad for p in base.lm_head.parameters())
    assert base.lm_head.bias is None
    with torch.autocast('cuda',dtype=torch.bfloat16):
        # Same original Qwen3VLForConditionalGeneration.forward self.model call.
        outputs=base.model(**batch,use_cache=False)
        hidden=outputs[0][:,-keep:,:]
    assert hidden.shape[0]==1 and hidden.shape[1]==keep and hidden.requires_grad
    s=shifted(labels,torch).to(hidden.device);n=int((s!=-100).sum().item())
    assert n==keep-1 and n>0
    vocab=base.config.text_config.vocab_size;assert base.lm_head.weight.shape[0]==vocab
    def original(h,t):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=base.lm_head(h)
        assert logits.dtype==torch.bfloat16 and logits.shape[-1]==vocab
        # Stock HF ForCausalLMLoss converts actual BF16 logits to FP32 and
        # uses the exact full causal denominator (active targets only).
        return base.loss_function(logits=logits,labels=t,shift_labels=t,vocab_size=vocab,num_items_in_batch=n)
    pieces=[]
    # No chunk invokes the decoder, visual network or alternate loss again;
    # checkpoint recomputes only the original frozen head and stock CE.
    for start in range(0,keep,chunk_size):
        end=min(start+chunk_size,keep)
        pieces.append(checkpoint(original,hidden[:,start:end,:],s[:,start:end],use_reentrant=False,preserve_rng_state=False))
    loss=torch.stack(pieces).sum();assert loss.dtype==torch.float32 and loss.requires_grad
    return loss,{'actual_hidden_shape':list(hidden.shape),'actual_hidden_dtype':str(hidden.dtype),'actual_vocab':vocab,'complete_active_targets':n,'actual_head_chunk_tokens':chunk_size,'actual_head_weight_dtype':str(base.lm_head.weight.dtype),'actual_head_grad_enabled':base.lm_head.weight.requires_grad}

def actual_full_model_parity(base,model,batch,labels,keep,params,optimizer,torch):
    """One authentic complete training example, fixed RNG, zero optimizer updates.
    Compare prior real stock outer forward+CPU HF CE and bounded GPU implementation.
    Returns the alternate actual loss and its gradients, eligible for the SAME
    planned update if numerical equivalence is supported; no hidden row subset.
    """
    cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state()
    optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out=model(**batch,logits_to_keep=keep,use_cache=False)
    assert out.logits.shape==(1,keep,base.config.text_config.vocab_size) and out.logits.dtype==torch.bfloat16
    stock=base.loss_function(logits=out.logits.to('cpu'),labels=labels,vocab_size=base.config.text_config.vocab_size)
    prior=float(stock.detach());del out
    assert stock.dtype==torch.float32 and torch.isfinite(stock).item();stock.backward();torch.cuda.synchronize()
    reference={n:p.grad.detach().cpu().float().clone() for n,p in params if p.grad is not None}
    assert reference and base.lm_head.weight.grad is None
    ref_peak=torch.cuda.max_memory_allocated()/2**20
    del stock;optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(gpu_rng)
    torch.cuda.reset_peak_memory_stats()
    loss,info=loss_from_actual_hidden(base,model,batch,labels,keep,torch)
    assert torch.isfinite(loss).item()
    value=float(loss.detach());loss.backward();torch.cuda.synchronize()
    assert base.lm_head.weight.grad is None
    actual={n:p.grad.detach().cpu().float() for n,p in params if p.grad is not None};assert set(reference)==set(actual)
    nr=sum(float(x.double().square().sum()) for x in reference.values())
    ng=sum(float(x.double().square().sum()) for x in actual.values())
    err=sum(float((actual[n].double()-x.double()).square().sum()) for n,x in reference.items())
    dot=sum(float((actual[n].double()*x.double()).sum()) for n,x in reference.items())
    absmax=max(float((actual[n]-x).abs().max()) for n,x in reference.items())
    rel=math.sqrt(err/max(nr,1e-30));cos=dot/math.sqrt(max(nr*ng,1e-60))
    result={'scope':'Same actual full native source record and all causal target labels; stock original Qwen outer forward/CPU HF CE vs original inner multimodal forward + checkpointed original frozen head/HF GPU CE. Original weights/optimizer order unchanged. No proposed material or product quality evidence.','stock_loss':prior,'bounded_loss':value,'absolute_loss_delta':abs(prior-value),'all_actual_trainable_gradient_tensors':len(reference),'gradient_relative_l2':rel,'gradient_cosine':cos,'gradient_max_abs':absmax,'original_full_stock_peak_gpu_allocated_MiB':ref_peak,'bounded_peak_gpu_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'actual_frozen_head_grad_none':True,'technical_numerical_parity_supported':abs(prior-value)<=1e-4 and rel<=1e-2 and cos>=0.9999,**info}
    del actual,reference
    return loss,result

