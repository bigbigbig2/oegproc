# Copyright the Hugging Face PEFT authors. Apache-2.0.
# Faithful extracted PEFT 0.18.0 prepare_model_for_kbit_training from
# https://github.com/huggingface/peft/blob/v0.18.0/src/peft/utils/other.py
# Exact installed source SHA b58191fb46e4bc402af55a2302c14ca94341a763a96dd46aedbc401e2ae271fb.
# ONLY signature + cast predicate changed to avoid exact temporary BF16->FP32->BF16
# on actual frozen model submodules that the established original research
# trainer already casts to BF16 immediately afterwards. All other upstream
# freeze, cast and activation-checkpoint logic unchanged.
import hashlib
import inspect
import warnings
from pathlib import Path
import torch

def prepare_model_for_kbit_training_final_bf16(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs=None, *, final_bf16_ids=frozenset()):
    r"""
    Note this method only works for `transformers` models.

    This method wraps the entire protocol for preparing a model before running a training. This includes:
        1- Cast the layernorm in fp32 2- making output embedding layer require grads 3- Add the upcasting of the lm
        head to fp32 4- Freezing the base model layers to ensure they are not updated during training


    Args:
        model (`transformers.PreTrainedModel`):
            The loaded model from `transformers`
        use_gradient_checkpointing (`bool`, *optional*, defaults to `True`):
            If True, use gradient checkpointing to save memory at the expense of slower backward pass.
        gradient_checkpointing_kwargs (`dict`, *optional*, defaults to `None`):
            Keyword arguments to pass to the gradient checkpointing function, please refer to the documentation of
            `torch.utils.checkpoint.checkpoint` for more details about the arguments that you can pass to that method.
            Note this is only available in the latest transformers versions (> 4.34.1).
    """
    loaded_in_kbit = getattr(model, "is_loaded_in_8bit", False) or getattr(model, "is_loaded_in_4bit", False)
    is_gptq_quantized = getattr(model, "quantization_method", None) == "gptq"
    is_aqlm_quantized = getattr(model, "quantization_method", None) == "aqlm"
    is_eetq_quantized = getattr(model, "quantization_method", None) == "eetq"
    is_torchao_quantized = getattr(model, "quantization_method", None) == "torchao"
    is_hqq_quantized = getattr(model, "quantization_method", None) == "hqq" or getattr(model, "hqq_quantized", False)

    if gradient_checkpointing_kwargs is None:
        gradient_checkpointing_kwargs = {}

    for name, param in model.named_parameters():
        # freeze base model's layers
        param.requires_grad = False

    if (
        not is_gptq_quantized
        and not is_aqlm_quantized
        and not is_eetq_quantized
        and not is_hqq_quantized
        and not is_torchao_quantized
    ):
        # cast all non INT8 parameters to fp32
        for param in model.parameters():
            if (
                (param.dtype == torch.float16) or (param.dtype == torch.bfloat16)
            ) and param.__class__.__name__ != "Params4bit" and id(param) not in final_bf16_ids:
                param.data = param.data.to(torch.float32)

    if (
        loaded_in_kbit
        or is_gptq_quantized
        or is_aqlm_quantized
        or is_eetq_quantized
        or is_hqq_quantized
        or is_torchao_quantized
    ) and use_gradient_checkpointing:
        # When having `use_reentrant=False` + gradient_checkpointing, there is no need for this hack
        if "use_reentrant" not in gradient_checkpointing_kwargs or gradient_checkpointing_kwargs["use_reentrant"]:
            # For backward compatibility
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            else:

                def make_inputs_require_grad(module, input, output):
                    output.requires_grad_(True)

                model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

        # To support older transformers versions, check if the model supports gradient_checkpointing_kwargs
        _supports_gc_kwargs = "gradient_checkpointing_kwargs" in list(
            inspect.signature(model.gradient_checkpointing_enable).parameters
        )

        if not _supports_gc_kwargs and len(gradient_checkpointing_kwargs) > 0:
            warnings.warn(
                "gradient_checkpointing_kwargs is not supported in this version of transformers. The passed kwargs will be ignored."
                " if you want to use that feature, please upgrade to the latest version of transformers.",
                FutureWarning,
            )

        gc_enable_kwargs = (
            {} if not _supports_gc_kwargs else {"gradient_checkpointing_kwargs": gradient_checkpointing_kwargs}
        )

        # enable gradient checkpointing for memory efficiency
        model.gradient_checkpointing_enable(**gc_enable_kwargs)
    return model

def prepare_exact_final_bf16(model):
    from peft.utils import other
    assert hashlib.sha256(Path(other.__file__).read_bytes()).hexdigest()=='b58191fb46e4bc402af55a2302c14ca94341a763a96dd46aedbc401e2ae271fb'
    emb=model.get_input_embeddings()
    # User's established source trainer always calls visual.to(bfloat16) and
    # embedding/lm_head.to(bfloat16) immediately following official PEFT prep.
    # Skip only params which are ALREADY BF16, never layernorm outside these
    # explicitly known modules or quantized language weights.
    keep={id(p):p for m in (model.visual,emb,model.lm_head) for p in m.parameters() if p.dtype==torch.bfloat16}
    before={n:(p.data_ptr(),p.dtype,p.numel(),p.element_size()) for n,p in keep.items()}
    assert before and all(p.__class__.__name__!='Params4bit' for p in keep.values())
    m=prepare_model_for_kbit_training_final_bf16(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},final_bf16_ids=frozenset(keep))
    assert m is model and all((p.data_ptr(),p.dtype,p.numel(),p.element_size())==before[n] and not p.requires_grad for n,p in keep.items())
    return m,{'actual_frozen_final_BF16_parameters_kept':len(keep),'actual_retained_numel':sum(x[2] for x in before.values()),'actual_retained_BF16_bytes':sum(x[2]*x[3] for x in before.values()),'actual_unchanged_storage_dtype_and_freeze':True,'actual_original_peft_source_sha':'b58191fb46e4bc402af55a2302c14ca94341a763a96dd46aedbc401e2ae271fb','scope':'Actual exact original official PEFT preparation with only the redundant cast for explicitly ultimately-BF16 already-BF16 frozen visual/embedding/head skipped. Existing trainer final casts remain; no alternate training loss or learnable weight.'}
