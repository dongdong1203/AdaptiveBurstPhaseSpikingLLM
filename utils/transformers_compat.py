import copy

from transformers.models.llama import modeling_llama
from transformers.models.qwen2 import modeling_qwen2

LlamaRMSNorm = modeling_llama.LlamaRMSNorm
LlamaAttention = modeling_llama.LlamaAttention
LlamaMLP = modeling_llama.LlamaMLP
LlamaDecoderLayer = modeling_llama.LlamaDecoderLayer
LlamaRotaryEmbedding = modeling_llama.LlamaRotaryEmbedding
repeat_kv = modeling_llama.repeat_kv

Qwen2RMSNorm = modeling_qwen2.Qwen2RMSNorm
Qwen2Attention = modeling_qwen2.Qwen2Attention
Qwen2MLP = modeling_qwen2.Qwen2MLP
Qwen2DecoderLayer = modeling_qwen2.Qwen2DecoderLayer
Qwen2RotaryEmbedding = modeling_qwen2.Qwen2RotaryEmbedding

# transformers>=4.46 removed LlamaSdpaAttention; SDPA is unified in LlamaAttention.
try:
    LlamaSdpaAttention = modeling_llama.LlamaSdpaAttention
except AttributeError:
    LlamaSdpaAttention = LlamaAttention

# Qwen2 uses unified Qwen2Attention for SDPA as well.
Qwen2SdpaAttention = Qwen2Attention


def _is_qwen2_config(config) -> bool:
    model_type = getattr(config, "model_type", None)
    if model_type:
        return model_type == "qwen2"
    architectures = getattr(config, "architectures", None) or []
    return any("Qwen2" in arch for arch in architectures)


def copy_rotary_emb(org_module, config, shared_rotary_emb=None):
    if hasattr(org_module, "rotary_emb") and org_module.rotary_emb is not None:
        return copy.deepcopy(org_module.rotary_emb)
    if shared_rotary_emb is not None:
        return copy.deepcopy(shared_rotary_emb)
    if _is_qwen2_config(config):
        return Qwen2RotaryEmbedding(config)
    return LlamaRotaryEmbedding(config)


def get_head_dim(org_module, config):
    if hasattr(org_module, "head_dim"):
        return org_module.head_dim
    return config.hidden_size // config.num_attention_heads


def resolve_rope_embeddings(rotary_emb, hidden_states, position_ids, position_embeddings=None):
    if position_embeddings is not None:
        return position_embeddings
    return rotary_emb(hidden_states, position_ids)
