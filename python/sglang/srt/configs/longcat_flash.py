from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)

FLASH_PRETRAINED_CONFIG_ARCHIVE_MAP = {}


class LongcatFlashConfig(PretrainedConfig):
    model_type = "longcat_flash"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=131072,
        hidden_size=6144,
        intermediate_size=None,
        ffn_hidden_size=12288,
        expert_ffn_hidden_size=2048,
        num_layers=28,
        num_hidden_layers=None,
        num_attention_heads=64,
        ep_size=1,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=128,
        qk_nope_head_dim=128,
        v_head_dim=128,
        n_routed_experts=512,
        moe_topk=12,
        norm_topk_prob=False,
        max_position_embeddings=131072,
        rms_norm_eps=1e-05,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        pretraining_tp=1,
        tie_word_embeddings=False,
        rope_theta=10000000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        mla_scale_q_lora=True,
        mla_scale_kv_lora=True,
        torch_dtype="bfloat16",
        params_dtype="bfloat16",
        rounter_params_dtype="float32",
        router_bias=False,
        topk_method=None,
        routed_scaling_factor=6.0,
        zero_expert_num=256,
        zero_expert_type="identity",
        nextn_use_scmoe=False,
        num_nextn_predict_layers=1,
        ngram_vocab_size_ratio=None,
        emb_neighbor_num=None,
        emb_split_num=None,
        # ── lion ckpt 兼容别名（config.json 里用 oe_* / embP 命名） ──────────
        # 传统命名保持不变；下面这套在传统字段为 None 时兜底生效，用于原生
        # longcat-lion HF ckpt（oe_vocab_size_ratio=78 / oe_neighbor_num=4 /
        # oe_split_num=4 / embP=16）。fluentllm 训练侧的 padded_m 公式依赖
        # embP，未接入前 lion ckpt 会漏加载所有 oe_embed_tokens/proj 权重。
        oe_vocab_size_ratio=None,
        oe_neighbor_num=None,
        oe_split_num=None,
        embP=None,
        **kwargs,
    ):
        # Pop multimodal sub-configs so PretrainedConfig doesn't store them as
        # attributes (visual_config / audio_config would trigger is_multimodal=True
        # in sglang, but LongcatNext's multimodal is handled by omni-flow roles).
        kwargs.pop("visual_config", None)
        kwargs.pop("audio_config", None)
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            torch_dtype=torch_dtype,
            params_dtype=params_dtype,
            rounter_params_dtype=rounter_params_dtype,
            topk_method=topk_method,
            router_bias=router_bias,
            nextn_use_scmoe=nextn_use_scmoe,
            num_nextn_predict_layers=num_nextn_predict_layers,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.num_hidden_layers = (
            num_hidden_layers if num_hidden_layers is not None else num_layers
        )
        self.intermediate_size = (
            intermediate_size if intermediate_size is not None else ffn_hidden_size
        )
        self.moe_intermediate_size = expert_ffn_hidden_size
        self.num_attention_heads = num_attention_heads
        self.ep_size = ep_size
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.n_routed_experts = n_routed_experts
        self.moe_topk = moe_topk
        self.norm_topk_prob = norm_topk_prob
        self.rms_norm_eps = rms_norm_eps
        self.pretraining_tp = pretraining_tp
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.mla_scale_q_lora = mla_scale_q_lora
        self.mla_scale_kv_lora = mla_scale_kv_lora
        self.zero_expert_num = zero_expert_num
        self.zero_expert_type = zero_expert_type
        self.routed_scaling_factor = routed_scaling_factor
        self.hidden_act = "silu"
        # ── ngram / over-embedding config resolution ────────────────────────
        # 优先取传统 kwarg (ngram_vocab_size_ratio / emb_neighbor_num /
        # emb_split_num)；未传时回退到 lion ckpt 命名 (oe_vocab_size_ratio /
        # oe_neighbor_num / oe_split_num)。这样两套 ckpt 都能跑，且不改动
        # 已在跑的 longcat-next / 老 ckpt 的行为。
        if ngram_vocab_size_ratio is None:
            ngram_vocab_size_ratio = oe_vocab_size_ratio
        if emb_neighbor_num is None:
            emb_neighbor_num = oe_neighbor_num
        if emb_split_num is None:
            emb_split_num = oe_split_num
        self.use_ngram_embedding = ngram_vocab_size_ratio is not None
        if self.use_ngram_embedding:
            # 多模ckpt需要使用text_vocab_size
            self.vocab_size_text = kwargs.get('text_vocab_size', vocab_size)
            self.ngram_embedding_m = int(ngram_vocab_size_ratio * self.vocab_size_text)
            self.ngram_embedding_n = emb_neighbor_num
            self.ngram_embedding_k = emb_split_num
            # embP: fluentllm 训练侧的 oe_m_padding_size —— 每个 oe_embedder
            # 的 vocab size 会被 pad 到 embP 的倍数。lion ckpt 里 embP=16，
            # 是造成 shape [10223632] / [10223648] 交替出现的根因。
            # None 表示不做 padding，保持旧行为（padded_m = m）。
            self.oe_m_padding_size = embP
            
