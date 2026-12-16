
from dataclasses import dataclass, replace
from typing import Optional


@dataclass
class MoESpec:
    """MoE configuration, if the model uses experts."""

    n_experts: int           # N_exp
    k_active: int            # k (experts per token)
    I_moe: int               # I_moe (per-expert FFN dim)
    n_moe_layers: Optional[int] = None  # if only subset of L layers is MoE
    # s_reuse: how far the consecutive tokens of one sequence reuse each
    # other's experts, a property of the trained router. Enters only the
    # speculative verify pass (decode.md §8.3), which reads the experts of
    # B · (1 + (1 − s_reuse) · (q − 1)) tokens: 0 = every query token routed
    # independently (upper bound on the experts read), 1 = the q tokens of a
    # sequence share one set of experts. Measured values: distinct experts
    # that four tokens verified together reach, against independent routing;
    # set only from a measurement on that model (see the model JSON comment).
    expert_reuse_share: float = 0.0
    # n_shared: how many of the k_active experts per token are shared experts
    # (always active, the same for every token, not chosen by the router).
    # k_active keeps counting them for compute; the router's picks, which set
    # the touched-expert count, are k_routed = k_active - n_shared_experts, and
    # the expert all-to-all sends the routed copies plus, when
    # FrameworkSpec.ep_dispatch_shared_experts is True, the shared ones.
    # 0 = none, the previous behaviour.
    # Weights: a shared expert is held and read every step at bytes_per_param,
    # apart from the routed slots, which the router reaches with k_routed per
    # token; where it sits follows the stack
    # (weight_quantities._shared_expert_params_per_device).
    n_shared_experts: int = 0
    # I_sh: FFN width of one shared expert when it differs from I_moe (Qwen2-MoE
    # has one shared FFN eight experts wide). None = I_moe, true of every model
    # in the database. Enters the shared weights and the expert FLOPs.
    I_shared: Optional[int] = None
    # b_exp: bytes per routed-expert weight, scales included (e.g. 0.5625 for
    # INT4 with one bf16 scale per 32 weights), when the experts are stored at
    # another precision than the rest of the model. None = bytes_per_param.
    # Routed experts only; shared experts keep bytes_per_param (see above).
    # Weight memory and weight traffic only; compute keeps the model's
    # precision (weight-only quantized experts compute at the activation width).
    expert_bytes_per_param: Optional[float] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.expert_reuse_share <= 1.0:
            raise ValueError(f"MoE expert_reuse_share must be in [0, 1], got {self.expert_reuse_share}")
        if not 0 <= self.n_shared_experts < self.k_active:
            raise ValueError(f"MoE n_shared_experts must be in [0, k_active), got {self.n_shared_experts} "
                             f"with k_active {self.k_active}")
        if self.expert_bytes_per_param is not None and not self.expert_bytes_per_param > 0:
            raise ValueError(f"MoE expert_bytes_per_param must be > 0, got {self.expert_bytes_per_param}")
        if self.I_shared is not None and not (self.I_shared > 0 and self.n_shared_experts > 0):
            raise ValueError(f"MoE I_shared must be > 0 and needs n_shared_experts > 0, got {self.I_shared} "
                             f"with n_shared_experts {self.n_shared_experts}")

    @property
    def k_routed(self) -> int:
        """Experts per token chosen by the router: k_active - n_shared_experts."""
        return self.k_active - self.n_shared_experts

    @property
    def shared_width(self) -> int:
        """FFN width of one shared expert: `I_shared`, else `I_moe`."""
        return self.I_moe if self.I_shared is None else self.I_shared

    @property
    def active_width(self) -> int:
        """Summed FFN width a token runs through in a MoE layer:
        k_active * I_moe, or k_routed * I_moe + n_shared * I_shared when the
        shared experts have their own width."""
        if self.I_shared is None:
            return self.k_active * self.I_moe
        return self.k_routed * self.I_moe + self.n_shared_experts * self.I_shared


@dataclass
class MLASpec:
    """Multi-head Latent Attention configuration (DSv3-style).

    When present on `LlmModelSpec.mla`, replaces the GQA per-head K/V
    accounting with a head-shared latent representation. The per-token
    KV cache stores only the joint latent `c_KV` of dimension
    `d_c + d_qk_rope`, not per-head K and V. Per-layer attention
    parameters are the sum of six matrices (W_DQ, W_UQ, W_DKV, W_UK,
    W_UV, W_O); see `attention.md §3.3`.

    When `mla` is set, the GQA-derived `n_kv` field on `LlmModelSpec`
    is ignored for KV-cache and attention-parameter accounting.
    """

    d_c: int           # KV latent dimension (head-shared)
    d_q_c: int         # Query latent dimension (down-projection of Q)
    d_qk_nope: int     # Non-positional Q / K per-head dimension
    d_qk_rope: int     # RoPE-positional Q / K per-head dim (head-shared on K side)
    d_v: int           # Value per-head dimension

    def kv_bytes_per_token_per_layer(self, bytes_per_param: float) -> float:
        """Per-token-per-layer KV cache base for MLA: `(d_c + d_qk_rope) * b`.

        See `attention.md §3.4`. Note no factor of 2: MLA caches a single
        joint latent, not separate K and V.
        """
        return (self.d_c + self.d_qk_rope) * bytes_per_param

    def per_layer_attn_params(self, H: int, n_q: int) -> int:
        """Per-layer attention parameter count: sum of six matrices.

        See `attention.md §3.3` for the derivation.
        """
        return (
            self.per_layer_attn_params_replicated(H, n_q)
            + self.per_layer_attn_params_shardable(H, n_q)
        )

    def per_layer_attn_params_replicated(self, H: int, n_q: int) -> int:
        """Down-projection params: W_DQ + W_DKV.

        Not head-structured — under TP-attention these are replicated on
        every rank (`attention.md §3.6`). `n_q` is unused but retained for
        API symmetry with `per_layer_attn_params_shardable`.
        """
        del n_q  # unused — down-projections do not depend on head count
        return (
            H * self.d_q_c                       # W_DQ
            + H * (self.d_c + self.d_qk_rope)    # W_DKV
        )

    def per_layer_attn_params_shardable(self, H: int, n_q: int) -> int:
        """Up-projection + output params: W_UQ + W_UK + W_UV + W_O.

        Head-structured — under TP-attention these divide by G_TP across
        ranks (`attention.md §3.6`). Independent of execution mode (the
        materialized vs absorbed distinction in §3.5 affects only when
        W_UK / W_UV multiply by data, not whether they exist).
        """
        d_qk = self.d_qk_nope + self.d_qk_rope
        return (
            self.d_q_c * n_q * d_qk              # W_UQ
            + n_q * self.d_c * self.d_qk_nope    # W_UK
            + n_q * self.d_c * self.d_v          # W_UV
            + n_q * self.d_v * H                 # W_O
        )


@dataclass
class LlmModelSpec:
    """Transformer / LLM architecture spec."""

    name: str

    # Core transformer sizes
    L: int                   # number of transformer layers
    H: int                   # hidden size
    n_q: int                 # query heads
    n_kv: int                # KV heads (for GQA); ignored when `mla` is set
    I_dense: int             # FFN dim for dense layers
    vocab_size: int          # V

    # Context & numerical precision
    max_seq_len: int         # maximum sequence length (S_max)
    bytes_per_param: float   # bytes per *weight* (e.g. 2 for bf16, 1 for FP8, 0.5 for FP4)

    # Optional MoE configuration
    moe: Optional[MoESpec] = None

    # Optional MLA configuration (DSv3-style multi-head latent attention)
    mla: Optional[MLASpec] = None

    # Element widths of the tensors that are not weights. Weight
    # quantization does not by itself narrow them: a serving stack stores
    # the KV cache in its own dtype (e.g. vLLM's `--kv-cache-dtype`, whose
    # default "auto" is the model dtype, with FP8 as an opt-in), and
    # activations travel between layers and across collectives in the
    # compute dtype. `None` means "same width as the weights", which is the
    # historical single-precision behavior.
    kv_bytes_per_elem: Optional[float] = None    # KV-cache entries (K, V, or the MLA latent)
    act_bytes_per_elem: Optional[float] = None   # activations, logits, collective payloads

    # Width of one attention head when it is not H / n_q (see `d_head`).
    head_dim: Optional[int] = None

    # Whether the input token embedding and the output (LM head) matrix are
    # one shared V x H matrix. Most current decoder models keep two; then
    # memory must hold both, while a decode step still reads only the output
    # matrix (the input side is a row lookup). True keeps the historical
    # single-matrix count.
    tied_embeddings: bool = True

    # Explicit attention shape, for models whose attention block is neither
    # the standard GQA form (W_Q, W_O of H x H_q; W_K, W_V of H x H_kv) nor
    # the latent-attention form of `mla`. Each field overrides one quantity
    # the GQA formulas derive from the head counts, and may be a per-layer
    # AVERAGE when layers differ (a model that mixes attention types):
    #   attn_params_per_layer         projection parameters of one layer;
    #   attn_score_width              width W in the score/value work of one
    #                                 query against S positions, 4 * S * W
    #                                 (n_q * head_dim for standard attention);
    #   kv_elems_per_token_per_layer  cache elements one token adds per layer
    #                                 (2 * n_kv * head_dim for standard
    #                                 attention; fewer if only some layers
    #                                 keep a per-token cache);
    #   kv_head_split                 False when the cache is not split by
    #                                 head (one key/value vector shared by all
    #                                 heads): under TP-attention every rank
    #                                 then holds all of it, as with `mla`.
    attn_params_per_layer: Optional[float] = None
    attn_score_width: Optional[float] = None
    kv_elems_per_token_per_layer: Optional[float] = None
    kv_head_split: bool = True

    # Sliding-window attention: `n_window_layers` of the L layers attend to
    # the last `attn_window` tokens only, and keep and read a cache of that
    # many tokens; the other layers see the whole context. Default: none.
    attn_window: Optional[int] = None
    n_window_layers: int = 0

    def kv_bytes(self) -> float:
        """Bytes per KV-cache element."""
        return self.bytes_per_param if self.kv_bytes_per_elem is None else self.kv_bytes_per_elem

    def act_bytes(self) -> float:
        """Bytes per activation / logit / collective-payload element."""
        return self.bytes_per_param if self.act_bytes_per_elem is None else self.act_bytes_per_elem

    def expert_bytes(self) -> float:
        """Bytes per routed-expert weight: `moe.expert_bytes_per_param`, else `bytes_per_param`."""
        if self.moe is None or self.moe.expert_bytes_per_param is None:
            return self.bytes_per_param
        return self.moe.expert_bytes_per_param

    def with_weight_precision(self, bytes_per_param: float) -> "LlmModelSpec":
        """A copy with every weight at `bytes_per_param`, the experts included.

        For a run whose checkpoint precision is stated as one width (a measured
        setup, a calibration preset): setting `bytes_per_param` alone would keep
        experts that the model stores at their own width. KV and activation
        widths are not touched.
        """
        m = replace(self, bytes_per_param=bytes_per_param)
        if m.moe is not None and m.moe.expert_bytes_per_param is not None:
            m = replace(m, moe=replace(m.moe, expert_bytes_per_param=None))
        return m

    def d_head(self) -> float:
        """Head dimension: `head_dim` when the model states one, else H / n_q.

        Some models use heads wider than H / n_q (Qwen3-VL-235B: H = 4096,
        64 heads of 128). `head_dim` then sets the key/value width `H_kv`
        (the KV cache and the K/V projections) and the query width `H_q`
        (the Q/O projections and the attention scores).
        """
        return float(self.head_dim) if self.head_dim is not None else self.H / self.n_q

    def H_q(self):
        """Query projection width n_q * d_head: H unless the model states a `head_dim`.

        W_Q is H x H_q and W_O is H_q x H; a query's scores against S
        positions cost 4 * S * H_q FLOPs. Returns `H` itself (not
        n_q * (H / n_q)) when there is no `head_dim`, so every formula that
        used H keeps its exact value.
        """
        if self.attn_score_width is not None:
            return self.attn_score_width
        return self.H if self.head_dim is None else self.n_q * self.head_dim

    def attn_tokens(self, n):
        """Context tokens an attention layer keeps and reads, averaged over the layers, for a context of `n` tokens.

        `n` itself without window layers; otherwise the window layers count
        min(n, attn_window): n * (1 - f) + min(n, W) * f with f the share of
        window layers. Every cache size and every score/value term takes its
        context length through this.
        """
        if not self.attn_window or self.n_window_layers <= 0:
            return n
        f = self.n_window_layers / self.L
        return n * (1.0 - f) + min(n, self.attn_window) * f

    def H_kv(self) -> float:
        """KV projection dimension H_kv = n_kv * d_head (GQA / MHA path).

        With `kv_elems_per_token_per_layer` set it is half of that, so that
        2 * H_kv is the cache one token adds per layer.
        """
        if self.kv_elems_per_token_per_layer is not None:
            return self.kv_elems_per_token_per_layer / 2
        return self.n_kv * self.d_head()
