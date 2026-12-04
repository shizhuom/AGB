# models/transcp.py
# -*- coding: utf-8 -*-

"""
TransCP 主文件：model + criterion + postprocess

你引入的核心思路：
    guided_word_feat = fusion(img_tokens, word_tokens)
    然后 bbox_regression / refine 使用 guided_word_feat

为什么要这样做？
- 原 TransCP 的跨模态对齐依赖 “word token 表征” + “视觉 token 表征” 的 cross-attn / decoder 交互。
- 但是病理图像里，同一个词（如 cell / nucleus）对应的视觉区域极小、纹理相似，语言 token 容易“泛化”，导致对齐不够尖锐。
- 所以我们先用 image tokens 反向“校正” word tokens（word <- attend(image)），再喂给 bbox head。
- 为了稳定训练，引入 learnable gate（初始接近 0），避免一开始就破坏原本收敛路径。

⚠️ MultiheadAttention 的 key_padding_mask 只会 mask K/V，不会 mask Query（word）。
因此必须手动把 padded word query 的输出置零，否则会把噪声传播进后续层。
"""

import torch
import torch.nn.functional as F
from torch import nn
import torch.distributed as dist
from typing import Optional

from util import box_ops
from util.misc import (NestedTensor, get_world_size, is_dist_avail_and_initialized)
from pytorch_pretrained_bert.modeling import BertModel

# 图像 backbone（ResNet + position encoding）
from .backbone import build_backbone
# 视觉 transformer encoder（把 2D feature -> token，并输出 mask/pos）
from .transformer import build_visual_encoder
# bbox regression（transcp_visual 里：两阶段 decoder）
from .transcp_visual import build_bbox_regression
# 文本模块（BERT + GRU + phrase attention）
from .transcp_text import build_LSTMBert

# SAM3 teacher + mask prior adapter
from .sam3_wrapper import Sam3BoxMaskTeacher
from .mask_prior_adapter import MaskPriorAdapter


class WordGuidedFusion(nn.Module):
    """
    WordGuidedFusion：用视觉 token 引导 word token（word <- attend(image)）

    输入:
      img_tokens: (S, B, C)   S = HW，视觉 token
      word_tokens: (L, B, C)  L = 词序列长度
      word_pad_mask: (B, L)   True=padding（注意：MHA 不会 mask Query）
      img_pad_mask: (B, S)    True=padding（作为 key_padding_mask）

    输出:
      guided_word_tokens: (L, B, C)

    关键点：
    1) cross-attn：Q=word, K/V=image，让每个词从全图 token 中“挑选”与自己相关的视觉区域信息
    2) learnable gate：alpha 初始为负，使 sigmoid(alpha)≈0 -> 初期几乎不注入，训练更稳
    3) query padding 清零：因为 MultiheadAttention 不会 mask Query，必须手动处理 padded word token
    """

    def __init__(
        self,
        dim: int,
        nheads: int = 8,
        dropout: float = 0.1,
        ffn_dim: Optional[int] = None,
        gate_init: float = -4.0,  # sigmoid(-4)≈0.018，初始几乎不注入（稳定关键）
    ):
        super().__init__()
        self.dim = dim
        self.nheads = nheads
        self.dropout = float(dropout)
        self.ffn_dim = int(ffn_dim) if ffn_dim is not None else int(dim * 4)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=nheads,
            dropout=self.dropout,
            batch_first=False
        )

        self.alpha = nn.Parameter(torch.tensor(float(gate_init)))

        self.norm1 = nn.LayerNorm(dim)
        self.drop1 = nn.Dropout(self.dropout)

        self.ffn = nn.Sequential(
            nn.Linear(dim, self.ffn_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(self.ffn_dim, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.drop2 = nn.Dropout(self.dropout)

    def forward(
        self,
        img_tokens: torch.Tensor,
        word_tokens: torch.Tensor,
        word_pad_mask: Optional[torch.Tensor] = None,
        img_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if word_pad_mask is not None:
            word_pad_mask = word_pad_mask.bool()  # (B,L)
        if img_pad_mask is not None:
            img_pad_mask = img_pad_mask.bool()    # (B,S)

        attn_out, _ = self.cross_attn(
            query=word_tokens,      # (L,B,C)
            key=img_tokens,         # (S,B,C)
            value=img_tokens,       # (S,B,C)
            key_padding_mask=img_pad_mask
        )

        gate = torch.sigmoid(self.alpha)
        x = word_tokens + gate * self.drop1(attn_out)
        x = self.norm1(x)

        x = x + self.drop2(self.ffn(x))
        x = self.norm2(x)

        if word_pad_mask is not None:
            pad_q = word_pad_mask.transpose(0, 1).unsqueeze(-1)  # (L,B,1)
            x = x.masked_fill(pad_q, 0.0)

        return x


class AttentionAlignHead(nn.Module):
    """
    AttentionAlignHead (AAH)：让框中心和 REG 注意力的中心对齐

    原来出框：h -> bbox_embed(MLP) -> sigmoid -> (cx, cy, w, h)
    AAH 出框：
      (cx, cy) = 注意力图中心 c + 偏移 Δ（Δ 最多一格）
      (w, h)   = 原 bbox_embed 输出的后两个数 -> sigmoid（前两个数不再使用）

    输入（每个阶段各一份）:
      hs:        (B,C)   REG 编码器最后一层 REG 输出经过 LN（= 原框头的输入）
      reg_attn:  (B,HW)  REG 编码器第 aah_attn_layer 层 self-attn 里 REG 行对 HW 个视觉 token 的权重（头平均，带梯度）
      img_valid: (B,HW)  True=非填充格（REG 编码器 padding mask 取反）
      box_raw:   (B,4)   原 bbox_embed(hs) 的输出（未 sigmoid）
      h, w:      token 网格大小（768/32=24）

    输出:
      box:    (B,4) 0~1 的 (cx, cy, w, h)，格式和原来一样，直接交给原 loss / 评估
      center: (B,2) 注意力图中心 (c_x, c_y)
      offset: (B,2) 偏移 (Δx, Δy)

    关键点：
    1) 图中心是整张图的加权平均（不找峰值），完全可导：框 loss -> c -> 权重 -> reg_attn -> 第 L 层 q/k
    2) softmax(log p / T)，T=0.5 等价于 p^2 再归一化，让高的格子更突出；填充格权重为 0
    3) 偏移分支只读 hs、不读 c（读 c 就能学成 "偏移 = 自己的中心 - c"，把 c 抵消，c 的梯度变 0）
    4) 偏移 = tanh(.) * max_offset_cells / 24：最多偏一格（±32 像素），落在哪一格只能由注意力图决定
    5) 偏移分支最后一层权重和偏置初始化为 0：训练开始时框中心正好等于图中心
    """

    def __init__(
        self,
        dim: int = 256,
        temperature: float = 0.5,       # T=0.5 => p^2 归一化
        max_offset_cells: float = 1.0,  # 偏移上限（单位：格）
        eps: float = 1e-8,              # log 前截断的下限
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.max_offset_cells = float(max_offset_cells)
        self.eps = float(eps)

        if self.temperature <= 0:
            raise ValueError(f"[AAH] temperature must be > 0, got {self.temperature}")

        # 偏移分支：256 -> 256 -> 2，中间 ReLU
        self.offset_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, 2),
        )
        # ✅ 最后一层权重和偏置都置 0：初始偏移 = 0
        nn.init.zeros_(self.offset_mlp[-1].weight)
        nn.init.zeros_(self.offset_mlp[-1].bias)

    @staticmethod
    def cell_centers(h: int, w: int, device, dtype=torch.float32) -> torch.Tensor:
        """
        固定的格子中心表 (HW,2)，每行是 (x, y)：
          第 r 行第 c 列格子中心 = ((c + 0.5) / w, (r + 0.5) / h)
        和 target 里除以 768 的 cxcywh 在同一个坐标系。
        顺序和视觉 token 展平一致（DETR 式按行展平）：第 k 个 token = 第 k // w 行、第 k % w 列。
        """
        ys, xs = torch.meshgrid(
            torch.arange(h, device=device, dtype=dtype),
            torch.arange(w, device=device, dtype=dtype),
            indexing="ij",
        )
        cx = (xs + 0.5) / float(w)
        cy = (ys + 0.5) / float(h)
        return torch.stack([cx, cy], dim=-1).reshape(h * w, 2)

    def attn_center(self, reg_attn: torch.Tensor, img_valid: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        从 reg_attn 算图中心 (c_x, c_y)：
          s = log(clamp(p, eps)) / T，填充格设成很大的负数，softmax 得到权重，再对格子中心加权求和。
        全程 fp32（关掉 autocast，避免 AMP 下 matmul 走 fp16）。
        """
        with torch.autocast(device_type=reg_attn.device.type, enabled=False):
            p = reg_attn.float()                                   # (B,HW)
            s = p.clamp_min(self.eps).log() / self.temperature    # (B,HW)
            s = s.masked_fill(~img_valid.bool(), -1e4)             # 填充格 -> softmax 权重为 0
            weight = s.softmax(dim=-1)                             # (B,HW)，和为 1
            grid = self.cell_centers(h, w, device=p.device)        # (HW,2)
            center = weight @ grid                                 # (B,2) in [0,1]
        return center

    def forward(
        self,
        hs: torch.Tensor,
        reg_attn: torch.Tensor,
        img_valid: torch.Tensor,
        box_raw: torch.Tensor,
        h: int,
        w: int,
    ):
        # 1) 图中心（可导）
        center = self.attn_center(reg_attn, img_valid, h, w)      # (B,2) fp32

        # 2) 偏移：只读 hs，tanh 后限制在 ±max_offset_cells 格以内
        cell = center.new_tensor([1.0 / float(w), 1.0 / float(h)])
        offset = torch.tanh(self.offset_mlp(hs).float()) * (self.max_offset_cells * cell)  # (B,2)

        # 3) 框中心 = 图中心 + 偏移，截到 [0,1]
        cxcy = (center + offset).clamp(0.0, 1.0)

        # 4) 宽高：原框头 MLP 输出的后两个数 -> sigmoid（前两个数不使用、不参与 loss）
        wh = box_raw[:, 2:].float().sigmoid()

        # 5) 拼成 (cx, cy, w, h)
        box = torch.cat([cxcy, wh], dim=-1)                        # (B,4)
        return box, center, offset


def parse_aah_merge_layers(value) -> tuple:
    """
    ✅ AAH 多层融合：把 --aah_merge_layers 的值变成层号元组（1 起数，升序）。
      ''/None -> ()（不融合，用 aah_attn_layer 单层）；'4,5,6' 或 '4 5 6' 或 [4, 5, 6] -> (4, 5, 6)
    同一层出现两次 -> ValueError（会破坏等权重）。
    """
    if value is None:
        return ()
    items = value.replace(",", " ").split() if isinstance(value, str) else list(value)
    layers = [int(v) for v in items]
    if len(set(layers)) != len(layers):
        raise ValueError(f"[AAH] aah_merge_layers={value} repeats a layer")
    return tuple(sorted(layers))


def fuse_reg_attn(reg_attn_k: torch.Tensor, img_valid: torch.Tensor, mode: str, eps: float = 1e-8) -> torch.Tensor:
    """
    ✅ AAH 多层融合：把 K 层的 REG 注意力图融合成一张 p，交给 AttentionAlignHead（后面的步骤不变）。
      reg_attn_k: (B,K,HW) 每层 REG 行对 HW 个视觉 token 的权重（头平均，带梯度）
      img_valid:  (B,HW)   True=非填充格
      mode="prob"：每层先在非填充格上归一化到和为 1，再等权平均，p = (p_4 + p_5 + p_6) / 3
      mode="log"： 每层截到 >= eps 后取 log，等权平均再 exp（几何平均），log p = (log p_4 + log p_5 + log p_6) / 3
    返回 (B,HW)，fp32（关掉 autocast）。
    """
    with torch.autocast(device_type=reg_attn_k.device.type, enabled=False):
        p = reg_attn_k.float()                                             # (B,K,HW)
        if mode == "prob":
            p = p.masked_fill(~img_valid.bool().unsqueeze(1), 0.0)
            p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)              # 每层和为 1
            return p.mean(dim=1)
        if mode == "log":
            return p.clamp_min(eps).log().mean(dim=1).exp()
    raise ValueError(f"[AAH] aah_merge_mode must be 'prob' or 'log', got {mode}")


def fuse_reg_attn_weighted(reg_attn_k: torch.Tensor, img_valid: torch.Tensor, alpha: torch.Tensor,
                           eps: float = 1e-8) -> torch.Tensor:
    """
    ✅ AAH 可学融合：和 F-prob 一样每层先在非填充格上归一化到和为 1，再按 α 加权求和，p = Σ_k α_k · p̂_k。
      reg_attn_k: (B,K,HW)；img_valid: (B,HW) True=非填充格；alpha: (B,K)，每行非负、和为 1
    返回 (B,HW)，fp32（关掉 autocast）。α 全为 1/K 时等于 fuse_reg_attn(..., "prob")（差在 float32 舍入）。
    """
    with torch.autocast(device_type=reg_attn_k.device.type, enabled=False):
        p = reg_attn_k.float().masked_fill(~img_valid.bool().unsqueeze(1), 0.0)   # (B,K,HW)
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)                      # 每层和为 1
        return (alpha.float().unsqueeze(-1) * p).sum(dim=1)


class AAHFuseWeights(nn.Module):
    """
    ✅ AAH 可学融合的层权重 α（每个阶段一套）
      global：α = softmax(θ)，所有样本共用；θ: (K,)，初始化为 0
      sample：α = softmax(θ + g(x))；g 是线性层，输入 = 这个阶段 REG token 在融合各层的输出拼接 (B, K·dim)，输出 K 个数，
              权重和偏置初始化为 0
      开始时 α 正好是 1/K，也就是从 F-prob 出发。参数直接用 0 张量建，不消耗随机数（nn.Linear 会先随机初始化）。
    """

    def __init__(self, n_layers: int, dim: int, per_sample: bool):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(n_layers))
        self.per_sample = bool(per_sample)
        if self.per_sample:
            self.gate_weight = nn.Parameter(torch.zeros(n_layers, n_layers * dim))
            self.gate_bias = nn.Parameter(torch.zeros(n_layers))

    def forward(self, batch_size: int, reg_hidden_k: Optional[torch.Tensor] = None) -> torch.Tensor:
        """reg_hidden_k: (B,K,dim)，只在 sample 时用。返回 α: (B,K)，fp32。"""
        with torch.autocast(device_type=self.theta.device.type, enabled=False):
            logits = self.theta.float().unsqueeze(0).expand(batch_size, -1)                       # (B,K)
            if self.per_sample:
                logits = logits + F.linear(reg_hidden_k.float().flatten(1), self.gate_weight, self.gate_bias)
            return logits.softmax(dim=-1)


class TransCP(nn.Module):
    """
    TransCP 主模型（带 SAM3 prior）

    Stage1 (coarse box): b0
    SAM3 prior: prompt_box -> mask_prob -> mask_bias
    Stage2 (refine): b1

    ✅ AAH=True 时：b0 / b1 的 (cx, cy) 改由 AttentionAlignHead 从各自 REG 编码器第 aah_attn_layer 层的
       REG 注意力图中心 + 一格以内的偏移得到，(w, h) 仍来自 bbox_embed；AAH=False 时与原来完全一致。
    ✅ aah_merge_layers（如 4,5,6）非空时：中心改由这几层 REG 注意力图等权重融合后的 p 算（prob 或 log），后面的步骤不变。
    ✅ aah_merge_weights=global/sample 时：融合权重 α 可学（softmax(θ) 或 softmax(θ + g(x))，从 1/3 出发），其余同 F-prob。
    """

    def __init__(self, pretrained_weights, args=None):
        super().__init__()
        self.args = args

        # 1) Image encoder
        self.backbone = build_backbone(args)
        self.trans_encoder = build_visual_encoder(args)

        self.input_proj = nn.Conv2d(
            self.backbone.num_channels,
            self.trans_encoder.d_model,
            kernel_size=1
        )

        # 2) Language encoder
        self.bert = BertModel.from_pretrained(args.bert_model)
        self.bert_proj = nn.Linear(args.bert_output_dim, args.hidden_dim)
        self.bert_output_layers = args.bert_output_layers
        self.textmodel = build_LSTMBert(args, bert_model=self.bert)

        # 3) bbox regression (stage1 + stage2)
        self.bbox_regression = build_bbox_regression(args)
        self.bbox_regression_refine = build_bbox_regression(args)

        hidden_dim = self.trans_encoder.d_model
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

        # 4) Phrase embedding proj：768 -> hidden_dim
        self.lstm_proj = nn.Linear(self.textmodel.num_channels, hidden_dim)

        # 4.5) fusion 配置
        self.use_fusion = bool(getattr(args, "use_fusion", True))
        self.fusion_use_stage1 = bool(getattr(args, "fusion_use_stage1", False))
        self.fusion_use_stage2 = bool(getattr(args, "fusion_use_stage2", True))

        fusion_heads = int(getattr(args, "fusion_nheads", 8))
        fusion_dropout = float(getattr(args, "fusion_dropout", 0.1))
        fusion_ffn_dim = getattr(args, "fusion_ffn_dim", None)
        fusion_gate_init = float(getattr(args, "fusion_gate_init", -4.0))

        if hidden_dim % fusion_heads != 0:
            raise ValueError(
                f"[Fusion] hidden_dim({hidden_dim}) must be divisible by fusion_nheads({fusion_heads})."
            )

        self.fusion = WordGuidedFusion(
            dim=hidden_dim,
            nheads=fusion_heads,
            dropout=fusion_dropout,
            ffn_dim=fusion_ffn_dim,
            gate_init=fusion_gate_init,
        )

        # 4.6) ✅ AAH（Attention Align Head）配置：AAH=True 时两个阶段都用注意力图中心出框
        self.aah = bool(getattr(args, "AAH", False))
        self.aah_attn_layer = int(getattr(args, "aah_attn_layer", 3))  # REG 编码器第几层（1 起数；命令行 --aah_attn_layer 优先于 config）
        # ✅ AAH 多层融合：给了层号（如 4,5,6）时中心来自这几层融合后的图，aah_attn_layer 不再使用；空=单层
        self.aah_merge_layers = parse_aah_merge_layers(getattr(args, "aah_merge_layers", ""))
        self.aah_merge_mode = str(getattr(args, "aah_merge_mode", "prob"))
        # ✅ AAH 可学融合：fixed=等权重（F-prob/F-log，和原来一样）；global：α=softmax(θ)；sample：α=softmax(θ+g(x))
        self.aah_merge_weights = str(getattr(args, "aah_merge_weights", "fixed"))
        if self.aah:
            # 两个阶段的 REG 编码器各自读实际层数（都是 6）
            for reg in (self.bbox_regression, self.bbox_regression_refine):
                n_reg_layers = reg.v_transformer.encoder.num_layers
                if not (1 <= self.aah_attn_layer <= n_reg_layers):
                    raise ValueError(f"[AAH] aah_attn_layer={self.aah_attn_layer} must be in [1, {n_reg_layers}]")
            if self.aah_merge_layers:
                if len(self.aah_merge_layers) < 2:
                    raise ValueError(f"[AAH] aah_merge_layers={self.aah_merge_layers}: give at least 2 layers "
                                     f"(one layer: use --aah_attn_layer)")
                for reg in (self.bbox_regression, self.bbox_regression_refine):
                    n_reg_layers = reg.v_transformer.encoder.num_layers
                    if not all(1 <= n <= n_reg_layers for n in self.aah_merge_layers):
                        raise ValueError(f"[AAH] aah_merge_layers={self.aah_merge_layers} must be in [1, {n_reg_layers}]")
                if self.aah_merge_mode not in ("prob", "log"):
                    raise ValueError(f"[AAH] aah_merge_mode must be 'prob' or 'log', got {self.aah_merge_mode}")
            if self.aah_merge_weights not in ("fixed", "global", "sample"):
                raise ValueError(f"[AAH] aah_merge_weights must be 'fixed', 'global' or 'sample', got {self.aah_merge_weights}")
            if self.aah_merge_weights != "fixed" and not (self.aah_merge_layers and self.aah_merge_mode == "prob"):
                raise ValueError(f"[AAH] aah_merge_weights={self.aah_merge_weights} needs --aah_merge_layers "
                                 f"and --aah_merge_mode prob")
            # 偏移分支由两个阶段共用（和 bbox_embed 共用的做法一致）
            # 名字 aah_head 不含 backbone/trans_encoder/text 关键字 -> build_param_groups 里走 base lr（新模块那一组）
            self.aah_head = AttentionAlignHead(
                dim=hidden_dim,
                temperature=float(getattr(args, "aah_temperature", 0.5)),
                max_offset_cells=float(getattr(args, "aah_max_offset_cells", 1.0)),
            )
            if self.aah_merge_weights != "fixed":
                # ✅ 两个阶段各一套 α；名字 aah_fuse_w* 走 base lr（和 bbox_embed、aah_head 同组）；θ 在 build_param_groups 里不加 weight decay
                k, per_sample = len(self.aah_merge_layers), self.aah_merge_weights == "sample"
                self.aah_fuse_w1 = AAHFuseWeights(k, hidden_dim, per_sample)
                self.aah_fuse_w2 = AAHFuseWeights(k, hidden_dim, per_sample)

        # 5) Debug / SAM3 prompt curriculum
        self.debug_sam3 = bool(getattr(args, "debug_sam3", False))
        self.debug_sam3_every = int(getattr(args, "debug_sam3_every", 50))

        self.sam3_prompt_use_gt_when_training = bool(getattr(args, "sam3_prompt_use_gt_when_training", True))
        self.sam3_prompt_warmup_epochs = int(getattr(args, "sam3_prompt_warmup_epochs", 5))
        self.sam3_prompt_mix_epochs = int(getattr(args, "sam3_prompt_mix_epochs", 10))

        # 6) SAM3 prior
        self.use_sam3 = bool(getattr(args, "use_sam3", True))
        if self.use_sam3:
            sam3_ckpt = getattr(args, "sam3_ckpt", None)
            if sam3_ckpt is None or str(sam3_ckpt).strip() == "":
                raise ValueError("args.sam3_ckpt is required when use_sam3=True")

            sam3_bpe = getattr(args, "sam3_bpe_path", None)
            sam3_res = int(getattr(args, "sam3_resolution", 1008))
            sam3_th = float(getattr(args, "sam3_confidence_threshold", 0.8))
            sam3_coord = str(getattr(args, "sam3_prompt_coord", "norm"))

            self.sam3 = Sam3BoxMaskTeacher(
                ckpt_path=sam3_ckpt,
                device=torch.device(args.device),
                bpe_path=sam3_bpe,
                resolution=sam3_res,
                confidence_threshold=sam3_th,
                prompt_coord=sam3_coord,
                autocast_dtype=torch.bfloat16,
                cache_text_out=True,
            )

            self.mask_adapter = MaskPriorAdapter(gamma_init=1.0, learnable_gamma=True)

        # 7) load pretrained (DETR)
        if pretrained_weights:
            self.load_pretrained_weights(pretrained_weights)

    def load_pretrained_weights(self, weights_path):
        def load_weights(module, prefix, weights):
            module_keys = module.state_dict().keys()
            weights_keys = [k for k in weights.keys() if prefix in k]
            update_weights = {}
            for k in module_keys:
                prefix_k = prefix + '.' + k
                if prefix_k in weights_keys:
                    update_weights[k] = weights[prefix_k]
                else:
                    print(f"Weights of {k} are not pre-loaded.")
            module.load_state_dict(update_weights, strict=False)

        weights = torch.load(weights_path, map_location='cpu')['model']
        load_weights(self.backbone, prefix='backbone', weights=weights)
        load_weights(self.trans_encoder, prefix='transformer', weights=weights)
        load_weights(self.input_proj, prefix='input_proj', weights=weights)
        print("Weights of DETR are pre-loaded.")

    def forward(
        self,
        image, image_mask,
        word_id, word_mask,
        reason_id_0, reason_mask_0,
        reason_id_1, reason_mask_1,
        reason_id_2, reason_mask_2,
        gt_bbox: torch.Tensor = None,      # (B,4) cxcywh norm
        epoch: int = 0,
        step: int = 0,
    ):
        def _is_rank0():
            return (not is_dist_avail_and_initialized()) or dist.get_rank() == 0

        def _dbg(msg: str):
            if self.debug_sam3 and _is_rank0() and (step % self.debug_sam3_every == 0):
                print(msg)

        def _box_stats_cxcywh(b):
            cx, cy, bw, bh = b.unbind(-1)
            return {
                "cx": (cx.mean().item(), cx.std().item(), cx.min().item(), cx.max().item()),
                "cy": (cy.mean().item(), cy.std().item(), cy.min().item(), cy.max().item()),
                "w":  (bw.mean().item(), bw.std().item(), bw.min().item(), bw.max().item()),
                "h":  (bh.mean().item(), bh.std().item(), bh.min().item(), bh.max().item()),
            }

        def _flat_hw_mask(m: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if m is None:
                return None
            if m.dim() == 3:
                return m.flatten(1)
            return m

        # 1) Image features
        features, pos = self.backbone(NestedTensor(image, image_mask))
        src, mask = features[-1].decompose()
        bs, _, h_src, w_src = src.size()
        assert mask is not None

        img_feat, mask2d, pos_embed = self.trans_encoder(self.input_proj(src), mask, pos[-1])

        if mask2d is not None and mask2d.dim() == 3:
            h, w = int(mask2d.shape[-2]), int(mask2d.shape[-1])
        else:
            h, w = int(h_src), int(w_src)

        img_pad_mask = _flat_hw_mask(mask2d) if mask2d is not None else _flat_hw_mask(mask)
        token_mask_for_decoder = img_pad_mask

        # 2) Text features
        reason_id = torch.cat([reason_id_0, reason_id_1, reason_id_2], dim=1)
        reason_mask = torch.cat([reason_mask_0, reason_mask_1, reason_mask_2], dim=1)

        word_id_all = torch.cat([word_id, reason_id], dim=1)
        word_mask_all = torch.cat([word_mask, reason_mask], dim=1)

        disentangled_lang, bert_fea = self.textmodel(NestedTensor(word_id_all, word_mask_all))
        word_feat, word_mask2 = bert_fea.decompose()

        word_feat = self.bert_proj(word_feat)      # (B,L,C)
        word_feat = word_feat.permute(1, 0, 2)     # (L,B,C)

        assert word_mask2 is not None
        word_mask2 = word_mask2.flatten(1)         # (B,L) True=pad

        proj = self.lstm_proj(disentangled_lang)   # (B,C)
        projected_disentangled_lang = proj[:, :, None, None]

        # 2.5) Fusion
        guided_word_feat = word_feat
        if self.use_fusion and (self.fusion_use_stage1 or self.fusion_use_stage2):
            guided_word_feat = self.fusion(
                img_tokens=img_feat,
                word_tokens=word_feat,
                word_pad_mask=word_mask2,
                img_pad_mask=img_pad_mask,
            )

        # ✅ AAH：REG 编码器第 aah_attn_layer 层额外输出 REG 行的注意力；valid=非填充格
        reg_attn_layer = self.aah_attn_layer if self.aah else None
        if self.aah and self.aah_merge_layers:
            reg_attn_layer = self.aah_merge_layers   # ✅ 多层融合：编码器返回这几层的图 (B,K,HW)
        img_valid = (~token_mask_for_decoder.bool()) if self.aah else None
        aah_learned = self.aah and self.aah_merge_weights != "fixed"        # ✅ AAH 可学融合
        need_reg_hidden = self.aah and self.aah_merge_weights == "sample"   # ✅ sample：g(x) 要 REG token 在融合各层的输出

        # 3) Stage-1
        word_for_stage1 = guided_word_feat if (self.use_fusion and self.fusion_use_stage1) else word_feat
        stage1_out = self.bbox_regression(
            img_feat,
            token_mask_for_decoder,
            pos_embed,
            word_for_stage1,
            word_mask2,
            projected_disentangled_lang,
            h, w,
            mask_bias=None,
            reg_attn_layer=reg_attn_layer,
            return_reg_hidden=need_reg_hidden,
        )

        if self.aah:
            hs0, reg_attn0 = stage1_out[:2]   # sample 时还有第 3 项：REG token 在融合各层的输出
            if self.aah_merge_layers and not aah_learned:   # ✅ 多层融合 (B,K,HW) -> (B,HW)；aah_head 的步骤不变
                reg_attn0 = fuse_reg_attn(reg_attn0, img_valid, self.aah_merge_mode, self.aah_head.eps)
            elif aah_learned:   # ✅ 可学融合：p = Σ α_k p̂_k（每层归一化同 F-prob）；aah_head 的步骤不变
                alpha0 = self.aah_fuse_w1(hs0.shape[0], stage1_out[2] if need_reg_hidden else None)
                reg_attn0 = fuse_reg_attn_weighted(reg_attn0, img_valid, alpha0, self.aah_head.eps)
            b0, aah_center0, aah_offset0 = self.aah_head(hs0, reg_attn0, img_valid, self.bbox_embed(hs0), h, w)
        else:
            hs0 = stage1_out
            b0 = self.bbox_embed(hs0).sigmoid()  # (B,4)
        out0 = {'pred_boxes': b0.unsqueeze(1)}

        _dbg(f"[DBG] epoch={epoch} step={step} bs={bs} feat_h,w={h},{w}")
        _dbg(f"[DBG] b0 stats: {_box_stats_cxcywh(b0)}")

        # 4) SAM3 prior
        mask_bias = None
        mask_prob = None
        score = None
        valid = None
        reliability = None

        if self.use_sam3:
            # ✅ 强制 SAM prompt 用 float32（避免 AMP 下 Half/Float index put 报错，也更适合喂给 SAM）
            prompt_box = b0.detach().float()

            if self.training and self.sam3_prompt_use_gt_when_training and (gt_bbox is not None):
                warm = self.sam3_prompt_warmup_epochs
                mix = self.sam3_prompt_mix_epochs

                # ✅ gt_bbox 对齐到 prompt_box 的 device/dtype（float32）
                gt_bbox_ = gt_bbox.detach().to(device=prompt_box.device, dtype=prompt_box.dtype)
                if gt_bbox_.dim() == 3 and gt_bbox_.shape[1] == 1:
                    gt_bbox_ = gt_bbox_.squeeze(1)

                if epoch < warm:
                    prompt_box = gt_bbox_
                    _dbg("[DBG] SAM prompt = GT (warmup)")
                elif mix > 0 and epoch < warm + mix:
                    t = float(epoch - warm) / float(mix)
                    p_gt = max(0.0, 1.0 - t)
                    use_gt = (torch.rand((bs,), device=prompt_box.device) < p_gt)

                    prompt_box = prompt_box.clone()
                    # ✅ dtype/device 已一致，不会再 Half/Float 报错
                    prompt_box[use_gt] = gt_bbox_[use_gt]
                    _dbg(f"[DBG] SAM prompt = MIX, p_gt={p_gt:.3f}, use_gt_ratio={use_gt.float().mean().item():.3f}")
                else:
                    _dbg("[DBG] SAM prompt = PRED (after warmup/mix)")

            with torch.no_grad():
                mask_prob = self.sam3(
                    image,
                    prompt_box,
                    out_size=(image.shape[-2], image.shape[-1])
                )

                if hasattr(self.sam3, "last_best_scores") and len(self.sam3.last_best_scores) == bs:
                    score = torch.tensor(self.sam3.last_best_scores, device=image.device, dtype=torch.float32).view(bs, 1).clamp(0.0, 1.0)
                else:
                    score = torch.ones((bs, 1), device=image.device, dtype=torch.float32)

                if hasattr(self.sam3, "last_valids") and len(self.sam3.last_valids) == bs:
                    valid = torch.tensor(self.sam3.last_valids, device=image.device, dtype=torch.float32).view(bs, 1)
                else:
                    valid = torch.ones((bs, 1), device=image.device, dtype=torch.float32)

                reliability = score * valid

            prior_out = self.mask_adapter(mask_prob, hw=(h, w), reliability=reliability)
            mask_bias = prior_out.mask_bias

            if mask_prob is not None:
                cov = (mask_prob > 0.5).float().mean().item()
                _dbg(f"[DBG] sam3 mask coverage@0.5 = {cov:.4f}")

            if mask_bias is not None:
                _dbg(
                    f"[DBG] mask_bias stats: mean={mask_bias.mean().item():.4f} std={mask_bias.std().item():.4f} "
                    f"min={mask_bias.min().item():.4f} max={mask_bias.max().item():.4f} nan={torch.isnan(mask_bias).any().item()}"
                )

            if reliability is not None:
                _dbg(
                    f"[DBG] reliability: mean={reliability.mean().item():.4f} "
                    f"min={reliability.min().item():.4f} max={reliability.max().item():.4f}"
                )

        # 5) Stage-2
        word_for_stage2 = guided_word_feat if (self.use_fusion and self.fusion_use_stage2) else word_feat
        stage2_out = self.bbox_regression_refine(
            img_feat,
            token_mask_for_decoder,
            pos_embed,
            word_for_stage2,
            word_mask2,
            projected_disentangled_lang,
            h, w,
            mask_bias=mask_bias,
            reg_attn_layer=reg_attn_layer,
            return_reg_hidden=need_reg_hidden,
        )

        if self.aah:
            hs1, reg_attn1 = stage2_out[:2]   # sample 时还有第 3 项：REG token 在融合各层的输出
            if self.aah_merge_layers and not aah_learned:   # ✅ 多层融合 (B,K,HW) -> (B,HW)；aah_head 的步骤不变
                reg_attn1 = fuse_reg_attn(reg_attn1, img_valid, self.aah_merge_mode, self.aah_head.eps)
            elif aah_learned:   # ✅ 可学融合：p = Σ α_k p̂_k（每层归一化同 F-prob）；aah_head 的步骤不变
                alpha1 = self.aah_fuse_w2(hs1.shape[0], stage2_out[2] if need_reg_hidden else None)
                reg_attn1 = fuse_reg_attn_weighted(reg_attn1, img_valid, alpha1, self.aah_head.eps)
            b1, aah_center1, aah_offset1 = self.aah_head(hs1, reg_attn1, img_valid, self.bbox_embed(hs1), h, w)
        else:
            hs1 = stage2_out
            b1 = self.bbox_embed(hs1).sigmoid()

        _dbg(f"[DBG] b1 stats: {_box_stats_cxcywh(b1)}")
        delta = (b0 - b1).abs()
        _dbg(f"[DBG] |b0-b1| mean={delta.mean().item():.6f} max={delta.max().item():.6f}")

        out = {
            'pred_boxes': b1.unsqueeze(1),
            'aux_outputs': [out0],
            'pred_boxes_stage1': b0.unsqueeze(1),
            'pred_boxes_stage2': b1.unsqueeze(1),
        }

        if mask_prob is not None:
            out['sam3_mask'] = mask_prob
        if score is not None:
            out['sam3_score'] = score.view(bs)
        if valid is not None:
            out['sam3_valid'] = valid.view(bs)
        if reliability is not None:
            out['sam3_reliability'] = reliability.view(bs)

        # ✅ AAH 中间量（只用于日志/自检，不参与 loss）
        if self.aah:
            out['aah_center_stage1'] = aah_center0
            out['aah_offset_stage1'] = aah_offset0
            out['aah_center_stage2'] = aah_center1
            out['aah_offset_stage2'] = aah_offset1
            # ✅ 机制指标用（engine.evaluate 里算，不参与 loss）：AAH 实际用的图 p、非填充格、网格大小、偏移上限（归一化，x/y）
            out['aah_attn_stage1'] = reg_attn0.detach()
            out['aah_attn_stage2'] = reg_attn1.detach()
            out['aah_valid'] = img_valid
            out['aah_grid_hw'] = (int(h), int(w))
            out['aah_offset_limit'] = aah_offset0.new_tensor([1.0 / float(w), 1.0 / float(h)]) * self.aah_head.max_offset_cells
            if aah_learned:   # ✅ 可学融合的 α (B,K)，按融合层的顺序（机制指标用，不参与 loss）
                out['aah_alpha_stage1'] = alpha0.detach()
                out['aah_alpha_stage2'] = alpha1.detach()

        return out


class VGCriterion(nn.Module):
    def __init__(self, weight_dict, loss_loc, box_xyxy):
        super().__init__()
        self.weight_dict = weight_dict
        self.box_xyxy = box_xyxy
        self.loss_map = {'loss_boxes': self.loss_boxes}
        self.loss_loc = self.loss_map[loss_loc]

    def loss_boxes(self, outputs, target_boxes, num_pos):
        assert 'pred_boxes' in outputs
        src_boxes = outputs['pred_boxes']
        target_boxes = target_boxes[:, None].expand_as(src_boxes)

        src_boxes = src_boxes.reshape(-1, 4)
        target_boxes = target_boxes.reshape(-1, 4)

        losses = {}
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        losses['l1'] = loss_bbox.sum() / num_pos

        if not self.box_xyxy:
            src_boxes_xyxy = box_ops.box_cxcywh_to_xyxy(src_boxes)
            tgt_boxes_xyxy = box_ops.box_cxcywh_to_xyxy(target_boxes)
        else:
            src_boxes_xyxy = src_boxes
            tgt_boxes_xyxy = target_boxes

        loss_giou = 1 - box_ops.box_pair_giou(src_boxes_xyxy, tgt_boxes_xyxy)
        losses['giou'] = (loss_giou[:, None]).sum() / num_pos

        return losses

    def forward(self, outputs, targets):
        if isinstance(targets, dict):
            gt_boxes = targets['bbox']
        else:
            gt_boxes = targets.tensor_dict['bbox']

        pred_boxes = outputs['pred_boxes']
        B, Q, _ = pred_boxes.shape

        num_pos = avg_across_gpus(pred_boxes.new_tensor(B * Q))

        losses = {}
        losses.update(self.loss_loc(outputs, gt_boxes, num_pos))

        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                l_dict = self.loss_loc(aux_outputs, gt_boxes, num_pos)
                losses.update({k + f'_{i}': v for k, v in l_dict.items()})

        return losses


class PostProcess(nn.Module):
    def __init__(self, box_xyxy=False):
        super().__init__()
        self.bbox_xyxy = box_xyxy

    @torch.no_grad()
    def forward(self, outputs, target_dict):
        rsz_sizes, ratios, orig_sizes = target_dict['size'], target_dict['ratio'], target_dict['orig_size']
        dxdy = None if 'dxdy' not in target_dict else target_dict['dxdy']

        boxes = outputs['pred_boxes'].squeeze(1)

        if not self.bbox_xyxy:
            boxes = box_ops.box_cxcywh_to_xyxy(boxes)

        img_h, img_w = rsz_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct

        if dxdy is not None:
            boxes = boxes - torch.cat([dxdy, dxdy], dim=1)

        boxes = boxes.clamp(min=0)

        ratio_h, ratio_w = ratios.unbind(1)
        boxes = boxes / torch.stack([ratio_w, ratio_h, ratio_w, ratio_h], dim=1)

        if orig_sizes is not None:
            orig_h, orig_w = orig_sizes.unbind(1)
            boxes = torch.min(boxes, torch.stack([orig_w, orig_h, orig_w, orig_h], dim=1))

        return boxes


def avg_across_gpus(v, min=1):
    if is_dist_avail_and_initialized():
        torch.distributed.all_reduce(v)
    return torch.clamp(v.float() / get_world_size(), min=min).item()


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def build_vgmodel(args):
    device = torch.device(args.device)
    model = TransCP(pretrained_weights=args.load_weights_path, args=args)

    weight_dict = {'loss_cls': 1, 'l1': args.bbox_loss_coef}
    weight_dict['giou'] = args.giou_loss_coef
    weight_dict.update(args.other_loss_coefs)

    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    criterion = VGCriterion(weight_dict=weight_dict, loss_loc=args.loss_loc, box_xyxy=args.box_xyxy)
    criterion.to(device)

    postprocessor = PostProcess(args.box_xyxy)
    return model, criterion, postprocessor
