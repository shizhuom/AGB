# -*- coding: utf-8 -*-
"""
Table2b + AAH：在 Table2b（只开 VWF，SAM3 关）的基础上打开 Attention Align Head
目的：框中心改由 REG 编码器第 3 层的 REG 注意力图中心（+ 一格以内的偏移）给出，
      让框 loss 直接把注意力推向 GT，检验"注意力和框中心对齐"能否提升 grounding
除 AAH 这一节外，其余设置与 TransCP_R50_pathology2_Table2b.py 逐项相同
"""

dataset = 'pathology2'
output_dir = 'outputs/pathology_ablation/Table2b_knowledge_AAH'

checkpoint_best = True
batch_size = 12
epochs = 120
lr_drop = 90

freeze_epochs = 3
freeze_modules = ['backbone']
load_weights_path = 'pretrained_checkpoints/detr-r50.pth'

debug_vis = True
debug_vis_freq = 1000
debug_vis_num = 2
debug_vis_dir = f"{output_dir}/debug_vis_train"

accum_iter = 2
enable_batch_accum = True

# ===== Fusion (ON, Stage2 only) =====
use_fusion = True
fusion_use_stage1 = False
fusion_use_stage2 = True
fusion_gate_init = -4.0
fusion_nheads = 8
fusion_dropout = 0.1
# fusion_ffn_dim = None

# ===== AAH (Attention Align Head, ON) =====
# 两个阶段：框中心 = 第 aah_attn_layer 层 REG 注意力图中心 + 偏移；宽高仍来自 bbox_embed
AAH = True
aah_attn_layer = 3            # REG 编码器第 3 层（1 起数，共 6 层）；命令行 --aah_attn_layer N 优先
aah_temperature = 0.5         # softmax(log p / T)，T=0.5 等价于 p^2 归一化
aah_max_offset_cells = 1.0    # 偏移上限 = 1 格（1/24，即 ±32 像素）

# ===== SAM3 (OFF) =====
use_sam3 = False
sam3_ckpt = '/mnt/data_2/pl/miccai/best_pathvgsam3/sam3/checkpoint/sam3.pt'
sam3_bpe_path = '/mnt/data_2/pl/miccai/best_pathvgsam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz'

sam3_resolution = 1008
sam3_confidence_threshold = 0.8
sam3_prompt_coord = 'norm'

debug_sam3 = False
debug_sam3_every = 50

sam3_prompt_use_gt_when_training = True
sam3_prompt_warmup_epochs = 5
sam3_prompt_mix_epochs = 20

model_config = dict(
    decoder=dict(
        type='VisualDenstanglingPrototype',
        num_queries=1,
        query_dim=256,
        return_intermediate=True,
        num_extra_layers=1,
        extra_layer=dict(
            type='DiscriminativeFeatEncLayer',
            d_model=256,
            img_query_with_pos=False,
            img2text_attn_args=dict(
                type='MultiheadAttention',
                embed_dim=256, num_heads=8, dropout=0.1
            ),
            discrimination_coef_settings=dict(
                text_proj=dict(input_dim=256, hidden_dim=256, output_dim=256, num_layers=1),
                img_proj=dict(input_dim=256, hidden_dim=256, output_dim=256, num_layers=1),
                scale=1.0,
                sigma=0.5,
                pow=2.0,
            ),
        )
    )
)
