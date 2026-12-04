"""Table 2(a) module ablation with original queries plus extracted knowledge.

Run from the PCRP-main directory. Training uses knowledge; test splits use the
original query unless --knowledge_mode all is explicitly selected.
"""
dataset = 'pathology2'
data_root = '../sc/data'
split_root = 'split/combined_data'
output_dir = 'outputs/table2a_original_plus_knowledge/seed3407'

checkpoint_best = True
save_optimizer_state = True
save_latest_with_optim = True
batch_size = 16  # per GPU; two GPUs give global batch 32
batch_size_val = 4
batch_size_test = 4
epochs = 120
lr_drop = 90
lr = lr_backbone = lr_vis_enc = lr_bert = 1e-5
enable_batch_accum = False
accum_iter = 1
seed = 3407
freeze_epochs = 3
freeze_modules = ['backbone']
load_weights_path = 'pretrained_checkpoints/detr-r50.pth'
backbone_path = 'pretrained_checkpoints/resnet50-19c8e357.pth'
bert_model = 'pretrained_checkpoints/bert-base-uncased.tar.gz'
bert_token_mode = 'pretrained_checkpoints/bert_base_uncased'

knowledge_mode = 'train'  # none | train | all
max_query_len = 128  # original query + three descriptions => at most 512 tokens
use_fusion = False
fusion_use_stage1 = False
fusion_use_stage2 = False
use_sam3 = False
sam3_prompt_use_gt_when_training = False
sam3_prompt_warmup_epochs = 0
sam3_prompt_mix_epochs = 0
debug_vis = False
debug_vis_dir = ''
debug_sam3 = False

model_config = dict(
    decoder=dict(
        type='VisualDenstanglingPrototype', num_queries=1, query_dim=256,
        return_intermediate=True, num_extra_layers=1,
        extra_layer=dict(
            type='DiscriminativeFeatEncLayer', d_model=256,
            img_query_with_pos=False,
            img2text_attn_args=dict(type='MultiheadAttention', embed_dim=256,
                                   num_heads=8, dropout=0.1),
            discrimination_coef_settings=dict(
                text_proj=dict(input_dim=256, hidden_dim=256, output_dim=256, num_layers=1),
                img_proj=dict(input_dim=256, hidden_dim=256, output_dim=256, num_layers=1),
                scale=1.0, sigma=0.5, pow=2.0,
            ),
        ),
    ),
)
