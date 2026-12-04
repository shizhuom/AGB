"""Exercise the real loader and engine with a small, locally initialized BERT."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from transformers import BertConfig, BertModel, BertTokenizer

from datasets import build_dataset
from datasets.dataset import VGDataset
from datasets.transforms import RandomSelect
from engine import train_one_epoch, evaluate
from util.misc import collate_fn_with_mask


class BertBoxProbe(torch.nn.Module):
    """A small differentiable grounding probe, without pretrained downloads."""
    def __init__(self, vocab_size):
        super().__init__()
        self.bert = BertModel(BertConfig(
            vocab_size=vocab_size, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2,
            hidden_dropout_prob=0, attention_probs_dropout_prob=0,
        ))
        self.head = torch.nn.Linear(16, 4)

    def forward(self, image, image_mask, word_id, word_mask,
                r0, m0, r1, m1, r2, m2, **kwargs):
        ids = torch.cat((word_id, r0, r1, r2), dim=1)
        valid = torch.cat((word_mask, m0, m1, m2), dim=1)
        features = self.bert(ids, attention_mask=valid).last_hidden_state
        pooled = (features * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        return {'pred_boxes': self.head(pooled).sigmoid().unsqueeze(1)}


class BoxLoss(torch.nn.Module):
    weight_dict = {'l1': 1.0}

    def forward(self, output, target):
        return {'l1': (output['pred_boxes'][:, 0] - target['bbox']).square().mean()}


class KnowledgeTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(14)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.vocab = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]', 'locate',
                      'tumor', '.', 'alveolar', 'cells', 'purple', 'nuclei',
                      'dense', 'stroma', 'left', 'right']
        (self.root / 'vocab.txt').write_text('\n'.join(self.vocab))
        BertTokenizer(vocab_file=str(self.root / 'vocab.txt')).save_pretrained(self.root)
        Image.new('RGB', (32, 32), (150, 100, 140)).save(self.root / '1.jpg')
        split = self.root / 'pathology2'
        split.mkdir()
        self.record = ('1.jpg', 'UNKNOWN.pth', [4, 6, 12, 10], 'Locate tumor.', [],
                       ['alveolar cells.', 'purple nuclei.', 'dense stroma.'])
        for name in ['train', 'testA', 'testB']:
            torch.save([self.record], split / f'refpath_{name}.pth')
        self.transforms = [dict(type='ToTensor', keys=[]),
                           dict(type='NormalizeAndPad', size=32, center_place=True)]

    def dataset(self, **kwargs):
        return VGDataset(data_root=str(self.root), split_root=str(self.root),
                         dataset='pathology2', split='train',
                         bert_mode=str(self.root), max_query_len=12,
                         transforms=self.transforms, **kwargs)

    def test_training_updates_embeddings_of_auxiliary_only_words(self):
        # Would fail if the engine silently substituted dummy reason tokens.
        batch = collate_fn_with_mask([self.dataset()[0]])
        model = BertBoxProbe(len(self.vocab))
        embedding = model.bert.embeddings.word_embeddings.weight
        before = embedding[8].detach().clone()  # 'alveolar' never occurs in main query
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        train_one_epoch(model, BoxLoss(), [batch], optimizer, torch.device('cpu'),
                        epoch=0, epochs=1, args=SimpleNamespace(amp=False))
        self.assertGreater((embedding[8].detach() - before).abs().max().item(), 0)

    def test_evaluation_predictions_depend_on_auxiliary_description(self):
        # Would fail if training were fixed but evaluation still dropped knowledge.
        first = self.dataset()[0]
        second = (first[0], first[1], {k: v.clone() if torch.is_tensor(v) else v
                                     for k, v in first[2].items()})
        for i in range(3):
            key = f'word_id_reason_{i}'
            second[2][key][second[2][key] >= 5] = 6  # replace knowledge words with 'tumor'
        model = BertBoxProbe(len(self.vocab))
        saved = []
        for index, sample in enumerate([first, second]):
            prefix = str(self.root / f'prediction{index}_')
            evaluate(model, None, None, [collate_fn_with_mask([sample])],
                     torch.device('cpu'), save_pred_path=prefix,
                     args=SimpleNamespace(amp=False))
            saved.append(torch.load(prefix + 'pred_boxes')['pred_boxes'])
        self.assertFalse(torch.allclose(saved[0], saved[1], atol=1e-7, rtol=0))

    def test_disabled_and_empty_knowledge_have_no_attended_tokens(self):
        for use_knowledge, reasons in [(False, self.record[5]), (True, ['', '', ''])]:
            record = self.record[:5] + (reasons,)
            torch.save([record], self.root / 'pathology2/refpath_train.pth')
            target = self.dataset(use_knowledge=use_knowledge)[0][2]
            for i in range(3):
                self.assertFalse(target[f'word_mask_reason_{i}'].any())
                self.assertFalse(target[f'word_id_reason_{i}'].any())

    def test_train_only_policy_disables_knowledge_on_test_splits(self):
        args = SimpleNamespace(data_root=str(self.root), split_root=str(self.root),
                               dataset='pathology2', test_split='testA',
                               train_transforms=self.transforms, test_transforms=self.transforms,
                               bert_token_mode=str(self.root), max_query_len=12,
                               knowledge_mode='train')
        train_target = build_dataset(False, args)[0][2]
        test_target = build_dataset(True, args)[0][2]
        self.assertTrue(train_target['word_mask_reason_0'].any())
        self.assertFalse(test_target['word_mask_reason_0'].any())

    def test_horizontal_flip_updates_query_knowledge_and_box_together(self):
        record = ('1.jpg', 'UNKNOWN.pth', [4, 6, 12, 10], 'Locate left tumor.', [],
                  ['left alveolar cells.', 'left purple nuclei.', 'left dense stroma.'])
        torch.save([record], self.root / 'pathology2/refpath_train.pth')
        self.transforms.insert(0, dict(type='RandomHorizontalFlip', p=1.0))
        target = self.dataset()[0][2]
        self.assertEqual(target['phrase'], 'locate right tumor.')
        self.assertTrue(torch.equal(target['bbox'], torch.tensor([0.6875, 0.34375, 0.375, 0.3125])))
        for i in range(3):
            ids = target[f'word_id_reason_{i}']
            self.assertIn(15, ids.tolist())  # right
            self.assertNotIn(14, ids.tolist())  # left
        # Collation must not receive the temporary non-tensor knowledge field.
        collate_fn_with_mask([self.dataset()[0]])

    def test_spatial_knowledge_excludes_crop_branch(self):
        select = RandomSelect(
            dict(type='RandomResize', sizes=[32]),
            dict(type='RandomResize', sizes=[16]), p=0,
        )
        for location in ['left', 'right', 'upper', 'lower', 'central', 'center']:
            target = dict(phrase='locate tumor', bbox=torch.tensor([4., 6., 16., 16.]),
                          knowledge=[f'In the {location} area, dense cells.'])
            image, _ = select(Image.new('RGB', (32, 32)), target)
            self.assertEqual(image.size, (32, 32), location)
        target = dict(phrase='locate tumor', bbox=torch.tensor([4., 6., 16., 16.]),
                      knowledge=[])
        image, _ = select(Image.new('RGB', (32, 32)), target)
        self.assertEqual(image.size, (16, 16))


if __name__ == '__main__':
    unittest.main()
