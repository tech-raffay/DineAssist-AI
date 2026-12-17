"""DineAssist HybridNet. Shared by training and deployment; no data loading."""
import re, unicodedata
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# Each ablation variant removes exactly one component of the full model.
VARIANTS = {
    'full':              dict(cnn=True,  attention=True,  focal=True,  glove=True),
    'without_attention': dict(cnn=True,  attention=False, focal=True,  glove=True),
    'without_cnn':       dict(cnn=False, attention=True,  focal=True,  glove=True),
    'without_focal':     dict(cnn=True,  attention=True,  focal=False, glove=True),
    'without_glove':     dict(cnn=True,  attention=True,  focal=True,  glove=False),
}


def tokenize(text):
    s = unicodedata.normalize('NFKC', str(text)).lower()
    s = re.sub(r'\{\{\s*([\w -]+)\s*\}\}', r' \1 ', s)
    return re.findall(r"[\w]+(?:'[\w]+)?", s)


def encode(texts, vocab, max_length):
    rows = []
    for text in texts:
        ids = [vocab.get(t, 1) for t in tokenize(text)][:max_length] or [1]
        rows.append(ids + [0] * (max_length - len(ids)))
    ids = torch.tensor(rows, dtype=torch.long)
    return ids, (ids != 0).long()


class HybridNet(nn.Module):
    """Embedding -> parallel multi-scale CNN and BiLSTM -> fusion -> masked attention -> classifier.

    With freeze_embedding=True the embedding table holds pretrained GloVe vectors and is not
    updated, so words never seen in training (for example 'purchase') keep their pretrained
    meaning and stay close to related training words (for example 'buy').
    """

    def __init__(self, n_vocab, n_labels, emb=128, hidden=96, filters=64, cnn=True, attention=True,
                 freeze_embedding=False, **kwargs):
        super().__init__()
        self.cnn_on = cnn
        self.attention_on = attention
        self.embedding = nn.Embedding(n_vocab, emb, padding_idx=0)
        self.embedding.weight.requires_grad = not freeze_embedding
        self.rnn = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k, padding=k // 2) for k in (3, 5, 7)]) if cnn else nn.ModuleList()
        width = 2 * hidden + (3 * filters if cnn else 0)
        self.norm = nn.LayerNorm(width)
        self.attn = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 1)) if attention else None
        self.head = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, n_labels))

    def forward(self, ids, mask, return_attention=False):
        m = mask.bool()
        x = self.embedding(ids)
        lengths = m.sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed, _ = self.rnn(packed)
        r, _ = pad_packed_sequence(packed, batch_first=True, total_length=ids.shape[1])
        branches = [r]
        if self.cnn_on:
            branches.extend(torch.relu(c(x.transpose(1, 2))).transpose(1, 2) for c in self.convs)
        f = self.norm(torch.cat(branches, dim=-1))
        if self.attn is not None:
            a = self.attn(f).squeeze(-1).masked_fill(~m, -1e4).softmax(1)
        else:  # ablation: masked mean pooling
            a = m.float() / m.sum(1, keepdim=True).clamp(min=1)
        pooled = (f * a.unsqueeze(-1)).sum(1)
        out = self.head(pooled)
        return (out, a) if return_attention else out


def make_model(meta, variant='full', flags=None):
    """Build a HybridNet. Flags come from the argument, the deployment metadata, or the v1 variant table."""
    flags = flags or meta.get('flags') or VARIANTS[variant]
    freeze = flags['glove'] and not flags.get('oov_trainable', False)
    return HybridNet(meta['n_vocab'], meta['n_labels'], meta['embedding_dim'], meta['hidden_dim'], meta['filters'],
                     cnn=flags['cnn'], attention=flags['attention'], freeze_embedding=freeze)
