from pathlib import Path
import torch
import torch.nn as nn
from torchcrf import CRF


class CharBiLSTMCRFSegmenter(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden_dim=256, num_labels=3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
            num_layers=2,
            dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def forward(self, input_ids, labels=None, mask=None):
        x = self.embedding(input_ids)
        x, _ = self.lstm(x)
        x = self.dropout(x)
        emissions = self.classifier(x)

        if labels is not None:
            return -self.crf(emissions, labels, mask=mask, reduction="mean")

        return self.crf.decode(emissions, mask=mask)


class ArabicMorphSegmenter:
    def __init__(self, model_path=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if model_path is None:
            model_path = Path(__file__).parent / "assets" / "arabic_morph_segmenter_bilstm_crf.pt"

        checkpoint = torch.load(model_path, map_location=self.device)

        self.char2id = checkpoint["char2id"]
        self.label2id = checkpoint["label2id"]
        self.id2label = checkpoint["id2label"]
        config = checkpoint["config"]

        self.model = CharBiLSTMCRFSegmenter(
            vocab_size=len(self.char2id),
            emb_dim=config["emb_dim"],
            hidden_dim=config["hidden_dim"],
            num_labels=config["num_labels"]
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def segment_word(self, word):
        chars = list(word)

        x = torch.tensor(
            [[self.char2id.get(ch, self.char2id["<UNK>"]) for ch in chars]],
            dtype=torch.long
        ).to(self.device)

        mask = x != self.char2id["<PAD>"]

        with torch.no_grad():
            pred_seq = self.model(x, mask=mask)[0]

        labels = [self.id2label[i] for i in pred_seq]

        prefix = ""
        stem = ""
        suffix = ""

        for ch, lab in zip(chars, labels):
            if lab == "P":
                prefix += ch
            elif lab == "S":
                stem += ch
            elif lab == "X":
                suffix += ch

        segments = [p for p in [prefix, stem, suffix] if p]

        return {
            "word": word,
            "prefix": prefix,
            "stem": stem,
            "suffix": suffix,
            "labels": labels,
            "segments": segments,
            "segmented": " + ".join(segments)
        }

    def segment_sentence(self, sentence):
        return [self.segment_word(w) for w in sentence.split()]
