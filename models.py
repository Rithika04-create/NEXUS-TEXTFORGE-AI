# ============================================================
# NEXUS TEXTFORGE AI
# MODEL ENGINE | PYTORCH
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding = nn.Embedding(
            vocab_size, vocab_size
        )

    def forward(self, idx):
        return self.token_embedding(idx)


class NexusTextForge:

    def __init__(self, checkpoint_path):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load actual trained checkpoint
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.vocab = checkpoint["vocab"]
        self.stoi = checkpoint["stoi"]
        self.itos = {
            int(k): v for k, v in checkpoint["itos"].items()
        }

        self.start_token = checkpoint["start_token"]
        self.vocab_size = checkpoint["vocab_size"]

        self.model = BigramLanguageModel(
            self.vocab_size
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.training_steps = checkpoint["training_steps"]
        self.train_losses = checkpoint["train_losses"]
        self.val_losses = checkpoint["val_losses"]

    def encode(self, text):
        return [
            self.stoi[ch]
            for ch in text.lower()
            if ch in self.stoi
        ]

    def decode(self, tokens):
        return "".join(
            self.itos[int(token)]
            for token in tokens
            if int(token) in self.itos
            and int(token) != self.start_token
        )

    @torch.no_grad()
    def generate(
        self,
        starter="",
        temperature=0.8,
        top_k=5,
        max_length=20
    ):

        starter = starter.lower().strip()

        if any(ch not in self.stoi for ch in starter):
            raise ValueError(
                "Please use only characters present in the model vocabulary."
            )

        context = torch.tensor(
            [[self.start_token] + self.encode(starter)],
            dtype=torch.long,
            device=self.device
        )

        temperature = max(float(temperature), 0.01)

        for _ in range(max_length):

            logits = self.model(context)[:, -1, :]
            logits = logits / temperature

            if top_k is not None and top_k > 0:
                k = min(int(top_k), self.vocab_size)
                values, _ = torch.topk(logits, k)
                logits[logits < values[:, [-1]]] = float("-inf")

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities, num_samples=1
            )

            # Stop when the model predicts the end token
            if next_token.item() == self.start_token:
                break

            context = torch.cat(
                (context, next_token), dim=1
            )

        return starter.capitalize() + self.decode(
            context[0, len(self.encode(starter)) + 1:]
        ).capitalize()

    def get_transition_matrix(self):
        with torch.no_grad():
            return F.softmax(
                self.model.token_embedding.weight,
                dim=-1
            ).cpu().numpy()