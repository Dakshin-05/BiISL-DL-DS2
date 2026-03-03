# model.py
import torch
import torch.nn as nn


class PoseToGloss(nn.Module):
    def __init__(self, input_dim, num_classes, seq_len=64):
        super().__init__()

        self.seq_len = seq_len
        self.embed_dim = 192

        # -------------------------
        # Input projection
        # -------------------------
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        # -------------------------
        # CLS Token
        # -------------------------
        self.cls_token = nn.Parameter(
            torch.randn(1, 1, self.embed_dim)
        )

        # -------------------------
        # Learnable Positional Encoding
        # -------------------------
        self.pos_embedding = nn.Parameter(
            torch.randn(1, seq_len + 1, self.embed_dim)
        )

        # -------------------------
        # Transformer Encoder
        # -------------------------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=4,
            dim_feedforward=384,
            dropout=0.3,
            batch_first=True,
            norm_first=True   # Pre-norm improves stability
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        # -------------------------
        # Classification Head
        # -------------------------
        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, 128),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

        # Initialize weights properly
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        x: (B, T, D) → (batch, 64, 384)
        """

        B = x.size(0)

        # Input projection
        x = self.input_proj(x)  # (B, T, 192)

        # Expand CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, 192)

        # Concatenate CLS + sequence
        x = torch.cat((cls_tokens, x), dim=1)  # (B, 65, 192)

        # Add positional encoding
        x = x + self.pos_embedding

        # Transformer encoding
        x = self.encoder(x)

        # Take CLS token output
        cls_output = x[:, 0]  # (B, 192)

        # Classification head
        logits = self.head(cls_output)

        return logits