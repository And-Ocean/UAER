from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel


WEIGHTS_FILE = "model.pt"
CONFIG_FILE = "expert_config.json"
VARIANCE_CALIBRATION_FILE = "variance_calibration.json"


def gaussian_nll(mu: torch.Tensor, log_var: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    residual = labels.float() - mu.float()
    return (0.5 * torch.exp(-log_var.float()) * residual.square() + 0.5 * log_var.float()).mean()


@dataclass(frozen=True)
class TextExpertConfig:
    model_name_or_path: str
    dropout: float = 0.1
    pooling: str = "pooler"
    lambda_point: float = 1.0
    lambda_nll: float = 0.2
    expert_type: str = "text"


class TextExpert(nn.Module):
    def __init__(self, config: TextExpertConfig) -> None:
        super().__init__()
        if config.pooling not in {"pooler", "cls", "mean"}:
            raise ValueError("Text pooling must be pooler, cls, or mean")
        self.config = config
        self.encoder = AutoModel.from_pretrained(config.model_name_or_path)
        hidden = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.mu_head = nn.Linear(hidden, 1)
        self.log_var_head = nn.Linear(hidden, 1)
        self.log_var_shift = 0.0

    def _pool(self, outputs, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.config.pooling == "pooler" and outputs.pooler_output is not None:
            return outputs.pooler_output
        if self.config.pooling in {"pooler", "cls"}:
            return outputs.last_hidden_state[:, 0]
        mask = attention_mask.to(outputs.last_hidden_state.dtype).unsqueeze(-1)
        return (outputs.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)

    def forward(self, input_ids, attention_mask, token_type_ids, labels=None, **_) -> dict[str, torch.Tensor]:
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled = self._pool(encoded, attention_mask)
        mu = self.mu_head(self.dropout(pooled)).squeeze(-1)
        log_var = (self.log_var_head(pooled).squeeze(-1).clamp(-6, 6) + self.log_var_shift).clamp(-6, 6)
        result = {"mu": mu, "log_var": log_var, "pooled": pooled}
        if labels is not None:
            nll = gaussian_nll(mu, log_var, labels)
            point_loss = torch.nn.functional.huber_loss(mu.float(), labels.float(), delta=1.0)
            loss = self.config.lambda_point * point_loss + self.config.lambda_nll * nll
            result.update(loss=loss, nll=nll, point_loss=point_loss)
        return result


@dataclass(frozen=True)
class AVExpertConfig:
    audio_dim: int
    vision_dim: int
    hidden_dim: int = 256
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    modal: str = "av"
    pooling: str = "attn"
    lambda_point: float = 1.0
    lambda_nll: float = 0.2
    expert_type: str = "av"


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(values).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1) * mask.to(values.dtype)
        weights = weights / weights.sum(1, keepdim=True).clamp(min=1e-6)
        return torch.bmm(weights.unsqueeze(1), values).squeeze(1)


class AVExpert(nn.Module):
    def __init__(self, config: AVExpertConfig) -> None:
        super().__init__()
        if config.modal not in {"a", "v", "av"}:
            raise ValueError("A/V modal must be a, v, or av")
        if config.pooling not in {"mean", "attn"}:
            raise ValueError("A/V pooling must be mean or attn")
        self.config = config
        self.audio_projection = nn.Sequential(
            nn.Linear(config.audio_dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim), nn.GELU()
        )
        self.vision_projection = nn.Sequential(
            nn.Linear(config.vision_dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim), nn.GELU()
        )
        modal_count = int("a" in config.modal) + int("v" in config.modal)
        self.projection = nn.Sequential(
            nn.Linear(modal_count * config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim), nn.GELU(), nn.Dropout(config.dropout)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=4 * config.hidden_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, config.num_layers)
        self.attention_pool = AttentionPool(config.hidden_dim, config.dropout)
        self.dropout = nn.Dropout(config.dropout)
        self.mu_head = nn.Linear(config.hidden_dim, 1)
        self.log_var_head = nn.Linear(config.hidden_dim, 1)
        self.log_var_shift = 0.0

    @staticmethod
    def content_mask(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.bool()
        for special_id in (0, 101, 102):
            mask &= input_ids != special_id
        no_content = ~mask.any(dim=1)
        if no_content.any():
            mask[no_content] = attention_mask[no_content].bool()
        return mask

    def forward(self, input_ids, attention_mask, audio, vision, labels=None, **_) -> dict[str, torch.Tensor]:
        parts = []
        audio_tokens = self.audio_projection(audio.float())
        vision_tokens = self.vision_projection(vision.float())
        if "a" in self.config.modal:
            parts.append(audio_tokens)
        if "v" in self.config.modal:
            parts.append(vision_tokens)
        mask = self.content_mask(input_ids, attention_mask)
        encoded = self.encoder(self.projection(torch.cat(parts, dim=-1)), src_key_padding_mask=~mask)
        if self.config.pooling == "attn":
            pooled = self.attention_pool(encoded, mask)
        else:
            mask_float = mask.to(encoded.dtype).unsqueeze(-1)
            pooled = (encoded * mask_float).sum(1) / mask_float.sum(1).clamp(min=1)
        mu = self.mu_head(self.dropout(pooled)).squeeze(-1)
        log_var = (self.log_var_head(pooled).squeeze(-1).clamp(-6, 6) + self.log_var_shift).clamp(-6, 6)
        result = {"mu": mu, "log_var": log_var, "pooled": pooled}
        if labels is not None:
            nll = gaussian_nll(mu, log_var, labels)
            point_loss = torch.nn.functional.huber_loss(mu.float(), labels.float(), delta=1.0)
            loss = self.config.lambda_point * point_loss + self.config.lambda_nll * nll
            result.update(loss=loss, nll=nll, point_loss=point_loss)
        return result


def save_expert(model: nn.Module, output_dir: str | Path, metadata: dict) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / WEIGHTS_FILE)
    config = asdict(model.config)
    config.update(metadata)
    with (output / CONFIG_FILE).open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)
    if isinstance(model, TextExpert):
        model.encoder.config.save_pretrained(output / "encoder_config")


def load_expert(checkpoint_dir: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    path = Path(checkpoint_dir)
    with (path / CONFIG_FILE).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    expert_type = payload["expert_type"]
    if expert_type == "text":
        model = TextExpert(TextExpertConfig(**{key: payload[key] for key in TextExpertConfig.__dataclass_fields__}))
    elif expert_type == "av":
        model = AVExpert(AVExpertConfig(**{key: payload[key] for key in AVExpertConfig.__dataclass_fields__}))
    else:
        raise ValueError(f"Unknown expert_type={expert_type!r}")
    checkpoint = torch.load(path / WEIGHTS_FILE, map_location=device)
    expected = model.state_dict()
    missing = sorted(set(expected).difference(checkpoint))
    mismatched = sorted(
        key for key in expected
        if key in checkpoint and tuple(expected[key].shape) != tuple(checkpoint[key].shape)
    )
    if missing or mismatched:
        raise RuntimeError(
            f"Checkpoint is incompatible with the current expert schema: "
            f"missing={missing}, shape_mismatches={mismatched}"
        )
    model.load_state_dict({key: checkpoint[key] for key in expected})
    calibration_path = path / VARIANCE_CALIBRATION_FILE
    if calibration_path.exists():
        with calibration_path.open("r", encoding="utf-8") as handle:
            model.log_var_shift = float(json.load(handle)["log_var_shift"])
    return model
