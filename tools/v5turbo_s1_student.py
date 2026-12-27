"""Non-autoregressive students for GPT-SoVITS V5 Turbo's VQ semantic codes."""

import math

import torch
from torch import nn
from torch.nn import functional as F


CODEBOOK = 1024
MASK = CODEBOOK
PAD = CODEBOOK + 1
# V5 Japanese phones use the repository's v2 inventory. IDs are retained verbatim.
PHONE_VOCAB = 1024
PHONE_PAD = PHONE_VOCAB


def valid_positions(lengths, width):
    return torch.arange(width, device=lengths.device)[None] < lengths[:, None]


def blend_phone_durations(predicted, phones, prior, weight):
    expected = prior[phones].masked_fill(phones == PHONE_PAD, 0)
    expected *= predicted.sum(dim=-1, keepdim=True) / expected.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return predicted.lerp(expected, weight)


def duration_boundaries(mass, lengths):
    cumulative = mass.cumsum(dim=-1)
    return cumulative / cumulative[:, -1:].clamp_min(1e-6) * lengths[:, None]


def interior_boundaries(phones):
    return F.pad(phones[:, 1:] != PHONE_PAD, (0, 1), value=False)


def warp_duration_targets(codes, durations, predicted, lengths, strength, max_shift):
    """Move phone boundaries and reindex supervision inside each phone's original span."""
    active = durations > 0
    occupied = active.long().cumsum(dim=-1)
    spare = lengths - occupied[:, -1]
    # Reserve one frame for each occupied phone before reallocating its remaining frames.
    original_end = durations.cumsum(dim=-1)
    original_extra = original_end - occupied
    desired_extra = duration_boundaries(predicted.masked_fill(~active, 0), spare)
    warped_extra = original_extra.float().lerp(desired_extra, strength)
    warped_extra = warped_extra.clamp(original_extra - max_shift, original_extra + max_shift).round().long()
    warped_end = occupied + warped_extra
    warped = warped_end.diff(dim=-1, prepend=torch.zeros_like(warped_end[:, :1]))

    slots = torch.arange(codes.shape[1], device=codes.device)[None]
    phone = (slots[..., None] >= warped_end[:, None, :]).sum(-1).clamp_max(durations.shape[1] - 1)
    new_start = (warped_end - warped).gather(1, phone)
    old_start = (original_end - durations).gather(1, phone)
    new_width = warped.gather(1, phone).clamp_min(1)
    old_width = durations.gather(1, phone)
    # Nearest frame to the new slot's center in the original phone; duplicates are intentional.
    source = old_start + ((2 * (slots - new_start) + 1) * old_width) // (2 * new_width)
    valid = slots < lengths[:, None]
    return warped, codes.gather(1, source.masked_fill(~valid, 0)).masked_fill(~valid, PAD)


def attention(q, k, v, valid):
    scores = (q * (q.shape[-1] ** -0.5)) @ k.transpose(-1, -2)
    bias = (1 - valid[:, None, None, :].to(dtype=scores.dtype)) * -10000
    return (scores + bias).softmax(dim=-1) @ v


class TextAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x, text, text_valid):
        batch, frames, width = x.shape
        dim = width // self.heads
        q = self.query(self.norm(x)).reshape(batch, frames, self.heads, dim).transpose(1, 2)
        kv = self.key_value(text).reshape(batch, text.shape[1], 2, self.heads, dim)
        k, v = (part.transpose(1, 2) for part in kv.unbind(2))
        h = attention(q, k, v, text_valid).transpose(1, 2).reshape(batch, frames, width)
        return self.out(h)


class FFTBlock(nn.Module):
    """Bidirectional attention followed by a local temporal feed-forward network."""

    def __init__(self, width, heads, dropout, text_attention=False):
        super().__init__()
        self.heads = heads
        self.norm_attn = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm_ff = nn.LayerNorm(width)
        self.text_attention = TextAttention(width, heads) if text_attention else None
        inner = width * (2 if text_attention else 3)
        self.ff_in = nn.Conv1d(width, inner, 3, padding=1)
        self.ff_out = nn.Conv1d(inner, width, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid, memory=None):
        batch, time, width = x.shape
        head_width = width // self.heads
        q, k, v = self.qkv(self.norm_attn(x)).reshape(batch, time, 3, self.heads, head_width).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        h = attention(q, k, v, valid).transpose(1, 2).reshape(batch, time, width)
        x = x + self.dropout(self.out(h))
        if self.text_attention is not None:
            x = x + self.dropout(self.text_attention(x, *memory))
        h = (self.norm_ff(x) * valid[..., None]).transpose(1, 2)
        h = self.ff_out(F.relu(self.ff_in(h))).transpose(1, 2)
        return (x + self.dropout(h)) * valid[..., None]


class Student(nn.Module):
    def __init__(self, mode, width=192, heads=4, layers=4, dropout=0.10, max_frames=128):
        super().__init__()
        if mode not in ("onepass", "masked", "masked_cross") or width % heads:
            raise ValueError("Use a supported mode with width divisible by heads")
        self.mode = mode
        self.cross = mode == "masked_cross"
        self.max_frames = max_frames
        self.phone_embed = nn.Embedding(PHONE_VOCAB + 1, width, padding_idx=PHONE_PAD)
        self.prompt_embed = nn.Embedding(CODEBOOK + 1, width, padding_idx=CODEBOOK)
        self.prompt_projection = nn.Linear(width, width)
        self.phone_position = nn.Embedding(128, width)
        self.text_blocks = nn.ModuleList(FFTBlock(width, heads, dropout) for _ in range(2))
        self.duration = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))
        nn.init.normal_(self.duration[-1].weight, std=0.01)
        nn.init.constant_(self.duration[-1].bias, 0.0 if self.cross else math.log(2.0))
        self.frame_position = nn.Embedding(max_frames, width)
        self.frame_phase = nn.Linear(2, width)
        self.code_embed = nn.Embedding(CODEBOOK + 2, width, padding_idx=PAD) if mode != "onepass" else None
        self.blocks = nn.ModuleList(FFTBlock(width, heads, dropout, self.cross) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, CODEBOOK))

    def encode(self, phones, prompt):
        valid = phones != PHONE_PAD
        prompt_count = (prompt != CODEBOOK).sum(dim=1, keepdim=True).clamp_min(1)
        style = self.prompt_projection(self.prompt_embed(prompt).sum(dim=1) / prompt_count)
        pos = self.phone_position(torch.arange(phones.shape[1], device=phones.device))
        h = (self.phone_embed(phones) + pos + style[:, None]) * valid[..., None]
        for block in self.text_blocks:
            h = block(h, valid)
        if self.cross:
            phone_count = valid.sum(1).clamp_min(1)
            pooled = h.sum(1) / phone_count[:, None]
            log_duration = phone_count.float().log1p() + self.duration(pooled).squeeze(-1).float()
        else:
            log_duration = self.duration(h).squeeze(-1).float()
        return h, log_duration

    @staticmethod
    def duration_mass(log_duration, phones):
        return torch.expm1(log_duration.clamp(0.04, 4.5)) * (phones != PHONE_PAD)

    def regulate(self, h, durations, lengths, frames):
        """Scale cumulative duration to the requested length and expand phone states."""
        valid = valid_positions(lengths, frames)
        boundaries = duration_boundaries(durations, lengths)
        slot = torch.arange(frames, device=h.device).float()[None] + 0.5
        index = (slot[..., None] >= boundaries[:, None, :]).sum(dim=-1).clamp_max(h.shape[1] - 1)
        frame = h.gather(1, index[..., None].expand(-1, -1, h.shape[-1]))
        end = boundaries.gather(1, index)
        start = F.pad(boundaries, (1, 0)).gather(1, index)
        phase = ((slot - start) / (end - start).clamp_min(1)).clamp(0, 1)
        coordinates = torch.stack((phase, slot / lengths[:, None]), dim=-1)
        pos = self.frame_position(torch.arange(frames, device=h.device))
        return (frame + pos + self.frame_phase(coordinates)) * valid[..., None], valid

    def queries(self, lengths, frames):
        slot = torch.arange(frames, device=lengths.device)
        fraction = (slot[None] + 0.5) / lengths[:, None]
        pos = self.frame_position(slot)
        coordinates = torch.stack((fraction, torch.zeros_like(fraction)), dim=-1)
        valid = valid_positions(lengths, frames)
        return (pos + self.frame_phase(coordinates)) * valid[..., None], valid

    def decode(self, frame, valid, codes=None, memory=None):
        return self.decode_features(self.decoder_input(frame, codes), valid, memory)

    def decoder_input(self, frame, codes):
        return frame if self.code_embed is None else frame + self.code_embed(codes)

    def decode_features(self, h, valid, memory=None):
        for block in self.blocks:
            h = block(h, valid, memory)
        return self.head(h)

    @staticmethod
    def new_mask(valid, lengths):
        schedule = torch.rand(lengths.shape, device=lengths.device)
        mask_ratio = torch.cos(schedule * (math.pi / 2))
        mask_ratio = torch.where(schedule < 0.30, 1.0, mask_ratio)
        counts = (lengths * mask_ratio).ceil().long().clamp_min(1)
        order = torch.rand(valid.shape, device=lengths.device).masked_fill(~valid, 2).argsort(dim=1)
        return (order.argsort(dim=1) < counts[:, None]) & valid

    def loss(self, phones, prompt, codes, durations, lengths, *, boundary_weight=0.0,
             duration_warp_strength=0.0, duration_warp_max_shift=2):
        h, log_duration = self.encode(phones, prompt)
        phone_mask = phones != PHONE_PAD
        memory = None
        if self.cross:
            frame, valid = self.queries(lengths, codes.shape[1])
            memory = (h, phone_mask)
            length_loss = F.smooth_l1_loss(log_duration, lengths.float().log1p())
        else:
            predicted = self.duration_mass(log_duration, phones)
            use_teacher = torch.rand((len(phones), 1), device=phones.device) < 0.50
            alternate = predicted.detach()
            if duration_warp_strength:
                alternate, warped_codes = warp_duration_targets(
                    codes, durations, alternate, lengths, duration_warp_strength, duration_warp_max_shift)
                codes = torch.where(use_teacher, codes, warped_codes)
            mass = torch.where(use_teacher, durations.float(), alternate)
            frame, valid = self.regulate(h, mass, lengths, codes.shape[1])
            phone_loss = F.smooth_l1_loss(log_duration[phone_mask], durations[phone_mask].float().log1p())
            length_loss = F.smooth_l1_loss(predicted.sum(dim=1).log1p(), lengths.float().log1p()) + 0.5 * phone_loss
            if boundary_weight:
                estimated = duration_boundaries(predicted, lengths)
                expected = durations.cumsum(dim=-1)
                errors = F.smooth_l1_loss(estimated, expected.float(), beta=2.0, reduction="none")
                interior = interior_boundaries(phones)
                length_loss = length_loss + boundary_weight * (errors * interior).sum() / interior.sum().clamp_min(1)
        supervise = self.new_mask(valid, lengths) if self.code_embed is not None else valid
        tokens = torch.where(supervise, MASK, codes)
        logits = self.decode(frame, valid, tokens, memory)
        ce = F.cross_entropy(logits.transpose(1, 2), codes.masked_fill(~supervise, PAD), ignore_index=PAD)
        return ce + length_loss, ce

    def predict_durations(self, phones, prompt):
        if self.cross:
            raise ValueError("The cross-attention model predicts utterance length only")
        _, log_duration = self.encode(phones, prompt)
        return self.duration_mass(log_duration, phones)

    def _prepare_inputs(self, phones, prompt, lengths, durations, duration_prior=None, duration_scale=None):
        h, log_duration = self.encode(phones, prompt)
        if self.cross:
            if durations is not None or duration_prior is not None or duration_scale is not None:
                raise ValueError("The cross-attention model has no phone-level duration input")
            if lengths is None:
                lengths = torch.expm1(log_duration.clamp(max=math.log(self.max_frames))).round().long()
                lengths = lengths.clamp(1, self.max_frames - 1)
            frame, valid = self.queries(lengths, int(lengths.max()))
            return frame, valid, lengths, (h, phones != PHONE_PAD)
        mass = self.duration_mass(log_duration, phones) if durations is None else durations.float()
        if duration_prior is not None:
            mass = blend_phone_durations(mass, phones, *duration_prior)
        if duration_scale is not None:
            if not math.isfinite(duration_scale) or duration_scale <= 0 or lengths is not None:
                raise ValueError("Duration scaling requires a positive finite scale and predicted total length")
            mass = mass * duration_scale
            totals = mass.sum(dim=1).round()
            if not torch.isfinite(totals).all():
                raise ValueError(f"Scaled S1 length is non-finite; use a smaller scale and respect the {self.max_frames - 1}-code limit")
            if (totals >= self.max_frames).any():
                raise ValueError(f"Scaled S1 length {totals.max().item():g} exceeds {self.max_frames - 1} codes; split at punctuation")
            lengths = totals.long().clamp_min(1)
        if lengths is None:
            lengths = mass.sum(dim=1).round().long().clamp(1, self.max_frames - 1)
        frames = int(lengths.max())
        frame, valid = self.regulate(h, mass, lengths, frames)
        return frame, valid, lengths, None

    def prepare(self, phones, prompt, lengths=None, durations=None):
        return self._prepare_inputs(phones, prompt, lengths, durations)[:3]

    def generate(self, phones, prompt, steps=4, lengths=None, decoder=None, durations=None, duration_prior=None,
                 duration_scale=None):
        frame, valid, lengths, memory = self._prepare_inputs(phones, prompt, lengths, durations, duration_prior, duration_scale)
        if self.mode == "onepass":
            decode = self.decode if decoder is None else decoder
            return decode(frame, valid, None).argmax(-1).masked_fill(~valid, PAD), lengths
        if steps < 1:
            raise ValueError("Masked generation requires at least one round")
        codes = torch.full_like(valid, MASK, dtype=torch.long).masked_fill(~valid, PAD)
        for i in range(steps):
            if decoder is None:
                logits = self.decode(frame, valid, codes, memory)
            elif memory is None:
                logits = decoder(frame, valid, codes)
            else:
                logits = decoder(frame, valid, codes, memory)
            logits = logits.float()
            confidence, proposal = logits.softmax(-1).max(-1)
            active = codes == MASK
            if i == steps - 1:
                codes = torch.where(active, proposal, codes)
            else:
                remaining = (lengths * math.cos((i + 1) / steps * math.pi / 2)).floor().long()
                rank = confidence.masked_fill(~active, 2).argsort(dim=1).argsort(dim=1)
                codes = torch.where(active & (rank >= remaining[:, None]), proposal, codes)
        return codes, lengths
