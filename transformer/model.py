"""Complete Multilingual Encoder-Decoder Transformer for Transliteration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from transformer.decoder import TransformerDecoder
from transformer.embeddings import TokenEmbedding
from transformer.encoder import TransformerEncoder
from transformer.masks import create_src_padding_mask, create_tgt_mask


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int = 128
    num_heads: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.1
    max_seq_len: int = 64
    pad_idx: int = 0
    share_embeddings: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MultilingualTransliterationTransformer(nn.Module):
    """Shared multilingual Encoder-Decoder Transformer built from scratch in PyTorch."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config

        if config.share_embeddings:
            shared_emb = TokenEmbedding(
                vocab_size=config.vocab_size,
                d_model=config.d_model,
                pad_idx=config.pad_idx,
            )
            enc_emb = shared_emb
            dec_emb = shared_emb
        else:
            enc_emb = None
            dec_emb = None

        self.encoder = TransformerEncoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_encoder_layers,
            d_ff=config.d_ff,
            max_len=config.max_seq_len,
            dropout=config.dropout,
            pad_idx=config.pad_idx,
            shared_embedding=enc_emb,
        )
        self.decoder = TransformerDecoder(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_decoder_layers,
            d_ff=config.d_ff,
            max_len=config.max_seq_len,
            dropout=config.dropout,
            pad_idx=config.pad_idx,
            shared_embedding=dec_emb,
        )

    def encode(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        return_attentions: bool = False,
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Optional[Dict[str, Any]]]:
        if src_mask is None:
            src_mask = create_src_padding_mask(src, pad_idx=self.config.pad_idx)
        return self.encoder(
            src,
            src_mask=src_mask,
            return_attentions=return_attentions,
            return_intermediates=return_intermediates,
        )

    def decode(
        self,
        tgt_input: torch.Tensor,
        enc_output: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        return_attentions: bool = False,
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], Optional[Dict[str, Any]]]:
        if tgt_mask is None:
            tgt_mask = create_tgt_mask(tgt_input, pad_idx=self.config.pad_idx)
        return self.decoder(
            tgt_input,
            enc_output=enc_output,
            tgt_mask=tgt_mask,
            src_mask=src_mask,
            return_attentions=return_attentions,
            return_intermediates=return_intermediates,
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt_input: torch.Tensor,
        return_attentions: bool = False,
        return_intermediates: bool = False,
    ) -> Dict[str, Any]:
        src_mask = create_src_padding_mask(src, pad_idx=self.config.pad_idx)
        tgt_mask = create_tgt_mask(tgt_input, pad_idx=self.config.pad_idx)

        enc_output, enc_attns, enc_inter = self.encode(
            src,
            src_mask=src_mask,
            return_attentions=return_attentions,
            return_intermediates=return_intermediates,
        )
        logits, dec_self_attns, dec_cross_attns, dec_inter = self.decode(
            tgt_input,
            enc_output=enc_output,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            return_attentions=return_attentions,
            return_intermediates=return_intermediates,
        )

        result: Dict[str, Any] = {"logits": logits}
        if return_attentions:
            result["encoder_attentions"] = enc_attns
            result["decoder_self_attentions"] = dec_self_attns
            result["decoder_cross_attentions"] = dec_cross_attns
        if return_intermediates:
            result["encoder_intermediates"] = enc_inter
            result["decoder_intermediates"] = dec_inter
            result["src_mask"] = src_mask
            result["tgt_mask"] = tgt_mask
        return result

    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        start_token_id: int,
        eos_token_id: int,
        max_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Autoregressive greedy decoding for batch size >= 1 (step trace for batch=1)."""
        self.eval()
        max_len = min(max_len or self.config.max_seq_len, self.config.max_seq_len)
        batch_size = src.size(0)
        device = src.device

        src_mask = create_src_padding_mask(src, pad_idx=self.config.pad_idx)
        enc_output, _, _ = self.encode(src, src_mask=src_mask)

        generated = torch.full(
            (batch_size, 1), start_token_id, dtype=torch.long, device=device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        steps: List[Dict[str, Any]] = []

        for step in range(max_len - 1):
            tgt_mask = create_tgt_mask(generated, pad_idx=self.config.pad_idx)
            logits, _, _, _ = self.decode(
                generated, enc_output=enc_output, src_mask=src_mask, tgt_mask=tgt_mask
            )
            next_logits = logits[:, -1, :]
            # Prevent degenerate infinite character repetition loops (max 3 identical consecutive chars)
            if generated.size(1) >= 3:
                for b_idx in range(batch_size):
                    last3 = generated[b_idx, -3:]
                    if last3[0] == last3[1] == last3[2]:
                        next_logits[b_idx, int(last3[0].item())] = -1e9
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.argmax(probs, dim=-1)

            if batch_size == 1:
                top_probs, top_ids = torch.topk(probs[0], k=min(5, probs.size(-1)))
                steps.append(
                    {
                        "step": step + 1,
                        "token_id": int(next_token[0].item()),
                        "probability": float(probs[0, next_token[0]].item()),
                        "top_candidates": [
                            {"token_id": int(tid.item()), "probability": float(tp.item())}
                            for tid, tp in zip(top_ids, top_probs)
                        ],
                    }
                )

            next_token = torch.where(
                finished, torch.full_like(next_token, self.config.pad_idx), next_token
            )
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            finished = finished | (next_token == eos_token_id)
            if torch.all(finished):
                break

        return generated, steps

    @torch.no_grad()
    def beam_search_decode(
        self,
        src: torch.Tensor,
        start_token_id: int,
        eos_token_id: int,
        beam_width: int = 4,
        max_len: Optional[int] = None,
        length_penalty: float = 0.6,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Beam search decoding for single example [1, src_len] (or iterates per row)."""
        self.eval()
        max_len = min(max_len or self.config.max_seq_len, self.config.max_seq_len)
        batch_size = src.size(0)
        if batch_size > 1:
            outputs: List[torch.Tensor] = []
            max_out_len = 0
            for i in range(batch_size):
                seq, _ = self.beam_search_decode(
                    src[i : i + 1],
                    start_token_id=start_token_id,
                    eos_token_id=eos_token_id,
                    beam_width=beam_width,
                    max_len=max_len,
                    length_penalty=length_penalty,
                )
                outputs.append(seq[0])
                max_out_len = max(max_out_len, seq.size(1))
            padded = torch.full(
                (batch_size, max_out_len),
                self.config.pad_idx,
                dtype=torch.long,
                device=src.device,
            )
            for i, seq in enumerate(outputs):
                padded[i, : seq.size(0)] = seq
            return padded, []

        device = src.device
        src_mask = create_src_padding_mask(src, pad_idx=self.config.pad_idx)
        enc_output, _, _ = self.encode(src, src_mask=src_mask)

        # Beam entries: (score, sequence_tensor [1, cur_len], finished)
        beams: List[Tuple[float, torch.Tensor, bool]] = [
            (0.0, torch.tensor([[start_token_id]], dtype=torch.long, device=device), False)
        ]
        completed: List[Tuple[float, torch.Tensor]] = []

        for _ in range(max_len - 1):
            new_beams: List[Tuple[float, torch.Tensor, bool]] = []
            for score, seq, is_done in beams:
                if is_done:
                    completed.append((score, seq))
                    continue

                tgt_mask = create_tgt_mask(seq, pad_idx=self.config.pad_idx)
                logits, _, _, _ = self.decode(
                    seq, enc_output=enc_output, src_mask=src_mask, tgt_mask=tgt_mask
                )
                log_probs = torch.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)
                if seq.size(1) >= 3 and seq[0, -1] == seq[0, -2] == seq[0, -3]:
                    log_probs = log_probs.clone()
                    log_probs[int(seq[0, -1].item())] = -1e9
                top_log_probs, top_ids = torch.topk(log_probs, k=min(beam_width, log_probs.size(0)))

                for lp, tid in zip(top_log_probs, top_ids):
                    tid_int = int(tid.item())
                    if tid_int == self.config.pad_idx:
                        continue
                    next_seq = torch.cat(
                        [seq, torch.tensor([[tid_int]], dtype=torch.long, device=device)],
                        dim=1,
                    )
                    next_score = score + float(lp.item())
                    done = tid_int == eos_token_id
                    if done:
                        norm_score = next_score / (((next_seq.size(1) - 1) ** length_penalty) or 1.0)
                        completed.append((norm_score, next_seq))
                    else:
                        new_beams.append((next_score, next_seq, False))

            if not new_beams:
                break
            new_beams.sort(key=lambda item: item[0], reverse=True)
            beams = new_beams[:beam_width]

        if not completed:
            completed = [
                (score / (((seq.size(1) - 1) ** length_penalty) or 1.0), seq)
                for score, seq, _ in beams
            ]

        completed.sort(key=lambda item: item[0], reverse=True)
        best_seq = completed[0][1]
        beam_summary = [
            {
                "rank": idx + 1,
                "score": round(float(sc), 4),
                "token_ids": [int(t) for t in sq[0].tolist()],
            }
            for idx, (sc, sq) in enumerate(completed[:beam_width])
        ]
        return best_seq, beam_summary

    @torch.no_grad()
    def inspect_inference(
        self,
        src: torch.Tensor,
        start_token_id: int,
        eos_token_id: int,
        decoding: str = "greedy",
        beam_width: int = 4,
        max_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run inference and capture genuine attention weights and intermediate representations."""
        self.eval()
        if decoding == "beam_search":
            generated, decode_trace = self.beam_search_decode(
                src,
                start_token_id=start_token_id,
                eos_token_id=eos_token_id,
                beam_width=beam_width,
                max_len=max_len,
            )
            # Also collect step trace via greedy for per-step probability inspection if needed
            _, step_trace = self.greedy_decode(
                src, start_token_id=start_token_id, eos_token_id=eos_token_id, max_len=max_len
            )
        else:
            generated, step_trace = self.greedy_decode(
                src, start_token_id=start_token_id, eos_token_id=eos_token_id, max_len=max_len
            )
            decode_trace = []

        # Run a teacher-forced pass over the generated sequence [0..N-1] to extract exact
        # encoder self-attention, decoder masked self-attention, cross-attention, and intermediates.
        tgt_input = generated[:, :-1] if generated.size(1) > 1 else generated
        full_trace = self.forward(
            src,
            tgt_input,
            return_attentions=True,
            return_intermediates=True,
        )

        return {
            "generated_ids": generated,
            "tgt_input_ids": tgt_input,
            "logits": full_trace["logits"],
            "encoder_attentions": full_trace["encoder_attentions"],
            "decoder_self_attentions": full_trace["decoder_self_attentions"],
            "decoder_cross_attentions": full_trace["decoder_cross_attentions"],
            "encoder_intermediates": full_trace["encoder_intermediates"],
            "decoder_intermediates": full_trace["decoder_intermediates"],
            "src_mask": full_trace["src_mask"],
            "tgt_mask": full_trace["tgt_mask"],
            "step_trace": step_trace,
            "beam_candidates": decode_trace,
        }

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
