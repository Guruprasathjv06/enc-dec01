"""Model lifecycle, validation, inference, and attention extraction service."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from backend.app.core.config import settings
from transformer.model import MultilingualTransliterationTransformer, TransformerConfig
from transformer.tokenizer import CharTokenizer
from training.config import LANGUAGE_REGISTRY

REQUIRED_ARTIFACTS = [
    "multilingual_transformer.pt",
    "vocab.json",
    "model_config.json",
    "languages.json",
    "evaluation.json",
    "model_manifest.json",
]


class ModelService:
    """Singleton service holding the loaded multilingual Transformer and metadata."""

    def __init__(self, export_dir: Optional[Path] = None) -> None:
        self.export_dir = export_dir or settings.MODEL_EXPORT_DIR
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[MultilingualTransliterationTransformer] = None
        self.tokenizer: Optional[CharTokenizer] = None
        self.model_config: Dict[str, Any] = {}
        self.languages: List[Dict[str, Any]] = []
        self.evaluation: Dict[str, Any] = {}
        self.manifest: Dict[str, Any] = {}
        self.missing_artifacts: List[str] = []
        self.load_error: Optional[str] = None
        self.loaded: bool = False

    def load(self) -> None:
        self.missing_artifacts = [
            name for name in REQUIRED_ARTIFACTS if not (self.export_dir / name).exists()
        ]
        if self.missing_artifacts:
            self.loaded = False
            self.model = None
            self.tokenizer = None
            self.load_error = (
                "Required model artifacts are missing: " + ", ".join(self.missing_artifacts)
            )
            self._load_fallback_metadata()
            return

        try:
            self.tokenizer = CharTokenizer.load(self.export_dir / "vocab.json")
            self.model_config = json.loads(
                (self.export_dir / "model_config.json").read_text(encoding="utf-8")
            )
            t_cfg = TransformerConfig(**self.model_config["transformer"])
            if t_cfg.vocab_size != self.tokenizer.vocab_size:
                raise ValueError(
                    f"Vocab size mismatch: vocab={self.tokenizer.vocab_size}, config={t_cfg.vocab_size}"
                )

            model = MultilingualTransliterationTransformer(t_cfg)
            state_dict = torch.load(
                self.export_dir / "multilingual_transformer.pt",
                map_location=self.device,
                weights_only=True,
            )
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            self.model = model

            self.languages = json.loads(
                (self.export_dir / "languages.json").read_text(encoding="utf-8")
            )
            self.evaluation = json.loads(
                (self.export_dir / "evaluation.json").read_text(encoding="utf-8")
            )
            self.manifest = json.loads(
                (self.export_dir / "model_manifest.json").read_text(encoding="utf-8")
            )
            self.loaded = True
            self.load_error = None
        except Exception as exc:
            self.loaded = False
            self.model = None
            self.load_error = f"Failed to load model artifacts: {exc}"
            self._load_fallback_metadata()

    def _load_fallback_metadata(self) -> None:
        self.languages = [
            {
                "code": spec.code,
                "name": spec.name,
                "native_name": spec.native_name,
                "script": spec.script,
                "aksharantar_key": spec.aksharantar_key,
                "sample_roman": spec.sample_roman,
                "dataset_available": False,
                "trained": False,
                "operational": False,
                "status": "MODEL NOT TRAINED / INTEGRATED",
                "evaluation": None,
            }
            for spec in LANGUAGE_REGISTRY
        ]
        self.model_config = {}
        self.evaluation = {}
        self.manifest = {
            "status": "MODEL NOT TRAINED / INTEGRATED",
            "version": None,
            "operational_languages": [],
        }

    @property
    def model_status(self) -> str:
        if self.loaded and self.operational_languages:
            return "MODEL READY"
        return "MODEL NOT TRAINED / INTEGRATED"

    @property
    def operational_languages(self) -> List[str]:
        return [lang["code"] for lang in self.languages if lang.get("operational")]

    def get_language_entry(self, code: str) -> Optional[Dict[str, Any]]:
        norm = code.strip().lower()
        for entry in self.languages:
            if entry["code"] == norm:
                return entry
        return None

    def _decode_single_word(
        self,
        word: str,
        target_language: str,
        decoding: str,
        beam_width: int,
    ) -> str:
        assert self.model is not None and self.tokenizer is not None
        max_len = min(
            settings.MAX_OUTPUT_LENGTH,
            self.model.config.max_seq_len,
        )
        src_ids = self.tokenizer.encode_source(word, target_language, max_len=max_len)
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        start_id = self.tokenizer.get_lang_token_id(target_language)

        if decoding == "beam_search":
            gen_ids, _ = self.model.beam_search_decode(
                src_tensor,
                start_token_id=start_id,
                eos_token_id=self.tokenizer.eos_id,
                beam_width=beam_width,
                max_len=max_len,
            )
        else:
            gen_ids, _ = self.model.greedy_decode(
                src_tensor,
                start_token_id=start_id,
                eos_token_id=self.tokenizer.eos_id,
                max_len=max_len,
            )
        return self.tokenizer.decode(gen_ids[0].tolist(), skip_special=True)

    def transliterate(
        self,
        text: str,
        target_language: str,
        decoding: str = "beam_search",
        beam_width: int = 4,
    ) -> Dict[str, Any]:
        if not self.loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        lang_entry = self.get_language_entry(target_language)
        if lang_entry is None:
            raise ValueError(f"Unsupported language code: '{target_language}'.")
        if not lang_entry.get("operational"):
            raise ValueError(
                f"Language '{lang_entry['name']}' ({target_language}) is not operational "
                f"(status: {lang_entry.get('status')})."
            )

        t0 = time.perf_counter()
        words = text.strip().split()
        if len(words) <= 1:
            output = self._decode_single_word(text, target_language, decoding, beam_width)
        else:
            decoded_words = [
                self._decode_single_word(w, target_language, decoding, beam_width)
                for w in words
            ]
            output = " ".join(decoded_words)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "input": text,
            "target_language": target_language,
            "target_language_name": lang_entry["name"],
            "native_script": lang_entry["script"],
            "output": output,
            "inference_time_ms": elapsed_ms,
            "model_version": str(self.manifest.get("version", "1.0.0")),
            "decoding": decoding,
            "beam_width": beam_width,
        }

    def inspect_attention(
        self,
        text: str,
        target_language: str,
        decoding: str = "greedy",
        beam_width: int = 4,
    ) -> Dict[str, Any]:
        if not self.loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        lang_entry = self.get_language_entry(target_language)
        if lang_entry is None or not lang_entry.get("operational"):
            raise ValueError(f"Language '{target_language}' is not operational.")

        max_len = min(settings.MAX_OUTPUT_LENGTH, self.model.config.max_seq_len)
        src_ids = self.tokenizer.encode_source(text, target_language, max_len=max_len)
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        start_id = self.tokenizer.get_lang_token_id(target_language)

        t0 = time.perf_counter()
        trace = self.model.inspect_inference(
            src_tensor,
            start_token_id=start_id,
            eos_token_id=self.tokenizer.eos_id,
            decoding=decoding,
            beam_width=beam_width,
            max_len=max_len,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        gen_ids = trace["generated_ids"][0].tolist()
        tgt_in_ids = trace["tgt_input_ids"][0].tolist()
        output_text = self.tokenizer.decode(gen_ids, skip_special=True)

        source_tokens = self.tokenizer.ids_to_tokens(src_ids)
        target_input_tokens = self.tokenizer.ids_to_tokens(tgt_in_ids)
        target_output_tokens = self.tokenizer.ids_to_tokens(gen_ids[1:])

        def _tensor_to_nested(tensors: List[torch.Tensor]) -> List[List[List[List[float]]]]:
            # Each tensor is [1, num_heads, q_len, k_len]
            return [
                [
                    [[round(float(v), 5) for v in row] for row in head]
                    for head in layer[0].detach().cpu().tolist()
                ]
                for layer in tensors
            ]

        enc_inter = trace["encoder_intermediates"] or {}
        dec_inter = trace["decoder_intermediates"] or {}

        tok_emb = enc_inter.get("token_embeddings")
        pos_enc = enc_inter.get("positional_encoding")
        enc_out = enc_inter.get("encoder_output")

        emb_norms = (
            [round(float(v), 4) for v in torch.norm(tok_emb[0], dim=-1).detach().cpu().tolist()]
            if tok_emb is not None
            else []
        )
        enc_out_norms = (
            [round(float(v), 4) for v in torch.norm(enc_out[0], dim=-1).detach().cpu().tolist()]
            if enc_out is not None
            else []
        )
        pos_preview = (
            [
                [round(float(v), 4) for v in row[:16]]
                for row in pos_enc.detach().cpu().tolist()
            ]
            if pos_enc is not None
            else []
        )
        emb_preview = (
            [
                [round(float(v), 4) for v in row[:16]]
                for row in tok_emb[0].detach().cpu().tolist()
            ]
            if tok_emb is not None
            else []
        )

        # Format step-by-step autoregressive candidates with readable tokens
        step_trace = []
        for step in trace["step_trace"]:
            step_trace.append(
                {
                    "step": step["step"],
                    "token": self.tokenizer.id_to_token.get(step["token_id"], "<unk>"),
                    "probability": round(step["probability"], 4),
                    "top_candidates": [
                        {
                            "token": self.tokenizer.id_to_token.get(c["token_id"], "<unk>"),
                            "probability": round(c["probability"], 4),
                        }
                        for c in step["top_candidates"]
                    ],
                }
            )

        beam_candidates = [
            {
                "rank": b["rank"],
                "score": b["score"],
                "text": self.tokenizer.decode(b["token_ids"], skip_special=True),
                "tokens": self.tokenizer.ids_to_tokens(b["token_ids"]),
            }
            for b in trace.get("beam_candidates", [])
        ]

        # Causal mask preview
        tgt_mask = trace.get("tgt_mask")
        causal_mask_matrix = (
            [[bool(cell) for cell in row] for row in tgt_mask[0, 0].detach().cpu().tolist()]
            if tgt_mask is not None
            else []
        )

        return {
            "input": text,
            "target_language": target_language,
            "target_language_name": lang_entry["name"],
            "output": output_text,
            "decoding": decoding,
            "inference_time_ms": elapsed_ms,
            "source_tokens": source_tokens,
            "target_input_tokens": target_input_tokens,
            "target_output_tokens": target_output_tokens,
            "num_encoder_layers": self.model.config.num_encoder_layers,
            "num_decoder_layers": self.model.config.num_decoder_layers,
            "num_heads": self.model.config.num_heads,
            "d_model": self.model.config.d_model,
            "encoder_attentions": _tensor_to_nested(trace["encoder_attentions"]),
            "decoder_self_attentions": _tensor_to_nested(trace["decoder_self_attentions"]),
            "decoder_cross_attentions": _tensor_to_nested(trace["decoder_cross_attentions"]),
            "encoder_embedding_norms": emb_norms,
            "encoder_output_norms": enc_out_norms,
            "encoder_embeddings_preview": emb_preview,
            "positional_encoding_preview": pos_preview,
            "causal_mask": causal_mask_matrix,
            "step_trace": step_trace,
            "beam_candidates": beam_candidates,
            "decoder_layer_count": len(dec_inter.get("layer_outputs", [])),
        }


model_service = ModelService()
