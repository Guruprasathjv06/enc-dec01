"""Shared multilingual character-level tokenizer with language conditioning."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional


class CharTokenizer:
    """Character-level tokenizer with special tokens and per-language target tokens."""

    PAD_TOKEN = "<pad>"
    SOS_TOKEN = "<sos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"

    SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

    def __init__(
        self,
        token_to_id: Optional[Dict[str, int]] = None,
        language_tokens: Optional[Dict[str, str]] = None,
    ) -> None:
        self.token_to_id: Dict[str, int] = token_to_id or {
            tok: idx for idx, tok in enumerate(self.SPECIAL_TOKENS)
        }
        self.id_to_token: Dict[int, str] = {
            idx: tok for tok, idx in self.token_to_id.items()
        }
        self.language_tokens: Dict[str, str] = language_tokens or {}

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.PAD_TOKEN]

    @property
    def sos_id(self) -> int:
        return self.token_to_id[self.SOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[self.EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @staticmethod
    def lang_token_for(lang_code: str) -> str:
        return f"<lang:{lang_code.lower().strip()}>"

    @staticmethod
    def normalize_roman(text: str) -> str:
        text = unicodedata.normalize("NFC", text or "")
        return " ".join(text.strip().lower().split())

    @staticmethod
    def normalize_native(text: str) -> str:
        text = unicodedata.normalize("NFC", text or "")
        return " ".join(text.strip().split())

    def add_language(self, lang_code: str) -> str:
        code = lang_code.lower().strip()
        tok = self.lang_token_for(code)
        self.language_tokens[code] = tok
        if tok not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok
        return tok

    def add_token(self, token: str) -> int:
        if token not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
        return self.token_to_id[token]

    def fit(
        self,
        source_texts: Iterable[str],
        target_texts: Iterable[str],
        language_codes: Iterable[str],
        min_freq: int = 1,
    ) -> "CharTokenizer":
        counts: Dict[str, int] = {}
        for code in sorted(set(language_codes)):
            self.add_language(code)

        for src in source_texts:
            for ch in self.normalize_roman(src):
                counts[ch] = counts.get(ch, 0) + 1

        for tgt in target_texts:
            for ch in self.normalize_native(tgt):
                counts[ch] = counts.get(ch, 0) + 1

        for ch in sorted(counts.keys()):
            if counts[ch] >= min_freq:
                self.add_token(ch)
        return self

    def get_lang_token_id(self, lang_code: str) -> int:
        code = lang_code.lower().strip()
        tok = self.language_tokens.get(code, self.lang_token_for(code))
        return self.token_to_id.get(tok, self.sos_id)

    def encode_source(self, text: str, lang_code: str, max_len: int = 64) -> List[int]:
        """Encode Romanized text as [<lang:XX>, c1, c2, ..., <eos>]."""
        norm = self.normalize_roman(text)
        lang_id = self.get_lang_token_id(lang_code)
        chars = [self.token_to_id.get(ch, self.unk_id) for ch in norm]
        # Reserve 2 positions for lang_id and eos_id
        chars = chars[: max(0, max_len - 2)]
        return [lang_id] + chars + [self.eos_id]

    def encode_target(self, text: str, lang_code: str, max_len: int = 64) -> List[int]:
        """Encode native-script text as [<lang:XX>, y1, y2, ..., <eos>] for teacher forcing."""
        norm = self.normalize_native(text)
        lang_id = self.get_lang_token_id(lang_code)
        chars = [self.token_to_id.get(ch, self.unk_id) for ch in norm]
        chars = chars[: max(0, max_len - 2)]
        return [lang_id] + chars + [self.eos_id]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        special_ids = {self.pad_id, self.sos_id, self.eos_id}
        lang_tok_set = set(self.language_tokens.values())
        chars: List[str] = []
        for idx in ids:
            idx = int(idx)
            if idx == self.eos_id and skip_special:
                break
            tok = self.id_to_token.get(idx, self.UNK_TOKEN)
            if skip_special:
                if idx in special_ids or tok in lang_tok_set:
                    continue
                if tok == self.UNK_TOKEN:
                    continue
            chars.append(tok)
        return unicodedata.normalize("NFC", "".join(chars))

    def ids_to_tokens(self, ids: Iterable[int]) -> List[str]:
        return [self.id_to_token.get(int(idx), self.UNK_TOKEN) for idx in ids]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0",
            "special_tokens": self.SPECIAL_TOKENS,
            "language_tokens": self.language_tokens,
            "token_to_id": self.token_to_id,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            token_to_id={str(k): int(v) for k, v in payload["token_to_id"].items()},
            language_tokens={str(k): str(v) for k, v in payload.get("language_tokens", {}).items()},
        )
