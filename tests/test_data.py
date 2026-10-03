"""Unit tests for Phase 4: OASST1 rank-0 tree extraction, target-only masking, and collator."""

from __future__ import annotations

from pathlib import Path

import torch

from qlora.data import (
    IGNORE_INDEX,
    LengthGroupedBatchSampler,
    OASST1Dataset,
    QLoRACollator,
    export_conversations_to_jsonl,
    extract_top_ranked_conversations,
    format_conversation_tokens,
)


class _DummyTokenizer:
    """Minimal deterministic whitespace/char tokenizer for unit testing masking without downloads."""

    pad_token_id = 0

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens: list[int] = []
        for piece in text.replace("\n", " <nl> ").split(" "):
            if not piece:
                continue
            if piece not in self._vocab:
                self._vocab[piece] = len(self._vocab)
            tokens.append(self._vocab[piece])
        return tokens


def _make_sample_oasst_rows() -> list[dict]:
    """Synthetic OASST1 tree with multiple ranked replies, deleted nodes, and multi-turn branch."""
    return [
        # Root 1 (en): prompter -> two assistant replies (rank 0 and rank 1)
        {"message_id": "m1", "parent_id": None, "role": "prompter", "text": "What is QLoRA?", "rank": None, "lang": "en", "deleted": False},
        {"message_id": "m2_bad", "parent_id": "m1", "role": "assistant", "text": "Low-ranked answer.", "rank": 1, "lang": "en", "deleted": False},
        {"message_id": "m2_best", "parent_id": "m1", "role": "assistant", "text": "Quantized LoRA using NF4.", "rank": 0, "lang": "en", "deleted": False},
        # Follow-up turn under best assistant reply
        {"message_id": "m3", "parent_id": "m2_best", "role": "prompter", "text": "How many bits?", "rank": 0, "lang": "en", "deleted": False},
        {"message_id": "m4_best", "parent_id": "m3", "role": "assistant", "text": "4-bit NormalFloat plus DQ.", "rank": 0, "lang": "en", "deleted": False},
        {"message_id": "m4_bad", "parent_id": "m3", "role": "assistant", "text": "16 bits.", "rank": 2, "lang": "en", "deleted": False},
        # Root 2 (en): deleted assistant rank 0 -> should not produce a conversation
        {"message_id": "d1", "parent_id": None, "role": "prompter", "text": "Deleted thread", "rank": None, "lang": "en", "deleted": False},
        {"message_id": "d2", "parent_id": "d1", "role": "assistant", "text": "Removed", "rank": 0, "lang": "en", "deleted": True},
        # Root 3 (fr): non-English tree
        {"message_id": "f1", "parent_id": None, "role": "prompter", "text": "Bonjour", "rank": None, "lang": "fr", "deleted": False},
        {"message_id": "f2", "parent_id": "f1", "role": "assistant", "text": "Salut!", "rank": 0, "lang": "fr", "deleted": False},
    ]


class TestOASST1TreeExtraction:
    def test_extracts_strictly_rank_zero_multi_turn_path(self) -> None:
        rows = _make_sample_oasst_rows()
        convs_en = extract_top_ranked_conversations(rows, lang="en")

        assert len(convs_en) == 1
        conv = convs_en[0]
        assert len(conv) == 4
        assert conv[0] == {"role": "user", "content": "What is QLoRA?"}
        assert conv[1] == {"role": "assistant", "content": "Quantized LoRA using NF4."}
        assert conv[2] == {"role": "user", "content": "How many bits?"}
        assert conv[3] == {"role": "assistant", "content": "4-bit NormalFloat plus DQ."}

    def test_language_filter_and_multilingual_mode(self) -> None:
        rows = _make_sample_oasst_rows()
        convs_all = extract_top_ranked_conversations(rows, lang=None)
        assert len(convs_all) == 2

        convs_fr = extract_top_ranked_conversations(rows, lang="fr")
        assert len(convs_fr) == 1
        assert convs_fr[0][1]["content"] == "Salut!"


class TestTargetOnlyMaskingAndCollator:
    def test_target_only_masking_hides_prompt_and_header(self) -> None:
        tok = _DummyTokenizer()
        conv = [
            {"role": "user", "content": "Explain NF4"},
            {"role": "assistant", "content": "Optimal normal quantiles"},
        ]

        masked = format_conversation_tokens(conv, tok, max_length=128, train_on_source=False)
        unmasked = format_conversation_tokens(conv, tok, max_length=128, train_on_source=True)

        assert masked["input_ids"] == unmasked["input_ids"]
        assert all(lbl != IGNORE_INDEX for lbl in unmasked["labels"])

        user_and_header_len = len(tok.encode("<|im_start|>user\nExplain NF4<|im_end|>\n")) + len(
            tok.encode("<|im_start|>assistant\n")
        )
        # All prompt + assistant header tokens must be masked with -100
        assert masked["labels"][:user_and_header_len] == [IGNORE_INDEX] * user_and_header_len
        # All assistant target tokens must equal input_ids
        assert masked["labels"][user_and_header_len:] == masked["input_ids"][user_and_header_len:]
        assert len(masked["labels"][user_and_header_len:]) > 0

    def test_collator_dynamic_padding_and_ignore_index(self) -> None:
        tok = _DummyTokenizer()
        convs = [
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there"}],
            [
                {"role": "user", "content": "Longer prompt with more tokens here"},
                {"role": "assistant", "content": "A significantly longer assistant answer"},
            ],
        ]
        ds = OASST1Dataset(convs, tok, max_length=64, train_on_source=False)
        collator = QLoRACollator(pad_token_id=0, pad_to_multiple_of=8)
        batch = collator([ds[0], ds[1]])

        assert batch["input_ids"].shape[0] == 2
        assert batch["input_ids"].shape[1] % 8 == 0
        seq_len = batch["input_ids"].shape[1]

        # Padded positions in shorter sequence must have pad_token_id, mask=0, label=-100
        orig_len0 = len(ds[0]["input_ids"])
        assert torch.all(batch["input_ids"][0, orig_len0:] == 0)
        assert torch.all(batch["attention_mask"][0, orig_len0:] == 0)
        assert torch.all(batch["labels"][0, orig_len0:] == IGNORE_INDEX)
        assert batch["attention_mask"][0, :orig_len0].sum().item() == orig_len0
        assert batch["labels"].shape == (2, seq_len)

    def test_length_grouped_batch_sampler_covers_all_indices(self) -> None:
        lengths = [10, 500, 12, 480, 15, 490, 200, 210, 205, 11]
        sampler = LengthGroupedBatchSampler(lengths, batch_size=3, mega_batch_mult=4, seed=42)
        batches = list(sampler)
        flat = [idx for b in batches for idx in b]
        assert sorted(flat) == list(range(len(lengths)))

        # Verify grouping reduces average within-batch length spread compared to max spread
        avg_spread = sum(max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches) / len(batches)
        assert avg_spread < 250.0

    def test_export_conversations_to_jsonl(self, tmp_path: Path) -> None:
        convs = extract_top_ranked_conversations(_make_sample_oasst_rows(), lang="en")
        out_path = export_conversations_to_jsonl(convs, tmp_path / "train.jsonl")
        lines = out_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert "Quantized LoRA using NF4." in lines[0]
