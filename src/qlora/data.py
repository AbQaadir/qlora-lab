"""OpenAssistant (OASST1) Guanaco conversation tree loader and target-only masking.

Implements Section 5.1, Appendix B.1 (Guanaco preprocessing), Appendix B.2
(`group_by_length` batching), and Appendix B.3 (Table 10: `train_on_source=False`
target-only loss masking) of:
    Dettmers et al. (2023), "QLoRA: Efficient Finetuning of Quantized LLMs"
    https://arxiv.org/abs/2305.14314
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from torch.utils.data import Dataset, Sampler

IGNORE_INDEX = -100

Message = dict[str, str]
Conversation = list[Message]


def extract_top_ranked_conversations(
    rows: Iterable[dict[str, Any]],
    lang: str | None = None,
    max_turns: int | None = None,
) -> list[Conversation]:
    """Reconstruct OASST1 message trees and extract top-ranked (`rank == 0`) reply paths.

    Follows the Guanaco preprocessing recipe (Section 5.1 / Appendix B.1):
      - Drops deleted messages.
      - Builds parent -> children adjacency lists per conversation tree.
      - Starting from each root prompter message (`parent_id is None`), selects ONLY
        the highest-ranked assistant reply (`rank == 0`) at every assistant turn.
      - For multi-turn trees, recursively follows prompter follow-ups (and again picks
        only their `rank == 0` assistant reply), emitting complete leaf conversations
        that always alternate `user -> assistant` and end on an `assistant` turn.

    Args:
        rows: Iterable of OASST1 row dicts (`message_id`, `parent_id`, `role`, `text`,
            `rank`, `lang`, `deleted`).
        lang: Optional ISO language filter (e.g., `"en"`). `None` keeps all languages.
        max_turns: Optional cap on user/assistant turn pairs per conversation.

    Returns:
        List of conversations, each a list of `{"role": "user"|"assistant", "content": str}`.
    """
    nodes_by_id: dict[str, dict[str, Any]] = {}
    children_by_parent: dict[str | None, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        if row.get("deleted", False):
            continue
        text = (row.get("text") or "").strip()
        if not text:
            continue
        msg_id = row["message_id"]
        parent_id = row.get("parent_id")
        node = {
            "message_id": msg_id,
            "parent_id": parent_id,
            "role": row["role"],
            "text": text,
            "rank": row.get("rank"),
            "lang": row.get("lang"),
        }
        nodes_by_id[msg_id] = node
        children_by_parent[parent_id].append(node)

    conversations: list[Conversation] = []

    def _is_rank_zero(node: dict[str, Any]) -> bool:
        rank = node.get("rank")
        return rank is not None and int(rank) == 0

    def _walk(prompter_node: dict[str, Any], history: Conversation) -> None:
        if max_turns is not None and len(history) // 2 >= max_turns:
            if history:
                conversations.append(list(history))
            return

        # Pick strictly the top-ranked (rank == 0) assistant reply to this prompter turn.
        assistant_children = [
            c
            for c in children_by_parent.get(prompter_node["message_id"], [])
            if c["role"] == "assistant" and _is_rank_zero(c)
        ]
        if not assistant_children:
            if history:
                conversations.append(list(history))
            return

        # Deterministic tie-break by message_id if ever duplicated
        assistant_children.sort(key=lambda n: str(n["message_id"]))
        best_assistant = assistant_children[0]

        next_history = history + [
            {"role": "user", "content": prompter_node["text"]},
            {"role": "assistant", "content": best_assistant["text"]},
        ]

        # Check for prompter follow-up turns under the selected assistant reply
        followups = [
            c
            for c in children_by_parent.get(best_assistant["message_id"], [])
            if c["role"] == "prompter"
        ]
        if not followups or (max_turns is not None and len(next_history) // 2 >= max_turns):
            conversations.append(next_history)
            return

        # Follow up-to-rank-0 or all valid prompter branches that themselves have a rank-0 reply
        progressed = False
        followups.sort(key=lambda n: (n["rank"] if n["rank"] is not None else 999, str(n["message_id"])))
        for fu in followups:
            has_top_reply = any(
                c["role"] == "assistant" and _is_rank_zero(c)
                for c in children_by_parent.get(fu["message_id"], [])
            )
            if has_top_reply:
                progressed = True
                _walk(fu, next_history)

        if not progressed:
            conversations.append(next_history)

    roots = [
        n
        for n in children_by_parent.get(None, [])
        if n["role"] == "prompter" and (lang is None or n.get("lang") == lang)
    ]
    roots.sort(key=lambda n: str(n["message_id"]))

    for root in roots:
        _walk(root, [])

    return conversations


def format_conversation_tokens(
    conversation: Conversation,
    tokenizer: Any,
    max_length: int = 512,
    train_on_source: bool = False,
) -> dict[str, list[int]]:
    """Tokenize a multi-turn conversation using Qwen2.5 ChatML format with target-only masking.

    Format per turn:
        `<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n{assistant_text}<|im_end|>\n`

    When `train_on_source=False` (QLoRA Table 10 default):
      - All user turns and the `<|im_start|>assistant\n` prompt header are masked with
        `IGNORE_INDEX` (`-100`) so cross-entropy loss is computed ONLY on assistant response
        tokens (plus the closing `<|im_end|>` token so the model learns when to stop).

    When `train_on_source=True`:
      - All tokens participate in the language-modeling loss.
    """
    input_ids: list[int] = []
    labels: list[int] = []

    def _encode(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    for msg in conversation:
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            turn_text = f"<|im_start|>user\n{content}<|im_end|>\n"
            turn_ids = _encode(turn_text)
            input_ids.extend(turn_ids)
            if train_on_source:
                labels.extend(turn_ids)
            else:
                labels.extend([IGNORE_INDEX] * len(turn_ids))
        elif role == "assistant":
            header_ids = _encode("<|im_start|>assistant\n")
            target_ids = _encode(f"{content}<|im_end|>\n")

            input_ids.extend(header_ids)
            if train_on_source:
                labels.extend(header_ids)
            else:
                labels.extend([IGNORE_INDEX] * len(header_ids))

            input_ids.extend(target_ids)
            labels.extend(target_ids)
        else:
            raise ValueError(f"Unsupported role '{role}' in conversation")

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class OASST1Dataset(Dataset[dict[str, list[int]]]):
    """PyTorch Dataset of tokenized OASST1 conversations with target-only masking."""

    def __init__(
        self,
        conversations: Sequence[Conversation],
        tokenizer: Any,
        max_length: int = 512,
        train_on_source: bool = False,
    ) -> None:
        self.examples: list[dict[str, list[int]]] = []
        self.lengths: list[int] = []

        for conv in conversations:
            item = format_conversation_tokens(
                conv,
                tokenizer=tokenizer,
                max_length=max_length,
                train_on_source=train_on_source,
            )
            # Keep only examples with at least one supervised target token
            if any(lbl != IGNORE_INDEX for lbl in item["labels"]):
                self.examples.append(item)
                self.lengths.append(len(item["input_ids"]))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.examples[idx]


class LengthGroupedBatchSampler(Sampler[list[int]]):
    """Groups sequences of similar lengths into batches to minimize padding (Appendix B.2).

    Divides dataset indices into mega-batches of size `batch_size * mega_batch_mult`,
    sorts each mega-batch by sequence length, chunks into mini-batches, and shuffles
    the resulting batch order each epoch.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        mega_batch_mult: int = 50,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.mega_batch_mult = max(1, mega_batch_mult)
        self.drop_last = drop_last
        self.seed = seed
        self._epoch = 0

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        mega_size = self.batch_size * self.mega_batch_mult
        batches: list[list[int]] = []

        for start in range(0, len(indices), mega_size):
            mega = indices[start : start + mega_size]
            mega.sort(key=lambda idx: self.lengths[idx], reverse=True)
            for b_start in range(0, len(mega), self.batch_size):
                batch = mega[b_start : b_start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                batches.append(batch)

        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class QLoRACollator:
    """Dynamically pads variable-length tokenized conversations into batch tensors."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, batch: Sequence[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of

        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            batch_input_ids.append(item["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(item["attention_mask"] + [0] * pad_len)
            batch_labels.append(item["labels"] + [IGNORE_INDEX] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def load_oasst1_conversations(
    lang: str | None = "en",
    max_train_samples: int | None = 1000,
    max_val_samples: int | None = 200,
    seed: int = 42,
) -> tuple[list[Conversation], list[Conversation]]:
    """Download `OpenAssistant/oasst1` and extract top-ranked train/validation conversations."""
    ds = load_dataset("OpenAssistant/oasst1")
    train_convs = extract_top_ranked_conversations(ds["train"], lang=lang)
    val_convs = extract_top_ranked_conversations(ds["validation"], lang=lang)

    rng = random.Random(seed)
    rng.shuffle(train_convs)
    rng.shuffle(val_convs)

    if max_train_samples is not None:
        train_convs = train_convs[:max_train_samples]
    if max_val_samples is not None:
        val_convs = val_convs[:max_val_samples]

    return train_convs, val_convs


def load_oasst1_datasets(
    tokenizer: Any,
    lang: str | None = "en",
    max_length: int = 512,
    max_train_samples: int | None = 1000,
    max_val_samples: int | None = 200,
    train_on_source: bool = False,
    seed: int = 42,
) -> tuple[OASST1Dataset, OASST1Dataset]:
    """Load `OpenAssistant/oasst1` into tokenized `OASST1Dataset` train and validation splits."""
    train_convs, val_convs = load_oasst1_conversations(
        lang=lang,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
        seed=seed,
    )
    train_ds = OASST1Dataset(
        train_convs,
        tokenizer=tokenizer,
        max_length=max_length,
        train_on_source=train_on_source,
    )
    val_ds = OASST1Dataset(
        val_convs,
        tokenizer=tokenizer,
        max_length=max_length,
        train_on_source=train_on_source,
    )
    return train_ds, val_ds


def export_conversations_to_jsonl(conversations: Sequence[Conversation], output_path: str | Path) -> Path:
    """Export conversations in ChatML `{"messages": [...]}` JSONL format (compatible with `mlx_lm`)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for conv in conversations:
            f.write(json.dumps({"messages": conv}, ensure_ascii=False) + "\n")
    return out
