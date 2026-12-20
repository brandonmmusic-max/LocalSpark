# SPDX-License-Identifier: Apache-2.0
"""Request-local suffix proposals. Only verified tokens belong in the index."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class SuffixTrieConfig:
    max_history_tokens: int = 262144
    min_match_len: int = 3
    max_match_len: int = 64
    max_draft_len: int = 7
    boost_logprob: float = 2.5
    min_confidence: float = 0.0
    enable_frequency_tiebreak: bool = True

    def __post_init__(self):
        if min(self.min_match_len, self.max_history_tokens, self.max_draft_len) < 1:
            raise ValueError("history, match and draft lengths must be positive")
        if self.max_match_len < self.min_match_len or not 0 <= self.min_confidence <= 1:
            raise ValueError("invalid match length or confidence threshold")


@dataclass(frozen=True, slots=True)
class SuffixMatchResult:
    matched: bool = False
    match_len: int = 0
    continuation: tuple[int, ...] = ()
    end_pos: int = -1
    occ_count: int = 0
    confidence: float = 0.0


_MISS = SuffixMatchResult()


@dataclass(slots=True)
class _State:
    length: int
    link: int = -1
    edges: dict[int, int] = field(default_factory=dict)
    last_pos: int = -1
    previous_pos: int = -1
    occ_count: int = 0


class OnlineSuffixAutomaton:
    """End-position classes for substrings up to a fixed maximum order.

    Each extension visits at most max_match_len suffix links for end-position
    accounting, independent of history length even on a single repeated token.
    Compaction retains the newest half so rebuilding is amortized, not per token.
    """

    def __init__(self, max_history_tokens: int = 262144, max_match_len: int = 64):
        if min(max_history_tokens, max_match_len) < 1:
            raise ValueError("history and match lengths must be positive")
        self.max_history_tokens = max_history_tokens
        self.max_match_len = max_match_len
        self.history: list[int] = []
        self.states = [_State(0)]
        self._last = 0

    def extend(self, token_id: int) -> None:
        if len(self.history) == self.max_history_tokens:
            tail = self.history[(self.max_history_tokens + 1) // 2 :]
            self.history.clear()
            self.states = [_State(0)]
            self._last = 0
            self.extend_many(tail)

        states = self.states
        p = self._last
        # The source represents the last order-1 tokens. It can also represent
        # the full order if those two suffixes share an end-position class.
        if states[p].length == self.max_match_len and states[states[p].link].length == self.max_match_len - 1:
            p = states[p].link
        length = min(states[p].length + 1, self.max_match_len)
        fresh = token_id not in states[p].edges
        if fresh:
            cur = len(states)
            states.append(_State(length))
            while p >= 0 and token_id not in states[p].edges:
                states[p].edges[token_id] = cur
                p = states[p].link
        link = 0
        if p >= 0:
            link = states[p].edges[token_id]
            q = states[link]
            split = states[p].length + 1
            if split < q.length:
                clone = len(states)
                states.append(_State(split, q.link, q.edges.copy(), q.last_pos, q.previous_pos, q.occ_count))
                while p >= 0 and states[p].edges.get(token_id) == link:
                    states[p].edges[token_id] = clone
                    p = states[p].link
                q.link = clone
                link = clone
        if fresh:
            states[cur].link = link
        else:
            cur = link
        self._last = cur
        pos = len(self.history)
        self.history.append(token_id)
        while cur >= 0:
            state = states[cur]
            state.previous_pos, state.last_pos = state.last_pos, pos
            state.occ_count += 1
            cur = state.link

    def extend_many(self, token_ids: Sequence[int]) -> None:
        for token in token_ids:
            self.extend(int(token))

    def longest_suffix_match(
        self,
        query_tokens: Sequence[int],
        *,
        min_match_len: int = 3,
        max_draft_len: int = 7,
        enable_frequency_tiebreak: bool = True,
    ) -> SuffixMatchResult:
        if min_match_len < 1 or max_draft_len < 1:
            raise ValueError("match and draft lengths must be positive")
        state = self.states[0]
        length = 0
        for token in query_tokens[-self.max_match_len :]:
            token = int(token)
            while state.length and token not in state.edges:
                state = self.states[state.link]
                length = state.length
            if token in state.edges:
                state = self.states[state.edges[token]]
                length += 1
        while length >= min_match_len:
            terminal = state.last_pos == len(self.history) - 1
            end = state.previous_pos if terminal else state.last_pos
            if end >= 0:
                count = state.occ_count - terminal
                # Rank by length first, then by support. Recency always selects the continuation.
                tie = count / (count + 1) if enable_frequency_tiebreak else 0.0
                confidence = min(1.0, (length + tie) / self.max_match_len)
                return SuffixMatchResult(
                    True, length, tuple(self.history[end + 1 : end + 1 + max_draft_len]), end, count, confidence
                )
            state = self.states[state.link]
            length = state.length
        return _MISS


class SuffixTrieHybridDrafter:
    """The owner resets a slot on request replacement, not on each draft."""

    def __init__(self, config: SuffixTrieConfig = SuffixTrieConfig()):
        self.config = config
        self._slots: dict[int, OnlineSuffixAutomaton] = {}

    def reset(self, slot_id: int) -> None:
        self._slots[slot_id] = OnlineSuffixAutomaton(self.config.max_history_tokens, self.config.max_match_len)

    def evict(self, slot_id: int) -> None:
        self._slots.pop(slot_id, None)

    def ingest(self, slot_id: int, tokens: Sequence[int]) -> None:
        if slot_id not in self._slots:
            self.reset(slot_id)
        self._slots[slot_id].extend_many(tokens)

    def commit_tokens(self, slot_id: int, tokens: Sequence[int]) -> None:
        self.ingest(slot_id, tokens)

    def propose(
        self,
        slot_id: int,
        recent_tokens: Sequence[int],
        *,
        min_match_len: int | None = None,
        max_draft_len: int | None = None,
    ) -> SuffixMatchResult:
        index = self._slots.get(slot_id)
        if index is None:
            return _MISS
        cfg = self.config
        match = index.longest_suffix_match(
            recent_tokens,
            min_match_len=cfg.min_match_len if min_match_len is None else min_match_len,
            max_draft_len=cfg.max_draft_len if max_draft_len is None else min(max_draft_len, cfg.max_draft_len),
            enable_frequency_tiebreak=cfg.enable_frequency_tiebreak,
        )
        return match if match.confidence >= cfg.min_confidence else _MISS

    def graft_shortlists(
        self,
        top_lp: torch.Tensor,
        top_ids: torch.Tensor,
        matches: Sequence[SuffixMatchResult],
        *,
        boost_logprob: float | None = None,
        min_match_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if top_lp.ndim != 3 or top_ids.shape != top_lp.shape or not top_lp.size(-1):
            raise ValueError("expected matching [B, D, K] shortlists with K > 0")
        if len(matches) != len(top_lp):
            raise ValueError("expected one suffix result per batch row")
        boost = self.config.boost_logprob if boost_logprob is None else boost_logprob
        minimum = self.config.min_match_len if min_match_len is None else min_match_len
        scores, ids = top_lp, top_ids
        for b, match in enumerate(matches):
            depth = min(top_lp.size(1), len(match.continuation))
            if not match.matched or match.match_len < minimum or not depth:
                continue
            if scores is top_lp:
                scores, ids = top_lp.clone(), top_ids.clone()
            lp, candidates = top_lp[b, :depth], top_ids[b, :depth]
            tokens = candidates.new_tensor(match.continuation[:depth])[:, None]
            hit = candidates == tokens
            present, index = hit.max(dim=-1, keepdim=True)
            low, worst = lp.min(dim=-1, keepdim=True)
            index = torch.where(present, index, worst)
            promoted = torch.where(
                present, lp.gather(1, index) + boost, torch.maximum(lp[:, :1] + 0.1, low + boost)
            )
            updated = lp.scatter(1, index, promoted.clamp_max(0.0))
            scores[b, :depth], order = updated.sort(dim=-1, descending=True, stable=True)
            ids[b, :depth] = candidates.scatter(1, index, tokens).gather(1, order)
        return scores, ids


def apply_suffix_trie_shortlist_graft(
    top_lp: torch.Tensor,
    top_ids: torch.Tensor,
    *,
    suffix_drafter: SuffixTrieHybridDrafter | None = None,
    slot_ids: Sequence[int] | torch.Tensor | None = None,
    recent_tokens: Sequence[Sequence[int]] | None = None,
    boost_logprob: float = 2.5,
    min_match_len: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host-side proposal for eager decoding. Never read device slots in a captured graph."""
    if suffix_drafter is None or recent_tokens is None:
        return top_lp, top_ids
    if slot_ids is None:
        slot_ids = range(len(top_lp))
    if isinstance(slot_ids, torch.Tensor):
        if slot_ids.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("host suffix lookup requires eager decoding")
        slot_ids = slot_ids.tolist()
    matches = [
        suffix_drafter.propose(slot, recent, min_match_len=min_match_len, max_draft_len=top_lp.size(1))
        for slot, recent in zip(slot_ids, recent_tokens, strict=True)
    ]
    return suffix_drafter.graft_shortlists(
        top_lp, top_ids, matches, boost_logprob=boost_logprob, min_match_len=min_match_len
    )


@dataclass(frozen=True)
class VerificationResult:
    output_tokens: tuple[int, ...]
    steps: int
    matches: int
    accepted_tokens: int
    divergent_tokens: int

    @property
    def tokens_per_step(self) -> float:
        return len(self.output_tokens) / self.steps if self.steps else 0.0


def simulate_lossless_verification(
    prompt_tokens: Sequence[int],
    target_tokens: Sequence[int],
    *,
    config: SuffixTrieConfig = SuffixTrieConfig(),
) -> VerificationResult:
    """Replay a sampled target stream. Accept its matching prefix, then emit one target token."""
    drafter = SuffixTrieHybridDrafter(config)
    drafter.ingest(0, prompt_tokens)
    recent = list(prompt_tokens[-config.max_match_len :])
    output = []
    steps = matches = accepted = 0
    while len(output) < len(target_tokens):
        proposal = drafter.propose(0, recent)
        steps += 1
        matches += proposal.matched
        start = len(output)
        for token in proposal.continuation:
            if len(output) == len(target_tokens) or token != target_tokens[len(output)]:
                break
            output.append(token)
            accepted += 1
        if len(output) < len(target_tokens):
            output.append(target_tokens[len(output)])
        committed = output[start:]
        drafter.commit_tokens(0, committed)
        recent.extend(committed)
        del recent[: -config.max_match_len]
    divergent = sum(a != b for a, b in zip(output, target_tokens, strict=True))
    return VerificationResult(tuple(output), steps, matches, accepted, divergent)
