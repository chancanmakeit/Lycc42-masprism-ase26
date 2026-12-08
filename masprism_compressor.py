"""MASPrism compression helpers."""

from typing import List, Dict, Tuple, Optional

_ESTIMATE_CHAR_THRESHOLD = 10_000

_CHARS_PER_TOKEN = 3.0


def _estimate_tokens(text: str, tokenizer=None) -> int:
    """Estimate token count with a fast long-text fallback."""
    if not text:
        return 0

    if len(text) > _ESTIMATE_CHAR_THRESHOLD:
        return int(len(text) / _CHARS_PER_TOKEN)
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return int(len(text) / _CHARS_PER_TOKEN)

_TRUNCATE_CHAR_MULTIPLIER = 6


def _truncate_by_tokens(text: str, max_tokens: int, tokenizer=None) -> str:
    """Truncate text by token budget with a fast character pre-cut."""
    if max_tokens is None:
        return text
    if tokenizer is None:
        return text[: max_tokens * 4]
    try:
        char_budget = max_tokens * _TRUNCATE_CHAR_MULTIPLIER
        prefix = text[:char_budget] if len(text) > char_budget else text
        ids = tokenizer.encode(prefix, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return prefix
        return tokenizer.decode(ids[:max_tokens]) + " [...]"
    except Exception:
        return text[: max_tokens * 4]


class SgazCompressor:
    """Trace compressor used by the two-stage pipeline."""

    def __init__(self, tokenizer=None, config: Optional[Dict] = None):
        self.tokenizer = tokenizer
        self.config = config or {}
        self._current_budget_per_step = None

        self.SCOUT_TOKEN_TARGET = self.config.get("scout_token_target", 4000)
        self.SCOUT_MIN_TOKENS_PER_STEP = self.config.get("scout_min_tokens_per_step", 32)
        self.SCOUT_MAX_TOKENS_PER_STEP = self.config.get("scout_max_tokens_per_step", 80)

        self.ENABLE_DYNAMIC_SCOUT_BUDGET = self.config.get("enable_dynamic_scout_budget", True)

        self.ZOOM_TOKEN_TARGET = self.config.get("zoom_token_target", 14000)
        self.HOTSPOT_TIER1_K = self.config.get("hotspot_tier1_k", 5)
        self.HOTSPOT_TIER2_K = self.config.get("hotspot_tier2_k", 5)
        self.PROMOTED_FRINGE_K = self.config.get("promoted_fringe_k", 2)
        self.PROMOTED_FRINGE_CHAR_LIMIT = self.config.get("promoted_fringe_char_limit", 768)
        self.HOTSPOT_CONTEXT_RADIUS = self.config.get("hotspot_context_radius", 2)
        self.ANCHOR_FULL_CONTENT = self.config.get("anchor_full_content", True)

        self.FULL_CONTENT_CHAR_LIMIT = self.config.get("full_content_char_limit", None)
        self.SUMMARY_CONTENT_CHAR_LIMIT = self.config.get("summary_content_char_limit", 150)
        self.COLD_CHAR_LIMIT = self.config.get("cold_char_limit", 30)

        self.SGAZ_THRESHOLD_TOKENS = self.config.get("sgaz_threshold_tokens", 4000)

    def should_use_sgaz(self, log_data: List[Dict]) -> bool:
        total = 0
        for step in log_data:
            total += _estimate_tokens(step.get("content", ""), self.tokenizer)
        return total > self.SGAZ_THRESHOLD_TOKENS

    def scout_compress(self, log_data: List[Dict]) -> List[Dict]:
        """Compress each step to a small token budget."""
        if not log_data:
            return []

        n = max(1, len(log_data))
        base_budget = int(self.SCOUT_TOKEN_TARGET / n)

        if self.ENABLE_DYNAMIC_SCOUT_BUDGET:

            if n > 30:
                dynamic_max = 200
            elif n > 15:
                dynamic_max = 500
            else:
                dynamic_max = 1500
        else:

            dynamic_max = self.SCOUT_MAX_TOKENS_PER_STEP


        budget = max(self.SCOUT_MIN_TOKENS_PER_STEP, min(base_budget, dynamic_max))

        if not self.ENABLE_DYNAMIC_SCOUT_BUDGET:
            budget = min(budget, self.SCOUT_MAX_TOKENS_PER_STEP)



        MAX_SAFE_SCOUT_NODE_TOKENS = 28000
        budget = min(budget, MAX_SAFE_SCOUT_NODE_TOKENS)

        self._current_budget_per_step = budget

        compressed = []
        for i, step in enumerate(log_data):
            content = step.get("content", "")
            truncated = _truncate_by_tokens(content, budget, self.tokenizer)
            new_step = dict(step)
            new_step["content"] = truncated
            new_step["original_idx"] = i
            compressed.append(new_step)
        return compressed

    def extract_hotspots(
        self,
        step_attn_matrix,
        symptom_indices: List[int],
        num_steps: int
    ) -> Tuple[List[int], List[int]]:
        """Extract high-recall hotspots from aggregated attention."""
        if step_attn_matrix is None or num_steps <= 0:
            return [], []

        scores = [0.0 for _ in range(num_steps)]
        symptom_set = set(symptom_indices or [])

        for sym_idx in symptom_indices or []:
            if sym_idx >= step_attn_matrix.shape[0]:
                continue
            row = step_attn_matrix[sym_idx]
            for k in range(sym_idx):
                if k in symptom_set:
                    continue
                scores[k] += float(row[k])

        ranked = sorted(range(num_steps), key=lambda k: scores[k], reverse=True)
        ranked = [k for k in ranked if k not in symptom_set]

        tier1 = ranked[: self.HOTSPOT_TIER1_K]
        tier2 = ranked[self.HOTSPOT_TIER1_K : self.HOTSPOT_TIER1_K + self.HOTSPOT_TIER2_K]
        return tier1, tier2

    def elastic_zoom(
        self,
        log_data: List[Dict],
        tier1_hotspots: List[int],
        tier2_hotspots: List[int],
        symptom_indices: List[int]
    ) -> Tuple[List[Dict], Dict[int, int]]:
        """Rebuild the trace by expanding hotspots and folding cold steps."""
        if not log_data:
            return [], {}

        n = len(log_data)
        tier1_set = set(tier1_hotspots)
        promoted_fringe = list(tier2_hotspots[: self.PROMOTED_FRINGE_K])
        light_support = list(tier2_hotspots[self.PROMOTED_FRINGE_K :])
        fringe_set = set(promoted_fringe)
        tier2_set = set(tier2_hotspots)
        light_support_set = set(light_support)
        symptom_set = set(symptom_indices or [])
        anchors = symptom_set


        context_set = set()
        for idx in tier1_set | tier2_set:
            for j in range(max(0, idx - self.HOTSPOT_CONTEXT_RADIUS), min(n, idx + self.HOTSPOT_CONTEXT_RADIUS + 1)):
                context_set.add(j)

        rebuilt = []
        idx_mapping = {}

        for i, step in enumerate(log_data):
            role = step.get("role", "unknown")
            content = step.get("content", "")

            if i in anchors:
                new_content = content if self.ANCHOR_FULL_CONTENT else content[: self.SUMMARY_CONTENT_CHAR_LIMIT]
            elif i in tier1_set:
                if self.FULL_CONTENT_CHAR_LIMIT is None:
                    new_content = content
                else:
                    new_content = content[: self.FULL_CONTENT_CHAR_LIMIT]
            elif i in fringe_set:
                new_content = content[: self.PROMOTED_FRINGE_CHAR_LIMIT]
            elif i in light_support_set or i in context_set:
                new_content = content[: self.SUMMARY_CONTENT_CHAR_LIMIT]
            else:
                new_content = "[...]" if self.COLD_CHAR_LIMIT <= 0 else (content[: self.COLD_CHAR_LIMIT] + " [...]")

            new_step = dict(step)
            new_step["role"] = role
            new_step["content"] = new_content
            new_step["original_idx"] = i
            idx_mapping[len(rebuilt)] = i
            rebuilt.append(new_step)

        return rebuilt, idx_mapping

    def get_compression_stats(self, original_log: List[Dict], rebuilt_log: List[Dict]) -> Dict:
        original_tokens = sum(_estimate_tokens(s.get("content", ""), self.tokenizer) for s in original_log)
        rebuilt_tokens = sum(_estimate_tokens(s.get("content", ""), self.tokenizer) for s in rebuilt_log)
        ratio = 0.0
        if original_tokens > 0:
            ratio = 1.0 - (rebuilt_tokens / original_tokens)
        return {
            "original_tokens": original_tokens,
            "rebuilt_tokens": rebuilt_tokens,
            "compression_ratio": max(0.0, min(1.0, ratio))
        }


SGAZCompressor = SgazCompressor


def compress_log_for_mace(log_data: List[Dict], tokenizer=None) -> List[Dict]:
    """Compatibility helper for function-level compressor callers."""
    if not log_data:
        return []
    result = []
    for i, step in enumerate(log_data):
        new_step = dict(step)
        new_step["original_idx"] = i
        result.append(new_step)
    return result
