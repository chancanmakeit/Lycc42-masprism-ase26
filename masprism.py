#!/usr/bin/env python3
"""MASPrism core implementation.

MASPrism performs failure attribution for long multi-agent traces using
prefill-stage negative log-likelihood and attention signals from a small
language model. The public entrypoints use the paper-default profile; internal
constants below define that profile and are not exposed as command-line tuning knobs.
"""

import os
import sys
import json
import gc
import time
import datetime
import math
import glob
import warnings
import torch
import argparse
from collections import defaultdict

warnings.filterwarnings(
    "ignore",
    message="urllib3 v2 only supports OpenSSL",
    category=Warning,
)

from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Tuple, Optional, Any
from tqdm import tqdm


def _length_norm_exponent(num_steps: int) -> float:
    """Fixed one-parameter adaptive exponent: 1 - exp(-n / 10)."""
    n = max(float(num_steps), 0.0)
    return 1.0 - math.exp(-n / 10.0)


def _trajectory_gate(num_steps: int) -> float:
    """Retained only for legacy chain-weight decay behavior."""
    L0 = 14
    tau = 3.0
    return 1.0 / (1.0 + math.exp(-(num_steps - L0) / tau))


def _augment_prompt_with_task_context(prompt: str, task_context: str) -> str:
    task = (task_context or "").strip()
    if not task:
        return prompt
    return f"{prompt}\nThe problem is: {task}"


def _bool_env(name: str) -> bool:
    v = os.environ.get(name)
    if v is None:
        return False
    return v.strip().lower() in {"1", "true", "yes", "y", "on"}


def _force_hf_online() -> None:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"

    try:
        import huggingface_hub.constants as _hf_const
        _hf_const.HF_HUB_OFFLINE = False
    except Exception:
        pass


    try:
        import transformers.utils.hub as _t_hub
        if hasattr(_t_hub, "_is_offline_mode"):
            _t_hub._is_offline_mode = False
    except Exception:
        pass


_GENERIC_CHAT_ROLES = {"user", "assistant", "system", "tool"}


def _normalize_agent_name(label: Any) -> str:
    """Normalize agent labels to benchmark-facing canonical names."""
    text = str(label or "").strip()
    if not text:
        return "unknown"
    if "(" in text:
        text = text.split("(", 1)[0].strip()
    return text or "unknown"


def resolve_step_agent_label(step: Optional[Dict[str, Any]]) -> str:
    """AG prefers explicit name; HC falls back to normalized role stem."""
    step = step or {}
    role = str(step.get("role") or "").strip()
    name = str(step.get("name") or "").strip()
    agent = str(step.get("agent") or "").strip()
    if name and (not role or role.lower() in _GENERIC_CHAT_ROLES):
        return _normalize_agent_name(name)
    if name and not role:
        return _normalize_agent_name(name)
    if role:
        return _normalize_agent_name(role)
    if name:
        return _normalize_agent_name(name)
    return _normalize_agent_name(agent)


def _resolve_step_by_index(log_data: List[Dict[str, Any]], step_idx: Any) -> Optional[Dict[str, Any]]:
    """Best-effort step lookup for benchmark indices; tolerate 0/1-based ambiguity."""
    if not isinstance(step_idx, int):
        try:
            step_idx = int(step_idx)
        except Exception:
            return None
    if 0 <= step_idx < len(log_data):
        return log_data[step_idx]
    if 1 <= step_idx <= len(log_data):
        return log_data[step_idx - 1]
    return None


def _compute_agent_prediction(log_data: List[Dict[str, Any]], step_idx: Any) -> str:
    step = _resolve_step_by_index(log_data, step_idx)
    return resolve_step_agent_label(step)


from masprism_compressor import SGAZCompressor, compress_log_for_mace


try:
    from mace_verifier import MACEVerifier
    VERIFIER_AVAILABLE = True
except ImportError:
    VERIFIER_AVAILABLE = False





DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


from dataclasses import dataclass

@dataclass
class TopologyProfile:
    env_profile: str
    routing_mode: str
    symptom_ratio: float
    enable_dynamic_budget: bool
    scout_max_tokens: int
    standard_char_limit: int

SGAZ_TOPOLOGY_PROFILES = {
    "Algorithm-Generated": TopologyProfile(
        env_profile="spatial", routing_mode="try_standard_first", symptom_ratio=0.20,
        enable_dynamic_budget=True, scout_max_tokens=1500, standard_char_limit=1500),
    "Hand-Crafted": TopologyProfile(
        env_profile="temporal", routing_mode="force_sgaz", symptom_ratio=0.20,
        enable_dynamic_budget=False, scout_max_tokens=80, standard_char_limit=1500),
    "QA": TopologyProfile(
        env_profile="spatial", routing_mode="try_standard_first", symptom_ratio=0.50,
        enable_dynamic_budget=True, scout_max_tokens=1500, standard_char_limit=2000),
    "SWE-bench": TopologyProfile(
        env_profile="spatial", routing_mode="force_sgaz", symptom_ratio=0.50,
        enable_dynamic_budget=True, scout_max_tokens=1500, standard_char_limit=1500),
}


SGAZ_CONFIG = {

    "scout_token_target": 4000,
    "scout_min_tokens_per_step": 32,
    "zoom_token_target": 14000,
    "hotspot_tier1_k": 5,
    "hotspot_tier2_k": 5,
    "promoted_fringe_k": 2,
    "promoted_fringe_char_limit": 768,
    "hotspot_context_radius": 2,
    "anchor_full_content": True,
    "sgaz_threshold_tokens": 4000,
    "enable_thinking_anchors": True,
    "anchor_role": "anchor",
    "anchor_max_count": 1,
    "noise_floor_quantile": 0.1,
    "symptom_min_gap": 2,
    "symptom_min_gap_disable_upto_steps": 10,
    "attn_normalize_target": False,
    "anchor_templates": [
        "[Causal Lens]: The next step shows anomalous behavior. Trace backwards: which earlier step's output caused this?"
    ],
    "method_a_threshold": 14000
}

MODEL_CONFIGS = {
    "qwen3-0.6b": {
        "name": "Qwen/Qwen3-0.6B",
        "context_length": 32768,
        "num_layers": 28,
    },
    "qwen3-1.7b": {
        "name": "Qwen/Qwen3-1.7B",
        "context_length": 32768,
        "num_layers": 28,
    },
}





class ModelManager:
    """Load and manage the model."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = None,
        hf_endpoint: Optional[str] = None,
        force_online: bool = False,
        use_all_mixed_attn_layers: bool = True,
    ):
        self.model_name = model_name
        self.hf_endpoint = hf_endpoint
        self.force_online = force_online
        self.use_all_mixed_attn_layers = use_all_mixed_attn_layers

        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
                print("[ModelManager] CUDA not available, using CPU")
        else:
            self.device = device
        self.model = None
        self.tokenizer = None
        self.causal_head_indices = None

    def load(self, start_ratio: float = 0.4, end_ratio: float = 0.9) -> None:
        print(f"[ModelManager] Loading model: {self.model_name} on {self.device}")


        if self.hf_endpoint:
            os.environ["HF_ENDPOINT"] = self.hf_endpoint


        env_offline = _bool_env("HF_HUB_OFFLINE") or _bool_env("TRANSFORMERS_OFFLINE")
        local_files_only = env_offline and not self.force_online


        if self.force_online:
            _force_hf_online()
            local_files_only = False


        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        def _do_load(local_only: bool) -> None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                local_files_only=local_only,
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=dtype,
                attn_implementation="eager",
                local_files_only=local_only,
            ).to(self.device)

        try:
            _do_load(local_files_only)
        except Exception as e:
            msg = str(e)

            offline_blocked = ("outgoing traffic has been disabled" in msg) or ("local_files_only" in msg)

            if local_files_only or offline_blocked:
                print("[ModelManager]  Model not in cache and offline mode blocks downloads. Retrying with online mode...")
                _force_hf_online()
                try:
                    _do_load(local_only=False)
                except Exception as e2:
                    raise
            else:
                raise
        self.model.eval()

        config = self.model.config
        num_layers = config.num_hidden_layers
        num_heads = config.num_attention_heads

        start_layer = int(num_layers * start_ratio)
        end_layer = int(num_layers * end_ratio)
        start_layer = max(0, start_layer)
        end_layer = min(num_layers, end_layer)


        standard_attn_layers = self._detect_standard_attention_layers()
        if standard_attn_layers is not None:

            if self.use_all_mixed_attn_layers:

                selected_layers = standard_attn_layers
                print(f"[ModelManager] Mixed-attention model detected: {len(standard_attn_layers)}/{num_layers} standard attention layers")
                print(f"[ModelManager] Using ALL {len(selected_layers)} standard attention layers: {selected_layers}")
            else:

                selected_layers = [l for l in standard_attn_layers if start_layer <= l < end_layer]
                print(f"[ModelManager] Mixed-attention model detected: {len(standard_attn_layers)}/{num_layers} standard attention layers")
                print(f"[ModelManager] Using {len(selected_layers)} standard attention layers in range [{start_layer}, {end_layer}): {selected_layers}")
        else:

            selected_layers = list(range(start_layer, end_layer))

        self.causal_head_indices = {}
        for layer_idx in selected_layers:
            self.causal_head_indices[layer_idx] = list(range(num_heads))

        print(f"[ModelManager] Loaded: {num_layers} layers, {num_heads} heads")
        if standard_attn_layers is not None:
            if self.use_all_mixed_attn_layers:
                print(f"[ModelManager] Mixed-attention mode: using all {len(selected_layers)} standard attention layers")
            else:
                print(f"[ModelManager] Mixed-attention mode: using {len(selected_layers)} standard attention layers in range {start_ratio:.0%}-{end_ratio:.0%}")
        else:
            print(f"[ModelManager] Using layers {start_layer}-{end_layer} ({start_ratio:.0%}-{end_ratio:.0%}) for causal tracing")

    def _detect_standard_attention_layers(self) -> Optional[List[int]]:
        """
        Detect standard attention layers.
        Return None when all layers are standard attention layers.
        Return a list when only selected layers expose standard attention.
        """
        if not hasattr(self.model, 'model') or not hasattr(self.model.model, 'layers'):
            return None

        layers = self.model.model.layers
        standard_layers = []

        for i, layer in enumerate(layers):


            if hasattr(layer, 'self_attn'):
                attn = layer.self_attn

                if hasattr(attn, 'q_proj') and hasattr(attn, 'k_proj'):
                    standard_layers.append(i)

                elif hasattr(attn, 'q') and hasattr(attn, 'k'):
                    standard_layers.append(i)

            if hasattr(layer, 'mamba') or hasattr(layer, 'ssm'):
                if i in standard_layers:
                    standard_layers.remove(i)


        if len(standard_layers) == len(layers):
            return None

        return standard_layers if standard_layers else None

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            print("[ModelManager] Model unloaded")


class StreamingChunkAttentionCollector:
    """Collect selected attention heads layer by layer and release per-chunk tensors early."""

    def __init__(self, causal_head_indices: Dict[int, List[int]], device: str):
        self.causal_head_indices = causal_head_indices
        self.device = device
        self.accumulated: Optional[torch.Tensor] = None
        self.head_count = 0

    def capture(self, layer_idx: int, attn_weights: Optional[torch.Tensor]) -> None:
        if attn_weights is None or layer_idx not in self.causal_head_indices:
            return

        head_indices = self.causal_head_indices[layer_idx]
        if not head_indices:
            return

        if self.accumulated is None:
            chunk_len = attn_weights.shape[2]
            total_current_len = attn_weights.shape[3]
            self.accumulated = torch.zeros(
                (chunk_len, total_current_len), dtype=torch.float32, device=self.device
            )

        selected = attn_weights[0, head_indices, :, :].to(torch.float32).sum(dim=0)
        self.accumulated.add_(selected)
        self.head_count += len(head_indices)

    def finalize(self) -> Optional[torch.Tensor]:
        if self.accumulated is None:
            return None
        if self.head_count > 0:
            self.accumulated.div_(self.head_count)
        return self.accumulated.cpu()





def estimate_tokens(text: str) -> int:
    return int(len(text) / 3.5)

def preprocess_log(log_data: List[Dict], tokenizer, use_ssc: bool = False, no_truncate: bool = False) -> Tuple[torch.Tensor, List[Tuple[int, int]], Optional[Dict]]:
    """Preprocess logs and return input ids with step ranges.

    Args:
        no_truncate: skip per-step truncation when true.
    """
    if use_ssc:
        compressed_data = compress_log_for_mace(log_data, tokenizer=tokenizer)
        step_mapping = {i: step.get('original_idx', i) for i, step in enumerate(compressed_data)}
    else:
        compressed_data = log_data
        step_mapping = None

    full_text = ""
    step_ranges = []

    for i, step in enumerate(compressed_data):
        role = step.get('role', 'unknown')


        if no_truncate:
            content = step.get('content', '')
        else:
            limit = SGAZ_CONFIG.get("standard_flow_max_chars", 1500)
            content = step.get('content', '')[:limit] if not use_ssc else step.get('content', '')
        step_text = f"[Step {i}] ({role}): {content}\n"
        start_pos = len(full_text)
        full_text += step_text
        end_pos = len(full_text)
        step_ranges.append((start_pos, end_pos))

    encoding = tokenizer(full_text, return_tensors="pt", add_special_tokens=True)
    input_ids = encoding.input_ids

    token_step_ranges = []
    for char_start, char_end in step_ranges:
        token_start = len(tokenizer.encode(full_text[:char_start], add_special_tokens=False))
        token_end = len(tokenizer.encode(full_text[:char_end], add_special_tokens=False))
        token_step_ranges.append((token_start, token_end))

    return input_ids, token_step_ranges, step_mapping





def adaptive_num_symptoms(num_steps: int, min_sym: int = 2) -> int:
    ratio = SGAZ_CONFIG.get("symptom_ratio", 0.20)
    max_sym = 10

    if num_steps <= 5: return min_sym



    if ratio > 0.20:
        max_sym = max(max_sym, int(num_steps * ratio))

    target = int(num_steps * ratio)
    return max(min_sym, min(target, max_sym))


def resolve_symptom_min_gap(num_steps: int) -> int:
    """Use relaxed spacing on short traces to avoid suppressing nearby symptoms."""
    try:
        base_gap = max(0, int(SGAZ_CONFIG.get("symptom_min_gap", 2)))
    except Exception:
        base_gap = 2

    try:
        disable_upto = max(0, int(SGAZ_CONFIG.get("symptom_min_gap_disable_upto_steps", 10)))
    except Exception:
        disable_upto = 10

    return 0 if num_steps <= disable_upto else base_gap





def detect_multi_symptoms(
    log_data: List[Dict],
    step_energies: List[float],
    num_symptoms: int = 5,
    min_gap: int = 2,
    return_details: bool = False,
    ignore_roles: Optional[set] = None
) -> Tuple[List[int], List[Dict]]:
    """Detect multiple symptom steps and return their profiles."""
    if len(step_energies) < 2:
        return [0], [{"idx": 0, "raw_energy": 0.0, "keyword_boost": 1.0, "position_boost": 1.0, "final_score": 0.0}]

    candidates = []
    for idx in range(1, len(step_energies)):
        energy = step_energies[idx]
        content = log_data[idx].get('content', '').lower() if idx < len(log_data) else ''
        content_preview = log_data[idx].get('content', '')[:100] if idx < len(log_data) else ''
        role = log_data[idx].get('role', 'unknown') if idx < len(log_data) else 'unknown'
        if ignore_roles and role in ignore_roles:
            continue

        keyword_boost = 1.0
        matched_keywords = []
        error_keywords = ['error', 'fail', 'exception', 'invalid', 'cannot', "doesn't work", 'timeout', 'refused']
        if any(kw in content for kw in error_keywords):
            keyword_boost = 1.5
            matched_keywords = [kw for kw in error_keywords if kw in content]

        if idx >= len(step_energies) - 3:
            keyword_boost *= 1.2

        weighted_energy = energy * keyword_boost
        position_boost_for_report = 1.2 if idx >= len(step_energies) - 3 else 1.0
        keyword_boost_for_report = keyword_boost / position_boost_for_report if idx >= len(step_energies) - 3 else keyword_boost

        candidates.append({
            "idx": idx,
            "raw_energy": round(energy, 4),
            "keyword_boost": round(keyword_boost_for_report, 2),
            "position_boost": round(position_boost_for_report, 2),
            "final_score": round(weighted_energy, 4),
            "content_preview": content_preview,
            "role": role,
            "matched_keywords": matched_keywords
        })

    candidates.sort(key=lambda x: x["final_score"], reverse=True)

    selected_indices = []
    selected_details = []
    for cand in candidates:
        if len(selected_indices) >= num_symptoms:
            break
        idx = cand["idx"]
        if not any(abs(idx - prev_idx) < min_gap for prev_idx in selected_indices):
            selected_indices.append(idx)
            selected_details.append(cand)

    if not selected_indices:
        fallback_idx = len(step_energies) - 1
        selected_indices.append(fallback_idx)
        selected_details.append({
            "idx": fallback_idx,
            "raw_energy": round(step_energies[fallback_idx], 4),
            "keyword_boost": 1.0,
            "position_boost": 1.0,
            "final_score": round(step_energies[fallback_idx], 4),
            "content_preview": log_data[fallback_idx].get('content', '')[:100] if fallback_idx < len(log_data) else '',
            "role": log_data[fallback_idx].get('role', 'unknown') if fallback_idx < len(log_data) else 'unknown',
            "matched_keywords": []
        })

    return selected_indices, selected_details


def _select_anchor_text(anchor_idx: int, total_anchors: int) -> str:
    return SGAZ_CONFIG["anchor_templates"][0]


def insert_thinking_anchors(
    rebuilt_log: List[Dict],
    idx_mapping: Dict[int, int],
    symptom_indices: List[int]
) -> Tuple[List[Dict], Dict[int, int], List[int]]:
    """Insert distributed anchors into the rebuilt log and return the updated index map."""
    if not SGAZ_CONFIG.get("enable_thinking_anchors", False):
        return rebuilt_log, idx_mapping, []
    if not symptom_indices:
        return rebuilt_log, idx_mapping, []


    orig_to_rebuilt = {}
    for rebuilt_idx, orig_idx in idx_mapping.items():
        if orig_idx not in orig_to_rebuilt:
            orig_to_rebuilt[orig_idx] = rebuilt_idx

    target_positions = []
    for sym_idx in symptom_indices:
        if sym_idx in orig_to_rebuilt:
            target_positions.append(orig_to_rebuilt[sym_idx])

    target_positions = sorted(set(target_positions))
    if not target_positions:
        return rebuilt_log, idx_mapping, []

    max_count = SGAZ_CONFIG.get("anchor_max_count", 0)
    if isinstance(max_count, int) and max_count > 0:
        target_positions = target_positions[:max_count]



    anchor_role = SGAZ_CONFIG.get("anchor_role", "anchor")
    pre_insert_positions = sorted(target_positions)
    inserted_positions = []
    offset = 0
    total_anchors = len(target_positions)
    for i, pos in enumerate(target_positions):
        anchor_text = _select_anchor_text(i, total_anchors)
        anchor_step = {
            "role": anchor_role,
            "content": anchor_text,
            "anchor_for_step": idx_mapping.get(pos, pos)
        }
        insert_pos = pos + offset
        rebuilt_log.insert(insert_pos, anchor_step)
        inserted_positions.append(insert_pos)
        offset += 1



    def _shift_index(old_idx: int) -> int:
        shift = 0
        for p in pre_insert_positions:
            if p <= old_idx:
                shift += 1
            else:
                break
        return old_idx + shift

    new_idx_mapping = { _shift_index(k): v for k, v in idx_mapping.items() }
    return rebuilt_log, new_idx_mapping, inserted_positions





class MACEGCore:
    def __init__(self, model_manager: ModelManager, chunk_size: int = 512, use_ssc: bool = False,
                 stream_attn_layers: bool = False):
        self.model_manager = model_manager
        self.chunk_size = chunk_size
        self.use_ssc = use_ssc
        self.stream_attn_layers = stream_attn_layers
        self.stream_fallback_count = 0
        self.peak_cuda_allocated_mb = 0.0
        self.peak_cuda_reserved_mb = 0.0
        self.name = "MASPrism-Base"

    @property
    def model(self): return self.model_manager.model
    @property
    def tokenizer(self): return self.model_manager.tokenizer
    @property
    def device(self): return self.model_manager.device
    @property
    def causal_head_indices(self): return self.model_manager.causal_head_indices

    def extract_chunk_attention(self, attentions) -> Optional[torch.Tensor]:
        if attentions is None or len(attentions) == 0: return None
        sample_attn = attentions[0]
        if sample_attn is None: return None

        chunk_len = sample_attn.shape[2]
        total_current_len = sample_attn.shape[3]

        accumulated = torch.zeros((chunk_len, total_current_len), dtype=torch.float32, device=self.device)
        head_count = 0

        for layer_idx, attn_weights in enumerate(attentions):
            if layer_idx not in self.causal_head_indices: continue
            if attn_weights is None: continue
            head_indices = self.causal_head_indices[layer_idx]
            selected = attn_weights[0, head_indices, :, :].sum(dim=0)
            accumulated.add_(selected)
            head_count += len(head_indices)

        if head_count > 0: accumulated.div_(head_count)
        return accumulated.cpu()

    def _stream_chunk_outputs_and_attention(
        self,
        chunk_input: torch.Tensor,
        past_key_values,
    ):
        model_layers = getattr(getattr(self.model, "model", None), "layers", None)
        if model_layers is None:
            raise RuntimeError("Model does not expose model.layers for streaming attention capture")

        collector = StreamingChunkAttentionCollector(self.causal_head_indices, self.device)
        original_attn_forwards = {}

        def _make_wrapper(layer_idx: int, original_forward):
            def _wrapped_forward(*args, **kwargs):
                kwargs["output_attentions"] = layer_idx in self.causal_head_indices
                attn_outputs = original_forward(*args, **kwargs)
                if not isinstance(attn_outputs, tuple) or len(attn_outputs) < 2:
                    return attn_outputs

                attn_outputs = list(attn_outputs)
                if layer_idx in self.causal_head_indices:
                    collector.capture(layer_idx, attn_outputs[1])
                    attn_outputs[1] = None
                return tuple(attn_outputs)

            return _wrapped_forward

        for layer_idx, layer in enumerate(model_layers):
            if not hasattr(layer, "self_attn") or not hasattr(layer.self_attn, "forward"):
                continue
            original_attn_forwards[layer_idx] = layer.self_attn.forward
            layer.self_attn.forward = _make_wrapper(layer_idx, layer.self_attn.forward)

        try:
            outputs = self.model(
                chunk_input,
                past_key_values=past_key_values,
                use_cache=True,
                output_attentions=False,
            )
        finally:
            for layer_idx, original_forward in original_attn_forwards.items():
                model_layers[layer_idx].self_attn.forward = original_forward

        return outputs, collector.finalize()

    def compute_energy_and_attention(self, input_ids: torch.Tensor, step_ranges: List[Tuple[int, int]]) -> Tuple[List[float], torch.Tensor]:
        total_len = input_ids.shape[1]
        global_energies = torch.zeros(total_len, dtype=torch.float32)
        global_attn_matrix = torch.zeros((total_len, total_len), dtype=torch.float32)
        past_key_values = None

        for chunk_start in range(0, total_len, self.chunk_size):
            chunk_end = min(chunk_start + self.chunk_size, total_len)
            chunk_input = input_ids[:, chunk_start:chunk_end].to(self.device)

            with torch.no_grad():
                if self.stream_attn_layers:
                    try:
                        outputs, chunk_attn = self._stream_chunk_outputs_and_attention(chunk_input, past_key_values)
                    except Exception as ex:
                        self.stream_fallback_count += 1
                        print(f"[StreamAttn] Fallback to output_attentions=True path: {ex}")
                        outputs = self.model(chunk_input, past_key_values=past_key_values, use_cache=True, output_attentions=True)
                        chunk_attn = self.extract_chunk_attention(outputs.attentions)
                else:
                    outputs = self.model(chunk_input, past_key_values=past_key_values, use_cache=True, output_attentions=True)
                    chunk_attn = self.extract_chunk_attention(outputs.attentions)

            if torch.cuda.is_available():
                self.peak_cuda_allocated_mb = max(
                    self.peak_cuda_allocated_mb,
                    torch.cuda.max_memory_allocated() / 1024**2,
                )
                self.peak_cuda_reserved_mb = max(
                    self.peak_cuda_reserved_mb,
                    torch.cuda.max_memory_reserved() / 1024**2,
                )

            if chunk_input.shape[1] > 1:
                shift_logits = outputs.logits[..., :-1, :].contiguous()
                shift_labels = chunk_input[..., 1:].contiguous()
                loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
                chunk_energies = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)).cpu()
                if len(chunk_energies) > 0:
                    global_energies[chunk_start:chunk_start + len(chunk_energies)] = chunk_energies

            if chunk_attn is not None:
                total_current_len = chunk_attn.shape[1]
                global_attn_matrix[chunk_start:chunk_end, :total_current_len] = chunk_attn

            past_key_values = outputs.past_key_values
            del outputs, chunk_input, chunk_attn
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del past_key_values
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        num_steps = len(step_ranges)
        step_energies = []
        for start, end in step_ranges:
            if start >= len(global_energies): step_energies.append(0.0)
            else: step_energies.append(global_energies[start:min(end, len(global_energies))].mean().item())

        step_attn_matrix = torch.zeros((num_steps, num_steps), dtype=torch.float32)
        seq_len = global_attn_matrix.shape[0]
        mask = torch.eye(seq_len, dtype=torch.bool)
        global_attn_matrix.masked_fill_(mask, 0.0)

        _normalize_target = SGAZ_CONFIG.get("attn_normalize_target", False)

        for i in range(num_steps):
            for j in range(i + 1):
                s_start, s_end = step_ranges[i]
                t_start, t_end = step_ranges[j]
                block = global_attn_matrix[s_start:s_end, t_start:t_end]
                s_len = s_end - s_start + 1e-6
                if _normalize_target:




                    t_len = t_end - t_start + 1e-6
                    score = block.sum() / (s_len * t_len)
                else:
                    score = block.sum() / s_len
                step_attn_matrix[i, j] = score

        return step_energies, step_attn_matrix

    def predict(self, log_data: List[Dict]) -> Dict[str, Any]:
        raise NotImplementedError











class SGAZPipeline(MACEGCore):
    """
    MASPrism two-stage pipeline

    Two-stage flow:
    1. Scout Pass: compress the trace and collect global signals
    2. Expert Pass: run diagnosis on the rebuilt trace
    """

    def __init__(self, model_manager: ModelManager, chunk_size: int = 512, use_ssc: bool = False,
                 energy_only: bool = False, no_compression: bool = False, no_truncate: bool = False,
                 stream_attn_layers: bool = False):
        super().__init__(model_manager, chunk_size, use_ssc, stream_attn_layers=stream_attn_layers)
        self.name = "SGAZ-Pipeline"
        self.energy_only = energy_only
        self.no_compression = no_compression
        self.no_truncate = no_truncate

        self.sgaz_compressor = SGAZCompressor(tokenizer=self.tokenizer, config=SGAZ_CONFIG) if SGAZCompressor else None

    def _run_scout_pass(self, log_data: List[Dict], task_context: str = "") -> Tuple[List[int], Tuple[List[int], List[int]], torch.Tensor]:
        """
        Stage 1: scout pass

        Key behavior:
        - compression-aware prompt for the distilled trace
        - token-based truncation
        - tiered hotspot extraction

        Returns:
            (symptom_indices, (tier1_hotspots, tier2_hotspots), step_attn_matrix)
        """
        print("[SGAZ] HD-Scout Pass: scout pass...")

        scout_log = self.sgaz_compressor.scout_compress(log_data)


        budget_per_step = self.sgaz_compressor._current_budget_per_step or 32


        compression_aware_prompt = (
            f"[System] This log has been compressed via Scout. "
            f"Each step shows ~{budget_per_step} tokens of key content. [...] marks omitted text. "
            f"Focus on error patterns and causal chains. Logical jumps are expected."
        )
        guided_log = [{
            'role': 'system',
            'content': _augment_prompt_with_task_context(compression_aware_prompt, task_context)
        }] + scout_log


        input_ids, step_ranges, _ = preprocess_log(guided_log, self.tokenizer, use_ssc=False)

        print(f"[SGAZ] Scout tokens: {input_ids.shape[1]} (budget: {budget_per_step} tokens/step)")


        all_step_energies, step_attn_matrix = self.compute_energy_and_attention(input_ids, step_ranges)
        step_energies = all_step_energies[1:]
        num_steps = len(step_ranges) - 1


        num_symptoms = adaptive_num_symptoms(num_steps)
        symptom_min_gap = resolve_symptom_min_gap(num_steps)
        symptom_indices, _ = detect_multi_symptoms(
            scout_log, step_energies, num_symptoms=num_symptoms, min_gap=symptom_min_gap
        )


        adjusted_attn_matrix = step_attn_matrix[1:, 1:]
        tier1_hotspots, tier2_hotspots = self.sgaz_compressor.extract_hotspots(
            adjusted_attn_matrix, symptom_indices, num_steps
        )






        _scout_alpha = _length_norm_exponent(len(step_ranges) - 1)
        _scout_avg_flows = []
        for _si in symptom_indices:
            if _si < adjusted_attn_matrix.shape[0] and _si > 0:
                _avg = float(adjusted_attn_matrix[_si].numpy()[:_si].mean()) + 1e-9
                _scout_avg_flows.append(_avg)
        if _scout_avg_flows:
            _saf_sorted = sorted(_scout_avg_flows)
            _snf_q = SGAZ_CONFIG.get("noise_floor_quantile", 0.1)
            _snf_idx = max(0, int(len(_saf_sorted) * _snf_q) - 1)
            _scout_noise_floor = _saf_sorted[_snf_idx]
        else:
            _scout_noise_floor = 1e-9

        scout_fused_scores = defaultdict(float)
        for chain_idx, symptom_idx in enumerate(symptom_indices):
            if symptom_idx >= adjusted_attn_matrix.shape[0]:
                continue
            symptom_attn = adjusted_attn_matrix[symptom_idx].numpy()
            symptom_energy = step_energies[symptom_idx] if symptom_idx < len(step_energies) else 0
            _cw_gate = _trajectory_gate(len(step_ranges) - 1)
            chain_weight = 1.0 / ((chain_idx + 1) ** 0.5) if _cw_gate > 0.7 else 1.0 / (chain_idx + 1)
            _s_avg_flow = float(symptom_attn[:symptom_idx].mean()) + 1e-9 if symptom_idx > 0 else 1e-9
            _s_avg_flow_safe = max(_s_avg_flow, _scout_noise_floor)

            chain_scores = []
            for k in range(symptom_idx):
                flow = float(symptom_attn[k]) if k < len(symptom_attn) else 0
                root_energy = step_energies[k] if k < len(step_energies) else 0
                gradient = max(0, symptom_energy - root_energy)
                base_score = flow / (_s_avg_flow_safe ** _scout_alpha) if _scout_alpha > 0 else flow
                raw_score = base_score * (gradient + 1.0)
                chain_scores.append((k, raw_score))

            chain_scores.sort(key=lambda x: x[1], reverse=True)
            for rank, (k, raw_score) in enumerate(chain_scores[:10]):
                rank_weight = 1.0 / (rank + 1)
                scout_fused_scores[k] += raw_score * chain_weight * rank_weight

        scout_final_scores = sorted(scout_fused_scores.items(), key=lambda x: x[1], reverse=True)

        scout_top_k = [x[0] for x in scout_final_scores[:10]]


        if not scout_top_k:
            scout_top_k = tier1_hotspots + tier2_hotspots

        print(f"[SGAZ] Scout detected symptoms: {symptom_indices}")
        print(f"[SGAZ] Scout Top-5 (independent scoring): {scout_top_k}")
        print(f"[SGAZ] Tier1 hotspots (full, Top1-{self.sgaz_compressor.HOTSPOT_TIER1_K}): {tier1_hotspots}")
        print(
            f"[SGAZ] Promoted fringe (Top6-7): {tier2_hotspots[:self.sgaz_compressor.PROMOTED_FRINGE_K]} | "
            f"char_limit={self.sgaz_compressor.PROMOTED_FRINGE_CHAR_LIMIT}"
        )
        print(f"[SGAZ] Light support (Top8-10): {tier2_hotspots[self.sgaz_compressor.PROMOTED_FRINGE_K:]}")

        return symptom_indices, (tier1_hotspots, tier2_hotspots), adjusted_attn_matrix, scout_top_k

    def _run_expert_pass(
        self,
        log_data: List[Dict],
        rebuilt_log: List[Dict],
        idx_mapping: Dict[int, int],
        gt_step: Optional[int] = None,
        task_context: str = "",
    ) -> Dict[str, Any]:
        """
        Stage 2: diagnosis pass

        Run diagnosis on the rebuilt trace.
        Use a compression-aware prompt for the rebuilt trace.
        """
        print("[SGAZ] Expert Pass: diagnosis pass...")

        original_steps = len(log_data)
        anchor_role = SGAZ_CONFIG.get("anchor_role", "anchor")
        anchor_indices = {i for i, step in enumerate(rebuilt_log) if step.get("role") == anchor_role}
        glue_indices = set()
        effective_steps = len(rebuilt_log) - len(anchor_indices)
        num_symptoms = adaptive_num_symptoms(max(effective_steps, 1))


        compression_aware_prompt = (
            "[System] This execution log has been reconstructed via elastic zoom. "
            "Structure: Anchors and symptoms have full content; high-probability root causes are fully expanded; "
            "promoted fringe candidates retain more context; light-support regions keep brief supporting context; "
            "cold zones use [...] placeholders. "
            "Logical jumps marked by [...] are intentional compression artifacts. "
            "Analyze which step is the root cause of the error."
        )

        guided_log = [{
            'role': 'system',
            'content': _augment_prompt_with_task_context(compression_aware_prompt, task_context)
        }] + rebuilt_log


        input_ids, step_ranges, _ = preprocess_log(guided_log, self.tokenizer, use_ssc=False)

        print(f"[SGAZ] Expert tokens: {input_ids.shape[1]}")

        if input_ids.shape[1] > 16000:
            return {"error": "TOO_LONG", "top_k": [], "scores": [], "rich_analysis": None}


        all_step_energies, step_attn_matrix = self.compute_energy_and_attention(input_ids, step_ranges)
        step_energies = all_step_energies[1:]
        step_attn_matrix = step_attn_matrix[1:, 1:]
        num_rebuilt_steps = len(step_ranges) - 1
        symptom_min_gap = resolve_symptom_min_gap(original_steps)


        symptom_indices, symptom_details = detect_multi_symptoms(
            rebuilt_log,
            step_energies,
            num_symptoms=num_symptoms,
            min_gap=symptom_min_gap,
            return_details=True,
            ignore_roles={anchor_role}
        )

        if not symptom_indices:
            symptom_indices = [num_rebuilt_steps - 1]
            symptom_details = [{
                "idx": num_rebuilt_steps - 1,
                "raw_energy": step_energies[-1] if step_energies else 0.0,
                "keyword_boost": 1.0,
                "position_boost": 1.0,
                "final_score": step_energies[-1] if step_energies else 0.0,
                "content_preview": "",
                "role": "unknown",
                "matched_keywords": []
            }]


        orig_to_rebuilt = {orig_idx: rebuilt_idx for rebuilt_idx, orig_idx in idx_mapping.items()}
        gt_rebuilt = orig_to_rebuilt.get(gt_step) if gt_step is not None else None
        mapped_symptom_indices = [idx_mapping.get(s, s) for s in symptom_indices]
        gt_in_symptoms = gt_step in mapped_symptom_indices if gt_step is not None else False
        gt_symptom_rank = mapped_symptom_indices.index(gt_step) + 1 if gt_in_symptoms else -1

        gt_attention_ranks = []
        for symptom_idx in symptom_indices:
            orig_sym = idx_mapping.get(symptom_idx, symptom_idx)
            symptom_attn = step_attn_matrix[symptom_idx]
            candidate_scores = []
            for k in range(symptom_idx):
                if k in anchor_indices or k in glue_indices:
                    continue
                candidate_scores.append((k, float(symptom_attn[k])))
            candidate_scores.sort(key=lambda x: x[1], reverse=True)

            gt_attn_rank = -1
            gt_attn_weight = 0.0
            if gt_rebuilt is not None and gt_rebuilt < symptom_idx:
                for rank, (k, score) in enumerate(candidate_scores, start=1):
                    if k == gt_rebuilt:
                        gt_attn_rank = rank
                        gt_attn_weight = round(score, 6)
                        break

            gt_attention_ranks.append({
                "symptom_idx": orig_sym,
                "gt_attn_rank": gt_attn_rank,
                "gt_attn_weight": gt_attn_weight
            })


        fused_scores = defaultdict(float)
        suspect_profiles = {}
        attribution_data = defaultdict(dict)
        avg_energy = sum(step_energies) / len(step_energies) if step_energies else 1.0
        symptom_votes = defaultdict(set)

        _dampened_alpha = _length_norm_exponent(num_rebuilt_steps)
        _all_avg_flows = []
        for _si in symptom_indices:
            if _si < step_attn_matrix.shape[0] and _si > 0:
                _avg = float(step_attn_matrix[_si].numpy()[:_si].mean()) + 1e-9
                _all_avg_flows.append(_avg)
        if _all_avg_flows:
            _all_avg_flows_sorted = sorted(_all_avg_flows)
            _nf_q = SGAZ_CONFIG.get("noise_floor_quantile", 0.1)
            _nf_idx = max(0, int(len(_all_avg_flows_sorted) * _nf_q) - 1)
            _noise_floor = _all_avg_flows_sorted[_nf_idx]
        else:
            _noise_floor = 1e-9

        for chain_idx, symptom_idx in enumerate(symptom_indices):
            symptom_attn = step_attn_matrix[symptom_idx].numpy()
            symptom_energy = step_energies[symptom_idx]
            _cw_gate = _trajectory_gate(num_rebuilt_steps)
            chain_weight = 1.0 / ((chain_idx + 1) ** 0.5) if _cw_gate > 0.7 else 1.0 / (chain_idx + 1)
            avg_flow = symptom_attn[:symptom_idx].mean() + 1e-9
            avg_flow_safe = max(avg_flow, _noise_floor)

            chain_scores = []
            for k in range(symptom_idx):
                if k in anchor_indices:
                    continue
                flow = float(symptom_attn[k])
                root_energy = step_energies[k]
                gradient = max(0, symptom_energy - root_energy)

                base_score = flow / (avg_flow_safe ** _dampened_alpha) if _dampened_alpha > 0 else flow
                raw_score = base_score * (gradient + 1.0)

                chain_scores.append((k, raw_score))

                if raw_score > 0.001:
                    if symptom_idx not in attribution_data[k] or raw_score > attribution_data[k][symptom_idx].get("score", 0):
                        attribution_data[k][symptom_idx] = {
                            "score": raw_score,
                            "flow": flow,
                            "gradient": gradient,
                            "chain_weight": chain_weight
                        }


                is_high_surprise = root_energy > (avg_energy * 1.2)
                attn_strength = flow / avg_flow
                is_strong_cause = attn_strength > 2.0

                if is_high_surprise and is_strong_cause:
                    p_type = "CHAOTIC_FAILURE"
                    evidence = f"High Uncertainty (Loss {root_energy:.2f}) & High Causal Impact ({attn_strength:.1f}x flow)."
                elif is_high_surprise:
                    p_type = "INTRINSIC_ERROR"
                    evidence = f"High Model Perplexity (Loss {root_energy:.2f}). Possible Hallucination or Syntax Error."
                elif is_strong_cause:
                    p_type = "SILENT_KILLER"
                    evidence = f"Step appears normal but strongly triggered Symptom {symptom_idx} ({attn_strength:.1f}x flow)."
                else:
                    p_type = "WEAK_CORRELATION"
                    evidence = "Weak statistical correlation."

                current_chain_score = raw_score * chain_weight
                if k not in suspect_profiles or current_chain_score > suspect_profiles[k]["max_score"]:
                    suspect_profiles[k] = {
                        "type": p_type,
                        "evidence": evidence,
                        "symptom": symptom_idx,
                        "max_score": current_chain_score,
                        "attn_strength": round(attn_strength, 2)
                    }

            chain_scores.sort(key=lambda x: x[1], reverse=True)

            for rank, (k, raw_score) in enumerate(chain_scores[:10]):
                if rank < 5:
                    symptom_votes[k].add(symptom_idx)
                rank_weight = 1.0 / (rank + 1)
                fused_scores[k] += raw_score * chain_weight * rank_weight


        consensus_info = {}
        for k, voters in symptom_votes.items():
            if len(voters) >= 2:
                consensus_bonus = 1 + 0.3 * len(voters)
                fused_scores[k] *= consensus_bonus
                consensus_info[k] = {
                    "num_voters": len(voters),
                    "voter_symptoms": list(voters),
                    "bonus_multiplier": round(consensus_bonus, 2)
                }

        final_scores = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)

        top_k_rebuilt = [x[0] for x in final_scores[:10]]

        if not top_k_rebuilt:
            fallback = [(k, step_energies[k]) for k in range(1, num_rebuilt_steps) if k not in anchor_indices]
            fallback.sort(key=lambda x: x[1], reverse=True)
            top_k_rebuilt = [x[0] for x in fallback[:10]]
            final_scores = fallback


        top_k = [idx_mapping.get(idx, idx) for idx in top_k_rebuilt]
        final_scores_mapped = [(idx_mapping.get(idx, idx), score) for idx, score in final_scores]


        for sym in symptom_details:
            sym["idx"] = idx_mapping.get(sym["idx"], sym["idx"])


        adjusted_attribution = {}
        for k, sym_dict in attribution_data.items():
            orig_k = idx_mapping.get(k, k)
            adjusted_attribution[orig_k] = {}
            for sym_idx, details in sym_dict.items():
                orig_sym = idx_mapping.get(sym_idx, sym_idx)
                adjusted_attribution[orig_k][orig_sym] = details


        adjusted_consensus = {}
        for k, info in consensus_info.items():
            orig_k = idx_mapping.get(k, k)
            adjusted_consensus[orig_k] = {
                "num_voters": info["num_voters"],
                "voter_symptoms": [idx_mapping.get(s, s) for s in info["voter_symptoms"]],
                "bonus_multiplier": info["bonus_multiplier"]
            }


        final_profiles = {}
        related_symptoms = {}
        for k, prof in suspect_profiles.items():
            orig_k = idx_mapping.get(k, k)
            orig_sym = idx_mapping.get(prof["symptom"], prof["symptom"])
            if orig_k not in final_profiles or prof["max_score"] > final_profiles.get(orig_k, {}).get("max_score", -1):
                final_profiles[orig_k] = {
                    "type": prof["type"],
                    "evidence": prof["evidence"],
                    "related_symptom": orig_sym,
                    "max_score": prof["max_score"],
                    "attn_strength": prof.get("attn_strength", 0)
                }
                related_symptoms[orig_k] = orig_sym


        adjusted_fused_scores = {idx_mapping.get(k, k): v for k, v in fused_scores.items()}

        return {
            "top_k": top_k,
            "scores": final_scores_mapped,
            "symptom_indices": [s["idx"] for s in symptom_details],
            "num_symptoms_used": num_symptoms,
            "gt_in_symptoms": gt_in_symptoms,
            "gt_symptom_rank": gt_symptom_rank,
            "gt_attention_ranks": gt_attention_ranks,
            "related_symptoms": related_symptoms,
            "suspect_profiles": final_profiles,
            "attribution_data": adjusted_attribution,
            "fused_scores": adjusted_fused_scores,
            "consensus_info": adjusted_consensus,
            "symptom_details": symptom_details,
            "step_energies": list(step_energies),
            "idx_mapping": idx_mapping,
            "rebuilt_log": rebuilt_log
        }
    def _run_sgaz_pipeline(self, log_data, gt_step, task_context: str = ""):
        """MASPrism flow: scout, rebuild, diagnose"""

        scout_symptoms, (tier1_hotspots, tier2_hotspots), scout_attn, scout_top_k = self._run_scout_pass(
            log_data, task_context=task_context
        )
        hotspots = tier1_hotspots + tier2_hotspots


        rebuilt_log, idx_mapping = self.sgaz_compressor.elastic_zoom(
            log_data, tier1_hotspots, tier2_hotspots, scout_symptoms
        )
        rebuilt_log, idx_mapping, anchor_positions = insert_thinking_anchors(
            rebuilt_log, idx_mapping, scout_symptoms
        )
        compression_stats = self.sgaz_compressor.get_compression_stats(log_data, rebuilt_log)
        compression_stats["tier1_count"] = len(tier1_hotspots)
        compression_stats["tier2_count"] = len(tier2_hotspots)
        if anchor_positions:
            print(f"[SGAZ] Thinking Anchors inserted at rebuilt indices: {anchor_positions}")
        print(f"[SGAZ] Compression: {compression_stats['compression_ratio']*100:.1f}% reduction")



        expert_result = self._run_expert_pass(
            log_data, rebuilt_log, idx_mapping, gt_step, task_context=task_context
        )

        return expert_result, scout_top_k, hotspots, compression_stats, anchor_positions, tier1_hotspots, tier2_hotspots

    def predict(self, log_data: List[Dict], gt_step: Optional[int] = None, task_context: str = "") -> Dict[str, Any]:
        """
        MASPrism diagnosis flow

        Routing:
        - short-log (<8000 tokens): direct diagnosis
        - long-log (>=8000 tokens): two-stage MASPrism flow
        - routing_mode: try_standard_first / too_long_fallback
        """
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        original_steps = len(log_data)
        sgaz_triggered = False
        hotspots = []
        tier1_hotspots = []
        tier2_hotspots = []
        compression_stats = {}
        anchor_positions = []


        if self.no_compression:
            print("[SGAZ] no_compression=True: using raw trace with NLL and attention")
            sgaz_triggered = False

            idx_mapping = {i: i for i in range(len(log_data))}
            rebuilt_log = log_data

            num_symptoms = adaptive_num_symptoms(len(log_data))
            guided_log = [{
                'role': 'system',
                'content': _augment_prompt_with_task_context(
                    '[System] The following execution log contains an error. Analyze which step is the root cause.',
                    task_context,
                )
            }] + log_data.copy()

            input_ids, step_ranges, step_mapping = preprocess_log(guided_log, self.tokenizer, use_ssc=self.use_ssc, no_truncate=self.no_truncate)


            max_ctx = getattr(self.model.config, 'max_position_embeddings', 32768)
            if input_ids.shape[1] > max_ctx:
                print(f"[Warning] no_compression mode: tokens {input_ids.shape[1]} > max_ctx {max_ctx}, truncating...")

                input_ids = input_ids[:, :max_ctx]
                step_ranges = [(s, min(e, max_ctx-1)) for s, e in step_ranges if s < max_ctx]

            print(f"[SGAZ] no_compression mode tokens: {input_ids.shape[1]}")


            all_step_energies, step_attn_matrix = self.compute_energy_and_attention(input_ids, step_ranges)
            step_energies = all_step_energies[1:]
            num_original_steps = len(step_ranges) - 1


            symptom_min_gap = resolve_symptom_min_gap(num_original_steps)
            symptom_indices, symptom_details = detect_multi_symptoms(
                log_data, step_energies, num_symptoms=num_symptoms, min_gap=symptom_min_gap, return_details=True
            )

            if not symptom_indices:
                symptom_indices = [num_original_steps - 1]


            adjusted_attn_matrix = step_attn_matrix[1:, 1:]
            fused_scores = defaultdict(float)

            _std_alpha = _length_norm_exponent(num_original_steps)
            _std_avg_flows = []
            for _si in symptom_indices:
                if _si < adjusted_attn_matrix.shape[0] and _si > 0:
                    _avg = float(adjusted_attn_matrix[_si].numpy()[:_si].mean()) + 1e-9
                    _std_avg_flows.append(_avg)
            if _std_avg_flows:
                _std_sorted = sorted(_std_avg_flows)
                _std_nf_q = SGAZ_CONFIG.get("noise_floor_quantile", 0.1)
                _std_nf_idx = max(0, int(len(_std_sorted) * _std_nf_q) - 1)
                _std_noise_floor = _std_sorted[_std_nf_idx]
            else:
                _std_noise_floor = 1e-9

            for chain_idx, symptom_idx in enumerate(symptom_indices):
                if symptom_idx >= adjusted_attn_matrix.shape[0]:
                    continue
                symptom_attn = adjusted_attn_matrix[symptom_idx].numpy()
                symptom_energy = step_energies[symptom_idx]
                _cw_gate = _trajectory_gate(num_original_steps)
                chain_weight = 1.0 / ((chain_idx + 1) ** 0.5) if _cw_gate > 0.7 else 1.0 / (chain_idx + 1)
                avg_flow = symptom_attn[:symptom_idx].mean() + 1e-9
                avg_flow_safe = max(avg_flow, _std_noise_floor)

                chain_scores = []
                for k in range(symptom_idx):
                    flow = float(symptom_attn[k])
                    root_energy = step_energies[k]
                    gradient = max(0, symptom_energy - root_energy)
                    base_score = flow / (avg_flow_safe ** _std_alpha) if _std_alpha > 0 else flow
                    raw_score = base_score * (gradient + 1.0)
                    chain_scores.append((k, raw_score))

                chain_scores.sort(key=lambda x: x[1], reverse=True)
                for rank, (k, raw_score) in enumerate(chain_scores[:10]):
                    rank_weight = 1.0 / (rank + 1)
                    fused_scores[k] += raw_score * chain_weight * rank_weight

            final_scores = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
            top_k = [x[0] for x in final_scores[:10]]

            if not top_k:
                top_k = [num_original_steps - 1]

            return {
                "top_k": top_k,
                "scores": dict(final_scores[:10]),
                "sgaz_info": {
                    "sgaz_triggered": False,
                    "mode": "no_compression",
                    "original_tokens": input_ids.shape[1],
                    "symptom_indices": symptom_indices,
                    "standard_attn_layers_used": list(self.causal_head_indices.keys()) if self.causal_head_indices else [],
                },
                "scout_top_k": top_k,
                "expert_top_k": top_k,
                "gt_in_symptoms": gt_step in symptom_indices if gt_step is not None else False,
                "gt_symptom_rank": symptom_indices.index(gt_step) + 1 if gt_step in symptom_indices else -1,
            }


        routing_mode = SGAZ_CONFIG.get("routing_mode", "default")
        _force = getattr(self, '_force_sgaz', False)


        prefer_sgaz = False
        if _force:
            print(f"[SGAZ] force_sgaz=True; using the two-stage MASPrism flow")
            prefer_sgaz = True
        elif routing_mode == "try_standard_first":

            limit = SGAZ_CONFIG.get("standard_flow_max_chars", 1500)
            threshold = SGAZ_CONFIG.get("method_a_threshold", 14000)

            truncated_len = sum(min(len(s.get('content', '')), limit) for s in log_data)
            est_tokens = truncated_len / 3.5
            if est_tokens > threshold:
                print(f"[Routing-A] truncated estimate {est_tokens:.0f} tok > {threshold} (limit={limit}) -> SGAZ")
                prefer_sgaz = True
            else:
                print(f"[Routing-A] truncated estimate {est_tokens:.0f} tok ≤ {threshold} (limit={limit}) -> standard flow")
        elif routing_mode == "step_threshold":
            step_threshold = SGAZ_CONFIG.get("routing_threshold_steps", 0)
            if len(log_data) > step_threshold:
                print(f"[Routing-Steps] len(log_data) = {len(log_data)} > {step_threshold} -> SGAZ")
                prefer_sgaz = True
            else:
                print(f"[Routing-Steps] len(log_data) = {len(log_data)} ≤ {step_threshold} -> standard flow")
        else:

            if self.sgaz_compressor and self.sgaz_compressor.should_use_sgaz(log_data):
                print(f"[SGAZ] Trace is long; using the two-stage MASPrism flow")
                prefer_sgaz = True


        expert_result = {}


        if prefer_sgaz:
            sgaz_triggered = True
            expert_result, scout_top_k, hotspots, compression_stats, anchor_positions, tier1_hotspots, tier2_hotspots = self._run_sgaz_pipeline(
                log_data, gt_step, task_context=task_context
            )
            if "error" in expert_result: return expert_result


        else:
            print(f"[SGAZ] Trace is short; using the standard flow")

            idx_mapping = {i: i for i in range(len(log_data))}
            rebuilt_log = log_data

            num_symptoms = adaptive_num_symptoms(len(log_data))
            guided_log = [{
                'role': 'system',
                'content': _augment_prompt_with_task_context(
                    '[System] The following execution log contains an error. Analyze which step is the root cause.',
                    task_context,
                )
            }] + log_data.copy()

            input_ids, step_ranges, step_mapping = preprocess_log(guided_log, self.tokenizer, use_ssc=self.use_ssc, no_truncate=self.no_truncate)


            if input_ids.shape[1] > 32000:
                if routing_mode == "too_long_fallback":
                    print(f"[Routing-C] Standard flow tokens {input_ids.shape[1]} > 32K, falling back to SGAZ")
                    sgaz_triggered = True
                    expert_result, scout_top_k, hotspots, compression_stats, anchor_positions, tier1_hotspots, tier2_hotspots = self._run_sgaz_pipeline(
                        log_data, gt_step, task_context=task_context
                    )
                    if "error" in expert_result: return expert_result

                else:
                    return {"error": "TOO_LONG", "top_k": [], "scores": [], "rich_analysis": None}
            else:

                all_step_energies, step_attn_matrix = self.compute_energy_and_attention(input_ids, step_ranges)
                step_energies = all_step_energies[1:]
                step_attn_matrix = step_attn_matrix[1:, 1:]
                num_original_steps = len(step_ranges) - 1
                symptom_min_gap = resolve_symptom_min_gap(num_original_steps)

                symptom_indices, symptom_details = detect_multi_symptoms(
                    log_data, step_energies, num_symptoms=num_symptoms, min_gap=symptom_min_gap, return_details=True
                )

                if not symptom_indices:
                    symptom_indices = [num_original_steps - 1]
                    symptom_details = [{
                        "idx": num_original_steps - 1,
                        "raw_energy": step_energies[-1] if step_energies else 0.0,
                        "keyword_boost": 1.0,
                        "position_boost": 1.0,
                        "final_score": step_energies[-1] if step_energies else 0.0,
                        "content_preview": "",
                        "role": "unknown",
                        "matched_keywords": []
                    }]


                fused_scores = defaultdict(float)
                suspect_profiles = {}
                attribution_data = defaultdict(dict)
                avg_energy = sum(step_energies) / len(step_energies) if step_energies else 1.0
                symptom_votes = defaultdict(set)

                _std_alpha = _length_norm_exponent(num_original_steps)
                _std_avg_flows = []
                for _si in symptom_indices:
                    if _si < step_attn_matrix.shape[0] and _si > 0:
                        _avg = float(step_attn_matrix[_si].numpy()[:_si].mean()) + 1e-9
                        _std_avg_flows.append(_avg)
                if _std_avg_flows:
                    _std_sorted = sorted(_std_avg_flows)
                    _std_nf_q = SGAZ_CONFIG.get("noise_floor_quantile", 0.1)
                    _std_nf_idx = max(0, int(len(_std_sorted) * _std_nf_q) - 1)
                    _std_noise_floor = _std_sorted[_std_nf_idx]
                else:
                    _std_noise_floor = 1e-9

                for chain_idx, symptom_idx in enumerate(symptom_indices):
                    symptom_attn = step_attn_matrix[symptom_idx].numpy()
                    symptom_energy = step_energies[symptom_idx]
                    _cw_gate = _trajectory_gate(num_original_steps)
                    chain_weight = 1.0 / ((chain_idx + 1) ** 0.5) if _cw_gate > 0.7 else 1.0 / (chain_idx + 1)
                    avg_flow = symptom_attn[:symptom_idx].mean() + 1e-9
                    avg_flow_safe = max(avg_flow, _std_noise_floor)

                    chain_scores = []
                    for k in range(symptom_idx):
                        flow = float(symptom_attn[k])
                        root_energy = step_energies[k]
                        gradient = max(0, symptom_energy - root_energy)
                        base_score = flow / (avg_flow_safe ** _std_alpha) if _std_alpha > 0 else flow
                        raw_score = base_score * (gradient + 1.0)

                        chain_scores.append((k, raw_score))

                        if raw_score > 0.001:
                            if symptom_idx not in attribution_data[k] or raw_score > attribution_data[k][symptom_idx].get("score", 0):
                                attribution_data[k][symptom_idx] = {
                                    "score": raw_score,
                                    "flow": flow,
                                    "gradient": gradient,
                                    "chain_weight": chain_weight
                                }


                        is_high_surprise = root_energy > (avg_energy * 1.2)
                        attn_strength = flow / avg_flow
                        is_strong_cause = attn_strength > 2.0

                        if is_high_surprise and is_strong_cause:
                            p_type = "CHAOTIC_FAILURE"
                            evidence = f"High Uncertainty & High Causal Impact."
                        elif is_high_surprise:
                            p_type = "INTRINSIC_ERROR"
                            evidence = f"High Model Perplexity."
                        elif is_strong_cause:
                            p_type = "SILENT_KILLER"
                            evidence = f"Normal but strongly triggered symptom."
                        else:
                            p_type = "WEAK_CORRELATION"
                            evidence = "Weak correlation."

                        current_chain_score = raw_score * chain_weight
                        if k not in suspect_profiles or current_chain_score > suspect_profiles[k]["max_score"]:
                            suspect_profiles[k] = {
                                "type": p_type,
                                "evidence": evidence,
                                "symptom": symptom_idx,
                                "max_score": current_chain_score,
                                "attn_strength": round(attn_strength, 2)
                            }

                    chain_scores.sort(key=lambda x: x[1], reverse=True)

                    for rank, (k, raw_score) in enumerate(chain_scores[:10]):
                        if rank < 5:
                            symptom_votes[k].add(symptom_idx)
                        rank_weight = 1.0 / (rank + 1)
                        fused_scores[k] += raw_score * chain_weight * rank_weight

                consensus_info = {}
                for k, voters in symptom_votes.items():
                    if len(voters) >= 2:
                        consensus_bonus = 1 + 0.3 * len(voters)
                        fused_scores[k] *= consensus_bonus
                        consensus_info[k] = {
                            "num_voters": len(voters),
                            "voter_symptoms": list(voters),
                            "bonus_multiplier": round(consensus_bonus, 2)
                        }

                final_scores = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)

                top_k = [x[0] for x in final_scores[:10]]

                if not top_k:
                    fallback = [(k, step_energies[k]) for k in range(1, num_original_steps)]
                    fallback.sort(key=lambda x: x[1], reverse=True)
                    top_k = [x[0] for x in fallback[:10]]
                    final_scores = fallback

                final_profiles = {
                    k: {
                        "type": v["type"],
                        "evidence": v["evidence"],
                        "related_symptom": v["symptom"],
                        "attn_strength": v.get("attn_strength", 0)
                    }
                    for k, v in suspect_profiles.items()
                }
                related_symptoms = {k: v["related_symptom"] for k, v in final_profiles.items()}


                expert_result = {
                    "top_k": top_k,
                    "scores": final_scores,
                    "symptom_details": symptom_details,
                    "attribution_data": dict(attribution_data),
                    "fused_scores": dict(fused_scores),
                    "consensus_info": consensus_info,
                    "suspect_profiles": final_profiles,
                    "related_symptoms": related_symptoms,
                    "step_energies": list(step_energies),
                }


        top_k = expert_result["top_k"]
        final_scores = expert_result["scores"]
        symptom_details = expert_result["symptom_details"]
        attribution_data = expert_result["attribution_data"]
        fused_scores = expert_result["fused_scores"]
        consensus_info = expert_result["consensus_info"]
        final_profiles = expert_result["suspect_profiles"]
        related_symptoms = expert_result["related_symptoms"]
        step_energies = expert_result["step_energies"]


        sgaz_info = {
            "sgaz_triggered": sgaz_triggered,
            "hotspots": hotspots,
            "tier1_hotspots": tier1_hotspots if sgaz_triggered else [],
            "tier2_hotspots": tier2_hotspots if sgaz_triggered else [],
            "compression_stats": compression_stats,
            "thinking_anchors": {
                "enabled": SGAZ_CONFIG.get("enable_thinking_anchors", False),
                "anchor_role": SGAZ_CONFIG.get("anchor_role", "anchor"),
                "anchor_positions": anchor_positions if sgaz_triggered else []
            }
        }


        rich_analysis = {"consensus_verification": consensus_info}
        result = {
            "top_k": top_k,
            "scores": final_scores,
            "symptom_indices": [s["idx"] for s in symptom_details],
            "num_symptoms_used": len(symptom_details),
            "related_symptoms": related_symptoms,
            "suspect_profiles": final_profiles,
            "rich_analysis": rich_analysis,
            "sgaz_info": sgaz_info,
            "step_energies": expert_result.get("step_energies", []),
        }


        if sgaz_triggered:
            result["rebuilt_log"] = expert_result.get("rebuilt_log", [])
            result["idx_mapping"] = expert_result.get("idx_mapping", {})
        if sgaz_triggered:
            result["gt_in_symptoms"] = expert_result.get("gt_in_symptoms", False)
            result["gt_symptom_rank"] = expert_result.get("gt_symptom_rank", -1)
            result["gt_attention_ranks"] = expert_result.get("gt_attention_ranks", [])


        if sgaz_triggered:
            result["scout_top_k"] = scout_top_k
            result["expert_top_k"] = top_k
        else:

            result["scout_top_k"] = top_k
            result["expert_top_k"] = top_k

        return result





def diagnose(
    log_data: List[Dict],
    method: str = "sgaz",
    model_name: str = DEFAULT_MODEL,
    use_ssc: bool = False,
    verbose: bool = True,
    layer_range: Tuple[float, float] = (0.8, 1.0),
    hf_endpoint: Optional[str] = None,
    force_online: bool = False,
    chunk_size: int = 512,
) -> Dict[str, Any]:
    start_time = time.time()

    if verbose:
        print(f"\n{'='*60}\nMASPrism Diagnosis\n{'='*60}")
        print(f"Method: {method} | Model: {model_name}")

    model_manager = ModelManager(model_name, hf_endpoint=hf_endpoint, force_online=force_online)
    model_manager.load(start_ratio=layer_range[0], end_ratio=layer_range[1])

    if method.lower() == "sgaz":
        diagnoser = SGAZPipeline(model_manager, chunk_size=chunk_size, use_ssc=use_ssc)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'sgaz'.")

    if verbose: print(f"\n[Diagnosing...]")
    result = diagnoser.predict(log_data)
    model_manager.unload()

    elapsed = time.time() - start_time
    result["elapsed_time"] = elapsed

    if verbose:
        print(f"\n{'='*60}\nDIAGNOSIS RESULT\n{'='*60}")
        print(f"Top-5 Candidates: {result.get('top_k', [])}")
        print(f"Symptoms: {result.get('symptom_indices', [])}")
        sgaz_info = result.get('sgaz_info', {})
        if sgaz_info.get('sgaz_triggered'):
            print(f"SGAZ Hotspots: {sgaz_info.get('hotspots', [])}")
        print(f"Time: {elapsed:.2f}s")
        print(f"{'='*60}")

    return result





def _numeric_stem_sort_key(path: str) -> Tuple[int, str]:
    stem = os.path.splitext(os.path.basename(path))[0]
    return (int(stem), stem) if stem.isdigit() else (10**9, stem)


def load_local_who_when_subset(local_dir: str, subset: str) -> List[Dict[str, Any]]:
    subset_dir = os.path.join(local_dir, subset)
    if not os.path.isdir(subset_dir):
        raise FileNotFoundError(f"Local Who&When subset dir not found: {subset_dir}")
    files = sorted(glob.glob(os.path.join(subset_dir, "*.json")), key=_numeric_stem_sort_key)
    samples = []
    for fpath in files:
        with open(fpath, "r", encoding="utf-8") as f:
            samples.append(json.load(f))
    return samples


def _zoom_dump_filename(sample: Dict[str, Any]) -> str:
    question_id = sample.get("question_ID") or ""
    if question_id:
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(question_id))
        return f"{safe}.json"
    return f"sample_{sample.get('id', 'unknown')}.json"


def _save_zoom_log_dump(out_dir: str, sample: Dict[str, Any], original_log: List[Dict], stage1_result: Dict[str, Any]) -> Optional[str]:
    rebuilt_log = stage1_result.get("rebuilt_log")
    if not isinstance(rebuilt_log, list) or not rebuilt_log:
        return None

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, _zoom_dump_filename(sample))
    payload = {
        "sample_id": sample.get("id"),
        "question_ID": sample.get("question_ID", ""),
        "question": sample.get("question", ""),
        "gt_step": sample.get("gt_step"),
        "original_num_steps": len(original_log),
        "rebuilt_num_steps": len(rebuilt_log),
        "sgaz_info": stage1_result.get("sgaz_info", {}),
        "scout_top_k": stage1_result.get("scout_top_k", []),
        "expert_top_k": stage1_result.get("expert_top_k", []),
        "idx_mapping": stage1_result.get("idx_mapping", {}),
        "rebuilt_log": rebuilt_log,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    return out_path


def _load_zoom_log_dump(in_dir: str, sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    path = os.path.join(in_dir, _zoom_dump_filename(sample))
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        zoom_dump = json.load(f)


    idx_mapping = zoom_dump.get("idx_mapping") or {}
    if isinstance(idx_mapping, dict):
        coerced: Dict[int, int] = {}
        for k, v in idx_mapping.items():
            try:
                kk = int(k)
                vv = int(v)
            except Exception:
                continue
            coerced[kk] = vv
        zoom_dump["idx_mapping"] = coerced
    else:
        zoom_dump["idx_mapping"] = {}


    scout_top_k = zoom_dump.get("scout_top_k") or []
    if isinstance(scout_top_k, list):
        zoom_dump["scout_top_k"] = [int(x) for x in scout_top_k if isinstance(x, (int, str)) and str(x).lstrip("-").isdigit()]
    else:
        zoom_dump["scout_top_k"] = []

    return zoom_dump


def _run_expert_only_from_zoom_dump(diagnoser: "SGAZPipeline", sample: Dict[str, Any], zoom_dump: Dict[str, Any]) -> Dict[str, Any]:
    rebuilt_log = zoom_dump.get("rebuilt_log")
    if not isinstance(rebuilt_log, list) or not rebuilt_log:
        return {"error": "INVALID_ZOOM_DUMP", "top_k": [], "scores": [], "rich_analysis": None}

    idx_mapping = zoom_dump.get("idx_mapping") or {}
    scout_top_k = zoom_dump.get("scout_top_k") or []
    sgaz_info = dict(zoom_dump.get("sgaz_info") or {})
    sgaz_info["sgaz_triggered"] = True

    gt_step = sample.get("gt_step", None)
    expert_result = diagnoser._run_expert_pass(
        sample["log_data"],
        rebuilt_log,
        idx_mapping,
        gt_step,
        task_context=sample.get("question", ""),
    )
    if not isinstance(expert_result, dict) or expert_result.get("error"):

        if isinstance(expert_result, dict):
            expert_result.setdefault("top_k", [])
            expert_result.setdefault("scores", [])
            expert_result.setdefault("rich_analysis", None)
            expert_result.setdefault("sgaz_info", sgaz_info)
            return expert_result
        return {"error": "EXPERT_FAILED", "top_k": [], "scores": [], "rich_analysis": None, "sgaz_info": sgaz_info}

    top_k = expert_result.get("top_k", []) or []
    final_scores = expert_result.get("scores", []) or []
    symptom_details = expert_result.get("symptom_details", []) or []
    attribution_data = expert_result.get("attribution_data", {}) or {}
    fused_scores = expert_result.get("fused_scores", {}) or {}
    consensus_info = expert_result.get("consensus_info", {}) or {}
    step_energies = expert_result.get("step_energies", []) or []


    rich_analysis = {"consensus_verification": consensus_info}

    return {
        "top_k": top_k,
        "scores": final_scores,
        "symptom_indices": [s["idx"] for s in symptom_details],
        "num_symptoms_used": len(symptom_details),
        "related_symptoms": expert_result.get("related_symptoms", {}),
        "suspect_profiles": expert_result.get("suspect_profiles", {}),
        "rich_analysis": rich_analysis,
        "sgaz_info": sgaz_info,
        "step_energies": step_energies,
        "rebuilt_log": rebuilt_log,
        "idx_mapping": idx_mapping,
        "scout_top_k": scout_top_k,
        "expert_top_k": top_k,
        "gt_in_symptoms": expert_result.get("gt_in_symptoms", False),
        "gt_symptom_rank": expert_result.get("gt_symptom_rank", -1),
        "gt_attention_ranks": expert_result.get("gt_attention_ranks", []),
    }





def backfill_agent_level_metrics(
    result_json_path: str,
    subset: str,
    who_when_local_dir: str,
) -> Dict[str, Any]:
    """Patch an existing Who&When result JSON with canonical agent-level metrics."""
    with open(result_json_path, "r", encoding="utf-8") as f:
        result_data = json.load(f)

    dataset = load_local_who_when_subset(who_when_local_dir, subset)
    sample_lookup: Dict[Any, Dict[str, Any]] = {}
    for idx, sample in enumerate(dataset):
        question_id = sample.get("question_ID") or sample.get("question_id") or ""
        sample_lookup[idx] = sample
        if question_id:
            sample_lookup[question_id] = sample

    logs = result_data.get("detailed_logs", [])
    total = 0
    hit_count = 0

    for log_entry in logs:
        sample_obj = sample_lookup.get(log_entry.get("sample_id"))
        if sample_obj is None:
            sample_obj = sample_lookup.get(log_entry.get("question_ID", ""))
        if sample_obj is None:
            continue

        gt_agent = _normalize_agent_name(sample_obj.get("mistake_agent"))
        pred_agent = _compute_agent_prediction(sample_obj.get("history", []), log_entry.get("stage1_pred"))
        hit_agent = (pred_agent == gt_agent)

        log_entry["gt_agent"] = gt_agent
        log_entry["stage1_pred_agent"] = pred_agent
        log_entry["hit_agent"] = hit_agent

        total += 1
        if hit_agent:
            hit_count += 1

    stage1_metrics = result_data.setdefault("global_summary", {}).setdefault("metrics", {}).setdefault("stage1", {})
    stage1_metrics["agent_level_acc"] = round(hit_count / total * 100, 2) if total else 0
    stage1_metrics["agent_level_count"] = hit_count
    stage1_metrics["agent_level_total"] = total

    with open(result_json_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=2, ensure_ascii=False)

    print(f"[Agent-Level Backfill] {subset}: {hit_count}/{total} = {stage1_metrics['agent_level_acc']:.2f}%")
    print(f"[Agent-Level Backfill] Updated: {result_json_path}")
    return {
        "subset": subset,
        "agent_level_acc": stage1_metrics["agent_level_acc"],
        "agent_level_count": hit_count,
        "agent_level_total": total,
        "result_json_path": result_json_path,
    }


def run_evaluation(
    subset: str = "Algorithm-Generated",
    method: str = "sgaz",
    model_key: str = "qwen3-0.6b",
    use_ssc: bool = False,
    limit: int = 20,
    use_verifier: bool = False,
    use_api: bool = False,
    api_model: str = "qwen-max",
    layer_range: Tuple[float, float] = (0.8, 1.0),
    hf_endpoint: Optional[str] = None,
    force_online: bool = False,
    chunk_size: int = 512,
    force_sgaz: bool = False,
    env_profile: Optional[str] = None,
    routing_mode_override: Optional[str] = None,
    scout_max_tokens_override: Optional[int] = None,
    model_path: Optional[str] = None,
    dump_zoom_logs_dir: Optional[str] = None,
    use_zoom_logs_dir: Optional[str] = None,
    who_when_local_dir: Optional[str] = None,
    energy_only: bool = False,
    no_compression: bool = False,
    no_truncate: bool = False,
    use_all_mixed_attn_layers: bool = True,
    stream_attn_layers: bool = False,
    run_tag: Optional[str] = None,
) -> Dict[str, Any]:
    print(f"\n{'='*80}\nMASPrism Evaluation: {subset}\n{'='*80}")


    if energy_only:
        print("\n[!] ENERGY-ONLY MODE: Skipping attention computation, using Energy only")
    if no_compression:
        print("\n[!] NO-COMPRESSION MODE: Using full log directly without SGAZ compression")
    if stream_attn_layers:
        print("\n[!] STREAM-ATTN MODE: Capture attention per selected layer and drop layer outputs early")


    print("\n[1] Loading Dataset...")
    if who_when_local_dir and subset in {"Algorithm-Generated", "Hand-Crafted"}:
        ds = load_local_who_when_subset(who_when_local_dir, subset)
        print(f"    Using local Who&When copy: {who_when_local_dir}/{subset}")
    else:
        raise ValueError(
            "Set --who_when_local_dir to a local Who&When checkout from "
            "https://github.com/ag2ai/Agents_Failure_Attribution/tree/main."
        )


    print("\n[2] Loading Model...")

    model_name = None
    if model_path and os.path.isdir(model_path):
        print(f"[ModelManager] Using local model_path argument: {model_path}")
        model_name = model_path
    else:
        model_path_override = os.environ.get("MACE_MODEL_PATH_OVERRIDE")
        if model_path_override and os.path.isdir(model_path_override):
            print(f"[ModelManager] Using local override: {model_path_override}")
            model_name = model_path_override
        else:
            model_name = MODEL_CONFIGS[model_key]["name"]
    model_manager = ModelManager(model_name, hf_endpoint=hf_endpoint, force_online=force_online,
                                  use_all_mixed_attn_layers=use_all_mixed_attn_layers)
    model_manager.load(start_ratio=layer_range[0], end_ratio=layer_range[1])

    diagnoser = SGAZPipeline(model_manager, chunk_size=chunk_size, use_ssc=use_ssc,
                             energy_only=energy_only, no_compression=no_compression, no_truncate=no_truncate,
                             stream_attn_layers=stream_attn_layers)


    profile = SGAZ_TOPOLOGY_PROFILES.get(
        subset,
        SGAZ_TOPOLOGY_PROFILES.get("QA" if subset == "gaia" else subset, SGAZ_TOPOLOGY_PROFILES["Algorithm-Generated"]),
    )
    if env_profile == "temporal":
        profile = SGAZ_TOPOLOGY_PROFILES["Hand-Crafted"]
    elif env_profile == "spatial":
        profile = SGAZ_TOPOLOGY_PROFILES["Algorithm-Generated"]

    effective_env_profile = env_profile or profile.env_profile
    effective_routing_mode = "force_sgaz" if force_sgaz else (routing_mode_override or profile.routing_mode)
    effective_symptom_ratio = profile.symptom_ratio
    effective_standard_char_limit = profile.standard_char_limit
    effective_scout_max_tokens = scout_max_tokens_override if scout_max_tokens_override is not None else profile.scout_max_tokens
    effective_dynamic_budget = profile.enable_dynamic_budget if scout_max_tokens_override is None else False


    SGAZ_CONFIG["routing_mode"] = effective_routing_mode
    SGAZ_CONFIG["symptom_ratio"] = effective_symptom_ratio
    SGAZ_CONFIG["standard_flow_max_chars"] = effective_standard_char_limit

    if diagnoser.sgaz_compressor:
        diagnoser.sgaz_compressor.ENABLE_DYNAMIC_SCOUT_BUDGET = effective_dynamic_budget
        diagnoser.sgaz_compressor.SCOUT_MAX_TOKENS_PER_STEP = effective_scout_max_tokens
        diagnoser.sgaz_compressor.FULL_CONTENT_CHAR_LIMIT = effective_standard_char_limit

    print(f"\n[Topology Profile Activated]: {subset} -> {effective_env_profile.upper()}")
    print(f"  ├─ Routing Mode: {effective_routing_mode}")
    print(f"  ├─ Symptom Ratio: {effective_symptom_ratio}")
    print(
        f"  ├─ Symptom Min Gap: <= {SGAZ_CONFIG.get('symptom_min_gap_disable_upto_steps', 10)} steps -> 0; "
        f"> that -> {SGAZ_CONFIG.get('symptom_min_gap', 2)}"
    )
    print(f"  ├─ Scout Budget: max {effective_scout_max_tokens} tokens (Dynamic? {effective_dynamic_budget})")
    print(f"  └─ Standard Limit: {effective_standard_char_limit} chars/step")

    diagnoser._force_sgaz = (effective_routing_mode == "force_sgaz")


    print("\n[3] Filtering Valid Samples...")
    valid_samples = []
    for i, sample in enumerate(ds):
        if limit > 0 and len(valid_samples) >= limit: break
        log_data = sample['history']
        gt_step = sample.get('mistake_step', None)
        gt_agent = _normalize_agent_name(sample.get('mistake_agent'))
        question = sample.get('question') or sample.get('intent') or ""

        if gt_step is None: continue
        if isinstance(gt_step, str):
            try: gt_step = int(gt_step)
            except: continue

        question_id = sample.get('question_ID') or sample.get('question_id') or ""
        valid_samples.append({
            'id': i,
            'log_data': log_data,
            'gt_step': gt_step,
            'gt_agent': gt_agent,
            'num_steps': len(log_data),
            'question': question,
            'question_ID': question_id
        })
    print(f"    Found {len(valid_samples)} valid samples")


    verifier = None
    if use_verifier and VERIFIER_AVAILABLE:
        verifier = MACEVerifier(model_manager)
        print(f"    Local Verifier initialized")


    print("\n[4] Running Evaluation...")
    eval_start_time = time.time()
    results = {
        "total": 0, "s1_top1": 0, "s1_top3": 0, "s1_top5": 0, "s2_top1": 0,
        "s1_agent_hit": 0,
        "sgaz_triggered_count": 0, "failures": [], "logs": [],
        "scout_top1": 0, "scout_top3": 0, "scout_top5": 0,
        "expert_top1": 0, "expert_top3": 0, "expert_top5": 0,

        "consistent_success": 0,
        "rescued": 0,
        "degraded": 0,
        "consistent_failure": 0,
        "core_size_sum": 0,
        "fringe_size_sum": 0,
        "support_size_sum": 0,
        "gt_in_core_count": 0,
        "gt_in_fringe_count": 0,
        "gt_in_support_count": 0
    }

    for sample in tqdm(valid_samples, desc="Evaluating"):
        try:
            gt = sample['gt_step']

            if use_zoom_logs_dir:
                zoom_dump = _load_zoom_log_dump(use_zoom_logs_dir, sample)
                if not zoom_dump:
                    raise FileNotFoundError(f"Zoom dump not found: {_zoom_dump_filename(sample)} in {use_zoom_logs_dir}")
                stage1_result = _run_expert_only_from_zoom_dump(diagnoser, sample, zoom_dump)
            else:

                stage1_result = diagnoser.predict(
                    sample['log_data'],
                    gt_step=gt,
                    task_context=sample.get('question', ''),
                )
            if isinstance(stage1_result, dict) and stage1_result.get("error"):
                results["failures"].append({
                    "id": sample.get("id"),
                    "question_ID": sample.get("question_ID", ""),
                    "error": stage1_result.get("error"),
                    "where": "stage1_result",
                })
                continue

            top_k = stage1_result.get("top_k", [])
            if not top_k:
                results["failures"].append({
                    "id": sample.get("id"),
                    "question_ID": sample.get("question_ID", ""),
                    "error": "EMPTY_TOP_K",
                    "where": "post_stage1",
                })
                continue

            if dump_zoom_logs_dir and stage1_result.get("sgaz_info", {}).get("sgaz_triggered"):
                _save_zoom_log_dump(dump_zoom_logs_dir, sample, sample["log_data"], stage1_result)

            s1_pred = top_k[0]
            pred_agent = _compute_agent_prediction(sample['log_data'], s1_pred)
            gt_agent = sample.get('gt_agent', 'unknown')
            results["total"] += 1


            if stage1_result.get("sgaz_info", {}).get("sgaz_triggered"):
                results["sgaz_triggered_count"] += 1
                core_hotspots = stage1_result.get("sgaz_info", {}).get("tier1_hotspots", [])
                support_hotspots = stage1_result.get("sgaz_info", {}).get("tier2_hotspots", [])
                fringe_hotspots = support_hotspots[: SGAZ_CONFIG.get("promoted_fringe_k", 2)]
                light_support_hotspots = support_hotspots[SGAZ_CONFIG.get("promoted_fringe_k", 2) :]
                results["core_size_sum"] += len(core_hotspots)
                results["fringe_size_sum"] += len(fringe_hotspots)
                results["support_size_sum"] += len(light_support_hotspots)
                if gt in core_hotspots:
                    results["gt_in_core_count"] += 1
                if gt in fringe_hotspots:
                    results["gt_in_fringe_count"] += 1
                if gt in light_support_hotspots:
                    results["gt_in_support_count"] += 1

            hit_top1 = (s1_pred == gt)
            hit_top3 = (gt in top_k[:3])
            hit_top5 = (gt in top_k[:5])

            if hit_top1: results["s1_top1"] += 1
            if hit_top3: results["s1_top3"] += 1
            if hit_top5: results["s1_top5"] += 1
            if pred_agent == gt_agent:
                results["s1_agent_hit"] += 1
            scout_top_k = stage1_result.get("scout_top_k", top_k)
            expert_top_k = stage1_result.get("expert_top_k", top_k)

            scout_pred = scout_top_k[0] if scout_top_k else -1
            expert_pred = expert_top_k[0] if expert_top_k else -1

            def _rank_in_topk(topk_list, target):
                if not topk_list:
                    return -1
                try:
                    return topk_list.index(target) + 1
                except ValueError:
                    return -1

            stage1_gt_rank = _rank_in_topk(top_k[:5], gt)
            scout_gt_rank = _rank_in_topk(scout_top_k[:5], gt)
            expert_gt_rank = _rank_in_topk(expert_top_k[:5], gt)

            scout_hit_top1 = (scout_pred == gt)
            scout_hit_top3 = (gt in scout_top_k[:3])
            scout_hit_top5 = (gt in scout_top_k[:5])

            expert_hit_top1 = (expert_pred == gt)
            expert_hit_top3 = (gt in expert_top_k[:3])
            expert_hit_top5 = (gt in expert_top_k[:5])

            if scout_hit_top1: results["scout_top1"] += 1
            if scout_hit_top3: results["scout_top3"] += 1
            if scout_hit_top5: results["scout_top5"] += 1

            if expert_hit_top1: results["expert_top1"] += 1
            if expert_hit_top3: results["expert_top3"] += 1
            if expert_hit_top5: results["expert_top5"] += 1


            if stage1_result.get("sgaz_info", {}).get("sgaz_triggered"):
                if scout_hit_top1 and expert_hit_top1:
                    results["consistent_success"] += 1
                elif not scout_hit_top1 and expert_hit_top1:
                    results["rescued"] += 1
                elif scout_hit_top1 and not expert_hit_top1:
                    results["degraded"] += 1
                else:
                    results["consistent_failure"] += 1


            s2_pred = s1_pred
            stage2_output = None
            if verifier and len(top_k) > 1:
                try:
                    s2_pred = verifier.verify(sample['log_data'], stage1_result, question=sample['question'])
                    stage2_output = {"final_pred": s2_pred}
                except Exception as e:
                    stage2_output = {"error": str(e)}
            if s2_pred == gt:
                results["s2_top1"] += 1

            rich_analysis = stage1_result.get("rich_analysis", {})

            log_entry = {
                "sample_id": sample['id'],
                "question": sample.get('question', ''),
                "question_ID": sample.get('question_ID', ''),
                "gt_step": gt,
                "gt_agent": gt_agent,
                "stage1_pred": s1_pred,
                "stage1_pred_agent": pred_agent,
                "stage1_top_k": top_k[:5],
                "stage1_gt_rank": stage1_gt_rank,
                "stage2_pred": s2_pred,
                "hit_top1": hit_top1,
                "hit_top3": hit_top3,
                "hit_top5": hit_top5,
                "hit_agent": pred_agent == gt_agent,
                "sgaz_triggered": stage1_result.get("sgaz_info", {}).get("sgaz_triggered", False),
                "rich_analysis": rich_analysis,
                "num_steps": len(sample.get("log_data", [])),
                "core_size": len(stage1_result.get("sgaz_info", {}).get("tier1_hotspots", [])),
                "fringe_size": len(stage1_result.get("sgaz_info", {}).get("tier2_hotspots", [])[: SGAZ_CONFIG.get("promoted_fringe_k", 2)]),
                "support_size": len(stage1_result.get("sgaz_info", {}).get("tier2_hotspots", [])[SGAZ_CONFIG.get("promoted_fringe_k", 2) :]),
                "gt_in_core": gt in stage1_result.get("sgaz_info", {}).get("tier1_hotspots", []),
                "gt_in_fringe": gt in stage1_result.get("sgaz_info", {}).get("tier2_hotspots", [])[: SGAZ_CONFIG.get("promoted_fringe_k", 2)],
                "gt_in_support": gt in stage1_result.get("sgaz_info", {}).get("tier2_hotspots", [])[SGAZ_CONFIG.get("promoted_fringe_k", 2) :],
                "gt_in_symptoms": stage1_result.get("gt_in_symptoms", False),
                "gt_symptom_rank": stage1_result.get("gt_symptom_rank", -1),
                "gt_attention_ranks": stage1_result.get("gt_attention_ranks", []),
                "scout_top_k": scout_top_k[:5] if scout_top_k else [],
                "expert_top_k": expert_top_k[:5] if expert_top_k else [],
                "scout_gt_rank": scout_gt_rank,
                "expert_gt_rank": expert_gt_rank,
                "scout_hit_top1": scout_hit_top1,
                "expert_hit_top1": expert_hit_top1,
                "complementarity": (
                    "consistent_success" if (scout_hit_top1 and expert_hit_top1) else
                    "rescued" if (not scout_hit_top1 and expert_hit_top1) else
                    "degraded" if (scout_hit_top1 and not expert_hit_top1) else
                    "consistent_failure"
                ) if stage1_result.get("sgaz_info", {}).get("sgaz_triggered") else "non_sgaz"
            }

            if stage2_output:
                log_entry["stage2_output"] = stage2_output

            results["logs"].append(log_entry)

        except Exception as e:
            results["failures"].append({"sample_id": sample.get('id', -1), "error": str(e)})
            continue

    model_manager.unload()

    eval_end_time = time.time()
    eval_duration = eval_end_time - eval_start_time


    total = results["total"]
    sgaz_count = results["sgaz_triggered_count"]
    if total > 0:
        print(f"\n{'='*60}\nRESULTS (MASPrism)\n{'='*60}")
        if sgaz_count > 0:
            print(f"SGAZ Triggered: {sgaz_count}/{total} ({sgaz_count/total*100:.1f}%)")

        print(f"\n--- Final Performance (Final Top-K) ---")
        print(f"Final Top-1: {results['s1_top1']/total*100:.1f}%")
        print(f"Final Top-3: {results['s1_top3']/total*100:.1f}%")
        print(f"Final Top-5: {results['s1_top5']/total*100:.1f}%")
        print(f"Agent-Level Acc: {results['s1_agent_hit']/total*100:.1f}%")
    else:
        print(f"\n[WARNING] No samples evaluated successfully!")
        print(f"Valid Samples in Filter: {len(valid_samples)}")
        print(f"Failures recorded: {len(results['failures'])}")
        if results['failures']:
            print(f"First Failure: {results['failures'][0]}")

    if total > 0:
        print(f"\n--- Two-Stage Performance (MASPrism-triggered samples only) ---")
        if sgaz_count > 0:
            print(f"Scout  Top-1: {results['scout_top1']/total*100:.1f}% ({results['scout_top1']}/{total})")
            print(f"Expert Top-1: {results['expert_top1']/total*100:.1f}% ({results['expert_top1']}/{total})")
            print(f"Scout  Top-5: {results['scout_top5']/total*100:.1f}%")
            print(f"Expert Top-5: {results['expert_top5']/total*100:.1f}%")

            print(f"\n--- Complementarity Matrix (Complementarity Matrix) ---")
            print(f"Consistent Success (Scout✓ Expert✓): {results['consistent_success']} ({results['consistent_success']/sgaz_count*100:.1f}%)")
            print(f"Rescued           (Scout✗ Expert✓): {results['rescued']} ({results['rescued']/sgaz_count*100:.1f}%)")
            print(f"Degraded          (Scout✓ Expert✗): {results['degraded']} ({results['degraded']/sgaz_count*100:.1f}%)")
            print(f"Consistent Failure(Scout✗ Expert✗): {results['consistent_failure']} ({results['consistent_failure']/sgaz_count*100:.1f}%)")
            print(f"Avg Fringe Size: {results['fringe_size_sum']/sgaz_count:.2f}")
            print(f"Avg Support Size: {results['support_size_sum']/sgaz_count:.2f}")
            print(f"GT in Core: {results['gt_in_core_count']}/{sgaz_count} ({results['gt_in_core_count']/sgaz_count*100:.1f}%)")
            print(f"GT in Fringe: {results['gt_in_fringe_count']}/{sgaz_count} ({results['gt_in_fringe_count']/sgaz_count*100:.1f}%)")
            print(f"GT in Support: {results['gt_in_support_count']}/{sgaz_count} ({results['gt_in_support_count']/sgaz_count*100:.1f}%)")


            net_gain = results['rescued'] - results['degraded']
            print(f"\n--- Conclusion ---")
            print(f"Expert pass net gain: {net_gain:+d} samples (Rescued - Degraded)")
            if net_gain > 0:
                print(f" Expert Pass adds value; keep the two-stage flow")
            elif net_gain < 0:
                print(f" Expert Pass hurts performance; adjust scout weighting or skip expert")
            else:
                print(f" Expert Pass is neutral; consider score fusion")

        if use_verifier:
            print(f"\nS2 Top-1 (Verifier): {results['s2_top1']/total*100:.1f}%")
        print(f"\nEval Time: {eval_duration:.1f}s")


    global_summary = {
        "evaluation_config": {
            "subset": subset,
            "method": "MASPrism",
            "model": model_name,
            "configuration_profile": "paper_default",
            "run_tag": run_tag,
            "use_ssc": use_ssc,
            "use_verifier": use_verifier,
            "api_model": api_model if use_api else None,
            "timestamp": datetime.datetime.now().isoformat()
        },
        "metrics": {
            "total_samples": total,
            "sgaz_triggered": results["sgaz_triggered_count"],
            "stage1": {
                "top1_acc": round(results['s1_top1']/total*100, 2) if total else 0,
                "top3_acc": round(results['s1_top3']/total*100, 2) if total else 0,
                "top5_acc": round(results['s1_top5']/total*100, 2) if total else 0,
                "agent_level_acc": round(results['s1_agent_hit']/total*100, 2) if total else 0,
                "top1_count": results['s1_top1'],
                "top3_count": results['s1_top3'],
                "top5_count": results['s1_top5'],
                "agent_level_count": results['s1_agent_hit'],
                "agent_level_total": total
            },
            "stage2": {
                "top1_acc": round(results['s2_top1']/total*100, 2) if total and use_verifier else None,
                "top1_count": results['s2_top1'] if use_verifier else None
            },
            "scout_pass": {
                "top1_acc": round(results['scout_top1']/total*100, 2) if total else 0,
                "top3_acc": round(results['scout_top3']/total*100, 2) if total else 0,
                "top5_acc": round(results['scout_top5']/total*100, 2) if total else 0,
                "top1_count": results['scout_top1'],
                "top3_count": results['scout_top3'],
                "top5_count": results['scout_top5']
            },
            "expert_pass": {
                "top1_acc": round(results['expert_top1']/total*100, 2) if total else 0,
                "top3_acc": round(results['expert_top3']/total*100, 2) if total else 0,
                "top5_acc": round(results['expert_top5']/total*100, 2) if total else 0,
                "top1_count": results['expert_top1'],
                "top3_count": results['expert_top3'],
                "top5_count": results['expert_top5']
            },
            "complementarity_matrix": {
                "consistent_success": results['consistent_success'],
                "rescued": results['rescued'],
                "degraded": results['degraded'],
                "consistent_failure": results['consistent_failure'],
                "net_gain": results['rescued'] - results['degraded']
            },
            "core_support_stats": {
                "avg_core_size": round(results['core_size_sum']/sgaz_count, 2) if sgaz_count else 0,
                "avg_fringe_size": round(results['fringe_size_sum']/sgaz_count, 2) if sgaz_count else 0,
                "avg_support_size": round(results['support_size_sum']/sgaz_count, 2) if sgaz_count else 0,
                "gt_in_core_count": results['gt_in_core_count'],
                "gt_in_core_rate": round(results['gt_in_core_count']/sgaz_count*100, 2) if sgaz_count else 0,
                "gt_in_fringe_count": results['gt_in_fringe_count'],
                "gt_in_fringe_rate": round(results['gt_in_fringe_count']/sgaz_count*100, 2) if sgaz_count else 0,
                "gt_in_support_count": results['gt_in_support_count'],
                "gt_in_support_rate": round(results['gt_in_support_count']/sgaz_count*100, 2) if sgaz_count else 0
            },
            "runtime_diagnostics": {
                "stream_fallback_count": diagnoser.stream_fallback_count,
                "peak_cuda_allocated_mb": round(diagnoser.peak_cuda_allocated_mb, 2),
                "peak_cuda_reserved_mb": round(diagnoser.peak_cuda_reserved_mb, 2)
            }
        },
        "failure_count": len(results["failures"]),
        "eval_duration_sec": round(eval_duration, 2)
    }

    failure_analysis = []
    success_analysis = []
    for log_entry in results["logs"]:
        if log_entry.get("hit_top1"):
            success_analysis.append({
                "sample_id": log_entry["sample_id"],
                "question_ID": log_entry.get("question_ID", ""),
                "gt_step": log_entry["gt_step"],
                "pred_step": log_entry["stage1_pred"],
                "sgaz_triggered": log_entry.get("sgaz_triggered", False)
            })
        else:
            rich = log_entry.get("rich_analysis", {})
            failure_entry = {
                "sample_id": log_entry["sample_id"],
                "question_ID": log_entry.get("question_ID", ""),
                "gt_step": log_entry["gt_step"],
                "pred_step": log_entry["stage1_pred"],
                "gt_rank": rich.get("diagnosis_summary", {}).get("gt_rank", -1),
                "hit_top3": log_entry.get("hit_top3", False),
                "hit_top5": log_entry.get("hit_top5", False),
                "sgaz_triggered": log_entry.get("sgaz_triggered", False),
                "stage1_gt_rank": log_entry.get("stage1_gt_rank", -1),
                "scout_gt_rank": log_entry.get("scout_gt_rank", -1),
                "expert_gt_rank": log_entry.get("expert_gt_rank", -1),
                "gt_in_symptoms": log_entry.get("gt_in_symptoms", False),
                "gt_symptom_rank": log_entry.get("gt_symptom_rank", -1)
            }
            candidate_profile = rich.get("candidate_profile", {})
            for key, profile in candidate_profile.items():
                if "(GT)" in key:
                    failure_entry["gt_profile"] = profile
                    break
            failure_analysis.append(failure_entry)

    final_output = {
        "global_summary": global_summary,
        "success_count": len(success_analysis),
        "failure_count": len(failure_analysis),
        "failure_analysis_brief": failure_analysis[:20],
        "detailed_logs": results["logs"],
        "raw_failures": results["failures"]
    }


    now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"result_sgaz_{subset.lower().replace('-', '_')}"
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(
        out_dir,
        f"masprism_{model_key}_n{total}_{now}{'_' + run_tag if run_tag else ''}.json"
    )

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            final_output,
            f,
            indent=2,
            ensure_ascii=False,
            default=lambda x: x.item() if hasattr(x, 'item') else str(x)
        )

    print(f"\nResults saved to: {out_file}")

    return {"metrics": {"stage1": {"top1_acc": results['s1_top1']/total*100 if total else 0}}}


def main():
    parser = argparse.ArgumentParser(description="Run MASPrism with the paper-default profile.")
    parser.add_argument("--eval", action="store_true", help="Run evaluation")
    parser.add_argument("--subset", type=str, default="Algorithm-Generated",
                        choices=["Algorithm-Generated", "Hand-Crafted", "both"])
    parser.add_argument("--model", type=str, default="qwen3-0.6b")
    parser.add_argument("--limit", type=int, default=20, help="Max samples to evaluate")
    parser.add_argument("--input", type=str, help="Input JSON file for single diagnosis")
    parser.add_argument("--output", type=str, help="Output file path")

    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Direct path to a local model directory (for example, /path/to/models/Qwen3-1.7B). Overrides --model.",
    )
    parser.add_argument("--run_tag", type=str, default=None,
                        help="Optional suffix for result filename to avoid collisions during A/B runs")
    parser.add_argument("--who_when_local_dir", type=str, default=None,
                        help="Load Who&When from a local directory, for example /path/to/WhoAndWhen")

    args = parser.parse_args()

    args.hf_endpoint = None
    args.force_online = False
    args.method = "sgaz"
    args.ssc = False
    args.verifier = False
    args.use_api = False
    args.api_model = "qwen-max"
    args.enable_anchors = False
    args.disable_anchors = False
    args.anchor_max_count = None
    args.force_sgaz = False
    args.energy_only = False
    args.no_compression = False
    args.use_all_mixed_attn_layers = True
    args.selective_attn_layers = False
    args.no_truncate = False
    args.layer_start = 0.8
    args.layer_end = 1.0
    args.chunk_size = 512
    args.routing_mode = "default"
    args.routing_threshold_steps = 0
    args.env_profile = None
    args.scout_max_tokens_per_step = None
    args.symptom_ratio = None
    args.stream_attn_layers = True
    args.promoted_fringe_k = None
    args.promoted_fringe_char_limit = None
    args.dump_zoom_logs_dir = None
    args.use_zoom_logs_dir = None
    args.backfill_agent_metrics_result_json = None
    args.backfill_agent_metrics_subset = None


    SGAZ_CONFIG["routing_mode"] = args.routing_mode
    SGAZ_CONFIG["routing_threshold_steps"] = args.routing_threshold_steps

    if args.symptom_ratio is not None:
        SGAZ_CONFIG["symptom_ratio"] = args.symptom_ratio
    if args.promoted_fringe_k is not None:
        SGAZ_CONFIG["promoted_fringe_k"] = args.promoted_fringe_k
    if args.promoted_fringe_char_limit is not None:
        SGAZ_CONFIG["promoted_fringe_char_limit"] = None if args.promoted_fringe_char_limit <= 0 else args.promoted_fringe_char_limit


    if args.env_profile == "spatial" and args.routing_mode == "default":
        SGAZ_CONFIG["routing_mode"] = "step_threshold"
        SGAZ_CONFIG["routing_threshold_steps"] = 30
    elif args.env_profile == "temporal" and args.routing_mode == "default":
        SGAZ_CONFIG["routing_mode"] = "step_threshold"
        SGAZ_CONFIG["routing_threshold_steps"] = 0

    if args.anchor_max_count is not None:
        SGAZ_CONFIG["anchor_max_count"] = args.anchor_max_count

    if args.disable_anchors:
        SGAZ_CONFIG["enable_thinking_anchors"] = False
    elif args.enable_anchors:
        SGAZ_CONFIG["enable_thinking_anchors"] = True

    if args.backfill_agent_metrics_result_json:
        if not args.backfill_agent_metrics_subset:
            raise ValueError("--backfill_agent_metrics_subset is required when backfilling agent metrics")
        if not args.who_when_local_dir:
            raise ValueError("--who_when_local_dir is required when backfilling agent metrics")
        backfill_agent_level_metrics(
            result_json_path=args.backfill_agent_metrics_result_json,
            subset=args.backfill_agent_metrics_subset,
            who_when_local_dir=args.who_when_local_dir,
        )
    elif args.eval:
        if args.subset == "both":
            print("Running BOTH subsets with optimal Topology Profiles...")
            run_evaluation("Algorithm-Generated", args.method, args.model, False, args.limit,
                          args.verifier, False, "qwen-max",
                          layer_range=(args.layer_start, args.layer_end),
                          hf_endpoint=args.hf_endpoint,
                          force_online=args.force_online,
                          chunk_size=args.chunk_size,
                          force_sgaz=args.force_sgaz,
                          env_profile="spatial",
                          routing_mode_override=None if args.routing_mode == "default" else args.routing_mode,
                          scout_max_tokens_override=args.scout_max_tokens_per_step,
                          model_path=args.model_path,
                          dump_zoom_logs_dir=args.dump_zoom_logs_dir,
                          use_zoom_logs_dir=args.use_zoom_logs_dir,
                          who_when_local_dir=args.who_when_local_dir,
                          energy_only=args.energy_only,
                          no_compression=args.no_compression,
                          no_truncate=args.no_truncate,
                          use_all_mixed_attn_layers=not args.selective_attn_layers,
                          stream_attn_layers=args.stream_attn_layers,
                          run_tag=args.run_tag)
            run_evaluation("Hand-Crafted", args.method, args.model, False, args.limit,
                          args.verifier, False, "qwen-max",
                          layer_range=(args.layer_start, args.layer_end),
                          hf_endpoint=args.hf_endpoint,
                          force_online=args.force_online,
                          chunk_size=args.chunk_size,
                          force_sgaz=args.force_sgaz,
                          env_profile="temporal",
                          routing_mode_override=None if args.routing_mode == "default" else args.routing_mode,
                          scout_max_tokens_override=args.scout_max_tokens_per_step,
                          model_path=args.model_path,
                          dump_zoom_logs_dir=args.dump_zoom_logs_dir,
                          use_zoom_logs_dir=args.use_zoom_logs_dir,
                          who_when_local_dir=args.who_when_local_dir,
                          energy_only=args.energy_only,
                          no_compression=args.no_compression,
                          no_truncate=args.no_truncate,
                          use_all_mixed_attn_layers=not args.selective_attn_layers,
                          stream_attn_layers=args.stream_attn_layers,
                          run_tag=args.run_tag)
        else:
            run_evaluation(args.subset, args.method, args.model, False, args.limit,
                          args.verifier, False, "qwen-max",
                          layer_range=(args.layer_start, args.layer_end),
                          hf_endpoint=args.hf_endpoint,
                          force_online=args.force_online,
                          chunk_size=args.chunk_size,
                          force_sgaz=args.force_sgaz,
                          env_profile=args.env_profile,
                          routing_mode_override=None if args.routing_mode == "default" else args.routing_mode,
                          scout_max_tokens_override=args.scout_max_tokens_per_step,
                          model_path=args.model_path,
                          dump_zoom_logs_dir=args.dump_zoom_logs_dir,
                          use_zoom_logs_dir=args.use_zoom_logs_dir,
                          who_when_local_dir=args.who_when_local_dir,
                          energy_only=args.energy_only,
                          no_compression=args.no_compression,
                          no_truncate=args.no_truncate,
                          use_all_mixed_attn_layers=not args.selective_attn_layers,
                          stream_attn_layers=args.stream_attn_layers,
                          run_tag=args.run_tag)
    elif args.input:
        with open(args.input, 'r', encoding='utf-8') as f:
            data = json.load(f)
        log_data = data if isinstance(data, list) else data['history']
        diagnose(log_data, args.method, MODEL_CONFIGS[args.model]["name"], False,
                layer_range=(args.layer_start, args.layer_end),
                hf_endpoint=args.hf_endpoint,
            force_online=args.force_online,
            chunk_size=args.chunk_size,
            stream_attn_layers=args.stream_attn_layers)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
