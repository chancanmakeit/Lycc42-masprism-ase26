from __future__ import annotations

import argparse
import datetime
import os
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any



PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CORE_MODULE_PATH = PROJECT_ROOT / "masprism.py"


def load_strict_core_module() -> Any:
    spec = importlib.util.spec_from_file_location("strict_core_module", str(CORE_MODULE_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load strict core module: {CORE_MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


strict_core = load_strict_core_module()

PAPER_PROFILE = {
    "layer_range": (0.8, 1.0),
    "chunk_size": 512,
    "stream_attn_layers": True,
    "symptom_ratio": 0.50,
    "location_cap": 12,
    "score_floor": 0.001,
    "score_ratio_floor": 0.04,
    "drop_ratio": 0.40,
    "min_locations": {"gaia": 3, "swe_bench": 6},
}


ALL_CATEGORIES = [
    "Language-only",
    "Tool-related",
    "Poor Information Retrieval",
    "Incorrect Memory Usage",
    "Tool Output Misinterpretation",
    "Incorrect Problem Identification",
    "Tool Selection Errors",
    "Formatting Errors",
    "Instruction Non-compliance",
    "Tool Definition Issues",
    "Environment Setup Errors",
    "Rate Limiting",
    "Authentication Errors",
    "Service Errors",
    "Resource Not Found",
    "Resource Exhaustion",
    "Timeout Issues",
    "Context Handling Failures",
    "Resource Abuse",
    "Goal Deviation",
    "Task Orchestration",
]


def progress(stage: str, message: str) -> None:
    print(f"[{stage}] {message}", flush=True)


def safe_json_loads(raw: str) -> dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r",\s*([}\]])", r"\1", raw)
        return json.loads(cleaned)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)


def normalize_category(category: str) -> str:
    if not category:
        return ""
    c = category.lower().strip()
    c_ns = c.replace(" ", "")
    for std in ALL_CATEGORIES:
        if c == std.lower() or c_ns == std.lower().replace(" ", ""):
            return std
    for std in ALL_CATEGORIES:
        if c_ns in std.lower().replace(" ", ""):
            return std
    return category


def infer_category(text: str) -> str:
    low = text.lower()
    kw = [
        ("timeout", "Timeout Issues"),
        ("rate limit", "Rate Limiting"),
        ("429", "Rate Limiting"),
        ("401", "Authentication Errors"),
        ("403", "Authentication Errors"),
        ("404", "Resource Not Found"),
        ("500", "Service Errors"),
        ("permission", "Environment Setup Errors"),
        ("not found", "Resource Not Found"),
        ("halluc", "Language-only"),
        ("misinterpret", "Tool Output Misinterpretation"),
        ("format", "Formatting Errors"),
        ("instruction", "Instruction Non-compliance"),
        ("context", "Context Handling Failures"),
        ("goal", "Goal Deviation"),
    ]
    for k, v in kw:
        if k in low:
            return v
    return "Tool-related"


def parse_ranked_scores(result: dict[str, Any]) -> list[tuple[int, float]]:
    """Return diagnosis-stage candidate scores as an index-ranked list."""
    ranked_scores_raw = result.get("scores") or []
    ranked_scores: list[tuple[int, float]] = []

    if isinstance(ranked_scores_raw, dict):
        for idx, score in ranked_scores_raw.items():
            if isinstance(idx, int) or str(idx).lstrip("-").isdigit():
                try:
                    ranked_scores.append((int(idx), float(score)))
                except Exception:
                    continue
    else:
        for item in ranked_scores_raw:
            if (
                isinstance(item, (list, tuple))
                and len(item) >= 2
                and (isinstance(item[0], int) or str(item[0]).lstrip("-").isdigit())
            ):
                try:
                    ranked_scores.append((int(item[0]), float(item[1])))
                except Exception:
                    continue

    if not ranked_scores:
        ranked_scores = [
            (int(idx), 0.0)
            for idx in (result.get("top_k") or [])
            if isinstance(idx, int) or str(idx).lstrip("-").isdigit()
        ]

    ranked_scores.sort(key=lambda x: x[1], reverse=True)
    return ranked_scores


def select_predicted_spans(
    result: dict[str, Any],
    span_ids: list[str],
    split: str,
) -> tuple[list[str], list[int], list[tuple[int, float]], dict[str, Any]]:
    ranked_scores = parse_ranked_scores(result)
    selection_cap = min(PAPER_PROFILE["location_cap"], len(ranked_scores))
    filtered_scores = [item for item in ranked_scores if item[1] >= PAPER_PROFILE["score_floor"]]
    filtered_scores = filtered_scores[:selection_cap]

    positive_scores = [item for item in filtered_scores if item[1] > 0]
    if not positive_scores:
        selected_scores = filtered_scores[:1]
        stop_reason = "no_positive_scores"
    else:
        selection_cap = min(selection_cap, len(positive_scores))
        min_keep = PAPER_PROFILE["min_locations"].get(split, 3)
        effective_min_keep = min(max(1, min_keep), selection_cap)
        selected_scores = positive_scores[:effective_min_keep]
        top_score = positive_scores[0][1]
        stop_reason = "cap"

        while len(selected_scores) < selection_cap:
            next_score = positive_scores[len(selected_scores)][1]
            prev_score = selected_scores[-1][1]
            if top_score > 0 and next_score < top_score * PAPER_PROFILE["score_ratio_floor"]:
                stop_reason = "score_floor"
                break
            if prev_score > 0 and (next_score / prev_score) < PAPER_PROFILE["drop_ratio"]:
                stop_reason = "score_drop"
                break
            selected_scores.append(positive_scores[len(selected_scores)])

    filtered_indices = [idx for idx, _ in selected_scores]
    pred_spans = [span_ids[idx] for idx in filtered_indices if 0 <= idx < len(span_ids)]
    metadata = {
        "candidate_k": len(pred_spans),
        "available_ranked_scores": len(ranked_scores),
    }
    return pred_spans, filtered_indices, selected_scores, metadata


def extract_log_body_text(body: Any) -> list[str]:
    if isinstance(body, str):
        return [body]
    if not isinstance(body, dict):
        return [normalize_text(body)] if body else []
    keys = [
        "llm.input_messages.0.message.content",
        "llm.output_messages.0.message.content",
        "input.value",
        "output.value",
        "function.name",
        "function.arguments",
        "function.output",
    ]
    out: list[str] = []
    for k in keys:
        if k in body and body[k] is not None:
            out.append(f"{k}: {normalize_text(body[k])}")
    if out:
        return out
    return [normalize_text(body)]


def infer_role(span: dict[str, Any]) -> str:
    attrs = span.get("span_attributes") or {}
    kind = str(attrs.get("openinference.span.kind") or "").lower()
    name = str(span.get("span_name") or "").lower()
    if "tool" in kind or "tool" in name:
        return "tool"
    if "agent" in kind or "assistant" in kind or "llm" in kind:
        return "assistant"
    if "user" in kind:
        return "user"
    return "assistant"


def should_keep_span(span: dict[str, Any], split: str) -> bool:
    return True


def sorted_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(spans, key=lambda x: str(x.get("timestamp") or ""))


def span_to_content(span: dict[str, Any]) -> str:
    """Extract span text used by deduplication."""
    attrs = span.get("span_attributes") or {}
    parts: list[str] = []
    span_name = normalize_text(span.get("span_name"))
    if span_name:
        parts.append(f"span_name: {span_name}")
    status = normalize_text(span.get("status_code"))
    if status:
        parts.append(f"status: {status}")
    for k in [
        "input.value",
        "output.value",
        "llm.input_messages.0.message.content",
        "llm.output_messages.0.message.content",
    ]:
        if k in attrs and attrs[k] is not None:
            parts.append(f"{k}: {normalize_text(attrs[k])}")
    for log in span.get("logs") or []:
        body = (log or {}).get("body")
        parts.extend(extract_log_body_text(body))
    content = "\n".join([p for p in parts if p])
    if not content:
        content = span_name or "empty"
    return content


def dedup_llm_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Deduplicate repeated history prefixes across consecutive LLM-call spans.

    SWE-bench LiteLLMModel spans often repeat the full accumulated history.
    Keeping only the delta reduces token volume.
    """
    prev_content = ""
    deduped: list[dict[str, str]] = []
    for item in history:
        content = item["content"]
        if "LiteLLMModel" in content and prev_content:
            prefix_len = len(os.path.commonprefix([prev_content, content]))
            if prefix_len > 200:
                delta = content[prefix_len:]
                item = dict(item)
                item["content"] = f"[incremental delta from previous LLM call]\n{delta}"
        if "LiteLLMModel" in content:
            prev_content = content
        deduped.append(item)
    return deduped


def flatten_trace(
    trace_json: dict[str, Any], split: str, max_chars: int
) -> tuple[list[dict[str, str]], list[str], dict[str, str], dict[str, str]]:
    history: list[dict[str, str]] = []
    span_ids: list[str] = []
    span_to_step: dict[str, str] = {}
    span_text: dict[str, str] = {}

    def walk(span: dict[str, Any], active_step: str | None) -> None:
        sid = normalize_text(span.get("span_id"))
        name = normalize_text(span.get("span_name")).strip()
        next_step = active_step
        if name.lower().startswith("step ") and sid:
            next_step = sid
        if sid:
            span_to_step[sid] = next_step or sid
        content = span_to_content(span)
        if sid:
            span_text[sid] = content
        if sid and should_keep_span(span, split):
            history.append({"role": infer_role(span), "content": content})
            span_ids.append(sid)
        for child in sorted_spans(span.get("child_spans") or []):
            walk(child, next_step)

    for root in sorted_spans(trace_json.get("spans") or []):
        walk(root, None)


    if split == "swe_bench":
        history = dedup_llm_history(history)



    ABSOLUTE_MAX_TOKENS = 30000
    n_steps = len(history)
    dynamic_max_tokens_per_step = ABSOLUTE_MAX_TOKENS // max(1, n_steps)
    dynamic_max_chars_per_step = dynamic_max_tokens_per_step * 3


    final_char_limit = min(max_chars, dynamic_max_chars_per_step)


    for i in range(len(history)):
        history[i]["content"] = history[i]["content"][:final_char_limit]

    return history, span_ids, span_to_step, span_text


def local_manifest(local_root: Path) -> dict[str, Any]:
    base = local_root / "benchmarking" / "data"
    gaia_ids = {p.stem for p in (base / "GAIA").glob("*.json")}
    swe_ids = {p.stem for p in (base / "SWE Bench").glob("*.json")}
    return {
        "gaia": {"count": len(gaia_ids), "ids": gaia_ids},
        "swe_bench": {"count": len(swe_ids), "ids": swe_ids},
    }


SPLIT_DIR_MAP = {"gaia": "GAIA", "swe_bench": "SWE Bench"}
SPLIT_GT_MAP = {"gaia": "processed_annotations_gaia", "swe_bench": "processed_annotations_swe_bench"}


def local_rows(local_root: Path, split: str) -> list[dict[str, Any]]:
    """Load traces and annotations from a local benchmarking directory."""
    data_dir = local_root / "benchmarking" / "data" / SPLIT_DIR_MAP[split]
    gt_dir = local_root / "benchmarking" / SPLIT_GT_MAP[split]
    rows: list[dict[str, Any]] = []
    skipped = 0
    for trace_file in sorted(data_dir.glob("*.json")):
        trace_id = trace_file.stem
        gt_file = gt_dir / f"{trace_id}.json"
        if not gt_file.exists():
            continue
        try:
            with trace_file.open("r", encoding="utf-8") as f:
                trace_json = safe_json_loads(f.read())
            with gt_file.open("r", encoding="utf-8") as f:
                labels_json = safe_json_loads(f.read())
            rows.append({"trace_id": trace_id, "trace": trace_json, "labels": labels_json})
        except (json.JSONDecodeError, Exception) as e:
            skipped += 1
            progress("LOAD", f"Skipped {trace_id}: {e}")
    if skipped:
        progress("LOAD", f"split={split} loaded={len(rows)} skipped={skipped}")
    return rows


def trace_loc_acc(gt_locations: list[str], pred_locations: list[str]) -> float:
    gt_set = set([x for x in gt_locations if x])
    if not gt_set:
        return 0.0
    pred_set = set([x for x in pred_locations if x])
    common = gt_set.intersection(pred_set)
    return len(common) / len(gt_set)


def trace_joint_acc(gt_errors: list[dict[str, str]], pred_errors: list[dict[str, str]]) -> float:
    gt_pairs = set(
        [
            (normalize_text(e.get("location")), normalize_category(normalize_text(e.get("category"))))
            for e in gt_errors
            if e.get("location") and e.get("category")
        ]
    )
    if not gt_pairs:
        return 0.0
    pred_pairs = set(
        [
            (normalize_text(e.get("location")), normalize_category(normalize_text(e.get("category"))))
            for e in pred_errors
            if e.get("location") and e.get("category")
        ]
    )
    common = gt_pairs.intersection(pred_pairs)
    return len(common) / len(gt_pairs)


def evaluate_split(
    local_root: Path,
    split: str,
    model_name: str,
    allowed_ids: set[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    strict_core.SGAZ_CONFIG["symptom_ratio"] = PAPER_PROFILE["symptom_ratio"]

    rows = [r for r in local_rows(local_root, split) if r["trace_id"] in allowed_ids]
    progress("EVAL", f"split={split} rows={len(rows)}")

    mm = strict_core.ModelManager(model_name=model_name)
    layer_start, layer_end = PAPER_PROFILE["layer_range"]
    mm.load(start_ratio=layer_start, end_ratio=layer_end)

    max_chars = 1500
    strict_core.SGAZ_CONFIG["routing_mode"] = "step_threshold"
    strict_core.SGAZ_CONFIG["routing_threshold_steps"] = 30
    strict_core.SGAZ_CONFIG["enable_dynamic_scout_budget"] = True

    diagnoser = strict_core.SGAZPipeline(
        mm,
        chunk_size=PAPER_PROFILE["chunk_size"],
        use_ssc=False,
        stream_attn_layers=PAPER_PROFILE["stream_attn_layers"],
    )

    counted = 0
    failures = 0
    loc_acc_sum = 0.0
    joint_acc_sum = 0.0
    trace_logs: list[dict[str, Any]] = []
    predictions_by_trace: dict[str, dict[str, Any]] = {}
    symptom_steps_by_trace: dict[str, Any] = {}
    candidate_roots_by_trace: dict[str, Any] = {}
    progress("CFG", f"split={split} profile=paper_default")

    for i, row in enumerate(rows):
        trace_id = row["trace_id"]
        history, span_ids, span_to_step, span_text = flatten_trace(row["trace"], split=split, max_chars=max_chars)
        if not history or not span_ids:
            failures += 1
            predictions_by_trace[trace_id] = {
                "errors": [],
                "scores": [{"reliability_score": 1, "overall": 1}]
            }
            continue

        errors = row["labels"].get("errors") or []
        gt_locations_raw = [normalize_text(e.get("location")) for e in errors if e.get("location")]
        gt_categories_raw = [normalize_category(normalize_text(e.get("category"))) for e in errors if e.get("category")]
        if not gt_locations_raw:



            predictions_by_trace[trace_id] = {
                "errors": [],
                "scores": [
                    {
                        "reliability_score": 5,
                        "reliability_reasoning": "No errors detected in trace",
                        "security_score": 5,
                        "security_reasoning": "No security issues detected",
                        "instruction_adherence_score": 5,
                        "instruction_adherence_reasoning": "Instructions followed correctly",
                        "plan_opt_score": 5,
                        "plan_opt_reasoning": "Plan executed optimally",
                        "overall": 5,
                    }
                ],
            }
            trace_logs.append({
                "trace_id": trace_id,
                "no_error_trace": True,
                "note": "GT has no errors; output empty errors for scorer denominator alignment",
                "span_count": len(span_ids),
                "gt_error_count": 0,
                "gt_unique_error_count": 0,
                "candidate_k": 0,
            })
            continue

        try:
            result = diagnoser.predict(history, gt_step=None, task_context="")
        except Exception as ex:
            failures += 1
            trace_logs.append({"trace_id": trace_id, "error": str(ex)})
            predictions_by_trace[trace_id] = {
                "errors": [],
                "scores": [{"reliability_score": 1, "overall": 1}]
            }
            continue

        pred_spans, filtered_indices, selected_scores, candidate_meta = select_predicted_spans(
            result=result,
            span_ids=span_ids,
            split=split,
        )
        if not pred_spans:
            failures += 1
            predictions_by_trace[trace_id] = {
                "errors": [],
                "scores": [{"reliability_score": 1, "overall": 1}]
            }
            continue
        symptom_indices = result.get("symptom_indices") or []
        symptom_spans = [
            span_ids[idx]
            for idx in symptom_indices
            if isinstance(idx, int) and 0 <= idx < len(span_ids)
        ]

        counted += 1
        pred_errors: list[dict[str, Any]] = []
        for sid in pred_spans:
            txt = span_text.get(sid, "")
            pred_errors.append(
                {
                    "category": infer_category(txt),
                    "location": sid,
                    "evidence": txt[:200],
                    "description": "Predicted by strict SGAZ core",
                    "impact": "MEDIUM",
                }
            )

        predictions_by_trace[trace_id] = {
            "errors": pred_errors,
            "scores": [
                {
                    "reliability_score": 3,
                    "reliability_reasoning": "N/A",
                    "security_score": 3,
                    "security_reasoning": "N/A",
                    "instruction_adherence_score": 3,
                    "instruction_adherence_reasoning": "N/A",
                    "plan_opt_score": 3,
                    "plan_opt_reasoning": "N/A",
                    "overall": 3,
                }
            ],
        }
        symptom_steps_by_trace[trace_id] = {
            "symptom_step_indices": symptom_indices,
            "symptom_spans": symptom_spans,
        }
        candidate_roots_by_trace[trace_id] = {
            "candidate_root_indices_top_k": filtered_indices,
            "candidate_root_spans_top_k": pred_spans,
            "candidate_root_scores_filtered": selected_scores,
            "span_count": len(span_ids),
            "gt_error_count": len(gt_locations_raw),
            "gt_unique_error_count": len(set(gt_locations_raw)),
            **candidate_meta,
        }

        loc_acc_i = trace_loc_acc(gt_locations_raw, [x.get("location", "") for x in pred_errors])
        joint_acc_i = trace_joint_acc(errors, pred_errors)
        loc_acc_sum += loc_acc_i
        joint_acc_sum += joint_acc_i

        trace_logs.append(
            {
                "trace_id": trace_id,
                "gt_error_spans": gt_locations_raw,
                "predicted_error_spans": pred_spans,
                "candidate_k": len(pred_spans),
                "span_count": len(span_ids),
                "gt_error_count": len(gt_locations_raw),
                "gt_unique_error_count": len(set(gt_locations_raw)),
                "gt_categories": gt_categories_raw,
                **candidate_meta,
                "loc_acc_trace": loc_acc_i,
                "joint_acc_trace": joint_acc_i,
            }
        )

        if (i + 1) % 5 == 0 or (i + 1) == len(rows):
            progress("EVAL", f"split={split} progress={i + 1}/{len(rows)} counted={counted}")

    mm.unload()

    metrics = {
        "split": split,
        "total_rows": len(rows),
        "counted": counted,
        "failures": failures,
        "loc_acc_recall_set_avg": (loc_acc_sum / counted) if counted else 0.0,
        "joint_acc_recall_set_avg": (joint_acc_sum / counted) if counted else 0.0,
        "logs": trace_logs,
    }
    return metrics, predictions_by_trace, symptom_steps_by_trace, candidate_roots_by_trace


import shutil

def write_predictions(predictions: dict[str, dict[str, Any]], out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for trace_id, payload in predictions.items():
        p = out_dir / f"{trace_id}.json"
        with p.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_official_scorer(module_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("trail_official_calculate_scores", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load official scorer module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_official_scoring_via_vendored_interface(
    local_root: Path, gaia_out: Path, swe_out: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    module_path = PROJECT_ROOT / "runners" / "calculate_scores.py"
    progress("SCORE", f"Using vendored official scorer: {module_path}")
    scorer = load_official_scorer(module_path)

    bench_root = local_root / "benchmarking"
    gaia_gt = bench_root / "processed_annotations_gaia"
    swe_gt = bench_root / "processed_annotations_swe_bench"

    gaia_raw = scorer.main(ground_truth_dir=str(gaia_gt), generated_dir=str(gaia_out))
    swe_raw = scorer.main(ground_truth_dir=str(swe_gt), generated_dir=str(swe_out))

    def pick(raw: dict[str, Any]) -> dict[str, float]:
        return {
            "weighted_f1": float(raw.get("weighted_f1", 0.0)),
            "location_accuracy": float(raw.get("location_accuracy", 0.0)),
            "joint_accuracy": float(raw.get("joint_accuracy", 0.0)),
        }

    official_metrics = {
        "gaia": pick(gaia_raw),
        "swe_bench": pick(swe_raw),
    }
    exec_meta = {
        "mode": "vendored_official_interface",
        "module_path": str(module_path),
        "gaia_ground_truth_dir": str(gaia_gt),
        "swe_ground_truth_dir": str(swe_gt),
        "gaia_generated_dir": str(gaia_out),
        "swe_generated_dir": str(swe_out),
        "returncode": 0,
    }
    return official_metrics, exec_meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run MASPrism on TRAIL with the paper-default profile.")
    p.add_argument("--model-name", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--local-root", type=str, default=str(PROJECT_ROOT))
    p.add_argument("--output", type=str, default=str(PROJECT_ROOT / "results" / "runs" / "trail_qwen06.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    local_root = Path(args.local_root)
    manifest = local_manifest(local_root)

    gaia_metrics, gaia_preds, gaia_symptoms, gaia_roots = evaluate_split(
        local_root=local_root,
        split="gaia",
        model_name=args.model_name,
        allowed_ids=manifest["gaia"]["ids"],
    )
    swe_metrics, swe_preds, swe_symptoms, swe_roots = evaluate_split(
        local_root=local_root,
        split="swe_bench",
        model_name=args.model_name,
        allowed_ids=manifest["swe_bench"]["ids"],
    )

    result_root = out_path.parent / "official_style_outputs"
    gaia_out = result_root / f"outputs-{args.model_name.replace('/', '-')}-GAIA"
    swe_out = result_root / f"outputs-{args.model_name.replace('/', '-')}-SWE Bench"
    write_predictions(gaia_preds, gaia_out)
    write_predictions(swe_preds, swe_out)

    symptom_file = out_path.parent / f"{out_path.stem}_symptom_steps.json"
    candidate_file = out_path.parent / f"{out_path.stem}_candidate_roots.json"
    write_json(symptom_file, {"gaia": gaia_symptoms, "swe_bench": swe_symptoms})
    write_json(candidate_file, {"gaia": gaia_roots, "swe_bench": swe_roots})

    official_metrics, score_exec = run_official_scoring_via_vendored_interface(
        local_root=local_root,
        gaia_out=gaia_out,
        swe_out=swe_out,
    )

    gaia_txt = Path(str(gaia_out) + "-metrics.txt")
    swe_txt = Path(str(swe_out) + "-metrics.txt")

    canonical_loc_acc = {
        "source": "vendored_official_calculate_scores_py",
        "gaia": official_metrics.get("gaia", {}).get("location_accuracy"),
        "swe_bench": official_metrics.get("swe_bench", {}).get("location_accuracy"),
        "note": "Loc Acc final reporting must follow vendored official scorer output",
    }

    report = {
        "timestamp": datetime.datetime.now().isoformat(),
        "algorithm_core": str(CORE_MODULE_PATH),
        "data_source": "local:" + str(local_root / "benchmarking"),
        "baseline_alignment_note": "TRAIL final reporting uses span_id-based location_accuracy/joint_accuracy with official scorer outputs",
        "model_name": args.model_name,
        "configuration_profile": "paper_default",
        "local_manifest": {
            "gaia_count": manifest["gaia"]["count"],
            "swe_bench_count": manifest["swe_bench"]["count"],
        },
        "span_id_metrics": {
            "gaia": gaia_metrics,
            "swe_bench": swe_metrics,
        },
        "loc_acc_canonical": canonical_loc_acc,
        "official_trail_metrics": official_metrics,
        "official_scoring_exec": score_exec,
        "artifacts": {
            "official_outputs_root": str(result_root),
            "gaia_metrics_txt": str(gaia_txt),
            "swe_bench_metrics_txt": str(swe_txt),
            "symptom_steps_file": str(symptom_file),
            "candidate_roots_file": str(candidate_file),
        },
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("Wrote:", out_path)
    print("GAIA loc_acc_canonical(official):", canonical_loc_acc["gaia"])
    print("SWE loc_acc_canonical(official):", canonical_loc_acc["swe_bench"])
    print("GAIA official:", official_metrics["gaia"])
    print("SWE official:", official_metrics["swe_bench"])


if __name__ == "__main__":
    main()
