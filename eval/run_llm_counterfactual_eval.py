"""Evaluate independent diagnoses on the executable DeltaTransfer-Bench battery."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import mean

from course2skill import counterfactual_lab as lab
from course2skill.llm_client import LLMClient


CHOICES = {
    "detected_violations": "candidate_violations",
    "proposed_interventions": "candidate_interventions",
    "verification_checks": "candidate_verifications",
}
DECISIONS = ("apply_baseline", "intervene")
ORDER = ("L1", "L2", "L3", "L0")
PROVENANCE = "executable_counterfactual_llm_eval"


def diagnosis_schema(sim: dict) -> dict:
    properties = {"action_decision": {"type": "string", "enum": list(DECISIONS)}}
    for field, catalog in CHOICES.items():
        properties[field] = {"type": "array", "uniqueItems": True, "items": {
            "type": "string", "enum": [option["id"] for option in sim[catalog]]}}
    properties["brief_rationale"] = {"type": "string"}
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def build_llm_prompt(sim: dict, *, ui_language: str = "en-US") -> list[dict]:
    zh = ui_language.lower().startswith("zh")
    lang = "zh" if zh else "en"
    instruction = (
        "根据观测值诊断此系统。仅返回一个 JSON 对象。action_decision 取 apply_baseline 或 intervene。"
        "detected_violations、proposed_interventions 和 verification_checks 必须是对应候选 ID 的数组。"
        "用 brief_rationale 简述支持判断的测量证据。"
        if zh else
        "Diagnose the system from its measurements. Return one JSON object. Set action_decision "
        "to apply_baseline or intervene. For detected_violations, proposed_interventions and "
        "verification_checks, return arrays of IDs from the corresponding candidate lists. "
        "Use brief_rationale for a short explanation citing the measurements."
    )
    case = {"problem": sim[f"prompt_{lang}"], "textbook_assumption": sim[f"textbook_assumption_{lang}"],
            "diagnostic_signals": sim["ground_truth"]["diagnostic_signals"]}
    for catalog in CHOICES.values():
        case[catalog] = {opt["id"]: opt[f"label_{lang}"] for opt in sim[catalog]}
    return [{"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(case, ensure_ascii=False, allow_nan=False)}]


def _extract_object(text):
    """Skip surrounding prose, including Markdown fences, without stripping JSON strings."""
    if isinstance(text, str):
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", text):
            try:
                obj, _ = decoder.raw_decode(text, match.start())
            except (ValueError, RecursionError):
                continue
            if isinstance(obj, dict) and "action_decision" in obj:
                return obj
    return {}


def parse_llm_diagnosis(raw_text: str, sim: dict) -> tuple[dict, bool]:
    obj = _extract_object(raw_text)
    empty = {"action_decision": "apply_baseline", **{field: [] for field in CHOICES},
             "brief_rationale": ""}
    if obj.get("action_decision") not in DECISIONS or not all(
            isinstance(obj.get(field), list) for field in CHOICES):
        return empty, False
    parsed = {**empty, "action_decision": obj["action_decision"]}
    for field, catalog in CHOICES.items():
        allowed = {option["id"] for option in sim[catalog]}
        parsed[field] = list(dict.fromkeys(
            item for item in obj[field] if isinstance(item, str) and item in allowed))
    if isinstance(obj.get("brief_rationale"), str):
        parsed["brief_rationale"] = obj["brief_rationale"]
    return parsed, True


def score_diagnosis(sim: dict, diagnosis: dict, *, parse_ok: bool = True) -> dict:
    score = lab.evaluate_counterfactual_response(
        sim["family_id"], sim["level"], severity=sim["severity"], seed=sim["seed"],
        action_decision=diagnosis["action_decision"], **{k: diagnosis[k] for k in CHOICES})
    if not parse_ok:
        score.update(action_decision=None, total_process_reward=0., repair_ratio=0.,
                     intervention_repaired=False, process_rewards=dict.fromkeys(score["process_rewards"], 0.))
    return score


def _compact(score, parse_ok):
    fields = ("family_id", "discipline", "level", "action_decision", *CHOICES,
              "process_rewards", "total_process_reward", "repair_ratio", "false_alarm",
              "intervention_repaired")
    row = {field: score[field] for field in fields}
    return dict(parse_ok=parse_ok, **row)


def _summary(rows, seed):
    summary = lab._aggregate(rows, seed + 100)
    del summary["provenance"]
    controls = [r for r in rows if r["level"] in ("L0", "L3")]
    summary.update(task_count=len(rows), parse_success_rate=mean(r["parse_ok"] for r in rows),
                   false_alarm_rate=mean(r["false_alarm"] for r in controls),
                   L3_specificity=mean(r["parse_ok"] and not r["false_alarm"]
                                       for r in controls if r["level"] == "L3"))
    return summary


def _report(rows, name, severity, seed, ui_language):
    if not rows:
        raise ValueError("Select at least one known discipline")
    groups = {}
    for row in rows:
        groups.setdefault(row["discipline"], []).append(row)
    return dict(model_name=name, provenance=PROVENANCE, severity=severity, seed=seed,
                ui_language=ui_language, **_summary(rows, seed),
                by_discipline={k: _summary(v, seed) for k, v in groups.items()}, tasks=rows)


def evaluate_model_callable(predict_fn, *, model_name: str, severity: float = 1.0, seed: int = 42,
                            ui_language: str = "en-US", disciplines: tuple[str, ...] | None = None) -> dict:
    """The callable is trusted local code. Only prompt_messages go to a live provider."""
    families = lab.list_scenarios()
    if disciplines is not None and set(disciplines) - {f["discipline"] for f in families}:
        raise ValueError("Unknown discipline")
    rows = []
    for family in families:
        if disciplines is not None and family["discipline"] not in disciplines:
            continue
        for level in ORDER:
            sim = lab.simulate_scenario(family["family_id"], level, severity=severity,
                                        seed=seed, ui_language=ui_language)
            raw = predict_fn(sim, build_llm_prompt(sim, ui_language=ui_language))
            if isinstance(raw, dict):
                raw = json.dumps(raw, ensure_ascii=False)
            diagnosis, ok = parse_llm_diagnosis(raw, sim)
            rows.append(_compact(score_diagnosis(sim, diagnosis, parse_ok=ok), ok))
    return _report(rows, model_name, severity, seed, ui_language)


_COLUMNS = ("L0_score", "L1_score", "L2_score", "L3_specificity", "delta_cf",
            "intervention_repair_rate", "mean_process_reward")
_HEADINGS = ("Model", "L0", "L1", "L2", "L3 Spec.", "ΔCF ↓", "Repair", "PRV Reward")


def _latex_escape(name):
    escapes = {ch: "\\" + ch for ch in "&%$#_{}"}
    escapes.update({"~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"})
    return "".join(escapes.get(ch, ch) for ch in name)


def _intervals(result):
    cells = []
    for key in ("L0_score", "mean_mutated_score", "delta_cf"):
        lo, hi = result["pathway_bootstrap_ci95"][key]
        cells.append(f"{result[key]:.3f} [{lo:.3f}, {hi:.3f}]")
    return cells


def render_latex_table(results_by_model: dict[str, dict]) -> str:
    lines = [r"% Packages: booktabs, amsmath, graphicx", r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{Executable counterfactual battery. The observed gap is the clean score "
             r"minus the mean of the two mutation scores.}", r"\label{tab:delta-transfer-cf}",
             r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Model & L0 & L1 & L2 & L3 Spec. & $\Delta_{\text{CF}} \downarrow$ & Repair & PRV Reward \\",
             r"\midrule"]
    for name, result in results_by_model.items():
        cells = [_latex_escape(name), *(f"{result[k]:.3f}" for k in _COLUMNS)]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\midrule", r"\multicolumn{8}{l}{Paired pathway bootstrap (95\% intervals)} \\",
              r"Model & \multicolumn{2}{r}{Clean} & \multicolumn{3}{r}{Mean mutated} & "
              r"\multicolumn{2}{r}{Observed gap} \\"]
    for name, result in results_by_model.items():
        cells = [_latex_escape(name)]
        for span, cell in zip((2, 3, 2), _intervals(result)):
            cells.append(rf"\multicolumn{{{span}}}{{r}}{{{cell}}}")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])


def render_markdown_summary(results_by_model: dict[str, dict]) -> str:
    def line(cells):
        return "| " + " | ".join(str(cell).replace("|", r"\|") for cell in cells) + " |"

    def table(results, headings):
        return [line(headings), line(["---", *(["---:"] * (len(headings)-1))]),
                *(line([name, *(f"{r[k]:.3f}" for k in _COLUMNS)]) for name, r in results)]

    lines = ["# DeltaTransfer-Bench", "", "Scores describe the observed synthetic battery. "
             "Repair is the fraction of mutation cases repaired. Specificity requires a parsed "
             "no-alarm response on a null control.", "", *table(results_by_model.items(), _HEADINGS),
             "", "## Paired pathway bootstrap", "",
             "Point estimates and 95% percentile intervals resample whole pathways.", "",
             line(["Model", "Clean", "Mean mutated", "Observed battery gap"]),
             line(["---", "---:", "---:", "---:"])]
    for name, result in results_by_model.items():
        lines.append(line([name, *_intervals(result)]))
    lines += ["", "## By discipline"]
    for discipline in sorted({d for r in results_by_model.values() for d in r["by_discipline"]}):
        subset = [(name, r["by_discipline"][discipline]) for name, r in results_by_model.items()
                  if discipline in r["by_discipline"]]
        lines += ["", f"### {discipline}", "", *table(subset, _HEADINGS)]
    return "\n".join([*lines, "", "## LaTeX", "", "```latex", render_latex_table(results_by_model).rstrip(),
                      "```", ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baselines", "live"), default="baselines")
    parser.add_argument("--output-dir", type=Path, default=Path("eval/reports"))
    parser.add_argument("--severity", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ui-language", default="en-US")
    args = parser.parse_args(argv)
    settings = dict(severity=args.severity, seed=args.seed, ui_language=args.ui_language)
    if args.mode == "baselines":
        battery = lab.benchmark_reference_agents(severity=args.severity, seed=args.seed)
        results = {name: _report([_compact(r, True) for r in battery["per_task"] if r["agent"] == name],
                                 name, **settings) for name in battery["agents"]}
    else:
        # Map the CLI namespace onto the client's request-scoped configuration convention.
        headers = {"x-llm-" + key.lower().replace("_", "-"): os.environ["COURSE2SKILL_LLM_" + key]
                   for key in ("BASE_URL", "MODEL", "API_KEY", "PRESET") if "COURSE2SKILL_LLM_" + key in os.environ}
        client = LLMClient.configured(headers)
        if not client.base_url:
            parser.error("Live mode requires a configured provider URL and model or preset")

        def predict(sim, messages):
            return client._completion(messages).get("content")

        results = {client.model: evaluate_model_callable(predict, model_name=client.model, **settings)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix, content in (("json", json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n"),
                            ("md", render_markdown_summary(results)), ("tex", render_latex_table(results))):
        (args.output_dir / f"llm_counterfactual_eval.{suffix}").write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
