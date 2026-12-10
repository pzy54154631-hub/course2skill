"""Export bilingual, simulator-verified SFT, preference, and GRPO examples.

Preference margins are differences in simulator process reward. GRPO adds a
format component. Replay a conversational completion using its content string.
"""

import argparse
import json
from pathlib import Path
import sys

from course2skill import counterfactual_lab as lab

if __package__ in (None, ""):  # Support running this file directly from a checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run_llm_counterfactual_eval import (
    CHOICES, build_llm_prompt, diagnosis_schema, parse_llm_diagnosis, score_diagnosis,
)

PROVENANCE = "synthetic_counterfactual_rlvr_seed"
FILES = ("sft_counterfactual_cot.jsonl", "dpo_process_reward_pairs.jsonl", "grpo_verifiable_tasks.jsonl")


def verify_grpo_completion(task_spec: dict, completion_text: str) -> dict:
    """Rebuild telemetry and the answer key from the replay coordinates alone."""
    sim = lab.simulate_scenario(task_spec["family_id"], task_spec["level"],
                                severity=task_spec["severity"], seed=task_spec["seed"])
    diagnosis, ok = parse_llm_diagnosis(completion_text, sim)
    scored = score_diagnosis(sim, diagnosis, parse_ok=ok)
    # Recoverable prose and filtered IDs can earn process credit. The format
    # point requires a single JSON object conforming to the advertised schema.
    format_ok = False
    if ok:
        try:
            format_ok = json.loads(completion_text) == diagnosis
        except (ValueError, RecursionError):
            pass
    return dict(reward=.1 * format_ok + .9 * scored["total_process_reward"], format_reward=float(format_ok),
                process_rewards=scored["process_rewards"], repair_ratio=scored["repair_ratio"],
                false_alarm=scored["false_alarm"], parse_ok=ok)


def _reference(sim):
    truth = sim["ground_truth"]
    return dict(action_decision=truth["expected_action"], detected_violations=truth["active_violations"],
                proposed_interventions=truth["recommended_interventions"],
                verification_checks=truth["recommended_verifications"])


def _negatives(sim, chosen, single_fault):
    """Counterexamples change executable choices. A missing check alone costs only 0.20."""
    if chosen["action_decision"] == "apply_baseline":
        yield "over_cautious_false_alarm", single_fault
        return
    baseline = dict(action_decision="apply_baseline", detected_violations=[],
                    proposed_interventions=[lab.KEEP],
                    verification_checks=[c["id"] for c in sim["candidate_verifications"]])
    yield "textbook_illusion", baseline
    yield "unverified_claim", {**chosen, "proposed_interventions": [], "verification_checks": []}
    if len(chosen["detected_violations"]) == 2:
        for i in range(2):
            yield "partial_compound_miss", {**chosen, **{k: chosen[k][i:i+1] for k in CHOICES}}


def _preferences(sim, chosen, chosen_reward, single_fault):
    # Keep the closest eligible rejection per archetype, including either
    # single repair when two independent changes are present.
    pairs = {}
    for kind, rejected in _negatives(sim, chosen, single_fault):
        reward = score_diagnosis(sim, rejected)["total_process_reward"]
        if chosen_reward - reward >= .25 and (kind not in pairs or pairs[kind][1] < reward):
            pairs[kind] = (rejected, reward)
    if not pairs:
        raise ValueError(f"No verified preference margin for {sim['family_id']} {sim['level']}")
    return pairs


def _labels(sim, diagnosis, field, lang):
    options = {item["id"]: item[f"label_{lang}"] for item in sim[CHOICES[field]]}
    return ", ".join(options[k] for k in diagnosis[field]) or ("无" if lang == "zh" else "none")


def _rationale(sim, diagnosis, lang):
    signals = sim["ground_truth"]["diagnostic_signals"]
    readings = ", ".join(f"{k}={v:.5g}" for k, v in signals.items())
    faults = _labels(sim, diagnosis, "detected_violations", lang)
    if lang == "zh":
        return f"测量值：{readings}。据此判断的假设失效项：{faults}。"
    return f"Measurements ({readings}) support the following violations: {faults}."


def _trace(sim, concept, chosen, scored, lang):
    rationale = chosen["brief_rationale"]
    actions = _labels(sim, chosen, "proposed_interventions", lang)
    checks = _labels(sim, chosen, "verification_checks", lang)
    before, after = scored["error_before"], scored["error_after"]
    unit = sim["ground_truth"]["metric_unit"]
    if lang == "zh":
        steps = [f"1. 概念 — {concept}。{sim['textbook_assumption_zh']}",
                 f"2. 遥测诊断 — {rationale}", f"3. 反事实干预 — {actions}。",
                 f"4. 可执行验证 — {checks}。同一种子下绝对误差从 {before:.5g} 变为 {after:.5g}（{unit}）。"]
    else:
        steps = [f"1. Concept — {concept}. {sim['textbook_assumption_en']}",
                 f"2. Telemetry Abduction — {rationale}", f"3. Counterfactual Intervention — {actions}.",
                 f"4. Executable Verification — {checks}. Paired replay changed absolute error "
                 f"from {before:.5g} to {after:.5g} {unit}."]
    return steps


def _encode(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False)


def _assistant(content):
    return {"role": "assistant", "content": content}


def _examples(severities, seed):
    for family in lab.list_scenarios():
        fid = family["family_id"]
        for severity in severities:
            single = _reference(lab.simulate_scenario(fid, "L1", severity=severity, seed=seed))
            for level in lab.LEVELS:
                sim = lab.simulate_scenario(fid, level, severity=severity, seed=seed)
                reference = _reference(sim)
                scored = score_diagnosis(sim, reference)
                chosen_reward = scored["total_process_reward"]
                pairs = _preferences(sim, reference, chosen_reward, single)
                for lang, locale in (("en", "en-US"), ("zh", "zh-CN")):
                    meta = dict(task_id=f"{fid}/{level}/{severity}/{seed}/{locale}", family_id=fid,
                                discipline=family["discipline"], level=level, severity=severity,
                                seed=seed, ui_language=locale, provenance=PROVENANCE)
                    prompt = build_llm_prompt(sim, ui_language=locale)
                    yield FILES[2], dict(**meta, prompt_messages=prompt, prompt=prompt,
                                         expected_schema=diagnosis_schema(sim))

                    diagnosis = {**reference, "brief_rationale": _rationale(sim, reference, lang)}
                    steps = _trace(sim, family["canonical_concept"], diagnosis, scored, lang)
                    answer = _encode(diagnosis)
                    instruction = ("以四步记录概念、遥测诊断、反事实干预和可执行验证，然后给出最终诊断 JSON 对象。"
                                   if lang == "zh" else "Give a four-step evidence record covering the concept, "
                                   "telemetry diagnosis, intervention and executable verification. "
                                   "Finish with the diagnosis JSON object.")
                    instruction += "\n" + _encode(diagnosis_schema(sim))
                    sft_prompt = [{"role": "system", "content": instruction}, prompt[1]]
                    yield FILES[0], dict(**meta, messages=[*sft_prompt, _assistant("\n".join([*steps, answer]))])
                    for kind, (negative, reward) in pairs.items():
                        rejected = {**negative, "brief_rationale": _rationale(sim, negative, lang)}
                        yield FILES[1], dict(**meta, prompt=prompt, chosen=[_assistant(answer)],
                                             rejected=[_assistant(_encode(rejected))], chosen_reward=chosen_reward,
                                             rejected_reward=reward, reward_margin=chosen_reward-reward,
                                             negative_archetype=kind)


def export_process_reward_dataset(output_dir, *, severities=(.8, 1.2), seed=42):
    """Validate and score the entire grid before replacing any output files."""
    severities = tuple(float(s) for s in severities)
    if not severities or len(severities) != len(set(severities)):
        raise ValueError("Specify at least one severity and supply each value once")
    rows = {name: [] for name in FILES}
    for filename, row in _examples(severities, seed):
        rows[filename].append(_encode(row))
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for name, lines in rows.items():
        (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return {name: len(lines) for name, lines in rows.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--severities", nargs="+", default=["0.8", "1.2"],
                        help="Space- or comma-separated mutation intensities")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    severities = [float(value) for group in args.severities for value in group.split(",")]
    counts = export_process_reward_dataset(args.output_dir, severities=severities, seed=args.seed)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
