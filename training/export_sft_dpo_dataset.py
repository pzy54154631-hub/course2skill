"""Export synthetic public curriculum examples. Run from the repository root."""

import argparse
import json
from pathlib import Path

from course2skill.graph_engine import DATA_ROOT, load_graph

# Bilingual workplace discussions illustrate the public graph's assumptions and prerequisites.
PROVENANCE = "synthetic_curriculum_seed"
DISCUSSION = {
    "hypothesis_testing_power": ("What determined when the experiment stopped?",
        "教材往往预先固定样本量。业务看板每天更新，需要核查停止时间、分组记录和随机化单位。"),
    "svd_conditioning_projection": ("Which measurements are redundant, and which rows informed the transformation?",
        "课堂矩阵是给定的；线上特征可能重复，预处理也可能看到未来样本。检查矩阵的稳定性与拟合边界。"),
    "gradients_taylor_approximation": ("What changes when the input scale or size of a step changes?",
        "课堂近似依赖局部光滑性。小批量训练中噪声和尺度不同，应检查步长、梯度分布与极端输入。"),
    "bayes_theorem": ("Whose costs and which population should inform the decision?",
        "练习中的类别比例和错误代价未必适用于支付业务。先核查真实发生率与误拦、漏拦代价。"),
    "mle": ("Which observations are still incomplete when you take the snapshot?",
        "仍在使用服务的账户也提供时长信息。核对观察截止日，并检查续订日的风险是否与模型一致。"),
    "bias_variance": ("Which inputs and outcomes would have been available at the decision date?",
        "时间序列中预测当时能看到的信息有限。按历史预测时间回放，并等标签成熟后比较误差。"),
}
SYSTEM = "Coach from the public curriculum. Respect the stated practice phase. Ask for evidence."


def message(role, content):
    return {"role": role, "content": content}


def examples(families):
    sft, dpo = [], []
    for edge in sorted(families, key=lambda edge: edge.edge_id):
        meta = {"provenance": PROVENANCE, "family_id": edge.edge_id}
        question, explanation = DISCUSSION[edge.course_concept.id]
        for delta in edge.assumption_delta:
            prompt = (f"In cued practice, I assumed: {delta.textbook_assumption} "
                      "How does this change at work? Explain in English and Chinese.")
            answer = (f"concept_selection: {question}\nassumption_diagnosis: {delta.production_violation} "
                      f"{delta.consequence}\nmethod_adaptation: {delta.justified_response}\n"
                      f"verification: {delta.detection_method}\n{explanation}")
            sft.append({**meta, "messages": [message("system", SYSTEM), message("user", prompt),
                                            message("assistant", answer)]})
            # In cued practice, a family-specific question is appropriate.
            dpo.append(preference(meta, prompt, question + " What evidence would change your mind?",
                                  "Use the textbook formula immediately. The assumptions always carry over."))
        for gap in edge.industry_skill.external_prerequisites:
            prompt = f"Our team is preparing a handover. Where would we use this external skill: {gap}?"
            answer = (f"Pick a check that depends on {gap}. {question}\n"
                      "交接时，请说明谁负责这项检查、需要哪些输入，以及什么结果会改变团队的决定。")
            sft.append({**meta, "messages": [message("system", SYSTEM), message("user", prompt),
                                            message("assistant", answer)]})
    general = {"provenance": PROVENANCE, "family_id": None}
    dpo.append(preference(general, "My mentor asked for my initial diagnosis of a missed delivery. What do I say?",
                          "Which handoff ran late? Describe your evidence before proposing a fix.",
                          "Pick the usual fix before checking what happened."))
    dpo.append(preference(general, "I presented a change at work. Does that mean I will get the role?",
                          "What decision did the team make from your evidence? Describe that contribution.",
                          "One presentation is enough to predict the hiring decision."))
    return sft, dpo


def preference(meta, prompt, chosen, rejected):
    return {**meta, "prompt": [message("system", SYSTEM), message("user", prompt)],
            "chosen": [message("assistant", chosen)], "rejected": [message("assistant", rejected)]}


def export(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    graph = load_graph(DATA_ROOT / "community/transfer_graph/appm_ds_skills.json")
    for name, rows in zip(("sft_transfer_coach", "dpo_socratic_vs_spoiler"), examples(graph.skill_families)):
        with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    export(parser.parse_args().output_dir)
