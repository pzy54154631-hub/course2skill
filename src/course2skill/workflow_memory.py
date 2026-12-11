"""Bounded procedural memory. Only public enums and tool identities enter a recipe."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from threading import RLock
from typing import Literal, get_args

from .schemas import Discipline


@dataclass(frozen=True)
class CareerWorkflow:
    id: str
    name_en: str
    name_zh: str
    description_en: str
    description_zh: str
    discipline: Discipline
    target_market: Literal["any", "cn", "us"]
    source: Literal["seeded", "online_induced"]
    workflow_kind: str
    tool_sequence: tuple[str, ...]
    parameterized_steps_en: tuple[str, ...]
    parameterized_steps_zh: tuple[str, ...]
    uses: int
    created_at: str


# Names describe existing specialist operations. No tool arguments or results are retained.
TOOL_STEPS = {
    "read_career_family": ("Map [COURSE] to a public [FAMILY] in [DISCIPLINE].",
                           "将 [DISCIPLINE] 的 [COURSE] 映射到公开的 [FAMILY]。"),
    "render_artifact": ("Draft [ARTIFACT_TYPE] from the selected assumptions and practice tasks.",
                        "根据选定的假设与实战任务起草 [ARTIFACT_TYPE]。"),
    "critique_and_refine_artifact": ("Review [ARTIFACT_TYPE] against the four criteria and revise missing evidence.",
                                     "按四项标准评审 [ARTIFACT_TYPE]，补全缺失证据。"),
    "get_family_assumption_deltas": ("Inspect the five-part assumption changes for [FAMILY].", "检查 [FAMILY] 的五元假设变化。"),
    "score_4dim_rubric": ("Review the four dimensions of the submitted [FAMILY] practice response.", "复盘 [FAMILY] 练习回答的四个维度。"),
    "recommend_evsi_probe": ("Compare fresh probes and external prerequisites for [FAMILY].", "对比 [FAMILY] 的新探测题与外部先修技能。"),
    "get_role_context": ("Identify the workplace decision for [FAMILY].", "明确 [FAMILY] 对应的工作决策。"),
    "get_scenario_context": ("Select the workplace brief for [PERSONA].", "选择 [PERSONA] 的职场场景。"),
    "analyze_communication": ("Check decision, impact, next step and request for [PERSONA].", "检查对 [PERSONA] 的决定、影响、下一步和请求。"),
    "select_stakeholder_pushback": ("Select a follow-up challenge from [PERSONA].", "选择 [PERSONA] 的追问。"),
    "critique_coaching_response": (
        "Review the [DISCIPLINE] feedback once. For work authorization, include the non-legal-advice notice and DSO/ISSS confirmation.",
        "评审 [DISCIPLINE] 的反馈。涉及工作许可时，注明非法律建议，并向 DSO/ISSS 确认。"),
}
# The Copilot's eight registered tools, in the order a full plan visits them.
COPILOT_STEPS = {
    "map_course_to_pathways": ("Map [COURSE] to public pathways in [DISCIPLINE].",
                               "将 [COURSE] 映射到 [DISCIPLINE] 的公开路径。"),
    "inspect_assumption_deltas": ("Inspect the five-part assumption changes and external skills for [FAMILY].",
                                  "检查 [FAMILY] 的五元假设变化与外部先修技能。"),
    "match_open_source_benchmarks": ("Match open-source practice benchmarks to [FAMILY].",
                                     "为 [FAMILY] 匹配开源实战基准。"),
    "analyze_jd_and_resume_gap": ("Compare the job description and project bullets with [FAMILY], keeping [your metric] for an unmeasured result.",
                                  "对照 [FAMILY] 分析岗位描述与项目经历，未测得的结果保留 [your metric]。"),
    "simulate_counterfactual_stress_test": ("Run a seeded stress test for [FAMILY] and leave its answer key for the verification step.",
                                            "运行 [FAMILY] 的固定种子压力测试，答案留到验证步骤再查看。"),
    "recommend_sequential_evsi_probe": ("Choose the next diagnostic probe for [FAMILY] by expected value of information.",
                                        "按信息期望价值为 [FAMILY] 选择下一道诊断探测题。"),
    "generate_career_artifact": ("Build [ARTIFACT_TYPE] for [FAMILY] from public evidence.",
                                 "依据公开证据为 [FAMILY] 生成 [ARTIFACT_TYPE]。"),
    "generate_pmrc_slide_deck": ("Compile a four-slide PMRC deck for [FAMILY] with Marp and Beamer exports.",
                                 "为 [FAMILY] 生成四页 PMRC 幻灯片，并导出 Marp 与 Beamer。"),
}
TOOL_STEPS.update(COPILOT_STEPS)
COPILOT_KIND = "copilot"
COPILOT_TOOLS = tuple(COPILOT_STEPS)
ARTIFACT_TOOLS = ("read_career_family", "render_artifact", "critique_and_refine_artifact")
ROLE_TOOLS = ("get_scenario_context", "analyze_communication", "select_stakeholder_pushback", "critique_coaching_response")
DEBRIEF_TOOLS = ("get_family_assumption_deltas", "score_4dim_rubric", "recommend_evsi_probe",
                 "get_role_context", "critique_coaching_response")


def _seed(key, kind, names, descriptions, steps, tools=ARTIFACT_TOOLS):
    return CareerWorkflow(key, *names, *descriptions, "all", "any", "seeded", kind, tools,
                          tuple(en for en, zh in steps), tuple(zh for en, zh in steps), 0,
                          datetime.now(timezone.utc).isoformat())


SEEDS = (
    _seed("wf_course_to_interview_deep_dive", "interview_prep", ("Course to interview deep dive", "从课程到面试深挖"),
          ("Prepare a technical interview from a Chinese or English course title.", "从中英文课程名称出发准备技术面试。"),
          (TOOL_STEPS["read_career_family"], TOOL_STEPS["get_family_assumption_deltas"],
           ("Match [FAMILY] to relevant open-source tasks, such as DS-1000, DABench, MLE-bench or BIRD-SQL.",
            "为 [FAMILY] 匹配相关开源任务，例如 DS-1000、DABench、MLE-bench 或 BIRD-SQL。"),
           ("Build [ARTIFACT_TYPE] with follow-up questions and verification evidence.", "围绕追问和验证证据编写 [ARTIFACT_TYPE]。"))),
    _seed("wf_class_project_to_resume_star", "resume_star", ("Class project to STAR bullet", "从课程项目到 STAR 简历"),
          ("Turn a project summary into a verifiable STAR bullet.", "把项目摘要改写为可验证的 STAR 简历条目。"),
          (TOOL_STEPS["read_career_family"], ("Identify a production constraint for [FAMILY].", "明确 [FAMILY] 的生产约束。"),
           ("Find the failure and comparison record relevant to [COURSE].", "找出与 [COURSE] 有关的失效情况和对比记录。"),
           ("Write [ARTIFACT_TYPE] with [your metric] for an unmeasured result.", "撰写 [ARTIFACT_TYPE]，用 [your metric] 标记待补指标。"))),
    _seed("wf_7day_gap_closing_sprint", "study_plan_7day", ("Seven-day gap-closing sprint", "七天补缺冲刺"),
          ("Plan a week of benchmark practice and mock interviews.", "规划一周的基准练习与模拟面试。"),
          (("Identify the least-supported production assumption for [FAMILY].", "找出 [FAMILY] 中证据最薄弱的生产假设。"),
           ("List external prerequisites for [DISCIPLINE].", "列出 [DISCIPLINE] 的外部先修技能。"),
           ("Schedule a benchmark run and a mock interview for [FAMILY].", "为 [FAMILY] 安排基准练习与模拟面试。"),
           ("Write seven daily checkpoints in [ARTIFACT_TYPE].", "在 [ARTIFACT_TYPE] 中列出七个每日检查点。"))),
    _seed("wf_stakeholder_pushback_rehearsal", "roleplay", ("Stakeholder pushback rehearsal", "利益相关者追问演练"),
          ("Practice decision-first replies to a staff DS, hiring manager or PM.", "练习向资深数据科学家、招聘经理或产品经理先说决策。"),
          (TOOL_STEPS["get_scenario_context"], TOOL_STEPS["analyze_communication"],
           ("Rehearse a decision-first rebuttal with [PERSONA].", "对 [PERSONA] 的追问先给决定，再说理由。"),
           ("When [PERSONA] raises work authorization, include the non-legal-advice notice and confirm with DSO/ISSS.",
            "若 [PERSONA] 提及工作许可，注明非法律建议，并向 DSO/ISSS 确认。")), ROLE_TOOLS),
)


def export_skill_markdown(workflow):
    name = workflow.id.replace("_", "-")
    lines = ["---", f"name: {name}", "description: " + json.dumps(workflow.description_en), "---", "",
             "# " + workflow.name_en, "", workflow.description_en, "",
             "Bind the bracketed inputs to a public course, career family or stakeholder scenario. "
             "Use fresh practice examples and wait for a diagnostic case to be scored before debriefing it. "
             "Leave unmeasured outcomes as placeholders.", ""]
    for heading, steps in (("Procedure", workflow.parameterized_steps_en), ("步骤", workflow.parameterized_steps_zh)):
        lines.extend([f"## {heading}", "", *(f"{i}. {step}" for i, step in enumerate(steps, 1)), ""])
    return "\n".join([*lines, "## Tool sequence", "", *("- `" + name + "`" for name in workflow.tool_sequence), ""])


class WorkflowMemory:
    """One coaching session, with immutable snapshots and atomic usage updates."""

    def __init__(self):
        self._rows = {row.id: row for row in SEEDS}
        self._lock = RLock()

    def list(self):
        with self._lock:
            return tuple(self._rows.values())

    def get(self, workflow_id):
        with self._lock:
            return self._rows[workflow_id]

    def delete(self, workflow_id):
        with self._lock:
            if self._rows[workflow_id].source == "seeded":
                raise ValueError("Seeded workflows are read-only")
            del self._rows[workflow_id]

    def retrieve(self, query, discipline, target_market, workflow_kind, top_k=2):
        words = set(re.findall(r"\w+", query.casefold()))
        def rank(row):
            description = " ".join((row.name_en, row.name_zh, row.description_en, row.description_zh)).casefold()
            # Prefer the shipped plan on identical artifact paths, keeping repeated drafts reproducible.
            canonical = row.workflow_kind in ("interview_prep", "resume_star", "study_plan_7day") and row.tool_sequence == ARTIFACT_TOOLS
            return (row.workflow_kind == workflow_kind, sum(word in description for word in words),
                    canonical and row.source == "seeded", row.discipline == discipline,
                    row.target_market == target_market, row.source == "online_induced", row.uses)
        rows = (r for r in self.list() if r.discipline in ("all", discipline) and r.target_market in ("any", target_market)
                and (r.workflow_kind == workflow_kind or (workflow_kind == "debrief" and r.id == SEEDS[2].id)))
        return sorted(rows, key=rank, reverse=True)[:max(0, top_k)]

    def induce_from_execution(self, discipline, target_market, workflow_kind, tool_sequence, *, used_id=None):
        sequence = _sequence(discipline, target_market, workflow_kind, tool_sequence)
        key = _key(discipline, target_market, workflow_kind, sequence)
        with self._lock:
            used = self._rows.get(used_id)
            if used and used.id != key:
                self._rows[used.id] = replace(used, uses=used.uses + 1)
            if key in self._rows:
                row = replace(self._rows[key], uses=self._rows[key].uses + 1)
            else:
                self._make_room()
                row = _learned(key, discipline, target_market, workflow_kind, sequence, 1,
                               datetime.now(timezone.utc).isoformat())
            self._rows[key] = row
            return row

    def _make_room(self):
        learned = [r for r in self._rows.values() if r.source == "online_induced"]
        if len(learned) >= 20:
            del self._rows[min(learned, key=lambda r: (r.uses, r.created_at, r.id)).id]

    def restore(self, payloads):
        """Reload learned recipes from storage and return how many were accepted.

        Only the context, tool names, counter and timestamp are read. Each recipe is rebuilt
        from the shipped step vocabulary, so stored prose never reaches a prompt or an export.
        """
        accepted = 0
        for payload in payloads:
            try:
                discipline, market = payload["discipline"], payload["target_market"]
                kind, uses, created = payload["workflow_kind"], payload["uses"], payload["created_at"]
                sequence = _sequence(discipline, market, kind, payload["tool_sequence"])
                if type(uses) is not int or not 1 <= uses <= 10**9 or not isinstance(created, str):
                    raise ValueError
                datetime.fromisoformat(created)
            except (KeyError, TypeError, ValueError):
                continue
            key = _key(discipline, market, kind, sequence)
            with self._lock:
                if key not in self._rows:
                    self._make_room()
                self._rows[key] = _learned(key, discipline, market, kind, sequence, uses, created)
            accepted += 1
        return accepted


def workflow_payload(workflow):
    """A JSON-ready copy of one recipe."""
    return {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(workflow).items()}


def _sequence(discipline, target_market, workflow_kind, tool_sequence):
    if discipline not in get_args(Discipline) or target_market not in ("any", "cn", "us"):
        raise ValueError("Unknown workflow context")
    allowed = {"roleplay": ROLE_TOOLS, "debrief": DEBRIEF_TOOLS, COPILOT_KIND: COPILOT_TOOLS,
               **{r.workflow_kind: ARTIFACT_TOOLS for r in SEEDS[:3]}}.get(workflow_kind)
    if isinstance(tool_sequence, str) or not isinstance(tool_sequence, (list, tuple)):
        raise ValueError("Unknown workflow tool sequence")
    observed = tuple(tool_sequence)
    if not allowed or not observed or len(observed) > 32 or any(t not in allowed for t in observed):
        raise ValueError("Unknown workflow tool sequence")
    # Collapse retries. Remember order of first use, never a provider's call IDs.
    return tuple(dict.fromkeys(observed))


def _key(discipline, target_market, workflow_kind, sequence):
    signature = json.dumps([discipline, target_market, workflow_kind, sequence]).encode()
    return "wf_learned_" + hashlib.sha256(signature).hexdigest()[:20]


def _learned(key, discipline, target_market, workflow_kind, sequence, uses, created_at):
    base = next((r for r in SEEDS if r.workflow_kind == workflow_kind), SEEDS[2])
    en, zh = {"debrief": ("Four-dimension debrief", "四维诊断复盘"),
              COPILOT_KIND: ("Autonomous career copilot plan", "自主求职助手计划")}.get(
                  workflow_kind, (base.name_en, base.name_zh))
    steps = [TOOL_STEPS[t] if t != "render_artifact" else
             (base.parameterized_steps_en[-1], base.parameterized_steps_zh[-1]) for t in sequence]
    return replace(base, id=key, workflow_kind=workflow_kind, name_en=en, name_zh=zh,
                   description_en=f"Reuse the {en.lower()} procedure for [DISCIPLINE].",
                   description_zh=f"在 [DISCIPLINE] 中复用“{zh}”步骤。", discipline=discipline,
                   target_market=target_market, source="online_induced", uses=uses,
                   created_at=created_at, tool_sequence=sequence,
                   parameterized_steps_en=tuple(en for en, zh in steps),
                   parameterized_steps_zh=tuple(zh for en, zh in steps))
