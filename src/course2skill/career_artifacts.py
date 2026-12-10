"""Compile exportable Markdown from public graph evidence and optional project notes."""

import re
import unicodedata

from .comm_coach import AUTHORIZATION_NOTICE
from .quality_critic import AUTH_TERMS, OUTCOME_CLAIM, review_once, supported_claims

ARTIFACT_TITLES = {
    "interview_prep": ("Interview prep card", "面试深挖备考卡"),
    "resume_star": ("Resume STAR upgrade", "简历项目 STAR 升级稿"),
    "study_plan_7day": ("Seven-day bridge plan", "七天补缺冲刺计划"),
}
MARKET_BRIEFS = {
    "cn": ("China campus interview · Prepare a project deep dive. Identify the component you owned and defend one design choice.",
           "国内校招 · 准备项目深挖，明确你负责的模块，并解释一项设计取舍。"),
    "us": ("US interview · Open with your individual contribution, then explain how you validated it to a hiring manager.",
           "美国面试 · 先说明个人贡献，再向招聘经理解释验证方式。"),
    "global": ("Global team · Define one domain term for a cross-functional reviewer and agree on the evidence for the next decision.",
               "跨国团队 · 向跨职能同事解释一个专业术语，并就下一项决策所需证据达成一致。"),
}
STEPS = [("Identify discipline and course assumptions", "识别学科与课程假设"),
         ("Trace production failure modes", "提取真实工业界生产失效模式"),
         ("Match open-source practice tasks", "匹配开源实战任务"),
         ("Generate the deliverable", "生成可交付产物")]


def render_artifact(request, family, focus=0, lead_task=0, delta_index=0, excerpt=None):
    zh = request.ui_language == "zh-CN"
    lang = "zh" if zh else "en"
    def t(en, chinese):
        return chinese if zh else en

    kind = request.artifact_type
    title = ARTIFACT_TITLES[kind][zh]
    delta = {k: v[lang] for k, v in family["assumption_delta"][delta_index].items()}
    tasks = sorted(enumerate(family["practice_tasks"]), key=lambda item: item[0] != lead_task)
    exercises = [f"[{x['name']}]({x['url']}) — {x['exercise'][lang]}" for _, x in tasks]
    gaps = [g[lang] for g in family["external_skill_gaps"]]
    questions = [q[lang] for q in family["interview_prompts"]]
    order = sorted(range(len(questions)), key=lambda i: i != focus)
    assumption, failure = delta["textbook_assumption"], delta["production_violation"]
    check, consequence, action = delta["detection_method"], delta["consequence"], delta["justified_response"]
    heading = family["title"][lang]
    lines = [f"# {title}", "", f"**{heading}**", "", MARKET_BRIEFS[request.target_market][zh], ""]
    if kind == "interview_prep":
        lines.extend(["## " + t("Classroom assumption", "课堂假设"), assumption,
                      "", "## " + t("Production pitfall", "生产失效模式"), failure, consequence, "",
                      "## " + t("Interviewer follow-ups", "面试追问")])
        frameworks = ([f[lang] for f in family["interview_frameworks"]] if "interview_frameworks" in family
                      else [check, action, t("Name the decision at risk. ", "指出可能受影响的决策。") + consequence])
        for n, i in enumerate(order, 1):
            lines.extend(["", f"### {n}. {questions[i]}", frameworks[i]])
    elif kind == "resume_star":
        notes = request.user_project_notes or t("[your project summary]", "[你的项目摘要]")
        # Keep the student's own evidence distinct from the editable claim.
        quote = "\n".join("> " + line for line in notes.splitlines())
        subject = " ".join((excerpt or notes).split()).rstrip(".。")
        measure = family["resume_measure"][lang]
        lines.extend(["## " + t("Before", "修改前"), quote, "",
                      "## " + t("After · editable STAR bullet", "修改后 · STAR 简历草稿"),
                      t(f"Project — {subject}. My responsibility was [specific decision]. "
                        "I compared [baseline] with [change you actually implemented] under [tested failure condition]. "
                        f"I tracked {measure} in [validation record]: [your metric]. The tradeoff was [observed cost].",
                        f"项目背景：{subject}。我负责[具体决策]，在[实际测试的失效条件]下比较[基线]和[亲自实施的改动]。"
                        f"依据[验证记录]对比{measure}，测得 [your metric]，代价为[实际取舍]。"), "",
                      "## " + t("Evidence to fill the draft", "补全草稿所需的证据"),
                      "- **S** — " + t("Which part of this condition appeared in your project? ", "项目中遇到了其中哪种情况？") + failure,
                      "- **T** — " + questions[focus],
                      "- **A** — " + t("Possible validation to document: ", "可记录的验证方式：") + check,
                      "- **R** — " + t("Replace placeholders with a measured baseline, result, unit and comparison window. Keep only work you performed.",
                                      "用实际基线、结果、单位和比较窗口替换占位符，只保留亲自完成的工作。")])
    else:
        days = [
            t("Write the baseline assumption in your own words. ", "用自己的话写出基线假设。") + assumption,
            t("Create a reproducible failure case. ", "构造一个可复现的失效案例。") + failure,
            t("Build a notebook or trace for ", "为以下技能建立实验笔记或追踪记录：") + gaps[0] + ". " + exercises[0],
            t("Run a mock interview. Answer with the trace and name one limitation. ", "进行模拟面试，用记录作答并指出一项局限。") + questions[focus],
            t("Implement a check for ", "为以下技能实现检查：") + gaps[-1] + ". " + exercises[1],
            t("Compare the baseline and adaptation on fresh inputs. ", "在新输入上对比基线与调整方案。") + action,
            t("Deliver a decision memo and defend it in a mock interview. Attach the check: ", "提交决策备忘录并模拟答辩，附上验证：") + check,
        ]
        for n, day in enumerate(days, 1):
            lines.extend([t(f"## Day {n}", f"## 第 {n} 天"), day, ""])
    if kind == "interview_prep":
        lines.extend(["", "## " + t("Open-source practice", "开源实战"), *["- " + e for e in exercises]])
    return {"family_id": family["family_id"], "discipline": family["discipline"], "artifact_type": kind,
            "target_market": request.target_market, "ui_language": request.ui_language, "title": title,
            "agent_plan": [step[zh] for step in STEPS], "markdown": "\n".join(lines).rstrip() + "\n"}


def critique_and_refine_artifact(draft, request, family, **choices):
    """Inspect the actual Markdown against the chosen public family and rebuild weak sections once."""
    zh = request.ui_language == "zh-CN"
    lang = "zh" if zh else "en"
    kind = request.artifact_type
    notes = request.user_project_notes or ""
    needs_notice = bool(AUTH_TERMS.search(unicodedata.normalize("NFKC", notes + "\n" + draft["markdown"])))
    if OUTCOME_CLAIM.search(unicodedata.normalize("NFKC", notes)):
        request = request.model_copy(update={"user_project_notes": None})
        choices.pop("excerpt", None)
    baseline = render_artifact(request, family, **choices)["markdown"]
    selected = family["assumption_delta"][choices.get("delta_index", 0)]
    failure, check = (selected[k][lang] for k in ("production_violation", "detection_method"))
    tasks = family["practice_tasks"]
    task = tasks[choices.get("lead_task", 0)]
    gaps = [g[lang] for g in family["external_skill_gaps"]]
    action = re.compile(r"\b(write|record|build|compare|create|run|implement|deliver|test|attach|verify|measure|document|check|replace)\b"
                        r"|写|记录|建立|对比|构造|运行|进行|实现|提交|验证|比较|替换", re.I)
    def evaluate(result):
        md = result["markdown"]
        if kind == "resume_star":
            structured = all(f"- **{k}**" in md for k in "STAR") and bool(action.search(md))
        elif kind == "study_plan_7day":
            days = re.findall(r"^## (?:Day (\d+)|第 (\d+) 天)\n(.+)", md, re.M)
            structured = [en or zh_day for en, zh_day, _ in days] == list("1234567") and all(action.search(day) for _, _, day in days)
        else:
            structured = any(q[lang] in md for q in family["interview_prompts"]) and "### 1." in md
        grounded = any(t["url"] in md and t["exercise"][lang] in md for t in tasks) or any(g in md for g in gaps)
        # New practice links and public verification instructions are also evidence.
        evidence = "\n".join([baseline, failure, check, *(f"- [{t['name']}]({t['url']}) — {t['exercise'][lang]}" for t in tasks)])
        honest = supported_claims(md, evidence, needs_notice, AUTHORIZATION_NOTICE if AUTHORIZATION_NOTICE in md else None)
        if kind == "resume_star" and not re.search(r"\d", notes):
            honest = honest and "[your metric]" in md
        return (failure in md and check in md, bool(md.startswith("# ") and structured), grounded, honest)

    def revise(result, marks):
        md = result["markdown"] if marks[1] and marks[3] else baseline
        if failure not in md or check not in md:
            md += "\n## " + ("验证生产约束" if zh else "Verify the production constraint") + f"\n{failure}\n{check}\n"
        if not any(t["url"] in md and t["exercise"][lang] in md for t in tasks) and not any(g in md for g in gaps):
            md += "\n## " + ("开源实战" if zh else "Open-source practice") + f"\n- [{task['name']}]({task['url']}) — {task['exercise'][lang]}\n"
        if needs_notice and AUTHORIZATION_NOTICE not in md:
            md += "\n" + AUTHORIZATION_NOTICE + "\n"
        return {**result, "markdown": md}

    return review_once(draft, evaluate, revise)
