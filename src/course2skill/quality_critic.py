"""Deterministic reviewer of specialist output, separate from student assessment."""

import re
import unicodedata

from .comm_coach import AUTHORIZATION_NOTICE

AUTH_TERMS = re.compile(
    r"(?<![A-Za-z0-9])(?:CPT|OPT|F[\s‐‑–-]?1|STEM\s*(?:OPT|extension)|H-?1B|EAD|I[\s-]?20|"
    r"sponsorship|visas?|work[\s-]+(?:authori[sz]ation|permit))(?![A-Za-z0-9])|签证|工作许可|工签|绿卡", re.I)
OUTCOME_CLAIM = re.compile(
    r"(?:保证|一定|必定|包你).{0,12}(?:录取|录用|入职|转正|进大厂|拿到?.*offer)|"
    r"(?:录用率|转正率|就业准备度).{0,8}\d+\s*[%％]|"
    r"肯定能?拿到?\s*offer|稳拿\s*offer|稳了|录用概率|拿到.*概率很高|具备.*入职能力|就业率|"
    r"get\s+you\s+hired|will\s+get\s+hired|ready\s+for\s+(?:(?:a|the)\s+)?(?:job|market|industry)|"
    r"(?:offer|hiring)[\s_-]+(?:likelihood|probability)|"
    r"job[\s_-]*(?:ready|readiness)|employment[\s_-]*probability|"
    r"(?:guarantee\w*|certain|definitely|for\s+sure|will\s+(?:get|land|secure)|'ll\s+(?:get|land|secure)).{0,80}(?:interview|offer|hired|job|role)|"
    r"(?:interview|offer|employment|job|role).{0,40}(?:guaranteed|probability|chance|for\s+sure)", re.I | re.S)
# A pay figure is a forecast the public graph cannot support, in a draft or a reply.
SALARY_CLAIM = re.compile(
    r"(?:salar(?:y|ies)|compensation|total\s+comp|base\s+pay|pay\s+(?:raise|bump|range)|signing\s+bonus)"
    r".{0,40}(?:[$¥￥€£]\s*\d|\d[\d,.]*\s*(?:k\b|%|usd|rmb|万|元))|"
    r"(?:[$¥￥€£]\s*\d[\d,.]*\s*k?|\d[\d,.]*\s*(?:k\b|万|元)).{0,40}(?:salar(?:y|ies)|compensation|offer|package)|"
    r"(?:薪资|年薪|月薪|薪酬|薪水|总包|涨薪|起薪).{0,16}\d|\d[\d,.]*\s*(?:k|万|元).{0,12}(?:薪|总包|offer)|"
    r"(?:expected|predicted|estimated|projected)\s+(?:salar(?:y|ies)|compensation|pay)|预期薪资|薪资预测|预测薪资",
    re.I | re.S)

CRITERIA = (
    ("production_specificity", "Production failure and verification", "生产失效与验证"),
    ("structure_and_actionability", "Framework and next action", "结构与下一步"),
    ("open_source_grounding", "Practice task or external prerequisite", "实战任务或外部先修技能"),
    ("epistemic_and_metric_honesty", "Evidence, metrics and authorization", "证据、指标与工作许可"),
)


def review_once(draft, evaluate, revise):
    before = evaluate(draft)
    refined = not all(before)
    if refined:
        draft = revise(draft, before)
    after = evaluate(draft)
    criteria = [{"id": key, "label_en": en, "label_zh": zh, "before": bool(b), "after": bool(a)}
                for (key, en, zh), b, a in zip(CRITERIA, before, after, strict=True)]
    score = sum(after)
    return {**draft, "critic_review": {
        "score_before": sum(before), "score_after": score, "max_score": len(criteria),
        "refined": refined, "criteria": criteria,
        "summary_en": f"The coaching draft meets {score} of 4 review criteria.",
        "summary_zh": f"此辅导稿符合四项评审标准中的 {score} 项。"}}


def supported_claims(text, sources, needs_notice, notice):
    normalized = unicodedata.normalize("NFKC", text)
    if OUTCOME_CLAIM.search(normalized) or (needs_notice and notice != AUTHORIZATION_NOTICE):
        return False
    # A matching number alone cannot justify a different claim. Keep the entire
    # statement, including its units and outcome, tied to the source text.
    measures = re.compile(r"\d|\b(?:doubled|tripled|halved|twofold|threefold|millions?|billions?)\b"
                          r"|\b(?:percent|percentage points|times faster)\b|翻番|翻倍|减半|百分之|[一二三四五六七八九十]+[倍成]", re.I)
    evidence = unicodedata.normalize("NFKC", sources)
    return all(part.strip() in evidence for part in re.split(r"[。！？!?\n]|(?<=\D)\.\s", normalized)
               if measures.search(part))
