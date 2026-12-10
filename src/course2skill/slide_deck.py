"""Compile and revise a four-frame teaching deck from the public career catalog."""
import html
import json
import re
import unicodedata

from pydantic import TypeAdapter

from .career_artifacts import MARKET_BRIEFS
from .career_graph import engine, families
from .comm_coach import AUTHORIZATION_NOTICE
from .quality_critic import AUTH_TERMS, OUTCOME_CLAIM
from .schemas import PracticeText, SlideDeckRequest


STAGES = ("problem", "mechanism", "results", "conclusion")
LABELS = (("Problem", "问题"), ("Mechanism", "机制"), ("Proof", "证据"), ("Pitch", "陈述"))
TITLES = (("Classroom assumption vs. production reality", "课堂假设与生产现场"),
          ("Core mechanism & assumption delta", "核心机制与假设变化"),
          ("Interview trap & open-source benchmark proof", "面试陷阱与开源验证"),
          ("STAR technical pitch & 7-day action plan", "STAR 技术陈述与七天行动计划"))
# Each pair has an export expression and a screen-readable equivalent for the offline UI.
NOTATION = {
    "stat_testing_to_ab_experimentation": (
        r"$n_{\mathrm{stop}}=n_{\mathrm{planned}}$", "n(stop) = n(planned)"),
    "linalg_svd_to_stable_ml_preprocessing": (
        r"$\kappa_2(X)=\sigma_{\max}(X)/\sigma_{\min}(X)$", "κ₂(X) = σmax(X) / σmin(X)"),
    "calc_gradients_to_optimization_diagnostics": (
        r"$\theta_{t+1}=\theta_t-\eta_t g_t$", "θₜ₊₁ = θₜ − ηₜ gₜ"),
    "bayes_to_decision_thresholding": (
        r"$P(F\mid A)=P(A\mid F)P(F)/P(A)$", "P(F | A) = P(A | F) P(F) / P(A)"),
    "mle_to_censored_and_misspecified_modeling": (
        r"$L_i=f(t_i)^{\delta_i} S(t_i)^{1-\delta_i}$", "Lᵢ = f(tᵢ)^δᵢ S(tᵢ)^(1 − δᵢ)"),
    "bias_variance_to_temporal_shift_validation": (
        r"$t_{\mathrm{label\ available}}\le t_{\mathrm{forecast}}$", "t(label available) ≤ t(forecast)"),
    "cs_dsa_to_production_latency": (
        r"$L_{99}=Q_{0.99}(t_{\mathrm{finish}}-t_{\mathrm{arrival}})$", "L₉₉ = Q₀.₉₉(t_finish − t_arrival)"),
    "cs_db_to_distributed_consistency": (
        r"$v_{\mathrm{read}}(k)\ge v_{\mathrm{last\ write}}(k)$", "v(read, k) ≥ v(last write, k)"),
    "econ_ols_to_causal_endogeneity": (
        r"$\mathrm{DiD}=\Delta\bar Y_{\mathrm{treated}}-\Delta\bar Y_{\mathrm{control}}$",
        "DiD = ΔȲ(treated) − ΔȲ(control)"),
    "fin_bs_to_liquidity_slippage": (
        r"$C_{\mathrm{buy}}=\sum_i q_i(p_i-p_{\mathrm{arrival}})$", "C(buy) = Σᵢ qᵢ (pᵢ − p_arrival)"),
    "ece_control_to_sensor_drift": (r"$e_t=r_t-y_t$", "eₜ = rₜ − yₜ"),
    "bio_rct_to_observational_confounding": (
        r"$t_{\mathrm{eligibility}}=t_{\mathrm{assignment}}=t_{\mathrm{start}}$",
        "t(eligibility) = t(assignment) = t(start)"),
}
INTENTS = {
    "simplify": r"\b(simplify|concise|shorter|simpler)\b|精简|简化|降低负荷",
    "cn": r"\b(cn|china)\b|国内|校招|秋招|大厂",
    "us": r"\b(us|star|behavioral)\b|美国|简历",
    "followup": r"\b(follow[ -]?up|pitfall|staff|senior)\b|追问|反问|深挖",
    "benchmark": r"\b(benchmarks?|open[ -]source|coding)\b|实战|开源",
    "bilingual": r"\b(bilingual|chinese)\b|双语|中文",
}
DECK_DISCIPLINES = {"ds_math": "math_ds", "cs_swe": "cs_systems", "econ_fin": "econ_finance",
                    "bio_health": "bio_chem", "ece_eng": "engineering"}
PRACTICE = TypeAdapter(PracticeText)
METHOD = "ICME-2026 Auto-Slides (PMRC + Cognitive Load Theory)"


def _family(family_id):
    family = families(engine()).get(family_id)
    if family is None:
        raise ValueError("Unknown career pathway")
    return family


def _words(text):
    # Count Han characters in pairs as a length estimate for unsegmented Chinese.
    han = re.findall(r"[\u3400-\u9fff]", text)
    return (len(han) + 1) // 2 + len(re.findall(r"[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*", text))


def _visible(slide):
    return " ".join([slide["title"], slide["core_message"], *slide["bullets"],
                     slide["formula_or_invariant"] or "", *(s["name"] for s in slide["sources"])])


def _audit(deck):
    slides = deck["slides"]
    levels = ("low", "moderate", "high")
    for slide in slides:
        count = slide["word_count"] = _words(_visible(slide))
        slide["cognitive_load"] = levels[2 if count > 130 else int(count > 85 or len(slide["bullets"]) > 3)]
    deck["pedagogy_audit"] = {
        "structure": "PMRC", "source_verified": True, "epistemic_honesty_verified": True,
        "max_bullets_per_slide": max(len(s["bullets"]) for s in slides),
        "avg_words_per_slide": round(sum(s["word_count"] for s in slides) / len(slides)),
        "cognitive_load": max((s["cognitive_load"] for s in slides), key=levels.index),
        "latex_preserved": slides[1]["formula_or_invariant"] == NOTATION.get(
            deck["family_id"], (slides[1]["assumption_delta"]["detection_method"],))[0],
    }
    return deck


def _source(task):
    return {k: task[k] for k in ("name", "url")}


def build_career_slide_deck(family_id, *, target_market="global", ui_language="en-US", project_notes=None):
    SlideDeckRequest(family_id=family_id, target_market=target_market, ui_language=ui_language,
                    project_notes=project_notes)
    family = _family(family_id)
    zh = ui_language == "zh-CN"
    lang = "zh" if zh else "en"
    def t(en, chinese):
        return chinese if zh else en

    if project_notes:
        notes = unicodedata.normalize("NFKC", project_notes)
        if OUTCOME_CLAIM.search(notes) or re.search(r"salary|compensation lift|薪资|涨薪", notes, re.I):
            raise ValueError("Use a project observation or a measured technical result")
    delta = {k: v[lang] for k, v in family["assumption_delta"][0].items()}
    assumption, failure = delta["textbook_assumption"], delta["production_violation"]
    check, risk, action = delta["detection_method"], delta["consequence"], delta["justified_response"]
    task = family["practice_tasks"][0]
    measure = family["resume_measure"][lang]
    slides = []

    def add(message, bullets, notes, *, formula=None, sources=()):
        i = len(slides)
        slides.append({"index": i + 1, "stage": STAGES[i], "stage_label": LABELS[i][zh],
                       "title": TITLES[i][zh], "core_message": message, "bullets": bullets,
                       "formula_or_invariant": formula, "speaker_notes": notes, "source_verified": True,
                       "sources": list(sources)})

    add(failure, [t("Classroom · ", "课堂 · ") + assumption,
                  t("Roles · ", "岗位 · ") + ", ".join(family["target_roles"]),
                  MARKET_BRIEFS[target_market][zh]], risk)
    formula, display = NOTATION.get(family_id, (check, check))
    add(action, [t("Signal · ", "检测 · ") + check, t("Risk · ", "后果 · ") + risk],
        assumption + "\n" + failure, formula=formula)
    slides[-1]["assumption_delta"] = delta
    slides[-1]["display_notation"] = display
    add(family["interview_prompts"][0][lang],
        [t("Pitfall · ", "陷阱 · ") + assumption,
         task["name"] + " · " + task["exercise"][lang],
         t("External prerequisite · ", "课外先修 · ") + family["external_skill_gaps"][0][lang]],
        t("Bring the run configuration, baseline and trace. Explain which observation would change your decision.",
          "带上运行配置、基线和记录，说明哪项观察会让你改变决定。"), sources=[_source(task)])
    pitch = t("I recommend [decision]. I tested [change] against [baseline]. ",
              "我建议[具体决策]。我将[亲自实施的改动]与[基线]进行比较。") + measure + " · [your metric]"
    notes = t("STAR rehearsal: describe the failure, name your responsibility, explain the check, then cite your own result.",
              "STAR 演练：说明失效背景和个人任务，解释验证动作，再引用亲自测得的结果。")
    if project_notes:
        notes += "\n" + t("Student project note · ", "个人项目摘要 · ") + project_notes
        if AUTH_TERMS.search(unicodedata.normalize("NFKC", project_notes)):
            notes += "\n" + AUTHORIZATION_NOTICE
    add(t("Lead with the decision you can defend.", "先陈述有证据支撑的决策。"),
        [pitch, t("Days 1–2 · Define the baseline, then reproduce the failure.",
                  "第 1–2 天 · 定义基线，再复现失效。"),
         t("Days 3–5 · Run ", "第 3–5 天 · 运行 ") + task["name"] +
         t(", change one assumption, then compare traces.", "，改变一项假设，再对比记录。"),
         t("Days 6–7 · Draft the STAR account and rehearse a follow-up.",
           "第 6–7 天 · 写出 STAR 陈述，演练一次追问。")], notes)
    return _audit({"deck_version": "1.0", "methodology": METHOD, "family_id": family_id,
                   "discipline": DECK_DISCIPLINES[family["discipline"]], "title": family["title"][lang],
                   "subtitle": t("Classroom → Production", "从课堂到生产现场"), "target_market": target_market,
                   "ui_language": ui_language, "initial_market": target_market,
                   "project_notes": project_notes, "revision": 1,
                   "slides": slides, "revision_log": []})


def _targets(instruction, index, action):
    if index is None:
        if re.search(r"\ball\b|全部|所有|全篇", instruction, re.I):
            return [1, 2, 3, 4]
        match = re.search(r"\bslide\s*(-?\d+)|第\s*(\d+)\s*[页頁张]", instruction, re.I)
        if match:
            index = int(match[1] or match[2])
        else:
            index = {"followup": 3, "benchmark": 3, "us": 4, "cn": 1}.get(action, 2)
    if type(index) is not int or not 1 <= index <= 4:
        raise ValueError("Choose a slide from 1 to 4")
    return [index]


def _add_note(slide, text):
    if text and text not in slide["speaker_notes"].splitlines():
        slide["speaker_notes"] += "\n" + text


def _add_bullet(slide, text):
    bullets = slide["bullets"]
    if text not in bullets:
        if len(bullets) == 4:
            _add_note(slide, bullets.pop())
        bullets.append(text)


def _apply_edit(deck, family, record):
    zh = deck["ui_language"] == "zh-CN"
    lang = "zh" if zh else "en"
    def t(en, chinese):
        return chinese if zh else en

    action, option = record["action"], record["option"]
    delta = deck["slides"][1]["assumption_delta"]
    for index in record["slides"]:
        slide = deck["slides"][index - 1]
        if action == "simplify":
            # Move detail to the presenter view before reducing the visible load.
            if len(slide["bullets"]) > 1:
                _add_note(slide, slide["bullets"].pop())
            while len(slide["bullets"]) > 1 and _words(_visible(slide)) > 85:
                _add_note(slide, slide["bullets"].pop())
            if _words(_visible(slide)) > 85:
                _add_note(slide, slide["core_message"])
                slide["core_message"] = t("What changes the decision?", "什么证据会改变决策？")
        elif action == "followup":
            probe = family["interview_prompts"][option][lang]
            _add_bullet(slide, t("Staff follow-up · ", "资深面试官追问 · ") + probe)
            _add_note(slide, t("Start with your decision. Defend it with this check: ",
                               "先说决策，再用这项核查支撑判断：") + delta["detection_method"])
        elif action in ("cn", "us"):
            lenses = {"cn": t("China campus rounds · Defend your design, then handle a changed constraint.",
                              "国内秋招技术一面讲清设计，二面用场景追问深挖取舍。"),
                      "us": t("US STAR · I chose [action] under [constraint]. Result vs baseline: [your metric].",
                              "美国 STAR · 在[约束]下我选择了[行动]，对比基线的结果为 [your metric]。")}
            old_frames = {*lenses.values(), *(brief[zh] for brief in MARKET_BRIEFS.values())}
            slide["bullets"] = [b for b in slide["bullets"] if b not in old_frames]
            _add_bullet(slide, lenses[action])
            _add_note(slide, MARKET_BRIEFS[action][zh] + " " + family["interview_prompts"][option][lang])
        elif action == "benchmark":
            task = family["practice_tasks"][option]
            _add_bullet(slide, task["name"] + " · " + task["exercise"][lang])
            if _source(task) not in slide["sources"]:
                slide["sources"].append(_source(task))
            _add_note(slide, t("Record the input, baseline and observed difference.", "记录输入、基线与实测差异。"))
        elif action == "bilingual":
            gap = family["external_skill_gaps"][option]
            _add_bullet(slide, gap["en"] + " / " + gap["zh"])
        else:
            field = ("detection_method", "consequence", "justified_response")[option]
            _add_note(slide, slide["core_message"])
            slide["core_message"] = delta[field]
            _add_note(slide, t("Ask the reviewer to identify the observation behind this decision.",
                               "请听众指出支持该决策的观察证据。"))
    if action in ("cn", "us") and len(record["slides"]) == 4:
        deck["target_market"] = action
    deck["revision"] = record["revision"]
    deck["revision_log"].append(record)


def _options(family, lang):
    prompts = [q[lang] for q in family["interview_prompts"]]
    return {"followup": prompts, "cn": prompts, "us": prompts,
            "benchmark": [task["name"] for task in family["practice_tasks"]],
            "bilingual": [gap[lang] for gap in family["external_skill_gaps"]],
            "simplify": ["move detail to notes"], "focus": ["verification", "consequence", "response"]}


def _restore(deck):
    """Replay bounded, source-indexed edits. A posted verification badge is never evidence."""
    if not isinstance(deck, dict) or not isinstance(deck.get("revision_log"), list):
        raise ValueError("Expected a generated slide deck")
    log = deck["revision_log"]
    if len(log) > 256:
        raise ValueError("Deck revision history exceeds the editor limit")
    try:
        base = build_career_slide_deck(deck["family_id"], target_market=deck["initial_market"],
                                       ui_language=deck["ui_language"], project_notes=deck["project_notes"])
        family = _family(base["family_id"])
        options = _options(family, "zh" if base["ui_language"] == "zh-CN" else "en")
        for revision, record in enumerate(log, 2):
            if (not isinstance(record, dict) or set(record) != {"revision", "action", "option", "slides", "mode"}
                    or type(record["revision"]) is not int or record["revision"] != revision
                    or record["mode"] not in ("offline", "live_llm")
                    or type(record["option"]) is not int or not 0 <= record["option"] < len(options[record["action"]])
                    or record["slides"] not in ([1], [2], [3], [4], [1, 2, 3, 4])
                    or any(type(i) is not int for i in record["slides"])):
                raise ValueError("Invalid slide revision")
            _apply_edit(base, family, record)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Invalid slide deck or revision") from exc
    if _audit(base) != deck:
        raise ValueError("The submitted deck differs from its public sources and edit history")
    return base, family, options


def refine_career_slide_deck(deck, instruction, *, slide_index=None, ui_language="en-US", client=None):
    instruction = PRACTICE.validate_python(instruction, strict=True)
    deck, family, options = _restore(deck)
    if len(deck["revision_log"]) >= 256:
        raise ValueError("Deck revision history exceeds the editor limit")
    intent = next((a for a, pattern in INTENTS.items() if re.search(pattern, instruction, re.I)), "focus")
    targets = _targets(instruction, slide_index, intent)
    option = int(intent in ("benchmark", "followup") and len(options[intent]) > 1)
    if intent == "focus":
        if re.search(r"risk|impact|consequence|风险|后果", instruction, re.I):
            option = 1
        elif re.search(r"response|decision|adapt|决策|调整", instruction, re.I):
            option = 2
    mode = "offline"
    if client is not None and client.base_url:
        allowed = options if intent == "focus" else {intent: options[intent]}
        try:
            choice = client.select_slide_edit({
                "instruction": instruction, "command_language": ui_language, "options": allowed,
                "slides": [deck["slides"][i - 1] for i in targets]})
            if (isinstance(choice, dict) and set(choice) == {"action", "option"} and choice["action"] in allowed
                    and type(choice["option"]) is int and 0 <= choice["option"] < len(allowed[choice["action"]])):
                intent, option, mode = choice["action"], choice["option"], "live_llm"
        except (ValueError, TypeError, LookupError, RuntimeError, OSError):
            pass  # Transport and malformed responses both retain the local edit.
    record = {"revision": deck["revision"] + 1, "action": intent, "option": option,
              "slides": targets, "mode": mode}
    _apply_edit(deck, family, record)
    return _audit(deck)


def render_marp_markdown(deck) -> str:
    def prose(text):
        return re.sub(r"([\\*_])", r"\\\1", html.escape(" ".join(text.split()), quote=False))

    frames = []
    for slide in deck["slides"]:
        lines = [prose(deck["title"]) + " · " + prose(slide["stage_label"]), "",
                 "# " + prose(slide["title"]), "", "> " + prose(slide["core_message"]), ""]
        lines.extend("- " + prose(b) for b in slide["bullets"])
        if callout := slide["formula_or_invariant"]:
            lines += ["", callout if callout.startswith("$") else prose(callout)]
        if slide["sources"]:
            lines += ["", " · ".join(f"[{prose(s['name'])}]({s['url']})" for s in slide["sources"])]
        notes = html.escape(" ".join(slide["speaker_notes"].split()), quote=False).replace("--", "–")
        lines += ["", "<!-- " + notes + " -->"]
        frames.append("\n".join(lines))
    return "---\nmarp: true\ntheme: default\npaginate: true\nmath: katex\n---\n\n" + "\n\n---\n\n".join(frames) + "\n"


_TEX_ESCAPE = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&", "%": r"\%",
               "#": r"\#", "_": r"\_", "$": r"\$", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
               "→": r"\(\rightarrow\)", "≥": r"\(\ge\)", "≤": r"\(\le\)", "Δ": r"\(\Delta\)",
               "<": r"\textless{}", ">": r"\textgreater{}"}


def _tex(text):
    """Keep simple inline notation. Escape arbitrary prose and user-supplied commands."""
    parts = re.split(r"(\$[^\s$][^$\n]*?(?<!\s)\$)", " ".join(text.split()))
    for i, part in enumerate(parts):
        if i % 2 and _safe_math(part[1:-1]):
            continue
        parts[i] = "".join(_TEX_ESCAPE.get(c, c) for c in part)
    return "".join(parts)


def _safe_math(expr):
    allowed = re.sub(r"\\(?:mathrm|kappa|sigma|max|min|theta|eta|mid|delta|le|ge|Delta|bar|sum|frac|sqrt)(?![A-Za-z])|\\ ", "", expr)
    if "^^" in allowed or not re.fullmatch(r"[a-zA-Z0-9\s(){}_^=.,+|/*<>-]+", allowed):
        return False
    depth = 0
    for c in allowed:
        depth += (c == "{") - (c == "}")
        if depth < 0:
            return False
    return depth == 0


def render_beamer_latex(deck) -> str:
    lines = [r"\documentclass{beamer}", r"\usetheme{Madrid}"]
    if re.search(r"[\u3400-\u9fff]", json.dumps(deck, ensure_ascii=False)):
        lines += ["% Compile with XeLaTeX.", r"\usepackage[UTF8,fontset=fandol]{ctex}"]
    lines += [r"\title{" + _tex(deck["title"]) + "}", r"\subtitle{" + _tex(deck["subtitle"]) + "}",
              r"\date{}", r"\begin{document}", r"\frame{\titlepage}"]
    for slide in deck["slides"]:
        lines += [r"\begin{frame}{" + _tex(slide["title"]) + "}", r"\small",
                  r"\textbf{" + _tex(slide["core_message"]) + "}", r"\begin{itemize}"]
        lines.extend(r"\item{" + _tex(b) + "}" for b in slide["bullets"])
        lines.append(r"\end{itemize}")
        if callout := slide["formula_or_invariant"]:
            lines.append(r"\par " + _tex(callout))
        for source in slide["sources"]:
            lines.append(r"\par\href{" + _tex(source["url"]) + "}{" + _tex(source["name"]) + "}")
        lines += [r"\note{" + _tex(slide["speaker_notes"]) + "}", r"\end{frame}"]
    return "\n".join([*lines, r"\end{document}", ""])
