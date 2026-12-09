"""English-first communication rehearsal with opt-in, presentation-only overlays."""

import re
from pathlib import Path
from urllib.parse import urlsplit

from .graph_engine import DATA_ROOT, read_json

AUTHORIZATION_NOTICE = ("Educational communication practice only, not legal or immigration advice. "
                        "Confirm individual authorization and dates with your university DSO/ISSS.")
OFFICIAL_RESOURCE = ("https://www.uscis.gov/working-in-the-united-states/"
                     "students-and-exchange-visitors/students-and-employment")
_OFFICIAL_HOSTS = ("uscis.gov", "dhs.gov", "ice.gov", "state.gov")
_AUTHORIZATION_TERMS = re.compile(r"\b(CPT|OPT|H-1B|visa|sponsorship|work authorization)\b",
                                  re.IGNORECASE)
# Explicit presentation allowlist. A plugin cannot register scoring hooks.
_DRILL_TEXT = ("id", "scenario", "before_example", "after_example", "calibrated_template",
               "verification_reminder")

CORE = {
    "technical_interview": (
        "Defend a technical decision from the public case.",
        "Which assumption matters most? What observation would make you change your answer?"),
    "stakeholder": (
        "Give a non-technical stakeholder your recommendation in two sentences.",
        "Lead with the decision. Give one concrete observation, its impact, and a next step."),
    "workplace": (
        "Give a standup update, then respond to a teammate's proposed change in PR review.",
        "Name the completed work, blocker, and next owner. Ground your disagreement in a check."),
}


def _text(value) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _drill_notice(drill) -> str:
    """The drill's own notice, completed with the standard one if it drops a required part."""
    own = _text(drill.get("legal_notice"))
    if own is None:
        return AUTHORIZATION_NOTICE
    if "not legal" in own.lower() and "DSO" in own:
        return own
    return f"{own} {AUTHORIZATION_NOTICE}"


def _official_resource(drill) -> str:
    link = _text(drill.get("official_resource")) or ""
    parts = urlsplit(link)
    host = parts.hostname or ""
    if parts.scheme == "https" and any(host == h or host.endswith("." + h) for h in _OFFICIAL_HOSTS):
        return link
    return OFFICIAL_RESOURCE


def load_overlay(path: Path = DATA_ROOT / "community/overlays/intl_us_recruiting.json"):
    """Render the community file as written.

    The sentence a student rehearses comes from the file unchanged. Any drill that
    touches work authorization also carries a separate ``legal_notice``, which is
    never merged into that sentence.
    """
    raw = read_json(path)
    support = []
    for drill in raw["communication_drills"]:
        entry = {key: text for key in _DRILL_TEXT if (text := _text(drill.get(key)))}
        if _text(drill.get("legal_notice")) or _AUTHORIZATION_TERMS.search(" ".join(entry.values())):
            entry["legal_notice"] = _drill_notice(drill)
            entry["official_resource"] = _official_resource(drill)
        support.append(entry)
    return {"overlay_id": raw["overlay_id"], "calendar": raw["recruiting_calendar_radar"],
            "communication_drills": support,
            "legal_notice": raw["legal_disclaimer"] + " " + AUTHORIZATION_NOTICE}


def coach(template: str, *, directness="direct", formality="conversational",
          overlay_enabled=False):
    if template not in CORE or directness not in {"direct", "gentle"} or formality not in {
        "formal", "conversational"
    }:
        raise ValueError("Unknown template or communication preference")
    task, follow_up = CORE[template]
    openings = {
        "technical_interview": ("I chose this method because", "My reasoning starts with"),
        "stakeholder": ("I recommend", "My suggestion is"),
        "workplace": ("I would change this before merging because",
                      "Could we check this together before merging? I noticed"),
    }
    return {"language": "en-US", "task": task, "follow_up": follow_up,
            "opening": openings[template][directness == "gentle"],
            "closing": ("Would you like the supporting analysis?" if formality == "formal"
                        else "Want to walk through the check together?"),
            "directness": directness, "formality": formality,
            "overlay": load_overlay() if overlay_enabled else None}
