import re


UNKNOWN_CANDIDATE_NAME = "Unknown Candidate"

_INTRO_NAME_PATTERN = re.compile(
    r"^\s*Here(?:'s| is)\s+(?:a\s+)?(?:.*?)\bresume\s+for\s+(.+?)"
    r"(?=\s*(?:,|:|\n|\.|\s+applying\b|\s+tailored\b|"
    r"\s+a\s+(?:candidate|skilled)\b|$))",
    re.IGNORECASE | re.DOTALL,
)

_CANDIDATE_NAMED_PATTERN = re.compile(
    r"^(?:a\s+)?(?:[\w\s-]+\s+)?candidate\s+named\s+(.+)$",
    re.IGNORECASE,
)

_PROFILE_NAME_PATTERN = re.compile(
    r"^(?:confidential\s+)?candidate profile:\s+(.+?)(?:\s+-\s+.+)?$",
    re.IGNORECASE,
)

_DASH_PROFILE_NAME_PATTERN = re.compile(
    r"^(.+?)\s+-\s+.+candidate profile$",
    re.IGNORECASE,
)

_MEET_NAME_PATTERN = re.compile(
    r"^.*\bmeet\s+([A-Za-z][A-Za-z'-]+(?:\s+[A-Za-z][A-Za-z'-]+){1,4})(?:,|\b)",
    re.IGNORECASE,
)

_NARRATIVE_NAME_PATTERN = re.compile(
    r"^([A-Za-z][A-Za-z'-]+(?:\s+[A-Za-z][A-Za-z'-]+){1,4})\s+is\s+(?:an?|the)\b",
    re.IGNORECASE,
)

_SKIP_FALLBACK_PREFIXES = (
    "here's",
    "here is",
    "contact information",
    "email",
    "phone",
    "address",
    "linkedin",
    "summary",
)


def _normalize_name(text: str) -> str:
    name = " ".join(text.strip(" :.,-*#\t\r\n").split())
    if name and name == name.lower():
        return name.title()
    return name


def _looks_like_person_name(text: str) -> bool:
    name = _normalize_name(text)
    if not name:
        return False

    lower_name = name.lower()
    if re.search(r"\b(?:resume|position|role)\b", lower_name):
        return False
    if lower_name.startswith(("a ", "an ", "the ")):
        return False
    if "candidate" in lower_name and not _CANDIDATE_NAMED_PATTERN.match(name):
        return False

    parts = name.split()
    if not 1 <= len(parts) <= 5:
        return False

    return all(re.search(r"[A-Za-z]", part) for part in parts)


def _clean_intro_match(text: str) -> str | None:
    name = _normalize_name(text)
    named_match = _CANDIDATE_NAMED_PATTERN.match(name)
    if named_match:
        name = _normalize_name(named_match.group(1))

    if _looks_like_person_name(name):
        return name

    return None


def _extract_name_from_line(line: str) -> str | None:
    candidate = _normalize_name(line)
    if not candidate:
        return None

    for pattern in (
        _PROFILE_NAME_PATTERN,
        _DASH_PROFILE_NAME_PATTERN,
        _MEET_NAME_PATTERN,
        _NARRATIVE_NAME_PATTERN,
    ):
        match = pattern.match(candidate)
        if not match:
            continue

        name = _normalize_name(match.group(1))
        if _looks_like_person_name(name):
            return name

    if _looks_like_person_name(candidate):
        return candidate

    return None


def extract_candidate_name(resume_text: str) -> str:
    """
    Extract a display name from generated resume text.

    Preferred format:
    "Here's a professional resume for Jason Jones:"

    If the opening sentence describes a role instead of a person, this falls
    back to the first plausible resume heading line.
    """
    if not resume_text or not isinstance(resume_text, str):
        return UNKNOWN_CANDIDATE_NAME

    intro_match = _INTRO_NAME_PATTERN.search(resume_text[:800])
    if intro_match:
        intro_name = _clean_intro_match(intro_match.group(1))
        if intro_name:
            return intro_name

    for line in resume_text.splitlines():
        candidate = _normalize_name(line)
        if not candidate:
            continue
        if candidate.lower().startswith(_SKIP_FALLBACK_PREFIXES):
            continue
        line_name = _extract_name_from_line(candidate)
        if line_name:
            return line_name

    return UNKNOWN_CANDIDATE_NAME
