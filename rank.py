#!/usr/bin/env python3
"""CPU-only Redrob candidate ranker.

The implementation deliberately avoids network calls and heavyweight model
downloads. It reads the released schema to discover the candidate field layout,
then streams candidates and scores them with JD-specific structured features.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import heapq
import json
import math
import re
import sys
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parent
DEFAULT_REFERENCE_DATE = date(2026, 6, 8)


SERVICE_COMPANIES = {
    "accenture",
    "capgemini",
    "cognizant",
    "hcl",
    "infosys",
    "mindtree",
    "mphasis",
    "tcs",
    "tech mahindra",
    "wipro",
}

PRODUCT_COMPANIES = {
    "adobe",
    "aganitha",
    "amazon",
    "apple",
    "byju's",
    "cred",
    "dream11",
    "flipkart",
    "freshworks",
    "glance",
    "google",
    "haptik",
    "inmobi",
    "krutrim",
    "linkedin",
    "meesho",
    "meta",
    "microsoft",
    "netflix",
    "observe.ai",
    "ola",
    "paytm",
    "phonepe",
    "policybazaar",
    "razorpay",
    "rephrase.ai",
    "sarvam ai",
    "swiggy",
    "uber",
    "unacademy",
    "upgrad",
    "verloop.io",
    "yellow.ai",
    "zomato",
    "zoho",
}

PRODUCT_INDUSTRY_TERMS = {
    "ai",
    "ai/ml",
    "adtech",
    "conversational ai",
    "consumer electronics",
    "e-commerce",
    "edtech",
    "fintech",
    "food delivery",
    "gaming",
    "healthtech",
    "healthtech ai",
    "insurance tech",
    "internet",
    "media",
    "saas",
    "software",
    "transportation",
    "voice ai",
}

SERVICE_INDUSTRY_TERMS = {"it services", "consulting"}

PREFERRED_CITY_WEIGHTS = {
    "pune": 1.0,
    "noida": 1.0,
    "delhi": 0.95,
    "gurgaon": 0.95,
    "gurugram": 0.95,
    "ncr": 0.95,
    "hyderabad": 0.85,
    "mumbai": 0.85,
    "bangalore": 0.8,
    "bengaluru": 0.8,
}

RETRIEVAL_TERMS = [
    "embedding",
    "embeddings",
    "semantic search",
    "vector search",
    "dense retrieval",
    "hybrid retrieval",
    "retrieval",
    "faiss",
    "pinecone",
    "qdrant",
    "weaviate",
    "milvus",
    "pgvector",
    "opensearch",
    "elasticsearch",
    "bm25",
    "bge",
    "sentence-transformer",
    "sentence transformers",
    "index refresh",
]

RANKING_TERMS = [
    "ranking",
    "learning-to-rank",
    "learning to rank",
    "ltr",
    "recommendation",
    "recommendations",
    "recommender",
    "matching",
    "candidate-jd",
    "candidate jd",
    "feed",
    "search relevance",
    "re-ranking",
    "reranking",
]

EVALUATION_TERMS = [
    "ndcg",
    "mrr",
    "map",
    "recall@",
    "precision@",
    "a/b",
    "ab test",
    "online metric",
    "offline metric",
    "offline-online",
    "relevance label",
    "human judgment",
    "eval harness",
    "evaluation framework",
    "benchmark",
]

PRODUCTION_TERMS = [
    "production",
    "deployed",
    "deployment",
    "shipped",
    "serving",
    "latency",
    "p95",
    "scale",
    "users",
    "queries",
    "real users",
    "monitoring",
    "drift",
    "feature pipeline",
    "on-call",
    "kubernetes",
    "bentoml",
    "mlflow",
    "kubeflow",
    "live",
]

LLM_TERMS = [
    "llm",
    "llms",
    "rag",
    "fine-tuning",
    "fine tuning",
    "lora",
    "qlora",
    "peft",
    "transformer",
    "transformers",
    "hugging face",
    "mistral",
    "llama",
]

AI_SKILL_TERMS = set(RETRIEVAL_TERMS + RANKING_TERMS + LLM_TERMS + [
    "ai",
    "ml",
    "machine learning",
    "deep learning",
    "data science",
    "feature engineering",
    "nlp",
    "pytorch",
    "tensorflow",
    "scikit-learn",
    "statistical modeling",
])

AI_SKILL_NAME_TERMS = tuple(
    sorted(
        {
            term
            for term in AI_SKILL_TERMS
            if term not in {"ai", "ml", "ltr"} and len(term) >= 3
        },
        key=len,
        reverse=True,
    )
)

CV_SPEECH_TERMS = [
    "computer vision",
    "image classification",
    "object detection",
    "opencv",
    "yolo",
    "speech recognition",
    "tts",
    "asr",
    "robotics",
]

NON_TARGET_CURRENT_TITLES = {
    "accountant",
    "business analyst",
    "civil engineer",
    "content writer",
    "customer support",
    "graphic designer",
    "hr manager",
    "marketing manager",
    "mechanical engineer",
    "operations manager",
    "project manager",
    "sales executive",
}

TARGET_TITLE_TERMS = (
    "ai",
    "ml",
    "machine learning",
    "nlp",
    "search",
    "recommendation",
    "software",
    "backend",
    "data engineer",
    "data scientist",
    "analytics engineer",
    "cloud engineer",
    "devops engineer",
    "developer",
)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def saturating_count(count: int, target: int) -> float:
    if target <= 0:
        return 0.0
    return clamp(count / target)


def parse_date(value: Any) -> Optional[date]:
    if not value:
        return None
    if isinstance(value, date):
        return value
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def months_between(start: Optional[date], end: Optional[date], reference: date) -> Optional[int]:
    if not start:
        return None
    effective_end = end or reference
    if effective_end < start:
        return None
    return max(0, (effective_end.year - start.year) * 12 + effective_end.month - start.month)


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def term_in_text(text_lower: str, term: str) -> bool:
    needle = term.lower()
    if needle in {"ai", "ml"}:
        return re.search(rf"\b{re.escape(needle)}\b", text_lower) is not None
    return needle in text_lower


def is_ai_skill_name(name_lower: str) -> bool:
    if not name_lower:
        return False
    return any(term in name_lower for term in AI_SKILL_NAME_TERMS)


def count_unique_terms(text: str, terms: Sequence[str]) -> int:
    text_lower = text.lower()
    return sum(1 for term in terms if term_in_text(text_lower, term))


def matching_terms(text: str, terms: Sequence[str]) -> List[str]:
    text_lower = text.lower()
    return [term for term in terms if term_in_text(text_lower, term)]


def extract_year_mentions(text: str) -> List[float]:
    out: List[float] = []
    for match in re.finditer(r"\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years|yrs)\b", text.lower()):
        out.append(float(match.group(1)))
    return out


@dataclass(frozen=True)
class SchemaAdapter:
    candidate_id_key: str
    profile_key: str
    history_key: str
    education_key: str
    skills_key: str
    signals_key: str
    certifications_key: Optional[str]
    languages_key: Optional[str]

    @classmethod
    def from_schema(cls, schema: Mapping[str, Any]) -> "SchemaAdapter":
        props = schema.get("properties", {})
        if not isinstance(props, Mapping):
            raise ValueError("candidate_schema.json has no top-level properties object")

        candidate_id_key = cls._find_candidate_id_key(props)
        profile_key = cls._find_object_key(props, {"years_of_experience", "current_title", "summary"})
        history_key = cls._find_array_key(props, {"company", "title", "duration_months", "description"})
        education_key = cls._find_array_key(props, {"institution", "degree", "field_of_study"})
        skills_key = cls._find_array_key(props, {"name", "proficiency", "endorsements"})
        signals_key = cls._find_object_key(props, {"last_active_date", "recruiter_response_rate", "notice_period_days"})
        certifications_key = cls._find_optional_array_key(props, {"name", "issuer", "year"})
        languages_key = cls._find_optional_array_key(props, {"language", "proficiency"})

        return cls(
            candidate_id_key=candidate_id_key,
            profile_key=profile_key,
            history_key=history_key,
            education_key=education_key,
            skills_key=skills_key,
            signals_key=signals_key,
            certifications_key=certifications_key,
            languages_key=languages_key,
        )

    @staticmethod
    def _type_contains(spec: Mapping[str, Any], expected: str) -> bool:
        kind = spec.get("type")
        if isinstance(kind, str):
            return kind == expected
        if isinstance(kind, list):
            return expected in kind
        return False

    @classmethod
    def _find_candidate_id_key(cls, props: Mapping[str, Any]) -> str:
        for key, spec in props.items():
            if isinstance(spec, Mapping) and "CAND_" in str(spec.get("pattern", "")):
                return key
        for key in props:
            lower = key.lower()
            if "candidate" in lower and "id" in lower:
                return key
        raise ValueError("Unable to discover candidate id field from schema")

    @classmethod
    def _find_object_key(cls, props: Mapping[str, Any], required_child_keys: set[str]) -> str:
        for key, spec in props.items():
            if not isinstance(spec, Mapping) or not cls._type_contains(spec, "object"):
                continue
            child_props = spec.get("properties", {})
            if isinstance(child_props, Mapping) and required_child_keys.issubset(child_props.keys()):
                return key
        raise ValueError(f"Unable to discover object containing {sorted(required_child_keys)}")

    @classmethod
    def _find_array_key(cls, props: Mapping[str, Any], required_item_keys: set[str]) -> str:
        value = cls._find_optional_array_key(props, required_item_keys)
        if value is None:
            raise ValueError(f"Unable to discover array containing {sorted(required_item_keys)}")
        return value

    @classmethod
    def _find_optional_array_key(cls, props: Mapping[str, Any], required_item_keys: set[str]) -> Optional[str]:
        for key, spec in props.items():
            if not isinstance(spec, Mapping) or not cls._type_contains(spec, "array"):
                continue
            item_props = spec.get("items", {}).get("properties", {})
            if isinstance(item_props, Mapping) and required_item_keys.issubset(item_props.keys()):
                return key
        return None

    def candidate_id(self, candidate: Mapping[str, Any]) -> str:
        return clean_text(candidate.get(self.candidate_id_key))

    def profile(self, candidate: Mapping[str, Any]) -> Mapping[str, Any]:
        value = candidate.get(self.profile_key, {})
        return value if isinstance(value, Mapping) else {}

    def history(self, candidate: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        return self._list_of_dicts(candidate.get(self.history_key))

    def education(self, candidate: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        return self._list_of_dicts(candidate.get(self.education_key))

    def skills(self, candidate: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        return self._list_of_dicts(candidate.get(self.skills_key))

    def signals(self, candidate: Mapping[str, Any]) -> Mapping[str, Any]:
        value = candidate.get(self.signals_key, {})
        return value if isinstance(value, Mapping) else {}

    def certifications(self, candidate: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        if not self.certifications_key:
            return []
        return self._list_of_dicts(candidate.get(self.certifications_key))

    def languages(self, candidate: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        if not self.languages_key:
            return []
        return self._list_of_dicts(candidate.get(self.languages_key))

    @staticmethod
    def _list_of_dicts(value: Any) -> List[Mapping[str, Any]]:
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, Mapping)]


def read_text_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".docx":
        return read_docx(path)
    return path.read_text(encoding="utf-8", errors="replace")


def read_docx(path: Path) -> str:
    try:
        from docx import Document  # type: ignore

        document = Document(str(path))
        pieces: List[str] = []
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                pieces.append(paragraph.text.strip())
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    pieces.append(" | ".join(cells))
        return "\n".join(pieces)
    except Exception:
        return read_docx_with_stdlib(path)


def read_docx_with_stdlib(path: Path) -> str:
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    texts = [node.text or "" for node in root.iter(f"{namespace}t")]
    return re.sub(r"\s+", " ", " ".join(texts)).strip()


def load_schema(path: Path) -> Tuple[Mapping[str, Any], SchemaAdapter]:
    with path.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    return schema, SchemaAdapter.from_schema(schema)


def open_text_maybe_gzip(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def iter_candidates(path: Path) -> Iterator[Mapping[str, Any]]:
    suffixes = [s.lower() for s in path.suffixes]
    if suffixes[-2:] == [".jsonl", ".gz"] or path.suffix.lower() == ".jsonl":
        with open_text_maybe_gzip(path) as handle:
            for line_no, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
                if isinstance(value, Mapping):
                    yield value
        return

    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, Mapping):
                    yield item
        elif isinstance(value, Mapping):
            yield value
        return

    raise ValueError(f"Unsupported candidates file type: {path}")


def parse_job_description(path: Path) -> Dict[str, Any]:
    text = read_text_document(path)
    lower = text.lower()
    year_range_pattern = "\\b(\\d{1,2})\\s*(?:-|\\u2013)\\s*(\\d{1,2})\\s*years"
    year_matches = re.findall(year_range_pattern, lower)
    years = [int(x) for x in year_matches[0]] if year_matches else []
    min_years = min(years) if years else 5
    max_years = max(years) if years else 9

    return {
        "text": text,
        "min_years": min_years,
        "max_years": max_years,
        "strong_locations": [city for city in PREFERRED_CITY_WEIGHTS if city in lower],
        "requires_python": "python" in lower,
        "requires_retrieval": any(term in lower for term in ["retrieval", "embedding", "vector"]),
        "requires_evaluation": any(term in lower for term in ["ndcg", "mrr", "map", "evaluation"]),
        "service_company_warning": [name for name in SERVICE_COMPANIES if name in lower],
    }


def build_candidate_text(candidate: Mapping[str, Any], adapter: SchemaAdapter) -> Tuple[str, str]:
    profile = adapter.profile(candidate)
    history = adapter.history(candidate)
    skills = adapter.skills(candidate)
    education = adapter.education(candidate)
    certifications = adapter.certifications(candidate)

    profile_parts = [
        profile.get("headline"),
        profile.get("summary"),
        profile.get("current_title"),
        profile.get("current_company"),
        profile.get("current_industry"),
        profile.get("location"),
        profile.get("country"),
    ]

    history_parts: List[str] = []
    for item in history:
        history_parts.extend(
            [
                item.get("title"),
                item.get("company"),
                item.get("industry"),
                item.get("description"),
            ]
        )

    skill_parts = [skill.get("name") for skill in skills]
    education_parts = []
    for item in education:
        education_parts.extend([item.get("institution"), item.get("degree"), item.get("field_of_study"), item.get("tier")])
    certification_parts = []
    for item in certifications:
        certification_parts.extend([item.get("name"), item.get("issuer")])

    full = " ".join(clean_text(x) for x in profile_parts + history_parts + skill_parts + education_parts + certification_parts if clean_text(x))
    history_text = " ".join(clean_text(x) for x in history_parts if clean_text(x))
    return full, history_text


def skill_group_scores(skills: Sequence[Mapping[str, Any]], signals: Mapping[str, Any], full_text: str) -> Dict[str, float]:
    groups = {
        "python": ["python"],
        "retrieval": RETRIEVAL_TERMS,
        "ranking": RANKING_TERMS,
        "ml_core": ["machine learning", "deep learning", "pytorch", "tensorflow", "scikit-learn", "data science", "feature engineering"],
        "nlp_llm": ["nlp"] + LLM_TERMS,
        "mlops": ["mlflow", "kubeflow", "bentoml", "kubernetes", "mlops", "feature store", "model monitoring"],
    }
    scores = {name: 0.0 for name in groups}
    proficiency_weight = {"beginner": 0.25, "intermediate": 0.55, "advanced": 0.8, "expert": 1.0}

    for skill in skills:
        name = clean_text(skill.get("name"))
        if not name:
            continue
        name_lower = name.lower()
        duration = to_float(skill.get("duration_months"))
        endorsements = to_float(skill.get("endorsements"))
        strength = (
            0.52 * proficiency_weight.get(clean_text(skill.get("proficiency")).lower(), 0.35)
            + 0.30 * clamp(duration / 60.0)
            + 0.18 * clamp(endorsements / 45.0)
        )
        for group, terms in groups.items():
            if any(term_in_text(name_lower, term) for term in terms):
                scores[group] = max(scores[group], strength)

    assessments = signals.get("skill_assessment_scores", {})
    if isinstance(assessments, Mapping):
        for name, score in assessments.items():
            name_lower = clean_text(name).lower()
            strength = clamp(to_float(score) / 100.0)
            for group, terms in groups.items():
                if any(term_in_text(name_lower, term) for term in terms):
                    scores[group] = max(scores[group], strength)

    # If profile/career text shows Python or evaluation work but the skill list
    # omits it, give a partial evidence credit.
    if scores["python"] == 0.0 and term_in_text(full_text.lower(), "python"):
        scores["python"] = 0.55
    return scores


def title_score(profile: Mapping[str, Any], history: Sequence[Mapping[str, Any]], evidence_score: float) -> float:
    current = clean_text(profile.get("current_title")).lower()
    titles = [current] + [clean_text(item.get("title")).lower() for item in history]

    def score_one(title: str) -> float:
        if not title:
            return 0.0
        if "junior" in title:
            return 0.18
        if any(x in title for x in ["senior ai engineer", "lead ai engineer", "staff machine learning", "senior machine learning"]):
            return 1.0
        if any(x in title for x in ["senior applied scientist", "senior nlp engineer", "recommendation systems engineer", "search engineer"]):
            return 0.95
        if any(x in title for x in ["applied ml engineer", "machine learning engineer", "ai engineer", "nlp engineer"]):
            return 0.82
        if "senior software engineer (ml)" in title or "senior data scientist" in title:
            return 0.78
        if any(x in title for x in ["ml engineer", "data scientist"]):
            return 0.65
        if "ai research engineer" in title:
            return 0.55 if evidence_score >= 0.55 else 0.32
        if "computer vision engineer" in title:
            return 0.45 if evidence_score >= 0.55 else 0.24
        if any(x in title for x in ["software engineer", "backend engineer", "data engineer", "analytics engineer", "cloud engineer", "devops engineer"]):
            return 0.55 if evidence_score >= 0.65 else 0.35
        if "data analyst" in title:
            return 0.22
        return 0.03

    current_score = score_one(current)
    history_best = max((score_one(title) for title in titles[1:]), default=0.0)
    return clamp(max(current_score, history_best * 0.72))


def clearly_non_target_title(profile: Mapping[str, Any], history: Sequence[Mapping[str, Any]]) -> bool:
    current = clean_text(profile.get("current_title")).lower()
    if current not in NON_TARGET_CURRENT_TITLES:
        return False
    history_titles = " ".join(clean_text(item.get("title")).lower() for item in history)
    return not any(term in history_titles for term in TARGET_TITLE_TERMS)


def experience_score(years: float, min_years: float, max_years: float, mismatch_penalty: float) -> float:
    if min_years <= years <= max_years:
        base = 1.0
    elif min_years - 1 <= years < min_years:
        base = 0.74
    elif max_years < years <= max_years + 2:
        base = 0.78
    elif min_years - 2 <= years < min_years - 1:
        base = 0.45
    elif max_years + 2 < years <= 13:
        base = 0.55
    else:
        base = 0.25
    return clamp(base - mismatch_penalty * 0.65)


def career_consistency(
    profile: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    full_text: str,
    reference: date,
) -> Tuple[float, Dict[str, Any]]:
    profile_years = to_float(profile.get("years_of_experience"))
    history_months = sum(max(0, to_int(item.get("duration_months"))) for item in history)
    history_years = history_months / 12.0 if history_months else 0.0
    mismatch = abs(profile_years - history_years) if history_years else 0.0

    penalty = 0.0
    notes: Dict[str, Any] = {
        "history_years": history_years,
        "experience_mismatch_years": mismatch,
        "duration_date_mismatch_count": 0,
        "summary_year_mismatch": False,
    }

    if history_years and mismatch > 4.0:
        penalty += 0.22
    elif history_years and mismatch > 2.0:
        penalty += 0.10

    mentions = extract_year_mentions(full_text[:1800])
    if mentions:
        closest = min(abs(profile_years - value) for value in mentions)
        if closest > 2.0:
            notes["summary_year_mismatch"] = True
            penalty += 0.12

    for item in history:
        start = parse_date(item.get("start_date"))
        end = parse_date(item.get("end_date"))
        computed = months_between(start, end, reference)
        stated = to_int(item.get("duration_months"), -1)
        if computed is not None and stated >= 0 and abs(computed - stated) > 5:
            notes["duration_date_mismatch_count"] += 1
    if notes["duration_date_mismatch_count"]:
        penalty += min(0.16, 0.04 * notes["duration_date_mismatch_count"])

    return clamp(penalty, 0.0, 0.35), notes


def evidence_scores(full_text: str, history_text: str) -> Dict[str, float]:
    combined_for_evidence = history_text + " " + full_text[:2500]
    retrieval = saturating_count(count_unique_terms(combined_for_evidence, RETRIEVAL_TERMS), 9)
    ranking = saturating_count(count_unique_terms(combined_for_evidence, RANKING_TERMS), 7)
    evaluation = saturating_count(count_unique_terms(combined_for_evidence, EVALUATION_TERMS), 5)
    production = saturating_count(count_unique_terms(combined_for_evidence, PRODUCTION_TERMS), 8)
    llm = saturating_count(count_unique_terms(combined_for_evidence, LLM_TERMS), 5)
    candidate_matching = saturating_count(
        count_unique_terms(combined_for_evidence, ["candidate-jd", "candidate jd", "recruiter", "talent", "matching"]),
        3,
    )

    total = (
        0.30 * retrieval
        + 0.22 * ranking
        + 0.20 * evaluation
        + 0.20 * production
        + 0.05 * llm
        + 0.03 * candidate_matching
    )
    return {
        "retrieval": retrieval,
        "ranking": ranking,
        "evaluation": evaluation,
        "production": production,
        "llm": llm,
        "candidate_matching": candidate_matching,
        "total": clamp(total),
    }


def product_company_score(profile: Mapping[str, Any], history: Sequence[Mapping[str, Any]], evidence: float) -> Tuple[float, bool]:
    companies = [clean_text(profile.get("current_company")).lower()] + [clean_text(item.get("company")).lower() for item in history]
    industries = [clean_text(profile.get("current_industry")).lower()] + [clean_text(item.get("industry")).lower() for item in history]
    product_hits = sum(1 for company in companies if company in PRODUCT_COMPANIES)
    service_hits = sum(1 for company in companies if company in SERVICE_COMPANIES)
    product_industry_hits = sum(1 for industry in industries if industry in PRODUCT_INDUSTRY_TERMS)
    service_industry_hits = sum(1 for industry in industries if industry in SERVICE_INDUSTRY_TERMS)

    total_positions = max(1, len(history) + 1)
    product_ratio = clamp((product_hits + 0.55 * product_industry_hits) / total_positions)
    service_ratio = clamp((service_hits + 0.6 * service_industry_hits) / total_positions)
    service_only = service_ratio >= 0.85 and product_ratio < 0.25
    score = clamp(0.20 + 0.70 * product_ratio + 0.25 * evidence - 0.38 * service_ratio)
    return score, service_only


def location_score(profile: Mapping[str, Any], signals: Mapping[str, Any]) -> float:
    country = clean_text(profile.get("country")).lower()
    location = clean_text(profile.get("location")).lower()
    relocate = bool(signals.get("willing_to_relocate"))
    mode = clean_text(signals.get("preferred_work_mode")).lower()

    if country == "india":
        city_bonus = max((weight for city, weight in PREFERRED_CITY_WEIGHTS.items() if city in location), default=0.45)
        score = 0.42 + 0.38 * city_bonus
    else:
        score = 0.18

    if relocate:
        score += 0.18
    if mode in {"hybrid", "flexible", "onsite"}:
        score += 0.08
    elif mode == "remote" and not relocate:
        score -= 0.08
    return clamp(score)


def behavior_score(signals: Mapping[str, Any], reference: date) -> Dict[str, float]:
    last_active = parse_date(signals.get("last_active_date"))
    if last_active:
        days = max(0, (reference - last_active).days)
        recency = clamp(1.0 - days / 240.0)
    else:
        recency = 0.0

    response = clamp(to_float(signals.get("recruiter_response_rate")))
    response_time = to_float(signals.get("avg_response_time_hours"), 240.0)
    response_time_score = clamp(1.0 - response_time / 240.0)
    notice = to_int(signals.get("notice_period_days"), 180)
    notice_score = clamp(1.0 - notice / 150.0)
    github = to_float(signals.get("github_activity_score"), -1.0)
    github_score = 0.0 if github < 0 else clamp(github / 80.0)
    saved = clamp(to_float(signals.get("saved_by_recruiters_30d")) / 60.0)
    search = clamp(to_float(signals.get("search_appearance_30d")) / 450.0)
    views = clamp(to_float(signals.get("profile_views_received_30d")) / 120.0)
    interview = clamp(to_float(signals.get("interview_completion_rate")))
    offer = to_float(signals.get("offer_acceptance_rate"), -1.0)
    offer_score = 0.45 if offer < 0 else clamp(offer)
    profile_complete = clamp(to_float(signals.get("profile_completeness_score")) / 100.0)
    verified = (
        (1.0 if signals.get("verified_email") else 0.0)
        + (1.0 if signals.get("verified_phone") else 0.0)
        + (1.0 if signals.get("linkedin_connected") else 0.0)
    ) / 3.0
    open_to_work = 1.0 if signals.get("open_to_work_flag") else 0.28

    total = (
        0.18 * recency
        + 0.16 * response
        + 0.08 * response_time_score
        + 0.11 * notice_score
        + 0.11 * github_score
        + 0.11 * open_to_work
        + 0.06 * saved
        + 0.04 * search
        + 0.04 * views
        + 0.05 * interview
        + 0.03 * offer_score
        + 0.02 * verified
        + 0.01 * profile_complete
    )
    return {
        "total": clamp(total),
        "recency": recency,
        "response": response,
        "notice": notice_score,
        "github": github_score,
        "open_to_work": open_to_work,
        "saved": saved,
        "interview": interview,
        "verified": verified,
    }


def education_score(education: Sequence[Mapping[str, Any]]) -> float:
    tier_weight = {"tier_1": 1.0, "tier_2": 0.72, "tier_3": 0.42, "tier_4": 0.2, "unknown": 0.28}
    if not education:
        return 0.25
    best_tier = max((tier_weight.get(clean_text(item.get("tier")).lower(), 0.3) for item in education), default=0.3)
    cs_bonus = 0.12 if any(
        any(term in clean_text(item.get("field_of_study")).lower() for term in ["computer", "machine learning", "data science", "ai"])
        for item in education
    ) else 0.0
    return clamp(best_tier + cs_bonus)


def trap_penalty(
    profile: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    skills: Sequence[Mapping[str, Any]],
    signals: Mapping[str, Any],
    full_text: str,
    history_text: str,
    evidence: Mapping[str, float],
    consistency_penalty: float,
    service_only: bool,
    behavior: Mapping[str, float],
) -> Tuple[float, List[str]]:
    penalty = 0.0
    reasons: List[str] = []
    title = clean_text(profile.get("current_title")).lower()
    history_lower = history_text.lower()
    ai_title = any(
        term in title
        for term in ["ai", "ml", "machine learning", "data scientist", "nlp", "search", "recommendation", "software", "data engineer"]
    )

    ai_skill_names = [clean_text(skill.get("name")) for skill in skills if is_ai_skill_name(clean_text(skill.get("name")).lower())]
    if len(ai_skill_names) >= 6 and not ai_title and evidence["total"] < 0.45:
        penalty += 0.26
        reasons.append("AI keyword-heavy skills without matching AI/ML role evidence")

    if len(ai_skill_names) >= 10 and evidence["production"] < 0.35:
        penalty += 0.10
        reasons.append("many AI skills but weak production evidence")

    expert_zero = sum(
        1
        for skill in skills
        if clean_text(skill.get("proficiency")).lower() == "expert" and to_int(skill.get("duration_months"), 0) <= 1
    )
    if expert_zero:
        penalty += min(0.16, 0.045 * expert_zero)
        reasons.append("expert skills with no duration")

    if consistency_penalty > 0:
        penalty += consistency_penalty
        reasons.append("experience or duration inconsistency")

    durations = [to_int(item.get("duration_months")) for item in history if to_int(item.get("duration_months")) > 0]
    short_tenures = sum(1 for months in durations if months <= 18)
    senior_title = any(term in title for term in ["senior", "lead", "staff", "principal"])
    if senior_title and len(durations) >= 4 and short_tenures / len(durations) >= 0.55:
        penalty += 0.10
        reasons.append("senior title with repeated short tenures")

    if service_only and evidence["total"] < 0.65:
        penalty += 0.15
        reasons.append("mostly services/consulting background")

    if "research" in title and evidence["production"] < 0.50:
        penalty += 0.12
        reasons.append("research-leaning profile without enough production proof")

    cv_speech_count = count_unique_terms(full_text, CV_SPEECH_TERMS)
    if cv_speech_count >= 4 and evidence["retrieval"] < 0.35 and evidence["ranking"] < 0.35:
        penalty += 0.12
        reasons.append("CV/speech-heavy AI profile with little IR/retrieval evidence")

    if behavior["recency"] < 0.15 and behavior["response"] < 0.2:
        penalty += 0.10
        reasons.append("low recent engagement and response rate")

    # Profiles that mention only demos/frameworks should lose to people who
    # shipped ranking systems before the recent LLM wave.
    langchain_only = "langchain" in full_text.lower() and evidence["retrieval"] < 0.45 and evidence["production"] < 0.45
    if langchain_only:
        penalty += 0.12
        reasons.append("framework-heavy LLM evidence without production retrieval depth")

    return clamp(penalty, 0.0, 0.48), reasons


def fast_non_target_score(
    candidate: Mapping[str, Any],
    adapter: SchemaAdapter,
    jd: Mapping[str, Any],
    reference: date,
) -> Tuple[float, Dict[str, Any]]:
    profile = adapter.profile(candidate)
    skills = adapter.skills(candidate)
    signals = adapter.signals(candidate)
    education = adapter.education(candidate)
    years = to_float(profile.get("years_of_experience"))
    ai_skill_count = sum(1 for skill in skills if is_ai_skill_name(clean_text(skill.get("name")).lower()))
    ai_skill_signal = clamp(ai_skill_count / 10.0)
    behavior = behavior_score(signals, reference)
    exp = experience_score(years, to_float(jd.get("min_years"), 5.0), to_float(jd.get("max_years"), 9.0), 0.0)
    loc = location_score(profile, signals)
    edu = education_score(education)

    penalty = 0.18 if ai_skill_count >= 6 else 0.06
    if behavior["recency"] < 0.15 and behavior["response"] < 0.2:
        penalty += 0.08

    score = clamp(0.035 + 0.07 * ai_skill_signal + 0.055 * behavior["total"] + 0.025 * exp + 0.015 * loc + 0.01 * edu - penalty)
    features = {
        "candidate_id": adapter.candidate_id(candidate),
        "title_score": 0.0,
        "evidence": {"retrieval": 0.0, "ranking": 0.0, "evaluation": 0.0, "production": 0.0, "llm": 0.0, "candidate_matching": 0.0, "total": 0.0},
        "skill_score": ai_skill_signal,
        "skill_groups": {},
        "experience_score": exp,
        "product_score": 0.0,
        "behavior": behavior,
        "location_score": loc,
        "education_score": edu,
        "trap_penalty": penalty,
        "trap_reasons": ["non-target current role for this JD"],
        "consistency": {},
        "score": score,
        "full_text": "",
        "history_text": "",
    }
    return score, features


def rank_candidate(
    candidate: Mapping[str, Any],
    adapter: SchemaAdapter,
    jd: Mapping[str, Any],
    reference: date,
) -> Tuple[float, Dict[str, Any]]:
    profile = adapter.profile(candidate)
    history = adapter.history(candidate)
    education = adapter.education(candidate)
    skills = adapter.skills(candidate)
    signals = adapter.signals(candidate)

    if clearly_non_target_title(profile, history):
        return fast_non_target_score(candidate, adapter, jd, reference)

    full_text, history_text = build_candidate_text(candidate, adapter)

    evidence = evidence_scores(full_text, history_text)
    title = title_score(profile, history, evidence["total"])
    consistency_penalty, consistency_notes = career_consistency(profile, history, full_text, reference)
    years = to_float(profile.get("years_of_experience"))
    exp = experience_score(years, to_float(jd.get("min_years"), 5.0), to_float(jd.get("max_years"), 9.0), consistency_penalty)
    skills_by_group = skill_group_scores(skills, signals, full_text)
    skill_total = clamp(
        0.17 * skills_by_group["python"]
        + 0.27 * skills_by_group["retrieval"]
        + 0.18 * skills_by_group["ranking"]
        + 0.14 * skills_by_group["ml_core"]
        + 0.10 * skills_by_group["nlp_llm"]
        + 0.08 * skills_by_group["mlops"]
        + 0.06 * evidence["evaluation"]
    )
    product, service_only = product_company_score(profile, history, evidence["total"])
    loc = location_score(profile, signals)
    behavior = behavior_score(signals, reference)
    edu = education_score(education)
    penalty, trap_reasons = trap_penalty(
        profile=profile,
        history=history,
        skills=skills,
        signals=signals,
        full_text=full_text,
        history_text=history_text,
        evidence=evidence,
        consistency_penalty=consistency_penalty,
        service_only=service_only,
        behavior=behavior,
    )

    raw = (
        0.18 * title
        + 0.27 * evidence["total"]
        + 0.18 * skill_total
        + 0.10 * exp
        + 0.08 * product
        + 0.09 * behavior["total"]
        + 0.05 * loc
        + 0.02 * edu
        + 0.03 * min(evidence["candidate_matching"], evidence["production"])
        - penalty
    )
    score = clamp(raw)

    features = {
        "candidate_id": adapter.candidate_id(candidate),
        "title_score": title,
        "evidence": evidence,
        "skill_score": skill_total,
        "skill_groups": skills_by_group,
        "experience_score": exp,
        "product_score": product,
        "behavior": behavior,
        "location_score": loc,
        "education_score": edu,
        "trap_penalty": penalty,
        "trap_reasons": trap_reasons,
        "consistency": consistency_notes,
        "score": score,
        "full_text": full_text,
        "history_text": history_text,
    }
    return score, features


def top_skill_names(skills: Sequence[Mapping[str, Any]], limit: int = 5) -> List[str]:
    scored: List[Tuple[float, str]] = []
    for skill in skills:
        name = clean_text(skill.get("name"))
        if not name:
            continue
        lower = name.lower()
        if not any(term_in_text(lower, term) for term in AI_SKILL_TERMS):
            continue
        duration = to_float(skill.get("duration_months"))
        endorsements = to_float(skill.get("endorsements"))
        prof = {"beginner": 0.2, "intermediate": 0.45, "advanced": 0.75, "expert": 1.0}.get(
            clean_text(skill.get("proficiency")).lower(),
            0.35,
        )
        scored.append((prof + clamp(duration / 72.0) + clamp(endorsements / 60.0), name))
    scored.sort(key=lambda item: (-item[0], item[1].lower()))
    return [name for _, name in scored[:limit]]


def evidence_phrases(full_text: str, history_text: str) -> List[str]:
    text = history_text + " " + full_text[:2500]
    phrases: List[str] = []
    if matching_terms(text, ["hybrid retrieval", "semantic search", "vector search", "faiss", "pinecone", "qdrant", "opensearch", "elasticsearch"]):
        phrases.append("production retrieval/vector search")
    if matching_terms(text, ["ranking", "learning-to-rank", "recommendation", "recommender"]):
        phrases.append("ranking or recommendation systems")
    if matching_terms(text, ["ndcg", "mrr", "a/b", "offline-online", "evaluation framework", "eval harness"]):
        phrases.append("ranking evaluation")
    if matching_terms(text, ["candidate-jd", "candidate jd", "recruiter"]):
        phrases.append("candidate/recruiter matching")
    if matching_terms(text, ["deployed", "shipped", "production", "latency", "serving"]):
        phrases.append("shipping production ML")
    return phrases[:3]


def generate_reason(candidate: Mapping[str, Any], adapter: SchemaAdapter, features: Mapping[str, Any]) -> str:
    profile = adapter.profile(candidate)
    skills = adapter.skills(candidate)
    signals = adapter.signals(candidate)
    title = clean_text(profile.get("current_title")) or "Candidate"
    years = to_float(profile.get("years_of_experience"))
    phrases = evidence_phrases(features.get("full_text", ""), features.get("history_text", ""))
    skill_names = top_skill_names(skills, limit=4)

    first_parts = [f"{title} with {years:.1f} years"]
    if phrases:
        first_parts.append("career evidence in " + ", ".join(phrases))
    elif skill_names:
        first_parts.append("relevant AI/ML skills including " + ", ".join(skill_names[:3]))
    first = "; ".join(first_parts) + "."

    behavior_bits = []
    last_active = clean_text(signals.get("last_active_date"))
    if last_active:
        behavior_bits.append(f"last active {last_active}")
    behavior_bits.append(f"response rate {to_float(signals.get('recruiter_response_rate')):.2f}")
    behavior_bits.append(f"notice {to_int(signals.get('notice_period_days'))} days")
    if signals.get("willing_to_relocate"):
        behavior_bits.append("willing to relocate")
    if features.get("trap_penalty", 0.0) >= 0.10:
        concern = "; concern: " + ", ".join(features.get("trap_reasons", [])[:2])
    elif not signals.get("open_to_work_flag"):
        concern = "; not marked open to work"
    else:
        concern = ""
    second = "Signals: " + ", ".join(behavior_bits) + concern + "."
    return (first + " " + second)[:900]


def candidate_id_num(candidate_id: str) -> int:
    match = re.search(r"(\d+)$", candidate_id)
    return int(match.group(1)) if match else 10**12


def find_bundle_file(filename: str) -> Optional[Path]:
    search_roots = [ROOT / "data", ROOT, ROOT / "challenge_raw"]
    for root in search_roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.exists():
            return direct
        matches = list(root.rglob(filename))
        if matches:
            usable = [path for path in matches if "__MACOSX" not in str(path)]
            return sorted(usable or matches, key=lambda p: len(str(p)))[0]
    return None


def resolve_input(explicit: Optional[str], filename: str) -> Path:
    if explicit:
        path = Path(explicit)
        if path.exists():
            return path
        raise FileNotFoundError(path)
    found = find_bundle_file(filename)
    if not found:
        raise FileNotFoundError(f"Could not find {filename}; pass it explicitly")
    return found


def rank_file(
    candidates_path: Path,
    schema_path: Path,
    job_desc_path: Path,
    output_path: Path,
    top_n: int,
    reference: date,
    progress_every: int = 10000,
) -> int:
    _, adapter = load_schema(schema_path)
    jd = parse_job_description(job_desc_path)

    heap: List[Tuple[Tuple[float, int], Mapping[str, Any], Dict[str, Any]]] = []
    count = 0
    for candidate in iter_candidates(candidates_path):
        count += 1
        cid = adapter.candidate_id(candidate)
        if not cid:
            continue
        score, features = rank_candidate(candidate, adapter, jd, reference)
        key = (score, -candidate_id_num(cid))
        if len(heap) < top_n:
            heapq.heappush(heap, (key, candidate, features))
        elif key > heap[0][0]:
            heapq.heapreplace(heap, (key, candidate, features))
        if progress_every and count % progress_every == 0:
            print(f"ranked {count} candidates", file=sys.stderr)

    ranked = sorted(heap, key=lambda item: (-item[0][0], adapter.candidate_id(item[1])))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (_, candidate, features) in enumerate(ranked, 1):
            writer.writerow(
                [
                    adapter.candidate_id(candidate),
                    rank,
                    f"{features['score']:.6f}",
                    generate_reason(candidate, adapter, features),
                ]
            )
    return count


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank Redrob candidates for the released Senior AI Engineer JD.")
    parser.add_argument("--candidates", help="Path to candidates.jsonl, candidates.jsonl.gz, or sample_candidates.json")
    parser.add_argument("--schema", help="Path to candidate_schema.json")
    parser.add_argument("--job-desc", help="Path to job_description.docx/.md/.txt")
    parser.add_argument("--out", default=str(ROOT / "outputs" / "ranked_candidates.csv"), help="Output CSV path")
    parser.add_argument("--top-n", type=int, default=100, help="Number of ranked rows to write")
    parser.add_argument("--reference-date", default=DEFAULT_REFERENCE_DATE.isoformat(), help="Date for recency scoring, YYYY-MM-DD")
    parser.add_argument("--quiet", action="store_true", help="Disable progress messages")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    candidates_path = resolve_input(args.candidates, "candidates.jsonl")
    schema_path = resolve_input(args.schema, "candidate_schema.json")
    job_desc_path = resolve_input(args.job_desc, "job_description.docx")
    output_path = Path(args.out)
    reference = datetime.strptime(args.reference_date, "%Y-%m-%d").date()

    count = rank_file(
        candidates_path=candidates_path,
        schema_path=schema_path,
        job_desc_path=job_desc_path,
        output_path=output_path,
        top_n=args.top_n,
        reference=reference,
        progress_every=0 if args.quiet else 10000,
    )
    print(f"Wrote top {args.top_n} of {count} candidates to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
