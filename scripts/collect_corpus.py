#!/usr/bin/env python
"""Collect the search engine's corpus from the Stack Exchange API.

Source: https://api.stackexchange.com/2.3 (public, documented, no auth required).
Site: cs.stackexchange.com (Computer Science Q&A) -- chosen because its content
is topically coherent for CS/IR-style demo queries ("machine learning", "graph
algorithms", "sorting", "distributed systems", ...), which makes writing honest
relevance judgments for the evaluation step realistic.

Document definition (applied uniformly to every document):
    text = title + "\n\n" + question body
           + ("\n\n" + answer body) if an answer is included
    The included answer is the ACCEPTED answer when the question has one,
    otherwise the HIGHEST-SCORED answer, otherwise no answer text is appended.
    All HTML is stripped and whitespace is normalized.

API etiquette (per Stack Exchange API terms):
    - Requests are batched (up to 100 ids per call via ';'-separated ids)
      instead of one request per item.
    - `backoff` in any response is honored (sleep that many seconds before
      the next request).
    - Paging stops as soon as `has_more` is false.
    - Collection stops early -- keeping whatever was already gathered -- if
      `quota_remaining` drops below a safety margin, instead of burning the
      full daily quota.

Output:
    data/raw/questions_raw.jsonl    -- untouched API question objects
    data/processed/corpus.jsonl     -- cleaned {id, title, text, url} records
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests
from bs4 import BeautifulSoup

API_ROOT = "https://api.stackexchange.com/2.3"
DEFAULT_SITE = "cs.stackexchange"
DEFAULT_TARGET = 2000
PAGE_SIZE = 100
BATCH_SIZE = 100
QUOTA_SAFETY_MARGIN = 10
REQUEST_DELAY_SECONDS = 0.2

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = REPO_ROOT / "data" / "raw" / "questions_raw.jsonl"
PROCESSED_PATH = REPO_ROOT / "data" / "processed" / "corpus.jsonl"


class QuotaExhausted(RuntimeError):
    """Raised internally to unwind pagination loops once quota is low."""


def _get(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """GET one Stack Exchange API endpoint, honoring backoff/quota etiquette."""
    resp = requests.get(f"{API_ROOT}{path}", params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    if "error_id" in payload:
        raise RuntimeError(
            f"Stack Exchange API error {payload.get('error_id')}: "
            f"{payload.get('error_message')}"
        )

    quota_remaining = payload.get("quota_remaining")
    if quota_remaining is not None and quota_remaining < QUOTA_SAFETY_MARGIN:
        print(
            f"  [quota] quota_remaining={quota_remaining} below safety margin "
            f"({QUOTA_SAFETY_MARGIN}); stopping further requests.",
            file=sys.stderr,
        )
        raise QuotaExhausted(payload)

    backoff = payload.get("backoff")
    if backoff:
        print(f"  [backoff] API requested a {backoff}s pause; sleeping.", file=sys.stderr)
        time.sleep(float(backoff))
    else:
        time.sleep(REQUEST_DELAY_SECONDS)

    return payload


def fetch_questions(site: str, target: int) -> List[Dict[str, Any]]:
    """Page through top-voted questions until `target` is reached, the API
    runs out of pages (has_more=false), or quota gets low."""
    questions: List[Dict[str, Any]] = []
    page = 1
    while len(questions) < target:
        try:
            payload = _get(
                "/questions",
                {
                    "site": site,
                    "order": "desc",
                    "sort": "votes",
                    "pagesize": PAGE_SIZE,
                    "page": page,
                    "filter": "withbody",
                },
            )
        except QuotaExhausted:
            break

        items = payload.get("items", [])
        questions.extend(items)
        print(f"  fetched page {page} ({len(items)} questions, total={len(questions)})")

        if not payload.get("has_more") or not items:
            break
        page += 1

    return questions[:target]


def _batched(seq: List[Any], size: int) -> Iterable[List[Any]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def fetch_accepted_answer_bodies(site: str, answer_ids: List[int]) -> Dict[int, str]:
    """Batch-fetch answer bodies for known accepted-answer ids."""
    bodies: Dict[int, str] = {}
    for batch in _batched(answer_ids, BATCH_SIZE):
        ids = ";".join(str(i) for i in batch)
        try:
            payload = _get(f"/answers/{ids}", {"site": site, "filter": "withbody"})
        except QuotaExhausted:
            break
        for item in payload.get("items", []):
            bodies[item["answer_id"]] = item.get("body", "")
    return bodies


def fetch_top_answer_bodies(site: str, question_ids: List[int]) -> Dict[int, str]:
    """For questions with no accepted answer, batch-fetch each question's
    highest-scored answer body (sort=votes,order=desc -> first item wins)."""
    bodies: Dict[int, str] = {}
    for batch in _batched(question_ids, BATCH_SIZE):
        ids = ";".join(str(i) for i in batch)
        try:
            payload = _get(
                f"/questions/{ids}/answers",
                {
                    "site": site,
                    "order": "desc",
                    "sort": "votes",
                    "pagesize": PAGE_SIZE,
                    "filter": "withbody",
                },
            )
        except QuotaExhausted:
            break
        for item in payload.get("items", []):
            qid = item["question_id"]
            if qid not in bodies:  # first seen per question = highest score
                bodies[qid] = item.get("body", "")
    return bodies


_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_html(raw_html: Optional[str]) -> str:
    """Strip HTML, drop control characters, and normalize whitespace."""
    if not raw_html:
        return ""
    text = BeautifulSoup(raw_html, "html.parser").get_text(separator=" ")
    text = _CTRL_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def build_documents(
    questions: List[Dict[str, Any]],
    accepted_bodies: Dict[int, str],
    top_answer_bodies: Dict[int, str],
) -> List[Dict[str, str]]:
    docs: List[Dict[str, str]] = []
    seen_ids = set()
    seen_text_hashes = set()

    for q in questions:
        qid = q.get("question_id")
        title = clean_html(q.get("title"))
        body = clean_html(q.get("body"))
        link = q.get("link")

        if qid is None or not title or not body or not link:
            continue  # malformed/missing required fields
        if qid in seen_ids:
            continue  # duplicate id

        answer_id = q.get("accepted_answer_id")
        if answer_id is not None and answer_id in accepted_bodies:
            answer_text = clean_html(accepted_bodies[answer_id])
        else:
            answer_text = clean_html(top_answer_bodies.get(qid, ""))

        parts = [title, body]
        if answer_text:
            parts.append(answer_text)
        text = "\n\n".join(parts)

        text_hash = hash(text)
        if text_hash in seen_text_hashes:
            continue  # duplicate content under a different id
        seen_text_hashes.add(text_hash)
        seen_ids.add(qid)

        docs.append({"id": str(qid), "title": title, "text": text, "url": link})

    return docs


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", default=DEFAULT_SITE, help="Stack Exchange site")
    parser.add_argument(
        "--target", type=int, default=DEFAULT_TARGET, help="target document count"
    )
    args = parser.parse_args()

    print(f"Fetching top-voted questions from {args.site} (target={args.target})...")
    questions = fetch_questions(args.site, args.target)
    print(f"Fetched {len(questions)} raw question records.")

    raw_count = write_jsonl(RAW_PATH, questions)
    print(f"Wrote {raw_count} raw records to {RAW_PATH.relative_to(REPO_ROOT)}")

    accepted_ids = [
        q["accepted_answer_id"] for q in questions if q.get("accepted_answer_id")
    ]
    no_accepted_ids = [
        q["question_id"]
        for q in questions
        if not q.get("accepted_answer_id") and q.get("answer_count", 0) > 0
    ]

    print(f"Fetching {len(accepted_ids)} accepted answer bodies...")
    accepted_bodies = fetch_accepted_answer_bodies(args.site, accepted_ids)

    print(f"Fetching top answers for {len(no_accepted_ids)} unaccepted questions...")
    top_answer_bodies = fetch_top_answer_bodies(args.site, no_accepted_ids)

    docs = build_documents(questions, accepted_bodies, top_answer_bodies)
    print(f"Built {len(docs)} cleaned documents (after dedup/malformed filtering).")

    processed_count = write_jsonl(PROCESSED_PATH, docs)
    print(f"Wrote {processed_count} documents to {PROCESSED_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
