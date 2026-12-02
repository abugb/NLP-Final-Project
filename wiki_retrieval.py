"""Wikipedia fact retrieval: background on the people and places in an abstract.

    from wiki_retrieval import get_context
    get_context("The filmmaker, Jaffar Panahi, was released Tuesday ...", keywords=["Panahi, Jafar", "Iran"])
    -> "Background: Jafar Panahi: Jafar Panahi is an Iranian film director, ... | Iran: Iran, ..."

Steps: spaCy NER -> pick up to MAX_ENTITIES names (PERSON first) -> fix names with the
NYT keywords ("Panahi, Jafar" -> "Jafar Panahi") -> batched Wikipedia lookups, cached on
disk -> one short "Background: ..." string. Precision over recall: surnames we cannot
resolve, disambiguation pages, missing pages and redirects to an unrelated title are
skipped. Returns "" when nothing reliable is found.
"""

import json
import os
import re
import time
import unicodedata
from pathlib import Path

import requests

CACHE_PATH = Path(__file__).resolve().parent / "data" / "processed" / "wiki_cache.jsonl"
API_URL = "https://en.wikipedia.org/w/api.php"
# Wikimedia rate limits (2026): 10 requests/min without contact info in the User-Agent,
# 200/min with it. Set WIKI_USER_AGENT to something like
#   "CS554-NYT-Headlines/0.1 (https://github.com/<you>/<repo>; you@example.edu) python-requests"
USER_AGENT = os.getenv("WIKI_USER_AGENT", "CS554-NYT-Headline-Project/0.1 (student research bot) python-requests")
HAS_CONTACT = "@" in USER_AGENT or "http" in USER_AGENT
REQUESTS_PER_MINUTE = int(os.getenv("WIKI_REQUESTS_PER_MINUTE", 150 if HAS_CONTACT else 8))

LABEL_PRIORITY = {"PERSON": 0, "GPE": 1, "LOC": 2, "ORG": 3, "NORP": 4}
MAX_ENTITIES = 3
WORDS_PER_ENTITY = 28   # about 35-40 Qwen tokens
MAX_TOTAL_WORDS = 85    # about 110-120 tokens for the whole context string
BATCH_SIZE = 20         # the API returns at most 20 intro extracts per request

_nlp = None
_cache = None
_session = None
_last_request = 0.0


def _fold(text):
    """Lowercase and strip accents so 'Hernández' matches 'Hernandez'."""
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


def get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    return _nlp


# ---------------------------------------------------------------- entities

def keyword_people(keywords):
    """NYT person keywords look like 'Panahi, Jafar' or 'Putin, Vladimir V' -> {surname: 'Jafar Panahi'}."""
    people = {}
    for keyword in keywords or []:
        if keyword.count(",") != 1:
            continue
        last, first = (part.strip() for part in keyword.split(","))
        first = " ".join(word for word in first.split() if len(word.rstrip(".")) > 1)  # drop initials
        if first and last and len(last.split()) <= 3:
            people[_fold(last.split()[-1])] = f"{first} {last}"
    return people


def clean_mention(text):
    text = re.sub(r"^(the|The)\s+", "", text.strip())
    text = re.sub(r"(’s|'s)$", "", text)
    return text.strip(" .,;:\"“”")


def entities_from_doc(doc, keywords=None):
    """Return up to MAX_ENTITIES Wikipedia titles to look up, most useful first."""
    people = keyword_people(keywords)
    mentions = [(clean_mention(ent.text), ent.label_) for ent in doc.ents if ent.label_ in LABEL_PRIORITY]
    full_names = [text for text, label in mentions if label == "PERSON" and len(text.split()) > 1]
    picked, seen = [], set()
    for text, label in sorted(mentions, key=lambda m: LABEL_PRIORITY[m[1]]):
        if len(text) < 2 or not any(c.isupper() for c in text):
            continue
        if label == "PERSON":
            surname = _fold(text.split()[-1])
            if surname in people:                       # trust the NYT's own spelling
                text = people[surname]
            elif len(text.split()) == 1:                # "Obama": only keep if a full name is in the abstract
                longer = [name for name in full_names if _fold(name.split()[-1]) == surname]
                if not longer:
                    continue
                text = longer[0]
        key = _fold(text)
        if key not in seen:
            seen.add(key)
            picked.append((text, label))
        if len(picked) == MAX_ENTITIES:
            break
    return picked


# ---------------------------------------------------------------- Wikipedia + cache

def load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE_PATH.exists():
            with CACHE_PATH.open(encoding="utf-8") as source:
                for line in source:
                    entry = json.loads(line)
                    _cache[entry["query"]] = entry
    return _cache


def _request(params, retries=8):
    """One API call, paced to REQUESTS_PER_MINUTE, honoring Retry-After on 429/503."""
    global _session, _last_request
    if _session is None:
        _session = requests.Session()
        _session.headers["User-Agent"] = USER_AGENT
    for attempt in range(retries):
        time.sleep(max(0.0, _last_request + 60 / REQUESTS_PER_MINUTE - time.monotonic()))
        _last_request = time.monotonic()
        retry_after = None
        try:
            response = _session.get(API_URL, params=params, timeout=30)
            if response.status_code == 200 and "error" not in response.json():
                return response.json()
            message = f"HTTP {response.status_code}"
            retry_after = response.headers.get("Retry-After")
        except (requests.RequestException, ValueError) as error:
            message = str(error)
        wait = max(5, int(retry_after) if retry_after and retry_after.isdigit() else 0, 5 * 2 ** attempt)
        wait = min(wait, 300)
        print(f"Wikipedia request failed ({message}); retrying in {wait}s")
        time.sleep(wait)
    raise RuntimeError("Wikipedia API unreachable after retries; rerun to resume.")


def first_sentences(extract):
    """First 1-2 sentences, without parentheticals (pronunciations, dates), capped in words."""
    text = extract.split("\n")[0]
    for _ in range(3):
        text = re.sub(r"\s*\([^()]*\)", "", text)
    text = re.sub(r"\s+", " ", text).replace(" ,", ",").strip()
    sentences = re.split(r"(?<=[a-z0-9\]][.!?])\s+(?=[A-Z])", text)
    text = sentences[0]
    if len(sentences) > 1 and len((text + " " + sentences[1]).split()) <= WORDS_PER_ENTITY:
        text += " " + sentences[1]
    words = text.split()
    if len(words) > WORDS_PER_ENTITY:
        text = " ".join(words[:WORDS_PER_ENTITY]).rstrip(",;:") + "..."
    return text


def fetch_batch(queries):
    """Look up <= BATCH_SIZE titles in one API call. Returns {query: cache entry}."""
    data = _request({
        "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
        "prop": "extracts|pageprops", "exintro": 1, "explaintext": 1, "exsentences": 2,
        "exlimit": BATCH_SIZE, "ppprop": "disambiguation", "titles": "|".join(queries),
    })["query"]
    renames = {item["from"]: item["to"] for item in data.get("normalized", []) + data.get("redirects", [])}
    pages = {page["title"]: page for page in data.get("pages", [])}
    results = {}
    for query in queries:
        title = query
        for _ in range(3):  # normalized -> redirect chain
            title = renames.get(title, title)
        page = pages.get(title)
        if page is None or page.get("missing") or page.get("invalid"):
            entry = {"query": query, "status": "missing"}
        elif "disambiguation" in page.get("pageprops", {}):
            entry = {"query": query, "status": "disambiguation", "title": title}
        elif not page.get("extract", "").strip():
            entry = {"query": query, "status": "no_extract", "title": title}
        else:
            entry = {"query": query, "status": "ok", "title": title, "text": first_sentences(page["extract"])}
        results[query] = entry
    return results


def lookup(queries):
    """Cached lookup for many titles; only uncached ones hit the API."""
    cache = load_cache()
    todo = sorted({q for q in queries if q not in cache})
    if todo:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("a", encoding="utf-8") as out:
            for start in range(0, len(todo), BATCH_SIZE):
                for query, entry in fetch_batch(todo[start:start + BATCH_SIZE]).items():
                    cache[query] = entry
                    out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                out.flush()
    return {q: cache[q] for q in queries}


# ---------------------------------------------------------------- context string

def accept(entity, label, entry):
    """Reject results that are probably the wrong page."""
    if entry["status"] != "ok":
        return False
    if label == "PERSON":  # a redirect must still be about someone with that surname
        return _fold(entity.split()[-1]) in _fold(entry["title"])
    return True


def build_context(entities, entries):
    parts, words = [], 1
    for entity, label in entities:
        entry = entries[entity]
        if not accept(entity, label, entry):
            continue
        part = f"{entry['title']}: {entry['text']}"
        if words + len(part.split()) > MAX_TOTAL_WORDS:
            break
        parts.append(part)
        words += len(part.split())
    return "Background: " + " | ".join(parts) if parts else ""


def get_context(abstract, keywords=None, enabled=True):
    """Background string for one abstract, or "" (also "" when enabled=False, for the ablation)."""
    if not enabled:
        return ""
    entities = entities_from_doc(get_nlp()(abstract), keywords)
    entries = lookup([name for name, _ in entities])
    return build_context(entities, entries)


if __name__ == "__main__":
    example = ("The filmmaker, Jaffar Panahi, was released Tuesday on $200,000 bail, "
               "two weeks after beginning a hunger strike, the ISNA news agency reported.")
    keywords = ["Panahi, Jafar", "Cannes International Film Festival", "Prisons and Prisoners", "Iran"]
    print("Abstract only:  ", get_context(example))
    print("With keywords:  ", get_context(example, keywords))
