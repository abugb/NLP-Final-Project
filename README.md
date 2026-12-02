Currently Completed:
Base model with abstract only, evaluated against lora on abstract only, lora performed better
Lora model trained on abstract + keywords outperformed lora on abstract only

## Wikipedia fact retrieval (`wiki_retrieval.py`, `enrich_wiki.py`)

Adds short Wikipedia background on the people and places in each abstract, as a new
`wiki_context` column, e.g. `Background: Jafar Panahi: Jafar Panahi is an Iranian filmmaker and actor.`

**Setup** (needs internet): `pip install spacy && python -m spacy download en_core_web_sm`.
Set a User-Agent with contact info, or Wikipedia allows only ~10 requests/min (vs 200/min):
`WIKI_USER_AGENT="CS554-NYT-Headlines/0.1 (<repo URL or email>) python-requests"`.

**Run**: `python enrich_wiki.py` (validation, test, then train; or `--splits validation`).
Writes `data/processed/{split}_wiki.jsonl` (originals untouched) with `wiki_context` and
`wiki_entities`, plus `{split}_wiki_stats.json`, and prints coverage stats and 10 random
examples (`--stats-only` reprints them). It resumes if stopped; all lookups are cached in
`data/processed/wiki_cache.jsonl`, so later runs need no network. If the training machine has
no internet, run this elsewhere and copy the `*_wiki.jsonl` files over.

**Single abstract**: `from wiki_retrieval import get_context; get_context(abstract, keywords)`.
Keywords are optional but recommended: NYT keywords like `"Panahi, Jafar"` fix misspelled
or surname-only names in the abstract.

**How it works**: spaCy NER keeps PERSON, GPE, LOC, ORG and NORP, at most 3 per article, people first. Each
name is looked up on Wikipedia, 20 per request. Disambiguation pages, missing pages, unresolvable
surnames and person redirects to a different surname are skipped (precision over recall).
Each entity gets 1-2 sentences, at most ~28 words; the whole string stays under ~85 words (~110 tokens).

**Ablation switch**: an empty `wiki_context` means "no retrieval", so in a prompt builder:
`background = f"\n{article['wiki_context']}" if USE_WIKI and article.get("wiki_context") else ""`.

**Limitation**: Wikipedia reflects today, not the article's date (2008-2021). For example, a
2009 article about a sitting politician gets a summary that may describe later events
or a later office. Entity linking also depends on exact Wikipedia titles, so recall is limited.
