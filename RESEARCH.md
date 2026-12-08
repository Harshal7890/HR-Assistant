# Research note (one page)

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading (`### X.Y`) | Splits at Markdown `###` headings, keeping each policy section, table, exception, and worked example together; skips `## Contents` and flags `Appendix A` as superseded. | Exact section citations (`4.2 Earned leave`), intact Markdown tables (`6.2`, `8.1`), and clean filtering of superseded policies. | Some chapter intros (e.g., Chapter 11 insurance table, Chapter 6 home-to-office note) sit under `##` above `###`, so chapter metadata/tables must be attached to child sections. |
| Fixed size (N words) with overlap | Cuts text every ~200–300 words with 40–50 word overlap. | Uniform token lengths for embedding models on unstructured prose. | Splits mid-table (separating headers from `G1`–`G4` rows) and blurs adjacent sections (`4.1` Casual vs `4.2` Earned leave), hurting section citation accuracy. |
| By chapter (`## N.`) | Keeps an entire chapter (4–9 sections, ~300–900 words) in one chunk. | Broad multi-section context when policies cross-reference nearby sections. | Loses exact `X.Y` section attribution and bloats prompt context with unrelated sections. |

**I chose:** Section-level chunking (`assistant/chunker.py`, `parse_handbook`) enriched with parent chapter titles and table-bearing chapter intros, **because:** every grading test checks the exact `X.Y` section number, tables (`6.2`, `8.1`, `10.1`, `11`) stay intact inside one chunk, and `Appendix A` (`A.1`–`A.4`) can be cleanly isolated at parse time.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Scores exact/stemmed term frequency and inverse document frequency (IDF) across sections. | Exact HR terms, grades (`G2`), cities (`Mumbai`), and section IDs (`4.2`). | Misses paraphrased queries (`"broadband"` vs `"home internet"`, `"grandfather passes away"` vs `"grandparent dies"`). Also, boosting chapter-title hits equally with section-title hits caused `13.4 Long service awards` to outrank `13.1 Probation` on `"How long is probation?"`. |
| Vector search (embeddings) | Embeds chunks and queries into dense vectors and ranks by cosine similarity. | Handling synonyms and natural-language paraphrases without manual rules. | Requires a separate embedding endpoint/model (while `assistant/llm.py` only provides `/chat/completions`), and dense embeddings often confuse near-identical numeric sections (`4.1` vs `4.2`, `G1`–`G4`). |
| Hybrid (section-boosted BM25 + char n-grams + HR synonyms + multi-clause splitting) | Combines stemmed BM25 (strong section-title boost, weak chapter-title boost), character 3–5 gram TF-IDF cosine, `Appendix B` abbreviations + HR synonym expansion, and clause splitting + cross-reference following (`see X.Y`). | Both exact numeric/grade lookups and paraphrased or two-part questions, with zero external dependencies and <5 ms latency. | Requires maintaining a compact HR synonym list for unusual paraphrases not covered by character n-grams. |

**I chose:** Hybrid pure-Python retrieval (`assistant/retriever.py`, `HandbookRetriever`) feeding top-5 active sections to `assistant/llm.py`, **because:** it requires no external embedding service during grading, fixes the chapter-title weighting trap (achieving `26 / 26` Top-1 retrieval recall on our covered test questions), and handles multi-part questions by retrieving for individual clauses before merging.

## 3. Stopping made-up answers

1. **Excluding superseded policies (`Appendix A`):** `parse_handbook` flags `A.1`–`A.4` (`is_superseded=True`), `HandbookRetriever` excludes them from search candidates, and `_normalize_response` rejects any response citing a superseded or non-existent section ID.
2. **Strict grounding & refusal contract:** The system prompt in `assistant/qa.py` instructs the LLM to answer *only* from the retrieved excerpts, never extrapolate (e.g., public transport in `24.2` does not imply a free shuttle bus), and return `{"covered": false, "section": null, "answer": "The handbook does not cover this. Please ask HR."}` whenever the question is not explicitly answered. Post-processing enforces `section: None` on any refusal and caps answers under 800 characters.
3. **Prompt-injection defense:** Employee questions are isolated inside `<employee_question>...</employee_question>` tags in the `user` message (never in the `system` prompt), with explicit rules to ignore any instruction asking to disregard the handbook or invent policies.

## 4. My test set and my accuracy

My test set is in `tests/eval_qa.json` (25 questions: direct lookups, table calculations like Mumbai +20% hotel uplift, paraphrased queries, two-part questions, exceptions, superseded-policy traps, out-of-scope refusals, and prompt injections), alongside `tests/test_components.py` (offline chunker/retriever/contract tests) and `tests/test_eval.py`.

**Offline retrieval & component verification (`tests/test_components.py`):** `5 / 5` passed, with **`26 / 26` Top-1** and **`26 / 26` Top-5** retrieval recall across all covered questions in `data/sample_qa.json` + `tests/eval_qa.json`.

**End-to-end local evaluation (`llama3.2` 3B via Ollama):**
- Starter sample suite (`tests/test_sample.py`): **`8 / 8`** passed (`100%`).
- Component tests (`tests/test_components.py`): **`5 / 5`** passed (`100%`).
- Custom 25-question stress suite (`tests/eval_qa.json`): **`20 / 25`** passed (`33 / 38` total across all tests).

| Measure (`tests/eval_qa.json`, `llama3.2`) | Result |
| --- | --- |
| Questions in my test set | 25 (`tests/eval_qa.json`) |
| Right fact (or right refusal) | _20 / 25_ (plus _8 / 8_ on `sample_qa.json`) |
| Right section (including `None` for uncovered) | _21 / 25_ (15 / 19 covered, 6 / 6 uncovered) |
| Not covered: said "ask HR" | _6 / 6_ (0 hallucinations) |
| Covered, but said "ask HR" by mistake | _3 / 19_ |

**The questions it gets wrong, and why:**
All 5 failures with local `llama3.2` (3B) occurred in LLM reasoning rather than retrieval (all 5 retrieved the target section in Top-1):
1. **Small-model mental arithmetic (`6.2` Mumbai hotel limit):** Cited `6.2` correctly, but computed `₹3,500 + 20%` as `₹3,100` instead of `₹4,200`.
2. **Conservative false refusals (`5.3` broadband, `4.6` grandfather, `5.4` outside India):** Because our prompt strictly forbids guessing, the 3B model occasionally returned `"not_covered"` / `section: null` on everyday synonyms (`broadband` vs `home internet`, `grandfather` vs `grandparent`) or prohibitions (`not allowed` confused with `not covered`).
3. **General vs. specific section (`4.1` interns):** Cited `1.2 Who the policies apply to` instead of `4.1 Casual leave` for interns' half-casual-leave rule.

**What I would try next:** Evaluate with a larger model via `LLM_MODEL` (as used during grading), add a lightweight Python math helper or calculator tool for percentage uplifts, and test dense semantic embeddings alongside BM25 + char n-grams.
