"""Hybrid pure-Python retriever (section-boosted BM25 + char n-gram cosine + HR query expansion)."""
from __future__ import annotations

import math
import re
from collections import Counter

from .chunker import SectionChunk

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "do",
    "does", "for", "from", "get", "gets", "got", "have", "has", "how", "i", "if",
    "in", "is", "it", "its", "many", "may", "me", "more", "much", "must", "my",
    "no", "not", "of", "on", "or", "our", "per", "please", "should", "so", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "to",
    "up", "us", "was", "we", "were", "what", "when", "where", "which", "who",
    "will", "with", "would", "you", "your",
})

# Domain synonyms bridging common employee phrasing to handbook terminology.
SYNONYM_MAP: dict[str, list[str]] = {
    "broadband": ["internet"],
    "wifi": ["internet", "wi-fi"],
    "wi-fi": ["internet"],
    "wfh": ["work", "home", "hybrid"],
    "remote": ["work", "home"],
    "telecommute": ["work", "home"],
    "quit": ["resign", "resignation", "notice"],
    "resigning": ["resign", "resignation", "notice"],
    "leaving": ["leave", "notice", "settlement", "resign"],
    "rollover": ["carry", "forward"],
    "roll": ["carry", "forward"],
    "carryover": ["carry", "forward"],
    "encash": ["paid", "out", "payout"],
    "encashment": ["paid", "out", "payout"],
    "grandfather": ["grandparent"],
    "grandmother": ["grandparent"],
    "grandparents": ["grandparent"],
    "mom": ["parents"],
    "dad": ["parents"],
    "mother": ["parents"],
    "father": ["parents"],
    "spouse": ["spouse", "family"],
    "wife": ["spouse", "maternity"],
    "husband": ["spouse"],
    "die": ["dies", "death", "bereavement"],
    "dies": ["death", "bereavement"],
    "died": ["dies", "death", "bereavement"],
    "death": ["bereavement", "dies"],
    "passed": ["dies", "death", "bereavement"],
    "passes": ["dies", "death", "bereavement"],
    "funeral": ["bereavement"],
    "wedding": ["marriage"],
    "marry": ["marriage"],
    "pto": ["leave", "earned", "casual"],
    "vacation": ["earned", "leave", "holiday"],
    "holidays": ["holiday"],
    "holiday": ["holidays"],
    "saturday": ["weekend", "weekly", "off", "compensatory"],
    "sunday": ["weekend", "weekly", "off", "compensatory"],
    "weekend": ["weekly", "off", "compensatory"],
    "compoff": ["compensatory"],
    "comp": ["compensatory"],
    "overtime": ["compensatory", "weekend"],
    "lodging": ["hotel"],
    "stay": ["hotel"],
    "accommodation": ["hotel", "stay"],
    "food": ["meal", "daily", "allowance"],
    "dinner": ["meal", "client"],
    "lunch": ["meal", "client"],
    "reimburse": ["claim", "reimbursed", "allowance"],
    "reimbursement": ["claim", "reimbursed", "allowance"],
    "reimbursed": ["claim", "allowance"],
    "ram": ["memory", "gb"],
    "memory": ["ram", "gb"],
    "computer": ["laptop"],
    "notebook": ["laptop"],
    "pc": ["laptop"],
    "stolen": ["lost", "theft", "police"],
    "theft": ["stolen", "lost", "police"],
    "broken": ["damaged", "repair"],
    "damage": ["damaged", "repair"],
    "buyback": ["buy", "buying", "old", "laptop"],
    "purchase": ["buy", "buying"],
    "paycheck": ["salary", "payslip"],
    "payday": ["salary"],
    "ctc": ["salary", "cost", "company", "fixed"],
    "pf": ["provident", "fund"],
    "appraisal": ["performance", "review"],
    "review": ["reviews", "performance"],
    "course": ["learning", "certification", "courses"],
    "certification": ["certifications", "learning"],
    "training": ["learning", "mandatory"],
    "jeans": ["dress", "casual", "fridays"],
    "attire": ["dress", "code"],
    "clothes": ["dress", "code"],
    "cab": ["taxi", "auto-rickshaw", "night"],
    "uber": ["taxi"],
    "ola": ["taxi"],
    "fuel": ["car", "two-wheeler", "km"],
    "petrol": ["car", "two-wheeler", "km"],
    "mileage": ["km", "car", "two-wheeler"],
    "bike": ["two-wheeler"],
    "scooter": ["two-wheeler"],
    "counselling": ["assistance", "programme", "eap"],
    "counseling": ["assistance", "programme", "eap"],
    "therapy": ["counselling", "assistance", "programme"],
    "mental": ["counselling", "assistance", "programme"],
    "doctor": ["medical", "sick", "check-up"],
    "hospital": ["health", "insurance", "claim"],
    "bribe": ["bribery", "gift", "ethics"],
    "present": ["gift"],
    "password": ["passwords", "software"],
    "badge": ["id", "card", "visitor"],
    "relieving": ["settlement", "letter"],
    "experience": ["letter", "settlement"],
    "fired": ["dismissal", "disciplinary", "notice"],
    "terminated": ["ends", "employment", "notice", "disciplinary"],
    "freelance": ["freelancing", "outside", "work"],
    "freelancing": ["outside", "work", "conflict"],
    "moonlighting": ["outside", "work", "freelancing"],
    "visa": ["visa", "international", "letter"],
    "intern": ["interns"],
    "interns": ["intern"],
    "baby": ["child", "birth", "maternity", "paternity"],
    "newborn": ["child", "birth", "maternity", "paternity"],
    "kid": ["child", "children"],
    "kids": ["child", "children"],
    "ill": ["sick", "illness", "medical"],
    "illness": ["sick", "ill", "medical"],
    "unwell": ["sick", "ill", "child"],
    "wfh": ["work", "home", "hybrid"],
}

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.&-][a-z0-9]+)*")
CROSS_REF_RE = re.compile(r"\b(?:see|in|by|described in)\s+(\d+\.\d+)\b", re.IGNORECASE)
CLAUSE_SPLIT_RE = re.compile(r"\s*(?:\?|\band\b|;|\balso\b)\s*", re.IGNORECASE)


def _stem(word: str) -> str:
    """Lightweight suffix normalization for English HR vocabulary."""
    if len(word) <= 3 or word.isdigit():
        return word
    for suffix in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ness", "ers", "er", "es", "ed", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix in ("ies", "ied"):
                return word[:-3] + "y"
            return word[: -len(suffix)]
    return word


def tokenize(text: str, *, expand_synonyms: bool = False, extra_abbrev: dict[str, str] | None = None) -> list[str]:
    raw_tokens = TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS:
            continue
        out.append(tok)
        stemmed = _stem(tok)
        if stemmed != tok:
            out.append(stemmed)
        if expand_synonyms:
            for syn in SYNONYM_MAP.get(tok, ()):
                out.append(syn)
                s_syn = _stem(syn)
                if s_syn != syn:
                    out.append(s_syn)
            if extra_abbrev and tok in extra_abbrev:
                for sub in TOKEN_RE.findall(extra_abbrev[tok]):
                    if sub not in STOPWORDS:
                        out.append(sub)
                        s_sub = _stem(sub)
                        if s_sub != sub:
                            out.append(s_sub)
    return out


def char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> Counter[str]:
    cleaned = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    counts: Counter[str] = Counter()
    if len(cleaned) < n_min:
        if cleaned:
            counts[cleaned] = 1
        return counts
    for n in range(n_min, n_max + 1):
        for i in range(len(cleaned) - n + 1):
            counts[cleaned[i : i + n]] += 1
    return counts


class HandbookRetriever:
    """Indexes active handbook sections and retrieves top-K matches for a question."""

    def __init__(self, chunks: list[SectionChunk], abbreviations: dict[str, str]) -> None:
        self.all_chunks = {c.section_id: c for c in chunks}
        # Never retrieve superseded Appendix A sections as policy sources.
        self.chunks = [c for c in chunks if not c.is_superseded]
        self.abbreviations = abbreviations

        self.doc_tokens: list[Counter[str]] = []
        self.sec_title_tokens: list[set[str]] = []
        self.chap_title_tokens: list[set[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()

        self.ngram_vecs: list[dict[str, float]] = []
        self.ngram_df: Counter[str] = Counter()

        for chunk in self.chunks:
            toks = tokenize(chunk.search_text)
            counts = Counter(toks)
            self.doc_tokens.append(counts)
            self.doc_lens.append(sum(counts.values()))
            for term in counts:
                self.df[term] += 1

            self.sec_title_tokens.append(set(tokenize(f"{chunk.section_id} {chunk.title}")))
            self.chap_title_tokens.append(set(tokenize(chunk.chapter_title)))

            ng = char_ngrams(f"{chunk.title} {chunk.title} {chunk.body}")
            for g in ng:
                self.ngram_df[g] += 1
            self.ngram_vecs.append({g: float(c) for g, c in ng.items()})

        n_docs = len(self.chunks) or 1
        self.avgdl = sum(self.doc_lens) / n_docs

        # Precompute L2-normalized TF-IDF char n-gram vectors.
        self.ngram_idf = {g: math.log((n_docs + 1) / (df + 1)) + 1.0 for g, df in self.ngram_df.items()}
        for i, vec in enumerate(self.ngram_vecs):
            weighted = {g: tf * self.ngram_idf[g] for g, tf in vec.items()}
            norm = math.sqrt(sum(v * v for v in weighted.values())) or 1.0
            self.ngram_vecs[i] = {g: v / norm for g, v in weighted.items()}

    def _score_query(self, query: str) -> list[tuple[int, float]]:
        q_tokens = tokenize(query, expand_synonyms=True, extra_abbrev=self.abbreviations)
        if not q_tokens:
            return [(i, 0.0) for i in range(len(self.chunks))]

        q_unique = set(q_tokens)
        n_docs = len(self.chunks)
        k1 = 1.5
        b = 0.75

        bm25_scores: list[float] = []
        for idx, doc_counts in enumerate(self.doc_tokens):
            score = 0.0
            dl = self.doc_lens[idx] or 1
            for term in q_unique:
                tf = doc_counts.get(term, 0)
                if tf == 0:
                    continue
                df = self.df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * dl / (self.avgdl or 1.0))
                score += idf * (tf * (k1 + 1.0)) / denom

            # Boost explicit section-title hits strongly; chapter-title hits weakly.
            sec_hits = len(q_unique & self.sec_title_tokens[idx])
            if sec_hits:
                score += sec_hits * 4.0
            chap_hits = len(q_unique & self.chap_title_tokens[idx])
            if chap_hits:
                score += chap_hits * 0.5
            if self.chunks[idx].section_id.lower() in query.lower():
                score += 8.0
            bm25_scores.append(score)

        # Character n-gram cosine similarity.
        q_ng = char_ngrams(query)
        q_weighted = {g: c * self.ngram_idf.get(g, 1.0) for g, c in q_ng.items()}
        q_norm = math.sqrt(sum(v * v for v in q_weighted.values())) or 1.0
        q_vec = {g: v / q_norm for g, v in q_weighted.items()}

        ngram_scores: list[float] = []
        for doc_vec in self.ngram_vecs:
            sim = sum(val * doc_vec.get(g, 0.0) for g, val in q_vec.items())
            ngram_scores.append(sim)

        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        max_ng = max(ngram_scores) if ngram_scores else 0.0

        combined: list[tuple[int, float]] = []
        for i in range(len(self.chunks)):
            nb = (bm25_scores[i] / max_bm25) if max_bm25 > 0 else 0.0
            nn = (ngram_scores[i] / max_ng) if max_ng > 0 else 0.0
            # Weighted hybrid: BM25 carries primary precision; char n-grams help morphology/paraphrase.
            combined.append((i, 0.72 * nb + 0.28 * nn + 0.05 * bm25_scores[i]))

        combined.sort(key=lambda item: item[1], reverse=True)
        return combined

    def retrieve(self, question: str, top_k: int = 5) -> list[SectionChunk]:
        """Retrieve up to `top_k` active handbook sections, handling multi-part questions and cross-refs."""
        full_ranked = self._score_query(question)
        selected_indices: list[int] = []
        seen: set[int] = set()

        # Check sub-clauses for two-part questions so the first part's section stays prioritized.
        clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(question) if len(c.strip()) >= 8]
        if len(clauses) > 1:
            for clause in clauses[:3]:
                clause_ranked = self._score_query(clause)
                if clause_ranked and clause_ranked[0][1] > 0:
                    idx = clause_ranked[0][0]
                    if idx not in seen:
                        selected_indices.append(idx)
                        seen.add(idx)

        for idx, _ in full_ranked:
            if len(selected_indices) >= top_k:
                break
            if idx not in seen:
                selected_indices.append(idx)
                seen.add(idx)

        result = [self.chunks[i] for i in selected_indices[:top_k]]

        # Follow explicit section cross-references (e.g., "see 4.2", "in 11.4") if room remains.
        if len(result) < top_k and result:
            top_chunk = result[0]
            existing_ids = {c.section_id for c in result}
            for ref_id in CROSS_REF_RE.findall(top_chunk.body):
                ref_chunk = self.all_chunks.get(ref_id)
                if ref_chunk and not ref_chunk.is_superseded and ref_chunk.section_id not in existing_ids:
                    result.append(ref_chunk)
                    existing_ids.add(ref_id)
                    if len(result) >= top_k:
                        break

        return result
