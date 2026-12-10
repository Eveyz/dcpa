"""Zero-VRAM External Episodic Lookup Archive (SQLite FTS5 + Chronological Overwrite Ranking).

Provides Layer-3 (disk/CPU, strictly 0 bytes GPU VRAM, sub-millisecond) lossless retrieval over
arbitrarily long conversation histories (100 KB -> 10+ MB / millions of characters) to complement
DCPA v6's strictly O(1) GPU working memory (`SWA` + `DeltaNet` + `EpisodicSlotBank`).

Design properties:
  - Zero external dependencies (Python stdlib `sqlite3` FTS5).
  - Strictly 0 GPU VRAM regardless of archive size (in-memory CPU or persistent `.sqlite` file).
  - Chronological recency tie-breaking (`turn_id DESC`) so overwrite updates naturally supersede
    earlier stale values.
  - Bilingual token extraction (ASCII alphanumeric/code tokens + CJK fallback substring scan).
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from utils.chat_protocol import sanitize_raw_text

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "what", "is", "the", "latest", "current", "now", "for", "of", "a", "an", "in", "on", "to",
        "my", "me", "tell", "about", "after", "update", "did", "does", "where", "who", "when", "why",
        "how", "please", "report", "exact", "remember", "check", "use", "search", "memory", "find",
        "and", "or", "was", "were", "are", "be", "have", "has", "had", "from", "with", "that", "this",
        "it", "its", "he", "she", "they", "them", "his", "her", "their", "our", "your", "you", "can",
        "could", "would", "should", "do", "not", "no", "yes", "answer", "question", "based", "only",
        "know", "anything", "something", "everything", "details", "detail", "info", "information",
        "say", "said", "mention", "mentioned", "note", "notes", "give", "list", "show", "summarize",
        "summary", "explain", "describe", "all", "any", "some", "more", "most", "very", "just",
        "name", "named", "call", "called", "like", "want", "need", "help", "make", "get", "see",
        "look", "think", "much", "many", "also", "still", "already", "really", "actually",
    }
)

# Generic container/meta nouns that should NOT trigger a solitary 1-token fallback match
# (e.g., querying "launch_key for project ZEPPELIN" must NOT falsely match "project ORION"!).
_GENERIC_SINGLE_FALLBACK_EXCLUDE: frozenset[str] = frozenset(
    {
        "project", "service", "system", "server", "client", "user", "data", "file", "code",
        "record", "version", "item", "value", "field", "status", "type", "kind", "part",
        "time", "date", "year", "years", "month", "week", "today", "tomorrow", "yesterday",
    }
)

_ASCII_TOK_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


@dataclass(frozen=True)
class EpisodicArchiveHit:
    """Single retrieved episode from the 0-VRAM external SQLite archive."""

    turn_id: int
    byte_offset: int
    text: str
    overlap: int
    bm25: float


def _extract_query_tokens(query: str) -> tuple[list[str], list[str]]:
    """Return `(ascii_tokens, cjk_terms)` for FTS5 + CJK fallback matching."""
    raw_ascii = [t.lower() for t in _ASCII_TOK_RE.findall(query) if len(t) >= 2]
    filtered = [t for t in raw_ascii if t not in _EN_STOPWORDS]
    ascii_toks = list(dict.fromkeys((filtered or raw_ascii)[:10]))

    cjk_terms: list[str] = []
    for seq in _CJK_SEQ_RE.findall(query):
        # Extract 2-char bigrams for simple substring matching on CJK queries
        if len(seq) <= 4:
            cjk_terms.append(seq)
        for i in range(len(seq) - 1):
            cjk_terms.append(seq[i : i + 2])
    cjk_terms = list(dict.fromkeys(cjk_terms[:10]))
    return ascii_toks, cjk_terms


class ZeroVramEpisodicArchive:
    """Strictly 0-VRAM SQLite FTS5 episodic archive with recency-first overwrite ranking."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path: Optional[Path] = Path(db_path) if db_path is not None else None
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
        else:
            self._conn = sqlite3.connect(":memory:")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS episodic_log ("
            "  turn_id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "  byte_offset INTEGER NOT NULL,"
            "  text TEXT NOT NULL"
            ")"
        )
        self._conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS episodic_fts "
            "USING fts5(text, content='episodic_log', content_rowid='turn_id', tokenize='unicode61')"
        )
        self._conn.commit()

    def add_text(self, text: str, *, byte_offset: Optional[int] = None) -> int:
        """Append one clean text episode into the 0-VRAM archive and return its `turn_id`."""
        clean = sanitize_raw_text(str(text)).strip()
        if not clean:
            return 0
        if byte_offset is None:
            cur_b = self.stats()["total_bytes"]
            eff_off = int(cur_b)
        else:
            eff_off = int(byte_offset)
        cur = self._conn.execute(
            "INSERT INTO episodic_log(byte_offset, text) VALUES (?, ?)",
            (eff_off, clean),
        )
        tid = int(cur.lastrowid or 0)
        self._conn.execute(
            "INSERT INTO episodic_fts(rowid, text) VALUES (?, ?)",
            (tid, clean),
        )
        self._conn.commit()
        return tid

    def add_turn(self, user_text: str, assistant_text: str = "", *, byte_offset: Optional[int] = None) -> int:
        """Append a dialogue turn (user utterance + optional assistant reply) to the archive."""
        u = sanitize_raw_text(user_text).strip()
        a = sanitize_raw_text(assistant_text).strip()
        if not u and not a:
            return 0
        combined = u if not a else f"{u} | {a}"
        return self.add_text(combined, byte_offset=byte_offset)

    def search(
        self,
        query: str,
        *,
        top_k: int = 2,
        max_byte_offset: Optional[int] = None,
        min_overlap: Optional[int] = None,
    ) -> tuple[list[EpisodicArchiveHit], float]:
        """Search archive in sub-millisecond CPU time (0 GPU VRAM).

        Ranking prioritizes:
          1. Higher distinct query-token overlap
          2. Newer `turn_id` (so later overwrite corrections supersede older facts)
          3. Better FTS5 BM25 relevance
        """
        t0 = time.perf_counter()
        k = max(1, int(top_k))
        ascii_toks, cjk_terms = _extract_query_tokens(query)
        if not ascii_toks and not cjk_terms:
            return [], (time.perf_counter() - t0) * 1000.0

        cands: list[tuple[int, int, str, float]] = []
        if ascii_toks:
            fts_expr = " OR ".join(f'"{t}"' for t in ascii_toks)
            try:
                sql = (
                    "SELECT l.turn_id, l.byte_offset, l.text, bm25(episodic_fts) AS score "
                    "FROM episodic_fts JOIN episodic_log l ON l.turn_id = episodic_fts.rowid "
                    "WHERE episodic_fts MATCH ?"
                )
                params: list[Any] = [fts_expr]
                if max_byte_offset is not None:
                    sql += " AND l.byte_offset <= ?"
                    params.append(int(max_byte_offset))
                sql += " ORDER BY score ASC, l.turn_id DESC LIMIT ?"
                params.append(max(k * 6, 16))
                cands = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                cands = []

        # Lightweight fallback for pure CJK queries when unicode61 FTS5 has no space-delimited match
        if not cands and cjk_terms:
            like_clauses = " OR ".join("text LIKE ?" for _ in cjk_terms[:6])
            params_c: list[Any] = [f"%{c}%" for c in cjk_terms[:6]]
            sql_c = f"SELECT turn_id, byte_offset, text, 0.0 FROM episodic_log WHERE ({like_clauses})"
            if max_byte_offset is not None:
                sql_c += " AND byte_offset <= ?"
                params_c.append(int(max_byte_offset))
            sql_c += " ORDER BY turn_id DESC LIMIT ?"
            params_c.append(max(k * 6, 16))
            cands = self._conn.execute(sql_c, params_c).fetchall()

        all_toks = ascii_toks if ascii_toks else cjk_terms
        tok_set = set(all_toks)
        eff_min_ov = int(min_overlap) if min_overlap is not None else (2 if len(tok_set) >= 2 else 1)

        scored: list[EpisodicArchiveHit] = []
        fallback_single: list[EpisodicArchiveHit] = []
        rare_single_toks = {t for t in tok_set if len(t) >= 4 and t not in _GENERIC_SINGLE_FALLBACK_EXCLUDE}
        for tid, boff, txt, bscore in cands:
            txt_l = txt.lower()
            ov = sum(1 for t in tok_set if t in txt_l)
            if ov >= eff_min_ov:
                scored.append(
                    EpisodicArchiveHit(
                        turn_id=int(tid),
                        byte_offset=int(boff),
                        text=str(txt),
                        overlap=int(ov),
                        bm25=float(bscore),
                    )
                )
            elif (
                min_overlap is None
                and eff_min_ov > 1
                and len(tok_set) <= 2
                and ov == 1
                and any(t in txt_l for t in rare_single_toks)
            ):
                fallback_single.append(
                    EpisodicArchiveHit(
                        turn_id=int(tid),
                        byte_offset=int(boff),
                        text=str(txt),
                        overlap=1,
                        bm25=float(bscore),
                    )
                )

        if not scored and fallback_single:
            scored = fallback_single

        # Prioritize declarative facts over bare questions, then overlap -> recency (overwrite wins!) -> BM25
        scored.sort(
            key=lambda h: (0 if h.text.rstrip().endswith(("?", "？")) else 1, h.overlap, h.turn_id, -h.bm25),
            reverse=True,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return scored[:k], ms

    def format_grounded_user_prompt(
        self,
        user_text: str,
        hits: list[EpisodicArchiveHit],
        *,
        max_hit_chars: int = 360,
    ) -> str:
        """Prepend concise retrieved memory directly into the local SWA window."""
        if not hits:
            return user_text
        snippets = [h.text[:max_hit_chars].strip() for h in hits if h.text.strip()]
        if not snippets:
            return user_text
        mem_block = "\n".join(f"Retrieved memory: {s}" for s in snippets)
        return f"{mem_block}\nUsing the retrieved memory above when relevant, answer concisely: {user_text}"

    def clear(self) -> None:
        self._conn.execute("DELETE FROM episodic_log")
        self._conn.execute("INSERT INTO episodic_fts(episodic_fts) VALUES('rebuild')")
        self._conn.commit()

    def stats(self) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(CAST(text AS BLOB))), 0) FROM episodic_log"
        ).fetchone()
        return {
            "entries": int(row[0]) if row else 0,
            "total_bytes": int(row[1]) if row else 0,
            "db_path": str(self.db_path) if self.db_path is not None else ":memory:",
        }

    def close(self) -> None:
        self._conn.close()


__all__ = ["EpisodicArchiveHit", "ZeroVramEpisodicArchive"]
