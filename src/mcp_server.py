import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from mcp.server.fastmcp import FastMCP
from retriever import HybridRetriever

DB_PATH = Path("data/triage.db")
QDRANT_PATH = "data/qdrant_local"

mcp = FastMCP("ops-triage-tools")
_retriever: HybridRetriever | None=None

def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(path=QDRANT_PATH)
    return _retriever


def ensure_audit_table():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS triage_audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            target_issue TEXT NOT NULL,
            recommended_labels TEXT,
            duplicate_of INTEGER,
            root_cause_summary TEXT,
            approved_by TEXT,
            executed_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


@mcp.tool()
def search_similar_issues(query: str, top_k: int = 4) -> list[dict]:
    retriever = get_retriever()
    return retriever.search(query=query, top_k=top_k)

@mcp.tool()
def query_issue_status(sql_quey: str) ->list[dict] | str:
    cleaned = sql_quey.strip()
    if not cleaned.lower().startswith("select"):
        return "ERROR: Only SELECT queries are permitted."

    forbidden = r"\b(insert|update|delete|drop|alter|attach|pragma|replace|create)\b"
    if re.search(forbidden, cleaned, re.IGNORECASE):
        return "ERROR: Mutating or administrative SQL keywords are blocked."

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(cleaned).fetchall()
        return [dict(row) for row in rows[:25]]
    except sqlite3.Error as e:
        return f"SQL_ERROR: {e}"
    finally:
        conn.close()

@mcp.tool()
def apply_triage_decision(
    target_issue : str,
    recommended_labels : list[str],
    root_cause_summary : str,
    duplicate_of: int | None=None,
) -> str:
    ensure_audit_table()
    now = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO triage_audit_log
        (target_issue, recommended_labels, duplicate_of, root_cause_summary, approved_by, executed_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            target_issue,
            ",".join(recommended_labels),
            duplicate_of,
            root_cause_summary,
            "human_operator",
            now,
        ),
    )
    conn.commit()
    conn.close()
    return(
        f"Triage committed for {target_issue}: labels={recommended_labels}, "
        f"duplicate_of={duplicate_of}, timestamp={now}"
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
