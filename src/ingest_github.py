import os
import json 
import sqlite3
import  time
from pathlib import Path
import httpx
from dotenv import load_dotenv

load_dotenv()

REPO = os.getenv("TARGET_REPO","langchain-ai/langgraph")
TOKEN = os.getenv("GITHUB_TOKEN")
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "triage.db"
JSONL_PATH = DATA_DIR / "issues_corpus.jsonl"

def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS issues (
            issue_number INTEGER PRIMARY KEY,
            repo TEXT NOT NULL,
            title TEXT NOT NULL,
            state TEXT NOT NULL,
            labels TEXT,
            author TEXT,
            created_at TEXT,
            closed_at TEXT,
            comments_count INTEGER,
            html_url TEXT
        )
    """)
    conn.commit()
    return conn 

def fetch_resolved_issues(repo: str , max_pages: int = 3)-> list[dict]:
    headers = {"Accept": "application/vnd.github+json"}
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"

    collected = []
    with httpx.Client(timeout=20.0, headers=headers) as client:
        for page in range(1, max_pages+1):
            url = f"https://api.github.com/search/issues"
            params = {
                "q": f"repo:{repo} is:issue is:closed",
                "sort": "updated",
                "order": "desc",
                "per_page": 100,
                "page": page,
            }
            resp = client.get(url, params=params)
            resp.raise_for_status()
            items = resp.json().get("items",[])
            if not items:
                break

            collected.extend(items)
            time.sleep(0.5)

    return collected


def run_ingestion():
    conn = init_db()
    print(f"Fetching closed issues from {REPO}...")
    raw_issues = fetch_resolved_issues(REPO, max_pages=3)

    corpus_records = []
    for item in raw_issues:
        num = item["number"]
        title = item["title"]
        body = (item.get("body") or "").strip()
        labels = [lbl["name"] for lbl in item.get("labels", [])]
        conn.execute(
            """
            INSERT OR REPLACE INTO issues
            (issue_number, repo, title, state, labels, author, created_at, closed_at, comments_count, html_url)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                num,
                REPO,
                title,
                item["state"],
                ",".join(labels),
                item["user"]["login"],
                item["created_at"],
                item.get("closed_at"),
                item["comments"],
                item["html_url"],
            ),
        )

        if len(body) >= 40:
            corpus_records.append(
                {
                    "id":num,
                    "repo":REPO,
                    "title":title,
                    "labels":labels,
                    "created_at":item["created_at"],
                    "url": item["html_url"],
                    "text": f"Issue #{num}: {title}\nLabels: {', '.join(labels)}\n\n{body[:4000]}",
                }
            )


    conn.commit()
    conn.close()

    with open(JSONL_PATH, "w", encoding="utf-8") as f:
        for rec in corpus_records:
            f.write(json.dumps(rec) + "\n")

    print(f"Saved {len(raw_issues)} issues to SQLite ({DB_PATH})")
    print(f"Saved {len(corpus_records)} rich text records to {JSONL_PATH}")


if __name__ == "__main__":
    run_ingestion()



