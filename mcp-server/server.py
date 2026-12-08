import os
import httpx
import psycopg
from pgvector.psycopg import register_vector
from mcp.server.fastmcp import FastMCP

DB_URL = os.getenv("DB_URL")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")

mcp = FastMCP("PersonalAIBrain", host="0.0.0.0", port=8765)

def get_embedding(text: str) -> list[float]:
    resp = httpx.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60.0,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]

def get_conn():
    conn = psycopg.connect(DB_URL, autocommit=True)
    register_vector(conn)
    return conn

@mcp.tool()
def save_memory(
    content: str,
    project: str = "general",
    memory_type: str = "decision",
    source_agent: str = "unknown",
) -> str:
    """Lưu thông tin quan trọng, quyết định kỹ thuật, lỗi đã fix hoặc quy ước vào bộ não chung."""
    vec = get_embedding(content)
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO memories (project, source_agent, memory_type, content, embedding)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (project, source_agent, memory_type, content, vec),
        )
    return f"Đã lưu ký ức vào project '{project}'."

@mcp.tool()
def search_memory(query: str, project: str = "", limit: int = 5) -> str:
    """Tìm kiếm các ký ức, quyết định hoặc ngữ cảnh cũ liên quan đến câu hỏi hiện tại."""
    vec = get_embedding(query)
    with get_conn() as conn:
        if project:
            rows = conn.execute(
                """
                SELECT project, memory_type, source_agent, content, created_at
                FROM memories
                WHERE project = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (project, vec, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT project, memory_type, source_agent, content, created_at
                FROM memories
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec, limit),
            ).fetchall()

    if not rows:
        return "Chưa tìm thấy ký ức nào liên quan."

    results = []
    for proj, mtype, agent, text, dt in rows:
        results.append(f"[{dt:%Y-%m-%d} | {proj} | {mtype} | từ {agent}]: {text}")
    return "\n".join(results)

if __name__ == "__main__":
    mcp.run(transport="sse")