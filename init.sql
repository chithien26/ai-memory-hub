CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS memories (
    id SERIAL PRIMARY KEY,
    project VARCHAR(100) DEFAULT 'general',
    source_agent VARCHAR(50),
    memory_type VARCHAR(50) DEFAULT 'note',
    content TEXT NOT NULL,
    embedding vector(1024), -- Khớp với chiều vector của model bge-m3
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS memories_embedding_idx
ON memories USING hnsw (embedding vector_cosine_ops);