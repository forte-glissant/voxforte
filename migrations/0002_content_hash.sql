-- Idempotent ingestion: every chunk is identified by a content hash.
-- Same formula as rag::chunk::content_hash: sha256(file_name | page | content).
ALTER TABLE chunks ADD COLUMN content_hash TEXT;
UPDATE chunks
   SET content_hash = encode(sha256(convert_to(file_name || '|' || page::text || '|' || content, 'UTF8')), 'hex');
ALTER TABLE chunks ALTER COLUMN content_hash SET NOT NULL;

-- Collapse duplicates that the old (doc_id, position) key allowed, then enforce the new key.
DELETE FROM chunks a USING chunks b
 WHERE a.doc_id = b.doc_id AND a.content_hash = b.content_hash AND a.id > b.id;
CREATE UNIQUE INDEX chunks_doc_hash_key ON chunks (doc_id, content_hash);

-- position is metadata now (it shifts when a document changes); it is not a key anymore.
ALTER TABLE chunks DROP CONSTRAINT chunks_doc_id_position_key;
