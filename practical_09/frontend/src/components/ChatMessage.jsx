import React from "react";

export default function ChatMessage({ msg, isExpanded, onToggleExpand, streaming }) {
  const meta = msg.metadata || {};
  const isAssistant = msg.role === "assistant";
  const hasContent = Boolean((msg.content || "").trim());
  const hasSources = (meta.retrieved_chunks || []).length > 0;
  const hasMemories = (meta.retrieved_memories || []).length > 0;
  const hasNewMemories =
    (meta.saved_memories || []).length > 0 || (meta.updated_memories || []).length > 0;
  const hasFallback = (meta.fallback_events || []).length > 0;
  const userImages = meta.attached_images || [];
  const hasOcr = (meta.ocr_images || []).length > 0;
  const showThinking = isAssistant && streaming && !hasContent && !meta.stopped;

  return (
    <div className={`message ${msg.role}`}>
      {isAssistant && (
        <div className="message-avatar">
          <img src="/logo.webp" alt="" />
        </div>
      )}

      <div className="message-main">
        <div className="message-author">{isAssistant ? "ChittiRobo" : "You"}</div>

        <div className="message-body">
          {hasContent ? (
            msg.content
          ) : meta.stopped ? (
            <span className="stopped-note">Generation stopped.</span>
          ) : showThinking ? (
            <span className="thinking" aria-label="Thinking">
              <span />
              <span />
              <span />
            </span>
          ) : (
            ""
          )}
        </div>

        {!isAssistant && userImages.length > 0 && (
          <div className="message-attachments">
            {userImages.map((image) => (
              <span className="attachment-chip" key={image.id} title={image.filename}>
                <span className="attachment-chip-name">{image.filename}</span>
                <span className="attachment-chip-meta">
                  {image.char_count ? `${image.char_count} chars OCR` : "no text"}
                </span>
              </span>
            ))}
          </div>
        )}

        {isAssistant && (
          <div className="message-meta">
            {meta.provider_used && <span className="meta-chip">{meta.provider_used}</span>}
            {meta.stopped && <span className="meta-chip amber">Stopped</span>}
            {meta.use_rag && meta.rag_grounded && (
              <span className="meta-chip accent">RAG used</span>
            )}
            {meta.use_rag && !meta.rag_grounded && (
              <span className="meta-chip amber">Not from docs</span>
            )}
            {hasOcr && (
              <button
                type="button"
                className="meta-chip accent"
                onClick={() => onToggleExpand(msg.id)}
              >
                OCR · {meta.ocr_images.length} image
                {meta.ocr_images.length === 1 ? "" : "s"}
                {meta.ocr_chars ? ` · ${meta.ocr_chars} chars` : ""}
              </button>
            )}
            {hasFallback && (
              <span className="meta-chip amber">Fallback · {meta.fallback_events.length}</span>
            )}
            {hasSources && (
              <button
                type="button"
                className="meta-chip accent"
                onClick={() => onToggleExpand(msg.id)}
              >
                {meta.retrieved_chunks.length} source
                {meta.retrieved_chunks.length === 1 ? "" : "s"}
              </button>
            )}
            {hasMemories && (
              <button
                type="button"
                className="meta-chip green"
                onClick={() => onToggleExpand(msg.id)}
              >
                {meta.retrieved_memories.length} memor
                {meta.retrieved_memories.length === 1 ? "y" : "ies"}
              </button>
            )}
            {hasNewMemories && (
              <span className="meta-chip green">
                +{(meta.saved_memories || []).length} saved /{" "}
                {(meta.updated_memories || []).length} updated
              </span>
            )}
          </div>
        )}

        {isAssistant && isExpanded && (
          <div className="context-panel">
            {meta.use_rag && !meta.rag_grounded && (
              <div className="context-note">
                Document RAG found no relevant content, so this answer is based on general
                knowledge and is not from the uploaded documents.
              </div>
            )}

            {hasOcr && (
              <div className="context-section">
                <h4>Image OCR · Windows.Media.Ocr</h4>
                <ul>
                  {meta.ocr_images.map((image, index) => (
                    <li key={`${image.filename}-${index}`}>
                      <strong>{image.filename}</strong>{" "}
                      <span className="context-meta">
                        {image.line_count} lines · {image.char_count} chars
                        {meta.ocr_summarized ? " · summarized" : ""}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {hasSources && (
              <div className="context-section">
                <h4>Retrieved chunks · rag.index</h4>
                <ul>
                  {meta.retrieved_chunks.map((chunk, index) => (
                    <li key={`${chunk.filename}-${index}`}>
                      <strong>{chunk.filename}</strong>
                      {chunk.page_number ? ` · p.${chunk.page_number}` : ""}{" "}
                      <span className="context-meta">score {chunk.score}</span>
                      <div>{chunk.content.slice(0, 220)}{chunk.content.length > 220 ? "..." : ""}</div>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {hasMemories && (
              <div className="context-section">
                <h4>Retrieved memories · memory.index</h4>
                <ul>
                  {meta.retrieved_memories.map((memory, index) => (
                    <li key={`${memory.memory_key || memory.category}-${index}`}>
                      <span className="context-meta">[{memory.category}]</span> {memory.memory_text}{" "}
                      <span className="context-meta">score {memory.score}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
