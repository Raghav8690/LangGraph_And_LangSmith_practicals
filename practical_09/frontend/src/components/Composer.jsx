import React, { useEffect, useRef } from "react";
import { ImagePlus, Paperclip, Send, Square, X } from "lucide-react";
import ModelPicker from "./ModelPicker";

export default function Composer({
  input,
  setInput,
  onSend,
  streaming,
  stopping,
  onStop,
  uploading,
  onUpload,
  selectedDocs,
  onRemoveDoc,
  attachedImages = [],
  imageBusy,
  onImageUpload,
  onRemoveImage,
  models,
  preferredModel,
  onModelChange,
  liveStatus,
  bannerMsg,
}) {
  const textareaRef = useRef(null);
  const fileInputRef = useRef(null);
  const imageInputRef = useRef(null);

  useEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = "auto";
    textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
  }, [input]);

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!streaming && input.trim()) onSend();
    }
  }

  function handleFileChange(event) {
    const files = event.target.files;
    if (files && files.length > 0) onUpload(files);
    event.target.value = "";
  }

  function handleImageChange(event) {
    const files = event.target.files;
    if (files && files.length > 0) onImageUpload(files);
    event.target.value = "";
  }

  const imageLimitReached = attachedImages.length >= 5;

  const statusText = bannerMsg || liveStatus;
  const statusIsError =
    Boolean(bannerMsg) &&
    /^(error|connection warning|upload failed|stop failed)/i.test(bannerMsg);

  return (
    <div className="composer-wrap">
      <div className="composer-inner">
        {statusText && (
          <div
            className={`composer-status ${statusIsError ? "error" : ""}`}
            role="status"
            aria-live="polite"
          >
            {statusText}
          </div>
        )}

        {attachedImages.length > 0 && (
          <div className="attached-docs attached-images">
            <span className="attached-label">Images · OCR</span>
            {attachedImages.map((image) => (
              <span className="doc-chip image-chip" key={image.id} title={image.filename}>
                <span className="image-chip-name">{image.filename}</span>
                <span className="image-chip-meta">
                  {image.char_count ? `${image.char_count} chars` : "no text"}
                </span>
                <button
                  type="button"
                  onClick={() => onRemoveImage(image.id)}
                  aria-label={`Remove ${image.filename}`}
                >
                  <X size={11} />
                </button>
              </span>
            ))}
          </div>
        )}

        {selectedDocs.length > 0 && (
          <div className="attached-docs">
            <span className="attached-label">RAG scope</span>
            {selectedDocs.map((doc) => (
              <span className="doc-chip" key={doc.id}>
                {doc.filename}
                <button
                  type="button"
                  onClick={() => onRemoveDoc(doc.id)}
                  aria-label={`Remove ${doc.filename}`}
                >
                  <X size={11} />
                </button>
              </span>
            ))}
          </div>
        )}

        <div className="composer-box">
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx"
            multiple
            hidden
            onChange={handleFileChange}
          />
          <input
            ref={imageInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp,image/bmp,image/gif"
            multiple
            hidden
            onChange={handleImageChange}
          />

          <textarea
            ref={textareaRef}
            className="composer-textarea"
            rows={1}
            placeholder={
              streaming
                ? "Generating response..."
                : "Ask a question, attach an image for OCR, or add a PDF / Word document..."
            }
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={handleKeyDown}
            aria-label="Message"
          />

          <div className="composer-toolbar">
            <div className="composer-tools-left">
              <ModelPicker
                models={models}
                value={preferredModel}
                onChange={onModelChange}
                disabled={streaming}
              />
              <button
                type="button"
                className="tool-btn"
                title="Attach images and read text with Windows OCR"
                aria-label="Attach images for OCR"
                disabled={imageBusy || streaming || imageLimitReached}
                onClick={() => imageInputRef.current?.click()}
              >
                <ImagePlus size={16} />
              </button>
              <button
                type="button"
                className="tool-btn"
                title="Upload PDF or Word (.docx) document"
                aria-label="Upload document"
                disabled={uploading || streaming}
                onClick={() => fileInputRef.current?.click()}
              >
                <Paperclip size={16} />
              </button>
            </div>

            <div className="composer-tools-right">
              {streaming ? (
                <button
                  type="button"
                  className="send-btn stop"
                  title="Stop generating"
                  aria-label="Stop generating"
                  disabled={stopping}
                  onClick={onStop}
                >
                  <Square size={14} fill="currentColor" />
                </button>
              ) : (
                <button
                  type="button"
                  className="send-btn"
                  title="Send message"
                  aria-label="Send message"
                  disabled={!input.trim()}
                  onClick={onSend}
                >
                  <Send size={15} />
                </button>
              )}
            </div>
          </div>
        </div>

        <div className="composer-hint">
          <span>Enter to send · Shift + Enter for a new line</span>
          <span>{preferredModel ? "model pinned" : "auto fallback"}</span>
        </div>
      </div>
    </div>
  );
}
