import React, { useRef, useState } from "react";
import { FileText, RefreshCw, Trash2, Upload } from "lucide-react";
import { deleteDocument, rebuildRagIndex, uploadDocuments } from "../api";
import DrawerShell from "./DrawerShell";

export default function DocumentsDrawer({
  open,
  onClose,
  documents,
  selectedDocIds,
  onToggleDoc,
  onRefresh,
}) {
  const fileInputRef = useRef(null);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");

  if (!open) return null;

  async function handleFiles(files) {
    if (!files || files.length === 0) return;
    setBusy(true);
    setStatusMsg("Parsing, chunking, embedding, and indexing into RAG FAISS...");
    try {
      const added = await uploadDocuments(Array.from(files));
      setStatusMsg(
        `Indexed ${added.length} document(s): ${added
          .map((d) => `${d.filename} (${d.chunk_count} chunks)`)
          .join(", ")}`
      );
      await onRefresh();
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    } finally {
      setBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleDelete(docId) {
    setBusy(true);
    setStatusMsg("");
    try {
      await deleteDocument(docId);
      await onRefresh();
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleRebuild() {
    setBusy(true);
    setStatusMsg("");
    try {
      const res = await rebuildRagIndex();
      setStatusMsg(`Rebuilt RAG FAISS index (${res.indexed_vectors} chunk vectors).`);
      await onRefresh();
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <DrawerShell open={open} onClose={onClose} title="Documents" icon={<FileText size={18} />}>
      <section className="drawer-section">
        <div className="drawer-section-head">
          <span className="drawer-section-title">Add sources</span>
        </div>
        <p className="drawer-copy">
          Upload <strong>.pdf</strong> or <strong>.docx</strong> files to trigger the RAG
          ingestion pipeline. Chunks are stored in SQLite and indexed in <code>rag.index</code>.
        </p>
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.docx"
          multiple
          hidden
          onChange={(event) => handleFiles(event.target.files)}
        />
        <div className="button-row">
          <button
            type="button"
            className="btn btn-primary"
            disabled={busy}
            onClick={() => fileInputRef.current?.click()}
          >
            <Upload size={14} /> Upload PDF / Word
          </button>
          <button type="button" className="btn" disabled={busy} onClick={handleRebuild}>
            <RefreshCw size={14} /> Rebuild index
          </button>
        </div>
        {statusMsg && (
          <div className={`status-banner ${statusMsg.startsWith("Error") ? "error" : ""}`}>
            {statusMsg}
          </div>
        )}
      </section>

      <p className="drawer-hint">
        Check documents to restrict RAG retrieval to specific files, or leave all unchecked to
        let the Supervisor Router search every uploaded document when relevant.
      </p>

      <div className="doc-list">
        {documents.length === 0 ? (
          <div className="empty-card">
            No documents uploaded yet. The chatbot runs in normal conversational memory mode
            until you add a PDF or Word file.
          </div>
        ) : (
          documents.map((doc) => {
            const checked = selectedDocIds.includes(doc.id);
            return (
              <div className="doc-row" key={doc.id}>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => onToggleDoc(doc.id)}
                  />
                  <span className="doc-row-main">
                    <span className="doc-name">{doc.filename}</span>
                    <span className="doc-meta">
                      <span className="meta-chip accent">
                        {doc.file_type.toUpperCase()}
                      </span>
                      <span className="meta-chip">{doc.chunk_count} chunks</span>
                    </span>
                  </span>
                </label>
                <button
                  type="button"
                  className="btn btn-danger btn-icon"
                  disabled={busy}
                  onClick={() => handleDelete(doc.id)}
                  title="Delete document"
                  aria-label={`Delete ${doc.filename}`}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            );
          })
        )}
      </div>
    </DrawerShell>
  );
}
