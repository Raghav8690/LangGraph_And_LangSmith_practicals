import React, { useEffect, useState } from "react";
import { Brain, Edit3, History, RefreshCw, Search, Trash2 } from "lucide-react";
import {
  deleteMemory,
  fetchMemories,
  fetchMemory,
  patchMemory,
  rebuildMemoryIndex,
  searchMemories,
} from "../api";
import DrawerShell from "./DrawerShell";

const CATEGORIES = [
  "",
  "profile",
  "preference",
  "project",
  "technical",
  "goal",
  "decision",
  "episodic",
];

export default function MemoryDrawer({ open, onClose, onMemoryCountChange }) {
  const [memories, setMemories] = useState([]);
  const [category, setCategory] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [editingId, setEditingId] = useState(null);
  const [editValue, setEditValue] = useState("");
  const [editText, setEditText] = useState("");
  const [statusMsg, setStatusMsg] = useState("");
  const [busy, setBusy] = useState(false);
  const [historyById, setHistoryById] = useState({});
  const [expandedHistoryId, setExpandedHistoryId] = useState(null);

  async function loadMemories(cat = category) {
    try {
      const rows = await fetchMemories(cat);
      setMemories(rows);
      if (!cat) onMemoryCountChange?.(rows.length);
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    }
  }

  useEffect(() => {
    if (open) {
      setSearchQuery("");
      loadMemories(category);
    }
  }, [open, category]);

  if (!open) return null;

  async function handleSearch(event) {
    event.preventDefault();
    if (!searchQuery.trim()) {
      await loadMemories(category);
      return;
    }
    setBusy(true);
    try {
      const res = await searchMemories(searchQuery.trim(), 8);
      setMemories(res.results || []);
      setStatusMsg(`Semantic search returned ${(res.results || []).length} memory match(es).`);
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveEdit(memoryId) {
    setBusy(true);
    try {
      await patchMemory(memoryId, {
        memory_value: editValue,
        memory_text: editText,
      });
      setEditingId(null);
      setStatusMsg("Memory updated and FAISS memory.index rebuilt.");
      setHistoryById((prev) => {
        const next = { ...prev };
        delete next[memoryId];
        return next;
      });
      await loadMemories(category);
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(memoryId) {
    setBusy(true);
    try {
      await deleteMemory(memoryId);
      setStatusMsg("Memory deleted and FAISS memory.index rebuilt.");
      setHistoryById((prev) => {
        const next = { ...prev };
        delete next[memoryId];
        return next;
      });
      if (expandedHistoryId === memoryId) setExpandedHistoryId(null);
      await loadMemories(category);
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleRebuild() {
    setBusy(true);
    try {
      const res = await rebuildMemoryIndex();
      setStatusMsg(`Rebuilt memory.index (${res.indexed_vectors} active vectors).`);
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function toggleHistory(memoryId) {
    if (expandedHistoryId === memoryId) {
      setExpandedHistoryId(null);
      return;
    }
    setExpandedHistoryId(memoryId);
    if (historyById[memoryId]) return;
    try {
      const detail = await fetchMemory(memoryId);
      setHistoryById((prev) => ({ ...prev, [memoryId]: detail.history || [] }));
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    }
  }

  return (
    <DrawerShell open={open} onClose={onClose} title="Memory" icon={<Brain size={18} />}>
      <form className="search-form" onSubmit={handleSearch}>
        <div className="search-field">
          <Search size={14} />
          <input
            className="input"
            placeholder="Semantic search memories..."
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            aria-label="Semantic search memories"
          />
        </div>
        <button className="btn btn-primary" type="submit" disabled={busy}>
          <Search size={13} /> Search
        </button>
      </form>

      <div className="filter-row">
        {CATEGORIES.map((cat) => (
          <button
            type="button"
            key={cat || "all"}
            className={`filter-chip ${category === cat ? "active" : ""}`}
            onClick={() => {
              setSearchQuery("");
              setCategory(cat);
            }}
          >
            {cat || "all"}
          </button>
        ))}
        <button
          type="button"
          className="btn filter-rebuild"
          disabled={busy}
          onClick={handleRebuild}
        >
          <RefreshCw size={12} /> Rebuild index
        </button>
      </div>

      {statusMsg && (
        <div className={`status-banner ${statusMsg.startsWith("Error") ? "error" : ""}`}>
          {statusMsg}
        </div>
      )}

      <div className="memory-list">
        {memories.length === 0 ? (
          <div className="empty-card">
            No active memories found. Share facts about your projects, preferences, or goals in
            chat and they will be extracted automatically across sessions.
          </div>
        ) : (
          memories.map((memory) => {
            const isEditing = editingId === memory.id;
            return (
              <div className="memory-card" key={memory.id}>
                <div className="memory-head">
                  <div className="memory-tags">
                    <span className="meta-chip accent">{memory.category}</span>
                    {memory.entity && <span className="meta-chip">{memory.entity}</span>}
                    <span className="meta-chip">{memory.memory_key}</span>
                    {memory.score !== undefined && (
                      <span className="meta-chip green">score {memory.score}</span>
                    )}
                  </div>
                  <div className="memory-actions">
                    <button
                      type="button"
                      className="btn btn-icon"
                      onClick={() => toggleHistory(memory.id)}
                      title="View change history"
                      aria-label="View change history"
                    >
                      <History size={12} />
                    </button>
                    <button
                      type="button"
                      className="btn btn-icon"
                      onClick={() => {
                        setEditingId(memory.id);
                        setEditValue(memory.memory_value);
                        setEditText(memory.memory_text);
                      }}
                      title="Edit memory"
                      aria-label="Edit memory"
                    >
                      <Edit3 size={12} />
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger btn-icon"
                      disabled={busy}
                      onClick={() => handleDelete(memory.id)}
                      title="Delete memory"
                      aria-label="Delete memory"
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                </div>

                {isEditing ? (
                  <div className="memory-edit">
                    <input
                      className="input"
                      value={editValue}
                      onChange={(event) => setEditValue(event.target.value)}
                      placeholder="Memory value"
                      aria-label="Memory value"
                    />
                    <textarea
                      className="input"
                      rows={2}
                      value={editText}
                      onChange={(event) => setEditText(event.target.value)}
                      placeholder="Natural language memory_text"
                      aria-label="Memory text"
                    />
                    <div className="button-row">
                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={busy}
                        onClick={() => handleSaveEdit(memory.id)}
                      >
                        Save
                      </button>
                      <button
                        type="button"
                        className="btn"
                        onClick={() => setEditingId(null)}
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="memory-text">{memory.memory_text}</div>
                    <div className="memory-sub">
                      Value: {memory.memory_value} · Confidence:{" "}
                      {Number(memory.confidence).toFixed(2)}
                    </div>
                  </>
                )}

                {expandedHistoryId === memory.id && (
                  <div className="memory-history">
                    <strong>Change history</strong>
                    {(historyById[memory.id] || []).length === 0 ? (
                      <div className="memory-sub">No changes recorded yet.</div>
                    ) : (
                      <ul>
                        {historyById[memory.id].map((entry) => (
                          <li key={entry.id}>
                            <span className="history-old">{entry.old_value}</span>
                            {" → "}
                            <span className="history-new">{entry.new_value}</span>
                            <span className="history-meta">
                              {" "}
                              · {new Date(entry.changed_at).toLocaleString()}
                              {entry.reason ? ` · ${entry.reason}` : ""}
                            </span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </DrawerShell>
  );
}
