import React, { useEffect, useState } from "react";
import { Brain, FileText, MessageSquare, Plus, Search, Trash2 } from "lucide-react";
import { groupConversations } from "../lib/format";
import ThemeToggle from "./ThemeToggle";

export default function Sidebar({
  conversations,
  activeConvId,
  onSelectConversation,
  onNewChat,
  onDeleteConversation,
  documentsCount,
  memoryCount,
  health,
  onOpenDocs,
  onOpenMemories,
  theme,
  onToggleTheme,
  open,
  onClose,
}) {
  const [query, setQuery] = useState("");
  const [isMobile, setIsMobile] = useState(
    () => typeof window !== "undefined" && window.matchMedia("(max-width: 820px)").matches
  );

  useEffect(() => {
    const media = window.matchMedia("(max-width: 820px)");
    const handleChange = () => setIsMobile(media.matches);
    media.addEventListener("change", handleChange);
    return () => media.removeEventListener("change", handleChange);
  }, []);

  const groups = groupConversations(conversations, query);
  const showEmpty = groups.length === 0;

  return (
    <>
      {open && <div className="sidebar-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside
        className={`sidebar ${open ? "sidebar-open" : ""}`}
        aria-label="Chat history"
        inert={isMobile && !open ? true : undefined}
      >
        <div className="sidebar-brand">
          <div className="brand-mark">
            <img src="/logo.webp" alt="" />
          </div>
          <div>
            <span className="brand-name">ChittiRobo</span>
            <span className="brand-sub">memory + retrieval</span>
          </div>
        </div>

        <button className="new-chat-btn" onClick={onNewChat}>
          <span>
            <Plus size={15} /> New chat
          </span>
        </button>

        <div className="chat-search">
          <Search size={14} />
          <input
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search chats"
            aria-label="Search chats"
          />
        </div>

        <div className="sidebar-section">
          <span>Chats</span>
          <span className="sidebar-section-count">{conversations.length}</span>
        </div>

        <div className="chat-list">
          {showEmpty ? (
            <div className="chat-empty">
              {query
                ? "No chats match that search."
                : "No chats yet. Your first question becomes the title."}
            </div>
          ) : (
            groups.map(([label, items]) => (
              <div className="chat-group" key={label}>
                <div className="chat-group-label">{label}</div>
                {items.map((conversation) => (
                  <div
                    className={`chat-item ${
                      conversation.id === activeConvId ? "active" : ""
                    }`}
                    key={conversation.id}
                  >
                    <button
                      type="button"
                      className="chat-select"
                      onClick={() => {
                        onSelectConversation(conversation.id);
                        onClose?.();
                      }}
                      title={conversation.title}
                    >
                      <MessageSquare size={14} />
                      <span className="chat-title">{conversation.title}</span>
                    </button>
                    <button
                      type="button"
                      className="chat-delete"
                      title="Delete chat"
                      aria-label={`Delete ${conversation.title}`}
                      onClick={(event) => {
                        event.stopPropagation();
                        onDeleteConversation(conversation.id);
                      }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))}
              </div>
            ))
          )}
        </div>

        <div className="sidebar-footer">
          <button
            className="utility-row"
            onClick={() => {
              onOpenDocs();
              onClose?.();
            }}
          >
            <span className="utility-left">
              <FileText size={14} /> Documents
            </span>
            <span className="utility-count">{documentsCount}</span>
          </button>
          <button
            className="utility-row"
            onClick={() => {
              onOpenMemories();
              onClose?.();
            }}
          >
            <span className="utility-left">
              <Brain size={14} /> Memories
            </span>
            <span className="utility-count">{memoryCount}</span>
          </button>
          <ThemeToggle theme={theme} onToggle={onToggleTheme} />
          {health && (
            <div className="health-note">
              <span>{memoryCount} memories</span>
              <span>{documentsCount} docs</span>
              <span>{health.llm?.configured_count ?? 0} models</span>
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
