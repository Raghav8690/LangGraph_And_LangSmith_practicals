import React, { useEffect, useRef, useState } from "react";
import { Brain, FileText, Menu, MessageSquare } from "lucide-react";
import {
  clearLlmPreference,
  deleteConversation,
  deleteImage,
  fetchConversations,
  fetchDocuments,
  fetchHealth,
  fetchLlmModels,
  fetchMemories,
  fetchMessages,
  setLlmPreference,
  stopStream,
  streamChat,
  uploadDocuments,
  uploadImages,
} from "./api";
import ChatMessage from "./components/ChatMessage";
import Composer from "./components/Composer";
import DocumentsDrawer from "./components/DocumentsDrawer";
import MemoryDrawer from "./components/MemoryDrawer";
import Sidebar from "./components/Sidebar";

export default function App() {
  const [conversations, setConversations] = useState([]);
  const [activeConvId, setActiveConvId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [attachedImages, setAttachedImages] = useState([]);
  const [memoryCount, setMemoryCount] = useState(0);
  const [health, setHealth] = useState(null);
  const [llmModels, setLlmModels] = useState([]);
  const [preferredModel, setPreferredModel] = useState("");

  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [imageBusy, setImageBusy] = useState(false);
  const [liveStatus, setLiveStatus] = useState("");
  const [bannerMsg, setBannerMsg] = useState("");

  const [docsOpen, setDocsOpen] = useState(false);
  const [memoryOpen, setMemoryOpen] = useState(false);
  const [expandedMsgId, setExpandedMsgId] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [theme, setTheme] = useState(() => {
    if (typeof document === "undefined") return "light";
    return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  });

  const scrollRef = useRef(null);
  const streamIdRef = useRef(null);
  const abortRef = useRef(null);

  async function refreshSidebarData() {
    try {
      const [convs, docs, mems, h, llm] = await Promise.all([
        fetchConversations(),
        fetchDocuments(),
        fetchMemories(),
        fetchHealth(),
        fetchLlmModels(),
      ]);
      setConversations(convs);
      setDocuments(docs);
      setMemoryCount(mems.length);
      setHealth(h);
      setLlmModels(llm.models || []);
      setPreferredModel(llm.preferred_provider || "");
    } catch (err) {
      setBannerMsg(`Connection warning: ${err.message}`);
    }
  }

  useEffect(() => {
    refreshSidebarData();
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, liveStatus]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("chittirobo-theme", theme);
    } catch (err) {
      // Storage can be unavailable in private browsing; theme still applies.
    }
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", theme === "dark" ? "#131310" : "#f3efe6");
  }, [theme]);

  async function handleSelectConversation(convId) {
    setActiveConvId(convId);
    setBannerMsg("");
    setSidebarOpen(false);
    try {
      const rows = await fetchMessages(convId);
      setMessages(rows);
    } catch (err) {
      setBannerMsg(`Error loading conversation: ${err.message}`);
    }
  }

  function handleNewChat() {
    setActiveConvId(null);
    setMessages([]);
    setAttachedImages([]);
    setBannerMsg("");
    setLiveStatus("");
    setSidebarOpen(false);
  }

  async function handleDeleteConversation(convId) {
    try {
      await deleteConversation(convId);
      if (activeConvId === convId) handleNewChat();
      await refreshSidebarData();
    } catch (err) {
      setBannerMsg(`Error: ${err.message}`);
    }
  }

  function toggleSelectedDoc(docId) {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  }

  async function handleQuickUpload(fileList) {
    if (!fileList || fileList.length === 0) return;
    setUploading(true);
    setBannerMsg("Uploading & indexing document(s) into RAG FAISS pipeline...");
    try {
      const uploaded = await uploadDocuments(Array.from(fileList));
      setSelectedDocIds((prev) => [...new Set([...prev, ...uploaded.map((d) => d.id)])]);
      setBannerMsg(
        `Ingested ${uploaded.map((d) => `${d.filename} (${d.chunk_count} chunks)`).join(", ")}`
      );
      await refreshSidebarData();
    } catch (err) {
      setBannerMsg(`Upload failed: ${err.message}`);
    } finally {
      setUploading(false);
    }
  }

  async function handleImageUpload(fileList) {
    if (!fileList || fileList.length === 0) return;
    const room = 5 - attachedImages.length;
    if (room <= 0) {
      setBannerMsg("You can attach at most 5 images per message.");
      return;
    }
    const chosen = Array.from(fileList).slice(0, room);
    setImageBusy(true);
    setBannerMsg("Reading text from image(s) with Windows OCR...");
    try {
      const result = await uploadImages(chosen);
      setAttachedImages((prev) => [...prev, ...result.images]);
      const empty = result.images.filter((image) => !image.char_count).length;
      setBannerMsg(
        empty
          ? `Read ${result.total_chars} characters; ${empty} image(s) had no readable text.`
          : `Read ${result.total_chars} characters from ${result.images.length} image(s).`
      );
    } catch (err) {
      setBannerMsg(`Image OCR failed: ${err.message}`);
    } finally {
      setImageBusy(false);
    }
  }

  async function handleRemoveImage(imageId) {
    setAttachedImages((prev) => prev.filter((image) => image.id !== imageId));
    try {
      await deleteImage(imageId);
    } catch (err) {
      // The cache is ephemeral; a failed delete is harmless.
    }
  }

  async function handleModelChange(label) {
    setBannerMsg("");
    try {
      const status = label ? await setLlmPreference(label) : await clearLlmPreference();
      setPreferredModel(status.preferred_provider || "");
      setLlmModels(status.models || []);
      setHealth((prev) => (prev ? { ...prev, llm: { ...prev.llm, ...status } } : prev));
      setBannerMsg(label ? `Model set to ${label}` : "Model selection set to auto fallback");
    } catch (err) {
      setBannerMsg(`Error: ${err.message}`);
    }
  }

  async function handleStop() {
    if (!streaming || stopping) return;
    setStopping(true);
    setLiveStatus("Stopping generation...");
    const streamId = streamIdRef.current;
    if (!streamId) {
      abortRef.current?.abort();
      return;
    }
    try {
      await stopStream(streamId);
    } catch (err) {
      abortRef.current?.abort();
      setBannerMsg(`Stop failed: ${err.message}`);
    }
  }

  async function sendMessage(textOverride = null) {
    const promptText = (textOverride ?? input).trim();
    if (!promptText || streaming) return;

    const imagesForTurn = attachedImages;
    if (!textOverride) setInput("");
    setAttachedImages([]);
    setBannerMsg("");
    setStreaming(true);
    setStopping(false);
    setLiveStatus(
      imagesForTurn.length
        ? "Image OCR Agent reading attached image(s)..."
        : "Supervisor Router analyzing query..."
    );

    const controller = new AbortController();
    abortRef.current = controller;
    streamIdRef.current = null;

    const tempUserId = `temp-user-${Date.now()}`;
    const tempAssistantId = `temp-assistant-${Date.now()}`;

    setMessages((prev) => [
      ...prev,
      {
        id: tempUserId,
        role: "user",
        content: promptText,
        metadata: imagesForTurn.length
          ? {
              attached_images: imagesForTurn,
              ocr_chars: imagesForTurn.reduce((sum, image) => sum + image.char_count, 0),
            }
          : undefined,
      },
      {
        id: tempAssistantId,
        role: "assistant",
        content: "",
        metadata: {
          use_rag: false,
          rag_grounded: false,
          retrieved_memories: [],
          retrieved_chunks: [],
          saved_memories: [],
          updated_memories: [],
          fallback_events: [],
          agent_trace: [],
          ocr_images: [],
          ocr_chars: 0,
        },
      },
    ]);

    let resolvedConvId = activeConvId;

    try {
      await streamChat(
        {
          message: promptText,
          conversationId: activeConvId,
          documentIds: selectedDocIds,
          imageIds: imagesForTurn.map((image) => image.id),
        },
        (eventName, data) => {
          if (eventName === "conversation") {
            resolvedConvId = data.conversation_id;
            streamIdRef.current = data.stream_id || null;
            setActiveConvId(data.conversation_id);
          } else if (eventName === "agent_update") {
            if (data.node === "supervisor_router") {
              setLiveStatus("Supervisor routed -> running retrieval subgraphs...");
            } else if (data.node === "memory_retrieval_agent") {
              setLiveStatus("Memory Agent searched memory.index...");
            } else if (data.node === "rag_retrieval_agent") {
              setLiveStatus("RAG Agent searched rag.index...");
            } else if (data.node === "ocr_context_agent") {
              setLiveStatus("Image OCR Agent read attached image(s)...");
            } else if (data.node === "build_ocr_prompt") {
              setLiveStatus("OCR Context Builder assembled prompt -> streaming answer...");
            } else if (data.node === "build_prompt") {
              setLiveStatus("Context Builder assembled prompt -> streaming answer...");
            }
          } else if (eventName === "context") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      metadata: {
                        ...m.metadata,
                        use_rag: data.use_rag,
                        rag_grounded:
                          data.rag_grounded ??
                          Boolean(data.use_rag && (data.retrieved_chunks || []).length > 0),
                        route_reason: data.route_reason,
                        retrieved_memories: data.retrieved_memories || [],
                        retrieved_chunks: data.retrieved_chunks || [],
                        ocr_images: data.ocr_images || [],
                        ocr_chars: data.ocr_chars || 0,
                        ocr_summarized: data.ocr_summarized ?? false,
                      },
                    }
                  : m
              )
            );
          } else if (eventName === "provider") {
            setLiveStatus(`Streaming via ${data.provider}...`);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? { ...m, metadata: { ...m.metadata, provider_used: data.provider } }
                  : m
              )
            );
          } else if (eventName === "fallback") {
            setLiveStatus(
              `Rate limit/error on ${data.failed_provider} -> switching to ${data.next_provider}...`
            );
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      metadata: {
                        ...m.metadata,
                        fallback_events: [...(m.metadata?.fallback_events || []), data],
                      },
                    }
                  : m
              )
            );
          } else if (eventName === "reset_stream") {
            setMessages((prev) =>
              prev.map((m) => (m.id === tempAssistantId ? { ...m, content: "" } : m))
            );
          } else if (eventName === "token") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId ? { ...m, content: m.content + (data.text || "") } : m
              )
            );
          } else if (eventName === "memory_saved") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      metadata: {
                        ...m.metadata,
                        saved_memories: data.saved_memories || [],
                        updated_memories: data.updated_memories || [],
                      },
                    }
                  : m
              )
            );
          } else if (eventName === "stopped") {
            setLiveStatus("Generation stopped.");
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? { ...m, metadata: { ...m.metadata, stopped: true } }
                  : m
              )
            );
          } else if (eventName === "done") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      id: data.assistant_message_id || m.id,
                      metadata: {
                        ...m.metadata,
                        provider_used: data.provider_used,
                        rag_grounded: data.rag_grounded ?? m.metadata?.rag_grounded ?? false,
                        stopped: data.stopped ?? m.metadata?.stopped ?? false,
                        fallback_events:
                          data.fallback_events || m.metadata?.fallback_events || [],
                        agent_trace: data.agent_trace || [],
                      },
                    }
                  : m
              )
            );
          } else if (eventName === "error") {
            setBannerMsg(`Error: ${data.detail || "Generation failed"}`);
          }
        },
        { signal: controller.signal }
      );
    } catch (err) {
      if (err.name === "AbortError") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === tempAssistantId
              ? { ...m, metadata: { ...m.metadata, stopped: true } }
              : m
          )
        );
      } else {
        setBannerMsg(`Error: ${err.message}`);
      }
    } finally {
      streamIdRef.current = null;
      abortRef.current = null;
      setStopping(false);
      setStreaming(false);
      setLiveStatus("");
      await refreshSidebarData();
      if (resolvedConvId) setActiveConvId(resolvedConvId);
    }
  }

  function toggleTheme() {
    setTheme((current) => (current === "dark" ? "light" : "dark"));
  }

  const activeConversation = conversations.find((conversation) => conversation.id === activeConvId);
  const selectedDocs = documents.filter((document) => selectedDocIds.includes(document.id));

  return (
    <div className="app-shell">
      <Sidebar
        conversations={conversations}
        activeConvId={activeConvId}
        onSelectConversation={handleSelectConversation}
        onNewChat={handleNewChat}
        onDeleteConversation={handleDeleteConversation}
        documentsCount={documents.length}
        memoryCount={memoryCount}
        health={health}
        onOpenDocs={() => setDocsOpen(true)}
        onOpenMemories={() => setMemoryOpen(true)}
        theme={theme}
        onToggleTheme={toggleTheme}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="main-area">
        <header className="topbar">
          <button
            type="button"
            className="menu-button"
            onClick={() => setSidebarOpen(true)}
            aria-label="Open chat history"
          >
            <Menu size={17} />
          </button>
          <div className="topbar-title">
            {activeConversation ? activeConversation.title : "New chat"}
          </div>
          <div className="topbar-spacer" />
          {health?.llm?.active_provider && (
            <span className="topbar-meta" title="Active provider">
              <span className="status-dot" />
              {health.llm.active_provider}
            </span>
          )}
        </header>

        <div className="messages-scroll">
          {messages.length === 0 ? (
            <div className="empty-state">
              <div className="empty-hero">
                <div className="empty-intro">
                  <span className="empty-eyebrow">Memory + retrieval workspace</span>
                  <h1 className="empty-title">
                    Ask, remember,
                    <br />
                    <em>retrieve.</em>
                  </h1>
                  <p className="empty-copy">
                    Ask anything with persistent cross-session memory, or upload a PDF or Word
                    document to ground answers in your own sources. ChittiRobo keeps ordinary chat
                    and document retrieval on separate indexes.
                  </p>
                </div>

                <figure className="empty-portrait">
                  <video
                    className="empty-portrait-media"
                    src="/chittirobo-dancer.webm"
                    poster="/chittirobo-dancer-poster.webp"
                    autoPlay
                    muted
                    loop
                    playsInline
                    preload="metadata"
                    aria-label="ChittiRobo dancing"
                    tabIndex={-1}
                  />
                  <figcaption>ChittiRobo / local workspace</figcaption>
                </figure>
              </div>

              <div className="suggestion-grid">
                <button
                  type="button"
                  className="suggestion-card"
                  onClick={() =>
                    sendMessage(
                      "I am building an AI project called PulseDoc with FastAPI and React."
                    )
                  }
                >
                  <span className="suggestion-icon">
                    <Brain size={15} />
                  </span>
                  <span className="suggestion-title">Test long-term memory</span>
                  <span className="suggestion-copy">
                    Share project details and verify cross-session recall.
                  </span>
                </button>
                <button
                  type="button"
                  className="suggestion-card"
                  onClick={() => setDocsOpen(true)}
                >
                  <span className="suggestion-icon">
                    <FileText size={15} />
                  </span>
                  <span className="suggestion-title">Upload a document</span>
                  <span className="suggestion-copy">
                    Index a PDF or Word file into the RAG pipeline.
                  </span>
                </button>
                <button
                  type="button"
                  className="suggestion-card"
                  onClick={() => sendMessage("What do you remember about my project so far?")}
                >
                  <span className="suggestion-icon">
                    <MessageSquare size={15} />
                  </span>
                  <span className="suggestion-title">Recall your setup</span>
                  <span className="suggestion-copy">
                    Ask what the assistant remembers about your stack and goals.
                  </span>
                </button>
              </div>
            </div>
          ) : (
            <div className="messages-inner">
              {messages.map((msg) => (
                <ChatMessage
                  key={msg.id}
                  msg={msg}
                  streaming={streaming}
                  isExpanded={expandedMsgId === msg.id}
                  onToggleExpand={(id) =>
                    setExpandedMsgId((current) => (current === id ? null : id))
                  }
                />
              ))}
              <div ref={scrollRef} />
            </div>
          )}
        </div>

        <Composer
          input={input}
          setInput={setInput}
          onSend={() => sendMessage()}
          streaming={streaming}
          stopping={stopping}
          onStop={handleStop}
          uploading={uploading}
          onUpload={handleQuickUpload}
          selectedDocs={selectedDocs}
          onRemoveDoc={toggleSelectedDoc}
          attachedImages={attachedImages}
          imageBusy={imageBusy}
          onImageUpload={handleImageUpload}
          onRemoveImage={handleRemoveImage}
          models={llmModels}
          preferredModel={preferredModel}
          onModelChange={handleModelChange}
          liveStatus={liveStatus}
          bannerMsg={bannerMsg}
        />
      </main>

      <DocumentsDrawer
        open={docsOpen}
        onClose={() => setDocsOpen(false)}
        documents={documents}
        selectedDocIds={selectedDocIds}
        onToggleDoc={toggleSelectedDoc}
        onRefresh={refreshSidebarData}
      />

      <MemoryDrawer
        open={memoryOpen}
        onClose={() => setMemoryOpen(false)}
        onMemoryCountChange={setMemoryCount}
      />
    </div>
  );
}
