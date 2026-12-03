const JSON_HEADERS = { "Content-Type": "application/json" };

export async function fetchHealth() {
  const res = await fetch("/health");
  if (!res.ok) throw new Error("Failed to fetch health");
  return res.json();
}

export async function fetchLlmModels() {
  const res = await fetch("/settings/llm");
  if (!res.ok) throw new Error("Failed to fetch LLM models");
  return res.json();
}

export async function setLlmPreference(label) {
  const res = await fetch("/settings/llm", {
    method: "PUT",
    headers: JSON_HEADERS,
    body: JSON.stringify({ label }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Failed to set model");
  }
  return res.json();
}

export async function clearLlmPreference() {
  const res = await fetch("/settings/llm", { method: "DELETE" });
  if (!res.ok) throw new Error("Failed to clear model preference");
  return res.json();
}

export async function fetchConversations() {
  const res = await fetch("/conversations");
  if (!res.ok) throw new Error("Failed to fetch conversations");
  return res.json();
}

export async function fetchMessages(conversationId) {
  const res = await fetch(`/conversations/${conversationId}/messages`);
  if (!res.ok) throw new Error("Failed to fetch messages");
  return res.json();
}

export async function deleteConversation(conversationId) {
  const res = await fetch(`/conversations/${conversationId}`, { method: "DELETE" });
  if (!res.ok) throw new Error("Failed to delete conversation");
  return res.json();
}

export async function fetchDocuments() {
  const res = await fetch("/documents");
  if (!res.ok) throw new Error("Failed to fetch documents");
  return res.json();
}

export async function uploadDocuments(files) {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  const res = await fetch("/documents/upload", {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Upload failed");
  }
  return res.json();
}

export async function deleteDocument(documentId) {
  const res = await fetch(`/documents/${documentId}`, { method: "DELETE" });
  if (!res.ok) throw new Error("Failed to delete document");
  return res.json();
}

export async function uploadImages(files) {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  const res = await fetch("/images/ocr", {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Image OCR failed");
  }
  return res.json();
}

export async function deleteImage(imageId) {
  const res = await fetch(`/images/${imageId}`, { method: "DELETE" });
  if (!res.ok) return null;
  return res.json();
}

export async function rebuildRagIndex() {
  const res = await fetch("/documents/rebuild-index", { method: "POST" });
  if (!res.ok) throw new Error("Failed to rebuild RAG index");
  return res.json();
}

export async function fetchMemories(category = "") {
  const qs = category ? `?category=${encodeURIComponent(category)}` : "";
  const res = await fetch(`/memories${qs}`);
  if (!res.ok) throw new Error("Failed to fetch memories");
  return res.json();
}

export async function fetchMemory(memoryId) {
  const res = await fetch(`/memories/${memoryId}`);
  if (!res.ok) throw new Error("Failed to fetch memory");
  return res.json();
}

export async function searchMemories(query, topK = 5) {
  const res = await fetch("/memories/search", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({ query, top_k: topK }),
  });
  if (!res.ok) throw new Error("Failed to search memories");
  return res.json();
}

export async function patchMemory(memoryId, payload) {
  const res = await fetch(`/memories/${memoryId}`, {
    method: "PATCH",
    headers: JSON_HEADERS,
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error("Failed to update memory");
  return res.json();
}

export async function deleteMemory(memoryId) {
  const res = await fetch(`/memories/${memoryId}`, { method: "DELETE" });
  if (!res.ok) throw new Error("Failed to delete memory");
  return res.json();
}

export async function rebuildMemoryIndex() {
  const res = await fetch("/memories/rebuild-index", { method: "POST" });
  if (!res.ok) throw new Error("Failed to rebuild memory index");
  return res.json();
}

/**
 * Stream chat via SSE (/chat/stream) and dispatch typed events to handlers.
 */
export async function streamChat(
  { message, conversationId, documentIds, imageIds },
  onEvent,
  options = {}
) {
  const res = await fetch("/chat/stream", {
    method: "POST",
    headers: JSON_HEADERS,
    body: JSON.stringify({
      message,
      conversation_id: conversationId || null,
      document_ids: documentIds || [],
      image_ids: imageIds || [],
    }),
    signal: options.signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Chat stream request failed");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";

    for (const frame of frames) {
      if (!frame.trim()) continue;
      let eventName = "message";
      let dataLine = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLine += line.slice(5).trim();
        }
      }
      if (!dataLine) continue;
      try {
        onEvent(eventName, JSON.parse(dataLine));
      } catch {
        onEvent(eventName, { raw: dataLine });
      }
    }
  }
}

export async function stopStream(streamId) {
  const res = await fetch(`/chat/stream/${streamId}/stop`, { method: "POST" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Failed to stop generation");
  }
  return res.json();
}
