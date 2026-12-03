const PROVIDER_NAMES = {
  openrouter: "OpenRouter",
  groq: "Groq",
  gemini: "Gemini",
  openai: "OpenAI",
  anthropic: "Anthropic",
  azure: "Azure",
  ollama: "Ollama",
};

export function providerName(provider) {
  return PROVIDER_NAMES[provider] || provider;
}

export function modelDisplayName(label) {
  if (!label) return "Auto";
  const [provider, ...rest] = label.split(":");
  const model = rest.join(":");
  return `${providerName(provider)} · ${model}`;
}

export function modelShortName(label) {
  if (!label) return "Auto";
  const model = label.includes(":") ? label.slice(label.indexOf(":") + 1) : label;
  return model.split("/").pop();
}

export function groupConversations(conversations, query = "") {
  const needle = query.trim().toLowerCase();
  const filtered = needle
    ? conversations.filter((c) => (c.title || "").toLowerCase().includes(needle))
    : conversations;

  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const sevenDaysAgo = new Date(startOfToday);
  sevenDaysAgo.setDate(startOfToday.getDate() - 7);

  const groups = [
    ["Today", []],
    ["Previous 7 days", []],
    ["Earlier", []],
  ];

  for (const conversation of filtered) {
    const date = new Date(conversation.updated_at || conversation.created_at || 0);
    if (date >= startOfToday) groups[0][1].push(conversation);
    else if (date >= sevenDaysAgo) groups[1][1].push(conversation);
    else groups[2][1].push(conversation);
  }

  return groups.filter(([, items]) => items.length > 0);
}
