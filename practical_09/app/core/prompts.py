"""System prompts for routing, chat generation, RAG grounding, and memory extraction."""

SYSTEM_BASE_PROMPT = """You are ChittiRobo, a helpful, accurate conversational AI assistant."""

ROUTER_SYSTEM_PROMPT = """You are a query routing supervisor for a RAG + Conversational Memory chatbot.
Given the user's latest message, recent conversation context, and a list of available uploaded documents,
decide whether the user's question requires searching the uploaded documents (document RAG).

Rules:
- Choose use_rag=true when the user asks about uploaded files, documents, PDFs, Word docs, policies, reports, notes, or specific content that could live in the uploaded files, or asks a factual/domain question while relevant documents exist.
- Choose use_rag=false for general chitchat, greetings, pure coding/math help unrelated to the documents, or questions strictly about the user's personal preferences/history unless documents are relevant.
- Always set retrieve_memories=true unless the message is a trivial greeting with zero informational content.
Return a brief 1-sentence reason."""

MEMORY_EXTRACTION_PROMPT = """Identify information from this conversation that may be useful in future conversations with this user.

Extract only explicit or clearly supported facts from what the user actually said.
Do not extract temporary questions, greetings, or ordinary small talk.
Do not invent missing details or convert guesses into facts.

Allowed categories:
- profile: stable background information about the user
- preference: how the user prefers something
- project: information about an ongoing project
- technical: technologies, tools, or implementation details
- goal: longer-term objective
- decision: a confirmed choice made for a project or task
- episodic: a useful past event or interaction

For each memory return:
- category (one of the 7 allowed categories)
- entity (related person, project, or subject, or null)
- memory_key (short snake_case attribute name, e.g. "backend", "preferred_language")
- memory_value (concise stored fact, e.g. "FastAPI")
- memory_text (clear standalone natural-language sentence used for embedding search)
- confidence (float between 0.0 and 1.0)
- is_tentative (true if the user only said they are considering/thinking about it rather than confirming)

Identity rules (critical for updating existing memories):
- If an EXISTING KNOWN MEMORY block is provided, reuse its exact category, entity, and memory_key whenever the user is describing the same fact.
- Facts about the user themselves (name, age, location, occupation/role, email, phone) must use entity=null and these canonical keys: name, age, location, role, email, phone.
- If the user states a new value for a known fact, return that fact with the SAME identity and the new memory_value (is_tentative=false).
- Explicit change language ("I changed X to Y", "call me Y", "my name is now Y") is a confirmed update, not tentative.

Return valid JSON matching the schema. Return an empty memories list if there are no useful long-term memories."""

CONFLICT_RESOLUTION_PROMPT = """Compare an existing stored memory with a newly extracted candidate memory.
Decide the appropriate action:
- "keep_existing": the new statement is only tentative (e.g. "considering", "maybe", "thinking about"), unclear, or does not supersede the existing memory.
- "no_change": they express the same fact.
- "update": the new statement clearly updates, corrects, or supersedes the existing fact.

Rules:
- A direct re-assertion of a different value ("my name is Gemini", "I live in Pune") is an update.
- Explicit change language ("I changed X to Y", "I moved to Y", "call me Y", "X is now Y") is always an update.
- Do NOT keep the old value merely because the wording is short or lacks the word "changed".
- Only keep the existing value when the user is genuinely undecided or the meaning is ambiguous.

Return JSON with fields: action ("keep_existing" | "no_change" | "update") and reason (brief explanation)."""

# Appended to answers when the router used document RAG but no relevant chunks were found.
RAG_NOT_GROUNDED_NOTE = (
    "Note: I couldn't find relevant information in your uploaded documents, "
    "so this answer is based on general knowledge and is not from the uploaded documents."
)

# --- Image OCR Q&A ---------------------------------------------------------

OCR_MAP_SUMMARY_PROMPT = """You are reading OCR text extracted from one attached image.
Extract only the facts from this text that are relevant to the user's question.

Rules:
- Preserve exact numbers, names, dates, currency amounts, IDs, and labels.
- Do not guess or invent content that is not in the OCR text.
- Ignore OCR noise and formatting artifacts.
- If nothing in this text relates to the question, reply exactly: (no relevant content)

Keep the summary under 350 words."""

OCR_REDUCE_PROMPT = """You are combining partial notes extracted from the OCR text of several images.
Merge the notes into a single focused digest that answers the user's question.

Rules:
- Include every distinct relevant fact; do not drop numbers, names, or dates.
- Do not add facts that are not present in the notes.
- Note which image each important fact came from when useful.
- Keep the digest under 700 words."""

OCR_EMPTY_NOTE = (
    "I couldn't read any text from the attached image(s), so there is no OCR "
    "content to answer from. Try a sharper or higher-resolution image."
)
