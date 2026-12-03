# Conversational Memory Management Architecture

## Developer Guide for a Learning Project

## 1. Project goal

Build a conversational AI memory system that can:

1.  Receive messages from a user across multiple chat sessions.
2.  Identify useful information that may help in future conversations.
3.  Store structured memories in a local database.
4.  Create embeddings for memories and store/search them with FAISS.
5.  Retrieve relevant memories when the user asks a new question.
6.  Provide retrieved memories to an LLM as context for its response.
7.  Allow memories to be viewed, updated, and deleted.

**Keep the first version simple.** This guide uses a local relational
database (SQLite is a suitable default) for structured data and FAISS
for vector search. It does not require a cloud database, a separate
vector database, agents, graph databases, or advanced ranking systems.

------------------------------------------------------------------------

## 2. High-level architecture

The application has two main workflows:

-   **Memory write flow:** message → extract candidate facts → validate
    and normalize → save structured memory → generate embedding → add
    vector to FAISS.
-   **Memory read flow:** new question → generate query embedding →
    search FAISS → load matching memories from the local database →
    build prompt context → call the LLM.

### Main components

  -----------------------------------------------------------------------
  Component                           Responsibility
  ----------------------------------- -----------------------------------
  Chat/API layer                      Receives user messages and returns
                                      assistant responses

  Session manager                     Groups messages into conversations

  Memory extractor                    Uses an LLM to identify candidate
                                      memories

  Memory manager                      Validates, deduplicates, updates,
                                      and deletes memories

  Structured storage                  Stores users, conversations,
                                      messages, and memory records

  Embedding service                   Converts memory text and queries
                                      into vectors

  FAISS index                         Searches vectors for semantically
                                      similar memories

  Retrieval service                   Finds relevant memory records and
                                      loads their details

  Prompt/context builder              Adds selected memories to the
                                      current LLM prompt
  -----------------------------------------------------------------------

### Suggested request flow

``` text
                         USER MESSAGE
                               |
                               v
                         Chat API
                               |
                    Load current session
                               |
                               v
                       Save user message
                               |
                               v
                    Retrieve relevant memories
                               |
                               v
                    Build prompt with context
                               |
                               v
                         Call the LLM
                               |
                               v
                    Save assistant response
                               |
                               v
                 Extract candidate memories
                               |
                               v
                 Validate and normalize facts
                               |
                               v
                  Deduplicate / update records
                               |
                     +---------+---------+
                     |                   |
                     v                   v
              Local database       Embedding model
                                         |
                                         v
                                    FAISS index
```

For a first implementation, memory extraction can run after the
assistant response. It can be synchronous initially; a background worker
is not required.

------------------------------------------------------------------------

## 3. Recommended technology stack

  -----------------------------------------------------------------------
  Area                    Suggested technology    Purpose
  ----------------------- ----------------------- -----------------------
  Language                Python                  Main application
                                                  language

  Backend                 FastAPI                 HTTP API

  Structured database     SQLite                  Local relational
                                                  storage

  ORM (optional)          SQLAlchemy              Database models and
                                                  queries

  Vector search           FAISS (`faiss-cpu`)     Similarity search over
                                                  embeddings

  Embeddings              Sentence Transformers   Local text embedding
                                                  generation

  LLM                     Any chosen chat         Memory extraction and
                          model/API               response generation

  Validation              Pydantic                Validate extracted
                                                  memory objects

  Configuration           `python-dotenv`         Load configuration from
                                                  `.env`
  -----------------------------------------------------------------------

Use one embedding model consistently for both stored memories and
incoming search queries. Changing the embedding model requires
regenerating all stored vectors and rebuilding the FAISS index.

------------------------------------------------------------------------

## 4. Memory types to support

Keep the initial system to a small set of useful memory categories.

  -----------------------------------------------------------------------
  Type                    Meaning                 Example
  ----------------------- ----------------------- -----------------------
  Profile                 Stable background       Studies AI and Data
                          information             Science

  Preference              How the user prefers    Prefers concise
                          something               interview answers

  Project                 Information about an    LocalLens is a civic
                          ongoing project         issue reporting app

  Technical               Technologies or         Project backend uses
                          implementation details  FastAPI

  Goal                    Longer-term objective   Wants an AI/ML
                                                  internship

  Decision                A choice made for a     MVP uses a local
                          project or task         database

  Episodic                A useful past event or  Discussed offline sync
                          interaction             design
  -----------------------------------------------------------------------

Do not save every message as a memory. Save only information likely to
be useful in a future conversation. Temporary questions, one-time
calculations, and irrelevant details should normally remain in
conversation history only.

------------------------------------------------------------------------

## 5. Data model: local structured database

SQLite is sufficient for a single-machine learning project. Use foreign
keys and indexes where appropriate.

### 5.1 `users`

Stores the owner of the conversations and memories.

  Column       Type          Description
  ------------ ------------- -----------------------
  id           TEXT / UUID   Primary key
  created_at   DATETIME      Account creation time

For a single-user prototype, a user record can still be used so the
design can support multiple users later.

### 5.2 `conversations`

Stores separate chat sessions.

  Column       Type          Description
  ------------ ------------- -----------------------------
  id           TEXT / UUID   Primary key
  user_id      TEXT / UUID   Owner; foreign key to users
  title        TEXT          Optional conversation title
  created_at   DATETIME      Session creation time
  updated_at   DATETIME      Last activity time

### 5.3 `messages`

Stores the actual conversation history.

  Column            Type          Description
  ----------------- ------------- ------------------------------
  id                TEXT / UUID   Primary key
  conversation_id   TEXT / UUID   Foreign key to conversations
  role              TEXT          `user` or `assistant`
  content           TEXT          Message text
  created_at        DATETIME      Message timestamp

### 5.4 `memories`

Stores extracted, normalized memory records. This is the main structured
memory table.

  -----------------------------------------------------------------------
  Column                  Type                    Description
  ----------------------- ----------------------- -----------------------
  id                      TEXT / UUID             Stable memory ID;
                                                  primary key

  user_id                 TEXT / UUID             Owner; foreign key to
                                                  users

  category                TEXT                    Profile, preference,
                                                  project, technical,
                                                  goal, decision,
                                                  episodic

  entity                  TEXT, nullable          Related person,
                                                  project, or subject;
                                                  e.g. `LocalLens`

  memory_key              TEXT                    Attribute name;
                                                  e.g. `backend`

  memory_value            TEXT                    Stored fact;
                                                  e.g. `FastAPI`

  memory_text             TEXT                    Natural-language text
                                                  used to create the
                                                  embedding

  source_message_id       TEXT / UUID             Message that supports
                                                  the memory, if
                                                  available

  confidence              REAL                    Extractor confidence,
                                                  e.g. 0.0--1.0

  status                  TEXT                    `active` or
                                                  `superseded`

  created_at              DATETIME                First stored time

  updated_at              DATETIME                Last update time
  -----------------------------------------------------------------------

Recommended uniqueness/deduplication key for the first version:

`user_id + category + entity + memory_key`

For example, a project's `database` decision should normally update the
existing active record for that same project and key rather than create
unlimited duplicates.

### 5.5 Optional `memory_history` table

Add this only if you want to preserve old values when a memory changes.

  Column       Type          Description
  ------------ ------------- ----------------------
  id           TEXT / UUID   Primary key
  memory_id    TEXT / UUID   Related memory
  old_value    TEXT          Previous value
  new_value    TEXT          Replacement value
  changed_at   DATETIME      Change timestamp
  reason       TEXT          Optional explanation

For a minimal first version, you can omit this table and simply update
the memory record.

### Database rules

-   Every memory must belong to a user.
-   Store the original source message ID where possible.
-   Keep `memory_text` in the database; do not rely on FAISS to preserve
    the text.
-   Use parameterized SQL or an ORM.
-   Enable SQLite foreign keys.
-   Add indexes on `user_id`, `conversation_id`, `status`, and commonly
    filtered memory fields.
-   Store timestamps consistently, preferably in UTC.
-   Never use a vector's position in FAISS as the permanent memory ID.

------------------------------------------------------------------------

## 6. Memory extraction

The extractor turns conversation messages into candidate memory objects.

### 6.1 Extraction process

1.  Select the new user message and any necessary nearby conversation
    context.
2.  Send that text to an LLM with a clear memory-extraction instruction.
3.  Ask the LLM to return structured JSON.
4.  Parse and validate the JSON with Pydantic.
5.  Reject empty, malformed, unsupported, or low-value candidates.
6.  Pass valid candidates to the memory manager.

The LLM should extract facts from what the user actually said. It must
not invent personal details or convert guesses into facts.

### 6.2 Example extraction instruction

``` text
Identify information from this conversation that may be useful
in future conversations with this user.

Extract only explicit or clearly supported facts.
Do not extract temporary questions or ordinary small talk.
Do not invent missing details.

For each memory return:
- category
- entity (or null)
- memory_key
- memory_value
- memory_text
- confidence

Return valid JSON only. Return an empty list if there
are no useful memories.
```

### 6.3 Example output

Input:

``` text
I am building LocalLens using Flutter and FastAPI.
For the MVP, I am using a local database instead of Supabase.
```

Output:

``` json
{
  "memories": [
    {
      "category": "project",
      "entity": "LocalLens",
      "memory_key": "purpose",
      "memory_value": "Civic issue reporting app",
      "memory_text": "LocalLens is a civic issue reporting app.",
      "confidence": 0.95
    },
    {
      "category": "technical",
      "entity": "LocalLens",
      "memory_key": "frontend",
      "memory_value": "Flutter",
      "memory_text": "LocalLens uses Flutter for its frontend.",
      "confidence": 0.99
    },
    {
      "category": "technical",
      "entity": "LocalLens",
      "memory_key": "backend",
      "memory_value": "FastAPI",
      "memory_text": "LocalLens uses FastAPI for its backend.",
      "confidence": 0.99
    },
    {
      "category": "decision",
      "entity": "LocalLens",
      "memory_key": "database",
      "memory_value": "Local database for the MVP; not Supabase",
      "memory_text": "The LocalLens MVP uses a local database instead of Supabase.",
      "confidence": 0.99
    }
  ]
}
```

The example includes a purpose only if that purpose is available in the
conversation context. If it was not stated, the extractor must omit it.

### 6.4 Validation

Use Pydantic to enforce:

-   Allowed category values.
-   Required `memory_key`, `memory_value`, and `memory_text`.
-   Confidence within 0.0--1.0.
-   Maximum lengths for fields.
-   Valid JSON structure.

Do not treat the LLM's confidence score as proof that a fact is true. It
is only a signal for application logic.

------------------------------------------------------------------------

## 7. Memory manager: insert, deduplicate, and update

The memory manager controls changes to the structured database and FAISS
index.

### 7.1 Insert

If no matching active memory exists:

1.  Generate a UUID for the memory.
2.  Save the memory record in SQLite.
3.  Generate an embedding from `memory_text`.
4.  Add the vector to FAISS using the memory's numeric vector ID.
5.  Save the mapping between the FAISS ID and memory UUID.

### 7.2 Deduplicate

Before inserting, look for an active memory with the same:

-   `user_id`
-   `category`
-   `entity`
-   `memory_key`

If the value is already the same, do not create another record.

### 7.3 Update

If a new statement changes an existing fact:

1.  Find the matching active memory.
2.  Check whether the new statement clearly updates or corrects the old
    value.
3.  Update the structured record.
4.  Update its `memory_text`.
5.  Update the corresponding vector in FAISS.

A simple and reliable approach for a learning project is to rebuild the
FAISS index after memory updates or deletions. This avoids complicated
in-place vector maintenance.

If you want to keep the previous value, copy it into `memory_history`
before updating.

### 7.4 Do not overwrite blindly

For conflicting statements, consider the conversation context and
wording. For example:

-   "I am considering SQLite" is not a confirmed decision.
-   "I have decided to use SQLite" is a confirmed decision.
-   "I used Supabase earlier, but I have moved to SQLite" explicitly
    supersedes the old choice.

If the meaning is unclear, keep the existing memory and ask the user for
clarification rather than guessing.

------------------------------------------------------------------------

## 8. Embedding generation and FAISS

### 8.1 What is an embedding?

An embedding model converts text into a fixed-length numerical vector.

Example:

``` text
"LocalLens uses FastAPI"
          |
          v
    Embedding model
          |
          v
[0.12, -0.34, 0.56, ...]
```

Text with similar meanings tends to have nearby vectors. This allows
semantic search even when the wording of a future question is different.

### 8.2 Embedding model

For a local learning project, Sentence Transformers is a straightforward
option.

Example model:

`sentence-transformers/all-MiniLM-L6-v2`

It produces 384-dimensional embeddings.

Use the same model and preprocessing for:

-   Memory text during insertion.
-   Search queries during retrieval.

Do not mix vectors from different embedding models in the same FAISS
index.

### 8.3 FAISS index choice

For a small learning project, use `IndexFlatIP` with normalized vectors.
This provides exact inner-product search, which is equivalent to cosine
similarity when vectors are normalized.

``` python
import faiss
import numpy as np

dimension = 384
index = faiss.IndexIDMap2(
    faiss.IndexFlatIP(dimension)
)

vector = np.array(
    [embedding],
    dtype="float32"
)

faiss.normalize_L2(vector)

index.add_with_ids(
    vector,
    np.array([faiss_id], dtype="int64")
)
```

`faiss_id` must be a unique integer. Maintain a mapping between this
integer and the memory UUID in SQLite.

### 8.4 FAISS storage

FAISS is an in-memory vector index, so save it to disk.

``` python
faiss.write_index(index, "data/memory.index")
```

Load it when the application starts:

``` python
index = faiss.read_index("data/memory.index")
```

Also maintain a database table for the mapping:

  Column      Description
  ----------- ----------------------------------
  faiss_id    Unique integer used by FAISS
  memory_id   UUID of the corresponding memory

This prevents the application from depending on FAISS row order.

### 8.5 Search

``` python
query_vector = model.encode(
    ["How does my LocalLens backend work?"],
    convert_to_numpy=True
).astype("float32")

faiss.normalize_L2(query_vector)

scores, ids = index.search(query_vector, k=5)
```

The returned IDs are FAISS IDs. Use them to find the corresponding
memory UUIDs in SQLite, then load the full memory records.

Important:

-   `k` is the maximum number of nearest results requested.
-   FAISS returns `-1` for missing result slots.
-   Similarity scores are not guaranteed to be probabilities.
-   Start without a hard-coded similarity threshold. Inspect search
    results and tune a threshold using your own test examples.
-   FAISS does not automatically understand user IDs or database
    metadata. Apply user and status filtering in your application after
    retrieving candidates, or maintain separate indexes if your
    application needs strict isolation at scale.

For a single-user prototype, application-level filtering is adequate.
For multiple users, ensure no user's memories can enter another user's
prompt. If necessary, search per-user indexes or use a design that
guarantees isolation.

------------------------------------------------------------------------

## 9. Memory retrieval workflow

When a new user message arrives:

1.  Receive the question.
2.  Identify the likely topic or project if possible.
3.  Convert the question into an embedding.
4.  Search FAISS for the top `k` similar vectors.
5.  Convert FAISS IDs to memory UUIDs.
6.  Fetch the memory records from SQLite.
7.  Filter out inactive or irrelevant records.
8.  Optionally remove duplicates.
9.  Limit the number of memories and total context length.
10. Pass the selected memories to the prompt builder.

### Example

New question:

``` text
How should I implement offline sync in my app?
```

Possible retrieved memories:

``` text
Project: LocalLens
Frontend: Flutter
Backend: FastAPI
Database: Local DB
Offline approach: Hive/Drift outbox queue
```

The application then constructs a prompt containing the user's current
question and these retrieved facts.

### Retrieval pseudocode

``` python
def retrieve_memories(user_id, query, top_k=5):
    query_vector = embed(query)
    scores, faiss_ids = faiss_search(query_vector, top_k)

    memory_ids = map_faiss_ids_to_memory_ids(faiss_ids)

    memories = load_memories_from_sqlite(
        user_id=user_id,
        memory_ids=memory_ids,
        active_only=True
    )

    return memories
```

The database query must always enforce the user ID. Never trust a user
ID supplied by an unverified client.

------------------------------------------------------------------------

## 10. Context and prompt construction

Do not send the entire memory database to the LLM.

Send only the relevant memories and the current conversation context.

Example:

``` text
SYSTEM:
You are a helpful conversational assistant.

MEMORY CONTEXT:
The user is building LocalLens.
The frontend uses Flutter.
The backend uses FastAPI.
The MVP uses a local database.
The project needs offline synchronization.

INSTRUCTIONS:
Use the memory context when it is relevant.
Do not assume memories are always current or complete.
If a memory conflicts with the user's current statement,
prefer the current explicit correction.
Do not invent facts that are not present.

CURRENT USER MESSAGE:
How should I implement offline synchronization?
```

The LLM should use memory as supporting context, not as instructions
that override the user's current request or system-level rules.

------------------------------------------------------------------------

## 11. Memory deletion and FAISS consistency

When a user deletes a memory, remove it from both storage systems.

Recommended simple procedure:

1.  Delete or deactivate the memory in SQLite.
2.  Remove its FAISS vector ID using the index's supported removal
    operation.
3.  Remove the FAISS ID mapping.
4.  Save the updated FAISS index.

For a small learning project, rebuilding the index from all active
memory records is often simpler and safer.

### Rebuilding the index

``` text
Read all active memories from SQLite
                |
                v
Generate embeddings for memory_text
                |
                v
Create a fresh FAISS index
                |
                v
Add vectors with their FAISS IDs
                |
                v
Save the new index to disk
```

A rebuild is also useful when you change the embedding model.

### Consistency warning

SQLite and FAISS do not share a transaction. If one operation succeeds
and the other fails, they can become inconsistent.

For the first version:

-   Treat SQLite as the source of truth.
-   Save the database change first.
-   Rebuild the FAISS index if vector maintenance fails.
-   On application startup, check that the index and database mapping
    are valid.
-   Keep a backup before rebuilding or replacing index files.

------------------------------------------------------------------------

## 12. Suggested project folder structure

``` text
conversational-memory/
│
├── app/
│   ├── main.py
│   │
│   ├── api/
│   │   ├── chat.py
│   │   └── memories.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   └── prompts.py
│   │
│   ├── database/
│   │   ├── connection.py
│   │   ├── models.py
│   │   └── repository.py
│   │
│   ├── memory/
│   │   ├── extractor.py
│   │   ├── validator.py
│   │   ├── manager.py
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   ├── retriever.py
│   │   └── context_builder.py
│   │
│   └── services/
│       └── llm_service.py
│
├── data/
│   ├── memory.db
│   ├── memory.index
│   └── faiss_id_map
│
├── tests/
│   ├── test_extraction.py
│   ├── test_memory_manager.py
│   ├── test_retrieval.py
│   └── test_faiss_sync.py
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

The `faiss_id_map` can be a SQLite table instead of a separate file.
Prefer keeping it in SQLite.

------------------------------------------------------------------------

## 13. API endpoints

A simple FastAPI interface is sufficient.

  Method   Endpoint                         Purpose
  -------- -------------------------------- ---------------------------------------
  POST     `/chat`                          Send a message and receive a response
  GET      `/conversations`                 List conversations
  GET      `/conversations/{id}/messages`   Get conversation history
  GET      `/memories`                      List active memories
  GET      `/memories/{id}`                 Get one memory
  PATCH    `/memories/{id}`                 Edit a memory
  DELETE   `/memories/{id}`                 Delete a memory
  POST     `/memories/search`               Search memories semantically
  POST     `/memories/rebuild-index`        Rebuild the FAISS index

For the learning project, protect memory endpoints with user/session
authorization even if the initial interface has only one user.

------------------------------------------------------------------------

## 14. Implementation order

Build the system in this order. Test each stage before moving to the
next.

### Phase 1 --- Chat and database

-   Create the FastAPI project.
-   Configure SQLite.
-   Create users, conversations, and messages tables.
-   Implement chat session creation.
-   Save user and assistant messages.
-   Test that separate conversations remain separate.

### Phase 2 --- Memory extraction

-   Connect an LLM.
-   Write the memory extraction prompt.
-   Define a Pydantic memory schema.
-   Extract memories from messages.
-   Validate the output.
-   Insert valid memories into SQLite.
-   Implement memory listing.

### Phase 3 --- Embeddings and FAISS

-   Install FAISS CPU and Sentence Transformers.
-   Load the chosen embedding model.
-   Generate embeddings from `memory_text`.
-   Create a FAISS index.
-   Maintain the FAISS ID-to-memory UUID mapping.
-   Save and load the index.
-   Test semantic search with sample questions.

### Phase 4 --- Retrieval and responses

-   Embed incoming questions.
-   Retrieve nearest memories from FAISS.
-   Load matching records from SQLite.
-   Filter by user and active status.
-   Build the LLM prompt with retrieved memories.
-   Generate responses using the memory context.

### Phase 5 --- Memory management

-   Implement duplicate detection.
-   Implement memory updates.
-   Handle conflicting facts conservatively.
-   Implement memory deletion.
-   Implement index rebuilding.
-   Test consistency between SQLite and FAISS.

------------------------------------------------------------------------

## 15. Testing checklist

Test the following cases before considering the first version complete.

### Conversation handling

-   [ ] Create multiple conversations for one user.
-   [ ] Store user and assistant messages.
-   [ ] Load the correct conversation history.

### Memory extraction

-   [ ] Extract an explicit project name.
-   [ ] Extract a technical preference or decision.
-   [ ] Ignore ordinary small talk.
-   [ ] Reject malformed LLM output.
-   [ ] Avoid creating facts that were never stated.

### Structured storage

-   [ ] Save memories with unique IDs.
-   [ ] Avoid duplicate active memories.
-   [ ] Update an existing memory.
-   [ ] Keep the source message reference.
-   [ ] List and delete memories.

### Vector search

-   [ ] Generate consistent embeddings.
-   [ ] Add vectors to FAISS.
-   [ ] Retrieve semantically related memories.
-   [ ] Ignore FAISS `-1` result IDs.
-   [ ] Map FAISS IDs to database memory IDs.
-   [ ] Save and reload the index.

### End-to-end memory

-   [ ] Store a fact in one conversation.
-   [ ] Start a different conversation.
-   [ ] Ask a related question using different wording.
-   [ ] Verify that the correct memory is retrieved.
-   [ ] Verify that unrelated memories are not included.
-   [ ] Update or delete a memory and verify retrieval reflects the
    change.

------------------------------------------------------------------------

## 16. Dependencies

A possible starting `requirements.txt`:

``` text
fastapi
uvicorn[standard]
sqlalchemy
pydantic
python-dotenv
faiss-cpu
sentence-transformers
numpy
```

Add the SDK for your selected LLM provider separately.

Install with:

``` bash
pip install -r requirements.txt
```

For local embedding models, download/cache the selected model and verify
that the application can load it in your development environment.

------------------------------------------------------------------------

## 17. Important implementation decisions

Keep these rules consistent throughout the project:

1.  **SQLite is the source of truth.** FAISS is an index used to find
    relevant memories; it is not the primary record store.
2.  **Store text and vectors separately.** Store memory text and
    metadata in SQLite, and vectors in FAISS.
3.  **Use stable identifiers.** Each memory has a UUID; each FAISS
    vector has a unique integer ID mapped to that UUID.
4.  **Use one embedding model.** Apply the same model to stored memories
    and search queries.
5.  **Retrieve before generating.** Relevant memories should be loaded
    before the LLM prepares its response.
6.  **Filter by user.** Never mix memories belonging to different users.
7.  **Keep conversation history separate from long-term memory.** Not
    every message should become a memory.
8.  **Treat current corrections as important.** Update outdated facts
    rather than repeatedly retrieving conflicting values.
9.  **Keep FAISS synchronized.** Rebuild the index when necessary.
10. **Make memory inspectable.** The user should be able to view,
    correct, and delete stored memories.

------------------------------------------------------------------------

## 18. Final system summary

The complete first-version workflow is:

``` text
WRITE:
User message
    ↓
Save conversation message
    ↓
LLM extracts useful facts
    ↓
Validate structured output
    ↓
Check for duplicates or updates
    ↓
Save memory in SQLite
    ↓
Generate embedding
    ↓
Add vector to FAISS

READ:
New user question
    ↓
Generate query embedding
    ↓
Search FAISS
    ↓
Get matching memory IDs
    ↓
Load memory records from SQLite
    ↓
Filter and select relevant memories
    ↓
Build prompt with memory context
    ↓
LLM generates response
    ↓
Save assistant response
```

**Definition of done:** A user can share a useful fact in one
conversation, start another conversation, ask about that fact in
different words, and receive a response grounded in the stored memory.
The user can also inspect, correct, and delete that memory.

That is the core conversational memory management architecture for this
learning project.
