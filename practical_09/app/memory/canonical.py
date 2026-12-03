"""Canonicalization helpers that keep memory identity stable across LLM extractions.

The extractor is an LLM and will not always produce the exact same ``entity`` /
``memory_key`` spelling for the same real-world fact (e.g. ``name`` vs
``user_name``, entity ``None`` vs ``"user"``).  These helpers normalise both the
stored records and new candidates so the memory manager can recognise an update
instead of inserting a duplicate.
"""

from __future__ import annotations

# Entity values that simply mean "the user" and should collapse to ``None``.
_USER_ENTITY_SENTINELS = {
    "",
    "user",
    "the user",
    "the_user",
    "me",
    "myself",
    "self",
    "i",
    "user's",
    "users",
    "current user",
    "current_user",
}

# Categories that describe the user directly; entity is not part of their identity.
_USER_CENTRIC_CATEGORIES = {"profile", "goal", "preference"}

# Conservative alias map: only merge keys that clearly mean the same attribute.
_KEY_ALIASES = {
    # name
    "user_name": "name",
    "full_name": "name",
    "fullname": "name",
    "username": "name",
    "my_name": "name",
    "display_name": "name",
    "first_name": "name",
    "last_name": "name",
    "name": "name",
    # role / occupation
    "user_role": "role",
    "job_role": "role",
    "work_role": "role",
    "job_title": "role",
    "occupation": "role",
    "profession": "role",
    "designation": "role",
    "job": "role",
    "role": "role",
    # location
    "lives_in": "location",
    "city": "location",
    "place": "location",
    "residence": "location",
    "based_in": "location",
    "hometown": "location",
    "location": "location",
    # contact / basics
    "user_age": "age",
    "age": "age",
    "email_address": "email",
    "user_email": "email",
    "email": "email",
    "phone_number": "phone",
    "mobile": "phone",
    "phone": "phone",
    # spelling variants
    "favorite_colour": "favorite_color",
    "favourite_color": "favorite_color",
    "favourite_colour": "favorite_color",
    "fav_color": "favorite_color",
    "favorite_color": "favorite_color",
}


def _clean(value: object) -> str:
    return " ".join(str(value).strip().lower().split())


def canonical_category(category: str) -> str:
    """Normalise a memory category for comparisons."""
    return _clean(category)


def canonical_key(category: str, memory_key: str) -> str:
    """Normalise a memory key (and map common aliases to one canonical name)."""
    key = _clean(memory_key).replace("-", "_").replace(" ", "_")
    return _KEY_ALIASES.get(key, key)


def canonical_entity(category: str, entity: str | None) -> str | None:
    """Normalise an entity; user-centric categories always compare as ``None``."""
    if canonical_category(category) in _USER_CENTRIC_CATEGORIES:
        return None
    if entity is None:
        return None
    cleaned = _clean(entity).replace("_", " ")
    if not cleaned or cleaned in _USER_ENTITY_SENTINELS:
        return None
    return cleaned


def identity_ignores_entity(category: str) -> bool:
    """Whether ``entity`` is excluded from the identity for this category."""
    return canonical_category(category) in _USER_CENTRIC_CATEGORIES


def memory_identity(category: str, entity: str | None, memory_key: str) -> tuple[str, str, str | None]:
    """Return the canonical ``(category, key, entity)`` deduplication identity."""
    return (
        canonical_category(category),
        canonical_key(category, memory_key),
        canonical_entity(category, entity),
    )
