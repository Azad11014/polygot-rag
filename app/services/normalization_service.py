import json


def normalize_query(query, llm):
    prompt = f"""
Convert this query into:
1. Proper English
2. Native language (Hindi/Bengali)

Query: {query}
Return JSON:
{{"english": "...", "native": "..."}}
"""
    raw = llm.generate(prompt)

    if isinstance(raw, dict):
        return raw

    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        parsed = {}

    return {
        "english": parsed.get("english", query),
        "native": parsed.get("native", query),
    }
