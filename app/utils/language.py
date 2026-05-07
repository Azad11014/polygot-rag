from langdetect import detect

MIXED_LANG_MARKERS = {
    # Hinglish
    "kya", "ky", "hai", "h", "ka", "ki", "ke", "mein", "me", "main", 
    "kaise", "kese", "kyu", "kaha", "kab", "karna", "karo", "nahi", "nhi", "karo",
    # Banglish
    "kobe", "kothay", "kemon", "kore", "korbo", "keno", "ami", "tumi", 
    "apni", "amar", "tomar", "apnar", "hoy", "hobe", "na", "nei", "kivabe", "ache", "nai"
}

def detect_language_type(text: str):
    words = text.lower().split()

    # Mixed language ratio
    count = sum(1 for w in words if w in MIXED_LANG_MARKERS)
    ratio = count / max(len(words), 1)

    is_ascii = all(ord(c) < 128 for c in text)

    if ratio > 0.2 and is_ascii:
        return "mixed"

    if not is_ascii:
        return "native"

    try:
        lang = detect(text)
        if lang == "en":
            return "english"
    except:
        pass

    return "unknown"