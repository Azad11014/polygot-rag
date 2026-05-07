from app.utils.language import detect_language_type

def route(query):
    qtype = detect_language_type(query)

    if qtype == "english":
        return ["nomic"]
    elif qtype == "native":
        return ["bge"]
    elif qtype == "mixed":
        return ["nomic", "bge"]
    else:
        return ["bge"]