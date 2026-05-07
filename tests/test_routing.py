from app.services.routing_service import route

def test_english():
    assert route("What is AI?") == ["nomic"]

def test_hinglish():
    assert "bge" in route("AI kya hai")