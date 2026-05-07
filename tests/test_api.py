from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_query():
    res = client.post("/query", params={"query": "What is AI?"})
    assert res.status_code == 200