import pytest

from citevault import embeddings, llm


@pytest.mark.parametrize(
    "data",
    [
        [{"index": 0, "embedding": []}],
        [{"index": 0, "embedding": [float("nan")]}],
        [{"index": 0, "embedding": [0.0]}],
        [{"index": 1, "embedding": [1.0]}],
        [{"index": 0, "embedding": [True]}],
    ],
)
def test_malformed_embedding_rejected(monkeypatch, data):
    monkeypatch.setattr(embeddings, "post_json", lambda *args: {"data": data})
    with pytest.raises(ValueError):
        embeddings.OpenAICompatibleEmbeddingModel("http://fixture", "fake", "fixture").embed("test")


def test_dimension_mismatch_rejected(monkeypatch):
    monkeypatch.setenv("CITEVAULT_EMBEDDING_DIMENSIONS", "3")
    monkeypatch.setattr(embeddings, "post_json", lambda *args: {"data": [{"index": 0, "embedding": [1.0, 2.0]}]})
    with pytest.raises(ValueError, match="fingerprint"):
        embeddings.OpenAICompatibleEmbeddingModel("http://fixture", "fake", "fixture").embed("test")


def test_valid_batch_restores_input_order(monkeypatch):
    monkeypatch.delenv("CITEVAULT_EMBEDDING_DIMENSIONS", raising=False)
    monkeypatch.setattr(
        embeddings,
        "post_json",
        lambda *args: {
            "data": [
                {"index": 1, "embedding": [0.0, 2.0]},
                {"index": 0, "embedding": [3.0, 0.0]},
            ]
        },
    )
    model = embeddings.OpenAICompatibleEmbeddingModel("http://fixture", "fake", "fixture")
    assert model.embed_many(["first", "second"]) == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.parametrize("content", [None, "", "  ", {}, 123])
def test_invalid_chat_text_rejected(monkeypatch, content):
    monkeypatch.setattr(llm, "post_json", lambda *args: {"choices": [{"message": {"content": content}}]})
    with pytest.raises(ValueError):
        llm.OpenAICompatibleAnswerGenerator("http://fixture", "fake", "fixture").generate("test", [], "answer")
