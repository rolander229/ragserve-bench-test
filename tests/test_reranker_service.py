from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from src.core.contracts import Candidate
from src.core.errors import InvalidArgument, ModelError, RerankModelUnavailable
from src.reranker import CallableReranker, JinaReranker


def candidate(identifier: int, content: str, score: float) -> Candidate:
    return Candidate(
        id=identifier,
        score=score,
        source=f"source-{identifier}",
        modality="text_chunk",
        metadata={"content": content},
    )


@pytest.mark.asyncio
async def test_callable_reranker_preserves_retrieval_score_and_sorts():
    async def scorer(query, values):
        assert query == "question"
        return [0.2, 0.9]

    result = await CallableReranker(scorer).rerank(
        "question", [candidate(1, "a", 0.7), candidate(2, "b", 0.6)], 2
    )
    assert [item.id for item in result] == [2, 1]
    assert result[0].score == pytest.approx(0.9)
    assert result[0].metadata["retrieval_score"] == pytest.approx(0.6)


@pytest.mark.asyncio
async def test_callable_reranker_rejects_invalid_top_k():
    with pytest.raises(InvalidArgument):
        await CallableReranker(lambda _query, _values: [1.0]).rerank(
            "q", [candidate(1, "a", 0.1)], 2
        )


@pytest.mark.asyncio
async def test_callable_reranker_maps_bad_model_output():
    with pytest.raises(ModelError):
        await CallableReranker(lambda _query, _values: []).rerank(
            "q", [candidate(1, "a", 0.1)], 1
        )


def build_jina_reranker(tmp_path, loader):
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / ".ragbench-model-revision").write_text(
        "jinaai/jina-reranker-m0\nrevision\n", encoding="utf-8"
    )
    model = MagicMock()
    with patch("torch.cuda.is_available", return_value=True), patch(
        "transformers.AutoModel.from_pretrained", return_value=model
    ):
        service = JinaReranker(
            str(model_path),
            "revision",
            loader,
            max_image_edge=128,
        )
    service._model = model
    return service


def test_jina_reranker_rejects_unpinned_model_directory(tmp_path):
    model_path = tmp_path / "model"
    model_path.mkdir()

    with pytest.raises(RerankModelUnavailable, match="revision marker"):
        JinaReranker(str(model_path), "revision", MagicMock())


def test_jina_reranker_rejects_incompatible_transformers_version(tmp_path):
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / ".ragbench-model-revision").write_text(
        "jinaai/jina-reranker-m0\nrevision\n", encoding="utf-8"
    )

    with patch("transformers.__version__", "5.14.1"), pytest.raises(
        RerankModelUnavailable, match="requires transformers ==4.47.1"
    ):
        JinaReranker(str(model_path), "revision", MagicMock())


@pytest.mark.asyncio
async def test_jina_reranker_scores_mixed_candidates_by_modality(tmp_path):
    loader = MagicMock()
    loader.object_store.is_ready.return_value = True
    loader.load.return_value = Image.new("RGB", (256, 64), "red")
    service = build_jina_reranker(tmp_path, loader)

    def compute_score(pairs, **options):
        assert options["batch_size"] == 1
        if options["doc_type"] == "text":
            assert pairs[0][1] == "text"
            return [0.2]
        assert pairs[0][1].size == (128, 56)
        return [0.9]

    service._model.compute_score.side_effect = compute_score
    visual = Candidate(2, 0.4, "image.png", "image", {})

    result = await service.rerank(
        "question", [candidate(1, "text", 0.8), visual], 2
    )

    assert [item.id for item in result] == [2, 1]
    assert result[0].metadata["retrieval_score"] == pytest.approx(0.4)
    assert service.is_ready() is True


@pytest.mark.parametrize('size', [(185, 25), (1, 1), (10000, 1)])
def test_small_and_thin_images_are_safe_for_qwen_processor(tmp_path, size):
    service = build_jina_reranker(tmp_path, MagicMock())
    image = service._resize_image(Image.new('RGB', size))
    assert min(image.size) >= 56
    assert max(image.size) <= 128


@pytest.mark.asyncio
async def test_dual_view_uses_image_text_and_preserves_model_score(tmp_path):
    loader = MagicMock()
    loader.load.return_value = Image.new('RGB', (100, 100))
    service = build_jina_reranker(tmp_path, loader)
    service.dual_view = True
    service._model.compute_score.side_effect = [[0.9], [0.1], [0.99]]
    visual = Candidate(2, 0.9, 'portrait.png', 'image',
                       {'image_index_text': 'Title: Margaret Court\nA monochrome portrait'},
                       retrieval_score=0.9)
    result = await service.rerank('Is Margaret Court in color?',
                                [visual, candidate(1, 'A tennis tournament', 0.8)], 2)
    assert result[0].id == 2
    assert result[0].metadata['rerank_model_score'] == pytest.approx(0.1)
    assert result[0].metadata['rerank_text_score'] == pytest.approx(0.99)
    assert result[0].rerank_score == result[0].metadata['rerank_final_score']
    call = service._model.compute_score.call_args_list[-1]
    assert call.kwargs['doc_type'] == 'text'
    assert call.args[0][0][1].startswith('Title: Margaret Court')
