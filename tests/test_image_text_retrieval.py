from src.image_text_retrieval import image_index_text, fuse_image_routes


def hit(id, document, modality="image"):
    return {"id": id, "metadata": {"document_id": document}, "modality": modality,
            "source": f"{document}.png", "score": 0.9}


def test_fusion_recovers_text_only_image_and_deduplicates_resources():
    visual = [hit(1, "a"), hit(2, "a"), hit(3, "b", "text")]
    text = [hit(4, "c"), hit(1, "a")]
    result = fuse_image_routes(visual, text, 3)
    assert [h["metadata"]["document_id"] for h in result] == ["a", "c", "b"]
    assert result[0]["metadata"]["retrieval_routes"] == ["visual", "image_text"]
    assert result[1]["modality"] == "image"
    assert result[0]["score"] == result[0]["retrieval_score"]


def test_index_text_preserves_title_and_removes_duplicate_descriptions():
    text = image_index_text("Margaret Court", {"ocr": "A portrait", "derived_text": "A portrait"})
    assert text == "Title: Margaret Court\nA portrait"


def test_sidecar_hydrates_original_and_ignores_deleted_images():
    import json
    from unittest.mock import MagicMock
    from src.vectorstore.milvus_store import MilvusVectorStore

    store = object.__new__(MilvusVectorStore)
    store.collection_name = 'docs'
    store.image_text_collection = 'docs_image_text'
    store.image_text_enabled = True
    store.client = MagicMock()
    store.client.has_collection.return_value = True
    store.client.query.return_value = [
        {'id': 20, 'metadata': json.dumps({'document_id': 'b', 'ocr': 'original description'}),
         'modality': 'image', 'source': 'original.png'}]
    visual = [hit(10, 'a')]
    sidecar = [hit(1, 'b'), hit(2, 'deleted')]
    sidecar[0]['metadata']['original_chunk_id'] = 20
    sidecar[1]['metadata']['original_chunk_id'] = 99
    store._search_collection = MagicMock(side_effect=[visual, sidecar])
    result = store.search([1.0], top_k=5)
    assert {x['id'] for x in result} == {10, 20}
    recovered = next(x for x in result if x['id'] == 20)
    assert recovered['source'] == 'original.png'
    assert recovered['metadata']['ocr'] == 'original description'
    assert recovered['modality'] == 'image'


def test_sidecar_text_is_kept_for_both_visual_and_text_hits():
    import json
    from unittest.mock import MagicMock
    from src.vectorstore.milvus_store import MilvusVectorStore
    store = object.__new__(MilvusVectorStore)
    store.collection_name = 'docs'
    store.image_text_collection = 'docs_image_text'
    store.image_text_enabled = True
    store.client = MagicMock()
    store.client.has_collection.return_value = True
    store.client.query.side_effect = [
        [{'id': 20, 'metadata': json.dumps({'document_id': 'b'}), 'modality': 'image', 'source': 'b.png'}],
        [{'metadata': json.dumps({'document_id': 'a', 'index_text': 'Title: A'})}]]
    sidecar = hit(2, 'b')
    sidecar['metadata'].update(original_chunk_id=20, index_text='Title: B')
    store._search_collection = MagicMock(side_effect=[[hit(10, 'a')], [sidecar]])
    result = store.search([1.0], top_k=5)
    assert {x['metadata']['document_id']: x['metadata']['image_index_text'] for x in result} == {
        'a': 'Title: A', 'b': 'Title: B'}


def test_image_text_respects_rpc_metadata_budget():
    import json
    from src.image_text_retrieval import attach_image_text
    result = attach_image_text({'ocr': 'x' * 59000}, '中' * 12000)
    assert result['image_index_text']
    assert len(json.dumps(result, ensure_ascii=False).encode()) <= 62000
