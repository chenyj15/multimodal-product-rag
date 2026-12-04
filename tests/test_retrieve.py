import pytest

from mpr.bm25 import BM25
from mpr.retrieve import Retriever


@pytest.fixture()
def retriever(built):
    return Retriever(built.index())


def test_short_name_finds_its_product(built, retriever):
    products = built.index().products
    for p in products.head(30).itertuples():
        r = retriever.search(p.short_name, k=5)
        assert r.route == "text"
        assert r.hits[0].product_id == p.id


def test_image_alone_cannot_tell_the_twins_apart(built, retriever):
    t = built.planted["twins"]
    r = retriever.search("", built.image(t["query_image"]), k=3)
    assert r.route == "image"
    assert set(r.product_ids[:2]) == {t["toy_id"], t["real_id"]}
    assert r.signals["image_margin"] < 1e-3


def test_words_decide_between_the_twins(built, retriever):
    t = built.planted["twins"]
    img = built.image(t["query_image"])
    r = retriever.search(t["query_text"], img, k=3)
    assert r.route == "image+text"
    assert r.product_ids[0] == t["real_id"]
    r = retriever.search("pretend play blender", img, k=3)
    assert r.product_ids[0] == t["toy_id"]


def test_question_words_with_a_photo_use_the_photo_only(built, retriever):
    t = built.planted["twins"]
    r = retriever.search(
        "How much is this? Can you show me the price?", built.image(t["query_image"])
    )
    assert r.route == "image"


def test_no_product_words_and_no_photo_searches_nothing(retriever):
    r = retriever.search("how much is it?")
    assert r.route == "none" and r.hits == []


def test_fusion_keeps_the_photographed_product(built, retriever):
    """A category word must not pull other products of that category above the photo match."""
    idx = built.index()
    wins = total = 0
    for p in idx.products.itertuples():
        if len(p.image_urls) < 2 or p.id in built.planted["twins"].values():
            continue
        img = built.image(p.image_urls[1])
        only_image = retriever.search("", img, k=1).product_ids
        fused = retriever.search(p.leaf_category.lower(), img, k=1).product_ids
        total += 1
        wins += fused == only_image
    assert wins / total > 0.95


def test_bm25_ranks_exact_terms_first():
    bm = BM25(["red skateboard deck", "blue skateboard", "red blender jar", "card game"])
    rows, scores = bm.search("red skateboard", 4)
    assert rows[0] == 0
    assert set(rows.tolist()) == {0, 1, 2}
    assert (scores > 0).all()
    assert bm.search("unicorn", 3)[0].size == 0
