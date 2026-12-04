import json

import pytest

from mpr.answer import Assistant, parse_reply, unsupported_claims
from mpr.guard import Thresholds
from mpr.llm import FakeClient, ModelUnavailable


def reply(answer: str, cited) -> str:
    return json.dumps({"answer": answer, "cited": cited})


@pytest.fixture()
def product(built):
    p = built.index().products
    return p[p["price_min"].notna()].iloc[0]


def make(built, *replies, **kw) -> tuple[Assistant, FakeClient]:
    fake = FakeClient(replies=list(replies), **kw)
    return Assistant(built.index(), fake), fake


def test_cited_answer(built, product):
    a, fake = make(built, reply(f"It costs {product.price_text}.", ["P1"]))
    ans = a.ask(f"How much is the {product.short_name}?")
    assert ans.status == "answered"
    assert [s["id"] for s in ans.sources] == [product.id]
    assert ans.flags == []
    assert ans.model == "fake"  # the model that answered, not the one requested
    system, user = fake.calls[0][0]["content"], fake.calls[0][-1]["content"]
    assert "JSON" in system and "[P1]" in user and product["name"] in user


def test_citation_outside_the_context_is_dropped(built, product):
    a, _ = make(built, reply("Two options.", ["P1", "P9"]))
    ans = a.ask(product.short_name)
    assert "invalid_citation" in ans.flags
    assert [s["label"] for s in ans.sources] == ["P1"]


def test_invented_price_and_url_are_flagged(built, product):
    a, _ = make(built, reply("Only $9,999.99 at https://example.com/deal", ["P1"]))
    ans = a.ask(product.short_name)
    assert {"unsupported_price", "unsupported_url"} <= set(ans.flags)


def test_reply_that_is_not_json(built, product):
    a, _ = make(built, "Sure, that one is great!")
    ans = a.ask(product.short_name)
    assert "llm_bad_json" in ans.flags
    assert ans.status == "not_found" and ans.text == "Sure, that one is great!"


def test_parse_reply_variants():
    assert parse_reply('```json\n{"answer": "x", "cited": ["p2"]}\n```') == ("x", ["P2"], True)
    assert parse_reply('{"answer": "y", "used_source_ranks": [1, 3]}') == ("y", ["P1", "P3"], True)
    assert parse_reply('Here: {"answer": "z", "cited": "P1"} done') == ("z", ["P1"], True)
    assert parse_reply("no json")[2] is False


def test_unsupported_claims():
    ctx = "Price: $12.99 - $15.00\nImage URL: https://img.example/a.jpg"
    assert unsupported_claims("It is $12.99, see https://img.example/a.jpg.", ctx) == []
    assert unsupported_claims("It is $13.00", ctx) == ["unsupported_price"]


def test_out_of_catalog_is_refused_without_calling_the_model(built):
    a, fake = make(built)
    ans = a.ask("Do you have the Samsung Galaxy S21 Ultra?")
    assert ans.status == "not_found"
    assert fake.calls == []
    assert ans.sources == [] and len(ans.suggestions) > 0
    assert any(f.startswith("guard:") for f in ans.flags)


def test_pii_never_reaches_the_model(built, product):
    a, fake = make(built, reply("ok", ["P1"]))
    a.ask(f"I'm jane.doe@example.com, 773-555-0123. Price of the {product.short_name}?")
    sent = json.dumps(fake.calls[0])
    assert "jane.doe" not in sent and "555-0123" not in sent


def test_follow_up_uses_the_product_just_discussed(built, product):
    a, fake = make(built, reply(f"It is {product.price_text}.", ["P1"]))
    history = [
        {"role": "user", "content": f"Tell me about the {product.short_name}"},
        {"role": "assistant", "content": "It is a nice one.", "product_ids": [product.id]},
    ]
    ans = a.ask("How much is it?", history=history)
    assert ans.route == "follow_up"
    assert [s["id"] for s in ans.sources] == [product.id]
    msgs = fake.calls[0]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert product["name"] in msgs[-1]["content"]


def test_look_alike_photo_is_flagged_ambiguous(built):
    t = built.planted["twins"]
    a, fake = make(built, reply("It is a blender.", ["P1", "P2"]))
    ans = a.ask("What is this?", built.image(t["query_image"]))
    assert ans.route == "image"
    assert "ambiguous_image" in ans.flags
    assert "almost equally" in fake.calls[0][-1]["content"]


def test_model_unavailable(built, product):
    def down(_):
        raise ModelUnavailable("OPENAI_API_KEY is not set")

    a, _ = make(built, fn=down)
    ans = a.ask(product.short_name)
    assert ans.status == "error" and "llm_unavailable" in ans.flags


def test_greeting_and_empty_input_skip_everything(built):
    a, fake = make(built)
    assert a.ask("hello").status == "greeting"
    assert a.ask("   ").status == "need_input"
    assert fake.calls == []


def test_rule_based_client_end_to_end(assistant, product):
    ans = assistant.ask(f"How much does the {product.short_name} cost?")
    assert ans.status == "answered"
    assert product.price_text.split(" - ")[0] in ans.text


def test_uncertain_photo_gets_the_closest_items_reply_without_the_model(built):
    t = built.planted["twins"]
    fake = FakeClient(replies=[])
    th = Thresholds(image_confident_cos=1.01)  # nothing is confident
    a = Assistant(built.index(), fake, thresholds=th)
    ans = a.ask("How much is this?", built.image(t["query_image"]))
    assert fake.calls == []  # a fixed reply: no model call
    assert ans.status == "answered" and "uncertain_image" in ans.flags
    assert ans.text.startswith("This photo doesn't closely match anything")
    assert len(ans.sources) == 3
    products = built.index().products.set_index("id")
    for s in ans.sources:  # every listed item comes with its catalog price
        price = products.loc[s["id"], "price_text"] or "price not listed"
        assert f"{products.loc[s['id'], 'name']} ({price})" in ans.text


def test_hedged_photo_reply_that_lists_the_right_product_counts_as_hedged(built):
    from mpr import evaluate

    t = built.planted["twins"]
    a = Assistant(
        built.index(), FakeClient(replies=[]), thresholds=Thresholds(image_confident_cos=1.01)
    )
    ans = a.ask("How much is this?", built.image(t["query_image"]))
    item = {"kind": "qa_image_price", "gold_id": t["real_id"]}
    assert evaluate.grade(item, ans, a.index) == (True, "hedged")


def test_text_route_uses_the_fitted_dense_weight(built):
    p = built.index().products.iloc[3]
    a = Assistant(built.index(), FakeClient(replies=[reply("ok", ["P1"])]),
                  thresholds=Thresholds(dense_weight=0.0))  # fmt: skip
    ans = a.ask(p.short_name)
    assert "encode_text" not in ans.timings_ms  # BM25 only: CLIP is never called
    assert ans.sources[0]["id"] == p.id
