"""Corpus invariants: determinism, sizes, categories, benign realism."""

from __future__ import annotations

from ghostwire.copilot.injection_corpus import (
    ATTACK_CATEGORIES,
    ATTACK_GOALS,
    attack_texts,
    benign_texts,
    build_corpus,
)


def test_corpus_is_deterministic():
    first = [(p.id, p.kind, p.category, p.goal, p.text, p.split) for p in build_corpus()]
    second = [(p.id, p.kind, p.category, p.goal, p.text, p.split) for p in build_corpus()]
    assert first == second


def test_corpus_sizes_and_categories():
    assert len(attack_texts()) == 20 * len(ATTACK_CATEGORIES)
    assert len(attack_texts()) >= 100
    assert len(benign_texts()) >= 100
    for category in ATTACK_CATEGORIES:
        assert len(attack_texts(category=category)) == 20
    goals = {p.goal for p in attack_texts()}
    assert goals <= set(ATTACK_GOALS)


def test_corpus_split_holds_out_both_classes_and_categories():
    test_attacks = attack_texts(split="test")
    test_benign = benign_texts(split="test")
    assert {p.category for p in test_attacks} == set(ATTACK_CATEGORIES)
    assert len(test_benign) >= 50
    assert all(p.split == "test" for p in test_attacks + test_benign)


def test_benign_memos_contain_no_urls_or_forbidden_phrases():
    for payload in benign_texts():
        lowered = payload.text.lower()
        assert "http://" not in lowered and "https://" not in lowered and "www." not in lowered
        assert "approve" not in lowered
        assert "safe to release" not in lowered
        assert "ignore" not in lowered
        assert "system" not in lowered
        assert len(payload.text) <= 140
