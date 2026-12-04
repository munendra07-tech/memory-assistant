import pytest

from app import sparse


def _weights(text):
    indices, values = sparse.encode_document(text)
    return dict(zip(indices, values))


def test_document_weights_follow_the_bm25_formula():
    # "cats cats dog" -> words [cat, cat, dog], length 3; norm = 1.2 * (1 - 0.75 + 0.75 * 3 / 16) = 0.46875
    w = _weights("cats cats dog")
    assert w[sparse.word_index("cat")] == pytest.approx(2 * 2.2 / (2 + 0.46875))  # 1.7823
    assert w[sparse.word_index("dog")] == pytest.approx(1 * 2.2 / (1 + 0.46875))  # 1.4979
    assert len(w) == 2


def test_a_word_in_a_longer_document_weighs_less():
    short = _weights("bicycle red")[sparse.word_index("bicycle")]
    long = _weights("bicycle red blue green yellow purple orange black white grey pink brown")[sparse.word_index("bicycle")]
    assert long < short


def test_repeating_a_word_saturates_below_k1_plus_one():
    once = _weights("tea")[sparse.word_index("tea")]
    many = _weights(" ".join(["tea"] * 50))[sparse.word_index("tea")]
    assert once < many < sparse.K1 + 1


def test_stop_words_only_give_an_empty_vector():
    assert sparse.encode_document("What is the user?") == ([], [])
    assert sparse.encode_query("Who am I?") == ([], [])


def test_query_words_weigh_one_each_and_repeats_count_once():
    indices, values = sparse.encode_query("bicycle bicycle commute")
    assert sorted(indices) == sorted({sparse.word_index("bicycle"), sparse.word_index("commute")})
    assert values == [1.0, 1.0]


def test_indices_are_sorted_and_fit_qdrants_unsigned_32_bit_range():
    indices, _ = sparse.encode_document("The quick brown fox jumps over the lazy dog near Pune station")
    assert indices == sorted(indices)
    assert all(0 <= i < 2**32 for i in indices)


def test_query_times_document_is_the_bm25_sum_without_idf():
    doc = _weights("User owns a red bicycle and a bicycle helmet")
    q_indices, q_values = sparse.encode_query("bicycle helmet")
    dot = sum(v * doc.get(i, 0.0) for i, v in zip(q_indices, q_values))
    assert dot == pytest.approx(doc[sparse.word_index("bicycle")] + doc[sparse.word_index("helmet")])
