import hypothesis.strategies as st
import pandas as pd
from hypothesis import given

from .cmd_line_tokenize import build_labels, build_vocab


def test_tokenize_build_labels():
    """Test tokenize build labels function builds correct labels."""
    targets = pd.Series(["PF12746.7", "PF01967.21", "PF12746.7", "PF01967.21"])

    fam2label = build_labels(targets)
    assert fam2label == {"<unk>": 0, "PF01967.21": 2, "PF12746.7": 1}


@given(st.lists(st.text(alphabet=st.characters(categories=["Lu", "Nd"])), min_size=1, max_size=100))
def test_tokenize_build_labels_correctly_creates_fam2label(targets):
    """Test tokenize build labels function correctly excludes to_exclude."""
    fam2label = build_labels(pd.Series(targets))

    assert fam2label["<unk>"] == 0
    for target in set(targets):
        assert target in fam2label


def test_tokenize_build_vocab():
    """Test tokenize build vocab function builds correct vocab."""
    data = pd.Series(["AFLFSGRREVMADACLQGMMGCVYGTAGGMDSAAAVLGD", "MVDVGGKPVSRRTAAASATVLLGEKAFWLVK"])

    word2id = build_vocab(data, to_exclude=["X", "Z"])

    assert word2id == {
        "A": 2,
        "C": 3,
        "D": 4,
        "E": 5,
        "F": 6,
        "G": 7,
        "K": 8,
        "L": 9,
        "M": 10,
        "P": 11,
        "Q": 12,
        "R": 13,
        "S": 14,
        "T": 15,
        "V": 16,
        "W": 17,
        "Y": 18,
        "<pad>": 0,
        "<unk>": 1,
    }


@given(
    st.lists(st.text(alphabet=st.characters(categories=["Lu"])), min_size=1, max_size=100),
    st.lists(st.text(alphabet=st.characters(categories=["Lu"])), min_size=1, max_size=100),
)
def test_tokenize_build_vocab_correctly_excludes_to_exclude(data, to_exclude):
    """Test tokenize build vocab function always excludes to_exclude and assigns correct ids."""

    word2id = build_vocab(data, to_exclude=to_exclude)

    assert word2id["<pad>"] == 0
    assert word2id["<unk>"] == 1
    for char in to_exclude:
        assert char not in word2id.keys()
