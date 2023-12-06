import os
import json

from unittest.mock import MagicMock, patch

from deepproteo.cli import cmd_line_tokenize
from deepproteo.utils import get_project_root


TEST_DATA_PATH = get_project_root() / "../tests/test_data"


def test_tokenize_reader_function_on_test_data():
    """Test tokenize reader function on test data."""

    data, targets = cmd_line_tokenize.reader(partition="partition1", data_path=TEST_DATA_PATH)

    assert len(data) == 49
    assert len(targets) == 49
    assert data[0] == "AFLFSGRREVMADACLQGMMGCVYGTAGGMDSAAAVLGDFCFLAGKPEERLIAWDYGRQYLLLAPPDAAWRELIKKVLGDRAREHTRYAIKKEGDCFDPGRLRTLAETLPAGITLSRIHGELYGKCLKEEWSRDLVSCFPSCEAYEAMGLGVAALRGNELLAGASSYARSRDAIEIEIDTREDMRNRGLASACGAALILECLERGLYPSWDAHTEISAALAEKLGYHVSHPYVVY"
    assert data[1] == "MVDVGGKPVSRRTAAASATVLLGEKAFWLVKENQLAKGDALAVAQIAGIMAAKQTSALIPLCHPIPLDRVAVSLELVEPGWRVVVTATCVASGRTGVEMEALTAASLAALALYDMCKAVTRDIVIQDVRLLSKTGG"
    assert targets[0] == "PF12746.7"
    assert targets[1] == "PF01967.21"


@patch("deepproteo.cli.cmd_line_tokenize.parse_args")
def test_tokenize_with_mocked_out_parse_args(parse_args):
    """Test tokenize with mocked out parse args creates out file with correct contents."""

    out_file = "test_out_file.json"
    vocab_exclude = ["X", "Y", "Z"]

    parse_args.return_value = MagicMock(
        data=TEST_DATA_PATH,
        split="partition1",
        vocab_exclude=vocab_exclude,
        out_file=out_file
    )

    cmd_line_tokenize.tokenize()

    assert parse_args.call_count == 1
    assert os.path.isfile(out_file)

    with open(out_file, "r") as file:
        data = json.load(file)

    os.remove(out_file)

    assert data["word2id"] == {'A': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'H': 8, 'I': 9, 'K': 10, 'L': 11, 'M': 12, 'N': 13, 'P': 14, 'Q': 15, 'R': 16, 'S': 17, 'T': 18, 'V': 19, 'W': 20, '<pad>': 0, '<unk>': 1}
    assert data["word2id"]["<pad>"] == 0
    assert data["word2id"]["<unk>"] == 1

    assert data["fam2label"] == {'PF12746.7': 1, 'PF01967.21': 2, 'PF13649.6': 3, 'PF03587.14': 4, 'PF17189.4': 5, 'PF13443.6': 6, 'PF13977.6': 7, 'PF02595.15': 8, 'PF01403.19': 9, 'PF07969.11': 10, 'PF03479.15': 11, 'PF06282.11': 12, 'PF16153.5': 13, 'PF13720.6': 14, 'PF08390.11': 15, 'PF06422.12': 16, 'PF01956.16': 17, 'PF03600.16': 18, 'PF04855.12': 19, 'PF02861.20': 20, 'PF02469.22': 21, 'PF10914.8': 22, 'PF02625.16': 23, 'PF05389.12': 24, 'PF08393.13': 25, 'PF14329.6': 26, 'PF02508.14': 27, 'PF10568.9': 28, 'PF07907.11': 29, 'PF12060.8': 30, 'PF08438.10': 31, 'PF00237.19': 32, 'PF13556.6': 33, 'PF07788.11': 34, 'PF00358.20': 35, 'PF01035.20': 36, 'PF02755.15': 37, 'PF10431.9': 38, 'PF00687.21': 39, 'PF02574.16': 40, 'PF04791.16': 41, 'PF13821.6': 42, 'PF03537.13': 43, 'PF05013.12': 44, 'PF16026.5': 45, 'PF02643.15': 46, 'PF17125.5': 47, 'PF14924.6': 48, 'PF13254.6': 49, '<unk>': 0}
    assert data["fam2label"]["<unk>"] == 0

    for vocab in vocab_exclude:
        assert vocab not in data["word2id"]
