import pytest

from csv_input import read_csv


ROWS = "id;metin\r\n1;Bugün hava güzel, değil mi?\r\n2;Où est la gare ?\r\n"


@pytest.mark.parametrize("encoding,name", [
    ("utf-8", "UTF-8"), ("utf-8-sig", "UTF-8"),
    ("cp1254", "Windows-1254"), ("utf-16", "UTF-16"),
])
def test_encodings_keep_accented_letters(encoding, name):
    frame, separator, used = read_csv(ROWS.encode(encoding))
    assert frame["metin"].tolist() == ["Bugün hava güzel, değil mi?", "Où est la gare ?"]
    assert (separator, used) == (";", name)


@pytest.mark.parametrize("separator", [",", ";", "\t"])
def test_separator_is_detected(separator):
    frame, used, _ = read_csv(f"id{separator}metin\n1{separator}merhaba\n".encode())
    assert used == separator
    assert frame.to_dict("list") == {"id": ["1"], "metin": ["merhaba"]}


def test_single_column_text_is_not_split_at_commas():
    frame, separator, _ = read_csv("metin\nBugün güzel, dışarı çıkalım\nMerhaba; nasılsın\n".encode())
    assert separator is None
    assert frame["metin"].tolist() == ["Bugün güzel, dışarı çıkalım", "Merhaba; nasılsın"]


def test_wrong_manual_separator_is_an_error():
    with pytest.raises(ValueError, match="Noktalı virgül"):
        read_csv(ROWS.encode(), separator=",")


@pytest.mark.parametrize("text", [
    "id,metin\n1,Bugün güzel, dışarı çıkalım\n",
    "id,metin\n1,merhaba\n2,Bugün güzel, dışarı çıkalım\n",
    'id,metin\n1,"kapanmayan tırnak\n',
])
def test_malformed_rows_are_an_error_instead_of_lost_text(text):
    with pytest.raises(ValueError, match="sütun yapısı bozuk"):
        read_csv(text.encode())


@pytest.mark.parametrize("data", [b"", b"  \n"])
def test_empty_file(data):
    with pytest.raises(ValueError, match="boş"):
        read_csv(data)
