import pytest

from app.core.errors import ValidationFailure
from app.document_processing.validation import validate_upload
from tests.helpers import make_docx, make_text_pdf

ALLOWED = ("pdf", "docx", "txt", "csv", "xlsx")
MB = 1024 * 1024


def test_accepts_real_pdf_and_returns_hash():
    v = validate_upload("a.pdf", make_text_pdf(["hello"]), ALLOWED, MB)
    assert v.extension == "pdf" and len(v.sha256) == 64


def test_same_bytes_same_hash():
    data = make_text_pdf(["hello"])
    assert validate_upload("a.pdf", data, ALLOWED, MB).sha256 == validate_upload("b.pdf", data, ALLOWED, MB).sha256


@pytest.mark.parametrize("name", ["virus.exe", "noext", "../../etc/passwd.txt", "a\\b.txt", ".hidden.txt", ""])
def test_rejects_bad_names_and_types(name):
    with pytest.raises(ValidationFailure):
        validate_upload(name, b"hello", ALLOWED, MB)


def test_rejects_empty_and_oversized():
    with pytest.raises(ValidationFailure, match="empty"):
        validate_upload("a.txt", b"", ALLOWED, MB)
    with pytest.raises(ValidationFailure, match="limit"):
        validate_upload("a.txt", b"x" * 20, ALLOWED, 10)


def test_rejects_fake_pdf():
    with pytest.raises(ValidationFailure, match="real .pdf"):
        validate_upload("a.pdf", b"this is not a pdf", ALLOWED, MB)


def test_rejects_zip_renamed_to_docx():
    import io, zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("hello.txt", "hi")
    with pytest.raises(ValidationFailure, match="valid .docx"):
        validate_upload("a.docx", buf.getvalue(), ALLOWED, MB)


def test_accepts_real_docx():
    assert validate_upload("a.docx", make_docx(["hi"]), ALLOWED, MB).extension == "docx"


def test_rejects_binary_text_file():
    with pytest.raises(ValidationFailure, match="Binary"):
        validate_upload("a.txt", b"abc\x00def", ALLOWED, MB)
