from src.types import BookData, BookImages, QualityGrade


class TestQualityGrade:
    def test_grade_values(self):
        assert QualityGrade.BEST.value == "최상"
        assert QualityGrade.GOOD.value == "상"
        assert QualityGrade.FAIR.value == "중"
        assert QualityGrade.REJECTED.value == "매입불가"

    def test_grade_from_string(self):
        assert QualityGrade("최상") == QualityGrade.BEST


class TestBookData:
    def test_from_dict(self):
        raw = {"title": "테스트 책", "author": "테스트 저자", "unknown_field": "무시"}
        book = BookData.from_dict(raw)
        assert book.title == "테스트 책"
        assert book.author == "테스트 저자"
        assert book.isbn == "N/A"

    def test_to_dict_roundtrip(self):
        book = BookData(title="테스트", author="저자")
        result = BookData.from_dict(book.to_dict())
        assert result.title == book.title
        assert result.author == book.author


class TestBookImages:
    def test_labels(self):
        assert len(BookImages.labels()) == 4
        assert "front_cover" in BookImages.labels()

    def test_labels_ko(self):
        ko = BookImages.labels_ko()
        assert ko["front_cover"] == "앞표지"
        assert ko["page_edges"] == "책배"
