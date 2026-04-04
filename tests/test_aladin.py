from unittest.mock import patch, MagicMock

import pytest

from src.services.aladin import fetch_book_by_isbn
from src.types import BookData


MOCK_XML = """<?xml version="1.0" encoding="utf-8"?>
<object xmlns="http://www.aladin.co.kr/ttb/apiguide.aspx">
  <item>
    <title>테스트 책 제목</title>
    <author>테스트 저자</author>
    <pubDate>2024-01-01</pubDate>
    <description>테스트 설명</description>
    <isbn>1234567890</isbn>
    <isbn13>9781234567890</isbn13>
    <priceSales>15000</priceSales>
    <priceStandard>18000</priceStandard>
    <publisher>테스트 출판사</publisher>
    <cover>https://example.com/cover.jpg</cover>
    <salesPoint>100</salesPoint>
    <customerReviewRank>8</customerReviewRank>
  </item>
</object>
"""


class TestFetchBookByIsbn:
    @patch("src.services.aladin.requests.get")
    def test_returns_book_data(self, mock_get):
        mock_response = MagicMock()
        mock_response.content = MOCK_XML.encode("utf-8")
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = fetch_book_by_isbn("1234567890")

        assert isinstance(result, BookData)
        assert result.title == "테스트 책 제목"
        assert result.author == "테스트 저자"
        assert result.priceSales == "15000"

    @patch("src.services.aladin.requests.get")
    def test_returns_none_when_not_found(self, mock_get):
        empty_xml = """<?xml version="1.0" encoding="utf-8"?>
        <object xmlns="http://www.aladin.co.kr/ttb/apiguide.aspx"></object>"""
        mock_response = MagicMock()
        mock_response.content = empty_xml.encode("utf-8")
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = fetch_book_by_isbn("0000000000")
        assert result is None
