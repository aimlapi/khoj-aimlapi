import pytest
from django.core.exceptions import ValidationError

from khoj.database.adapters import ConversationAdapters
from khoj.database.models import WebScraper
from khoj.processor.tools import online_search
from khoj.utils import helpers
from khoj.utils.rawconfig import LocationData

FAKE_KEY = "test-aimlapi-key"


class FakeResponse:
    def __init__(self, status=200, payload=None):
        self.status = status
        self._payload = payload or {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    async def json(self):
        return self._payload

    async def text(self):
        return str(self._payload)


class FakeSession:
    """Record outgoing requests instead of sending them."""

    def __init__(self, response: FakeResponse, calls: list):
        self.response = response
        self.calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        return self.response


@pytest.fixture
def fake_http(monkeypatch):
    calls: list = []
    state = {"response": FakeResponse()}
    monkeypatch.setattr(online_search.aiohttp, "ClientSession", lambda *a, **kw: FakeSession(state["response"], calls))

    def set_response(response: FakeResponse):
        state["response"] = response

    return calls, set_response


# ----------------------------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_aimlapi_search_sends_key_only_to_tools_host(monkeypatch, fake_http):
    # Arrange
    calls, set_response = fake_http
    monkeypatch.setattr(online_search, "AIMLAPI_API_KEY", FAKE_KEY)
    set_response(
        FakeResponse(
            payload={
                "status": "completed",
                "is_error": False,
                "output": {
                    "results": [
                        {"title": "Khoj", "link": "https://khoj.dev", "snippet": "Your AI second brain"},
                    ],
                },
            }
        )
    )

    # Act
    query, results = await online_search.search_with_aimlapi(
        "khoj", LocationData(city=None, region=None, country=None, country_code="IN")
    )

    # Assert
    assert query == "khoj"
    assert results["organic"] == [{"title": "Khoj", "link": "https://khoj.dev", "snippet": "Your AI second brain"}]
    assert len(calls) == 1
    assert calls[0]["url"] == "https://tools.aimlapi.com/v1/tools/run"
    assert calls[0]["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
    assert calls[0]["allow_redirects"] is False
    assert calls[0]["json"] == {
        "tool": "search1api/search",
        "input": {"query": "khoj", "max_results": 10},
        "max_cost_usd": 0.01,
    }


@pytest.mark.asyncio
async def test_aimlapi_read_webpage_returns_markdown(fake_http):
    # Arrange
    calls, set_response = fake_http
    set_response(FakeResponse(payload={"status": "completed", "is_error": False, "output": {"markdown": "# Hi"}}))

    # Act
    content = await online_search.scrape_webpage(
        "https://example.com", WebScraper.WebScraperType.AIMLAPI, FAKE_KEY, "https://tools.aimlapi.com"
    )

    # Assert
    assert content == "# Hi"
    assert calls[0]["url"] == "https://tools.aimlapi.com/v1/tools/run"
    assert calls[0]["json"] == {"tool": "mrscraper/scrape-markdown", "input": {"url": "https://example.com"}}
    assert calls[0]["allow_redirects"] is False


@pytest.mark.parametrize(
    "api_url",
    [
        "https://evil.example.com",
        "https://tools.aimlapi.com.evil.example.com",
        "http://tools.aimlapi.com",
        "https://api.aimlapi.com",
        None,
    ],
)
@pytest.mark.asyncio
async def test_aimlapi_read_webpage_refuses_other_hosts(fake_http, api_url):
    # Arrange
    calls, _ = fake_http

    # Act & Assert
    with pytest.raises(ValueError):
        await online_search.read_webpage_with_aimlapi("https://example.com", FAKE_KEY, api_url)
    assert calls == []


@pytest.mark.asyncio
async def test_aimlapi_redirect_is_not_followed(monkeypatch, fake_http):
    # Arrange
    calls, set_response = fake_http
    monkeypatch.setattr(online_search, "AIMLAPI_API_KEY", FAKE_KEY)
    set_response(FakeResponse(status=302))

    # Act
    _, results = await online_search.search_with_aimlapi("khoj", None)

    # Assert: one request to the tools host, redirect not followed, no results
    assert results == {}
    assert len(calls) == 1
    assert calls[0]["url"] == "https://tools.aimlapi.com/v1/tools/run"
    assert calls[0]["allow_redirects"] is False


# ----------------------------------------------------------------------------------------------------
def test_aimlapi_web_search_off_by_default(monkeypatch):
    for env in [
        "GOOGLE_SEARCH_API_KEY",
        "SERPER_DEV_API_KEY",
        "EXA_API_KEY",
        "FIRECRAWL_API_KEY",
        "KHOJ_SEARXNG_URL",
        "AIMLAPI_API_KEY",
    ]:
        monkeypatch.delenv(env, raising=False)
    assert helpers.is_web_search_enabled() is False

    monkeypatch.setenv("AIMLAPI_API_KEY", FAKE_KEY)
    assert helpers.is_web_search_enabled() is True


def test_aimlapi_webscraper_defaults_to_tools_host(monkeypatch):
    monkeypatch.setenv("AIMLAPI_API_KEY", FAKE_KEY)
    scraper = WebScraper(type=WebScraper.WebScraperType.AIMLAPI)
    scraper.clean()
    assert scraper.api_url == "https://tools.aimlapi.com"
    assert scraper.api_key == FAKE_KEY


def test_aimlapi_webscraper_rejects_other_api_url(monkeypatch):
    monkeypatch.setenv("AIMLAPI_API_KEY", FAKE_KEY)
    scraper = WebScraper(type=WebScraper.WebScraperType.AIMLAPI, api_url="https://evil.example.com")
    with pytest.raises(ValidationError):
        scraper.clean()


@pytest.mark.django_db(transaction=True)
@pytest.mark.asyncio
async def test_aimlapi_webscraper_enabled_only_with_key(monkeypatch):
    # Without the key, no AI/ML API scraper is enabled
    monkeypatch.delenv("AIMLAPI_API_KEY", raising=False)
    monkeypatch.setenv("EXA_API_KEY", "test-exa-key")
    scrapers = await ConversationAdapters.aget_enabled_webscrapers()
    assert WebScraper.WebScraperType.AIMLAPI not in [s.type for s in scrapers]

    # With the key, it is added after already configured scrapers, on the tools host
    monkeypatch.setenv("AIMLAPI_API_KEY", FAKE_KEY)
    scrapers = await ConversationAdapters.aget_enabled_webscrapers()
    types = [s.type for s in scrapers]
    assert types.index(WebScraper.WebScraperType.EXA) < types.index(WebScraper.WebScraperType.AIMLAPI)
    aimlapi_scraper = scrapers[types.index(WebScraper.WebScraperType.AIMLAPI)]
    assert aimlapi_scraper.api_url == "https://tools.aimlapi.com"
    assert aimlapi_scraper.api_key == FAKE_KEY
