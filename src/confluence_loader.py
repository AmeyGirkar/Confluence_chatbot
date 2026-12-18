"""Confluence REST API client and HTML-to-text extractor."""

from dataclasses import dataclass
import re
from typing import Optional
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup
import requests


@dataclass
class ConfluenceDocument:
    """Normalized Confluence page representation."""

    page_id: str
    title: str
    content: str
    url: str
    space_key: str = ""
    space_name: str = ""
    version: int = 1
    last_updated: str = ""


def extract_page_id(page_id_or_url: str) -> str:
    """Extract a Confluence numeric page ID from a raw ID or page URL."""
    raw = page_id_or_url.strip()
    if not raw:
        raise ValueError("Confluence page ID or URL cannot be empty.")

    if raw.isdigit():
        return raw

    parsed = urlparse(raw)
    query_params = parse_qs(parsed.query)
    if "pageId" in query_params and query_params["pageId"]:
        candidate = query_params["pageId"][0].strip()
        if candidate.isdigit():
            return candidate

    match = re.search(r"/pages/(\d+)", parsed.path)
    if match:
        return match.group(1)

    raise ValueError(
        f"Could not extract a numeric Confluence page ID from '{page_id_or_url}'."
    )


def html_to_clean_text(html: str) -> str:
    """Convert Confluence storage HTML into structured plain text."""
    if not html:
        return ""

    soup = BeautifulSoup(html, "html.parser")

    # Remove script/style/macro metadata tags that add noise
    for tag in soup(["script", "style", "ac:parameter"]):
        tag.decompose()

    # Format headings with markdown markers so section context stays clear
    for level in range(1, 7):
        for heading in soup.find_all(f"h{level}"):
            text = heading.get_text(" ", strip=True)
            if text:
                heading.replace_with(f"\n{'#' * level} {text}\n")

    # Preserve list item boundaries
    for li in soup.find_all("li"):
        text = li.get_text(" ", strip=True)
        if text:
            li.replace_with(f"\n- {text}")

    # Format table rows cleanly
    for tr in soup.find_all("tr"):
        cells = [
            cell.get_text(" ", strip=True)
            for cell in tr.find_all(["th", "td"])
        ]
        cells = [c for c in cells if c]
        if cells:
            tr.replace_with("\n" + " | ".join(cells))

    raw_text = soup.get_text("\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


class ConfluenceLoader:
    """Fetch Confluence pages via REST API."""

    def __init__(
        self,
        base_url: str,
        username: str = "",
        api_token: str = "",
        timeout: int = 30,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        if not self.base_url:
            raise ValueError("Confluence base URL is required.")
        parsed = urlparse(self.base_url)
        if parsed.netloc.endswith(".atlassian.net") and not parsed.path:
            self.base_url = f"{self.base_url}/wiki"
        self._api_base_url = self.base_url
        self.username = username.strip()
        self.api_token = api_token.strip()
        self.timeout = timeout

    def _build_request_kwargs(self) -> dict:
        headers = {"Accept": "application/json"}
        auth: Optional[tuple[str, str]] = None

        if self.username and self.api_token:
            auth = (self.username, self.api_token)
        elif self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        return {"headers": headers, "auth": auth, "timeout": self.timeout}

    def _resolve_cloud_gateway_url(self) -> Optional[str]:
        """Resolve api.atlassian.com gateway URL for scoped Confluence Cloud tokens."""
        parsed = urlparse(self.base_url)
        if not parsed.netloc.endswith(".atlassian.net"):
            return None

        tenant_url = f"{parsed.scheme}://{parsed.netloc}/_edge/tenant_info"
        try:
            resp = requests.get(tenant_url, timeout=self.timeout)
            if not resp.ok:
                return None
            cloud_id = resp.json().get("cloudId")
            if cloud_id:
                return f"https://api.atlassian.com/ex/confluence/{cloud_id}/wiki"
        except Exception:
            return None
        return None

    def _request_json(self, path: str, params: dict) -> dict:
        """Execute a GET request against Confluence, with scoped-token gateway fallback."""
        kwargs = self._build_request_kwargs()
        endpoint = f"{self._api_base_url}{path}"
        response = requests.get(endpoint, params=params, **kwargs)

        if (
            response.status_code == 401
            and self._api_base_url == self.base_url
            and self.username
            and self.api_token
        ):
            gateway_url = self._resolve_cloud_gateway_url()
            if gateway_url:
                self._api_base_url = gateway_url
                endpoint = f"{self._api_base_url}{path}"
                response = requests.get(endpoint, params=params, **kwargs)

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            detail = (response.text or "").strip()
            if detail:
                raise requests.HTTPError(
                    f"{exc} — Server response: {detail[:300]}",
                    response=response,
                ) from exc
            raise

        return response.json()

    def _parse_page_payload(self, data: dict) -> ConfluenceDocument:
        page_id = str(data.get("id", ""))
        title = data.get("title", f"Page {page_id}")
        space = data.get("space", {}) or {}
        version_info = data.get("version", {}) or {}
        links = data.get("_links", {}) or {}

        webui_path = links.get("webui", "")
        base = links.get("base", self.base_url).rstrip("/")
        page_url = f"{base}{webui_path}" if webui_path else self.base_url

        html_body = (
            data.get("body", {}).get("storage", {}).get("value", "")
        )
        text_content = html_to_clean_text(html_body)

        return ConfluenceDocument(
            page_id=page_id,
            title=title,
            content=text_content,
            url=page_url,
            space_key=space.get("key", ""),
            space_name=space.get("name", ""),
            version=int(version_info.get("number", 1)),
            last_updated=version_info.get("when", ""),
        )

    def fetch_page(self, page_id_or_url: str) -> ConfluenceDocument:
        """Fetch a single Confluence page by ID or URL."""
        page_id = extract_page_id(page_id_or_url)
        payload = self._request_json(
            f"/rest/api/content/{page_id}",
            params={"expand": "body.storage,space,version"},
        )
        return self._parse_page_payload(payload)

    def fetch_space_pages(
        self, space_key: str, max_pages: int = 50
    ) -> list[ConfluenceDocument]:
        """Fetch pages from a Confluence space with pagination."""
        clean_key = space_key.strip()
        if not clean_key:
            raise ValueError("Confluence space key cannot be empty.")

        documents: list[ConfluenceDocument] = []
        start = 0

        while len(documents) < max_pages:
            limit = min(25, max_pages - len(documents))
            payload = self._request_json(
                "/rest/api/content",
                params={
                    "spaceKey": clean_key,
                    "type": "page",
                    "status": "current",
                    "expand": "body.storage,space,version",
                    "start": start,
                    "limit": limit,
                },
            )
            results = payload.get("results", [])
            if not results:
                break

            for item in results:
                doc = self._parse_page_payload(item)
                if doc.content:
                    documents.append(doc)

            if len(results) < limit:
                break
            start += len(results)

        return documents
