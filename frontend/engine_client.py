"""A small synchronous client for the Engine's MCP tools."""

import asyncio
import time
from typing import Any

import httpx
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

REQUEST_TIMEOUT_SECONDS = 180
WAKE_TIMEOUT_SECONDS = 120


class EngineUnavailable(Exception):
    """The Engine did not respond, or it refused the call."""


class EngineClient:
    def __init__(self, url: str, api_key: str) -> None:
        self.url = url
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def is_awake(self) -> bool:
        try:
            return httpx.get(httpx.URL(self.url).join("/healthz"), timeout=30).status_code == 200
        except httpx.HTTPError:
            return False

    def wait_until_awake(self, timeout: float = WAKE_TIMEOUT_SECONDS) -> None:
        """The hosted Engine sleeps when idle and answers 502 while it starts."""
        deadline = time.monotonic() + timeout
        while not self.is_awake():
            if time.monotonic() > deadline:
                raise EngineUnavailable(f"No response from the Engine at {self.url}")
            time.sleep(2)

    def ask(self, collection_id: str, question: str, options: dict[str, Any]) -> dict[str, Any]:
        return self._call(
            "ask", {"collection_id": collection_id, "question": question, "options": options}
        )

    def approve_sql(self, query_id: str, approve: bool) -> dict[str, Any]:
        return self._call("approve_sql", {"query_id": query_id, "approve": approve})

    def _call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            result = asyncio.run(self._call_async(tool, arguments))
        except Exception as error:
            raise EngineUnavailable(f"The connection to the Engine failed: {error}") from error
        if result.is_error:
            raise EngineUnavailable(" ".join(getattr(part, "text", "") for part in result.content))
        return result.structured_content

    async def _call_async(self, tool: str, arguments: dict[str, Any]) -> Any:
        async with httpx.AsyncClient(headers=self._headers, timeout=REQUEST_TIMEOUT_SECONDS) as http:
            async with Client(streamable_http_client(self.url, http_client=http)) as client:
                return await client.call_tool(tool, arguments)
