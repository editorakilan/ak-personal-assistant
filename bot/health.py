"""Lightweight HTTP health-check server for free cloud PaaS hosts (e.g. Render)."""

from __future__ import annotations

import asyncio
import logging
from typing import Callable

logger = logging.getLogger(__name__)


class HealthServer:
    """Minimal asyncio HTTP server responding 200 OK on / and /health."""

    def __init__(self, port: int, ping_fn: Callable[[], None] | None = None) -> None:
        self.port = port
        self.ping_fn = ping_fn
        self._server: asyncio.AbstractServer | None = None

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await asyncio.wait_for(reader.read(1024), timeout=5.0)
            status_line = "HTTP/1.1 200 OK\r\n"
            body = b'{"status":"ok"}'
            if self.ping_fn is not None:
                try:
                    await asyncio.to_thread(self.ping_fn)
                except Exception:
                    logger.warning("Health check DB ping failed", exc_info=True)
                    status_line = "HTTP/1.1 503 Service Unavailable\r\n"
                    body = b'{"status":"db_error"}'

            headers = (
                f"{status_line}"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(headers + body)
            await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, host="0.0.0.0", port=self.port)
        logger.info("Health server listening on 0.0.0.0:%s", self.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
