"""Serve the checkout for Hive replays with the packaged server's shared KV limit."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))
import server
import launch

REQUEST_LIMIT = launch.MAX_CONTEXT


class SharedPoolServer(server.Server):
    @property
    def max_tokens(self):
        return min(super().max_tokens, REQUEST_LIMIT)


if __name__ == "__main__":
    launch.MAX_CONTEXT = 524288
    server.Server = SharedPoolServer
    server.main()
