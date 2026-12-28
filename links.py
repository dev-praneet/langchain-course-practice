"""A second local MCP server. Extract the hostname without fetching the page."""

from urllib.parse import urlsplit

from fastmcp import FastMCP


server = FastMCP(name="links")

@server.tool()
def host(url: str) -> str:
    """Returns the hostname of an absolute documentation URL."""
    hostname = urlsplit(url=url).hostname

    if not hostname:
        raise ValueError("Pass an absolute URL with hostname")

    return hostname


if __name__ == "__main__":
    server.run(transport="stdio")
