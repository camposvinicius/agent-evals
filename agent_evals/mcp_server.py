"""MCP server exposing the catalog tools over the Model Context Protocol.

The three functions below are the *same* functions the eval harness calls directly
(`agent_evals.tools`), so there is one source of truth: run them in-process for the
evals, or over MCP for any MCP client (Claude Desktop, the Anthropic SDK, etc.).

    pip install -e ".[mcp]"
    python -m agent_evals.mcp_server      # stdio transport
"""

from mcp.server.fastmcp import FastMCP

from agent_evals import tools

mcp = FastMCP("agent-evals-catalog")


@mcp.tool()
def search_products(query: str) -> dict:
    """Search the product catalog by free text; returns matches with a relevance score."""
    return tools.search_products(query)


@mcp.tool()
def get_product(product_id: str) -> dict:
    """Fetch the full record (price, stock, attributes, warranty) for a product id."""
    return tools.get_product(product_id)


@mcp.tool()
def get_return_policy() -> dict:
    """Return the store's return / refund policy."""
    return tools.get_return_policy()


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
