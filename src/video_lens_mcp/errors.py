from mcp.server.mcpserver.exceptions import ToolError


class VideoLensError(ToolError):
    """An error whose message may be shown to the AI; the SDK hides the details of all other exceptions."""
