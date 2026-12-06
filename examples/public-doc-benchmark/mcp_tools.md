# MCP tools and host decisions

This benchmark note summarizes the official Model Context Protocol Python SDK tool documentation. An MCP server advertises tools with a name, description, and input schema. An MCP client can list those tools and call one by name with arguments. The server executes the requested operation and returns a tool result to the client. The protocol makes tools callable; the host or agent decides whether a particular user request needs a tool. A tool being available does not mean every request should invoke it.

For a retrieval server, `rag.search` should be used only when the question depends on indexed documents. It returns candidate evidence, not a user-facing answer. The harness may answer without retrieval when its general knowledge or the conversation is sufficient. When it does retrieve, the harness should check whether the returned passages actually support its answer and should say when the local index has no useful evidence.

Source: https://py.sdk.modelcontextprotocol.io/servers/tools/
