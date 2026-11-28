# Skills, knowledge and connectors

## Skills

A skill is a procedure that Jarvis can load when a task needs it. Jarvis writes skills itself, and you can install more:

```bash
jarvis skills list
jarvis skills search pdf                # find skills in the public registry
jarvis skills add ./my-skill            # a folder with a SKILL.md, or a git URL
```

To write a skill yourself, see [EXTENDING.md](../EXTENDING.md).

## Knowledge base

Add your own documents, and Jarvis searches them when they can help. Text, Markdown, code, PDF, DOCX and HTML files work.

```bash
jarvis knowledge add ~/Documents/notes
jarvis knowledge search "invoice terms"
jarvis knowledge list
jarvis knowledge remove <source>
```

Search by keyword works at once. To search by meaning too, set an embedding model under `knowledge.embeddings` in the settings file, then run `jarvis knowledge reembed`.

## Connectors

A connector is an MCP server. Jarvis can use its tools.

```bash
jarvis connectors                       # show the connectors and their tools
jarvis connectors add files --command npx --arg=-y --arg @modelcontextprotocol/server-filesystem --arg .
jarvis connectors add remote --url https://example.com/mcp --header "Authorization: Bearer <token>"
jarvis connectors remove files
```

You can also set them in the settings file:

```yaml
connectors:
  files:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "."]
  remote:
    url: https://example.com/mcp
    headers: {Authorization: "Bearer ..."}
```

Connectors need the `connectors` extra. `jarvis browser-use` adds a connector for your Chrome (see [browser](browser.md)).

A skill or a connector is code and instructions from someone else. Read it before you install it.
