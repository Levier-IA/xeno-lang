# Editor support (LSP)

`xl_lsp.py` is a Language Server Protocol server, also installed as the `xl-lsp` console command: editors get live
diagnostics from the same parser and checker as a real build
(`xlc.compile_source`). It speaks JSON-RPC over stdio, so it is
editor-agnostic.

What it does: full-text sync, diagnostics on open/change/save (one per
compile error, with the span of the failing token), clears on close.
Tested by `tests/test_lsp.py` (initialize -> clean file -> broken file ->
close).

## VS Code

Without an extension, a `.vscode/settings.json` cannot start an LSP by
itself; the two working options are:

1. Install the package with `pip install xl-lang`, then install a generic LSP
   client extension (e.g. "LSP client" style extensions) and point it at:
   - command: `xl-lsp`, args: `[]`, working dir: the project,
   - language id `xl`, file extension `.xl`.
2. Or use the diagnostics in the terminal: `python xlc.py file.xl -o file.c`.

## Neovim (0.11+, built-in LSP)

```lua
vim.lsp.config("xl", {
  cmd = { "xl-lsp" },
  filetypes = { "xl" },
  root_markers = { ".git" },
})
vim.lsp.enable("xl")
vim.filetype.add({ extension = { xl = "xl" } })
```

## Protocol surface

| Method | Behaviour |
|---|---|
| `initialize` | capabilities: `textDocumentSync: 1` (full), serverInfo `xl_lsp` |
| `textDocument/didOpen`, `didChange`, `didSave` | compile the buffer, publish diagnostics |
| `textDocument/didClose` | clears the diagnostics |
| `shutdown`, `exit` | clean stop |

Not implemented yet: completion, hover, go-to-definition, formatting,
incremental sync. The compiler already exposes the error spans they would
need.
