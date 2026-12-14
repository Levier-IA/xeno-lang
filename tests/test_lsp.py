#!/usr/bin/env python3
"""Protocol test for xl_lsp.py: initialize, diagnostics on open/change, shutdown.

Run: python tests/test_lsp.py
"""
import json
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Client:
    def __init__(self) -> None:
        self.p = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "xl_lsp.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def send(self, msg: dict) -> None:
        body = json.dumps(msg).encode()
        self.p.stdin.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
        self.p.stdin.flush()

    def recv(self) -> dict:
        headers = {}
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise EOFError("server closed the stream")
            line = line.strip()
            if not line:
                break
            k, v = line.split(b":", 1)
            headers[k.lower()] = v.strip()
        return json.loads(self.p.stdout.read(int(headers[b"content-length"])))

    def close(self) -> None:
        try:
            self.send({"jsonrpc": "2.0", "id": 99, "method": "shutdown"})
            self.recv()
            self.send({"jsonrpc": "2.0", "method": "exit"})
            self.p.wait(timeout=10)
        finally:
            for s in (self.p.stdin, self.p.stdout, self.p.stderr):
                s.close()


GOOD = "fn add(a: f32[8], b: f32[8]) -> f32 {\n  let s: f32 = 0.0\n  for i in 0..8 { s += a[i] + b[i] }\n  return s\n}\n"
BAD = "fn add(a: f32[8], b: f32[8]) -> f32 {\n  let s: f32 = 0.0\n  for i in 0..8 { s += a[i] + c[i] }\n  return s\n}\n"


class TestLsp(unittest.TestCase):
    def test_protocol(self):
        c = Client()
        try:
            c.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"processId": None, "rootUri": None, "capabilities": {}}})
            init = c.recv()
            self.assertEqual(init["id"], 1)
            self.assertEqual(init["result"]["serverInfo"]["name"], "xl_lsp")
            self.assertEqual(init["result"]["capabilities"]["textDocumentSync"], 1)
            c.send({"jsonrpc": "2.0", "method": "initialized", "params": {}})

            uri = "file:///tmp/test.xl"
            c.send({"jsonrpc": "2.0", "method": "textDocument/didOpen",
                    "params": {"textDocument": {"uri": uri, "languageId": "xl",
                                                "version": 1, "text": GOOD}}})
            good = c.recv()
            self.assertEqual(good["method"], "textDocument/publishDiagnostics")
            self.assertEqual(good["params"]["diagnostics"], [])

            c.send({"jsonrpc": "2.0", "method": "textDocument/didChange",
                    "params": {"textDocument": {"uri": uri, "version": 2},
                               "contentChanges": [{"text": BAD}]}})
            bad = c.recv()
            diags = bad["params"]["diagnostics"]
            self.assertEqual(len(diags), 1, diags)
            d = diags[0]
            self.assertIn("c", d["message"])
            self.assertEqual(d["range"]["start"]["line"], 2)  # 0-based line of the error
            self.assertEqual(d["source"], "xlc")

            c.send({"jsonrpc": "2.0", "method": "textDocument/didClose",
                    "params": {"textDocument": {"uri": uri}}})
            closed = c.recv()
            self.assertEqual(closed["params"]["diagnostics"], [])
        finally:
            c.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
