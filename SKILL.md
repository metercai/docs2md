---
name: docs2md
description: Convert a document (PDF, Word, PowerPoint, Excel, OpenDocument, RTF, EPUB, CSV) to GitHub-Flavored Markdown with one binary. Use when a task needs the text/structure of a document, when a PDF must be read without a cloud OCR service, or when a scanned/image page has to be handed to a VLM.
---

# docs2md

`docs2md` reads a document and prints Markdown. No config file is required for
the default path (native text → embedded OCR), and nothing is uploaded anywhere
unless you point it at a VLM.

## Invoke

```sh
docs2md <input>                     # Markdown → stdout
docs2md <input> -o <output.md>      # Markdown → file
docs2md <input> --no-markers        # drop the per-page <!-- page:N --> comments
docs2md <input> --pages 1,5,9       # PDF only: just these pages
docs2md <input> --blocks out.json   # + per-page layout blocks (label, bbox, text)
```

**stdout is the document, stderr is the log.** Progress lines (`[l0] … pages in
12ms`, `[p3] … => L1-indra`, `[done] …`) always go to stderr, so
`docs2md file.pdf | head -50` and `docs2md file.docx > out.md` are safe.
Exit code is 0 on success, 1 when the input cannot be read/converted, 2 on a bad
invocation.

## Inputs

| Extension | Reader |
|---|---|
| `.pdf` | L0 native text → L1 embedded Indra OCR → L2 VLM (when configured) |
| `.doc` `.docx` `.docm` `.odt` `.rtf` `.epub` | container parse (no OCR) |
| `.ppt` `.pps` `.pot` `.pptx` `.pptm` `.ppsx` `.ppsm` `.odp` | container parse |
| `.xls` `.xlsx` `.xlsm` `.xlsb` `.ods` `.csv` | container parse → GFM tables |

The format is detected from the **content**, not the file name.

## Optional VLM tier

A page that no local engine can read (an image table, handwriting, a degraded
scan) can go to an OpenAI-compatible VLM. Point it at a service per call:

```sh
docs2md scan.pdf --vlm-url http://127.0.0.1:8080 --vlm-token "$VLM_TOKEN"
```

`--vlm-token` sends `Authorization: Bearer <token>` on both the `/health` probe
and the chat call. With `[l2] token` in the config you can leave it out.

or persist it in a config file (`[l2] base_url`). The model name is the
service's business, not a per-call option. With no VLM
configured the tier is inert: the page keeps its best local reading and carries
an explanatory `<!-- … -->` note — never an empty file.

## Recipes

```sh
# one document to Markdown in a variable
md="$(docs2md report.pdf)"

# a Word contract, tables intact
docs2md contract.docx -o contract.md

# a 200-page report, page range only
docs2md report.pdf --pages 1,2,3 -o preview.md

# structure for a downstream layout consumer
docs2md report.pdf --blocks report.blocks.json > report.md

# scanned pages through a local VLM
docs2md scans.pdf --vlm-url http://127.0.0.1:8080 -o scans.md
```

## Notes for agents

* Prefer `-o` over shell redirection when the Markdown must survive exactly:
  both work, but `-o` also creates the parent directory and reports a write
  error instead of failing silently.
* Check stderr for `[warn] N page(s) need a higher-tier OCR model` — that is
  the signal that a VLM (`--vlm-url`) would improve the result.
* `libpdfium.so` must be reachable at runtime (next to the binary, via
  `$PDFIUM_LIB_PATH`, or in `./target/pdfium`); the multi-format front end and
  the L0 text path work without any model file.
* Long documents: `[route] parallel_threads` (config) trades memory for speed
  (~1.1 GB per worker); the CLI defaults are a good starting point.
