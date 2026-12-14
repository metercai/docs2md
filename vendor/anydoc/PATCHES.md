# Vendored anydoc 0.2.5 — local patches

Upstream: https://github.com/firecrawl/anydoc (MIT, see LICENSE), 0.2.5.
Vendored because docs2md embeds it in the single binary and needs the PDF
frontend out of the way: PDFs go through docs2md's own L0/L1/L2 pipeline.

Delta from upstream:

1. `src/formats/pdf.rs` removed together with the `pdf-inspector` dependency.
   `Format::Pdf` is still *detected* (the document-type switch has to tell a
   PDF from an Office/ODF/EPUB/CSV file) but `to_markdown*` returns
   `ConvertError::Unsupported` for it instead of converting.
2. `[workspace]`, `[dev-dependencies]` (insta/sha2, used only by the upstream
   integration tests) and `[profile.release]` dropped from `Cargo.toml`.
3. Doc comments referring to pdf-inspector reworded to describe (1).

To re-vendor: copy `src/`, `LICENSE`, `README.md` and `Cargo.toml` from the
upstream tag, re-apply 1-3.
