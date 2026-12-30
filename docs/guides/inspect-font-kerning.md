# Inspect font kerning pairs and quality

Check whether a font has proper kerning before shipping it in a brand kit,
website, or layout. This inspects both OpenType pair positioning (specific
pairs and class-based kerning) and legacy kerning tables, then reports pair
counts, tightest and widest adjustments, script coverage, and an audit of
classic Latin pairs such as `AV`, `To`, `We`, `LT`, and `Va`.

```sh
bin/cw run font.inspect.kerning MyFont.ttf -o kerning.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- **Tables and effective source.** Modern apps prefer OpenType `GPOS` kerning
  over the legacy `kern` table. The report inspects both and flags fonts that
  rely only on legacy kerning or have mismatched tables.
- **Common pair audit.** By default, 32 classic Latin pairs are checked so you
  can spot missing kerning at a glance. Pass `--audit-pairs "AV,To,We,LT"` to
  check your own list of two-character pairs instead.
- **Script filtering.** Pass `--script latn` to inspect only the kerning
  lookups active for a specific script tag.
- **Direction.** Use `--direction vertical` or `--direction both` to inspect
  vertical kerning alongside horizontal pairs.
- **Full export.** Pass `--include-all-pairs true` to include every resolved
  pair in the JSON output, or adjust `--top-pairs` to control how many
  tightest and widest pairs are shown.
