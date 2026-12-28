# Find duplicate photos

Put the photos in a ZIP, folders and all, and run:

```sh
bin/cw run image.analyze.find-duplicates holiday.zip -o holiday-checked/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You get two files:

- a report with every group of copies, the one to keep, and what was skipped
- a ZIP of the photos without their copies, untouched and under their own names

Your own files are not changed or deleted.

Copies are found by what they show, so a photo sent through a chat app, made smaller
or saved as WebP counts as the same photo. The copy with the most pixels is kept, and
of those the biggest file. A photo cropped to another shape counts as a photo of its
own, and so does one product in two colours.

| `likeness` | What counts as a copy |
| --- | --- |
| `strict` | The same photo saved again. |
| `normal` | Also strong compression and small edits. |
| `loose` | Also photos that look very similar, such as a burst. Check the report before you delete anything. |

`exact` in the report is true when two files are the same byte for byte.
