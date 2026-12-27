# Make sprite sheets from a video

Use this local FFmpeg step to sample frames across a video and lay them out as sprite sheets. The result is a ZIP archive. Try it from the repository root.

```sh
bin/cw run video.frames.to-sprite-sheet conformance/fixtures/video/clip.mp4 -o sprites.zip
bin/cw run video.frames.to-sprite-sheet conformance/fixtures/video/clip.mp4 --frames 8 --columns 4 --padding 4 -o grid.zip
bin/cw run video.frames.to-sprite-sheet conformance/fixtures/video/clip.mp4 --frames 24 --max_rows 2 --columns 4 -o sheets.zip
```

The archive contains `sprite-001.png`, and `sprite-002.png` when the frames need another sheet, plus `atlas.json`. Each atlas frame has `name`, `sheet`, `x`, `y`, `w`, `h` and `time` in seconds, so a player or the sprite unpacker can find that moment.

- `frames` is how many frames to sample, from 1 to 120, default 12. They are spread evenly across the clip. If the video has fewer frames, only those frames are kept.
- `columns` is how many tiles sit across a sheet, from 1 to 12. Omit it, or use 0, to pick a compact grid.
- `tile_width` is the width of each tile, from 32 to 480, default 160. The height follows the picture.
- `padding` is the transparent gap between tiles and around the sheet, from 0 to 16, default 0.
- `max_rows` is the most rows on one sheet, from 1 to 12, default 8. Extra frames continue on the next sheet.
- A silent video works the same way, because sound is not used. Odd picture sizes are fine.
