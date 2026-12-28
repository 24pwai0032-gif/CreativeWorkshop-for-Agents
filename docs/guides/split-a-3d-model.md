# Split a 3D model into its pieces

Many downloads hold a whole kit in one file, and scans come with crumbs that
float around the object. This gives every loose piece a file of its own.

```sh
bin/cw run 3d.mesh.split-parts kit.stl -o kit.zip
bin/cw run 3d.mesh.split-parts kit.stl --place ground --format 3mf -o plate.zip
bin/cw run 3d.mesh.split-parts chair.glb --format glb -o chair.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- `part-01` is the largest piece. `manifest.json` lists the size and the place
  of each one.
- By default a piece stays where it was, so that all of them still fit together.
  `--place ground` centres each piece and stands it on the floor, ready for a
  printing program.
- Pieces smaller than 1% of the largest are left out, and the result says how
  many. Use `--smallest 0` to keep everything, or `--smallest 50` to keep only
  the main object of a scan.
- The hollow inside a part stays with that part. It does not become a piece.
- STL stores no colours. Choose `glb` for painted or textured models.

Pieces that touch or overlap a little but were never joined count as separate.
If a solid object falls into hundreds of pieces, its triangles are not joined:
run `3d.mesh.repair` first.
