# Limitations

- Every image is assumed independent because the source dataset has no leaf ID.
- Segmented images may contain imperfect leaf extraction.
- Labelme polygons are approximate and are not guaranteed pixel-perfect.
- The fixed test split contains 64 annotated Late Blight images and 23 Healthy
  images; no split has been changed for the new pipeline.
- Healthy rows do not have persisted disease masks. Evaluation creates
  all-zero targets in memory and reports false-positive area separately.
- The current dataset audit finds unreferenced legacy mask PNGs. They are
  excluded through the manifest and are not deleted automatically.
- Input comparisons use image-level splits; the source has no leaf IDs, so
  distinct views of a leaf may occur across splits.
