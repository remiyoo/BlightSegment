# Limitations

- Every image is assumed independent because the source dataset has no leaf ID.
- Segmented images may contain imperfect leaf extraction.
- Labelme polygons are approximate and are not guaranteed pixel-perfect.
- The test split contains 64 annotated Late Blight images.
- Healthy images currently use no disease mask and are not included in
  late-blight-only classical pixel metrics.
