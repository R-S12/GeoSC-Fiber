# Dataset format

Arrange raw images by category under separate `train_images/` and `test_images/` roots.
Store manual test binary masks under `test_masks/` with matching relative names. The data
preparation entry accepts LabelMe/LabelPaw JSON or single-channel binary PNG masks.

A segmentation manifest contains `image_id,image_path,mask_path,class_name,group_id,split,
um_per_px,width,height,roi_path`. Image and mask paths are relative to the manifest directory
or absolute. Train rows have empty mask_path. Test rows require manual references. A region
of interest can exclude instrument footers consistently across methods. Preserve the ROI used
in the actual experiment when comparing to manuscript values.

`split_manifest.example.csv` illustrates the schema using example paths. Populate it with actual
files or generate a manifest with the preparation command in the main README.
The manuscript specifies 4,400 train, 260 test, and a separate 60-image measurement set.
Physical specimen grouping and biological independence should follow the actual source records.
Dataset redistribution terms and a download location remain to be supplied by the authors.
