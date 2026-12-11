# MRI-olives
Code and configuration files for olive MRI segmentation (YOLO26m-seg) and oil content estimation (Random Forest (RF) and Partial Least Squares (PLS) regression) using a deterministic 5-fold cross-validation partition grouped by physical tree (seed = 42, 20 trees).
## Repository Contents
JPG_Segmentation, PNG_Segmentation, TIFF_Segmentation scripts: Training, validation (COCO mAP and Dice), and out-of-fold mask generation per fold across image formats.
JPG_RF_PLS, PNG_RF_PLS, TIFF_RF_PLS scripts: Morphological and flesh signal intensity feature extraction, plus nested tree-grouped cross-validation for RF and PLS models against reference oil content (Soxhlet).
data.yaml: Ultralytics dataset configuration specifying data paths, number of classes (nc), and tissue class labels (flesh, pit). 
particion_20_arboles_json: Defines the deterministic 5-fold cross-validation assignment across the 20 physical trees so segmentation and regression models share identical tree-grouped splits.
