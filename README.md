# Project Urban

Urban expansion prediction in Dubai using satellite imagery, machine learning, and deep learning.

## Overview

Project Urban is a geospatial machine learning pipeline designed to analyze and predict urban expansion in Dubai using satellite data.

The project integrates:
- remote sensing (Sentinel-2)
- geospatial processing (Google Earth Engine)
- supervised machine learning (Random Forest)
- deep learning (CNN)
- interactive visualization

to model how built-up areas evolve over time and to forecast future urban growth.

## Objectives

- Classify built vs non-built land for 2018 and 2024  
- Learn historical transition patterns (2018 → 2024)  
- Predict urban expansion for 2027  
- Validate dataset consistency using deep learning  
- Build a visualization system for interpreting results  

## Data Pipeline (GEE)

### Data Sources

- Sentinel-2 Surface Reflectance (2018, 2024)  
- SRTM elevation data  

### Preprocessing

- Cloud masking using SCL band  
- CLOUDY_PIXEL_PERCENTAGE < 20%  
- Median compositing for stable yearly representation  

### Feature Engineering

The following indices were computed:

- **NDBI** → built-up detection  
- **NDVI** → vegetation  
- **MNDWI** → water bodies  

### Landscape Constraints

To ensure realistic predictions, non-buildable regions were removed:

- Slope mask (< 5°)  
- Sand filtering (SWIR threshold)  
- Water masking (MNDWI)  

Only physically buildable land is considered by the model.

## Urban Growth Model (Random Forest)

### Training Setup

- 50-tree Random Forest  
- Stratified sampling (~5000 points)  
- 80/20 train-test split  

### Input Features

- Spectral (2018 baseline): NDBI, NDVI, MNDWI  
- Topographic: SRTM elevation  
- Temporal: constant year indicator (`end_lulc` and `transition` excluded from predictor bands)  

### Output

- Built vs non-built classification  
- Learned transition patterns  

### Prediction

The model predicts:
- built-up areas in 2024  
- future expansion for 2027  

## Results

### Built Area Estimates

| Year | Built Area (ha) |
|------|----------------|
| 2018 | 137,653.99 |
| 2024 | 155,211.01 |
| 2027 (Predicted) | 157,765.33 |

**New Growth (2024 → 2027): 2,554.32 ha (~2,554 ha)**

### Interpretation

- Rapid expansion between 2018–2024  
- Slower projected growth due to physical constraints  
- Growth concentrated near existing urban regions  

## Urban Expansion Area Summary

![Dubai Built-Up Area and 2027 Forecast](outputs/maps/predicted_build_final.png)

The chart summarizes the GEE Sentinel-2 + Random Forest built-area trajectory from 2018 to 2027 under terrain, sand, and water constraints.

## Deep Learning Consistency Check (CNN)

### Purpose

The CNN (`CNN_Urban_Expansion_Model.py`) does **not validate the Random Forest model directly**.

Instead, it checks:
> whether RGB satellite imagery aligns consistently with the generated built/not-built labels

### Dataset & Splitting

- 2024 satellite GeoTIFF (`--tif`) sliced into 64×64 RGB tiles  
- Tiles labeled based on built mask (>10% threshold)  
- Spatial-block train/validation split (`StratifiedGroupKFold` over 4×4 tile blocks) to avoid adjacent-tile leakage  
- Separate `UrbanTileDataset` instances keep `train_transform` (resized + augmented) and `val_transform` (deterministic) isolated  

### Model & Metrics

- ResNet-18 (`torchvision.models.resnet18`, ImageNet pretrained)  
- 2-class classification head, batch size 16, 5 epochs  
- Evaluates Accuracy, Precision, Recall, F1, IoU (Jaccard), and PR-AUC alongside the confusion matrix  

### Note on Pre-Fix Results

An earlier Colab prototype run (`outputs/CNN_model/CNN_Graph.png`) logged ~95.5% validation accuracy, but used a naive random tile split and a shared-dataset `transform` mutation that overwrote training augmentations. Because the source GeoTIFF (`Dubai_Full_Map_2024_revised.tif`) is not stored in this repository, post-fix ResNet-18 metrics have not been re-measured on the full Dubai raster.  

## Visualization & Dashboard

An interactive dashboard was developed to:

- compare 2018, 2024, and 2027 maps  
- visualize expansion hotspots  
- inspect transitions and masks  
- explore spatial patterns  

Dashboard link:  
https://hussainsabuwala04.users.earthengine.app/view/project-urban

## Tech Stack

- Google Earth Engine (JavaScript API)
- Python (data preprocessing)
- Random Forest
- Sentinel-2 imagery
- SRTM elevation data
-  ResNet-18 (CNN) 

## Key Insights

- Urban expansion follows existing infrastructure  
- Physical constraints significantly limit future growth  
- Machine learning effectively captures transition dynamics  
- Deep learning confirms dataset consistency  

## Limitations

- CNN uses GEE-derived labels (not independent ground truth)  
- No socio-economic or policy data included  
- Model does not account for zoning or infrastructure plans  

## Future Work

- Incorporate transportation and planning data  
- Use U-Net for pixel-level segmentation  
- Add multi-temporal modeling  
- Improve hotspot detection  

## Testing

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

## Conclusion

This project demonstrates a full geospatial AI pipeline combining:

- remote sensing  
- machine learning  
- deep learning  
- interactive visualization  

to analyze and predict urban expansion in Dubai.

The framework is scalable and can be extended to other cities and planning applications.
