#!/usr/bin/env bash
# Dataset download/preparation (C2, C10). Run on Colab/Kaggle from the repo root.
# Record the download date of each dataset in README.md (Datasets table).
set -euo pipefail
mkdir -p data && cd data

# 1) Grocery Products (George & Floerkemeier 2014) - gallery (Training/) + shelves (Testing/)
if [ ! -d Grocery_products ]; then
  pip -q install gdown
  gdown --fuzzy "https://drive.google.com/file/d/1vvB1hvKhr4pE8zUpPImlogA6kof-kLVN/view" -O GroceryProducts.zip
  unzip -q GroceryProducts.zip && rm GroceryProducts.zip
  # normalise folder name
  [ -d Grocery_products ] || mv "$(ls -d */ | grep -i grocery | head -1)" Grocery_products
fi

# 2) GP-180 annotations + planograms (Tonioni & Di Stefano 2017).
#    Download manually from https://alessiotonioni.github.io/publication/planogram  -> Planogram_Dataset/
#    then apply the fixes from https://gist.github.com/laitalaj/09778eab24c0d16b8447d6ca3360c7b2
if [ ! -d Planogram_Dataset ]; then
  echo ">> MANUAL STEP: put the GP-180 'Planogram_Dataset' folder (annotations/, planograms/) in data/"
fi

# 3) SKU-110K (Goldman et al. 2019) ~ 12 GB
if [ ! -d SKU110K_fixed ]; then
  wget -q --show-progress http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz
  tar -xzf SKU110K_fixed.tar.gz && rm SKU110K_fixed.tar.gz
fi
ls -la
