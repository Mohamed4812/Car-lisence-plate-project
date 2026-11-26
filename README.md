# Car License Plate Detection

AIE231 Neural Networks project.

## Problem statement

**User:** a parking-gate / traffic-camera system that must find the license plate in a car photo before reading it.

**Model predicts:** the plate bounding box `[xmin, ymin, xmax, ymax]`, as fractions of the image width and height (each in 0..1).

**Cost of a wrong prediction:** a box that misses the plate (low IoU) means the plate text cannot be read afterwards. A box that is too big or too small makes the reader fail too, so we need tight boxes, not just roughly right ones.

| Item | Choice |
|---|---|
| Input | `(128, 128, 3)` RGB image, pixels scaled to 0..1 |
| Output | 4 numbers in 0..1 |
| Loss | MSE on the 4 coordinates |
| Primary metric | Mean IoU |
| Secondary metrics | share of images with IoU >= 0.5, MAE and RMSE in pixels |

## Dataset

TODO: add the dataset link (see `data/README.md`).

## Setup

~~~bash
pip install -r requirements.txt
~~~

## How to run

TODO: filled in as the project grows.

## Team

Member 1 to Member 4 (TODO: add names).
