# Traffic Detector Analysis & Prediction with Machine Learning (UTD19)

Analysis of London traffic detector data from **UTD19**, the largest open multi-city loop detector dataset ([utd19.ethz.ch](https://utd19.ethz.ch/)). The notebook clusters detectors by their traffic behaviour and trains a neural network that **predicts the readings of a broken detector** from the 5 detectors closest to it.

Course project: *Data Science and AI in Intelligent and Sustainable Mobility Systems*, Technische Hochschule Ingolstadt (THI).

## What the notebook does

1. **Data loading and filtering:** loads the detector positions and keeps only the London detectors.
2. **Map visualisation:** plots all London detectors on a Folium map and marks the broken detector.
3. **Nearest neighbours:** finds the 5 detectors closest to the broken one (Euclidean distance on latitude and longitude).
4. **Exploratory analysis:** computes the mean occupancy and mean flow per detector and shows them in a Plotly scatter plot.
5. **Clustering:** groups detectors with **K-Means (7 clusters)** and uses the **elbow method** to judge the number of clusters. The silhouette method is discussed as an alternative.
6. **Dataset creation:** builds input-output pairs (6,440 samples), one per time step of the broken detector. The inputs are the occupancy values of the 5 nearest detectors at the same day and interval.
7. **Neural network (PyTorch):** a fully connected regression network, 5 → 32 → 16 → 16 → 1 with ReLU.
8. **Training:** MSE loss, Adam optimizer (lr = 0.001), batch size 64, 100 epochs. The summed loss per epoch is stored in `loss_list` and plotted.

## Results

- The training loss dropped from **1.90** in epoch 1 to about **1e-6** by epoch 100.
- The loss curve and all other plots are saved in the notebook outputs.

> **Limitations:** In this version of the dataset code, the training target is the **mean occupancy of the 5 neighbouring detectors** (the line that uses the broken detector's own values is commented out). So the network learns to average its inputs, which explains the very low loss. Next steps would be to train on the broken detector's real measurements and to evaluate on a separate test set.

## Data

The dataset is **not included** in this repo. To run the notebook, download UTD19 from [utd19.ethz.ch](https://utd19.ethz.ch/) and put these files next to the notebook:

- `detectors_public.csv`: detector IDs and positions
- `data_london.csv`: London detector measurements (flow and occupancy), filtered from the UTD19 measurement data

The notebook also uses some helper files it creates itself (`mean_detectors.csv`, and the pickled `input` and `output`).

## Tech stack

Python · pandas · NumPy · scikit-learn (K-Means) · PyTorch · Plotly · Folium · Matplotlib
