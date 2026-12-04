# DBSCAN Hotspot Explorer – Mumbai

**Geospatial Street Incident Clustering and Analysis – Mumbai**

## 1. Project Introduction
Urban street incident management requires identifying high-density geographical hotspots where incidents frequently occur. **DBSCAN Hotspot Explorer** applies Density-Based Spatial Clustering of Applications with Noise (DBSCAN) using Haversine distance to uncover street incident hotspots across Mumbai from historical incident reports.

## 2. Problem Statement
Traditional clustering algorithms like K-Means require specifying the number of clusters in advance and struggle with irregularly shaped geographical zones and outliers. Street incident data contains spatial noise (isolated incidents) and arbitrary-shaped hotspots along roads and neighborhoods. We need a density-based geospatial clustering pipeline and interactive dashboard to:
- Automatically discover incident hotspots without pre-specifying cluster counts.
- Separate isolated noise incidents (`-1`) from dense clusters.
- Allow interactive exploration of Epsilon (radius in km) and Minimum Samples parameters.

## 3. Objectives
- Inspect and validate the existing Mumbai street incident dataset (`1,200` records).
- Convert latitude/longitude coordinates to radians and apply Scikit-learn DBSCAN with the Haversine metric.
- Conduct parameter sensitivity experiments (Epsilon and Minimum Samples), including zero-cluster edge cases.
- Build an interactive Mumbai street map using Folium and Streamlit-Folium.
- Deliver a clean, responsive Streamlit dashboard with analytics and CSV export.

## 4. Technology Stack
- **Language:** Python 3
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`DBSCAN` with `haversine` metric)
- **Geospatial Mapping:** Folium, Streamlit-Folium
- **Dashboard:** Streamlit
- **Visualization:** Matplotlib, Seaborn
- **Configuration Persistence:** Joblib

## 5. Dataset Description
The project uses the existing `dataset/incident_reports.csv` (1,200 records, 7 columns):
- `incident_id`: Unique identifier for each incident (e.g., `INC0001`)
- `latitude`: Geographical latitude (Mumbai range: `18.8957` to `19.2412`)
- `longitude`: Geographical longitude (Mumbai range: `72.8033` to `72.9477`)
- `incident_type`: Category of street incident (8 types: Theft, Traffic Accident, Public Disturbance, Harassment, Vehicle Theft, Burglary, Robbery, Vandalism)
- `incident_date`: Date of the incident
- `incident_time`: Time of the incident
- `area`: Mumbai locality/neighborhood (16 areas including Andheri, Lower Parel, Kurla, Dadar, Borivali, Ghatkopar, Bandra, etc.)

## 6. DBSCAN Methodology
1. **Coordinate Conversion:** Latitude and longitude are converted from degrees to radians (`np.radians`).
2. **Distance Metric:** Haversine distance computes great-circle distances on a sphere.
3. **Epsilon Conversion:** The radius $\epsilon$ in kilometres is converted to radians using Earth's mean radius ($R = 6371.0088\text{ km}$):
   $$\epsilon_{\text{rad}} = \frac{\epsilon_{\text{km}}}{6371.0088}$$
4. **Clustering:** `DBSCAN(eps=eps_rad, min_samples=min_samples, metric='haversine', algorithm='ball_tree')` assigns cluster IDs (`0, 1, 2, ...`) to dense regions and `-1` to noise points.

## 7. Project Structure
```
DBSCAN-Hotspot-Explorer/
│
├── dataset/
│   └── incident_reports.csv
│
├── outputs/
│   ├── clustered_data.csv
│   ├── clusters.csv
│   ├── noise_data.csv
│   ├── k_evaluation.csv
│   ├── model_comparison.csv
│   ├── train_data.csv
│   ├── test_data.csv
│   ├── not_trained_data.csv
│   └── dbscan_results.zip
│
├── notebooks/
│   └── DBSCAN_Analysis.ipynb
│
├── screenshots/
│   ├── small_radius.png
│   ├── large_radius.png
│   └── dashboard.png
│
├── app.py
├── dbscan_model.pkl
├── requirements.txt
└── README.md
```

## 8. Installation Instructions
```bash
pip install -r requirements.txt
```

## 9. How to Run the Notebook
Open and execute `notebooks/DBSCAN_Analysis.ipynb` in Jupyter Notebook, JupyterLab, or VS Code:
```bash
jupyter notebook notebooks/DBSCAN_Analysis.ipynb
```

## 10. How to Launch Streamlit
```bash
streamlit run app.py
```

## 11. Parameter Explanation
- **Epsilon ($\epsilon$, km):** Maximum search radius around a point. Smaller values create tight, localized hotspots and more noise; larger values merge nearby hotspots into broader zones.
- **Minimum Samples (`min_samples`):** Minimum number of incidents required within $\epsilon$ to form a core point. Higher values require denser concentrations and classify sparser areas as noise (`-1`).

## 12. Screenshots
- `screenshots/small_radius.png` – Clustering with a small Epsilon radius
- `screenshots/large_radius.png` – Clustering with a larger Epsilon radius
- `screenshots/dashboard.png` – Streamlit DBSCAN Hotspot Explorer dashboard

## 13. ML Results & CSV Exports
Whenever DBSCAN runs in `app.py`, the **ML Results & CSV Exports** section automatically generates 8 UTF-8 (BOM) CSV files and a ZIP archive in `outputs/`:

- `clustered_data.csv`: Complete valid dataset with original columns and assigned `cluster` IDs (including `-1` noise).
- `clusters.csv`: Only records assigned to valid clusters (`cluster != -1`).
- `noise_data.csv`: Only records classified as noise (`cluster == -1`).
- `k_evaluation.csv`: Parameter grid evaluation across `epsilon_km` and `min_samples`, reporting cluster count, noise count, noise percentage, Haversine silhouette score (when mathematically valid: `>= 2` clusters), and execution time.
- `model_comparison.csv`: Compares evaluated DBSCAN configurations and highlights the best candidate based on highest Haversine silhouette score (tie-breaker: lowest noise percentage).
- `train_data.csv` & `test_data.csv`: Optional reproducible 80/20 partition (`random_state=42`). Because DBSCAN is **unsupervised**, it does not perform supervised training/testing; these partitions are provided for independent spatial comparison.
- `not_trained_data.csv`: Records excluded from the 80% partition with `exclusion_reason`.
- `dbscan_results.zip`: Single ZIP archive containing all 8 CSV files, downloadable directly from the dashboard alongside individual CSV download buttons.

## 14. Results and Conclusion
DBSCAN with Haversine distance effectively identifies spatial street incident hotspots across Mumbai without requiring a predefined number of clusters. By tuning Epsilon and Minimum Samples, analysts can balance fine-grained locality hotspots against broader regional clusters while isolating outlier incidents as noise (`-1`).
