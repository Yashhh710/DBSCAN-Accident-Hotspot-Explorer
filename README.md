# 📍 DBSCAN Hotspot Explorer – Mumbai

<img align="right" width="48%" src="https://github.com/user-attachments/assets/b8c2968c-7e94-46fe-ad9b-7257035acc91" alt="DBSCAN Hotspot Explorer" style="border-radius: 18px;">


### Geospatial Street Incident Clustering & Analysis Using Unsupervised Machine Learning

**Discover geographical patterns. Identify incident hotspots. Explore spatial clusters.**

DBSCAN Hotspot Explorer is a Python-based machine learning project that uses **Density-Based Spatial Clustering of Applications with Noise (DBSCAN)** to identify geographical hotspots in Mumbai street incident data.

The project applies the **Haversine distance metric** to geographical coordinates, identifies dense incident regions, detects isolated incidents as noise, and presents the results through an interactive Streamlit dashboard with maps, analytics, and downloadable CSV reports.

<div style="clear: both;"></div>

---

## 🌐 Project Links

<div align="center">

| Resource | Link |
|:---:|:---:|
| Project Showcase | [Open Website](https://yashhh710.github.io/DBSCAN-Accident-Hotspot-Explorer/) |
| GitHub Repository | [View Source Code](https://github.com/Yashhh710/DBSCAN-Accident-Hotspot-Explorer) |
| Jupyter Notebook | [DBSCAN Analysis](notebooks/DBSCAN_Analysis.ipynb) |

</div>

---

## 📸 Project Screenshots

<table>
  <tr>
    <td width="50%">
      <h3 align="center">1. Streamlit Dashboard</h3>
      <img src="https://github.com/user-attachments/assets/c01a22ed-93a9-41b1-bfa4-56b34c39084d" width="100%">
    </td>
    <td width="50%">
      <h3 align="center">2. CSV Files</h3>
      <img src="https://github.com/user-attachments/assets/46bccb4b-c613-414c-b8f6-3f316ead0db4" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%">
      <h3 align="center">3. Incidents per Cluster</h3>
      <img src="https://github.com/user-attachments/assets/8b145249-456b-4dea-bbb7-1145eec9af85" width="100%">
    </td>
    <td width="50%">
      <h3 align="center">4. Incident Type Distribution</h3>
      <img src="https://github.com/user-attachments/assets/a56b4ed6-ce00-4bdd-b62e-b8839cc85391" width="100%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <h3>5. Mumbai Hotspot Map</h3>
      <img src="https://github.com/user-attachments/assets/c0810da7-d0ef-44ad-97ee-026c34a57457" width="85%">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <h3>6. Parameter Comparison (Epsilon Sensitivity)</h3>
      <img src="https://github.com/user-attachments/assets/a1a47844-5a82-410e-8f6c-115f6866bc7e" width="85%">
    </td>
  </tr>
</table>

---

## 📌 Table of Contents

<div align="center">

| Section | Section | Section |
|:---:|:---:|:---:|
| [Project Overview](#-project-overview) | [Problem Statement](#-problem-statement) | [Project Objectives](#-project-objectives) |
| [Key Features](#-key-features) | [Machine Learning Algorithm](#-machine-learning-algorithm) | [How DBSCAN Works](#-how-dbscan-works) |
| [Dataset Description](#-dataset-description) | [Technology Stack](#-technology-stack) | [Project Workflow](#-project-workflow) |
| [Project Structure](#-project-structure) | [Installation](#-installation--setup) | [Running the Project](#-running-the-project) |
| [Dashboard Features](#-dashboard-features) | [DBSCAN Parameter Explanation](#-dbscan-parameter-explanation) | [CSV Export System](#-csv-export-system) |
| [Screenshots](#-screenshots) | [Results and Analysis](#-results-and-analysis) | [Limitations](#-limitations) |
| [Future Improvements](#-future-improvements) | [Learning Outcomes](#-learning-outcomes) | [Author](#-author) |

</div>

---

## 🚀 Project Overview

Urban incident management involves understanding where incidents are geographically concentrated.

Manually identifying these locations from a large collection of geographical records can be difficult.

This project uses DBSCAN, an unsupervised machine learning algorithm, to automatically group nearby incident locations into geographical clusters.

The application allows users to:

- Explore geographical incident patterns across Mumbai.
- Identify dense geographical hotspots.
- Detect isolated incidents and classify them as noise.
- Experiment with different DBSCAN parameters.
- Visualize clusters on an interactive map.
- Analyze clustering results through charts and metrics.
- Export processed datasets and analytical reports as CSV files.

**Important:** This project identifies patterns in existing incident records. It does not predict future incidents or determine actual crime risk.

---

## 🎯 Problem Statement

Traditional clustering algorithms such as K-Means require the number of clusters to be specified in advance.

However, geographical incident data may contain:

- Irregularly shaped geographical clusters.
- Areas with different incident densities.
- Isolated geographical locations.
- Spatial outliers that do not belong to any dense region.

The objective is to develop a density-based spatial clustering system that can discover geographical hotspots without requiring a predefined number of clusters.

### Proposed Solution

The project applies DBSCAN with Haversine distance to geographical coordinates.

It automatically groups dense geographical regions, identifies noise points, and provides an interactive dashboard to explore the clustering results.

---

## 🎯 Project Objectives

1. Analyze Mumbai street incident records using Python.
2. Preprocess and validate geographical coordinates.
3. Apply DBSCAN using the Haversine distance metric.
4. Identify geographical clusters and noise points.
5. Experiment with different Epsilon and Minimum Samples values.
6. Visualize clustering results on an interactive Mumbai map.
7. Generate charts and statistical summaries.
8. Export clustering results and evaluation reports into CSV format.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| DBSCAN Clustering | Groups geographical incident locations based on density. |
| Haversine Distance | Measures geographical distance between coordinates. |
| Hotspot Detection | Identifies dense geographical incident regions. |
| Noise Detection | Identifies isolated incidents using cluster label `-1`. |
| Interactive Map | Displays incident locations and clusters using Folium. |
| Parameter Controls | Allows experimentation with Epsilon and Minimum Samples. |
| Cluster Analytics | Displays cluster distribution and analytical charts. |
| Parameter Evaluation | Compares different DBSCAN configurations. |
| CSV Export | Generates separate datasets for clusters, noise, and evaluation. |
| ZIP Download | Combines generated CSV reports into one archive. |

---

## 🤖 Machine Learning Algorithm

### DBSCAN – Density-Based Spatial Clustering of Applications with Noise

DBSCAN is an **unsupervised machine learning algorithm** that groups data points based on their density.

Unlike K-Means, DBSCAN does not require the number of clusters to be specified beforehand.

It identifies three types of points:

| Point Type | Explanation |
|---|---|
| Core Point | A point having at least the required number of neighboring points within the Epsilon radius. |
| Border Point | A point that belongs to a cluster but does not independently satisfy the core-point density requirement. |
| Noise Point | A point that does not belong to any discovered cluster. |

### Why DBSCAN?

- Does not require a predefined cluster count.
- Can discover irregularly shaped clusters.
- Identifies outliers and isolated points.
- Works well for density-based geographical analysis.
- Supports spatial clustering using geographical distance metrics.

---

## ⚙️ How DBSCAN Works

The project follows these steps:

**1. Data Loading**

Loads the incident dataset using Pandas.

**2. Data Preprocessing**

Checks the geographical coordinates and prepares the latitude and longitude values.

**3. Coordinate Conversion**

Converts latitude and longitude from degrees into radians because the Haversine metric expects radians.

**4. Distance Calculation**

Uses the Haversine metric to calculate geographical distances between locations.

**5. DBSCAN Clustering**

Applies the DBSCAN algorithm using Epsilon and Minimum Samples.

**6. Cluster Assignment**

Assigns cluster IDs such as `0`, `1`, `2`, etc. Noise records receive the label `-1`.

**7. Visualization and Analysis**

Displays the resulting clusters on an interactive map and generates analytical charts.

### Haversine Distance

The project uses the Earth's mean radius to convert the Epsilon distance from kilometres into radians.

Earth's mean radius:

`R = 6371.0088 km`

Epsilon conversion:

`eps_radians = eps_km / 6371.0088`

DBSCAN configuration:

```python
DBSCAN(
    eps=eps_radians,
    min_samples=min_samples,
    metric="haversine",
    algorithm="ball_tree"
)
```

---

## 📊 Dataset Description

The project uses the existing dataset:

`dataset/incident_reports.csv`

| Dataset Property | Details |
|---|---|
| Total Records | 1,200 |
| Total Columns | 7 |
| Geographic Area | Mumbai |
| Data Format | CSV |
| Machine Learning Type | Unsupervised Learning |

### Dataset Attributes

| Column | Description |
|---|---|
| `incident_id` | Unique incident identifier. |
| `latitude` | Geographical latitude. |
| `longitude` | Geographical longitude. |
| `incident_type` | Category of the incident. |
| `incident_date` | Date of the incident. |
| `incident_time` | Time of the incident. |
| `area` | Mumbai locality or neighbourhood. |

### Incident Categories

The dataset contains eight incident categories:

- Theft
- Traffic Accident
- Public Disturbance
- Harassment
- Vehicle Theft
- Burglary
- Robbery
- Vandalism

### Geographic Coverage

The dataset covers Mumbai localities including:

Andheri, Lower Parel, Kurla, Dadar, Borivali, Ghatkopar, Bandra, and other areas.

**Dataset note:** The repository currently documents the dataset structure, but does not identify an external official data source. Refer to the dataset's actual provenance before treating these records as verified real-world incident reports.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3 | Main programming language |
| Pandas | Data processing and manipulation |
| NumPy | Numerical operations and coordinate conversion |
| Scikit-learn | DBSCAN machine learning algorithm |
| Folium | Interactive geographical maps |
| Streamlit | Interactive web dashboard |
| Streamlit-Folium | Folium integration with Streamlit |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Saving and loading configuration data |
| Jupyter Notebook | Machine learning experimentation |

---

## 🔄 Project Workflow

<img width="1672" height="941" alt="image" src="https://github.com/user-attachments/assets/bd8edaf6-ecd0-47bc-afa9-5f439805a9b3" />

---

## 📁 Project Structure

```text
DBSCAN-Hotspot-Explorer/
│
├── dataset/
│   └── incident_reports.csv
│
├── imgs/
│
├── notebooks/
│   └── DBSCAN_Analysis.ipynb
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
├── screenshots/
│   ├── small_radius.png
│   ├── large_radius.png
│   └── dashboard.png
│
├── app.py
├── dbscan_model.pkl
├── index.html
├── requirements.txt
└── README.md
```

---

## 💻 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Yashhh710/DBSCAN-Hotspot-Explorer.git
```

### 2. Navigate to the Project Directory

```bash
cd DBSCAN-Hotspot-Explorer
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

After running the command, open the local URL displayed in the terminal. The default Streamlit address is:

```text
http://localhost:8501
```

### Run the Jupyter Notebook

```bash
jupyter notebook notebooks/DBSCAN_Analysis.ipynb
```

Open the notebook and execute its cells to explore the DBSCAN analysis.

---

## 🖥️ Dashboard Features

### 1. Interactive Hotspot Map

Displays geographical incident locations and their assigned DBSCAN clusters.

### 2. Cluster Visualization

Shows how incident locations are grouped into different geographical clusters.

### 3. Noise Detection

Displays isolated incident locations that DBSCAN classifies as noise (`-1`).

### 4. Parameter Controls

Allows users to experiment with Epsilon and Minimum Samples and observe how clustering changes.

### 5. Analytics and Metrics

Provides statistical summaries and visualizations of clustering results.

### 6. CSV Export Section

Generates downloadable CSV reports and a ZIP archive containing the analytical outputs.

---

## 🎛️ DBSCAN Parameter Explanation

### Epsilon (ε)

Epsilon defines the maximum neighbourhood radius around a point.

In this project, Epsilon is expressed in kilometres and converted into radians before being passed to DBSCAN.

| Epsilon Change | Expected Effect |
|---|---|
| Smaller Epsilon | Creates tighter clusters and may classify more records as noise. |
| Larger Epsilon | Can connect nearby groups and create broader clusters. |

### Minimum Samples

Minimum Samples specifies the minimum number of neighbouring records required for a point to qualify as a core point.

| Minimum Samples Change | Expected Effect |
|---|---|
| Lower Value | Makes it easier to form clusters. |
| Higher Value | Requires denser geographical regions and may increase noise. |

### Experimentation

The dashboard allows users to compare clustering outcomes using different parameter configurations.

The screenshots in the repository demonstrate small-radius and large-radius clustering scenarios.

---

## 📥 CSV Export System

The project includes an ML Results & CSV Exports section.

It generates eight CSV reports and a ZIP archive.

| File | Description |
|---|---|
| `clustered_data.csv` | Complete valid dataset with assigned cluster labels, including noise. |
| `clusters.csv` | Records belonging to valid clusters, excluding noise. |
| `noise_data.csv` | Records classified as noise (`cluster = -1`). |
| `k_evaluation.csv` | DBSCAN parameter evaluation across Epsilon and Minimum Samples configurations. |
| `model_comparison.csv` | Comparison of evaluated DBSCAN configurations. |
| `train_data.csv` | Records in the 80% partition. |
| `test_data.csv` | Records in the 20% partition. |
| `not_trained_data.csv` | Records excluded from the 80% partition, with an exclusion reason. |
| `dbscan_results.zip` | ZIP archive containing the generated CSV reports. |

### Parameter Evaluation

The evaluation report includes:

- Epsilon value.
- Minimum Samples value.
- Number of clusters.
- Number of noise records.
- Noise percentage.
- Silhouette score when mathematically valid.
- Execution time.

### Model Comparison

Different DBSCAN configurations are compared using clustering evaluation metrics.

The documented selection approach prioritizes the highest valid Haversine silhouette score, with noise percentage used as a tie-breaker.

**Important ML clarification:** DBSCAN is an unsupervised algorithm. The 80/20 partition is provided for independent spatial comparison, not conventional supervised model training or prediction accuracy. The `k_evaluation.csv` filename is retained from the current implementation; it represents DBSCAN parameter evaluation, not K-Means K-value evaluation.

---


## 📈 Results and Analysis

The project demonstrates how DBSCAN can identify geographical density patterns in Mumbai incident records.

The clustering results depend on the selected Epsilon and Minimum Samples values.

The system provides:

- Automatically discovered geographical clusters.
- Identification of isolated records as noise.
- Interactive map-based cluster exploration.
- Parameter sensitivity analysis.
- Statistical summaries and CSV reports.

The results represent spatial patterns in the supplied dataset. They should not be interpreted as verified predictions, causal explanations, or official safety assessments.

---

## ⚠️ Limitations

- Results depend on the quality and geographical accuracy of the input dataset.
- DBSCAN results are sensitive to Epsilon and Minimum Samples.
- The dataset's external provenance is not documented in the repository.
- Identified clusters represent spatial density, not necessarily confirmed incident-risk zones.
- The project does not predict future incidents.
- The 80/20 data partition does not represent supervised model accuracy.
- The system is currently focused on Mumbai incident data.

---

## 🔮 Future Improvements

- Integrate verified and regularly updated incident datasets.
- Add additional geographical regions.
- Improve automatic DBSCAN parameter selection.
- Add time-based incident pattern analysis.
- Introduce neighbourhood-level hotspot summaries.
- Add more advanced geospatial visualizations.
- Compare DBSCAN with other spatial clustering algorithms.
- Improve dashboard reporting and export options.

---

## 📚 Learning Outcomes

Through this project, the following concepts were explored:

- Unsupervised Machine Learning.
- Density-Based Spatial Clustering.
- DBSCAN Algorithm.
- Haversine Distance.
- Geographical Coordinate Processing.
- Data Preprocessing using Pandas and NumPy.
- Clustering Evaluation using Silhouette Score.
- Interactive Data Visualization.
- Streamlit Dashboard Development.
- CSV Report Generation and Data Export.

---

<p align="center">
  <b>DBSCAN Hotspot Explorer – Mumbai</b><br>
  Mapping Patterns. Discovering Hotspots.
</p>
