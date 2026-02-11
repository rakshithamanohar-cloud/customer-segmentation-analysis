# Customer Segmentation using KMeans

## Project Overview
This project focuses on customer segmentation using KMeans clustering. 
The goal is to group customers based on their purchasing behavior to identify high-value and low-value segments.

Understanding customer segments helps businesses improve marketing strategies, increase revenue, and optimize operations.

---

## Dataset
Shopping Trends Dataset

Key features used:
- Purchase Amount (USD)
- Previous Purchases
- Review Rating

---

## Technologies Used
- Python
- Pandas
- Matplotlib
- Scikit-learn

---

## Methodology
1. Data Loading using Pandas
2. Feature Selection for segmentation
3. Data Scaling using StandardScaler
4. Elbow Method to determine optimal clusters
5. KMeans Clustering
6. Cluster Visualization
7. Business Interpretation of clusters

---

### Elbow Method Observation
The inertia curve showed a clear bend around 3 clusters, 
indicating an optimal segmentation point. 
Hence, K=3 was selected for final clustering.

---

## Results
The model segmented customers into 3 clusters:

- Cluster 0: High spending customers
- Cluster 1: Medium engagement customers
- Cluster 2: Lower spending customers

These segments can help businesses target customers more effectively.

---

## How to Run
1. Install required libraries:
   pip install pandas matplotlib scikit-learn

2. Run the Python file:
   python customer_segmentation.py

---

## Business Impact
Customer segmentation helps:
- Improve targeted marketing
- Increase revenue
- Reduce operational costs
- Personalize customer experience

## Visualizations

### Elbow Method
![Elbow Method](images/elbow.png)

---

### Customer Segmentation
![Clusters](images/clusters.png)
