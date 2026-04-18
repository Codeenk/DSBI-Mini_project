# Business Intelligence Report: Movie Analytics Dashboard

## 1. Objective
Develop an interactive BI dashboard that provides actionable insights across movie performance dimensions while sharing the same backend ecosystem used by the recommendation engine.

## 2. Data Foundation
The BI layer consumes the same processed movie dataset generated from the shared preprocessing pipeline.

Core measures include:
- popularity
- vote average
- budget
- revenue
- runtime
- derived profit and ROI

## 3. Dashboard Design
The BI mode includes six analytical modules:

1. Genre Analysis
- genre distribution bar chart
- genre share pie chart

2. Popularity Analysis
- top 10 movies by popularity
- popularity trend by release year

3. Revenue Analysis
- revenue vs budget scatter
- top profitability ranking
- ROI insight summary

4. Rating Analysis
- rating histogram
- average rating by genre

5. Correlation Analysis
- heatmap for metric interactions:
  - popularity
  - vote average
  - revenue
  - runtime
  - budget

6. Interactive Filtering
- genre multiselect
- year range
- rating range

## 4. Business Insights Enabled
The dashboard supports decisions such as:
- identifying high-performing genres
- spotting budget-revenue outliers
- understanding rating behavior across segments
- finding patterns between popularity and monetization

## 5. Technical Implementation
- Streamlit frontend
- Plotly visualizations
- Shared Python backend and data artifacts
- Cached data loading for responsiveness

## 6. Scalability Notes
Potential enterprise upgrades:
- incremental refresh from external data warehouse
- role-based access control
- KPI alerting for trend anomalies
- scheduled report exports

## 7. Conclusion
The BI mode complements the DS recommender by turning the same data into strategic insights. This integrated design demonstrates practical BI engineering with clear analytical coverage and interactivity.
