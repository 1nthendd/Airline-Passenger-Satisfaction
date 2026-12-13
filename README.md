# Airline Passenger Satisfaction Prediction

An ML project focused on analyzing airline passenger data and predicting customer satisfaction with their flight.

## Dataset

The project uses the **Airline Passenger Satisfaction** dataset from Kaggle.

| Split | Number of Rows |
|---|---:|
| Train | 103,904 |
| Test | 25,976 |

The dataset contains passenger demographics, travel information, flight distances, delays, and ratings of various airline services, including Wi-Fi, food, seat comfort, and onboard service. The target variable is `satisfaction` (`satisfied` / `neutral or dissatisfied`).

## Work Performed

1. Loaded and inspected the training and test datasets.
2. Cleaned the data: removed unnecessary columns (`Unnamed: 0`, `id`) and filled the 310 missing values in `Arrival Delay in Minutes` with the mean.
3. Performed EDA using Matplotlib and Seaborn: target distribution, categorical features vs. satisfaction, feature histograms, a correlation heatmap, and satisfaction by age and by onboard service rating.
4. Encoded categorical features using `LabelEncoder`.
5. Trained and compared four classification models:
   * Decision Tree (`max_depth=10`)
   * Random Forest (`n_estimators=200`)
   * K-Nearest Neighbors (`n_neighbors=10`)
   * Logistic Regression
6. Applied `StandardScaler` and re-evaluated the distance- and gradient-based models (KNN and Logistic Regression) on scaled features. Tree-based models were not scaled, since they are insensitive to feature scale.
7. Repeated the full comparison (with and without scaling) using a reduced set of eight features, excluding service ratings.

Models are evaluated on the provided test set using Accuracy and F1-score (the positive class is `neutral or dissatisfied`).

## Results

### All Features

| Model | Scaling | Accuracy | F1-score |
|---|---|---:|---:|
| Random Forest | No | **0.9631** | **0.9675** |
| Decision Tree | No | 0.9460 | 0.9522 |
| KNN | Yes | 0.9264 | 0.9369 |
| Logistic Regression | No / Yes | 0.8710 | 0.8868 |
| KNN | No | 0.7458 | 0.7911 |

The best performance was achieved by **Random Forest**, with 96.31% accuracy and a 96.75% F1-score.

Scaling had a dramatic effect on **KNN**: accuracy jumped from 74.58% to 92.64% (+18 percentage points), because unscaled features such as `Flight Distance` dominated the distance metric. Logistic Regression results did not change after scaling.

### Reduced Feature Set (without service ratings)

The second experiment used only eight features: `Gender`, `Age`, `Customer Type`, `Type of Travel`, `Class`, `Flight Distance`, `Departure Delay in Minutes`, and `Arrival Delay in Minutes`.

| Model | Scaling | Accuracy | F1-score |
|---|---|---:|---:|
| Decision Tree | No | **0.7991** | **0.8201** |
| KNN | Yes | 0.7840 | 0.8109 |
| Logistic Regression | No / Yes | 0.7771 | 0.7953 |
| Random Forest | No | 0.7639 | 0.7910 |
| KNN | No | 0.6666 | 0.7291 |

Without service ratings, the best accuracy drops from about 96% to about 80%, which suggests that service ratings carry most of the predictive information in this dataset. Scaling again significantly improved KNN (66.66% → 78.40%).

## Key Findings

* Service ratings are the strongest predictors of satisfaction: removing them costs roughly 16 percentage points of accuracy.
* Ensemble and tree-based models perform best on the full feature set.
* Feature scaling is essential for KNN and made it competitive with tree-based models.
* On the reduced feature set, a simple Decision Tree slightly outperforms Random Forest, which may indicate overfitting of the larger model on weakly informative features.

## Technologies Used

* Python
* Pandas, NumPy
* Matplotlib, Seaborn
* Scikit-learn
* Jupyter Notebook

## How to Run

1. Clone the repository.
2. Install the dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

3. Download the [Airline Passenger Satisfaction dataset](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction).
4. Open `airline-passenger-satisfaction.ipynb` in Jupyter Notebook or Kaggle.
5. If running locally, update `TRAIN_PATH` and `TEST_PATH` in the notebook to match your CSV file locations.

## Notes

This is still a baseline ML project. Potential improvements:

* Fit the `LabelEncoder` and the imputation mean on the training set only and reuse them for the test set (currently each split is processed separately).
* Use one-hot encoding for nominal features (`Gender`, `Customer Type`, `Type of Travel`, `Class`) in linear and distance-based models.
* Add more evaluation metrics: Precision, Recall, ROC-AUC, and a Confusion Matrix.
* Use cross-validation and hyperparameter tuning (e.g. `GridSearchCV`) instead of fixed parameters.
* Analyze feature importance for the Random Forest.
