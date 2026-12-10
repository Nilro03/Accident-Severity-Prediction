
CHAPTER 4: RESULTS AND DISCUSSION


4.1 Introduction

This chapter reports the results of the three classification models (Random Forest, LightGBM and XGBoost) for predicting collision severity from the STATS19 data. Each model was trained under five ways of handling class imbalance: no balancing, class weights, SMOTE (simple), SMOTENC and Borderline-SMOTE. The results are given in the order of the methodology in Chapter 3: data description, feature selection, hyper-parameter tuning, cross-validation, the decision rule, final model selection and the test on unseen data, followed by the discussion.


4.2 Data description and class imbalance

The working sample has 500,000 collisions. After the stratified 80:20 split, the training set has 400,000 records and the test set has 100,000 records. In the training set, 1.3% of collisions are Fatal, 16.4% are Serious and 82.3% are Slight (Figure 4.1). A model that always predicts Slight would therefore reach an accuracy of 0.823 on the test set, but its macro F1 is only 0.301 and it never detects a Fatal or Serious collision. For this reason macro F1, macro recall, MCC and the recall of the Fatal class are used as the main measures, and accuracy is reported but not used alone.


4.3 Feature selection

Random Forest importance and Recursive Feature Elimination were combined to keep 20 predictors for all models: number_of_vehicles, speed_limit, Hour, Day, Month, n_motorcycles, n_goods_vehicles, youngest_driver_age, oldest_driver_age, Peak_Hour, pedestrian_involved, police_force, day_of_week, first_road_class, road_type, junction_detail, second_road_class, light_conditions, weather_conditions, urban_or_rural_area. The test set was not used in this step.


4.4 Hyper-parameter tuning

Hyper-parameters were tuned with GridSearchCV (10-fold) on a stratified part of the training data (50,000 records), under the SMOTE baseline (SMOTENC). The selected values are:

  - Random Forest: max_depth = 10, max_features = sqrt, n_estimators = 400

  - XGBoost: learning_rate = 0.03, max_depth = 3

  - LightGBM: learning_rate = 0.01, max_depth = 3, num_leaves = 7

These values were reused for all five options, so the comparison between the options is controlled.


4.5 Cross-validation results

Out-of-fold predictions were produced with 5-fold stratified cross-validation on 50,000 training records, with balancing refitted inside every fold (Table 4.2). With the default rule (no weights), accuracy falls from 0.823 without balancing to 0.752 with oversampling and 0.571 with class weights (average of the three models). In return, Fatal recall rises from 0.001 to 0.222 (oversampling) and 0.540 (class weights). Balancing therefore moves predictions towards the minority classes, but it does so at the cost of many more false alarms (Figure 4.7 shows the same pattern on the test set).


4.6 Effect of the decision rule

The decision rule multiplies the predicted probabilities of Fatal and Serious by two weights before choosing the class. The weights were tuned on out-of-fold predictions only, and they must keep accuracy at or above 0.70 and Serious recall at or above 0.25. Averaged over all 15 combinations, the rule changes test accuracy from 0.703 to 0.682, macro F1 from 0.368 to 0.392 and Fatal recall from 0.345 to 0.364 (Figure 4.8, Table 4.2). Once the decision rule is applied, the options still differ from no balancing by -0.025 macro F1 on average, so the choice of training-data handling still matters.


4.7 Choice of the final model

The final model was chosen before the test set was used. Only combinations achieving at least 70% out-of-fold accuracy and at least 25% out-of-fold Serious recall were eligible. Among these eligible combinations, LightGBM with Class weights achieved the highest Fatal Recall (0.446), with Macro F1 0.405 and MCC 0.169 (decision weights Fatal = 0.58, Serious = 0.69). The next eligible combination was XGBoost with Class weights (Fatal Recall 0.436). The Fatal Recall difference was 0.011, so the two candidates were close.

The best option for each model was: Random Forest: Class weights; XGBoost: Class weights; LightGBM: Class weights.


4.8 Test results on unseen data

Table 4.3 and Figures 4.2 to 4.6 show the results on the 100,000 unseen collisions. The final model (LightGBM with Class weights) reached accuracy 0.698, macro recall 0.507, macro F1 0.401, MCC 0.175 and ROC-AUC 0.699. Its macro F1 on out-of-fold training data was 0.405, so the test result is close to what cross-validation predicted. Across all combinations the average difference between out-of-fold and test macro F1 is 0.010 (Figure 4.17).

The highest test macro F1 of all 15 combinations was 0.421 (XGBoost with No balancing). This is not the final model. The final model was fixed on training data only and is not changed after seeing the test set; the difference is reported here for completeness. 

Comparison of the three models (best option of each, tuned rule):

  - Random Forest (Class weights): macro F1 0.384, macro recall 0.510, Fatal recall 0.533, Serious recall 0.270, accuracy 0.649, MCC 0.157.

  - XGBoost (Class weights): macro F1 0.398, macro recall 0.512, Fatal recall 0.508, Serious recall 0.230, accuracy 0.701, MCC 0.174.

  - LightGBM (Class weights): macro F1 0.401, macro recall 0.507, Fatal recall 0.474, Serious recall 0.257, accuracy 0.698, MCC 0.175.

The 95% bootstrap intervals in Figure 4.18 overlap for most models, so small differences between the models should not be over-interpreted.


4.9 Comparison of SMOTE (simple), SMOTENC and Borderline-SMOTE

SMOTE (simple) creates synthetic records on one-hot encoded data, so it can place a synthetic record between categories and produce values that do not exist in the original data. SMOTENC treats the binary and categorical predictors as nominal and gives the most common category among the neighbours. Borderline-SMOTE creates synthetic records only for minority records that lie near the class border. Table 4.4 and Figures 4.2, 4.3, 4.5 and 4.21 compare them.

Averaged over the three models (tuned rule, test set): SMOTE (simple): macro F1 0.380, Fatal recall 0.494, MCC 0.151; SMOTENC: macro F1 0.386, Fatal recall 0.317, MCC 0.130; Borderline-SMOTE: macro F1 0.387, Fatal recall 0.476, MCC 0.156.

The three oversampling methods give very similar results. For each model the macro F1 of SMOTE (simple), SMOTENC and Borderline-SMOTE differs by only 0.009 on average, which is smaller than the fold-to-fold variation seen in cross-validation, so none of the three can be called clearly better than the others.

Class weights, which add no synthetic records, were the best option for Random Forest, XGBoost, LightGBM. 


4.10 Results by class for the final model

On the test set the final model detected 628 of 1326 Fatal collisions (recall 0.474), but it raised 11736 Fatal alarms, so Fatal precision is 0.054. It detected 4208 of 16404 Serious collisions (recall 0.257, precision 0.307). Slight recall is 0.790. Most Fatal alarms are therefore false, and the model is better used to rank collisions by risk than to make a firm yes-or-no decision (Figures 4.11 to 4.15).


4.11 Feature importance

Permutation importance on the final model shows that the predictors with the largest effect on macro F1 are: n_motorcycles, pedestrian_involved, number_of_vehicles, oldest_driver_age, speed_limit (Figure 4.19).


4.12 Discussion

Without any balancing and without the decision rule, the models look good by accuracy but almost never detect a Fatal collision. Balancing raises Fatal recall (from 0.007 to 0.357 with oversampling and 0.646 with class weights, test set, default rule), but it lowers accuracy (from 0.824 to 0.714 and 0.550). The decision rule gives direct control over this trade-off. With the decision rule the five options come closer to each other: within one model, the gap between the best and worst option in macro F1 falls from 0.081 (default rule) to 0.032 (tuned rule) on average (Figures 4.8 and 4.10). The results suggest that how the imbalance is handled matters more than which model is used: the five options differ by 0.032 in mean macro F1 (averaged over the models), while the three models differ by 0.010 (averaged over the options).

Limitations: (1) Hyper-parameters and the decision-rule weights were tuned on a 50,000-record part of the training data, because oversampling inside every fold on all 400,000 records was too slow. (2) Some best hyper-parameters were at the edge of their grids, so a wider search may give small improvements. (3) The accuracy floor of 0.70 is a choice, and a different floor gives a different balance between recall and precision. (4) STATS19 severity depends partly on how police forces record injuries, which changed over the years, so the models describe the recorded data and not the true injury outcome. (5) Only one random split and one sample were used, with no external dataset.


4.13 Summary

LightGBM with Class weights and the decision rule was selected on training data and reached macro F1 0.401 (95% interval 0.398 to 0.405) and Fatal recall 0.474 on unseen data. The three oversampling methods give very similar results. For each model the macro F1 of SMOTE (simple), SMOTENC and Borderline-SMOTE differs by only 0.009 on average, which is smaller than the fold-to-fold variation seen in cross-validation, so none of the three can be called clearly better than the others. Once the decision rule is applied, the options still differ from no balancing by -0.025 macro F1 on average, so the choice of training-data handling still matters. The main practical limit is the low precision of the Fatal predictions, which should be stated clearly when the dashboard results are presented.