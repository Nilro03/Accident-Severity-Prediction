
CHAPTER 4: RESULTS AND DISCUSSION


4.1 Introduction

This chapter reports the results of 4 classification models (Random Forest, XGBoost, LightGBM, CatBoost) for predicting collision severity from the STATS19 data. Each model was trained under five ways of handling class imbalance: no balancing, class weights, hybrid random undersampling + SMOTENC, SMOTE (simple) and Borderline-SMOTE, and every model-option pair was tuned separately. The results are given in the order of the methodology in Chapter 3: data description, feature engineering and selection, hyper-parameter tuning, cross-validation, the precision-aware decision rule, final model selection and the test on unseen data, followed by the discussion.


4.2 Data description and class imbalance

The working sample has 500,000 collisions. After the stratified 80:20 split, the training set has 400,000 records and the test set has 100,000 records. In the training set, 1.3% of collisions are Fatal, 16.4% are Serious and 82.3% are Slight (Figure 4.1). A model that always predicts Slight would therefore reach an accuracy of 0.823 on the test set, but its macro F1 is only 0.301 and it never detects a Fatal or Serious collision. For this reason macro F1, macro recall, MCC and the recall of the Fatal class are used as the main measures, and accuracy is reported but not used alone.


4.3 Feature selection

Random Forest importance and Recursive Feature Elimination were combined to keep 25 predictors for all models: number_of_vehicles, speed_limit, Hour, Day, Month, n_motorcycles, n_pedal_cycles, n_goods_vehicles, youngest_driver_age, oldest_driver_age, Peak_Hour, pedestrian_involved, police_force, day_of_week, first_road_class, road_type, junction_detail, second_road_class, pedestrian_crossing, light_conditions, weather_conditions, urban_or_rural_area, Speed_x_Light, Surface_x_Weather, Hotspot_Cluster. The test set was not used in this step.


4.4 Hyper-parameter tuning

Hyper-parameters were tuned separately for every model and every imbalance option (20 searches) with RandomizedSearchCV (12 candidates per search, 3-fold stratified cross-validation) on a stratified part of the training data (100,000 records), with the balancing step inside the pipeline. Candidates were ranked by macro F1. The selected values are:

  - Random Forest + No balancing: n_estimators = 200, min_samples_leaf = 3, max_features = 0.5, max_depth = None

  - Random Forest + Class weights: n_estimators = 200, min_samples_leaf = 3, max_features = 0.5, max_depth = None

  - Random Forest + RUS + SMOTENC (hybrid): n_estimators = 200, min_samples_leaf = 3, max_features = sqrt, max_depth = 14

  - Random Forest + SMOTE (simple): n_estimators = 400, min_samples_leaf = 30, max_features = 0.3, max_depth = 14

  - Random Forest + Borderline-SMOTE: n_estimators = 400, min_samples_leaf = 30, max_features = 0.3, max_depth = 14

  - XGBoost + No balancing: n_estimators = 400, min_child_weight = 10, max_depth = 9, learning_rate = 0.1, colsample_bytree = 0.8

  - XGBoost + Class weights: n_estimators = 400, min_child_weight = 10, max_depth = 9, learning_rate = 0.1, colsample_bytree = 0.8

  - XGBoost + RUS + SMOTENC (hybrid): n_estimators = 400, min_child_weight = 1, max_depth = 3, learning_rate = 0.03, colsample_bytree = 0.8

  - XGBoost + SMOTE (simple): n_estimators = 400, min_child_weight = 1, max_depth = 3, learning_rate = 0.03, colsample_bytree = 0.8

  - XGBoost + Borderline-SMOTE: n_estimators = 400, min_child_weight = 1, max_depth = 3, learning_rate = 0.03, colsample_bytree = 0.8

  - LightGBM + No balancing: num_leaves = 63, n_estimators = 600, min_child_samples = 50, max_depth = 5, learning_rate = 0.1

  - LightGBM + Class weights: num_leaves = 63, n_estimators = 300, min_child_samples = 100, max_depth = 10, learning_rate = 0.05

  - LightGBM + RUS + SMOTENC (hybrid): num_leaves = 31, n_estimators = 300, min_child_samples = 20, max_depth = 3, learning_rate = 0.05

  - LightGBM + SMOTE (simple): num_leaves = 31, n_estimators = 300, min_child_samples = 20, max_depth = 3, learning_rate = 0.05

  - LightGBM + Borderline-SMOTE: num_leaves = 31, n_estimators = 300, min_child_samples = 20, max_depth = 3, learning_rate = 0.05

  - CatBoost + No balancing: learning_rate = 0.1, l2_leaf_reg = 1, iterations = 600, depth = 8

  - CatBoost + Class weights: learning_rate = 0.1, l2_leaf_reg = 1, iterations = 600, depth = 8

  - CatBoost + RUS + SMOTENC (hybrid): learning_rate = 0.05, l2_leaf_reg = 10, iterations = 600, depth = 6

  - CatBoost + SMOTE (simple): learning_rate = 0.05, l2_leaf_reg = 10, iterations = 300, depth = 8

  - CatBoost + Borderline-SMOTE: learning_rate = 0.03, l2_leaf_reg = 3, iterations = 300, depth = 6

70% of the best numeric values lie on the edge of their grid. Because each model-option pair has its own parameters, differences between the options are not caused by parameters that were chosen for another option.


4.5 Cross-validation results

Out-of-fold predictions were produced with 5-fold stratified cross-validation on 100,000 training records, with balancing refitted inside every fold (Table 4.2). With the default rule (no weights), accuracy falls from 0.821 without balancing to 0.736 with oversampling and 0.687 with class weights (average of the three models). In return, Fatal recall rises from 0.013 to 0.141 (oversampling) and 0.131 (class weights). Balancing therefore moves predictions towards the minority classes, but it does so at the cost of many more false alarms (Figure 4.7 shows the same pattern on the test set).


4.6 Effect of the decision rule

The decision rule multiplies the predicted probabilities of Fatal and Serious by two weights before choosing the class. The weights were tuned on out-of-fold predictions only by maximising a precision-aware utility: Utility = 0.50 x Macro F1 + 0.50 x Fatal F-beta (beta = 2). F-beta rewards Fatal recall but still falls when Fatal precision collapses, so no fixed accuracy cut-off is needed. Averaged over all 20 combinations, the rule changes test accuracy from 0.733 to 0.700, macro F1 from 0.389 to 0.410 and Fatal recall from 0.176 to 0.391 (Figure 4.8, Table 4.2). Once the decision rule is applied, the options still differ from no balancing by -0.020 macro F1 on average, so the choice of training-data handling still matters.


4.7 Choice of the final model

The final model was chosen before the test set was used, from the training-only out-of-fold results of all 20 model-option combinations (no accuracy cut-off was applied). The combination with the highest utility score was CatBoost with No balancing (utility 0.312, macro F1 0.432, Fatal recall 0.304, Fatal precision 0.078; decision weights Fatal = 20.38, Serious = 3.25). The next combination was CatBoost with SMOTE (simple) (utility 0.306). The utility difference was 0.006, so the two candidates were close.

The best option for each model was: Random Forest: Class weights; XGBoost: No balancing; LightGBM: Borderline-SMOTE; CatBoost: No balancing.


4.8 Test results on unseen data

Table 4.3 and Figures 4.2 to 4.6 show the results on the 100,000 unseen collisions. The final model (CatBoost with No balancing) reached accuracy 0.731, macro recall 0.504, macro F1 0.440, MCC 0.223 and ROC-AUC 0.758. Its macro F1 on out-of-fold training data was 0.432, so the test result is close to what cross-validation predicted. Across all combinations the average difference between out-of-fold and test macro F1 is 0.011 (Figure 4.17).

The highest test macro F1 of all 20 combinations was 0.440 (CatBoost with No balancing). This is the same combination as the final model. 

Comparison of the models (best option of each, tuned rule):

  - Random Forest (Class weights): macro F1 0.424, macro recall 0.473, Fatal recall 0.269, Serious recall 0.339, accuracy 0.728, MCC 0.198.

  - XGBoost (No balancing): macro F1 0.427, macro recall 0.486, Fatal recall 0.348, Serious recall 0.236, accuracy 0.763, MCC 0.202.

  - LightGBM (Borderline-SMOTE): macro F1 0.402, macro recall 0.500, Fatal recall 0.411, Serious recall 0.353, accuracy 0.668, MCC 0.170.

  - CatBoost (No balancing): macro F1 0.440, macro recall 0.504, Fatal recall 0.330, Serious recall 0.372, accuracy 0.731, MCC 0.223.

The 95% bootstrap intervals in Figure 4.18 overlap for most models, so small differences between the models should not be over-interpreted.


4.9 Comparison of the resampling options (hybrid RUS + SMOTENC, SMOTE and Borderline-SMOTE)

The hybrid option first removes most of the Slight majority records by random undersampling and then lets SMOTENC create synthetic Fatal records only up to a limited share of the Serious class size, so far fewer synthetic records are created than with full oversampling. SMOTENC treats the binary and categorical predictors as nominal and gives the most common category among the neighbours. SMOTE (simple) creates synthetic records on one-hot encoded data, so it can place a synthetic record between categories and produce values that do not exist in the original data. Borderline-SMOTE creates synthetic records only for minority records that lie near the class border. Table 4.4 and Figures 4.2, 4.3, 4.5 and 4.21 compare them.

Averaged over the three models (tuned rule, test set): RUS + SMOTENC (hybrid): macro F1 0.419, Fatal recall 0.285, MCC 0.200; SMOTE (simple): macro F1 0.407, Fatal recall 0.368, MCC 0.173; Borderline-SMOTE: macro F1 0.405, Fatal recall 0.404, MCC 0.173.

The three oversampling methods are not equal. For each model the macro F1 of hybrid RUS + SMOTENC, SMOTE (simple) and Borderline-SMOTE differs by 0.016 on average, and RUS + SMOTENC (hybrid) has the highest mean macro F1 (0.419) while Borderline-SMOTE has the lowest (0.405).

Class weights, which add no synthetic records, were the best option for Random Forest. 

An oversampling method was the best option for LightGBM (Borderline-SMOTE).


4.10 Results by class for the final model

On the test set the final model detected 438 of 1326 Fatal collisions (recall 0.330), but it raised 5174 Fatal alarms, so Fatal precision is 0.085. It detected 6096 of 16404 Serious collisions (recall 0.372, precision 0.321). Slight recall is 0.809. Most Fatal alarms are therefore false, and the model is better used to rank collisions by risk than to make a firm yes-or-no decision (Figures 4.11 to 4.15).


4.11 Feature importance

Permutation importance on the final model shows that the predictors with the largest effect on macro F1 are: pedestrian_involved, n_motorcycles, number_of_vehicles, Hour, oldest_driver_age (Figure 4.19).


4.12 Discussion

Without any balancing and without the decision rule, the models look good by accuracy but almost never detect a Fatal collision. Balancing raises Fatal recall (from 0.028 to 0.177 with oversampling and 0.323 with class weights, test set, default rule), but it lowers accuracy (from 0.825 to 0.731 and 0.646). The decision rule gives direct control over this trade-off. With the decision rule the five options come closer to each other: within one model, the gap between the best and worst option in macro F1 falls from 0.053 (default rule) to 0.043 (tuned rule) on average (Figures 4.8 and 4.10). The results suggest that how the imbalance is handled matters more than which model is used: the five options differ by 0.033 in mean macro F1 (averaged over the models), while the three models differ by 0.018 (averaged over the options).

Limitations: (1) Hyper-parameters and the decision-rule weights were tuned on a 100,000-record part of the training data, because oversampling inside every fold on all 400,000 records was too slow. (2) Some best hyper-parameters were at the edge of their grids, so a wider search may give small improvements. (3) The utility weights (beta = 2, alpha = 0.5) are a choice, and a different setting gives a different balance between Fatal recall and Fatal precision (Figure 4.10). (4) STATS19 severity depends partly on how police forces record injuries, which changed over the years, so the models describe the recorded data and not the true injury outcome. (5) Only one random split and one sample were used, with no external dataset. (6) LightGBM and CatBoost read the categorical codes natively for the first three options, but SMOTE and Borderline-SMOTE need numeric data, so these two options use one-hot encoding for every model; differences between those options and the others therefore also include a difference in encoding. (7) The spatial clusters describe location only and are fitted on the training set, but they cannot capture road-level hazards.


4.13 Summary

CatBoost with No balancing and the decision rule was selected on training data and reached macro F1 0.440 (95% interval 0.436 to 0.445) and Fatal recall 0.330 on unseen data. The three oversampling methods are not equal. For each model the macro F1 of hybrid RUS + SMOTENC, SMOTE (simple) and Borderline-SMOTE differs by 0.016 on average, and RUS + SMOTENC (hybrid) has the highest mean macro F1 (0.419) while Borderline-SMOTE has the lowest (0.405). Once the decision rule is applied, the options still differ from no balancing by -0.020 macro F1 on average, so the choice of training-data handling still matters. The main practical limit is the low precision of the Fatal predictions, which should be stated clearly when the dashboard results are presented.