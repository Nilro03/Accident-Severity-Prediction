
CHAPTER 4: RESULTS AND DISCUSSION


4.1 Introduction

This chapter reports the results of the four classification models (Random Forest, Support Vector Machine, LightGBM and XGBoost) for predicting collision severity from the STATS19 data. Each model was trained under five ways of handling class imbalance: no balancing, class weights, SMOTE (simple), SMOTENC and Borderline-SMOTE. The results are given in the order of the methodology in Chapter 3: data description, feature selection, hyper-parameter tuning, cross-validation, the decision rule, final model selection and the test on unseen data, followed by the discussion.


4.2 Data description and class imbalance

The working sample has 150,000 collisions. After the stratified 80:20 split, the training set has 120,000 records and the test set has 30,000 records. In the training set, 1.3% of collisions are Fatal, 16.4% are Serious and 82.3% are Slight (Figure 4.1). A model that always predicts Slight would therefore reach an accuracy of 0.823 on the test set, but its macro F1 is only 0.301 and it never detects a Fatal or Serious collision. For this reason macro F1, macro recall, MCC and the recall of the Fatal class are used as the main measures, and accuracy is reported but not used alone.


4.3 Feature selection

Random Forest importance and Recursive Feature Elimination were combined to keep 20 predictors for all models: number_of_vehicles, speed_limit, Hour, Day, Month, n_motorcycles, n_pedal_cycles, youngest_driver_age, oldest_driver_age, pedestrian_involved, police_force, day_of_week, first_road_class, road_type, junction_detail, second_road_class, pedestrian_crossing, light_conditions, road_surface_conditions, urban_or_rural_area. The test set was not used in this step.


4.4 Hyper-parameter tuning

Hyper-parameters were tuned with GridSearchCV (10-fold) on a stratified part of the training data (30,000 records), under the SMOTE baseline (SMOTENC). The selected values are:

  - Random Forest: max_depth = 10, max_features = 0.3, n_estimators = 200

  - SVM: C = 10, gamma = 0.01

  - LightGBM: learning_rate = 0.01, max_depth = 3, num_leaves = 15

  - XGBoost: learning_rate = 0.03, max_depth = 3

These values were reused for all five options, so the comparison between the options is controlled.


4.5 Cross-validation results

Out-of-fold predictions were produced with 5-fold stratified cross-validation on 30,000 training records, with balancing refitted inside every fold (Table 4.2). With the default rule (no weights), accuracy falls from 0.804 without balancing to 0.715 with oversampling and 0.617 with class weights (average of the four models). In return, Fatal recall rises from 0.000 to 0.231 (oversampling) and 0.363 (class weights). Balancing therefore moves predictions towards the minority classes, but it does so at the cost of many more false alarms (Figure 4.7 shows the same pattern on the test set).


4.6 Effect of the decision rule

The decision rule multiplies the predicted probabilities of Fatal and Serious by two weights before choosing the class. The weights were tuned on out-of-fold predictions only, and they must keep accuracy at or above 0.75. Averaged over all 20 combinations, the rule changes test accuracy from 0.679 to 0.717, macro F1 from 0.374 to 0.398 and Fatal recall from 0.310 to 0.282 (Figure 4.8, Table 4.2). Once the decision rule is applied, the gain from any balancing option over no balancing is small (on average -0.004 macro F1), so most of the improvement comes from the decision rule and not from changing the training data.


4.7 Choice of the final model

The final model was chosen before the test set was used. Among all 20 combinations, the highest selection score (mean of macro recall and macro F1) on out-of-fold training predictions was obtained by XGBoost with Class weights and the decision rule (selection score 0.448; weights Fatal = 0.38, Serious = 0.60). The next best was LightGBM with Class weights (0.438). The difference between them is 0.010.

The best option for each model was: Random Forest: Class weights; SVM: SMOTE (simple); LightGBM: Class weights; XGBoost: Class weights.


4.8 Test results on unseen data

Table 4.3 and Figures 4.2 to 4.6 show the results on the 30,000 unseen collisions. The final model (XGBoost with Class weights) reached accuracy 0.756, macro recall 0.472, macro F1 0.428, MCC 0.185 and ROC-AUC 0.715. Its macro F1 on out-of-fold training data was 0.427, so the test result is close to what cross-validation predicted. Across all combinations the average difference between out-of-fold and test macro F1 is 0.012 (Figure 4.17).

The highest test macro F1 of all 20 combinations was 0.428 (XGBoost with Class weights). This is the same combination as the final model. 

Comparison of the four models (best option of each, tuned rule):

  - Random Forest (Class weights): macro F1 0.408, macro recall 0.499, Fatal recall 0.405, Serious recall 0.328, accuracy 0.688, MCC 0.174.

  - SVM (SMOTE (simple)): macro F1 0.416, macro recall 0.437, Fatal recall 0.186, Serious recall 0.267, accuracy 0.752, MCC 0.171.

  - LightGBM (Class weights): macro F1 0.422, macro recall 0.471, Fatal recall 0.317, Serious recall 0.216, accuracy 0.763, MCC 0.179.

  - XGBoost (Class weights): macro F1 0.428, macro recall 0.472, Fatal recall 0.299, Serious recall 0.255, accuracy 0.756, MCC 0.185.

The 95% bootstrap intervals in Figure 4.18 overlap for most models, so small differences between the models should not be over-interpreted.


4.9 Comparison of SMOTE (simple), SMOTENC and Borderline-SMOTE

SMOTE (simple) creates synthetic records on one-hot encoded data, so it can place a synthetic record between categories and produce values that do not exist in the original data. SMOTENC treats the binary and categorical predictors as nominal and gives the most common category among the neighbours. Borderline-SMOTE creates synthetic records only for minority records that lie near the class border. Table 4.4 and Figures 4.2, 4.3, 4.5 and 4.21 compare them.

Averaged over the four models (tuned rule, test set): SMOTE (simple): macro F1 0.402, Fatal recall 0.267, MCC 0.155; SMOTENC: macro F1 0.381, Fatal recall 0.220, MCC 0.121; Borderline-SMOTE: macro F1 0.403, Fatal recall 0.345, MCC 0.154.

The three oversampling methods are not equal. For each model the macro F1 of SMOTE (simple), SMOTENC and Borderline-SMOTE differs by 0.027 on average, and Borderline-SMOTE has the highest mean macro F1 (0.403) while SMOTENC has the lowest (0.381).

Class weights, which add no synthetic records, were the best option for Random Forest, LightGBM, XGBoost. 

An oversampling method was the best option for SVM (SMOTE (simple)).


4.10 Results by class for the final model

On the test set the final model detected 119 of 398 Fatal collisions (recall 0.299), but it raised 1337 Fatal alarms, so Fatal precision is 0.089. It detected 1253 of 4921 Serious collisions (recall 0.255, precision 0.322). Slight recall is 0.863. Most Fatal alarms are therefore false, and the model is better used to rank collisions by risk than to make a firm yes-or-no decision (Figures 4.11 to 4.15).


4.11 Feature importance

Permutation importance on the final model shows that the predictors with the largest effect on macro F1 are: n_motorcycles, pedestrian_involved, speed_limit, police_force, oldest_driver_age (Figure 4.19).


4.12 Discussion

Without any balancing and without the decision rule, the models look good by accuracy but almost never detect a Fatal collision. Balancing raises Fatal recall (from 0.017 to 0.352 with oversampling and 0.478 with class weights, test set, default rule), but it lowers accuracy (from 0.773 to 0.686 and 0.567). The decision rule gives direct control over this trade-off. With the decision rule the five options come closer to each other: within one model, the gap between the best and worst option in macro F1 falls from 0.067 (default rule) to 0.043 (tuned rule) on average (Figures 4.8 and 4.10). The results suggest that the choice of model matters at least as much as how the imbalance is handled: the four models differ by 0.030 in mean macro F1 (averaged over the options), while the five options differ by 0.022 (averaged over the models).

Limitations: (1) Hyper-parameters and the decision-rule weights were tuned on a 30,000-record part of the training data, because oversampling inside every fold on all 120,000 records was too slow. (2) Some best hyper-parameters were at the edge of their grids, so a wider search may give small improvements. (3) The SVM is trained on at most 6,000 records per class, so its "no balancing" setting is not a raw-data setting like that of the other models. (4) The accuracy floor of 0.75 is a choice, and a different floor gives a different balance between recall and precision. (5) STATS19 severity depends partly on how police forces record injuries, which changed over the years, so the models describe the recorded data and not the true injury outcome. (6) Only one random split and one sample were used, with no external dataset.


4.13 Summary

XGBoost with Class weights and the decision rule was selected on training data and reached macro F1 0.428 (95% interval 0.420 to 0.437) and Fatal recall 0.299 on unseen data. The three oversampling methods are not equal. For each model the macro F1 of SMOTE (simple), SMOTENC and Borderline-SMOTE differs by 0.027 on average, and Borderline-SMOTE has the highest mean macro F1 (0.403) while SMOTENC has the lowest (0.381). Once the decision rule is applied, the gain from any balancing option over no balancing is small (on average -0.004 macro F1), so most of the improvement comes from the decision rule and not from changing the training data. The main practical limit is the low precision of the Fatal predictions, which should be stated clearly when the dashboard results are presented.