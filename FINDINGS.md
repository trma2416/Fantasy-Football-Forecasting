# Fantasy Football Forecasting: Current Findings

This report summarizes where the project stands. We tried to predict each NFL player's fantasy points for their next game, and compared those predictions with ESPN's projections. All numbers come from the saved notebook outputs. The project went through three versions of the model: the original, which predicts fantasy points and uses the fantasy point averages; the same model without those averages; and a model trained on log points without those averages. Each section shows the original model's results first, as recorded for reproducibility, and then the newer models.

## Introduction

In this repository, we attempt to answer the question, can we beat ESPN projections for fantasy football weekly scores? The goal of this is to produce an alternative using machine learning and complex data sets, to build a model that can effectively predict weekly fantasy scores; providing users an alternative to based their selection decisions off of. We will start with the data sources and cleaning, EDA, defining baselines using Linear regression models, then comparing those baselines to competing XGBoost models. We opt to use the RMSE (root mean squared error) and MAE (mean absolute error) for our analysis and as a reliable metric to compare model performance. The MAE captures the average distance predictions are off of the actual scores, and the RMSE captures the average of the square root of the square of those distances, penalizing larger errors. 

The purpose of this markdown file it to highlight the iterative approach when we update our model selections, change training data, change target variables and so forth to provide an illustration to how we approached this problem, and how we made changes upon new information. Note that the very first iteration of this project and its findings can be found at [Project Website](https://trma2416.github.io/fantasy_football.github.io/#page-top) which contains the information needed for our class requirements. The latest updates have been added after the term end where I decided to add corrections and refine our repository and its findings.

## Data

- Sources: ESPN game logs, weekly fantasy points and ESPN projections, plus stadium and weather data from `nflreadpy` schedules.
- Seasons: 2024, 2025 and 2026 (2026 through week 10).
- Size: 20,854 player-games from 959 players. Each row is one player in one game.
- Time-ordered splits, so the model never trains on future games:

| Split | Games | Rows |
|---|---|---|
| Train | 2024 plus 2025 weeks 1 to 9 | 10,555 |
| Validation | 2025 weeks 10 to 18 | 3,183 |
| Test | 2026 weeks 1 to 10 | 3,630 |

The target is a player's fantasy points in their next game. Inputs are the player's current-week stats, their season and career averages so far, their last-3-game averages, and the context of the next game (opponent, home or away, roof, surface, temperature, wind, city). ESPN's projection is never a model input. It is used only as the comparison baseline.

## Exploratory findings

Fantasy scoring is right-skewed, with a skewness of 1.47. Many games score close to zero and a few score very high. Over a quarter of player-games (27.4%) score exactly 0. Zeros are most common for TEs (42.7%) and WRs (30.1%), and only 2.8% of kicker games are zeros.

| Position | Games | Mean | Median | Std | Min | Max |
|---|---|---|---|---|---|---|
| QB | 1,902 | 12.90 | 12.84 | 9.45 | -4.44 | 51.88 |
| RB | 4,978 | 6.63 | 3.50 | 8.01 | -2.30 | 55.40 |
| WR | 7,647 | 6.21 | 3.50 | 7.46 | -3.00 | 55.40 |
| TE | 4,854 | 3.93 | 1.59 | 5.65 | -0.60 | 45.60 |
| K | 1,473 | 8.26 | 8.00 | 4.76 | -2.00 | 26.00 |

![Fantasy points by position](figures/eda_fantasy_points_distribution_by_position_2025.png)
![Score categories](figures/eda_fantasy_score_categories_2025.png)
![Weekly average and median points](figures/eda_weekly_avg_median_fantasy_points_2025.png)

Across all 20,854 games, ESPN's projections correlate with actual points at 0.717. ESPN's MAE is 3.61 and its RMSE is 5.34, with a mean signed error of -0.05, so ESPN shows almost no bias. These EDA numbers include games where a missing projection was filled with the actual score, which makes ESPN look somewhat better than it is. The model comparison below uses only real ESPN projections.

| Position | ESPN MAE | ESPN RMSE |
|---|---|---|
| QB | 5.28 | 7.16 |
| WR | 3.82 | 5.55 |
| K | 3.73 | 4.74 |
| RB | 3.57 | 5.38 |
| TE | 2.61 | 4.17 |

![ESPN projected vs actual](figures/eda_espn_projected_vs_actual_points_2025.png)
![ESPN MAE and RMSE by position](figures/eda_espn_mae_rmse_by_position_2025.png)
![ESPN error distribution](figures/eda_espn_projection_error_distribution_2025.png)
![ESPN error distribution by position](figures/eda_espn_projection_error_distribution_by_position_2025.png)

A boom is a game that beats the projection by 5 or more points, and a bust is one that falls short by 5 or more. QBs have the most of both (21.5% boom, 21.2% bust), and TEs stay closest to their projection (82.9%). Players score slightly more at home at every position, but the gap is small (0.1 to 0.3 points).

![ESPN boom and bust rates](figures/eda_espn_boom_bust_rates_by_position_2025.png)
![Home vs away](figures/eda_home_vs_away_points_by_position_2025.png)

## Baseline: multiple linear regression

Text and category columns were one-hot encoded, which gave 902 columns. Columns that no offensive player records were dropped. A collinearity check found many columns that repeat each other, so 46 were dropped, keeping one main stat per group (for example, total kicking points instead of each field-goal range). Even so, 12 of the 34 remaining numeric columns have a VIF above 10. The worst is `fantasy_points_season_avg` at 54.3.

We fit one global model and one model per position. The per-position models use only the stats that score points for that position.

| Model | Test MAE | Test RMSE |
|---|---|---|
| Global MLR | 4.442 | 6.202 |
| Per-position MLR | 4.265 | 6.040 |

| Position | Games | Per-position MAE | Global MAE | Per-position RMSE | Global RMSE |
|---|---|---|---|---|---|
| QB | 364 | 6.300 | 6.673 | 8.204 | 8.155 |
| RB | 859 | 4.138 | 4.274 | 5.956 | 6.217 |
| WR | 1,266 | 4.391 | 4.800 | 6.298 | 6.627 |
| TE | 866 | 3.410 | 3.349 | 4.829 | 4.846 |
| K | 275 | 4.089 | 3.810 | 5.065 | 4.779 |

![MLR actual vs predicted by week](figures/mlr_actual_vs_predicted_weekly_points_by_position.png)

### Removing the averages and using a log target

To see what each change does on its own, we trained the global linear regression in three steps on the same training rows. The first step is the original model. The second keeps raw points as the target but drops the fantasy point averages (season, career and last-3). The third keeps those averages out and trains on log points, with predictions turned back into points before scoring. All three were rerun on the current `df_final.csv`. Since the original numbers above were recorded, 37 fantasy-point values from 2026 changed, so the original test error here (4.468) differs a little from the table above (4.442). Validation is unchanged.

| Step | Val MAE | Val RMSE | Test MAE | Test RMSE |
|---|---|---|---|---|
| Original (points, with averages) | 4.349 | 6.060 | 4.468 | 6.189 |
| Points, no averages | 4.353 | 6.067 | 4.466 | 6.186 |
| Log points, no averages | 4.105 | 5.981 | 4.263 | 6.141 |

| Position | Original test MAE | Points, no averages | Log points, no averages |
|---|---|---|---|
| QB | 6.706 | 6.696 | 6.449 |
| RB | 4.310 | 4.308 | 4.119 |
| WR | 4.811 | 4.813 | 4.588 |
| TE | 3.395 | 3.395 | 3.145 |
| K | 3.798 | 3.786 | 3.840 |

Dropping the averages barely changes the linear model. The other season averages (yards, touchdowns, targets) carry the same information, which matches the high VIF of `fantasy_points_season_avg` (54.3). The log target lowers test MAE by about 0.2 points at every position except kickers, and the global model is now about level with the per-position model (4.254 on the current data). RMSE improves much less (6.19 to 6.14). Converting log predictions back to points tends to land near a player's typical game, the median, rather than their average. That helps MAE more than it helps with the big games RMSE punishes.

## XGBoost

### Parameter search

All five settings used early stopping on the validation set (stop after 50 rounds without improvement), `random_state=12` and native categorical handling.

| Config | Learning rate | Depth | Min child weight | Subsample | Col sample | Penalties | Trees | Val MAE | Val RMSE |
|---|---|---|---|---|---|---|---|---|---|
| high_random | 0.01 | 5 | 3 | 0.5 | 0.5 | none | 199 | 4.227 | 5.822 |
| deep_regular | 0.005 | 7 | 5 | 0.7 | 0.6 | reg_lambda=5, gamma=1 | 421 | 4.261 | 5.893 |
| l1_sparse | 0.01 | 4 | 5 | 0.8 | 0.7 | reg_alpha=1, reg_lambda=2 | 200 | 4.263 | 5.879 |
| baseline | 0.005 | 5 | 3 | 0.7 | 0.7 | none | 385 | 4.284 | 5.901 |
| shallow | 0.01 | 3 | 10 | 0.8 | 0.8 | none | 198 | 4.293 | 5.895 |

`high_random` had the lowest validation error on both metrics, so the rest of the work uses it.

### Global vs per-position XGBoost

Per-position models used the `high_random` settings. With early stopping they ended at 202 trees (QB), 250 (RB), 238 (WR), 176 (TE) and 83 (K).

| Position | Games | Per-position MAE | Global MAE | Per-position RMSE | Global RMSE |
|---|---|---|---|---|---|
| QB | 364 | 6.327 | 6.122 | 7.773 | 7.685 |
| RB | 859 | 4.143 | 4.221 | 5.922 | 5.983 |
| WR | 1,266 | 4.492 | 4.454 | 6.218 | 6.087 |
| TE | 866 | 3.398 | 3.545 | 4.774 | 4.714 |
| K | 275 | 3.816 | 3.734 | 4.755 | 4.692 |
| All | 3,630 | 4.281 | 4.295 | 5.916 | 5.855 |

We tested the difference with a paired bootstrap: 5,000 resamples of whole players, since one player's games are related. The difference is per-position error minus global error, so a negative value means per-position is better. The overall test uses a 98.75% interval, and the position tests use 95%.

| Group | Metric | Difference | CI low | CI high | p-value | Significant |
|---|---|---|---|---|---|---|
| All | MAE | -0.013 | -0.084 | 0.061 | 0.675 | No |
| All | RMSE | 0.060 | -0.033 | 0.158 | 0.114 | No |
| QB | MAE | 0.205 | -0.059 | 0.492 | 0.142 | No |
| QB | RMSE | 0.088 | -0.177 | 0.366 | 0.518 | No |
| RB | MAE | -0.077 | -0.193 | 0.036 | 0.190 | No |
| RB | RMSE | -0.061 | -0.199 | 0.074 | 0.393 | No |
| WR | MAE | 0.038 | -0.062 | 0.132 | 0.434 | No |
| WR | RMSE | 0.132 | -0.007 | 0.256 | 0.052 | No |
| TE | MAE | -0.146 | -0.267 | -0.031 | 0.015 | Yes |
| TE | RMSE | 0.060 | -0.097 | 0.214 | 0.450 | No |
| K | MAE | 0.082 | -0.059 | 0.247 | 0.282 | No |
| K | RMSE | 0.063 | -0.081 | 0.240 | 0.412 | No |

The only significant difference is TE MAE, and with 10 position tests about one could look significant by chance alone. We kept the simpler global model.

### Final model

The global `high_random` model was retrained on train plus validation with a fixed 200 trees, the count chosen by early stopping. On the 3,630 test games it scored MAE 4.238 and RMSE 5.780. Saved as `models/final_model.json`.

### Removing the averages and using a log target

We followed the same three steps as for the linear regression, on the same training rows. Every step uses the `high_random` settings and early stopping on validation, then a final model retrained on train plus validation. Validation error comes from the early-stopped model and test error from the final model. Rerunning the original model gives the same validation results and tree counts as before, and the same saved model file. The original test error is a little different here (4.250 vs 4.238) because of the 37 changed 2026 values in `df_final.csv`.

| Step | Trees | Val MAE | Val RMSE | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| Original (points, with averages) | 200 | 4.227 | 5.822 | 4.250 | 5.796 |
| Points, no averages | 215 | 4.236 | 5.852 | 4.260 | 5.796 |
| Log points, no averages | 279 | 4.020 | 5.915 | 4.043 | 5.901 |

| Position | Original test MAE | Points, no averages | Log points, no averages |
|---|---|---|---|
| QB | 5.975 | 6.065 | 5.977 |
| RB | 4.201 | 4.227 | 4.044 |
| WR | 4.416 | 4.431 | 4.197 |
| TE | 3.485 | 3.443 | 3.074 |
| K | 3.765 | 3.754 | 3.829 |

As with the linear model, dropping the averages changes little. Test MAE rises by 0.01 and RMSE is unchanged, so the other usage averages fill in for them. The log target lowers test MAE by about 0.2 points, the most at TE (0.41) and WR (0.22), and is slightly worse for kickers. Unlike with the linear model, the log target makes RMSE worse (5.80 to 5.90). Log predictions converted back to points land near a player's typical game, which cuts small misses but makes the big misses larger. The two new final models are saved as `models/final_model_points_no_avgs.json` and `models/final_model_log_no_avgs.json`, and `models/final_model.json` is still the original.

These test numbers cover all 3,630 test games, so they can't be compared directly with ESPN's 3.989, which covers only the 3,488 games ESPN projected.

## Original model vs ESPN

This section covers the original final model (`models/final_model.json`, raw points with the fantasy point averages), from sections 1 to 8 of `analysis.ipynb`. The test set is 2026 weeks 1 to 10, players seen before 2026 only. We dropped 142 of the 3,630 test games because ESPN had no projection, which leaves 3,488 games. The numbers come from a rerun on the current `df_final.csv`, so they differ slightly from the notebook's first run.

| Position | Games | Model MAE | ESPN MAE | Model RMSE | ESPN RMSE |
|---|---|---|---|---|---|
| QB | 363 | 5.980 | 5.270 | 7.551 | 7.067 |
| RB | 830 | 4.277 | 3.920 | 6.033 | 5.699 |
| WR | 1,241 | 4.458 | 4.179 | 6.080 | 5.871 |
| TE | 779 | 3.660 | 3.171 | 4.844 | 4.622 |
| K | 275 | 3.765 | 3.796 | 4.689 | 4.752 |
| All | 3,488 | 4.340 | 3.976 | 5.893 | 5.634 |

![MAE and RMSE by position](figures/model_vs_espn_mae_rmse_by_position.png)
![MAE and RMSE by week](figures/model_vs_espn_mae_rmse_by_week.png)

### Hypothesis test

This uses the same paired player bootstrap with α = 0.05 and 95% confidence intervals. The null hypothesis is that the model and ESPN have the same error. The difference is model error minus ESPN error, so a positive value means ESPN is better.

| Group | Metric | Difference | CI low | CI high | p-value | Significant |
|---|---|---|---|---|---|---|
| All | MAE | 0.365 | 0.272 | 0.460 | <0.001 | Yes |
| All | RMSE | 0.259 | 0.146 | 0.374 | <0.001 | Yes |
| QB | MAE | 0.710 | 0.263 | 1.159 | 0.003 | Yes |
| QB | RMSE | 0.485 | 0.049 | 0.892 | 0.024 | Yes |
| RB | MAE | 0.357 | 0.142 | 0.575 | <0.001 | Yes |
| RB | RMSE | 0.334 | 0.068 | 0.617 | 0.014 | Yes |
| WR | MAE | 0.279 | 0.144 | 0.415 | <0.001 | Yes |
| WR | RMSE | 0.209 | 0.038 | 0.375 | 0.016 | Yes |
| TE | MAE | 0.488 | 0.334 | 0.649 | <0.001 | Yes |
| TE | RMSE | 0.222 | 0.069 | 0.381 | 0.006 | Yes |
| K | MAE | -0.031 | -0.200 | 0.152 | 0.729 | No |
| K | RMSE | -0.063 | -0.203 | 0.096 | 0.403 | No |

ESPN is significantly better overall and at every position except kickers, on both metrics. For kickers the model is slightly ahead, but the difference is not significant.

![Confidence intervals](figures/hypothesis_test_confidence_intervals_model_vs_espn.png)
![p-values](figures/hypothesis_test_p_values_model_vs_espn.png)
![Bootstrap distributions](figures/hypothesis_test_difference_distributions_model_vs_espn.png)

### Boom and bust

Percent of test games where the actual score beat the projection by 5 or more points (Boom), landed within 5 points (Near), or fell short by 5 or more (Bust).

| Position | Model Boom | Model Near | Model Bust | ESPN Boom | ESPN Near | ESPN Bust |
|---|---|---|---|---|---|---|
| QB | 27.3 | 52.1 | 20.7 | 23.1 | 54.5 | 22.3 |
| RB | 17.2 | 70.2 | 12.5 | 14.0 | 69.3 | 16.7 |
| WR | 17.8 | 69.5 | 12.7 | 16.1 | 68.3 | 15.6 |
| TE | 11.3 | 76.8 | 11.9 | 11.9 | 78.7 | 9.4 |
| K | 19.3 | 71.6 | 9.1 | 18.2 | 67.6 | 14.2 |

The model's predictions stay close to each player's averages. It misses big games more often than ESPN (a higher boom rate at QB, RB, WR and K), but it overshoots less often (a lower bust rate at QB, RB, WR and K).

![Boom and bust rates](figures/model_vs_espn_boom_bust_rates_by_position.png)

### Our 2026 lineup

| Player | Slot | Games | Model MAE | ESPN MAE | Model RMSE | ESPN RMSE |
|---|---|---|---|---|---|---|
| Jordan Love | QB | 10 | 6.31 | 5.10 | 8.68 | 7.38 |
| Omarion Hampton | RB | 10 | 5.21 | 4.67 | 5.72 | 5.53 |
| Christian McCaffrey | RB | 10 | 5.67 | 4.89 | 9.34 | 8.64 |
| Chris Olave | WR | 10 | 4.68 | 4.87 | 5.34 | 5.52 |
| DeVonta Smith | WR | 5 | 11.30 | 11.37 | 15.06 | 14.77 |
| George Kittle | TE | 10 | 5.11 | 5.04 | 6.39 | 6.14 |
| Denzel Boston | FLEX | 9 | 5.02 | 5.64 | 5.94 | 6.82 |
| Ryan Fitzgerald | K | 10 | 3.89 | 3.17 | 4.44 | 4.19 |

The model beat ESPN for Chris Olave and Denzel Boston, a 2026 rookie the model never saw in training. It was about even for DeVonta Smith and George Kittle.

![Lineup actual vs projected](figures/lineup_2026_actual_vs_projected_points.png)

### What drives the model (SHAP)

SHAP measures how much each input pushed each prediction up or down. Who the player is and their recent scoring (season average and last 3 games) are the top three inputs at every position. After those come usage stats such as targets for WRs and TEs, passing yards for QBs, and opponent and stadium for RBs.

![Top 15 SHAP features](figures/shap_top15_features_global_model.png)

## Log points model vs ESPN

This section covers the two newer XGBoost models: raw points without the fantasy point averages, and log points without them (`final_model_points_no_avgs.json` and `final_model_log_no_avgs.json`). It comes from section 10 of `analysis.ipynb`, which is a shorter check on the same 3,488 test games. The log model's predictions are turned back into points first.

| Model | MAE | RMSE | Mean prediction | MAE diff vs ESPN (95% CI) | RMSE diff vs ESPN (95% CI) |
|---|---|---|---|---|---|
| Original (points, with averages) | 4.340 | 5.893 | 7.24 | 0.365 (0.272 to 0.460) | 0.259 (0.146 to 0.374) |
| Points, no averages | 4.349 | 5.893 | 7.29 | 0.374 (0.279 to 0.476) | 0.259 (0.146 to 0.376) |
| Log points, no averages | 4.155 | 6.006 | 6.20 | 0.179 (0.079 to 0.280) | 0.372 (0.225 to 0.522) |
| ESPN | 3.976 | 5.634 | 7.34 | | |

The mean actual score on these games is 7.26. All differences in this table are significant (p < 0.001).

By position, positive differences mean ESPN is better.

| Group | Metric | Points, no averages diff (95% CI) | p-value | Log points, no averages diff (95% CI) | p-value |
|---|---|---|---|---|---|
| All | MAE | 0.374 (0.279 to 0.476) | <0.001 | 0.179 (0.079 to 0.280) | <0.001 |
| All | RMSE | 0.259 (0.146 to 0.376) | <0.001 | 0.372 (0.225 to 0.522) | <0.001 |
| QB | MAE | 0.803 (0.292 to 1.346) | 0.003 | 0.717 (0.232 to 1.191) | 0.004 |
| QB | RMSE | 0.459 (0.017 to 0.882) | 0.037 | 0.540 (0.032 to 1.001) | 0.030 |
| RB | MAE | 0.386 (0.172 to 0.601) | <0.001 | 0.219 (-0.029 to 0.479) | 0.092 |
| RB | RMSE | 0.372 (0.106 to 0.651) | 0.006 | 0.572 (0.197 to 0.955) | 0.002 |
| WR | MAE | 0.293 (0.158 to 0.429) | <0.001 | 0.065 (-0.074 to 0.212) | 0.379 |
| WR | RMSE | 0.212 (0.040 to 0.388) | 0.014 | 0.348 (0.132 to 0.575) | 0.002 |
| TE | MAE | 0.436 (0.279 to 0.600) | <0.001 | 0.120 (0.002 to 0.248) | 0.056 |
| TE | RMSE | 0.188 (0.037 to 0.354) | 0.023 | 0.152 (-0.005 to 0.328) | 0.072 |
| K | MAE | -0.042 (-0.227 to 0.174) | 0.680 | 0.032 (-0.207 to 0.280) | 0.802 |
| K | RMSE | -0.070 (-0.231 to 0.122) | 0.428 | 0.083 (-0.127 to 0.306) | 0.449 |

The points model without averages has the same pattern as the original. ESPN is significantly better at every position except kickers. For the log model's TE MAE, the interval only just misses 0 while the p-value is 0.056. The interval and the p-value are worked out slightly differently, so a borderline case like this can disagree; treat it as borderline.

![Log model confidence intervals](figures/log_model_hypothesis_test_confidence_intervals_vs_espn.png)
![Log model p-values](figures/log_model_hypothesis_test_p_values_vs_espn.png)
![Log model bootstrap distributions](figures/log_model_hypothesis_test_difference_distributions_vs_espn.png)

| Position | Original Boom | Original Bust | No averages Boom | No averages Bust | Log model Boom | Log model Bust | ESPN Boom | ESPN Bust |
|---|---|---|---|---|---|---|---|---|
| QB | 27.3 | 20.7 | 26.7 | 27.3 | 31.1 | 15.7 | 23.1 | 22.3 |
| RB | 17.2 | 12.5 | 17.0 | 13.0 | 20.7 | 8.3 | 14.0 | 16.7 |
| WR | 17.8 | 12.7 | 17.7 | 13.9 | 20.8 | 8.0 | 16.1 | 15.6 |
| TE | 11.3 | 11.9 | 11.8 | 12.1 | 14.6 | 7.1 | 11.9 | 9.4 |
| K | 19.3 | 9.1 | 19.3 | 10.9 | 22.2 | 7.3 | 18.2 | 14.2 |

![Boom and bust rates, all models vs ESPN](figures/new_models_vs_espn_boom_bust_rates_by_position.png)

Without the averages, the points model's boom rates are almost the same as the original's. Its bust rates are slightly higher, most of all at QB (27.3% vs 20.7%).

The log model cuts the MAE gap to ESPN about in half, and the MAE gap is no longer significant for RB, WR, TE or K. Its RMSE gap grows, though, and it predicts about 1 point low on average. Turning log predictions back into points gives something close to a player's typical game, which sits below their average because scoring is right-skewed. As a result, the log model plays it safe even more than the original: its boom rate is the highest of the three at every position, and its bust rate is the lowest.

### What drives the log model (SHAP)

The log model predicts log points, so SHAP values are in log points. Without the fantasy point averages, the top inputs are who the player is and their position, followed by usage averages: targets for WRs, TEs and RBs, rushing yards for RBs, and passing yards for QBs. For kickers the top inputs are total kicking points and field-goal percentage. These usage averages carry the same "this player's normal game" signal as the scoring averages, which is why removing those averages changed little.

![Top 15 SHAP features, log model](figures/log_model_shap_top15_features.png)

## Conclusions

- XGBoost beats linear regression at every step. The best XGBoost model scored a test MAE of 4.04 on all 3,630 games, against 4.25 for the best linear regression (per-position, rerun on the current data).
- The original XGBoost model trails ESPN significantly on both metrics at every position except kickers.
- Removing the fantasy point averages barely changes either model, because the other usage averages carry the same information.
- Training on log points lowers MAE by about 0.2 points and halves the MAE gap to ESPN (0.37 to 0.18). ESPN is still significantly better overall.
- The log model does not fix the problem of playing it safe. It predicts about 1 point low on average and has a higher RMSE and boom rate.
- Per-position XGBoost models give no reliable gain over one global model.

## Drawbacks and Limitations

- The decision value of this model lies in the user, our analysis concludes that ESPN has lower errors on average but selecting a lineup weekly is a decision to be made by each user presented with two separate predictions.
- Model doesnt incorporate bench/starter information into its prediction
- This model tends to play it safe keeping its predictions closer to mean and median values. Part of this could be due to mean imputation for missing scores, perhaps using a decision tree to impute would be a wiser decision.
- The decision of picking a lineup may better be analyzed with outlier analysis, predicting when a player might over/under perform. 

## Next steps

- Correct the log model's low bias when converting back to points. One option is to scale predictions up by a correction factor estimated on the validation set, for example Duan's smearing estimate. Then recheck RMSE and the boom rate.
- Try a target or loss that keeps the mean, such as a Poisson or Tweedie objective in XGBoost. These handle skewed scores without lowering the predictions.
- Look at QB separately, the one position where ESPN is still significantly better on MAE for the log model.
- Impute missing prediction and Fantasy score values using decision trees
- Remove all summary-based attributes to allow model to discover underlying patterns amongst categorical attributes.
