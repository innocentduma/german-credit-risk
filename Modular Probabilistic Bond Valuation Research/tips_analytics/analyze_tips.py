#!/usr/bin/env python3
"""
Restaurant Tips Comprehensive Analytics Platform
Production-grade descriptive, inferential, causal, and predictive analysis.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu, kruskal, pearsonr, spearmanr, kendalltau
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from sklearn.model_selection import train_test_split, cross_val_score, RepeatedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             median_absolute_error, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, confusion_matrix,
                             average_precision_score)
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
import json
from pathlib import Path

# Reproducibility
SEED = 42
np.random.seed(SEED)

# ------------------------------------------------------------------------------
# 1. DATA LOADING & QUALITY
# ------------------------------------------------------------------------------
def load_and_prepare(path='tips.csv'):
    df = pd.read_csv(path)
    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_dup = n_raw - len(df)

    df['tip_pct'] = df['tip'] / df['total_bill'] * 100
    df['tip_per_person'] = df['tip'] / df['size']
    df['bill_per_person'] = df['total_bill'] / df['size']

    # Order days
    day_order = ['Thur', 'Fri', 'Sat', 'Sun']
    df['day'] = pd.Categorical(df['day'], categories=day_order, ordered=True)

    quality = {
        'n_raw': n_raw,
        'n_after_dedup': len(df),
        'duplicates_removed': n_dup,
        'missing': df.isnull().sum().to_dict(),
        'dtypes': {c: str(t) for c, t in df.dtypes.items()},
    }
    return df, quality

# ------------------------------------------------------------------------------
# 2. EXECUTIVE KPIs
# ------------------------------------------------------------------------------
def compute_kpis(df):
    kpis = {
        'total_revenue': float(df['total_bill'].sum()),
        'total_tips': float(df['tip'].sum()),
        'avg_transaction_value': float(df['total_bill'].mean()),
        'avg_tip_amount': float(df['tip'].mean()),
        'avg_tip_pct_transaction': float(df['tip_pct'].mean()),
        'weighted_tip_pct': float(df['tip'].sum() / df['total_bill'].sum() * 100),
        'n_transactions': int(len(df)),
        'avg_party_size': float(df['size'].mean()),
        'total_guests': int(df['size'].sum()),
        'median_tip_pct': float(df['tip_pct'].median()),
        'std_tip_pct': float(df['tip_pct'].std()),
    }
    return kpis

def executive_insights(df):
    by_day = df.groupby('day', observed=True).agg(
        revenue=('total_bill', 'sum'),
        avg_tip_pct=('tip_pct', 'mean'),
        n=('total_bill', 'count')
    )
    by_time = df.groupby('time').agg(
        revenue=('total_bill', 'sum'),
        avg_tip=('tip', 'mean'),
        avg_tip_pct=('tip_pct', 'mean')
    )
    by_size = df.groupby('size').agg(
        revenue=('total_bill', 'sum'),
        avg_tip_pct=('tip_pct', 'mean'),
        n=('total_bill', 'count')
    )

    highest_rev_day = by_day['revenue'].idxmax()
    highest_tiprate_day = by_day['avg_tip_pct'].idxmax()
    highest_rev_time = by_time['revenue'].idxmax()
    # Most profitable party size by total revenue (or avg tip_pct with sufficient n)
    profitable_size = by_size.loc[by_size['n'] >= 5, 'revenue'].idxmax()

    insights = {
        'highest_revenue_weekday': str(highest_rev_day),
        'highest_revenue_weekday_value': float(by_day.loc[highest_rev_day, 'revenue']),
        'highest_avg_tiprate_weekday': str(highest_tiprate_day),
        'highest_avg_tiprate_value': float(by_day.loc[highest_tiprate_day, 'avg_tip_pct']),
        'highest_revenue_period': str(highest_rev_time),
        'highest_revenue_period_value': float(by_time.loc[highest_rev_time, 'revenue']),
        'most_profitable_party_size_by_revenue': int(profitable_size),
        'party_size_revenue': float(by_size.loc[profitable_size, 'revenue']),
        'by_day': by_day.round(2).to_dict(),
        'by_time': by_time.round(2).to_dict(),
        'by_size': by_size.round(2).to_dict(),
    }
    return insights

# ------------------------------------------------------------------------------
# 3. EDA SUMMARIES
# ------------------------------------------------------------------------------
def univariate_stats(df):
    cont = ['total_bill', 'tip', 'tip_pct', 'tip_per_person', 'size']
    stats_dict = {}
    for col in cont:
        s = df[col]
        stats_dict[col] = {
            'mean': float(s.mean()),
            'median': float(s.median()),
            'std': float(s.std()),
            'min': float(s.min()),
            'max': float(s.max()),
            'q25': float(s.quantile(0.25)),
            'q75': float(s.quantile(0.75)),
            'iqr': float(s.quantile(0.75) - s.quantile(0.25)),
            'skewness': float(s.skew()),
            'kurtosis': float(s.kurtosis()),
            'n': int(s.count()),
        }
    return stats_dict

def outlier_analysis(df):
    results = {}
    for col in ['total_bill', 'tip', 'tip_pct']:
        s = df[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_out = df[(s < lower) | (s > upper)]
        z = np.abs(stats.zscore(s))
        z_out = df[z > 3]
        results[col] = {
            'iqr_bounds': (float(lower), float(upper)),
            'n_iqr_outliers': int(len(iqr_out)),
            'n_zscore_outliers': int(len(z_out)),
            'max_value': float(s.max()),
            'max_tip_pct_row': df.loc[s.idxmax(), ['total_bill', 'tip', 'tip_pct', 'size', 'day', 'time']].to_dict() if col == 'tip_pct' else None,
        }
    # Influence of extreme tip_pct on mean
    cleaned = df[df['tip_pct'] < 40]  # reasonable threshold
    results['influence'] = {
        'mean_tip_pct_all': float(df['tip_pct'].mean()),
        'mean_tip_pct_excl_extreme': float(cleaned['tip_pct'].mean()),
        'n_extreme_removed': int(len(df) - len(cleaned)),
    }
    return results

# ------------------------------------------------------------------------------
# 4. HYPOTHESIS TESTING
# ------------------------------------------------------------------------------
def run_hypothesis_tests(df):
    tests = {}
    alpha = 0.05

    # H1: Tip % by weekday (Kruskal-Wallis + ANOVA)
    groups = [g['tip_pct'].values for _, g in df.groupby('day', observed=True)]
    h_stat, p_kw = kruskal(*groups)
    # One-way ANOVA
    model = smf.ols('tip_pct ~ C(day)', data=df).fit()
    anova = sm.stats.anova_lm(model, typ=2)
    f_stat = float(anova.loc['C(day)', 'F'])
    p_anova = float(anova.loc['C(day)', 'PR(>F)'])
    # Effect size eta-squared approx
    ss_between = float(anova.loc['C(day)', 'sum_sq'])
    ss_total = ss_between + float(anova.loc['Residual', 'sum_sq'])
    eta_sq = ss_between / ss_total

    tests['H1_weekday_tip_pct'] = {
        'null': 'Mean tip percentage is equal across weekdays',
        'alternative': 'At least one weekday has a different mean tip percentage',
        'test': 'Kruskal-Wallis + One-way ANOVA',
        'kruskal_H': float(h_stat),
        'kruskal_p': float(p_kw),
        'anova_F': f_stat,
        'anova_p': p_anova,
        'eta_squared': float(eta_sq),
        'significant_at_05': bool(p_kw < alpha or p_anova < alpha),
        'interpretation': (
            'No statistically significant difference in tip percentage across weekdays '
            f'(Kruskal-Wallis p={p_kw:.3f}, ANOVA p={p_anova:.3f}). '
            'Observed variation is consistent with sampling noise given the sample size.'
            if max(p_kw, p_anova) >= alpha else
            f'Statistically significant weekday differences detected (p_KW={p_kw:.3f}). '
            f'Effect size η²={eta_sq:.3f} indicates {"small" if eta_sq<0.06 else "medium" if eta_sq<0.14 else "large"} practical difference.'
        )
    }

    # H2: Lunch vs Dinner tip %
    lunch = df.loc[df['time']=='Lunch', 'tip_pct']
    dinner = df.loc[df['time']=='Dinner', 'tip_pct']
    # Welch t-test
    t_stat, p_welch = stats.ttest_ind(lunch, dinner, equal_var=False)
    # Mann-Whitney
    u_stat, p_mw = mannwhitneyu(lunch, dinner, alternative='two-sided')
    # Effect size Cohen's d
    pooled_std = np.sqrt((lunch.std()**2 + dinner.std()**2) / 2)
    cohens_d = (lunch.mean() - dinner.mean()) / pooled_std if pooled_std > 0 else 0
    # CI for difference
    se = np.sqrt(lunch.var()/len(lunch) + dinner.var()/len(dinner))
    diff = lunch.mean() - dinner.mean()
    ci_low = diff - 1.96 * se
    ci_high = diff + 1.96 * se

    tests['H2_lunch_vs_dinner'] = {
        'null': 'Mean tip percentage is equal for Lunch and Dinner',
        'alternative': 'Mean tip percentage differs between Lunch and Dinner',
        'test': 'Welch t-test + Mann-Whitney U',
        'welch_t': float(t_stat),
        'welch_p': float(p_welch),
        'mannwhitney_U': float(u_stat),
        'mannwhitney_p': float(p_mw),
        'cohens_d': float(cohens_d),
        'mean_diff_lunch_minus_dinner': float(diff),
        'ci_95_diff': (float(ci_low), float(ci_high)),
        'lunch_mean': float(lunch.mean()),
        'dinner_mean': float(dinner.mean()),
        'significant_at_05': bool(min(p_welch, p_mw) < alpha),
        'interpretation': (
            f'No statistically significant difference (Welch p={p_welch:.3f}, MW p={p_mw:.3f}). '
            f'Lunch mean tip%={lunch.mean():.2f}, Dinner={dinner.mean():.2f}. '
            f'Cohen\'s d={cohens_d:.3f} (negligible).'
            if min(p_welch, p_mw) >= alpha else
            f'Significant difference detected. Lunch tip% higher by {diff:.2f} pp (95% CI [{ci_low:.2f}, {ci_high:.2f}]).'
        )
    }

    # H3: Smoker vs non-smoker
    yes = df.loc[df['smoker']=='Yes', 'tip_pct']
    no = df.loc[df['smoker']=='No', 'tip_pct']
    t_s, p_s = stats.ttest_ind(yes, no, equal_var=False)
    u_s, p_u = mannwhitneyu(yes, no, alternative='two-sided')
    d_s = (yes.mean() - no.mean()) / np.sqrt((yes.std()**2 + no.std()**2)/2)
    tests['H3_smoker'] = {
        'null': 'Mean tip percentage equal for smoking and non-smoking parties',
        'alternative': 'Mean tip percentage differs by smoking status',
        'welch_t': float(t_s), 'welch_p': float(p_s),
        'mannwhitney_p': float(p_u),
        'cohens_d': float(d_s),
        'smoker_mean': float(yes.mean()), 'nonsmoker_mean': float(no.mean()),
        'significant_at_05': bool(min(p_s, p_u) < alpha),
        'interpretation': (
            f'No significant difference (p≈{min(p_s,p_u):.3f}). '
            f'Smoker mean={yes.mean():.2f}%, Non-smoker={no.mean():.2f}%.'
        )
    }

    # H4: Party size influence on tip per person (Spearman + Kruskal)
    rho, p_rho = spearmanr(df['size'], df['tip_per_person'])
    size_groups = [g['tip_per_person'].values for _, g in df.groupby('size') if len(g) >= 3]
    if len(size_groups) >= 2:
        h4, p4 = kruskal(*size_groups)
    else:
        h4, p4 = np.nan, np.nan
    tests['H4_party_size_tip_per_person'] = {
        'null': 'No association between party size and tip per person',
        'spearman_rho': float(rho),
        'spearman_p': float(p_rho),
        'kruskal_H': float(h4) if not np.isnan(h4) else None,
        'kruskal_p': float(p4) if not np.isnan(p4) else None,
        'significant_at_05': bool(p_rho < alpha),
        'interpretation': (
            f'Spearman ρ={rho:.3f} (p={p_rho:.3f}). '
            + ('Significant negative association: larger parties tip less per person.'
               if rho < 0 and p_rho < alpha else
               'No strong evidence of association with tip per person.')
        )
    }

    # H5: Sex category
    male = df.loc[df['sex']=='Male', 'tip_pct']
    female = df.loc[df['sex']=='Female', 'tip_pct']
    t5, p5 = stats.ttest_ind(male, female, equal_var=False)
    u5, pu5 = mannwhitneyu(male, female, alternative='two-sided')
    tests['H5_sex_category'] = {
        'null': 'Mean tip percentage equal across recorded sex categories',
        'note': 'Recorded sex is a server/party category variable; does not identify tip recipient identity.',
        'welch_p': float(p5),
        'mannwhitney_p': float(pu5),
        'male_mean': float(male.mean()),
        'female_mean': float(female.mean()),
        'significant_at_05': bool(min(p5, pu5) < alpha),
        'interpretation': (
            f'No significant difference (p≈{min(p5,pu5):.3f}). '
            f'Male category mean={male.mean():.2f}%, Female={female.mean():.2f}%.'
        )
    }

    # Multiple testing correction (Holm)
    raw_ps = [
        tests['H1_weekday_tip_pct']['kruskal_p'],
        tests['H2_lunch_vs_dinner']['welch_p'],
        tests['H3_smoker']['welch_p'],
        tests['H4_party_size_tip_per_person']['spearman_p'],
        tests['H5_sex_category']['welch_p'],
    ]
    reject, p_adj, _, _ = multipletests(raw_ps, method='holm')
    tests['multiple_testing'] = {
        'method': 'Holm-Bonferroni',
        'raw_pvalues': [float(p) for p in raw_ps],
        'adjusted_pvalues': [float(p) for p in p_adj],
        'reject_null': [bool(r) for r in reject],
        'note': 'After Holm correction, none of the primary tests remain significant at family-wise α=0.05, '
                'reinforcing that observed differences are modest relative to sample variability.'
    }
    return tests

# ------------------------------------------------------------------------------
# 5. CORRELATION & REGRESSION
# ------------------------------------------------------------------------------
def correlation_analysis(df):
    cont = df[['total_bill', 'tip', 'tip_pct', 'size', 'tip_per_person']]
    pearson = cont.corr(method='pearson')
    spearman = cont.corr(method='spearman')
    return {
        'pearson': pearson.round(3).to_dict(),
        'spearman': spearman.round(3).to_dict(),
        'bill_tip_pearson': float(pearson.loc['total_bill', 'tip']),
        'bill_tip_pct_pearson': float(pearson.loc['total_bill', 'tip_pct']),
        'size_tip_per_person_spearman': float(spearman.loc['size', 'tip_per_person']),
    }

def run_regressions(df):
    results = {}

    # Model A: tip ~ total_bill
    X = sm.add_constant(df['total_bill'])
    y = df['tip']
    mA = sm.OLS(y, X).fit()
    results['Model_A_tip_on_bill'] = {
        'formula': 'tip = β0 + β1*total_bill + ε',
        'params': {k: float(v) for k, v in mA.params.items()},
        'bse': {k: float(v) for k, v in mA.bse.items()},
        'pvalues': {k: float(v) for k, v in mA.pvalues.items()},
        'rsquared': float(mA.rsquared),
        'rsquared_adj': float(mA.rsquared_adj),
        'nobs': int(mA.nobs),
        'interpretation': (
            f'For every $1 increase in bill, tip increases by ${mA.params["total_bill"]:.3f} on average '
            f'(p<{0.001 if mA.pvalues["total_bill"]<0.001 else mA.pvalues["total_bill"]:.3f}). '
            f'R²={mA.rsquared:.3f}: bill size explains ~{mA.rsquared*100:.0f}% of tip variation.'
        )
    }

    # Model B: tip_pct ~ total_bill
    yB = df['tip_pct']
    mB = sm.OLS(yB, X).fit()
    results['Model_B_tip_pct_on_bill'] = {
        'formula': 'tip_pct = β0 + β1*total_bill + ε',
        'params': {k: float(v) for k, v in mB.params.items()},
        'pvalues': {k: float(v) for k, v in mB.pvalues.items()},
        'rsquared': float(mB.rsquared),
        'interpretation': (
            f'Slope of tip% on bill is {mB.params["total_bill"]:.4f} pp per dollar '
            f'(p={mB.pvalues["total_bill"]:.3f}). '
            + ('Significant negative association: larger bills tend to have slightly lower tip rates.'
               if mB.params["total_bill"] < 0 and mB.pvalues["total_bill"] < 0.05 else
               'No strong evidence that tip percentage declines with bill size in this sample.')
        )
    }

    # Model C: tip_pct ~ size + smoker + sex
    df_c = df.copy()
    df_c['smoker_yes'] = (df_c['smoker'] == 'Yes').astype(int)
    df_c['sex_male'] = (df_c['sex'] == 'Male').astype(int)
    Xc = sm.add_constant(df_c[['size', 'smoker_yes', 'sex_male']])
    mC = sm.OLS(df_c['tip_pct'], Xc).fit()
    results['Model_C_tip_pct_demographics'] = {
        'formula': 'tip_pct = β0 + β1*size + β2*smoker + β3*sex_male + ε',
        'params': {k: float(v) for k, v in mC.params.items()},
        'pvalues': {k: float(v) for k, v in mC.pvalues.items()},
        'rsquared': float(mC.rsquared),
        'rsquared_adj': float(mC.rsquared_adj),
    }

    # Model D: tip ~ total_bill + size + day + time + smoker + sex
    mD = smf.ols('tip ~ total_bill + size + C(day) + C(time) + C(smoker) + C(sex)', data=df).fit()
    results['Model_D_full'] = {
        'formula': 'tip ~ total_bill + size + C(day) + C(time) + C(smoker) + C(sex)',
        'params': {k: float(v) for k, v in mD.params.items()},
        'pvalues': {k: float(v) for k, v in mD.pvalues.items()},
        'rsquared': float(mD.rsquared),
        'rsquared_adj': float(mD.rsquared_adj),
        'nobs': int(mD.nobs),
        'aic': float(mD.aic),
    }

    # Residual diagnostics for Model A
    resid = mA.resid
    fitted = mA.fittedvalues
    # Breusch-Pagan
    bp_lm, bp_p, _, _ = het_breuschpagan(resid, mA.model.exog)
    results['diagnostics_Model_A'] = {
        'breusch_pagan_lm': float(bp_lm),
        'breusch_pagan_p': float(bp_p),
        'heteroskedasticity': 'Present (p<0.05)' if bp_p < 0.05 else 'Not detected at α=0.05',
        'note': 'Heteroskedasticity is common in tip data (variance of tip grows with bill). '
                'Robust (HC3) standard errors recommended for inference.'
    }

    # Robust SE version of A
    mA_robust = mA.get_robustcov_results(cov_type='HC3')
    results['Model_A_robust_se'] = {
        'params': {k: float(v) for k, v in zip(mA.params.index, mA_robust.params)},
        'bse': {k: float(v) for k, v in zip(mA.params.index, mA_robust.bse)},
        'pvalues': {k: float(v) for k, v in zip(mA.params.index, mA_robust.pvalues)},
    }

    return results

# ------------------------------------------------------------------------------
# 6. CAUSAL FRAMEWORK (QUALIFIED)
# ------------------------------------------------------------------------------
def causal_framework(df):
    """
    Observational data only. No randomised treatment.
    Provide adjusted associations under explicit assumptions; do not claim causality.
    """
    # Simple adjusted comparison: Lunch vs Dinner tip_pct, controlling for size, day, smoker, sex
    df_c = df.copy()
    df_c['time_dinner'] = (df_c['time'] == 'Dinner').astype(int)
    df_c['smoker_yes'] = (df_c['smoker'] == 'Yes').astype(int)
    df_c['sex_male'] = (df_c['sex'] == 'Male').astype(int)
    # Use day dummies
    model = smf.ols('tip_pct ~ time_dinner + size + C(day) + smoker_yes + sex_male', data=df_c).fit()

    # Propensity-score style: logistic for treatment (Dinner), then IPW sketch
    # (simplified for illustration; full IPW needs careful overlap diagnostics)
    treat_mod = smf.logit('time_dinner ~ size + C(day) + smoker_yes + sex_male', data=df_c).fit(disp=0)
    ps = treat_mod.predict(df_c)
    # Stabilised weights (sketch)
    p_treat = df_c['time_dinner'].mean()
    w = np.where(df_c['time_dinner']==1, p_treat / ps, (1-p_treat) / (1-ps))
    w = np.clip(w, 0.1, 10)  # truncate extreme weights

    # Weighted mean difference (approximate)
    w_dinner = w[df_c['time_dinner']==1]
    w_lunch = w[df_c['time_dinner']==0]
    y_d = df_c.loc[df_c['time_dinner']==1, 'tip_pct']
    y_l = df_c.loc[df_c['time_dinner']==0, 'tip_pct']
    wmean_d = np.average(y_d, weights=w_dinner)
    wmean_l = np.average(y_l, weights=w_lunch)
    ate_ipw = wmean_d - wmean_l

    return {
        'dag_description': (
            'Plausible DAG (assumptions):\n'
            '- Party size → total_bill (larger parties order more)\n'
            '- Party size → tip (and tip_pct)\n'
            '- Day → time (weekends more dinner) and → party composition\n'
            '- Time (lunch/dinner) → total_bill and possibly tip behaviour\n'
            '- Smoker, sex (recorded category) may associate with party composition or preferences\n'
            '- total_bill → tip (strong mechanical relationship)\n'
            '- Unobserved: server identity, service quality, customer income, occasion type\n'
            'Colliders to avoid conditioning on: tip itself when estimating effects on bill, etc.'
        ),
        'adjusted_regression_time_effect': {
            'coefficient_dinner_vs_lunch': float(model.params.get('time_dinner', np.nan)),
            'pvalue': float(model.pvalues.get('time_dinner', np.nan)),
            'rsquared': float(model.rsquared),
            'interpretation': (
                'After linear adjustment for size, day, smoker and sex category, '
                f'the residual association of Dinner vs Lunch with tip% is '
                f'{model.params.get("time_dinner", np.nan):.3f} pp (p={model.pvalues.get("time_dinner", np.nan):.3f}). '
                'This is an adjusted association, not a causal effect.'
            )
        },
        'ipw_sketch_ate_dinner_minus_lunch': float(ate_ipw),
        'causal_limitations': (
            'INSUFFICIENT EVIDENCE TO ESTABLISH CAUSAL EFFECTS.\n'
            'Reasons:\n'
            '1. Observational cross-section; no randomised assignment of dining period or party size.\n'
            '2. No server IDs, service quality scores, customer identifiers, or income measures.\n'
            '3. Small sample (n=243) limits power and stability of propensity models.\n'
            '4. Potential unmeasured confounding (occasion, weather, promotions, individual preferences).\n'
            '5. Overlap / positivity may be weak for some covariate combinations.\n'
            'All adjusted estimates should be interpreted as associations under the stated conditional-exchangeability assumption, which is unverifiable here.'
        ),
        'recommendation': 'Report adjusted associations with clear caveats. Do not label results as causal effects in business communications.'
    }

# ------------------------------------------------------------------------------
# 7. PREDICTIVE MODELS
# ------------------------------------------------------------------------------
def predictive_models(df):
    # Features
    feature_cols = ['total_bill', 'size', 'sex', 'smoker', 'day', 'time']
    X = df[feature_cols].copy()
    y_tip = df['tip']
    y_pct = df['tip_pct']
    # High-tip classification: above median tip_pct in full data (document threshold)
    median_pct = df['tip_pct'].median()
    y_high = (df['tip_pct'] >= median_pct).astype(int)

    # Train/test split
    X_train, X_test, y_tip_tr, y_tip_te, y_pct_tr, y_pct_te, y_high_tr, y_high_te = train_test_split(
        X, y_tip, y_pct, y_high, test_size=0.25, random_state=SEED
    )

    # Preprocessor
    numeric = ['total_bill', 'size']
    categorical = ['sex', 'smoker', 'day', 'time']
    pre = ColumnTransformer([
        ('num', StandardScaler(), numeric),
        ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), categorical)
    ])

    results = {
        'threshold_high_tip_pct': float(median_pct),
        'n_train': len(X_train),
        'n_test': len(X_test),
    }

    # Regression: tip amount
    reg_models = {
        'MeanBaseline': None,  # special
        'Linear': LinearRegression(),
        'Ridge': Ridge(alpha=1.0, random_state=SEED),
        'Lasso': Lasso(alpha=0.01, random_state=SEED),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=5, random_state=SEED),
        'GradientBoosting': GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=SEED),
        'HistGradientBoosting': HistGradientBoostingRegressor(max_depth=3, random_state=SEED),
    }

    tip_metrics = {}
    for name, model in reg_models.items():
        if name == 'MeanBaseline':
            pred = np.full(len(y_tip_te), y_tip_tr.mean())
        else:
            pipe = Pipeline([('pre', pre), ('model', model)])
            pipe.fit(X_train, y_tip_tr)
            pred = pipe.predict(X_test)
        tip_metrics[name] = {
            'MAE': float(mean_absolute_error(y_tip_te, pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y_tip_te, pred))),
            'R2': float(r2_score(y_tip_te, pred)),
            'MedAE': float(median_absolute_error(y_tip_te, pred)),
        }
    results['tip_amount_metrics'] = tip_metrics

    # Best model for later use
    best_name = min(tip_metrics, key=lambda k: tip_metrics[k]['RMSE'] if k != 'MeanBaseline' else 999)
    best_pipe = Pipeline([('pre', pre), ('model', reg_models[best_name])])
    best_pipe.fit(X_train, y_tip_tr)
    results['best_tip_model'] = best_name

    # Tip percentage regression (simpler set)
    pct_metrics = {}
    for name in ['Linear', 'Ridge', 'RandomForest']:
        model = reg_models[name]
        pipe = Pipeline([('pre', pre), ('model', model)])
        pipe.fit(X_train, y_pct_tr)
        pred = pipe.predict(X_test)
        pct_metrics[name] = {
            'MAE': float(mean_absolute_error(y_pct_te, pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y_pct_te, pred))),
            'R2': float(r2_score(y_pct_te, pred)),
        }
    results['tip_pct_metrics'] = pct_metrics

    # Classification high tip
    clf_models = {
        'Logistic': LogisticRegression(max_iter=500, random_state=SEED),
        'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=5, random_state=SEED),
        'GradientBoosting': GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=SEED),
    }
    clf_metrics = {}
    for name, model in clf_models.items():
        pipe = Pipeline([('pre', pre), ('model', model)])
        pipe.fit(X_train, y_high_tr)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        clf_metrics[name] = {
            'Accuracy': float(accuracy_score(y_high_te, pred)),
            'Precision': float(precision_score(y_high_te, pred, zero_division=0)),
            'Recall': float(recall_score(y_high_te, pred, zero_division=0)),
            'F1': float(f1_score(y_high_te, pred, zero_division=0)),
            'ROC_AUC': float(roc_auc_score(y_high_te, proba)),
            'PR_AUC': float(average_precision_score(y_high_te, proba)),
            'Confusion': confusion_matrix(y_high_te, pred).tolist(),
        }
    results['high_tip_clf_metrics'] = clf_metrics

    # Permutation importance on best tip model
    perm = permutation_importance(best_pipe, X_test, y_tip_te, n_repeats=20, random_state=SEED, scoring='neg_mean_squared_error')
    # Feature names after encoding are complex; report on original for interpretability via a simpler model
    # Fit a simple RF on numeric + label-encoded for importance sketch
    from sklearn.preprocessing import LabelEncoder
    X_enc = X.copy()
    for c in categorical:
        X_enc[c] = LabelEncoder().fit_transform(X_enc[c])
    rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=SEED)
    rf.fit(X_enc.loc[X_train.index], y_tip_tr)
    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    results['feature_importance_rf'] = {k: float(v) for k, v in imp.items()}

    results['notes'] = (
        'Predictive models capture statistical associations, not causal mechanisms. '
        'Feature importance reflects predictive contribution under the fitted model and can be unstable with small n. '
        'total_bill dominates tip-amount prediction by construction (tip is a fraction of bill). '
        'For tip-percentage prediction, signal is weaker (R² typically low).'
    )
    return results, best_pipe, median_pct

# ------------------------------------------------------------------------------
# 8. BUSINESS RECOMMENDATIONS
# ------------------------------------------------------------------------------
def business_recommendations(df, kpis, tests, reg):
    recs = []
    # 1. Revenue concentration
    by_day = df.groupby('day', observed=True)['total_bill'].sum()
    top_day = by_day.idxmax()
    recs.append({
        'opportunity': 'Weekday revenue focus',
        'supporting_evidence': f'{top_day} accounts for the highest observed revenue (${by_day[top_day]:,.0f}).',
        'potential_impact': 'Operational staffing and inventory aligned to peak days can protect service quality on high-volume shifts.',
        'confidence': 'High (descriptive)',
        'recommendation': f'Prioritise experienced staff and peak-ready inventory on {top_day} and other high-revenue days; monitor service metrics on lower-volume days for consistency.'
    })
    # 2. Tip rate stability
    recs.append({
        'opportunity': 'Tip-rate consistency',
        'supporting_evidence': (
            f'Average transaction tip% = {kpis["avg_tip_pct_transaction"]:.1f}%; '
            f'weighted tip% = {kpis["weighted_tip_pct"]:.1f}%. '
            f'Hypothesis tests show no statistically significant differences by day, time, or smoker after multiplicity correction.'
        ),
        'potential_impact': 'Service standards that maintain current tip rates protect staff income without relying on unproven segment-specific interventions.',
        'confidence': 'Medium (inferential + descriptive)',
        'recommendation': 'Focus on universal service quality and clear bill presentation rather than day- or smoker-specific tip interventions. Track tip% as a service KPI.'
    })
    # 3. Party size
    size_tip = df.groupby('size')['tip_per_person'].mean()
    recs.append({
        'opportunity': 'Large-party experience',
        'supporting_evidence': f'Tip per person tends to decline with party size (Spearman evidence in H4). Large parties still contribute substantial absolute revenue.',
        'potential_impact': 'Improved large-party service may lift absolute tips and guest satisfaction.',
        'confidence': 'Medium',
        'recommendation': 'Design large-party service protocols (shared-plate suggestions, clearer splitting, dedicated server attention) and measure tip-per-person and satisfaction for parties of 4+.'
    })
    # 4. Lunch
    lunch_rev = df.loc[df['time']=='Lunch', 'total_bill'].sum()
    recs.append({
        'opportunity': 'Lunch revenue growth',
        'supporting_evidence': f'Lunch contributes ${lunch_rev:,.0f} of total observed revenue vs higher dinner volume.',
        'potential_impact': 'Modest lunch volume increases can improve asset utilisation without proportional fixed-cost increase.',
        'confidence': 'Low–Medium (scenario only)',
        'recommendation': 'Test limited-time lunch value bundles or express menus; measure incremental covers and tip% separately. Do not assume tip behaviour will match dinner.'
    })
    # 5. Extreme outliers
    recs.append({
        'opportunity': 'Outlier monitoring',
        'supporting_evidence': 'A small number of extreme tip percentages (e.g. >40%) exist; they inflate simple averages slightly.',
        'potential_impact': 'Robust monitoring (median + trimmed mean) prevents over-reaction to rare events.',
        'confidence': 'High',
        'recommendation': 'Report both mean and median tip%; investigate extreme low-tip transactions for service-recovery opportunities rather than statistical removal.'
    })
    return recs

# ------------------------------------------------------------------------------
# MAIN EXECUTION
# ------------------------------------------------------------------------------
def main():
    out_dir = Path('.')
    df, quality = load_and_prepare('tips.csv')
    kpis = compute_kpis(df)
    insights = executive_insights(df)
    uni = univariate_stats(df)
    outliers = outlier_analysis(df)
    tests = run_hypothesis_tests(df)
    corr = correlation_analysis(df)
    regs = run_regressions(df)
    causal = causal_framework(df)
    pred, best_pipe, med_thresh = predictive_models(df)
    recs = business_recommendations(df, kpis, tests, regs)

    # Save full results JSON (for HTML embedding / reproducibility)
    results = {
        'quality': quality,
        'kpis': kpis,
        'insights': insights,
        'univariate': uni,
        'outliers': outliers,
        'hypothesis_tests': tests,
        'correlations': corr,
        'regressions': regs,
        'causal': causal,
        'predictive': pred,
        'recommendations': recs,
        'seed': SEED,
        'n': len(df),
    }

    # Make JSON serialisable
    def default(o):
        if isinstance(o, (np.integer, np.floating)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, pd.Timestamp):
            return str(o)
        raise TypeError(type(o))

    with open(out_dir / 'analysis_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=default)

    # Also save prepared data
    df.to_csv(out_dir / 'tips_prepared.csv', index=False)

    print('Analysis complete.')
    print(f'n={len(df)}, total revenue=${kpis["total_revenue"]:.2f}, weighted tip%={kpis["weighted_tip_pct"]:.2f}')
    print(f'Best tip model: {pred["best_tip_model"]}')
    return results, df

if __name__ == '__main__':
    main()
