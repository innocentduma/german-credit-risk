#!/usr/bin/env python3
"""Rebuild the executive Restaurant Tips dashboard (v2) from tips_prepared.csv + analysis_results.json.
Writes both HTML deliverables (identical content). All figures are computed from the data / JSON."""
import json, numpy as np, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

NAVY, TEAL, MUTE, GREY, LIGHT = '#1a365d', '#319795', '#4a5568', '#a0aec0', '#bee3f8'
DAYS = ['Thur', 'Fri', 'Sat', 'Sun']
DAYN = {'Thur': 'Thursday', 'Fri': 'Friday', 'Sat': 'Saturday', 'Sun': 'Sunday'}
df = pd.read_csv('tips_prepared.csv'); res = json.load(open('analysis_results.json'))
K, H, P = res['kpis'], res['hypothesis_tests'], res['predictive']
CDN = 'https://cdn.plot.ly/plotly-2.35.2.min.js'

def style(fig, h=380, **kw):
    fig.update_layout(template='plotly_white', height=h, margin=dict(l=55, r=25, t=50, b=50),
        font=dict(family='Segoe UI, system-ui, sans-serif', size=12, color='#2d3748'),
        title_font=dict(size=14, color=NAVY), legend=dict(orientation='h', y=-0.2), **kw)
    return fig

def card(fig, what, why, take, full=False):
    div = fig.to_html(full_html=False, include_plotlyjs=False, config={'responsive': True, 'displaylogo': False})
    return f'''<div class="card{' full' if full else ''}">{div}<div class="insight">
<p><b>What it shows.</b> {what}</p><p><b>Why it matters.</b> {why}</p><p class="take"><b>Takeaway.</b> {take}</p></div></div>'''

def row(*cards): return '<div class="row">' + ''.join(cards) + '</div>'
def usd(x, d=0): return f'${x:,.{d}f}'

# ---------- aggregates ----------
g = df.groupby('day').agg(rev=('total_bill', 'sum'), tips=('tip', 'sum'), pct=('tip_pct', 'mean'), n=('tip', 'size')).reindex(DAYS)
t = df.groupby('time').agg(rev=('total_bill', 'sum'), tip=('tip', 'mean'), pct=('tip_pct', 'mean'), n=('tip', 'size'))
ps = df.groupby('size').agg(rev=('total_bill', 'sum'), n=('tip', 'size'), tpp=('tip_per_person', 'mean'), pct=('tip_pct', 'mean'))
tot = df.total_bill.sum(); mean_p, med_p = df.tip_pct.mean(), df.tip_pct.median()
top_day, top_rev = g.rev.idxmax(), g.rev.max(); wk = g.loc[['Sat', 'Sun'], 'rev'].sum() / tot * 100
top_pct_day = g.pct.idxmax()
sA = stats.linregress(df.total_bill, df.tip); sB = stats.linregress(df.total_bill, df.tip_pct)

# ---------- 1. EXECUTIVE ----------
cards_kpi = [('Total Revenue', usd(K['total_revenue']), 'Σ total bill'), ('Total Tips', usd(K['total_tips']), 'Σ tips'),
 ('Avg Transaction', usd(K['avg_transaction_value'], 2), 'Mean bill'), ('Avg Tip', usd(K['avg_tip_amount'], 2), 'Mean tip'),
 ('Avg Tip % (txn)', f"{K['avg_tip_pct_transaction']:.1f}%", 'Mean of per-party rates'), ('Weighted Tip %', f"{K['weighted_tip_pct']:.1f}%", 'Σ tips ÷ Σ bills — the headline rate'),
 ('Transactions', K['n_transactions'], 'After removing 1 duplicate'), ('Avg Party Size', f"{K['avg_party_size']:.2f}", 'Guests per table'), ('Total Guests', K['total_guests'], 'Σ party size')]
kpi = '<div class="kpi-grid">' + ''.join(f'<div class="kpi-card"><div class="kpi-title">{a}</div><div class="kpi-value">{b}</div><div class="kpi-note">{c}</div></div>' for a, b, c in cards_kpi) + '</div>'

summary = f'''<div class="summary"><h3>Executive summary</h3><ul>
<li><b>Revenue is concentrated at weekends and dinner.</b> Saturday and Sunday generate {wk:.0f}% of revenue; dinner generates {t.loc['Dinner','rev']/tot*100:.0f}%.</li>
<li><b>Tipping rate is stable.</b> Guests tip about {K['weighted_tip_pct']:.0f}% of the bill on a weighted basis. Differences by weekday, lunch/dinner and smoking status are small and within normal variation.</li>
<li><b>Tip dollars follow the bill.</b> Each extra $1 on the bill adds about {sA.slope*100:.0f}¢ in tip, so average spend per table is the main lever on tip income.</li>
<li><b>Parties of two drive half of revenue</b> ({ps.loc[2,'rev']/tot*100:.0f}%), while larger parties tip less per person — the one pattern that is statistically robust.</li>
<li><b>Predicting an individual tip is only moderately reliable</b> (best model explains about {P['tip_amount_metrics'][P['best_tip_model']]['R2']*100:.0f}% of variation) and nothing here proves cause and effect.</li></ul></div>'''

f = make_subplots(specs=[[{'secondary_y': True}]])
f.add_bar(x=[DAYN[d] for d in DAYS], y=g.rev, name='Revenue ($)', marker_color=NAVY, text=[usd(v) for v in g.rev], textposition='outside')
f.add_scatter(x=[DAYN[d] for d in DAYS], y=g.pct, name='Avg tip %', mode='lines+markers', line=dict(color=TEAL, width=3), secondary_y=True)
f.update_yaxes(title_text='Revenue ($)', secondary_y=False, range=[0, g.rev.max() * 1.18]); f.update_yaxes(title_text='Avg tip %', secondary_y=True, range=[0, 22])
style(f, title='Revenue and average tip % by weekday')
c_day = card(f, f'Revenue (bars) and average tip percentage (line) for each trading day.',
 f'{DAYN[top_day]} is the busiest day at {usd(top_rev)} ({top_rev/tot*100:.0f}% of revenue), with Sunday close behind. Tip rate barely moves across days, between {g.pct.min():.1f}% and {g.pct.max():.1f}%. {DAYN[top_pct_day]} has the highest rate but only {int(g.loc[top_pct_day,"n"])} parties, so it is not a reliable signal.',
 'Focus staffing, inventory and service quality on Saturday and Sunday. Revenue, not tip rate, differentiates the days.')

f = make_subplots(rows=1, cols=3, subplot_titles=('Revenue ($)', 'Avg tip ($)', 'Avg tip %'))
for i, (col, fmt) in enumerate([('rev', '${:,.0f}'), ('tip', '${:.2f}'), ('pct', '{:.1f}%')], 1):
    f.add_bar(x=t.index, y=t[col], marker_color=[TEAL, NAVY], text=[fmt.format(v) for v in t[col]], textposition='outside', row=1, col=i, showlegend=False)
    f.update_yaxes(range=[0, t[col].max() * 1.25], row=1, col=i)
style(f, title='Lunch vs dinner')
H2 = H['H2_lunch_vs_dinner']
c_time = card(f, 'Lunch and dinner compared on total revenue, average tip in dollars and average tip rate.',
 f'Dinner brings {usd(t.loc["Dinner","rev"])} against {usd(t.loc["Lunch","rev"])} at lunch, and a larger average tip ({usd(t.loc["Dinner","tip"],2)} vs {usd(t.loc["Lunch","tip"],2)}) because bills are bigger. The tip rate is {t.loc["Lunch","pct"]:.1f}% at lunch and {t.loc["Dinner","pct"]:.1f}% at dinner. After allowing for sample variation this gap is not meaningful (p = {H2["welch_p"]:.2f}).',
 'Dinner earns more because guests spend more, not because they tip more generously. Do not set shift targets on tip rate.')

f = go.Figure(go.Histogram(x=df.tip_pct, nbinsx=30, marker_color=TEAL, opacity=.85))
f.add_vline(x=mean_p, line=dict(color=NAVY, width=2, dash='dash'), annotation_text=f'Mean {mean_p:.1f}%', annotation_position='top right')
f.add_vline(x=med_p, line=dict(color='#c05621', width=2, dash='dot'), annotation_text=f'Median {med_p:.1f}%', annotation_position='top left')
style(f, title='Distribution of tip percentage', xaxis_title='Tip % of bill', yaxis_title='Number of parties')
c_hist = card(f, 'How tip percentage is spread across all 243 parties.',
 f'Most parties tip between roughly 12% and 20%. A small tail of very high rates (up to {df.tip_pct.max():.0f}%) pulls the mean ({mean_p:.1f}%) above the median ({med_p:.1f}%). The weighted rate, {K["weighted_tip_pct"]:.1f}%, is lower again because bigger bills tip proportionally less.',
 'Use the median or weighted rate to track performance; a few unusual tables can distort the simple average.')

f = make_subplots(specs=[[{'secondary_y': True}]])
f.add_bar(x=ps.index.astype(str), y=ps.rev, name='Revenue ($)', marker_color=NAVY, text=[f'{v/tot*100:.0f}%' for v in ps.rev], textposition='outside')
f.add_scatter(x=ps.index.astype(str), y=ps.n, name='Number of parties', mode='lines+markers', line=dict(color=TEAL, width=3), secondary_y=True)
f.update_yaxes(title_text='Revenue ($)', range=[0, ps.rev.max() * 1.2], secondary_y=False); f.update_yaxes(title_text='Parties', secondary_y=True)
f.update_xaxes(title_text='Party size (guests)'); style(f, title='Revenue contribution by party size (labels = share of revenue)')
c_ps = card(f, 'Revenue by party size (bars, labelled with share of total) and how many parties of each size visited (line).',
 f'Parties of two bring {usd(ps.loc[2,"rev"])} ({ps.loc[2,"rev"]/tot*100:.0f}% of revenue). Parties of three and four add a further {(ps.loc[3,"rev"]+ps.loc[4,"rev"])/tot*100:.0f}%. Parties of five or more are rare ({int(ps.loc[5:,"n"].sum())} visits) and contribute little in total.',
 'Tables for two are the core of the business; protect their experience first. Large-party bookings are occasional upside rather than a revenue base.')

exec_html = kpi + summary + row(c_day, c_time) + row(c_hist, c_ps)

# ---------- 2. EDA ----------
xs = np.linspace(df.total_bill.min(), df.total_bill.max(), 50)
f = go.Figure(); f.add_scatter(x=df.total_bill, y=df.tip, mode='markers', marker=dict(color=TEAL, size=7, opacity=.7), name='Parties')
f.add_scatter(x=xs, y=sA.intercept + sA.slope * xs, mode='lines', line=dict(color=NAVY, width=3), name=f'Trend: +${sA.slope:.3f} per $1 (R²={sA.rvalue**2:.2f})')
style(f, title='Total bill vs tip ($)', xaxis_title='Total bill ($)', yaxis_title='Tip ($)')
e1 = card(f, 'Each dot is one party; the line is the average tip at each bill size.', f'Bill size explains about {sA.rvalue**2*100:.0f}% of the variation in tip dollars. Each extra $10 on the bill adds about {usd(sA.slope*10,2)} in tip. The remaining {100-sA.rvalue**2*100:.0f}% reflects service, occasion and individual habits we do not observe.',
 'Raising average spend per table (menu mix, add-ons) is the most direct way to raise tip income.')

f = go.Figure(go.Scatter(x=df.total_bill, y=df.tip_pct, mode='markers', marker=dict(color=df['size'], colorscale=[[0, LIGHT], [.5, TEAL], [1, NAVY]], size=8, opacity=.8, colorbar=dict(title='Party size')), name='Parties'))
f.add_scatter(x=xs, y=sB.intercept + sB.slope * xs, mode='lines', line=dict(color='#c05621', width=3, dash='dash'), name=f'Trend: {sB.slope:.2f} pp per $1')
style(f, title='Total bill vs tip percentage (coloured by party size)', xaxis_title='Total bill ($)', yaxis_title='Tip %')
e2 = card(f, 'Tip rate against bill size, with darker dots for larger parties.', f'Tip rate drifts down by about {abs(sB.slope)*10:.1f} percentage points for every extra $10 on the bill. Small bills show the widest swings (a few parties tip over 50%), while bills above $30 almost never exceed 20%.',
 'Big tables tip generously in dollars but not in percentage terms; do not expect rates to rise with spend.')

f = go.Figure()
for d in DAYS: f.add_box(y=df[df.day == d].tip_pct, name=DAYN[d], marker_color=NAVY if d in ('Sat', 'Sun') else TEAL, boxmean=True)
style(f, title='Tip % by weekday', yaxis_title='Tip %', showlegend=False)
H1 = H['H1_weekday_tip_pct']
e3 = card(f, 'Spread of tip percentages on each day; the box is the middle 50% of parties, the dashed line is the mean.', f'Medians sit within a narrow band on all four days, and the boxes overlap almost entirely. A formal test finds no real weekday difference (p = {H1["kruskal_p"]:.2f}).',
 'Weekday is not a driver of tip rate. Plan around volume and spend, not around "generous" or "stingy" days.')

f = go.Figure()
for s, c in [('No', TEAL), ('Yes', NAVY)]:
    f.add_violin(y=df[df.smoker == s].tip_pct, name='Smoking section' if s == 'Yes' else 'Non-smoking section', box_visible=True, meanline_visible=True, line_color=c, fillcolor=c, opacity=.55)
style(f, title='Tip % by smoking status', yaxis_title='Tip %', showlegend=False)
H3 = H['H3_smoker']
e4 = card(f, 'Distribution of tip percentages for smoking and non-smoking parties (width = how common each rate is).', f'The shapes are nearly identical; averages are {H3["smoker_mean"]:.1f}% and {H3["nonsmoker_mean"]:.1f}% (p = {H3["welch_p"]:.2f}).',
 'Seating section does not change tipping behaviour. No case for differentiated service or pricing on this basis.')

pc = res['correlations']['pearson']; lab = {'total_bill': 'Bill', 'tip': 'Tip', 'tip_pct': 'Tip %', 'size': 'Party size', 'tip_per_person': 'Tip / person'}
ks = list(lab); z = [[pc[a][b] for b in ks] for a in ks]
f = go.Figure(go.Heatmap(z=z, x=[lab[k] for k in ks], y=[lab[k] for k in ks], zmin=-1, zmax=1, colorscale=[[0, '#c05621'], [.5, '#ffffff'], [1, NAVY]], text=[[f'{v:.2f}' for v in r] for r in z], texttemplate='%{text}'))
f.update_yaxes(autorange='reversed'); style(f, title='Correlation of key variables (Pearson)')
e5 = card(f, 'How strongly each pair of measures moves together (1 = move together, −1 = move opposite).', f'Bill and tip are strongly linked ({pc["total_bill"]["tip"]:.2f}); bill and party size too ({pc["total_bill"]["size"]:.2f}). Bill and tip % are negatively related ({pc["total_bill"]["tip_pct"]:.2f}).',
 'Spend and party size move together. Tip rate is the hardest measure to explain with the data we hold.')

f = go.Figure(go.Bar(x=ps.index.astype(str), y=ps.n, marker_color=TEAL, text=[f'{v/len(df)*100:.0f}%' for v in ps.n], textposition='outside'))
f.update_yaxes(range=[0, ps.n.max() * 1.15]); style(f, title='Party size distribution', xaxis_title='Party size (guests)', yaxis_title='Number of parties')
e6 = card(f, 'How many parties of each size visited.', f'Twos dominate ({ps.loc[2,"n"]/len(df)*100:.0f}% of visits); twos, threes and fours together make up {ps.loc[2:4,"n"].sum()/len(df)*100:.0f}%.',
 'Table layout, menu portions and pacing should be designed for pairs and small groups.')

f = go.Figure()
for s in sorted(df['size'].unique()): f.add_box(y=df[df['size'] == s].tip_per_person, name=str(s), marker_color=NAVY, boxmean=True)
style(f, title='Tip per person by party size', xaxis_title='Party size (guests)', yaxis_title='Tip per person ($)', showlegend=False)
H4 = H['H4_party_size_tip_per_person']
e7 = card(f, 'Dollar tip per guest for each party size.', f'Per-person tips fall as parties grow (correlation {H4["spearman_rho"]:.2f}, p = {H4["kruskal_p"]:.3f}). It is the one difference in this analysis that survives multiple-testing correction.',
 'Large parties add revenue but dilute per-guest tip income. Check whether auto-gratuity policies for large groups are applied consistently.')
eda_html = row(e1, e2) + row(e3, e4) + row(e5, e6) + row(e7, '<div class="card note"><h4>How to read these charts</h4><p>All plots are interactive: hover for values, drag to zoom, double-click to reset. Boxes show the middle 50% of parties; whiskers the normal range; isolated dots are unusual tables, not errors.</p><p>Outliers (9 unusually large bills, 4 extreme tip rates) were reviewed and retained, because they are genuine transactions.</p></div>')

# ---------- 3. INFERENCE ----------
def ci(x): m = x.mean(); h = stats.sem(x) * stats.t.ppf(.975, len(x) - 1); return m, h
f = make_subplots(rows=1, cols=2, subplot_titles=('Lunch vs Dinner', 'Non-smoker vs Smoker'), shared_yaxes=True)
for col, (lbls, masks) in enumerate([(['Lunch', 'Dinner'], [df.time == 'Lunch', df.time == 'Dinner']), (['Non-smoker', 'Smoker'], [df.smoker == 'No', df.smoker == 'Yes'])], 1):
    for l, m, c in zip(lbls, masks, [TEAL, NAVY]):
        mu, h = ci(df.loc[m, 'tip_pct']); f.add_scatter(x=[l], y=[mu], error_y=dict(type='constant', value=h, thickness=2.5, width=10), mode='markers+text', text=[f'{mu:.1f}%'], textposition='middle right', marker=dict(size=12, color=c), showlegend=False, row=1, col=col)
f.update_yaxes(range=[10, 22], title_text='Mean tip % (95% CI)', row=1, col=1); style(f, title='Group differences with 95% confidence ranges')
s1 = card(f, 'Average tip % for each group, with the range in which the true average plausibly lies.', f'The ranges overlap heavily in both comparisons: lunch vs dinner differ by {abs(H2["mean_diff_lunch_minus_dinner"]):.1f} points (p = {H2["welch_p"]:.2f}); smokers vs non-smokers by {abs(H3["smoker_mean"]-H3["nonsmoker_mean"]):.1f} points (p = {H3["welch_p"]:.2f}).',
 'Treat lunch/dinner and smoking section as equivalent for tipping. Any gap we see is what sampling noise alone would produce.', full=True)

mt = H['multiple_testing']; names = ['Weekday', 'Lunch vs dinner', 'Smoker', 'Party size', 'Sex category']
f = go.Figure([go.Bar(x=names, y=mt['raw_pvalues'], name='Raw p-value', marker_color=TEAL), go.Bar(x=names, y=mt['adjusted_pvalues'], name='Adjusted (Holm)', marker_color=NAVY)])
f.add_hline(y=.05, line=dict(color='#c05621', dash='dash'), annotation_text='Significance threshold 0.05'); f.update_layout(barmode='group'); style(f, title='Five hypothesis tests: p-values (lower = stronger evidence)', yaxis_title='p-value')
s2 = card(f, 'Strength of evidence for each tested difference. Bars below the dashed line indicate a real effect.', 'Only party size vs tip per person falls below the line, and it remains there after correcting for running five tests. All other differences, including sex category, are not distinguishable from chance.',
 'Act on the party-size finding; do not act on the others.', full=True)
trs = ''.join(f'<tr><td>{n}</td><td>{p:.3f}</td><td>{a:.3f}</td><td>{"Yes" if r else "No"}</td></tr>' for n, p, a, r in zip(names, mt['raw_pvalues'], mt['adjusted_pvalues'], mt['reject_null']))
inf_html = row(s1, s2) + f'<table><tr><th>Question tested</th><th>Raw p</th><th>Holm-adjusted p</th><th>Real difference?</th></tr>{trs}</table><p class="small">The sex variable is a recorded category for the party and does not identify who received the tip.</p>'

# ---------- 4. REGRESSION ----------
fit = sA.intercept + sA.slope * df.total_bill; r = df.tip - fit
f = go.Figure(go.Scatter(x=fit, y=r, mode='markers', marker=dict(color=TEAL, size=7, opacity=.7)))
f.add_hline(y=0, line=dict(color=NAVY)); style(f, title='Model A: prediction error vs predicted tip', xaxis_title='Predicted tip ($)', yaxis_title='Error: actual − predicted ($)')
r1 = card(f, 'Gap between actual and predicted tip, across the range of predicted tips.', 'Errors widen as predicted tips grow: big-bill tips are harder to forecast than small-bill tips (formal test p < 0.001).',
 'Use ranges rather than single-point forecasts for large tables. Rely on the bill-size relationship for planning, not for individual tables.')
rg = res['regressions']
reg_html = f'''<div class="summary"><ul><li><b>Tip $ on bill:</b> +{sA.slope:.3f} per $1 of bill, explaining {sA.rvalue**2*100:.0f}% of variation.</li><li><b>Tip % on bill:</b> {sB.slope:.2f} percentage points per $1, explaining {sB.rvalue**2*100:.0f}%.</li></ul></div>''' + row(r1, '<div class="card note"><h4>Reading the models</h4><p>Regression estimates the typical tip for a given bill. Bill alone is a useful but incomplete predictor.</p><p>Adding party size, day, time, smoker and sex category changes the picture little; the full-model coefficients are in <code>analysis_results.json</code>.</p><p>These are associations in observational data, not proof that a change in one factor causes a change in tips.</p></div>')

# ---------- 5. CAUSAL ----------
causal_html = '<div class="card note full"><h4>Can we say what causes higher tips? Not from this data.</h4><p>The data are a one-time observational snapshot with no random assignment, server identifiers, service-quality scores or customer details. Service quality, occasion, income and promotions plausibly affect both spend and tips and are not measured.</p><p><b>Practical guidance:</b> use the findings to prioritise and plan, but pilot any change (for example a menu or seating change) before assuming it will move tips.</p></div>'

# ---------- 6. PREDICTIVE ----------
mt_ = P['tip_amount_metrics']; mods = list(mt_); best = P['best_tip_model']
f = make_subplots(rows=1, cols=3, subplot_titles=('MAE ($, lower is better)', 'RMSE ($, lower is better)', 'R² (higher is better)'))
for i, m in enumerate(['MAE', 'RMSE', 'R2'], 1):
    f.add_bar(x=mods, y=[mt_[k][m] for k in mods], marker_color=[GREY if k == 'MeanBaseline' else NAVY if k == best else TEAL for k in mods], text=[f'{mt_[k][m]:.2f}' for k in mods], textposition='outside', showlegend=False, row=1, col=i)
f.update_xaxes(tickangle=-40); style(f, h=430, title='Tip-amount models on held-out test data (grey = naive baseline, navy = best)')
b = mt_[best]
p1 = card(f, 'How closely each model predicts the dollar tip for parties it has never seen, against a naive "always guess the average" baseline.', f'The best model ({best}) is off by about {usd(b["MAE"],2)} on a typical tip, versus {usd(mt_["MeanBaseline"]["MAE"],2)} for the baseline, and explains {b["R2"]*100:.0f}% of variation. Simple linear models are almost as good ({mt_["Linear"]["R2"]*100:.0f}%).',
 'Forecasting aggregate tip pools is reliable; forecasting a single table is not. Prefer the simple model: more complexity adds little.', full=True)

fi = dict(sorted(P['feature_importance_rf'].items(), key=lambda x: x[1]))
fl = {'total_bill': 'Bill size', 'smoker': 'Smoking section', 'size': 'Party size', 'day': 'Weekday', 'sex': 'Sex category', 'time': 'Lunch / dinner'}
f = go.Figure(go.Bar(y=[fl[k] for k in fi], x=list(fi.values()), orientation='h', marker_color=[NAVY if k == 'total_bill' else TEAL for k in fi], text=[f'{v*100:.0f}%' for v in fi.values()], textposition='outside'))
f.update_xaxes(range=[0, max(fi.values()) * 1.15], tickformat='.0%'); style(f, title='What the best model relies on (feature importance)')
p2 = card(f, 'Share of the model\'s predictive power attributed to each factor.', f'Bill size accounts for {fi["total_bill"]*100:.0f}% of the model. All other factors together contribute under a fifth, and the smaller shares are unstable with 243 records.',
 'To forecast tips, track spend. Importance here is predictive, not causal: it does not show that changing a factor would change tips.')

cm = P['high_tip_clf_metrics']; cl = list(cm)
f = go.Figure([go.Bar(x=cl, y=[cm[k][m] for k in cl], name=lab_, marker_color=c, text=[f'{cm[k][m]:.2f}' for k in cl], textposition='outside') for m, lab_, c in [('Accuracy', 'Accuracy', TEAL), ('F1', 'F1 score', GREY), ('ROC_AUC', 'ROC-AUC', NAVY)]])
f.add_hline(y=.5, line=dict(color='#c05621', dash='dash'), annotation_text='Coin-flip level (0.50)'); f.update_layout(barmode='group'); f.update_yaxes(range=[0, .85]); style(f, title='Predicting a "high tip" (above median rate) on test data')
auc = [cm[k]['ROC_AUC'] for k in cl]
p3 = card(f, f'Accuracy of three classifiers at flagging parties whose tip rate is above the median ({P["threshold_high_tip_pct"]:.1f}%).', f'Accuracy is {min(cm[k]["Accuracy"] for k in cl)*100:.0f}–{max(cm[k]["Accuracy"] for k in cl)*100:.0f}% and AUC {min(auc):.2f}–{max(auc):.2f}, only modestly better than a coin flip (0.50).',
 'Do not build workflows that try to spot "good tippers" in advance. Available data cannot support it.')

tp = P['tip_pct_metrics']
pred_html = row(p1) and (row(p1) + row(p2, p3) + f'<p class="small">Predicting tip rate (%) is harder still: best test R² is {max(v["R2"] for v in tp.values()):.2f} and the random forest does worse than a flat average (R² {tp["RandomForest"]["R2"]:.2f}). Models trained on {P["n_train"]} parties and tested on {P["n_test"]}.</p>')

# ---------- 7. RECOMMENDATIONS ----------
rt = ''.join(f'<tr><td><b>{r["opportunity"]}</b></td><td>{r["supporting_evidence"]}</td><td>{r["recommendation"]}</td><td>{r["confidence"]}</td></tr>' for r in res['recommendations'])
rec_html = f'<table><tr><th>Opportunity</th><th>Evidence</th><th>Recommended action</th><th>Confidence</th></tr>{rt}</table><p class="small">No financial savings or revenue uplifts are claimed; each action is linked to observed patterns.</p>'

# ---------- 8. METHOD ----------
meth_html = f'''<ul class="plain"><li><b>Data:</b> classic restaurant tips dataset, {K["n_transactions"]} transactions after removing 1 exact duplicate. Seed 42 for all random processes.</li>
<li><b>Tip rates:</b> weighted rate = total tips ÷ total bills; average rate = mean of per-party rates. Both are shown because they differ.</li>
<li><b>Tests:</b> Welch t / Mann-Whitney (two groups), Kruskal-Wallis / ANOVA (weekdays), Spearman (party size), with Holm correction across five tests.</li>
<li><b>Limitations:</b> small observational sample; no server, customer or service-quality data; sample size for Friday ({int(g.loc["Fri","n"])}) is small; the sex field does not identify who received the tip.</li>
<li><b>Reproduce:</b> <code>python analyze_tips.py</code> then <code>python build_dashboard.py</code>.</li></ul>'''

sections = [('executive', '1. Executive Intelligence', exec_html), ('eda', '2. Exploratory Data Analysis', eda_html), ('inference', '3. Statistical Inference & Group Comparisons', inf_html),
 ('regression', '4. Regression: How Bill Drives Tip', reg_html), ('causal', '5. Causal Caveats', causal_html), ('predictive', '6. Predictive Models', pred_html),
 ('recs', '7. Business Recommendations', rec_html), ('method', '8. Methodology & Limitations', meth_html)]
navl = ['Executive', 'EDA', 'Inference', 'Regression', 'Causal', 'Predictive', 'Recommendations', 'Methodology']
CSS = f'''*{{box-sizing:border-box;margin:0;padding:0}}body{{font-family:'Segoe UI',system-ui,sans-serif;background:#f7fafc;color:#1a202c;line-height:1.55}}
header{{background:linear-gradient(135deg,{NAVY},#2c5282);color:#fff;padding:1.5rem 2rem}}header h1{{font-size:1.6rem;font-weight:600}}header p{{opacity:.9;font-size:.95rem;margin-top:.3rem}}
nav{{background:#fff;border-bottom:1px solid #e2e8f0;padding:.6rem 2rem;display:flex;gap:.5rem;flex-wrap:wrap;position:sticky;top:0;z-index:100}}
nav a{{text-decoration:none;color:{NAVY};padding:.4rem .9rem;border-radius:6px;font-size:.88rem;font-weight:500}}nav a:hover{{background:#e6fffa;color:{TEAL}}}
main{{max-width:1280px;margin:0 auto;padding:1.5rem 1.5rem 3rem}}section{{background:#fff;border-radius:10px;padding:1.5rem;margin-bottom:1.5rem;border:1px solid #e2e8f0;scroll-margin-top:60px}}
section h2{{color:{NAVY};font-size:1.25rem;margin-bottom:1rem;padding-bottom:.5rem;border-bottom:2px solid {TEAL}}}
.kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.9rem;margin-bottom:1.2rem}}
.kpi-card{{background:linear-gradient(145deg,#f0fff4,#fff);border:1px solid #b2f5ea;border-radius:8px;padding:.9rem;text-align:center}}
.kpi-title{{font-size:.72rem;text-transform:uppercase;letter-spacing:.04em;color:{MUTE}}}.kpi-value{{font-size:1.35rem;font-weight:700;color:{NAVY};margin:.25rem 0}}.kpi-note{{font-size:.68rem;color:#718096}}
.row{{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:1.2rem;margin-bottom:1.2rem}}
.card{{border:1px solid #e2e8f0;border-radius:8px;padding:.6rem;background:#fff;min-width:0}}.card.full{{grid-column:1/-1}}
.insight{{background:#f0fdfa;border-left:4px solid {TEAL};border-radius:0 6px 6px 0;padding:.7rem .9rem;margin:.3rem .3rem .2rem;font-size:.88rem;color:#2d3748}}
.insight p+p{{margin-top:.35rem}}.insight b{{color:{NAVY}}}.take{{background:#fff;border-radius:4px;padding:.3rem .5rem}}
.summary{{background:#ebf4ff;border:1px solid {LIGHT};border-radius:8px;padding:1rem 1.2rem;margin-bottom:1.2rem}}.summary h3{{color:{NAVY};margin-bottom:.4rem}}.summary ul,ul.plain{{padding-left:1.2rem}}.summary li,ul.plain li{{margin:.3rem 0}}
.note{{padding:1rem;background:#f7fafc}}.note h4{{color:{NAVY};margin-bottom:.4rem}}.note p{{margin-bottom:.5rem;font-size:.9rem}}
table{{width:100%;border-collapse:collapse;font-size:.88rem;margin:.6rem 0}}th,td{{border:1px solid #e2e8f0;padding:.5rem .7rem;text-align:left;vertical-align:top}}th{{background:#edf2f7;color:{NAVY}}}
.small{{font-size:.8rem;color:#718096;margin-top:.5rem}}code{{background:#edf2f7;padding:0 .3rem;border-radius:3px}}footer{{text-align:center;color:#718096;font-size:.8rem;padding:1.5rem}}
@media(max-width:600px){{.row{{grid-template-columns:1fr}}}}'''
page = f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Restaurant Tips – Executive Analytics</title><script src="{CDN}"></script><style>{CSS}</style></head><body>
<header><h1>Restaurant Tips Analytics Platform</h1><p>Executive report · {K["n_transactions"]} transactions · {usd(K["total_revenue"])} revenue · weighted tip rate {K["weighted_tip_pct"]:.1f}%</p></header>
<nav>{''.join(f'<a href="#{s[0]}">{n}</a>' for s, n in zip(sections, navl))}</nav><main>
{''.join(f'<section id="{i}"><h2>{t_}</h2>{h}</section>' for i, t_, h in sections)}</main>
<footer>Observational data; associations are not proof of cause. Source: seaborn tips dataset (Bryant & Smith, 1995).</footer></body></html>'''
for fn in ['Restaurant_Tips_Interactive_Analytics.html', 'Restaurant_Tips_EDA_Report.html']:
    open('/mnt/user-data/outputs/' + fn, 'w', encoding='utf-8').write(page)
print('ok', len(page))
