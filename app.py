import streamlit as st
import numpy as np
import plotly.graph_objects as go

# ── Model constants ────────────────────────────────────────────────────────────
M_NORM = 0.005394   # slope:  k·V = M_NORM·T + C_NORM
C_NORM = -0.3187    # intercept
A_FIT  = 1.436997   # fitted initial benzene concentration (mg/L)
COLOR  = '#1f77b4'  # Combined Trend Line colour

N_PTS  = 400        # points on trend line


def k_norm(T):
    """Volume-normalised decay rate: k·V = M_NORM·T + C_NORM"""
    return M_NORM * T + C_NORM


def x_on_curve(y, a, T, V):
    """SCF where the curve equals y (may be negative = extrapolated)."""
    kn = k_norm(T)
    if kn <= 0 or y <= 0:
        return None
    return V * np.log(a / y) / kn


def delta_scf(Y0, Y, T, V):
    """Incremental SCF to strip from Y0 down to Y (independent of a)."""
    kn = k_norm(T)
    if kn <= 0 or Y0 <= 0 or Y <= 0 or Y >= Y0:
        return None
    return V * np.log(Y0 / Y) / kn


def make_trend_line(a, T, V, Y0, x_max):
    """Return (x_arr, y_arr) for the trend curve starting at Y0."""
    kn = k_norm(T)
    if kn <= 0:
        return np.array([]), np.array([])
    x0 = x_on_curve(Y0, a, T, V)
    if x0 is None:
        return np.array([]), np.array([])
    k  = kn / V
    xs = np.linspace(x0, x_max, N_PTS)
    ys = a * np.exp(-k * xs)
    return xs, ys


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='LA Sparging — Benzene Stripping Model',
    page_icon='💧',
    layout='centered',
)

st.title('💧 LA Sparging — Benzene Stripping Model')
st.caption(
    'Volume-normalised model · '
    'k(T,V) = (5.394×10⁻³ · T − 0.3187) / V · adj-R² = 0.871'
)
st.divider()

# ── Controls ───────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    Y0 = st.slider('Starting Benzene Y₀ (mg/L)', 0.02, 5.0, 1.50, 0.01,
                   format='%.2f mg/L')
    T  = st.slider('Temperature (°F)', 60.0, 130.0, 95.0, 0.5,
                   format='%.1f °F')

with col2:
    Y_max = round(Y0 - 0.01, 2)
    Y  = st.slider('Target Benzene Y (mg/L)', 0.01, Y_max,
                   min(0.50, Y_max), 0.01, format='%.2f mg/L')
    V  = st.slider('Batch Size V (gal)', 500, 20_000, 5_171, 50,
                   format='%d gal')

st.divider()

# ── Derived values ─────────────────────────────────────────────────────────────
kn   = k_norm(T)
kv   = kn / V if kn > 0 else None
dscf = delta_scf(Y0, Y, T, V)
x0v  = x_on_curve(Y0, A_FIT, T, V)
xtv  = x_on_curve(Y,  A_FIT, T, V)

# ── Formula / result bar ───────────────────────────────────────────────────────
if kn <= 0:
    st.error('k-norm ≤ 0 — temperature too low. Model valid above ~59 °F.')
else:
    formula = (
        f'Δ SCF = {V:,} × ln({Y0:.2f} / {Y:.2f}) / '
        f'(0.005394 × {T:.1f} − 0.3187)'
    )
    result  = f' = **{dscf:,.0f} SCF**' if dscf is not None else ''
    st.success(f'{formula}{result}')

# ── Chart ──────────────────────────────────────────────────────────────────────
# Dynamic x-axis bounds
if kn > 0:
    x_end  = x_on_curve(0.05, A_FIT, T, V)
    x_max  = max(150_000, x_end * 1.1 if x_end else 150_000)
    x_left = min(0.0, (x0v or 0) - abs(x0v or 0) * 0.07 - 1500)
else:
    x_max, x_left = 150_000, 0.0

fig = go.Figure()

# Y₀ reference line (grey dashed)
fig.add_hline(y=Y0, line_dash='dot', line_color='rgba(120,120,120,0.4)',
              line_width=1.5)

# Y target reference line (black dashed)
fig.add_trace(go.Scatter(
    x=[x_left, x_max], y=[Y, Y],
    mode='lines', name=f'Y target = {Y:.2f} mg/L',
    line=dict(color='#111', width=1.5, dash='dash'),
    hoverinfo='skip',
))

# Trend line
if kn > 0:
    xs, ys = make_trend_line(A_FIT, T, V, Y0, x_max)
    if len(xs):
        fig.add_trace(go.Scatter(
            x=xs, y=ys,
            mode='lines', name='Combined Trend Line',
            line=dict(color=COLOR, width=2.5),
            hovertemplate='%{x:,.0f} SCF → %{y:.3f} mg/L<extra></extra>',
        ))

    # Start marker (hollow)
    if x0v is not None:
        fig.add_trace(go.Scatter(
            x=[x0v], y=[Y0], mode='markers',
            name='_start', showlegend=False,
            marker=dict(color='white', size=10, line=dict(color=COLOR, width=2.5)),
            hovertemplate=f'Start: {x0v:,.0f} SCF @ {Y0:.2f} mg/L<extra></extra>',
        ))
        fig.add_shape(type='line', x0=x0v, x1=x0v, y0=0, y1=Y0,
                      line=dict(color=COLOR, width=1, dash='dot'))

    # Target marker (filled)
    if xtv is not None:
        fig.add_trace(go.Scatter(
            x=[xtv], y=[Y], mode='markers',
            name='_target', showlegend=False,
            marker=dict(color=COLOR, size=11, line=dict(color='white', width=2)),
            hovertemplate=f'Target: {xtv:,.0f} SCF @ {Y:.2f} mg/L<extra></extra>',
        ))
        fig.add_shape(type='line', x0=xtv, x1=xtv, y0=0, y1=Y,
                      line=dict(color=COLOR, width=1, dash='dot'))

    # Midpoint bracket
    if x0v is not None and xtv is not None:
        y_br = Y + (Y0 - Y) * 0.5
        fig.add_shape(type='line',
                      x0=min(x0v, xtv), x1=max(x0v, xtv), y0=y_br, y1=y_br,
                      line=dict(color=COLOR, width=1.5, dash='dash'))

fig.update_layout(
    xaxis_title='Cumulative Air Volume (SCF)   ←  extrapolated  |  measured  →',
    yaxis_title='Benzene (mg/L)',
    xaxis=dict(range=[x_left, x_max],
               tickformat=',.0f',
               gridcolor='#e5e7eb'),
    yaxis=dict(range=[0, max(Y0, 1.5) * 1.1],
               gridcolor='#e5e7eb'),
    plot_bgcolor='#ffffff',
    paper_bgcolor='#ffffff',
    font=dict(color='#1a1a2e', size=12),
    legend=dict(orientation='v', x=1.01, y=1, font=dict(size=11)),
    height=440,
    margin=dict(t=30, b=60, l=70, r=20),
    hovermode='closest',
)

st.plotly_chart(fig, use_container_width=True)

# ── Results table ──────────────────────────────────────────────────────────────
st.divider()
st.subheader('Results')

def fmt_scf(val):
    if val is None:
        return '—'
    neg = val < 0
    s   = f'{abs(val):,.0f} SCF'
    return ('−' + s + ' *(extrap)*') if neg else s

col_a, col_b, col_c, col_d, col_e = st.columns([2, 1.4, 1.4, 1.8, 1.8])
col_a.markdown('**Series**')
col_b.markdown('**a (fitted C₀)**')
col_c.markdown('**k(T,V)**')
col_d.markdown('**SCF at Y₀ (start)**')
col_e.markdown('**SCF at Y (target)**')

col_a.markdown(f'🔵 Combined Trend Line')
col_b.markdown(f'`{A_FIT:.4f}`')
col_c.markdown(f'`{kv:.8f}`' if kv else '—')
col_d.markdown(fmt_scf(x0v))
col_e.markdown(fmt_scf(xtv))

st.divider()
if dscf is not None:
    st.metric(
        label='Δ SCF  (start → target)',
        value=f'{dscf:,.0f} SCF',
        help='V × ln(Y₀/Y) / k_norm(T)  —  independent of fitted a',
    )
elif kn <= 0:
    st.warning('Temperature too low — raise T above ~59 °F.')
else:
    st.warning('Target ≥ Starting concentration — adjust sliders.')

st.caption(
    'Model: k(T,V) = (0.005394·T − 0.3187) / V, '
    'fitted from k·V vs T regression (adj-R²=0.871, n=5). '
    'Negative SCF = extrapolated left of measured data.'
)
