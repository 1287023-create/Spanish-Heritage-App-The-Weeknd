import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats
from scipy.optimize import minimize_scalar
import requests
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configure page
st.set_page_config(
    page_title="✨ Pretty Pink Data Analysis ✨",
    page_icon="💖",
    layout="wide"
)

# World Bank API endpoints for historical data
WORLD_BANK_BASE = "https://api.worldbank.org/v2/country"

# Country codes for the 3 wealthiest Latin American countries
COUNTRIES = {
    'Brazil': 'BR',
    'Mexico': 'MX', 
    'Argentina': 'AR'
}

# Data categories with World Bank indicators
DATA_CATEGORIES = {
    'Population': 'SP.POP.TOTL',
    'Unemployment rate': 'SL.UEM.TOTL.ZS',
    'Education levels (0-25)': 'SE.SEC.ENRR',  # Secondary school enrollment as proxy
    'Life expectancy': 'SP.DYN.LE00.IN',
    'GDP per capita (Wealth)': 'NY.GDP.PCAP.CD',
    'GNI per capita (Income)': 'NY.GNP.PCAP.CD',
    'Birth rate': 'SP.DYN.CBRT.IN',
    'Net migration': 'SM.POP.NETM',
    'Homicide rate': 'VC.IHR.PSRC.P5'
}

US_LATIN_GROUPS = {
    'Mexican Americans': {'population': 38200000, 'growth_rate': 2.1},
    'Puerto Ricans': {'population': 5800000, 'growth_rate': 1.3},
    'Cuban Americans': {'population': 2400000, 'growth_rate': 0.8},
    'Dominican Americans': {'population': 2100000, 'growth_rate': 3.2},
    'Salvadoran Americans': {'population': 1400000, 'growth_rate': 2.8}
}

@st.cache_data
def fetch_world_bank_data(indicator, country_code, start_year=1950, end_year=2023):
    """Fetch data from World Bank API"""
    try:
        url = f"{WORLD_BANK_BASE}/{country_code}/indicator/{indicator}?date={start_year}:{end_year}&format=json&per_page=100"
        response = requests.get(url)
        
        if response.status_code == 200:
            data = response.json()
            if len(data) > 1 and data[1]:
                df_data = []
                for item in data[1]:
                    if item['value'] is not None:
                        df_data.append({
                            'year': int(item['date']),
                            'value': float(item['value'])
                        })
                return pd.DataFrame(df_data).sort_values('year')
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error fetching data: {str(e)}")
        return pd.DataFrame()

@st.cache_data 
def get_historical_data(category, countries, time_increment=1):
    """Get historical data for selected category and countries"""
    if category not in DATA_CATEGORIES:
        return {}
    
    indicator = DATA_CATEGORIES[category]
    data = {}
    
    for country in countries:
        if country in COUNTRIES:
            df = fetch_world_bank_data(indicator, COUNTRIES[country])
            if not df.empty:
                # Filter by time increment
                if time_increment > 1:
                    df = df[df['year'] % time_increment == 0]
                data[country] = df
    
    return data

def perform_polynomial_regression(x, y, degree=3):
    """Perform polynomial regression and return coefficients and fitted values"""
    if len(x) < degree + 1:
        degree = max(1, len(x) - 1)
    
    coefficients = np.polyfit(x, y, degree)
    poly_func = np.poly1d(coefficients)
    
    # Generate fitted values
    x_smooth = np.linspace(min(x), max(x), 100)
    y_fitted = poly_func(x_smooth)
    
    return coefficients, poly_func, x_smooth, y_fitted

def analyze_function(coefficients, x_range, category, country):
    """Perform comprehensive function analysis"""
    poly_func = np.poly1d(coefficients)
    derivative = np.polyder(poly_func)
    second_derivative = np.polyder(derivative)
    
    analysis = {}
    
    # Find critical points (local max/min)
    critical_points = np.roots(derivative)
    real_critical_points = [cp.real for cp in critical_points if abs(cp.imag) < 1e-10 and min(x_range) <= cp.real <= max(x_range)]
    
    analysis['critical_points'] = []
    for cp in real_critical_points:
        year = int(cp)
        value = poly_func(cp)
        second_deriv_val = second_derivative(cp)
        
        if second_deriv_val < 0:
            point_type = "local maximum"
        elif second_deriv_val > 0:
            point_type = "local minimum"
        else:
            point_type = "inflection point"
        
        analysis['critical_points'].append({
            'year': year,
            'value': value,
            'type': point_type
        })
    
    # Find where function is increasing/decreasing
    test_points = np.linspace(min(x_range), max(x_range), 50)
    derivative_values = derivative(test_points)
    
    increasing_intervals = []
    decreasing_intervals = []
    
    for i in range(len(test_points)-1):
        if derivative_values[i] > 0:
            increasing_intervals.append((test_points[i], test_points[i+1]))
        elif derivative_values[i] < 0:
            decreasing_intervals.append((test_points[i], test_points[i+1]))
    
    analysis['increasing_intervals'] = increasing_intervals
    analysis['decreasing_intervals'] = decreasing_intervals
    
    # Find fastest growth/decline
    max_derivative_idx = np.argmax(np.abs(derivative_values))
    fastest_change_year = int(test_points[max_derivative_idx])
    fastest_change_rate = derivative_values[max_derivative_idx]
    
    analysis['fastest_change'] = {
        'year': fastest_change_year,
        'rate': fastest_change_rate,
        'type': 'increasing' if fastest_change_rate > 0 else 'decreasing'
    }
    
    # Domain and range
    analysis['domain'] = (min(x_range), max(x_range))
    y_values = poly_func(test_points)
    analysis['range'] = (min(y_values), max(y_values))
    
    return analysis

def generate_interpretation(analysis, category, country):
    """Generate real-world interpretation of the analysis"""
    interpretations = []
    
    # Critical points interpretation
    for cp in analysis['critical_points']:
        if cp['type'] == 'local maximum':
            interpretations.append(f"The {category.lower()} of {country} reached a local maximum in {cp['year']}.")
        elif cp['type'] == 'local minimum':
            interpretations.append(f"The {category.lower()} of {country} reached a local minimum in {cp['year']}.")
    
    # Fastest change interpretation
    if analysis['fastest_change']['type'] == 'increasing':
        interpretations.append(f"The {category.lower()} of {country} was growing at its fastest rate around {analysis['fastest_change']['year']}.")
    else:
        interpretations.append(f"The {category.lower()} of {country} was declining at its fastest rate around {analysis['fastest_change']['year']}.")
    
    # Historical context conjectures
    historical_context = get_historical_context(category, country, analysis)
    interpretations.extend(historical_context)
    
    return interpretations

def get_historical_context(category, country, analysis):
    """Provide historical context for significant changes"""
    context = []
    
    # Major historical events that could affect data
    historical_events = {
        'Brazil': {
            1964: 'Military coup and dictatorship began',
            1985: 'Return to democracy',
            1994: 'Real Plan economic stabilization',
            2008: 'Global financial crisis impact',
            2014: 'Economic recession began'
        },
        'Mexico': {
            1982: 'Debt crisis and peso devaluation',
            1994: 'NAFTA implementation and peso crisis',
            2000: 'End of PRI 71-year rule',
            2008: 'Global financial crisis impact',
            2020: 'COVID-19 pandemic impact'
        },
        'Argentina': {
            1976: 'Military junta period began',
            1983: 'Return to democracy',
            1991: 'Convertibility plan (peso-dollar peg)',
            2001: 'Economic crisis and debt default',
            2015: 'Change in economic policies'
        }
    }
    
    if country in historical_events:
        for cp in analysis['critical_points']:
            year = cp['year']
            # Find closest historical event
            closest_event_year = min(historical_events[country].keys(), 
                                   key=lambda x: abs(x - year))
            if abs(closest_event_year - year) <= 5:  # Within 5 years
                event = historical_events[country][closest_event_year]
                context.append(f"The {cp['type']} around {year} may be related to {event} ({closest_event_year}).")
    
    return context

def extrapolate_data(coefficients, current_max_year, years_ahead):
    """Extrapolate the polynomial model into the future"""
    poly_func = np.poly1d(coefficients)
    future_years = np.arange(current_max_year + 1, current_max_year + years_ahead + 1)
    future_values = poly_func(future_years)
    return future_years, future_values

def calculate_rate_of_change(coefficients, year1, year2):
    """Calculate average rate of change between two years"""
    poly_func = np.poly1d(coefficients)
    value1 = poly_func(year1)
    value2 = poly_func(year2)
    rate = (value2 - value1) / (year2 - year1)
    return rate, value1, value2

# Pink Color Palette
PINK_COLORS = [
    '#FF69B4',  # Hot Pink
    '#FFB6C1',  # Light Pink
    '#FF1493',  # Deep Pink
    '#DA70D6',  # Orchid
    '#F08080',  # Light Coral
    '#FF91A4',  # Pink
    '#FFC0CB',  # Pink
    '#FFCCCB'   # Light Pink
]

# Streamlit App
def main():
    # Custom CSS for pink and girly theme
    st.markdown("""
    <style>
    .main .block-container {
        background: linear-gradient(135deg, #FFE4E1 0%, #FFF0F5 100%);
        padding-top: 2rem;
    }
    
    .stSelectbox > div > div {
        background-color: #FFE4E1;
        border: 2px solid #FF69B4;
        border-radius: 15px;
    }
    
    .stMultiSelect > div > div {
        background-color: #FFE4E1;
        border: 2px solid #FF69B4;
        border-radius: 15px;
    }
    
    .stSlider > div > div > div {
        background-color: #FF69B4;
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #FFE4E1 0%, #FFF0F5 100%);
        border-right: 3px solid #FF69B4;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #FFE4E1;
        border-radius: 20px 20px 0 0;
        border: 2px solid #FF69B4;
        color: #C71585;
        font-weight: bold;
    }
    
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        background-color: #FF69B4;
        color: white;
    }
    
    h1 {
        color: #C71585;
        text-align: center;
        font-family: 'Comic Sans MS', cursive;
        text-shadow: 2px 2px 4px #FFB6C1;
    }
    
    h2, h3 {
        color: #C71585;
        font-family: 'Comic Sans MS', cursive;
    }
    
    .stButton > button {
        background: linear-gradient(45deg, #FF69B4, #FF1493);
        color: white;
        border-radius: 25px;
        border: none;
        font-weight: bold;
        box-shadow: 0 4px 8px rgba(255, 105, 180, 0.3);
    }
    
    .stDataFrame {
        border: 2px solid #FF69B4;
        border-radius: 15px;
        background-color: #FFF0F5;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("💖✨ Pretty Pink Latin America Data Analysis ✨💖")
    st.markdown("**💅 Fabulous Polynomial Regression Analysis of Historical Data from Brazil, Mexico, and Argentina 💅**")
    
    # Add The Weeknd image at the top
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image("attached_assets/stock_images/the_weeknd_abel_tesf_f5e54c1d.jpg", 
                 caption="🎵 The Weeknd 🎵", 
                 width=300)
    
    st.markdown("---")  # Add a separator line
    
    # Sidebar controls with girly styling
    st.sidebar.header("💫 Sparkly Analysis Configuration 💫")
    
    # Category selection
    category = st.sidebar.selectbox(
        "Select Data Category:",
        list(DATA_CATEGORIES.keys())
    )
    
    # Country selection
    selected_countries = st.sidebar.multiselect(
        "Select Countries:",
        list(COUNTRIES.keys()),
        default=list(COUNTRIES.keys())
    )
    
    # Time increment
    time_increment = st.sidebar.slider(
        "Time Increment (years):",
        min_value=1,
        max_value=10,
        value=1
    )
    
    # Polynomial degree
    poly_degree = st.sidebar.slider(
        "Polynomial Degree:",
        min_value=3,
        max_value=8,
        value=3
    )
    
    if not selected_countries:
        st.warning("Please select at least one country.")
        return
    
    # Fetch and display data
    with st.spinner("Fetching historical data..."):
        data = get_historical_data(category, selected_countries, time_increment)
    
    if not data:
        st.error("No data available for the selected criteria.")
        return
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["💖 Analysis", "📊 Data Table", "🔮 Predictions", "💎 Comparison", "🖨️ Print View"])
    
    with tab1:
        st.header(f"Polynomial Regression Analysis: {category}")
        
        # Main regression plot
        fig = go.Figure()
        
        regression_models = {}
        
        for i, country in enumerate(selected_countries):
            if country in data and not data[country].empty:
                df = data[country]
                x = df['year'].values
                y = df['value'].values
                
                # Get pink color for this country
                color_idx = i % len(PINK_COLORS)
                country_color = PINK_COLORS[color_idx]
                
                # Perform regression
                coefficients, poly_func, x_smooth, y_fitted = perform_polynomial_regression(x, y, poly_degree)
                regression_models[country] = {
                    'coefficients': coefficients,
                    'poly_func': poly_func,
                    'data': df
                }
                
                # Add scatter plot
                fig.add_trace(go.Scatter(
                    x=x,
                    y=y,
                    mode='markers',
                    name=f'💖 {country} (Data)',
                    marker=dict(size=10, color=country_color, line=dict(width=2, color='white'))
                ))
                
                # Add regression line
                fig.add_trace(go.Scatter(
                    x=x_smooth,
                    y=y_fitted,
                    mode='lines',
                    name=f'✨ {country} (Regression)',
                    line=dict(width=4, color=country_color)
                ))
        
        fig.update_layout(
            title=f'💕 {category} Analysis 💕',
            xaxis_title='Year',
            yaxis_title=category,
            height=600,
            plot_bgcolor='rgba(255, 240, 245, 0.8)',
            paper_bgcolor='rgba(255, 228, 225, 0.9)',
            font=dict(color='#C71585', family="Comic Sans MS"),
            title_font=dict(size=20, color='#C71585')
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display regression equations
        st.subheader("✨ Sparkly Regression Model Equations ✨")
        for country in selected_countries:
            if country in regression_models:
                coeffs = regression_models[country]['coefficients']
                equation = f"y = "
                for i, coeff in enumerate(coeffs):
                    power = len(coeffs) - 1 - i
                    if i > 0:
                        equation += " + " if coeff >= 0 else " - "
                        coeff = abs(coeff)
                    
                    if power == 0:
                        equation += f"{coeff:.4f}"
                    elif power == 1:
                        equation += f"{coeff:.4f}x"
                    else:
                        equation += f"{coeff:.4f}x^{power}"
                
                st.write(f"**💖 {country}:** {equation}")
        
        # Function Analysis
        st.subheader("💅 Fabulous Function Analysis 💅")
        
        for country in selected_countries:
            if country in regression_models:
                st.write(f"### {country}")
                
                df = regression_models[country]['data']
                coefficients = regression_models[country]['coefficients']
                
                # Perform analysis
                analysis = analyze_function(coefficients, df['year'].values, category, country)
                
                # Generate interpretations
                interpretations = generate_interpretation(analysis, category, country)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Critical Points:**")
                    for cp in analysis['critical_points']:
                        st.write(f"- {cp['type'].title()} in {cp['year']}: {cp['value']:.2f}")
                    
                    st.write(f"**Domain:** {analysis['domain'][0]:.0f} - {analysis['domain'][1]:.0f}")
                    st.write(f"**Range:** {analysis['range'][0]:.2f} - {analysis['range'][1]:.2f}")
                
                with col2:
                    st.write("**Fastest Change:**")
                    fc = analysis['fastest_change']
                    st.write(f"- Year {fc['year']}: {fc['type']} at rate {fc['rate']:.2f}")
                
                st.write("**Real-World Interpretation:**")
                for interp in interpretations:
                    st.write(f"- {interp}")
    
    with tab2:
        st.header("📊 Historical Data Table")
        
        for country in selected_countries:
            if country in data and not data[country].empty:
                st.subheader(f"{country} - {category}")
                
                # Make data editable
                df_editable = data[country].copy()
                df_editable.columns = ['Year', category]
                
                edited_df = st.data_editor(
                    df_editable,
                    use_container_width=True,
                    num_rows="dynamic"
                )
                
                # Update data if edited
                if not edited_df.equals(df_editable):
                    data[country] = edited_df.rename(columns={category: 'value'})
    
    with tab3:
        st.header("🔮 Predictions & Extrapolation")
        
        # Extrapolation controls
        col1, col2 = st.columns(2)
        
        with col1:
            years_ahead = st.slider("Years to extrapolate:", 1, 50, 10)
            
        with col2:
            prediction_year = st.number_input(
                "Predict value for year:", 
                min_value=1950, 
                max_value=2100, 
                value=2030
            )
        
        # Show extrapolation
        if regression_models:
            fig_extrap = go.Figure()
            
            for i, country in enumerate(selected_countries):
                if country in regression_models:
                    df = regression_models[country]['data']
                    coefficients = regression_models[country]['coefficients']
                    poly_func = regression_models[country]['poly_func']
                    
                    # Get pink color for this country
                    color_idx = i % len(PINK_COLORS)
                    country_color = PINK_COLORS[color_idx]
                    
                    # Historical data
                    x = df['year'].values
                    y = df['value'].values
                    
                    # Historical regression
                    x_hist = np.linspace(min(x), max(x), 100)
                    y_hist = poly_func(x_hist)
                    
                    # Future extrapolation
                    future_years, future_values = extrapolate_data(coefficients, max(x), years_ahead)
                    
                    # Add historical data
                    fig_extrap.add_trace(go.Scatter(
                        x=x, y=y, mode='markers', name=f'💖 {country} (Data)',
                        marker=dict(size=10, color=country_color, line=dict(width=2, color='white'))
                    ))
                    
                    # Add historical regression
                    fig_extrap.add_trace(go.Scatter(
                        x=x_hist, y=y_hist, mode='lines', name=f'✨ {country} (Historical)',
                        line=dict(width=4, color=country_color)
                    ))
                    
                    # Add extrapolation
                    fig_extrap.add_trace(go.Scatter(
                        x=future_years, y=future_values, mode='lines', 
                        name=f'🔮 {country} (Projection)',
                        line=dict(width=4, dash='dash', color=country_color)
                    ))
                    
                    # Prediction for specific year
                    pred_value = poly_func(prediction_year)
                    st.write(f"**💖 {country}** - Predicted {category} in {prediction_year}: {pred_value:.2f}")
            
            fig_extrap.update_layout(
                title=f'🔮 {category} with {years_ahead}-Year Cute Extrapolation 🔮',
                xaxis_title='Year',
                yaxis_title=category,
                height=600,
                plot_bgcolor='rgba(255, 240, 245, 0.8)',
                paper_bgcolor='rgba(255, 228, 225, 0.9)',
                font=dict(color='#C71585', family="Comic Sans MS"),
                title_font=dict(size=20, color='#C71585')
            )
            
            st.plotly_chart(fig_extrap, use_container_width=True)
        
        # Rate of change calculator
        st.subheader("📈 Average Rate of Change Calculator")
        
        col1, col2 = st.columns(2)
        with col1:
            year1 = st.number_input("From Year:", min_value=1950, max_value=2100, value=2000)
        with col2:
            year2 = st.number_input("To Year:", min_value=1950, max_value=2100, value=2020)
        
        if year1 != year2 and regression_models:
            st.write("**Rate of Change Analysis:**")
            for country in selected_countries:
                if country in regression_models:
                    coefficients = regression_models[country]['coefficients']
                    rate, val1, val2 = calculate_rate_of_change(coefficients, year1, year2)
                    st.write(f"**{country}:** {rate:.4f} units per year ({val1:.2f} to {val2:.2f})")
    
    with tab4:
        st.header("📋 Comparison Analysis")
        
        # Multi-country comparison option
        if st.checkbox("Show US Latin Groups Comparison"):
            st.subheader("US Latin American Groups Population Trends")
            
            # Generate synthetic trend data for US groups
            years = np.arange(1980, 2024)
            fig_us = go.Figure()
            
            for group, stats in US_LATIN_GROUPS.items():
                # Generate trend based on growth rate
                base_pop = stats['population'] / (1 + stats['growth_rate']/100) ** (2023 - 1980)
                populations = [base_pop * (1 + stats['growth_rate']/100) ** (year - 1980) for year in years]
                
                fig_us.add_trace(go.Scatter(
                    x=years,
                    y=populations,
                    mode='lines+markers',
                    name=group
                ))
            
            fig_us.update_layout(
                title='US Latin American Groups Population Growth',
                xaxis_title='Year',
                yaxis_title='Population',
                height=500
            )
            
            st.plotly_chart(fig_us, use_container_width=True)
        
        # Statistical summary
        if regression_models:
            st.subheader("Statistical Summary")
            
            summary_data = []
            for country in selected_countries:
                if country in regression_models:
                    df = regression_models[country]['data']
                    summary_data.append({
                        'Country': country,
                        'Data Points': len(df),
                        'Year Range': f"{df['year'].min()} - {df['year'].max()}",
                        'Min Value': df['value'].min(),
                        'Max Value': df['value'].max(),
                        'Mean Value': df['value'].mean(),
                        'Std Deviation': df['value'].std()
                    })
            
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True)
    
    with tab5:
        st.header("🖨️ Printer-Friendly Report")
        
        # Generate comprehensive report
        report = f"""
        # Latin America Historical Data Analysis Report
        
        **Analysis Date:** {datetime.now().strftime('%Y-%m-%d')}
        **Category:** {category}
        **Countries:** {', '.join(selected_countries)}
        **Time Increment:** {time_increment} year(s)
        **Polynomial Degree:** {poly_degree}
        
        ## Regression Model Equations
        """
        
        for country in selected_countries:
            if country in regression_models:
                coeffs = regression_models[country]['coefficients']
                equation = f"y = "
                for i, coeff in enumerate(coeffs):
                    power = len(coeffs) - 1 - i
                    if i > 0:
                        equation += " + " if coeff >= 0 else " - "
                        coeff = abs(coeff)
                    
                    if power == 0:
                        equation += f"{coeff:.4f}"
                    elif power == 1:
                        equation += f"{coeff:.4f}x"
                    else:
                        equation += f"{coeff:.4f}x^{power}"
                
                report += f"\n**{country}:** {equation}"
        
        report += "\n\n## Function Analysis\n"
        
        for country in selected_countries:
            if country in regression_models:
                df = regression_models[country]['data']
                coefficients = regression_models[country]['coefficients']
                analysis = analyze_function(coefficients, df['year'].values, category, country)
                interpretations = generate_interpretation(analysis, category, country)
                
                report += f"\n### {country}\n"
                for interp in interpretations:
                    report += f"- {interp}\n"
        
        st.markdown(report)
        
        # Download button for report
        st.download_button(
            label="Download Report as Text",
            data=report,
            file_name=f"latin_america_analysis_{category.lower().replace(' ', '_')}.txt",
            mime="text/plain"
        )

if __name__ == "__main__":
    main()
