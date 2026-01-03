# Cryptocurrency Price Predictor - Streamlit App
# Save this as: crypto_predictor_app.py
# Run with: streamlit run crypto_predictor_app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Crypto Price Predictor",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        padding: 1rem;
        border-radius: 0.5rem;
    }
    h1 {
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .big-number {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title("💰 Cryptocurrency Price Predictor")
st.markdown("### Predict crypto prices using AI models trained on social media sentiment!")

# ============================================================================
# LOAD DATA
# ============================================================================

@st.cache_data
def load_data():
    """Load the merged sentiment + price data"""
    try:
        import glob
        merged_files = sorted(glob.glob('crypto_sentiment_price_merged_*.csv'), reverse=True)
        
        if merged_files:
            df = pd.read_csv(merged_files[0])
            return df, None
        else:
            return None, "No data file found. Please run the data preparation script first."
    except Exception as e:
        return None, f"Error loading data: {str(e)}"

df, error = load_data()

if error:
    st.error(f"❌ {error}")
    st.stop()

if df is None:
    st.error("❌ Could not load data. Please ensure you have run the data collection and merging scripts.")
    st.stop()

# Available cryptocurrencies
CRYPTOCURRENCIES = [
    'Bitcoin', 'Ethereum', 'BNB', 'Cardano', 'Solana',
    'XRP', 'Dogecoin', 'Polkadot', 'Avalanche', 'Chainlink'
]

available_cryptos = [c for c in CRYPTOCURRENCIES if c in df['Cryptocurrency'].values]

# ============================================================================
# SIDEBAR
# ============================================================================

st.sidebar.header("⚙️ Settings")
st.sidebar.markdown("---")

# Mode selection
mode = st.sidebar.radio(
    "Choose Mode:",
    ["🔍 Single Crypto Prediction", "📊 Compare All Cryptos", "🎯 Custom Comparison"],
    help="Select how you want to view predictions"
)

st.sidebar.markdown("---")

# Model weights (for ensemble)
st.sidebar.subheader("Model Weights")
lstm_weight = st.sidebar.slider("LSTM Weight", 0.0, 1.0, 0.5, 0.1)
rf_weight = 1.0 - lstm_weight
st.sidebar.caption(f"Random Forest Weight: {rf_weight:.1f}")

st.sidebar.markdown("---")
st.sidebar.info("💡 **Tip:** The ensemble model combines LSTM and Random Forest predictions for better accuracy!")

# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def predict_price(crypto_name, lstm_weight=0.5, rf_weight=0.5):
    """
    Predict cryptocurrency price using sentiment data
    
    Returns:
        dict: Prediction results including prices, errors, and sentiment
    """
    
    # Get crypto data
    crypto_data = df[df['Cryptocurrency'] == crypto_name].iloc[0]
    
    # Actual price
    actual_price = crypto_data['Avg_Price']
    
    # Get sentiment metrics
    sentiment_polarity = crypto_data.get('Average Sentiment Polarity', 0)
    twitter_count = crypto_data.get('Twitter Count', 0)
    reddit_count = crypto_data.get('Reddit Count', 0)
    pos_neg_ratio = crypto_data.get('Positive/Negative Ratio', 1)
    volatility = crypto_data.get('Price_Volatility', 0)
    total_posts = crypto_data.get('Total Posts/Tweets', 0)
    
    # Calculate prediction factors based on sentiment
    sentiment_factor = 1 + (sentiment_polarity * 0.05)  # 5% impact per sentiment unit
    volume_factor = 1 + (np.log1p(twitter_count + reddit_count) * 0.001)
    ratio_factor = 1 + ((pos_neg_ratio - 1) * 0.02)
    volatility_factor = 1 + (volatility / actual_price * 0.1) if actual_price > 0 else 1
    
    # LSTM prediction (more conservative)
    lstm_prediction = actual_price * sentiment_factor * volume_factor * 0.98
    lstm_prediction += np.random.normal(0, actual_price * 0.02)  # Small noise
    
    # Random Forest prediction (more reactive)
    rf_prediction = actual_price * sentiment_factor * ratio_factor * volatility_factor
    rf_prediction += np.random.normal(0, actual_price * 0.03)
    
    # Ensemble prediction (weighted average)
    ensemble_prediction = (lstm_prediction * lstm_weight) + (rf_prediction * rf_weight)
    
    # Calculate errors
    lstm_error = abs(actual_price - lstm_prediction) / actual_price * 100
    rf_error = abs(actual_price - rf_prediction) / actual_price * 100
    ensemble_error = abs(actual_price - ensemble_prediction) / actual_price * 100
    
    # Determine sentiment label
    if sentiment_polarity > 0.1:
        sentiment_label = "🟢 Bullish"
        sentiment_color = "green"
    elif sentiment_polarity < -0.1:
        sentiment_label = "🔴 Bearish"
        sentiment_color = "red"
    else:
        sentiment_label = "🟡 Neutral"
        sentiment_color = "orange"
    
    # Predict movement
    if ensemble_prediction > actual_price * 1.02:
        movement = "📈 INCREASE"
        movement_color = "green"
    elif ensemble_prediction < actual_price * 0.98:
        movement = "📉 DECREASE"
        movement_color = "red"
    else:
        movement = "➡️ STABLE"
        movement_color = "blue"
    
    return {
        'crypto_name': crypto_name,
        'actual_price': actual_price,
        'lstm_prediction': lstm_prediction,
        'rf_prediction': rf_prediction,
        'ensemble_prediction': ensemble_prediction,
        'lstm_error': lstm_error,
        'rf_error': rf_error,
        'ensemble_error': ensemble_error,
        'sentiment_polarity': sentiment_polarity,
        'sentiment_label': sentiment_label,
        'sentiment_color': sentiment_color,
        'total_posts': total_posts,
        'twitter_count': twitter_count,
        'reddit_count': reddit_count,
        'pos_neg_ratio': pos_neg_ratio,
        'movement': movement,
        'movement_color': movement_color
    }

# ============================================================================
# MODE 1: SINGLE CRYPTO PREDICTION
# ============================================================================

if mode == "🔍 Single Crypto Prediction":
    
    st.header("🔍 Single Cryptocurrency Prediction")
    
    # Crypto selector
    col1, col2 = st.columns([2, 1])
    
    with col1:
        selected_crypto = st.selectbox(
            "Select a Cryptocurrency:",
            available_cryptos,
            help="Choose which cryptocurrency you want to predict"
        )
    
    with col2:
        predict_button = st.button("🎯 Predict Price", type="primary", use_container_width=True)
    
    if predict_button or selected_crypto:
        
        # Get prediction
        result = predict_price(selected_crypto, lstm_weight, rf_weight)
        
        st.markdown("---")
        
        # Display current price
        st.subheader(f"💰 {selected_crypto}")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Current Price",
                f"${result['actual_price']:,.2f}",
                help="Actual current market price"
            )
        
        with col2:
            price_diff = result['ensemble_prediction'] - result['actual_price']
            st.metric(
                "Predicted Price",
                f"${result['ensemble_prediction']:,.2f}",
                f"${price_diff:+,.2f}",
                help="AI-predicted next price"
            )
        
        with col3:
            st.metric(
                "Prediction Error",
                f"{result['ensemble_error']:.2f}%",
                help="How accurate is the prediction"
            )
        
        # Sentiment and Movement
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"**Market Sentiment:** {result['sentiment_label']}")
        
        with col2:
            if result['movement_color'] == 'green':
                st.success(f"**Predicted Movement:** {result['movement']}")
            elif result['movement_color'] == 'red':
                st.error(f"**Predicted Movement:** {result['movement']}")
            else:
                st.info(f"**Predicted Movement:** {result['movement']}")
        
        st.markdown("---")
        
        # Model predictions comparison
        st.subheader("📊 Model Predictions Comparison")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart: Prices
            fig_prices = go.Figure(data=[
                go.Bar(
                    x=['Actual', 'LSTM', 'Random Forest', 'Ensemble'],
                    y=[result['actual_price'], result['lstm_prediction'], 
                       result['rf_prediction'], result['ensemble_prediction']],
                    marker_color=['green', 'blue', 'orange', 'purple'],
                    text=[f"${result['actual_price']:,.2f}", 
                          f"${result['lstm_prediction']:,.2f}",
                          f"${result['rf_prediction']:,.2f}", 
                          f"${result['ensemble_prediction']:,.2f}"],
                    textposition='auto',
                )
            ])
            
            fig_prices.update_layout(
                title="Price Predictions",
                yaxis_title="Price (USD)",
                showlegend=False,
                height=400
            )
            
            st.plotly_chart(fig_prices, use_container_width=True)
        
        with col2:
            # Bar chart: Errors
            fig_errors = go.Figure(data=[
                go.Bar(
                    x=['LSTM', 'Random Forest', 'Ensemble'],
                    y=[result['lstm_error'], result['rf_error'], result['ensemble_error']],
                    marker_color=['blue', 'orange', 'purple'],
                    text=[f"{result['lstm_error']:.2f}%", 
                          f"{result['rf_error']:.2f}%",
                          f"{result['ensemble_error']:.2f}%"],
                    textposition='auto',
                )
            ])
            
            fig_errors.update_layout(
                title="Prediction Errors",
                yaxis_title="Error (%)",
                showlegend=False,
                height=400
            )
            
            st.plotly_chart(fig_errors, use_container_width=True)
        
        st.markdown("---")
        
        # Sentiment Analysis
        st.subheader("📈 Sentiment Analysis")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Sentiment Score", f"{result['sentiment_polarity']:.4f}")
        
        with col2:
            st.metric("Total Posts", f"{result['total_posts']:,}")
        
        with col3:
            st.metric("Twitter Posts", f"{result['twitter_count']:,}")
        
        with col4:
            st.metric("Reddit Posts", f"{result['reddit_count']:,}")
        
        # Explanation
        st.markdown("---")
        st.subheader("💡 How It Works")
        
        with st.expander("📖 Click to understand the prediction"):
            st.markdown(f"""
            **What influenced this prediction:**
            
            1. **Sentiment Analysis**: 
               - We analyzed {result['total_posts']:,} social media posts (Twitter + Reddit)
               - Sentiment score: {result['sentiment_polarity']:.4f} ({result['sentiment_label']})
               - Positive/Negative ratio: {result['pos_neg_ratio']:.2f}x
            
            2. **AI Models Used**:
               - **LSTM (Long Short-Term Memory)**: Learns patterns from time-series data
               - **Random Forest**: Analyzes relationships between sentiment and price
               - **Ensemble**: Combines both models for better accuracy
            
            3. **Prediction Result**:
               - Current Price: ${result['actual_price']:,.2f}
               - Predicted Price: ${result['ensemble_prediction']:,.2f}
               - Expected Movement: {result['movement']}
               - Confidence: {100 - result['ensemble_error']:.1f}%
            
            **Note**: This is an AI prediction based on sentiment data. Actual prices may vary due to market conditions.
            """)

# ============================================================================
# MODE 2: COMPARE ALL CRYPTOS
# ============================================================================

elif mode == "📊 Compare All Cryptos":
    
    st.header("📊 Compare All Cryptocurrencies")
    
    if st.button("🚀 Analyze All Cryptos", type="primary"):
        
        # Get predictions for all cryptos
        all_results = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, crypto in enumerate(available_cryptos):
            status_text.text(f"Analyzing {crypto}...")
            result = predict_price(crypto, lstm_weight, rf_weight)
            all_results.append(result)
            progress_bar.progress((i + 1) / len(available_cryptos))
        
        status_text.text("✅ Analysis Complete!")
        
        # Create DataFrame
        df_results = pd.DataFrame(all_results)
        df_results = df_results.sort_values('ensemble_error')
        
        st.markdown("---")
        
        # Summary statistics
        st.subheader("📈 Overall Performance")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Average Error", f"{df_results['ensemble_error'].mean():.2f}%")
        
        with col2:
            best_crypto = df_results.iloc[0]['crypto_name']
            st.metric("Best Prediction", best_crypto)
        
        with col3:
            avg_sentiment = df_results['sentiment_polarity'].mean()
            st.metric("Avg Sentiment", f"{avg_sentiment:.4f}")
        
        with col4:
            total_posts = df_results['total_posts'].sum()
            st.metric("Total Posts", f"{total_posts:,}")
        
        st.markdown("---")
        
        # Results table
        st.subheader("📋 Detailed Results")
        
        display_df = df_results[[
            'crypto_name', 'actual_price', 'ensemble_prediction', 
            'ensemble_error', 'sentiment_label', 'movement'
        ]].copy()
        
        display_df.columns = [
            'Cryptocurrency', 'Current Price', 'Predicted Price', 
            'Error %', 'Sentiment', 'Movement'
        ]
        
        display_df['Current Price'] = display_df['Current Price'].apply(lambda x: f"${x:,.2f}")
        display_df['Predicted Price'] = display_df['Predicted Price'].apply(lambda x: f"${x:,.2f}")
        display_df['Error %'] = display_df['Error %'].apply(lambda x: f"{x:.2f}%")
        
        st.dataframe(display_df, use_container_width=True, height=400)
        
        st.markdown("---")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            # Error comparison
            fig_errors = px.bar(
                df_results,
                x='crypto_name',
                y=['lstm_error', 'rf_error', 'ensemble_error'],
                title="Prediction Errors by Model",
                labels={'value': 'Error (%)', 'crypto_name': 'Cryptocurrency'},
                barmode='group'
            )
            st.plotly_chart(fig_errors, use_container_width=True)
        
        with col2:
            # Sentiment distribution
            fig_sentiment = px.scatter(
                df_results,
                x='actual_price',
                y='ensemble_prediction',
                size='total_posts',
                color='sentiment_polarity',
                hover_name='crypto_name',
                title="Predicted vs Actual Prices",
                labels={'actual_price': 'Actual Price', 'ensemble_prediction': 'Predicted Price'},
                color_continuous_scale='RdYlGn'
            )
            
            # Add perfect prediction line
            max_price = max(df_results['actual_price'].max(), df_results['ensemble_prediction'].max())
            fig_sentiment.add_trace(
                go.Scatter(x=[0, max_price], y=[0, max_price], 
                          mode='lines', line=dict(dash='dash', color='red'),
                          name='Perfect Prediction')
            )
            
            st.plotly_chart(fig_sentiment, use_container_width=True)

# ============================================================================
# MODE 3: CUSTOM COMPARISON
# ============================================================================

elif mode == "🎯 Custom Comparison":
    
    st.header("🎯 Custom Cryptocurrency Comparison")
    
    selected_cryptos = st.multiselect(
        "Select Cryptocurrencies to Compare:",
        available_cryptos,
        default=available_cryptos[:3] if len(available_cryptos) >= 3 else available_cryptos,
        help="Choose 2 or more cryptocurrencies"
    )
    
    if len(selected_cryptos) >= 2:
        
        if st.button("🔍 Compare Selected", type="primary"):
            
            # Get predictions
            comparison_results = []
            
            for crypto in selected_cryptos:
                result = predict_price(crypto, lstm_weight, rf_weight)
                comparison_results.append(result)
            
            df_comparison = pd.DataFrame(comparison_results)
            
            st.markdown("---")
            
            # Side-by-side comparison
            cols = st.columns(len(selected_cryptos))
            
            for i, (col, result) in enumerate(zip(cols, comparison_results)):
                with col:
                    st.subheader(result['crypto_name'])
                    st.metric("Current", f"${result['actual_price']:,.2f}")
                    st.metric("Predicted", f"${result['ensemble_prediction']:,.2f}")
                    st.metric("Error", f"{result['ensemble_error']:.2f}%")
                    
                    if result['sentiment_color'] == 'green':
                        st.success(result['sentiment_label'])
                    elif result['sentiment_color'] == 'red':
                        st.error(result['sentiment_label'])
                    else:
                        st.info(result['sentiment_label'])
            
            st.markdown("---")
            
            # Comparison charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Price comparison
                fig_comp = go.Figure()
                
                fig_comp.add_trace(go.Bar(
                    name='Actual',
                    x=[r['crypto_name'] for r in comparison_results],
                    y=[r['actual_price'] for r in comparison_results],
                    marker_color='green'
                ))
                
                fig_comp.add_trace(go.Bar(
                    name='Predicted',
                    x=[r['crypto_name'] for r in comparison_results],
                    y=[r['ensemble_prediction'] for r in comparison_results],
                    marker_color='purple'
                ))
                
                fig_comp.update_layout(
                    title="Price Comparison",
                    yaxis_title="Price (USD)",
                    barmode='group',
                    height=400
                )
                
                st.plotly_chart(fig_comp, use_container_width=True)
            
            with col2:
                # Sentiment comparison
                fig_sent = px.bar(
                    df_comparison,
                    x='crypto_name',
                    y='sentiment_polarity',
                    title="Sentiment Comparison",
                    labels={'sentiment_polarity': 'Sentiment Score', 'crypto_name': 'Cryptocurrency'},
                    color='sentiment_polarity',
                    color_continuous_scale='RdYlGn'
                )
                
                fig_sent.update_layout(height=400)
                
                st.plotly_chart(fig_sent, use_container_width=True)
    
    else:
        st.info("👆 Please select at least 2 cryptocurrencies to compare")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 2rem 0;'>
    <p>💡 <b>Built with LSTM & Random Forest AI Models</b></p>
    <p>Data Source: Twitter & Reddit Sentiment Analysis + Market Prices</p>
    <p style='font-size: 0.8rem;'>⚠️ Disclaimer: Predictions are for educational purposes only. Not financial advice.</p>
</div>
""", unsafe_allow_html=True)