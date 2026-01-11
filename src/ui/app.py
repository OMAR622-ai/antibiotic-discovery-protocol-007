"""
Streamlit UI for Antibiotic Discovery Model Testing.

A web interface for testing the antibiotic prediction model.
"""

import streamlit as st
import json
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Any, Optional

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.downloader import SyntheticDataGenerator
from src.models.classifier import AntibioticRandomForest, create_classifier
from src.features.extractor import BGCFeatureExtractor
from src.features.preprocessor import BGCPreprocessor, FeaturePipeline


# Page configuration
st.set_page_config(
    page_title="Antibiotic Discovery - Model Testing",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .antibiotic-positive {
        background-color: #C8E6C9;
        border: 2px solid #4CAF50;
    }
    .antibiotic-negative {
        background-color: #FFCDD2;
        border: 2px solid #F44336;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 10px 24px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_pipeline(model_path: Optional[str] = None, pipeline_path: Optional[str] = None):
    """Load model and pipeline with caching."""
    model = None
    pipeline = None
    
    # Try to load existing model
    if model_path and Path(model_path).exists():
        try:
            model = AntibioticRandomForest.load(model_path)
            st.sidebar.success("✅ Model loaded")
        except Exception as e:
            st.sidebar.warning(f"Could not load model: {e}")
    
    # Try to load existing pipeline
    if pipeline_path and Path(pipeline_path).exists():
        try:
            pipeline = FeaturePipeline.load(pipeline_path)
            st.sidebar.success("✅ Pipeline loaded")
        except Exception as e:
            st.sidebar.warning(f"Could not load pipeline: {e}")
    
    return model, pipeline


@st.cache_resource
def train_demo_model():
    """Train a demo model with synthetic data."""
    with st.spinner("Training demo model with synthetic data..."):
        # Generate synthetic data
        generator = SyntheticDataGenerator(seed=42)
        records = generator.generate_samples(n_samples=500)
        
        # Configuration
        config = {
            "features": {
                "bgc_types": True,
                "domain_counts": True,
                "structural_features": True,
                "taxonomic_features": True,
                "max_domains": 100
            },
            "preprocessing": {
                "scaler": "standard",
                "handle_missing": "median"
            },
            "model": {
                "type": "random_forest",
                "n_estimators": 100,
                "max_depth": 15,
                "min_samples_split": 5,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
                "random_state": 42,
                "n_jobs": -1
            }
        }
        
        # Create pipeline and extract features
        pipeline = FeaturePipeline(config)
        X, y = pipeline.fit_transform(records)
        
        # Train model
        model = create_classifier(config)
        model.fit(X, y)
        
        return model, pipeline, config


def predict_single(model, pipeline, record: Dict) -> Dict:
    """Make prediction for a single BGC record."""
    X, _ = pipeline.transform([record])
    
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0]
    
    return {
        "bgc_id": record.get("bgc_id", "Unknown"),
        "prediction": bool(prediction),
        "probability": float(probability[1]),
        "confidence": float(max(probability)),
        "label": "Potential Antibiotic" if prediction else "Non-Antibiotic"
    }


def create_probability_gauge(probability: float) -> go.Figure:
    """Create a gauge chart for probability visualization."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Antibiotic Probability (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#1E88E5"},
            'steps': [
                {'range': [0, 30], 'color': "#FFCDD2"},
                {'range': [30, 70], 'color': "#FFF9C4"},
                {'range': [70, 100], 'color': "#C8E6C9"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    fig.update_layout(height=300)
    return fig


def create_feature_importance_chart(model, feature_names: List[str], top_n: int = 15) -> go.Figure:
    """Create feature importance bar chart."""
    importance = model.get_feature_importance()
    
    if feature_names and len(feature_names) == len(importance):
        names = feature_names
    else:
        names = [f"Feature {i}" for i in range(len(importance))]
    
    # Sort by importance
    sorted_idx = np.argsort(importance)[-top_n:]
    
    fig = px.bar(
        x=importance[sorted_idx],
        y=[names[i] for i in sorted_idx],
        orientation='h',
        labels={'x': 'Importance', 'y': 'Feature'},
        title=f'Top {top_n} Most Important Features'
    )
    fig.update_layout(height=400)
    return fig


def render_sidebar():
    """Render the sidebar with model configuration."""
    st.sidebar.markdown("## 🔧 Configuration")
    
    # Model selection
    st.sidebar.markdown("### Model Settings")
    
    use_custom_model = st.sidebar.checkbox("Use custom model", value=False)
    
    model_path = None
    pipeline_path = None
    
    if use_custom_model:
        model_path = st.sidebar.text_input(
            "Model path",
            value="data/models/best_model.pkl"
        )
        pipeline_path = st.sidebar.text_input(
            "Pipeline path",
            value="data/models/pipeline.pkl"
        )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info("""
    **Protocol 007: Antibiotic Discovery**
    
    This tool predicts whether a Biosynthetic Gene Cluster (BGC) 
    is likely to produce antibiotic compounds.
    
    **Data Source:** MIBiG Database
    **Model:** Random Forest Classifier
    """)
    
    return model_path, pipeline_path, use_custom_model


def render_manual_input_tab(model, pipeline):
    """Render the manual input tab."""
    st.markdown("### Enter BGC Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        bgc_id = st.text_input("BGC ID", value="BGC_TEST_001")
        
        biosyn_class = st.multiselect(
            "Biosynthetic Class",
            options=["PKS", "NRPS", "Terpene", "RiPP", "Saccharide", "Alkaloid", "Other"],
            default=["PKS"]
        )
        
        compound_name = st.text_input("Compound Name (optional)", value="Unknown")
        
        domains_input = st.text_area(
            "Domains (comma-separated)",
            value="PKS_KS, PKS_AT, PKS_DH, PKS_KR, ACP",
            height=100
        )
        domains = [d.strip() for d in domains_input.split(",") if d.strip()]
    
    with col2:
        st.markdown("**Taxonomic Information (optional)**")
        
        phylum = st.selectbox(
            "Phylum",
            options=["Actinobacteria", "Proteobacteria", "Firmicutes", "Cyanobacteria", "Other", "Unknown"],
            index=0
        )
        
        genus = st.text_input("Genus", value="Streptomyces")
        species = st.text_input("Species", value="coelicolor")
        
        cluster_length = st.number_input(
            "Cluster Length (bp)",
            min_value=1000,
            max_value=500000,
            value=50000
        )
    
    # Build record
    record = {
        "bgc_id": bgc_id,
        "biosyn_class": biosyn_class,
        "compounds": [{"compound": compound_name}],
        "domains": domains,
        "taxonomic_info": {
            "phylum": phylum,
            "genus": genus,
            "species": species
        },
        "cluster_length": cluster_length,
        "is_antibiotic": False  # Placeholder
    }
    
    st.markdown("---")
    
    if st.button("🔬 Predict", type="primary", use_container_width=True):
        with st.spinner("Analyzing BGC..."):
            result = predict_single(model, pipeline, record)
            
            # Display result
            st.markdown("### Prediction Result")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("BGC ID", result["bgc_id"])
            
            with col2:
                label_color = "🟢" if result["prediction"] else "🔴"
                st.metric("Prediction", f"{label_color} {result['label']}")
            
            with col3:
                st.metric("Confidence", f"{result['confidence']*100:.1f}%")
            
            # Gauge chart
            st.plotly_chart(
                create_probability_gauge(result["probability"]),
                use_container_width=True
            )
            
            # Detailed result
            with st.expander("📊 Detailed Results"):
                st.json(result)


def render_json_input_tab(model, pipeline):
    """Render the JSON input tab."""
    st.markdown("### Upload or Paste BGC JSON Data")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload BGC JSON file",
        type=["json"],
        accept_multiple_files=False
    )
    
    # Or paste JSON
    json_input = st.text_area(
        "Or paste JSON data here",
        value="""{
    "bgc_id": "BGC0000001",
    "biosyn_class": ["PKS"],
    "compounds": [{"compound": "Erythromycin"}],
    "domains": ["PKS_KS", "PKS_AT", "PKS_KR", "PKS_DH", "ACP"],
    "taxonomic_info": {
        "phylum": "Actinobacteria",
        "genus": "Saccharopolyspora",
        "species": "erythraea"
    },
    "cluster_length": 56000
}""",
        height=300
    )
    
    if st.button("🔬 Analyze", type="primary", use_container_width=True):
        try:
            # Parse input
            if uploaded_file:
                record = json.load(uploaded_file)
            else:
                record = json.loads(json_input)
            
            # Handle single or multiple records
            if isinstance(record, list):
                records = record
            else:
                records = [record]
            
            # Predict
            results = []
            progress = st.progress(0)
            
            for i, rec in enumerate(records):
                result = predict_single(model, pipeline, rec)
                results.append(result)
                progress.progress((i + 1) / len(records))
            
            # Display results
            st.markdown("### Results")
            
            if len(results) == 1:
                result = results[0]
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("BGC ID", result["bgc_id"])
                with col2:
                    label_color = "🟢" if result["prediction"] else "🔴"
                    st.metric("Prediction", f"{label_color} {result['label']}")
                with col3:
                    st.metric("Probability", f"{result['probability']*100:.1f}%")
                
                st.plotly_chart(
                    create_probability_gauge(result["probability"]),
                    use_container_width=True
                )
            else:
                # Multiple results - show as table
                df = pd.DataFrame(results)
                df["probability"] = df["probability"].apply(lambda x: f"{x*100:.1f}%")
                df["prediction_icon"] = df["prediction"].apply(lambda x: "🟢" if x else "🔴")
                
                st.dataframe(
                    df[["bgc_id", "prediction_icon", "label", "probability"]],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "bgc_id": "BGC ID",
                        "prediction_icon": "Status",
                        "label": "Prediction",
                        "probability": "Probability"
                    }
                )
                
                # Summary stats
                n_positive = sum(r["prediction"] for r in results)
                st.info(f"**Summary:** {n_positive}/{len(results)} BGCs predicted as potential antibiotics")
            
            # Download results
            st.download_button(
                "📥 Download Results (JSON)",
                data=json.dumps(results, indent=2),
                file_name="prediction_results.json",
                mime="application/json"
            )
                
        except json.JSONDecodeError as e:
            st.error(f"Invalid JSON: {e}")
        except Exception as e:
            st.error(f"Error during prediction: {e}")


def render_batch_tab(model, pipeline):
    """Render the batch prediction tab."""
    st.markdown("### Batch Prediction with Synthetic Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        n_samples = st.slider(
            "Number of synthetic BGCs to generate",
            min_value=10,
            max_value=200,
            value=50
        )
    
    with col2:
        seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42)
    
    if st.button("🧪 Generate & Predict", type="primary", use_container_width=True):
        with st.spinner(f"Generating {n_samples} synthetic BGCs..."):
            # Generate synthetic data
            generator = SyntheticDataGenerator(seed=seed)
            records = generator.generate_samples(n_samples=n_samples)
            
            # Predict
            results = []
            progress = st.progress(0)
            
            for i, rec in enumerate(records):
                result = predict_single(model, pipeline, rec)
                result["actual"] = rec.get("is_antibiotic", None)
                results.append(result)
                progress.progress((i + 1) / len(records))
            
            # Create DataFrame
            df = pd.DataFrame(results)
            
            # Display summary
            st.markdown("### Results Summary")
            
            col1, col2, col3, col4 = st.columns(4)
            
            n_positive = sum(r["prediction"] for r in results)
            avg_prob = np.mean([r["probability"] for r in results])
            
            with col1:
                st.metric("Total BGCs", len(results))
            with col2:
                st.metric("Predicted Antibiotics", n_positive)
            with col3:
                st.metric("Predicted Non-Antibiotics", len(results) - n_positive)
            with col4:
                st.metric("Avg. Probability", f"{avg_prob*100:.1f}%")
            
            # Distribution chart
            st.markdown("### Probability Distribution")
            
            fig = px.histogram(
                df,
                x="probability",
                nbins=20,
                color="prediction",
                labels={"probability": "Antibiotic Probability", "prediction": "Predicted Class"},
                title="Distribution of Prediction Probabilities"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Results table
            st.markdown("### Detailed Results")
            
            df_display = df.copy()
            df_display["probability"] = df_display["probability"].apply(lambda x: f"{x*100:.1f}%")
            df_display["status"] = df_display["prediction"].apply(lambda x: "🟢 Antibiotic" if x else "🔴 Non-Antibiotic")
            
            st.dataframe(
                df_display[["bgc_id", "status", "probability", "confidence"]],
                use_container_width=True,
                hide_index=True
            )
            
            # Download
            st.download_button(
                "📥 Download All Results (CSV)",
                data=df.to_csv(index=False),
                file_name="batch_results.csv",
                mime="text/csv"
            )


def render_model_info_tab(model, pipeline, config):
    """Render model information tab."""
    st.markdown("### Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Model Configuration")
        st.json(config.get("model", {}))
        
        st.markdown("#### Feature Configuration")
        st.json(config.get("features", {}))
    
    with col2:
        st.markdown("#### Model Statistics")
        
        if hasattr(model, 'model') and hasattr(model.model, 'n_estimators'):
            st.metric("Number of Trees", model.model.n_estimators)
        
        if hasattr(model, 'model') and hasattr(model.model, 'max_depth'):
            st.metric("Max Depth", model.model.max_depth or "None")
        
        # Feature importance
        if hasattr(model, 'get_feature_importance'):
            st.markdown("#### Feature Importance")
            
            try:
                feature_names = pipeline.get_feature_names() if hasattr(pipeline, 'get_feature_names') else None
                fig = create_feature_importance_chart(model, feature_names or [], top_n=15)
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not generate feature importance chart: {e}")
    
    # Preprocessing info
    st.markdown("#### Preprocessing Configuration")
    st.json(config.get("preprocessing", {}))


def main():
    """Main application entry point."""
    # Header
    st.markdown('<p class="main-header">🧬 Antibiotic Discovery</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">ML-Powered Biosynthetic Gene Cluster Analysis</p>', unsafe_allow_html=True)
    
    # Sidebar
    model_path, pipeline_path, use_custom = render_sidebar()
    
    # Load or train model
    if use_custom and model_path and pipeline_path:
        model, pipeline = load_model_and_pipeline(model_path, pipeline_path)
        config = {}
        
        if model is None or pipeline is None:
            st.warning("Could not load custom model. Training demo model instead...")
            model, pipeline, config = train_demo_model()
    else:
        model, pipeline, config = train_demo_model()
        st.sidebar.success("✅ Demo model trained")
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Manual Input",
        "📄 JSON Input",
        "📊 Batch Analysis",
        "ℹ️ Model Info"
    ])
    
    with tab1:
        render_manual_input_tab(model, pipeline)
    
    with tab2:
        render_json_input_tab(model, pipeline)
    
    with tab3:
        render_batch_tab(model, pipeline)
    
    with tab4:
        render_model_info_tab(model, pipeline, config)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: #888;'>"
        "Protocol 007 - Antibiotic Discovery from Natural Products | "
        "Data: MIBiG Database | Model: Random Forest Classifier"
        "</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
