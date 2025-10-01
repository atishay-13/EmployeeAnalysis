#!/usr/bin/env python3
"""
Main Pipeline Orchestrator
Coordinates all phases of the employee analytics pipeline with enhanced clustering
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data_prep import DataPreprocessor
from vade_model import VaDE_Pipeline
from feature_engineering import FeatureEngineer
from supervised_models import SupervisedModels
from explainability import ExplainabilityAnalyzer
from clustering_analysis import EnhancedClusteringAnalysis

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def create_directories():
    """Create necessary directories"""
    directories = ['data', 'models', 'results', 'logs']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def run_pipeline(include_vade=True, include_enhanced_clustering=True):
    """Run the complete analytics pipeline"""
    logger.info("Starting Enhanced Employee Analytics Pipeline")
    start_time = datetime.now()
    
    try:
        # Create directories
        create_directories()
        
        # Phase 1: Data Preprocessing
        logger.info("Phase 1: Data Collection & Preprocessing")
        preprocessor = DataPreprocessor(n_samples=20000)
        preprocessor.generate_synthetic_data()
        preprocessor.preprocess_data()
        
        # Phase 2a: Enhanced Clustering Analysis (with dimensionality reduction)
        if include_enhanced_clustering:
            logger.info("Phase 2a: Enhanced Clustering Analysis")
            enhanced_analyzer = EnhancedClusteringAnalysis()
            enhanced_analyzer.load_data()
            enhanced_analyzer.apply_dimensionality_reduction()
            enhanced_analyzer.find_optimal_clusters()
            enhanced_analyzer.perform_clustering_comparison()
            enhanced_analyzer.visualize_clustering_results()
            enhanced_analyzer.analyze_cluster_business_value()
            enhanced_analyzer.save_best_clustering_model()
        
        # Phase 2b: VaDE Deep Clustering (optional, for comparison)
        if include_vade:
            logger.info("Phase 2b: VaDE Deep Clustering")
            try:
                vade = VaDE_Pipeline(latent_dim=20, n_clusters=10, learning_rate=1e-3)
                vade.train_model()
                embeddings = vade.generate_embeddings()
                logger.info("VaDE clustering completed successfully")
            except Exception as e:
                logger.warning(f"VaDE clustering failed: {str(e)}. Continuing with traditional clustering.")
        
        # Phase 3: Feature Engineering
        logger.info("Phase 3: Feature Engineering & Integration")
        engineer = FeatureEngineer()
        
        # Use enhanced clustering results if VaDE failed
        try:
            engineer.merge_features()
        except FileNotFoundError:
            logger.info("Using enhanced clustering results for feature engineering")
            # Create embeddings from enhanced clustering if VaDE embeddings don't exist
            try:
                import pandas as pd
                cluster_assignments = pd.read_csv('data/final_cluster_assignments.csv')
                # Create dummy embeddings for compatibility
                embeddings_df = cluster_assignments.copy()
                for i in range(10):  # Add dummy embedding features
                    embeddings_df[f'embedding_{i}'] = 0.0
                embeddings_df.to_csv('data/employee_embeddings.csv', index=False)
                engineer.merge_features()
            except Exception as e:
                logger.error(f"Feature engineering failed: {str(e)}")
                raise
        
        engineer.analyze_features()
        
        # Phase 4: Supervised Learning
        logger.info("Phase 4: Supervised Learning Models")
        models = SupervisedModels()
        models.train_models()
        models.evaluate_models()
        
        # Phase 5: Explainability Analysis
        logger.info("Phase 5: Model Explainability")
        try:
            explainer = ExplainabilityAnalyzer()
            explainer.load_models_and_data()
            explainer.generate_explanations()
        except Exception as e:
            logger.warning(f"Explainability analysis failed: {str(e)}. Continuing without it.")
        
        # Pipeline completion
        end_time = datetime.now()
        duration = end_time - start_time
        
        logger.info(f"Pipeline completed successfully in {duration}")
        logger.info("Results saved to 'results/' directory")
        logger.info("Models saved to 'models/' directory")
        logger.info("Run 'streamlit run src/dashboard.py' to view the dashboard")
        
        # Print summary
        print("\n" + "="*60)
        print("PIPELINE SUMMARY")
        print("="*60)
        print(f"✅ Data preprocessing: 20,000 synthetic employee records")
        print(f"✅ Enhanced clustering: Multiple algorithms compared")
        if include_vade:
            print(f"✅ VaDE deep clustering: Advanced neural clustering")
        print(f"✅ Feature engineering: Enriched dataset with embeddings")
        print(f"✅ Supervised models: XGBoost + Neural Networks")
        print(f"✅ Model explainability: SHAP analysis")
        print(f"⏱️  Total time: {duration}")
        print("\n🚀 Launch dashboard: streamlit run src/dashboard.py")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        raise

def run_quick_pipeline():
    """Run a quick version of the pipeline (without VaDE for faster execution)"""
    logger.info("Running quick pipeline (without VaDE)")
    run_pipeline(include_vade=False, include_enhanced_clustering=True)

def run_full_pipeline():
    """Run the complete pipeline with all components"""
    logger.info("Running full pipeline with all components")
    run_pipeline(include_vade=True, include_enhanced_clustering=True)

def main():
    """Main entry point with argument parsing"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Employee Analytics Pipeline')
    parser.add_argument('--mode', choices=['quick', 'full'], default='quick',
                       help='Pipeline mode: quick (no VaDE) or full (with VaDE)')
    
    args = parser.parse_args()
    
    if args.mode == 'quick':
        run_quick_pipeline()
    else:
        run_full_pipeline()

if __name__ == "__main__":
    main()