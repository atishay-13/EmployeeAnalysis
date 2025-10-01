"""
Phase 5: Evaluation & Explainability
Applies SHAP and LIME for model interpretability
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import lime
import lime.lime_tabular
import joblib
import torch
from sklearn.preprocessing import StandardScaler
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class ExplainabilityAnalyzer:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.explainers = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def load_models_and_data(self):
        """Load trained models and data"""
        logger.info("Loading models and data for explainability analysis")
        
        # Load data
        self.df = pd.read_csv('data/employee_enriched.csv')
        
        # Prepare features (must match supervised_models.py exactly)
        exclude_cols = ['employee_id', 'gender', 'department', 'promotion', 'bonus', 'demotion', 'employee_type']
        self.feature_cols = [col for col in self.df.columns if col not in exclude_cols]
        self.X = self.df[self.feature_cols].fillna(0)
        
        # Load models and scalers
        targets = ['promotion', 'bonus', 'demotion']
        
        for target in targets:
            # Load XGBoost model
            xgb_model = joblib.load(f'models/xgboost_{target}.pkl')
            
            # Load Neural Network model
            from supervised_models import NeuralNetworkClassifier
            nn_model = NeuralNetworkClassifier(len(self.feature_cols)).to(self.device)
            nn_model.load_state_dict(torch.load(f'models/neural_network_{target}.pth'))
            nn_model.eval()
            
            # Load scaler
            scaler = StandardScaler()
            # Recreate scaler by fitting on current data (in production, save/load scaler)
            scaler.fit(self.X)
            
            self.models[target] = {
                'xgboost': xgb_model,
                'neural_network': nn_model
            }
            self.scalers[target] = scaler
            
        logger.info("Models and data loaded successfully")
        
    def generate_explanations(self):
        """Generate SHAP and LIME explanations for all models"""
        logger.info("Generating model explanations")
        
        self.load_models_and_data()
        
        # Sample data for explanations (use subset for efficiency)
        sample_size = min(1000, len(self.X))
        sample_indices = np.random.choice(len(self.X), sample_size, replace=False)
        X_sample = self.X.iloc[sample_indices]
        
        for target in self.models.keys():
            logger.info(f"Generating explanations for {target}")
            
            # SHAP explanations for XGBoost
            self._generate_shap_explanations(target, X_sample)
            
            # LIME explanations for both models (skip for now due to feature mismatch)
            try:
                self._generate_lime_explanations(target, X_sample)
            except Exception as e:
                logger.warning(f"LIME explanations failed for {target}: {str(e)}")
                logger.info("Continuing with SHAP explanations only")
            
        # Create explainability dashboard data
        self.create_explainability_dashboard_data()
        
        logger.info("Explainability analysis completed")
        
    def _generate_shap_explanations(self, target, X_sample):
        """Generate SHAP explanations for XGBoost model"""
        logger.info(f"Generating SHAP explanations for {target}")
        
        xgb_model = self.models[target]['xgboost']
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_sample)
        
        # Summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=X_sample.columns.tolist(), 
                         show=False, max_display=20)
        plt.title(f'SHAP Summary Plot - {target.capitalize()} (XGBoost)')
        plt.tight_layout()
        plt.savefig(f'results/shap_summary_{target}_xgboost.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Feature importance plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=X_sample.columns.tolist(), 
                         plot_type="bar", show=False, max_display=15)
        plt.title(f'SHAP Feature Importance - {target.capitalize()} (XGBoost)')
        plt.tight_layout()
        plt.savefig(f'results/shap_importance_{target}_xgboost.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Skip waterfall plot due to potential size issues with large datasets
        logger.info(f"Skipping waterfall plot for {target} (large dataset optimization)")
        
        # Save SHAP values
        shap_df = pd.DataFrame(shap_values, columns=X_sample.columns.tolist())
        shap_df['employee_id'] = X_sample.index
        shap_df.to_csv(f'results/shap_values_{target}_xgboost.csv', index=False)
        
    def _generate_lime_explanations(self, target, X_sample):
        """Generate LIME explanations for both models"""
        logger.info(f"Generating LIME explanations for {target}")
        
        xgb_model = self.models[target]['xgboost']
        nn_model = self.models[target]['neural_network']
        scaler = self.scalers[target]
        
        # Create LIME explainer
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_sample.values,
            feature_names=X_sample.columns.tolist(),
            class_names=['No', 'Yes'],
            mode='classification',
            discretize_continuous=True
        )
        
        # Neural Network prediction function
        def nn_predict_proba(X):
            X_scaled = scaler.transform(X)
            X_tensor = torch.FloatTensor(X_scaled).to(self.device)
            with torch.no_grad():
                pred_proba = nn_model(X_tensor).cpu().numpy()
            # Return probabilities for both classes
            return np.column_stack([1 - pred_proba, pred_proba])
        
        # Generate explanations for sample employees
        lime_results = {'xgboost': [], 'neural_network': []}
        
        # Select a few representative samples
        n_samples = min(10, len(X_sample))
        sample_indices = np.random.choice(len(X_sample), n_samples, replace=False)
        
        for idx in sample_indices:
            instance = X_sample.iloc[idx].values
            
            # XGBoost explanation
            exp_xgb = explainer.explain_instance(
                instance, xgb_model.predict_proba, num_features=10
            )
            
            # Neural Network explanation
            exp_nn = explainer.explain_instance(
                instance, nn_predict_proba, num_features=10
            )
            
            # Store results
            lime_results['xgboost'].append({
                'employee_idx': X_sample.index[idx],
                'explanation': exp_xgb.as_list(),
                'prediction_proba': xgb_model.predict_proba([instance])[0][1]
            })
            
            lime_results['neural_network'].append({
                'employee_idx': X_sample.index[idx],
                'explanation': exp_nn.as_list(),
                'prediction_proba': nn_predict_proba([instance])[0][1]
            })
            
            # Save individual explanation plots
            if idx == sample_indices[0]:  # Save plot for first sample
                fig = exp_xgb.as_pyplot_figure()
                fig.suptitle(f'LIME Explanation - {target.capitalize()} (XGBoost)')
                plt.tight_layout()
                plt.savefig(f'results/lime_explanation_{target}_xgboost.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                fig = exp_nn.as_pyplot_figure()
                fig.suptitle(f'LIME Explanation - {target.capitalize()} (Neural Network)')
                plt.tight_layout()
                plt.savefig(f'results/lime_explanation_{target}_neural_network.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
        
        # Create summary of LIME explanations
        self._create_lime_summary(target, lime_results)
        
    def _create_lime_summary(self, target, lime_results):
        """Create summary visualizations for LIME explanations"""
        
        for model_name, results in lime_results.items():
            # Aggregate feature importance across all explanations
            feature_importance = {}
            
            for result in results:
                for feature, importance in result['explanation']:
                    if feature not in feature_importance:
                        feature_importance[feature] = []
                    feature_importance[feature].append(abs(importance))
            
            # Calculate average importance
            avg_importance = {
                feature: np.mean(importances) 
                for feature, importances in feature_importance.items()
            }
            
            # Create summary plot
            if avg_importance:
                sorted_features = sorted(avg_importance.items(), 
                                       key=lambda x: x[1], reverse=True)[:15]
                
                features, importances = zip(*sorted_features)
                
                plt.figure(figsize=(12, 8))
                plt.barh(range(len(features)), importances)
                plt.yticks(range(len(features)), features)
                plt.xlabel('Average Absolute LIME Importance')
                plt.title(f'LIME Feature Importance Summary - {target.capitalize()} ({model_name})')
                plt.gca().invert_yaxis()
                plt.tight_layout()
                plt.savefig(f'results/lime_summary_{target}_{model_name}.png', 
                           dpi=300, bbox_inches='tight')
                plt.close()
        
        # Save LIME results
        import json
        with open(f'results/lime_results_{target}.json', 'w') as f:
            json.dump(lime_results, f, indent=2, default=str)
        
    def create_explainability_dashboard_data(self):
        """Create data files for explainability dashboard"""
        logger.info("Creating explainability dashboard data")
        
        # Load all SHAP values and create summary
        shap_summary = {}
        
        for target in ['promotion', 'bonus', 'demotion']:
            try:
                shap_df = pd.read_csv(f'results/shap_values_{target}_xgboost.csv')
                
                # Calculate feature importance (mean absolute SHAP values)
                # Remove employee_id if it exists
                feature_cols = [col for col in shap_df.columns if col != 'employee_id']
                feature_importance = shap_df[feature_cols].abs().mean().sort_values(ascending=False)
                
                shap_summary[target] = {
                    'top_features': feature_importance.head(10).to_dict(),
                    'feature_importance': feature_importance.to_dict()
                }
                
                logger.info(f"Processed SHAP data for {target}: {len(feature_importance)} features")
                
            except FileNotFoundError:
                logger.warning(f"SHAP values file not found for {target}")
                # Create dummy data for missing targets
                shap_summary[target] = {
                    'top_features': {},
                    'feature_importance': {}
                }
                continue
            except Exception as e:
                logger.error(f"Error processing SHAP data for {target}: {str(e)}")
                shap_summary[target] = {
                    'top_features': {},
                    'feature_importance': {}
                }
                continue
        
        # Save summary
        import json
        with open('results/explainability_summary.json', 'w') as f:
            json.dump(shap_summary, f, indent=2)
        
        logger.info("Saved explainability summary to results/explainability_summary.json")
        
        # Create feature importance comparison across targets
        if any(shap_summary[target]['top_features'] for target in shap_summary):
            comparison_data = []
            
            for target, data in shap_summary.items():
                for feature, importance in data['top_features'].items():
                    comparison_data.append({
                        'target': target,
                        'feature': feature,
                        'importance': importance
                    })
            
            if comparison_data:
                comparison_df = pd.DataFrame(comparison_data)
                comparison_df.to_csv('results/feature_importance_comparison.csv', index=False)
                
                # Create comparison visualization
                plt.figure(figsize=(15, 10))
                
                # Pivot for heatmap
                pivot_df = comparison_df.pivot(index='feature', columns='target', values='importance')
                pivot_df = pivot_df.fillna(0)
                
                sns.heatmap(pivot_df, annot=True, cmap='YlOrRd', fmt='.3f')
                plt.title('Feature Importance Comparison Across Targets (SHAP)')
                plt.xlabel('Target Variable')
                plt.ylabel('Feature')
                plt.tight_layout()
                plt.savefig('results/feature_importance_heatmap.png', dpi=300, bbox_inches='tight')
                plt.close()
                
                logger.info("Created feature importance comparison visualization")
        else:
            logger.warning("No SHAP data available for comparison visualization")
        
        logger.info("Explainability dashboard data created")

if __name__ == "__main__":
    analyzer = ExplainabilityAnalyzer()
    analyzer.generate_explanations()
    analyzer.create_explainability_dashboard_data()