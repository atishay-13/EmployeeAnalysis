"""
Phase 3: Feature Engineering & Integration
Merges original dataset with embeddings and cluster assignments
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self):
        self.scaler = StandardScaler()
        
    def merge_features(self):
        """Merge original dataset with embeddings and cluster assignments"""
        logger.info("Merging original features with embeddings and clusters")
        
        # Load datasets
        self.df_original = pd.read_csv('data/employee_dataset.csv')
        self.df_embeddings = pd.read_csv('data/employee_embeddings.csv')
        
        # Merge on employee_id
        self.df_enriched = pd.merge(
            self.df_original, 
            self.df_embeddings, 
            on='employee_id', 
            how='inner'
        )
        
        logger.info(f"Enriched dataset shape: {self.df_enriched.shape}")
        
        # Create additional engineered features
        self._create_engineered_features()
        
        # Save enriched dataset
        self.df_enriched.to_csv('data/employee_enriched.csv', index=False)
        logger.info("Enriched dataset saved to data/employee_enriched.csv")
        
    def _create_engineered_features(self):
        """Create additional engineered features"""
        logger.info("Creating engineered features")
        
        # Performance-related features
        self.df_enriched['performance_salary_ratio'] = (
            self.df_enriched['performance_score'] / 
            (self.df_enriched['salary'] / 1000)  # Normalize salary
        )
        
        self.df_enriched['experience_performance'] = (
            self.df_enriched['years_at_company'] * 
            self.df_enriched['performance_score']
        )
        
        # Productivity features
        self.df_enriched['productivity_score'] = (
            self.df_enriched['task_resolution_time'] * 
            self.df_enriched['code_commits'] / 
            (self.df_enriched['error_defect_rate'] + 0.1)  # Avoid division by zero
        )
        
        # Engagement features
        self.df_enriched['engagement_score'] = (
            self.df_enriched['training_hours_completed'] * 0.3 +
            self.df_enriched['meeting_participation_score'] * 0.4 +
            self.df_enriched['employee_survey_score'] * 0.3
        )
        
        # Communication efficiency
        self.df_enriched['communication_efficiency'] = (
            1 / (self.df_enriched['internal_email_response_time'] + 0.1) *
            self.df_enriched['collaboration_tool_activity']
        )
        
        # Work-life balance indicator
        self.df_enriched['work_life_balance'] = (
            5 - self.df_enriched['pto_sick_leave_usage'] / 10  # Inverse relationship
        )
        
        # Cluster-based features
        cluster_stats = self.df_enriched.groupby('cluster_id').agg({
            'performance_score': 'mean',
            'salary': 'mean',
            'years_at_company': 'mean'
        }).add_suffix('_cluster_mean')
        
        self.df_enriched = self.df_enriched.merge(
            cluster_stats, 
            left_on='cluster_id', 
            right_index=True
        )
        
        # Deviation from cluster means
        self.df_enriched['performance_vs_cluster'] = (
            self.df_enriched['performance_score'] - 
            self.df_enriched['performance_score_cluster_mean']
        )
        
        self.df_enriched['salary_vs_cluster'] = (
            self.df_enriched['salary'] - 
            self.df_enriched['salary_cluster_mean']
        )
        
        logger.info(f"Created {len([col for col in self.df_enriched.columns if 'cluster' in col or 'score' in col or 'ratio' in col or 'efficiency' in col])} engineered features")
        
    def analyze_features(self):
        """Analyze feature importance and relationships"""
        logger.info("Analyzing feature importance and relationships")
        
        # Prepare feature matrix (exclude non-numeric and target columns)
        exclude_cols = ['employee_id', 'gender', 'department', 'promotion', 'bonus', 'demotion', 'employee_type']
        feature_cols = [col for col in self.df_enriched.columns if col not in exclude_cols]
        
        X = self.df_enriched[feature_cols].fillna(0)  # Handle any remaining NaN values
        
        # Analyze feature importance for each target
        targets = ['promotion', 'bonus', 'demotion']
        
        for target in targets:
            y = self.df_enriched[target]
            
            # Calculate mutual information
            mi_scores = mutual_info_classif(X, y, random_state=42)
            
            # Create feature importance dataframe
            feature_importance = pd.DataFrame({
                'feature': feature_cols,
                'importance': mi_scores
            }).sort_values('importance', ascending=False)
            
            # Save feature importance
            feature_importance.to_csv(f'results/feature_importance_{target}.csv', index=False)
            
            # Plot top 15 features
            plt.figure(figsize=(12, 8))
            top_features = feature_importance.head(15)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Mutual Information Score')
            plt.title(f'Top 15 Features for {target.capitalize()} Prediction')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(f'results/feature_importance_{target}.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # Create correlation matrix for enriched features
        self._create_enriched_correlation_analysis()
        
        # Analyze cluster characteristics
        self._analyze_cluster_characteristics()
        
    def _create_enriched_correlation_analysis(self):
        """Create correlation analysis for enriched features"""
        logger.info("Creating enriched feature correlation analysis")
        
        # Select numeric columns
        numeric_cols = self.df_enriched.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != 'employee_id']
        
        # Calculate correlation matrix
        corr_matrix = self.df_enriched[numeric_cols].corr()
        
        # Create heatmap
        plt.figure(figsize=(20, 16))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=False, cmap='coolwarm', 
                   center=0, square=True, fmt='.2f', cbar_kws={"shrink": .8})
        plt.title('Enriched Features Correlation Matrix')
        plt.tight_layout()
        plt.savefig('results/enriched_correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Find highly correlated feature pairs
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.7:  # High correlation threshold
                    high_corr_pairs.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': corr_val
                    })
        
        if high_corr_pairs:
            high_corr_df = pd.DataFrame(high_corr_pairs)
            high_corr_df.to_csv('results/high_correlation_pairs.csv', index=False)
            logger.info(f"Found {len(high_corr_pairs)} highly correlated feature pairs")
        
    def _analyze_cluster_characteristics(self):
        """Analyze characteristics of each cluster"""
        logger.info("Analyzing cluster characteristics")
        
        # Calculate cluster statistics
        cluster_stats = []
        
        for cluster_id in sorted(self.df_enriched['cluster_id'].unique()):
            cluster_data = self.df_enriched[self.df_enriched['cluster_id'] == cluster_id]
            
            stats = {
                'cluster_id': cluster_id,
                'size': len(cluster_data),
                'avg_age': cluster_data['age'].mean(),
                'avg_salary': cluster_data['salary'].mean(),
                'avg_performance': cluster_data['performance_score'].mean(),
                'avg_years_company': cluster_data['years_at_company'].mean(),
                'promotion_rate': cluster_data['promotion'].mean(),
                'bonus_rate': cluster_data['bonus'].mean(),
                'demotion_rate': cluster_data['demotion'].mean(),
                'top_department': cluster_data['department'].mode().iloc[0] if not cluster_data['department'].mode().empty else 'Unknown'
            }
            
            cluster_stats.append(stats)
        
        cluster_df = pd.DataFrame(cluster_stats)
        cluster_df.to_csv('results/cluster_characteristics.csv', index=False)
        
        # Visualize cluster characteristics
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        metrics = ['avg_salary', 'avg_performance', 'promotion_rate', 
                  'bonus_rate', 'demotion_rate', 'size']
        
        for i, metric in enumerate(metrics):
            axes[i].bar(cluster_df['cluster_id'], cluster_df[metric])
            axes[i].set_title(f'{metric.replace("_", " ").title()} by Cluster')
            axes[i].set_xlabel('Cluster ID')
            axes[i].set_ylabel(metric.replace("_", " ").title())
            
            # Add value labels on bars
            for j, v in enumerate(cluster_df[metric]):
                axes[i].text(j, v + max(cluster_df[metric]) * 0.01, 
                           f'{v:.2f}' if metric != 'size' else f'{int(v)}', 
                           ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('results/cluster_characteristics.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Cluster analysis completed and saved to results/")

if __name__ == "__main__":
    engineer = FeatureEngineer()
    engineer.merge_features()
    engineer.analyze_features()