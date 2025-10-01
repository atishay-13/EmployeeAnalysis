"""
Enhanced Clustering Analysis with VaDE Integration
Combines VaDE deep clustering with traditional methods and dimensionality reduction
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import joblib
import logging
import warnings
import json
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

def convert_numpy_types(obj):
    """Convert numpy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

class EnhancedClusteringAnalysis:
    def __init__(self):
        self.clustering_results = {}
        self.dimensionality_reducers = {}
        self.evaluation_metrics = {}
        
    def load_data(self):
        """Load preprocessed data"""
        logger.info("Loading data for clustering analysis")
        
        try:
            self.df_original = pd.read_csv('data/employee_dataset.csv')
            self.df_scaled = pd.read_csv('data/employee_features_scaled.csv')
            
            # Try to load VaDE embeddings if available
            try:
                self.df_embeddings = pd.read_csv('data/employee_embeddings.csv')
                logger.info("VaDE embeddings loaded successfully")
            except FileNotFoundError:
                logger.warning("VaDE embeddings not found. Will generate them.")
                self.df_embeddings = None
                
        except FileNotFoundError as e:
            logger.error(f"Required data files not found: {e}")
            raise
    
    def apply_dimensionality_reduction(self):
        """Apply multiple dimensionality reduction techniques"""
        logger.info("Applying dimensionality reduction techniques")
        
        # PCA
        pca = PCA(n_components=0.95, random_state=42)  # Keep 95% variance
        X_pca = pca.fit_transform(self.df_scaled)
        
        # Further reduce to manageable size for visualization
        pca_viz = PCA(n_components=min(20, X_pca.shape[1]), random_state=42)
        X_pca_viz = pca_viz.fit_transform(X_pca)
        
        # UMAP
        umap_reducer = umap.UMAP(
            n_components=15,
            n_neighbors=30,
            min_dist=0.0,
            metric='euclidean',
            random_state=42
        )
        X_umap = umap_reducer.fit_transform(X_pca)
        
        # t-SNE (for visualization only)
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        X_tsne = tsne.fit_transform(X_pca_viz)
        
        # Store results
        self.dimensionality_reducers = {
            'pca': pca,
            'pca_viz': pca_viz,
            'umap': umap_reducer,
            'tsne': tsne
        }
        
        self.reduced_data = {
            'pca': X_pca,
            'pca_viz': X_pca_viz,
            'umap': X_umap,
            'tsne': X_tsne
        }
        
        # Save reducers
        for name, reducer in self.dimensionality_reducers.items():
            if name != 'tsne':  # Don't save t-SNE as it's not deterministic
                joblib.dump(reducer, f'models/{name}_reducer.pkl')
        
        logger.info(f"Dimensionality reduction completed:")
        logger.info(f"  Original: {self.df_scaled.shape[1]} features")
        logger.info(f"  PCA: {X_pca.shape[1]} components ({pca.explained_variance_ratio_.sum():.3f} variance)")
        logger.info(f"  UMAP: {X_umap.shape[1]} components")
        
        return self.reduced_data
    
    def perform_clustering_comparison(self):
        """Compare multiple clustering algorithms"""
        logger.info("Performing clustering comparison")
        
        # Use UMAP-reduced data for clustering
        X_cluster = self.reduced_data['umap']
        
        # Define clustering algorithms
        clustering_algorithms = {
            'KMeans_5': KMeans(n_clusters=5, random_state=42, n_init=10),
            'KMeans_6': KMeans(n_clusters=6, random_state=42, n_init=10),
            'KMeans_7': KMeans(n_clusters=7, random_state=42, n_init=10),
            'GMM_5': GaussianMixture(n_components=5, random_state=42),
            'GMM_6': GaussianMixture(n_components=6, random_state=42),
            'Hierarchical_5': AgglomerativeClustering(n_clusters=5),
            'Hierarchical_6': AgglomerativeClustering(n_clusters=6),
            'DBSCAN': DBSCAN(eps=0.5, min_samples=10)
        }
        
        # Apply clustering algorithms
        for name, algorithm in clustering_algorithms.items():
            logger.info(f"Applying {name}")
            
            try:
                if hasattr(algorithm, 'fit_predict'):
                    labels = algorithm.fit_predict(X_cluster)
                else:
                    labels = algorithm.fit(X_cluster).predict(X_cluster)
                
                # Store results
                self.clustering_results[name] = {
                    'labels': labels,
                    'algorithm': algorithm,
                    'n_clusters': len(np.unique(labels[labels >= 0]))  # Exclude noise points
                }
                
                # Calculate evaluation metrics
                if len(np.unique(labels)) > 1:
                    silhouette = silhouette_score(X_cluster, labels)
                    calinski = calinski_harabasz_score(X_cluster, labels)
                    
                    self.evaluation_metrics[name] = {
                        'silhouette_score': float(silhouette),
                        'calinski_harabasz_score': float(calinski),
                        'n_clusters': int(len(np.unique(labels[labels >= 0]))),
                        'n_noise': int(np.sum(labels == -1)) if -1 in labels else 0
                    }
                    
                    logger.info(f"  {name}: {len(np.unique(labels))} clusters, "
                              f"Silhouette: {silhouette:.3f}, "
                              f"Calinski-Harabasz: {calinski:.1f}")
                
            except Exception as e:
                logger.warning(f"Failed to apply {name}: {str(e)}")
        
        # Add VaDE results if available
        if self.df_embeddings is not None:
            vade_labels = self.df_embeddings['cluster_id'].values
            n_vade_clusters = len(np.unique(vade_labels))
            
            self.clustering_results['VaDE'] = {
                'labels': vade_labels,
                'algorithm': None,
                'n_clusters': n_vade_clusters
            }
            
            # Evaluate VaDE on UMAP space
            if n_vade_clusters > 1:
                silhouette = silhouette_score(X_cluster, vade_labels)
                calinski = calinski_harabasz_score(X_cluster, vade_labels)
                
                self.evaluation_metrics['VaDE'] = {
                    'silhouette_score': float(silhouette),
                    'calinski_harabasz_score': float(calinski),
                    'n_clusters': int(n_vade_clusters),
                    'n_noise': 0
                }
                
                logger.info(f"  VaDE: {n_vade_clusters} clusters, "
                          f"Silhouette: {silhouette:.3f}, "
                          f"Calinski-Harabasz: {calinski:.1f}")
            else:
                logger.warning(f"  VaDE: Only {n_vade_clusters} cluster found - clustering may have failed")
                self.evaluation_metrics['VaDE'] = {
                    'silhouette_score': 0.0,
                    'calinski_harabasz_score': 0.0,
                    'n_clusters': int(n_vade_clusters),
                    'n_noise': 0
                }
    
    def find_optimal_clusters(self):
        """Find optimal number of clusters using multiple methods"""
        logger.info("Finding optimal number of clusters")
        
        X_cluster = self.reduced_data['umap']
        k_range = range(2, 11)
        
        # Elbow method (KMeans)
        inertias = []
        silhouette_scores = []
        calinski_scores = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_cluster)
            
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X_cluster, labels))
            calinski_scores.append(calinski_harabasz_score(X_cluster, labels))
        
        # Find optimal k
        optimal_k_silhouette = k_range[np.argmax(silhouette_scores)]
        optimal_k_calinski = k_range[np.argmax(calinski_scores)]
        
        logger.info(f"Optimal k (Silhouette): {optimal_k_silhouette}")
        logger.info(f"Optimal k (Calinski-Harabasz): {optimal_k_calinski}")
        
        # Plot optimization results
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Elbow curve
        axes[0].plot(k_range, inertias, 'bo-')
        axes[0].set_xlabel('Number of Clusters (k)')
        axes[0].set_ylabel('Inertia')
        axes[0].set_title('Elbow Method')
        axes[0].grid(True)
        
        # Silhouette scores
        axes[1].plot(k_range, silhouette_scores, 'ro-')
        axes[1].axvline(x=optimal_k_silhouette, color='r', linestyle='--', alpha=0.7)
        axes[1].set_xlabel('Number of Clusters (k)')
        axes[1].set_ylabel('Silhouette Score')
        axes[1].set_title('Silhouette Analysis')
        axes[1].grid(True)
        
        # Calinski-Harabasz scores
        axes[2].plot(k_range, calinski_scores, 'go-')
        axes[2].axvline(x=optimal_k_calinski, color='g', linestyle='--', alpha=0.7)
        axes[2].set_xlabel('Number of Clusters (k)')
        axes[2].set_ylabel('Calinski-Harabasz Score')
        axes[2].set_title('Calinski-Harabasz Analysis')
        axes[2].grid(True)
        
        plt.tight_layout()
        plt.savefig('results/optimal_clusters_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return optimal_k_silhouette, optimal_k_calinski
    
    def visualize_clustering_results(self):
        """Create comprehensive clustering visualizations"""
        logger.info("Creating clustering visualizations")
        
        # Get 2D representations for visualization
        X_tsne = self.reduced_data['tsne']
        X_umap_2d = umap.UMAP(n_components=2, random_state=42).fit_transform(self.reduced_data['umap'])
        
        # Select best clustering methods for visualization
        methods_to_plot = ['KMeans_6', 'GMM_6', 'Hierarchical_6']
        if 'VaDE' in self.clustering_results:
            methods_to_plot.append('VaDE')
        
        # Create comparison plot
        fig, axes = plt.subplots(2, len(methods_to_plot), figsize=(5*len(methods_to_plot), 10))
        if len(methods_to_plot) == 1:
            axes = axes.reshape(-1, 1)
        
        for i, method in enumerate(methods_to_plot):
            if method in self.clustering_results:
                labels = self.clustering_results[method]['labels']
                
                # t-SNE plot
                scatter = axes[0, i].scatter(X_tsne[:, 0], X_tsne[:, 1], 
                                          c=labels, cmap='tab10', alpha=0.7, s=20)
                axes[0, i].set_title(f'{method} (t-SNE)')
                axes[0, i].set_xlabel('t-SNE 1')
                axes[0, i].set_ylabel('t-SNE 2')
                
                # UMAP plot
                scatter = axes[1, i].scatter(X_umap_2d[:, 0], X_umap_2d[:, 1], 
                                          c=labels, cmap='tab10', alpha=0.7, s=20)
                axes[1, i].set_title(f'{method} (UMAP)')
                axes[1, i].set_xlabel('UMAP 1')
                axes[1, i].set_ylabel('UMAP 2')
                
                # Add metrics as text
                if method in self.evaluation_metrics:
                    metrics = self.evaluation_metrics[method]
                    axes[0, i].text(0.02, 0.98, 
                                  f"Silhouette: {metrics['silhouette_score']:.3f}\n"
                                  f"Clusters: {metrics['n_clusters']}", 
                                  transform=axes[0, i].transAxes, 
                                  verticalalignment='top',
                                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('results/clustering_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create evaluation metrics comparison
        self._plot_evaluation_metrics()
    
    def _plot_evaluation_metrics(self):
        """Plot evaluation metrics comparison"""
        if not self.evaluation_metrics:
            return
        
        methods = list(self.evaluation_metrics.keys())
        silhouette_scores = [self.evaluation_metrics[m]['silhouette_score'] for m in methods]
        calinski_scores = [self.evaluation_metrics[m]['calinski_harabasz_score'] for m in methods]
        n_clusters = [self.evaluation_metrics[m]['n_clusters'] for m in methods]
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Silhouette scores
        bars1 = axes[0].bar(methods, silhouette_scores, color='skyblue', alpha=0.7)
        axes[0].set_title('Silhouette Score Comparison')
        axes[0].set_ylabel('Silhouette Score')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, score in zip(bars1, silhouette_scores):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{score:.3f}', ha='center', va='bottom')
        
        # Calinski-Harabasz scores
        bars2 = axes[1].bar(methods, calinski_scores, color='lightcoral', alpha=0.7)
        axes[1].set_title('Calinski-Harabasz Score Comparison')
        axes[1].set_ylabel('Calinski-Harabasz Score')
        axes[1].tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, score in zip(bars2, calinski_scores):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(calinski_scores)*0.01,
                        f'{score:.0f}', ha='center', va='bottom')
        
        # Number of clusters
        bars3 = axes[2].bar(methods, n_clusters, color='lightgreen', alpha=0.7)
        axes[2].set_title('Number of Clusters')
        axes[2].set_ylabel('Number of Clusters')
        axes[2].tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, n in zip(bars3, n_clusters):
            axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        f'{n}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('results/clustering_metrics_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def analyze_cluster_business_value(self):
        """Analyze clusters from business perspective"""
        logger.info("Analyzing cluster business value")
        
        # Use the best performing clustering method
        best_method = max(self.evaluation_metrics.keys(), 
                         key=lambda x: self.evaluation_metrics[x]['silhouette_score'])
        
        logger.info(f"Using {best_method} for business analysis")
        
        best_labels = self.clustering_results[best_method]['labels']
        
        # Create enriched dataframe with cluster labels
        df_analysis = self.df_original.copy()
        df_analysis['cluster_id'] = best_labels
        
        # Calculate cluster characteristics
        cluster_stats = []
        
        for cluster_id in sorted(np.unique(best_labels)):
            if cluster_id >= 0:  # Exclude noise points
                cluster_data = df_analysis[df_analysis['cluster_id'] == cluster_id]
                
                stats = {
                    'cluster_id': int(cluster_id),
                    'size': int(len(cluster_data)),
                    'size_percentage': float(len(cluster_data) / len(df_analysis) * 100),
                    'avg_age': float(cluster_data['age'].mean()),
                    'avg_salary': float(cluster_data['salary'].mean()),
                    'avg_performance': float(cluster_data['performance_score'].mean()),
                    'avg_years_company': float(cluster_data['years_at_company'].mean()),
                    'promotion_rate': float(cluster_data['promotion'].mean() * 100),
                    'bonus_rate': float(cluster_data['bonus'].mean() * 100),
                    'demotion_rate': float(cluster_data['demotion'].mean() * 100),
                    'top_department': str(cluster_data['department'].mode().iloc[0] if not cluster_data['department'].mode().empty else 'Unknown'),
                    'avg_training_hours': float(cluster_data['training_hours_completed'].mean()),
                    'avg_client_satisfaction': float(cluster_data['client_satisfaction_score'].mean()),
                    'avg_error_rate': float(cluster_data['error_defect_rate'].mean())
                }
                
                cluster_stats.append(stats)
        
        cluster_df = pd.DataFrame(cluster_stats)
        cluster_df.to_csv('results/enhanced_cluster_characteristics.csv', index=False)
        
        # Create business value visualization
        self._visualize_business_clusters(cluster_df)
        
        # Generate cluster insights
        self._generate_cluster_insights(cluster_df)
        
        return cluster_df
    
    def _visualize_business_clusters(self, cluster_df):
        """Create business-focused cluster visualizations"""
        fig, axes = plt.subplots(3, 3, figsize=(20, 15))
        axes = axes.ravel()
        
        metrics = [
            ('size', 'Cluster Size'),
            ('avg_salary', 'Average Salary (₹)'),
            ('avg_performance', 'Average Performance Score'),
            ('promotion_rate', 'Promotion Rate (%)'),
            ('bonus_rate', 'Bonus Rate (%)'),
            ('demotion_rate', 'Demotion Rate (%)'),
            ('avg_training_hours', 'Average Training Hours'),
            ('avg_client_satisfaction', 'Average Client Satisfaction'),
            ('avg_error_rate', 'Average Error Rate')
        ]
        
        for i, (metric, title) in enumerate(metrics):
            bars = axes[i].bar(cluster_df['cluster_id'], cluster_df[metric], 
                              color=plt.cm.Set3(cluster_df['cluster_id']))
            axes[i].set_title(title)
            axes[i].set_xlabel('Cluster ID')
            axes[i].set_ylabel(title)
            
            # Add value labels
            for bar, value in zip(bars, cluster_df[metric]):
                if metric == 'avg_salary':
                    label = f'₹{value:,.0f}'
                elif 'rate' in metric:
                    label = f'{value:.1f}%'
                elif metric == 'size':
                    label = f'{int(value)}'
                else:
                    label = f'{value:.2f}'
                
                axes[i].text(bar.get_x() + bar.get_width()/2, 
                           bar.get_height() + max(cluster_df[metric]) * 0.01,
                           label, ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig('results/business_cluster_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _generate_cluster_insights(self, cluster_df):
        """Generate actionable business insights from clusters"""
        insights = []
        
        for _, cluster in cluster_df.iterrows():
            cluster_id = int(cluster['cluster_id'])
            
            # Determine cluster archetype
            if cluster['avg_performance'] > 4.0 and cluster['promotion_rate'] > 20:
                archetype = "High Performers"
                recommendation = "Retain with competitive packages, leadership development"
            elif cluster['avg_performance'] < 2.5 and cluster['demotion_rate'] > 5:
                archetype = "At-Risk Employees"
                recommendation = "Performance improvement plans, additional training"
            elif cluster['avg_years_company'] < 2 and cluster['avg_training_hours'] > 30:
                archetype = "New Joiners"
                recommendation = "Mentorship programs, career path guidance"
            elif cluster['avg_years_company'] > 8 and cluster['promotion_rate'] < 10:
                archetype = "Senior Steady Workers"
                recommendation = "Recognition programs, lateral growth opportunities"
            elif cluster['bonus_rate'] > 40:
                archetype = "Top Contributors"
                recommendation = "Succession planning, stretch assignments"
            else:
                archetype = "Core Workforce"
                recommendation = "Standard development programs, regular feedback"
            
            insight = {
                'cluster_id': int(cluster_id),
                'archetype': archetype,
                'size': int(cluster['size']),
                'key_metrics': {
                    'performance': f"{float(cluster['avg_performance']):.2f}",
                    'promotion_rate': f"{float(cluster['promotion_rate']):.1f}%",
                    'salary': f"₹{float(cluster['avg_salary']):,.0f}"
                },
                'recommendation': recommendation
            }
            
            insights.append(insight)
        
        # Save insights (convert numpy types)
        insights_serializable = convert_numpy_types(insights)
        with open('results/cluster_business_insights.json', 'w') as f:
            json.dump(insights_serializable, f, indent=2)
        
        logger.info("Business insights generated and saved to results/cluster_business_insights.json")
        
        return insights
    
    def save_best_clustering_model(self):
        """Save the best performing clustering model"""
        if not self.evaluation_metrics:
            logger.warning("No clustering results to save")
            return
        
        # Find best method based on silhouette score
        best_method = max(self.evaluation_metrics.keys(), 
                         key=lambda x: self.evaluation_metrics[x]['silhouette_score'])
        
        best_algorithm = self.clustering_results[best_method]['algorithm']
        best_labels = self.clustering_results[best_method]['labels']
        
        # Save the model if it's not VaDE (VaDE is already saved)
        if best_method != 'VaDE' and best_algorithm is not None:
            joblib.dump(best_algorithm, 'models/best_clustering_model.pkl')
            
            # Save metadata (convert numpy types to native Python types)
            metadata = {
                'method': best_method,
                'n_clusters': int(self.evaluation_metrics[best_method]['n_clusters']),
                'silhouette_score': float(self.evaluation_metrics[best_method]['silhouette_score']),
                'calinski_harabasz_score': float(self.evaluation_metrics[best_method]['calinski_harabasz_score'])
            }
            
            with open('models/best_clustering_metadata.json', 'w') as f:
                metadata_serializable = convert_numpy_types(metadata)
                json.dump(metadata_serializable, f, indent=2)
        
        # Save cluster assignments
        cluster_assignments = pd.DataFrame({
            'employee_id': self.df_original['employee_id'],
            'cluster_id': best_labels,
            'method': best_method
        })
        cluster_assignments.to_csv('data/final_cluster_assignments.csv', index=False)
        
        logger.info(f"Best clustering method: {best_method}")
        logger.info(f"Silhouette score: {self.evaluation_metrics[best_method]['silhouette_score']:.3f}")
        logger.info("Best clustering model and assignments saved")

def run_enhanced_clustering_analysis():
    """Run the complete enhanced clustering analysis"""
    logger.info("Starting enhanced clustering analysis")
    
    analyzer = EnhancedClusteringAnalysis()
    
    # Load data
    analyzer.load_data()
    
    # Apply dimensionality reduction
    analyzer.apply_dimensionality_reduction()
    
    # Find optimal number of clusters
    analyzer.find_optimal_clusters()
    
    # Perform clustering comparison
    analyzer.perform_clustering_comparison()
    
    # Visualize results
    analyzer.visualize_clustering_results()
    
    # Business analysis
    analyzer.analyze_cluster_business_value()
    
    # Save best model
    analyzer.save_best_clustering_model()
    
    logger.info("Enhanced clustering analysis completed")

if __name__ == "__main__":
    run_enhanced_clustering_analysis()