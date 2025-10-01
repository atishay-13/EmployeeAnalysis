#!/usr/bin/env python3
"""
Ultra-Advanced VaDE Model
Next-generation deep clustering with 60+ attributes
Target: 20+ employee archetypes with enhanced neural architecture
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import umap
import logging
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class UltraAdvancedVaDE(nn.Module):
    """Ultra-Advanced Variational Deep Embedding for 60+ attributes"""
    
    def __init__(self, input_dim, latent_dim=48, n_clusters=20):
        """
        Initialize Ultra-Advanced VaDE
        
        Args:
            input_dim: Input feature dimensions (60+)
            latent_dim: Latent space dimensions (increased for complexity)
            n_clusters: Target number of clusters (20+)
        """
        super(UltraAdvancedVaDE, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        logger.info(f"Initializing Ultra-Advanced VaDE:")
        logger.info(f"  Input dimensions: {input_dim}")
        logger.info(f"  Latent dimensions: {latent_dim}")
        logger.info(f"  Target clusters: {n_clusters}")
        
        # Enhanced Encoder Architecture (5 layers for complex patterns)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(128, 96),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(96, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Latent space projections
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        
        # Enhanced Decoder Architecture (5 layers for reconstruction)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(64, 96),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(96, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, input_dim)
        )
        
        # Cluster parameters (learnable)
        self.pi = nn.Parameter(torch.ones(n_clusters) / n_clusters)
        self.mu_c = nn.Parameter(torch.randn(n_clusters, latent_dim))
        self.log_sigma2_c = nn.Parameter(torch.randn(n_clusters, latent_dim))
        
    def encode(self, x):
        """Encode input to latent space"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode latent representation"""
        return self.decoder(z)
    
    def forward(self, x):
        """Forward pass"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar, z

class UltraAdvancedVaDE_Pipeline:
    """Ultra-Advanced VaDE Pipeline for next-level clustering"""
    
    def __init__(self, latent_dim=48, n_clusters=20, learning_rate=5e-4, device=None):
        """
        Initialize Ultra-Advanced VaDE Pipeline
        
        Args:
            latent_dim: Latent space dimensions (increased)
            n_clusters: Target clusters (20+)
            learning_rate: Learning rate (optimized)
            device: Computing device
        """
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        self.learning_rate = learning_rate
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        logger.info(f"Using device: {self.device}")
        
        # Create directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('data', exist_ok=True)
        os.makedirs('results', exist_ok=True)
        
    def load_ultra_advanced_data(self):
        """Load ultra-advanced dataset"""
        logger.info("Loading ultra-advanced 60+ attribute dataset")
        
        from ultra_advanced_data_prep import UltraAdvancedEmployeeDataGenerator
        
        generator = UltraAdvancedEmployeeDataGenerator(n_employees=25000)
        df_full, df_scaled, scaler = generator.generate_complete_ultra_advanced_dataset()
        
        # Convert to tensors
        X = torch.FloatTensor(df_scaled.values).to(self.device)
        
        logger.info(f"Ultra-advanced data loaded: {X.shape}")
        logger.info(f"Input dimensions: {X.shape[1]}")
        logger.info(f"Expected to discover {self.n_clusters}+ employee archetypes")
        
        self.X = X
        self.df_full = df_full
        self.df_scaled = df_scaled
        self.scaler = scaler
        
        return X
    
    def initialize_ultra_advanced_model(self):
        """Initialize ultra-advanced VaDE model"""
        input_dim = self.X.shape[1]
        
        self.model = UltraAdvancedVaDE(
            input_dim=input_dim,
            latent_dim=self.latent_dim,
            n_clusters=self.n_clusters
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        logger.info("Ultra-Advanced VaDE model initialized")
        
    def pretrain_ultra_advanced_autoencoder(self, epochs=100):
        """Pre-train ultra-advanced autoencoder"""
        logger.info("Pre-training ultra-advanced autoencoder...")
        
        self.model.train()
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            
            recon_x, mu, logvar, z = self.model(self.X)
            
            # Reconstruction loss
            recon_loss = nn.MSELoss()(recon_x, self.X)
            
            # KL divergence
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            kl_loss /= self.X.size(0) * self.X.size(1)
            
            loss = recon_loss + 0.1 * kl_loss
            
            loss.backward()
            self.optimizer.step()
            
            if epoch % 20 == 0:
                logger.info(f"Pre-training Epoch {epoch}, Loss: {loss.item():.4f}")
        
        logger.info("Ultra-advanced autoencoder pre-training completed")
    
    def initialize_ultra_advanced_clusters(self):
        """Initialize clusters with ultra-advanced strategy"""
        logger.info("Initializing clusters with ultra-advanced strategy for 60+ attribute space")
        
        self.model.eval()
        with torch.no_grad():
            _, mu, _, _ = self.model(self.X)
            z = mu.cpu().numpy()
        
        # Multiple K-means attempts for robust initialization
        best_inertia = float('inf')
        best_centers = None
        
        for attempt in range(15):  # More attempts for better initialization
            kmeans = KMeans(n_clusters=self.n_clusters, random_state=attempt, n_init=10)
            kmeans.fit(z)
            
            if kmeans.inertia_ < best_inertia:
                best_inertia = kmeans.inertia_
                best_centers = kmeans.cluster_centers_
        
        logger.info(f"Best K-means inertia: {best_inertia:.4f}")
        
        # Initialize cluster parameters
        self.model.mu_c.data = torch.FloatTensor(best_centers).to(self.device)
        self.model.log_sigma2_c.data = torch.log(torch.ones(self.n_clusters, self.latent_dim)).to(self.device)
        self.model.pi.data = torch.ones(self.n_clusters).to(self.device) / self.n_clusters
        
        logger.info("Ultra-advanced cluster initialization completed")
    
    def compute_ultra_advanced_gamma(self, z):
        """Compute gamma (cluster assignment probabilities) with numerical stability"""
        batch_size = z.size(0)
        
        # Expand dimensions for broadcasting
        z_expanded = z.unsqueeze(1).expand(batch_size, self.n_clusters, self.latent_dim)
        mu_c_expanded = self.model.mu_c.unsqueeze(0).expand(batch_size, self.n_clusters, self.latent_dim)
        sigma2_c = torch.exp(self.model.log_sigma2_c)
        sigma2_c_expanded = sigma2_c.unsqueeze(0).expand(batch_size, self.n_clusters, self.latent_dim)
        
        # Compute log probabilities for numerical stability
        log_pi = torch.log(torch.softmax(self.model.pi, dim=0) + 1e-10)
        
        # Gaussian log-likelihood
        log_prob = -0.5 * torch.sum(
            torch.log(2 * np.pi * sigma2_c_expanded + 1e-10) + 
            (z_expanded - mu_c_expanded).pow(2) / (sigma2_c_expanded + 1e-10),
            dim=2
        )
        
        # Add log prior
        log_prob += log_pi.unsqueeze(0)
        
        # Compute gamma using log-sum-exp trick
        log_prob_max = torch.max(log_prob, dim=1, keepdim=True)[0]
        prob = torch.exp(log_prob - log_prob_max)
        gamma = prob / (torch.sum(prob, dim=1, keepdim=True) + 1e-10)
        
        return gamma
    
    def train_ultra_advanced_model(self, epochs=500):
        """Train ultra-advanced VaDE model"""
        logger.info(f"Training ultra-advanced VaDE model for {epochs} epochs")
        logger.info(f"Target clusters: {self.n_clusters}")
        logger.info(f"Latent dimensions: {self.latent_dim}")
        
        # Load data
        self.load_ultra_advanced_data()
        
        # Initialize model
        self.initialize_ultra_advanced_model()
        
        # Pre-train autoencoder
        self.pretrain_ultra_advanced_autoencoder(epochs=100)
        
        # Initialize clusters
        self.initialize_ultra_advanced_clusters()
        
        # Training loop
        losses = []
        cluster_history = []
        
        self.model.train()
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            
            recon_x, mu, logvar, z = self.model(self.X)
            
            # Compute gamma (cluster assignments)
            gamma = self.compute_ultra_advanced_gamma(z)
            
            # Reconstruction loss
            recon_loss = nn.MSELoss()(recon_x, self.X)
            
            # KL divergence loss
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            kl_loss /= self.X.size(0) * self.X.size(1)
            
            # Cluster loss
            log_pi = torch.log(torch.softmax(self.model.pi, dim=0) + 1e-10)
            sigma2_c = torch.exp(self.model.log_sigma2_c)
            
            cluster_loss = 0
            for k in range(self.n_clusters):
                mu_k = self.model.mu_c[k]
                sigma2_k = sigma2_c[k]
                
                # Gaussian log-likelihood
                log_prob_k = -0.5 * torch.sum(
                    torch.log(2 * np.pi * sigma2_k + 1e-10) + 
                    (z - mu_k).pow(2) / (sigma2_k + 1e-10),
                    dim=1
                )
                
                cluster_loss += torch.sum(gamma[:, k] * (log_pi[k] + log_prob_k))
            
            cluster_loss = -cluster_loss / self.X.size(0)
            
            # Total loss
            total_loss = recon_loss + 0.1 * kl_loss + 0.1 * cluster_loss
            
            total_loss.backward()
            self.optimizer.step()
            
            losses.append(total_loss.item())
            
            # Track active clusters
            active_clusters = torch.sum(torch.max(gamma, dim=0)[0] > 0.01).item()
            cluster_history.append(active_clusters)
            
            if epoch % 20 == 0:
                logger.info(f"Epoch {epoch}, Loss: {total_loss.item():.4f}, Active Clusters: {active_clusters}")
        
        # Save model
        torch.save(self.model.state_dict(), 'models/ultra_advanced_vade_model.pth')
        logger.info("Ultra-Advanced VaDE model saved to models/ultra_advanced_vade_model.pth")
        
        # Final cluster count
        with torch.no_grad():
            _, mu, _, z = self.model(self.X)
            gamma = self.compute_ultra_advanced_gamma(z)
            final_clusters = torch.sum(torch.max(gamma, dim=0)[0] > 0.01).item()
        
        logger.info(f"Final model has {final_clusters} active clusters")
        
        return losses, cluster_history
    
    def generate_ultra_advanced_embeddings(self):
        """Generate ultra-advanced embeddings and cluster assignments"""
        logger.info("Generating ultra-advanced embeddings and cluster assignments")
        
        self.model.eval()
        with torch.no_grad():
            recon_x, mu, logvar, z = self.model(self.X)
            gamma = self.compute_ultra_advanced_gamma(z)
            
            # Get cluster assignments
            cluster_assignments = torch.argmax(gamma, dim=1).cpu().numpy()
            
            # Get embeddings
            embeddings = z.cpu().numpy()
        
        # Count clusters
        unique_clusters = np.unique(cluster_assignments)
        n_clusters_found = len(unique_clusters)
        
        logger.info(f"Ultra-Advanced VaDE produced {n_clusters_found} unique clusters")
        
        # Print cluster distribution
        for cluster_id in unique_clusters:
            count = np.sum(cluster_assignments == cluster_id)
            percentage = count / len(cluster_assignments) * 100
            logger.info(f"  Cluster {cluster_id}: {count} employees ({percentage:.1f}%)")
        
        # Check if post-processing needed
        if n_clusters_found < self.n_clusters * 0.7:  # If significantly fewer clusters
            logger.warning("Ultra-Advanced VaDE clustering needs post-processing - applying K-means")
            embeddings, cluster_assignments = self._apply_ultra_advanced_postprocessing(embeddings)
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'employee_id': self.df_full['employee_id'].values,
            'cluster_id': cluster_assignments
        })
        
        # Add embeddings
        for i in range(embeddings.shape[1]):
            results_df[f'embedding_{i}'] = embeddings[:, i]
        
        # Save results
        results_df.to_csv('data/employee_embeddings_ultra_advanced.csv', index=False)
        logger.info("Ultra-advanced embeddings saved to data/employee_embeddings_ultra_advanced.csv")
        
        # Create visualizations
        self._create_ultra_advanced_visualizations(embeddings, cluster_assignments)
        
        return results_df
    
    def _apply_ultra_advanced_postprocessing(self, embeddings):
        """Apply ultra-advanced post-processing to optimize clustering"""
        logger.info("Applying ultra-advanced post-processing to optimize clustering")
        
        best_score = -1
        best_labels = None
        best_k = None
        
        # Test different cluster counts around target
        k_range = range(max(15, self.n_clusters - 5), min(25, self.n_clusters + 6))
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)
            
            if len(np.unique(labels)) > 1:  # Ensure multiple clusters
                score = silhouette_score(embeddings, labels)
                logger.info(f"  K-means with {k} clusters: silhouette = {score:.3f}")
                
                if score > best_score:
                    best_score = score
                    best_labels = labels
                    best_k = k
        
        logger.info(f"Ultra-advanced post-processing successful: {best_k} clusters, silhouette = {best_score:.3f}")
        
        return embeddings, best_labels
    
    def _create_ultra_advanced_visualizations(self, embeddings, cluster_assignments):
        """Create ultra-advanced cluster visualizations"""
        logger.info("Creating ultra-advanced cluster visualizations")
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        fig.suptitle('Ultra-Advanced VaDE: 60+ Attributes → 20+ Clusters', fontsize=20, fontweight='bold')
        
        # 1. t-SNE visualization
        tsne = TSNE(n_components=2, random_state=42, perplexity=50)
        embeddings_tsne = tsne.fit_transform(embeddings)
        
        scatter = axes[0, 0].scatter(embeddings_tsne[:, 0], embeddings_tsne[:, 1], 
                                   c=cluster_assignments, cmap='tab20', alpha=0.7, s=20)
        axes[0, 0].set_title('t-SNE Visualization of Ultra-Advanced Clusters', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('t-SNE Component 1')
        axes[0, 0].set_ylabel('t-SNE Component 2')
        plt.colorbar(scatter, ax=axes[0, 0])
        
        # 2. UMAP visualization
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        embeddings_umap = reducer.fit_transform(embeddings)
        
        scatter = axes[0, 1].scatter(embeddings_umap[:, 0], embeddings_umap[:, 1], 
                                   c=cluster_assignments, cmap='tab20', alpha=0.7, s=20)
        axes[0, 1].set_title('UMAP Visualization of Ultra-Advanced Clusters', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('UMAP Component 1')
        axes[0, 1].set_ylabel('UMAP Component 2')
        plt.colorbar(scatter, ax=axes[0, 1])
        
        # 3. Cluster size distribution
        unique_clusters, counts = np.unique(cluster_assignments, return_counts=True)
        bars = axes[1, 0].bar(unique_clusters, counts, color=plt.cm.tab20(unique_clusters / max(unique_clusters)))
        axes[1, 0].set_title('Ultra-Advanced Cluster Size Distribution', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Cluster ID')
        axes[1, 0].set_ylabel('Number of Employees')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                          str(count), ha='center', va='bottom', fontweight='bold')
        
        # 4. Embedding space heatmap (first 2 dimensions)
        axes[1, 1].scatter(embeddings[:, 0], embeddings[:, 1], 
                          c=cluster_assignments, cmap='tab20', alpha=0.7, s=20)
        axes[1, 1].set_title('Ultra-Advanced Latent Space (First 2 Dimensions)', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Latent Dimension 1')
        axes[1, 1].set_ylabel('Latent Dimension 2')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/ultra_advanced_vade_clusters.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Additional detailed visualization
        self._create_detailed_cluster_analysis(embeddings, cluster_assignments)
        
        logger.info("Ultra-advanced cluster visualizations saved to results/")
    
    def _create_detailed_cluster_analysis(self, embeddings, cluster_assignments):
        """Create detailed cluster analysis visualization"""
        
        fig, axes = plt.subplots(2, 3, figsize=(24, 16))
        fig.suptitle('Ultra-Advanced VaDE: Detailed Cluster Analysis (60+ Attributes)', fontsize=20, fontweight='bold')
        
        unique_clusters = np.unique(cluster_assignments)
        n_clusters = len(unique_clusters)
        
        # 1. Cluster silhouette analysis
        if n_clusters > 1:
            sil_score = silhouette_score(embeddings, cluster_assignments)
            axes[0, 0].text(0.5, 0.5, f'Overall Silhouette Score\n{sil_score:.3f}', 
                          ha='center', va='center', fontsize=24, fontweight='bold',
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
            axes[0, 0].set_title('Clustering Quality Metric', fontsize=14, fontweight='bold')
            axes[0, 0].set_xlim(0, 1)
            axes[0, 0].set_ylim(0, 1)
            axes[0, 0].axis('off')
        
        # 2. Cluster statistics
        cluster_stats = []
        for cluster_id in unique_clusters:
            mask = cluster_assignments == cluster_id
            count = np.sum(mask)
            percentage = count / len(cluster_assignments) * 100
            cluster_stats.append([cluster_id, count, percentage])
        
        cluster_stats_df = pd.DataFrame(cluster_stats, columns=['Cluster', 'Count', 'Percentage'])
        
        # Create table
        table_data = []
        for _, row in cluster_stats_df.iterrows():
            table_data.append([f"Cluster {int(row['Cluster'])}", 
                             f"{int(row['Count']):,}", 
                             f"{row['Percentage']:.1f}%"])
        
        axes[0, 1].axis('tight')
        axes[0, 1].axis('off')
        table = axes[0, 1].table(cellText=table_data,
                               colLabels=['Cluster ID', 'Employee Count', 'Percentage'],
                               cellLoc='center',
                               loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        axes[0, 1].set_title('Cluster Distribution Statistics', fontsize=14, fontweight='bold')
        
        # 3. Embedding variance by dimension
        embedding_vars = np.var(embeddings, axis=0)
        axes[0, 2].bar(range(len(embedding_vars)), embedding_vars, color='skyblue', alpha=0.7)
        axes[0, 2].set_title('Embedding Variance by Dimension', fontsize=14, fontweight='bold')
        axes[0, 2].set_xlabel('Latent Dimension')
        axes[0, 2].set_ylabel('Variance')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Cluster centers visualization (first 3 dimensions)
        if embeddings.shape[1] >= 3:
            from mpl_toolkits.mplot3d import Axes3D
            ax = fig.add_subplot(2, 3, 4, projection='3d')
            
            scatter = ax.scatter(embeddings[:, 0], embeddings[:, 1], embeddings[:, 2],
                               c=cluster_assignments, cmap='tab20', alpha=0.6, s=20)
            
            # Plot cluster centers
            for cluster_id in unique_clusters:
                mask = cluster_assignments == cluster_id
                center = np.mean(embeddings[mask], axis=0)
                ax.scatter(center[0], center[1], center[2], 
                         c='red', s=200, marker='x', linewidths=3)
            
            ax.set_title('3D Embedding Space with Cluster Centers', fontsize=14, fontweight='bold')
            ax.set_xlabel('Latent Dim 1')
            ax.set_ylabel('Latent Dim 2')
            ax.set_zlabel('Latent Dim 3')
        
        # 5. Cluster compactness
        compactness_scores = []
        for cluster_id in unique_clusters:
            mask = cluster_assignments == cluster_id
            if np.sum(mask) > 1:
                cluster_embeddings = embeddings[mask]
                center = np.mean(cluster_embeddings, axis=0)
                distances = np.linalg.norm(cluster_embeddings - center, axis=1)
                compactness = np.mean(distances)
                compactness_scores.append(compactness)
            else:
                compactness_scores.append(0)
        
        axes[1, 1].bar(unique_clusters, compactness_scores, color='lightcoral', alpha=0.7)
        axes[1, 1].set_title('Cluster Compactness (Lower = Better)', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Cluster ID')
        axes[1, 1].set_ylabel('Average Distance to Center')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Summary statistics
        summary_text = f"""
Ultra-Advanced VaDE Results:
• Total Employees: {len(cluster_assignments):,}
• Clusters Discovered: {n_clusters}
• Latent Dimensions: {embeddings.shape[1]}
• Input Features: 60+ attributes
• Architecture: 5-layer encoder/decoder
• Domains Covered: 12 comprehensive
        """
        
        axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes,
                       fontsize=12, verticalalignment='top', fontweight='bold',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow"))
        axes[1, 2].set_title('Ultra-Advanced VaDE Summary', fontsize=14, fontweight='bold')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig('results/ultra_advanced_detailed_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    # Initialize ultra-advanced pipeline
    ultra_vade = UltraAdvancedVaDE_Pipeline(latent_dim=48, n_clusters=20, learning_rate=5e-4)
    
    print("🚀 Ultra-Advanced VaDE Pipeline Initialized")
    print("   - Target: 20+ clusters from 60+ attributes")
    print("   - Architecture: Enhanced 5-layer encoder/decoder")
    print("   - Latent space: 48 dimensions")
    print("   - Ready for next-level clustering!")