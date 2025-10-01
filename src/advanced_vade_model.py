"""
Advanced VaDE Model for 46-Attribute Employee Clustering
Next-level deep learning clustering with comprehensive employee profiling
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import umap
import logging

logger = logging.getLogger(__name__)

class AdvancedVaDEModel(nn.Module):
    """Advanced VaDE model for 46-attribute clustering"""
    
    def __init__(self, input_dim=46, latent_dim=32, n_clusters=15):
        super(AdvancedVaDEModel, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # Advanced encoder architecture for 46 features
        self.encoder = nn.Sequential(
            # First layer: 46 -> 128
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            # Second layer: 128 -> 96
            nn.Linear(128, 96),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            # Third layer: 96 -> 64
            nn.Linear(96, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            # Fourth layer: 64 -> 48
            nn.Linear(64, 48),
            nn.BatchNorm1d(48),
            nn.ReLU()
        )
        
        # Latent space mappings
        self.fc_mu = nn.Linear(48, latent_dim)
        self.fc_logvar = nn.Linear(48, latent_dim)
        
        # Advanced decoder architecture
        self.decoder = nn.Sequential(
            # First layer: latent_dim -> 48
            nn.Linear(latent_dim, 48),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            # Second layer: 48 -> 64
            nn.Linear(48, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            # Third layer: 64 -> 96
            nn.Linear(64, 96),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            # Fourth layer: 96 -> 128
            nn.Linear(96, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            
            # Output layer: 128 -> input_dim
            nn.Linear(128, input_dim)
        )
        
        # Cluster parameters - enhanced initialization
        self.pi = nn.Parameter(torch.ones(n_clusters) / n_clusters)
        self.mu_c = nn.Parameter(torch.randn(n_clusters, latent_dim) * 2)
        self.logvar_c = nn.Parameter(torch.randn(n_clusters, latent_dim) * 0.5)
        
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

class AdvancedVaDETrainer:
    """Advanced VaDE trainer for 46-attribute clustering"""
    
    def __init__(self, n_clusters=15, latent_dim=32, learning_rate=1e-3):
        self.n_clusters = n_clusters
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
    def load_advanced_data(self):
        """Load 46-attribute dataset"""
        logger.info("Loading advanced 46-attribute dataset")
        
        # Load original and scaled data
        self.df = pd.read_csv('data/employee_dataset_advanced.csv')
        df_scaled = pd.read_csv('data/employee_features_scaled_advanced.csv')
        
        # Convert to tensor
        self.X_tensor = torch.FloatTensor(df_scaled.values).to(self.device)
        self.input_dim = df_scaled.shape[1]
        
        logger.info(f"Advanced data loaded: {self.X_tensor.shape}")
        logger.info(f"Input dimensions: {self.input_dim}")
        logger.info(f"Expected to discover {self.n_clusters}+ employee archetypes")
        
        # Verify we have 46 features
        assert self.input_dim == 46, f"Expected 46 features, got {self.input_dim}"
        
    def train_advanced_model(self, epochs=400, batch_size=256):
        """Train advanced VaDE model with extended epochs for complexity"""
        logger.info(f"Training advanced VaDE model for {epochs} epochs")
        logger.info(f"Target clusters: {self.n_clusters}")
        logger.info(f"Latent dimensions: {self.latent_dim}")
        
        # Initialize model
        self.model = AdvancedVaDEModel(
            input_dim=self.input_dim,
            latent_dim=self.latent_dim,
            n_clusters=self.n_clusters
        ).to(self.device)
        
        # Initialize clusters with advanced strategy
        self._initialize_advanced_clusters()
        
        # Setup training
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.8)
        
        dataset = TensorDataset(self.X_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training loop with advanced monitoring
        losses = []
        cluster_history = []
        
        for epoch in range(epochs):
            epoch_loss = 0
            self.model.train()
            
            for batch_idx, (data,) in enumerate(dataloader):
                data = data.to(self.device)
                optimizer.zero_grad()
                
                # Forward pass
                recon_batch, mu, logvar, z = self.model(data)
                
                # Compute VaDE loss
                loss = self._compute_advanced_vade_loss(data, recon_batch, mu, logvar, z)
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            scheduler.step(avg_loss)
            
            # Monitor active clusters
            if epoch % 20 == 0:
                active_clusters = self._count_active_clusters()
                cluster_history.append(active_clusters)
                logger.info(f"Epoch {epoch}, Loss: {avg_loss:.4f}, Active Clusters: {active_clusters}")
        
        # Save model
        torch.save(self.model.state_dict(), 'models/advanced_vade_model.pth')
        logger.info("Advanced VaDE model saved to models/advanced_vade_model.pth")
        
        # Final cluster analysis
        final_clusters = self._count_active_clusters()
        logger.info(f"Final model has {final_clusters} active clusters")
        
        return losses, cluster_history
    
    def _initialize_advanced_clusters(self):
        """Advanced cluster initialization for 46-attribute space"""
        logger.info("Initializing clusters with advanced strategy for 46-attribute space")
        
        # Pre-train autoencoder more extensively for complex data
        self._pretrain_advanced_autoencoder(epochs=80)
        
        # Get embeddings after pre-training
        self.model.eval()
        with torch.no_grad():
            mu, _ = self.model.encode(self.X_tensor)
            embeddings = mu.detach().cpu().numpy()
        
        # Advanced K-means initialization with multiple attempts
        best_kmeans = None
        best_inertia = float('inf')
        
        for attempt in range(10):  # More attempts for complex data
            kmeans = KMeans(
                n_clusters=self.n_clusters, 
                random_state=42+attempt, 
                n_init=30,  # More initializations
                max_iter=500  # More iterations
            )
            kmeans.fit(embeddings)
            
            if kmeans.inertia_ < best_inertia:
                best_inertia = kmeans.inertia_
                best_kmeans = kmeans
        
        logger.info(f"Best K-means inertia: {best_inertia:.4f}")
        
        # Initialize cluster parameters with enhanced strategy
        with torch.no_grad():
            # Initialize cluster centers
            self.model.mu_c.data = torch.FloatTensor(best_kmeans.cluster_centers_).to(self.device)
            
            # Initialize cluster covariances more carefully for 46D space
            for k in range(self.n_clusters):
                cluster_data = embeddings[best_kmeans.labels_ == k]
                if len(cluster_data) > 1:
                    # Use diagonal covariance with regularization
                    cluster_var = np.var(cluster_data, axis=0)
                    cluster_var = np.maximum(cluster_var, 0.1)  # Minimum variance
                    self.model.logvar_c.data[k] = torch.FloatTensor(np.log(cluster_var)).to(self.device)
                else:
                    # Default variance for empty clusters
                    self.model.logvar_c.data[k] = torch.zeros(self.latent_dim).to(self.device)
            
            # Initialize mixing coefficients based on cluster sizes
            cluster_sizes = np.bincount(best_kmeans.labels_, minlength=self.n_clusters)
            cluster_probs = cluster_sizes / len(embeddings)
            cluster_probs = np.maximum(cluster_probs, 0.01)  # Minimum probability
            self.model.pi.data = torch.FloatTensor(np.log(cluster_probs)).to(self.device)
        
        self.model.train()
        logger.info("Advanced cluster initialization completed")
    
    def _pretrain_advanced_autoencoder(self, epochs=80):
        """Extended pre-training for 46-attribute complexity"""
        logger.info("Pre-training advanced autoencoder...")
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate * 2)
        dataset = TensorDataset(self.X_tensor)
        dataloader = DataLoader(dataset, batch_size=256, shuffle=True)
        
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_idx, (data,) in enumerate(dataloader):
                data = data.to(self.device)
                optimizer.zero_grad()
                
                # Autoencoder loss only
                recon_batch, mu, logvar, z = self.model(data)
                recon_loss = nn.MSELoss()(recon_batch, data)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + 0.1 * kl_loss
                
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            if epoch % 20 == 0:
                logger.info(f"Pre-training Epoch {epoch}, Loss: {epoch_loss/len(dataloader):.4f}")
        
        logger.info("Advanced autoencoder pre-training completed")
    
    def _compute_advanced_vade_loss(self, x, recon_x, mu, logvar, z):
        """Advanced VaDE loss computation for 46-attribute clustering"""
        batch_size = x.size(0)
        
        # Reconstruction loss
        recon_loss = nn.MSELoss(reduction='sum')(recon_x, x) / batch_size
        
        # KL divergence loss
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
        
        # Cluster assignment loss with enhanced numerical stability
        pi = torch.softmax(self.model.pi, dim=0)
        gamma = self._compute_advanced_gamma(z, pi)
        
        # Cluster loss
        cluster_loss = 0
        for k in range(self.n_clusters):
            mu_c = self.model.mu_c[k]
            logvar_c = torch.clamp(self.model.logvar_c[k], min=-10, max=10)
            
            diff = z - mu_c
            cluster_loss += torch.sum(gamma[:, k] * (
                torch.sum(logvar_c) + 
                torch.sum(diff.pow(2) / (torch.exp(logvar_c) + 1e-8), dim=1)
            ))
        
        cluster_loss = cluster_loss / batch_size
        
        # Entropy regularization for better cluster separation
        entropy_loss = -torch.sum(gamma * torch.log(gamma + 1e-10)) / batch_size
        
        # Total loss with adjusted weights for 46-attribute complexity
        total_loss = recon_loss + 0.1 * kl_loss + 0.5 * cluster_loss - 0.01 * entropy_loss
        
        return total_loss
    
    def _compute_advanced_gamma(self, z, pi):
        """Advanced gamma computation with numerical stability"""
        batch_size = z.size(0)
        gamma = torch.zeros(batch_size, self.n_clusters).to(self.device)
        
        # Compute log probabilities for numerical stability
        log_gamma = torch.zeros(batch_size, self.n_clusters).to(self.device)
        
        for k in range(self.n_clusters):
            mu_c = self.model.mu_c[k]
            logvar_c = torch.clamp(self.model.logvar_c[k], min=-10, max=10)
            
            # Compute log probability
            diff = z - mu_c
            log_prob = (
                torch.log(pi[k] + 1e-10) - 
                0.5 * torch.sum(logvar_c) - 
                0.5 * torch.sum(diff.pow(2) / (torch.exp(logvar_c) + 1e-8), dim=1)
            )
            log_gamma[:, k] = log_prob
        
        # Convert to probabilities using log-sum-exp trick
        max_log_gamma = torch.max(log_gamma, dim=1, keepdim=True)[0]
        gamma = torch.exp(log_gamma - max_log_gamma)
        gamma = gamma / (torch.sum(gamma, dim=1, keepdim=True) + 1e-10)
        
        return gamma
    
    def _count_active_clusters(self):
        """Count active clusters during training"""
        self.model.eval()
        with torch.no_grad():
            mu, _ = self.model.encode(self.X_tensor)
            pi = torch.softmax(self.model.pi, dim=0)
            gamma = self._compute_advanced_gamma(mu, pi)
            cluster_assignments = torch.argmax(gamma, dim=1)
            active_clusters = len(torch.unique(cluster_assignments))
        self.model.train()
        return active_clusters
    
    def generate_advanced_embeddings(self):
        """Generate embeddings and cluster assignments for 46-attribute data"""
        logger.info("Generating advanced embeddings and cluster assignments")
        
        self.model.eval()
        with torch.no_grad():
            mu, _ = self.model.encode(self.X_tensor)
            pi = torch.softmax(self.model.pi, dim=0)
            gamma = self._compute_advanced_gamma(mu, pi)
            cluster_assignments = torch.argmax(gamma, dim=1)
            
            # Convert to numpy
            embeddings = mu.detach().cpu().numpy()
            clusters = cluster_assignments.detach().cpu().numpy()
            pi_values = pi.detach().cpu().numpy()
        
        # Analyze clustering results
        unique_clusters = np.unique(clusters)
        logger.info(f"Advanced VaDE produced {len(unique_clusters)} unique clusters")
        
        for cluster_id in unique_clusters:
            count = np.sum(clusters == cluster_id)
            percentage = count / len(clusters) * 100
            logger.info(f"  Cluster {cluster_id}: {count} employees ({percentage:.1f}%)")
        
        logger.info(f"Cluster mixing coefficients: {pi_values}")
        
        # Apply post-processing if needed
        if len(unique_clusters) < 5:  # Too few clusters
            logger.warning("Advanced VaDE clustering needs post-processing - applying K-means")
            clusters = self._apply_advanced_post_processing(embeddings)
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'employee_id': self.df['employee_id'].values,
            'cluster_id': clusters
        })
        
        # Add embeddings
        for i in range(embeddings.shape[1]):
            results_df[f'embedding_{i}'] = embeddings[:, i]
        
        # Save results
        results_df.to_csv('data/employee_embeddings_advanced.csv', index=False)
        logger.info("Advanced embeddings saved to data/employee_embeddings_advanced.csv")
        
        # Create advanced visualizations
        self._create_advanced_visualizations(embeddings, clusters)
        
        return results_df
    
    def _apply_advanced_post_processing(self, embeddings):
        """Advanced post-processing for optimal cluster count"""
        logger.info("Applying advanced post-processing to optimize clustering")
        
        best_clusters = None
        best_silhouette = -1
        best_k = self.n_clusters
        
        # Test different cluster counts around target
        for k in range(max(8, self.n_clusters-3), min(20, self.n_clusters+5)):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
            cluster_labels = kmeans.fit_predict(embeddings)
            
            if len(np.unique(cluster_labels)) > 1:
                silhouette = silhouette_score(embeddings, cluster_labels)
                logger.info(f"  K-means with {k} clusters: silhouette = {silhouette:.3f}")
                
                if silhouette > best_silhouette:
                    best_silhouette = silhouette
                    best_clusters = cluster_labels
                    best_k = k
        
        logger.info(f"Advanced post-processing successful: {best_k} clusters, silhouette = {best_silhouette:.3f}")
        return best_clusters
    
    def _create_advanced_visualizations(self, embeddings, clusters):
        """Create advanced visualizations for 46-attribute clustering"""
        logger.info("Creating advanced cluster visualizations")
        
        # Use UMAP for better visualization of high-dimensional data
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.1)
        embeddings_2d = reducer.fit_transform(embeddings)
        
        # Create comprehensive visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Advanced VaDE Clustering Results (46 Attributes)', fontsize=16)
        
        # Cluster visualization
        scatter = axes[0, 0].scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                                   c=clusters, cmap='tab20', alpha=0.7, s=20)
        axes[0, 0].set_title(f'Advanced VaDE Clusters ({len(np.unique(clusters))} clusters)')
        axes[0, 0].set_xlabel('UMAP 1')
        axes[0, 0].set_ylabel('UMAP 2')
        plt.colorbar(scatter, ax=axes[0, 0])
        
        # Cluster size distribution
        cluster_counts = pd.Series(clusters).value_counts().sort_index()
        axes[0, 1].bar(cluster_counts.index, cluster_counts.values)
        axes[0, 1].set_title('Cluster Size Distribution')
        axes[0, 1].set_xlabel('Cluster ID')
        axes[0, 1].set_ylabel('Number of Employees')
        
        # Embedding space density
        axes[1, 0].hexbin(embeddings_2d[:, 0], embeddings_2d[:, 1], gridsize=30, cmap='Blues')
        axes[1, 0].set_title('Embedding Space Density')
        axes[1, 0].set_xlabel('UMAP 1')
        axes[1, 0].set_ylabel('UMAP 2')
        
        # Silhouette analysis
        if len(np.unique(clusters)) > 1:
            silhouette_avg = silhouette_score(embeddings, clusters)
            axes[1, 1].text(0.5, 0.5, f'Silhouette Score\\n{silhouette_avg:.3f}', 
                           ha='center', va='center', fontsize=20, 
                           transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Clustering Quality')
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig('results/advanced_vade_clustering.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Advanced cluster visualizations saved to results/")

class AdvancedVaDE_Pipeline:
    """Main pipeline for advanced 46-attribute VaDE clustering"""
    
    def __init__(self, latent_dim=32, n_clusters=15, learning_rate=1e-3):
        self.trainer = AdvancedVaDETrainer(n_clusters, latent_dim, learning_rate)
    
    def train_model(self):
        """Train the advanced VaDE model"""
        self.trainer.load_advanced_data()
        losses, cluster_history = self.trainer.train_advanced_model()
        return losses, cluster_history
    
    def generate_embeddings(self):
        """Generate embeddings and cluster assignments"""
        return self.trainer.generate_advanced_embeddings()

if __name__ == "__main__":
    # Test advanced VaDE
    print("🚀 Testing Advanced VaDE with 46 Attributes")
    
    # Initialize advanced pipeline
    advanced_vade = AdvancedVaDE_Pipeline(latent_dim=32, n_clusters=15, learning_rate=1e-3)
    
    print("📊 Training advanced model...")
    losses, cluster_history = advanced_vade.train_model()
    
    print("🎯 Generating embeddings...")
    embeddings_df = advanced_vade.generate_embeddings()
    
    print(f"✅ Advanced VaDE completed!")
    print(f"📈 Discovered {embeddings_df['cluster_id'].nunique()} employee archetypes")
    print(f"🎉 Next-level clustering achieved!")