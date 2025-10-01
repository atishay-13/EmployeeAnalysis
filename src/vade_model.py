"""
Phase 2: Deep Clustering with Variational Deep Embedding (VaDE)
Implements VaDE for employee segmentation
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
import umap
import logging

logger = logging.getLogger(__name__)

class VaDEModel(nn.Module):
    def __init__(self, input_dim, latent_dim=20, n_clusters=10):
        super(VaDEModel, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters
        
        # Encoder - deeper network for better representation
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # Latent space
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, input_dim)
        )
        
        # Cluster parameters - better initialization
        self.pi = nn.Parameter(torch.ones(n_clusters) / n_clusters)
        self.mu_c = nn.Parameter(torch.randn(n_clusters, latent_dim) * 2)  # Spread clusters more
        self.logvar_c = nn.Parameter(torch.randn(n_clusters, latent_dim) * 0.5)
        
    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar, z

class VaDETrainer:
    def __init__(self, n_clusters=10, latent_dim=20, learning_rate=1e-3):
        self.n_clusters = n_clusters
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def load_data(self):
        """Load preprocessed data"""
        logger.info("Loading preprocessed data")
        self.df = pd.read_csv('data/employee_dataset.csv')
        self.X_scaled = pd.read_csv('data/employee_features_scaled.csv')
        
        # Apply dimensionality reduction before clustering
        self.X_reduced = self._apply_dimensionality_reduction(self.X_scaled)
        
        # Convert to tensor
        self.X_tensor = torch.FloatTensor(self.X_reduced.values).to(self.device)
        self.input_dim = self.X_tensor.shape[1]
        
    def train_model(self, epochs=300, batch_size=256):
        """Train VaDE model with improved training strategy"""
        logger.info(f"Training VaDE model for {epochs} epochs")
        
        # Initialize model
        self.model = VaDEModel(self.input_dim, self.latent_dim, self.n_clusters).to(self.device)
        
        # Use different learning rates for different components
        encoder_params = list(self.model.encoder.parameters()) + list(self.model.fc_mu.parameters()) + list(self.model.fc_logvar.parameters())
        decoder_params = list(self.model.decoder.parameters())
        cluster_params = [self.model.pi, self.model.mu_c, self.model.logvar_c]
        
        self.optimizer = optim.Adam([
            {'params': encoder_params, 'lr': self.learning_rate},
            {'params': decoder_params, 'lr': self.learning_rate},
            {'params': cluster_params, 'lr': self.learning_rate * 0.1}  # Slower learning for cluster params
        ])
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.8, patience=10)
        
        # Better initialization using K-means
        self._initialize_clusters()
        
        # Create data loader
        dataset = TensorDataset(self.X_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training loop with monitoring
        losses = []
        cluster_assignments_history = []
        
        for epoch in range(epochs):
            epoch_loss = 0
            self.model.train()
            
            for batch_idx, (data,) in enumerate(dataloader):
                self.optimizer.zero_grad()
                
                recon_batch, mu, logvar, z = self.model(data)
                loss = self._vade_loss(recon_batch, data, mu, logvar, z)
                
                loss.backward()
                
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(dataloader)
            losses.append(avg_loss)
            scheduler.step(avg_loss)
            
            # Monitor cluster assignments every 20 epochs
            if epoch % 20 == 0:
                n_clusters_active = self._count_active_clusters()
                logger.info(f'Epoch {epoch}, Loss: {avg_loss:.4f}, Active Clusters: {n_clusters_active}')
                cluster_assignments_history.append(n_clusters_active)
                
                # Early stopping if loss plateaus
                if len(losses) > 50 and abs(losses[-1] - losses[-20]) < 0.001:
                    logger.info(f"Early stopping at epoch {epoch} due to loss plateau")
                    break
        
        # Save model
        torch.save(self.model.state_dict(), 'models/vade_model.pth')
        logger.info("VaDE model saved to models/vade_model.pth")
        
        # Plot training progress
        self._plot_training_progress(losses, cluster_assignments_history)
        
        # Final cluster analysis
        final_clusters = self._count_active_clusters()
        logger.info(f"Final model has {final_clusters} active clusters")
        
        return losses
    
    def _count_active_clusters(self):
        """Count how many clusters are actually being used"""
        self.model.eval()
        with torch.no_grad():
            mu, logvar = self.model.encode(self.X_tensor)
            z = self.model.reparameterize(mu, logvar)
            
            pi = torch.softmax(self.model.pi, dim=0)
            gamma = self._compute_gamma(z, pi)
            cluster_assignments = torch.argmax(gamma, dim=1)
            
            unique_clusters = len(torch.unique(cluster_assignments))
            return unique_clusters
    
    def _plot_training_progress(self, losses, cluster_history):
        """Plot comprehensive training progress"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Training loss
        axes[0].plot(losses)
        axes[0].set_title('VaDE Training Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].grid(True)
        
        # Active clusters over time
        if cluster_history:
            epochs_monitored = list(range(0, len(cluster_history) * 20, 20))
            axes[1].plot(epochs_monitored, cluster_history, 'o-')
            axes[1].set_title('Active Clusters During Training')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Number of Active Clusters')
            axes[1].set_ylim(0, self.n_clusters + 1)
            axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('results/vade_training_progress.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _vade_loss(self, recon_x, x, mu, logvar, z):
        """VaDE loss function with proper scaling"""
        batch_size = x.size(0)
        
        # Reconstruction loss (normalized by batch size)
        recon_loss = nn.MSELoss(reduction='mean')(recon_x, x) * batch_size
        
        # KL divergence (normalized)
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp()) * batch_size
        
        # Cluster assignment loss
        pi = torch.softmax(self.model.pi, dim=0)
        
        # Compute responsibilities (gamma) with numerical stability
        gamma = self._compute_gamma(z, pi)
        
        # Cluster loss with proper normalization
        cluster_loss = 0
        for k in range(self.n_clusters):
            mu_c = self.model.mu_c[k]
            logvar_c = self.model.logvar_c[k]
            
            # Ensure numerical stability
            logvar_c = torch.clamp(logvar_c, min=-10, max=10)
            
            diff = z - mu_c
            # Compute Gaussian log-likelihood
            log_likelihood = -0.5 * (
                torch.sum(logvar_c) + 
                torch.sum(diff.pow(2) / (torch.exp(logvar_c) + 1e-8), dim=1)
            )
            
            cluster_loss -= torch.sum(gamma[:, k] * log_likelihood)
        
        # Balance the loss components
        total_loss = recon_loss + 0.1 * kld + 0.5 * cluster_loss
        
        return total_loss
    
    def _compute_gamma(self, z, pi):
        """Compute cluster assignment probabilities with numerical stability"""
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
    
    def generate_embeddings(self):
        """Generate embeddings and cluster assignments with validation"""
        logger.info("Generating embeddings and cluster assignments")
        
        self.model.eval()
        with torch.no_grad():
            # Get embeddings
            mu, logvar = self.model.encode(self.X_tensor)
            z = self.model.reparameterize(mu, logvar)
            
            # Get cluster assignments
            pi = torch.softmax(self.model.pi, dim=0)
            gamma = self._compute_gamma(z, pi)
            cluster_assignments = torch.argmax(gamma, dim=1)
            
            # Convert to numpy
            embeddings = z.detach().cpu().numpy()
            clusters = cluster_assignments.detach().cpu().numpy()
            
            # Validate clustering quality
            unique_clusters = len(np.unique(clusters))
            logger.info(f"VaDE produced {unique_clusters} unique clusters")
            
            # Log cluster distribution
            cluster_counts = np.bincount(clusters)
            for i, count in enumerate(cluster_counts):
                if count > 0:
                    logger.info(f"  Cluster {i}: {count} employees ({count/len(clusters)*100:.1f}%)")
            
            # Check cluster mixing coefficients
            pi_values = pi.detach().cpu().numpy()
            logger.info(f"Cluster mixing coefficients: {pi_values}")
            
            # If clustering failed, try post-processing
            if unique_clusters == 1:
                logger.warning("VaDE clustering failed - attempting post-processing fix")
                clusters = self._post_process_clustering(embeddings, clusters)
                unique_clusters = len(np.unique(clusters))
                logger.info(f"Post-processing resulted in {unique_clusters} clusters")
        
        # Create embeddings dataframe
        embedding_cols = [f'embedding_{i}' for i in range(self.latent_dim)]
        embeddings_df = pd.DataFrame(embeddings, columns=embedding_cols)
        embeddings_df['cluster_id'] = clusters
        embeddings_df['employee_id'] = self.df['employee_id']
        
        # Save embeddings
        embeddings_df.to_csv('data/employee_embeddings.csv', index=False)
        logger.info("Embeddings saved to data/employee_embeddings.csv")
        
        # Visualize clusters
        self._visualize_clusters(embeddings, clusters)
        
        # Also try K-means clustering as comparison
        self._kmeans_clustering_comparison(embeddings)
        
        # Save VaDE training summary
        self._save_vade_summary(unique_clusters, pi_values)
        
        return embeddings_df
    
    def _visualize_clusters(self, embeddings, clusters):
        """Create cluster visualizations"""
        logger.info("Creating cluster visualizations")
        
        # t-SNE visualization
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        embeddings_2d = tsne.fit_transform(embeddings)
        
        plt.figure(figsize=(12, 5))
        
        # t-SNE plot
        plt.subplot(1, 2, 1)
        scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                            c=clusters, cmap='tab10', alpha=0.7)
        plt.title('Employee Clusters (t-SNE)')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.colorbar(scatter)
        
        # UMAP visualization
        umap_reducer = umap.UMAP(n_components=2, random_state=42)
        embeddings_umap = umap_reducer.fit_transform(embeddings)
        
        plt.subplot(1, 2, 2)
        scatter = plt.scatter(embeddings_umap[:, 0], embeddings_umap[:, 1], 
                            c=clusters, cmap='tab10', alpha=0.7)
        plt.title('Employee Clusters (UMAP)')
        plt.xlabel('UMAP 1')
        plt.ylabel('UMAP 2')
        plt.colorbar(scatter)
        
        plt.tight_layout()
        plt.savefig('results/cluster_visualization.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Cluster statistics
        cluster_stats = pd.DataFrame({
            'cluster_id': range(self.n_clusters),
            'count': [np.sum(clusters == i) for i in range(self.n_clusters)],
            'percentage': [np.sum(clusters == i) / len(clusters) * 100 for i in range(self.n_clusters)]
        })
        
        plt.figure(figsize=(10, 6))
        plt.bar(cluster_stats['cluster_id'], cluster_stats['count'])
        plt.title('Employee Distribution Across Clusters')
        plt.xlabel('Cluster ID')
        plt.ylabel('Number of Employees')
        plt.xticks(range(self.n_clusters))
        
        # Add percentage labels
        for i, (count, pct) in enumerate(zip(cluster_stats['count'], cluster_stats['percentage'])):
            plt.text(i, count + 10, f'{pct:.1f}%', ha='center')
        
        plt.tight_layout()
        plt.savefig('results/cluster_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Cluster visualizations saved to results/")
    
    def _kmeans_clustering_comparison(self, embeddings):
        """Compare VaDE results with K-means clustering"""
        logger.info("Running K-means clustering comparison")
        
        # Try different numbers of clusters
        from sklearn.metrics import silhouette_score
        
        best_k = self.n_clusters
        best_score = -1
        best_labels = None
        
        for k in range(3, min(10, len(embeddings) // 100)):  # Test 3-9 clusters
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)
            
            if len(np.unique(labels)) > 1:  # Need at least 2 clusters for silhouette score
                score = silhouette_score(embeddings, labels)
                logger.info(f"K-means with {k} clusters: Silhouette score = {score:.3f}")
                
                if score > best_score:
                    best_score = score
                    best_k = k
                    best_labels = labels
        
        if best_labels is not None:
            logger.info(f"Best K-means clustering: {best_k} clusters with silhouette score {best_score:.3f}")
            
            # Save K-means results
            kmeans_df = pd.DataFrame({
                'employee_id': self.df['employee_id'],
                'kmeans_cluster_id': best_labels
            })
            kmeans_df.to_csv('data/employee_kmeans_clusters.csv', index=False)
            
            # Create K-means visualization
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            embeddings_2d = tsne.fit_transform(embeddings)
            
            plt.figure(figsize=(15, 5))
            
            # VaDE clusters
            plt.subplot(1, 2, 1)
            with torch.no_grad():
                vade_clusters = np.argmax(self._compute_gamma(torch.FloatTensor(embeddings).to(self.device), 
                                                            torch.softmax(self.model.pi, dim=0)).cpu().numpy(), axis=1)
            scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                                c=vade_clusters, cmap='tab10', alpha=0.7)
            plt.title(f'VaDE Clusters ({len(np.unique(vade_clusters))} clusters)')
            plt.xlabel('t-SNE 1')
            plt.ylabel('t-SNE 2')
            plt.colorbar(scatter)
            
            # K-means clusters
            plt.subplot(1, 2, 2)
            scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                                c=best_labels, cmap='tab10', alpha=0.7)
            plt.title(f'K-means Clusters ({best_k} clusters, Silhouette: {best_score:.3f})')
            plt.xlabel('t-SNE 1')
            plt.ylabel('t-SNE 2')
            plt.colorbar(scatter)
            
            plt.tight_layout()
            plt.savefig('results/clustering_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info("K-means comparison saved to results/clustering_comparison.png")
    
    def _initialize_clusters(self):
        """Initialize cluster parameters using K-means with better strategy"""
        from sklearn.cluster import KMeans
        
        logger.info("Initializing clusters with improved K-means strategy")
        
        # Pre-train autoencoder for better embeddings
        self._pretrain_autoencoder()
        
        # Get initial embeddings after pre-training
        self.model.eval()
        with torch.no_grad():
            mu, _ = self.model.encode(self.X_tensor)
            embeddings = mu.detach().cpu().numpy()
        
        # Run K-means with multiple attempts
        best_kmeans = None
        best_inertia = float('inf')
        
        for attempt in range(5):  # Try 5 different initializations
            kmeans = KMeans(n_clusters=self.n_clusters, random_state=42+attempt, n_init=20)
            kmeans.fit(embeddings)
            
            if kmeans.inertia_ < best_inertia:
                best_inertia = kmeans.inertia_
                best_kmeans = kmeans
        
        logger.info(f"Best K-means inertia: {best_inertia:.4f}")
        
        # Initialize cluster parameters with better strategy
        with torch.no_grad():
            # Initialize cluster centers
            self.model.mu_c.data = torch.FloatTensor(best_kmeans.cluster_centers_).to(self.device)
            
            # Initialize cluster covariances more carefully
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
        logger.info("Enhanced cluster initialization completed")
    
    def _pretrain_autoencoder(self, epochs=50):
        """Pre-train the autoencoder part for better initialization"""
        logger.info("Pre-training autoencoder...")
        
        # Create data loader
        dataset = TensorDataset(self.X_tensor)
        dataloader = DataLoader(dataset, batch_size=128, shuffle=True)
        
        # Use only reconstruction loss for pre-training
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate * 2)
        
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_idx, (data,) in enumerate(dataloader):
                optimizer.zero_grad()
                
                recon_batch, mu, logvar, z = self.model(data)
                
                # Only reconstruction loss
                recon_loss = nn.MSELoss()(recon_batch, data)
                kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                
                loss = recon_loss + 0.01 * kld  # Small KLD weight
                
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            if epoch % 10 == 0:
                logger.info(f'Pre-training Epoch {epoch}, Loss: {epoch_loss/len(dataloader):.4f}')
        
        logger.info("Autoencoder pre-training completed")
    
    def _apply_dimensionality_reduction(self, X_scaled):
        """Apply PCA and UMAP for dimensionality reduction"""
        from sklearn.decomposition import PCA
        import umap
        
        logger.info("Applying dimensionality reduction (PCA + UMAP)")
        
        # First apply PCA to reduce to reasonable dimensions
        # Determine optimal number of components (95% variance or max 50)
        pca_full = PCA(random_state=42)
        pca_full.fit(X_scaled)
        
        # Find number of components for 95% variance
        cumsum_var = np.cumsum(pca_full.explained_variance_ratio_)
        n_components_95 = np.argmax(cumsum_var >= 0.95) + 1
        n_components_pca = min(n_components_95, 50, X_scaled.shape[1] - 1)
        
        pca = PCA(n_components=n_components_pca, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        
        logger.info(f"PCA: Reduced from {X_scaled.shape[1]} to {X_pca.shape[1]} dimensions")
        logger.info(f"PCA explained variance ratio: {pca.explained_variance_ratio_.sum():.3f}")
        
        # Then apply UMAP for better clustering structure
        n_components_umap = min(15, X_pca.shape[1])  # Further reduce to 15 dimensions
        
        # Optimize UMAP parameters for clustering
        umap_reducer = umap.UMAP(
            n_components=n_components_umap,
            n_neighbors=min(30, X_pca.shape[0] // 10),  # Adaptive neighbors
            min_dist=0.0,  # Better for clustering
            metric='euclidean',
            spread=1.0,
            random_state=42
        )
        X_umap = umap_reducer.fit_transform(X_pca)
        
        logger.info(f"UMAP: Further reduced to {X_umap.shape[1]} dimensions")
        
        # Convert back to DataFrame
        umap_cols = [f'umap_{i}' for i in range(X_umap.shape[1])]
        X_reduced = pd.DataFrame(X_umap, columns=umap_cols, index=X_scaled.index)
        
        # Save the reducers and reduction info for later use
        import joblib
        joblib.dump(pca, 'models/pca_reducer.pkl')
        joblib.dump(umap_reducer, 'models/umap_reducer.pkl')
        
        # Save reduction info
        reduction_info = {
            'original_features': int(X_scaled.shape[1]),
            'pca_components': int(n_components_pca),
            'umap_components': int(n_components_umap),
            'pca_variance_explained': float(pca.explained_variance_ratio_.sum()),
            'feature_names': list(X_scaled.columns) if hasattr(X_scaled, 'columns') else None
        }
        
        import json
        with open('models/dimensionality_reduction_info.json', 'w') as f:
            json.dump(reduction_info, f, indent=2)
        
        # Create visualization of dimensionality reduction
        self._visualize_dimensionality_reduction(X_scaled, X_pca, X_umap, pca)
        
        return X_reduced
    
    def _visualize_dimensionality_reduction(self, X_original, X_pca, X_umap, pca):
        """Visualize the dimensionality reduction process"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # PCA explained variance
        axes[0, 0].plot(np.cumsum(pca.explained_variance_ratio_))
        axes[0, 0].set_xlabel('Number of Components')
        axes[0, 0].set_ylabel('Cumulative Explained Variance')
        axes[0, 0].set_title('PCA Explained Variance')
        axes[0, 0].grid(True)
        axes[0, 0].axhline(y=0.95, color='r', linestyle='--', label='95% Variance')
        axes[0, 0].legend()
        
        # PCA first two components
        axes[0, 1].scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6, s=20)
        axes[0, 1].set_xlabel('First Principal Component')
        axes[0, 1].set_ylabel('Second Principal Component')
        axes[0, 1].set_title('PCA - First Two Components')
        
        # UMAP first two components
        axes[1, 0].scatter(X_umap[:, 0], X_umap[:, 1], alpha=0.6, s=20)
        axes[1, 0].set_xlabel('UMAP 1')
        axes[1, 0].set_ylabel('UMAP 2')
        axes[1, 0].set_title('UMAP - First Two Components')
        
        # Feature importance (top PCA components)
        top_features_idx = np.argsort(np.abs(pca.components_[0]))[-10:]
        if hasattr(X_original, 'columns'):
            feature_names = [X_original.columns[i] for i in top_features_idx]
        else:
            feature_names = [f'Feature_{i}' for i in top_features_idx]
        
        axes[1, 1].barh(range(len(top_features_idx)), 
                       pca.components_[0][top_features_idx])
        axes[1, 1].set_yticks(range(len(top_features_idx)))
        axes[1, 1].set_yticklabels(feature_names)
        axes[1, 1].set_xlabel('PCA Component 1 Loading')
        axes[1, 1].set_title('Top Features in First PC')
        
        plt.tight_layout()
        plt.savefig('results/dimensionality_reduction_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Dimensionality reduction visualization saved to results/")
    
    def _post_process_clustering(self, embeddings, original_clusters):
        """Post-process clustering if VaDE failed to separate clusters"""
        logger.info("Applying post-processing to fix clustering")
        
        # Try K-means on the learned embeddings
        from sklearn.cluster import KMeans
        
        # Try different numbers of clusters
        best_clusters = original_clusters
        best_score = -1
        
        for n_clusters in [self.n_clusters, self.n_clusters-1, self.n_clusters+1]:
            if n_clusters < 2:
                continue
                
            try:
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                cluster_labels = kmeans.fit_predict(embeddings)
                
                # Calculate silhouette score
                from sklearn.metrics import silhouette_score
                if len(np.unique(cluster_labels)) > 1:
                    score = silhouette_score(embeddings, cluster_labels)
                    logger.info(f"  K-means with {n_clusters} clusters: silhouette = {score:.3f}")
                    
                    if score > best_score:
                        best_score = score
                        best_clusters = cluster_labels
                        
            except Exception as e:
                logger.warning(f"  K-means with {n_clusters} clusters failed: {e}")
        
        if best_score > -1:
            logger.info(f"Post-processing successful: {len(np.unique(best_clusters))} clusters, silhouette = {best_score:.3f}")
        else:
            logger.warning("Post-processing failed - keeping original clustering")
            
        return best_clusters
    
    def _save_vade_summary(self, n_clusters, mixing_coeffs):
        """Save VaDE training summary"""
        summary = {
            'n_clusters_configured': self.n_clusters,
            'n_clusters_produced': int(n_clusters),
            'latent_dimensions': self.latent_dim,
            'mixing_coefficients': [float(x) for x in mixing_coeffs],
            'training_successful': n_clusters > 1
        }
        
        import json
        with open('results/vade_training_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info("VaDE training summary saved to results/vade_training_summary.json")

# Main VaDE class for external use
class VaDE_Pipeline:
    def __init__(self, latent_dim=20, n_clusters=10, learning_rate=1e-3):
        self.trainer = VaDETrainer(n_clusters, latent_dim, learning_rate)
    def train_model(self):
        """Train the VaDE model"""
        self.trainer.load_data()
        self.trainer.train_model()
        
    def generate_embeddings(self):
        """Generate embeddings and cluster assignments"""
        return self.trainer.generate_embeddings()

def run_vade_pipeline():
    """Run VaDE clustering pipeline"""
    vade = VaDE_Pipeline()
    vade.train_model()
    embeddings = vade.generate_embeddings()
    return embeddings

if __name__ == "__main__":
    run_vade_pipeline()