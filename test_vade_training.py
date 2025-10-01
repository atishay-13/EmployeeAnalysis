#!/usr/bin/env python3
"""
Test script to train and validate VaDE clustering
"""

import sys
import os
import logging

# Add src to path
sys.path.append('src')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_vade_training():
    """Test VaDE training with improved implementation"""
    print("🧠 Testing VaDE Training")
    print("=" * 50)
    
    try:
        # Check if required data exists
        if not os.path.exists('data/employee_dataset.csv'):
            print("❌ Employee dataset not found. Run data preprocessing first.")
            return False
        
        if not os.path.exists('data/employee_features_scaled.csv'):
            print("❌ Scaled features not found. Run data preprocessing first.")
            return False
        
        print("✅ Required data files found")
        
        # Import and initialize VaDE
        from vade_model import VaDE_Pipeline
        
        print("🔧 Initializing VaDE with improved settings...")
        vade = VaDE_Pipeline(latent_dim=20, n_clusters=10, learning_rate=1e-3)
        
        print(f"   - Latent dimensions: {vade.trainer.latent_dim}")
        print(f"   - Target clusters: {vade.trainer.n_clusters}")
        print(f"   - Learning rate: {vade.trainer.learning_rate}")
        
        # Load data
        print("📊 Loading and preprocessing data...")
        vade.trainer.load_data()
        
        print(f"   - Input dimensions: {vade.trainer.input_dim}")
        print(f"   - Data shape: {vade.trainer.X_tensor.shape}")
        
        # Train model
        print("🚀 Training VaDE model (this may take several minutes)...")
        losses = vade.trainer.train_model(epochs=100, batch_size=256)  # Reduced epochs for testing
        
        print(f"✅ Training completed. Final loss: {losses[-1]:.4f}")
        
        # Generate embeddings
        print("🎯 Generating embeddings and cluster assignments...")
        embeddings_df = vade.trainer.generate_embeddings()
        
        # Validate results
        n_clusters = embeddings_df['cluster_id'].nunique()
        cluster_dist = embeddings_df['cluster_id'].value_counts().sort_index()
        
        print(f"📊 VaDE Results:")
        print(f"   - Clusters produced: {n_clusters}")
        print(f"   - Cluster distribution: {dict(cluster_dist)}")
        
        if n_clusters > 1:
            print("🎉 SUCCESS: VaDE successfully produced multiple clusters!")
            
            # Calculate clustering quality
            try:
                from sklearn.metrics import silhouette_score
                embeddings = embeddings_df[[col for col in embeddings_df.columns if 'embedding_' in col]].values
                clusters = embeddings_df['cluster_id'].values
                
                if len(set(clusters)) > 1:
                    silhouette = silhouette_score(embeddings, clusters)
                    print(f"   - Silhouette score: {silhouette:.3f}")
                    
                    if silhouette > 0.3:
                        print("✅ Good clustering quality!")
                    elif silhouette > 0.1:
                        print("⚠️ Moderate clustering quality")
                    else:
                        print("❌ Poor clustering quality")
                        
            except Exception as e:
                print(f"⚠️ Could not calculate silhouette score: {e}")
            
            return True
        else:
            print("❌ FAILED: VaDE produced only 1 cluster")
            
            # Check training summary for debugging
            if os.path.exists('results/vade_training_summary.json'):
                import json
                with open('results/vade_training_summary.json', 'r') as f:
                    summary = json.load(f)
                
                print("🔍 Training Summary:")
                for key, value in summary.items():
                    print(f"   - {key}: {value}")
            
            return False
            
    except Exception as e:
        print(f"❌ VaDE training failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main function"""
    success = test_vade_training()
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 VaDE Training Test: PASSED")
        print("\n🚀 Next steps:")
        print("1. Run full pipeline: python main.py --mode full")
        print("2. Launch dashboard: streamlit run src/dashboard.py")
        print("3. Check VaDE results in Clustering tab")
    else:
        print("❌ VaDE Training Test: FAILED")
        print("\n🔧 Troubleshooting:")
        print("1. Check if data preprocessing completed successfully")
        print("2. Try adjusting VaDE hyperparameters")
        print("3. Check GPU/CPU memory availability")
        print("4. Review training logs for specific errors")

if __name__ == "__main__":
    main()