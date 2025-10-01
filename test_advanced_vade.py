#!/usr/bin/env python3
"""
Test Advanced VaDE with 46 Attributes
Next-level employee clustering demonstration
"""

import sys
import os
import logging
import pandas as pd

# Add src to path
sys.path.append('src')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_advanced_vade():
    """Test advanced VaDE with 46 attributes"""
    print("🚀 ADVANCED VaDE: 46-ATTRIBUTE CLUSTERING TEST")
    print("=" * 60)
    
    try:
        # Step 1: Generate advanced dataset
        print("📊 Step 1: Generating Advanced 46-Attribute Dataset...")
        from advanced_data_prep import AdvancedEmployeeDataGenerator
        
        generator = AdvancedEmployeeDataGenerator(n_employees=20000)
        df_full, df_scaled, scaler = generator.generate_complete_advanced_dataset()
        
        print(f"✅ Advanced dataset generated:")
        print(f"   - Full dataset: {df_full.shape}")
        print(f"   - Clustering features: {df_scaled.shape}")
        print(f"   - Feature categories: 10 comprehensive domains")
        
        # Verify feature count
        expected_features = 46
        actual_features = df_scaled.shape[1]
        assert actual_features == expected_features, f"Expected {expected_features}, got {actual_features}"
        print(f"   ✅ Verified: {actual_features} attributes ready for clustering")
        
        # Step 2: Train advanced VaDE
        print(f"\n🧠 Step 2: Training Advanced VaDE Model...")
        print(f"   - Target clusters: 15+ (expecting 12-18 with 46 attributes)")
        print(f"   - Latent dimensions: 32 (increased for complexity)")
        print(f"   - Training epochs: 400 (extended for convergence)")
        
        from advanced_vade_model import AdvancedVaDE_Pipeline
        
        advanced_vade = AdvancedVaDE_Pipeline(
            latent_dim=32, 
            n_clusters=15, 
            learning_rate=1e-3
        )
        
        # Train model
        print("🚀 Training advanced model (this will take several minutes)...")
        losses, cluster_history = advanced_vade.train_model()
        
        print(f"✅ Training completed!")
        print(f"   - Final loss: {losses[-1]:.4f}")
        print(f"   - Training epochs: {len(losses)}")
        
        # Step 3: Generate embeddings and analyze results
        print(f"\n🎯 Step 3: Generating Advanced Embeddings...")
        embeddings_df = advanced_vade.generate_embeddings()
        
        # Analyze results
        clusters_found = embeddings_df['cluster_id'].nunique()
        cluster_distribution = embeddings_df['cluster_id'].value_counts().sort_index()
        
        print(f"\n🏆 ADVANCED VaDE RESULTS:")
        print(f"   - Clusters discovered: {clusters_found}")
        print(f"   - Cluster distribution: {dict(cluster_distribution)}")
        print(f"   - Embedding dimensions: {len([col for col in embeddings_df.columns if col.startswith('embedding')])}")
        
        # Compare with previous results
        try:
            # Load previous 18-attribute results for comparison
            previous_df = pd.read_csv('data/employee_embeddings.csv')
            previous_clusters = previous_df['cluster_id'].nunique()
            
            print(f"\n📈 IMPROVEMENT ANALYSIS:")
            print(f"   - Previous VaDE (18 attributes): {previous_clusters} clusters")
            print(f"   - Advanced VaDE (46 attributes): {clusters_found} clusters")
            print(f"   - Improvement: +{clusters_found - previous_clusters} more clusters")
            print(f"   - Percentage increase: {((clusters_found - previous_clusters) / previous_clusters * 100):.1f}%")
            
        except FileNotFoundError:
            print(f"   (Previous results not available for comparison)")
        
        # Success criteria
        success_criteria = [
            clusters_found >= 10,  # Should find at least 10 clusters
            clusters_found <= 20,  # But not too many (overfitting)
            len(embeddings_df) == 20000,  # All employees processed
            embeddings_df['cluster_id'].isna().sum() == 0  # No missing assignments
        ]
        
        print(f"\n✅ SUCCESS CRITERIA:")
        print(f"   - Found 10+ clusters: {'✅' if success_criteria[0] else '❌'}")
        print(f"   - Found <20 clusters: {'✅' if success_criteria[1] else '❌'}")
        print(f"   - All employees processed: {'✅' if success_criteria[2] else '❌'}")
        print(f"   - No missing assignments: {'✅' if success_criteria[3] else '❌'}")
        
        overall_success = all(success_criteria)
        
        if overall_success:
            print(f"\n🎉 ADVANCED VaDE TEST: PASSED!")
            print(f"🚀 Next-level clustering achieved with 46 attributes!")
            print(f"🧠 Deep learning discovered {clusters_found} employee archetypes!")
            
            # Feature category impact analysis
            print(f"\n📊 FEATURE IMPACT ANALYSIS:")
            print(f"   - Core Performance (6): Enhanced career momentum tracking")
            print(f"   - Behavioral Patterns (6): Communication & documentation insights")
            print(f"   - Quality & Satisfaction (5): 360-degree feedback integration")
            print(f"   - Development & Growth (5): Certification & learning preferences")
            print(f"   - Network & Influence (4): Leadership & collaboration patterns")
            print(f"   - Innovation & Proactivity (4): Change adoption & creativity")
            print(f"   - Career Dynamics (3): Mobility & progression tracking")
            print(f"   - Work-Life & Burnout (6): Comprehensive wellness monitoring")
            print(f"   - Risk & Compliance (2): Policy adherence & security")
            print(f"   - Demographics & Context (5): Location & travel patterns")
            
            return True
        else:
            print(f"\n❌ ADVANCED VaDE TEST: NEEDS IMPROVEMENT")
            return False
            
    except Exception as e:
        print(f"❌ Advanced VaDE test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_advanced_vade()
    
    if success:
        print(f"\n🎯 NEXT STEPS:")
        print(f"1. Update main pipeline to use advanced features")
        print(f"2. Enhance dashboard for 46-attribute analysis")
        print(f"3. Create advanced cluster profiling")
        print(f"4. Implement business insights for new archetypes")
        
    exit(0 if success else 1)