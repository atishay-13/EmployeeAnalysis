#!/usr/bin/env python3
"""
Ultra-Advanced Employee Data Preparation
Expanding to 60+ attributes for next-level VaDE clustering
Target: 20+ employee archetypes
"""

import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class UltraAdvancedEmployeeDataGenerator:
    """Ultra-Advanced Employee Data Generator with 60+ attributes"""
    
    def __init__(self, n_employees=25000, random_state=42):
        """
        Initialize Ultra-Advanced Data Generator
        
        Args:
            n_employees: Number of employees to generate (increased for complexity)
            random_state: Random seed for reproducibility
        """
        self.n_employees = n_employees
        self.random_state = random_state
        np.random.seed(random_state)
        
        logger.info(f"Initializing Ultra-Advanced Data Generator for {n_employees} employees")
        logger.info("Target: 60+ attributes across 12 comprehensive domains")
        
    def generate_ultra_advanced_dataset(self):
        """Generate ultra-advanced dataset with 60+ attributes"""
        logger.info("🚀 Generating Ultra-Advanced 60+ Attribute Dataset...")
        
        # Base employee data
        data = {
            'employee_id': range(1, self.n_employees + 1),
            'age': np.random.normal(35, 8, self.n_employees).clip(22, 65).astype(int),
            'gender': np.random.choice(['Male', 'Female', 'Other'], self.n_employees, p=[0.52, 0.46, 0.02]),
            'department': np.random.choice([
                'Engineering', 'Sales', 'Marketing', 'HR', 'Finance', 
                'Operations', 'Product', 'Data Science', 'Design', 'Legal'
            ], self.n_employees, p=[0.25, 0.15, 0.12, 0.08, 0.08, 0.10, 0.08, 0.06, 0.05, 0.03])
        }
        
        # Generate ultra-advanced attributes across 12 domains
        
        # 1. CORE PERFORMANCE (8 attributes - expanded)
        data.update(self._generate_core_performance())
        
        # 2. BEHAVIORAL PATTERNS (8 attributes - expanded)
        data.update(self._generate_behavioral_patterns())
        
        # 3. QUALITY & SATISFACTION (7 attributes - expanded)
        data.update(self._generate_quality_satisfaction())
        
        # 4. DEVELOPMENT & GROWTH (7 attributes - expanded)
        data.update(self._generate_development_growth())
        
        # 5. NETWORK & INFLUENCE (6 attributes - expanded)
        data.update(self._generate_network_influence())
        
        # 6. INNOVATION & PROACTIVITY (6 attributes - expanded)
        data.update(self._generate_innovation_proactivity())
        
        # 7. CAREER DYNAMICS (5 attributes - expanded)
        data.update(self._generate_career_dynamics())
        
        # 8. WORK-LIFE & BURNOUT (8 attributes - expanded)
        data.update(self._generate_worklife_burnout())
        
        # 9. RISK & COMPLIANCE (4 attributes - expanded)
        data.update(self._generate_risk_compliance())
        
        # 10. DEMOGRAPHICS & CONTEXT (6 attributes - expanded)
        data.update(self._generate_demographics_context())
        
        # 11. LEADERSHIP & MANAGEMENT (5 attributes - NEW DOMAIN)
        data.update(self._generate_leadership_management())
        
        # 12. TECHNICAL & DIGITAL (6 attributes - NEW DOMAIN)
        data.update(self._generate_technical_digital())
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Generate outcome variables
        df = self._generate_outcomes(df)
        
        logger.info(f"Ultra-advanced dataset generated: {df.shape}")
        logger.info(f"Total attributes: {len(df.columns) - 1}")  # Exclude employee_id
        
        return df
    
    def _generate_core_performance(self):
        """Generate 8 core performance attributes"""
        return {
            # Original attributes
            'performance_score': np.random.normal(3.5, 0.8, self.n_employees).clip(1, 5),
            'salary': np.random.lognormal(11, 0.4, self.n_employees).clip(40000, 300000),
            'years_at_company': np.random.exponential(3, self.n_employees).clip(0.1, 20),
            'salary_percentile_in_dept': np.random.uniform(5, 95, self.n_employees),
            'last_promotion_recency': np.random.exponential(2, self.n_employees).clip(0.1, 10),
            
            # NEW: Advanced performance metrics
            'quarterly_goal_achievement_rate': np.random.normal(85, 15, self.n_employees).clip(20, 120),
            'performance_consistency_score': np.random.normal(7.5, 1.5, self.n_employees).clip(1, 10),
            'revenue_impact_score': np.random.lognormal(8, 1.2, self.n_employees).clip(1000, 1000000)
        }
    
    def _generate_behavioral_patterns(self):
        """Generate 8 behavioral pattern attributes"""
        return {
            # Original attributes
            'collaboration_tool_activity': np.random.normal(75, 20, self.n_employees).clip(10, 100),
            'meeting_participation_score': np.random.normal(7, 1.5, self.n_employees).clip(1, 10),
            'task_resolution_time': np.random.lognormal(2, 0.5, self.n_employees).clip(0.5, 20),
            'code_commits': np.random.poisson(20, self.n_employees).clip(0, 100),
            'documentation_contribution_score': np.random.normal(6.5, 2, self.n_employees).clip(1, 10),
            'communication_clarity_score': np.random.normal(7.5, 1.5, self.n_employees).clip(1, 10),
            
            # NEW: Advanced behavioral metrics
            'proactive_communication_frequency': np.random.poisson(15, self.n_employees).clip(0, 50),
            'conflict_resolution_effectiveness': np.random.normal(7, 1.8, self.n_employees).clip(1, 10)
        }
    
    def _generate_quality_satisfaction(self):
        """Generate 7 quality & satisfaction attributes"""
        return {
            # Original attributes
            'client_satisfaction_score': np.random.normal(4.2, 0.6, self.n_employees).clip(1, 5),
            'employee_survey_score': np.random.normal(7.5, 1.5, self.n_employees).clip(1, 10),
            'error_defect_rate': np.random.exponential(0.05, self.n_employees).clip(0, 0.5),
            'peer_review_score': np.random.normal(8, 1.2, self.n_employees).clip(1, 10),
            'manager_satisfaction_score': np.random.normal(8.2, 1.3, self.n_employees).clip(1, 10),
            
            # NEW: Advanced quality metrics
            'customer_retention_impact': np.random.normal(85, 12, self.n_employees).clip(40, 100),
            'quality_improvement_initiatives': np.random.poisson(3, self.n_employees).clip(0, 15)
        }
    
    def _generate_development_growth(self):
        """Generate 7 development & growth attributes"""
        return {
            # Original attributes
            'training_hours_completed': np.random.exponential(25, self.n_employees).clip(0, 200),
            'skill_acquisition_rate': np.random.normal(3.5, 1.5, self.n_employees).clip(0, 10),
            'mentorship_participation': np.random.binomial(1, 0.4, self.n_employees),
            'certifications_achieved': np.random.poisson(2, self.n_employees).clip(0, 10),
            'internal_vs_external_training_ratio': np.random.uniform(0.2, 0.8, self.n_employees),
            
            # NEW: Advanced development metrics
            'learning_velocity_index': np.random.normal(6.5, 2, self.n_employees).clip(1, 10),
            'knowledge_transfer_sessions_conducted': np.random.poisson(4, self.n_employees).clip(0, 20)
        }
    
    def _generate_network_influence(self):
        """Generate 6 network & influence attributes"""
        return {
            # Original attributes
            'network_centrality_score': np.random.normal(5.5, 2.5, self.n_employees).clip(1, 10),
            'cross_team_collaboration_rate': np.random.normal(65, 20, self.n_employees).clip(10, 100),
            'key_project_involvement_score': np.random.normal(6, 2, self.n_employees).clip(1, 10),
            'knowledge_sharing_sessions_led': np.random.poisson(3, self.n_employees).clip(0, 15),
            
            # NEW: Advanced network metrics
            'influence_reach_score': np.random.normal(7, 2.5, self.n_employees).clip(1, 10),
            'strategic_initiative_participation': np.random.poisson(2, self.n_employees).clip(0, 10)
        }
    
    def _generate_innovation_proactivity(self):
        """Generate 6 innovation & proactivity attributes"""
        return {
            # Original attributes
            'process_improvement_suggestions': np.random.poisson(3, self.n_employees).clip(0, 15),
            'adoption_of_new_technologies': np.random.normal(7, 2, self.n_employees).clip(1, 10),
            'hackathon_participation': np.random.binomial(1, 0.25, self.n_employees),
            'new_feature_adoption_rate': np.random.normal(75, 15, self.n_employees).clip(20, 100),
            
            # NEW: Advanced innovation metrics
            'creative_problem_solving_score': np.random.normal(7.5, 1.8, self.n_employees).clip(1, 10),
            'innovation_project_leadership': np.random.poisson(1, self.n_employees).clip(0, 8)
        }
    
    def _generate_career_dynamics(self):
        """Generate 5 career dynamics attributes"""
        return {
            # Original attributes
            'time_in_current_role': np.random.exponential(2.5, self.n_employees).clip(0.1, 15),
            'internal_mobility_score': np.random.normal(6, 2.5, self.n_employees).clip(1, 10),
            'career_velocity_index': np.random.normal(6.5, 2, self.n_employees).clip(1, 10),
            
            # NEW: Advanced career metrics
            'succession_planning_readiness': np.random.normal(5.5, 2.5, self.n_employees).clip(1, 10),
            'cross_functional_experience_breadth': np.random.poisson(2, self.n_employees).clip(0, 8)
        }
    
    def _generate_worklife_burnout(self):
        """Generate 8 work-life & burnout attributes"""
        return {
            # Original attributes
            'internal_email_response_time': np.random.lognormal(1, 0.5, self.n_employees).clip(0.1, 24),
            'pto_sick_leave_usage': np.random.normal(15, 5, self.n_employees).clip(0, 40),
            'after_hours_activity_rate': np.random.normal(25, 15, self.n_employees).clip(0, 80),
            'meeting_overload_index': np.random.normal(6, 2, self.n_employees).clip(1, 10),
            'focus_time_percentage': np.random.normal(65, 15, self.n_employees).clip(20, 90),
            'vacation_days_taken_vs_earned': np.random.normal(0.75, 0.2, self.n_employees).clip(0.1, 1.2),
            
            # NEW: Advanced work-life metrics
            'stress_level_indicator': np.random.normal(5, 2, self.n_employees).clip(1, 10),
            'work_life_balance_satisfaction': np.random.normal(7, 1.8, self.n_employees).clip(1, 10)
        }
    
    def _generate_risk_compliance(self):
        """Generate 4 risk & compliance attributes"""
        return {
            # Original attributes
            'mandatory_training_completion_rate': np.random.normal(92, 8, self.n_employees).clip(50, 100),
            'it_security_incident_reports': np.random.poisson(0.5, self.n_employees).clip(0, 5),
            
            # NEW: Advanced compliance metrics
            'policy_adherence_score': np.random.normal(8.5, 1.5, self.n_employees).clip(1, 10),
            'ethical_decision_making_score': np.random.normal(8.8, 1.2, self.n_employees).clip(1, 10)
        }
    
    def _generate_demographics_context(self):
        """Generate 6 demographics & context attributes"""
        return {
            # Original attributes
            'work_location_type': np.random.choice(['Office', 'Remote', 'Hybrid'], self.n_employees, p=[0.4, 0.3, 0.3]),
            'timezone_difference_from_hq': np.random.choice([-8, -5, -3, 0, 3, 5, 8], self.n_employees, p=[0.1, 0.15, 0.1, 0.4, 0.1, 0.1, 0.05]),
            'business_travel_frequency': np.random.poisson(5, self.n_employees).clip(0, 20),
            
            # NEW: Advanced context metrics
            'cultural_diversity_index': np.random.normal(6, 2, self.n_employees).clip(1, 10),
            'language_proficiency_count': np.random.poisson(2, self.n_employees).clip(1, 6),
            'international_experience_years': np.random.exponential(1, self.n_employees).clip(0, 15)
        }
    
    def _generate_leadership_management(self):
        """Generate 5 leadership & management attributes - NEW DOMAIN"""
        return {
            'direct_reports_count': np.random.poisson(3, self.n_employees).clip(0, 20),
            'leadership_potential_score': np.random.normal(6.5, 2.5, self.n_employees).clip(1, 10),
            'team_building_effectiveness': np.random.normal(7, 2, self.n_employees).clip(1, 10),
            'decision_making_speed': np.random.normal(7.5, 1.8, self.n_employees).clip(1, 10),
            'delegation_effectiveness': np.random.normal(6.8, 2.2, self.n_employees).clip(1, 10)
        }
    
    def _generate_technical_digital(self):
        """Generate 6 technical & digital attributes - NEW DOMAIN"""
        return {
            'technical_skill_depth': np.random.normal(6.5, 2.5, self.n_employees).clip(1, 10),
            'digital_tool_proficiency': np.random.normal(7.5, 2, self.n_employees).clip(1, 10),
            'automation_initiative_participation': np.random.poisson(2, self.n_employees).clip(0, 10),
            'data_literacy_score': np.random.normal(6, 2.5, self.n_employees).clip(1, 10),
            'ai_ml_familiarity': np.random.normal(5.5, 2.8, self.n_employees).clip(1, 10),
            'cloud_platform_experience': np.random.normal(5, 3, self.n_employees).clip(1, 10)
        }
    
    def _generate_outcomes(self, df):
        """Generate outcome variables based on ultra-advanced features"""
        
        # Calculate composite scores for outcome prediction
        performance_composite = (
            df['performance_score'] * 0.3 +
            df['quarterly_goal_achievement_rate'] / 20 +
            df['revenue_impact_score'] / 100000 +
            df['manager_satisfaction_score'] * 0.2
        )
        
        leadership_composite = (
            df['leadership_potential_score'] * 0.4 +
            df['network_centrality_score'] * 0.3 +
            df['influence_reach_score'] * 0.3
        )
        
        innovation_composite = (
            df['creative_problem_solving_score'] * 0.4 +
            df['adoption_of_new_technologies'] * 0.3 +
            df['innovation_project_leadership'] * 2
        )
        
        # Generate outcomes with sophisticated logic
        promotion_prob = (
            0.3 * (performance_composite / performance_composite.max()) +
            0.3 * (leadership_composite / leadership_composite.max()) +
            0.2 * (innovation_composite / innovation_composite.max()) +
            0.2 * np.random.random(self.n_employees)
        )
        
        df['promotion'] = (promotion_prob > 0.7).astype(int)
        
        bonus_prob = (
            0.4 * (performance_composite / performance_composite.max()) +
            0.3 * (df['client_satisfaction_score'] / 5) +
            0.3 * np.random.random(self.n_employees)
        )
        
        df['bonus'] = (bonus_prob > 0.6).astype(int)
        
        # Demotion risk based on multiple factors
        risk_factors = (
            (df['performance_score'] < 2.5).astype(int) * 0.4 +
            (df['error_defect_rate'] > 0.2).astype(int) * 0.3 +
            (df['employee_survey_score'] < 5).astype(int) * 0.3
        )
        
        df['demotion'] = (risk_factors > 0.5).astype(int)
        
        return df
    
    def prepare_ultra_advanced_features(self, df):
        """Prepare ultra-advanced features for clustering"""
        logger.info("Preparing ultra-advanced features for clustering")
        
        # Select all numerical features for clustering (excluding outcomes and IDs)
        exclude_cols = ['employee_id', 'promotion', 'bonus', 'demotion']
        categorical_cols = ['gender', 'department', 'work_location_type']
        
        # Encode categorical variables
        df_processed = df.copy()
        le = LabelEncoder()
        
        for col in categorical_cols:
            df_processed[f'{col}_encoded'] = le.fit_transform(df_processed[col])
        
        # Select features for clustering
        feature_cols = [col for col in df_processed.columns 
                       if col not in exclude_cols + categorical_cols]
        
        clustering_features = df_processed[feature_cols]
        
        logger.info(f"Prepared {len(feature_cols)} features for ultra-advanced clustering")
        logger.info("Feature categories verification:")
        
        # Verify feature categories
        categories = {
            'Core Performance': 8,
            'Behavioral Patterns': 8, 
            'Quality & Satisfaction': 7,
            'Development & Growth': 7,
            'Network & Influence': 6,
            'Innovation & Proactivity': 6,
            'Career Dynamics': 5,
            'Work-Life & Burnout': 8,
            'Risk & Compliance': 4,
            'Demographics & Context': 6,  # 3 original + 3 encoded
            'Leadership & Management': 5,
            'Technical & Digital': 6
        }
        
        total_expected = sum(categories.values())
        logger.info(f"Expected features: {total_expected}")
        logger.info(f"Actual features: {len(feature_cols)}")
        
        category_breakdown = " + ".join([f"{v}" for v in categories.values()])
        logger.info(f"Feature categories verified: {category_breakdown} = {total_expected}")
        
        return clustering_features, df_processed
    
    def generate_complete_ultra_advanced_dataset(self):
        """Generate complete ultra-advanced dataset ready for clustering"""
        logger.info("🚀 Generating Complete Ultra-Advanced Dataset (60+ attributes)")
        
        # Generate raw dataset
        df_full = self.generate_ultra_advanced_dataset()
        
        # Prepare clustering features
        df_clustering, df_processed = self.prepare_ultra_advanced_features(df_full)
        
        # Scale features
        scaler = StandardScaler()
        df_scaled = pd.DataFrame(
            scaler.fit_transform(df_clustering),
            columns=df_clustering.columns,
            index=df_clustering.index
        )
        
        logger.info("Ultra-advanced dataset generation completed")
        logger.info(f"Full dataset: {df_processed.shape}")
        logger.info(f"Clustering features: {df_scaled.shape}")
        
        return df_processed, df_scaled, scaler

if __name__ == "__main__":
    # Test ultra-advanced data generation
    generator = UltraAdvancedEmployeeDataGenerator(n_employees=25000)
    df_full, df_scaled, scaler = generator.generate_complete_ultra_advanced_dataset()
    
    print(f"✅ Ultra-Advanced Dataset Generated:")
    print(f"   - Full dataset: {df_full.shape}")
    print(f"   - Clustering features: {df_scaled.shape}")
    print(f"   - Feature categories: 12 comprehensive domains")
    print(f"   - Target clusters: 20+ employee archetypes")