"""
Advanced Data Preparation with 46 Employee Attributes
Next-level VaDE clustering with comprehensive employee profiling
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import logging

logger = logging.getLogger(__name__)

class AdvancedEmployeeDataGenerator:
    """Generate comprehensive 46-attribute employee dataset"""
    
    def __init__(self, n_employees=20000, random_state=42):
        self.n_employees = n_employees
        self.random_state = random_state
        np.random.seed(random_state)
        
    def generate_advanced_dataset(self):
        """Generate comprehensive employee dataset with 46 attributes"""
        logger.info(f"Generating advanced dataset with {self.n_employees} employees and 46 attributes")
        
        # Start with basic employee info
        df = pd.DataFrame({
            'employee_id': range(1, self.n_employees + 1)
        })
        
        # Generate all 46 attributes across 10 categories
        df = self._add_core_performance(df)
        df = self._add_behavioral_patterns(df)
        df = self._add_quality_satisfaction(df)
        df = self._add_development_growth(df)
        df = self._add_network_influence(df)
        df = self._add_innovation_proactivity(df)
        df = self._add_career_dynamics(df)
        df = self._add_work_life_burnout(df)
        df = self._add_risk_compliance(df)
        df = self._add_demographics_context(df)
        
        # Add outcome variables
        df = self._add_outcomes(df)
        
        logger.info(f"Advanced dataset generated: {df.shape}")
        logger.info(f"Total attributes: {len([col for col in df.columns if col != 'employee_id'])}")
        
        return df
    
    def _add_core_performance(self, df):
        """Core Performance (6 attributes)"""
        n = len(df)
        
        # Original attributes
        df['age'] = np.random.normal(35, 8, n).clip(22, 65).astype(int)
        df['years_at_company'] = np.random.exponential(3, n).clip(0.1, 20)
        df['performance_score'] = np.random.beta(2, 1, n) * 4 + 1  # 1-5 scale
        
        # Salary correlated with performance and experience
        base_salary = 50000 + df['performance_score'] * 15000 + df['years_at_company'] * 2000
        df['salary'] = base_salary + np.random.normal(0, 5000, n)
        df['salary'] = df['salary'].clip(35000, 200000)
        
        # NEW: Advanced performance metrics
        df['salary_percentile_in_dept'] = np.random.uniform(0, 100, n)
        df['last_promotion_recency'] = np.random.exponential(2, n).clip(0.1, 10)  # Years since last promotion
        
        return df
    
    def _add_behavioral_patterns(self, df):
        """Behavioral Patterns (6 attributes)"""
        n = len(df)
        
        # Original attributes
        df['collaboration_tool_activity'] = np.random.gamma(2, 2, n)
        df['meeting_participation_score'] = np.random.beta(2, 2, n) * 10
        df['task_resolution_time'] = np.random.lognormal(1, 0.5, n)
        df['code_commits'] = np.random.poisson(20, n)
        
        # NEW: Advanced behavioral metrics
        df['documentation_contribution_score'] = np.random.beta(1.5, 2, n) * 10
        df['communication_clarity_score'] = np.random.beta(2, 1.5, n) * 10
        
        return df
    
    def _add_quality_satisfaction(self, df):
        """Quality & Satisfaction (5 attributes)"""
        n = len(df)
        
        # Original attributes
        df['client_satisfaction_score'] = np.random.beta(2, 1, n) * 5
        df['employee_survey_score'] = np.random.beta(1.8, 1.2, n) * 10
        df['error_defect_rate'] = np.random.exponential(0.1, n).clip(0, 1)
        
        # NEW: 360-degree feedback metrics
        df['peer_review_score'] = np.random.beta(2, 1.5, n) * 10
        df['manager_satisfaction_score'] = np.random.beta(2.2, 1.3, n) * 10
        
        return df
    
    def _add_development_growth(self, df):
        """Development & Growth (5 attributes)"""
        n = len(df)
        
        # Original attributes
        df['training_hours_completed'] = np.random.gamma(2, 10, n)
        df['skill_acquisition_rate'] = np.random.beta(1.5, 2, n) * 5
        df['mentorship_participation'] = np.random.binomial(1, 0.3, n)
        
        # NEW: Advanced learning metrics
        df['certifications_achieved'] = np.random.poisson(1.5, n)
        df['internal_vs_external_training_ratio'] = np.random.beta(2, 2, n)  # 0=all external, 1=all internal
        
        return df
    
    def _add_network_influence(self, df):
        """Network & Influence (4 attributes) - NEW CATEGORY"""
        n = len(df)
        
        df['network_centrality_score'] = np.random.beta(1.5, 3, n) * 10  # Most people low, few high
        df['cross_team_collaboration_rate'] = np.random.beta(2, 2, n) * 100  # Percentage
        df['key_project_involvement_score'] = np.random.beta(1.2, 2.5, n) * 10
        df['knowledge_sharing_sessions_led'] = np.random.poisson(2, n)
        
        return df
    
    def _add_innovation_proactivity(self, df):
        """Innovation & Proactivity (4 attributes) - NEW CATEGORY"""
        n = len(df)
        
        df['process_improvement_suggestions'] = np.random.poisson(3, n)
        df['adoption_of_new_technologies'] = np.random.beta(1.8, 2.2, n) * 10
        df['hackathon_participation'] = np.random.binomial(1, 0.15, n)  # 15% participate
        df['new_feature_adoption_rate'] = np.random.beta(2, 1.5, n) * 100  # Percentage
        
        return df
    
    def _add_career_dynamics(self, df):
        """Career Dynamics (3 attributes) - NEW CATEGORY"""
        n = len(df)
        
        df['time_in_current_role'] = np.random.exponential(2, n).clip(0.1, 8)  # Years
        df['internal_mobility_score'] = np.random.beta(1.5, 2.5, n) * 10
        df['career_velocity_index'] = np.random.beta(2, 2, n) * 10  # Career progression speed
        
        return df
    
    def _add_work_life_burnout(self, df):
        """Work-Life & Burnout (6 attributes) - EXPANDED CATEGORY"""
        n = len(df)
        
        # Original attributes
        df['internal_email_response_time'] = np.random.lognormal(1, 0.5, n)
        df['pto_sick_leave_usage'] = np.random.gamma(2, 5, n)
        
        # NEW: Advanced work-life metrics
        df['after_hours_activity_rate'] = np.random.beta(2, 3, n) * 100  # Percentage
        df['meeting_overload_index'] = np.random.beta(1.5, 2, n) * 10
        df['focus_time_percentage'] = np.random.beta(3, 2, n) * 100  # Higher is better
        df['vacation_days_taken_vs_earned'] = np.random.beta(2, 1.5, n)  # Ratio
        
        return df
    
    def _add_risk_compliance(self, df):
        """Risk & Compliance (2 attributes) - NEW CATEGORY"""
        n = len(df)
        
        df['mandatory_training_completion_rate'] = np.random.beta(5, 1, n) * 100  # Most complete
        df['it_security_incident_reports'] = np.random.poisson(0.5, n)  # Low incident rate
        
        return df
    
    def _add_demographics_context(self, df):
        """Demographics & Context (5 attributes) - EXPANDED"""
        n = len(df)
        
        # Original
        df['gender'] = np.random.choice(['Male', 'Female', 'Other'], n, p=[0.55, 0.42, 0.03])
        departments = ['Engineering', 'Marketing', 'Sales', 'HR', 'Finance', 'Operations']
        df['department'] = np.random.choice(departments, n, p=[0.3, 0.15, 0.2, 0.1, 0.15, 0.1])
        
        # NEW: Advanced context
        work_locations = ['Office', 'Remote', 'Hybrid']
        df['work_location_type'] = np.random.choice(work_locations, n, p=[0.4, 0.3, 0.3])
        df['timezone_difference_from_hq'] = np.random.choice([-8, -5, -3, 0, 3, 5, 8], n, p=[0.1, 0.15, 0.1, 0.4, 0.1, 0.1, 0.05])
        df['business_travel_frequency'] = np.random.poisson(3, n)  # Trips per year
        
        # Encode categorical variables
        le_gender = LabelEncoder()
        le_dept = LabelEncoder()
        le_location = LabelEncoder()
        
        df['gender_encoded'] = le_gender.fit_transform(df['gender'])
        df['department_encoded'] = le_dept.fit_transform(df['department'])
        df['work_location_type_encoded'] = le_location.fit_transform(df['work_location_type'])
        
        return df
    
    def _add_outcomes(self, df):
        """Add outcome variables based on complex interactions"""
        n = len(df)
        
        # Create temporary composite for bonus calculation
        innovation_composite = (
            df['process_improvement_suggestions'] * 0.3 +
            df['adoption_of_new_technologies'] * 0.3 +
            df['hackathon_participation'] * 2 +  # Binary, so weight higher
            df['new_feature_adoption_rate'] * 0.1
        )
        
        # Complex promotion logic based on multiple factors
        promotion_score = (
            df['performance_score'] * 0.3 +
            df['network_centrality_score'] * 0.2 +
            df['manager_satisfaction_score'] * 0.2 +
            df['career_velocity_index'] * 0.15 +
            df['process_improvement_suggestions'] * 0.05 +
            (10 - df['last_promotion_recency']) * 0.1  # Recent promotion reduces chance
        )
        df['promotion'] = (promotion_score > np.percentile(promotion_score, 82)).astype(int)
        
        # Complex bonus logic
        bonus_score = (
            df['performance_score'] * 0.4 +
            df['client_satisfaction_score'] * 0.3 +
            df['peer_review_score'] * 0.2 +
            innovation_composite * 0.1
        )
        df['bonus'] = (bonus_score > np.percentile(bonus_score, 65)).astype(int)
        
        # Demotion (rare, based on poor performance + compliance issues)
        demotion_risk = (
            (5 - df['performance_score']) * 0.4 +
            df['it_security_incident_reports'] * 0.3 +
            (100 - df['mandatory_training_completion_rate']) * 0.2 +
            df['error_defect_rate'] * 10 * 0.1
        )
        df['demotion'] = (demotion_risk > np.percentile(demotion_risk, 98)).astype(int)
        
        return df
    
    def create_composite_scores(self, df):
        """Create composite scores for complex analysis"""
        
        # Innovation & Proactivity composite
        df['innovation_proactivity_composite'] = (
            df['process_improvement_suggestions'] * 0.3 +
            df['adoption_of_new_technologies'] * 0.3 +
            df['hackathon_participation'] * 2 +  # Binary, so weight higher
            df['new_feature_adoption_rate'] * 0.1
        )
        
        # Burnout risk composite
        df['burnout_risk_composite'] = (
            df['after_hours_activity_rate'] * 0.3 +
            df['meeting_overload_index'] * 0.25 +
            (100 - df['focus_time_percentage']) * 0.2 +
            (1 - df['vacation_days_taken_vs_earned']) * 25 * 0.25
        )
        
        # Leadership potential composite
        df['leadership_potential_composite'] = (
            df['network_centrality_score'] * 0.3 +
            df['cross_team_collaboration_rate'] * 0.1 +
            df['key_project_involvement_score'] * 0.25 +
            df['knowledge_sharing_sessions_led'] * 2 +
            df['manager_satisfaction_score'] * 0.15
        )
        
        return df
    
    def prepare_features_for_clustering(self, df):
        """Prepare 46 features for advanced VaDE clustering"""
        
        # Select all clustering features (exclude IDs and categorical originals)
        clustering_features = [
            # Core Performance (6)
            'age', 'years_at_company', 'performance_score', 'salary', 
            'salary_percentile_in_dept', 'last_promotion_recency',
            
            # Behavioral Patterns (6)
            'collaboration_tool_activity', 'meeting_participation_score', 
            'task_resolution_time', 'code_commits', 'documentation_contribution_score', 
            'communication_clarity_score',
            
            # Quality & Satisfaction (5)
            'client_satisfaction_score', 'employee_survey_score', 'error_defect_rate',
            'peer_review_score', 'manager_satisfaction_score',
            
            # Development & Growth (5)
            'training_hours_completed', 'skill_acquisition_rate', 'mentorship_participation',
            'certifications_achieved', 'internal_vs_external_training_ratio',
            
            # Network & Influence (4)
            'network_centrality_score', 'cross_team_collaboration_rate',
            'key_project_involvement_score', 'knowledge_sharing_sessions_led',
            
            # Innovation & Proactivity (4)
            'process_improvement_suggestions', 'adoption_of_new_technologies',
            'hackathon_participation', 'new_feature_adoption_rate',
            
            # Career Dynamics (3)
            'time_in_current_role', 'internal_mobility_score', 'career_velocity_index',
            
            # Work-Life & Burnout (6)
            'internal_email_response_time', 'pto_sick_leave_usage', 'after_hours_activity_rate',
            'meeting_overload_index', 'focus_time_percentage', 'vacation_days_taken_vs_earned',
            
            # Risk & Compliance (2)
            'mandatory_training_completion_rate', 'it_security_incident_reports',
            
            # Demographics & Context (5)
            'gender_encoded', 'department_encoded', 'work_location_type_encoded',
            'timezone_difference_from_hq', 'business_travel_frequency'
        ]
        
        # Verify we have exactly 46 features
        assert len(clustering_features) == 46, f"Expected 46 features, got {len(clustering_features)}"
        
        # Scale features
        scaler = StandardScaler()
        df_features = df[clustering_features].copy()
        df_scaled = pd.DataFrame(
            scaler.fit_transform(df_features),
            columns=clustering_features,
            index=df.index
        )
        
        logger.info(f"Prepared {len(clustering_features)} features for advanced clustering")
        logger.info(f"Feature categories verified: 6+6+5+5+4+4+3+6+2+5 = {6+6+5+5+4+4+3+6+2+5}")
        
        return df_scaled, scaler
    
    def generate_complete_advanced_dataset(self):
        """Generate complete advanced dataset with all features"""
        
        # Generate base dataset
        df = self.generate_advanced_dataset()
        
        # Add composite scores
        df = self.create_composite_scores(df)
        
        # Prepare clustering features
        df_scaled, scaler = self.prepare_features_for_clustering(df)
        
        # Save datasets
        df.to_csv('data/employee_dataset_advanced.csv', index=False)
        df_scaled.to_csv('data/employee_features_scaled_advanced.csv', index=False)
        
        logger.info("Advanced dataset generation completed")
        logger.info(f"Full dataset: {df.shape}")
        logger.info(f"Clustering features: {df_scaled.shape}")
        
        return df, df_scaled, scaler

if __name__ == "__main__":
    # Test the advanced data generator
    generator = AdvancedEmployeeDataGenerator()
    df_full, df_scaled, scaler = generator.generate_complete_advanced_dataset()
    
    print("🚀 Advanced Dataset Generated!")
    print(f"📊 Full dataset: {df_full.shape}")
    print(f"🎯 Clustering features: {df_scaled.shape}")
    print(f"✅ Ready for advanced VaDE clustering!")