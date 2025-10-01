"""
Phase 1: Data Collection & Preprocessing
Generates synthetic HR dataset with realistic features
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
import logging

logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self, n_samples=20000):
        self.n_samples = n_samples
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def generate_synthetic_data(self):
        """Generate realistic HR dataset"""
        logger.info(f"Generating synthetic dataset with {self.n_samples} employees")
        
        np.random.seed(42)
        
        # Basic HR features
        data = {
            'employee_id': range(1, self.n_samples + 1),
            'age': np.random.normal(32, 9, self.n_samples).astype(int),
            'gender': np.random.choice(['Male', 'Female', 'Other'], self.n_samples, p=[0.52, 0.46, 0.02]),
            'department': np.random.choice(['Engineering', 'Sales', 'Marketing', 'HR', 'Finance', 'Operations'], 
                                        self.n_samples, p=[0.35, 0.20, 0.15, 0.12, 0.10, 0.08]),
            # Indian salary ranges: 3L to 50L INR (300,000 to 5,000,000)
            'salary': np.random.lognormal(12.8, 0.7, self.n_samples).astype(int),
            'performance_score': np.random.normal(3.3, 0.9, self.n_samples),
            'years_at_company': np.random.exponential(4, self.n_samples)
        }
        
        # Create employee archetypes for better clustering
        # Generate base employee types with different characteristics
        employee_types = np.random.choice(['high_performer', 'steady_worker', 'new_joiner', 
                                         'senior_expert', 'struggling', 'remote_worker'], 
                                        self.n_samples, 
                                        p=[0.15, 0.35, 0.20, 0.15, 0.10, 0.05])
        
        # Communication & Collaboration (varies by employee type)
        email_response = np.random.exponential(2, self.n_samples)
        collaboration = np.random.gamma(2, 2, self.n_samples)
        meeting_participation = np.random.beta(2, 2, self.n_samples) * 5
        
        # Adjust based on employee type
        for i, emp_type in enumerate(employee_types):
            if emp_type == 'high_performer':
                email_response[i] *= 0.5  # Faster response
                collaboration[i] *= 1.5   # More collaborative
                meeting_participation[i] = min(5, meeting_participation[i] * 1.3)
            elif emp_type == 'remote_worker':
                email_response[i] *= 0.7
                collaboration[i] *= 1.8   # Higher digital collaboration
                meeting_participation[i] *= 0.8
            elif emp_type == 'struggling':
                email_response[i] *= 2.0  # Slower response
                collaboration[i] *= 0.6   # Less collaborative
                meeting_participation[i] *= 0.7
            elif emp_type == 'senior_expert':
                meeting_participation[i] = min(5, meeting_participation[i] * 1.2)
                collaboration[i] *= 1.1
        
        data.update({
            'internal_email_response_time': email_response,
            'collaboration_tool_activity': collaboration,
            'meeting_participation_score': meeting_participation
        })
        
        # Work Progress & Quality (varies by type and department)
        task_resolution = np.random.lognormal(1, 0.5, self.n_samples)
        code_commits = np.random.poisson(15, self.n_samples)
        client_satisfaction = np.random.beta(3, 1, self.n_samples) * 5
        error_rate = np.random.exponential(0.1, self.n_samples)
        
        # Adjust based on employee type and department with more dramatic differences
        for i, (emp_type, dept) in enumerate(zip(employee_types, data['department'])):
            if emp_type == 'high_performer':
                task_resolution[i] *= 0.5  # Much faster
                client_satisfaction[i] = min(5, client_satisfaction[i] * 1.4)
                error_rate[i] *= 0.3  # Much lower error rate
                data['performance_score'][i] = min(5, data['performance_score'][i] * 1.3)
            elif emp_type == 'new_joiner':
                task_resolution[i] *= 2.0  # Much slower
                error_rate[i] *= 2.5  # Much higher error rate
                client_satisfaction[i] *= 0.8
                data['performance_score'][i] = max(1, data['performance_score'][i] * 0.8)
            elif emp_type == 'senior_expert':
                task_resolution[i] *= 0.7
                error_rate[i] *= 0.4
                client_satisfaction[i] = min(5, client_satisfaction[i] * 1.2)
                data['performance_score'][i] = min(5, data['performance_score'][i] * 1.1)
                data['years_at_company'][i] = max(data['years_at_company'][i], 8)  # Ensure seniority
            elif emp_type == 'struggling':
                task_resolution[i] *= 2.5  # Very slow
                error_rate[i] *= 3.0  # Very high error rate
                client_satisfaction[i] *= 0.6
                data['performance_score'][i] = max(1, data['performance_score'][i] * 0.6)
            elif emp_type == 'remote_worker':
                # Different work patterns
                collaboration[i] *= 2.0  # Higher digital collaboration
                meeting_participation[i] *= 0.7  # Lower meeting participation
            
            # Department-specific adjustments with more variation
            if dept == 'Engineering':
                code_commits[i] = max(code_commits[i], np.random.poisson(30))
                data['salary'][i] = max(data['salary'][i], np.random.normal(600000, 150000))  # Higher tech salaries
            elif dept in ['Sales', 'Marketing']:
                code_commits[i] = np.random.poisson(2)  # Minimal coding
                client_satisfaction[i] = min(5, client_satisfaction[i] * 1.2)
                # Variable sales compensation
                if np.random.random() > 0.7:  # Top performers get bonuses
                    data['salary'][i] *= 1.3
            elif dept == 'HR':
                code_commits[i] = np.random.poisson(1)
                data['salary'][i] = np.clip(data['salary'][i], 350000, 800000)  # HR salary range
            elif dept == 'Finance':
                code_commits[i] = np.random.poisson(5)  # Some coding for analysis
                data['salary'][i] = np.clip(data['salary'][i], 400000, 1200000)  # Finance salary range
            elif dept == 'Operations':
                code_commits[i] = np.random.poisson(8)  # Moderate coding
                data['salary'][i] = np.clip(data['salary'][i], 300000, 700000)  # Operations salary range
        
        data.update({
            'task_resolution_time': task_resolution,
            'code_commits': code_commits,
            'client_satisfaction_score': client_satisfaction,
            'error_defect_rate': error_rate
        })
        
        # Growth & Development
        training_hours = np.random.gamma(2, 10, self.n_samples)
        skill_acquisition = np.random.beta(2, 3, self.n_samples)
        mentorship = np.random.choice([0, 1], self.n_samples, p=[0.7, 0.3])
        
        # Adjust based on employee type
        for i, emp_type in enumerate(employee_types):
            if emp_type == 'high_performer':
                training_hours[i] *= 1.4
                skill_acquisition[i] = min(1, skill_acquisition[i] * 1.3)
            elif emp_type == 'new_joiner':
                training_hours[i] *= 2.0
                skill_acquisition[i] = min(1, skill_acquisition[i] * 1.5)
            elif emp_type == 'senior_expert':
                mentorship[i] = 1 if np.random.random() > 0.3 else 0  # More likely to mentor
        
        data.update({
            'training_hours_completed': training_hours,
            'skill_acquisition_rate': skill_acquisition,
            'mentorship_participation': mentorship
        })
        
        # Well-being & Engagement
        pto_usage = np.random.gamma(1.5, 5, self.n_samples)
        survey_score = np.random.normal(3.5, 1, self.n_samples)
        
        # Adjust based on employee type
        for i, emp_type in enumerate(employee_types):
            if emp_type == 'struggling':
                survey_score[i] = max(1, survey_score[i] * 0.7)
                pto_usage[i] *= 1.3  # More sick leave
            elif emp_type == 'high_performer':
                survey_score[i] = min(5, survey_score[i] * 1.2)
            elif emp_type == 'remote_worker':
                survey_score[i] = min(5, survey_score[i] * 1.1)
                pto_usage[i] *= 0.8  # Better work-life balance
        
        data.update({
            'pto_sick_leave_usage': pto_usage,
            'employee_survey_score': survey_score
        })
        
        # Store employee types for analysis (optional)
        data['employee_type'] = employee_types
        
        # Target variables (outcomes) - more sophisticated logic
        promotion_prob = np.zeros(self.n_samples)
        bonus_prob = np.zeros(self.n_samples)
        demotion_prob = np.zeros(self.n_samples)
        
        for i, emp_type in enumerate(employee_types):
            # Base probabilities
            perf_factor = np.clip((data['performance_score'][i] - 2) / 3, 0, 1)
            exp_factor = np.clip(data['years_at_company'][i] / 8, 0, 1)
            training_factor = np.clip(data['training_hours_completed'][i] / 50, 0, 1)
            satisfaction_factor = np.clip((data['client_satisfaction_score'][i] - 2.5) / 2.5, 0, 1)
            survey_factor = np.clip(data['employee_survey_score'][i] / 5, 0, 1)
            
            # Promotion probability
            base_promotion = 0.25 * perf_factor + 0.2 * exp_factor + 0.15 * training_factor + 0.1 * satisfaction_factor
            
            if emp_type == 'high_performer':
                promotion_prob[i] = base_promotion * 2.0 + 0.3
            elif emp_type == 'senior_expert':
                promotion_prob[i] = base_promotion * 1.5 + 0.2
            elif emp_type == 'steady_worker':
                promotion_prob[i] = base_promotion * 1.2 + 0.1
            elif emp_type == 'new_joiner':
                promotion_prob[i] = base_promotion * 0.5
            else:
                promotion_prob[i] = base_promotion
            
            # Bonus probability
            base_bonus = 0.3 * perf_factor + 0.25 * satisfaction_factor + 0.15 * survey_factor
            
            if emp_type == 'high_performer':
                bonus_prob[i] = base_bonus * 1.8 + 0.4
            elif emp_type == 'senior_expert':
                bonus_prob[i] = base_bonus * 1.4 + 0.3
            elif emp_type == 'steady_worker':
                bonus_prob[i] = base_bonus * 1.1 + 0.2
            else:
                bonus_prob[i] = base_bonus + 0.1
            
            # Demotion probability (inverse logic)
            base_demotion = 0.4 * (1 - perf_factor) + 0.3 * (1 - survey_factor) + 0.2 * np.clip(data['error_defect_rate'][i] * 10, 0, 1)
            
            if emp_type == 'struggling':
                demotion_prob[i] = base_demotion * 3.0 + 0.2
            elif emp_type == 'new_joiner':
                demotion_prob[i] = base_demotion * 1.5
            elif emp_type == 'high_performer':
                demotion_prob[i] = base_demotion * 0.1
            elif emp_type == 'senior_expert':
                demotion_prob[i] = base_demotion * 0.3
            else:
                demotion_prob[i] = base_demotion
        
        # Add random noise
        promotion_prob += np.random.normal(0, 0.1, self.n_samples)
        bonus_prob += np.random.normal(0, 0.1, self.n_samples)
        demotion_prob += np.random.normal(0, 0.05, self.n_samples)
        
        # Clip probabilities
        promotion_prob = np.clip(promotion_prob, 0, 1)
        bonus_prob = np.clip(bonus_prob, 0, 1)
        demotion_prob = np.clip(demotion_prob, 0, 1)
        
        # Convert to binary outcomes with balanced thresholds
        # Ensure minimum variance in promotion probabilities
        promotion_std = np.std(promotion_prob)
        if promotion_std < 0.1:  # If too little variance, add more
            promotion_prob += np.random.normal(0, 0.15, self.n_samples)
            promotion_prob = np.clip(promotion_prob, 0, 1)
        
        data['promotion'] = (promotion_prob > np.percentile(promotion_prob, 82)).astype(int)  # Top 18%
        data['bonus'] = (bonus_prob > np.percentile(bonus_prob, 65)).astype(int)  # Top 35%
        
        # Ensure demotion has some positive cases (at least 3%)
        demotion_threshold = max(np.percentile(demotion_prob, 97), 0.3)  # Top 3% or threshold 0.3
        data['demotion'] = (demotion_prob > demotion_threshold).astype(int)
        
        # If still no demotions, force some based on worst performers
        if data['demotion'].sum() == 0:
            worst_performers = np.argsort(promotion_prob)[:int(0.02 * self.n_samples)]  # Bottom 2%
            data['demotion'] = np.zeros(self.n_samples, dtype=int)
            data['demotion'][worst_performers] = 1
        
        # Create DataFrame
        self.df = pd.DataFrame(data)
        
        # Clip values to realistic ranges (Indian context)
        self.df['age'] = np.clip(self.df['age'], 22, 65)
        self.df['performance_score'] = np.clip(self.df['performance_score'], 1, 5)
        self.df['years_at_company'] = np.clip(self.df['years_at_company'], 0, 35)
        # Indian salary ranges: 2.5L to 1Cr INR
        self.df['salary'] = np.clip(self.df['salary'], 250000, 10000000)
        
        # Add some missing values randomly
        missing_cols = ['training_hours_completed', 'client_satisfaction_score', 'employee_survey_score']
        for col in missing_cols:
            missing_idx = np.random.choice(self.df.index, size=int(0.05 * len(self.df)), replace=False)
            self.df.loc[missing_idx, col] = np.nan
        
        # Save raw data
        self.df.to_csv('data/employee_dataset_raw.csv', index=False)
        logger.info("Raw dataset saved to data/employee_dataset_raw.csv")
        
    def preprocess_data(self):
        """Clean and preprocess the dataset"""
        logger.info("Preprocessing dataset")
        
        # Handle missing values
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if self.df[col].isnull().sum() > 0:
                self.df[col].fillna(self.df[col].median(), inplace=True)
        
        # Encode categorical variables
        categorical_cols = ['gender', 'department']
        for col in categorical_cols:
            le = LabelEncoder()
            self.df[col + '_encoded'] = le.fit_transform(self.df[col])
            self.label_encoders[col] = le
        
        # Create feature matrix for clustering (exclude targets, IDs, and categorical columns)
        feature_cols = [col for col in self.df.columns 
                       if col not in ['employee_id', 'promotion', 'bonus', 'demotion', 'gender', 'department', 'employee_type']]
        
        self.X = self.df[feature_cols].copy()
        
        # Normalize features
        self.X_scaled = pd.DataFrame(
            self.scaler.fit_transform(self.X),
            columns=self.X.columns,
            index=self.X.index
        )
        
        # Save processed data
        self.df.to_csv('data/employee_dataset.csv', index=False)
        self.X_scaled.to_csv('data/employee_features_scaled.csv', index=False)
        
        logger.info("Processed dataset saved to data/employee_dataset.csv")
        
        # Log target variable distributions
        targets = ['promotion', 'bonus', 'demotion']
        for target in targets:
            if target in self.df.columns:
                counts = self.df[target].value_counts()
                rates = self.df[target].value_counts(normalize=True)
                logger.info(f"{target.capitalize()} distribution: {counts.to_dict()} (rates: {rates.to_dict()})")
        
        # Generate visualizations
        self._create_visualizations()
        
    def _create_visualizations(self):
        """Create exploratory data analysis plots"""
        logger.info("Creating EDA visualizations")
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Distribution plots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        numeric_cols = ['age', 'salary', 'performance_score', 'years_at_company', 
                       'training_hours_completed', 'client_satisfaction_score']
        
        for i, col in enumerate(numeric_cols):
            self.df[col].hist(bins=30, ax=axes[i], alpha=0.7)
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('results/feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Correlation heatmap
        plt.figure(figsize=(12, 10))
        correlation_matrix = self.X.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, fmt='.2f')
        plt.title('Feature Correlation Heatmap')
        plt.tight_layout()
        plt.savefig('results/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Target variable distributions
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        targets = ['promotion', 'bonus', 'demotion']
        
        for i, target in enumerate(targets):
            self.df[target].value_counts().plot(kind='bar', ax=axes[i])
            axes[i].set_title(f'{target.capitalize()} Distribution')
            axes[i].set_xlabel(target.capitalize())
            axes[i].set_ylabel('Count')
            axes[i].tick_params(axis='x', rotation=0)
        
        plt.tight_layout()
        plt.savefig('results/target_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("EDA visualizations saved to results/")

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    preprocessor.generate_synthetic_data()
    preprocessor.preprocess_data()